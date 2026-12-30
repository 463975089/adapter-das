# SPDX-License-Identifier: Apache-2.0
"""Run EvalScope 1.16.0 in an inference container and isolate HumanEval submissions.

Usage: python3 -m tools.vllm_evalscope_isolated CONTAINER /absolute/path/to/eval-venv [eval arguments]
All benchmark selection, prompts, extraction, timeouts, tests and scoring come
from EvalScope. Docker is needed on the host only. No Docker socket is mounted.
"""
import argparse
import hashlib
import json
from pathlib import PurePosixPath
import subprocess as sp
import sys
import uuid

if __package__:
    from tools.vllm_humaneval_tasks import DEFAULT_TASK_COUNT, TASK_COUNTS, task_ids
else:
    from vllm_humaneval_tasks import DEFAULT_TASK_COUNT, TASK_COUNTS, task_ids

DRIVER = r'''
import json, sys, threading
from evalscope.benchmarks.humaneval import utils
from evalscope.cli.cli import run_cmd
lock = threading.Lock()
wire = sys.stdout
sys.stdout = sys.stderr
def isolated(problem, completion, timeout, completion_id=None):
    payload = dict(problem=problem, completion=completion, timeout=timeout, completion_id=completion_id)
    with lock:
        print("HE_ISOLATE=" + json.dumps(payload), file=wire, flush=True)
        result = json.loads(sys.stdin.readline())
    if result.get("task_id") != problem["task_id"]:
        raise RuntimeError("Incorrect grading response")
    return result
utils.check_correctness = isolated
sys.argv[0] = "evalscope"
sys.exit(run_cmd())
'''
MAIN = b'''
if __name__ == "__main__":
    import json
    print(json.dumps(check_correctness(**json.load(open("/tmp/item.json")))))
'''


def judge(image, source, payload):
    name = "evalscope-he-" + uuid.uuid4().hex
    args = [
        "docker", "run", "--rm", "--pull=never", "--name", name, "-i", "--network", "none",
        "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--user", "65534:65534", "--memory", "256m", "--memory-swap", "256m", "--pids-limit", "24",
        "--cpus", "1", "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m,mode=1777",
        "--entrypoint", "/usr/local/bin/python", image, "-I", "-S", "-B", "-c",
        "import json,sys,os; src,item=json.load(sys.stdin); "
        "open('/tmp/check.py','w').write(src); open('/tmp/item.json','w').write(item); "
        "os.execl(sys.executable,sys.executable,'-I','-S','-B','/tmp/check.py')",
    ]
    try:
        result = sp.run(args, input=json.dumps([source, payload]), universal_newlines=True,
                        stdout=sp.PIPE, timeout=30, check=True)
    except sp.TimeoutExpired:
        sp.run(["docker", "rm", "-f", name], check=False)
        raise
    return json.loads(result.stdout)


def cohort(args):
    """Consume just the EvalScope limit, preserving all other arguments."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--limit", action="append", choices=tuple(map(str, TASK_COUNTS)))
    options, rest = parser.parse_known_args(args)
    if len(options.limit or []) > 1 or "--" in rest:
        parser.error("expected at most one HumanEval --limit")
    count = int(options.limit[0]) if options.limit else DEFAULT_TASK_COUNT
    return task_ids(count), ["--limit", str(count), *rest]


def record(seen, task_id, result, tasks=None):
    """Record one response for the requested problem, never the generated code."""
    if tasks is None:
        tasks = task_ids(DEFAULT_TASK_COUNT)
    if (task_id not in tasks
            or result.get("task_id") != task_id
            or type(result.get("passed")) is not bool):
        raise RuntimeError("Unexpected HumanEval response")
    if task_id in seen:
        raise RuntimeError("Multiple reviews for " + task_id)
    seen[task_id] = result["passed"]


def main(container, venv, *args):
    tasks, args = cohort(args)
    root = PurePosixPath(venv)
    if not root.is_absolute() or container.startswith("-"):
        raise SystemExit("Expected a container and an absolute virtual environment path")
    python = str(root / "bin/python")
    image = sp.check_output(["docker", "inspect", "--format", "{{.Image}}", container], universal_newlines=True).strip()
    path = root / "lib/python3.12/site-packages/evalscope/benchmarks/humaneval/utils.py"
    utils = sp.check_output(["docker", "exec", container, "cat", str(path)])
    if hashlib.sha256(utils).hexdigest() != "912739f5b439505aaf616de316793782d2a08405e82e1b9025190362c7ca406b":
        raise SystemExit("Expected EvalScope 1.16.0 HumanEval utilities")
    source = (utils + MAIN).decode()
    cmd = ["docker", "exec", "-i", "-w", str(root.parent),
           "-e", f"HOME={root.parent}", "-e", f"TMPDIR={root.parent}",
           "-e", f"HF_HOME={root.parent}/hf", "-e", f"XDG_CACHE_HOME={root.parent}/cache",
           container, python,
           "-u", "-c", DRIVER, "eval", "--datasets", "humaneval", *args]
    grade(cmd, image, source, tasks)


def grade(cmd, image, source, tasks):
    seen = {}
    with sp.Popen(cmd, universal_newlines=True, stdin=sp.PIPE, stdout=sp.PIPE) as proc:
        try:
            for line in proc.stdout:
                if not line.startswith("HE_ISOLATE="):
                    continue
                payload = line.split("=", 1)[1]
                task = json.loads(payload)["problem"]["task_id"]
                if task not in tasks or task in seen:
                    raise RuntimeError("Unexpected or duplicate HumanEval task before grading")
                result = judge(image, source, payload)
                record(seen, task, result, tasks)
                print(json.dumps(result), file=proc.stdin, flush=True)
                print("HumanEval result", task, result["passed"], flush=True)
        finally:
            proc.stdin.close()
    if proc.returncode:
        raise SystemExit(proc.returncode)
    if set(seen) != set(tasks):
        raise SystemExit("Incomplete or unexpected task IDs")
    print("Verified", sum(seen.values()), "/", len(tasks), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
