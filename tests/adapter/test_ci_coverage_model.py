# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the L1 service lifecycle without importing SGLang or allocating a GPU."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_coverage_pr_lane():
    workflow = yaml.safe_load((ROOT / ".github/workflows/pr-hcu-test.yml").read_text())
    steps = workflow["jobs"]["l1"]["steps"]
    gate = next(s for s in steps if "bash ci/l1_gpu_gate.sh" in s.get("run", ""))
    assert {"L1_COVERAGE_ROOT", "ZA_MODEL"} <= gate["env"].keys()
    script = (ROOT / "ci/l1_gpu_gate.sh").read_text()
    assert script.index("run_seg coverage_model ") < script.index("# Family-representative cases")


def test_missing_coverage_fixture_is_fatal(tmp_path):
    env = dict(os.environ, L1_COVERAGE_ROOT=str(tmp_path), ZA_MODEL=str(tmp_path))
    result = subprocess.run(
        [sys.executable, "-I", "-S", ROOT / "ci/coverage_model_smoke.py"],
        env=env, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode != 0
    assert "Missing CoverageModel fixture" in result.stderr


@pytest.mark.parametrize("audit_rc", [0, 1])
def test_coverage_lifecycle(tmp_path, audit_rc):
    for name in ("ref/eval/smoke_test.py", "za_models/coverage_lm.py", "za_models/ordered_moe.py",
                 "logs/cpu_smoke12.json",
                 "config.json", "model.safetensors", "tokenizer.json", "configuration_coverage.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (tmp_path / "engine_config.py").write_text("print('{}')")
    (tmp_path / "capture_smoke.py").write_text("""
import sys
with open(sys.argv[1], "x") as f:
    f.write("capture")
""")
    (tmp_path / "check_chunk.py").write_text("print('chunk checked')")
    (tmp_path / "audit_smoke.py").write_text(f"""
from pathlib import Path
import sys
assert len(sys.argv) == 3
assert all(Path(p).read_text() == 'capture' for p in sys.argv[1:])
assert Path('logs/cpu_smoke12.json').exists()
print('audit checked')
sys.exit({audit_rc})
""")
    launcher = tmp_path / "hcu-sglang-serve"
    launcher.write_text(f"""#!{sys.executable} -S
from http.server import HTTPServer, BaseHTTPRequestHandler
import os, sys
from pathlib import Path
assert os.environ['HIP_VISIBLE_DEVICES'] == '3'
assert os.environ['ZA_ORDERED_MOE'] == '1'
assert os.environ['SGLANG_EXTERNAL_MODEL_PACKAGE'] == 'za_models'
assert sys.argv[sys.argv.index('--dtype') + 1] == 'bfloat16'
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == '/health' else 404)
        self.end_headers()
(Path(os.environ['ZA_ROOT']) / 'pid').write_text(str(os.getpid()))
HTTPServer(('127.0.0.1', int(os.environ['PORT'])), Handler).serve_forever()
""")
    launcher.chmod(0o755)
    env = dict(os.environ, HIP_VISIBLE_DEVICES="3", PATH=f"{tmp_path}:{os.environ['PATH']}",
               ZA_MODEL=str(tmp_path), L1_COVERAGE_ROOT=str(tmp_path))
    result = subprocess.run(
        [sys.executable, "-I", "-S", ROOT / "ci/coverage_model_smoke.py"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
    )
    assert "chunk checked" in result.stdout and "audit checked" in result.stdout, result.stderr
    assert result.returncode == audit_rc
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "pid").read_text()), 0)


def test_known_bf16_requires_exact_pair_and_repeatability(tmp_path):
    from ci.coverage_model_smoke import only_known_differences

    prompt = '{"op":"count","from":3,"to":11,"step":2}\n'
    rows = [{"prompt": str(i), "cpu": str(i)} for i in range(11)]
    rows.append({"prompt": prompt, "cpu": '{"ans":42.5}'})
    (tmp_path / "logs").mkdir()
    golden = tmp_path / "logs/cpu_smoke12.json"
    golden.write_text(json.dumps(rows))
    runs = ["first", "second"]

    def capture(name, answer, other="0"):
        result = [{"prompt": row["prompt"], "text": row["cpu"]} for row in rows]
        result[-1]["text"] = answer
        result[0]["text"] = other
        (tmp_path / name).write_text("\n".join(map(json.dumps, result)))

    for name in runs:
        capture(name, '{"ans":52.5}')
    assert only_known_differences(tmp_path, runs)
    capture("second", '{"ans":42.5}')
    assert not only_known_differences(tmp_path, runs)
    for name in runs:
        capture(name, '{"ans":53}')
    assert not only_known_differences(tmp_path, runs)
    for name in runs:
        capture(name, '{"ans":52.5}', "wrong")
    assert not only_known_differences(tmp_path, runs)
    for name in runs:
        capture(name, '{"ans":52.5}')
    rows[-1]["cpu"] = "updated"
    golden.write_text(json.dumps(rows))
    assert not only_known_differences(tmp_path, runs)
