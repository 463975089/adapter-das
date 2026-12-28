# SPDX-License-Identifier: Apache-2.0
"""Validate one dedicated vLLM 0.36 TP, PCP+EP or DP+EP MTP service."""
import argparse
import ast
import hashlib
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tools.vllm_evalscope import inspect_speculative
from tools.vllm_model_suite import _pcp_restriction, graph_evidence, http_json


# Keep single-node reference profiles separate from disaggregated KV transfer.
_PROFILES = {
    "tp": ("tensor_parallel_size", None, None),
    "pcp": ("prefill_context_parallel_size", "deepep_high_throughput", "DeepEPHT"),
    "dp": ("data_parallel_size", "deepep_low_latency", "DeepEPLL"),
}


def check_layout(log, model, layout, size, width):
    """Reject a different run, a mixed layout or a backend that did not initialize."""
    entries = re.findall(r"\[startup\.py:\d+\] non-default args: (\{.*\})", log)
    if len(entries) != 1 or len(entries[0]) > 65536:
        raise ValueError("expected one vLLM 0.36 server startup")
    args = ast.literal_eval(entries[0])
    axis, backend, manager = _PROFILES[layout]
    if args.get("model") != model or args.get("kv_transfer_config"):
        raise ValueError("expected a single-node model without KV transfer")
    axes = [entry[0] for entry in _PROFILES.values()] + [
        "pipeline_parallel_size", "decode_context_parallel_size"]
    if size < 2 or any(args.get(key, 1) != (size if key == axis else 1) for key in axes):
        raise ValueError("parallel sizes do not match the selected profile")
    if args.get("enable_expert_parallel", False) != bool(backend):
        raise ValueError("unexpected expert parallel setting")
    if backend and (args.get("all2all_backend") != backend
                    or f"Using {manager}All2AllManager all2all manager." not in log):
        raise ValueError("missing requested DeepEP manager")
    spec = args.get("speculative_config") or {}
    if width < 1 or spec.get("method") != "mtp" or spec.get("num_speculative_tokens") != width:
        raise ValueError("MTP configuration mismatch")
    if not args.get("cudagraph_metrics") or args.get("enforce_eager"):
        raise ValueError("graph dispatch metrics required")
    return size if layout == "dp" else 1


def log_checkpoint(text):
    return dict(length=len(text), sha256=hashlib.sha256(text.encode()).hexdigest())


def verify(log, out, model, layout, size, width):
    engines = check_layout(log, model, layout, size, width)
    spec = inspect_speculative(
        [out / "before", out / "after"], model=model, draft_width=width,
        expected_decode_engines=engines, require_active_decode_engines=True,
        require_all_draft_positions=True,
    )
    override = None
    if layout == "pcp":
        override = _pcp_restriction(log, ["--prefill-context-parallel-size", str(size)])
    mode = "PIECEWISE" if override else "FULL_AND_PIECEWISE"
    start = json.loads((out / "checkpoint.json").read_text(encoding="utf-8"))
    prefix = log[:start["length"]]
    if log_checkpoint(prefix) != start:
        raise ValueError("server log changed during the measurement")
    graph = graph_evidence(log, previous_log=prefix, expected_mode=mode)
    if graph["verdict"] != "PASS" or (override and override["verdict"] != "PASS"):
        raise ValueError("missing measured graph dispatch")
    return dict(layout=layout, size=size, model=model, spec=spec, graphs=graph,
                core_pcp_restriction=override)


def measure(base, server_log, out, model, engines):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def snapshot(name):
        with opener.open(base + "/metrics", timeout=30) as response:
            (out / name).write_bytes(response.read())

    def request(i):
        value = str(316782 + i)
        prompt = ("无关内容。" * (2048 if i == 0 else i % 15)
                  + f"本次核验编号是 {value}。只输出该六位核验编号，不要解释。")
        result = http_json(base, "/v1/chat/completions", dict(
            model=model, messages=[dict(role="user", content=prompt)], max_tokens=2048,
            seed=42 + i, chat_template_kwargs={"enable_thinking": True}), timeout=420)
        choice = result["choices"][0]
        if (choice["finish_reason"] != "stop"
                or (choice["message"].get("content") or "").strip() != value):
            raise ValueError(f"incorrect response for probe {i}")
        return result["usage"]["prompt_tokens"]

    with ThreadPoolExecutor(max_workers=min(16, 2 * engines + 2)) as pool:
        # Initialize all engine counters, then separate warmup and measured tables.
        list(pool.map(request, range(51, 51 + 2 * engines)))
        time.sleep(16)
        snapshot("before")
        text = server_log.read_text(encoding="utf-8", errors="replace")
        (out / "checkpoint.json").write_text(json.dumps(log_checkpoint(text)), encoding="utf-8")
        lengths = list(pool.map(request, range(max(4, engines * 3))))
        time.sleep(18)
        snapshot("after")
    return dict(requests=len(lengths), longest_prompt=max(lengths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layout", choices=_PROFILES, required=True)
    parser.add_argument("--size", type=int, default=8)
    parser.add_argument("--width", type=int, default=3)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", action="store_true",
                        help="verify saved metrics and graph evidence without new requests")
    args = parser.parse_args()
    params = (args.model, args.layout, args.size, args.width)
    measured = {}
    if not args.replay:
        engines = check_layout(args.server_log.read_text(encoding="utf-8", errors="replace"), *params)
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        measured = measure(f"http://127.0.0.1:{args.port}", args.server_log, args.out,
                           args.model, engines)
    log = args.server_log.read_text(encoding="utf-8", errors="replace")
    report = verify(log, args.out, *params)
    print(json.dumps({**report, **measured}, indent=2))


if __name__ == "__main__":
    main()
