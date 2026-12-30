# SPDX-License-Identifier: Apache-2.0
"""Validate one dedicated vLLM 0.36 TP, PCP+EP or DP+EP MTP service."""
import argparse
import hashlib
import json
import re
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlsplit

from tools.vllm_evalscope import _chat_window, _check_frontend, inspect_speculative
from tools.vllm_metric_window import snapshot, verify_pair
from tools.vllm_model_suite import graph_evidence, http_json
from tools.vllm_parallel_profile import PROFILES, _startup, check_layout, resolve_graph_mode


def log_checkpoint(text):
    return dict(length=len(text), sha256=hashlib.sha256(text.encode()).hexdigest())


def _receipt(index, result):
    """Keep evidence for the synthetic answer without recording the thinking trace."""
    choice = result["choices"][0]
    text = (choice["message"].get("content") or "").strip()
    reason = choice.get("finish_reason")
    return dict(index=index, output=log_checkpoint(text),
                finish=reason if reason in ("stop", "length") else "other",
                prompt_tokens=result["usage"]["prompt_tokens"],
                completion_tokens=result["usage"]["completion_tokens"])


def _indices(engines):
    return range(51, 51 + 2 * engines), range(max(4, engines * 3))


def _check_port(log, port):
    if type(port) is not int or not 1 <= port <= 65535 or _startup(log).get("port", 8000) != port:
        raise ValueError("probe port does not match server startup")


def _check_requests(prefix, delta, run, engines):
    warmup, measured = _indices(engines)
    window = _chat_window(delta, len(measured), check_source=True)
    if window["verdict"] != "PASS":
        raise ValueError("unexpected requests in probe window")
    for log, indices in ((prefix, warmup), (delta, measured)):
        log = re.sub(r"\x1b\[[0-9;]*m", "", log)
        tags = re.findall(r'"POST /v1/chat/completions\?hcu_probe=' + run
                          + r'\.([0-9]+) HTTP/[\d.]+" 200\b', log)
        if sorted(tags) != sorted(map(str, indices)):
            raise ValueError("missing, duplicate or foreign probe request")
    return window


def _verify_answers(answers, start, engines):
    if answers.get("checkpoint") != start:
        raise ValueError("answer receipts do not match the measured log")
    warmup, measured = _indices(engines)
    failed = []
    for key, indices in (("warmup", warmup), ("measured", measured)):
        rows = answers.get(key)
        if not isinstance(rows, list) or len(rows) != len(indices):
            raise ValueError(f"incomplete {key} answer receipts")
        for index, row in zip(indices, rows):
            if (not isinstance(row, dict) or "error" in row
                    or type(row.get("index")) is not int or row["index"] != index
                    or any(type(row.get(k)) is not int or row[k] < 1
                           for k in ("prompt_tokens", "completion_tokens"))):
                raise ValueError(f"invalid {key} answer receipt at {index}")
            if row.get("finish") != "stop" or row.get("output") != log_checkpoint(str(316782 + index)):
                failed.append(index)
    if failed:
        raise ValueError(f"incorrect responses for probes {failed}")
    return dict(requests=len(measured),
                longest_prompt=max(row["prompt_tokens"] for row in answers["measured"]))


def verify(log, out, model, layout, size, width):
    start = json.loads((out / "checkpoint.json").read_text(encoding="utf-8"))
    answers = json.loads((out / "answers.json").read_text(encoding="utf-8"))
    end = answers.get("end")
    # A second probe on the same service may append valid dispatch tables.
    # Do not attribute them to this round, even on a delayed replay.
    if (not isinstance(start, dict) or not isinstance(end, dict)
            or type(start.get("length")) is not int or type(end.get("length")) is not int
            or not 0 < start["length"] < end["length"] <= len(log)):
        raise ValueError("server log changed or measurement boundaries are missing")
    prefix, log = log[:start["length"]], log[:end["length"]]
    if log_checkpoint(prefix) != start or log_checkpoint(log) != end:
        raise ValueError("server log changed during the measurement")
    engines = check_layout(prefix, model, layout, size, width)
    mode, override = resolve_graph_mode(prefix, log, layout, size)
    # Bind the exact scrapes to the same answer receipt as both log boundaries.
    # Parse these bytes directly so a replaced file cannot escape verification.
    scrapes = {key: (out / key).read_bytes() for key in ("before", "after")}
    if answers.get("metrics_sha256") != {k: hashlib.sha256(v).hexdigest() for k, v in scrapes.items()}:
        raise ValueError("missing or changed metric receipts; repeat the measurement in a fresh directory")
    verified = _verify_answers(answers, start, engines)
    _check_port(prefix, answers.get("port"))
    run = verify_pair(prefix, log, scrapes["before"], scrapes["after"])
    if answers.get("metric_round") != run:
        raise ValueError("answer receipts do not match the metric round")
    delta = log[len(prefix):]
    window = _check_requests(prefix, delta, run, engines)
    spec = inspect_speculative(
        scrapes.values(), model=model, draft_width=width,
        expected_decode_engines=engines, require_active_decode_engines=True,
        require_all_draft_positions=True,
        output_lengths=[row["completion_tokens"] for row in answers["measured"]],
    )
    graph = graph_evidence(log, previous_log=prefix, expected_mode=mode)
    if graph["verdict"] != "PASS":
        raise ValueError("missing measured graph dispatch")
    _check_frontend("python", prefix, delta, window, graph)
    return dict(layout=layout, size=size, model=model, spec=spec, graphs=graph, metric_round=run,
                core_pcp_restriction=override, **verified)


def measure(base, server_log, out, model, engines):
    port = urlsplit(base).port
    _check_port(server_log.read_text(encoding="utf-8", errors="replace"), port)
    run = secrets.token_hex(16)

    def capture(name):
        data, log = snapshot(base, server_log, name, run)
        (out / name).write_bytes(data)
        answers["metrics_sha256"][name] = hashlib.sha256(data).hexdigest()
        return log_checkpoint(log)

    def request(i):
        value = str(316782 + i)
        prompt = ("无关内容。" * (2048 if i == 0 else i % 15)
                  + f"本次核验编号是 {value}。只输出该六位核验编号，不要解释。")
        try:
            result = http_json(base, f"/v1/chat/completions?hcu_probe={run}.{i}", dict(
                model=model, messages=[dict(role="user", content=prompt)], max_tokens=2048,
                seed=42 + i, chat_template_kwargs={"enable_thinking": True}), timeout=420)
            if result.get("model") != model:
                raise ValueError("unexpected response model")
            return _receipt(i, result)
        except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            # A failed future would stop pool.map and discard adjacent receipts.
            # Keep the slot, never the exception message or response body.
            return dict(index=i, error=type(exc).__name__)

    with ThreadPoolExecutor(max_workers=min(16, 2 * engines + 2)) as pool:
        # Initialize all engine counters, then separate warmup and measured tables.
        warmup, measured = _indices(engines)
        answers = dict(port=port, metric_round=run, warmup=list(pool.map(request, warmup)), metrics_sha256={})
        try:
            time.sleep(16)
            start = capture("before")
            (out / "checkpoint.json").write_text(json.dumps(start), encoding="utf-8")
            answers["checkpoint"] = start
            answers["measured"] = list(pool.map(request, measured))
            time.sleep(18)
            answers["end"] = capture("after")
        finally:
            (out / "answers.json").write_text(json.dumps(answers), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layout", choices=PROFILES, required=True)
    parser.add_argument("--size", type=int, default=8)
    parser.add_argument("--width", type=int, default=3)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", action="store_true",
                        help="verify saved responses, metrics and graph evidence without new requests")
    args = parser.parse_args()
    params = (args.model, args.layout, args.size, args.width)
    if not args.replay:
        engines = check_layout(args.server_log.read_text(encoding="utf-8", errors="replace"), *params)
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        measure(f"http://127.0.0.1:{args.port}", args.server_log, args.out, args.model, engines)
    log = args.server_log.read_text(encoding="utf-8", errors="replace")
    report = verify(log, args.out, *params)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
