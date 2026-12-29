# SPDX-License-Identifier: Apache-2.0
"""Measure automatic prefix caching on one isolated local vLLM engine."""
import argparse
import hashlib
import json
import math
import secrets
import time
import urllib.request

from tools.vllm_mooncake_probe import _labels, request


def counters(text, model, rank):
    values = {}
    for line in text.splitlines():
        key, sep, rest = line.partition("{")
        if not sep or key not in ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"):
            continue
        raw, sep, number = rest.rpartition("}")
        if not sep:
            raise ValueError("malformed prefix metric")
        labels = _labels(raw)
        if labels.get("model_name") != model or labels.get("engine") != str(rank):
            continue
        value = float(number)
        if key in values or not math.isfinite(value) or value < 0 or not value.is_integer():
            raise ValueError("duplicate or invalid prefix metric")
        values[key] = int(value)
    if len(values) != 2:
        raise ValueError("missing per-engine prefix metrics")
    return values["vllm:prefix_cache_hits_total"], values["vllm:prefix_cache_queries_total"]


def _token_ids(tokens):
    return isinstance(tokens, list) and bool(tokens) and all(type(i) is int and i >= 0 for i in tokens)


def _reference(prompt, output):
    """Bind the synthetic cold input and its completion without retaining either."""
    encoded = json.dumps([prompt, output], separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def measure(fetch, generate, *, extend=None):
    """Compare identical requests, optionally after priming a shorter prompt."""
    report, _ = _measure(fetch, generate, extend)
    return report


def _measure(fetch, generate, extend, *, expected_prompts=None):
    """Keep the independent cold reference in memory, outside the CI report."""
    first, fresh = secrets.token_hex(16), secrets.token_hex(16)
    hits, outputs, lengths, prompts = [], [], [], []
    requests = [(generate, first), (generate, first), (generate, fresh)]
    if extend is not None:
        requests = [(generate, first), (extend, first), (extend, fresh), (extend, first)]
    for index, (send, salt) in enumerate(requests):
        h0, q0 = fetch()
        reply = send(salt)
        choices = reply.get("choices") if isinstance(reply, dict) else None
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError("expected one completion")
        choice = choices[0]
        ids = choice.get("token_ids")
        usage = reply.get("usage")
        size = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        if (choice.get("finish_reason") != "length" or not _token_ids(ids) or len(ids) != 8
                or type(size) is not int or size <= 0):
            raise ValueError("incomplete prefix probe or missing token IDs")
        echoed = choice.get("prompt_token_ids")
        if (not _token_ids(echoed) or size != len(echoed)
                or (expected_prompts is not None and echoed != expected_prompts[index])):
            raise ValueError("server did not confirm the exact prefix probe input")
        prompts.append(echoed)
        deadline = time.monotonic() + 15
        while True:
            h1, q1 = fetch()
            if h1 < h0 or q1 < q0:
                raise ValueError("prefix counters reset")
            if q1 > q0:
                break
            if time.monotonic() >= deadline:
                raise ValueError("no prefix query observed on requested engine")
            time.sleep(0.2)
        if q1 - q0 != size or h1 - h0 > size:
            raise ValueError("prefix counters do not match this request")
        hits.append(h1 - h0)
        outputs.append(ids)
        lengths.append(size)
    reference = _reference(prompts[2], outputs[2])
    if extend is not None:
        if not (lengths[0] < lengths[1] and prompts[1] == prompts[2] == prompts[3]):
            raise ValueError("expected a longer, stable continuation prompt")
        cold, warm, isolated, replay = hits
        # Cached generation can also overlap the next input. Never credit
        # tokens beyond the primer and its actual generated continuation.
        if (prompts[0] + outputs[0])[:warm] != prompts[1][:warm]:
            raise ValueError("reported prefix hit extends beyond common input tokens")
        stable = outputs[1] == outputs[2] == outputs[3]
        # Report the observed count rather than assuming a physical block size.
        ok = cold == isolated == 0 and warm > 0 and replay > 0 and stable
        result = dict(prompt_tokens=lengths[0], extended_tokens=lengths[1],
                      cold_reference_sha256=reference,
                      hits=hits, identical_token_ids=stable, verdict="PASS" if ok else "FAIL")
        if not stable:
            # Compare the same longer prompt only. Keep generated content out of CI reports.
            result["first_mismatch_1based"] = {
                name: next((i for i, (a, b) in enumerate(zip(outputs[left], outputs[right]), 1)
                            if a != b), None)
                for name, left, right in (("warm_isolated", 1, 2), ("warm_replay", 1, 3),
                                          ("isolated_replay", 2, 3))
            }
        return result, outputs[2]
    if not prompts[0] == prompts[1] == prompts[2]:
        raise ValueError("prefix prompt changed between runs")
    cold, warm, isolated = hits
    stable = outputs[0] == outputs[1] == outputs[2]
    result = dict(prompt_tokens=lengths[0], hits=hits, identical_token_ids=stable,
                  cold_reference_sha256=reference,
                  verdict="PASS" if cold == isolated == 0 and warm > 0 and stable else "FAIL")
    return result, outputs[2]


def _check_sweep(tokens, unit):
    if not _token_ids(tokens) or type(unit) is not int or unit < 10 or len(tokens) < 6 * unit:
        raise ValueError("need six match units with space for a partial unit and eight generated tokens")


def sweep(fetch, generate, tokens, unit):
    """Hold the continuation fixed while moving the cache boundary by one unit."""
    _check_sweep(tokens, unit)
    # Leave a partial unit after the boundary. Even the eight generated tokens
    # of the primer cannot fill this unit and leak into the expected hit count.
    midpoint = len(tokens) // (2 * unit) * unit
    rows, cold = [], []
    for boundary in (midpoint, midpoint + unit):
        primer = tokens[:boundary + min(unit // 2, unit - 9)]
        row, reference = _measure(fetch, lambda salt: generate(salt, primer),
                                  lambda salt: generate(salt, tokens),
                                  expected_prompts=(primer, tokens, tokens, tokens))
        row["expected_warm_hits"] = boundary
        _, warm, _, replay = row["hits"]
        if warm != boundary or replay < boundary or replay % unit:
            row["verdict"] = "FAIL"
        cold.append(reference)
        rows.append(row)
    stable = cold[0] == cold[1]
    passed = stable and all(row["verdict"] == "PASS" for row in rows)
    return dict(match_unit=unit, boundaries=rows, identical_cold_outputs=stable,
                cold_reference_sha256=rows[0]["cold_reference_sha256"] if stable else None,
                verdict="PASS" if passed else "FAIL")


def suffix_layout(size, unit):
    """Return the primer length, warm hit count and replay hit count."""
    # A replay must compute at least the last token. Even an aligned prompt
    # therefore has a non-empty suffix.
    replay = (size - 1) // unit * unit
    warm = replay // (2 * unit) * unit
    return warm + min(unit // 2, unit - 9), warm, replay


def sweep_suffixes(fetch, generate, tokens, tail, unit):
    """Hold both cache boundaries fixed and vary the uncached part of the replay."""
    _check_sweep(tokens, unit)
    primer_size, warm, replay = suffix_layout(len(tokens), unit)
    primer = tokens[:primer_size]
    if not _token_ids(tail) or len(tokens) + len(tail) < replay + unit:
        raise ValueError("insufficient tokenized input for the complete suffix sweep")
    source = tokens + tail
    rows = []
    for n in range(1, unit + 1):
        full = source[:replay + n]
        row, _ = _measure(fetch, lambda salt: generate(salt, primer),
                          lambda salt: generate(salt, full),
                          expected_prompts=(primer, full, full, full))
        row["suffix_tokens"] = n
        if row["hits"] != [0, warm, 0, replay]:
            row["verdict"] = "FAIL"
        rows.append(row)
    anchor = rows[len(tokens) - replay - 1]
    return dict(match_unit=unit, reference_tokens=len(tokens), suffixes=rows,
                cold_reference_sha256=anchor["cold_reference_sha256"],
                verdict="PASS" if all(r["verdict"] == "PASS" for r in rows) else "FAIL")


def run(model, port, rank=0, *, extend_prompt=False, sweep_match_unit=None, sweep_suffix_unit=None):
    if not 0 < port < 65536 or rank < 0:
        raise ValueError("invalid port or DP rank")
    if sum((extend_prompt, sweep_match_unit is not None, sweep_suffix_unit is not None)) > 1:
        raise ValueError("use separate runs for extension, boundary and suffix checks")
    base = f"http://127.0.0.1:{port}"
    prompt = ("Here is an archive of numbered entries.\n"
              + "".join(f"Entry {i} has been checked.\n" for i in range(420))
              + "Continue counting by ones: 1, 2, 3, 4, 5, 6, 7,")

    def generate(salt, text=prompt):
        data = dict(model=model, prompt=text, temperature=0, max_tokens=8,
                    ignore_eos=True, return_token_ids=True, cache_salt=salt)
        if isinstance(text, list):
            data["add_special_tokens"] = False
        req = urllib.request.Request(
            base + "/v1/completions", data=json.dumps(data).encode(),
            headers={"Content-Type": "application/json", "X-data-parallel-rank": str(rank)})
        with urllib.request.urlopen(req, timeout=180) as response:
            answer = json.load(response)
        if not isinstance(answer, dict) or answer.get("model") != model:
            raise ValueError("unexpected prefix probe model")
        return answer

    extended = prompt + " 8, 9, 10, 11, 12, 13, 14, 15,"

    def fetch():
        return counters(request(base + "/metrics"), model, rank)

    if sweep_match_unit is not None or sweep_suffix_unit is not None:
        encoded = json.loads(request(base + "/tokenize", dict(model=model, prompt=extended)))
        tokens = encoded.get("tokens") if isinstance(encoded, dict) else None
        if sweep_suffix_unit is not None:
            # Tokenize a separate tail without BOS. Never retokenize or modify
            # the input shared with the text and adjacent-boundary controls.
            _check_sweep(tokens, sweep_suffix_unit)
            tail_text = "".join(f" {i}," for i in range(16, 16 + sweep_suffix_unit))
            extra = json.loads(request(base + "/tokenize", dict(
                model=model, prompt=tail_text, add_special_tokens=False)))
            tail = extra.get("tokens") if isinstance(extra, dict) else None
            return sweep_suffixes(fetch, generate, tokens, tail, sweep_suffix_unit)
        return sweep(fetch, generate, tokens, sweep_match_unit)

    return measure(fetch, generate, extend=(lambda salt: generate(salt, extended)) if extend_prompt else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--rank", type=int, default=0)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--extend-prompt", action="store_true",
                       help="prime a shorter prompt before testing a continuation")
    modes.add_argument("--sweep-match-unit", type=int,
                       help="verify two adjacent cache boundaries with the same tokenized continuation")
    modes.add_argument("--sweep-suffix-unit", type=int,
                       help="check all replay suffix lengths from one token to the server match unit")
    args = parser.parse_args()
    report = run(args.model, args.port, args.rank, extend_prompt=args.extend_prompt,
                 sweep_match_unit=args.sweep_match_unit, sweep_suffix_unit=args.sweep_suffix_unit)
    print(json.dumps(report))
    raise SystemExit(0 if report["verdict"] == "PASS" else 1)
