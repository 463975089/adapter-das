# SPDX-License-Identifier: Apache-2.0
"""Compare serial and concurrent chat outputs. No generated text in the report."""

import argparse
import hashlib
import http.client
import json
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def request(port, timeout, body):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        client.request("POST", "/v1/chat/completions", json.dumps(body),
                       {"Content-Type": "application/json"})
        response = client.getresponse()
        if response.status != 200:
            return response.status
        return json.loads(response.read())
    finally:
        client.close()


def sample(send, body, slot):
    row = {"wave": slot[0], "index": slot[1], "start_ns": time.time_ns()}
    try:
        reply = send(dict(body, cache_salt=secrets.token_hex(32)))
        if type(reply) is int:
            row["error"] = f"HTTP {reply}"
            return row, []
        rid = reply["id"]
        if not isinstance(rid, str) or not rid.strip() or reply["model"] != body["model"]:
            raise ValueError
        row["receipt_sha256"] = digest(rid)
        choice, = reply["choices"]
        ids = choice["token_ids"]
        count = reply["usage"]["completion_tokens"]
        if (not isinstance(ids, list) or not ids or type(count) is not int
                or len(ids) != count or count > body["max_tokens"]
                or any(type(i) is not int or i < 0 for i in ids)):
            raise ValueError
        text = choice["message"].get("content")
        if text is None:
            text = ""
        if not isinstance(text, str):
            raise ValueError
        finish = choice["finish_reason"]
        row.update(tokens=count, tokens_sha256=digest(json.dumps(ids)),
                   answer_sha256=digest(text), fences=text.count("```"),
                   stopped=finish == "stop", nonempty=bool(text.strip()))
        return row, ids
    except Exception as exc:
        # Do not echo response bodies, parser messages, or request data.
        row["error"] = type(exc).__name__
        return row, []
    finally:
        row["end_ns"] = time.time_ns()


def replay(send, body, concurrency, rounds):
    rows = []
    seen = set()
    variants = set()
    first = None
    reference = None
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for wave in range(rounds + 1):
            slots = [(wave, i) for i in range(concurrency if wave else 1)]
            for row, ids in pool.map(lambda slot: sample(send, body, slot), slots):
                rows.append(row)
                rid = row.get("receipt_sha256")
                if rid and rid in seen:
                    row["error"] = "duplicate_receipt"
                if rid:
                    seen.add(rid)
                if row.get("error"):
                    continue
                variants.add((row["tokens_sha256"], row["answer_sha256"]))
                if reference is None:
                    reference = ids
                else:
                    for pos, (a, b) in enumerate(zip_longest(reference, ids), 1):
                        if a != b:
                            first = min(first or pos, pos)
                            break
    errors = sum("error" in row for row in rows)
    incomplete = sum(not (row["stopped"] and row["nonempty"])
                     for row in rows if "error" not in row)
    return dict(requests=rows, errors=errors, incomplete=incomplete,
                variants=len(variants), first_token_difference_1based=first,
                odd_fences=sum(row.get("fences", 0) % 2 for row in rows),
                identical_complete=not errors and not incomplete and len(variants) == 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--thinking", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.concurrency <= 64:
        parser.error("expected port 1..65535 and concurrency 1..64")
    if min(args.max_tokens, args.timeout, args.rounds) < 1:
        parser.error("max-tokens, timeout and rounds must be positive")
    prompt = args.prompt_file.read_text(encoding="utf-8")
    if not prompt.strip():
        parser.error("empty prompt")
    body = dict(model=args.model, messages=[dict(role="user", content=prompt)],
                temperature=0, max_tokens=args.max_tokens, return_token_ids=True)
    if args.thinking:
        body["chat_template_kwargs"] = {"enable_thinking": True}
    result = replay(lambda data: request(args.port, args.timeout, data),
                    body, args.concurrency, args.rounds)
    result.update(port=args.port, model=args.model, prompt_sha256=digest(prompt),
                  concurrency=args.concurrency, rounds=args.rounds, max_tokens=args.max_tokens,
                  thinking="enabled" if args.thinking else "default")
    print(json.dumps(result, sort_keys=True))
    return 0 if result["identical_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
