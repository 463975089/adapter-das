# SPDX-License-Identifier: Apache-2.0
"""Test image-conditioned chat on a running local vLLM service."""

import argparse
import base64
import json
import struct
import urllib.request
import zlib

COLORS = {"blue": (0, 0, 255), "red": (255, 0, 0), "green": (0, 255, 0)}
PROMPT = "What solid color fills this image? Reply with only one English word."


def image_url(rgb, size=224):
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data)))

    header = struct.pack(">2I5B", size, size, 8, 2, 0, 0, 0)
    pixels = (b"\0" + bytes(rgb) * size) * size
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
           + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def probe(model, post, size=224):
    rows = {}
    for color, rgb in COLORS.items():
        content = [{"type": "image_url", "image_url": {"url": image_url(rgb, size)}},
                   {"type": "text", "text": PROMPT}]
        reply = post(dict(model=model, messages=[dict(role="user", content=content)],
                          temperature=0, max_tokens=1024))
        choice, = reply["choices"]
        answer = choice["message"].get("content")
        # Limit diagnostics to a fixed vocabulary. Never log free-form output
        # or reasoning, even on a mismatch.
        label = answer.strip().lower().removesuffix(".") if isinstance(answer, str) else ""
        tokens = reply["usage"]["prompt_tokens"]
        rows[color] = {
            "passed": (reply["model"] == model and choice["finish_reason"] == "stop"
                       and label == color
                       and type(tokens) is int and tokens > 0),
            "observed": label if label in COLORS else "other",
            "prompt_tokens": tokens,
        }
    return rows


def check_sizes(model, post, sizes):
    results = {size: probe(model, post, size) for size in sizes}
    passed = all(row["passed"] for rows in results.values() for row in rows.values())
    return results, passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--sizes", nargs="+", type=int, choices=(224, 448), default=[224],
                        help="Square PNG edge lengths. Use 224 448 for the GLM regression.")
    args = parser.parse_args()

    def post(body):
        request = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/v1/chat/completions",
            data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=210) as response:
            return json.load(response)

    results, passed = check_sizes(args.model, post, args.sizes)
    # Retain the original JSON schema for single-resolution consumers.
    print(json.dumps(results if len(results) > 1 else results[args.sizes[0]]))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
