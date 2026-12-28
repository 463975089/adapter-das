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


def image_url(rgb):
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data)))

    header = struct.pack(">2I5B", 224, 224, 8, 2, 0, 0, 0)
    pixels = (b"\0" + bytes(rgb) * 224) * 224
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
           + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def probe(model, post):
    rows = {}
    for color, rgb in COLORS.items():
        content = [{"type": "image_url", "image_url": {"url": image_url(rgb)}},
                   {"type": "text", "text": PROMPT}]
        reply = post(dict(model=model, messages=[dict(role="user", content=content)],
                          temperature=0, max_tokens=1024))
        choice, = reply["choices"]
        answer = choice["message"].get("content")
        tokens = reply["usage"]["prompt_tokens"]
        rows[color] = {
            "passed": (reply["model"] == model and choice["finish_reason"] == "stop"
                       and isinstance(answer, str) and answer.strip().lower().rstrip(".") == color
                       and type(tokens) is int and tokens > 0),
            "prompt_tokens": tokens,
        }
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    def post(body):
        request = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/v1/chat/completions",
            data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=210) as response:
            return json.load(response)

    report = probe(args.model, post)
    print(json.dumps(report))
    return 0 if all(row["passed"] for row in report.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
