# SPDX-License-Identifier: Apache-2.0
"""Exercise the effective vLLM context boundary on one local serving endpoint."""

import argparse
from http.client import HTTPConnection, HTTPException
import json
import secrets

from tools.vllm_prefix_probe import _token_ids


def _http(port, path, payload):
    conn = HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        data = None if payload is None else json.dumps(payload)
        conn.request("GET" if data is None else "POST", path, data, {"Content-Type": "application/json"})
        response = conn.getresponse()
        return response.status, json.load(response)
    except HTTPException as exc:
        raise ValueError("invalid HTTP response in context boundary check") from exc
    finally:
        conn.close()


def _ids(reply, length):
    usage = reply.get("usage")
    keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    if (not isinstance(usage, dict) or any(type(usage.get(k)) is not int for k in keys)
            or tuple(usage[k] for k in keys) != (length - 1, 1, length)):
        raise ValueError("wrong token usage at context boundary")
    choices = reply.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("expected one completion at context boundary")
    choice = choices[0]
    tokens = choice.get("token_ids")
    if choice.get("finish_reason") != "length" or not _token_ids(tokens) or len(tokens) != 1:
        raise ValueError("expected one generated token at context boundary")
    return choice.get("prompt_token_ids")


def measure(model, length, send):
    """Check the exact-fit request and one additional input token with no truncation."""
    if type(length) is not int or length < 2:
        raise ValueError("expected a positive resolved context with room for generation")
    status, models = send("/v1/models", None)
    rows = models.get("data") if isinstance(models, dict) else None
    if status != 200 or not isinstance(rows, list):
        raise ValueError("missing served model metadata")
    limits = [m.get("max_model_len") for m in rows if isinstance(m, dict) and m.get("id") == model]
    if len(limits) != 1 or type(limits[0]) is not int or limits[0] != length:
        raise ValueError("requested length differs from unique served context")
    # Use the served tokenizer, including when the served name is an alias.
    # Repeat valid IDs to measure capacity independently of chat template overhead.
    seed = "".join(f"Entry {i} has been checked.\n" for i in range(256))
    status, encoded = send("/tokenize", dict(model=model, prompt=seed, add_special_tokens=False))
    ids = encoded.get("tokens") if isinstance(encoded, dict) else None
    if status != 200 or not _token_ids(ids):
        raise ValueError("missing tokenizer IDs for context boundary")
    prompt = (ids * ((length + len(ids) - 1) // len(ids)))[:length]
    params = dict(model=model, temperature=0, max_tokens=1, ignore_eos=True,
                  add_special_tokens=False, return_token_ids=True)
    status, reply = send("/v1/completions", dict(params, prompt=prompt[:-1], cache_salt=secrets.token_hex(32)))
    if status != 200 or not isinstance(reply, dict) or "error" in reply or reply.get("model") != model:
        raise ValueError("exact-fit request failed or returned a different model")
    echoed = _ids(reply, length)
    if not _token_ids(echoed) or echoed != prompt[:-1]:
        raise ValueError("served context was changed or truncated")
    status, rejected = send("/v1/completions", dict(params, prompt=prompt, cache_salt=secrets.token_hex(32)))
    error = rejected.get("error") if isinstance(rejected, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    if status != 400 or not isinstance(message, str) or "choices" in rejected:
        raise ValueError("expected a context budget rejection on one-token overflow")
    # Python validates the remaining generation budget in SamplingParams.
    # Rust rejects the full prompt earlier in the text frontend.
    full = (f"This model's maximum context length is {length} tokens. However, your "
            f"prompt fills it with {length} input tokens, leaving no room for output tokens.")
    if message.startswith("max_tokens must be at least 1, got 0."):
        reason = "zero_output_budget"
    elif error.get("param") == "input_tokens" and message.startswith(full):
        reason = "prompt_fills_context"
    else:
        raise ValueError("expected a context budget rejection on one-token overflow")
    return dict(verdict="PASS", model=model, prompt_tokens=length - 1, completion_tokens=1, total_tokens=length,
                prompt_ids_verified=True, overflow_status=status, overflow_prompt_tokens=length,
                overflow_reason=reason)


def verify_receipt(record):
    """Bind each auto-fit probe to its own server alias and post-capture limit."""
    command = record.get("command")
    info = record.get("context_length")
    receipt = record.get("context_limit")
    if (not isinstance(command, list) or not isinstance(info, dict) or not isinstance(receipt, dict)
            or record.get("gates", {}).get("context-limit") != "PASS"
            or type(info.get("requested")) is not int or info["requested"] != -1):
        raise ValueError("missing auto-fit context evidence")
    length = info.get("served")
    if (record.get("served_model_name") != receipt.get("model")
            or not isinstance(info.get("decisions"), list) or not info["decisions"]):
        raise ValueError("missing server identity or auto-fit decisions")
    for option, expected in (("--served-model-name", receipt.get("model")), ("--max-model-len", "-1")):
        if (not isinstance(expected, str) or not expected or command.count(option) != 1
                or command[-1] == option or command[command.index(option) + 1] != expected):
            raise ValueError("context probe does not match the launch")
    if (type(length) is not int or length < 2 or receipt.get("verdict") != "PASS"
            or receipt.get("overflow_reason") not in ("zero_output_budget", "prompt_fills_context")
            or receipt.get("prompt_ids_verified") is not True):
        raise ValueError("missing exact context boundary verification")
    counts = dict(prompt_tokens=length - 1, completion_tokens=1, total_tokens=length,
                  overflow_status=400, overflow_prompt_tokens=length)
    if any(type(receipt.get(k)) is not int or receipt[k] != value for k, value in counts.items()):
        raise ValueError("context receipt differs from the effective length")


def run(model, port, length):
    if not 0 < port < 65536:
        raise ValueError("invalid port")
    return measure(model, length, lambda path, payload: _http(port, path, payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--limit", required=True, type=int, help="expected served token limit after auto-fit")
    args = parser.parse_args()
    print(json.dumps(run(args.model, args.port, args.limit)))
