# SPDX-License-Identifier: Apache-2.0
"""Bind vLLM MTP measurements to the single-node layout at server startup."""
import ast
import re

# Keep single-node reference profiles separate from disaggregated KV transfer.
PROFILES = {
    "tp": ("tensor_parallel_size", None, None),
    "pcp": ("prefill_context_parallel_size", "deepep_high_throughput", "DeepEPHT"),
    "dp": ("data_parallel_size", "deepep_low_latency", "DeepEPLL"),
}


def check_layout(log, model, layout, size, width):
    """Reject a different run, a mixed layout or a backend that did not initialize."""
    entries = re.findall(r"\[startup\.py:\d+\] non-default args: (\{.*\})", log)
    if len(entries) != 1 or len(entries[0]) > 65536:
        raise ValueError("expected one vLLM 0.36 server startup")
    try:
        args = ast.literal_eval(entries[0])
    except (ValueError, SyntaxError) as exc:
        raise ValueError("invalid vLLM startup arguments") from exc
    if not isinstance(args, dict):
        raise ValueError("expected a vLLM startup argument map")
    axis, backend, manager = PROFILES[layout]
    if (args.get("model") != model or args.get("kv_transfer_config")
            or args.get("nnodes", 1) != 1):
        raise ValueError("expected a single-node model without KV transfer")
    axes = [entry[0] for entry in PROFILES.values()] + [
        "pipeline_parallel_size", "decode_context_parallel_size"]
    if size < 2 or any(args.get(key, 1) != (size if key == axis else 1) for key in axes):
        raise ValueError("parallel sizes do not match the selected profile")
    if args.get("enable_expert_parallel", False) != bool(backend):
        raise ValueError("unexpected expert parallel setting")
    if backend and (args.get("all2all_backend") != backend
                    or f"Using {manager}All2AllManager all2all manager." not in log):
        raise ValueError("missing requested DeepEP manager")
    spec = args.get("speculative_config") or {}
    if (not isinstance(spec, dict) or width < 1 or spec.get("method") != "mtp"
            or spec.get("num_speculative_tokens") != width):
        raise ValueError("MTP configuration mismatch")
    if not args.get("cudagraph_metrics") or args.get("enforce_eager"):
        raise ValueError("graph dispatch metrics required")
    return size if layout == "dp" else 1


def resolve_graph_mode(before, after, layout, size):
    """A PCP request alone never lowers the graph requirement."""
    from tools.vllm_model_suite import _pcp_restriction

    if not before or not after.startswith(before):
        raise ValueError("parallel window requires an append-only server log")
    delta = after[len(before):]
    if re.search(r"\[startup\.py:\d+\] non-default args:", delta):
        raise ValueError("unexpected server startup in parallel window")
    if layout == "pcp":
        if "Overriding cudagraph_mode to PIECEWISE." in delta:
            raise ValueError("late PCP graph override in parallel window")
        override = _pcp_restriction(after, ["--prefill-context-parallel-size", str(size)])
        if override is not None:
            if override["verdict"] != "PASS":
                raise ValueError("invalid Core PCP graph evidence")
            return override["resolved"], override
    return "FULL_AND_PIECEWISE", None
