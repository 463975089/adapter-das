# SPDX-License-Identifier: Apache-2.0
"""Verify MTP server layouts independently of accuracy and KV transfers."""
import argparse
import ast
import json
from pathlib import Path
import re

# Keep single-node reference profiles separate from disaggregated KV transfer.
PROFILES = {
    "tp": ("tensor_parallel_size", None, None),
    "pcp": ("prefill_context_parallel_size", "deepep_high_throughput", "DeepEPHT"),
    "dp": ("data_parallel_size", "deepep_low_latency", "DeepEPLL"),
    "ifb": ("data_parallel_size", "allgather_reducescatter", "AgRs"),
}
_MANAGER = re.compile(r"\bUsing (\w+) all2all manager\.")


def _startup(log, *, layerwise=False):
    entries = re.findall(r"\[startup\.py:\d+\] non-default args: (\{.*\})", log)
    if len(entries) != 1 or len(entries[0]) > 65536:
        raise ValueError("expected one vLLM 0.36 server startup")
    try:
        node = ast.parse(entries[0], mode="eval").body
        # Core logs a dataclass repr. Accept only literal keyword values in
        # the transfer field. Never import or execute a logged constructor.
        if layerwise and isinstance(node, ast.Dict):
            for index, (key, value) in enumerate(zip(node.keys, node.values)):
                if (ast.literal_eval(key) == "kv_transfer_config" and isinstance(value, ast.Call)
                        and isinstance(value.func, ast.Name) and value.func.id == "KVTransferConfig"
                        and not value.args and all(k.arg for k in value.keywords)):
                    node.values[index] = ast.Dict(
                        keys=[ast.Constant(k.arg) for k in value.keywords],
                        values=[k.value for k in value.keywords],
                    )
        for item in ast.walk(node):
            if isinstance(item, ast.Dict) and len({ast.literal_eval(k) for k in item.keys}) != len(item.keys):
                raise ValueError("duplicate field")
        args = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, RecursionError) as exc:
        raise ValueError("invalid vLLM startup arguments") from exc
    if not isinstance(args, dict):
        raise ValueError("expected a vLLM startup argument map")
    return args


def check_layout(log, model, layout, size, width):
    """Reject a different run, a mixed layout or a backend that did not initialize."""
    args = _startup(log)
    if args.get("kv_transfer_config"):
        raise ValueError("expected a single-node model without KV transfer")
    return _check_axes(log, args, model, layout, size, width)


def _check_axes(log, args, model, layout, size, width):
    axis, backend, manager = PROFILES[layout]
    if args.get("model") != model or args.get("nnodes", 1) != 1:
        raise ValueError("unexpected model or node count")
    axes = {entry[0] for entry in PROFILES.values()}
    axes.update(("pipeline_parallel_size", "decode_context_parallel_size"))
    if size < 2 or any(args.get(key, 1) != (size if key == axis else 1) for key in axes):
        raise ValueError("parallel sizes do not match the selected profile")
    if args.get("enable_expert_parallel", False) != bool(backend):
        raise ValueError("unexpected expert parallel setting")
    if backend:
        # Core omits default options from startup. Only the IFB reference
        # accepts auto, and it still needs the resolved communication manager.
        requested = args.get("all2all_backend", "auto")
        if requested != backend and not (layout == "ifb" and requested == "auto"):
            raise ValueError(f"unexpected all2all backend for {manager} manager")
        if set(_MANAGER.findall(log)) != {f"{manager}All2AllManager"}:
            raise ValueError(f"missing or conflicting {manager} manager")
    spec = args.get("speculative_config") or {}
    if (not isinstance(spec, dict) or width < 1 or spec.get("method") != "mtp"
            or spec.get("num_speculative_tokens") != width):
        raise ValueError("MTP configuration mismatch")
    if not args.get("cudagraph_metrics") or args.get("enforce_eager"):
        raise ValueError("graph dispatch metrics required")
    return size if axis == "data_parallel_size" else 1


def check_layerwise_startup(log, model, side, size, width, device):
    """Check one Mooncake endpoint. Live transport still requires the RDMA probe."""
    _layerwise_workers(log, model, side, size, width, device, require_rdma=False)
    return 1 if side == "prefill" else size


def _layerwise_workers(log, model, side, size, width, device, *, require_rdma):
    """Bind Mooncake registrations and optional RDMA records to the same ranks."""
    layout, role = {"prefill": ("pcp", "kv_producer"), "decode": ("dp", "kv_consumer")}[side]
    args = _startup(log, layerwise=True)
    _check_axes(log, args, model, layout, size, width)
    transfer = args.get("kv_transfer_config")
    if (not isinstance(transfer, dict) or transfer.get("kv_connector") != "MooncakeConnector"
            or transfer.get("kv_connector_module_path") is not None or transfer.get("kv_role") != role):
        raise ValueError("unexpected Mooncake connector or role")
    extra = transfer.get("kv_connector_extra_config")
    if (not isinstance(extra, dict) or extra.get("transfer_mode") != "layerwise"
            or not device or extra.get("device_name") != device):
        raise ValueError("unexpected Mooncake transfer mode or device")
    prefix = (r"\(Worker_(PCP|DP)(\d+)_EP(\d+) pid=([1-9]\d*)\)[^\n]*"
              r"\[mooncake_connector\.py:\d+\] ")
    workers = re.findall(prefix + "Initializing Mooncake Transfer Engine worker ", log)
    expected = {(layout.upper(), str(i), str(i)) for i in range(size)}
    if (len(workers) != size or {w[:3] for w in workers} != expected
            or len({w[3] for w in workers}) != size):
        raise ValueError("missing, duplicate or mismatched Mooncake rank")
    if require_rdma:
        rdma = re.findall(prefix + r"The Mooncake Transfer Engine is using rdma as its protocol\.", log)
        if (len(rdma) != log.count("The Mooncake Transfer Engine is using ")
                or sorted(workers) != sorted(rdma)):
            raise ValueError(f"missing or conflicting {side} Mooncake RDMA workers")
        # The model and draft may log capture separately on the same rank.
        captures = re.findall(
            r"\(Worker_(PCP|DP)(\d+)_EP(\d+) pid=([1-9]\d*)\)[^\n]*"
            r"\[model_runner\.py:\d+\] Graph capturing finished in ", log)
        if set(captures) != set(workers):
            raise ValueError(f"{side} graph capture does not match Mooncake workers")
    return {int(index): pid for _, index, _, pid in workers}


def resolve_graph_mode(before, after, layout, size):
    """A PCP request alone never lowers the graph requirement."""
    from tools.vllm_model_suite import _pcp_restriction

    if not before or not after.startswith(before):
        raise ValueError("parallel window requires an append-only server log")
    delta = after[len(before):]
    if re.search(r"\[startup\.py:\d+\] non-default args:", delta):
        raise ValueError("unexpected server startup in parallel window")
    manager = PROFILES[layout][2]
    if manager and set(_MANAGER.findall(delta)) - {f"{manager}All2AllManager"}:
        raise ValueError("conflicting all2all manager in parallel window")
    if layout == "pcp":
        if "Overriding cudagraph_mode to PIECEWISE." in delta:
            raise ValueError("late PCP graph override in parallel window")
        override = _pcp_restriction(after, ["--prefill-context-parallel-size", str(size)])
        if override is not None:
            if override["verdict"] != "PASS":
                raise ValueError("invalid Core PCP graph evidence")
            return override["resolved"], override
    return "FULL_AND_PIECEWISE", None


def main(argv=None):
    parser = argparse.ArgumentParser(description=check_layerwise_startup.__doc__)
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--before-log", type=Path,
                        help="Also verify this node's isolated 32-request log window")
    parser.add_argument("--model", required=True)
    parser.add_argument("--side", choices=("prefill", "decode"), required=True)
    parser.add_argument("--rdma-device", required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    cli = parser.parse_args(argv)
    end = cli.server_log.read_text(encoding="utf-8", errors="replace")
    if not cli.before_log:
        count = check_layerwise_startup(end, cli.model, cli.side, cli.size, cli.width, cli.rdma_device)
        print(json.dumps(dict(startup="PASS", side=cli.side, engines=count, workers=cli.size)))
        return 0
    from tools.vllm_evalscope import inspect_layerwise_endpoint

    start = cli.before_log.read_text(encoding="utf-8", errors="replace")
    result = inspect_layerwise_endpoint(start, end, model=cli.model, side=cli.side,
                                        size=cli.size, draft_width=cli.width, device=cli.rdma_device)
    print(json.dumps(dict(side=cli.side, **result)))
    return int(result["role_dispatch"] != "PASS" or result["graphs"]["verdict"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
