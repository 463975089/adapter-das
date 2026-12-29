# SPDX-License-Identifier: Apache-2.0
"""Match an L2 summary to the requested cases, frontend and reserved devices."""

from tools.vllm_model_suite import DEFAULT_MANIFEST, GATES, load_models


def check_summary(report, request, devices):
    """A successful process must also have produced the requested evidence."""
    selected = request.split()
    if devices:
        model, _, mode = request.strip().partition(":")
        selected = [model]
    if (not selected or report.get("verdict") != "PASS"
            or report.get("items") != dict.fromkeys(selected, "PASS")
            or set(report.get("models", {})) != set(selected)):
        return False
    for gates in report["models"].values():
        if not set(GATES).issubset(gates) or any(v != "PASS" for v in gates.values()):
            return False
    if not devices:
        return True

    cases = load_models(DEFAULT_MANIFEST.with_name("vllm_qwen_mtp_v036.json"))
    case = next((c for c in cases if c["id"] == model), None)
    if case is None or mode not in ("", "graphs", "rust", "frontends"):
        return False
    gates = report["models"][model]
    required = {gate for option, gate in (("mtp", "MTP"), ("tool_probe", "tools"),
                                         ("verify_prefix_cache", "prefix-cache"),
                                         ("verify_sampling", "sampling")) if case.get(option)}
    if case.get("enable_mamba_shared_prefix_checkpoint"):
        required.add("prefix-extension")
        if "prefix_match_unit" in case:
            required.update(("prefix-boundaries", "prefix-suffixes"))
    if mode == "frontends":
        arms = {"python", "rust"}
    else:
        arms = {"eager", "default"}
        if (report.get("graph_frontend") != ("rust" if mode == "rust" else "python")
                or report.get("probe_logprobs") is not True):
            return False
        required.update(("G5-graph", "probe-logprobs"))
    placement = report.get("placements", {}).get(model, {})
    reserved = [int(device) for device in devices.split(",")]
    return (len(reserved) == case["tp"] and required.issubset(gates) and set(placement) == arms
            and all(arm.get("devices") == reserved for arm in placement.values()))
