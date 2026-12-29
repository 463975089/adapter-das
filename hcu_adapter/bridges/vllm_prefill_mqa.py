# SPDX-License-Identifier: Apache-2.0
"""Public vLLM FP8 MQA prefill interface. No model or page-layout assumptions."""
from hcu_adapter.infra import hcu_config, hcu_env
from hcu_adapter.infra.kill_switch import op_disabled

OP = "vllm_prefill_mqa_logits"


def get_prefill_mqa_backend():
    """Return the requested policy. Device and input checks still apply per call."""
    if not hcu_env.vllm_custom_ops_allowed() or op_disabled(OP):
        return "core"
    return hcu_config.load()["ops"].get(OP, "core")


def fp8_mqa_logits(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, *,
                   fallback=None, head_scores_bytes=16 * 1024 * 1024):
    """Score gathered keys using Core's five positional arguments.

    q is [M,H,D], kv is (keys[N,D], FP32 scales[N] or [N,1]), weights
    is FP32 [M,H]. The two int32 [M] boundaries refer to absolute key
    positions. The result is FP32 [M,N] with -inf outside [ks, ke).
    The default Core reference limits each intermediate [H,M,N] allocation
    to head_scores_bytes (at least one row). A caller that already manages
    memory may supply an equivalent five-argument fallback.
    """
    if get_prefill_mqa_backend() == "deepgemm":
        from hcu_adapter.features.dsa.deepgemm_mqa import try_prefill

        result = try_prefill(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke)
        if result is not None:
            return result
    if fallback is not None:
        return fallback(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke)

    import torch
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import fp8_mqa_logits_torch

    columns = kv[0].shape[0]
    chunk = max(1, head_scores_bytes // max(1, q.shape[1] * columns * 4))
    if q.shape[0] <= chunk:
        return fp8_mqa_logits_torch(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke)
    logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
    for start in range(0, q.shape[0], chunk):
        rows = slice(start, start + chunk)
        logits[rows].copy_(fp8_mqa_logits_torch(
            q[rows], kv, weights[rows], cu_seqlen_ks[rows], cu_seqlen_ke[rows],
        ))
    return logits
