# SPDX-License-Identifier: Apache-2.0
"""DTK DeepGEMM non-MX paged MQA for row-major FP8 keys and page-tail scales."""
from functools import lru_cache
from inspect import signature


@lru_cache(maxsize=1)
def _provider():
    # This is a different interface from the legacy signed-input-unsafe
    # paged_mqa_logits. Never substitute the latter by name.
    try:
        from deepgemm import fp8_fp4_paged_mqa_logits as score
        from deepgemm import get_paged_mqa_logits_metadata as plan
    except ImportError:
        return None
    from hcu_adapter._base import Missing

    if any(isinstance(fn, Missing) or not callable(fn) for fn in (plan, score)):
        return None
    try:
        signature(plan).bind(None, 64, 1)
        abi = signature(score)
        if "is_prefill" not in abi.parameters:
            return None
        abi.bind(None, None, None, None, None, None, 64, is_prefill=False)
    except (TypeError, ValueError):
        return None
    return plan, score


def _supported(query, cache, weights, table, width):
    import torch

    rows = query.shape[0]
    return (
        query.is_cuda and torch.version.hip is not None
        and 0 < rows <= 65535 and query.shape[2] in (32, 64)
        and 0 < width <= table.shape[1] * 64 and width % 64 == 0
        and rows * width < 1 << 31
        and cache.stride(0) >= 8448 and cache.stride(0) % 16 == 0
        and cache.data_ptr() % 16 == 0 and query.data_ptr() % 16 == 0
        and not query.requires_grad and not weights.requires_grad
        and torch.cuda.get_device_properties(query.device).gcnArchName.split(":")[0]
        in ("gfx936", "gfx938")
    )


def fp32_paged_mqa_logits(q, cache, weights, lengths, table, metadata,
                          max_model_len, indices=None):
    import torch
    from hcu_adapter.kernels import mla_attention_emu, vllm_paged_mqa_triton

    if q[1] is not None:
        raise NotImplementedError("HCU DeepGEMM paged MQA requires non-MX FP8")
    query = q[0]
    mla_attention_emu._validate_fp32_paged_mqa(query, cache, weights, lengths, table)
    provider = _provider() if _supported(query, cache, weights, table, max_model_len) else None
    if provider is None:
        return vllm_paged_mqa_triton.fp32_paged_mqa_logits(
            q, cache, weights, lengths, table, metadata, max_model_len, indices=indices,
        )

    from hcu_adapter.kernels._paged_mqa_mask_triton import owned_logits_mask

    plan, score = provider
    # For non-MX, table already has one row per query. "indices" is only
    # a scheduling hint, not a second lookup into this table.
    with torch.cuda.device(query.device):
        original = lengths.reshape(-1, 1).contiguous()
        safe = original.clamp(min=1, max=max_model_len)
        pages = torch.where(original > 0, table[:, :max_model_len // 64], 0).contiguous()
        units = torch.cuda.get_device_properties(query.device).multi_processor_count
        schedule = plan(safe, 64, units)
        scores = score((query.contiguous(), None), cache, weights.contiguous(),
                       safe, pages, schedule, max_model_len, is_prefill=False)
        if scores.shape != (query.shape[0], max_model_len) or scores.device != query.device:
            raise RuntimeError("unexpected DeepGEMM page64 MQA output")
        return owned_logits_mask(scores, original)
