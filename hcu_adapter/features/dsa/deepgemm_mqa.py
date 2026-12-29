# SPDX-License-Identifier: Apache-2.0
"""Shared, non-paged FP8 index scores for Core's absolute-column interface."""
from functools import lru_cache


@lru_cache(maxsize=1)
def _provider():
    # DTK exposes mqa_logits, not the deep_gemm compatibility shim. Older
    # packages can have only a paged scorer, with a different cache ABI.
    try:
        from deepgemm import mqa_logits
    except ImportError:
        return None
    from hcu_adapter._base import Missing

    if isinstance(mqa_logits, Missing) or not callable(mqa_logits):
        return None
    from inspect import signature

    try:
        abi = signature(mqa_logits)
        if "max_seqlen_k" not in abi.parameters:
            return None
        abi.bind(None, None, None, None, None, max_seqlen_k=1)
    except (TypeError, ValueError):
        return None
    return mqa_logits


@lru_cache(maxsize=1)
def _record_dispatch():
    import logging

    from hcu_adapter.bridges.vllm_prefill_mqa import OP
    from hcu_adapter.infra import registry

    registry.register(op=OP, impl="deepgemm", target="deepgemm.mqa_logits",
                      mechanism=registry.MECH_SEAM, source=__name__)
    logging.getLogger("vllm.hcu").info("HCU MQA prefill executed deepgemm.mqa_logits")


def _supported(q, k, scale, weights, starts, ends):
    import torch

    if (not isinstance(q, torch.Tensor) or not q.is_cuda or q.ndim != 3
            or q.dtype != torch.float8_e4m3fn or q.shape[1] not in (32, 64)
            or q.shape[2] != 128 or not q.shape[0] or not q.is_contiguous()):
        return False
    if not all(isinstance(x, torch.Tensor) and x.device == q.device
               for x in (k, scale, weights, starts, ends)):
        return False
    m, h, d = q.shape
    return (
        k.ndim == 2 and k.shape[1] == d and k.shape[0] > 0 and k.dtype == q.dtype
        and k.is_contiguous() and scale.dtype == torch.float32
        and scale.shape in ((k.shape[0],), (k.shape[0], 1)) and scale.is_contiguous()
        and weights.shape == (m, h) and weights.dtype == torch.float32
        and weights.stride(1) == 1 and weights.stride(0) >= h
        and all(x.shape == (m,) and x.dtype == torch.int32 and x.is_contiguous()
                for x in (starts, ends))
        and torch.version.hip is not None
        and torch.cuda.get_device_properties(q.device).gcnArchName.split(":")[0] == "gfx938"
    )


def try_prefill(q, kv, weights, starts, ends):
    """Decline unsupported inputs before launch. Never swallow a kernel failure."""
    if not _supported(q, *kv, weights, starts, ends):
        return None
    score = _provider()
    if score is None:
        return None

    import torch
    from .deepgemm_mqa_triton import restore_columns

    keys, scales = kv
    m, n = q.shape[0], keys.shape[0]
    result = torch.empty((m, n), device=q.device, dtype=torch.float32)
    # Bound the extra, row-padded FP32 allocation independently of the full
    # score matrix. Never extract sequence bounds to the host during replay.
    rows = max(1, (16 * 1024 * 1024) // (4 * ((n + 255) // 256 * 256)))
    with torch.cuda.device(q.device):
        for first in range(0, m, rows):
            part = slice(first, first + rows)
            logits = score(q[part], (keys, scales.view(-1)), weights[part],
                           starts[part], ends[part], max_seqlen_k=n)
            if (logits.shape != result[part].shape or logits.dtype != torch.float32
                    or logits.device != q.device or logits.stride(1) != 1
                    or logits.stride(0) < n):
                raise RuntimeError("unexpected DeepGEMM non-paged MQA output")
            restore_columns(logits, starts[part], ends[part], result[part])
            del logits
    _record_dispatch()
    return result
