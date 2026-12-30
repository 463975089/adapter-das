# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Restore the output width for empty vLLM 0.36 linear batches."""
from functools import lru_cache, wraps
from importlib import import_module

from hcu_adapter.infra import hcu_env
from hcu_adapter.infra.kill_switch import op_disabled


@lru_cache(maxsize=4)
def _needs_empty_width_fix(native):
    """Probe once per Core implementation. Never cache policy or layer instances."""
    # Prefer upstream when the wheel already handles zero tokens. No device
    # allocation and no exception handling around the user's actual kernel.
    import torch
    try:
        native(lambda flat: flat, torch.empty((2, 0, 2), device="meta"))
    except RuntimeError as exc:
        if "0 elements" not in str(exc) or "ambiguous" not in str(exc):
            raise
        return True
    return False


def patch_target(linear=None):
    """Share admission between the startup bridge and the local INT8 fallback."""
    if not hcu_env.vllm_custom_ops_allowed() or op_disabled("vllm_empty_linear"):
        return None
    if linear is None:
        try:
            linear = import_module("vllm.model_executor.layers.linear")
        except ModuleNotFoundError as exc:
            if exc.name and "vllm.model_executor.layers.linear".startswith(exc.name):
                return None
            raise
    native = getattr(linear, "apply_flattened", None)
    if native is None or getattr(native, "_hcu_empty_linear", False):
        return None
    return linear if _needs_empty_width_fix(native) else None


def install():
    linear = patch_target()
    if linear is None:
        return False

    native = linear.apply_flattened
    quantized = linear.QuantizedActivation

    @wraps(native)
    def apply_flattened(fn, x):
        packed = isinstance(x, quantized)
        shape = x.orig_shape if packed else x.shape
        if (len(shape) > 2 and shape[-1] > 0 and 0 in shape[:-1]
                and (packed or x.is_contiguous())):
            flat = x.flatten() if packed else x.view(0, shape[-1])
            out = fn(flat)
            return out.view(*shape[:-1], out.shape[-1])
        return native(fn, x)

    apply_flattened._hcu_empty_linear = True
    linear.apply_flattened = apply_flattened
    return True
