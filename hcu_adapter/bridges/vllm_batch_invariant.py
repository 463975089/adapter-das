# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Keep vLLM 0.36 batch-invariant GEMM inside the HCU shared memory budget."""

from functools import wraps
import os
import sys

from hcu_adapter.infra import hcu_env
from hcu_adapter.infra.kill_switch import op_disabled


def prepare_flash_attention():
    """DTK snapshots this flag on import, including indirect imports from MLA."""
    from vllm import envs

    if (getattr(envs, "VLLM_BATCH_INVARIANT", False)
            and hcu_env.vllm_custom_ops_allowed()
            and not op_disabled("vllm_batch_invariant")
            and "flash_attn.flash_attn_interface" not in sys.modules):
        os.environ.setdefault("FA_BATCH_INVARIANCE_ENABLE", "1")


def install():
    """Keep Core's own GEMM launchable even when optional HCU ops are off."""
    from vllm import envs

    # The stock 3-stage tile can exceed 64 KiB during worker initialization.
    # Keep the launch guard separate from the optional FA policy.
    if (not getattr(envs, "VLLM_BATCH_INVARIANT", False)
            or op_disabled("vllm_batch_invariant")):
        return False

    from .vllm import detect_hcu

    if not detect_hcu().detected:
        return False

    import torch
    from vllm.model_executor.determinism import batch_invariant

    select = getattr(batch_invariant, "_get_matmul_config", None)
    if (not callable(select) or getattr(select, "_hcu_stages", False)
            or not callable(getattr(batch_invariant, "get_max_shared_memory_bytes", None))):
        return False

    # Core caches this per-device property. Dynamo otherwise traces through
    # that cache into a native op returning an int, breaking fullgraph capture.
    # Defer the lookup until first use so registration cannot initialize HCU.
    @torch.compiler.assume_constant_result
    def shared_memory_limit():
        return batch_invariant.get_max_shared_memory_bytes()

    @wraps(select)
    def choose(M, N, K, dtype, default):
        config = select(M, N, K, dtype, default)
        # Preserve upstream tuning, tile geometry and K reduction order.
        if (config is not default or config.get("BLOCK_SIZE_M") != 128
                or config.get("BLOCK_SIZE_N") != 128 or config.get("num_stages") != 3):
            return config
        if dtype in (torch.bfloat16, torch.float16) and config.get("BLOCK_SIZE_K") == 64:
            stages = 2
        elif dtype == torch.float32 and config.get("BLOCK_SIZE_K") == 32:
            # Two stages still allocate 96 KiB on gfx936. Core already
            # selects a different, smaller tile for the N=1 case.
            stages = 1
        else:
            return config
        if 0 < shared_memory_limit() <= 64 * 1024:
            return dict(config, num_stages=stages)
        return config

    choose._hcu_stages = True
    batch_invariant._get_matmul_config = choose
    return True
