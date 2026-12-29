# SPDX-License-Identifier: Apache-2.0
"""Control plane checks for explicit DeepGEMM page64 scoring."""
import sys
from types import SimpleNamespace as NS

import pytest

from hcu_adapter._base import Missing
from hcu_adapter.bridges import vllm_paged_mqa as api
from hcu_adapter.infra import registry
from hcu_adapter.kernels import vllm_paged_mqa_deepgemm as native


@pytest.mark.parametrize("mode", ["default", "enabled", "master_off", "op_off"])
def test_selection(monkeypatch, mode):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0" if mode == "master_off" else "1")
    monkeypatch.setenv("HCU_DISABLE_OPS", api.OP if mode == "op_off" else "")
    monkeypatch.setattr(registry, "_RECORDS", dict(registry._RECORDS))
    monkeypatch.setattr(registry, "_BOUND", dict(registry._BOUND))
    ops = {} if mode == "default" else {api.OP: "deepgemm"}
    monkeypatch.setitem(api.hcu_config.load(), "ops", ops)
    if mode == "op_off":
        with pytest.raises(NotImplementedError, match=api.OP):
            api.get_paged_mqa_provider()
        return
    meta, score = api.get_paged_mqa_provider()
    assert meta(None, 64, 80) is None
    assert score is {
        "master_off": api.triton_paged_mqa_logits,
        "default": api.aiter_paged_mqa_logits,
        "enabled": api.deepgemm_paged_mqa_logits,
    }[mode]


@pytest.mark.parametrize("case", ["missing", "legacy", "stub", "wrong_plan", "wrong_score", "supported"])
def test_dtk_api(monkeypatch, case):
    def plan(lengths, block, units):
        raise AssertionError("premature schedule")

    def score(q, cache, weights, lengths, pages, meta, width, *, is_prefill=False):
        raise AssertionError("premature launch")

    mod = NS(get_paged_mqa_logits_metadata=plan, fp8_fp4_paged_mqa_logits=score)
    if case == "missing":
        mod = None
    elif case == "legacy":
        mod = NS(paged_mqa_logits=score)
    elif case == "stub":
        mod.get_paged_mqa_logits_metadata = Missing("plan", "deepgemm")
    elif case == "wrong_plan":
        mod.get_paged_mqa_logits_metadata = lambda: None
    elif case == "wrong_score":
        mod.fp8_fp4_paged_mqa_logits = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "deepgemm", mod)
    expected = (plan, score) if case == "supported" else None
    assert native._provider.__wrapped__() == expected
