# SPDX-License-Identifier: Apache-2.0
"""Model-independent contract for public non-paged MQA selection."""
import sys
from types import SimpleNamespace as NS

import pytest

from hcu_adapter.bridges import vllm_prefill_mqa as api
from hcu_adapter._base import Missing
from hcu_adapter.features.dsa import deepgemm_mqa as native


@pytest.fixture
def select(monkeypatch):
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    ops = {}
    monkeypatch.setitem(api.hcu_config.load(), "ops", ops)
    return ops


def test_catalog_has_independent_paged_and_prefill_controls():
    ops, _ = api.hcu_config._validate(
        {"version": 1, "ops": {api.OP: "deepgemm", "vllm_paged_mqa_logits": "triton"}},
        "fixture.json")
    assert ops[api.OP] == "deepgemm"
    assert ops["vllm_paged_mqa_logits"] == "triton"


@pytest.mark.parametrize("case", ["default", "core", "master", "disabled", "unsupported", "absent"])
def test_preserve_original_scorer(monkeypatch, select, case):
    if case != "default":
        select[api.OP] = "core" if case == "core" else "deepgemm"
    if case == "master":
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    if case == "disabled":
        monkeypatch.setenv("HCU_DISABLE_OPS", api.OP)

    def admission(*args):
        assert case in ("unsupported", "absent")
        return case == "absent"

    monkeypatch.setattr(native, "_supported", admission)
    monkeypatch.setattr(native, "_provider", lambda: None)
    inputs = (object(), (object(), object()), object(), object(), object())
    assert api.fp8_mqa_logits(*inputs, fallback=lambda *args: args) == inputs


def test_public_five_arguments_and_runtime_errors(monkeypatch, select):
    select[api.OP] = "deepgemm"
    inputs = (object(), (object(), object()), object(), object(), object())
    monkeypatch.setattr(native, "try_prefill", lambda *args: args)
    assert api.fp8_mqa_logits(*inputs) == inputs

    def broken(*args):
        raise RuntimeError("scorer failed")

    monkeypatch.setattr(native, "try_prefill", broken)
    with pytest.raises(RuntimeError, match="scorer failed"):
        api.fp8_mqa_logits(*inputs, fallback=lambda *args: pytest.fail("hidden error"))


@pytest.mark.parametrize("module", [
    NS(), NS(mqa_logits=NS()), NS(mqa_logits=lambda q: q),
    NS(mqa_logits=Missing("mqa_logits", "deepgemm")),
    NS(mqa_logits=lambda *args, **kwargs: None),
])
def test_incompatible_wheel_is_not_a_provider(monkeypatch, module):
    monkeypatch.setitem(sys.modules, "deepgemm", module)
    assert native._provider.__wrapped__() is None
