# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""HCU vLLM 0.36 CLI defaults must preserve Core's request policy."""

import os
import sys
from types import SimpleNamespace

import pytest

from hcu_adapter.bridges import vllm as bridge


@pytest.mark.parametrize(
    "args,drain,custom,worker,expected",
    [
        (["serve", "model"], 0, "1", None, "90"),
        (["serve", "model"], 0, "1", "0", "0"),
        (["serve", "model"], 0, "1", "18", "18"),
        (["serve", "model"], 0, "1", "120", "120"),
        (["serve", "model"], 0, "0", None, None),
        (["serve", "model"], 15, "1", None, None),
        (["preload", "model"], 0, "1", None, None),
        ([], 0, "1", None, None),
    ],
)
def test_engine_cleanup_default(monkeypatch, args, drain, custom, worker, expected):
    key = "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"
    monkeypatch.setattr(sys, "argv", ["vllm", *args])
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", custom)
    # Use setenv first so monkeypatch also restores an initially absent key.
    monkeypatch.setenv(key, worker or "")
    if worker is None:
        monkeypatch.delenv(key)
    config = SimpleNamespace(shutdown_timeout=drain, parallel_config=SimpleNamespace())
    bridge._configure_036_defaults(config)
    bridge._configure_036_defaults(config)
    actual = os.environ.get(key)
    assert actual == expected
    assert config.shutdown_timeout == drain
