# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Check the selected release without importing vLLM or initializing a device."""

import json
from pathlib import Path
import re

LINE_CARD = Path(__file__).resolve().parents[1] / "ci" / "line_card.json"
PLUGIN = "hcu-vllm-das-plugin"


def check_versions(packages, *, require_plugin, target=None):
    """L1.5 replays an explicit manifest. Current release gates follow the line card."""
    if target is None:
        target = json.loads(LINE_CARD.read_text(encoding="utf-8"))["targets"]["vllm"]["version"]
    if not isinstance(target, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", target):
        raise ValueError("invalid target vLLM release")
    if not isinstance(packages, dict):
        raise ValueError("missing runtime package inventory")
    # Vendor wheels carry a PEP 440 local build label, e.g. +dtk2610.torch2130.
    pattern = re.compile(re.escape(target) + r"(?:\+[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*)?")
    for name in ("vllm", PLUGIN):
        if name == PLUGIN and not require_plugin and name not in packages:
            continue
        version = packages.get(name)
        if not isinstance(version, str) or not pattern.fullmatch(version):
            raise ValueError(f"unexpected {name} version, expected {target}")
