# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Fail once on a wrong host image before expanding the device matrix."""

from importlib import metadata, util
import json
from pathlib import Path

from packaging.version import Version


def verify(target):
    try:
        dist = metadata.distribution("vllm")
    except metadata.PackageNotFoundError:
        raise SystemExit(f"Missing vLLM Core {target}. Check the selected vLLM Daily image.") from None
    if Version(dist.version).public != target:
        raise SystemExit(f"Wrong vLLM Core {dist.version}, expected {target}")
    spec = util.find_spec("vllm")
    root = Path(dist.locate_file("vllm")).resolve()
    if not spec or not spec.origin or Path(spec.origin).resolve() != root / "__init__.py":
        raise SystemExit("vLLM import does not resolve to the installed Core wheel")
    print(f"vLLM Core {dist.version} at {root}")


if __name__ == "__main__":
    card = json.loads(Path(__file__).with_name("line_card.json").read_text(encoding="utf-8"))
    verify(card["targets"]["vllm"]["version"])
