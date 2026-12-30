# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Fail once on a wrong host image before expanding the device matrix."""

import argparse
from importlib import metadata, util
import json
import os
from pathlib import Path
import re


def daily_image(registry, target):
    repository, version = target["image_repository"], target["version"]
    if not (re.fullmatch(r"[A-Za-z0-9.-]+(?::[0-9]+)?", registry)
            and re.fullmatch(r"(?:[a-z0-9][a-z0-9_.-]*/)+vllm", repository)
            and re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version)):
        raise ValueError("Check HARBOR_SITE and the vLLM image settings in ci/line_card.json")
    return f"{registry}/{repository}:{version}-latest"


def verify(target):
    from packaging.version import Version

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
    target = card["targets"]["vllm"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", action="store_true", help="Print the published vLLM Daily image")
    if parser.parse_args().image:
        print(daily_image(os.environ.get("HARBOR_SITE", ""), target))
    else:
        verify(target["version"])
