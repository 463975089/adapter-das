# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Gates-lane runner for the fresh_process test class (W4-2, 2026-11-19).

These tests spawn fresh interpreters or torch.distributed workers
(23-53s each, ~370s serial). They used to run inside the L1 kernels
segment where their interpreter-startup cost was pure serial wall time;
the gate now runs them HERE as one more concurrent lane -- spawn
semantics are unchanged, only the scheduling moved. Exit code is
pytest's, which the gate harness already understands.
"""

import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _vllm_host_exclusions():
    """vLLM-host modules/tests stay with the vLLM lane (see the manifest).

    Without them a module-level vllm import the image's vllm cannot satisfy
    fails collection, and a collection error fails this whole lane before
    tests/adapter/conftest.py gets a chance to skip the file.
    """
    manifest = os.path.join(
        ROOT, "tests", "manifests", "sglang_lane_vllm_host_exclusions.txt"
    )
    args = []
    if not os.path.isfile(manifest):
        return args
    with open(manifest, encoding="utf-8") as handle:
        for line in handle:
            entry = line.split("#", 1)[0].strip()
            if not entry:
                continue
            kind, _, target = entry.partition(" ")
            target = target.strip()
            if kind == "ignore":
                args.append("--ignore=%s" % target)
            elif kind == "deselect":
                args += ["--deselect", target]
    return args


rc = subprocess.call(
    [
        sys.executable,
        "-m",
        "pytest",
        "tests/kernels",
        "tests/adapter",
        "-m",
        "fresh_process",
        "-q",
        "--no-header",
        "--tb=short",
        *_vllm_host_exclusions(),
    ],
    cwd=ROOT,
)
print("fresh_process lane rc=%d" % rc)
sys.exit(rc)
