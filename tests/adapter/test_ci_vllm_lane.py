# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the real per-file pytest hook without requiring a GPU."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tools import cpu_contracts, vllm_lane


def test_device_inventory():
    doc = cpu_contracts.load()
    files = vllm_lane.device_files(doc)
    assert "tests/kernels/test_vllm_boltops_gemm.py" in files
    assert "tests/kernels/test_vllm_paged_mqa_mask.py" in files
    assert "tests/kernels/test_vllm_prefill_mqa_lightop.py" in files
    assert not set(files).intersection(doc["cpu"])
    assert vllm_lane.device_files({"gpu": {
        "tests/kernels/test_vllm_new.py": "needs HIP",
        "tests/kernels/test_other.py": "shared GPU",
        "tests/adapter/test_vllm_example.py": "host",
    }}) == ["tests/kernels/test_vllm_new.py"]


@pytest.mark.parametrize("body,counts,rc", [
    ("def test_a(): pass", (1, 0), 0),
    ("def test_a(): pytest.skip()", (0, 1), 0),
    ("def test_a(): pytest.xfail()", (0, 1), 0),
    ("@pytest.mark.xfail\ndef test_a(): pass", (0, 1), 0),
    ("def test_a(): pass\ndef test_b(): pytest.skip()", (1, 1), 0),
    ("", (0, 0), 5),
    ("def test_a(): assert False", (0, 1), 1),
])
def test_execution_counts(tmp_path, body, counts, rc):
    path = tmp_path / "test_probe.py"
    path.write_text("import pytest\n" + body + "\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tools.vllm_lane", "-q", str(path)],
        cwd=Path(__file__).resolve().parents[2],
        env=dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTEST_ADDOPTS="",
                 HCU_ADAPTER_HOST="none"),
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == rc, result.stdout + result.stderr
    assert "VLLM-RESULT passed=%d incomplete=%d" % counts in result.stdout


def test_host_lane_shards(tmp_path):
    """Run the actual shell loop, replacing only its Python probes and pytest."""
    root = Path(__file__).resolve().parents[2]
    lane = tmp_path / "ci/vllm_host_lane.sh"
    lane.parent.mkdir()
    source = (root / "ci/vllm_host_lane.sh").read_text()
    lane.write_bytes(source.replace("log_dir=/tmp", 'log_dir="$ROOT"').encode())
    files = ["tests/adapter/test_vllm_a.py", "tests/adapter/test_vllm_b.py",
             "tests/adapter/cases/vllm_c.py", "tests/adapter/test_model_mutation.py",
             "tests/kernels/test_vllm_d.py"]
    for name in files:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    probe = tmp_path / "python3"
    probe.write_bytes(b"""#!/bin/bash
case "$2" in
    tools.vllm_lane) echo tests/kernels/test_vllm_d.py ;;
    pytest)
        [[ "$HCU_ADAPTER_HOST" == vllm ]] || exit 1
        missing=0
        if [[ "$5" == tests/adapter/test_vllm_a.py ]]; then missing=1; fi
        echo "VLLM-RESULT passed=${FAKE_PASSED:-2} incomplete=$missing" ;;
    *) cat >/dev/null ;;
esac
""")
    probe.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("HCU_L1_SHARD_")}
    env.update(VLLM_TARGET_ROOT=".", VLLM_LANE_MODE="blocking")

    def run(arg="0", **extra):
        return subprocess.run(
            ["bash", "-c", 'export PATH="$PWD:$PATH"; bash ci/vllm_host_lane.sh "$1"', "lane", arg],
            cwd=tmp_path, env={**env, **extra}, capture_output=True, text=True, timeout=30,
        )

    default = run()
    assert default.returncode == 0 and "GREEN (5 files)" in default.stdout, default
    assert len(list(tmp_path.glob("l1_vllm_*.log"))) == len(files)
    env.update(HCU_L1_SHARD_COUNT="2", HCU_L1_SHARD_DIR="run")
    (tmp_path / "run").mkdir()
    for count, index in [("0", "0"), ("6", "0"), ("2", "2"), ("2", "-1"), ("2", "")]:
        assert run(HCU_L1_SHARD_COUNT=count, HCU_L1_SHARD_INDEX=index).returncode != 0

    def worker(index):
        return run(str(index), HCU_L1_SHARD_INDEX=str(index))

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(worker, [0, 1]))
    for index, result in enumerate(results):
        assert result.returncode == 0 and "GREEN" not in result.stdout, result
        folder = tmp_path / f"run/shard-{index}"
        actual = (folder / "results").read_text().splitlines()
        assert [line.split()[0] for line in actual] == files[index::2]
        assert len(list(folder.glob("l1_vllm_*.log"))) == len(actual)
    summary = run("--summary")
    assert summary.returncode == 0 and "GREEN (5 files) shards=2 passed=10 incomplete=1" in summary.stdout
    report = tmp_path / "run/shard-1/results"
    original = report.read_bytes()
    report.write_bytes(original.replace(files[1].encode(), files[0].encode()))
    assert run("--summary").returncode != 0
    report.unlink()
    assert run("--summary").returncode != 0
    report.write_bytes(original)
    assert worker(0).returncode != 0
    assert run("--summary").returncode != 0
    assert run(HCU_L1_SHARD_DIR=".", HCU_L1_SHARD_INDEX="0", FAKE_PASSED="0").returncode != 0
    assert not (tmp_path / "shard-0/results").exists()
