# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tools.hcu_ci_preflight import DeviceBusy, check_devices, check_groups, main, require_idle


TABLE = """HCU Temp AvgPwr Perf PwrCap VRAM% HCU% Dec% Enc% Mode
0 25.0C 158.0W manual 800.0W 89% 0.0% 0.0% 0.0% Normal
4 30.0C 158.0W manual 800.0W 0% 0.0% 0.0% 0.0% Normal
5 30.0C 158.0W manual 800.0W 4% 0.0% 0.0% 0.0% Normal
"""


def test_only_explicit_reserved_devices_are_checked():
    assert check_devices(TABLE, "4,5") == ["4", "5"]


def test_busy_preflight_waits_for_the_original_reservation(capsys):
    busy = SimpleNamespace(stdout=TABLE)
    idle = SimpleNamespace(stdout=TABLE.replace("89%", "0%"))
    with patch("sys.argv", ["preflight", "--devices", "0,4", "--wait-for-release"]), \
            patch("subprocess.run", side_effect=[busy, busy, idle]) as smi, patch("time.sleep") as sleep:
        main()
        assert smi.call_count == 3 and sleep.call_count == 2
        output = capsys.readouterr()
        assert "VRAM 89%" in output.err and "PASS (0,4)" in output.out


@pytest.mark.parametrize("retries", [0, 2])
def test_busy_preflight_never_switches_to_other_idle_devices(retries):
    with patch("subprocess.run", return_value=SimpleNamespace(stdout=TABLE)) as smi, patch("time.sleep") as sleep:
        with pytest.raises(DeviceBusy):
            require_idle("0", retries=retries)
        assert smi.call_count == retries + 1 and sleep.call_count == retries


@pytest.mark.parametrize("table", ["", TABLE.replace("89%", "nan%")])
def test_preflight_does_not_retry_missing_or_invalid_rows(table):
    with patch("subprocess.run", return_value=SimpleNamespace(stdout=table)) as smi, patch("time.sleep") as sleep:
        with pytest.raises(ValueError):
            require_idle("0", retries=2)
        smi.assert_called_once()
        sleep.assert_not_called()


def test_busy_first_device_cannot_hide_a_missing_second_device():
    with patch("subprocess.run", return_value=SimpleNamespace(stdout=TABLE)) as smi, patch("time.sleep") as sleep:
        with pytest.raises(ValueError, match="device 8 absent"):
            require_idle("0,8", retries=2)
        smi.assert_called_once()
        sleep.assert_not_called()


def test_parallel_groups_allow_noncontiguous_lease():
    check_groups(["0", "1", "3", "5"], ["device=3", "tp2=0,1", "kv=5"])


@pytest.mark.parametrize("groups", [
    ["device=4"], ["tp=4,5", "device=5"], ["tp=4,5,7"],
    ["device=4", "device=5"], ["=4,5"], ["tp=4,4,5"], ["tp=04,5"], ["tp"],
])
def test_incomplete_or_invalid_parallel_plan_is_refused(groups):
    with pytest.raises(ValueError):
        check_groups(["4", "5"], groups)


@pytest.mark.parametrize("devices", ["", "4,4", "4,", "-1", "04", "auto", "0", "8"])
def test_invalid_missing_or_busy_reservation_is_refused(devices):
    with pytest.raises(ValueError):
        check_devices(TABLE, devices)


@pytest.mark.parametrize("replacement", ["5% 0.0%", "0% 1.0%", "nan% 0%",
                                         "0% inf%", "0 0", "101% 0%"])
def test_busy_or_unparseable_device_is_refused(replacement):
    with pytest.raises(ValueError):
        check_devices(TABLE.replace("0% 0.0%", replacement), "4")
