# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Check explicitly reserved CI devices against the observed HCU SMI table."""

import argparse
import re
import subprocess
import sys
import time


# The scheduler may hand off a reservation before the previous process's
# device memory is reclaimed. Keep the same grace period at each CI boundary.
RELEASE_RECHECKS = 15


def _ids(requested):
    ids = requested.split(",")
    if (not ids or any(not re.fullmatch(r"0|[1-9][0-9]*", x) for x in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("configure distinct numeric HCU_GPU_IDS")
    return ids


def check_groups(reserved, groups):
    """Partition one explicit reservation. The scheduler still owns the lease."""
    remaining = set(reserved)
    names = set()
    for group in groups:
        name, _, devices = group.partition("=")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in names:
            raise ValueError(f"invalid or duplicate job name: {name}")
        names.add(name)
        for device in _ids(devices):
            if device not in remaining:
                raise ValueError(f"{name}: device {device} outside reservation or already assigned")
            remaining.remove(device)
    if remaining:
        raise ValueError("unassigned reserved devices: " + ",".join(sorted(remaining, key=int)))


class DeviceBusy(ValueError):
    """A valid SMI row shows that a requested device is still occupied."""


def check_devices(table, requested):
    ids = _ids(requested)
    rows = {}
    for line in table.splitlines():
        columns = line.split()
        if columns and re.fullmatch(r"[0-9]+", columns[0]):
            if len(columns) < 7:
                raise ValueError("unrecognized HCU SMI row")
            try:
                if not columns[5].endswith("%") or not columns[6].endswith("%"):
                    raise ValueError()
                memory = float(columns[5][:-1])
                utilization = float(columns[6][:-1])
                if not (0 <= memory <= 100 and 0 <= utilization <= 100):
                    raise ValueError()
            except ValueError:
                raise ValueError("unrecognized HCU SMI utilization") from None
            if columns[0] in rows:
                raise ValueError("duplicate HCU SMI device row")
            rows[columns[0]] = (memory, utilization)
    for device in ids:
        if device not in rows:
            raise ValueError(f"device {device} absent from HCU SMI")
    for device in ids:
        memory, utilization = rows[device]
        if memory >= 5 or utilization != 0:
            raise DeviceBusy(f"reserved device {device} is busy (VRAM {memory:g}%, HCU {utilization:g}%)")
    return ids


def require_idle(requested, *, retries=0):
    """Recheck only busy devices after teardown. Invalid SMI data fails immediately."""
    if type(retries) is not int or retries < 0:
        raise ValueError("expected a nonnegative retry count")
    initial = retries
    while True:
        result = subprocess.run(["rocm-smi"], capture_output=True, text=True,
                                check=True, timeout=30)
        try:
            return check_devices(result.stdout, requested)
        except DeviceBusy as exc:
            if retries <= 0:
                raise
            if retries == initial:
                print(f"{exc}. Rechecking the same reservation up to {retries} times.", file=sys.stderr, flush=True)
            retries -= 1
            time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", required=True)
    parser.add_argument("--wait-for-release", action="store_const", const=RELEASE_RECHECKS, default=0,
                        help="Briefly recheck the same busy reservation at one-second intervals")
    parser.add_argument("--group", action="append", metavar="JOB=IDS",
                        help="repeat for all concurrent jobs to check exact reservation coverage")
    args = parser.parse_args()
    try:
        if args.group:
            check_groups(_ids(args.devices), args.group)
        ids = require_idle(args.devices, retries=args.wait_for_release)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"HCU resource preflight failed: {exc}\n")
    print("HCU reserved-device preflight: PASS (" + ",".join(ids) + ")")
    if args.group:
        print("Planned groups:", *args.group)


if __name__ == "__main__":
    main()
