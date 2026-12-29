#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#
# Run on a glibc 2.28 host (the Rocky 8 DTK container) after the raw wheel has
# been built. Installs the repair tools, loads the DTK environment and replaces
# the raw wheel with the manylinux_2_28 wheel.
set -euo pipefail

if [[ -f /opt/dtk/env.sh ]]; then
  # shellcheck disable=SC1091
  source /opt/dtk/env.sh
fi
python3 -m pip install --no-cache-dir auditwheel patchelf
exec python3 "$(dirname "$0")/repair_manylinux.py" "$@"
