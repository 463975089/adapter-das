#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#
# Generic Linux build helper: run inside a DTK container from an adapter-das
# checkout. It builds the raw vLLM wheel; manylinux repair is intentionally a
# separate OS/glibc-specific step (`repair_manylinux.py`).
#   cd <adapter-das checkout>
#   bash third_party/vllm/build_wheel.sh
#
# Optional:
#   REPO_ROOT=/path/to/adapter-das
#   VLLM_MIRROR=/path/to/offline/vllm-mirror   (local repo containing the pinned commit)
#   DAS_BUILD_STAMP=2612291530.g52efa2         (fixed stamp; default time + HEAD)
#
# Result:
#   dist/vllm-0.36.0+dtk2610.torch2130.<stamp>-cp312-cp312-linux_x86_64.whl
# Then run third_party/vllm/repair_manylinux.py on a glibc 2.28 host (Rocky8).
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$PWD}"
cd "$REPO_ROOT"

source /opt/dtk/env.sh
export ROCM_PATH=/opt/dtk
export DTKROOT=/opt/dtk
export DTK_VER=2610
export DAS_DTK_TAG=2610
INDEX="http://10.16.1.201:9929/nightly/dtk2610/+simple/"
TRUSTED="10.16.1.201"

# --- Python build dependencies (torch from the DTK nightly archive) ---
python3 -m pip install --no-cache-dir -i "$INDEX" --trusted-host "$TRUSTED" \
  "torch==2.13.0" \
  "setuptools>=78.1.1,<81" "wheel==0.45.1" \
  setuptools-scm setuptools-rust

# --- AICC / AI LLVM 22 ---
if [[ ! -x /opt/dtk/aillvm/bin/clang++ ]]; then
  wget -q "http://10.16.1.201:8000/ai_cc/Nightly/hcu_llvm_installer.sh" -O /tmp/hcu_llvm_installer.sh
  yes | bash /tmp/hcu_llvm_installer.sh
  rm -f /tmp/hcu_llvm_installer.sh
fi

# --- Rust 1.95.0: install rustup/toolchain inside this container ---
export CARGO_HOME="$HOME/.cargo"
export RUSTUP_HOME="$HOME/.rustup"
export PATH="$CARGO_HOME/bin:$PATH"
export RUSTUP_TOOLCHAIN=1.95.0
if [[ ! -x "$CARGO_HOME/bin/rustup" ]]; then
  # Tuna mirrors the rustup-init binary; use static.rust-lang.org for the
  # toolchain itself.
  wget -q -O /tmp/rustup-init \
    "https://mirrors.tuna.tsinghua.edu.cn/rustup/rustup/dist/x86_64-unknown-linux-gnu/rustup-init"
  chmod +x /tmp/rustup-init
  RUSTUP_DIST_SERVER=https://static.rust-lang.org \
    /tmp/rustup-init -y --no-modify-path --profile minimal --default-toolchain 1.95.0
fi
rustup toolchain install 1.95.0 --profile minimal
rustc --version
cargo --version

# --- fast Cargo registry ---
mkdir -p "$CARGO_HOME"
cat > "$CARGO_HOME/config.toml" <<'EOF_CARGO'
[source.crates-io]
replace-with = "rsproxy-sparse"

[source.rsproxy-sparse]
registry = "sparse+https://rsproxy.cn/index/"

[net]
retry = 5
git-fetch-with-cli = true

[http]
low-speed-limit = 1
EOF_CARGO
export CARGO_REGISTRIES_CRATES_IO_PROTOCOL=sparse
export CARGO_NET_GIT_FETCH_WITH_CLI=true

# --- vLLM build inputs: five HCU architectures supported by hcu.patch ---
export AMDGPU_TARGETS='gfx928;gfx92a;gfx936;gfx938;gfx946'
: "${MAX_JOBS:=32}"
: "${CARGO_BUILD_JOBS:=16}"
export MAX_JOBS CARGO_BUILD_JOBS

# Same stamp format as build.sh / adapter / sgl-kernel.
if [[ -z "${DAS_BUILD_STAMP:-}" ]]; then
  commit="$(git -C "$REPO_ROOT" rev-parse --short=6 HEAD)"
  export DAS_BUILD_STAMP="$(date +%y%m%d%H%M).g${commit}"
fi
TORCH_TAG="$(python3 -c 'import re, torch; print("torch" + "".join(re.findall(r"\d+", torch.__version__.split("+", 1)[0])[:3]))')"
export DAS_PLATFORM_TAG="dtk${DAS_DTK_TAG#dtk}.${TORCH_TAG}"

echo "DAS_PLATFORM_TAG=$DAS_PLATFORM_TAG"
echo "DAS_BUILD_STAMP=$DAS_BUILD_STAMP"

# --- Build vLLM source (raw linux wheel; repair manylinux separately) ---
args=()
if [[ -n "${VLLM_MIRROR:-}" ]]; then
  args+=(--mirror "$VLLM_MIRROR")
fi
python3 third_party/vllm/build.py "${args[@]}"
ls -lh dist/vllm-*.whl
