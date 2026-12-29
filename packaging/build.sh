#!/usr/bin/env bash
# Build BOTH adapter-das wheels from the single version source
# (sgl_kernel/version.py -- governance §7.4). One command, two artifacts:
#   dist/sgl_kernel-<ver>+<platform>[.<stamp>]-<py>-<plat>.whl  (native kernel)
#   dist/hcu_adapter-<ver>+<platform>[.<stamp>]-py3-none-any.whl (adapter)
# The kernel is compiled from csrc/ via setup_hip.py inside a DTK container;
# both wheels carry the same dtk/torch ABI label and hcu-adapter pins the
# exact kernel build (build-time interlock). --no-stamp drops the
# time/commit suffix but keeps the platform label.
# Compile targets = every arch listed in AMDGPU_TARGETS ("gfx936;gfx938").
# --with-vllm builds the pinned HCU vLLM and Rust frontend first.
# --vllm-mirror=/absolute/path uses a local Git repo with the official commit.
# VLLM_AMDGPU_TARGETS optionally narrows AMDGPU_TARGETS for the vLLM build only;
# vLLM's HCU patch supports gfx928;gfx92a;gfx936;gfx938;gfx946 while sgl-kernel
# can keep compiling the wider runner AMDGPU_TARGETS list.
set -euo pipefail

USE_STAMP=1
WITH_VLLM=0
VLLM_ARGS=()
for arg in "$@"; do
    case "$arg" in
        --no-stamp) USE_STAMP=0 ;;
        --with-vllm) WITH_VLLM=1 ;;
        --vllm-mirror=*) WITH_VLLM=1; VLLM_ARGS+=("--mirror=${arg#*=}") ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) echo "build.sh: unknown argument: $arg" >&2; exit 2 ;;
    esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' "$ROOT/sgl_kernel/version.py")"
if [ -z "$VERSION" ]; then
    echo "build.sh: cannot read __version__ from sgl_kernel/version.py" >&2
    exit 1
fi

# the adapter dist carries its own independent version line (hand-edited
# single source: packaging/hcu-adapter/VERSION)
ADAPTER_VERSION="$(tr -d ' \t\r\n' < "$ROOT/packaging/hcu-adapter/VERSION")"
if [ -z "$ADAPTER_VERSION" ]; then
    echo "build.sh: packaging/hcu-adapter/VERSION is empty" >&2
    exit 1
fi

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
    # probe: some Windows boxes ship a Microsoft-Store python3 stub that
    # exists on PATH but cannot run
    for cand in python3 python; do
        if "$cand" -c "import sys" >/dev/null 2>&1; then PY="$cand"; break; fi
    done
fi
[ -n "$PY" ] || { echo "build.sh: no working python3/python on PATH" >&2; exit 1; }

# native build prerequisites (DTK container): HIP torch + hipcc + build tools
if ! "$PY" -c "import torch" >/dev/null 2>&1; then
    echo "build.sh: torch is not importable; install the DTK HIP torch first" >&2
    exit 1
fi
if ! "$PY" -c "import torch; assert torch.version.hip is not None" >/dev/null 2>&1; then
    echo "build.sh: installed torch is not a HIP/DTK build (torch.version.hip)" >&2
    exit 1
fi
if ! command -v hipcc >/dev/null 2>&1; then
    echo "build.sh: hipcc not on PATH (source /opt/dtk/env.sh?)" >&2
    exit 1
fi
for mod in setuptools.build_meta wheel ninja; do
    if ! "$PY" -c "import $mod" >/dev/null 2>&1; then
        dep="${mod%%.*}"
        if "$PY" -m pip show "$dep" >/dev/null 2>&1; then
            echo "build.sh: installed $dep cannot import $mod; check the image" >&2
            exit 1
        fi
        [[ "$dep" != setuptools ]] || dep="setuptools>=64"
        "$PY" -m pip install --no-deps "$dep"
        "$PY" -c "import $mod"
    fi
done
if [ -z "${AMDGPU_TARGETS:-}" ] && \
   ! "$PY" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
    echo "build.sh: AMDGPU_TARGETS is empty and no HCU device is visible" >&2
    exit 1
fi

# DTK/torch ABI label: the compiled extension is bound to both, so the label
# is part of the version even without a build stamp.
DTK_TAG="${DAS_DTK_TAG:-${DTK_VERSION:-}}"
if [ -z "$DTK_TAG" ] && [ -n "${DTK_VER:-}" ]; then
    DTK_TAG="dtk${DTK_VER}"
fi
DTK_TAG="$(printf '%s' "$DTK_TAG" | tr 'A-Z' 'a-z')"
DTK_TAG="${DTK_TAG#dtk}"
DTK_TAG="${DTK_TAG//[^a-z0-9]/}"
if [ -z "$DTK_TAG" ]; then
    echo "build.sh: cannot determine DTK version" \
         "(set DAS_DTK_TAG/DTK_VERSION/DTK_VER)" >&2
    exit 1
fi
TORCH_TAG="$("$PY" -c 'import re, torch; print("torch" + "".join(re.findall(r"\d+", torch.__version__.split("+", 1)[0])[:3]))')"
DAS_PLATFORM_TAG="dtk${DTK_TAG}.${TORCH_TAG}"
export DAS_PLATFORM_TAG

if (( WITH_VLLM )); then
    VLLM_TARGETS="${VLLM_AMDGPU_TARGETS:-${AMDGPU_TARGETS:-}}"
    : "${VLLM_TARGETS:?set VLLM_AMDGPU_TARGETS or AMDGPU_TARGETS for a reproducible vLLM build}"
    export ROCM_PATH="${ROCM_PATH:-/opt/dtk}"
    export DTKROOT="${DTKROOT:-$ROCM_PATH}"
    if [[ -x "$ROCM_PATH/aillvm/bin/clang++" ]]; then
        LLVM_ROOT="$ROCM_PATH/aillvm"
        export PYTORCH_NVCC="${PYTORCH_NVCC:-$LLVM_ROOT/bin/clang++ -x hip --rocm-path=$ROCM_PATH --rocm-device-lib-path=$LLVM_ROOT/amdgcn/bitcode}"
    fi
    AMDGPU_TARGETS="$VLLM_TARGETS" "$PY" "$ROOT/third_party/vllm/build.py" "${VLLM_ARGS[@]}"
fi

# one stamp for both wheels: <YYMMDDHHMM>.g<commit6>[.<host><version>];
# --no-stamp keeps the ABI platform label but drops the per-build suffix.
# The host/version part is present only on a release line whose
# ci/line_card.json sets "kind": "release" (governance §7.5), e.g.
# .sglang1.0.0 or .vllm0.32.0; main ("kind": "development") and branches
# without a line card stay without a host suffix.
LINE_HOST_SUFFIX=""
if [ -f "$ROOT/ci/line_card.json" ]; then
    LINE_KIND="$(sed -n 's/^.*"kind"[[:space:]]*:[[:space:]]*"\([^"]*\)".*$/\1/p' "$ROOT/ci/line_card.json" | head -1)"
    if [ "$LINE_KIND" = "release" ]; then
        LINE_HOST="$(sed -n 's/^.*"host"[[:space:]]*:[[:space:]]*"\([^"]*\)".*$/\1/p' "$ROOT/ci/line_card.json" | head -1)"
        LINE_HOST_VER="$(sed -n 's/^.*"host_version"[[:space:]]*:[[:space:]]*"\([^"]*\)".*$/\1/p' "$ROOT/ci/line_card.json" | head -1)"
        if [ -z "$LINE_HOST" ] && [ -z "$LINE_HOST_VER" ]; then
            LINE_HOST_VER="$(sed -n 's/^.*"sglang"[[:space:]]*:[[:space:]]*"\([^"]*\)".*$/\1/p' "$ROOT/ci/line_card.json" | head -1)"
            [ -n "$LINE_HOST_VER" ] && LINE_HOST="sglang"
        fi
        if [ -z "$LINE_HOST" ] || [ -z "$LINE_HOST_VER" ]; then
            echo "build.sh: release ci/line_card.json must set host and host_version" >&2
            exit 1
        fi
        LINE_HOST_SUFFIX=".${LINE_HOST}${LINE_HOST_VER}"
    fi
fi
if [ "$USE_STAMP" = 1 ]; then
    DAS_BUILD_STAMP="${DAS_BUILD_STAMP:-$(date +%y%m%d%H%M).g$(git -C "$ROOT" rev-parse --short=6 HEAD)${LINE_HOST_SUFFIX}}"
    export DAS_BUILD_STAMP
else
    unset DAS_BUILD_STAMP
fi

LOCAL_SUFFIX="${DAS_PLATFORM_TAG}${DAS_BUILD_STAMP:+.$DAS_BUILD_STAMP}"
KERNEL_BUILD_VERSION="${VERSION%%+*}+${LOCAL_SUFFIX}"
ADAPTER_BUILD_VERSION="${ADAPTER_VERSION%%+*}+${LOCAL_SUFFIX}"

# pin check: _pin.py is the build-time interlock source, ci/l0_gate re-checks
EXPECTED_PIN="sgl-kernel==${VERSION%%+*}"
ACTUAL_PIN="$(SGL_ADAPTER_ROOT="$ROOT" "$PY" -c '
import os, sys
sys.path.insert(0, os.path.join(os.environ["SGL_ADAPTER_ROOT"], "packaging", "hcu-adapter"))
import _pin
print(_pin.kernel_pin(stamp="", platform=""))
')"
if [ "$ACTUAL_PIN" != "$EXPECTED_PIN" ]; then
    echo "build.sh: hcu-adapter interlock pin ${ACTUAL_PIN}" \
         "does not match public version ${EXPECTED_PIN#sgl-kernel==} (governance §7.4)" >&2
    exit 1
fi

mkdir -p "$ROOT/dist"

echo "== building native sgl-kernel ${KERNEL_BUILD_VERSION} (setup_hip.py) =="
( cd "$ROOT" && "$PY" setup_hip.py bdist_wheel --dist-dir "$ROOT/dist" )

# Main also ships these native modules in the vLLM image.
if [[ -n "${AMDGPU_TARGETS:-}" && ( "${LINE_HOST:-}" == vllm || "${LINE_KIND:-}" == development ) ]]; then
    "$PY" -B "$ROOT/tools/vllm_wheel_targets.py" --targets "$AMDGPU_TARGETS" \
        "$ROOT/dist/sgl_kernel-${KERNEL_BUILD_VERSION}-"*.whl
fi

echo "== building hcu-adapter ${ADAPTER_BUILD_VERSION} (packaging/hcu-adapter) =="
"$PY" -m pip wheel --no-deps --no-build-isolation \
    --wheel-dir "$ROOT/dist" "$ROOT/packaging/hcu-adapter"

ls -l "$ROOT/dist"/sgl_kernel-"${VERSION%%+*}"+*.whl "$ROOT/dist"/hcu_adapter-"${ADAPTER_VERSION%%+*}"+*.whl
