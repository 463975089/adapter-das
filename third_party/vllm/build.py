# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Build a pinned HCU vLLM wheel without modifying either source repository."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = "https://github.com/vllm-project/vllm.git"
PATCH = Path(__file__).with_name("hcu.patch")
LOCK = Path(__file__).with_name("hcu.lock.json")
MANYLINUX_PLATFORM = "manylinux_2_28_x86_64"
# Runtime libraries provided by the HCU/DTK, host PyTorch/TorchAudio/ffmpeg,
# NUMA/MPI/IB stacks are not vendored into the wheel.  This mirrors the
# reviewed manylinux_repair script used for the torch/HCU wheels.
MANYLINUX_EXCLUDES = (
    "libgalaxyhip.so.*",
    "libMIOpen.so.*",
    "librccl.so.*",
    "libhipblas.so.*",
    "libhipfft.so*",
    "libhiprand.so.*",
    "libhipsolver.so.*",
    "libhipsparse.so.*",
    "libhipnn.so*",
    "librocblas.so.*",
    "librocsolver.so.*",
    "librocfft.so.*",
    "librocrand.so.*",
    "librocsparse.so.*",
    "librocm_smi64.so.*",
    "libhipprof*",
    "libroctracer64*",
    "libroctx64*",
    "librocfft-device-*.so.*",
    "libc10.so",
    "libc10_hip.so",
    "libtorch_cpu.so",
    "libtorch_hip.so",
    "libtorch_python.so",
    "libtorch.so",
    "libtorchaudio*",
    "_torchaudio*",
    "libavcodec*",
    "libavdevice*",
    "libavfilter*",
    "libavformat*",
    "libavutil*",
    "libsox*",
    "libomp.so",
    "libhipblaslt.so.*",
    "libhyfile*",
    "libnuma.so.*",
    "libmpi*",
    "libpmix*",
    "libibverbs*",
    "libnl*",
)

# Git authentication belongs to source acquisition only. Build tools and
# wheel executables must not inherit arbitrary variables from a CI runner.
_BASE_KEYS = (
    "PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "TMP", "TEMP",
    "SystemRoot", "USERPROFILE", "SSL_CERT_FILE", "SSL_CERT_DIR",
)
_BUILD_KEYS = _BASE_KEYS + (
    "AMDGPU_TARGETS", "ROCM_PATH", "DTKROOT", "HIP_PATH", "LD_LIBRARY_PATH",
    # DTK's env.sh registers the host-side SMI library and headers here.
    "LIBRARY_PATH", "CPLUS_INCLUDE_PATH",
    "CMAKE_PREFIX_PATH", "VIRTUAL_ENV", "MAX_JOBS", "CMAKE_BUILD_PARALLEL_LEVEL",
    "CARGO_HOME", "CARGO_BUILD_JOBS", "CARGO_NET_OFFLINE", "RUSTUP_HOME",
    "RUSTUP_TOOLCHAIN", "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES", "HCU_VISIBLE_DEVICES",
)


def _environment(keys):
    return {key: value for key in keys if (value := os.getenv(key)) is not None}


def checked_patch(target, lock, path):
    if (target["upstream_sha"] != lock["upstream_sha"]
            or target["upstream_ref"] != "v" + target["version"]):
        raise ValueError("review the HCU patch for the new ci/line_card.json baseline")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != lock["patch_sha256"]:
        raise ValueError("HCU patch checksum differs from hcu.lock.json")
    return data


def wheel_version(target):
    version = target["version"] + "+" + os.environ["DAS_PLATFORM_TAG"].strip().strip(".")
    stamp = os.environ.get("DAS_BUILD_STAMP", "").strip().strip(".")
    return f"{version}.{stamp}" if stamp else version


def prepare(src, target, mirror=None, *, lock_path=LOCK, patch_path=PATCH):
    """Fetch only upstream. Check the exact bytes applied and the complete tree."""
    lock = json.loads(lock_path.read_text())
    patch = checked_patch(target, lock, patch_path)
    base = target["upstream_sha"]
    git_env = _environment(_BASE_KEYS + ("GIT_TERMINAL_PROMPT",))

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=src, env=git_env).decode().strip()

    git("init", "-q")
    git("config", "core.autocrlf", "false")
    git("fetch", "-q", "--no-tags", "--depth=1", mirror or UPSTREAM,
        base if mirror else "refs/tags/" + target["upstream_ref"])
    if git("rev-parse", "FETCH_HEAD^{commit}") != base:
        raise ValueError("upstream tag differs from the line card")
    git("checkout", "-q", "--detach", base)
    subprocess.run(["git", "apply", "--index", "-"], input=patch, cwd=src,
                   env=git_env, check=True)
    tree = git("write-tree")
    if tree != lock["patched_tree"]:
        raise ValueError(f"unexpected patched tree {tree}, review hcu.lock.json")
    print(f"Verified upstream {base}, HCU tree {tree}", flush=True)


def build_environment(version):
    env = _environment(_BUILD_KEYS)
    env.update(VLLM_TARGET_DEVICE="rocm", VLLM_VERSION_OVERRIDE=version,
               VLLM_RS_BUILD_VERSION=version, VLLM_REQUIRE_RUST_FRONTEND="1",
               SETUPTOOLS_SCM_PRETEND_VERSION=version, CMAKE_BUILD_TYPE="Release",
               PYTORCH_ROCM_ARCH=env["AMDGPU_TARGETS"])
    dtk = Path(env["ROCM_PATH"])
    llvm = dtk / "aillvm"
    clang = llvm / "bin/clang++"
    if clang.is_file():
        headers = list((llvm / "lib/clang").glob("*/include/__clang_hip_runtime_wrapper.h"))
        if len(headers) != 1:
            raise ValueError("expected exactly one AI LLVM HIP header directory")
        env["HIPFLAGS"] = f"--rocm-path={dtk} --rocm-device-lib-path={llvm}/amdgcn/bitcode"
        env["CMAKE_ARGS"] = (
            f"-DCMAKE_HIP_COMPILER={clang} -DCMAKE_HIP_COMPILER_ROCM_ROOT={dtk} "
            f"-DHIP_CLANG_INCLUDE_PATH={headers[0].parent} "
            "-DCMAKE_TRY_COMPILE_PLATFORM_VARIABLES=HIP_CLANG_INCLUDE_PATH "
        )
    return env


def auditwheel_environment(env):
    lib_dirs = []
    torch = importlib.util.find_spec("torch")
    if torch is not None and torch.origin:
        lib_dirs.append(Path(torch.origin).parent / "lib")
    for path in ("/opt/intel/mkl/lib/intel64_lin",
                 "/opt/intel/oneapi/mkl/2024.2/lib",
                 "/opt/hyhal/lib"):
        if Path(path).is_dir():
            lib_dirs.append(Path(path))
    if not lib_dirs:
        return env
    library_path = os.pathsep.join(str(path) for path in lib_dirs)
    if env.get("LD_LIBRARY_PATH"):
        library_path += os.pathsep + env["LD_LIBRARY_PATH"]
    return {**env, "LD_LIBRARY_PATH": library_path}


def repair_manylinux(wheel, env):
    output = wheel.parent / "repaired"
    output.mkdir()
    command = [
        sys.executable, "-m", "auditwheel", "repair",
        "--plat", MANYLINUX_PLATFORM, "--only-plat",
    ]
    for pattern in MANYLINUX_EXCLUDES:
        command += ["--exclude", pattern]
    command += ["-w", str(output), str(wheel)]
    subprocess.run(command, env=auditwheel_environment(env), check=True)
    repaired, = output.glob("vllm-*.whl")
    if not repaired.name.endswith(f"-{MANYLINUX_PLATFORM}.whl"):
        raise ValueError(f"unexpected repaired wheel platform tag: {repaired.name}")
    return repaired


def verify(wheel, version, env):
    with ZipFile(wheel) as archive:
        for name in ("_C", "_C_stable_libtorch", "_moe_C_stable_libtorch", "_rocm_C"):
            if not any(p.startswith(f"vllm/{name}.") and p.endswith(".so")
                       for p in archive.namelist()):
                raise ValueError(f"missing vLLM extension {name}")
        binary = archive.getinfo("vllm/vllm-rs")
        if not (binary.external_attr >> 16) & 0o111:
            raise ValueError("vllm-rs is not executable")
        with TemporaryDirectory(dir=wheel.parent) as folder:
            exe = Path(archive.extract(binary, folder))
            exe.chmod(0o700)
            runtime = _environment(("PATH", "LD_LIBRARY_PATH", "SystemRoot"))
            actual = subprocess.check_output([exe, "--version"], env=runtime, text=True).strip()
            if actual != f"vllm-rs {version}":
                raise ValueError("unexpected Rust frontend version")
            print(actual, flush=True)
    subprocess.run([sys.executable, ROOT / "tools/vllm_wheel_targets.py",
                    "--targets", env["AMDGPU_TARGETS"], wheel], env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, help="local Git repository with the official commit")
    parser.add_argument("--check-source", action="store_true",
                        help="verify the patched source without DTK, Rust or compilation")
    args = parser.parse_args()
    mirror = args.mirror.resolve(strict=True) if args.mirror else None
    target = json.loads((ROOT / "ci/line_card.json").read_text())["targets"]["vllm"]
    if args.check_source:
        with TemporaryDirectory(prefix="vllm-check-") as folder:
            prepare(Path(folder), target, mirror)
        return
    if importlib.util.find_spec("auditwheel") is None:
        raise RuntimeError("auditwheel is required; install auditwheel and patchelf")
    version = wheel_version(target)
    env = build_environment(version)
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="vllm-", dir=dist) as folder:
        src = Path(folder)
        prepare(src, target, mirror)
        for cmd in (["cargo", "fetch", "--locked", "--manifest-path", "rust/Cargo.toml"],
                    [sys.executable, "tools/build_rust.py", "--release"],
                    [sys.executable, "setup.py", "bdist_wheel"]):
            subprocess.run(cmd, cwd=src, env=env, check=True)
        wheel, = (src / "dist").glob(f"vllm-{version}-*.whl")
        repaired = repair_manylinux(wheel, env)
        verify(repaired, version, env)
        shutil.move(repaired, dist / repaired.name)
        print(f"Verified {repaired.name}", flush=True)


if __name__ == "__main__":
    main()
