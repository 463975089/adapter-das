# SPDX-License-Identifier: Apache-2.0
"""Build a pinned HCU vLLM wheel without modifying either source repository."""

import argparse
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
OPENDAS = "https://developer.sourcefind.cn/codes/OpenDAS/vllm.git"
HCU_COMMIT = "81aafaab7aba123375a6f265da6d44631377726d"
HCU_BASE = "770a0d5eab903ce8c34f7fd24334cb190dabae94"


def prepare(src, target, mirror=None, *, base=HCU_BASE, commit=HCU_COMMIT):
    """Apply the exact OpenDAS delta to a fresh official checkout."""
    if target["upstream_sha"] != base or target["upstream_ref"] != "v" + target["version"]:
        raise ValueError("review the OpenDAS delta for the new ci/line_card.json baseline")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=src).decode().strip()

    git("init", "-q")
    git("fetch", "-q", "--no-tags", "--depth=1", mirror or UPSTREAM,
        base if mirror else "refs/tags/" + target["upstream_ref"])
    if git("rev-parse", "FETCH_HEAD^{commit}") != base:
        raise ValueError("upstream tag differs from the line card")
    git("checkout", "-q", "--detach", base)
    git("fetch", "-q", "--no-tags", "--depth=1", mirror or OPENDAS, commit)
    if git("rev-parse", "FETCH_HEAD^{commit}") != commit:
        raise ValueError("unexpected OpenDAS revision")
    patch = subprocess.check_output(
        ["git", "diff", "--binary", "--no-ext-diff", "--no-textconv", base, commit],
        cwd=src,
    )
    subprocess.run(["git", "apply", "--index", "-"], input=patch, cwd=src, check=True)
    tree = git("write-tree")
    if tree != git("rev-parse", commit + "^{tree}"):
        raise ValueError("patched tree differs from OpenDAS")
    print(f"Verified upstream {base}, OpenDAS {commit}, tree {tree}", flush=True)


def build_environment(version):
    env = os.environ.copy()
    for key in ("PYTHONPATH", "VLLM_USE_PRECOMPILED", "VLLM_USE_PRECOMPILED_RUST"):
        env.pop(key, None)
    env.update(VLLM_TARGET_DEVICE="rocm", VLLM_VERSION_OVERRIDE=version,
               VLLM_RS_BUILD_VERSION=version, VLLM_REQUIRE_RUST_FRONTEND="1",
               SETUPTOOLS_SCM_PRETEND_VERSION=version, CMAKE_BUILD_TYPE="Release",
               PYTORCH_ROCM_ARCH=env["AMDGPU_TARGETS"])
    dtk = Path(env["ROCM_PATH"])
    llvm = dtk / "aillvm"
    clang = llvm / "bin/clang++"
    if clang.is_file():
        resource = subprocess.check_output([clang, "-print-resource-dir"], text=True).strip()
        env["HIPFLAGS"] = (f"--rocm-path={dtk} --rocm-device-lib-path={llvm}/amdgcn/bitcode "
                           + env.get("HIPFLAGS", ""))
        env["CMAKE_ARGS"] = (
            f"-DCMAKE_HIP_COMPILER={clang} -DCMAKE_HIP_COMPILER_ROCM_ROOT={dtk} "
            f"-DHIP_CLANG_INCLUDE_PATH={resource}/include "
            "-DCMAKE_TRY_COMPILE_PLATFORM_VARIABLES=HIP_CLANG_INCLUDE_PATH "
            + env.get("CMAKE_ARGS", "")
        )
    return env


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
            actual = subprocess.check_output([exe, "--version"], env=env, text=True).strip()
            if actual != f"vllm-rs {version}":
                raise ValueError(f"unexpected Rust version {actual}")
            print(actual, flush=True)
    subprocess.run([sys.executable, ROOT / "tools/vllm_wheel_targets.py",
                    "--targets", env["AMDGPU_TARGETS"], wheel], env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, help="local Git repository with both pinned commits")
    args = parser.parse_args()
    target = json.loads((ROOT / "ci/line_card.json").read_text())["targets"]["vllm"]
    version = target["version"] + "+" + os.environ["DAS_PLATFORM_TAG"]
    env = build_environment(version)
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="vllm-", dir=dist) as folder:
        src = Path(folder)
        prepare(src, target, args.mirror.resolve(strict=True) if args.mirror else None)
        for cmd in (["cargo", "fetch", "--locked", "--manifest-path", "rust/Cargo.toml"],
                    [sys.executable, "tools/build_rust.py", "--release"],
                    [sys.executable, "setup.py", "bdist_wheel"]):
            subprocess.run(cmd, cwd=src, env=env, check=True)
        wheel, = (src / "dist").glob(f"vllm-{version}-*.whl")
        verify(wheel, version, env)
        shutil.move(wheel, dist / wheel.name)
        print(f"Verified {wheel.name}", flush=True)


if __name__ == "__main__":
    main()
