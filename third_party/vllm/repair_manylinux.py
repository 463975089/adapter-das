# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Repair a built vLLM HCU wheel to manylinux_2_28_x86_64.

Run on a glibc 2.28 distro (the Rocky 8 DTK container) after
``third_party/vllm/build.py`` (or the generic build script) has produced the
raw ``linux_x86_64`` wheel. Normally invoked through ``repair_manylinux.sh``,
which sources ``/opt/dtk/env.sh`` and installs auditwheel/patchelf::

    bash third_party/vllm/repair_manylinux.sh dist/vllm-*.whl

The raw wheel is removed after the repaired wheel is written next to it, so
the dist directory contains exactly the manylinux wheel for upload.
"""

import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

MANYLINUX_PLATFORM = "manylinux_2_28_x86_64"
# Runtime libraries provided by the HCU/DTK, host PyTorch/TorchAudio/ffmpeg,
# NUMA/MPI/IB stacks are not vendored into the wheel. This mirrors the reviewed
# manylinux_repair script used for the torch/HCU wheels.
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
# auditwheel only needs the build/runtime search path, not the caller's full
# environment (which may contain CI tokens or other credentials).
_AUDITWHEEL_ENV_KEYS = (
    "PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "TMP", "TEMP",
    "LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX",
    "SSL_CERT_FILE", "SSL_CERT_DIR",
)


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


def repair(wheel, env):
    wheel = wheel.resolve()
    with tempfile.TemporaryDirectory(dir=wheel.parent) as folder:
        output = Path(folder)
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
        wheel.unlink()
        target = wheel.parent / repaired.name
        shutil.move(repaired, target)
        return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("wheels", nargs="+", type=Path)
    args = parser.parse_args(argv)
    env = {}
    for key in _AUDITWHEEL_ENV_KEYS:
        value = os.environ.get(key)
        if value is not None:
            env[key] = value
    for wheel in args.wheels:
        repaired = repair(wheel, env)
        print(f"Repaired {repaired}", flush=True)


if __name__ == "__main__":
    main()
