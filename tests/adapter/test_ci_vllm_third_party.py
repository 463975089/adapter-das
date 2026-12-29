# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the vLLM source and packaging guards without a network or HCU."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from third_party.vllm import build


class ThirdPartyVllmTests(unittest.TestCase):
    def test_line_card_and_companion_match(self):
        target = json.loads((build.ROOT / "ci/line_card.json").read_text())["targets"]["vllm"]
        lock = json.loads(build.LOCK.read_text())
        self.assertRegex(lock["patched_tree"], r"^[a-f0-9]{40}$")
        self.assertTrue(build.checked_patch(target, lock, build.PATCH))

    def test_wheel_version_uses_shared_build_stamp(self):
        with patch.dict(os.environ, {
            "DAS_PLATFORM_TAG": "dtk2610.torch2130",
            "DAS_BUILD_STAMP": "2612281400.g81afaa",
        }, clear=True):
            self.assertEqual(
                build.wheel_version({"version": "0.36.0"}),
                "0.36.0+dtk2610.torch2130.2612281400.g81afaa",
            )
        with patch.dict(os.environ, {"DAS_PLATFORM_TAG": "dtk2610.torch2130"}, clear=True):
            self.assertEqual(build.wheel_version({"version": "0.36.0"}),
                             "0.36.0+dtk2610.torch2130")

    def test_invalid_inputs_stop_before_fetch(self):
        target = json.loads((build.ROOT / "ci/line_card.json").read_text())["targets"]["vllm"]
        with TemporaryDirectory() as tmp, patch.object(subprocess, "Popen", side_effect=AssertionError):
            root = Path(tmp)
            for key in ("upstream_sha", "upstream_ref"):
                with self.assertRaisesRegex(ValueError, "baseline"):
                    build.prepare(root, {**target, key: "changed"})
            bad = root / "bad.patch"
            with self.assertRaises(FileNotFoundError):
                build.prepare(root, target, patch_path=bad)
            bad.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                build.prepare(root, target, patch_path=bad)

    def test_mirror_uses_pins_and_leaves_worktree_untouched(self):
        with TemporaryDirectory() as tmp:
            mirror = Path(tmp) / "local mirror"
            mirror.mkdir()

            git_env = build._environment(build._BASE_KEYS)

            def git(*args, cwd=mirror):
                return subprocess.check_output(
                    ["git", "-c", "user.name=CI", "-c", "user.email=ci@example.invalid",
                     "-c", "commit.gpgsign=false", *args], cwd=cwd, text=True, env=git_env,
                ).strip()

            git("init", "-q")
            git("config", "core.autocrlf", "false")
            src = mirror / "lib.py"
            src.write_text("upstream\n")
            git("add", "lib.py")
            git("commit", "-qm", "base")
            base = git("rev-parse", "HEAD")
            src.write_text("HCU\n")
            git("add", "lib.py")
            delta = Path(tmp) / "delta.patch"
            delta.write_bytes(subprocess.check_output(["git", "diff", "--cached"], cwd=mirror, env=git_env))
            tree = git("write-tree")
            lock = Path(tmp) / "lock.json"
            pins = dict(upstream_sha=base, patched_tree=tree,
                        patch_sha256=hashlib.sha256(delta.read_bytes()).hexdigest())
            lock.write_text(json.dumps(pins))
            src.write_text("unrelated local change\n")
            target = dict(upstream_sha=base, upstream_ref="v0.36.0", version="0.36.0")
            checkout = Path(tmp) / "checkout"
            checkout.mkdir()
            with patch.dict(os.environ, {"CI_UNRELATED_VALUE": "sentinel"}), \
                    patch.object(subprocess, "Popen", wraps=subprocess.Popen) as processes:
                build.prepare(checkout, target, mirror, lock_path=lock, patch_path=delta)
            fetches = [c.args[0] for c in processes.call_args_list if c.args[0][:2] == ["git", "fetch"]]
            self.assertEqual([cmd[-2:] for cmd in fetches], [[mirror, base]])
            for call in processes.call_args_list:
                self.assertNotIn("CI_UNRELATED_VALUE", call.kwargs["env"])
            self.assertEqual(git("rev-parse", "HEAD", cwd=checkout), base)
            self.assertEqual(git("write-tree", cwd=checkout), tree)
            self.assertEqual((checkout / "lib.py").read_text(), "HCU\n")
            self.assertEqual(src.read_text(), "unrelated local change\n")
            other = Path(tmp) / "other"
            other.mkdir()
            lock.write_text(json.dumps({**pins, "patched_tree": "0" * 40}))
            with self.assertRaisesRegex(ValueError, "patched tree"):
                build.prepare(other, target, mirror, lock_path=lock, patch_path=delta)

    def test_build_variables_are_scoped_to_vllm(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "ROCM_PATH": tmp, "AMDGPU_TARGETS": "gfx936;gfx938",
            "VLLM_USE_PRECOMPILED_RUST": "1", "VLLM_USE_PRECOMPILED": "1",
        }):
            env = build.build_environment("0.36.0+local")
            self.assertEqual(env["PYTORCH_ROCM_ARCH"], "gfx936;gfx938")
            self.assertEqual(env["VLLM_VERSION_OVERRIDE"], env["VLLM_RS_BUILD_VERSION"])
            self.assertEqual(env["VLLM_REQUIRE_RUST_FRONTEND"], "1")
            self.assertNotIn("VLLM_USE_PRECOMPILED_RUST", env)
            self.assertNotIn("VLLM_USE_PRECOMPILED", env)
            self.assertEqual(os.environ["VLLM_USE_PRECOMPILED"], "1")

    def test_only_build_inputs_reach_child_processes(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "ROCM_PATH": tmp, "AMDGPU_TARGETS": "gfx938", "MAX_JOBS": "7",
            "LIBRARY_PATH": "/opt/hyhal/lib", "CPLUS_INCLUDE_PATH": "/opt/hyhal/include",
            "CI_UNRELATED_VALUE": "sentinel", "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_VALUE_0": "sentinel", "CMAKE_ARGS": "sentinel",
            "HIPFLAGS": "sentinel", "PYTHONPATH": "sentinel",
        }):
            env = build.build_environment("0.36.0+local")
            self.assertEqual(env["MAX_JOBS"], "7")
            self.assertEqual(env["LIBRARY_PATH"], "/opt/hyhal/lib")
            self.assertEqual(env["CPLUS_INCLUDE_PATH"], "/opt/hyhal/include")
            self.assertNotIn("sentinel", env.values())
            self.assertNotIn("GIT_CONFIG_COUNT", env)
            self.assertEqual(os.getenv("CI_UNRELATED_VALUE"), "sentinel")

    def test_llvm_header_discovery_does_not_execute_a_compiler(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "ROCM_PATH": tmp, "AMDGPU_TARGETS": "gfx938",
        }), patch.object(subprocess, "Popen", side_effect=AssertionError):
            llvm = Path(tmp) / "aillvm"
            (llvm / "bin").mkdir(parents=True)
            (llvm / "bin/clang++").touch()
            with self.assertRaisesRegex(ValueError, "HIP header"):
                build.build_environment("0.36.0+local")
            inc = llvm / "lib/clang/22/include"
            inc.mkdir(parents=True)
            (inc / "__clang_hip_runtime_wrapper.h").touch()
            env = build.build_environment("0.36.0+local")
            self.assertIn(f"-DHIP_CLANG_INCLUDE_PATH={inc}", env["CMAKE_ARGS"])
            second = llvm / "lib/clang/23/include"
            second.mkdir(parents=True)
            (second / "__clang_hip_runtime_wrapper.h").touch()
            with self.assertRaisesRegex(ValueError, "HIP header"):
                build.build_environment("0.36.0+local")

    def test_incomplete_wheel_never_reaches_device_audit(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "vllm.whl"
            with ZipFile(path, "w") as wheel:
                wheel.writestr("vllm/_C_stable_libtorch.abi3.so", b"")
            with self.assertRaisesRegex(ValueError, "missing vLLM extension _C"):
                build.verify(path, "0.36.0", {})
            with ZipFile(path, "a") as wheel:
                for name in ("_C", "_rocm_C", "_moe_C_stable_libtorch"):
                    wheel.writestr(f"vllm/{name}.abi3.so", b"")
                wheel.writestr("vllm/vllm-rs", b"")
            with self.assertRaisesRegex(ValueError, "not executable"):
                build.verify(path, "0.36.0", {})
