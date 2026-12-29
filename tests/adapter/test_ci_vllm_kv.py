# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for manual single-HCU FP8 KV qualification."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

from ci import vllm_kv_report as kv
from tools import vllm_model_suite as suite

ROOT = Path(__file__).resolve().parents[2]
FORMATS = {"gfx928": "fp8_e5m2", "gfx936": "fp8_e5m2", "gfx92a": "fp8_e4m3",
           "gfx938": "fp8_e4m3", "gfx946": "fp8_e4m3"}
GRAPH_LOG = ("Graph capturing finished in 2 secs\n- Mode: FULL_AND_PIECEWISE\n"
             "**CUDAGraph Stats:**\n| 1 | 1 | 0 | FULL | 12 |\n| 6 | 8 | 2 | PIECEWISE | 2 |\n")


class KVQualificationTests(unittest.TestCase):
    def test_manual_choices_are_restricted_to_one_device(self):
        workflows = ROOT / ".github/workflows"
        pr = (workflows / "pr-hcu-test.yml").read_text(encoding="utf-8")
        validation = (workflows / "vllm-validation.yml").read_text(encoding="utf-8")
        manual = pr.split("  vllm-extended:")[1]
        self.assertIn("github.event_name == 'workflow_dispatch'", manual)
        self.assertNotIn("vllm-kv-", pr.split("  workflow_dispatch:")[0])
        self.assertNotIn("vllm-kv-", (workflows / "hcu-nightly-test.yml").read_text(encoding="utf-8"))
        self.assertIn("vars.HCU_VLLM_KV_RUNNERS", validation)
        self.assertIn("'hygon-bw1100-1card'", validation)
        self.assertEqual(set(kv.ARCHES), set(FORMATS))
        for arch in FORMATS:
            lane = "vllm-kv-" + arch
            self.assertIn(lane, pr.split("permissions:")[0])
            self.assertIn(lane, manual)
            rule = next(line for line in validation.splitlines() if lane in line)
            self.assertIn('"$GITHUB_EVENT_NAME" == workflow_dispatch', rule)
            self.assertIn('"$NIGHTLY" == 0', rule)

    def test_summary_cannot_reuse_a_pass_from_a_different_hcu(self):
        workflow = (ROOT / ".github/workflows/vllm-validation.yml").read_text(encoding="utf-8")
        block = textwrap.dedent(workflow.split("id: summary\n")[1].split("run: |\n", 1)[1]
                               .split("\n          PY\n", 1)[0])
        script = block.split("\n", 1)[1]
        lane = "vllm-kv-gfx936"
        env = dict(os.environ, HCU_ADAPTER_HOST="none", SUITE=lane, OUTCOME="success")
        receipt = dict(verdict="PASS", status="VERIFIED", items={"q3-fp8": "PASS"},
                       target_arch="gfx936", observed_architectures=["gfx936"])
        for value in (None, dict(receipt, observed_architectures=["gfx938"]), receipt):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "results" / lane
                if value:
                    suite.write_json(dest / "summary.json", value)
                result = subprocess.run([sys.executable, "-c", script], cwd=tmp, env=env,
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode == 0, value == receipt, result.stderr)
                summary = json.loads((dest / "workflow-summary.json").read_text())
                self.assertEqual(summary["verdict"], "PASS" if value == receipt else "FAIL")

    @unittest.skipUnless(shutil.which("bash"), "requires Bash")
    def test_controller_uses_reserved_device_and_quotes_model_root(self):
        stub = '''
        python3() {
          if [[ $2 == tools.hcu_ci_preflight ]]; then [[ $4 == "$HCU_GPU_IDS" ]]; return; fi
          [[ $HIP_VISIBLE_DEVICES == 7 && $CUDA_VISIBLE_DEVICES == 7 ]]
          printf '%s\\n' "$@"
        }
        source ci/vllm_extended.sh "$1"
        '''
        for lane, devices, ok in (("vllm-kv-gfx936", "7", True), ("vllm-kv-gfx936", "6,7", False),
                                  ("vllm-kv-gfx942", "7", False)):
            with self.subTest(lane=lane, devices=devices), tempfile.TemporaryDirectory() as tmp:
                env = dict(os.environ, HCU_GPU_IDS=devices, OUTPUT_DIR=f"{tmp}/out",
                           HCU_VLLM_MODEL_ROOT="models with spaces")
                result = subprocess.run(["bash", "-ec", stub, "test", lane], cwd=ROOT, env=env,
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode == 0, ok, result.stderr)
                if ok:
                    args = result.stdout.splitlines()
                    self.assertEqual(args[:6], ["-m", "ci.vllm_kv_report", "--arch", "gfx936", "--device", "7"])
                    self.assertEqual(args[-2:], ["--model-root", "models with spaces"])

    def check_lane(self, arch, fault=None):
        fmt = FORMATS[arch]
        def launch(case, root, out, *, devices, startup_timeout):
            self.assertEqual((case["id"], case["kv_cache_dtype"], devices), ("q3-fp8", "fp8", [7]))
            self.assertTrue(case["verify_graphs"])
            self.assertEqual(case["attention_backend"], "FLASH_ATTN")
            log = f"Initializing a V1 LLM engine dtype=torch.bfloat16, kv_cache_dtype={fmt}\n"
            row = (f"(EngineCore pid=17) INFO attention | 36 | FLASH_ATTN [kv_cache={fmt}] | "
                   "model.layers.[0-35].self_attn.attn\n")
            record = dict(id=case["id"], devices=devices, architectures=[arch], fp8_weights=False, rust_requested=False,
                          requested_kv_cache_dtype="fp8", kv_cache_dtype=fmt, model_config_sha256="same",
                          runtime=dict(dtype="bfloat16", kv_cache_dtype=fmt), graph_probes=[" 3", " 9"],
                          command=suite.server_argv(case, root, 8000, "test"), verdict="PASS",
                          gates=dict.fromkeys(suite.GATES, "PASS"),
                          responses={g: {"usage": {"prompt_tokens": 9}, "choices": ["ok"]}
                                     for g in suite.GATES[1:]})
            if case["eager"]:
                if fault == "wrong-kv":
                    record["runtime"]["kv_cache_dtype"] = "auto"
                if fault == "wrong-eager-backend":
                    row = row.replace("FLASH_ATTN", "TRITON_ATTN")
                if fault == "no-eager-layer":
                    row = ""
            else:
                if fault == "wrong-default-layer-kv":
                    row = row.replace(fmt, "fp8_e4m3")
                if fault == "wrong-default-config":
                    log = log.replace(fmt, "fp8_e4m3")
                # Keep warmup and later diagnostic requests outside the original pair.
                rows = GRAPH_LOG.split("\n", 1)[1]
                before = (log + GRAPH_LOG).encode()
                after = before + rows.encode()
                record["graphs"] = suite.graph_evidence(after.decode())
                record["probe_graph_window"] = suite.probe_graph_window(before, after)
                record["gates"]["G5-graph"] = "PASS"
                if fault != "no-graphs":
                    log = after.decode() + rows
                if fault == "wrong-device":
                    record["architectures"] = ["gfx938"]
                if fault == "parity":
                    record["graph_probes"][1] += " "
            out.mkdir(parents=True)
            (out / "server.log").write_bytes((log + row).encode())
            # Alter only the persisted receipt to exercise the report's independent replay.
            saved = dict(record)
            if not case["eager"]:
                window = record["probe_graph_window"]
                if fault == "missing-window":
                    saved.pop("probe_graph_window")
                if fault == "offset":
                    saved["probe_graph_window"] = dict(window, start_byte=window["start_byte"] + 1)
                if fault == "digest":
                    saved["probe_graph_window"] = dict(window, sha256="0" * 64)
                if fault == "single-mode":
                    saved["probe_graph_window"] = suite.probe_graph_window(before, after[:after.rindex(b"| 6")])
                if fault == "missing-g5":
                    saved["gates"] = dict.fromkeys(suite.GATES, "PASS")
            suite.write_json(out / "result.json", saved)
            return record

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite.write_json(root / "Qwen3-8B/config.json", {})
            out = root / "output"
            dtype = "I8" if fault == "int8" else "BF16"
            observed = ["gfx938"] if fault == "wrong-runner" else [arch]
            with patch.object(suite, "_device_arches", return_value=observed) as probe, \
                    patch.object(suite, "_tensor_dtypes", return_value=[("layer.q_proj.weight", dtype)]), \
                    patch.object(suite.importlib.metadata, "version", return_value="0.36.0"), \
                    patch.object(suite, "run_case", side_effect=launch) as run, patch("builtins.print"):
                code = kv.main(["--arch", arch, "--device", "7", "--model-root", tmp, "--out", str(out)])
            report = json.loads((out / "summary.json").read_text())
            probe.assert_called_once_with({"HIP_VISIBLE_DEVICES": "7", "CUDA_VISIBLE_DEVICES": "7"})
            self.assertEqual(code, int(fault is not None))
            self.assertEqual(report["items"], {"q3-fp8": "FAIL" if fault else "PASS"})
            if not fault:
                self.assertEqual(report["dispatches"], {"FULL": 36, "PIECEWISE": 6, "NONE": 0})
            if fault in ("wrong-runner", "int8"):
                run.assert_not_called()
                self.assertEqual(report["status"], "MISSING_EVIDENCE")
            else:
                self.assertEqual(run.call_count, 2)
                self.assertEqual(report["expected_kv_cache_dtype"], fmt)
                self.assertEqual(report["status"], "FAILED" if fault else "VERIFIED")

    def test_all_five_architectures_use_the_real_paired_controller(self):
        for arch in FORMATS:
            with self.subTest(arch=arch):
                self.check_lane(arch)

    def test_reject_wrong_runner_weights_or_incomplete_pair(self):
        for fault in ("wrong-runner", "int8", "wrong-kv", "wrong-device", "no-graphs", "parity",
                      "missing-window", "offset", "digest", "single-mode", "missing-g5",
                      "wrong-eager-backend", "no-eager-layer", "wrong-default-layer-kv", "wrong-default-config"):
            with self.subTest(fault=fault):
                self.check_lane("gfx936", fault)
