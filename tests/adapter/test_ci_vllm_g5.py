# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU regression checks for the paired TP2 G5 evidence chain."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ci import vllm_g5_report as gate
from tools import vllm_model_suite as suite

GRAPH = ("Graph capturing finished in 2 secs\n- Mode: FULL_AND_PIECEWISE\n"
         "**CUDAGraph Stats:**\n| 1 | 1 | 0 | FULL | 12 |\n| 6 | 8 | 2 | PIECEWISE | 2 |\n")


class PairedGate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.calls = []
        self.drift = False
        self.plugin = {"__init__.py": "a"*64, "attention/flash_attn.py": "b"*64}

    def launch(self, case, root, out, *, devices, startup_timeout):
        self.assertEqual(devices, [2, 3])
        self.assertTrue(case["verify_graphs"] and case["probe_logprobs"])
        self.assertEqual(case["kv_cache_dtype"], "fp8")
        self.calls.append((case["id"], case["eager"]))
        kv = gate.LANES[self.arch][0]
        case = dict(case, kv_cache_dtype=kv)
        name = f"ci-{case['id']}-{len(self.calls):032x}"
        model = str(root / case["path"])
        cmd = suite.server_argv(case, model, 8000, name)
        self.assertNotIn("--max-num-seqs", cmd)
        frontend = "rust" if case["rust"] else "python"
        log = (f"Frontend selection: frontend={frontend}\n"
               f"Initializing a V1 LLM engine (v0.36.0+dtk) with config: model={model!r}, tensor_parallel_size=2, "
               f"served_model_name={name}, "
               f"enforce_eager={case['eager']}, dtype=torch.bfloat16, kv_cache_dtype={kv}, "
               "speculative_config=SpeculativeConfig(method='mtp', num_spec_tokens=3)\n"
               f"attention | 36 | {case['attention_backend']} [kv_cache={kv}] | model.layers\n")
        if case["rust"]:
            log += "Launching Rust frontend\n"
        record = dict(id=case["id"], devices=devices, workers=2, tp=2, model_path=model, model_config_sha256="a"*64,
                      served_model_name=name, command=cmd, architectures=[self.arch]*2, requested_kv_cache_dtype="fp8",
                      kv_cache_dtype=kv, fp8_weights=False, weight_format=case["expected_weight_format"],
                      rust_requested=case["rust"], enable_expert_parallel=case.get("enable_expert_parallel", False),
                      runtime=suite.runtime_evidence(case, log, {}), sampling=suite.sampling_expectations(),
                      gates=dict.fromkeys((*suite.GATES, "sampling", "probe-logprobs"), "PASS"), verdict="PASS",
                      responses={g: {"usage": {"prompt_tokens": 9}, "choices": ["ok"]} for g in suite.GATES[1:]})
        if case.get("mtp"):
            record["gates"]["MTP"] = "PASS"
            record["speculation"] = dict(drafts=3, draft_tokens=9, accepted_tokens=3, accepted_by_position=[2, 1, 0])
        if not case["eager"]:
            log += GRAPH
            record["graphs"] = suite.graph_evidence(log)
            record["gates"]["G5-graph"] = "PASS"
        texts = [" 3", " 9\n" if self.drift and len(self.calls) == 2 else " 9."]
        rows = [dict(prompt=prompt, model=name, finish_reason="stop",
                     usage=dict(prompt_tokens=5, completion_tokens=1, total_tokens=6))
                for prompt in suite.GRAPH_PROMPTS]
        record.update(graph_probes=texts, probe_receipts=dict(original=rows, replay=rows),
                      probe_logprobs=[[dict(token=t, logprob=-1,
                                            top_logprobs={t: -1, "b": -2, "c": -3, "d": -4, "e": -5})]
                                      for t in texts])
        out.mkdir(parents=True)
        (out / "server.log").write_text(log, encoding="utf-8")
        suite.write_json(out / "result.json", record)
        return record

    def execute(self, arch, *, mask="2,3", observed=None, plugin="0.36.0"):
        self.arch = arch
        out = self.root / arch
        versions = {"vllm": "0.36.0+dtk", "hcu-adapter": "0.4", "torch": "2", "hcu-vllm-das-plugin": plugin}
        def version(name):
            if versions[name] is None:
                raise suite.importlib.metadata.PackageNotFoundError(name)
            return versions[name]

        with patch.object(gate, "_plugin_sources", return_value=self.plugin), \
                patch.object(suite, "_device_arches", return_value=observed or [arch]*2), \
                patch.object(suite, "run_case", side_effect=self.launch), \
                patch.object(suite.importlib.metadata, "version", side_effect=version), \
                contextlib.redirect_stdout(io.StringIO()):
            rc = gate.main(["--arch", arch, "--devices", mask, "--model-root", str(self.root), "--out", str(out)])
        return rc, out

    def test_both_architectures_all_arms_and_explicit_only(self):
        cases = suite.load_models(gate.MANIFEST)
        self.assertEqual(suite.select_models(cases, []), ["q3-fp8", "glm53-sparse"])
        for arch, (dtype, ids) in gate.LANES.items():
            self.calls.clear()
            rc, out = self.execute(arch)
            report = gate.verify_report(out, arch, "2,3")
            self.assertEqual(rc, 0, report)
            self.assertEqual(report["kv_cache_dtype"], dtype)
            self.assertEqual(self.calls, [(mid, eager) for mid in ids for eager in (True, False)])
            self.assertEqual([row["id"] for row in report["cases"]], list(ids))

    def test_single_arm_pass_does_not_hide_token_difference_or_skip_next_case(self):
        self.drift = True
        rc, out = self.execute("gfx936")
        self.assertEqual(rc, 1)
        report = gate.verify_report(out, "gfx936", "2,3")
        self.assertEqual([row["verdict"] for row in report["cases"]], ["FAIL", "PASS"])
        self.assertEqual(report["cases"][0]["gates"]["G5-graph"], "FAIL")
        self.assertTrue(report["cases"][0]["token_differences"])

    def test_wrong_hardware_and_stale_directory_do_not_launch(self):
        for index, mask in enumerate(("2,2", "2", "2,3,4", "2,3")):
            with self.subTest(mask=mask):
                self.root /= str(index)
                rc, _ = self.execute("gfx936", mask=mask, observed=["gfx936", "gfx938"])
                self.assertEqual(rc, 1)
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    self.execute("gfx936")
        self.assertFalse(self.calls)

    def test_recheck_rejects_stale_summary_and_substitutions(self):
        rc, out = self.execute("gfx938")
        self.assertEqual(rc, 0)
        record = out / "paired" / gate.LANES["gfx938"][1][1] / "default"
        original = json.loads((record / "result.json").read_text())
        for mutation in ({"devices": [1, 2]}, {"architectures": ["gfx938", "gfx936"]},
                         {"kv_cache_dtype": "fp8_e5m2"}, {"weight_format": "fp8"},
                         {"command": original["command"] + ["--performance-mode", "interactivity"]},
                         {"speculation": dict(original["speculation"], accepted_tokens=0)},
                         {"probe_receipts": None}, {"sampling": []}, {"rust_requested": False}):
            suite.write_json(record / "result.json", dict(original, **mutation))
            with self.subTest(key=next(iter(mutation))), self.assertRaises(ValueError):
                gate.verify_report(out, "gfx938", "2,3")
        suite.write_json(record / "result.json", original)
        log = (record / "server.log").read_text()
        for text in ("FLASHMLA", "PIECEWISE", "Launching Rust frontend", "v0.36.0+dtk", original["served_model_name"]):
            (record / "server.log").write_text(log.replace(text, "wrong"))
            with self.subTest(text=text), self.assertRaises(ValueError):
                gate.verify_report(out, "gfx938", "2,3")
        (record / "server.log").write_text(log)
        (record / "result.json").unlink()
        with self.assertRaises(ValueError):
            gate.verify_report(out, "gfx938", "2,3")

    def test_missing_or_stale_plugin_fails_before_model_load(self):
        for arch, version in (("gfx936", None), ("gfx938", "0.33.0")):
            rc, out = self.execute(arch, plugin=version)
            self.assertEqual(rc, 1)
            self.assertIn("hcu-vllm-das-plugin", json.loads((out / "g5.json").read_text())["error"])
        self.assertFalse(self.calls)

    def test_same_package_version_different_plugin_source(self):
        rc, out = self.execute("gfx936")
        self.assertEqual(rc, 0)
        report = gate.verify_report(out, "gfx936", "2,3")
        self.assertEqual(report["plugin_python"]["files"], 2)
        self.assertEqual(report["plugin_python"], gate._plugin_digest(dict(reversed(self.plugin.items()))))
        self.plugin["attention/flash_attn.py"] = "c"*64
        suite.write_json(out / "paired/plugin-python.json", self.plugin)
        with self.assertRaises(ValueError):
            gate.verify_report(out, "gfx936", "2,3")
