# SPDX-License-Identifier: Apache-2.0
"""Nightly vLLM upstream coverage must include both allocation widths."""
import json
from pathlib import Path
import tempfile
import unittest

from tools import vllm_upstream_gate as gate
from tools import vllm_upstream_matrix as matrix


class MatrixTests(unittest.TestCase):
    def setUp(self):
        manifest = gate.DEFAULT_MANIFEST
        self.single = json.loads(manifest.read_text())
        self.pair = json.loads(manifest.with_name("vllm_l15_preload_tp2_v036.json").read_text())
        self.jobs = matrix.plan(self.single, self.pair, "1,3,4,5")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.codes = dict.fromkeys(self.jobs, 0)
        for name, (_, manifest) in self.jobs.items():
            cases = {}
            for case, env in gate.trials(manifest["cases"], {}):
                cases[case["id"]] = {
                    "mode": case["mode"], "custom_ops": env.get("VLLM_HCU_USE_CUSTOM_OPS"),
                    "collected": case["nodeids"], "results": dict.fromkeys(case["nodeids"], "PASS"),
                    "returncode": 0, "verdict": "PASS",
                }
            gate.write_json(self.root / name / "summary.json", {
                "cases": cases, "items": dict.fromkeys(cases, "PASS"), "verdict": "PASS",
                "runtime": {"core_sha256": "a" * 64}, "upstream_commit": manifest["commit"],
            })

    def summary(self):
        return matrix.summarize(self.jobs, self.root, self.codes)

    def test_exact_union_with_fallbacks_and_disjoint_masks(self):
        result = self.summary()
        self.assertEqual(result["devices"], {"part0": "1", "part1": "3", "tp2": "4,5"})
        self.assertEqual(result["verdict"], "PASS")
        expected = [case for data in (self.single, self.pair) for case, _ in gate.trials(data["cases"], {})]
        self.assertCountEqual(result["items"], [c["id"] for c in expected])
        self.assertEqual(result["executions"], sum(len(c["nodeids"]) for c in expected))
        self.assertEqual(result["distinct"], len({n for c in expected for n in c["nodeids"]}))

    def test_missing_tp2_or_failed_worker_cannot_pass(self):
        self.codes["part1"] = 1
        self.assertEqual(self.summary()["verdict"], "FAIL")
        self.codes["part1"] = 0
        (self.root / "tp2" / "summary.json").unlink()
        result = self.summary()
        self.assertEqual(result["verdict"], "FAIL")
        self.assertEqual(result["items"]["preload-tp2"], "FAIL")

    def test_green_exit_does_not_hide_drift_or_skips(self):
        path = self.root / "part0" / "summary.json"
        original = path.read_text()
        for error in ("wrong-fallback", "skip", "commit", "mixed-wheel", "missing-group"):
            with self.subTest(error=error):
                report = json.loads(original)
                cases = report["cases"]
                key = next(k for k in cases if k.endswith("-fallback"))
                if error == "wrong-fallback":
                    cases[key]["custom_ops"] = None
                elif error == "skip":
                    cases[key]["results"][cases[key]["collected"][0]] = "SKIP"
                elif error == "commit":
                    report["upstream_commit"] = "0" * 40
                elif error == "mixed-wheel":
                    report["runtime"]["core_sha256"] = "b" * 64
                else:
                    del cases[key]
                gate.write_json(path, report)
                self.assertEqual(self.summary()["verdict"], "FAIL")

    def test_reject_bad_reservations_and_cross_version_plan(self):
        for mask in ("0", "0,1", "0,1,0", "0,1,00", "0,1,-1"):
            with self.assertRaises(gate.GateError):
                matrix.plan(self.single, self.pair, mask)
        with self.assertRaises(gate.GateError):
            matrix.plan(self.single, dict(self.pair, commit="a" * 40), "0,1,2")
