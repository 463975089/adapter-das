# SPDX-License-Identifier: Apache-2.0
import unittest

from tools import vllm_model_suite as suite
from tools import vllm_prefix_probe as probe


class PrefixProbeTests(unittest.TestCase):
    def test_model_and_engine_scoping(self):
        labels = '{engine="1",model_name="Qwen"}'
        lines = [f"vllm:prefix_cache_{key}_total{labels} {count}.0"
                 for key, count in (("hits", 32), ("queries", 70))]
        text = "\n".join(lines)
        noisy = text + "\n" + text.replace('engine="1"', 'engine="0"')
        self.assertEqual(probe.counters(noisy, "Qwen", 1), (32, 70))
        for raw in (lines[0], text + "\n" + lines[1], text.replace("32.0", "nan"),
                    text.replace("32.0", "-1"), text.replace("Qwen", "other")):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                probe.counters(raw, "Qwen", 1)

    def measure(self, hits=(0, 64, 0), *, mismatch=False, invalid=False, extra=0):
        counts, salts = [0, 0], []

        def generate(salt):
            counts[0] += hits[len(salts)]
            counts[1] += 96 + extra
            salts.append(salt)
            ids = [1] * 8
            if mismatch and len(salts) == 2:
                ids[-1] = 2
            if invalid:
                ids[1] = False
            return dict(choices=[dict(token_ids=ids, finish_reason="length")],
                        usage=dict(prompt_tokens=96))

        result = probe.measure(lambda: tuple(counts), generate)
        self.assertEqual(salts[0], salts[1])
        self.assertNotEqual(salts[1], salts[2])
        return result

    def test_same_prompt_control(self):
        self.assertEqual(self.measure(), dict(hits=[0, 64, 0], prompt_tokens=96,
                                              identical_token_ids=True, verdict="PASS"))
        for hits in ((0, 0, 0), (32, 32, 0), (0, 32, 32)):
            self.assertEqual(self.measure(hits)["verdict"], "FAIL")
        self.assertEqual(self.measure(mismatch=True)["verdict"], "FAIL")
        for args in (dict(invalid=True), dict(extra=1), dict(hits=(0, 97, 0)),
                     dict(hits=(0, 64, -1))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.measure(**args)

    def test_qwen_gate_is_present_on_both_runs(self):
        cases = suite.load_models(suite.DEFAULT_MANIFEST.with_name("vllm_qwen_mtp_v036.json"))
        self.assertTrue(all(case["verify_prefix_cache"] for case in cases))
        ok = dict(gates={"prefix-cache": "PASS"})
        self.assertEqual(suite._paired_gates(ok, ok)["prefix-cache"], "PASS")
        self.assertEqual(suite._paired_gates(ok, dict(gates={}))["prefix-cache"], "FAIL")
