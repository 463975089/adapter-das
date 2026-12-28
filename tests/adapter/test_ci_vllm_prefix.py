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

    def test_extension_compares_only_the_longer_prompt(self):
        def run(hits=(0, 64, 0, 128), sizes=(96, 151, 151, 151), mismatch=None):
            counts, salts = [0, 0], []

            def send(salt, extended=False):
                i = len(salts)
                self.assertEqual(extended, i > 0)
                salts.append(salt)
                counts[0] += hits[i]
                counts[1] += sizes[i]
                ids = [1 if extended else 2] * 8
                if mismatch == i:
                    ids[-1] = 3
                return dict(choices=[dict(finish_reason="length", token_ids=ids)],
                            usage=dict(prompt_tokens=sizes[i]))

            result = probe.measure(lambda: tuple(counts), send, extend=lambda s: send(s, True))
            self.assertEqual(salts[0], salts[1])
            self.assertNotEqual(salts[0], salts[2])
            self.assertEqual(salts[0], salts[3])
            return result

        self.assertEqual(run(), dict(hits=[0, 64, 0, 128], prompt_tokens=96,
                                     extended_tokens=151, identical_token_ids=True, verdict="PASS"))
        for hits in ((64, 64, 0, 128), (0, 0, 0, 128), (0, 64, 64, 128), (0, 64, 0, 0)):
            self.assertEqual(run(hits)["verdict"], "FAIL")
        for index, identical in enumerate(("isolated_replay", "warm_replay", "warm_isolated"), 1):
            result = run(mismatch=index)
            self.assertEqual(result["verdict"], "FAIL")
            expected = dict(warm_isolated=8, warm_replay=8, isolated_replay=8)
            expected[identical] = None
            self.assertEqual(result["first_mismatch_1based"], expected)
        for sizes in ((96, 96, 96, 96), (96, 150, 151, 151)):
            with self.assertRaisesRegex(ValueError, "continuation"):
                run(hits=(0, 64, 0, 64), sizes=sizes)

    def sweep(self, *, second_hit=256, shift_output=False, shift_input=False, replay_hits=384):
        counts = [0, 0]
        tokens = list(range(421))
        seen = []

        def generate(salt, prompt):
            i = len(seen)
            seen.append((salt, prompt))
            counts[0] += (0, 192, 0, replay_hits, 0, second_hit, 0, replay_hits)[i]
            counts[1] += len(prompt)
            actual = list(reversed(prompt)) if shift_input and i == 3 else prompt
            return dict(choices=[dict(prompt_token_ids=actual, finish_reason="length",
                                      token_ids=[int(shift_output and i >= 4)] * 8)],
                        usage=dict(prompt_tokens=len(prompt)))

        result = probe.sweep(lambda: tuple(counts), generate, tokens, 64)
        self.assertEqual([row[1] for row in seen], [tokens[:224], tokens, tokens, tokens,
                                                   tokens[:288], tokens, tokens, tokens])
        self.assertEqual(len({salt for salt, _ in seen}), 4)
        return result

    def test_adjacent_match_units_need_distinct_hits_and_a_stable_cold_reference(self):
        result = self.sweep()
        self.assertEqual(result["verdict"], "PASS")
        self.assertEqual([row["expected_warm_hits"] for row in result["boundaries"]], [192, 256])
        self.assertEqual(self.sweep(second_hit=192)["verdict"], "FAIL")
        self.assertEqual(self.sweep(replay_hits=383)["verdict"], "FAIL")
        self.assertEqual(self.sweep(replay_hits=192)["verdict"], "FAIL")
        drift = self.sweep(shift_output=True)
        self.assertTrue(all(row["verdict"] == "PASS" for row in drift["boundaries"]))
        self.assertFalse(drift["identical_cold_outputs"])
        self.assertEqual(drift["verdict"], "FAIL")
        with self.assertRaisesRegex(ValueError, "exact prefix"):
            self.sweep(shift_input=True)
        for tokens, unit in (([0] * 300, 64), ([True] * 400, 64), ([1] * 400, True)):
            with self.assertRaises(ValueError):
                probe.sweep(None, None, tokens, unit)

    def test_qwen_gate_is_present_on_both_runs(self):
        cases = suite.load_models(suite.DEFAULT_MANIFEST.with_name("vllm_qwen_mtp_v036.json"))
        self.assertTrue(all(case["verify_prefix_cache"] for case in cases))
        self.assertTrue(any(case.get("enable_mamba_shared_prefix_checkpoint") for case in cases))
        for gate in ("prefix-cache", "prefix-extension", "prefix-boundaries"):
            ok = dict(gates={gate: "PASS"})
            self.assertEqual(suite._paired_gates(ok, ok)[gate], "PASS")
            self.assertEqual(suite._paired_gates(ok, dict(gates={}))[gate], "FAIL")
