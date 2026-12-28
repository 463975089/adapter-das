# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from unittest.mock import patch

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

    def measure(self, hits=(0, 64, 0), *, mismatch=False, invalid=False, extra=0,
                prompt=None, shift=False, output=1):
        counts, salts = [0, 0], []

        def generate(salt):
            counts[0] += hits[len(salts)]
            counts[1] += 96 + extra
            salts.append(salt)
            ids = [output] * 8
            if mismatch and len(salts) == 2:
                ids[-1] = 2
            if invalid:
                ids[1] = False
            echoed = list(range(96)) if prompt is None else prompt
            if shift and len(salts) == 2:
                echoed = echoed[::-1]
            return dict(choices=[dict(token_ids=ids, prompt_token_ids=echoed, finish_reason="length")],
                        usage=dict(prompt_tokens=96))

        result = probe.measure(lambda: tuple(counts), generate)
        self.assertEqual(salts[0], salts[1])
        self.assertNotEqual(salts[1], salts[2])
        return result

    def test_same_prompt_control(self):
        self.assertEqual(self.measure(), dict(hits=[0, 64, 0], prompt_tokens=96,
                                              cold_reference_sha256=probe._reference(list(range(96)), [1] * 8),
                                              identical_token_ids=True, verdict="PASS"))
        for hits in ((0, 0, 0), (32, 32, 0), (0, 32, 32)):
            self.assertEqual(self.measure(hits)["verdict"], "FAIL")
        self.assertEqual(self.measure(mismatch=True)["verdict"], "FAIL")
        for args in (dict(invalid=True), dict(extra=1), dict(hits=(0, 97, 0)), dict(shift=True),
                     dict(prompt=[True] * 96), dict(prompt=[1] * 95),
                     dict(hits=(0, 64, -1))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.measure(**args)

    def test_extension_compares_only_the_longer_prompt(self):
        def run(hits=(0, 64, 0, 128), sizes=(96, 151, 151, 151), mismatch=None, shift=None):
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
                echoed = list(range(sizes[i]))
                if i == shift:
                    echoed[0] += 1
                return dict(choices=[dict(finish_reason="length", token_ids=ids, prompt_token_ids=echoed)],
                            usage=dict(prompt_tokens=sizes[i]))

            result = probe.measure(lambda: tuple(counts), send, extend=lambda s: send(s, True))
            self.assertEqual(salts[0], salts[1])
            self.assertNotEqual(salts[0], salts[2])
            self.assertEqual(salts[0], salts[3])
            return result

        self.assertEqual(run(), dict(hits=[0, 64, 0, 128], prompt_tokens=96,
                                     cold_reference_sha256=probe._reference(list(range(151)), [1] * 8),
                                     extended_tokens=151, identical_token_ids=True, verdict="PASS"))
        with self.assertRaisesRegex(ValueError, "common input"):
            run(shift=0)
        with self.assertRaisesRegex(ValueError, "common input"):
            run(hits=(0, 97, 0, 128))
        with self.assertRaisesRegex(ValueError, "continuation"):
            run(shift=2)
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
        self.assertIsNone(drift["cold_reference_sha256"])
        self.assertEqual(drift["verdict"], "FAIL")
        with self.assertRaisesRegex(ValueError, "exact prefix"):
            self.sweep(shift_input=True)
        for tokens, unit in (([0] * 300, 64), ([True] * 400, 64), ([1] * 400, True)):
            with self.assertRaises(ValueError):
                probe.sweep(None, None, tokens, unit)

    def suffixes(self, *, unit=16, change=None, wrong_hit=None, mismatch=None):
        # 103 tokens end seven tokens past the last 16-token boundary.
        calls, counts = [], [0, 0]

        def generate(salt, prompt):
            n, i = divmod(len(calls), 4)
            n += 1
            calls.append(salt)
            self.assertEqual(prompt, list(range(55 if i == 0 else 96 + n)))
            counts[0] += (0, 48, 0, 80 if n == wrong_hit else 96)[i]
            counts[1] += len(prompt)
            out = [int(n == change)] * 8
            if n == mismatch and i == 3:
                out[2] += 1
            return dict(choices=[dict(prompt_token_ids=prompt, token_ids=out, finish_reason="length")],
                        usage=dict(prompt_tokens=len(prompt)))

        receipt = probe.sweep_suffixes(lambda: tuple(counts), generate, list(range(103)),
                                       list(range(103, 112)), unit)
        self.assertEqual(len(calls), 4 * unit)
        self.assertEqual(len(set(calls)), 2 * unit)
        for i in range(0, len(calls), 4):
            self.assertEqual(calls[i], calls[i + 1])
            self.assertEqual(calls[i], calls[i + 3])
        return receipt

    def test_suffix_sweep_checks_actual_lengths_partial_hits_and_replay(self):
        self.assertEqual(probe.suffix_layout(4160, 64), (2080, 2048, 4096))
        self.assertEqual(probe.suffix_layout(4161, 64), (2080, 2048, 4160))
        good = self.suffixes()
        self.assertEqual(good["verdict"], "PASS")
        self.assertEqual(good["cold_reference_sha256"], probe._reference(list(range(103)), [0] * 8))
        rows = good["suffixes"]
        self.assertEqual([r["extended_tokens"] for r in rows], list(range(97, 113)))
        self.assertTrue(all(r["hits"] == [0, 48, 0, 96] for r in rows))
        bad = self.suffixes(mismatch=9, wrong_hit=16)
        self.assertEqual(bad["verdict"], "FAIL")
        self.assertEqual([r["suffix_tokens"] for r in bad["suffixes"] if r["verdict"] == "FAIL"],
                         [9, 16])
        self.assertEqual(bad["suffixes"][8]["first_mismatch_1based"]["isolated_replay"], 3)
        for length, extra, unit in ((103, 8, 16), (95, 20, 16), (103, 9, True), (103, 9, 9)):
            with self.subTest(length=length, extra=extra, unit=unit), self.assertRaises(ValueError):
                probe.sweep_suffixes(None, None, list(range(length)), [1] * extra, unit)

    def test_suffix_tokenization_preserves_full_reference_and_omits_second_bos(self):
        original, tail = list(range(103)), list(range(103, 112))
        replies = [json.dumps(dict(tokens=ids)) for ids in (original, tail)]
        with patch.object(probe, "request", side_effect=replies) as request, \
                patch.object(probe, "sweep_suffixes") as sweep:
            probe.run("local", 8000, sweep_suffix_unit=16)
            self.assertEqual(sweep.call_args.args[2:], (original, tail, 16))
            first, second = request.call_args_list
            self.assertEqual(first.args[0], "http://127.0.0.1:8000/tokenize")
            self.assertEqual(first.args[1]["model"], "local")
            self.assertNotIn("add_special_tokens", first.args[1])
            self.assertIs(second.args[1]["add_special_tokens"], False)
        with self.assertRaises(ValueError):
            probe.run("local", 8000, sweep_match_unit=16, sweep_suffix_unit=16)

    def test_paired_suffix_gate_cannot_hide_a_single_different_cold_output(self):
        def arm(data):
            return dict(gates={"prefix-suffixes": "PASS"}, prefix_suffixes=data)

        good = self.suffixes()
        self.assertEqual(suite._paired_gates(arm(good), arm(good))["prefix-suffixes"], "PASS")
        rows = good["suffixes"]
        for bad in (self.suffixes(change=16), self.suffixes(mismatch=9),
                    dict(good, suffixes=rows[:-1]), dict(good, suffixes=rows[:-1] + rows[:1]),
                    dict(good, suffixes=rows[:-1] + [dict(rows[-1], hits=[0, 48, 0, 80])]),
                    dict(good, suffixes=rows[:-1] + [dict(rows[-1], extended_tokens=111)]),
                    dict(good, cold_reference_sha256="0" * 64)):
            self.assertEqual(suite._paired_gates(arm(good), arm(bad))["prefix-suffixes"], "FAIL")
        self.assertEqual(suite._paired_gates(arm(good), dict(gates={}))["prefix-suffixes"], "FAIL")
        legacy = dict(gates={"prefix-boundaries": "PASS"}, prefix_boundaries=self.sweep())
        self.assertEqual(suite._paired_gates(legacy, legacy)["prefix-suffixes"], "FAIL")

    def test_qwen_gate_is_present_on_both_runs(self):
        cases = suite.load_models(suite.DEFAULT_MANIFEST.with_name("vllm_qwen_mtp_v036.json"))
        self.assertTrue(all(case["verify_prefix_cache"] for case in cases))
        self.assertTrue(any(case.get("enable_mamba_shared_prefix_checkpoint") for case in cases))
        for gate in ("prefix-cache", "prefix-extension", "prefix-boundaries"):
            key = gate.replace("-", "_")
            report = self.sweep() if gate == "prefix-boundaries" else self.measure()
            ok = {"gates": {gate: "PASS"}, key: report}
            self.assertEqual(suite._paired_gates(ok, ok)[gate], "PASS")
            self.assertEqual(suite._paired_gates(ok, dict(gates={}))[gate], "FAIL")
            for bad in (None, {}, dict(report, cold_reference_sha256=""),
                        dict(report, cold_reference_sha256="1" * 64), dict(report, verdict="FAIL")):
                self.assertEqual(suite._paired_gates(ok, {**ok, key: bad})[gate], "FAIL")
            if gate == "prefix-boundaries":
                other = {**ok, key: dict(report, match_unit=128)}
                self.assertEqual(suite._paired_gates(ok, other)[gate], "FAIL")

    def test_matching_per_server_verdicts_cannot_hide_a_changed_long_prompt_or_output(self):
        def arm(**kwargs):
            return dict(gates={"prefix-cache": "PASS"}, prefix_cache=self.measure(**kwargs))

        for other in (arm(output=2), arm(prompt=list(reversed(range(96))))):
            self.assertEqual(other["prefix_cache"]["verdict"], "PASS")
            self.assertEqual(suite._paired_gates(arm(), other)["prefix-cache"], "FAIL")
        self.assertEqual(suite._paired_gates(arm(), arm(hits=(0, 32, 0)))["prefix-cache"], "PASS")
