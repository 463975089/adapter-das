# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the FA batch probe and online replay diagnostics."""

import json
import unittest
from copy import deepcopy

from tools.vllm_batch_probe import GROUPS, STEPS, validate
from tools.vllm_chat_replay import replay


def reports(eager=False):
    rows = []
    for group in GROUPS:
        worker = dict(invariant=True, fa=True,
                      batches=[([5], "NONE" if eager else "PIECEWISE"),
                               ([1] * len(group), "NONE" if eager else "FULL")])
        outputs = {i: dict(input=[i], tokens=[0] * STEPS,
                           scores=[{j: -float(j) for j in range(5)} for _ in range(STEPS)])
                   for i in group if i < 2}
        rows.append(dict(group=group, workers=[worker, deepcopy(worker)], outputs=outputs))
    return rows


class BatchProbeTests(unittest.TestCase):
    def test_valid_windows(self):
        for eager in (True, False):
            validate(reports(eager), 2, eager)

    def test_no_serialized_or_missing_graph_pass(self):
        for mode in ("NONE", "FULL"):
            rows = reports()
            for w in rows[2]["workers"]:
                w["batches"] = [([1], mode)] * 3
            with self.assertRaisesRegex(ValueError, "joint decode"):
                validate(rows, 2, False)
        with self.assertRaises(ValueError):
            validate(reports(True), 2, False)
        with self.assertRaises(ValueError):
            validate(reports(), 2, True)

    def test_every_worker_must_be_active(self):
        for key in ("invariant", "fa"):
            for ranks in ([1], [0, 1]):
                rows = reports()
                for rank in ranks:
                    rows[1]["workers"][rank][key] = False
                with self.assertRaises(ValueError):
                    validate(rows, 2, False)

    def test_token_input_and_score_checks(self):
        for change in ("input", "token", "signed_zero", "nonfinite", "missing", "candidate"):
            with self.subTest(change):
                rows = reports()
                target = rows[3]["outputs"][1]
                scores = target["scores"][2]
                if change == "input":
                    target["input"] = [9]
                elif change == "token":
                    target["tokens"][3] = 1
                elif change == "signed_zero":
                    scores[0] = 0.0
                elif change == "nonfinite":
                    scores[4] = float("inf")
                elif change == "missing":
                    del rows[3]["outputs"][1]
                else:
                    scores[8] = scores.pop(4)
                with self.assertRaises(ValueError):
                    validate(rows, 2, False)


class ChatReplayTests(unittest.TestCase):
    body = {"model": "test", "max_tokens": 8}

    @staticmethod
    def reply(request, ids=(1, 2), answer="private", finish="stop"):
        choice = dict(finish_reason=finish, token_ids=list(ids),
                      message=dict(content=answer, reasoning="private reasoning"))
        return dict(id=request["cache_salt"], model="test", choices=[choice],
                    usage={"completion_tokens": len(ids)})

    def test_unique_salt_and_no_plaintext(self):
        result = replay(self.reply, self.body, 3, 2)
        self.assertTrue(result["identical_complete"])
        self.assertEqual([r["wave"] for r in result["requests"]], [0, 1, 1, 1, 2, 2, 2])
        self.assertEqual(len({r["receipt_sha256"] for r in result["requests"]}), 7)
        self.assertNotIn("private", json.dumps(result))
        self.assertNotIn("cache_salt", self.body)

    def test_first_divergence_prefix_and_text_only(self):
        for ids, expected in [((1, 2, 3), 3), ((1, 3), 2), ((1, 2), None)]:
            calls = iter([False, True])

            def send(request):
                if next(calls):
                    return self.reply(request, ids, "```python")
                return self.reply(request)

            result = replay(send, self.body, 1, 1)
            self.assertEqual(result["first_token_difference_1based"], expected)
            self.assertEqual(result["odd_fences"], 1)
            self.assertEqual(result["variants"], 2)
            self.assertFalse(result["identical_complete"])

    def test_failures_do_not_discard_other_receipts(self):
        calls = iter(range(5))

        def send(request):
            i = next(calls)
            if i == 1:
                raise TimeoutError("private detail")
            if i == 2:
                return 503
            return self.reply(request, finish="length" if i == 3 else "stop")

        result = replay(send, self.body, 4, 1)
        self.assertEqual(len(result["requests"]), 5)
        self.assertEqual((result["errors"], result["incomplete"]), (2, 1))
        self.assertFalse(result["identical_complete"])
        self.assertNotIn("private", json.dumps(result))

    def test_duplicate_or_invalid_responses_never_pass(self):
        for change in (dict(id="fixed"), dict(id=""), dict(model="another"),
                       dict(usage={"completion_tokens": 1}), dict(choices=[])):
            result = replay(lambda req: dict(self.reply(req), **change), self.body, 1, 1)
            self.assertGreater(result["errors"], 0)
            self.assertFalse(result["identical_complete"])
        for ids in ([], [True], [-1], [1] * 9):
            result = replay(lambda req: self.reply(req, ids), self.body, 1, 1)
            self.assertEqual(result["errors"], 2)
        for args in (dict(answer=""), dict(finish="length")):
            result = replay(lambda req: self.reply(req, **args), self.body, 1, 1)
            self.assertEqual(result["incomplete"], 2)
            self.assertFalse(result["identical_complete"])
