# SPDX-License-Identifier: Apache-2.0
import base64
import struct
import unittest
import zlib

from tools.vllm_image_probe import check_sizes, probe


class ImageProbeTests(unittest.TestCase):
    def test_image_is_the_only_changing_input(self):
        requests = []

        def post(data):
            image = data["messages"][0]["content"].pop(0)["image_url"]["url"]
            requests.append(data)
            png = base64.b64decode(image.split(",")[1])
            pixels = zlib.decompress(png[png.index(b"IDAT") + 4:])
            name = ["red", "green", "blue"][pixels[1:4].index(255)]
            return self.reply(name.upper() + ".")

        rows = probe("test", post)
        self.assertEqual(set(rows), {"red", "green", "blue"})
        self.assertTrue(all(row["passed"] for row in rows.values()))
        self.assertEqual(requests, [requests[0]] * 3)

    def test_two_resolutions_require_all_six_answers(self):
        sizes = []

        def post(data):
            url = data["messages"][0]["content"][0]["image_url"]["url"]
            png = base64.b64decode(url.split(",")[1])
            width, height = struct.unpack(">II", png[16:24])
            self.assertEqual(width, height)
            sizes.append(width)
            pixels = zlib.decompress(png[png.index(b"IDAT") + 4:])
            self.assertEqual(len(pixels), height * (1 + width * 3))
            name = ["red", "green", "blue"][pixels[1:4].index(255)]
            return self.reply("private text" if len(sizes) == 6 else name)

        report, passed = check_sizes("test", post, [224, 448])
        self.assertEqual(sizes, [224] * 3 + [448] * 3)
        self.assertFalse(passed)
        self.assertTrue(all(row["passed"] for row in report[224].values()))
        self.assertEqual(report[448]["green"]["observed"], "other")
        self.assertNotIn("private text", str(report))

    @staticmethod
    def reply(answer, finish="stop", model="test"):
        return dict(model=model, usage=dict(prompt_tokens=82), choices=[
            dict(message=dict(content=answer), finish_reason=finish)])

    def test_reject_stale_truncated_empty_or_misrouted_responses(self):
        stale = probe("test", lambda _: self.reply("blue"))
        self.assertEqual(sum(row["passed"] for row in stale.values()), 1)
        for bad in [self.reply("blue", "length"), self.reply(None), self.reply("blue..."),
                    self.reply("blue", model="different")]:
            rows = probe("test", lambda _: bad)
            self.assertFalse(any(row["passed"] for row in rows.values()))
