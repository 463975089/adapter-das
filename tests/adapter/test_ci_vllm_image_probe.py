# SPDX-License-Identifier: Apache-2.0
import base64
import unittest
import zlib

from tools.vllm_image_probe import probe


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

    @staticmethod
    def reply(answer, finish="stop", model="test"):
        return dict(model=model, usage=dict(prompt_tokens=82), choices=[
            dict(message=dict(content=answer), finish_reason=finish)])

    def test_reject_stale_truncated_empty_or_misrouted_responses(self):
        stale = probe("test", lambda _: self.reply("blue"))
        self.assertEqual(sum(row["passed"] for row in stale.values()), 1)
        for bad in [self.reply("blue", "length"), self.reply(None),
                    self.reply("blue", model="different")]:
            rows = probe("test", lambda _: bad)
            self.assertFalse(any(row["passed"] for row in rows.values()))
