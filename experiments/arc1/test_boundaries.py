"""Small local vocabulary fixtures for the ARC boundary audit."""

import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

from boundaries import MESSAGE, TOOL, summarize
from observe import HEADER


def pair(pos, winner, selected=None):
    row = bytearray(129280 * 4)
    struct.pack_into("<f", row, winner * 4, 12)
    pred = json.dumps({
        "selected": winner if selected is None else selected,
        "logp": -math.log(1 + (129280 - 1) * math.exp(-12)),
    }).encode()
    return (HEADER.pack(2, 0, pos, -1, len(pred)) + pred
            + HEADER.pack(4, 0, pos, -1, len(row)) + row)


class Boundaries(unittest.TestCase):
    def audit(self, pairs):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sample.obs"
            path.write_bytes(b"I4OBS001" + pairs)
            return summarize(path, {
                "trigger": "all-predictions",
                "window": {"start": 59},
                "sessions": [{"slot": 0, "end": 61, "generated": 2,
                              "unframed_prefix_tokens": 1, "stop": "max_tokens"}],
            })

    def test_message_and_tool(self):
        for tag, key in ((MESSAGE, "message"), (TOOL, "tool")):
            result = self.audit(pair(59, 101) + pair(60, tag))
            self.assertEqual(result["first_" + key + "_token"], 2)
            self.assertEqual(result["best"][key]["logit_gap"], 0)
            self.assertAlmostEqual(
                result["best"][key]["probability"], 1 / (1 + 129279 * math.exp(-12))
            )

    def test_cap_without_message(self):
        result = self.audit(pair(59, 101) + pair(60, 102))
        self.assertIsNone(result["first_message_token"])
        self.assertIsNone(result["first_tool_token"])
        self.assertEqual(result["best"]["message"]["logit_gap"], 12)
        self.assertAlmostEqual(
            result["best"]["message"]["probability"], 1 / (math.exp(12) + 129279)
        )

    def test_incomplete_misaligned_and_non_greedy(self):
        for bad in (pair(59, 101), pair(60, 101), pair(59, 101, 102)):
            with self.assertRaises(ValueError):
                self.audit(bad)
