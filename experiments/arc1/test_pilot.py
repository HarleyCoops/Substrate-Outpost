"""Offline tests. No dataset or rental required."""

import json
import tempfile
import unittest
from pathlib import Path

from pilot import load, parse, prompt, run, score


class ArcPilot(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(parse("001\n120\n"), [[0, 0, 1], [1, 2, 0]])
        for wrong in [
            "",
            "1\n23",
            "123\n\n456",
            "123 456",
            "1" * 31,
            "4\n" * 31,
            "５",
            "output\n23",
            "[[1]]",
            "4.0",
            "1,2",
        ]:
            self.assertIsNone(parse(wrong), wrong)

    def test_distinguish_reply_grid_exact(self):
        target = [[0, 1]]
        for ok, text, status in [
            (False, "01", "error"),
            (True, "", "empty"),
            (True, "answer 01", "invalid_grid"),
            (True, "1", "wrong"),
            (True, "00", "wrong"),
            (True, "01", "correct"),
        ]:
            row = score({"ok": ok, "answer": text}, target)
            self.assertEqual(row["status"], status)
            self.assertEqual(row["answered"], ok and bool(text))
            self.assertEqual(row["grid"], status in ["wrong", "correct"])
            self.assertEqual(row["correct"], status == "correct")

    def test_no_target_or_id_in_prompt(self):
        text = prompt([{"input": [[1]], "output": [[2]]}], [[3]])

        def ask(job):
            self.assertEqual(set(job), {"action", "session", "prompt", "max_tokens"})
            self.assertEqual(job["max_tokens"], 3072)
            self.assertNotIn("998877", str(job))
            self.assertNotIn("secretselector", str(job))
            seen.append(job["session"])
            return {
                "ok": True,
                "answer": "998877",
                "calls": 0,
                "turns": [{"samples": 4, "route_id": "trace"}],
            }

        seen = []
        with tempfile.TemporaryDirectory() as tmp:
            result = run(
                [("secretselector", text, [[9, 9, 8, 8, 7, 7]])] * 3,
                Path(tmp),
                ask,
                3072,
            )
            self.assertEqual(len(set(seen)), 3)
            self.assertTrue(all(x["correct"] for x in result["results"]))
            self.assertEqual(
                result,
                json.loads(
                    next(Path(tmp).glob("experiments/*/pilot.json")).read_bytes()
                ),
            )

    def test_tampered_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "007bbfb7.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "wrong ARC input"):
                list(load(Path(tmp)))


if __name__ == "__main__":
    unittest.main()
