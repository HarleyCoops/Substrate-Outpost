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
            self.assertEqual(
                set(job), {"action", "session", "prompt", "max_tokens", "depth", "request_budget"}
            )
            self.assertFalse(job["request_budget"])
            self.assertEqual(job["max_tokens"], 3072)
            self.assertEqual(job["depth"], "max")
            self.assertNotIn("998877", str(job))
            self.assertNotIn("secretselector", str(job))
            seen.append(job["session"])
            return {
                "ok": True,
                "answer": "998877",
                "calls": 0,
                "turns": [{"samples": 4, "route_id": "trace",
                           "reasoning_depth": 128, "answer_prefilled": False}],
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
            self.assertTrue(all(x["unassisted_in_budget"] for x in result["results"]))
            self.assertEqual(
                result,
                json.loads(
                    next(Path(tmp).glob("experiments/*/pilot.json")).read_bytes()
                ),
            )

    def test_budget_includes_retries_and_distinguishes_prefill(self):
        def ask(job):
            self.assertEqual(job["depth"], "low")
            return {"ok": True, "answer": "1", "turns": turns}

        with tempfile.TemporaryDirectory() as tmp:
            def submit():
                return run([("task", "prompt", [[1]])], Path(tmp), ask, 3072, depth="low")

            normal = {"samples": 3072, "reasoning_depth": 16, "answer_prefilled": False}
            for turns, expected in (
                ([normal], True),
                ([normal, normal], False),
                ([normal | {"answer_prefilled": True}], False),
                ([], False),
            ):
                row, = submit()["results"]
                self.assertTrue(row["correct"])
                self.assertEqual(row["unassisted_in_budget"], expected)
            turns = [normal | {"reasoning_depth": 128}]
            with self.assertRaisesRegex(ValueError, "requested depth"):
                submit()

    def test_exhausted_request(self):
        def exhausted(job):
            self.assertTrue(job["request_budget"])
            return {"ok": False, "budget_exhausted": True, "turns": [
                {"reasoning_depth": 16, "samples": 3072, "answer_prefilled": False}
            ]}

        with tempfile.TemporaryDirectory() as tmp:
            rows = [("task", "question", [[0]])]
            result = run(rows, Path(tmp), exhausted, 3072, depth="low", request_budget=True)
            row, = result["results"]
            self.assertEqual(row["status"], "budget_exhausted")
            self.assertFalse(row["unassisted_in_budget"])
            self.assertEqual(row["predictions"], 3072)
            with self.assertRaisesRegex(ValueError, "exceeded request budget"):
                run(rows, Path(tmp), exhausted, 1536, depth="low", request_budget=True)

    def test_tampered_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "007bbfb7.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "wrong ARC input"):
                list(load(Path(tmp)))


if __name__ == "__main__":
    unittest.main()
