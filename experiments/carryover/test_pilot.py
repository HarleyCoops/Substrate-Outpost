import json
import tempfile
import unittest
from pathlib import Path

import pilot


class TestPilot(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(question=f"Problem {i}", answer="#### 99999") for i in range(1, 8)
        ]
        self.good = dict(
            ok=True,
            answer="#### 99999",
            calls=1,
            actions=[dict(id="a", ok=True)],
            turns=[dict(samples=30)],
        )

    def test_pairing(self):
        order = pilot.plan()["order"]
        self.assertEqual(len(order), 8)
        self.assertEqual({q for q, _ in order}, {3, 5, 6, 7})
        jobs = list(pilot.jobs(self.rows, "test"))
        self.assertEqual(len({j["session"] for j in jobs}), 8)
        prompts = {}
        for (q, arm), job in zip(order, jobs, strict=True):
            self.assertNotIn("99999", job["prompt"])
            self.assertTrue(job["prompt"].endswith("Problem " + str(q)))
            prompts[q, arm] = job["prompt"]
        for q in {3, 5, 6, 7}:
            self.assertEqual(
                prompts[q, "rule"], pilot.plan()["memory"] + "\n\n" + prompts[q, "base"]
            )

    def test_recovery(self):
        reject = dict(result={"error": "single expression required"})
        stats = pilot.score(
            dict(self.good, actions=[reject, *self.good["actions"]]), 99999
        )
        self.assertEqual(stats["rule_rejections"], 1)
        self.assertEqual(stats["grade"], "correct")
        self.assertEqual(stats["first_proposal"], "rejected")
        self.assertEqual(stats["executed"], 1)

    def test_skip_error_and_wrong(self):
        a = pilot.score(dict(self.good, actions=[], calls=0), 123)
        self.assertEqual((a["first_proposal"], a["grade"]), ("none", "wrong"))
        b = pilot.score(
            dict(self.good, actions=[dict(id="1", ok=False)], answer="?"), 1
        )
        self.assertEqual((b["grade"], b["execution_errors"]), ("unparsed", 1))
        self.assertEqual(pilot.score({"ok": False}, 1)["grade"], "incomplete")

    def test_progress_and_interruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "trial"
            answers = iter([self.good, {"ok": False}])
            with self.assertRaises(RuntimeError):
                pilot.run(self.rows, root, lambda job: next(answers))
            self.assertEqual(
                len(json.loads((root / "progress.json").read_bytes())["results"]), 2
            )
            self.assertFalse((root / "complete.json").exists())
            with self.assertRaises(FileExistsError):
                pilot.run(self.rows, root, lambda job: self.good)

    def test_fresh_sessions_and_no_content_in_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = pilot.run(self.rows, Path(tmp) / "trial", lambda job: self.good)
            self.assertEqual(len(report["results"]), 8)
            self.assertNotIn("99999", json.dumps(report))
            self.assertNotIn("Problem", json.dumps(report))
