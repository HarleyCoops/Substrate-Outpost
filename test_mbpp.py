import json
import shutil
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import controller as c
import mbpp
from common import save


class Benchmark(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "lease-test"
        self.root.mkdir()
        save(
            self.root / "lease.json",
            {"stop_utc": (datetime.now(UTC) + timedelta(hours=2)).isoformat()},
        )
        self.problem = {
            "task_id": 1,
            "prompt": "increment",
            "test_list": ["assert f(1)==2", "assert f(2)==3", "assert f(99)==100"],
            "test_imports": [],
        }

    @unittest.skipUnless(
        shutil.which("bwrap") and Path("/usr/bin/python3.13").exists(), "Linux grader"
    )
    def test_isolation(self):
        src = b"def f(x):return x+1"
        self.assertEqual(mbpp.grade(src, [], "assert f(2)==3"), "pass")
        self.assertEqual(mbpp.grade(src, [], "assert f(2)==1"), "AssertionError")
        self.assertEqual(
            mbpp.grade(b"raise SystemExit(0)", [], "assert False"), "ExecutionError"
        )
        self.assertEqual(
            mbpp.grade(
                b"import os",
                [],
                'assert not os.path.exists("/home") and not os.path.exists("/proc")',
            ),
            "pass",
        )

    def test_repair_and_holdout(self):
        with (
            patch.object(mbpp, "agent_turn") as turn,
            patch.object(mbpp, "evaluate") as grade,
        ):
            grade.side_effect = [
                {
                    "lease": self.root.name,
                    "passed": False,
                    "development_pass": False,
                    "checks": ["pass", "AssertionError", "pass"],
                },
                {
                    "lease": self.root.name,
                    "passed": False,
                    "development_pass": True,
                    "checks": ["pass", "pass", "AssertionError"],
                },
            ]
            self.assertTrue(
                mbpp.task_run(
                    self.base, self.root, "id", Mock(), "validation", self.problem
                )
            )
            self.assertEqual(turn.call_count, 2)
            self.assertNotIn("f(99)", str(turn.call_args_list))
            self.assertNotIn("f(2)", turn.call_args_list[0].args[-1])
            self.assertIn("f(2)", turn.call_args_list[1].args[-1])
        result = json.loads((self.base / "validation/1/result.json").read_bytes())
        self.assertFalse(result["final_pass"])
        self.assertEqual(result["repairs"], 1)

    def test_attempt_cap_and_resume(self):
        result = {
            "lease": self.root.name,
            "passed": False,
            "development_pass": False,
            "checks": ["AssertionError"] * 3,
        }
        with (
            patch.object(mbpp, "agent_turn") as turn,
            patch.object(mbpp, "evaluate", return_value=result),
        ):
            mbpp.task_run(self.base, self.root, "id", Mock(), "test", self.problem)
            self.assertEqual(turn.call_count, 3)
        self.assertEqual(
            json.loads((self.base / "test/1/result.json").read_bytes())["repairs"], 2
        )

    def test_no_per_turn_timeout_on_worker_or_controller(self):
        import station

        task = self.base / "validation" / "1"
        with patch.object(c, "exchange", return_value={}) as submit:
            mbpp.agent_turn(Mock(), "sid", self.root, task, "mbpp-v-1", 1, "test")
        job = submit.call_args.args[3]
        self.assertIsNone(job["timeout"])
        self.assertIsNone(submit.call_args.kwargs["wait_s"])
        with patch.object(station, "ask") as ask:
            station.handle(task, job, None, None, None)
            self.assertIsNone(ask.call_args.kwargs["timeout"])
            del job["timeout"]
            station.handle(task, job, None, None, None)
            self.assertEqual(ask.call_args.kwargs["timeout"], 1200)

    def test_relaunch_preserves_evidence(self):
        for number in (1, 2, 3):
            task = self.base / "validation" / str(number)
            (task / "1").mkdir(parents=True)
            save(task / "incomplete.json", {"error": "ValueError"})
            folder = self.root / "requests" / str(number)
            folder.mkdir(parents=True)
            save(
                task / "1" / "ticket.json",
                {
                    "id": str(number),
                    "root": self.root.name,
                    "job": {"session": f"mbpp-v-{number}"},
                },
            )
            save(
                folder / "result.json",
                {
                    "ok": False,
                    "error": "TimeoutExpired: agent"
                    if number != 2
                    else "runtime failure",
                },
            )
            if number == 3:
                save(task / "1" / "grade.json", {"passed": True})
        mbpp.retry_timeouts(self.base, self.root)
        mbpp.retry_timeouts(self.base, self.root)
        task = self.base / "validation" / "1"
        self.assertEqual(mbpp.session_name("validation", task), "mbpp-v-1-retry1")
        self.assertTrue((task / "interrupted/run-1/ticket.json").exists())
        self.assertFalse((task / "1").exists())
        for number in (2, 3):
            self.assertTrue(
                (self.base / "validation" / str(number) / "1" / "ticket.json").exists()
            )

    def test_released_lease_resume_requires_release_receipt(self):
        task = self.base / "validation" / "12"
        attempt = task / "1"
        attempt.mkdir(parents=True)
        old = self.root.parent / "lease-previous"
        old.mkdir()
        save(
            attempt / "ticket.json",
            {"root": old.name, "id": "a123", "job": {"session": "mbpp-v-12"}},
        )
        mbpp.retry_timeouts(self.base, self.root, released=True)
        self.assertTrue(attempt.exists())
        (old / "released").write_text("TERMINATED\n")
        mbpp.retry_timeouts(self.base, self.root, released=True)
        self.assertFalse(attempt.exists())
        self.assertEqual(mbpp.session_name("validation", task), "mbpp-v-12-retry1")
        self.assertTrue((task / "interrupted/run-a123/ticket.json").exists())

    def test_ticket_retries_follow_same_request(self):
        client = Mock()
        ticket = self.base / "ticket.json"
        job = {"action": "ask", "session": "test", "prompt": "question"}

        def done(sid, remote, local, timeout):
            Path(local).write_text('{"ok":true}')

        client.download_file.side_effect = done
        with patch.object(c, "command", side_effect=["", OSError(), "", "done", ""]):
            with self.assertRaises(OSError):
                c.exchange(client, "sid", self.root, job, ticket=ticket)
            self.assertTrue(
                c.exchange(client, "sid", self.root, job, ticket=ticket)["ok"]
            )
            self.assertTrue(
                c.exchange(client, "sid", self.root, job, ticket=ticket)["ok"]
            )
            self.assertEqual(client.upload_file.call_count, 1)
            with self.assertRaises(ValueError):
                c.exchange(
                    client,
                    "sid",
                    self.root,
                    {**job, "prompt": "changed"},
                    ticket=ticket,
                )
