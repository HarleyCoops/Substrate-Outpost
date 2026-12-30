import fcntl
import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import chat
import station
from common import save


class Chat(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.queue = self.root / "queue"
        self.queue.mkdir()
        self.pending = self.queue / "ssh-lab.pending"
        save(self.root / "status.json", {"state": "busy", "pid": os.getpid()})
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.errors = self.enterContext(redirect_stderr(io.StringIO()))

    def run_client(self, text, step):
        with (
            patch("sys.stdin", io.StringIO(text)),
            patch("chat.time.sleep", side_effect=step),
        ):
            return chat.chat(self.root, "lab")

    def complete(self, _):
        (request,) = self.queue.glob("*.request")
        job = json.loads(request.read_bytes())
        self.assertEqual(job["action"], "ask")
        self.assertEqual(job["session"], "lab")
        self.assertEqual(json.loads(self.pending.read_bytes()), request.stem)
        busy = request.with_suffix(".busy")
        request.rename(busy)
        reply = station.handle(self.root / "state/lab", job, None, None, None)
        save(busy.with_suffix(".result"), reply)
        busy.unlink()

    @patch("station.ask")
    def test_same_session_paste_and_visible_answers(self, ask):
        ask.return_value = {
            "ok": True,
            "answer": "527",
            "verified": True,
            "reasoning_preview": "hidden",
            "actions": ["raw tool payload"],
        }
        rc = self.run_client(
            "/help\n/status\n\nhello\n/paste\none\ntwo\n/end\n/exit\n", self.complete
        )
        self.assertEqual(rc, 0)
        self.assertEqual(
            [call.args[2:] for call in ask.call_args_list],
            [
                (self.root / "state/lab", "hello", None),
                (self.root / "state/lab", "one\ntwo", None),
            ],
        )
        out = self.output.getvalue()
        self.assertEqual(out.count("527"), 2)
        self.assertIn("busy", out)
        self.assertNotIn("hidden", out)
        self.assertNotIn("raw tool payload", out)
        self.assertFalse(self.pending.exists())
        self.assertFalse(list(self.queue.glob("*.result")))

    def test_detach_resume_without_resubmission(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_client("run once\n", KeyboardInterrupt)
        self.assertTrue(self.pending.exists())
        (request,) = self.queue.glob("*.request")
        result = request.with_suffix(".result")
        request.unlink()
        save(result, {"ok": True, "answer": "done", "verified": True})
        self.assertEqual(self.run_client("/exit\n", AssertionError), 0)
        self.assertIn("done", self.output.getvalue())
        self.assertIn("Reconnecting", self.errors.getvalue())
        self.assertFalse(self.pending.exists())
        self.assertFalse(list(self.queue.glob("*.request")))

    def test_interrupted_staging_never_replays(self):
        save(self.pending, "interrupted")
        save(self.queue / "interrupted.in", {"action": "ask"})
        with self.assertRaisesRegex(ValueError, "before submission"):
            self.run_client("", AssertionError)
        self.assertFalse(self.pending.exists())
        self.assertFalse(list(self.queue.glob("*.request")))

    @patch("station.ask", return_value={"ok": False, "error": "oops\x1b[2J"})
    def test_error_stops_piped_prompts_and_strips_escape(self, ask):
        self.assertEqual(self.run_client("first\nsecond\n", self.complete), 1)
        ask.assert_called_once()
        self.assertIn("oops", self.errors.getvalue())
        self.assertNotIn("\x1b", self.errors.getvalue())
        self.assertFalse(self.pending.exists())

    def test_stale_worker_bad_session_and_exclusive_chat(self):
        with self.assertRaises(ValueError):
            chat.chat(self.root, "../../etc")
        with (self.queue / "ssh-lab.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaisesRegex(ValueError, "already open"):
                self.run_client("hello\n", AssertionError)
        (self.root / "exitcode").touch()
        with self.assertRaisesRegex(ValueError, "unavailable"):
            self.run_client("hello\n", AssertionError)
        self.assertFalse(list(self.queue.glob("*.request")))

    def test_unfinished_paste_is_discarded(self):
        self.assertEqual(self.run_client("/paste\npartial\n", AssertionError), 0)
        self.assertFalse(list(self.queue.glob("*.request")))
