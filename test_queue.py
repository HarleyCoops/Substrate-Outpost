"""Exercise the real file queue with a local transport, without a cloud account."""

import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path

import station
from common import digest, save


class RoundTrip(unittest.TestCase):
    def test_checkpoint_restart(self):
        cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                work = Path("state/a/work")
                work.mkdir(parents=True)
                (work / "receipt.txt").write_text("restart test")
                state = work.parent / "sessions"
                state.mkdir()
                (state / "a.jsonl").write_text("{}")
                t = threading.Thread(
                    target=station.serve, args=(None, None, {}), daemon=True
                )
                t.start()
                try:
                    for _ in range(50):
                        if Path("status.json").exists():
                            break
                        time.sleep(0.03)
                    for i, (op, session) in enumerate(
                        [("sync", "a"), ("restore", "b"), ("fetch", "b")]
                    ):
                        item = Path("queue") / str(i)
                        job = {"action": op, "session": session}
                        if op == "restore":
                            file = item.with_suffix(".tgz")
                            shutil.copyfile("queue/0.tgz", file)
                            job["sha"] = digest(file)
                        if op == "fetch":
                            job["path"] = "receipt.txt"
                        save(item.with_suffix(".request"), job)
                        f = item.with_suffix(".result")
                        for _ in range(100):
                            if f.is_file():
                                break
                            time.sleep(0.03)
                        self.assertTrue(json.loads(f.read_bytes())["ok"])
                    self.assertEqual(Path("queue/2.tgz").read_text(), "restart test")
                    self.assertEqual(Path("state/b/sessions/a.jsonl").read_text(), "{}")
                finally:
                    Path("stop").touch()
                    t.join(4)
                    self.assertFalse(t.is_alive())
            finally:
                os.chdir(cwd)

    def test_independent_sessions_overlap_with_ordered_writes(self):
        from unittest.mock import patch

        cwd = Path.cwd()
        overlap = threading.Barrier(2, timeout=4)
        started = []
        finished = []

        def handle(session, job, *args):
            n = job["num"]
            started.append(n)
            if n in (0, 2):
                overlap.wait()
            if n == 1 and 0 not in finished:
                raise ValueError("concurrent writes to the same session")
            finished.append(n)
            return {"num": n}

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(station, "handle", handle),
        ):
            os.chdir(tmp)
            try:
                queue = Path("queue")
                queue.mkdir()
                for n, key in enumerate(["a", "a", "b"]):
                    p = queue / f"{n}.request"
                    save(p, {"session": key, "action": "ask", "num": n})
                    os.utime(p, (n + 1, n + 1))
                thread = threading.Thread(
                    target=station.serve, args=(None, None, {}, 2), daemon=True
                )
                thread.start()
                try:
                    for _ in range(120):
                        if len(list(queue.glob("*.result"))) == 3:
                            break
                        time.sleep(0.05)
                    self.assertEqual(set(started[:2]), {0, 2})
                    self.assertEqual(started[-1], 1)
                    for n in range(3):
                        self.assertEqual(
                            json.loads((queue / f"{n}.result").read_bytes()),
                            {"num": n, "ok": True},
                        )
                finally:
                    Path("stop").touch()
                    thread.join(5)
                    self.assertFalse(thread.is_alive())
            finally:
                os.chdir(cwd)
