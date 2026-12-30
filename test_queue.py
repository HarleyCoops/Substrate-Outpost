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
