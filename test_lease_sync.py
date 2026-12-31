"""Offline coverage of continuous capture, private projection and shutdown."""

import hashlib
import io
import json
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import controller as c
import lease_capture as worker
import lease_hub as hub
import lease_recorder as lifecycle
import lease_sync as sync
import station


class Capture(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.state = self.root / "state"
        self.session = self.state / "private"
        self.path = self.session / "turns" / "abc" / "events.jsonl"
        self.path.parent.mkdir(parents=True)
        self.db = sync.database(self.root)
        self.addCleanup(self.db.close)

    def poll(self, replay=False):
        out = io.StringIO()
        cursors = {} if replay else dict(self.db.execute("SELECT * FROM offsets"))
        report = worker.collect(self.state, out, cursors)
        sync.ingest(self.db, out.getvalue().splitlines())
        return report

    def rows(self):
        return [
            (s, i, json.loads(d))
            for s, i, d in self.db.execute(
                "SELECT stream,seq,data FROM events ORDER BY rowid"
            )
        ]

    def test_terminal_viewer_only_prints_new_visible_content(self):
        import inspect_chat

        args = SimpleNamespace(full=True, last=0)
        msg = {
            "role": "assistant",
            "timestamp": 1700000000000,
            "content": [
                {"type": "thinking", "text": "hidden"},
                {"type": "text", "text": "answer\x1b[31m"},
                {"type": "toolCall", "name": "read", "arguments": {"path": "report"}},
            ],
        }
        data = (json.dumps({"type": "message", "message": msg}) + "\n").encode()
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            shown = inspect_chat.show(data + data[:-1], args, 0)
            self.assertEqual(shown, 1)
            self.assertEqual(inspect_chat.show(data, args, shown), 1)
        text = buf.getvalue()
        self.assertEqual(text.count("answer"), 1)
        self.assertIn("report", text)
        self.assertNotIn("hidden", text)
        self.assertNotIn("\x1b", text)

    def test_terminal_capture_resume_and_privacy(self):
        path = self.state / "interactive/sessions/chat.jsonl"
        path.parent.mkdir(parents=True)

        def entry(role, **fields):
            return (
                json.dumps({"type": "message", "message": {"role": role, **fields}})
                + "\n"
            )

        calls = [
            {
                "type": "toolCall",
                "name": "bash",
                "id": i,
                "arguments": {"cmd": "private"},
            }
            for i in ("a", "b")
        ]
        path.write_text(
            entry("user", content="private prompt")
            + entry(
                "assistant",
                stopReason="toolUse",
                content=[{"type": "thinking", "text": "hidden"}, *calls],
            )
        )
        self.poll()
        self.assertEqual(
            [o["event"] for _, _, o in self.rows()], ["message", "message"]
        )
        with path.open("a") as f:
            for i in ("b", "a"):
                f.write(
                    entry(
                        "toolResult",
                        toolName="bash",
                        toolCallId=i,
                        isError=i == "a",
                        content="private result",
                    )
                )
            f.write(
                entry("assistant", stopReason="stop", content="private reply").rstrip()
            )
        self.assertEqual(self.poll()["partial_lines"], 1)
        with path.open("a") as f:
            f.write("\n")
        self.poll()
        self.poll()
        self.poll(replay=True)
        rows = self.rows()
        self.assertEqual(
            [o["event"] for _, _, o in rows],
            [
                "message",
                "message",
                "tool_execution_start",
                "tool_execution_end",
                "tool_execution_start",
                "tool_execution_end",
                "turn_end",
                "message",
                "turn_end",
            ],
        )
        self.assertEqual(rows[2][2]["call"], "b")
        self.assertEqual(rows[3][2]["output"], "private result")
        self.assertNotIn("hidden", json.dumps(rows))
        exported = list(hub.metadata(rows, b"k" * 32))
        self.assertEqual(exported[5]["status"], "failed")
        self.assertNotIn("private", json.dumps(exported))
        self.assertFalse(any(e["training_approved"] for e in exported))

    def test_defer_until_terminal_stop(self):
        folder = self.state / "interactive" / "sessions"
        folder.mkdir(parents=True)
        (folder.parent / ".publish-on-stop").touch()
        path = folder / "chat.jsonl"
        user = '{"type":"message","message":{"role":"user","content":"query"}}\n'
        final = (
            '{"type":"message","message":{"role":"assistant","stopReason":"stop"}}\n'
        )
        path.write_text(user)
        self.poll()
        self.assertEqual(self.rows(), [])
        path.write_text(user + final + user)
        self.poll()
        self.poll()
        self.assertEqual(len(self.rows()), 3)
        path.write_text(user + final + user + final)
        self.poll()
        self.assertEqual(len(self.rows()), 6)

    def test_terminal_avoids_duplicate_feeds_and_links(self):
        session = self.state / "interactive"
        saved = session / "sessions"
        saved.mkdir(parents=True)
        path = saved / "chat.jsonl"
        path.write_text(
            '{"type":"message","message":{"role":"user","content":"secret"}}\n'
        )
        (self.root / "routing").mkdir()
        self.poll()
        (self.root / "routing").rmdir()
        (session / "turns").mkdir()
        self.poll()
        (session / "turns").rmdir()
        path.rename(self.root / "other")
        path.symlink_to(self.root / "other")
        self.poll()
        self.assertEqual(self.rows(), [])

    def test_long_request_and_retry_before_agent_end(self):
        events = [
            {"type": "agent_start"},
            {
                "type": "message_end",
                "message": {"role": "user", "content": "private question"},
            },
        ]
        for i in [1, 2]:
            events.extend(
                [
                    {
                        "type": "tool_execution_start",
                        "toolCallId": str(i),
                        "toolName": "bash",
                        "args": {"code": "private command"},
                    },
                    {
                        "type": "tool_execution_end",
                        "toolCallId": str(i),
                        "toolName": "bash",
                        "isError": i == 1,
                        "result": {
                            "content": [{"type": "text", "text": "private output"}]
                        },
                    },
                ]
            )
        events.extend(
            [
                {"type": "auto_retry_start"},
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "text": "HIDDEN"},
                            {"type": "text", "text": "private answer"},
                        ],
                    },
                },
            ]
        )
        self.path.write_text("".join(json.dumps(e) + "\n" for e in events) + '{"type":')
        self.assertEqual(self.poll()["partial_lines"], 1)
        self.poll(replay=True)
        self.assertEqual(len(self.rows()), 8)
        with self.path.open("a") as f:
            f.write('"agent_end"}\n')
        self.poll()
        self.assertEqual(len(self.rows()), 9)
        raw = json.dumps(self.rows())
        self.assertIn("private output", raw)
        self.assertIn("private answer", raw)
        self.assertNotIn("HIDDEN", raw)
        public = list(hub.metadata(self.rows(), b"x" * 32))
        self.assertNotIn("private", json.dumps(public))
        self.assertFalse(any(r["training_approved"] for r in public))
        self.assertEqual([r["attempt"] for r in public[2:6]], [1, 1, 2, 2])
        self.assertEqual(public[3]["status"], "failed")
        self.assertEqual(public[6]["status"], "retry")

    def test_truncated_stream_invalid_line_and_rejection(self):
        self.path.write_text('invalid\n{"type":"agent_start"}\n')
        (self.session / "rejections.jsonl").write_text(
            '{"name":"secret-name","result":{"error":"private"}}\n'
        )
        self.assertEqual(self.poll()["invalid"], 1)
        self.path.write_text("")
        self.assertEqual(self.poll()["invalid"], 1)
        projected = list(hub.metadata(self.rows(), b"a" * 32))
        self.assertEqual(
            [r["status"] for r in projected if r["event"] == "rejection"], ["rejected"]
        )
        self.assertNotIn("secret-name", json.dumps(projected))

    def test_no_partial_commit(self):
        with self.assertRaises(ValueError):
            sync.ingest(self.db, ['["private",12,null]', "oops"])
        self.assertEqual(list(self.db.execute("SELECT * FROM offsets")), [])

    def test_real_worker_script_and_restore(self):
        for p in [
            "work/demo",
            "work/artifacts/render.mp4",
            "work/repo/runs/01_intent.json",
            "sessions/lab.jsonl",
            "work/repo/.git/config",
            "work/.env",
            "work/.venv/secret",
            "home/.prime/agent/models.json",
        ]:
            path = self.session / p
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(p)
        (self.session / "work" / "link").symlink_to(self.root)
        self.path.write_text('{"type":"agent_start"}\n')
        client = Mock()
        client.upload_file.side_effect = lambda sid, remote, src, timeout: (
            shutil.copyfile(src, remote)
        )
        client.download_file.side_effect = lambda sid, remote, dst, timeout: (
            shutil.copyfile(remote, dst)
        )

        def remote(client, sid, cmd, timeout):
            cmd = cmd.replace("./pa/python/bin/python3.12", "python3")
            return subprocess.check_output(
                ["bash", "-c", cmd], text=True, timeout=timeout
            )

        with (
            patch.object(c, "REMOTE", str(self.root)),
            patch.object(c, "command", remote),
        ):
            state = sync.cycle(client, "example", self.root, self.db, "", True)
        self.assertEqual(state["status"], "finished")
        self.assertEqual(state["events"], 1)
        self.assertEqual(state["checkpoint"]["failed"], 0)
        for location, expected in [("checkpoints", 4), ("recovery", 3)]:
            folder = self.root / location
            self.assertEqual(
                json.loads((folder / "manifest.json").read_text())["private"]["files"],
                expected,
            )
            dest = self.root / ("restored-" + location)
            station.unpack(folder / "private.tgz", dest, restore=True)
            self.assertEqual(len([p for p in dest.rglob("*") if p.is_file()]), expected)
            self.assertTrue((dest / "sessions/lab.jsonl").exists())
            self.assertTrue((dest / "work/artifacts/render.mp4").exists())
            self.assertFalse((dest / "work/link").exists())
        self.assertFalse(list(self.root.glob(".capture-*")))

    def test_outage_preserves_local_and_retries_upload(self):
        self.path.write_text('{"type":"agent_start"}\n')
        self.poll()
        with (
            patch.object(sync, "capture", return_value={"events": 1}),
            patch.object(sync, "checkpoint", return_value={"sessions": 1}) as backup,
            patch.object(
                hub,
                "publish",
                side_effect=[RuntimeError("private"), RuntimeError(), "revision"],
            ) as send,
        ):
            result = sync.cycle(None, "id", self.root, self.db, "owner/dataset", True)
            self.assertEqual(result["status"], "incomplete")
            self.assertNotIn("private", json.dumps(result))
            self.assertEqual(backup.call_count, 2)
            self.assertEqual(
                sync.upload(self.db, self.root, "owner/dataset")["published"], 1
            )
            self.assertEqual(
                sync.upload(self.db, self.root, "owner/dataset")["revision"], "revision"
            )
            self.assertEqual(send.call_count, 3)
            self.assertEqual(len(self.rows()), 1)

    def test_corrupt_transfer_keeps_last_good_archive(self):
        client = Mock()
        client.download_file.side_effect = lambda sid, remote, dst, timeout: Path(
            dst
        ).write_bytes(b"bad")
        dest = self.root / "last.tgz"
        dest.write_bytes(b"good")
        with (
            patch.object(c, "command", return_value='{"sha256":"wrong"}'),
            self.assertRaises(ValueError),
        ):
            sync.transfer(client, "id", "snapshot", dest, "lab")
        self.assertEqual(dest.read_bytes(), b"good")

    def test_lease_shutdown_order_and_idempotent_start(self):
        steps = []
        client = Mock()
        client.create.return_value.id = "sample"
        client.get.return_value.status = "TERMINATED"
        client.delete.side_effect = lambda sid: steps.append("delete")
        with patch.object(lifecycle.subprocess, "Popen") as popen:
            proc = popen.return_value
            proc.poll.return_value = None
            proc.returncode = 0
            proc.pid = 123

            def done(timeout):
                self.assertTrue((self.root / "finish").exists())
                (self.root / "collector.json").write_text('{"status":"finished"}')
                steps.append("final checkpoint")

            proc.wait.side_effect = done
            with (
                self.assertRaises(KeyboardInterrupt),
                c.lease(client, self.root, object()),
                lifecycle.Recorder(
                    ["watch"], self.root, "worker", time.time() + 240
                ) as rec,
            ):
                rec.start()
                rec.start()
                raise KeyboardInterrupt()
            popen.assert_called_once()
        self.assertEqual(steps, ["final checkpoint", "delete"])

    def test_failed_preflight_never_rents(self):
        client = Mock()
        with patch.object(c, "STATE", self.root), self.assertRaises(ValueError):
            c.supervise(client, {"trace_interval": 1}, True)
        client.create.assert_not_called()

    def test_additive_dataset_and_private_only(self):
        self.assertEqual(
            hub.with_live(
                hub.with_live("---\nconfigs:\n- config_name: traces\n---\nbody", "a/b"),
                "a/b",
            ).count("config_name: live"),
            1,
        )
        card = b"---\nconfigs:\n- config_name: traces\n---\nold"
        (self.root / "README.md").write_bytes(card)
        meta = {
            "schema": 1,
            "lineage": "original",
            "traces": 80,
            "files": {
                "README.md": hashlib.sha256(card).hexdigest(),
                "prior.parquet": "hash",
            },
        }
        (self.root / "manifest.json").write_text(json.dumps(meta))
        api = Mock()
        remote = SimpleNamespace(
            sha="old",
            private=False,
            siblings=[
                SimpleNamespace(rfilename=x)
                for x in ("README.md", "manifest.json", "prior.parquet")
            ],
        )
        api.dataset_info.return_value = remote
        api.hf_hub_download.side_effect = lambda repo, path, **kw: self.root / path
        api.create_commit.return_value.oid = "new"
        try:
            import huggingface_hub  # noqa: F401
        except ImportError:
            self.skipTest("Hub tests need requirements-recorder.txt")
        rows = [("private/id", 1, {"event": "agent_start"})]
        with patch.object(hub, "identity", return_value=api):
            with self.assertRaises(ValueError):
                hub.publish("a/b", rows, b"x" * 32)
            api.create_commit.assert_not_called()
            remote.private = True
            self.assertEqual(hub.publish("a/b", rows, b"x" * 32), "new")
            call = api.create_commit.call_args.kwargs
            self.assertEqual(call["parent_commit"], "old")
            updates = {op.path_in_repo: op.path_or_fileobj for op in call["operations"]}
            self.assertNotIn("prior.parquet", updates)
            updated = json.loads(updates["manifest.json"])
            self.assertEqual(updated["lineage"], "original")
            self.assertEqual(updated["files"]["prior.parquet"], "hash")
            path = next(p for p in updates if hub.SHARD.fullmatch(p))
            remote.siblings.append(SimpleNamespace(rfilename=path))
            (self.root / path).parent.mkdir(parents=True)
            (self.root / path).write_bytes(b"unrelated")
            with self.assertRaisesRegex(ValueError, "divergent"):
                hub.publish("a/b", rows, b"x" * 32)

    def test_paid_path_starts_recorder_and_finalizes_before_delete(self):
        client = Mock()
        client.volumes.get.return_value = SimpleNamespace(
            namespace="me",
            visibility=SimpleNamespace(value="PRIVATE"),
            head_checkpoint_id="head",
        )
        client.get_gpu_availability.return_value = [
            SimpleNamespace(gpu_type=c.GPU, available=True)
        ]
        client.get.return_value.status = "TERMINATED"
        client.create.return_value.id = "base"
        sequence = []
        client.start_background_job.side_effect = lambda *a: (
            sequence.append("worker"),
            SimpleNamespace(job_id="deployment"),
        )[1]
        client.delete.side_effect = lambda *a: sequence.append("delete")
        archive = self.root / "mock.tar"
        archive.touch()

        def start(*args, **kwargs):
            root, sid = c.active()
            self.assertEqual(sid, "base")
            self.assertIn(str(root.resolve()), args[0])
            self.assertIn(client.create.call_args.args[0].name, args[0])
            (root / "stop").touch()
            sequence.append("watch")
            proc = Mock(pid=422, returncode=0)
            proc.poll.return_value = None

            def wait(timeout):
                self.assertTrue((root / "finish").exists())
                self.assertLessEqual(timeout, lifecycle.RESERVE)
                (root / "collector.json").write_text('{"status":"finished"}')
                sequence.append("flush")

            proc.wait.side_effect = wait
            return proc

        with (
            patch.object(c, "STATE", self.root),
            patch.object(c, "setup"),
            patch.object(c, "check_lease"),
            patch.object(c, "command", return_value="booting"),
            patch.object(c, "pack", return_value=archive),
            patch.object(lifecycle, "settings", return_value=["watch"]),
            patch.object(lifecycle.subprocess, "Popen", side_effect=start),
        ):
            c.supervise(client, {"owner": "me", "weights": "w", "engine": "e"}, True)
        self.assertEqual(sequence, ["worker", "watch", "flush", "delete"])

    def test_stalled_collector_is_bounded_and_marked_incomplete(self):
        with patch.object(lifecycle.subprocess, "Popen") as run:
            proc = run.return_value
            proc.pid = 32
            proc.poll.return_value = None
            proc.wait.side_effect = [subprocess.TimeoutExpired("collector", 1), 0]
            with lifecycle.Recorder(
                ["watch"], self.root, "worker", time.time() + 10
            ) as rec:
                rec.start()
        proc.kill.assert_called_once()
        self.assertEqual(lifecycle.status(self.root)["status"], "incomplete")
