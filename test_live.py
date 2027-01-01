import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import common
import controller as c
import live


def sandbox(**overrides):
    fields = {
        "id": "sample",
        "name": "substrate-outpost",
        "status": "RUNNING",
        "gpu_count": 1,
        "gpu_type": c.GPU,
        "timeout_minutes": 300,
    }
    return SimpleNamespace(**(fields | overrides))


def page(*items, cursor=None):
    return SimpleNamespace(
        sandboxes=items, has_next=cursor is not None, next_cursor=cursor
    )


class Live(unittest.TestCase):
    def setUp(self):
        self.profile = patch.object(
            c, "PROFILE", Path("/nonexistent-outpost-profile.json")
        )
        self.profile.start()
        self.addCleanup(self.profile.stop)
        self.client = Mock()
        self.client.list.return_value = page(sandbox())
        self.client.get.return_value = sandbox()
        self.status = {
            "state": "ready",
            "gguf_sha": live.SHA,
            "agent_sha": live.X64,
            "engine_sha": common.engine_sha(),
            "slices": 34223,
        }
        self.hashes = "\n".join(
            live.digest(live.ROOT / name) + "  " + name for name in live.WORKER_FILES
        )

    def test_daemon_pin(self):
        with patch.dict(os.environ):
            os.environ.pop("OUTPOST_ENGINE_SHA256", None)
            self.assertEqual(common.engine_sha(), common.ENGINE_SHA)
            for pin in ("", "X" * 64, "a" * 63, "a" * 64 + "\n", "x; echo bad"):
                os.environ["OUTPOST_ENGINE_SHA256"] = pin
                with self.assertRaisesRegex(ValueError, "OUTPOST_ENGINE_SHA256"):
                    c.supervise(self.client, {}, True)
            self.client.create.assert_not_called()

    @patch("controller.command")
    def test_connect_with_explicit_pin(self, command):
        pin = "a" * 64
        with patch.dict(os.environ, OUTPOST_ENGINE_SHA256=pin):
            command.return_value = json.dumps(self.status | {"engine_sha": "b" * 64})
            with self.assertRaisesRegex(ValueError, "does not match"):
                live.inspect_worker(self.client, "sample")
            command.side_effect = [
                json.dumps(self.status | {"engine_sha": pin}),
                self.hashes,
            ]
            live.inspect_worker(self.client, "sample")

    def test_client_cannot_start_or_stop(self):
        with redirect_stderr(io.StringIO()):
            for argv in (["start"], ["start", "--rent-five-hours"], ["stop"]):
                with self.assertRaises(SystemExit) as error:
                    live.main(argv)
                self.assertEqual(error.exception.code, 2)

    def test_find_only_running_match_across_pages(self):
        self.client.list.side_effect = [
            page(sandbox(name="other"), sandbox(status="TERMINATED"), cursor="more"),
            page(sandbox()),
        ]
        self.assertEqual(live.discover(self.client), "sample")
        self.client.list.assert_called_with(exclude_terminated=True, cursor="more")

    def test_workers_are_selected_explicitly_and_rechecked(self):
        name = "substrate-outpost-yolo"
        yolo = sandbox(id="second", name=name)
        self.client.list.return_value = page(yolo, sandbox())
        self.assertEqual(live.discover(self.client), "sample")
        self.assertEqual(live.discover(self.client, name), "second")
        self.client.get.return_value = yolo
        with self.assertRaises(ValueError):
            c.check_lease(self.client, "second")
        self.assertIs(c.check_lease(self.client, "second", name), yolo)
        with self.assertRaises(ValueError):
            live.discover(self.client, "other")

    def test_refuse_missing_ambiguous_or_incomplete_listing(self):
        for pages in (
            [page()],
            [page(sandbox(), cursor="more"), page(sandbox(id="another"))],
            [page(sandbox(), cursor="first"), page(cursor="first")],
        ):
            self.client.list.side_effect = pages
            with self.assertRaises(ValueError):
                live.discover(self.client)

    def test_provider_manages_egress(self):
        for allow, deny in (([], None), (["example.org"], None), (None, [])):
            state = sandbox(network_allowlist=allow, network_denylist=deny)
            self.client.get.return_value = state
            self.assertIs(c.check_lease(self.client, state.id), state)
        for fields in (
            {"gpu_count": 2},
            {"timeout_minutes": 60},
            {"status": "STOPPED"},
        ):
            self.client.get.return_value = sandbox(**fields)
            with self.assertRaises(ValueError):
                c.check_lease(self.client, "sample")
        self.client.set_network.assert_not_called()

    @patch("controller.command")
    def test_reject_wrong_runtime(self, command):
        for key in ("agent_sha", "gguf_sha", "engine_sha", "slices"):
            command.return_value = json.dumps(self.status | {key: None})
            with self.assertRaisesRegex(ValueError, "does not match"):
                live.inspect_worker(self.client, "sample")

    @patch("controller.command")
    def test_worker_change_is_reported(self, command):
        command.side_effect = [json.dumps(self.status), "changed"]
        with redirect_stderr(io.StringIO()) as warnings:
            live.inspect_worker(self.client, "sample")
        self.assertIn("worker code differs", warnings.getvalue())

    def test_install_chat_on_selected_worker_only(self):
        yolo = sandbox(id="second", name="substrate-outpost-yolo")
        self.client.list.return_value = page(sandbox(), yolo)
        self.client.get.return_value = yolo
        with (
            patch.object(c, "APIClient") as api,
            patch.object(c, "SandboxClient", return_value=self.client),
            patch.object(c, "command") as command,
            redirect_stdout(io.StringIO()),
        ):
            api.return_value.config.team_id = None
            command.side_effect = [json.dumps(self.status), self.hashes, ""]
            live.main(["--worker", yolo.name, "install-chat"])
        self.client.upload_file.assert_called_once()
        sid, staged, local = self.client.upload_file.call_args.args
        self.assertEqual(sid, yolo.id)
        self.assertTrue(staged.startswith(c.REMOTE + "/.chat-"))
        self.assertEqual(Path(local), live.ROOT / "chat.py")
        for call in command.call_args_list:
            self.assertEqual(call.args[1], yolo.id)
        self.assertIn(live.digest(Path(local)), command.call_args.args[2])
        self.client.create.assert_not_called()
        self.client.delete.assert_not_called()

    def test_busy_submission_and_checkpoint_leave_supervisor_alone(self):
        with (
            TemporaryDirectory() as temp,
            patch.object(c, "STATE", Path(temp)),
            patch.object(c, "APIClient") as api,
            patch.object(c, "SandboxClient", return_value=self.client),
            patch.object(c, "command") as command,
            patch.object(c, "exchange") as exchange,
            patch("sys.stdin", io.StringIO("read my prompt")),
            redirect_stdout(io.StringIO()),
        ):
            api.return_value.config.team_id = None
            command.side_effect = [
                json.dumps(self.status | {"state": "busy"}),
                self.hashes,
                "ready",
            ]
            exchange.side_effect = [{"verified": True}, {"local": "backup.tgz"}]
            (c.STATE / "current").write_text("original")
            live.main(["ask", "lab", "-"])
            ask, sync = exchange.call_args_list
            self.assertEqual(ask.args[1], "sample")
            self.assertTrue(ask.args[2].is_relative_to(c.STATE / "connections"))
            self.assertEqual(
                ask.args[3],
                {"action": "ask", "session": "lab", "prompt": "read my prompt"},
            )
            self.assertEqual(sync.args[3], {"action": "sync", "session": "lab"})
            self.assertEqual((c.STATE / "current").read_text(), "original")
            self.client.create.assert_not_called()
            self.client.delete.assert_not_called()
            self.client.set_network.assert_not_called()
