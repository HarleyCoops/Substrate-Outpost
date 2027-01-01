import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import controller as c


class Lease(unittest.TestCase):
    def test_lease_defaults(self):
        req = c.request({"weights": "weights", "engine": "engine"})
        self.assertEqual(req.name, c.DEFAULT_WORKER)
        self.assertTrue(req.spot and req.gpu_count == 1 and req.timeout_minutes == 300)
        self.assertIsNone(req.network_allowlist)
        self.assertEqual(req.network_denylist, [])
        self.assertFalse(req.environment_vars or req.secrets)
        self.assertEqual(len(req.volumes), 2)
        self.assertTrue(all(v.read_only for v in req.volumes))
        named = c.request(
            {"weights": "weights", "engine": "engine", "worker": "cursortest"}
        )
        self.assertEqual(named.name, "cursortest")
        with TemporaryDirectory() as d:
            profile = Path(d) / "profile.json"
            profile.write_text('{"worker": "cursortest"}')
            with patch.object(c, "PROFILE", profile), patch.dict(os.environ):
                os.environ.pop("OUTPOST_WORKER", None)
                self.assertEqual(c.worker_name(), "cursortest")
                self.assertEqual(c.cli(["status"], live=True).worker, "cursortest")

    def test_failure_deletes_once(self):
        with TemporaryDirectory() as d:
            client = Mock()
            client.create.return_value.id = "demo"
            client.get.return_value.status = "TERMINATED"
            with self.assertRaises(TimeoutError), c.lease(client, Path(d), object()):
                raise TimeoutError()
            client.create.assert_called_once()
            client.delete.assert_called_once_with("demo")

    def test_preflight(self):
        self.assertFalse(c.cli(["start"]).rent_five_hours)
        self.assertEqual(c.cli([]).cmd, "status")

    def test_bad_repo(self):
        with self.assertRaises(ValueError):
            c.repository("https://example.invalid/owner/repo", "abc", Path("bad.tar"))

    @patch("controller.subprocess.check_output")
    def test_snapshot_preserves_transport_only(self, git):
        route = {
            "https_proxy": "http://proxy.example:3128",
            "NO_PROXY": "localhost",
            "SSL_CERT_FILE": "/example/ca.pem",
        }
        private = {"GIT_CONFIG_COUNT": "1", "GIT_ASKPASS": "helper", "GH_TOKEN": "test"}
        commit = "a" * 40
        git.side_effect = [b"", commit.encode(), b""]
        with patch.dict(os.environ, route | private, clear=True):
            c.repository("owner/repo", commit, Path("snapshot.tgz"))
        env = git.call_args_list[0].kwargs["env"]
        self.assertEqual(env["https_proxy"], route["https_proxy"])
        self.assertEqual(env["NO_PROXY"], "localhost")
        self.assertEqual(env["GIT_SSL_CAINFO"], route["SSL_CERT_FILE"])
        self.assertFalse(private.keys() & env.keys())

    def test_reject_stale_lease(self):
        client = Mock()
        state = client.get.return_value
        state.name = "not-outpost"
        state.status = "RUNNING"
        state.gpu_type = c.GPU
        with self.assertRaises(ValueError):
            c.check_lease(client, "sample")

    def test_deadline(self):
        self.assertEqual(c.deadline(100), 18100)


class Receipt(unittest.TestCase):
    @patch("controller.time.sleep")
    @patch("controller.command", return_value="done")
    def test_gateway_lag_does_not_resubmit(self, command, sleep):
        client = Mock()

        def download(sid, remote, dest, timeout):
            if client.download_file.call_count == 1:
                raise c.SandboxFileNotFoundError("not visible yet")
            Path(dest).write_text('{"ok":true,"answer":"391"}')

        client.download_file.side_effect = download
        with TemporaryDirectory() as temp:
            job = {"action": "ask", "session": "lab", "prompt": "17 times 23"}
            reply = c.exchange(client, "sample", Path(temp), job)
        self.assertEqual(reply["answer"], "391")
        client.upload_file.assert_called_once()
        first, second = client.download_file.call_args_list
        self.assertEqual(first, second)
        sleep.assert_called_once_with(0.5)

    @patch("controller.time.sleep")
    def test_missing_file_stops_after_bounded_retries(self, sleep):
        client = Mock()
        client.download_file.side_effect = c.SandboxFileNotFoundError("missing")
        with self.assertRaises(c.SandboxFileNotFoundError):
            c.download_ready(client, "sample", "result", Path("local"), timeout=40)
        self.assertEqual(client.download_file.call_count, 4)
        self.assertEqual(sleep.call_count, 3)
