import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import controller as c


class Lease(unittest.TestCase):
    def test_confinement(self):
        req = c.request({"weights": "weights", "engine": "engine"})
        self.assertTrue(req.spot and req.gpu_count == 1 and req.timeout_minutes == 300)
        self.assertEqual(req.network_allowlist, [])
        self.assertFalse(req.environment_vars or req.secrets)
        self.assertEqual(len(req.volumes), 2)
        self.assertTrue(all(v.read_only for v in req.volumes))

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
