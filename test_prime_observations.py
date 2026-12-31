"""Test the Outpost extension against the real verifiers v1 wire schema offline."""

import base64
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import prime_observations as prime
import route_dataset
from common import ENGINE_SHA, SHA, save
from routing import PACKET


@unittest.skipUnless(
    importlib.util.find_spec("verifiers"), "install requirements-prime-traces.txt"
)
class Mirror(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        self.db = route_dataset.database(root)
        self.addCleanup(self.db.close)
        (root / "event.key").write_bytes(b"k" * 32)
        self.raw = PACKET.pack(0, 0, 1, 0, 22, bytes(range(6)) * 43)
        gid = "3" * 32
        stream = "private/turns/one/events.jsonl"
        rows = [
            [
                stream,
                0,
                {
                    "event": "message",
                    "role": "assistant",
                    "text": "private",
                    "timestamp": 1798720229394,
                },
            ],
            [
                stream,
                1,
                {
                    "event": "tool_execution_start",
                    "call": "original",
                    "tool": "bash",
                    "args": {"code": "private"},
                },
            ],
            [
                stream,
                2,
                {
                    "event": "tool_execution_end",
                    "call": "original",
                    "error": True,
                    "output": "secret",
                },
            ],
            [stream, 3, {"event": "turn_end"}],
            [
                "@routing",
                0,
                {
                    "event": "packet",
                    "generation": gid,
                    "slot": 0,
                    "start": 0,
                    "end": 1,
                    "inputs": 1,
                    "parent": "",
                    "tokens": [1000, 12345],
                    "score_status": "capacity",
                    "score_sha": "",
                    "engine": ENGINE_SHA,
                    "model": SHA,
                    "batch": "8" * 32,
                    "sha256": hashlib.sha256(self.raw).hexdigest(),
                    "payload": base64.b64encode(self.raw).decode(),
                },
            ],
            [
                "@routing",
                1,
                {
                    "event": "link",
                    "generation": gid,
                    "stream": stream,
                    "kind": "call",
                    "call": "original",
                    "previous": "",
                    "begin": 0,
                    "stop": 1,
                },
            ],
        ]
        route_dataset.ingest(self.db, map(json.dumps, rows))
        self.source = {
            "repo": "owner/dataset",
            "published": len(rows),
            "revision": "a" * 40,
        }
        save(root / "published.json", self.source)

    def test_wire_and_packet(self):
        from verifiers.v1.trace import WireTrace

        plan = prime.mirror(self.root, self.db, self.source["repo"], dry_run=True)[
            "prime_traces"
        ]
        body = (self.root / "prime-traces" / plan["file"]).read_text()
        record = json.loads(body)
        WireTrace.model_validate(record)
        self.assertFalse(record["agent"]["trainable"])
        self.assertNotIn("reward", record)
        for raw in ("secret", "private", "original", "12345", '"tokens"'):
            self.assertNotIn(raw, body)
        ext = record["info"]["outpost"]
        self.assertEqual(ext["hf"]["revision"], "a" * 40)
        self.assertEqual(prime.unpack(ext["packets"][0]), self.raw)
        self.assertEqual(
            next(iter(prime.inspect_trace(record, 42)))["experts"], list(range(6))
        )
        self.assertEqual(
            record["nodes"][0]["message"]["tool_calls"][0]["id"],
            record["nodes"][1]["message"]["tool_call_id"],
        )
        self.assertEqual(record["metrics"]["outpost_expert_selections"], 258)
        ext["packets"][0]["base64"] = "AA=="
        with self.assertRaises(ValueError):
            list(prime.inspect_trace(record))

    @patch.object(prime, "connection")
    def test_retry_then_incremental(self, connect):
        seen = []

        def upload(path, **kw):
            seen.append(path.read_bytes())
            if len(seen) == 1:
                raise RuntimeError("lost acknowledgement")
            return [SimpleNamespace(status="committed", upload_id="example")]

        connect.return_value.__enter__.return_value.upload_file.side_effect = upload
        with self.assertRaises(RuntimeError):
            prime.mirror(self.root, self.db, self.source["repo"])
        route_dataset.ingest(self.db, [json.dumps(["s", 1, {"event": "retry"}])])
        save(self.root / "published.json", dict(self.source, published=7))
        for _ in range(2):
            receipt = prime.mirror(self.root, self.db, self.source["repo"])[
                "prime_traces"
            ]
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(len(seen), 3)
        self.assertEqual(receipt["documents"], 2)
        self.assertEqual(receipt["positions"], 1)
        self.assertFalse(json.loads(seen[2])["info"]["outpost"]["packets"])

    def test_scope(self):
        with patch("prime_traces.Config") as cfg:
            cfg.return_value.team_id = "team"
            with self.assertRaises(ValueError):
                prime.connection()
