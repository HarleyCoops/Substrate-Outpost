import gzip
import importlib.util
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import controller
import trace_dataset as dataset
import trace_decisions as decisions
import trace_source as source
import trace_store as store
import trajectories


def event(role, text, **fields):
    message = {"role": role, "content": [{"type": "text", "text": text}], **fields}
    return {"type": "message_end", "message": message}


class Trajectories(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.enterContext(patch.object(controller, "STATE", self.base / "private"))
        self.state = self.base / "state"
        self.path = self.state / "lab" / "turns" / "abc" / "events.jsonl"
        self.path.parent.mkdir(parents=True)
        self.events = [
            event("user", "What is 2+2?", timestamp=1000),
            event(
                "assistant",
                "ignore",
                stopReason="toolUse",
                usage={"input": 2, "output": 5},
            ),
            {
                "type": "tool_execution_start",
                "toolCallId": "a",
                "toolName": "python_repl",
                "args": {"code": "print(2+2)"},
            },
            {
                "type": "tool_execution_end",
                "toolCallId": "a",
                "isError": False,
                "result": {
                    "content": [{"type": "text", "text": "4"}],
                    "details": {"private": "omitted"},
                },
            },
            event(
                "assistant",
                "4",
                stopReason="stop",
                model="INTELLECT-4",
                timestamp=1600,
                usage={"input": 6, "output": 4},
            ),
            {"type": "agent_end"},
        ]
        self.events[-2]["message"]["content"].append(
            {"type": "thinking", "text": "omitted"}
        )
        self.write(self.events)

    def write(self, events):
        self.path.write_text("".join(json.dumps(x) + "\n" for x in events))

    def extract(self, seen=()):
        out = io.StringIO()
        stats = source.collect(self.state, seen, out)
        return stats, [json.loads(line) for line in out.getvalue().splitlines()]

    def row(self):
        item = self.extract()[1][0]
        return item | {"id": "a" * 32, "lease": "example", "session": "1" * 32}

    def test_projection_and_idempotence(self):
        stats, rows = self.extract()
        self.assertEqual(stats["written"], 1)
        self.assertNotIn("omitted", str(rows))
        self.assertEqual(rows[0]["usage"], {"input": 8, "output": 9})
        self.assertEqual(self.extract({rows[0]["key"]})[1], [])
        self.write(self.events[:-1])
        self.assertEqual(self.extract()[0]["pending"], 1)
        self.path.write_text("{bad json")
        self.assertEqual(self.extract()[0]["invalid"], 1)

    @patch("trace_store.collect")
    def test_two_pinned_leases_recover_and_stop_independently(self, collect):
        client = Mock()
        first, second = controller.WORKERS
        connections = {first: (client, "one"), second: (client, "two")}
        running = SimpleNamespace(status="RUNNING")
        client.get.side_effect = [
            OSError("transient"),
            running,
            SimpleNamespace(status="TERMINATED"),
            running,
        ]
        collect.return_value = {"written": 2, "pending": 1, "invalid": 0}
        a = trajectories.poll(connections)
        self.assertEqual(a["workers"][first]["status"], "retrying")
        self.assertEqual(a["written"], 2)
        self.assertEqual(len(connections), 2)
        b = trajectories.poll(connections)
        self.assertEqual(b["workers"][first]["status"], "stopped")
        self.assertEqual(connections, {second: (client, "two")})
        self.assertEqual(collect.call_count, 2)
        collect.assert_called_with((client, "two"), second)

    def test_same_session_on_two_leases_has_distinct_ids(self):
        for lease in ("one", "two"):
            folder = store.home() / "captures" / lease
            folder.mkdir(parents=True)
            with gzip.open(folder / "first.jsonl.gz", "wt") as stream:
                source.collect(self.state, set(), stream)
        one, two = store.records()
        self.assertNotEqual(one["session"], two["session"])
        self.assertNotEqual(one["id"], two["id"])

    def test_rejection_is_separate_and_arguments_stay_out(self):
        record = {
            "name": "invalid_frame",
            "arguments": {"private": "redacted"},
            "result": {"error": "invalid tool frame"},
        }
        (self.state / "lab" / "rejections.jsonl").write_text(json.dumps(record) + "\n")
        _, rows = self.extract()
        self.assertEqual(len(rows), 2)
        self.assertEqual(decisions.signal(rows[1]), "invalid_tool_frame")
        self.assertNotIn("redacted", str(rows))

    def test_private_ids_deduplicate_across_downloads(self):
        folder = store.home() / "captures" / "worker"
        folder.mkdir(parents=True)
        for name in ("first", "again"):
            with gzip.open(folder / (name + ".jsonl.gz"), "wt") as f:
                source.collect(self.state, set(), f)
        first = list(store.records())
        self.assertEqual(first, list(store.records()))
        self.assertEqual(len(first), 1)
        self.assertNotIn("lab", first[0]["session"])

    def test_only_reviewed_success_is_training_data(self):
        row = self.row()
        telemetry, training = dataset.project([row], {})
        self.assertFalse(training)
        self.assertNotIn("2+2", str(telemetry))
        self.assertEqual(telemetry[0]["elapsed_ms"], 600)
        with self.assertRaises(ValueError):
            dataset.approve(row, "stale")
        dataset.approve(row, dataset.fingerprint(row))
        training = dataset.project([row], {})[1]
        msgs = json.loads(training[0]["messages_json"])
        self.assertEqual(
            [m["role"] for m in msgs], ["user", "assistant", "tool", "assistant"]
        )
        self.assertEqual(msgs[1]["tool_calls"][0]["id"], msgs[2]["tool_call_id"])
        for change in (
            {"stop": "error"},
            {"answer": "Bearer sample"},
            {"prompt": "user@example.org"},
        ):
            with self.assertRaises(ValueError):
                dataset.reviewable(row | change)
        self.assertFalse(dataset.project([row | {"answer": "edited"}], {})[1])

    @patch("trace_decisions.subprocess.run")
    def test_codex_gets_only_safe_signals_and_caches(self, run):
        def classify(cmd, **kw):
            self.assertNotIn("sensitive", kw["input"])
            self.assertNotIn("2+2", kw["input"])
            self.assertIn("read-only", cmd)
            (Path(kw["cwd"]) / "labels.json").write_text(
                json.dumps(
                    {"labels": [{"id": 0, "category": "unknown", "confidence": "high"}]}
                )
            )
            return SimpleNamespace(returncode=0, stderr="model: test-model\n")

        run.side_effect = classify
        row = self.row() | {"stop": "error", "errors": ["sensitive unknown detail"]}
        labels = decisions.classify([row, row])
        self.assertEqual(labels, decisions.classify([row]))
        run.assert_called_once()
        self.assertEqual(labels["unclassified_failure"]["model"], "test-model")

    def test_invalid_decisions_rejected(self):
        valid = {"id": 0, "category": "unknown", "confidence": "low"}
        for items in (
            [valid, valid],
            [valid | {"category": "made_up"}],
            [valid | {"id": 4}],
        ):
            with self.assertRaises(ValueError):
                decisions.validate(items, len(items))

    def test_reference_mismatch_cannot_enter_training(self):
        folder = store.home() / "captures" / "worker"
        folder.mkdir(parents=True)
        with gzip.open(folder / "first.jsonl.gz", "wt") as stream:
            source.collect(self.state, set(), stream)
        (row,) = store.records()
        self.assertIsNone(decisions.signal(row))
        trajectories.main(["incorrect", row["id"]])
        (flagged,) = store.records()
        self.assertEqual(decisions.signal(flagged), "reference_mismatch")
        with self.assertRaises(ValueError):
            dataset.approve(flagged, dataset.fingerprint(flagged))
        self.assertEqual(dataset.project([flagged], {})[0][0]["status"], "failed")

    @unittest.skipUnless(
        importlib.util.find_spec("pyarrow"), "install requirements-traces.txt"
    )
    def test_grouped_parquet_and_determinism(self):
        a = self.row()
        b = a | {"id": "b" * 32, "start_ms": 2000}
        test = a | {"id": "c" * 32, "session": "0" * 32}
        dataset.approve(a, dataset.fingerprint(a))
        first = dataset.build([a, b, test], "owner/demo", self.base)
        self.assertEqual(first, dataset.build([test, b, a], "owner/demo", self.base))
        self.assertEqual(first["sft"], 1)
        import pyarrow.parquet as pq

        table = pq.read_table(self.base / "data/traces/train.parquet")
        self.assertEqual(table.num_rows, 2)
        self.assertNotIn("2+2", str(table.to_pylist()))

    @unittest.skipUnless(
        importlib.util.find_spec("huggingface_hub"), "install requirements-traces.txt"
    )
    def test_publish_refuses_public_or_unmanaged_repositories(self):
        with patch("huggingface_hub.HfApi") as api, patch.object(dataset, "build"):
            hub = api.return_value
            hub.whoami.return_value = {"name": "owner"}
            for private in (False, True):
                hub.dataset_info.return_value = SimpleNamespace(
                    private=private, siblings=[SimpleNamespace(rfilename="README.md")]
                )
                with self.assertRaises(ValueError):
                    dataset.publish([], "owner/demo")
            hub.create_commit.assert_not_called()
