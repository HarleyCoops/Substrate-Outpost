"""Offline CUDA ABI fixtures. These tests never rent or prompt a model."""

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import batches
import common
import lease_capture
import lease_hub
import lease_sync
import route_dataset
import routing

IDS = bytes(range(6)) * 43
STATS = {
    "enabled": True,
    "invalid_layer_rows": 0,
    "pending_positions": 0,
    "dropped_positions": 0,
}


def rpc(cmd, **kw):
    if cmd in {"clear_seq", "set_tracing"}:
        return {"trace_stats": STATS}
    group = kw.get("sessions", [kw])
    rows = []
    raw = []
    for slot in group:
        seq = slot["seq_id"]
        a = slot["pos_start"]
        end = a + len(slot["prompt_tokens"]) + 2
        rows.append(
            {
                "generated_tokens": [128006, 128007, 128016],
                "seq_id": seq,
                "pos_start": a,
                "pos_end": end,
            }
        )
        raw.append([routing.PACKET.pack(seq, p, 1, 0, 22, IDS) for p in range(a, end)])
    Path(kw["trace_out"]).write_bytes(
        b"".join(pkt for pair in zip(*raw, strict=True) for pkt in pair)
    )
    if kw.get("scores_out"):
        Path(kw["scores_out"]).write_bytes(
            bytes(sum(len(r) for r in raw) * routing.SCORE_SIZE)
        )
    result = {"sessions": list(reversed(rows))} if "sessions" in kw else rows[0]
    return dict(
        result,
        trace_stats=STATS,
        total_ms=10,
        ttft_ms=1,
        prefill_ms=1,
        decode_span_ms=9,
    )


class Routing(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.state = self.root / "state"
        self.stream = "private/turns/xyz/events.jsonl"
        self.log = self.state / self.stream
        self.log.parent.mkdir(parents=True)
        self.db = lease_sync.database(self.root)
        self.addCleanup(self.db.close)
        spool = patch.object(routing, "SPOOL", self.root / "routing")
        spool.start()
        self.addCleanup(spool.stop)
        self.rpc = routing.TracedRPC(rpc, common.ENGINE_SHA)

    def poll(self):
        out = io.StringIO()
        cursors = dict(self.db.execute("SELECT * FROM offsets"))
        lease_capture.collect(self.state, out, cursors)
        lines = out.getvalue().splitlines()
        lease_sync.ingest(self.db, lines)
        lease_sync.ingest(self.db, lines)
        return [
            (s, i, json.loads(d))
            for s, i, d in self.db.execute(
                "SELECT stream,seq,data FROM events ORDER BY rowid"
            )
        ]

    def test_generation_without_optional_score_file_keeps_real_routes(self):
        def historical(cmd, **kwargs):
            kwargs.pop("scores_out", None)
            return rpc(cmd, **kwargs)

        with batches.Batcher(
            routing.TracedRPC(historical, common.ENGINE_SHA), window=0
        ) as generate:
            _, stats = generate([1, 2, 3], 3, False)
        rows = self.poll()
        packet = next(o for _, _, o in rows if o["event"] == "packet")
        self.assertEqual(packet["score_status"], "unavailable")
        self.assertEqual(
            len(route_dataset.payload(self.db, stats["route_id"])), 5 * 288
        )

    def test_packet_to_call_to_outcome_and_feedback(self):
        with batches.Batcher(self.rpc, window=0) as batcher:
            generate = batcher.for_ask()
            ids, stats = generate([1, 2, 3], 3, False)
            routing.link(stats, self.stream, "call", [("secret", 0, 2)])
            _, follow = generate([1, 2, 3, *ids, 7], 3, False)
            routing.link(follow, self.stream, "feedback", [("secret", None, None)])
        initial = self.poll()
        prefix = list(lease_hub.route_rows(initial, b"k" * 32))
        self.log.write_text(
            '{"type":"tool_execution_start","toolCallId":"secret","toolName":"bash","args":{"code":"confidential"}}\n'
            '{"type":"tool_execution_end","toolCallId":"secret","isError":true,"result":{"content":"failure detail"}}\n'
        )
        rows = self.poll()
        (joined,) = route_dataset.joined(rows)
        self.assertEqual(route_dataset.coverage(self.db), (1, 1, 1))
        decisions = list(route_dataset.explain_call(self.db, joined, 42))
        self.assertEqual([d["predicted_token"] for d in decisions], [128006, 128007])
        self.assertEqual(decisions[0]["scores"], "captured")
        self.assertEqual(decisions[0]["selection_margin"], 0.0)
        self.assertEqual(joined["packet"]["generation"], stats["route_id"])
        self.assertEqual(joined["outcome"]["output"], "failure detail")
        self.assertEqual(joined["request"]["args"]["code"], "confidential")
        self.assertEqual(joined["feedback"], [follow["route_id"]])
        self.assertEqual((joined["predictor_start"], joined["predictor_stop"]), (2, 4))
        projected = list(lease_hub.route_rows(rows, b"k" * 32))
        self.assertEqual(projected[: len(prefix)], prefix)
        self.assertEqual(projected[-1]["status"], "failed")
        self.assertEqual(len({r["call_id"] for r in projected if r["call_id"]}), 1)
        self.assertEqual(follow["cached_tokens"], 5)
        self.assertEqual(follow["prefill_tokens"], 2)
        self.assertEqual(follow["positions"], 4)
        self.assertEqual(projected[2]["parent"], stats["route_id"])
        self.assertEqual(projected[2]["start"], 5)
        for secret in ("secret", "private", "failure detail", "confidential"):
            self.assertNotIn(secret, json.dumps(projected))
        api = Mock()
        api.repo_exists.return_value = False
        remote = SimpleNamespace(private=True, sha="old", siblings=[])
        api.dataset_info.return_value = remote
        api.create_commit.return_value = SimpleNamespace(oid="new")
        with patch.object(lease_hub, "identity", return_value=api):
            lease_sync.upload(self.db, self.root, "me/dataset")
        files = {
            op.path_in_repo: op.path_or_fileobj
            for op in api.create_commit.call_args.kwargs["operations"]
        }
        self.assertEqual(len([p for p in files if lease_hub.BINARY.fullmatch(p)]), 2)
        self.assertIn(b"config_name: routing", files["README.md"])
        self.assertEqual(
            len(
                next(
                    files[p] for p in files if lease_hub.ROUTE_SHARD.fullmatch(p)
                ).splitlines()
            ),
            6,
        )
        self.assertNotIn(b"secret", b"".join(files.values()))
        for path, data in files.items():
            if lease_hub.BINARY.fullmatch(path):
                self.assertEqual(data, route_dataset.payload(self.db, Path(path).stem))
            else:
                for field in (
                    b'"tokens"',
                    b'"scores"',
                    b'"payload"',
                    b"128006",
                    b"confidential",
                ):
                    self.assertNotIn(field, data)

    def test_demultiplex_and_capacity(self):
        for cap in (3, 40000):
            sessions = [
                {
                    "seq_id": i,
                    "pos_start": 0,
                    "prompt_tokens": [2, 3],
                    "max_new_tokens": cap,
                }
                for i in (3, 1)
            ]
            out = self.rpc(cmd="generate_concurrent", sessions=sessions)
            self.assertEqual(bool(out.get("serialized")), cap == 40000)
            self.poll()
            for row in out["sessions"]:
                data = route_dataset.payload(self.db, row["route_id"])
                self.assertEqual(
                    [(r[0], r[1]) for r in routing.PACKET.iter_unpack(data)],
                    [(row["seq_id"], i) for i in range(4)],
                )

    def test_corrupt_packet_and_counters(self):
        valid = routing.PACKET.pack(0, 0, 1, 0, 33, IDS)
        for bad in (valid[:-1], valid * 2, bytes(288), valid[:24] + bytes(264)):
            with self.assertRaises(ValueError):
                routing.split_packets(bad, {0: (0, 1)})
        with patch.dict(STATS, dropped_positions=1), self.assertRaises(ValueError):
            self.rpc(
                cmd="generate",
                seq_id=1,
                pos_start=0,
                prompt_tokens=[2],
                max_new_tokens=3,
            )
        self.assertEqual(self.poll(), [])
        row = self.rpc(
            cmd="generate", seq_id=1, pos_start=0, prompt_tokens=[2], max_new_tokens=3
        )
        (routing.SPOOL / (row["route_id"] + ".bin")).write_bytes(valid)
        with self.assertRaises(ValueError):
            self.poll()
        self.assertFalse(list(self.db.execute("SELECT * FROM offsets")))

    @unittest.skipUnless(
        os.environ.get("OUTPOST_TOKENIZER") and os.environ.get("AGENT_TEST_NS"),
        "requires local tokenizer and isolated Prime CLI",
    )
    def test_real_prime_tool_event_joins_frame(self):
        import functools

        import harness as h

        t = h.tokenizer(Path(os.environ["OUTPOST_TOKENIZER"]))
        frame = [
            128006,
            128008,
            *h.enc(t, "python_repl"),
            128009,
            128010,
            128014,
            128008,
            *h.enc(t, "code"),
            128009,
            *h.content(t, "print(17 * 23)"),
            128015,
            128011,
            128007,
        ]
        private = h.enc(t, "private test prefix")
        samples = iter(
            [[*private, *frame, 128016], [128004, *h.content(t, "391"), 128005, 128016]]
        )

        def offline(cmd, **kw):
            if cmd != "generate":
                return rpc(cmd, **kw)
            values = next(samples)
            start = kw["pos_start"]
            end = start + len(kw["prompt_tokens"]) + len(values) - 1
            Path(kw["trace_out"]).write_bytes(
                b"".join(
                    routing.PACKET.pack(kw["seq_id"], p, 1, 0, 33, IDS)
                    for p in range(start, end)
                )
            )
            if kw.get("scores_out"):
                Path(kw["scores_out"]).write_bytes(
                    bytes((end - start) * routing.SCORE_SIZE)
                )
            return {
                "trace_stats": STATS,
                "total_ms": 10,
                "ttft_ms": 1,
                "prefill_ms": 1,
                "decode_span_ms": 9,
                "generated_tokens": values,
                "pos_start": start,
                "pos_end": end,
            }

        with (
            batches.Batcher(
                routing.TracedRPC(offline, common.ENGINE_SHA), window=0
            ) as generate,
            patch.object(h, "invoke", functools.partial(h.invoke, local=True)),
        ):
            result = h.ask(
                t, generate, self.state / "private", "Use Python for 17 times 23."
            )
        self.assertEqual(result["answer"], "391")
        initial, resumed = result["turns"]
        self.assertEqual(resumed["cached_tokens"], initial["inputs"] + len(private) + len(frame))
        self.assertNotIn("private test prefix", json.dumps(result))
        (record,) = route_dataset.joined(self.poll())
        self.assertIn("391", record["outcome"]["output"])
        self.assertEqual(
            record["predictor_stop"] - record["predictor_start"], len(frame)
        )
        self.assertEqual(len(record["feedback"]), 1)
