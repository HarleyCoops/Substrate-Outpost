"""An external OpenAI tool client needs neither a lease nor a Prime Agent job."""

import json
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

import batches
import common
import harness
import lease_hub
import route_dataset
import routing
from test_routing import IDS, STATS
from test_yolo_harness import ByteTok


class DirectTrace(unittest.TestCase):
    def test_external_mcp_round_trip_and_raw(self):
        tok = ByteTok()
        tool = "mcp_lookup"
        frame = [
            128006,
            128008,
            *harness.enc(tok, tool),
            128009,
            128010,
            128011,
            128007,
            128016,
        ]
        answer = [128004, *harness.content(tok, "visible answer"), 128005, 128016]
        outputs = iter([frame, answer, answer])

        def rpc(cmd, **kw):
            if cmd != "generate":
                return {"trace_stats": STATS}
            out = next(outputs)
            start = kw["pos_start"]
            end = start + len(kw["prompt_tokens"]) + len(out) - 1
            Path(kw["trace_out"]).write_bytes(
                b"".join(
                    routing.PACKET.pack(kw["seq_id"], p, 1, 0, 12, IDS)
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
                "generated_tokens": out,
                "pos_end": end,
            }

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(routing, "SPOOL", Path(tmp) / "routing"),
        ):
            root = Path(tmp)
            with (
                batches.Batcher(
                    routing.TracedRPC(rpc, common.ENGINE_SHA), window=0
                ) as generate,
                harness.OpenAIServer(
                    tok, generate, context=4096, max_tokens=1200
                ) as srv,
            ):
                messages = [{"role": "user", "content": "private task"}]

                def submit():
                    req = urllib.request.Request(
                        srv.base_url + "/chat/completions",
                        headers={
                            "Authorization": "Bearer " + srv.api_key,
                            "Content-Type": "application/json",
                        },
                        data=json.dumps(
                            {
                                "messages": messages,
                                "tools": [
                                    {
                                        "type": "function",
                                        "function": {
                                            "name": tool,
                                            "parameters": {
                                                "type": "object",
                                                "properties": {},
                                            },
                                        },
                                    }
                                ],
                            }
                        ).encode(),
                    )
                    with urllib.request.urlopen(req, timeout=4) as f:
                        return f.headers["X-Outpost-Interaction"], json.load(f)[
                            "choices"
                        ][0]["message"]

                identity, msg = submit()
                call = msg["tool_calls"][0]["id"]
                messages.extend(
                    [
                        msg,
                        {
                            "role": "tool",
                            "tool_call_id": call,
                            "content": "confidential response",
                        },
                    ]
                )
                second, answer_msg = submit()
                self.assertEqual(identity, second)
                self.assertEqual(answer_msg["content"], "visible answer")
                harness.raw_complete(
                    tok, generate, "private raw", context=4096, max_new_tokens=1100
                )
            db = route_dataset.database(root)
            try:
                route_dataset.refresh(db, root)
                route_dataset.refresh(db, root)
                rows = [
                    (s, i, json.loads(d))
                    for s, i, d in db.execute(
                        "SELECT stream,seq,data FROM events ORDER BY rowid"
                    )
                ]
                self.assertEqual(route_dataset.coverage(db), (1, 1, 1))
                (record,) = route_dataset.joined(rows)
                self.assertEqual(record["outcome"]["event"], "tool_returned")
                self.assertEqual(record["request"]["tool"], tool)
                self.assertEqual(len(record["feedback"]), 1)
                self.assertEqual(record["packet"]["score_status"], "capacity")
                self.assertEqual(
                    db.execute("SELECT count(*) FROM forwards").fetchone()[0], 3
                )
                routes = list(lease_hub.route_rows(rows, b"a" * 32))
                self.assertEqual(
                    {r["status"] for r in routes}, {"", "proposed", "returned"}
                )
                self.assertNotIn("confidential", json.dumps(routes))
            finally:
                db.close()
