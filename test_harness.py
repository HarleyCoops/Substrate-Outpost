import functools
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import harness as h
import lease_capture


class Frames(unittest.TestCase):
    def test_incomplete_final_response(self):
        self.assertFalse(h.completed_answer(0, "length", "(no output)"))
        self.assertFalse(h.completed_answer(0, "length", "partial"))
        self.assertFalse(h.completed_answer(0, "stop", " (no output) "))
        self.assertFalse(h.completed_answer(1, "stop", "answer"))
        self.assertTrue(h.completed_answer(0, "stop", "answer"))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "events.jsonl"
            path.write_text("".join(json.dumps({
                "type": "message_end",
                "message": {"role": "assistant", "stopReason": reason, "content": parts}
            }) + "\n" for reason, parts in [
                ("toolUse", [{"type": "text", "text": "working"}]),
                ("length", []),
            ]))
            answer, _, stop, _, _ = h._extract_events(path)
            self.assertEqual((answer, stop), ("", "length"))

    def test_structure(self):
        class Tokens:
            def decode(self, ids, **kw):
                return bytes(ids).decode()

            def encode(self, s, **kw):
                from types import SimpleNamespace

                return SimpleNamespace(ids=list(s.encode()))

        t = Tokens()
        pre = [128004, *h.content(t, "Checking"), 128005]
        call = [
            128006,
            128008,
            *b"python_repl",
            128009,
            128010,
            128014,
            128008,
            *b"code",
            128009,
            *h.content(t, "print(17*23)"),
            128015,
            128011,
            128007,
        ]
        visible = []
        self.assertEqual(
            h.parse(t, pre + call + [128016], visible),
            ("python_repl", {"code": "print(17*23)"}),
        )
        self.assertEqual(visible, ["Checking"])
        for ids in (
            pre + call,
            pre + call + call + [128016],
            pre[:-1] + call + [128016],
            call + [1],
        ):
            with self.assertRaises(ValueError):
                h.parse(t, ids)

    @unittest.skipUnless(
        os.environ.get("OUTPOST_REPLAY"),
        "requires offline ARM64 Prime Agent and archived tool receipt",
    )
    def test_cli_resume(self):
        record = json.loads(Path(os.environ["OUTPOST_REPLAY"]).read_bytes())["jobs"][0]
        self.assertTrue(record["verified"] and record["code"] == "print(17 * 23)")
        with tempfile.TemporaryDirectory() as d:
            session = Path(d) / "smoke"
            requests = []

            def replay(p, handler, *, run_id=None):
                requests.append(p)
                if len(requests) == 1:
                    h.send(
                        handler,
                        "python_repl",
                        {"code": record["code"]},
                        record["call_id"],
                        0,
                        0,
                    )
                elif len(requests) == 2:
                    self.assertEqual(
                        h.feedback(p, record["call_id"], {"code": record["code"]}),
                        record["tool_result"],
                    )
                    h.send(handler, None, record["answer"], None, 0, 0)
                else:
                    h.send(handler, None, record["answer"], None, 0, 0)

            def invoke(folder, prompt):
                with (
                    h.OpenAIServer(None, None) as server,
                    patch.object(server._httpd, "handle_chat", replay),
                    patch.object(
                        h, "command", functools.partial(h.command, local=True)
                    ),
                ):
                    return h.ask(None, None, folder, prompt, server=server, timeout=90)

            first = invoke(session, "Use Python for 17 times 23.")
            (stream,) = (session / "turns").glob("*/events.jsonl")
            events = [
                lease_capture.project(json.loads(line))
                for line in stream.read_text().splitlines()
            ]
            self.assertTrue(
                any(e and e["event"] == "tool_execution_end" for e in events)
            )
            self.assertEqual(first["answer"], record["answer"])
            self.assertEqual(first["calls"], 1)
            self.assertTrue(first["session"])
            from station import snapshot, unpack

            archive = Path(d) / "checkpoint.tgz"
            restored = Path(d) / "restored"
            snapshot(session, archive)
            unpack(archive, restored, restore=True)
            second = invoke(restored, "What number did you get?")
            self.assertEqual(second["answer"], record["answer"])
            self.assertGreaterEqual(len(requests), 3)
            roles = [m["role"] for m in requests[2]["messages"]]
            print("resumed CLI roles:", roles)
            self.assertIn("assistant", roles)
            self.assertIn(record["answer"], str(requests[2]["messages"]))
            if os.environ.get("OUTPOST_TOKENIZER"):
                t = h.tokenizer(Path(os.environ["OUTPOST_TOKENIZER"]))
                ids = h.history(t, requests[2])
                self.assertIn(record["answer"], t.decode(ids))
                self.assertIn("What number did you get?", t.decode(ids))
                print("resume tokens", len(ids))

    def test_history(self):
        class T:
            def encode(self, s, **kw):
                from types import SimpleNamespace

                return SimpleNamespace(ids=list(s.encode()))

        msgs = [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "noted"},
            {"role": "user", "content": "two"},
        ]
        p = {"messages": msgs, "tools": [{"function": {"name": "python_repl"}}]}
        ids = h.history(T(), p)
        self.assertEqual(ids[-1], 128001)
        self.assertIn(128016, ids)
        self.assertIn(128000, ids)
