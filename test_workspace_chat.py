import ast
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, patch

import workspace_chat as chat
import controller
from outpost_tools import HOSTS, PROFILE, adapter, discovered, execute


class Chat(unittest.TestCase):
    def test_persistent_session(self):
        submit = Mock(return_value={"ok": True, "answer": "hello"})
        with (
            patch("builtins.input", side_effect=["first", "", "second", "/exit"]),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            chat.chat("alice", PROFILE, submit)
        self.assertEqual(
            [c.args[0] for c in submit.call_args_list],
            [
                {"action": "ask", "session": "alice", "prompt": p, "tools": PROFILE}
                for p in ["first", "second"]
            ],
        )

    def test_opt_in(self):
        self.assertIsNone(controller.cli(["chat", "a"]).tools)
        self.assertEqual(
            controller.cli(["ask", "a", "test", "--tools", PROFILE]).tools, PROFILE
        )
        client = Mock()
        status = client.set_network.return_value
        status.applied = True
        status.policy.allowlist = HOSTS
        self.assertEqual(controller.network(client, "a", PROFILE), HOSTS)
        client.set_network.assert_called_once_with("a", allow=HOSTS)
        status.policy.allowlist = []
        self.assertEqual(controller.network(client, "a", "off"), [])

    def test_narrow_tools(self):
        for name, args in [
            ("git_clone", {"repo": "https://example.invalid/private.git"}),
            ("mcp_connect", {"server": "unknown"}),
            ("mcp_call", {"request": '{"name":"submit_feedback"}'}),
            ("mcp_call", {"request": '{"name":"search_contracts","arguments":[]}'}),
            (
                "mcp_call",
                {
                    "request": '{"name":"search_contracts","arguments":{},"command":"echo"}'
                },
            ),
            ("shell", {}),
        ]:
            with self.assertRaises(ValueError):
                adapter(name, args)

    def test_literal_arguments(self):
        args = {
            "request": json.dumps(
                {"name": "search_contracts", "arguments": {"q": "')\nprint('data')"}}
            )
        }
        code = adapter("mcp_call", args)["code"]
        tree = ast.parse(code)
        self.assertEqual(len(tree.body), 2)
        call = tree.body[-1].value.args[0].value
        self.assertEqual(ast.literal_eval(call.args[1]), args)


class Discovery(unittest.IsolatedAsyncioTestCase):
    def test_native_tools_follow_live_catalog(self):
        (spec,) = discovered(
            json.dumps(
                {
                    "tools": {
                        "search_contracts": ["keywords*", "limit"],
                        "submit_feedback": ["message"],
                        "not_reviewed": [],
                    }
                }
            )
        )
        self.assertEqual(spec["name"], "search_contracts")
        self.assertEqual(spec["parameters"]["required"], ["keywords"])
        self.assertEqual(discovered("not a tool catalog"), ())
        code = adapter("search_contracts", {"keywords": "doors", "limit": "2"})["code"]
        compiled = ast.parse(code).body[-1].value.args[0].value
        self.assertEqual(ast.literal_eval(compiled.args[0]), "mcp_call")
        args = ast.literal_eval(compiled.args[1])
        self.assertEqual(json.loads(args["request"])["name"], "search_contracts")

    async def test_live_intersection(self):
        from unittest.mock import AsyncMock

        mcp = Mock()
        mcp.list_tools = AsyncMock(
            return_value=[
                {
                    "name": "search_contracts",
                    "inputSchema": {"properties": {"q": {}}, "required": ["q"]},
                },
                {"name": "submit_feedback", "inputSchema": {}},
            ]
        )
        with patch.dict("sys.modules", {"rlm": Mock(mcp=mcp)}):
            result = await execute("mcp_connect", {"server": PROFILE})
            self.assertEqual(json.loads(result)["tools"], {"search_contracts": ["q*"]})
            with self.assertRaises(ValueError):
                await execute(
                    "mcp_call",
                    {
                        "request": json.dumps(
                            {"name": "get_server_guide", "arguments": {}}
                        )
                    },
                )
            mcp.call_tool.assert_not_called()
            mcp.call_tool = AsyncMock(return_value={"count": 4})
            with patch.dict("sys.modules", {"jsonschema": Mock()}) as modules:
                result = await execute(
                    "mcp_call",
                    {
                        "request": '{"name":"search_contracts","arguments":{"q":"welding"}}'
                    },
                )
                modules["jsonschema"].validate.assert_called_once_with(
                    {"q": "welding"}, mcp.list_tools.return_value[0]["inputSchema"]
                )
            mcp.call_tool.assert_awaited_once_with(
                PROFILE, "search_contracts", {"q": "welding"}
            )
            self.assertEqual(json.loads(result), {"count": 4})


class Framing(unittest.TestCase):
    class Tokens:
        def decode(self, ids, **kwargs):
            return bytes(ids).decode()

        def encode(self, text, **kwargs):
            from types import SimpleNamespace

            return SimpleNamespace(ids=list(text.encode()))

    def test_per_request_generation_ceiling(self):
        import harness as h
        import station
        from pathlib import Path
        from tempfile import TemporaryDirectory

        def generate(ids, cap, fixed):
            self.assertLessEqual(len(ids) + cap, 8192)
            seen.append(cap)
            metadata.append(bytes(ids[4:ids.index(128013)]))
            return [128004, *h.content(t, "Done"), 128005, 128016], {}

        def invoke(folder, prompt, infer, *, max_tokens):
            requested.append(max_tokens)
            infer({"messages": [{"role": "system", "content": "rules"},
                                {"role": "user", "content": prompt}],
                   "tools": [{"function": {"name": "python_repl"}}]}, None)
            events = folder / "events"
            events.write_text("")
            return {"answer": "Done", "errors": 0, "events": events}

        t, seen, requested, metadata = self.Tokens(), [], [], []
        with (
            TemporaryDirectory() as tmp,
            patch.object(h, "invoke", invoke),
            patch.object(h, "send"),
        ):
            job = dict(action="ask", prompt="a")
            for options in ({"max_tokens": 3072}, {}, {"max_tokens": 3072, "prompt": "a" * 5500}):
                result = station.handle(Path(tmp), job | options, None, t, generate)
                self.assertEqual(result["turns"][0]["generation_limit"], seen[-1])
            self.assertEqual(seen[:2], [3072, 1536])
            self.assertLess(seen[-1], 3072)
            self.assertEqual(requested, [3072, 1536, 3072])
            self.assertEqual(metadata, [b'{"depth": 128}'] * 3)
            for depth, value in (("high", 32), ("low", 16), ("max", 128)):
                result = station.handle(Path(tmp), job | {"depth": depth}, None, t, generate)
                self.assertEqual(json.loads(metadata[-1]), {"depth": value})
                self.assertEqual(result["turns"][0]["reasoning_depth"], value)
                self.assertFalse(result["turns"][0]["answer_prefilled"])
            for bad in [True, 16, None, [], "off"]:
                with self.assertRaisesRegex(ValueError, "reasoning depth"):
                    station.handle(Path(tmp), job | {"depth": bad}, None, t, generate)
            for bad in [True, -1, 3072.0, 9999, None]:
                with self.assertRaisesRegex(ValueError, "generation limit"):
                    station.handle(Path(tmp), job | {"max_tokens": bad}, None, t, generate)

    def test_budget_shared_by_retries(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import harness as h
        import station

        def generate(ids, cap, fixed):
            caps.append(cap)
            output = [65] * cap if len(caps) == 2 else [128006, 128016]
            return output, {"samples": len(output)}

        def invoke(folder, prompt, infer, *, max_tokens):
            infer({"messages": [{"role": "system", "content": "rules"},
                                {"role": "user", "content": prompt}],
                   "tools": [{"function": {"name": "python_repl"}}]}, None)
            self.fail("unexpected completed turn")

        caps = []
        with TemporaryDirectory() as tmp, patch.object(h, "invoke", invoke):
            job = dict(action="ask", prompt="a", max_tokens=3072, request_budget=True)
            path = Path(tmp)
            result = station.handle(path, job, None, self.Tokens(), generate)
            self.assertTrue(result["budget_exhausted"])
            self.assertFalse(result["answer"])
            self.assertFalse(result["verified"])
            self.assertEqual(caps, [3072, 3070])
            self.assertEqual(sum(t["samples"] for t in result["turns"]), 3072)
            self.assertNotIn("AAAA", json.dumps(result))
            with self.assertRaisesRegex(ValueError, "request budget"):
                station.handle(path, job | {"request_budget": 1}, None, self.Tokens(), generate)

    def test_long_history_keeps_final(self):
        import harness as h

        payload = {
            "tools": [{"function": {"name": "python_repl"}}],
            "messages": [
                {"role": "system", "content": "rules"},
                {"role": "user", "content": "first question"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "python_repl",
                                "arguments": json.dumps({"code": "print(1)"}),
                            }
                        }
                    ],
                },
                {"role": "tool", "content": "x" * 8000},
                {"role": "assistant", "content": "Blue Larch"},
                {"role": "user", "content": "recall the name"},
            ],
        }
        ids = h.history(self.Tokens(), payload, budget=4400)
        data = bytes(i for i in ids if i < 256)
        self.assertIn(b"Blue Larch", data)
        self.assertIn(b"recall the name", data)
        self.assertNotIn(b"xxx", data)

    def test_denied_and_malformed_frames_never_execute(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import harness as h

        t = self.Tokens()
        bad = [128006, 128016]
        denied = [
            128006,
            128008,
            *b"python_repl",
            128009,
            128010,
            128014,
            128008,
            *b"code",
            128009,
            *h.content(t, "print(1); print(2)"),
            128015,
            128011,
            128007,
            128016,
        ]
        complete = [128004, *h.content(t, "Done"), 128005, 128016]
        private = list(b"private-1234")
        seen = []
        turns = iter([bad, private + denied, complete])

        def generate(ids, cap, fixed):
            seen.append(list(ids))
            return next(turns), {}

        def invoke(folder, prompt, infer, *, max_tokens):
            self.assertEqual(max_tokens, 1536)
            p = {
                "messages": [
                    {"role": "system", "content": "rules"},
                    {"role": "user", "content": prompt},
                ],
                "tools": [{"function": {"name": "python_repl"}}],
            }
            infer(p, None)
            events = folder / "events"
            events.write_text("")
            return {"answer": "Done", "errors": 0, "events": events}

        with (
            TemporaryDirectory() as tmp,
            patch.object(h, "invoke", invoke),
            patch.object(h, "send") as send,
        ):
            r = h.ask(t, generate, Path(tmp), "test")
            self.assertEqual(seen[-1][: len(seen[1]) + len(private) + len(denied)],
                             seen[1] + private + denied)
            self.assertNotIn("private-1234", json.dumps(r))
            send.assert_called_once()
            self.assertIsNone(send.call_args.args[1])
            self.assertEqual(len(r["actions"]), 2)
            self.assertFalse(any("id" in a for a in r["actions"]))
