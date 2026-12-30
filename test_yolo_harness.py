"""Unit tests for INTELLECT-4 rendering/parsing, KV prefix batcher, and YOLO OpenAI server."""

import json
import unittest
import urllib.request
from types import SimpleNamespace

import batches
import harness
import intellect4 as i4


class ByteTok:
    """Minimal byte-level tokenizer stand-in for offline unit tests."""

    def encode(self, s, add_special_tokens=False):
        return SimpleNamespace(ids=[b + 10 for b in s.encode("utf-8")])

    def decode(self, ids, skip_special_tokens=False):
        return bytes(i - 10 for i in ids if 10 <= i < 266).decode("utf-8")


class Intellect4Codec(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTok()
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "python_repl",
                    "description": "Persistent REPL",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "code": {"type": "string"},
                            "timeout": {"type": "integer"},
                        },
                        "required": ["code"],
                    },
                },
            }
        ]

    def test_developer_role_multi_user_and_depth(self):
        msgs = [
            {"role": "developer", "content": "native prompt"},
            {"role": "user", "content": "[harness-digest]"},
            {"role": "user", "content": "run tests"},
        ]
        ids = i4.render_messages(
            self.tok, msgs, tools=self.tools, reasoning_effort="high"
        )
        self.assertEqual(ids[0], i4.BOS)
        self.assertEqual(ids[1], i4.ENV_OPEN)
        self.assertEqual(ids[2], i4.SYS_OPEN)
        self.assertEqual(ids[-1], i4.ENV_CLOSE)
        # Only one environment block wraps consecutive developer + user messages.
        self.assertEqual(ids.count(i4.ENV_OPEN), 1)
        self.assertEqual(ids.count(i4.USER_OPEN), 2)
        # Depth metadata rendered for high=32.
        meta_start = ids.index(i4.META_OPEN) + 1
        meta_end = ids.index(i4.META_CLOSE)
        self.assertEqual(
            json.loads(self.tok.decode(ids[meta_start:meta_end])), {"depth": 32}
        )

    def test_parse_multi_tool_typed_args_and_reasoning(self):
        raw = [
            *self.tok.encode("thinking step").ids,
            i4.USER_OPEN,
            i4.CONTENT_OPEN,
            *self.tok.encode("Working on it.").ids,
            i4.CONTENT_CLOSE,
            i4.USER_CLOSE,
            i4.TOOL_OPEN,
            i4.NAME_OPEN,
            *self.tok.encode("python_repl").ids,
            i4.NAME_CLOSE,
            i4.CONTENT_OPEN,
            i4.ARG_OPEN,
            i4.NAME_OPEN,
            *self.tok.encode("code").ids,
            i4.NAME_CLOSE,
            i4.CONTENT_OPEN,
            *self.tok.encode("print(1 + 2)").ids,
            i4.CONTENT_CLOSE,
            i4.ARG_CLOSE,
            i4.ARG_OPEN,
            i4.NAME_OPEN,
            *self.tok.encode("timeout").ids,
            i4.NAME_CLOSE,
            i4.CONTENT_OPEN,
            *self.tok.encode("120").ids,
            i4.CONTENT_CLOSE,
            i4.ARG_CLOSE,
            i4.CONTENT_CLOSE,
            i4.TOOL_CLOSE,
            i4.TOOL_OPEN,
            i4.NAME_OPEN,
            *self.tok.encode("python_repl").ids,
            i4.NAME_CLOSE,
            i4.CONTENT_OPEN,
            i4.ARG_OPEN,
            i4.NAME_OPEN,
            *self.tok.encode("code").ids,
            i4.NAME_CLOSE,
            i4.CONTENT_OPEN,
            *self.tok.encode("await bash('ls')").ids,
            i4.CONTENT_CLOSE,
            i4.ARG_CLOSE,
            i4.CONTENT_CLOSE,
            i4.TOOL_CLOSE,
            i4.RETURN,
        ]
        parsed = i4.parse_completion(self.tok, raw, tools=self.tools)
        self.assertEqual(parsed.reasoning_content, "thinking step")
        self.assertEqual(parsed.content, "Working on it.")
        self.assertEqual(parsed.finish_reason, "tool_calls")
        self.assertEqual(len(parsed.tool_calls), 2)
        self.assertEqual(
            parsed.tool_calls[0].arguments, {"code": "print(1 + 2)", "timeout": 120}
        )
        self.assertIsInstance(parsed.tool_calls[0].arguments["timeout"], int)
        self.assertEqual(
            parsed.tool_calls[1].arguments, {"code": "await bash('ls')"}
        )

    def test_parse_truncated_user_message_never_raises(self):
        raw = [
            *self.tok.encode("thought").ids,
            i4.USER_OPEN,
            i4.CONTENT_OPEN,
            *self.tok.encode("partial answer").ids,
        ]
        parsed = i4.parse_completion(self.tok, raw)
        self.assertEqual(parsed.content, "partial answer")
        self.assertEqual(parsed.finish_reason, "length")
        self.assertFalse(parsed.hit_stop)

    def test_context_trimming_preserves_system_and_latest_turn(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "a" * 300},
            {"role": "assistant", "content": "b" * 300},
            {"role": "user", "content": "latest"},
        ]
        ids = i4.render_messages(self.tok, msgs, max_context=500, min_gen=200)
        self.assertLessEqual(len(ids), 300)
        decoded = self.tok.decode(ids)
        self.assertIn("sys", decoded)
        self.assertIn("latest", decoded)


class KVBatcherTest(unittest.TestCase):
    def test_exact_kv_prefix_reuse_across_turns(self):
        calls = []

        def fake_rpc(**msg):
            calls.append(msg)
            cmd = msg["cmd"]
            if cmd == "clear_seq":
                return {"ok": True}
            if cmd == "generate":
                p = msg["prompt_tokens"]
                pos_start = msg["pos_start"]
                gen = [42, 43, i4.RETURN]
                return {
                    "ok": True,
                    "generated_tokens": gen,
                    "pos_start": pos_start,
                    "pos_end": pos_start + len(p) + len(gen) - 1,
                    "ttft_ms": 5.0,
                    "prefill_ms": 4.0,
                    "decode_span_ms": 10.0,
                    "total_ms": 15.0,
                }
            raise AssertionError(cmd)

        with batches.Batcher(fake_rpc, window=0.01, slots=2, context=1024) as gen:
            p1 = [0, 128000, 100, 101, 128001]
            out1, st1 = gen(p1, 64, False)
            self.assertEqual(out1, [42, 43, i4.RETURN])
            self.assertEqual(st1["cached_tokens"], 0)
            self.assertEqual(st1["prefill_tokens"], len(p1))
            self.assertEqual(gen.kv_misses, 1)
            self.assertEqual(gen.kv_hits, 0)

            # Turn 2 extends p1 + out1[:-1] + [RETURN, ENV_OPEN, ..., ENV_CLOSE]
            p2 = p1 + out1 + [128000, 200, 128001]
            out2, st2 = gen(p2, 64, False)
            self.assertEqual(st2["cached_tokens"], len(p1) + len(out1) - 1)
            self.assertEqual(st2["prefill_tokens"], 4)
            self.assertEqual(gen.kv_hits, 1)


class OpenAIServerTest(unittest.TestCase):
    def test_streaming_tool_calls_reasoning_and_recovery(self):
        tok = ByteTok()
        calls = []

        def fake_gen(prompt, cap, fixed):
            calls.append((prompt, cap))
            if len(calls) == 1:
                # Emit untagged reasoning only, triggering automatic recovery.
                out = [*tok.encode("deep thought").ids, i4.RETURN]
                return out, {"inputs": len(prompt), "cached_tokens": 0, "samples": len(out)}
            # Recovery pass after [USER_OPEN, CONTENT_OPEN]
            out = [*tok.encode("recovered answer").ids, i4.CONTENT_CLOSE, i4.USER_CLOSE, i4.RETURN]
            return out, {"inputs": len(prompt), "cached_tokens": len(prompt) - 2, "samples": len(out)}

        with harness.OpenAIServer(tok, fake_gen, context=4096, max_tokens=512) as srv:
            req = urllib.request.Request(
                srv.base_url + "/chat/completions",
                data=json.dumps(
                    {
                        "model": harness.MODEL,
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": False,
                    }
                ).encode(),
                headers={
                    "Authorization": "Bearer " + srv.api_key,
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read())
            msg = data["choices"][0]["message"]
            self.assertEqual(msg["content"], "recovered answer")
            self.assertEqual(msg["reasoning_content"], "deep thought")
            self.assertEqual(len(calls), 2)
