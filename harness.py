"""Persistent loopback OpenAI server and unrestricted native Prime Agent harness."""

from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import provider_trace
from routing import link
from common import check, digest
from intellect4 import (
    CONTENT_CLOSE,
    CONTENT_OPEN,
    EOS,
    RETURN,
    USER_CLOSE,
    USER_OPEN,
    assistant_call_ids,
    assistant_signature,
    enc_text,
    message_text,
    parse_completion,
    render_messages,
    tokenizer,
)

PROVIDER = "substrate-local"
MODEL = "INTELLECT-4"
X64 = "b2810be67409f392e30fb043f4286a663603f117acb84e70432be7143aaaa443"
ARM = "855b6eeee5e99a65da34544eed49429c9cbf4bd49e9b56107feec89516bd51d4"

DEFAULT_CONTEXT = int(os.environ.get("OUTPOST_CONTEXT", "49152"))
DEFAULT_MAX_TOKENS = int(os.environ.get("OUTPOST_MAX_TOKENS", "16384"))
DEFAULT_THINKING = os.environ.get("OUTPOST_THINKING", "high")
DEFAULT_SUBAGENT_EFFORT = os.environ.get("OUTPOST_SUBAGENT_EFFORT", "medium")
VALID_THINKING = ("off", "minimal", "low", "medium", "high", "xhigh", "max")
VALID_SUBAGENT = ("off", "low", "medium", "high")

APPEND_PROMPT = (
    "Runtime note: You are running locally on INTELLECT-4 via Substrate Outpost on a "
    "dedicated NVIDIA RTX PRO 6000 Blackwell GPU. You have full native Prime Agent "
    "capabilities in this workspace: persistent Python REPL, bash(), edit(), "
    "apply_patch(), mcp, continual harness, and subagents."
)


# Backwards-compatible token helpers used by unit tests.
def enc(tok, text_str):
    ids = tok.encode(text_str, add_special_tokens=False).ids
    check(not any(i <= 1 or i >= 128000 for i in ids), "structural token in data")
    return ids


def content(tok, text_str):
    return [CONTENT_OPEN, *enc(tok, text_str), CONTENT_CLOSE]


def tool(tok, name, data):
    return [128006, 128008, *enc(tok, name), 128009, *content(tok, data), 128007]


def text(m):
    return message_text(m)


def encode(t, payload):
    return render_messages(
        t,
        payload["messages"],
        tools=payload.get("tools"),
        reasoning_effort=payload.get("reasoning_effort", "max"),
    )


def history(t, p, *, max_context=DEFAULT_CONTEXT):
    return render_messages(
        t,
        p["messages"],
        tools=p.get("tools"),
        reasoning_effort=p.get("reasoning_effort"),
        max_context=max_context,
    )


def parse(tok, ids, visible=None):
    """Strict single-turn frame parser kept for legacy unit test compatibility."""
    check(
        ids
        and ids[-1] in (EOS, RETURN)
        and not any(i in (0, EOS, RETURN) for i in ids[:-1]),
        "not a complete single turn",
    )
    start = next((i for i, t in enumerate(ids) if t >= 128000), len(ids))
    frame = ids[start:-1]
    if frame[:2] == [USER_OPEN, CONTENT_OPEN] and frame[-2:] == [CONTENT_CLOSE, 128007]:
        end = frame.index(CONTENT_CLOSE, 2)
        check(
            frame[end : end + 3] == [CONTENT_CLOSE, USER_CLOSE, 128006]
            and all(i < 128000 for i in frame[2:end]),
            "bad message before tool",
        )
        if visible is not None:
            visible.append(tok.decode(frame[2:end], skip_special_tokens=False))
        frame = frame[end + 2 :]
    if frame[:2] == [USER_OPEN, CONTENT_OPEN] and frame[-2:] == [
        CONTENT_CLOSE,
        USER_CLOSE,
    ]:
        body = frame[2:-2]
        check(body and max(body) < 128000, "unexpected nested tags")
        return None, tok.decode(body, skip_special_tokens=False).strip()
    check(
        ids[-1] == RETURN
        and frame[:2] == [128006, 128008]
        and frame[-2:] == [CONTENT_CLOSE, 128007],
        "invalid tool frame",
    )
    pos = 2

    def take(tag):
        nonlocal pos
        check(pos < len(frame) and frame[pos] == tag, "bad tool boundary")
        pos += 1

    def value(tag):
        nonlocal pos
        begin = pos
        while pos < len(frame) and frame[pos] < 128000:
            pos += 1
        check(begin < pos, "empty argument")
        result = tok.decode(frame[begin:pos], skip_special_tokens=False)
        take(tag)
        return result

    name = value(128009)
    take(CONTENT_OPEN)
    args = {}
    while pos < len(frame) - 2:
        take(128014)
        take(128008)
        key = value(128009)
        take(CONTENT_OPEN)
        check(key not in args, "duplicate parameter")
        args[key] = value(CONTENT_CLOSE)
        take(128015)
    take(CONTENT_CLOSE)
    take(128007)
    check(pos == len(frame), "extra tool fields")
    return name, args


def _turn_to_openai_tool_calls(parsed):
    out = []
    for idx, call in enumerate(parsed.tool_calls):
        out.append(
            {
                "index": idx,
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.arguments, ensure_ascii=False),
                },
            }
        )
    return out


def send_completion(handler, parsed, prompt_tokens, completion_tokens, cached_tokens=0, *, stream=True):
    response_id = "chatcmpl-" + secrets.token_hex(8)
    created = int(time.time())
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": cached_tokens},
    }
    tool_calls = _turn_to_openai_tool_calls(parsed)

    if not stream:
        msg = {
            "role": "assistant",
            "content": parsed.content if parsed.content else (None if tool_calls else ""),
        }
        if parsed.reasoning_content:
            msg["reasoning_content"] = parsed.reasoning_content
        if tool_calls:
            msg["tool_calls"] = [
                {k: v for k, v in tc.items() if k != "index"} for tc in tool_calls
            ]
        body = json.dumps(
            {
                "id": response_id,
                "object": "chat.completion",
                "created": created,
                "model": MODEL,
                "choices": [
                    {
                        "index": 0,
                        "message": msg,
                        "finish_reason": parsed.finish_reason,
                    }
                ],
                "usage": usage,
            },
            ensure_ascii=False,
        ).encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(body)
        handler.wfile.flush()
        return

    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Connection", "close")
    handler.end_headers()

    def event(delta, finish=None, usage_obj=None):
        row = {
            "id": response_id,
            "object": "chat.completion.chunk",
            "model": MODEL,
            "created": created,
            "choices": []
            if usage_obj is not None
            else [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        if usage_obj is not None:
            row["usage"] = usage_obj
        handler.wfile.write(
            ("data: " + json.dumps(row, ensure_ascii=False) + "\n\n").encode()
        )

    event({"role": "assistant"})
    if parsed.reasoning_content:
        event({"reasoning_content": parsed.reasoning_content})
    if parsed.content:
        event({"content": parsed.content})
    for tc in tool_calls:
        event({"tool_calls": [tc]})
    event({}, parsed.finish_reason)
    event({}, usage_obj=usage)
    handler.wfile.write(b"data: [DONE]\n\n")
    handler.wfile.flush()


class _TurnCache:
    """Bounded thread-safe cache of sampled token IDs for bit-exact KV prefix reuse."""

    def __init__(self, limit=256):
        self.limit = limit
        self._lock = threading.Lock()
        self._items = OrderedDict()

    def get(self, key):
        with self._lock:
            val = self._items.get(key)
            if val is not None:
                self._items.move_to_end(key)
            return val

    def record(self, parsed):
        if not parsed.raw_ids:
            return
        raw = list(parsed.raw_ids)
        if raw[-1] == EOS:
            raw[-1] = RETURN
        elif raw[-1] != RETURN:
            raw.append(RETURN)
        msg = {
            "role": "assistant",
            "reasoning_content": parsed.reasoning_content,
            "content": parsed.content,
            "tool_calls": _turn_to_openai_tool_calls(parsed),
        }
        keys = [("sig", assistant_signature(msg))]
        cids = assistant_call_ids(msg)
        if cids:
            keys.append(("ids", cids))
        with self._lock:
            for k in keys:
                self._items[k] = raw
                self._items.move_to_end(k)
            while len(self._items) > self.limit:
                self._items.popitem(last=False)


class _OpenAIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def end_headers(self):
        if getattr(self, "interaction_id", None):
            self.send_header("X-Outpost-Interaction", self.interaction_id)
        super().end_headers()

    def _route(self):
        path = self.path.split("?", 1)[0]
        run_id = None
        if path.startswith("/s/"):
            parts = path.split("/", 3)
            if len(parts) == 4:
                run_id = parts[2]
                path = "/" + parts[3]
        return run_id, path

    def _check_auth(self):
        auth = self.headers.get("Authorization", "")
        return secrets.compare_digest(auth, "Bearer " + self.server.api_key)

    def do_GET(self):
        _, path = self._route()
        if path == "/health":
            body = json.dumps({"ok": True, "model": MODEL}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if not self._check_auth():
            self.send_error(401, "Unauthorized")
            return
        if path == "/v1/models":
            body = json.dumps(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": MODEL,
                            "object": "model",
                            "owned_by": PROVIDER,
                            "context_length": self.server.context,
                        }
                    ],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404, "Not Found")

    def do_POST(self):
        run_id, path = self._route()
        if not self._check_auth():
            self.send_error(401, "Unauthorized")
            return
        if path != "/v1/chat/completions":
            self.send_error(404, "Not Found")
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            check(0 < size <= 20 * 1024 * 1024, "invalid request size")
            payload = json.loads(self.rfile.read(size))
        except Exception as exc:  # noqa: BLE001
            self._send_json_error(400, f"Malformed request: {exc}")
            return
        try:
            self.server.handle_chat(payload, self, run_id=run_id)
        except BrokenPipeError:
            return
        except Exception as exc:  # noqa: BLE001
            self.server.last_error = f"{type(exc).__name__}: {exc}"
            self._send_json_error(500, f"{type(exc).__name__}: {str(exc)[:240]}")

    def _send_json_error(self, status, message):
        body = json.dumps(
            {"error": {"message": message, "type": "server_error"}}
        ).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()


class OpenAIServer:
    """Thread-safe loopback OpenAI Chat Completions server backed by INTELLECT-4."""

    def __init__(
        self,
        tok,
        generate,
        *,
        port=0,
        context=DEFAULT_CONTEXT,
        max_tokens=DEFAULT_MAX_TOKENS,
        api_key=None,
    ):
        self.tok = tok
        self.generate = generate
        self.context = context
        self.max_tokens = max_tokens
        self.api_key = api_key or secrets.token_hex(32)
        self.turn_cache = _TurnCache()
        self.interactions = provider_trace.Interactions()
        self._recorders = {}
        self._streams = {}
        self._rec_lock = threading.Lock()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", port), _OpenAIHandler)
        self._httpd.daemon_threads = True
        self._httpd.api_key = self.api_key
        self._httpd.context = self.context
        self._httpd.last_error = None
        self._httpd.handle_chat = self._handle_chat
        self.port = self._httpd.server_port
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True
        )

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.port}/v1"

    def run_url(self, run_id):
        return f"http://127.0.0.1:{self.port}/s/{run_id}/v1"

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(3)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def register_run(self, run_id, stream=""):
        bucket = []
        with self._rec_lock:
            self._recorders[run_id] = bucket
            self._streams[run_id] = stream
        return bucket

    def unregister_run(self, run_id):
        with self._rec_lock:
            self._streams.pop(run_id, None)
            return self._recorders.pop(run_id, [])

    def _record_stats(self, run_id, stats):
        if not run_id:
            return
        with self._rec_lock:
            bucket = self._recorders.get(run_id)
            if bucket is not None:
                bucket.append(stats)

    def _handle_chat(self, payload, handler, *, run_id=None):
        messages = payload.get("messages") or []
        tools = payload.get("tools") or None
        effort = payload.get("reasoning_effort")
        stream = bool(payload.get("stream", False))
        requested = (
            payload.get("max_completion_tokens")
            or payload.get("max_tokens")
            or self.max_tokens
        )
        requested = max(64, min(int(requested), self.max_tokens))

        pilot = os.environ.get("OUTPOST_BFCL") == "1"
        if pilot:
            import bfcl_bridge

            with self._rec_lock:
                stream_path = self._streams.get(run_id, "")
                check(stream_path and len(self._recorders[run_id]) < 20, "BFCL turn limit")
            messages, tools = bfcl_bridge.prepare(stream_path, messages)
        prompt_ids = render_messages(
            self.tok,
            messages,
            tools=tools,
            reasoning_effort=effort,
            turn_cache=self.turn_cache,
            max_context=self.context,
            min_gen=min(1024, requested),
        )
        cap = min(requested, self.context - len(prompt_ids))
        check(cap >= 16, "context exhausted")

        with self._rec_lock:
            event_stream = self._streams.get(run_id, "")
        output_ids, stats = self.generate(prompt_ids, cap, False)
        direct = not event_stream and stats.get("route_id")
        if direct:
            event_stream = self.interactions.begin(
                messages, handler.headers.get("X-Outpost-Interaction", "")
            )
            handler.interaction_id = event_stream.split("/")[1]
        for message in reversed(messages):
            if message.get("role") != "tool":
                break
            if message.get("tool_call_id"):
                link(stats, event_stream, "feedback", [(message["tool_call_id"], None, None)])
        decision, offset, previous = stats, 0, ""
        self._record_stats(run_id, stats)
        parsed = parse_completion(self.tok, output_ids, tools=tools)

        # If the model ended with only untagged reasoning (no visible message and no
        # tool calls), gently prefill the official <｜user｜><｜content｜> frame on
        # top of the warm KV cache so the harness gets a clean visible answer instead
        # of an empty turn failure.
        total_out = len(output_ids)
        if not parsed.tool_calls and not parsed.content.strip():
            raw_prefix = (
                output_ids[:-1]
                if output_ids and output_ids[-1] in (RETURN, EOS)
                else list(output_ids)
            )
            recover_prompt = prompt_ids + raw_prefix + [USER_OPEN, CONTENT_OPEN]
            recover_room = self.context - len(recover_prompt)
            if recover_room >= 64:
                rec_ids, rec_stats = self.generate(
                    recover_prompt, min(2048, recover_room), False
                )
                link(stats, event_stream, "retry")
                decision, offset, previous = rec_stats, 2, stats.get("route_id", "")
                rec_stats["recovery"] = True
                self._record_stats(run_id, rec_stats)
                rec_parsed = parse_completion(
                    self.tok, [USER_OPEN, CONTENT_OPEN, *rec_ids], tools=tools
                )
                parsed.malformed_calls = rec_parsed.malformed_calls
                parsed.content = rec_parsed.content
                parsed.tool_calls = rec_parsed.tool_calls
                parsed.finish_reason = rec_parsed.finish_reason
                parsed.hit_stop = rec_parsed.hit_stop
                parsed.raw_ids = raw_prefix + [USER_OPEN, CONTENT_OPEN, *rec_ids]
                total_out += len(rec_ids)


        provider_trace.decision(decision, event_stream, parsed, offset, previous)
        if direct:
            self.interactions.finish(event_stream, parsed)
        if not parsed.tool_calls and not parsed.content.strip():
            parsed.content = (parsed.reasoning_content or "").strip() or "(no output)"
        self.turn_cache.record(parsed)
        if pilot:
            parsed.tool_calls = bfcl_bridge.transport(stream_path, parsed.tool_calls)
        send_completion(
            handler,
            parsed,
            len(prompt_ids),
            total_out,
            cached_tokens=int(stats.get("cached_tokens", 0)),
            stream=stream,
        )


def write_models_config(agent_dir, base_url, api_key, *, context=DEFAULT_CONTEXT, max_tokens=DEFAULT_MAX_TOKENS):
    agent_dir.mkdir(parents=True, exist_ok=True)
    spec = {
        "providers": {
            PROVIDER: {
                "baseUrl": base_url,
                "api": "openai-completions",
                "apiKey": api_key,
                "models": [
                    {
                        "id": MODEL,
                        "name": MODEL,
                        "reasoning": True,
                        "input": ["text"],
                        "contextWindow": context,
                        "maxTokens": max_tokens,
                    }
                ],
            }
        }
    }
    (agent_dir / "models.json").write_text(json.dumps(spec, indent=2) + "\n")


def command(
    folder,
    task,
    base_url,
    key,
    *,
    local=False,
    thinking=DEFAULT_THINKING,
    subagent_effort=DEFAULT_SUBAGENT_EFFORT,
    context=DEFAULT_CONTEXT,
    max_tokens=DEFAULT_MAX_TOKENS,
):
    if local:
        check(
            os.environ.get("AGENT_TEST_NS") == "1"
            and {n for _, n in socket.if_nameindex()} == {"lo"},
            "namespace required",
        )
        root = Path(os.environ["OUTPOST_AGENT_DIR"])
        py = Path(os.environ["OUTPOST_KERNEL"])
    else:
        root = Path.cwd() / "pa"
        py = root / "python/bin/python3.12"
    binary = root / "prime-agent"
    check(digest(binary) == (ARM if local else X64), "invalid agent")
    check(thinking in VALID_THINKING, f"invalid thinking level: {thinking}")
    check(
        subagent_effort in VALID_SUBAGENT,
        f"invalid subagent effort: {subagent_effort}",
    )
    folder = folder.resolve()
    home = folder / "home"
    agent = home / ".prime/agent"
    wd = folder / "work"
    wd.mkdir(parents=True, exist_ok=True)
    (wd / "artifacts").mkdir(exist_ok=True)
    sessions = folder / "sessions"
    sessions.mkdir(exist_ok=True)
    temp = folder / "tmp"
    temp.mkdir(exist_ok=True)
    write_models_config(
        agent, base_url, key, context=context, max_tokens=max_tokens
    )
    # Full native environment: keep system tools, git, curl, uv, compilers, and
    # network access available to python_repl and bash()!
    sys_path = os.environ.get(
        "PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    )
    env = dict(os.environ)
    env.update(
        {
            "HOME": str(home),
            "TMPDIR": str(temp),
            "PRIME_AGENT_KERNEL_PYTHON": str(py),
            "PATH": f"{py.parent}:{root}:{sys_path}",
            "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "NO_PROXY": "127.0.0.1,localhost",
            "TERM": "dumb",
        }
    )
    env.pop("UV_OFFLINE", None)
    env.pop("PYTHONSAFEPATH", None)
    check(bool(task and task.strip()) and len(task) <= 200000, "empty or oversized prompt")
    saved = sorted(
        (p for p in sessions.rglob("*.jsonl") if p.is_file()),
        key=lambda p: p.stat().st_mtime_ns,
    )
    argv = [
        str(binary),
        "--offline",
        "--session-dir",
        str(sessions),
        *(["--resume", str(saved[-1])] if saved else []),
        "--provider",
        PROVIDER,
        "--model",
        MODEL,
        "--thinking",
        thinking,
        "--subagent-effort",
        subagent_effort,
        *(["--system-prompt", "Run the supplied simulated tools."]
          if os.environ.get("OUTPOST_BFCL") == "1" else ["--append-system-prompt", APPEND_PROMPT]),
        "-p",
        "--mode",
        "json",
        "--",
        task,
    ]
    return argv, env, wd


def _extract_events(events_path):
    rows = []
    for line in events_path.read_bytes().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    starts = {}
    actions = []
    for e in rows:
        etype = e.get("type")
        if etype == "tool_execution_start":
            starts[e.get("toolCallId")] = e
        elif etype == "tool_execution_end":
            cid = e.get("toolCallId")
            st = starts.get(cid, {})
            out = text(e.get("result") or {})
            is_err = bool(e.get("isError"))
            actions.append(
                {
                    "id": cid,
                    "name": e.get("toolName") or st.get("toolName") or "python_repl",
                    "arguments": st.get("args", {}),
                    "ok": not is_err,
                    "output": out[:4000],
                }
            )
    assistants = [
        e["message"]
        for e in rows
        if e.get("type") == "message_end"
        and isinstance(e.get("message"), dict)
        and e["message"].get("role") == "assistant"
    ]
    answer = ""
    reasoning = ""
    stop_reason = None
    # A missing final answer must never fall back to a prior tool turn.
    for msg in assistants[-1:]:
        parts = msg.get("content") or []
        txt = "".join(
            p.get("text", "")
            for p in parts
            if isinstance(p, dict) and p.get("type") == "text"
        ).strip()
        rtxt = "".join(
            p.get("thinking", "") or p.get("text", "")
            for p in parts
            if isinstance(p, dict) and p.get("type") in ("thinking", "reasoning")
        ).strip()
        answer = txt
        reasoning = rtxt
        stop_reason = msg.get("stopReason")
    return answer, reasoning, stop_reason, actions, assistants


def completed_answer(rc, stop_reason, answer):
    """A finished response is separate from verification of the requested artifact."""
    return rc == 0 and stop_reason == "stop" and answer.strip() not in ("", "(no output)")


def ask(
    t,
    generate,
    folder,
    prompt,
    *,
    server=None,
    thinking=None,
    subagent_effort=None,
    timeout=1200,
    context=DEFAULT_CONTEXT,
    max_tokens=DEFAULT_MAX_TOKENS,
):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_to = folder / "turns" / secrets.token_hex(12)
    save_to.mkdir(parents=True)
    run_id = secrets.token_hex(8)
    owned = server is None
    if owned:
        server = OpenAIServer(
            t, generate, context=context, max_tokens=max_tokens
        ).start()
    try:
        server.register_run(run_id, f"{folder.name}/turns/{save_to.name}/events.jsonl")
        cmd, env, wd = command(
            folder,
            prompt,
            server.run_url(run_id),
            server.api_key,
            thinking=thinking or DEFAULT_THINKING,
            subagent_effort=subagent_effort or DEFAULT_SUBAGENT_EFFORT,
            context=server.context,
            max_tokens=server.max_tokens,
        )
        start = time.monotonic()
        with (
            (save_to / "events.jsonl").open("xb") as log,
            (save_to / "stderr").open("xb") as err,
        ):
            rc = subprocess.run(
                cmd,
                cwd=wd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=err,
                timeout=timeout,
                check=False,
            ).returncode
        wall = time.monotonic() - start
        turns = server.unregister_run(run_id)
        # Leave models.json pointed at the persistent loopback URL so direct
        # interactive `prime-agent` runs in this session work immediately.
        if not owned:
            write_models_config(
                folder / "home/.prime/agent",
                server.base_url,
                server.api_key,
                context=server.context,
                max_tokens=server.max_tokens,
            )
    finally:
        if owned:
            server.stop()

    stderr_text = (save_to / "stderr").read_text(errors="replace").strip()
    answer, reasoning, stop_reason, actions, _ = _extract_events(
        save_to / "events.jsonl"
    )
    if rc != 0 and not answer:
        detail = stderr_text[-400:] or getattr(server._httpd, "last_error", None) or f"exit {rc}"
        raise RuntimeError(f"Prime Agent failed (rc={rc}): {detail}")
    saved = sorted(
        (p for p in (folder / "sessions").rglob("*.jsonl") if p.is_file()),
        key=lambda p: p.stat().st_mtime_ns,
    )
    if os.environ.get("OUTPOST_BFCL") == "1":
        from bfcl_bridge import actions_for

        actions_for(save_to, actions)
    errors = sum(not a["ok"] for a in actions)
    return {
        "answer": answer,
        "reasoning_preview": reasoning[:600] if reasoning else "",
        "stop_reason": stop_reason,
        "wall_s": wall,
        "calls": len(actions),
        "errors": errors,
        "exit_code": rc,
        "session": saved[-1].name if saved else "",
        "turns": turns,
        "actions": actions,
        "verified": completed_answer(rc, stop_reason, answer),
    }


def raw_complete(t, generate, prompt, *, max_new_tokens=512, reasoning_effort="low", context=DEFAULT_CONTEXT):
    """Direct local Blackwell inference check bypassing Prime Agent."""
    messages = [{"role": "user", "content": prompt}]
    ids = render_messages(
        t,
        messages,
        reasoning_effort=reasoning_effort,
        max_context=context,
        min_gen=min(512, max_new_tokens),
    )
    cap = min(max_new_tokens, context - len(ids))
    out, stats = generate(ids, cap, False)
    parsed = parse_completion(t, out)
    if stats.get("route_id"):
        interactions = provider_trace.Interactions()
        stream = interactions.begin(messages)
        provider_trace.decision(stats, stream, parsed)
        interactions.finish(stream, parsed)
    return {
        "answer": parsed.content or parsed.reasoning_content,
        "reasoning": parsed.reasoning_content,
        "finish_reason": parsed.finish_reason,
        "turns": [stats],
        "verified": True,
    }


# Legacy helpers kept for offline ARM64 replay test compatibility.
def send(h, name, value, call_id, n, m, visible=""):
    from intellect4 import ParsedToolCall, ParsedTurn

    calls = [ParsedToolCall(id=call_id, name=name, arguments=value)] if name else []
    parsed = ParsedTurn(
        content=visible if name else (value or ""),
        tool_calls=calls,
        finish_reason="tool_calls" if name else "stop",
    )
    send_completion(h, parsed, n, m, stream=True)


def feedback(p, call_id, args):
    a, r = p["messages"][-2:]
    check(
        a["role"] == "assistant"
        and r["role"] == "tool"
        and r["tool_call_id"] == call_id,
        "uncorrelated tool result",
    )
    (toolcall,) = a["tool_calls"]
    spec = toolcall["function"]
    check(
        toolcall["id"] == call_id
        and spec["name"] == "python_repl"
        and json.loads(spec["arguments"]) == args,
        "agent replay mismatch",
    )
    return text(r)
