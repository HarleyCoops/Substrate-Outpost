"""Loopback model provider only. Upstream Prime Agent owns every tool execution."""

import json
import os
import secrets
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from common import check, digest


def tokenizer(path):
    from tokenizers import Tokenizer

    check(
        digest(path)
        == "d530214eb867f380ca0f76c1f2064439b4b1bd6e5056cbff1100fb4088b695ac",
        "wrong tokenizer",
    )
    tok = Tokenizer.from_file(str(path))
    check(tok.token_to_id("<｜return｜>") == 128016, "wrong token map")
    return tok


def enc(tok, text):
    ids = tok.encode(text, add_special_tokens=False).ids
    check(not any(i <= 1 or i >= 128000 for i in ids), "structural token in data")
    return ids


def content(tok, text):
    return [128010, *enc(tok, text), 128011]


def tool(tok, name, data):
    return [128006, 128008, *enc(tok, name), 128009, *content(tok, data), 128007]


def text(m):
    body = m["content"]
    if isinstance(body, str):
        return body
    check(
        isinstance(body, list) and all(x["type"] == "text" for x in body), "text only"
    )
    return "".join(x["text"] for x in body)


def encode(t, payload):
    system, *others = payload["messages"]
    check(
        system["role"] == "system" and all(m["role"] == "user" for m in others),
        "unexpected prompt roles",
    )
    (spec,) = [d["function"] for d in payload["tools"]]
    check(spec["name"] == "python_repl", "wrong tool")
    ids = [0, 128000, 128002, 128012, *enc(t, '{"depth": 128}'), 128013]
    ids += tool(
        t,
        spec["name"],
        json.dumps(
            {k: v for k, v in spec.items() if k not in ("type", "name")},
            ensure_ascii=False,
        ),
    )
    ids += content(t, text(system)) + [128003]
    for m in others:
        ids += [128004, *content(t, text(m)), 128005]
    return ids + [128001]


def parse(tok, ids, visible=None):
    check(
        ids
        and ids[-1] in (1, 128016)
        and not any(i in (0, 1, 128016) for i in ids[:-1]),
        "not a complete single turn",
    )
    # Discard untagged reasoning; never display it or treat it as an instruction.
    start = next((i for i, t in enumerate(ids) if t >= 128000), len(ids))
    frame = ids[start:-1]
    # The official grammar permits a visible message AND a tool in one turn.
    # Strip only a complete leading user block. The original ids stay in history.
    if frame[:2] == [128004, 128010] and frame[-2:] == [128011, 128007]:
        end = frame.index(128011, 2)
        check(
            frame[end : end + 3] == [128011, 128005, 128006]
            and all(i < 128000 for i in frame[2:end]),
            "bad message before tool",
        )
        if visible is not None:
            visible.append(tok.decode(frame[2:end], skip_special_tokens=False))
        frame = frame[end + 2 :]
    if frame[:2] == [128004, 128010] and frame[-2:] == [128011, 128005]:
        body = frame[2:-2]
        check(body and max(body) < 128000, "unexpected nested tags")
        return None, tok.decode(body, skip_special_tokens=False).strip()
    check(
        ids[-1] == 128016
        and frame[:2] == [128006, 128008]
        and frame[-2:] == [128011, 128007],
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
    take(128010)
    args = {}
    while pos < len(frame) - 2:
        take(128014)
        take(128008)
        key = value(128009)
        take(128010)
        check(key not in args, "duplicate parameter")
        args[key] = value(128011)
        take(128015)
    take(128011)
    take(128007)
    check(pos == len(frame), "extra tool fields")
    return name, args


PROVIDER = "substrate-local"
MODEL = "INTELLECT-4"
X64 = "b2810be67409f392e30fb043f4286a663603f117acb84e70432be7143aaaa443"
ARM = "855b6eeee5e99a65da34544eed49429c9cbf4bd49e9b56107feec89516bd51d4"


SYSTEM = """You are Prime Agent running INTELLECT-4 locally on Substrate Outpost. Keep answers concise. Use python_repl for tools. Each call must be one of: print(integer arithmetic), print(open('repo/README.md').read(2000)), print(open('artifacts/file.txt','w').write('literal text')), or import os followed by print(os.listdir('.')). Use relative paths within the workspace only. No shell, network, or other imports. Reuse existing results. Report failures honestly. Finish with a visible answer."""


def command(folder, task, port, key, local):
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
    folder = folder.resolve()
    home = folder / "home"
    agent = home / ".prime/agent"
    agent.mkdir(parents=True, exist_ok=True)
    wd = folder / "work"
    wd.mkdir(exist_ok=True)
    (wd / "artifacts").mkdir(exist_ok=True)
    sessions = folder / "sessions"
    sessions.mkdir(exist_ok=True)
    temp = folder / "tmp"
    temp.mkdir(exist_ok=True)
    env = {
        "HOME": str(home),
        "TMPDIR": str(temp),
        "PRIME_AGENT_KERNEL_PYTHON": str(py),
        "PATH": f"{py.parent}:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "UV_OFFLINE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONSAFEPATH": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "NO_PROXY": "127.0.0.1,localhost",
        "TERM": "dumb",
    }
    spec = {
        "providers": {
            PROVIDER: {
                "baseUrl": f"http://127.0.0.1:{port}/v1",
                "api": "openai-completions",
                "apiKey": key,
                "models": [
                    {
                        "id": MODEL,
                        "name": MODEL,
                        "reasoning": False,
                        "input": ["text"],
                        "contextWindow": 8192,
                        "maxTokens": 1536,
                    }
                ],
            }
        }
    }
    (agent / "models.json").write_text(json.dumps(spec))
    system, user = SYSTEM, task
    check(
        user.strip()
        and len(user) <= 6000
        and not user.lstrip().startswith(("-", "/", "!", "@")),
        "use a plain user prompt",
    )
    # A restored workspace may have a new path. --continue looks up the old cwd.
    saved = list(sessions.rglob("*.jsonl"))
    check(len(saved) <= 1, "ambiguous Prime Agent session")
    argv = [
        str(binary),
        "--offline",
        "--session-dir",
        str(sessions),
        *(["--resume", str(saved[0])] if saved else []),
        "--no-context-files",
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--provider",
        PROVIDER,
        "--model",
        MODEL,
        "--thinking",
        "off",
        "--subagent-effort",
        "off",
        "--system-prompt",
        system,
        "-p",
        "--mode",
        "json",
        user,
    ]
    return argv, env, wd


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        srv = self.server
        try:
            check(
                self.path == "/v1/chat/completions"
                and secrets.compare_digest(
                    self.headers.get("Authorization", ""), "Bearer " + srv.key
                ),
                "invalid client",
            )
            size = int(self.headers.get("Content-Length", "0"))
            check(0 < size < 500000, "request size")
            payload = json.loads(self.rfile.read(size))
            check(
                payload["model"] == MODEL and payload["stream"],
                "unexpected model or protocol",
            )
            srv.infer(payload, self)
        except (
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
            OSError,
            IndexError,
        ) as exc:
            srv.error = type(exc).__name__ + ": " + str(exc)[:110]
            self.send_error(400, "Invalid or incomplete agent turn")


def invoke(folder, task, infer, local=False):
    folder.mkdir(parents=True, exist_ok=True)
    save_to = folder / "turns" / secrets.token_hex(12)
    save_to.mkdir(parents=True)
    with HTTPServer(("127.0.0.1", 0), Handler) as srv:
        srv.key = secrets.token_hex(32)
        srv.infer = infer
        srv.folder = folder
        srv.error = None
        cmd, env, wd = command(folder, task, srv.server_port, srv.key, local)

        thread = threading.Thread(target=srv.serve_forever, args=(0.07,), daemon=True)
        thread.start()
        start = time.monotonic()
        try:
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
                    timeout=600,
                    check=False,
                ).returncode
            wall = time.monotonic() - start
        finally:
            srv.shutdown()
            thread.join(2)
            (folder / "home/.prime/agent/models.json").unlink(missing_ok=True)
        check(rc == 0 and not srv.error, srv.error or "CLI process failed")
    rows = [json.loads(l) for l in (save_to / "events.jsonl").read_bytes().splitlines()]
    cli = [
        e["message"]
        for e in rows
        if e["type"] == "message_end" and e["message"]["role"] == "assistant"
    ]
    check(
        cli
        and cli[-1].get("stopReason") == "stop"
        and all(m.get("model") == MODEL and m.get("provider") == PROVIDER for m in cli),
        "incomplete upstream turn",
    )
    answer = "".join(
        c["text"] for c in cli[-1]["content"] if c["type"] == "text"
    ).strip()
    check(bool(answer), "empty response")
    (state,) = list((folder / "sessions").rglob("*.jsonl"))
    ends = [e for e in rows if e["type"] == "tool_execution_end"]
    return {
        "answer": answer,
        "wall_s": wall,
        "calls": len(ends),
        "errors": sum(bool(e["isError"]) for e in ends),
        "session": state.name,
        "events": save_to / "events.jsonl",
    }


def send(h, name, value, call_id, n, m, visible=""):
    h.send_response(200)
    h.send_header("Content-Type", "text/event-stream")
    h.send_header("Connection", "close")
    h.end_headers()
    response_id = "chatcmpl-" + secrets.token_hex(8)

    def event(delta, finish=None, usage=None):
        row = {
            "id": response_id,
            "object": "chat.completion.chunk",
            "model": MODEL,
            "created": int(time.time()),
            "choices": []
            if usage
            else [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        if usage:
            row["usage"] = usage
        h.wfile.write(("data: " + json.dumps(row) + "\n\n").encode())

    event({"role": "assistant"})
    if name and visible:
        event({"content": visible})
    if name:
        event(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(value)},
                    }
                ]
            }
        )
    else:
        event({"content": value})
    event({}, "tool_calls" if name else "stop")
    event({}, usage={"prompt_tokens": n, "completion_tokens": m, "total_tokens": n + m})
    h.wfile.write(b"data: [DONE]\n\n")
    h.wfile.flush()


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


def history(t, p):
    """Re-render saved CLI messages, never hidden reasoning or invented tool results."""
    system, *messages = p["messages"]
    check(messages and messages[-1]["role"] == "user", "expected user prompt")
    heading = encode(t, dict(p, messages=[system]))[:-1]
    blocks = []
    for m in messages:
        role = m["role"]
        if role == "user":
            blocks.append([128004, *content(t, text(m)), 128005])
            continue
        check(blocks and role in ("assistant", "tool"), "unknown role")
        if role == "tool":
            blocks[-1] += tool(t, "python_repl", text(m))
            continue
        ids = [128001]
        if m.get("content"):
            ids += [128004, *content(t, text(m)), 128005]
        for c in m.get("tool_calls") or []:
            spec = c["function"]
            args = json.loads(spec["arguments"])
            check(
                spec["name"] == "python_repl" and set(args) == {"code"},
                "unknown previous call",
            )
            ids += [
                128006,
                128008,
                *enc(t, "python_repl"),
                128009,
                128010,
                128014,
                128008,
                *enc(t, "code"),
                128009,
                *content(t, args["code"]),
                128015,
                128011,
                128007,
            ]
        blocks[-1] += ids + [128016, 128000]
    result = []
    for block in reversed(blocks):
        if len(result) + len(heading) + len(block) + 1 > 6656:
            break
        result = block + result
    check(result, "latest prompt does not fit")
    return heading + result + [128001]


def ask(t, generate, folder, prompt):
    from workspace import authorize

    turns = []
    calls = []
    last = []
    visible_answer = None
    feedbacks = []

    def infer(p, handler):
        nonlocal last, visible_answer
        check(len(turns) < 9 and visible_answer is None, "turn budget exhausted")
        if not turns:
            ids = history(t, p)
        else:
            cid, args = calls[-1]
            reply = feedback(p, cid, args)
            feedbacks.append(reply)
            ids = last + [128000, *tool(t, "python_repl", reply[:4096]), 128001]
        cap = min(1536, 8192 - len(ids))
        check(cap >= 128, "context full; send a shorter prompt")
        output, stats = generate(ids, cap, False)
        turns.append(stats)
        visible = []
        name, value = parse(t, output, visible)
        cid = "call_" + secrets.token_hex(10)
        if name:
            check(len(calls) < 8 and output[-1] == 128016, "tool budget or stop token")
            authorize(folder / "work", name, value)
            calls.append((cid, value))
            last = ids + output
        else:
            check(value, "empty answer")
            visible_answer = value
        send(handler, name, value, cid, len(ids), len(output), "".join(visible))

    receipt = invoke(folder, prompt, infer)
    rows = [json.loads(l) for l in receipt.pop("events").read_bytes().splitlines()]
    start = [e for e in rows if e["type"] == "tool_execution_start"]
    end = [e for e in rows if e["type"] == "tool_execution_end"]
    check(len(start) == len(end) == len(calls) == len(feedbacks), "missing feedback")
    for (cid, args), a, b, result in zip(calls, start, end, feedbacks, strict=True):
        check(
            a["toolCallId"] == b["toolCallId"] == cid
            and a["args"] == args
            and a["toolName"] == b["toolName"] == "python_repl",
            "event identity",
        )
        check(text(b["result"]) == result, "tool result changed")
    check(receipt["answer"] == visible_answer, "answer mismatch")
    receipt.update(turns=turns, verified=not receipt["errors"])
    return receipt
