"""Project completed Prime Agent event files on the worker using only stdlib.

Run from the worker root. Never read workspace files, stderr or credential files.
"""

import gzip
import hashlib
import json
import os
import re
import sys
from pathlib import Path


def visible(content):
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content or [] if p.get("type") == "text")


def project(path):
    prompt = answer = stop = model = None
    calls = {}
    usage = {"input": 0, "output": 0}
    finished = False
    timestamp = end_ms = None
    errors = []
    for line in path.read_bytes().splitlines():
        event = json.loads(line)
        kind = event.get("type")
        if kind == "message_end":
            msg = event["message"]
            if msg["role"] == "user":
                prompt = visible(msg["content"])
                timestamp = msg.get("timestamp")
            if msg["role"] == "assistant":
                end_ms = msg.get("timestamp")
                stop = msg.get("stopReason")
                model = msg.get("model")
                answer = visible(msg["content"]) if stop == "stop" else None
                if msg.get("errorMessage"):
                    errors.append(msg["errorMessage"][:500])
                for k in usage:
                    usage[k] += int((msg.get("usage") or {}).get(k) or 0)
        elif kind == "tool_execution_start":
            calls[event["toolCallId"]] = {
                "name": event.get("toolName"),
                "arguments": event.get("args"),
                "error": None,
            }
        elif kind == "tool_execution_end":
            call = calls.setdefault(
                event["toolCallId"], {"name": event.get("toolName")}
            )
            call.update(
                output=visible((event.get("result") or {}).get("content")),
                error=event.get("isError"),
            )
        elif kind == "agent_end":
            finished = True
    if not finished:
        return None
    return {
        "kind": "turn",
        "start_ms": timestamp,
        "end_ms": end_ms,
        "prompt": prompt,
        "answer": answer,
        "stop": stop,
        "model": model,
        "usage": usage,
        "tools": list(calls.values()),
        "errors": errors,
    }


def rejection(row):
    # The current worker appends a session-wide log. Never guess the parent turn.
    return {
        "kind": "rejection",
        "name": row.get("name"),
        "errors": [str((row.get("result") or {}).get("error", ""))[:500]],
    }


def collect(root, seen, output):
    stats = {"written": 0, "pending": 0, "invalid": 0}

    def emit(key, obj):
        output.write(json.dumps({"key": key, **obj}, ensure_ascii=False) + "\n")
        stats["written"] += 1

    for folder in sorted(root.iterdir()):
        if not re.fullmatch(r"[a-zA-Z0-9][\w-]{0,47}", folder.name, re.ASCII):
            continue
        if folder.is_symlink() or not folder.is_dir():
            continue
        turns = folder / "turns"
        if turns.is_dir() and not turns.is_symlink():
            for path in sorted(turns.glob("*/events.jsonl")):
                key = str(path.relative_to(root))
                if key in seen or path.is_symlink() or path.parent.is_symlink():
                    continue
                try:
                    row = project(path)
                    if row:
                        emit(key, row)
                    else:
                        stats["pending"] += 1
                except (OSError, KeyError, TypeError, ValueError, AttributeError):
                    stats["invalid"] += 1
        path = folder / "rejections.jsonl"
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as stream:
                for i, line in enumerate(stream):
                    key = f"{folder.name}/rejections/{i}"
                    if key in seen:
                        continue
                    try:
                        if line.endswith(b"\n"):
                            emit(key, rejection(json.loads(line)))
                    except (KeyError, TypeError, ValueError, AttributeError):
                        stats["invalid"] += 1
    return stats


if __name__ == "__main__":
    os.umask(0o077)
    dest = Path(sys.argv[1])
    seen = (
        set(json.loads(Path(sys.argv[2]).read_bytes())) if len(sys.argv) > 2 else set()
    )
    with gzip.open(dest, "xt", encoding="utf-8") as stream:
        report = collect(Path("state"), seen, stream)
    report["sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
    print(json.dumps(report))
