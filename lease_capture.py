"""Worker-side, read-only session projection. Run via stdin, using only stdlib."""

import base64
import gzip
import hashlib
import json
import os
import re
import stat
import sys
import tarfile
from pathlib import Path

NAME = re.compile(r"[a-zA-Z0-9][\w-]{0,47}", re.ASCII)
EXCLUDE = {
    ".git",
    ".ssh",
    ".netrc",
    ".venv",
    "__pycache__",
    "node_modules",
    ".cache",
    ".prime",
}


def sessions(root):
    if root.is_dir() and not root.is_symlink():
        for folder in sorted(root.iterdir()):
            if (
                NAME.fullmatch(folder.name)
                and folder.is_dir()
                and not folder.is_symlink()
            ):
                yield folder


def visible(value):
    if isinstance(value, str):
        return value
    return "".join(
        item.get("text", "") for item in value or [] if item.get("type") == "text"
    )


def project(event):
    kind = event.get("type")
    if kind in {"agent_start", "agent_end", "turn_start", "turn_end"}:
        return {"event": kind}
    if kind == "message_end":
        msg = event["message"]
        if msg["role"] in ("user", "assistant"):
            return {
                "event": "message",
                "role": msg["role"],
                "text": visible(msg.get("content")),
                "stop": msg.get("stopReason"),
                "error": msg.get("errorMessage"),
                "timestamp": msg.get("timestamp"),
                "usage": msg.get("usage"),
            }
    if kind in {"tool_execution_start", "tool_execution_end"}:
        result = event.get("result") or {}
        return {
            "event": kind,
            "call": event.get("toolCallId"),
            "tool": event.get("toolName"),
            "args": event.get("args"),
            "output": visible(result.get("content")),
            "error": event.get("isError"),
        }
    if kind in {"error", "retry", "auto_retry_start", "auto_retry_end", "agent_error"}:
        return {"event": kind, "error": event.get("error") or event.get("message")}


def interactive_rows(obj, calls):
    """Project saved Prime Agent messages from a terminal without an event feed."""
    if obj.get("type") != "message":
        return []
    msg = obj["message"]
    role = msg["role"]
    if role in ("user", "assistant"):
        calls.clear()
        rows = [project({"type": "message_end", "message": msg})]
        if role == "assistant":
            content = msg.get("content")
            for item in content if isinstance(content, list) else []:
                if item.get("type") == "toolCall":
                    calls[item["id"]] = item
            if not calls and msg.get("stopReason") in {
                "stop",
                "length",
                "aborted",
                "error",
            }:
                rows.append({"event": "turn_end"})
        return rows
    if role != "toolResult":
        return []
    cid = msg["toolCallId"]
    if cid not in calls:
        return []
    # A saved declaration alone is not evidence the tool ran. Only emit the
    # pair once the matching result arrives. No execution time is inferred.
    result = project(
        {
            "type": "tool_execution_end",
            "toolCallId": cid,
            "toolName": msg["toolName"],
            "isError": msg["isError"],
            "result": msg,
        }
    )
    item = calls.pop(cid)
    rows = [
        {
            "event": "tool_execution_start",
            "call": cid,
            "tool": item.get("name"),
            "args": item.get("arguments"),
        },
        result,
    ]
    if not calls:
        rows.append({"event": "turn_end"})
    return rows


def terminal_limit(file):
    """Return the byte boundary of the last completed user request."""
    end = pos = 0
    for line in file:
        if not line.endswith(b"\n"):
            break
        pos += len(line)
        try:
            obj = json.loads(line)
            msg = obj.get("message", {})
            if (
                obj.get("type") == "message"
                and msg.get("role") == "assistant"
                and msg.get("stopReason") in {"stop", "error", "aborted", "length"}
            ):
                end = pos
        except (ValueError, AttributeError):
            continue
    file.seek(0)
    return end


def collect(root, out, offsets):
    invalid = pending = 0
    for session in sessions(root):
        turns = session / "turns"
        sources = [session / "rejections.jsonl"]
        if turns.is_dir() and not turns.is_symlink():
            sources.extend(sorted(turns.glob("*/events.jsonl")))
        # Older direct SSH chats have no turns feed. Newer providers already
        # supply direct API observations in the routing spool.
        saved = session / "sessions"
        if (
            session.name == "interactive"
            and not turns.exists()
            and not (root.parent / "routing").exists()
            and saved.is_dir()
            and not saved.is_symlink()
        ):
            sources.extend(sorted(saved.glob("*.jsonl")))
        for path in sources:
            if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
                continue
            key = path.relative_to(root).as_posix()
            with path.open("rb") as f:
                offset = offsets.get(key, 0)
                if offset > os.fstat(f.fileno()).st_size:
                    invalid += 1
                    continue
                terminal = path.parent == saved
                limit = None
                if terminal and (session / ".publish-on-stop").is_file():
                    limit = terminal_limit(f)
                    if limit <= offset:
                        continue
                calls = {}
                cursor = offset
                # Replay call context locally across polls. Transfer only the
                # new suffix of each append-only transcript.
                if terminal:
                    if cursor == os.fstat(f.fileno()).st_size:
                        continue
                    offset = 0
                f.seek(offset)
                for line in f:
                    if limit is not None and offset >= limit:
                        break
                    if not line.endswith(b"\n"):
                        pending += 1
                        break
                    pos = offset
                    offset += len(line)
                    try:
                        obj = json.loads(line)
                        if terminal:
                            rows = interactive_rows(obj, calls)
                        elif path.name == "rejections.jsonl":
                            rows = [
                                {
                                    "event": "rejection",
                                    "error": obj.get("result"),
                                    "tool": obj.get("name"),
                                }
                            ]
                        else:
                            row = project(obj)
                            if (row and session.name.startswith("bfcl-v3-")
                                    and re.fullmatch(r"call_[a-f0-9]{20}", row.get("call") or "")):
                                meta = path.with_name("bfcl-" + row["call"] + ".json")
                                if meta.is_file() and not meta.is_symlink():
                                    call = json.loads(meta.read_bytes())
                                    row.update(tool=call["name"], args=call["arguments"])
                                    if row["event"] == "tool_execution_end":
                                        row["error"] = bool(row["error"] or not call.get("ok"))
                            rows = [row]
                    except (ValueError, TypeError, KeyError, AttributeError):
                        if pos >= cursor:
                            invalid += 1
                        rows = [{"event": "malformed"}]
                    if pos >= cursor:
                        # One source line can contain several observations.
                        # Their byte keys fit inside that line, keeping the
                        # resume cursor at the actual next line boundary.
                        for i, row in enumerate(rows):
                            if row:
                                out.write(json.dumps([key, pos + i, row]) + "\n")
                out.write(json.dumps([key, offset, None]) + "\n")
    # A single append-only cursor covers all immutable per-generation files.
    routes = root.parent / "routing"
    index = routes / "index.jsonl"
    if not routes.is_symlink() and index.is_file() and not index.is_symlink():
        offset = offsets.get("@routing", 0)
        with index.open("rb") as f:
            if offset > os.fstat(f.fileno()).st_size:
                raise ValueError("truncated route index")
            f.seek(offset)
            for line in f:
                if not line.endswith(b"\n"):
                    pending += 1
                    break
                obj = json.loads(line)
                if obj["event"] == "packet":
                    gid = obj["generation"]
                    if not re.fullmatch("[0-9a-f]{32}", gid):
                        raise ValueError("bad route id")
                    path = routes / (gid + ".bin")
                    if (
                        path.is_symlink()
                        or not path.is_file()
                        or path.stat().st_size > 65536 * 288
                    ):
                        raise ValueError("invalid route file")
                    obj["payload"] = base64.b64encode(path.read_bytes()).decode()
                    if obj.get("score_status") == "captured":
                        path = routes / (gid + ".scores")
                        if (
                            path.is_symlink()
                            or not path.is_file()
                            or path.stat().st_size > 1024 * 40 * 256 * 4
                        ):
                            raise ValueError("invalid score file")
                        obj["scores"] = base64.b64encode(path.read_bytes()).decode()
                stream = "@routing"
                if obj["event"] == "observation":
                    stream = obj["stream"]
                    if not re.fullmatch("@api/[0-9a-f]{32}", stream):
                        raise ValueError("invalid observation stream")
                    obj = obj["data"]
                    if obj["event"] not in (
                        "message",
                        "tool_proposed",
                        "tool_returned",
                    ):
                        raise ValueError("invalid observation")
                out.write(json.dumps([stream, offset, obj]) + "\n")
                offset += len(line)
            out.write(json.dumps(["@routing", offset, None]) + "\n")
    return {"invalid": invalid, "partial_lines": pending}


def snapshot(session, dest, quick=False):
    """Make a restore-compatible archive even for a busy session with a venv."""
    count = size = skipped = 0
    with tarfile.open(dest, "x:gz", compresslevel=1) as tar:
        for area in ("sessions", "work"):
            base = session / area
            if not base.is_dir() or base.is_symlink():
                continue
            for folder, dirs, files in os.walk(base):
                here = Path(folder)
                dirs[:] = sorted(
                    (
                        d
                        for d in dirs
                        if d not in EXCLUDE
                        and not d.startswith(".env")
                        and not (here / d).is_symlink()
                    ),
                    key=lambda d: (d != "artifacts", d),
                )
                for name in sorted(files):
                    p = here / name
                    rel = p.relative_to(session)
                    if (
                        quick
                        and area == "work"
                        and not {"artifacts", "runs"}.intersection(rel.parts[1:-1])
                    ):
                        continue
                    if name in EXCLUDE or name.startswith(".env") or p.is_symlink():
                        continue
                    if (
                        len(rel.parts) >= 30
                        or not str(rel).isprintable()
                        or "\\" in str(rel)
                    ):
                        skipped += 1
                        continue
                    try:
                        st = p.lstat()
                    except FileNotFoundError:
                        skipped += 1
                        continue
                    if not stat.S_ISREG(st.st_mode):
                        continue
                    if count >= 30000 or size + st.st_size > 1024**3:
                        skipped += 1
                        continue
                    with p.open("rb") as src:
                        info = tarfile.TarInfo(rel.as_posix())
                        info.size = st.st_size
                        info.mode = 0o600
                        tar.addfile(info, src)
                    count += 1
                    size += st.st_size
    return {"files": count, "skipped": skipped}


def main():
    os.umask(0o077)
    root = Path("state")
    dest = Path(sys.argv[1])
    action = sys.argv[2]
    if action == "list":
        print(json.dumps([p.name for p in sessions(root)]))
        return
    if action == "events":
        offsets = json.loads(Path(str(dest) + ".offsets").read_bytes())
        with gzip.open(dest, "xt", encoding="utf-8") as out:
            report = collect(root, out, offsets)
    else:
        folder = next(p for p in sessions(root) if p.name == sys.argv[3])
        report = snapshot(folder, dest, quick=action == "recovery")
    with dest.open("rb") as f:
        report["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    print(json.dumps(report))


if __name__ == "__main__":
    main()
