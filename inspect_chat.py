"""Private, read-only viewer for a direct Prime Agent terminal."""

import argparse
import datetime
import json
import os
import re
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import controller as c


def clean(text):
    return "".join(x if x.isprintable() or x == "\n" else " " for x in str(text))


def show(data, args, seen):
    entries = []
    for line in data.splitlines(keepends=True):
        if not line.endswith(b"\n"):
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if record.get("type") != "message":
            continue
        m = record["message"]
        clock = datetime.datetime.fromtimestamp(m["timestamp"] / 1000).strftime(
            "%H:%M:%S"
        )
        role = m["role"]
        blocks = m.get("content", [])
        if isinstance(blocks, str):
            blocks = [{"type": "text", "text": blocks}]
        body = "\n".join(i.get("text", "") for i in blocks if i.get("type") == "text")
        calls = [i for i in blocks if i.get("type") == "toolCall"]
        if role == "assistant":
            label = (
                (m.get("stopReason") or "") + " " + " ".join(i["name"] for i in calls)
            )
            if args.full:
                body += "".join(
                    "\n" + json.dumps(i["arguments"], ensure_ascii=False, indent=2)
                    for i in calls
                )
        elif role == "toolResult":
            label = m.get("toolName", "") + (
                " ERROR" if m.get("isError") else " returned"
            )
        elif role == "user":
            label = ""
        else:
            continue
        entries.append((clock, role, label, body))
    if not seen:
        print(
            f"{len(entries)} messages · {sum(r == 'toolResult' for _, r, _, _ in entries)} results · {sum(r == 'toolResult' and l.endswith(' ERROR') for _, r, l, _ in entries)} flagged errors · local time"
        )
        seen = max(0, len(entries) - args.last) if args.last else 0
    for number, (clock, role, label, body) in enumerate(entries[seen:], seen + 1):
        title = clean(f"{number:4}  {clock}  {role} {label}").replace("\n", " ")
        if args.full:
            print(title + "\n" + clean(body).strip() + "\n")
        else:
            snippet = " ".join(clean(body).split())
            print(title + "  " + snippet[:110] + ("…" if len(snippet) > 110 else ""))
    return len(entries)


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--last",
        type=int,
        help="initial message count, defaults to 12 or all with --full",
    )
    ap.add_argument(
        "--full",
        action="store_true",
        help="print visible messages, arguments and results in full",
    )
    source = ap.add_mutually_exclusive_group()
    source.add_argument(
        "--saved",
        action="store_true",
        help="read the latest local archive without contacting the GPU",
    )
    source.add_argument(
        "--watch",
        action="store_true",
        help="follow new messages every 10 seconds, Ctrl+C to exit viewer",
    )
    args = ap.parse_args()
    if args.last is None:
        args.last = 0 if args.full else 12
    if args.last < 0:
        ap.error("expected nonnegative --last")
    os.umask(0o077)
    root, sid = c.active()
    if args.saved:
        paths = [
            root / k / "interactive.tgz" for k in ["recovery", "checkpoints"]
        ] + list((root / "interactive-backups").glob("*.tgz"))
        path = max(
            (p for p in paths if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            default=None,
        )
        if not path:
            sys.exit("No saved interactive archive yet.")
        print("Saved", path)
        with tarfile.open(path) as arc:
            members = [
                m
                for m in arc
                if m.isfile() and re.fullmatch(r"sessions/[\w-]+\.jsonl", m.name)
            ]
            for m in members:
                print(m.name)
                show(arc.extractfile(m).read(), args, 0)
        return
    cli = c.SandboxClient(c.APIClient())
    c.check_lease(cli, sid, os.environ.get("OUTPOST_NAME", "substrate-outpost"))
    folder = c.REMOTE + "/state/interactive/sessions"
    name = c.command(
        cli,
        sid,
        f'cd {folder} && find . -maxdepth 1 -type f -name "*.jsonl" -printf "%T@ %f\\n" | sort -rn | head -1 | cut -d" " -f2-',
        timeout=15,
    )
    if not re.fullmatch(r"[\w-]+\.jsonl", name):
        sys.exit("No terminal session found.")
    print("Live", name)
    seen = 0
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "session"
        while True:
            cli.download_file(sid, folder + "/" + name, str(path), timeout=25)
            seen = show(path.read_bytes(), args, seen)
            if not args.watch:
                return
            time.sleep(10)


if __name__ == "__main__":
    try:
        run()
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    except Exception as exc:  # noqa: BLE001 - omit transport credentials and private output
        sys.exit(
            f"Viewer unavailable ({type(exc).__name__}). Try --saved for the local copy."
        )
