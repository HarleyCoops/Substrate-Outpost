"""Interactive client for the resident Outpost worker, including on-host use."""

import argparse
import json
import os
import secrets
import sys
import time
from pathlib import Path

from common import check, save
from outpost_tools import PROFILE
from workspace import label


def local(job):
    queue = Path("queue")
    check(queue.is_dir() and not Path("exitcode").exists(), "worker unavailable")
    path = queue / secrets.token_hex(12)
    save(path.with_suffix(".request"), job)
    result = path.with_suffix(".result")
    end = time.monotonic() + 780
    while not result.is_file():
        if time.monotonic() > end or Path("exitcode").exists():
            raise TimeoutError(f"check {result} before retrying")
        time.sleep(0.2)
    return json.loads(result.read_bytes())


def display(reply):
    if not reply["ok"]:
        print("Request failed —", reply["error"], file=sys.stderr)
        return
    for row in reply.get("actions", []):
        status = "ok" if row.get("ok") else ("error" if "id" in row else "rejected")
        print(
            f"[{status}] {row['name']}", json.dumps(row["arguments"]), file=sys.stderr
        )
    print(reply["answer"], flush=True)


def chat(session, profile, submit):
    print(
        f"INTELLECT-4 · {session} · {profile or 'workspace'} · /exit to disconnect",
        file=sys.stderr,
    )
    while True:
        try:
            message = input("you> " if sys.stdin.isatty() else "")
        except (EOFError, KeyboardInterrupt):
            return
        if message.strip() in ("/exit", "/quit"):
            return
        if not message.strip():
            continue
        job = {"action": "ask", "session": session, "prompt": message}
        if profile:
            job["tools"] = profile
        display(submit(job))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=label)
    parser.add_argument("--tools", choices=[PROFILE])
    args = parser.parse_args()
    chat(args.session, args.tools, local)
