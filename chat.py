#!/workspace/outpost/pa/python/bin/python3.12 -ESBu
"""Talk to the resident Prime Agent queue from an SSH shell on the worker."""

import argparse
import fcntl
import json
import os
import secrets
import sys
import time
from pathlib import Path

from common import check, save
from workspace import label

ROOT = Path(__file__).resolve().parent
HELP = "/status   /paste (finish with /end)   /help   /exit"


def plain(value):
    """Keep untrusted terminal control sequences out of the SSH session."""
    return "".join(c for c in str(value) if c.isprintable() or c in "\n\t")


def status(root):
    check(
        (root / "queue").is_dir()
        and (root / "status.json").is_file()
        and not (root / "exitcode").exists()
        and not (root / "stop").exists(),
        "worker unavailable — run this command on a running Outpost",
    )
    state = json.loads((root / "status.json").read_bytes())
    check(state["state"] in ("ready", "busy"), "worker still starting")
    if state.get("pid"):
        os.kill(int(state["pid"]), 0)
    mode = state.get("mode", "standard")
    return plain(f"{mode} · {state['state']} · {state.get('context', '?')} tokens")


def submit(root, session, prompt, pending):
    status(root)
    check(not pending.exists(), "resume the pending turn before submitting")
    ident = secrets.token_hex(12)
    staged = root / "queue" / (ident + ".in")
    save(staged, {"action": "ask", "session": session, "prompt": prompt})
    # A reconnect can distinguish an interrupted write from a submitted job.
    save(pending, ident)
    staged.rename(staged.with_suffix(".request"))


def receive(root, pending, interactive):
    ident = label(json.loads(pending.read_bytes()))
    result = root / "queue" / (ident + ".result")
    staged = result.with_suffix(".in")
    if staged.exists():
        pending.unlink()
        staged.unlink()
        raise ValueError("interrupted before submission, send the prompt again")
    start = time.monotonic()
    refresh = start
    while not result.is_file():
        now = time.monotonic()
        if now >= refresh:
            status(root)
            if interactive:
                step = "Running" if result.with_suffix(".busy").exists() else "Queued"
                print(f"\r{step} · {int(now - start)}s  ", end="", flush=True)
            refresh = now + 1
        time.sleep(0.2)
    if interactive:
        print("\r" + " " * 40 + "\r", end="")
    reply = json.loads(result.read_bytes())
    if reply.get("ok") and reply.get("answer"):
        print(plain(reply["answer"]), flush=True)
        if interactive or reply.get("errors") or not reply.get("verified"):
            calls, errors = reply.get("calls", 0), reply.get("errors", 0)
            note = "" if reply.get("verified") else " · unverified"
            print(
                plain(f"[tool calls {calls} · errors {errors}{note}]"), file=sys.stderr
            )
    else:
        print("Agent error:", plain(reply.get("error") or "no answer"), file=sys.stderr)
    # Only remove this client's receipt after display. Keep the event stream.
    pending.unlink()
    result.unlink()
    return bool(reply.get("ok") and reply.get("answer") and reply.get("verified"))


def chat(root, session):
    session = label(session)
    info = status(root)
    interactive = sys.stdin.isatty()
    if interactive:
        try:
            import readline  # noqa: F401 - in-memory line editing on a TTY
        except ImportError:
            pass
        print(f"INTELLECT-4 · Prime Agent · {info}\nSession {session} · {HELP}")
        print("Turns are logged on this worker. Keep secrets out of chat.")
    base = root / "queue" / f"ssh-{session}"
    pending = base.with_suffix(".pending")
    with base.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(
                "session already open — use outpost chat OTHER_NAME"
            ) from None
        ok = True
        if pending.exists():
            print("Reconnecting to the previous turn…", file=sys.stderr)
            ok = receive(root, pending, interactive)
        while ok or interactive:
            try:
                prompt = input(f"{session}> " if interactive else "")
                command = prompt.strip()
                if not command:
                    continue
                if command in ("/exit", "/quit"):
                    break
                if command == "/help":
                    print(HELP)
                    continue
                if command == "/status":
                    print(status(root))
                    continue
                if command == "/paste":
                    lines = iter(lambda: input("… " if interactive else ""), "/end")
                    prompt = "\n".join(lines)
                    if not prompt.strip():
                        continue
            except EOFError:
                if interactive:
                    print()
                break
            submit(root, session, prompt, pending)
            ok = receive(root, pending, interactive)
    return 0 if ok else 1


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(prog="outpost", description=__doc__)
    sub = parser.add_subparsers(required=True)
    cmd = sub.add_parser("chat", help="start or resume a named Prime Agent session")
    cmd.add_argument(
        "session", nargs="?", default="ssh", type=label, help="default: ssh"
    )
    if (ROOT / "watch.py").is_file():
        import watch

        watch.options(
            sub.add_parser("watch", help="inspect expert activity on this worker")
        )
    args = parser.parse_args()
    if not hasattr(args, "session"):
        os.chdir(ROOT)
        watch.watch(args)
        return 0
    try:
        return chat(ROOT, args.session)
    except KeyboardInterrupt:
        print(
            f"\nDetached. Reopen with outpost chat {args.session}. Pending work continues.",
            file=sys.stderr,
        )
        return 130
    except (OSError, ValueError, KeyError) as e:
        sys.exit("outpost chat: " + plain(e))


if __name__ == "__main__":
    sys.exit(main())
