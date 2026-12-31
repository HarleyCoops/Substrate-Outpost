"""Use a running personal Outpost without taking over its lease."""

import hashlib
import json
import os
import secrets
import sys

import controller as c
from bundle import ROOT, WORKER_FILES
from common import SHA, check, digest, engine_sha
from harness import X64


def discover(client, worker=c.DEFAULT_WORKER):
    check(worker in c.WORKERS, "unknown Outpost name")
    candidates = []
    cursor = None
    seen = set()
    while True:
        page = client.list(exclude_terminated=True, cursor=cursor)
        candidates.extend(
            s.id
            for s in page.sandboxes
            if s.name == worker and s.status.upper() == "RUNNING"
        )
        if not page.has_next:
            break
        cursor = page.next_cursor
        check(cursor and cursor not in seen, "incomplete sandbox listing")
        seen.add(cursor)
    check(
        len(candidates) == 1,
        f"expected one running personal {worker}, found {len(candidates)}",
    )
    return candidates[0]


def inspect_worker(client, sid, worker=c.DEFAULT_WORKER):
    c.check_lease(client, sid, worker)
    status = json.loads(
        c.command(
            client,
            sid,
            f"cd {c.REMOTE} && test ! -e exitcode && cat status.json",
        )
    )
    if status["state"] in ("ready", "busy"):
        check(
            status.get("gguf_sha") == SHA
            and status.get("engine_sha") == engine_sha()
            and status.get("agent_sha") == X64
            and status.get("slices") == 34223,
            "model, daemon or Prime Agent does not match this release",
        )
        hashes = c.command(
            client,
            sid,
            f"cd {c.REMOTE} && test -d queue && (sha256sum "
            + " ".join(WORKER_FILES)
            + " 2>/dev/null || printf missing)",
        )
        expected = [digest(ROOT / name) + "  " + name for name in WORKER_FILES]
        if hashes.splitlines() != expected:
            print(
                "Warning: live worker code differs from this checkout.", file=sys.stderr
            )
    return status


def install_chat(client, sid):
    """Deploy only the terminal client, leaving the running worker intact."""
    path = ROOT / "chat.py"
    staged = f".chat-{secrets.token_hex(12)}.py"
    client.upload_file(sid, f"{c.REMOTE}/{staged}", str(path), timeout=40)
    cmd = f"""set -eu
cd {c.REMOTE}
trap 'rm -f -- {staged}' EXIT
echo '{digest(path)}  {staged}' | sha256sum -c -
chmod 700 {staged}
./{staged} chat --help >/dev/null
target=/usr/local/bin/outpost
if [ "$(readlink "$target" || true)" = "{c.REMOTE}/chat.py" ]; then
    mv -T {staged} chat.py
else
    if [ -e "$target" ] || [ -L "$target" ] || [ -e chat.py ] || [ -L chat.py ]; then
        echo 'Existing outpost command or chat.py, refusing to overwrite' >&2
        exit 1
    fi
    mv -T {staged} chat.py
    {c.CHAT_LINK}
fi
"$target" chat --help"""
    c.command(client, sid, cmd)
    print("Installed /usr/local/bin/outpost. Run outpost chat in the SSH shell.")


def main(argv=None):
    os.umask(0o077)
    args = c.cli(argv, live=True)
    api = c.APIClient()
    check(
        api.config.api_key and not api.config.team_id,
        "run prime login and select your personal account",
    )
    client = c.SandboxClient(api)
    sid = discover(client, args.worker)
    status = inspect_worker(client, sid, args.worker)
    if args.cmd == "status":
        print(json.dumps(status, indent=2))
        return
    check(status["state"] in ("ready", "busy"), "worker still starting, retry later")
    if args.cmd == "install-chat":
        install_chat(client, sid)
        return
    # Keep receipts per worker without writing the supervisor's current pointer.
    key = hashlib.sha256(sid.encode()).hexdigest()[:16]
    root = c.STATE / "connections" / key / "worker"
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    c.submit(client, sid, root, args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, c.APIError, c.SandboxError, OSError, RuntimeError) as exc:
        sys.exit(f"outpost-live: {exc}")
