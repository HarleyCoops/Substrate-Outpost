"""Controller-only storage and collection of projected Outpost events."""

import fcntl
import gzip
import hashlib
import hmac
import json
import os
import secrets
import tempfile
from pathlib import Path

import controller as c
import live
from common import check, digest


def home():
    root = c.STATE / "trajectories"
    check(
        not root.resolve().is_relative_to(Path(__file__).resolve().parent),
        "keep trajectory storage outside the checkout",
    )
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    check(root.stat().st_mode & 0o077 == 0, "private trajectory storage required")
    return root


def salt():
    path = home() / "salt"
    with path.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(secrets.token_bytes(32))
            stream.flush()
        stream.seek(0)
        key = stream.read()
        check(len(key) == 32, "bad pseudonym key")
        return key


def records():
    key = salt()

    def pseudonym(value):
        return hmac.digest(key, value.encode(), "sha256").hex()[:32]

    seen = set()
    for path in sorted((home() / "captures").glob("*/*.jsonl.gz")):
        lease = path.parent.name
        with gzip.open(path) as f:
            for line in f:
                row = json.loads(line)
                ident = pseudonym(lease + "/" + row["key"])
                if ident in seen:
                    continue
                seen.add(ident)
                session = row["key"].split("/")[0]
                row.update(
                    id=ident, session=pseudonym(lease + "/" + session), lease=lease
                )
                if (home() / "incorrect" / ident).is_file():
                    row["incorrect"] = True
                yield row


def connect(worker=c.DEFAULT_WORKER):
    """Resolve an existing personal lease. Never rent a GPU."""
    client = c.SandboxClient(c.APIClient())
    check(
        client.client.config.api_key and not client.client.config.team_id,
        "sign into Prime in personal scope",
    )
    sid = live.discover(client, worker)
    c.check_lease(client, sid, worker)
    return client, sid


def collect(connection=None, worker=c.DEFAULT_WORKER):
    client, sid = connection or connect(worker)
    c.check_lease(client, sid, worker)
    lease = hashlib.sha256(sid.encode()).hexdigest()[:16]
    root = home() / "captures" / lease
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (
        (root / "lock").open("a") as lock,
        tempfile.TemporaryDirectory(dir=root) as temp,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = Path(temp) / "seen.json"
        manifest.write_text(
            json.dumps([r["key"] for r in records() if r["lease"] == lease])
        )
        prefix = c.REMOTE + "/.trace-" + secrets.token_hex(12)
        data = Path(temp) / "capture.gz"
        try:
            client.upload_file(sid, prefix + ".json", str(manifest), timeout=60)
            src = Path(__file__).with_name("trace_source.py").read_text()
            cmd = (
                f"cd {c.REMOTE} && ./pa/python/bin/python3.12 -SB - "
                f"{prefix}.gz {prefix}.json <<'OUTPOST_SOURCE'\n{src}\nOUTPOST_SOURCE"
            )
            report = json.loads(c.command(client, sid, cmd))
            if report["written"]:
                c.download_ready(client, sid, prefix + ".gz", data, timeout=90)
                check(digest(data) == report["sha256"], "corrupt trajectory download")
                with gzip.open(data) as stream:
                    count = sum(bool(json.loads(line)["key"]) for line in stream)
                check(count == report["written"], "incomplete trajectory download")
                os.replace(data, root / (report["sha256"] + ".jsonl.gz"))
        finally:
            c.command(client, sid, f"rm -f -- {prefix}.json {prefix}.gz")
    return {k: report[k] for k in ("written", "pending", "invalid")}
