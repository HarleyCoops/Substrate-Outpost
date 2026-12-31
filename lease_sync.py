"""One controller-side collector per lease. Also attaches to an already running worker."""

import argparse
import fcntl
import gzip
import json
import os
import secrets
import tempfile
import time
from datetime import datetime
from pathlib import Path

import controller as c
import lease_hub
import prime_observations
import route_dataset
from common import check, digest, save
from lease_recorder import RESERVE
from route_dataset import database, ingest
from workspace import label

SOURCE = Path(__file__).with_name("lease_capture.py")


def transfer(client, sid, action, dest=None, session=None, offsets=None):
    """Use an independent read path even when a long request owns the session queue."""
    token = ".capture-" + secrets.token_hex(12)
    remote = c.REMOTE + "/" + token
    arg = " " + label(session) if session else ""
    run = f"cd {c.REMOTE} && ./pa/python/bin/python3.12 -ESB - {token} {action}{arg} <<'OUTPOST_END'\n{SOURCE.read_text()}\nOUTPOST_END"
    with tempfile.TemporaryDirectory() as td:
        cursor = Path(td) / "offsets"
        try:
            if offsets is not None:
                cursor.write_text(json.dumps(offsets))
                client.upload_file(sid, remote + ".offsets", str(cursor), timeout=25)
            report = json.loads(c.command(client, sid, run, timeout=70))
            if dest is not None:
                tmp = dest.with_suffix(".part")
                try:
                    client.download_file(sid, remote, str(tmp), timeout=90)
                    check(digest(tmp) == report["sha256"], "capture checksum mismatch")
                    tmp.replace(dest)
                finally:
                    tmp.unlink(missing_ok=True)
            return report
        finally:
            if dest is not None:
                c.command(
                    client,
                    sid,
                    "rm -f -- " + remote + " " + remote + ".offsets",
                    timeout=15,
                )


def checkpoint(client, sid, root, quick=False):
    folder = root / ("recovery" if quick else "checkpoints")
    folder.mkdir(mode=0o700, exist_ok=True)
    results = {}
    for name in transfer(client, sid, "list"):
        label(name)
        try:
            # MBPP sessions are immutable after their final grade. The
            # benchmark watcher already saved the full workspace, including
            # the transcript, before sealing this unique task name.
            archive = root / "completed" / (name + ".tgz")
            marker = archive.with_suffix(".json")
            if name.startswith("mbpp-") and marker.is_file() and archive.is_file():
                import shutil

                meta = json.loads(marker.read_bytes())
                if not meta.get("skipped") and digest(archive) == meta["sha256"]:
                    dest = folder / archive.name
                    if not dest.exists() or digest(dest) != meta["sha256"]:
                        shutil.copyfile(archive, dest.with_suffix(".part"))
                        dest.with_suffix(".part").replace(dest)
                    results[name] = meta
                    continue
            result = transfer(
                client,
                sid,
                "recovery" if quick else "snapshot",
                folder / (name + ".tgz"),
                session=name,
            )
            results[name] = result
        except Exception as exc:  # noqa: BLE001 - isolate failures per session or transport
            results[name] = {"error": type(exc).__name__}
    save(folder / "manifest.json", results)
    return {
        "sessions": len(results),
        "failed": sum("error" in r for r in results.values()),
        "skipped": sum(r.get("skipped", 0) for r in results.values()),
    }


def upload(db, root, repo):
    path = root / "published.json"
    n = db.execute("SELECT count(*) FROM events").fetchone()[0]
    if not repo or not n:
        return {}
    if path.exists():
        old = json.loads(path.read_bytes())
        check(old["repo"] == repo, "destination changed during lease")
        if old["published"] == n:
            return old
    salt = root / "event.key"
    if not salt.exists():
        check(not path.exists(), "missing lease pseudonym key")
        with salt.open("xb") as f:
            f.write(secrets.token_bytes(32))
    key = salt.read_bytes()
    check(len(key) == 32, "pseudonym key lost")
    rows = (
        (s, i, json.loads(data))
        for s, i, data in db.execute(
            "SELECT stream,seq,data FROM events ORDER BY rowid"
        )
    )
    commit = lease_hub.publish(
        repo, rows, key, packet=lambda gid: route_dataset.payload(db, gid)
    )
    result = {"repo": repo, "published": n, "revision": commit}
    save(path, result)
    return result


def capture(client, sid, root, db):
    dest = root / "poll.gz"
    offsets = dict(db.execute("SELECT stream,pos FROM offsets"))
    report = transfer(client, sid, "events", dest, offsets=offsets)
    with gzip.open(dest, "rt") as lines:
        count = ingest(db, lines)
    dest.unlink()
    generations, positions = db.execute(
        "SELECT count(*), coalesce(sum(length(data)/288),0) FROM packets"
    ).fetchone()
    starts, linked, outcomes = route_dataset.coverage(db)
    return {
        "tool_calls": starts,
        "routed_calls": linked,
        "routed_outcomes": outcomes,
        "score_positions": db.execute(
            "SELECT coalesce(sum(length(scores)/40960),0) FROM forwards"
        ).fetchone()[0],
        "route_generations": generations,
        "route_positions": positions,
        "events": count,
        "invalid": report["invalid"],
        "partial_lines": report["partial_lines"],
    }


def cycle(client, sid, root, db, repo, final=False, prime=False):
    path = root / "collector.json"
    state = {"time": int(time.time()), "status": "finalizing" if final else "watching"}

    def attempt(step, fn):
        try:
            state.update(fn())
            state.pop(step + "_error", None)
        except Exception as exc:  # noqa: BLE001 - isolate failures per session or transport
            state[step + "_error"] = type(exc).__name__

    if final:
        save(path, state)

    def sync():
        attempt("capture", lambda: capture(client, sid, root, db))
        with (root / "hub.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            attempt("publish", lambda: upload(db, root, repo))
        if prime:
            attempt("prime", lambda: prime_observations.mirror(root, db, repo))

    sync()
    recovery = root / "recovery" / "manifest.json"
    if final or not recovery.exists() or time.time() - recovery.stat().st_mtime >= 600:
        attempt("recovery", lambda: {"recovery": checkpoint(client, sid, root, True)})
    if final:
        save(path, state)
        attempt("checkpoint", lambda: {"checkpoint": checkpoint(client, sid, root)})
        sync()
    if (
        state.get("invalid")
        or any(k.endswith("_error") for k in state)
        or any(
            state.get(k, {}).get("failed") or state.get(k, {}).get("skipped")
            for k in ("recovery", "checkpoint")
        )
    ):
        state["status"] = "incomplete" if final else "retrying"
    elif final:
        state["status"] = "finished"
    save(path, state)
    return state


def follow(root, worker, repo, interval, prime=False):
    check(interval >= 30, "minimum poll interval 30 seconds")
    sid = label((root / "sandbox.id").read_text().strip())
    client = c.SandboxClient(c.APIClient())
    check(not client.client.config.team_id, "select personal scope")
    c.check_lease(client, sid, worker)
    cutoff = datetime.fromisoformat(
        json.loads((root / "lease.json").read_text())["stop_utc"]
    ).timestamp()
    with (root / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = database(root)
        try:
            while True:
                final = (
                    (root / "finish").exists()
                    or (root / "stop").exists()
                    or time.time() >= cutoff - RESERVE
                )
                state = cycle(client, sid, root, db, repo, final, prime)
                print(json.dumps(state), flush=True)
                if final:
                    return
                end = min(time.time() + interval, cutoff - RESERVE)
                while time.time() < end and not any(
                    (root / x).exists() for x in ("stop", "finish", "released")
                ):
                    time.sleep(1)
                if (root / "released").exists():
                    return
        finally:
            db.close()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["follow", "publish", "check"])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--worker")
    parser.add_argument("--repo")
    parser.add_argument("--prime-traces", action="store_true")
    parser.add_argument("--interval", type=int, default=90)
    args = parser.parse_args()
    check(not args.prime_traces or args.repo, "Prime Traces needs trace_repo")
    if args.action == "check":
        if args.prime_traces:
            from verifiers.v1.trace import WireTrace

            check(WireTrace is not None, "missing verifiers")
            with prime_observations.connection() as client:
                client.list(limit=1, context=prime_observations.CONTEXT)
        if args.repo:
            api = lease_hub.identity(args.repo)
            if api.repo_exists(args.repo, repo_type="dataset"):
                check(
                    api.dataset_info(args.repo).private is True,
                    "private dataset required",
                )
        return
    check(args.root and args.root.is_dir(), "supply private lease directory")
    if args.action == "publish":
        check(
            args.repo and (args.root / "events.sqlite3").exists(),
            "missing dataset or events",
        )
        with (args.root / "collector.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            db = database(args.root)
            try:
                print(upload(db, args.root, args.repo))
                if args.prime_traces:
                    print(prime_observations.mirror(args.root, db, args.repo))
            finally:
                db.close()
    else:
        check(args.worker, "worker name required")
        follow(args.root, args.worker, args.repo, args.interval, args.prime_traces)


if __name__ == "__main__":
    main()
