"""Collect on the controller. Export only pseudonymous signals and reviewed chat turns."""

import argparse
import fcntl
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import controller
import lease_recorder
import trace_dataset as dataset
import trace_store as store
from common import check, save
from controller import DEFAULT_WORKER, WORKERS
from trace_decisions import cached, classify, signal


def summary(rows):
    traces, sft = dataset.project(rows, cached())
    return {
        "events": len(traces),
        "sessions": len({r["session_id"] for r in traces}),
        "outcomes": dict(Counter(r["status"] for r in traces)),
        "failures": dict(
            Counter(r["failure_class"] for r in traces if r["failure_class"])
        ),
        "training": len(sft),
    }


def revision_inputs(folder):
    return sorted(
        (p.name, p.stat().st_mtime_ns)
        for glob in (
            "captures/*/*.jsonl.gz",
            "approved/*",
            "incorrect/*",
            "outpost-error-*.json",
        )
        for p in folder.glob(glob)
    )


def poll(connections):
    """Retire ended leases independently. Never rediscover or replace a lease."""
    reports = {}
    counts = Counter(written=0, pending=0, invalid=0)
    for worker, (client, sid) in list(connections.items()):
        try:
            status = client.get(sid).status.upper()
            if status in {"TERMINATED", "ERROR", "TIMEOUT", "PREEMPTED"}:
                del connections[worker]
                reports[worker] = {"status": "stopped"}
                continue
            result = store.collect((client, sid), worker)
            counts.update(result)
            reports[worker] = {"status": "watching", **result}
        except Exception as exc:  # noqa: BLE001 - isolate failures by lease
            reports[worker] = {"status": "retrying", "error": type(exc).__name__}
    return {"workers": reports, **counts}


def watch(repo, interval, workers):
    """Follow the selected leases with one archive and one publisher."""
    check(interval >= 30, "minimum collection interval is 30 seconds")
    folder = store.home()
    stop = folder / "stop"
    with (folder / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stop.unlink(missing_ok=True)
        connections = {name: store.connect(name) for name in dict.fromkeys(workers)}
        deadline = time.monotonic() + 300 * 60
        published = None
        commit = None
        while not stop.exists() and time.monotonic() < deadline:
            state = {"time": int(time.time()), "pid": os.getpid(), "repo": repo}
            try:
                state.update(poll(connections))
                current = revision_inputs(folder)
                if current != published:
                    rows = list(store.records())
                    if rows:
                        classify(rows)
                        commit = dataset.publish(rows, repo)
                    published = current
                retry = any(
                    r["status"] == "retrying" for r in state["workers"].values()
                )
                state.update(
                    revision=commit, status="retrying" if retry else "watching"
                )
            except Exception as exc:  # noqa: BLE001 - isolate one polling cycle
                # The archive remains usable if classification or upload fails.
                state.update(status="retrying", error=type(exc).__name__)
            save(folder / "watch.json", state)
            print(json.dumps(state), flush=True)
            if not connections and state["status"] == "watching":
                break
            for _ in range(interval):
                if stop.exists():
                    break
                time.sleep(1)
        save(
            folder / "watch.json",
            {"time": int(time.time()), "status": "stopped", "revision": commit},
        )


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(prog="outpost-traces", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    collect = sub.add_parser(
        "collect", help="download newly completed events from a running worker"
    )
    collect.add_argument("--worker", choices=WORKERS, default=DEFAULT_WORKER)
    sub.add_parser(
        "status", help="count private records, labels and training approvals"
    )
    sub.add_parser("stop", help="stop only the local collector")
    sub.add_parser("list", help="show private record IDs and diagnostic signals")
    sub.add_parser("classify").add_argument("--refresh", action="store_true")
    sub.add_parser("review").add_argument("id")
    sub.add_parser(
        "incorrect", help="record a wrong answer confirmed by an independent check"
    ).add_argument("id")
    approval = sub.add_parser("approve")
    approval.add_argument("id")
    approval.add_argument("digest")
    for name in ("watch", "export", "publish"):
        cmd = sub.add_parser(name)
        cmd.add_argument("repo", help="Hugging Face owner/dataset")
        if name == "watch":
            cmd.add_argument("--interval", type=int, default=120)
            cmd.add_argument(
                "--worker",
                choices=WORKERS,
                action="append",
                help="repeat for multiple leases (default: substrate-outpost)",
            )
        if name == "export":
            cmd.add_argument("folder", type=Path, help="new local export directory")
    args = parser.parse_args(argv)
    if args.command == "watch":
        return watch(args.repo, args.interval, args.worker or [DEFAULT_WORKER])
    if args.command == "stop":
        (store.home() / "stop").touch()
        return
    if args.command == "collect":
        print(json.dumps(store.collect(worker=args.worker)))
        return
    rows = list(store.records())
    if args.command == "status":
        result = summary(rows)
        if (controller.STATE / "current").is_file():
            root, _ = controller.active()
            result["automatic"] = lease_recorder.status(root)
        path = store.home() / "watch.json"
        if path.exists():
            result["watch"] = json.loads(path.read_text())
            with (store.home() / "watch.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    result["watch"]["active"] = True
                else:
                    result["watch"]["active"] = False
        print(json.dumps(result, indent=2))
    elif args.command == "list":
        for row in rows:
            print(row["id"], row["session"], row["kind"], signal(row) or "completed")
    elif args.command in ("approve", "review", "incorrect"):
        row = next((r for r in rows if r["id"] == args.id), None)
        check(row, "unknown record")
        if args.command == "incorrect":
            check(
                row["kind"] == "turn" and not signal(row), "expected a completed turn"
            )
            check(
                not (store.home() / "approved" / dataset.fingerprint(row)).exists(),
                "already approved for training, review earlier Hub revisions before changing it",
            )
            folder = store.home() / "incorrect"
            folder.mkdir(exist_ok=True, mode=0o700)
            (folder / row["id"]).touch(mode=0o600)
        elif args.command == "review":
            dataset.reviewable(row)
            print(json.dumps(dataset.chat_turn(row), indent=2))
            print("Content digest", dataset.fingerprint(row))
        else:
            dataset.approve(row, args.digest)
    elif args.command == "classify":
        classify(rows, args.refresh)
        print(json.dumps(summary(rows), indent=2))
    elif args.command == "export":
        args.folder.mkdir(exist_ok=False, parents=True, mode=0o700)
        dataset.build(rows, args.repo, args.folder)
        print(args.folder.resolve())
    elif args.command == "publish":
        classify(rows)
        print(dataset.publish(rows, args.repo))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as e:
        sys.exit(f"outpost-traces: {e}")
