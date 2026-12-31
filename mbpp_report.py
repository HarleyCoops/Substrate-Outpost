"""Summarize isolated MBPP grades and join attempts to acknowledged CUDA traces."""

import argparse
import fcntl
import json
import os
import sqlite3
from pathlib import Path

import controller as c
import lease_hub
from common import check, save
from mbpp import MBPP, REVISION


def collect(base):
    report = {
        "dataset": MBPP,
        "revision": REVISION,
        "config": "sanitized",
        "protocol": "outpost-mbpp-v1",
        "training_approved": False,
    }
    for name, size in [("validation", 43), ("test", 257)]:
        rows = [
            json.loads(p.read_text())
            for p in sorted((base / name).glob("*/result.json"))
        ]
        attempts = [a for r in rows for a in r["attempts"]]
        report[name] = {
            "planned": size,
            "graded": len(rows),
            "first_pass": sum(r["first_pass"] for r in rows),
            "final_pass": sum(r["final_pass"] for r in rows),
            "repairs": sum(r["repairs"] for r in rows),
            "recovered": sum(not r["first_pass"] and r["final_pass"] for r in rows),
            "heldout_pass": sum(r["attempts"][-1]["heldout_pass"] for r in rows),
            "assertions": sum(len(r["attempts"][-1]["checks"]) for r in rows),
            "assertions_passed": sum(
                r["attempts"][-1]["checks"].count("pass") for r in rows
            ),
            "tool_calls": sum(a["calls"] for a in attempts),
            "tool_errors": sum(a["tool_errors"] for a in attempts),
            "generated_tokens": sum(a["tokens"] for a in attempts),
            "agent_request_seconds": round(sum(a["elapsed_s"] for a in attempts), 3),
        }
    return report


def private_rows(base, root):
    """Only export the typed outcome fields. Raw code, tests and errors stay local."""
    receipt = json.loads((root / "prime-traces/receipt.json").read_text())
    with sqlite3.connect(
        (root / "events.sqlite3").resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        rows = db.execute(
            "SELECT stream,seq,data FROM events ORDER BY rowid LIMIT ?",
            (receipt["published"],),
        )
        routed = lease_hub.route_rows(
            ((s, i, json.loads(d)) for s, i, d in rows),
            (root / "event.key").read_bytes(),
        )
        packets = {}
        calls = {}
        outcomes = {}
        for row in routed:
            gid = row["generation"]
            event = row["event"]
            if event == "packet":
                packets[gid] = row
            elif event == "call":
                calls.setdefault(gid, []).append(row)
            elif event == "tool_execution_end":
                outcomes[row["call_id"]] = row["status"]
    for split in ("validation", "test"):
        for path in sorted((base / split).glob("*/*/grade.json")):
            a = json.loads(path.read_text())
            if a["lease"] != root.name:
                continue
            gids = a["generations"]
            if not gids or not all(g in packets for g in gids):
                continue
            steps = [p for g in gids for p in calls.get(g, [])]
            frames = [
                {
                    **{
                        key: p[key]
                        for key in (
                            "call_id",
                            "generation",
                            "predictor_start",
                            "predictor_stop",
                        )
                    },
                    "outcome": outcomes.get(p["call_id"], "pending"),
                }
                for p in steps
            ]
            yield {
                "split": split,
                "task_id": int(path.parents[1].name),
                "attempt": int(a["attempt"]),
                "passed": bool(a["passed"]),
                "heldout_pass": bool(a["heldout_pass"]),
                "development_pass": bool(a["development_pass"]),
                "assertions": [x == "pass" for x in a["checks"]],
                "elapsed_s": float(a["elapsed_s"]),
                "tokens": int(a["tokens"]),
                "tool_calls": int(a["calls"]),
                "tool_errors": int(a["tool_errors"]),
                "frames": frames,
                "harness_completed": bool(a["harness_completed"]),
                "generations": gids,
                "positions": sum(packets[g]["end"] - packets[g]["start"] for g in gids),
                "score_status": [packets[g]["score_status"] for g in gids],
                "training_approved": False,
            }


def publish(base, root):
    with (root / "hub.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return publish_locked(base, root)


def publish_locked(base, root):
    from huggingface_hub import CommitOperationAdd

    receipt = json.loads((root / "prime-traces/receipt.json").read_text())
    repo = receipt["repo"]
    rows = list(private_rows(base, root))
    if not rows:
        return
    target = "benchmarks/mbpp/" + receipt["run"] + ".jsonl"
    blob = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
    api = lease_hub.identity(repo)
    info = api.dataset_info(repo)
    check(info.private is True, "private dataset required")
    if any(s.rfilename == target for s in info.siblings):
        old = Path(
            api.hf_hub_download(repo, target, repo_type="dataset", revision=info.sha)
        ).read_bytes()
        if old == blob:
            return
        before = {
            (r["split"], r["task_id"], r["attempt"]): r["generations"]
            for r in map(json.loads, old.splitlines())
        }
        after = {
            (r["split"], r["task_id"], r["attempt"]): r["generations"] for r in rows
        }
        check(
            all(after.get(k) == v for k, v in before.items()),
            "existing attempt changed",
        )
    rev = api.create_commit(
        repo_id=repo,
        repo_type="dataset",
        parent_commit=info.sha,
        operations=[CommitOperationAdd(path_in_repo=target, path_or_fileobj=blob)],
        commit_message=f"Update MBPP grades for {len(rows)} traced attempts",
    )
    save(
        base / "publication.json",
        {"revision": rev.oid, "attempts": len(rows), "path": target},
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--publish-private", action="store_true")
    args = parser.parse_args()
    print(json.dumps(collect(args.base), indent=2))
    if args.publish_private:
        publish(args.base, c.active()[0])
