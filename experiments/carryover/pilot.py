"""Run the frozen paired GSM8K tool-rule pilot against an existing Outpost."""

import argparse
import fcntl
import hashlib
import json
import secrets
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import gsm8k
from common import check, save

PLAN_HASH = "e12533ea04bd4f2601d065b4331c3bdc8153f0936754f477c6fd0f5de69b5805"


def plan():
    raw = (HERE / "plan.json").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == PLAN_HASH, "unexpected trial plan")
    spec = json.loads(raw)
    check(spec["reference"] == gsm8k.DIGEST, "different dataset")
    return spec


def jobs(rows, tag):
    spec = plan()
    for slot, (question, arm) in enumerate(spec["order"]):
        prefix = (spec["memory"] + "\n\n") if arm == "rule" else ""
        yield {
            "action": "ask",
            "session": f"carry-{tag}-{slot}",
            "prompt": prefix + gsm8k.INSTRUCTIONS + rows[question - 1]["question"],
        }


def score(reply, gold):
    """Return fixed categories and counts. Keep generated content on the controller."""
    if not reply.get("ok"):
        return {"grade": "incomplete"}
    answer = gsm8k.number(reply.get("answer", ""))
    acts = reply["actions"]
    executed = [a for a in acts if "id" in a]
    check(len(executed) == reply["calls"], "tool receipt mismatch")
    errors = [
        a
        for a in acts
        if a.get("result", {}).get("error") == "single expression required"
    ]
    first = "none"
    if acts:
        first = "accepted" if "id" in acts[0] else "rejected"
    return {
        "grade": "unparsed"
        if answer is None
        else "correct"
        if answer == gold
        else "wrong",
        "first_proposal": first,
        "rule_rejections": len(errors),
        "all_rejections": len(acts) - len(executed),
        "executed": len(executed),
        "execution_errors": sum(not a["ok"] for a in executed),
        "generations": len(reply["turns"]),
        "predictions": sum(t["samples"] for t in reply["turns"]),
    }


def run(rows, folder, submit, inspect=None):
    """Never retry or overwrite a trial. Preserve interrupted runs separately."""
    spec = plan()
    tag = secrets.token_hex(6)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = {"plan_sha256": PLAN_HASH, "results": []}
    save(folder / "progress.json", report)
    for slot, job in enumerate(jobs(rows, tag)):
        n, arm = spec["order"][slot]
        meta = {"trial": slot + 1, "question": n, "arm": arm}
        print("Submitting", meta, flush=True)
        save(folder / "active.json", meta)
        start = time.monotonic()
        reply = submit(job)
        elapsed = round(time.monotonic() - start, 2)
        save(folder / f"private-{slot}.json", reply)
        metrics = score(reply, gsm8k.number(rows[n - 1]["answer"]))
        entry = dict(meta, **metrics, elapsed_s=elapsed)
        if metrics["grade"] != "incomplete" and inspect:
            entry.update(inspect(slot, reply))
        report["results"].append(entry)
        save(folder / "progress.json", report)
        print(json.dumps(entry), flush=True)
        if metrics["grade"] == "incomplete":
            raise RuntimeError("incomplete trial, see the private reply")
    save(folder / "complete.json", report)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--file", type=Path, help="offline copy of the pinned test split")
    ap.add_argument(
        "--run", action="store_true", help="submit to a running, billable Outpost"
    )
    args = ap.parse_args()
    if not args.run:
        print(json.dumps(plan(), indent=2))
        return
    import controller as c

    rows = gsm8k.dataset(args.file)
    client = c.SandboxClient(c.APIClient())
    root, sid = c.active()
    c.check_lease(client, sid, c.worker_name())
    status = json.loads((root / "status.json").read_bytes())
    check(
        status["state"] == "ready" and status["capture_mode"] == "full",
        "need a ready full-capture worker",
    )
    path = root / "experiments" / ("carry-" + secrets.token_hex(6))
    print("Private run directory", path, flush=True)

    def submit(job):
        check(
            not any((root / name).exists() for name in ("stop", "released")),
            "worker closing",
        )
        return c.exchange(client, sid, root, job, interactive=True)

    with (root / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        run(rows, path, submit)


if __name__ == "__main__":
    main()
