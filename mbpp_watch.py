"""Archive completed MBPP sessions, publish scored metadata and end a dedicated lease."""

import argparse
import fcntl
import json
import os
import time
from pathlib import Path

import controller as c
import lease_sync
import mbpp_report
from common import check, save
from mbpp import session_name
from workspace import label


def archive(client, sid, root, base):
    folder = root / "completed"
    folder.mkdir(mode=0o700, exist_ok=True)
    for split in ("validation", "test"):
        for path in (base / split).glob("*/result.json"):
            task = json.loads(path.read_bytes())
            if task["attempts"][-1]["lease"] != root.name:
                continue
            name = label(task["session"])
            check(
                name == session_name(split, path.parent),
                "unexpected workspace",
            )
            meta = folder / (name + ".json")
            if meta.exists():
                continue
            dest = folder / (name + ".tgz")
            result = lease_sync.transfer(client, sid, "snapshot", dest, session=name)
            check(
                result["files"] > 0 and result["skipped"] == 0,
                "incomplete MBPP snapshot",
            )
            save(meta, result)
            print("Archived", name, flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument(
        "--stop-after-sweep",
        action="store_true",
        help="release a dedicated Outpost after the benchmark and publication",
    )
    args = parser.parse_args()
    base = args.base
    root, sid = c.active()
    client = c.SandboxClient(c.APIClient())
    c.check_lease(client, sid, c.NAME)
    with (base / "publisher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        last = None
        while not (root / "released").exists():
            try:
                report = mbpp_report.collect(base)
                if report != last:
                    save(base / "progress.json", report)
                    print(report, flush=True)
                    last = report
                archive(client, sid, root, base)
                if (root / "prime-traces/receipt.json").exists():
                    mbpp_report.publish(base, root)
                if (base / "sweep.json").exists():
                    current = json.loads((root / "collector.json").read_bytes())
                    published = base / "publication.json"
                    required = sum(
                        1
                        for path in base.glob("*/*/*/grade.json")
                        if json.loads(path.read_bytes())["lease"] == root.name
                    )
                    if (
                        current["status"] == "watching"
                        and published.exists()
                        and json.loads(published.read_bytes())["attempts"] >= required
                        and current["events"]
                        == current["published"]
                        == current["prime_traces"]["published"]
                    ):
                        if args.stop_after_sweep:
                            check(c.active() == (root, sid), "active lease changed")
                            (root / "stop").touch()
                        return
            except Exception as exc:  # noqa: BLE001 - retry transient transport failures
                print("Publication retry", type(exc).__name__, flush=True)
            time.sleep(75)


if __name__ == "__main__":
    main()
