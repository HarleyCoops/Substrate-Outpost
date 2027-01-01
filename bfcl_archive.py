"""Save private pilot filesystem checkpoints and download compact Outpost measurements."""

import fcntl
import json
import time

import controller as c
from common import check, save


def read(path):
    return json.loads(path.read_bytes()) if path.exists() else {}


def checkpoint(cli, root, sid, stage):
    # Only the completed pilot needs indefinite retention. Interim recovery
    # checkpoints expire after a day even if the controller loses connectivity.
    receipt = root / f"checkpoint-{stage}.json"
    if not receipt.exists():
        c.check_lease(cli, sid, c.NAME)
        if stage == "final":
            check((root / "bfcl/done.json").is_file(), "pilot incomplete")
            c.command(
                cli,
                sid,
                f'cd {c.REMOTE} && test -z "$(find bfcl-archive -name "*.part" -print -quit)" && sync',
            )
        cp = cli.checkpoint(sid, ttl_seconds=None if stage == "final" else 86400)
        save(receipt, cp.model_dump(mode="json"))
        print(stage, cp.id, cp.state, flush=True)
    status = read(receipt)
    check(status["sandbox_id"] == sid, "checkpoint sandbox mismatch")
    if status["state"] != "DURABLE":
        cp = cli.wait_for_checkpoint(status["id"], timeout_seconds=3300)
        save(receipt, cp.model_dump(mode="json"))
        print(stage, cp.id, cp.state, cp.total_stored_bytes, flush=True)
    check(read(receipt)["state"] == "DURABLE", "checkpoint unavailable")


def measure(cli, root, sid):
    summary = json.loads(
        c.command(
            cli,
            sid,
            f"cd {c.REMOTE} && ./pa/python/bin/python3.12 -SB bfcl_observe.py",
            timeout=480,
        )
    )
    name = "outpost-measurements.json"
    temp = root / "metrics.part"
    cli.download_file(sid, c.REMOTE + "/" + name, str(temp), timeout=90)
    check(len(read(temp)["generations"]) == summary["generations"], "measurement count")
    temp.replace(root / name)
    print("Outpost", summary, flush=True)
    return summary


def archive(cli, root, sid):
    results = root / "bfcl"
    last = -1
    while not any((root / flag).exists() for flag in ["stop", "released"]):
        completed = sorted(results.glob("[0-4]-[0-9].json"))
        final = (results / "done.json").exists()
        if not completed and read(root / "collector.json").get("route_generations", 0):
            if not (root / "checkpoint-first.json").exists():
                checkpoint(cli, root, sid, "first")
            if not (root / "outpost-measurements.json").exists():
                measure(cli, root, sid)
        if not completed or (len(completed) == last and not final):
            time.sleep(6)
            continue
        if not (root / "checkpoint-first.json").exists() and not final:
            checkpoint(cli, root, sid, "first")
        summary = measure(cli, root, sid)
        last = len(completed)
        if final:
            info = read(results / "done.json")
            check(len(completed) == info["turns"] == 18, "missing turns")
            checkpoint(cli, root, sid, "final")
            data = [read(f)["response"] for f in completed]
            expected = sum(len(r["turns"]) for r in data)
            actions = sum(len(r["actions"]) for r in data)
            check(summary["generations"] == expected, "unfinished generation records")
            check(
                summary["calls"] == summary["feedback"] == actions,
                "review unpaired tool events",
            )
            for _ in range(60):
                state = read(root / "collector.json")
                if (
                    state.get("route_generations") == expected
                    and state.get("routed_outcomes") == actions
                    and state.get("routed_calls") == actions
                    and state.get("invalid") == 0
                ):
                    save(
                        root / "bfcl-archive.json",
                        dict(
                            summary,
                            checkpoint=read(root / "checkpoint-final.json")["id"],
                        ),
                    )
                    print(
                        "Final checkpoint durable, requesting controller drain",
                        flush=True,
                    )
                    (root / "stop").touch()
                    return
                time.sleep(5)
            raise TimeoutError("collector pending")
        for index in range(4):
            stage = f"scenario{index}"
            if any(
                read(f)["scenario"] == index and read(f)["turn"] == read(f)["total"]
                for f in completed
            ):
                checkpoint(cli, root, sid, stage)


def main():
    profile = read(c.PROFILE)
    check(
        profile.get("name") == c.NAME and profile.get("bfcl"),
        "select the pilot profile",
    )
    root, sid = c.active()
    cli = c.SandboxClient(c.APIClient())
    check(not cli.client.config.team_id, "select personal scope")
    with (root / "checkpoint.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        archive(cli, root, sid)


if __name__ == "__main__":
    main()
