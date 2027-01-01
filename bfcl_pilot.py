"""Run the first five BFCL v3 base scenarios against a native Outpost."""

import json
from pathlib import Path

from bfcl_bridge import MODULES
from common import check, digest, engine_sha

FILE = "BFCL_v3_multi_turn_base.json"
DATA = "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
GORILLA = "cd9429ccf3d4d04156affe883c495b3b047e6b64"
SOURCE = "eval_checker/multi_turn_eval/func_source_code"
PINS = {
    FILE: "edaea7666e0089062c30f3ac511914d5c27414dbe9b8214488191980d873b145",
    "gorilla_file_system.py": "f5a9dc073fdaa13a119244342c145d3da035a165718c1941ce68b1a08be671a3",
    "posting_api.py": "6436d6ba622acb3a3e425fc9f97992af2278d1819f743350a1326ed6e9b8af58",
    "ticket_api.py": "3d74510e1ea1dd8e677fcc85457da7c7f4b38eae71a199b6bb48f32681ffc483",
    "long_context.py": "5c9a5710115609c779e5b2ccb43f6ad58271ed96f2ea7a797edb0d65c385aa38",
    "gorilla_file_system.json": "26c01bed25bf7affbc8d281cc8124ccdc220a64c374ac4a7a9181dea0a0468ee",
    "posting_api.json": "87f9fc404a06e4107d7c366f1399c596440e84c16cb119faf374b2f532d86e8b",
    "ticket_api.json": "1d78a0bbc15ca2dca3a2228be690b8b929783b2715175cd05b80ee2106581897",
}


def pinned(path):
    check(digest(path) == PINS[path.name], "invalid pilot input " + path.name)
    return path.read_bytes()


def scenarios(cfg):
    data = pinned(Path(cfg["data"]) / FILE)
    rows = [json.loads(x) for x in data.splitlines()[:5]]
    check(
        [r["id"] for r in rows] == [f"multi_turn_base_{i}" for i in range(5)],
        "BFCL order",
    )
    return rows


def schema(value):
    if isinstance(value, dict):
        return {
            k: ("object" if k == "type" and v == "dict" else schema(v))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [schema(v) for v in value]
    return value


def spec(entry, source):
    out = {key: entry[key] for key in ("id", "involved_classes", "initial_config")}
    owners, tools = {}, []
    for cls in entry["involved_classes"]:
        path = source / "data/multi_turn_func_doc" / (MODULES[cls] + ".json")
        for line in pinned(path).splitlines():
            doc = json.loads(line)
            name = doc["name"]
            check(
                name.isidentifier() and not name.startswith("_") and name not in owners,
                "invalid tool",
            )
            owners[name] = cls
            fn = {
                "name": name,
                "description": doc["description"].split("Tool description: ")[-1],
                "parameters": schema(doc["parameters"]),
            }
            tools.append({"type": "function", "function": fn})
    return dict(out, owners=owners, tools=tools)


def package(add, profile):
    cfg = profile["bfcl"]
    check(
        profile.get("slots") == 1 and "observability" not in profile,
        "single-slot pilot only",
    )
    source = Path(cfg["source"])
    daemon = Path(cfg["daemon"])
    check(digest(daemon) == engine_sha(), "wrong pilot daemon")
    add("pilot-daemon", daemon.read_bytes(), True)
    add("qualify.py", (Path(cfg["cuda"]) / "qualify.py").read_bytes())
    for file in ("bfcl_bridge.py", "observe.py", "bfcl_observe.py"):
        add(file, Path(__file__).with_name(file).read_bytes())
    for name in [*MODULES.values(), "long_context"]:
        rel = SOURCE + "/" + name + ".py"
        add("bfcl_eval/" + rel, pinned(source / rel))
    for i, entry in enumerate(scenarios(cfg)):
        add(f"bfcl/bfcl-v3-{i}.json", json.dumps(spec(entry, source)).encode())


def ready(c, cli, root, sid):
    import time

    while not (root / "released").exists() and not (root / "stop").exists():
        if (root / "status.json").is_file():
            status = json.loads((root / "status.json").read_bytes())
            if status.get("state") in ("ready", "busy"):
                check(
                    status["engine_sha"] == engine_sha()
                    and status["vector_archive"]
                    and status["observation_mode"] == "live"
                    and status["cuda_execution"] == "unfused-no-graphs"
                    and status["qualification"]["routes_equal"]
                    and status["qualification"]["tokens_equal"],
                    "wrong instrumentation",
                )
                c.check_lease(cli, sid, c.NAME)
                return
        time.sleep(3)
    raise SystemExit("Worker stopped before the pilot.")


def run(c, cli, root, sid, cfg):
    from common import save

    results = root / "bfcl"
    results.mkdir(exist_ok=True)
    rows = scenarios(cfg)
    for i, entry in enumerate(rows):
        session = f"bfcl-v3-{i}"
        for j, messages in enumerate(entry["question"]):
            (msg,) = messages
            check(msg["role"] == "user", "unexpected message")
            label = f"{i}-{j}"
            result = results / (label + ".json")
            if result.is_file():
                continue
            check(
                not (root / "stop").exists() and not (root / "released").exists(),
                "worker ended",
            )
            job = {
                "action": "ask",
                "session": session,
                "prompt": msg["content"],
                "timeout": 2400,
            }
            state = {
                "scenario": i,
                "id": entry["id"],
                "turn": j + 1,
                "total": len(entry["question"]),
                "prompt": msg["content"],
                "state": "running",
            }
            save(results / "current.json", state)
            print(
                f"Scenario {i + 1}/5, turn {j + 1}/{len(entry['question'])}",
                msg["content"],
                flush=True,
            )
            response = c.exchange(
                cli,
                sid,
                root,
                job,
                wait_s=2550,
                interactive=True,
                ticket=results / (label + ".ticket"),
            )
            check(response["ok"], response.get("error", "agent error"))
            response.pop("reasoning_preview", None)
            generations = response["turns"]
            check(
                generations and all(t.get("route_id") for t in generations),
                "missing local route ID",
            )
            status = json.loads(
                c.command(cli, sid, f"cat {c.REMOTE}/observation-status.json")
            )
            check(
                status["skipped"] == 0 and not status["error"],
                "incomplete Outpost record",
            )
            info = dict(**state, response=response, archive=status)
            info["state"] = "completed"
            save(result, info)
            save(results / "current.json", dict(state, state="completed"))
            print(
                "  tools",
                [a["name"] for a in response["actions"]],
                "sampled",
                sum(t["samples"] for t in generations),
                "generations",
                len(generations),
                "archive GB",
                round(status["bytes"] / 1e9, 2),
                "end",
                response.get("stop_reason"),
                flush=True,
            )
            check(
                all(a.get("executed") for a in response["actions"]),
                "simulator transport failed",
            )
        print("Completed", entry["id"], flush=True)
    save(
        results / "done.json",
        {"scenarios": len(rows), "turns": sum(len(r["question"]) for r in rows)},
    )


FEED = """
from pathlib import Path
import json
import watch
report = watch.packet(0,0)
log = []
for f in Path('state').glob('bfcl-v3-*/simulation.jsonl'):
    for ln in f.read_bytes().splitlines(keepends=True):
        if ln.endswith(b'\\n'):
            a=json.loads(ln)
            log.append((a['time_ns'],f.parent.name,a['name'],a['arguments'],a['ok'],a['output'][:180]))
report['tools'] = sorted(log)[-5:]
report['archive'] = watch.optional(Path('observation-status.json'))
report['writing'] = 0
for part in Path('bfcl-archive').glob('*/*.part'):
    try:
        report['writing'] += part.stat().st_size
    except FileNotFoundError:
        pass
print(json.dumps(report))
"""


def render(packet, now, name, layer, tty, *, saved=False):
    import watch

    def text(s):
        return json.dumps(s, ensure_ascii=True)[:155]

    lines = [f"{name}   ·   BFCL v3 multi-turn base   ·   Outpost"]
    if saved:
        lines.append(
            "Worker ended. Last local sample, with the status at capture time."
        )
    if now:
        lines.append(
            f"Scenario {now['scenario'] + 1}/5   ·   turn {now['turn']}/{now['total']}   ·   "
            + now["state"]
            + "   "
            + text(now["prompt"])
        )
    if not packet:
        lines.append("Waiting for the worker and model")
        return "\n".join(lines)
    packet = packet.copy()
    arc = packet.pop("archive")
    writing = packet.pop("writing", 0)
    for _, session, fn, args, ok, output in packet.pop("tools"):
        lines.append(
            f"{session}   {'OK' if ok else 'ERROR'}   {fn} {text(args)}   {text(output)}"
        )
    if arc:
        lines.append(
            f"Archive   {arc['completed']} generations   {arc['bytes'] / 1e9:.2f} GB   "
            + f"{arc['skipped']} skipped   {writing / 1e9:.2f} GB in progress"
        )
    lines.append(watch.render(watch.decode(packet), layer, tty))
    return "\n".join(lines)


def display(c, cli, root, sid, layer, once, record=False):
    import shlex
    import sys
    import time

    import watch
    from common import save

    check(0 <= layer <= 42, "layer out of range")
    cmd = f"cd {c.REMOTE} && ./pa/python/bin/python3.12 -SB -c " + shlex.quote(FEED)
    tty = sys.stdout.isatty()
    local = root / "samples"
    if record:
        local.mkdir(mode=0o700, exist_ok=True)
    previous = None
    errors = 0
    while not (root / "released").exists():
        now = watch.optional(root / "bfcl/current.json")
        packet = {}
        if watch.optional(root / "status.json").get("state") in ("ready", "busy"):
            try:
                packet = json.loads(c.command(cli, sid, cmd, timeout=20))
                errors = 0
            except c.SandboxNotRunningError:
                break
            except (
                c.APIError,
                c.SandboxError,
                ValueError,
                OSError,
                RuntimeError,
            ) as exc:
                errors += 1
                if once or errors >= 6:
                    raise
                print("Feed interrupted, reconnecting", type(exc).__name__, flush=True)
                time.sleep(4)
                continue
        if not packet and not record:
            status = watch.optional(root / "status.json")
            state = status.get("state", "preparing")
            if (root / "allocation.json").exists():
                try:
                    used = c.command(
                        cli,
                        sid,
                        f"cd {c.REMOTE} && "
                        "du -B1 warm.gguf model.incoming model.gguf 2>/dev/null | head -1",
                    )
                    if used:
                        state += (
                            f"   {int(used.split()[0]) / 1e9:.2f} / 67.89 GB staged"
                        )
                except c.SandboxNotRunningError:
                    break
                except (c.APIError, c.SandboxError, RuntimeError, ValueError, OSError):
                    pass
            print(c.NAME, state, flush=True)
            if once or not tty:
                return
            time.sleep(4)
            continue
        if record:
            key = (
                packet.get("state", {}).get("batch"),
                packet.get("position"),
                packet.get("activity"),
            )
            if packet.get("frame") and previous != key:
                save(local / f"{time.time_ns()}.json", {"packet": packet, "turn": now})
                previous = key
        else:
            print(
                ("\033[2J\033[H" if tty and not once else "")
                + render(packet, now, c.NAME, layer, tty),
                flush=True,
            )
            if once or not tty:
                return
        time.sleep(4 if record else 1.5)
    samples = sorted(local.glob("*.json"))
    if samples and not record:
        sample = watch.optional(samples[-1])
        print(render(sample["packet"], sample["turn"], c.NAME, layer, tty, saved=True))
    reason = watch.optional(root / "interruption.json").get("reason")
    count = len(list((root / "bfcl").glob("[0-4]-[0-9].json")))
    print(
        f"Worker ended ({reason or 'released'}). {count} of 18 user turns recorded.",
        root / "bfcl",
    )


def comparisons(root):
    """Display observations with both an emitted function frame and later feedback."""
    from watch import optional, plain

    report = optional(root / "outpost-measurements.json")
    rows = [
        r for r in report.get("calls", {}).values() if "call" in r and "feedback" in r
    ]
    if not rows:
        print("Waiting for an archived function call and its feedback generation.")
        return
    print(
        "From the first function-name prediction to the first prediction after tool feedback"
    )
    print(
        "Function          Outcome  Positions        Changed sets  FFN cos   Residual cos   Entropy (nats)"
    )
    for row in rows:
        a, b = row["call"], row["feedback"]
        pos = f"{a['position']} → {b['position']}"
        outcome = {True: "ok", False: "error", None: "pending"}[row.get("ok")]
        ffn, residual = (
            f"{row[key]:.4f}" if row[key] is not None else "n/a"
            for key in ("ffn_cos", "residual_cos")
        )
        print(
            f"{plain(row.get('tool', '?')):17} {outcome:8} {pos:16} {row['learned_changed']:2}/40"
            f"         {ffn:9} {residual:14} {a['entropy']:.3f} → {b['entropy']:.3f}"
        )
    print(
        "Cosines use layer 42. The selected expert set is compared at each learned layer."
    )


def main():
    import argparse
    import fcntl

    import controller as c

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "watch", "sample", "calls"))
    parser.add_argument("--layer", type=int, default=42)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    profile = json.loads(c.PROFILE.read_bytes())
    check(
        profile.get("name") == c.NAME and profile.get("bfcl"),
        "select the pilot profile",
    )
    root, sid = c.active()
    if args.mode == "calls":
        comparisons(root)
        return
    cli = c.SandboxClient(c.APIClient())
    check(not cli.client.config.team_id, "select personal scope")
    if args.mode in ("watch", "sample"):
        try:
            display(c, cli, root, sid, args.layer, args.once, args.mode == "sample")
        except KeyboardInterrupt:
            pass
        return
    with (root / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            ready(c, cli, root, sid)
            run(c, cli, root, sid, profile["bfcl"])
        except c.SandboxNotRunningError:
            raise SystemExit(
                "Worker interrupted. The unfinished turn has no score."
            ) from None


if __name__ == "__main__":
    main()
