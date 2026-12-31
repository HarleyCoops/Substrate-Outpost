"""Mirror acknowledged Outpost records to personal Prime Traces, never raw sessions."""

import argparse
import base64
import collections
import fcntl
import hashlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path

import lease_hub
import route_dataset
from common import check, digest, save
from routing import PACKET

MODEL = "INTELLECT-4"
SCHEMA = "substrate.outpost.v1"
CONTEXT = {"source": "substrate-outpost", "schema": SCHEMA}
TOOLS = route_dataset.START | route_dataset.END


def connection():
    from prime_traces import Config, TracesClient

    cfg = Config()
    check(not cfg.team_id and cfg.api_key, "Prime personal scope required")
    check(cfg.traces_url == cfg.DEFAULT_TRACES_URL, "expected Prime Traces production")
    return TracesClient(team_id="", base_url=cfg.traces_url, api_key=cfg.api_key)


def unpack(packet):
    data = base64.b64decode(packet["base64"], validate=True)
    check(
        hashlib.sha256(data).hexdigest() == packet["sha256"],
        "Prime packet checksum mismatch",
    )
    return data


def inspect_trace(record, layer=42, position=None):
    check(0 <= layer < 43, "invalid layer")
    info = record["info"]["outpost"]
    check(info["schema"] == SCHEMA, "unknown trace format")
    references = {r["generation"]: r for r in info["routing"] if r["event"] == "packet"}
    for packet in info["packets"]:
        route = references[packet["generation"]]
        check(route["sha256"] == packet["sha256"], "inconsistent packet")
        data = unpack(packet)
        check(
            len(data) == PACKET.size * (route["end"] - route["start"]), "bad positions"
        )
        for i, (slot, pos, n, off, ns, ids) in enumerate(PACKET.iter_unpack(data)):
            check(
                slot == route["slot"] and pos == route["start"] + i,
                "unexpected slot or position",
            )
            if position is None or pos == position:
                yield {
                    "generation": packet["generation"],
                    "position": pos,
                    "layer": layer,
                    "experts": list(ids[layer * 6 : layer * 6 + 6]),
                    "batch_len": n,
                    "offset": off,
                    "mono_ns": ns,
                }


def document(group, db, repo, revision, observed):
    from verifiers.v1.trace import WireTrace

    events = group["events"]
    routes = group["routing"]
    packets = []
    calls = []
    for row in routes:
        if row["event"] != "packet":
            continue
        data = route_dataset.payload(db, row["generation"])
        check(
            len(data) == PACKET.size * (row["end"] - row["start"]), "bad packet length"
        )
        check(hashlib.sha256(data).hexdigest() == row["sha256"], "bad packet hash")
        packets.append(
            {
                "generation": row["generation"],
                "sha256": row["sha256"],
                "path": row["path"],
                "last_position": row["end"] - 1,
                "last_layer_selected": list(
                    PACKET.unpack(data[-PACKET.size :])[-1][-6:]
                ),
                "base64": base64.b64encode(data).decode("ascii"),
            }
        )
        calls.append({"model": MODEL})
    lease = (events or routes)[0]["lease_id"]
    start = min(group["times"].values(), default=observed)
    nodes = []

    def node(message, stamp):
        nodes.append(
            {
                "parent": len(nodes) - 1 if nodes else None,
                "sampled": False,
                "timestamp": stamp,
                "message": message,
            }
        )

    tool_ids = group["tools"]
    stamp = start
    for e in events:
        seq = e["sequence"]
        stamp = group["times"].get(seq, stamp)
        if e["event"] == "message":
            node({"role": e["role"], "content": "[text withheld]"}, stamp)
        if seq not in tool_ids:
            continue
        tool = tool_ids[seq]
        cid = tool["call_id"]
        if not cid:
            continue
        if e["event"] in route_dataset.START:
            if not nodes or nodes[-1]["message"]["role"] != "assistant":
                node({"role": "assistant", "content": None}, stamp)
            nodes[-1]["message"].setdefault("tool_calls", []).append(
                {
                    "id": cid,
                    "name": e["tool"] or "other",
                    "arguments": "[arguments withheld]",
                }
            )
        else:
            node({"role": "tool", "tool_call_id": cid, "content": e["status"]}, stamp)
    failures = sum(e["status"] in ("failed", "rejected") for e in events)
    n = sum(r["end"] - r["start"] for r in routes if r["event"] == "packet")
    complete = any(e["event"] in ("turn_end", "agent_end") for e in events)
    ident = hashlib.sha256(
        json.dumps([SCHEMA, events, routes], sort_keys=True).encode()
    ).hexdigest()[:32]
    info = {
        "schema": SCHEMA,
        "training_approved": False,
        "text_withheld": True,
        "clock": "message" if group["times"] else "publication",
        "hf": {"repo": repo, "revision": revision},
        "events": events,
        "routing": routes,
        "packets": packets,
        "packet_format": "<iiiiQ258s6x",
        "layers": 43,
        "top_k": 6,
        "routing_status": "captured" if n else "no_packet_in_segment",
    }
    raw = {
        "version": 1,
        "id": ident,
        "run": {"id": "outpost-" + lease, "type": "eval", "name": "Substrate Outpost"},
        "task": {
            "type": "OutpostObservation",
            "data": {"id": group["stream"] or ident},
        },
        "agent": {"name": "Outpost", "config": {"model": MODEL}, "trainable": False},
        "nodes": nodes,
        "calls": calls,
        "timing": {"start": start},
        "info": {"outpost": info},
        "metrics": {
            "outpost_failures": failures,
            "outpost_positions": n,
            "outpost_expert_selections": n * 258,
            "outpost_tool_outcomes": sum(
                e["event"] in route_dataset.END for e in events
            ),
        },
        "dropped": "observation_only",
        "is_completed": complete,
        "ok": complete and not failures,
        "errors": [
            {
                "type": "ObservedFailure",
                "message": "Outpost observed a failed or rejected event",
            }
        ]
        if failures
        else [],
    }
    # Avoid computed default rewards, environment defaults or synthetic usage.
    return WireTrace.model_validate(raw).model_dump(
        mode="json", exclude_unset=True, exclude_computed_fields=True
    )


def documents(db, key, source, cursor, observed):
    """Exactly the HF projections through its committed high-water mark."""
    limit = source["published"]
    rows = [
        (s, i, json.loads(d))
        for s, i, d in db.execute(
            "SELECT stream,seq,data FROM events ORDER BY rowid LIMIT ?", (limit,)
        )
    ]
    check(len(rows) == limit and cursor <= limit, "published history unavailable")
    projected = iter(
        lease_hub.metadata((r for r in rows if r[0] != route_dataset.STREAM), key)
    )
    routing = iter(lease_hub.route_rows(rows, key))
    groups = {}
    pending = []
    steps = collections.Counter()
    by_call = {}

    def group(stream, step):
        return groups.setdefault(
            (stream, step),
            {"stream": stream, "events": [], "times": {}, "tools": {}, "routing": []},
        )

    for j, (stream, seq, obj) in enumerate(rows):
        if stream == route_dataset.STREAM:
            record = next(routing)
            if j >= cursor:
                pending.append(record)
            continue
        event = next(projected)
        tool = next(routing) if obj["event"] in TOOLS else None
        if j < cursor:
            continue
        sid = event["stream_id"]
        step = steps[sid]
        if obj["event"] == "agent_end" and step:
            step -= 1
        g = group(sid, step)
        g["events"].append(event)
        ts = obj.get("timestamp")
        if type(ts) in (int, float) and 10**12 < ts < 10**13:
            g["times"][seq] = ts / 1000
        if tool:
            g["tools"][seq] = tool
            g["routing"].append(tool)
            if tool["call_id"]:
                by_call[tool["call_id"]] = g
        if obj["event"] == "turn_end":
            steps[sid] += 1
    # Only join by an explicit call ID. Keep other forwards independently
    # addressable, including late packets, cached prefixes, and API calls.
    targets = {}
    for r in pending:
        if r["event"] == "call" and r["call_id"] in by_call:
            targets[r["generation"]] = by_call[r["call_id"]]
    streams = {r["generation"]: r["stream_id"] for r in pending if r["stream_id"]}
    for r in pending:
        gid = r["generation"]
        g = targets.get(gid)
        if g is None:
            g = group(streams.get(gid, ""), gid)
        g["routing"].append(r)
    for g in groups.values():
        yield document(g, db, source["repo"], source["revision"], observed)


def stage(root, db, repo):
    folder = root / "prime-traces"
    folder.mkdir(exist_ok=True, mode=0o700)
    pointer = root / "published.json"
    receipt = folder / "receipt.json"
    old = json.loads(receipt.read_bytes()) if receipt.exists() else {}
    cursor = old.get("published", 0)
    pending = folder / "pending.json"
    if pending.exists():
        plan = json.loads(pending.read_bytes())
        check(plan["repo"] == repo, "pending dataset mismatch")
        return plan
    if not pointer.exists():
        return None
    source = json.loads(pointer.read_bytes())
    check(
        source["repo"] == repo
        and re.fullmatch(r"[\w.-]+/[\w.-]+", repo)
        and re.fullmatch("[a-f0-9]{40}", source["revision"]),
        "bad dataset reference",
    )
    check(not old or old["repo"] == repo, "dataset changed")
    if source["published"] == cursor:
        return None
    key = (root / "event.key").read_bytes()
    check(len(key) == 32, "missing pseudonym key")
    tmp = folder / "batch.part"
    count = positions = failures = 0
    with tmp.open("wb") as out:
        for doc in documents(db, key, source, cursor, pointer.stat().st_mtime):
            out.write(
                json.dumps(
                    doc, separators=(",", ":"), sort_keys=True, allow_nan=False
                ).encode()
                + b"\n"
            )
            count += 1
            positions += int(doc["metrics"]["outpost_positions"])
            failures += int(doc["metrics"]["outpost_failures"])
            run = doc["run"]["id"]
    check(count, "empty batch")
    name = f"{cursor + 1}-{source['published']}.jsonl"
    tmp.replace(folder / name)
    plan = {
        **source,
        "file": name,
        "sha256": digest(folder / name),
        "run": run,
        "documents": count + old.get("documents", 0),
        "positions": positions + old.get("positions", 0),
        "failures": failures + old.get("failures", 0),
    }
    save(pending, plan)
    return plan


def mirror(root, db, repo, *, dry_run=False):
    folder = root / "prime-traces"
    folder.mkdir(exist_ok=True, mode=0o700)
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = stage(root, db, repo)
        while plan and not dry_run:
            check(
                re.fullmatch(r"[0-9]+-[0-9]+\.jsonl", plan["file"])
                and digest(folder / plan["file"]) == plan["sha256"],
                "damaged staged trace batch",
            )
            with connection() as client:
                receipts = client.upload_file(
                    folder / plan["file"], context=CONTEXT, max_attempts=2
                )
            check(
                receipts and all(r.status == "committed" for r in receipts),
                "uncommitted trace batch",
            )
            plan["uploads"] = [r.upload_id for r in receipts]
            save(folder / "receipt.json", plan)
            (folder / "pending.json").unlink()
            plan = stage(root, db, repo)
        receipt = folder / "receipt.json"
        if not plan and receipt.exists():
            plan = json.loads(receipt.read_bytes())
        return {"prime_traces": plan} if plan else {}


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--repo")
    ap.add_argument("--inspect", metavar="TRACE_ID")
    ap.add_argument("--layer", type=int, default=42)
    ap.add_argument("--position", type=int)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.inspect:
        check(re.fullmatch("[0-9a-f]{32}", args.inspect), "bad trace id")
        with connection() as client:
            record = json.loads(client.get_raw(args.inspect))
        if not record["info"]["outpost"]["packets"]:
            print("No routing packets in this segment.")
        for row in inspect_trace(record, args.layer, args.position):
            print(json.dumps(row))
        return
    check(args.root and args.repo, "supply --root and --repo")
    root = args.root
    db = sqlite3.connect(
        (root / "events.sqlite3").resolve().as_uri() + "?mode=ro", uri=True
    )
    last = None
    while True:
        try:
            result = mirror(root, db, args.repo, dry_run=args.dry_run)
            if result != last:
                print(json.dumps(result), flush=True)
                last = result
        except Exception as exc:
            if not args.watch:
                raise
            print(type(exc).__name__, flush=True)
        if not args.watch or args.dry_run:
            return
        if (root / "released").exists():
            time.sleep(5)
            print(json.dumps(mirror(root, db, args.repo)), flush=True)
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
