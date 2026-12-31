"""Controller-side validation, joins, private exports and Pi-compatible route CSV."""

import argparse
import base64
import hashlib
import json
import os
import re
import sqlite3
import struct
import sys
import tempfile
import time
from pathlib import Path

from common import SHA, check
from routing import CAPACITY, PACKET, SCORE_LIMIT, SCORE_SIZE, split_packets

STREAM = "@routing"
ID = re.compile("[0-9a-f]{32}")
KINDS = {"call", "answer", "retry", "rejected", "feedback"}


def database(root):
    db = sqlite3.connect(root / "events.sqlite3")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS packets(
        generation TEXT PRIMARY KEY, slot INTEGER, inputs INTEGER, end INTEGER, data BLOB);
    CREATE TABLE IF NOT EXISTS forwards(
        generation TEXT PRIMARY KEY, tokens BLOB, scores BLOB);
    CREATE TABLE IF NOT EXISTS offsets(stream TEXT PRIMARY KEY, pos INTEGER);
    CREATE TABLE IF NOT EXISTS events(
        stream TEXT, pos INTEGER, seq INTEGER, data TEXT, UNIQUE(stream,pos));
    """)
    return db


def ingest(db, lines):
    """Commit a complete poll and the matching byte offsets atomically."""
    counts = dict(db.execute("SELECT stream,max(seq) FROM events GROUP BY stream"))
    with db:
        for line in lines:
            stream, pos, obj = json.loads(line)
            check(
                isinstance(stream, str) and type(pos) is int and pos >= 0, "bad cursor"
            )
            if obj is None:
                db.execute("INSERT OR REPLACE INTO offsets VALUES (?,?)", (stream, pos))
            else:
                if stream == STREAM:
                    if db.execute(
                        "SELECT 1 FROM events WHERE stream=? AND pos=?", (stream, pos)
                    ).fetchone():
                        continue
                    validate(db, obj)
                seq = counts.get(stream, 0) + 1
                inserted = db.execute(
                    "INSERT OR IGNORE INTO events VALUES (?,?,?,?)",
                    (stream, pos, seq, json.dumps(obj)),
                ).rowcount
                counts[stream] = seq if inserted else seq - 1
    return sum(counts.values())


def validate(db, obj):
    gid = obj["generation"]
    check(ID.fullmatch(gid), "invalid generation")
    if obj["event"] == "packet":
        data = base64.b64decode(obj.pop("payload"), validate=True)
        slot, start, end, inputs = (obj[k] for k in ("slot", "start", "end", "inputs"))
        check(
            all(type(x) is int for x in (slot, start, end, inputs))
            and 0 <= slot < 256
            and 0 <= start < inputs <= end <= CAPACITY,
            "bad route positions",
        )
        check(
            obj["model"] == SHA
            and re.fullmatch("[0-9a-f]{64}", obj["engine"])
            and ID.fullmatch(obj["batch"]),
            "bad route source",
        )
        check(hashlib.sha256(data).hexdigest() == obj["sha256"], "damaged packet")
        check(
            split_packets(data, {slot: (start, end)})[slot] == data,
            "noncanonical packet",
        )
        tokens = obj.pop("tokens")
        check(
            len(tokens) == end - start + 1
            and all(type(t) is int and 0 <= t < 129280 for t in tokens),
            "wrong token span",
        )
        scores = base64.b64decode(obj.pop("scores", ""), validate=True)
        if obj["score_status"] == "captured":
            check(
                end - start <= SCORE_LIMIT
                and len(scores) == (end - start) * SCORE_SIZE
                and hashlib.sha256(scores).hexdigest() == obj["score_sha"],
                "damaged router scores",
            )
        else:
            check(
                obj["score_status"] in ("capacity", "disk", "unavailable")
                and not scores,
                "bad score status",
            )
        db.execute(
            "INSERT INTO forwards VALUES (?,?,?)",
            (gid, struct.pack(f"<{len(tokens)}I", *tokens), scores),
        )
        parent = obj["parent"]
        if start:
            check(
                db.execute(
                    "SELECT slot,end FROM packets WHERE generation=?", (parent,)
                ).fetchone()
                == (slot, start),
                "invalid KV ancestry",
            )
        else:
            check(parent == "", "unexpected KV ancestry")
        db.execute(
            "INSERT INTO packets VALUES (?,?,?,?,?)", (gid, slot, inputs, end, data)
        )
    else:
        check(obj["event"] == "link" and obj["kind"] in KINDS, "unknown link")
        row = db.execute(
            "SELECT inputs,end FROM packets WHERE generation=?", (gid,)
        ).fetchone()
        check(
            row and isinstance(obj["stream"], str) and isinstance(obj["call"], str),
            "missing packet",
        )
        if obj["kind"] == "call":
            a, b = obj["begin"], obj["stop"]
            check(
                obj["call"]
                and type(a) is int
                and type(b) is int
                and 0 <= a < b <= row[1] - row[0] + 1,
                "invalid tool span",
            )
        else:
            check(obj["begin"] is None and obj["stop"] is None, "unexpected tool span")
        check(not obj["previous"] or ID.fullmatch(obj["previous"]), "invalid recovery")


def payload(db, gid):
    return db.execute("SELECT data FROM packets WHERE generation=?", (gid,)).fetchone()[
        0
    ]


START = {"tool_execution_start", "tool_proposed"}
END = {"tool_execution_end", "tool_returned"}


def coverage(db):
    """Count verified joins, independent of arrival order or tool success."""
    starts, ends, decisions = set(), set(), set()
    for stream, raw in db.execute("SELECT stream,data FROM events"):
        obj = json.loads(raw)
        if not obj.get("call"):
            continue
        if stream == STREAM:
            if obj.get("kind") == "call":
                decisions.add((obj["stream"], obj["call"]))
        elif obj["event"] in START:
            starts.add((stream, obj["call"]))
        elif obj["event"] in END:
            ends.add((stream, obj["call"]))
    return len(starts), len(starts & decisions), len(starts & decisions & ends)


def joined(rows):
    """Use exact stream and call identity, even when tools finish out of order."""
    packets = {}
    calls = {}
    for stream, seq, obj in rows:
        event = obj["event"]
        if stream == STREAM:
            if event == "packet":
                packets[obj["generation"]] = obj
                continue
            if obj["kind"] not in {"call", "feedback"}:
                continue
            stream = obj["stream"]
        elif event not in START | END:
            continue
        cid = obj.get("call")
        if not cid or not stream:
            continue
        record = calls.setdefault(
            (stream, cid),
            {"stream": stream, "call": cid, "feedback": [], "training_approved": False},
        )
        if event == "link":
            gid = obj["generation"]
            if obj["kind"] == "feedback":
                record["feedback"].append(gid)
            else:
                check("packet" not in record, "ambiguous tool call")
                packet = packets[gid]
                # Forward p predicts token p+1. The first sampled token uses the final prompt row.
                record.update(
                    packet=packet,
                    predictor_start=packet["inputs"] - 1 + obj["begin"],
                    predictor_stop=packet["inputs"] - 1 + obj["stop"],
                )
        elif event in START:
            check("request" not in record, "duplicate tool call")
            record.update(request=obj, start_sequence=seq)
        else:
            if "outcome" in record and event == "tool_returned":
                record.setdefault("additional_returns", []).append(obj)
                continue
            check("outcome" not in record, "duplicate outcome")
            record.update(outcome=obj, end_sequence=seq)
    yield from calls.values()


def explain_call(db, entry, layer):
    """One original predictor position per token of the emitted tool frame."""
    check(0 <= layer < 43, "invalid layer")
    packet = entry["packet"]
    gid = packet["generation"]
    raw = payload(db, gid)
    tokens, scores = db.execute(
        "SELECT tokens,scores FROM forwards WHERE generation=?", (gid,)
    ).fetchone()
    for pos in range(entry["predictor_start"], entry["predictor_stop"]):
        i = pos - packet["start"]
        _, _, n, off, ns, ids = PACKET.unpack_from(raw, i * PACKET.size)
        experts = list(ids[layer * 6 : layer * 6 + 6])
        row = {
            "position": pos,
            "predicted_token": struct.unpack_from("<I", tokens, 4 * (i + 1))[0],
            "layer": layer,
            "experts": experts,
            "batch_len": n,
            "offset": off,
            "mono_ns": ns,
            "scores": "hash" if layer < 3 else packet["score_status"],
        }
        if layer >= 3 and scores:
            values = struct.unpack_from(
                "<256f", scores, i * SCORE_SIZE + (layer - 3) * 256 * 4
            )
            row["selected_scores"] = [values[x] for x in experts]
            alt = max(
                (x for x in range(256) if x not in experts), key=values.__getitem__
            )
            row["highest_unselected"] = alt
            row["selection_margin"] = min(row["selected_scores"]) - values[alt]
        yield row


def refresh(db, source):
    """Local ingestion works without a controller, lease, credentials or network."""
    from lease_capture import collect

    offsets = dict(db.execute("SELECT stream,pos FROM offsets"))
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as f:
        report = collect(source / "state", f, offsets)
        f.seek(0)
        ingest(db, f)
    return report


def watch(db, source):
    last = 0
    while True:
        if source:
            refresh(db, source)
        for cursor, stream, seq, data in db.execute(
            "SELECT rowid,stream,seq,data FROM events WHERE rowid>? ORDER BY rowid",
            (last,),
        ):
            last = cursor
            obj = json.loads(data)
            row = {"stream": stream, "seq": seq, "event": obj.get("kind", obj["event"])}
            for key in ("generation", "call", "tool", "role"):
                if obj.get(key):
                    row[key] = obj[key]
            if obj["event"] == "packet":
                row["scores"] = obj["score_status"]
                row["positions"] = obj["end"] - obj["start"]
                packet = db.execute(
                    "SELECT substr(data,-288) FROM packets WHERE generation=?",
                    (obj["generation"],),
                ).fetchone()[0]
                row["last_position"] = obj["end"] - 1
                row["last_layer"] = list(PACKET.unpack(packet)[-1][-6:])
            elif obj["event"] == "tool_execution_end":
                row["failed"] = bool(obj.get("error"))
            if stream == STREAM and obj.get("stream"):
                row["stream"] = obj["stream"]
            print(json.dumps(row), flush=True)
        time.sleep(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    os.umask(0o077)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--source", type=Path, help="read the inference directory directly")
    ap.add_argument(
        "--watch", action="store_true", help="follow new decisions and tool outcomes"
    )
    ap.add_argument("--csv", metavar="GENERATION")
    ap.add_argument("--call", help="inspect a tool frame by exact call ID")
    ap.add_argument("--layer", type=int, default=42)
    args = ap.parse_args()
    if args.source:
        check((args.source / "routing").is_dir(), "missing routing directory")
        args.archive.mkdir(parents=True, exist_ok=True, mode=0o700)
        db = database(args.archive)
        refresh(db, args.source)
    else:
        db = sqlite3.connect(
            (args.archive / "events.sqlite3").resolve().as_uri() + "?mode=ro", uri=True
        )
    if args.watch:
        try:
            watch(db, args.source)
        except KeyboardInterrupt:
            return
        return
    if args.csv:
        for _, _, n, offset, _, ids in PACKET.iter_unpack(payload(db, args.csv)):
            for layer in range(43):
                print(layer, n, offset, *ids[6 * layer : 6 * layer + 6], sep=",")
    else:
        rows = db.execute("SELECT stream,seq,data FROM events ORDER BY rowid")
        entries = joined((s, i, json.loads(d)) for s, i, d in rows)
        if args.call:
            matches = [e for e in entries if e["call"] == args.call and "packet" in e]
            check(len(matches) == 1, "missing or ambiguous routed call")
            entries = explain_call(db, matches[0], args.layer)
        for entry in entries:
            print(json.dumps(entry), file=sys.stdout)


if __name__ == "__main__":
    main()
