"""Lossless INTELLECT-4 top-six routing at each real CUDA forward position."""

import hashlib
import json
import secrets
import shutil
import struct
import threading
from pathlib import Path

import watch
from common import SHA, check

PACKET = struct.Struct("<iiiiQ258s6x")
CAPACITY = 65536
SCORE_SIZE = 40 * 256 * 4
SCORE_LIMIT = 1024
SPOOL = Path("routing")
LOCK = threading.Lock()


def split_packets(data, intervals):
    """Demultiplex by sequence and absolute KV position, never by timing."""
    result = {slot: bytearray() for slot in intervals}
    check(
        len(data) == sum(b - a for a, b in intervals.values()) * PACKET.size,
        "wrong route byte count",
    )
    for slot, pos, length, offset, ns, ids in PACKET.iter_unpack(data):
        check(slot in intervals and 0 <= offset < length, "invalid route header")
        start, end = intervals[slot]
        dest = result[slot]
        check(
            pos == start + len(dest) // PACKET.size and pos < end,
            "missing or duplicate position",
        )
        for layer in range(0, 258, 6):
            check(len(set(ids[layer : layer + 6])) == 6, "duplicate expert")
        # Never persist ABI padding from a historical executable.
        dest.extend(PACKET.pack(slot, pos, length, offset, ns, ids))
    return result


def append(record):
    with LOCK, (SPOOL / "index.jsonl").open("ab") as f:
        f.write(json.dumps(record, separators=(",", ":")).encode() + b"\n")


class TracedRPC:
    """The batch thread is the sole owner of the daemon and its trace buffer."""

    def __init__(self, rpc, engine, recorder=None, *, live=None):
        self.live = live
        if live is not None:
            watch.ROOT.mkdir(mode=0o700, exist_ok=True)
        self.recorder = recorder
        self.rpc = rpc
        self.engine = engine
        SPOOL.mkdir(mode=0o700, exist_ok=True)
        enabled = rpc(cmd="set_tracing", enabled=True)["trace_stats"]
        check(enabled["enabled"], "CUDA routing unavailable")
        self.parents = {}

    def __call__(self, *, cmd, **request):
        if cmd == "clear_seq":
            if request["seq_id"] == -1:
                self.parents.clear()
            else:
                self.parents.pop(request["seq_id"], None)
            return self.rpc(cmd=cmd, **request)
        if cmd not in ("generate", "generate_concurrent"):
            return self.rpc(cmd=cmd, **request)
        sessions = request["sessions"] if cmd == "generate_concurrent" else [request]
        total = sum(len(s["prompt_tokens"]) + s["max_new_tokens"] - 1 for s in sessions)
        # The instrumented daemon accepts one raw-vector window per RPC.
        # Preserve every slot by submitting independent sequences in order.
        if total > CAPACITY or (
            len(sessions) > 1 and getattr(self.recorder, "full", False)
        ):
            check(len(sessions) > 1, "single request exceeds CUDA route capacity")
            # Large native contexts can exceed the shared ring, even with four slots.
            rows = [self(cmd="generate", **s) for s in sessions]
            return {
                "sessions": [
                    dict(row, seq_id=s["seq_id"], pos_start=s["pos_start"])
                    for s, row in zip(sessions, rows, strict=True)
                ],
                "serialized": True,
            }
        batch = secrets.token_hex(16)
        tmp = SPOOL / (batch + ".part")
        score_file = SPOOL / (batch + ".scores.part")
        score_status = (
            "capacity"
            if total > SCORE_LIMIT
            else (
                "captured" if shutil.disk_usage(SPOOL).free >= 4 * 1024**3 else "disk"
            )
        )
        if self.recorder:
            score_status = (
                "unavailable"  # separate private format, never in the legacy index
            )
            capture = self.recorder.begin(batch, sessions)
            if getattr(self.recorder, "full", False):
                check(capture, "full recording unavailable, worker stopping")
            if capture:
                request["observation"] = capture
        states = {}
        if self.live is not None:
            for s in sessions:
                slot = s["seq_id"]
                start = s["pos_start"]
                states[slot] = {
                    "live": self.live,
                    "batch": batch,
                    "generation": secrets.token_hex(16),
                    "start": start,
                    "inputs": start + len(s["prompt_tokens"]),
                    "status": "running",
                }
                watch.mark(slot, states[slot])
        if self.live:
            request.setdefault("observation", {}).update(
                live=str(watch.ROOT), batch=batch
            )
        if score_status == "captured":
            request["scores_out"] = str(score_file)
        try:
            request.update(trace_out=str(tmp), trace_format="bin")
            out = self.rpc(cmd=cmd, **request)
            observation = out.pop("observation", {})
            if self.recorder and capture:
                after = self.recorder.device.sample()
            stats = out["trace_stats"]
            check(
                stats["enabled"]
                and not any(
                    stats[k]
                    for k in (
                        "dropped_positions",
                        "invalid_layer_rows",
                        "pending_positions",
                    )
                ),
                "incomplete CUDA routes",
            )
            rows = out["sessions"] if cmd == "generate_concurrent" else [out]
            mapping = {s["seq_id"]: s for s in sessions}
            by_slot = {r.get("seq_id", sessions[0]["seq_id"]): r for r in rows}
            check(
                mapping.keys() == by_slot.keys() and len(rows) == len(mapping),
                "route slot mismatch",
            )
            intervals = {}
            for slot, s in mapping.items():
                row = by_slot[slot]
                start = s["pos_start"]
                end = start + len(s["prompt_tokens"]) + len(row["generated_tokens"]) - 1
                check(end == row["pos_end"], "route position mismatch")
                intervals[slot] = (start, end)
            raw = tmp.read_bytes()
            groups = split_packets(raw, intervals)
            scores = {slot: bytearray() for slot in groups}
            # The historical daemon accepts scores_out for replay but may
            # emit only the route file on generate. Never invent scores.
            if score_status == "captured" and not score_file.exists():
                score_status = "unavailable"
            if score_status == "captured":
                check(
                    score_file.stat().st_size == len(raw) // PACKET.size * SCORE_SIZE,
                    "missing CUDA router scores",
                )
                with score_file.open("rb") as f:
                    for row in PACKET.iter_unpack(raw):
                        scores[row[0]].extend(f.read(SCORE_SIZE))
            for slot, data in groups.items():
                start, end = intervals[slot]
                parent = self.parents.get(slot) if start else None
                check(
                    not start or (parent and parent[1] == start),
                    "missing cached route prefix",
                )
                gid = states[slot]["generation"] if states else secrets.token_hex(16)
                with (SPOOL / (gid + ".bin")).open("xb") as f:
                    f.write(data)
                if scores[slot]:
                    with (SPOOL / (gid + ".scores")).open("xb") as f:
                        f.write(scores[slot])
                append(
                    {
                        "tokens": list(mapping[slot]["prompt_tokens"])
                        + list(by_slot[slot]["generated_tokens"]),
                        "score_status": score_status,
                        "score_sha": hashlib.sha256(scores[slot]).hexdigest()
                        if scores[slot]
                        else "",
                        "event": "packet",
                        "generation": gid,
                        "batch": batch,
                        "slot": slot,
                        "start": start,
                        "end": end,
                        "inputs": start + len(mapping[slot]["prompt_tokens"]),
                        "parent": parent[0] if parent else "",
                        "engine": self.engine,
                        "model": SHA,
                        "sha256": hashlib.sha256(data).hexdigest(),
                    }
                )
                self.parents[slot] = (gid, end)
                by_slot[slot]["route_id"] = gid
                if states:
                    info = states[slot]
                    info.update(status="completed", end=end)
                    if self.live:
                        info["error"] = observation.get(
                            "error", "missing observation receipt"
                        )
                    else:
                        info["ids"] = list(
                            PACKET.unpack_from(data, len(data) - PACKET.size)[-1]
                        )
                    watch.mark(slot, info)
            if self.recorder and capture:
                self.recorder.finish(observation, after, raw, rows, intervals, out)
            return out
        finally:
            for slot, info in states.items():
                if info["status"] == "running":
                    watch.mark(slot, info | {"status": "interrupted"})
            tmp.unlink(missing_ok=True)
            score_file.unlink(missing_ok=True)


def link(stats, stream, kind, calls=(), previous="", tool=None):
    """Each frame contains [begin,end) offsets in the sampled output."""
    if not stats.get("route_id"):
        return
    watch.event(stats.get("seq_id", 0), stats["route_id"], kind, tool)
    for call, begin, end in calls or [("", None, None)]:
        append(
            {
                "event": "link",
                "generation": stats["route_id"],
                "stream": stream or "",
                "kind": kind,
                "call": call,
                "begin": begin,
                "stop": end,
                "previous": previous,
            }
        )
