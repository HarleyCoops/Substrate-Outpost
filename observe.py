"""Inspect private I4OBS001 files and compare exact repeated tool frames."""

import argparse
import json
import math
import sqlite3
import struct
from array import array
from pathlib import Path
from statistics import fmean

import route_dataset
from common import check, digest
from routing import PACKET

HEADER = struct.Struct("<5i")
STAGES = ("gate", "up", "swiglu", "down", "weighted")
INTERACTIONS = (
    "positive_cross",
    "negative_cross",
    "routed_energy",
    "total_energy",
    "routed_shared_cos",
    "total_pre_cos",
    "before_energy",
    "after_energy",
    "before_after_cos",
)


def frames(path, select=lambda *key: True):
    """Skip large unrequested vectors without allocating them."""
    with path.open("rb") as f:
        check(f.read(8) == b"I4OBS001", "unknown observation schema")
        end = path.stat().st_size
        while f.tell() < end:
            header = f.read(HEADER.size)
            check(len(header) == HEADER.size, "truncated header")
            kind, slot, pos, layer, n = HEADER.unpack(header)
            sizes = {
                1: 4 * (513 + (1025 if layer >= 3 else 0)),
                3: 4 * 149504,
                4: 4 * 129280,
                5: 4 * 4096,
                6: 4 * 16384,
            }
            check(
                0 <= slot < 8
                and pos >= 0
                and (layer == -1 if kind in (2, 4) else 0 <= layer < 43)
                and (0 < n < 4096 if kind == 2 else n == sizes.get(kind))
                and f.tell() + n <= end,
                "bad observation frame",
            )
            if not select(kind, slot, pos, layer):
                f.seek(n, 1)
                continue
            raw = f.read(n)
            check(len(raw) == n, "truncated payload")
            yield kind, slot, pos, layer, raw


def layer_stats(layer, raw):
    vals = iter(
        x if math.isfinite(x) else None
        for x in struct.unpack(f"<{len(raw) // 4}f", raw)
    )

    def take(n):
        return [next(vals) for _ in range(n)]

    def stage():
        return dict(
            zip(
                (
                    "energy",
                    "rms",
                    "abs_peak",
                    "concentration",
                    "zero_fraction",
                    "clamp_fraction",
                ),
                take(6),
            ),
            abs_histogram=take(7),
        )

    row = {"weights": take(6)}
    if layer >= 3:
        for key in ("logits", "transformed", "bias", "scores"):
            row[key] = take(256)
        row["margin"] = next(vals)
    row.update(clamp_limits=take(2), input=stage(), experts=[])
    for _ in range(7):
        row["experts"].append(dict({k: stage() for k in STAGES}, pre_cos=next(vals)))
    row["pairwise_cos"] = take(21)
    row.update(zip(INTERACTIONS, take(9)))
    check(next(vals, "end") == "end", "unexpected layer payload")
    return row


def checked(path):
    meta = json.loads(path.with_suffix(".json").read_bytes())
    check(
        meta["schema"] == "I4OBS001"
        and meta["batch"] == path.stem
        and meta["bytes"] == path.stat().st_size
        and digest(path) == meta["sha256"]
        and digest(path.with_suffix(".routes")) == meta["routes_sha256"],
        "observation integrity",
    )
    return meta


def inspect(path, slot, pos, layer):
    meta = checked(path)
    row = next(
        r
        for r in PACKET.iter_unpack(path.with_suffix(".routes").read_bytes())
        if r[:2] == (slot, pos)
    )
    out = {
        "ids": list(row[-1][6 * layer : 6 * layer + 6]),
        "hardware": meta["hardware"],
        "timing": meta["timing"],
    }
    for k, s, p, l, raw in frames(
        path,
        lambda k, s, p, l: s == slot and p == pos and k in (1, 2) and l in (layer, -1),
    ):
        if k == 1:
            out["layer"] = layer_stats(layer, raw)
        else:
            out["prediction"] = json.loads(raw)
    check("layer" in out, "missing layer")
    return out


def churn(prev, cur):
    check(len(prev) == len(cur) and prev, "unaligned routes")
    for first, last in ((0, 3), (3, 43)):
        count = changed = retained = 0
        for a, b in zip(prev, cur, strict=True):
            for l in range(first, last):
                i = l * 6
                common = len(set(a[i : i + 6]) & set(b[i : i + 6]))
                count += 1
                changed += common != 6
                retained += common
        yield {
            "comparisons": count,
            "changed": changed / count,
            "retention": retained / (6 * count),
        }


def cosine(a, b):
    x, y = array("f", a), array("f", b)
    den = math.sqrt(sum(v * v for v in x) * sum(v * v for v in y))
    if den:
        return sum(i * j for i, j in zip(x, y, strict=True)) / den


def sample(roots, packet, begin, stop, layer, ids):
    paths = [
        p / (packet["batch"] + ".obs")
        for p in roots
        if (p / (packet["batch"] + ".json")).is_file()
    ]
    if not paths:
        return None
    (path,) = paths
    meta = checked(path)
    session = next(
        s for s in meta["sessions"] if s["generation"] == packet["generation"]
    )
    check(
        session["slot"] == packet["slot"]
        and meta["engine"] == packet["engine"]
        and meta["model"] == packet["model"],
        "generation mismatch",
    )
    rows = {}
    for k, s, pos, l, raw in frames(
        path,
        lambda k, s, p, l: (
            s == packet["slot"]
            and begin <= p < stop
            and (k == 2 or (l == layer and k in (1, 5, 6)))
        ),
    ):
        check((pos, k) not in rows, "duplicate observation")
        rows[pos, k] = raw
    positions = range(begin, stop)
    tokens = [json.loads(rows[p, 2]) for p in positions]
    check([t["selected"] for t in tokens] == ids, "different predicted tokens")
    stats = [layer_stats(layer, rows[p, 1]) for p in positions]
    metrics = {
        k: fmean(r[k] for r in tokens)
        for k in ("stop_mass", "entropy_nats", "top_margin")
    }
    metrics["frame_logp"] = sum(r["logp"] for r in tokens)
    metrics.update(
        {
            k: fmean(r[k] for r in stats)
            for k in ("total_energy", "negative_cross", "positive_cross")
        }
    )
    return metrics, [[rows[p, k] for p in positions] for k in (5, 6)]


def comparisons(db, roots, layer, grades):
    events = (
        (s, i, json.loads(o))
        for s, i, o in db.execute("select stream,seq,data from events order by rowid")
    )
    calls = sorted(
        route_dataset.joined(events),
        key=lambda r: (r["stream"], r.get("start_sequence", 0)),
    )
    previous = {}
    for r in calls:
        stream = r["stream"]
        if not {"packet", "request", "outcome"} <= r.keys():
            previous.pop(stream, None)
            continue
        packet = r["packet"]
        gid = packet["generation"]
        a, b = r["predictor_start"], r["predictor_stop"]
        i, j = a - packet["start"], b - packet["start"]
        tokens = db.execute(
            "select tokens from forwards where generation=?", (gid,)
        ).fetchone()[0]
        ids = list(struct.unpack_from(f"<{j - i}I", tokens, 4 * (i + 1)))
        routes = [
            rec[-1]
            for rec in PACKET.iter_unpack(
                route_dataset.payload(db, gid)[i * PACKET.size : j * PACKET.size]
            )
        ]
        req, res = r["request"], r["outcome"]
        signature = (
            req.get("tool"),
            req.get("args"),
            res.get("output"),
            res.get("error"),
            ids,
        )
        old = previous.get(stream)
        previous[stream] = (signature, r, routes)
        if not old or old[0] != signature:
            continue
        prior = old[1]
        x = sample(
            roots,
            prior["packet"],
            prior["predictor_start"],
            prior["predictor_stop"],
            layer,
            ids,
        )
        y = sample(roots, packet, a, b, layer, ids)
        h, m = churn(old[2], routes)
        out = {
            "previous": prior["packet"]["generation"],
            "generation": gid,
            "tool": req.get("tool"),
            "error": res.get("error"),
            "feedback_seen": bool(r["feedback"]),
            "tokens": len(ids),
            "predictor_start": a,
            "predictor_stop": b,
            "hash": h,
            "learned": m,
            "grade": grades.get(gid),
            "layer": layer,
            "within_frame_learned": tuple(churn(routes[:-1], routes[1:]))[1]
            if len(routes) > 1
            else None,
            "numerical": None,
        }
        if x and y:
            metrics = {"previous": x[0], "current": y[0]}
            for k, xs, ys in zip(
                ("ffn_cos", "post_residual_cos"), x[1], y[1], strict=True
            ):
                values = [cosine(u, v) for u, v in zip(xs, ys, strict=True)]
                valid = [v for v in values if v is not None]
                metrics[k] = fmean(valid) if valid else None
                metrics[k + "_count"] = len(valid)
            out["numerical"] = metrics
        yield out


def load_grades(root):
    result = {}
    if root:
        for path in root.rglob("result.json"):
            task = json.loads(path.read_bytes())
            if "task_id" not in task or "attempts" not in task:
                continue
            for attempt in task["attempts"]:
                for gid in attempt["generations"]:
                    if gid:
                        result[gid] = {
                            k: attempt[k]
                            for k in (
                                "attempt",
                                "passed",
                                "heldout_pass",
                                "harness_completed",
                            )
                        }
                        result[gid].update(
                            task_id=task["task_id"],
                            repairs=task["repairs"],
                            recovered=not task["first_pass"] and task["final_pass"],
                        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "file",
        type=Path,
        help="batch.obs, events.sqlite3 or an Nsight Systems SQLite export",
    )
    parser.add_argument("--layer", type=int, choices=range(43), default=42)
    parser.add_argument("--slot", type=int, default=0)
    parser.add_argument("--pos", type=int, default=0)
    parser.add_argument("--roots", nargs="+", type=Path, default=[])
    parser.add_argument("--grades", type=Path)
    parser.add_argument("--kernels", action="store_true")
    args = parser.parse_args()
    if args.file.suffix == ".obs":
        print(
            json.dumps(
                inspect(args.file, args.slot, args.pos, args.layer), allow_nan=False
            )
        )
        return
    db = sqlite3.connect(args.file.resolve().as_uri() + "?mode=ro", uri=True)
    if args.kernels:
        for device, n, ms in db.execute(
            "SELECT deviceId,count(*),sum(end-start)/1e6 FROM CUPTI_ACTIVITY_KIND_KERNEL GROUP BY deviceId"
        ):
            print(json.dumps({"device": device, "kernels": n, "summed_kernel_ms": ms}))
    else:
        for row in comparisons(db, args.roots, args.layer, load_grades(args.grades)):
            print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
