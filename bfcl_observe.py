"""Read Outpost's own I4OBS001 records at tool decisions and post-result predictions."""

import json
import math
from array import array
from collections import Counter
from pathlib import Path

from common import check, digest, save
from intellect4 import NAME_OPEN, TOOL_OPEN
from observe import cosine, frames, layer_stats
from routing import PACKET


def measure(raw, ids):
    layer = layer_stats(42, raw[1])
    values = array("f", raw[3])
    logits = array("f", raw[4])
    pred = json.loads(raw[2])
    selected = logits[pred["selected"]]
    logp = -math.log(sum(math.exp(v - selected) for v in logits))
    check(math.isclose(logp, pred["logp"], abs_tol=1e-6), "logit mismatch")
    experts = []
    for i, expert in enumerate([*ids[-6:], "shared"]):
        base = 12 * 4096 + i * (3 * 2048 + 2 * 4096)
        act = values[base + 4096 : base + 6144]
        down = values[base + 6144 : base + 10240]
        weighted = values[base + 10240 : base + 14336]
        peak = max(range(2048), key=lambda n: abs(act[n]))
        metrics = layer["experts"][i]
        for vec, key in ((act, "swiglu"), (down, "down"), (weighted, "weighted")):
            check(
                math.isclose(
                    sum(x * x for x in vec), metrics[key]["energy"], rel_tol=1e-5
                ),
                "activation energy mismatch",
            )
        experts.append(
            {
                "id": expert,
                "weight": layer["weights"][i] if i < 6 else 1.0,
                "down": metrics["down"]["energy"],
                "weighted": metrics["weighted"]["energy"],
                "swiglu_peak": peak,
                "swiglu_peak_share": act[peak] ** 2
                / (metrics["swiglu"]["energy"] or 1),
            }
        )
    return {
        "logp": logp,
        "entropy": pred["entropy_nats"],
        "stop_mass": pred["stop_mass"],
        "gap": layer["margin"],
        "experts": experts,
        "energy": layer["total_energy"],
        "positive": layer["positive_cross"],
        "negative": layer["negative_cross"],
        "residual_before": layer["before_energy"],
        "residual_after": layer["after_energy"],
    }


def inspect(path, packet, links):
    meta = json.loads(path.read_bytes())
    (sess,) = meta["sessions"]
    gid = sess["generation"]
    start, end = sess["start"], sess["end"]
    first = end - sess["generated"]
    check(
        gid == packet["generation"]
        and first == packet["inputs"] - 1
        and start == packet["start"]
        and end == packet["end"],
        "packet alignment",
    )
    sampled = packet["tokens"][first - start + 1 :]
    check(len(sampled) == sess["generated"], "wrong prediction count")
    check(
        digest(path.with_suffix(".routes"))
        == meta["routes_sha256"]
        == packet["sha256"],
        "route packet hash",
    )
    routes = {
        p: ids
        for s, p, _, _, _, ids in PACKET.iter_unpack(
            path.with_suffix(".routes").read_bytes()
        )
        if s == sess["slot"]
    }
    check(routes.keys() == set(range(start, end)), "missing route positions")
    marks = {}
    for row in links:
        if row["kind"] == "call":
            begin = row["begin"]
            check(
                sampled[begin : begin + 2] == [TOOL_OPEN, NAME_OPEN],
                "expected function frame",
            )
            # The first token of the function name follows the two structural tokens.
            marks.setdefault(first + begin + 2, []).append(row)
        elif row["kind"] == "feedback":
            marks.setdefault(first, []).append(row)
    if not marks:
        marks[first] = []
    counts = Counter()
    points = {pos: {} for pos in marks}
    seen = {k: [0] * (end - start) for k in (1, 3, 5, 6)}
    scalar = {2: set(), 4: set()}

    def select(k, slot, pos, layer):
        check(slot == sess["slot"] and start <= pos < end, "foreign frame")
        counts[k] += 1
        if k in seen:
            check(not seen[k][pos - start] & (1 << layer), "duplicate layer frame")
            seen[k][pos - start] |= 1 << layer
        else:
            check(pos not in scalar[k], "duplicate prediction")
            scalar[k].add(pos)
        return k == 2 or (pos in points and (layer == 42 or k == 4))

    entropy = []
    for k, _, pos, layer, raw in frames(path.with_suffix(".obs"), select):
        if k == 2:
            token = json.loads(raw)
            check(token["selected"] == sampled[pos - first], "wrong selected token")
            entropy.append(token["entropy_nats"])
        if pos in points:
            points[pos][k] = raw
    for k, masks in seen.items():
        check(
            all(
                mask == ((1 << 43) - 1 if k != 3 or pos >= first else 0)
                for pos, mask in enumerate(masks, start)
            ),
            "incomplete layer capture",
        )
    check(scalar[2] == scalar[4] == set(range(first, end)), "incomplete logits")
    events = []
    for pos, rows in marks.items():
        raw = points[pos]
        sample = measure(raw, routes[pos])
        sample.update(
            batch=path.stem,
            generation=gid,
            position=pos,
            ids=list(routes[pos]),
            layer=42,
        )
        for row in rows:
            event = dict(
                sample, call=row["call"], kind=row["kind"], stream=row["stream"]
            )
            if row["kind"] == "call":
                event.update(
                    predictor_start=first + row["begin"],
                    predictor_stop=first + row["stop"],
                )
            events.append(event)
        if rows:
            for k in (5, 6):
                (path.parent / f"{path.stem}-{pos}.{k}.vec").write_bytes(raw[k])
    return {
        "batch": path.stem,
        "generation": gid,
        "positions": end - start,
        "sampled": len(entropy),
        "archive_bytes": meta["bytes"],
        "frame_counts": dict(counts),
        "joules": meta["hardware"]["joules"],
        "mean_entropy": sum(entropy) / len(entropy),
        "events": events,
    }


def main():
    packets, links = {}, {}
    for line in Path("routing/index.jsonl").read_bytes().splitlines(keepends=True):
        if not line.endswith(b"\n"):
            continue
        row = json.loads(line)
        gid = row["generation"]
        if row["event"] == "packet":
            packets[gid] = row
        elif row["event"] == "link":
            links.setdefault(gid, []).append(row)
    summaries, calls = [], {}
    root = (
        Path("bfcl-archive")
        / json.loads(Path("observation-status.json").read_bytes())["run"]
    )
    cache = root / "metrics"
    cache.mkdir(exist_ok=True)
    for gid, packet in packets.items():
        if not any(row["kind"] != "feedback" for row in links.get(gid, ())):
            continue
        name = packet["batch"] + ".json"
        dest = cache / name
        if not dest.is_file():
            summary = inspect(root / name, packet, links[gid])
            save(dest, summary)
        summary = json.loads(dest.read_bytes())
        for e in summary.pop("events"):
            calls.setdefault(e["call"], {})[e["kind"]] = e
        summaries.append(summary)
    for cid, data in calls.items():
        if not data.get("call"):
            continue
        a = data["call"]
        file = Path("state") / Path(a["stream"]).parent / ("bfcl-" + cid + ".json")
        if file.is_file():
            call = json.loads(file.read_bytes())
            data.update(tool=call["name"], ok=call.get("ok"))
        if "feedback" in data:
            b = data["feedback"]
            common = [
                len(set(a["ids"][i : i + 6]) & set(b["ids"][i : i + 6]))
                for i in range(18, 258, 6)
            ]
            data.update(
                learned_changed=sum(x < 6 for x in common), learned_retained=sum(common)
            )
            for k, key in ((5, "ffn_cos"), (6, "residual_cos")):
                data[key] = cosine(
                    *[
                        (root / f"{e['batch']}-{e['position']}.{k}.vec").read_bytes()
                        for e in (a, b)
                    ]
                )
    save("outpost-measurements.json", {"generations": summaries, "calls": calls})
    print(
        json.dumps(
            {
                "generations": len(summaries),
                "calls": len(calls),
                "positions": sum(s["positions"] for s in summaries),
                "sampled": sum(s["sampled"] for s in summaries),
                "feedback": sum("feedback" in c for c in calls.values()),
            }
        )
    )


if __name__ == "__main__":
    main()
