"""Bounded local view of real INTELLECT-4 forward positions. No generated text."""

import argparse
import base64
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

from common import check, save

ROOT = Path("telemetry")
WIDTH = 117
FRAME = struct.Struct(f"<32sii258s{43 * WIDTH}f")
STAGES = ("gate", "up", "swiglu", "down", "weighted")


def optional(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}


def mark(slot, meta):
    try:
        save(ROOT / f"{slot}.state.json", meta)
    except OSError as e:
        print("Live status unavailable", type(e).__name__, flush=True)


def event(slot, gid, kind, tool):
    if not ROOT.is_dir():
        return
    try:
        current = optional(ROOT / f"{slot}.state.json")
        if current.get("generation") == gid:
            save(
                ROOT / f"{slot}.event.json",
                {"kind": kind, "tool": tool, "generation": gid, "time": time.time()},
            )
    except (ValueError, OSError):
        return


def packet(slot, back):
    """Only send a bounded numeric frame through the authenticated gateway."""
    for _ in range(3):
        state = optional(ROOT / f"{slot}.state.json")
        latest = optional(ROOT / f"{slot}.json")
        activity = optional(ROOT / f"{slot}.event.json")
        result = {"slot": slot, "state": state, "activity": activity}
        if not state or not state["live"] or latest.get("batch") != state["batch"]:
            return result
        pos = latest["position"] - back
        if pos < 0 or pos < state["start"]:
            return result
        path = ROOT / f"{slot}-{pos % 256}.frame"
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            continue
        batch, s, p = struct.unpack_from("<32sii", raw)
        if (batch.decode(), s, p) != (state["batch"], slot, pos):
            continue
        result["frame"] = base64.b64encode(raw).decode()
        result["age_s"] = round(max(0, time.time() - path.stat().st_mtime), 1)
        result["position"] = pos
        if not back:
            result["prediction"] = {
                k: v
                for k, v in latest.items()
                if k
                in {"top_margin", "entropy_nats", "stop_mass", "kv_capacity", "logp"}
            }
        return result
    return result


def decode(report):
    state = report["state"]
    if "frame" not in report:
        return report
    batch, slot, pos, ids, *values = FRAME.unpack(
        base64.b64decode(report.pop("frame"), validate=True)
    )
    check(
        (batch.decode(), slot, pos)
        == (state["batch"], report["slot"], report["position"]),
        "torn frame",
    )
    check(all(math.isfinite(x) for x in values), "nonfinite live measurements")
    layers = []
    for i in range(43):
        row = values[WIDTH * i : WIDTH * (i + 1)]
        selected = list(ids[6 * i : 6 * i + 6])
        check(len(set(selected)) == 6, "duplicate expert")
        layers.append(
            {
                "ids": selected,
                "input": row[46],
                "swiglu": [
                    {
                        "peak_index": int(row[j]),
                        "peak_share": row[j + 1],
                        "concentration": row[j + 2],
                        "abs_histogram": [int(x) for x in row[j + 3 : j + 10]],
                    }
                    for j in range(47, WIDTH, 10)
                ],
                "weights": row[:6],
                "energy": [row[j : j + 5] for j in range(6, 41, 5)],
                "ffn": row[41],
                "before": row[42],
                "after": row[43],
                "negative_cross": row[44],
                "margin": row[45] if i >= 3 else None,
            }
        )
    report["stages"] = STAGES
    report["layers"] = layers
    return report


def plain(value):
    return "".join(c for c in str(value) if c.isprintable())[:72]


def render(report, focus, color):
    state = report["state"]
    slot = report["slot"]
    if not state:
        return f"Outpost · slot {slot} · waiting for the first generation"
    live = state["live"]
    layers = report.get("layers")
    pos = report.get("position")
    mode = "live" if live else "routes only"
    title = f"INTELLECT-4   {mode}   slot {slot}   batch {plain(state['batch'])[:10]}   {plain(state['status'])}"
    lines = [title]
    if activity := report["activity"]:
        current = activity["generation"] == state["generation"]
        lines.append(
            ("Event" if current else "Prior event")
            + f"   {plain(activity['kind'])}  {plain(activity.get('tool') or '')}  ·  {plain(activity['generation'])[:10]}"
        )
    if state.get("error"):
        lines.append("Observation incomplete   " + plain(state["error"]))
    if not layers:
        if not live and state.get("ids"):
            ids = state["ids"]
            lines.append(
                f"Last completed position {state['end'] - 1}   ·   no numerical feed"
            )
            lines.extend(
                f"L{i:02d}  " + " ".join(f"{x:3d}" for x in ids[6 * i : 6 * i + 6])
                for i in range(43)
            )
        else:
            lines.append("Waiting for a matching measured position")
        return "\n".join(lines)
    phase = "prefill" if pos < state["inputs"] else "decode"
    lines.append(
        f"{phase}   position {pos}   prompt ends at {state['inputs'] - 1}   frame age {report['age_s']:.1f}s"
    )
    if p := report.get("prediction"):
        lines.append(
            f"log p {p['logp']:.3f}   entropy {p['entropy_nats']:.3f} nats   stop mass {p['stop_mass']:.3g}   top gap {p['top_margin']:.3g}   KV {pos + 1}/{p['kv_capacity']}"
        )
    lines.append(
        "Six selected IDs per layer   ·   H hash / L learned   ·   brightness by weighted energy"
    )

    def band(i):
        layer = layers[i]
        e = layer["energy"]
        peak = max(r[-1] for r in e[:6]) or 1

        def tag(j, x):
            val = f"{x:3d}"
            if not color:
                return val
            col = (240, 246, 73, 80, 86, 159)[
                min(5, int(5 * math.sqrt(max(0, e[j][-1]) / peak)))
            ]
            return f"\033[38;5;{col}m{val}\033[0m"

        return (
            (">" if focus == i else " ")
            + ("H" if i < 3 else "L")
            + f"{i:02d}  "
            + " ".join(tag(j, x) for j, x in enumerate(layer["ids"]))
        )

    for i in range(22):
        lines.append(band(i) + ("       " + band(i + 22) if i < 21 else ""))
    layer = layers[focus]
    lines.append(
        f"Input energy {layer['input']:.4g}   ·   peak channel and its share of SwiGLU energy at right"
    )
    lines.append(
        f"Layer {focus}   expert    weight      gate        up    SwiGLU      down  weighted    peak   share"
    )
    for i, (eid, weight, energies) in enumerate(
        zip(
            [*layer["ids"], "shared"],
            [*layer["weights"], 1],
            layer["energy"],
            strict=True,
        )
    ):
        lines.append(
            f"          {eid!s:>7}   {weight:7.4f}"
            + "".join(f"{x:10.3g}" for x in energies)
            + f"   {layer['swiglu'][i]['peak_index']:5d}  {layer['swiglu'][i]['peak_share']:6.1%}"
        )
    gap = "hash" if layer["margin"] is None else f"{layer['margin']:.4g}"
    lines.append(
        f"FFN {layer['ffn']:.4g}   residual {layer['before']:.4g} → {layer['after']:.4g}   cancellation {layer['negative_cross']:.4g}   rank gap {gap}"
    )
    return "\n".join(lines)


def options(parser):
    parser.add_argument("--slot", type=int, default=0)
    parser.add_argument("--layer", type=int, default=42)
    parser.add_argument("--back", type=int, default=0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--json", action="store_true")


def watch(args, fetch=packet):
    check(
        0 <= args.slot < 4 and 0 <= args.layer < 43 and 0 <= args.back < 256,
        "slot 0–3, layer 0–42, back 0–255",
    )
    tty = sys.stdout.isatty() and not args.json
    last = None
    try:
        while True:
            report = decode(fetch(args.slot, args.back))
            key = (
                report.get("position"),
                report["state"],
                report["activity"],
                report.get("prediction"),
            )
            if key != last or tty:
                view = (
                    json.dumps(report, allow_nan=False)
                    if args.json
                    else render(
                        report, args.layer, tty and "NO_COLOR" not in os.environ
                    )
                )
                print(
                    ("\033[2J\033[H" if tty and not args.once else "") + view,
                    flush=True,
                )
                last = key
            if args.once:
                return
            time.sleep(0.25 if fetch is packet else 1)
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument("--packet", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.packet:
        print(json.dumps(packet(args.slot, args.back)))
    else:
        watch(args)
