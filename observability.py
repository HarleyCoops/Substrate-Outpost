"""Private INTELLECT-4 diagnostics on worker storage or dedicated volumes."""

import ctypes as c
import json
import math
import re
import secrets
import shutil
import time
from pathlib import Path

from common import SHA, check, digest, save

TARGET = 25_000_000_000_000
GIB = 1 << 30
RESERVE = 8 * GIB
VOLUME_GIB = 8192
MOUNTS = [Path(f"/observations{i}") for i in range(3)]


def config(profile):
    cfg = profile.get("observability", {})
    check(
        isinstance(cfg, dict)
        and cfg.keys() <= {"mode", "volumes", "window", "repeat_layer", "disk_gib"},
        "invalid observability config",
    )
    # Existing profiles with explicit capture windows keep their original semantics.
    targeted = "window" in cfg or "repeat_layer" in cfg
    mode = cfg.get("mode", "window" if targeted else "full")
    check(mode in ("full", "window", "routes"), "unknown observation mode")
    if mode == "routes":
        check(len(cfg) == 1, "routes mode cannot take archive options")
        return None
    check(not targeted or mode == "window", "full mode records all predictions")
    cfg = dict(cfg, mode=mode)
    if "volumes" not in cfg:
        check(mode == "full", "window mode requires observation volumes")
        size = cfg.get("disk_gib", 512)
        check(type(size) is int and 192 <= size <= 1024, "disk_gib must be 192..1024")
        return dict(cfg, disk_gib=size)
    check("disk_gib" not in cfg, "choose worker disk or observation volumes")
    names = cfg.get("volumes")
    check(
        isinstance(names, list)
        and len(names) == 3
        and all(
            isinstance(n, str) and re.fullmatch("[a-z][a-z0-9-]{0,62}", n)
            for n in names
        )
        and len(set(names + [profile["engine"], profile["weights"]])) == 5,
        "need three distinct private observation volumes separate from model and engine",
    )
    if "repeat_layer" in cfg:
        check(
            type(cfg["repeat_layer"]) is int and -1 <= cfg["repeat_layer"] < 43,
            "invalid repeat layer",
        )
    if "window" in cfg:
        win = cfg["window"]
        check(
            isinstance(win, dict)
            and win.keys() == {"slot", "start", "stop", "layer"}
            and all(type(v) is int for v in win.values())
            and 0 <= win["slot"] < 4
            and 0 <= win["start"] < win["stop"] <= 8192
            and -1 <= win["layer"] < 43,
            "invalid observation window",
        )
    return cfg


def repeat_window(sessions, layer):
    """INTELLECT-4 frames ending with RETURN are actions. Tool replies lack RETURN."""
    if layer is None:
        return None
    for s in sessions:
        tokens = s["prompt_tokens"]
        calls = []
        begin = None
        for i, t in enumerate(tokens):
            if t == 128006:
                begin = i
            elif t == 128007 and begin is not None:
                if i + 1 < len(tokens) and tokens[i + 1] == 128016:
                    calls.append(tokens[begin : i + 1])
                begin = None
        if len(calls) >= 2 and calls[-1] == calls[-2]:
            start = s["pos_start"] + len(tokens) - 1
            return {
                "slot": s["seq_id"],
                "start": start,
                "stop": start + s["max_new_tokens"],
                "layer": layer,
            }
    return None


class Device:
    """Device 0, sampled around the daemon RPC. Counters are independently optional."""

    def __init__(self):
        self.lib = None
        try:
            lib = c.CDLL("libnvidia-ml.so.1")
            self.handle = c.c_void_p()
            if (
                lib.nvmlInit_v2() == 0
                and lib.nvmlDeviceGetHandleByIndex_v2(0, c.byref(self.handle)) == 0
            ):
                self.lib = lib
        except (OSError, AttributeError):
            pass

    def read(self, name, value):
        try:
            fn = getattr(self.lib, "nvmlDeviceGet" + name)
            if fn(self.handle, c.byref(value)) == 0:
                return value
        except (OSError, AttributeError):
            pass

    def sample(self):
        energy = self.read("TotalEnergyConsumption", c.c_ulonglong())
        power = self.read("PowerUsage", c.c_uint())
        mem = self.read("MemoryInfo", (c.c_ulonglong * 3)())
        return {
            "monotonic_ns": time.monotonic_ns(),
            "energy_mj": energy.value if energy is not None else None,
            "watts": power.value / 1000 if power is not None else None,
            "used_bytes": mem[2] if mem is not None else None,
            "total_bytes": mem[0] if mem is not None else None,
        }


def hardware(before, after, n):
    a, b = before["energy_mj"], after["energy_mj"]
    joules = (b - a) / 1000 if a is not None and b is not None and b >= a else None
    return {
        "before": before,
        "after": after,
        "generated_tokens": n,
        "joules": joules,
        "kcal": joules / 4184 if joules is not None else None,
        "joules_per_generated_token": joules / n if joules is not None and n else None,
    }


def check_frames(path, slot, start, end, tokens):
    """One full capture per sequence. Read headers and predictions without copying vectors."""
    from observe import frames

    first = end - len(tokens)
    check(start <= first < end, "invalid prediction interval")
    # Four bits per layer for statistics, FFN, residual and raw activations.
    seen = [0] * (end - start)
    kinds = {1: 0, 5: 1, 6: 2, 3: 3}
    prompt_mask = (1 << (43 * 3)) - 1
    full_mask = (1 << (43 * 4 + 2)) - 1

    def select(kind, s, pos, layer):
        check(s == slot and start <= pos < end, "foreign observation frame")
        if kind in kinds:
            bit = 1 << (43 * kinds[kind] + layer)
        else:
            bit = 1 << (43 * 4 + int(kind == 4))
        check(not (seen[pos - start] & bit), "duplicate observation frame")
        seen[pos - start] |= bit
        return kind == 2

    for _, _, pos, _, raw in frames(path, select):
        row = json.loads(raw)
        check(
            pos >= first
            and row["selected"] == tokens[pos - first]
            and math.isfinite(row["logp"])
            and row["logp"] <= 0,
            "misaligned prediction",
        )
    check(
        all(
            bits == (prompt_mask if p < first else full_mask)
            for p, bits in enumerate(seen, start)
        ),
        "incomplete full observation frames",
    )
    return {
        "layers": (end - start) * 43,
        "predictions": len(tokens),
        "vector_layers": len(tokens) * 43,
        "vocabulary_rows": len(tokens),
    }


class Recorder:
    full = False
    target = TARGET

    def __init__(self, cfg, engine, *, pilot=False):
        self.full = pilot or cfg.get("mode") == "full"
        self.engine = engine
        self.default_window = cfg.get("window", {})
        self.repeat_layer = cfg.get("repeat_layer")
        self.run = secrets.token_hex(12)
        self.device = Device()
        self.used = 0
        self.completed = 0
        self.skipped = 0
        self.coverage = {}
        if self.full and "volumes" not in cfg:
            scratch = Path("bfcl-archive" if pilot else "private-observations")
            scratch.mkdir(mode=0o700, exist_ok=True)
            check(not scratch.is_symlink(), "unsafe observation root")
            root = scratch / self.run
            root.mkdir(mode=0o700)
            self.roots = [root]
            self.target = shutil.disk_usage(root).free - RESERVE
            check(self.target > 0, "insufficient observation storage")
            self.status("")
            return
        self.roots = []
        check(
            all(p.is_mount() and not p.is_symlink() for p in MOUNTS)
            and len({p.stat().st_dev for p in MOUNTS}) == len(MOUNTS),
            "missing or aliased observation mounts",
        )
        check(
            sum(max(0, shutil.disk_usage(p).free - RESERVE) for p in MOUNTS) >= TARGET,
            "less than 25 TB usable observation storage",
        )
        for p in MOUNTS:
            root = p / self.run
            root.mkdir(mode=0o700)
            self.roots.append(root)
        self.status("")

    def status(self, error):
        try:
            save(
                "observation-status.json",
                {
                    "run": self.run,
                    "bytes": self.used,
                    "target": self.target,
                    "mode": "full" if self.full else "window",
                    "completed": self.completed,
                    "coverage": getattr(self, "coverage", {}),
                    "skipped": self.skipped,
                    "error": error,
                },
            )
        except OSError:
            print("Observation status unavailable", flush=True)

    def skip(self, why):
        self.skipped += 1
        self.status(why)
        print("Observation incomplete", why, flush=True)

    def begin(self, batch, sessions):
        # One transaction at a time, owned by the batch thread.
        try:
            if Path("stop").exists():
                return None
            free, root = max(
                (shutil.disk_usage(r).free - RESERVE, r) for r in self.roots
            )
            budget = min(free, self.target - self.used)
            if self.full:
                (s,) = sessions
                cap = s["max_new_tokens"]
                positions = len(s["prompt_tokens"]) + cap - 1
                # Upper bounds include headers, the output logits and stats.
                need = positions * 3_800_000 + cap * 26_300_000 + 16 * 1024**2
                if self.skipped or budget < need:
                    self.skip(
                        "full capture blocked, insufficient space or prior failure"
                    )
                    raise ValueError(
                        "full capture blocked, inspect observation-status.json"
                    )
            if budget < 16 * 1024**2:
                self.skip("quota or reserve")
                return None
            self.path = root / (batch + ".part")
            repeated = repeat_window(sessions, self.repeat_layer)
            self.window = repeated or self.default_window
            self.trigger = "repeat" if repeated else "fixed" if self.window else None
            if self.full:
                first = s["pos_start"] + len(s["prompt_tokens"]) - 1
                self.window = {
                    "slot": s["seq_id"],
                    "start": first,
                    "stop": first + cap,
                    "layer": -1,
                }
                self.trigger = "all-predictions"
            self.before = self.device.sample()
            return {
                "path": str(self.path),
                "bytes": budget,
                "reserve": RESERVE,
                "window": self.window,
            }
        except OSError as exc:
            self.skip(type(exc).__name__)
            if self.full:
                raise

    def finish(self, result, after, raw, rows, intervals, engine_data):
        try:
            size = self.path.stat().st_size
            self.used += size
            positions = sum(b - a for a, b in intervals.values())
            check(
                not result.get("error")
                and result.get("layers") == [positions] * 43
                and result.get("bytes") == size
                and size >= 8,
                result.get("error") or "invalid observation coverage",
            )
            n = sum(len(r["generated_tokens"]) for r in rows)
            check(result.get("predictions") == n, "incomplete predictions")
            data = {
                "schema": "I4OBS001",
                "trigger": self.trigger,
                "run": self.run,
                "batch": self.path.stem,
                "model": SHA,
                "engine": self.engine,
                "window": self.window,
                "bytes": size,
                "sha256": digest(self.path),
                "hardware": hardware(self.before, after, n),
                "timing": {
                    k: engine_data.get(k)
                    for k in ("prefill_ms", "decode_span_ms", "compute_ms", "total_ms")
                },
                "sessions": [
                    {
                        "slot": s,
                        "start": a,
                        "end": b,
                        "generation": r["route_id"],
                        "generated": len(r["generated_tokens"]),
                        "unframed_prefix_tokens": next(
                            (
                                i
                                for i, tok in enumerate(r["generated_tokens"])
                                if tok >= 128000 or tok == 1
                            ),
                            len(r["generated_tokens"]),
                        ),
                        "stop": r.get("stop_reason"),
                    }
                    for r in rows
                    for s in [r.get("seq_id", next(iter(intervals)))]
                    for a, b in [intervals[s]]
                ],
            }
            if self.full:
                (session,) = data["sessions"]
                data["coverage"] = check_frames(
                    self.path,
                    session["slot"],
                    session["start"],
                    session["end"],
                    rows[0]["generated_tokens"],
                )
            # Keep the route IDs in the same checkpoint as their numerical data.
            routes = self.path.with_suffix(".routes")
            routes.write_bytes(raw)
            data["routes_sha256"] = digest(routes)
            self.path.replace(self.path.with_suffix(".obs"))
            save(self.path.with_suffix(".json"), data)  # commit marker written last
            for k, v in data.get("coverage", {}).items():
                self.coverage[k] = self.coverage.get(k, 0) + v
            self.completed += 1
            self.status("")
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            self.skip(result.get("error") or str(exc)[:140])
            if self.full:
                raise
