"""Coalesce independent model turns with per-slot incremental KV cache reuse."""

from __future__ import annotations

import os
import queue
import secrets
import threading
import time
from concurrent.futures import Future

from common import check
from engine import timing
from intellect4 import STOP_TOKENS

SLOTS = int(os.environ.get("OUTPOST_SLOTS", "4"))
CONTEXT = int(os.environ.get("OUTPOST_CONTEXT", "49152"))


def request(index, prompt, cap, fixed, *, pos_start=0, context=CONTEXT):
    check(0 <= pos_start < len(prompt), "invalid KV prefix position")
    room = context - len(prompt)
    check(room > 0 and cap > 0, "context limit")
    effective_cap = min(cap, room)
    delta = prompt[pos_start:]
    return dict(
        seq_id=index,
        pos_start=pos_start,
        clear_seq=(pos_start == 0),
        prompt_tokens=delta,
        max_new_tokens=effective_cap,
        **({"ignore_eos": True} if fixed else {"stop_tokens": list(STOP_TOKENS)}),
    )


def _match_slots(slot_tokens, slot_tick, jobs):
    """Assign each job to a distinct slot, maximizing exact KV prefix reuse."""
    used = set()
    plan = [None] * len(jobs)

    # Pass 1: greedily match jobs whose prompt strictly extends a cached slot.
    candidates = []
    for job_idx, (prompt, _, _) in enumerate(jobs):
        for slot_id, cached in enumerate(slot_tokens):
            n = len(cached)
            if 0 < n < len(prompt) and prompt[:n] == cached:
                candidates.append((n, job_idx, slot_id))
    candidates.sort(key=lambda item: item[0], reverse=True)
    for n, job_idx, slot_id in candidates:
        if plan[job_idx] is None and slot_id not in used:
            plan[job_idx] = (slot_id, n)
            used.add(slot_id)

    # Pass 2: assign remaining jobs to unused slots (preferring empty, then LRU).
    free = sorted(
        (s for s in range(len(slot_tokens)) if s not in used),
        key=lambda s: (bool(slot_tokens[s]), slot_tick[s]),
    )
    for job_idx in range(len(jobs)):
        if plan[job_idx] is None:
            plan[job_idx] = (free.pop(0), 0)
    return plan


def generate_batch(
    rpc,
    jobs,
    *,
    slot_tokens=None,
    slot_tick=None,
    slots=SLOTS,
    context=CONTEXT,
):
    check(0 < len(jobs) <= slots, "invalid batch size")
    if slot_tokens is None:
        slot_tokens = [[] for _ in range(slots)]
    if slot_tick is None:
        slot_tick = [0] * slots

    plan = _match_slots(slot_tokens, slot_tick, jobs)
    sessions = []
    for (slot_id, pos_start), (prompt, cap, fixed) in zip(plan, jobs, strict=True):
        if pos_start == 0:
            rpc(cmd="clear_seq", seq_id=slot_id)
            slot_tokens[slot_id] = []
        sessions.append(
            request(
                slot_id,
                prompt,
                cap,
                fixed,
                pos_start=pos_start,
                context=context,
            )
        )

    if len(jobs) == 1:
        slot_id, pos_start = plan[0]
        prompt, cap, fixed = jobs[0]
        eff_cap = sessions[0]["max_new_tokens"]
        try:
            out = rpc(cmd="generate", **sessions[0])
        except Exception:
            slot_tokens[slot_id] = []
            raise
        values = out["generated_tokens"]
        stats = timing(out, prompt, eff_cap, fixed)
        if "route_id" in out:
            stats["route_id"] = out["route_id"]
        stats.update(
            batch_size=1,
            seq_id=slot_id,
            cached_tokens=pos_start,
            prefill_tokens=len(prompt) - pos_start,
        )
        slot_tokens[slot_id] = list(prompt) + (list(values[:-1]) if len(values) > 1 else [])
        return [(values, stats)], plan

    start = time.monotonic()
    try:
        out = rpc(
            cmd="generate_concurrent",
            sessions=sessions,
        )
    except Exception:
        for slot_id, _ in plan:
            slot_tokens[slot_id] = []
        raise
    elapsed = (time.monotonic() - start) * 1000
    rows = {x["seq_id"]: x for x in out["sessions"]}
    expected_slots = {slot_id for slot_id, _ in plan}
    check(
        len(out["sessions"]) == len(jobs) and set(rows) == expected_slots,
        "missing or duplicate sequence",
    )
    batch_id = secrets.token_hex(8)
    results = []
    for (slot_id, pos_start), (prompt, cap, fixed), sess in zip(
        plan, jobs, sessions, strict=True
    ):
        row = rows[slot_id]
        values = row["generated_tokens"]
        eff_cap = sess["max_new_tokens"]
        check(
            1 <= len(values) <= eff_cap and (not fixed or len(values) == eff_cap),
            "wrong output length",
        )
        check(all(type(x) is int and 0 <= x < 129280 for x in values), "bad token")
        check(
            row["pos_start"] == pos_start
            and row["pos_end"] == len(prompt) + len(values) - 1,
            "batch position mismatch",
        )
        slot_tokens[slot_id] = list(prompt) + (list(values[:-1]) if len(values) > 1 else [])
        stats = {
            "batch_id": batch_id,
            "batch_size": len(jobs),
            "batch_ms": elapsed,
            "seq_id": slot_id,
            "inputs": len(prompt),
            "cached_tokens": pos_start,
            "prefill_tokens": len(prompt) - pos_start,
            "samples": len(values),
            "positions": row["pos_end"],
        }
        if "route_id" in row:
            stats["route_id"] = row["route_id"]
        if out.get("serialized"):
            stats["serialized"] = True
        results.append((values, stats))
    return results, plan


class Batcher:
    def __init__(self, rpc, window=0.08, slots=SLOTS, context=CONTEXT):
        self.rpc = rpc
        self.window = window
        self.slots = slots
        self.context = context
        self.inbox = queue.Queue()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.slot_tokens = [[] for _ in range(slots)]
        self.slot_tick = [0] * slots
        self._tick = 0
        self.batches = self.largest = 0
        self.kv_hits = self.kv_misses = 0

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.inbox.put(None)
        self.thread.join()

    def __call__(self, prompt, cap, fixed=False):
        future = Future()
        self.inbox.put((future, (prompt, cap, fixed)))
        return future.result()

    def run(self):
        while True:
            item = self.inbox.get()
            if item is None:
                return
            items = [item]
            end = time.monotonic() + self.window
            closing = False
            while len(items) < self.slots:
                try:
                    nxt = self.inbox.get(timeout=max(0, end - time.monotonic()))
                except queue.Empty:
                    break
                if nxt is None:
                    closing = True
                    break
                items.append(nxt)
            try:
                result, plan = generate_batch(
                    self.rpc,
                    [args for _, args in items],
                    slot_tokens=self.slot_tokens,
                    slot_tick=self.slot_tick,
                    slots=self.slots,
                    context=self.context,
                )
            except Exception as exc:  # noqa: BLE001 - always unblock every waiting request
                self.slot_tokens = [[] for _ in range(self.slots)]
                for future, _ in items:
                    future.set_exception(exc)
            else:
                self.batches += 1
                self.largest = max(self.largest, len(items))
                for slot_id, pos_start in plan:
                    self._tick += 1
                    self.slot_tick[slot_id] = self._tick
                    if pos_start > 0:
                        self.kv_hits += 1
                    else:
                        self.kv_misses += 1
                for (future, _), value in zip(items, result, strict=True):
                    future.set_result(value)
            if closing:
                return
