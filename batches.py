"""Coalesce independent model turns. One thread exclusively owns CUDA RPC."""

import queue
import secrets
import threading
import time
from concurrent.futures import Future
from functools import partial
from weakref import WeakValueDictionary

from common import check
from engine import timing

SLOTS = 4
CONTEXT = 8192


def request(index, prompt, cap, fixed):
    check(0 < len(prompt) <= CONTEXT - cap and cap > 0, "context limit")
    return dict(
        seq_id=index,
        pos_start=0,
        clear_seq=True,
        prompt_tokens=prompt,
        max_new_tokens=cap,
        **({"ignore_eos": True} if fixed else {"stop_tokens": [128016, 1]}),
    )


class Prefix:
    """One opaque owner per ask. Only the CUDA batch thread mutates these tokens."""

    tokens = ()


def prepare(jobs, owners, slots):
    # Reserve all returning callers before giving idle slots to new callers.
    active = [owner for owner in owners if owner is not None]
    check(len(active) == len(set(active)), "overlapping turns for the same ask")
    returning = {owner: slot for slot, owner in slots.items() if owner in active}
    free = [i for i in range(SLOTS) if i not in returning.values()]
    free.sort(key=lambda i: i in slots)
    sessions = []
    for job, owner in zip(jobs, owners, strict=True):
        slot = returning[owner] if owner in returning else free.pop(0)
        s = request(slot, *job)
        if owner in returning:
            # No partial rollback of compressed KV. A rewritten prompt must
            # start cold, even when it differs by only one token.
            prefix = owner.tokens
            n = len(prefix)
            prompt = job[0]
            if 0 < n < len(prompt) and prompt[:n] == prefix:
                s.update(clear_seq=False, pos_start=n, prompt_tokens=prompt[n:])
        sessions.append(s)
    return sessions


def generate_batch(rpc, jobs, owners=None, slots=None):
    check(0 < len(jobs) <= SLOTS, "invalid batch size")
    if slots is None:
        slots = {}
    if owners is None:
        owners = [None] * len(jobs)
    sessions = prepare(jobs, owners, slots)
    if not slots:
        rpc(cmd="clear_seq", seq_id=-1)
    try:
        results = dispatch(rpc, jobs, sessions)
        for job, owner, s, (values, stats) in zip(
            jobs, owners, sessions, results, strict=True
        ):
            slot = s["seq_id"]
            start = s["pos_start"]
            stats.update(
                seq_id=slot,
                cached_tokens=start,
                prefill_tokens=len(s["prompt_tokens"]),
                positions=stats["positions"] - start,
            )
            if owner is None:
                slots.pop(slot, None)
            else:
                # The final sample (normally the return token) has not been
                # forwarded. It must be the first token of the next delta.
                owner.tokens = job[0] + values[:-1]
                slots[slot] = owner
        return results
    except Exception:
        # A daemon error can invalidate all slots, even in a serialized batch.
        slots.clear()
        raise


def dispatch(rpc, jobs, sessions):
    if len(jobs) == 1:
        s = sessions[0]
        out = rpc(cmd="generate", **s)
        check(out.get("pos_start", 0) == s["pos_start"], "KV position mismatch")
        stats = timing(out, *jobs[0])
        if "route_id" in out:
            stats["route_id"] = out["route_id"]
        return [(out["generated_tokens"], dict(stats, batch_size=1))]
    start = time.monotonic()
    out = rpc(
        cmd="generate_concurrent", sessions=sessions
    )
    elapsed = (time.monotonic() - start) * 1000
    rows = {x["seq_id"]: x for x in out["sessions"]}
    check(
        len(out["sessions"]) == len(jobs) and set(rows) == {s["seq_id"] for s in sessions},
        "missing or duplicate sequence",
    )
    batch_id = secrets.token_hex(8)
    results = []
    for s, (prompt, cap, fixed) in zip(sessions, jobs, strict=True):
        i = s["seq_id"]
        row = rows[i]
        values = row["generated_tokens"]
        check(
            1 <= len(values) <= cap and (not fixed or len(values) == cap),
            "wrong output length",
        )
        check(all(type(x) is int and 0 <= x < 129280 for x in values), "bad token")
        check(
            row["pos_start"] == s["pos_start"] and row["pos_end"] == len(prompt) + len(values) - 1,
            "batch position mismatch",
        )
        # No invented per-sequence timing from the aggregate response.
        stats = {
            "batch_id": batch_id,
            "batch_size": len(jobs),
            "batch_ms": elapsed,
            "seq_id": i,
            "inputs": len(prompt),
            "samples": len(values),
            "positions": row["pos_end"],
        }
        if "route_id" in row:
            stats["route_id"] = row["route_id"]
        if out.get("serialized"):
            stats["serialized"] = True
        results.append((values, stats))
    return results


class Batcher:
    def __init__(self, rpc, window=0.12):
        self.rpc = rpc
        self.window = window
        self.inbox = queue.Queue()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.batches = self.largest = 0

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.inbox.put(None)
        self.thread.join()

    def for_ask(self):
        return partial(self, owner=Prefix())

    def __call__(self, prompt, cap, fixed, *, owner=None):
        future = Future()
        self.inbox.put((future, (prompt, cap, fixed), owner))
        return future.result()

    def run(self):
        # Retain no private token history once an ask releases its handle.
        slots = WeakValueDictionary()
        while True:
            item = self.inbox.get()
            if item is None:
                return
            items = [item]
            end = time.monotonic() + self.window
            closing = False
            while len(items) < SLOTS:
                try:
                    nxt = self.inbox.get(timeout=max(0, end - time.monotonic()))
                except queue.Empty:
                    break
                if nxt is None:
                    closing = True
                    break
                items.append(nxt)
            self._dispatch(items, slots)
            # The waiting thread must not keep a finished ask alive.
            item = items = nxt = None
            if closing:
                return

    def _dispatch(self, items, slots):
        try:
            result = generate_batch(
                self.rpc, [i[1] for i in items], [i[2] for i in items], slots
            )
        except Exception as exc:  # noqa: BLE001 - always unblock every waiting request
            for future, _, _ in items:
                future.set_exception(exc)
        else:
            self.batches += 1
            self.largest = max(self.largest, len(items))
            for (future, _, _), value in zip(items, result, strict=True):
                future.set_result(value)
