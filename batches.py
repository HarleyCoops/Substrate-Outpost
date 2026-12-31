"""Coalesce independent model turns. One thread exclusively owns CUDA RPC."""

import queue
import secrets
import threading
import time
from concurrent.futures import Future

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


def generate_batch(rpc, jobs):
    check(0 < len(jobs) <= SLOTS, "invalid batch size")
    sessions = [request(i, *job) for i, job in enumerate(jobs)]
    rpc(cmd="clear_seq", seq_id=-1)
    if len(jobs) == 1:
        out = rpc(cmd="generate", **sessions[0])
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
        len(out["sessions"]) == len(jobs) and set(rows) == set(range(len(jobs))),
        "missing or duplicate sequence",
    )
    batch_id = secrets.token_hex(8)
    results = []
    for i, (prompt, cap, fixed) in enumerate(jobs):
        row = rows[i]
        values = row["generated_tokens"]
        check(
            1 <= len(values) <= cap and (not fixed or len(values) == cap),
            "wrong output length",
        )
        check(all(type(x) is int and 0 <= x < 129280 for x in values), "bad token")
        check(
            row["pos_start"] == 0 and row["pos_end"] == len(prompt) + len(values) - 1,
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

    def __call__(self, prompt, cap, fixed):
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
            while len(items) < SLOTS:
                try:
                    nxt = self.inbox.get(timeout=max(0, end - time.monotonic()))
                except queue.Empty:
                    break
                if nxt is None:
                    closing = True
                    break
                items.append(nxt)
            try:
                result = generate_batch(self.rpc, [args for _, args in items])
            except Exception as exc:  # noqa: BLE001 - always unblock every waiting request
                for future, _ in items:
                    future.set_exception(exc)
            else:
                self.batches += 1
                self.largest = max(self.largest, len(items))
                for (future, _), value in zip(items, result, strict=True):
                    future.set_result(value)
            if closing:
                return
