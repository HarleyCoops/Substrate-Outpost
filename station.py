"""Concurrent per-session queue inside the GPU sandbox. No public listening port."""

import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import check, digest, save
from harness import ask, raw_complete
from workspace import label, safe

MAX_BYTES = 1024**3
MAX_FILES = 30000


def unpack(archive, dest, restore=False):
    check(not dest.exists() and not dest.is_symlink(), "destination exists")
    dest.parent.mkdir(exist_ok=True, parents=True)
    total = files = 0
    with (
        tempfile.TemporaryDirectory(dir=dest.parent) as tmp,
        tarfile.open(archive, "r:*") as tar,
    ):
        for index, m in enumerate(tar):
            parts = Path(m.name).parts
            check(
                index < MAX_FILES
                and parts
                and len(parts) < 30
                and not Path(m.name).is_absolute()
                and all(
                    s not in ("..", ".git", ".env", ".ssh", ".netrc")
                    and "\\" not in s
                    and s.isprintable()
                    for s in parts
                ),
                "unsafe archive path",
            )
            if restore:
                check(parts[0] in ("work", "sessions"), "unexpected checkpoint entry")
            check(m.isfile() or m.isdir(), "link or device not accepted")
            if m.isdir():
                continue
            total += m.size
            files += 1
            check(m.size >= 0 and total <= MAX_BYTES, "oversize archive")
            target = Path(tmp) / m.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(m) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
        check(files, "empty archive")
        Path(tmp).rename(dest)


def snapshot(session, archive):
    total = count = 0
    with tarfile.open(archive, "x:gz", compresslevel=2) as tar:
        for key in ("sessions", "work"):
            base = session / key
            if not base.exists():
                continue
            for f in base.rglob("*"):
                check(not f.is_symlink(), "cannot checkpoint links")
                if not f.is_file() or "__pycache__" in f.parts:
                    continue
                total += f.stat().st_size
                count += 1
                check(total <= MAX_BYTES and count < MAX_FILES, "checkpoint too large")
                tar.add(f, arcname=str(f.relative_to(session)), recursive=False)
    check(count, "empty session")


def handle(session, job, transfer, tok, generate, *, server=None, context=49152):
    action = job["action"]
    if action in ("restore", "clone"):
        check(digest(transfer) == job["sha"], "upload checksum")
        target = session if action == "restore" else session / "work/repo"
        unpack(transfer, target, restore=action == "restore")
        return {
            "commit": job.get("commit"),
            "files": sum(p.is_file() for p in target.rglob("*")),
        }
    if action == "ask":
        # MBPP follows the lease deadline, even when the GPU queue is slow.
        timeout = job.get("timeout", 1200)
        return ask(
            tok,
            generate,
            session,
            job["prompt"],
            server=server,
            thinking=job.get("thinking"),
            subagent_effort=job.get("subagent_effort"),
            timeout=None if timeout is None else int(timeout),
            context=context,
        )
    if action == "raw":
        return raw_complete(
            tok,
            generate,
            job["prompt"],
            max_new_tokens=int(job.get("max_new_tokens", 512)),
            reasoning_effort=job.get("thinking", "low"),
            context=context,
        )
    if action == "fetch":
        p = safe(session / "work", job["path"])
        check(
            p.is_file() and p.stat().st_size <= MAX_BYTES, "missing or oversized file"
        )
        shutil.copyfile(p, transfer)
        return {}
    check(action == "sync", "unknown action")
    snapshot(session, transfer)
    return {}


def failed(exc):
    return {"ok": False, "error": type(exc).__name__ + ": " + str(exc)[:320]}


def process(item, session, job, tok, generate, *, server=None, context=49152):
    transfer = item.with_suffix(".tgz")
    try:
        result = handle(
            session, job, transfer, tok, generate, server=server, context=context
        )
        if job["action"] in ("fetch", "sync"):
            result.update(download_sha=digest(transfer), size=transfer.stat().st_size)
        result["ok"] = True
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RuntimeError,
        IndexError,
        tarfile.TarError,
        subprocess.TimeoutExpired,
        TimeoutError,
        StopIteration,
    ) as exc:
        result = failed(exc)
    save(item.with_suffix(".result"), result)
    item.unlink(missing_ok=True)


def serve(tok, generate, report, slots=1, server=None, context=49152):
    queue = Path("queue")
    queue.mkdir(exist_ok=True)
    Path("state").mkdir(exist_ok=True)
    report.update(
        context=context,
        pid=os.getpid(),
        requests=0,
        slots=slots,
        mode="yolo-native",
    )
    print("Outpost ready", flush=True)
    active = {}
    previous = None
    with ThreadPoolExecutor(max_workers=slots) as pool:
        while not Path("stop").exists():
            for session, future in list(active.items()):
                if future.done():
                    future.result()
                    del active[session]
                    report["requests"] += 1
            pending = sorted(
                queue.glob("*.request"), key=lambda p: p.stat().st_mtime_ns
            )
            for src in pending:
                if len(active) == slots:
                    break
                try:
                    job = json.loads(src.read_bytes())
                    session = Path("state") / label(job["session"])
                except (TypeError, ValueError, KeyError) as exc:
                    save(src.with_suffix(".result"), failed(exc))
                    src.unlink(missing_ok=True)
                    continue
                if session in active:
                    continue
                item = src.with_suffix(".busy")
                src.rename(item)
                active[session] = pool.submit(
                    process,
                    item,
                    session,
                    job,
                    tok,
                    generate,
                    server=server,
                    context=context,
                )
            report.update(
                state="busy" if active else "ready",
                active=len(active),
                queued=sum(1 for _ in queue.glob("*.request")),
                batches=getattr(generate, "batches", 0),
                largest_batch=getattr(generate, "largest", 0),
                kv_hits=getattr(generate, "kv_hits", 0),
                kv_misses=getattr(generate, "kv_misses", 0),
            )
            if report != previous:
                save("status.json", report)
                previous = report.copy()
            time.sleep(0.1)
