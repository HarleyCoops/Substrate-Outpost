"""Single writer per session inside the GPU sandbox. No public listening port."""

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
from harness import DEFAULT_DEPTH, DEFAULT_LIMIT, ask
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
            for f in (session / key).rglob("*"):
                check(not f.is_symlink(), "cannot checkpoint links")
                if not f.is_file() or "__pycache__" in f.parts:
                    continue
                total += f.stat().st_size
                count += 1
                check(total <= MAX_BYTES and count < MAX_FILES, "checkpoint too large")
                tar.add(f, arcname=str(f.relative_to(session)), recursive=False)
    check(count, "empty session")


def handle(session, job, transfer, tok, generate):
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
        return ask(
            tok, generate, session, job["prompt"], job.get("tools"),
            max_tokens=job.get("max_tokens", DEFAULT_LIMIT),
            depth=job.get("depth", DEFAULT_DEPTH),
            request_budget=job.get("request_budget", False),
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
    return {"ok": False, "error": type(exc).__name__ + ": " + str(exc)[:240]}


def process(item, session, job, tok, generate):
    transfer = item.with_suffix(".tgz")
    try:
        result = handle(session, job, transfer, tok, generate)
        if job["action"] in ("fetch", "sync"):
            result.update(download_sha=digest(transfer), size=transfer.stat().st_size)
        result["ok"] = not result.get("budget_exhausted", False)
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RuntimeError,
        IndexError,
        tarfile.TarError,
        subprocess.TimeoutExpired,
        StopIteration,
    ) as exc:
        result = failed(exc)
    save(item.with_suffix(".result"), result)
    item.unlink(missing_ok=True)


def serve(tok, generate, report, slots=1):
    queue = Path("queue")
    queue.mkdir(exist_ok=True)
    Path("state").mkdir(exist_ok=True)
    report.update(context=8192, pid=os.getpid(), requests=0, chat=1, slots=slots)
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
                    src.unlink()
                    continue
                if session in active:
                    continue
                item = src.with_suffix(".busy")
                src.rename(item)
                active[session] = pool.submit(
                    process, item, session, job, tok, generate
                )
            report.update(
                state="busy" if active else "ready",
                active=len(active),
                queued=sum(1 for _ in queue.glob("*.request")),
                batches=getattr(generate, "batches", 0),
                largest_batch=getattr(generate, "largest", 0),
            )
            if report != previous:
                save("status.json", report)
                previous = report.copy()
            time.sleep(0.1)
