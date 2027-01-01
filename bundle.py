"""Build the private, offline deployment archive from pinned runtime inputs."""

import hashlib
import io
import json
import os
import struct
import tarfile
import zipfile
from pathlib import Path

import observability
from common import (
    BIND,
    ENGINE_SHA,
    GGUF,
    LEGACY_ENGINE_SHA,
    SIZE,
    check,
    digest,
    engine_sha,
)
from harness import X64

ROOT = Path(__file__).resolve().parent
LOCAL_DAEMON = Path.home() / ".local/share/substrate-outpost/bin/i4-gpu-daemon-sm120"
WORKER_FILES = (
    "common.py",
    "harness.py",
    "workspace.py",
    "station.py",
    "engine.py",
    "routing.py",
    "observability.py",
    "observe.py",
    "watch.py",
    "route_dataset.py",
    "lease_capture.py",
    "batches.py",
    "outpost_tools.py",
    "workspace_chat.py",
)


def ranges(path):
    with path.open("rb") as f:
        head = f.read(4096)
        check(head[:8] == b"SUBI4ST\0", "wrong magic")
        _, offset, length = struct.unpack_from("<3Q", head, 16)
        check(offset >= 4096 and 0 < length < 64 * 1024 * 1024, "bad manifest bounds")
        f.seek(offset)
        raw = f.read(length)
    check(hashlib.sha256(raw).digest() == head[256:288], "damaged manifest")
    meta = json.loads(raw)
    (source,) = meta["source_gguf_files"]
    check(isinstance(meta, dict), "model metadata")
    check(
        head[256:288].hex() == BIND
        and source["size_bytes"] == SIZE
        and source["name"] == GGUF,
        "unexpected source GGUF",
    )
    check(
        len(meta["tensors"]) == 34223 and meta["hparams"]["n_layers"] == 43,
        "wrong build",
    )
    rows = sorted(
        (t["source_file_offset"], t["length"], t["sha256"]) for t in meta["tensors"]
    )
    end = 0
    for offset, length, h in rows:
        check(
            offset >= end and length > 0 and len(bytes.fromhex(h)) == 32,
            "invalid range",
        )
        end = offset + length
    check(end == source["size_bytes"], "source size mismatch")
    return rows


def prime_runtime(add, folder):
    archive = folder / "agent.tgz"
    check(
        digest(archive)
        == "e9296ca88b4a452d2557b43121d9ef13854ea879cf64cb4bd2a92adc73c2a8e2",
        "official agent archive changed",
    )
    site = "pa/python/lib/python3.12/site-packages/"
    with tarfile.open(archive) as f:
        for m in f:
            if m.isfile() and (
                m.name == "prime-agent" or m.name.startswith("prime-agent-runtime/")
            ):
                data = f.extractfile(m).read()
                if m.name == "prime-agent":
                    check(hashlib.sha256(data).hexdigest() == X64, "binary pin")
                add("pa/" + m.name, data, m.name == "prime-agent")
                if m.name.startswith("prime-agent-runtime/src/rlm/"):
                    add(site + m.name.removeprefix("prime-agent-runtime/src/"), data)
    python = folder / "standalone/cpython-3.12.13-linux-x86_64-gnu"
    for name in ["bin/python3.12", "lib/libpython3.12.so.1.0"]:
        add("pa/python/" + name, (python / name).read_bytes(), True)
    for tree, base in [
        (python / "lib/python3.12", "pa/python/lib/python3.12/"),
        (folder / "pydeps", site),
    ]:
        for p in sorted(tree.rglob("*")):
            path = p.relative_to(tree)
            check(not p.is_symlink(), "symlink in runtime")
            if not p.is_file() or set(path.parts) & {
                "test",
                "tests",
                "__pycache__",
                "site-packages",
                "bin",
                "idlelib",
                "turtledemo",
                "ensurepip",
            }:
                continue
            if p.suffix in {".pyc", ".csv", ".bin", ".gguf", ".store"} or p.name in {
                ".env",
                ".netrc",
                "direct_url.json",
            }:
                continue
            add(base + str(path), p.read_bytes())


def recording_files(add, profile):
    cfg = observability.config(profile)
    pin = engine_sha()
    if cfg:
        check(
            pin != LEGACY_ENGINE_SHA,
            "routes-only daemon, build cuda/ with --observe support",
        )
        add("qualify.py", (ROOT / "cuda/qualify.py").read_bytes())
    binary = os.environ.get("OUTPOST_DAEMON") or profile.get("daemon")
    if not binary and pin == ENGINE_SHA and LOCAL_DAEMON.is_file():
        binary = LOCAL_DAEMON
    if binary:
        data = Path(binary).expanduser().read_bytes()
        check(hashlib.sha256(data).hexdigest() == pin, "local daemon pin mismatch")
        add("bundled-daemon", data, True)
    elif cfg:
        check(
            "OUTPOST_ENGINE_SHA256" in os.environ,
            "set daemon in your profile or OUTPOST_DAEMON to the instrumented binary, "
            "or set OUTPOST_ENGINE_SHA256 for a verified instrumented engine volume",
        )
    add("observability.json", json.dumps(cfg or {"mode": "routes"}).encode())


def pack(out, profile):
    path = out / "box.tgz"
    with tarfile.open(path, "w:gz", compresslevel=3) as target:

        def add(name, data, executable=False):
            check(
                not name.startswith("/") and ".." not in Path(name).parts, "unsafe path"
            )
            entry = tarfile.TarInfo(name)
            entry.mode = 0o700 if executable else 0o600
            entry.size = len(data)
            target.addfile(entry, io.BytesIO(data))

        recording_files(add, profile)
        for name in WORKER_FILES:
            add(name, (ROOT / name).read_bytes())
        add(
            "pa/python/lib/python3.12/site-packages/outpost_tools.py",
            (ROOT / "outpost_tools.py").read_bytes(),
        )
        add("chat", (ROOT / "chat").read_bytes(), True)
        add("chat.py", (ROOT / "chat.py").read_bytes(), True)
        tok = Path(profile["tokenizer"])
        check(
            digest(tok)
            == "d530214eb867f380ca0f76c1f2064439b4b1bd6e5056cbff1100fb4088b695ac",
            "tokenizer pin",
        )
        add("tokenizer.json", tok.read_bytes())
        add(
            "ranges.json",
            json.dumps(ranges(Path(profile["store"])), separators=(",", ":")).encode(),
        )
        prime_runtime(add, Path(profile["runtime"]))
        wheel = Path(profile["tokenizers_wheel"])
        check(
            digest(wheel)
            == "376851d22bcf9d650a5c3090bb83e6cf9e895fbf0595369fa4cd43c1f69b5f87",
            "tokenizer wheel pin",
        )
        with zipfile.ZipFile(wheel) as z:
            for n in z.namelist():
                if n.startswith("tokenizers/") and not n.endswith("/"):
                    add(n, z.read(n))
    return path
