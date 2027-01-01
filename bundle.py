"""Build the private, offline deployment archive from pinned runtime inputs."""

import hashlib
import io
import json
import os
import tarfile
import zipfile
from pathlib import Path

import observability
from common import ENGINE_SHA, LEGACY_ENGINE_SHA, check, digest, engine_sha, store_ranges
from harness import X64
from intellect4 import TOKENIZER_SHA

ROOT = Path(__file__).resolve().parent
LOCAL_DAEMON = Path.home() / ".local/share/substrate-outpost/bin/i4-gpu-daemon-sm120"
WORKER_FILES = (
    "observe.py",
    "common.py",
    "intellect4.py",
    "batches.py",
    "harness.py",
    "workspace.py",
    "station.py",
    "engine.py",
    "routing.py",
    "watch.py",
    "observability.py",
    "provider_trace.py",
    "route_dataset.py",
    "lease_capture.py",
)


def ranges(path):
    return store_ranges(path)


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
            if not m.isfile():
                continue
            name = m.name
            if (
                name == "prime-agent"
                or name.startswith(("prime-agent-runtime/", "skills/", "export-html/"))
                or name in ("mcp-services.bundled.json", "models.bundled.json", "photon_rs_bg.wasm")
            ):
                data = f.extractfile(m).read()
                if name == "prime-agent":
                    check(hashlib.sha256(data).hexdigest() == X64, "binary pin")
                add("pa/" + name, data, name == "prime-agent")
                if name.startswith("prime-agent-runtime/src/rlm/"):
                    add(site + name.removeprefix("prime-agent-runtime/src/"), data)
                elif name.startswith("skills/") and "/src/" in name:
                    rel = name.split("/src/", 1)[1]
                    if rel and not rel.startswith("tests/"):
                        add(site + rel, data)
    python = folder / "standalone/cpython-3.12.13-linux-x86_64-gnu"
    for name in ["bin/python3.12", "lib/libpython3.12.so.1.0"]:
        add("pa/python/" + name, (python / name).read_bytes(), True)
    py_shim = b'#!/bin/sh\nexec "$(dirname "$0")/python3.12" "$@"\n'
    for alias in ("python", "python3"):
        add("pa/python/bin/" + alias, py_shim, True)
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

        if "bfcl" in profile:
            from bfcl_pilot import package

            package(add, profile)
        else:
            recording_files(add, profile)
        for name in WORKER_FILES:
            add(name, (ROOT / name).read_bytes())
        tok_cfg = profile.get("tokenizer")
        if tok_cfg and tok_cfg != "volume":
            tok = Path(tok_cfg)
            check(digest(tok) == TOKENIZER_SHA, "tokenizer pin")
            add("tokenizer.json", tok.read_bytes())
        store_cfg = profile.get("store")
        if store_cfg and store_cfg != "volume":
            add(
                "ranges.json",
                json.dumps(ranges(Path(store_cfg)), separators=(",", ":")).encode(),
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
