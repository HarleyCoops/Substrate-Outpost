"""Pinned INTELLECT-4 source identity and shared validation."""

import hashlib
import json
import math
import os
import re
import struct
from pathlib import Path

GGUF = "intellect-4-i4-iq1s-q8.gguf"
SIZE = 67893579968
SHA = "7a2330e2df0c3d98a6315be7813d11bcd793e8f86d75f5a8c78824b2c3989ff6"
BIND = "fc68abb446c6cf3edac2a352f2413b09587bcc1278331ae37d43b45df6ead56a"
LEGACY_ENGINE_SHA = "b38df711afe9075aece71fb70155a01c1f58beacc4c3cf1f01e910bcb64a755f"
# SM120 binary qualified with --observe, including the derived-view fix.
ENGINE_SHA = "f71186bb1f9b327f9767c71288417a2a547eed9434f20f5476347074bfca805f"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def engine_sha():
    """Pin the exact binary before deployment and on each connecting client."""
    value = os.environ.get("OUTPOST_ENGINE_SHA256", ENGINE_SHA)
    check(re.fullmatch(r"[0-9a-f]{64}", value), "invalid OUTPOST_ENGINE_SHA256")
    return value


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def store_ranges(path):
    with Path(path).open("rb") as f:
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


def rate(count, ms):
    check(
        count >= 2 and ms > 0 and math.isfinite(ms),
        "need positive measured decode span",
    )
    return 1000 * (count - 1) / ms


def save(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    os.replace(tmp, path)
