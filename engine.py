"""Run on the GPU host. No network clients, downloads or package installs."""

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import ENGINE_SHA, GGUF, SHA, SIZE, check, digest, rate, save


def stage(source, dest, size):
    check(source.stat().st_size == size, "wrong source size")
    block = 8 * 1024 * 1024
    with source.open("rb") as src, dest.open("xb") as dst:
        dst.truncate(size)

        def part(lane):
            start = size * lane // 8
            end = size * (lane + 1) // 8
            while start < end:
                chunk = os.pread(src.fileno(), min(block, end - start), start)
                check(
                    chunk and os.pwrite(dst.fileno(), chunk, start) == len(chunk),
                    "short stage",
                )
                start += len(chunk)

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(part, range(8)))


def verify(path, rows, sha):
    total = hashlib.sha256()

    def feed(n, subhash=None):
        while n:
            data = f.read(min(n, 4 * 1024**2))
            check(data, "unexpected EOF")
            total.update(data)
            if subhash is not None:
                subhash.update(data)
            n -= len(data)

    with path.open("rb") as f:
        for offset, length, expected in rows:
            check(offset >= f.tell() and length > 0, "invalid slice")
            feed(offset - f.tell())
            sub = hashlib.sha256()
            feed(length, sub)
            check(sub.hexdigest() == expected, "SUBI4ST tensor mismatch")
        check(not f.read(1) and total.hexdigest() == sha, "GGUF digest mismatch")
    return len(rows)


def audit(text, delta):
    check("offloaded 44/44 layers to GPU" in text, "not all layers offloaded")
    buffers = re.findall(
        r"([a-zA-Z0-9_:-]{1,64})\s+model buffer size\s*=\s*([0-9.]+)\s*MiB", text
    )
    gpu = sum(float(v) for name, v in buffers if name == "CUDA0")
    check(gpu > 63000 and delta >= gpu - 128, "device residency unconfirmed")
    return {
        "cuda_model_mib": gpu,
        "other_model_mib": sum(float(v) for n, v in buffers if n != "CUDA0"),
        "vram_increase_mib": delta,
    }


def timing(r, prompt, cap, fixed):
    ids = r["generated_tokens"]
    check(
        1 <= len(ids) <= cap and (not fixed or len(ids) == cap), "wrong output length"
    )
    check(all(type(i) is int and 0 <= i < 129280 for i in ids), "bad token")
    check(r["pos_end"] == len(prompt) + len(ids) - 1, "forward count mismatch")
    metrics = {k: r[k] for k in ("ttft_ms", "prefill_ms", "decode_span_ms", "total_ms")}
    check(
        all(math.isfinite(x) and x >= 0 for x in metrics.values())
        and metrics["ttft_ms"] > 0
        and metrics["total_ms"] >= metrics["ttft_ms"],
        "bad timers",
    )
    return dict(
        **metrics,
        inputs=len(prompt),
        samples=len(ids),
        positions=r["pos_end"],
        decode_tps=rate(len(ids), r["decode_span_ms"]) if len(ids) > 1 else None,
    )


def device():
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    (row,) = output.strip().splitlines()
    name, total, used, driver, cc = map(str.strip, row.split(","))
    check(
        "RTX PRO 6000" in name.upper() and cc == "12.0" and int(total) > 90000,
        "not a single 96GB Blackwell",
    )
    return {
        "model": name,
        "total": int(total),
        "used": int(used),
        "driver": driver,
        "capability": cc,
    }


def stage_verify():
    path = Path("model.gguf")
    start = time.monotonic()
    if not path.is_file():
        check(shutil.disk_usage(".").free > SIZE + 1024**3, "insufficient local disk")
        stage(Path("/weights/final") / GGUF, Path("model.incoming"), SIZE)
        Path("model.incoming").replace(path)
    staged = time.monotonic()
    print("Weights staged", staged - start, flush=True)
    rows = json.loads(Path("ranges.json").read_bytes())
    check(verify(path, rows, SHA) == 34223, "wrong slice count")
    return {
        "stage_s": staged - start,
        "verify_s": time.monotonic() - staged,
        "slices": len(rows),
        "gguf_sha": SHA,
        "ranges_sha": digest(Path("ranges.json")),
    }


def run():
    os.umask(0o077)
    from harness import tokenizer

    tok = tokenizer(Path("tokenizer.json"))
    before = device()
    print("GPU", before, flush=True)
    import harness
    from station import serve

    binary = Path("/traces/bin/i4-gpu-daemon-sm120")
    shutil.copyfile(binary, "daemon")
    os.chmod("daemon", 0o700)
    check(digest(Path("daemon")) == ENGINE_SHA, "engine mismatch")
    check(digest(Path("pa/prime-agent")) == harness.X64, "agent mismatch")
    version = subprocess.check_output(
        ["./pa/prime-agent", "--version"], text=True
    ).strip()
    check("0.10.10" in version, "unexpected Prime Agent version")
    save("status.json", {"state": "staging", "agent": version, "gpu": before})
    report = stage_verify()
    report.update(agent=version, agent_sha=harness.X64)
    save("status.json", dict(report, state="loading"))
    cmd = [
        "./daemon",
        "-m",
        "model.gguf",
        "-ngl",
        "999",
        "--no-mmap",
        "--kv-type",
        "f32",
        "-c",
        "8192",
        "-b",
        "512",
        "-ub",
        "512",
        "--n-seq-max",
        "1",
        "-t",
        "8",
    ]
    with open("engine.log", "w") as log:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            bufsize=1,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"),
        )
        try:

            def read():
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("daemon stopped; inspect engine.log")
                return json.loads(line)

            def send(line):
                proc.stdin.write(line + "\n")
                proc.stdin.flush()

            def rpc(**message):
                send(json.dumps(message))
                resp = read()
                check(resp.get("ok"), "invalid daemon response: " + message["cmd"])
                return resp

            banner = read()
            check(
                banner.get("status") == "ready" and banner["load_ms"] > 0, "bad banner"
            )
            loaded = device()
            placement = audit(
                Path("engine.log").read_text(errors="replace"),
                loaded["used"] - before["used"],
            )
            report.update(
                gpu=loaded,
                placement=placement,
                engine_sha=digest(Path("daemon")),
                track2=True,
                load_ms=banner["load_ms"],
                jobs=[],
            )
            print("Model ready", placement, flush=True)
            rpc(cmd="set_tracing", enabled=False)

            def generate(p, cap, fixed):
                check(0 < len(p) <= 8192 - cap, "context limit")
                rpc(cmd="clear_seq", seq_id=-1)
                extra = {"ignore_eos": True} if fixed else {"stop_tokens": [128016, 1]}
                out = rpc(
                    cmd="generate",
                    seq_id=0,
                    pos_start=0,
                    clear_seq=True,
                    prompt_tokens=p,
                    max_new_tokens=cap,
                    trace_out="",
                    trace_format="bin",
                    **extra,
                )
                return out["generated_tokens"], timing(out, p, cap, fixed)

            serve(tok, generate, report)
            rpc(cmd="quit")
            check(proc.wait(timeout=30) == 0, "daemon exit")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    run()
