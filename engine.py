"""GPU inference host. The agent kernel owns any opt-in network tools."""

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

from common import GGUF, SHA, SIZE, check, digest, engine_sha, rate, save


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
    from batches import CONTEXT, SLOTS, Batcher
    from routing import TracedRPC
    from station import serve

    binary = Path("bundled-daemon")
    if not binary.is_file():
        binary = Path("/traces/bin/i4-gpu-daemon-sm120")
    shutil.copyfile(binary, "daemon")
    os.chmod("daemon", 0o700)
    check(digest(Path("daemon")) == engine_sha(), "engine mismatch")
    check(digest(Path("pa/prime-agent")) == harness.X64, "agent mismatch")
    version = subprocess.check_output(
        ["./pa/prime-agent", "--version"], text=True
    ).strip()
    check("0.10.10" in version, "unexpected Prime Agent version")
    save("status.json", {"state": "staging", "agent": version, "gpu": before})
    report = stage_verify()
    report.update(
        agent=version,
        agent_sha=harness.X64,
        generation_limits=harness.GENERATION_LIMITS,
        reasoning_depths=harness.DEPTHS,
        request_budget=True,
    )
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
        str(CONTEXT * SLOTS),
        "-b",
        "512",
        "-ub",
        "512",
        "--n-seq-max",
        str(SLOTS),
        "-t",
        "8",
    ]
    recorder = None
    cfg = json.loads(Path("observability.json").read_bytes())
    mode = cfg["mode"]
    check(mode in ("full", "window", "routes"), "missing recording mode")
    if mode != "routes":
        import qualify

        from observability import Recorder

        if mode == "full":
            # Qualify the actual serving process. Keep tracing on for both
            # the continuous and the cached sides of the startup check.
            os.environ["GGML_CUDA_DISABLE_FUSION"] = "1"
            os.environ["GGML_CUDA_DISABLE_GRAPHS"] = "1"
        else:
            report["qualification"] = qualify.compare(Path("daemon"), Path("model.gguf"))
        recorder = Recorder(cfg, engine_sha())
        cmd.append("--observe")
        report["observation_run"] = recorder.run
        report["observation_roots"] = [str(p) for p in recorder.roots]
        report["cuda_execution"] = "unfused-no-graphs"
    if mode == "full":
        os.environ["OUTPOST_FULL_CAPTURE"] = "1"
    with open("engine.log", "w") as log:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            bufsize=1,
            env=dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="0",
                OUTPOST_LIVE="1" if recorder else "0",
            ),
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
            if recorder:
                check(
                    banner.get("observation") == 1 and banner.get("live") == 1,
                    "daemon lacks full observation support",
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
            live = banner.get("live") == 1
            report["observation_mode"] = "live" if live else "routes only"
            report["capture_mode"] = mode
            report["vector_archive"] = bool(recorder)
            if mode == "full":
                check(live, "full recording needs live observation")
                report["qualification"] = qualify.qualify_continuation(
                    rpc, report["engine_sha"]
                )
            traced = TracedRPC(rpc, report["engine_sha"], recorder, live=live)
            report["expert_routing"] = "top6-43x6-v1"

            with Batcher(traced) as generate:
                serve(tok, generate, report, slots=SLOTS)
            rpc(cmd="quit")
            check(proc.wait(timeout=30) == 0, "daemon exit")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    run()
