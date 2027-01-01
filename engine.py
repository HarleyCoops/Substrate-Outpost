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

from common import (
    engine_sha,
    GGUF,
    SHA,
    SIZE,
    check,
    digest,
    rate,
    save,
    store_ranges,
)


def stage(source, dest, size):
    check(source.stat().st_size == size, "wrong source size")
    lanes = 64 if os.environ.get("OUTPOST_HOPPER") == "1" else 8
    block = (4 if lanes == 64 else 8) * 1024 * 1024
    with source.open("rb") as src, dest.open("xb") as dst:
        dst.truncate(size)

        def part(lane):
            start = size * lane // lanes
            end = size * (lane + 1) // lanes
            while start < end:
                chunk = os.pread(src.fileno(), min(block, end - start), start)
                check(
                    chunk and os.pwrite(dst.fileno(), chunk, start) == len(chunk),
                    "short stage",
                )
                start += len(chunk)

        with ThreadPoolExecutor(lanes) as pool:
            list(pool.map(part, range(lanes)))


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
    if os.environ.get("OUTPOST_HOPPER") == "1":
        check("H100" in name.upper() and cc == "9.0" and int(total) > 76000,
              "expected a single 80GB H100")
    else:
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
    ranges_path = Path("ranges.json")
    if not ranges_path.is_file():
        store_path = Path("/weights/final/intellect-4-i4-iq1s-q8.store")
        check(store_path.is_file(), "missing ranges.json and mounted SUBI4ST store")
        rows = store_ranges(store_path)
        ranges_path.write_text(json.dumps(rows, separators=(",", ":")))
    else:
        rows = json.loads(ranges_path.read_bytes())
    check(verify(path, rows, SHA) == 34223, "wrong slice count")
    return {
        "stage_s": staged - start,
        "verify_s": time.monotonic() - staged,
        "slices": len(rows),
        "gguf_sha": SHA,
        "ranges_sha": digest(ranges_path),
    }


def run():
    os.umask(0o077)
    import harness
    from batches import CONTEXT, SLOTS, Batcher
    from harness import (
        DEFAULT_MAX_TOKENS,
        MODEL,
        PROVIDER,
        OpenAIServer,
        tokenizer,
        write_models_config,
    )
    from routing import TracedRPC
    from station import serve

    tok_path = Path("tokenizer.json")
    if not tok_path.is_file():
        mounted_tok = Path("/traces/tokenizer/tokenizer.json")
        check(mounted_tok.is_file(), "missing tokenizer.json")
        shutil.copyfile(mounted_tok, tok_path)
    tok = tokenizer(tok_path)
    before = device()
    print("GPU", before, flush=True)

    pilot = os.environ.get("OUTPOST_BFCL") == "1"
    cfg = {"mode": "full"} if pilot else json.loads(Path("observability.json").read_bytes())
    mode = cfg["mode"]
    check(mode in ("full", "window", "routes"), "invalid observation mode")
    binary = Path("pilot-daemon" if pilot else "bundled-daemon")
    if not pilot and not binary.is_file():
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
    report.update(agent=version, agent_sha=harness.X64)
    if mode != "routes":
        import qualify

        save("status.json", dict(report, state="qualifying", gpu=before))
        report["qualification"] = qualify.compare(Path("daemon"), Path("model.gguf"))
        save("qualification.json", report["qualification"])
    save("status.json", dict(report, state="loading"))
    kv_type = os.environ.get("OUTPOST_KV_TYPE", "f32")
    batch_size = os.environ.get("OUTPOST_BATCH", "2048")
    ubatch_size = os.environ.get("OUTPOST_UBATCH", "512")
    cmd = [
        "./daemon",
        "-m",
        "model.gguf",
        "-ngl",
        "999",
        "--no-mmap",
        "--kv-type",
        kv_type,
        "-c",
        str(CONTEXT * SLOTS),
        "-b",
        str(batch_size),
        "-ub",
        str(ubatch_size),
        "--n-seq-max",
        str(SLOTS),
        "-t",
        "8",
    ]
    recorder = None
    if mode != "routes":
        from observability import Recorder

        recorder = Recorder(cfg, engine_sha(), pilot=pilot)
        cmd.append("--observe")
        report["observation_run"] = recorder.run
    # Use the same graph settings as the unfused qualification probe.
    if recorder:
        report["observation_roots"] = [str(p) for p in recorder.roots]
        os.environ.update(GGML_CUDA_DISABLE_FUSION="1", GGML_CUDA_DISABLE_GRAPHS="1")
        report["cuda_execution"] = "unfused-no-graphs"
    with open("engine.log", "w") as log:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            bufsize=1,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="0", OUTPOST_LIVE="1" if recorder else "0"),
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
                    banner.get("observation") == 1 and banner.get("live") == 1, "daemon lacks observation support"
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
                kv_type=kv_type,
                load_ms=banner["load_ms"],
                jobs=[],
            )
            if pilot:
                check("--no-mmap" in cmd and Path("model.gguf").stat().st_size == SIZE, "scratch copy")
                Path("model.gguf").unlink()  # audited GPU load, source volume remains read-only
            print("Model ready", placement, flush=True)
            live = banner.get("live") == 1
            report["observation_mode"] = "live" if live else "routes only"
            report["capture_mode"] = mode
            report["vector_archive"] = bool(recorder)
            traced = TracedRPC(rpc, report["engine_sha"], recorder, live=live)
            report["expert_routing"] = "top6-43x6-v1"

            api_port = int(os.environ.get("OUTPOST_API_PORT", "0"))
            with (
                Batcher(traced, slots=SLOTS, context=CONTEXT) as generate,
                OpenAIServer(
                    tok,
                    generate,
                    port=api_port,
                    context=CONTEXT,
                    max_tokens=DEFAULT_MAX_TOKENS,
                ) as server,
            ):
                save(
                    "openai.json",
                    {
                        "base_url": server.base_url,
                        "api_key": server.api_key,
                        "model": MODEL,
                        "provider": PROVIDER,
                        "context": CONTEXT,
                        "max_tokens": server.max_tokens,
                        "slots": SLOTS,
                    },
                )
                write_models_config(
                    Path.cwd() / "home/.prime/agent",
                    server.base_url,
                    server.api_key,
                    context=CONTEXT,
                    max_tokens=server.max_tokens,
                )
                report["api_port"] = server.port
                serve(
                    tok,
                    generate,
                    report,
                    slots=SLOTS,
                    server=server,
                    context=CONTEXT,
                )
            rpc(cmd="quit")
            check(proc.wait(timeout=30) == 0, "daemon exit")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    run()
