"""Sequential CUDA probe for output parity, coverage and diagnostic overhead."""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import SHA, check, digest
from observe import frames, layer_stats
from routing import PACKET
from watch import FRAME


def qualify_continuation(rpc, engine):
    """Compare an uninterrupted decode with the same decode split across two RPCs.

    All three calls capture every layer and every predicted vocabulary row.
    Use an isolated scratch directory so qualification never joins a real task.
    """
    from observability import check_frames
    from routing import split_packets

    check(rpc(cmd="set_tracing", enabled=True)["trace_stats"]["enabled"], "no trace")
    prompt = [0, 17, 10, 18, 28]
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        root = Path(tmp)
        obs, routes = root / "test.obs", root / "test.routes"

        def run(start, delta, count):
            first = start + len(delta) - 1
            end = first + count
            if not start:
                rpc(cmd="clear_seq", seq_id=-1)
            r = rpc(
                cmd="generate", seq_id=0, pos_start=start, clear_seq=not start,
                prompt_tokens=delta, max_new_tokens=count, ignore_eos=True,
                trace_out=str(routes), trace_format="bin",
                observation=dict(
                    path=str(obs), live=str(root), batch="a" * 32,
                    bytes=1 << 30, reserve=1 << 30,
                    window=dict(slot=0, start=first, stop=end, layer=-1),
                ),
            )
            tokens = r["generated_tokens"]
            status = r["observation"]
            check(
                r["pos_start"] == start and r["pos_end"] == end
                and len(tokens) == count and not status["error"]
                and status["layers"] == [end - start] * 43
                and status["predictions"] == count
                and status["bytes"] == obs.stat().st_size,
                "incomplete KV qualification",
            )
            check_frames(obs, 0, start, end, tokens)
            data = split_packets(routes.read_bytes(), {0: (start, end)})[0]
            ids = [row[-1] for row in PACKET.iter_unpack(data)]
            for pos, experts in enumerate(ids, start):
                frame = FRAME.unpack((root / f"0-{pos}.frame").read_bytes())
                check(frame[:4] == (b"a" * 32, 0, pos, experts), "live trace mismatch")
            return tokens, ids

        try:
            reference, routes_all = run(0, prompt, 6)
            left, routes_left = run(0, prompt, 3)
            right, routes_right = run(len(routes_left), left[-1:], 3)
            check(left + right == reference, "KV continuation changed sampled tokens")
            check(routes_left + routes_right == routes_all, "KV continuation changed routes")
        finally:
            rpc(cmd="clear_seq", seq_id=-1)
    return dict(
        tokens_equal=True, routes_equal=True, capture="full",
        cached_tokens=len(routes_left), positions=len(routes_all),
        tested_predictions=len(reference), engine=engine, model=SHA,
    )


def probe(daemon, model, root, enabled, archive=False):
    cmd = [str(daemon.resolve()), "-m", str(model), "--no-mmap", "--kv-type", "f32"]
    if enabled:
        cmd.append("--observe")
    routes = root / "forward.routes"
    obs = root / "forward.obs"
    times = []
    samples = []
    with subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "OUTPOST_LIVE": "0"},
    ) as proc:

        def rpc(**request):
            print(json.dumps(request), file=proc.stdin, flush=True)
            reply = json.loads(proc.stdout.readline())
            check(reply.get("ok"), reply.get("error", "daemon failed"))
            return reply

        try:
            banner = json.loads(proc.stdout.readline())
            check(
                banner["status"] == "ready" and banner["observation"] == int(enabled),
                "bad banner",
            )
            rpc(cmd="set_tracing", enabled=True)
            sessions = [
                {
                    "seq_id": i,
                    "clear_seq": True,
                    "prompt_tokens": [0, 17 + i, 10, 18, 28],
                    "max_new_tokens": 5,
                    "ignore_eos": True,
                }
                for i in range(4)
            ]
            q = {
                "cmd": "generate_concurrent",
                "sessions": sessions,
                "trace_out": str(routes),
            }
            if enabled:
                q["observation"] = {
                    "path": str(obs),
                    "live": str(root),
                    "batch": "b" * 32,
                    "bytes": 1 << 30,
                    "reserve": 1 << 30,
                    "window": {"slot": 0, "start": 4, "stop": 5, "layer": 42},
                }
                if not archive:
                    q["observation"] = {"live": str(root), "batch": "b" * 32}
                    q["scores_out"] = str(root / "scores.bin")
            for trial in range(4):
                start = time.monotonic()
                r = rpc(**q)
                elapsed = time.monotonic() - start
                if trial:
                    times.append(elapsed)
                rows = {
                    (s, p): ids
                    for s, p, _, _, _, ids in PACKET.iter_unpack(routes.read_bytes())
                }
                tokens = {s["seq_id"]: s["generated_tokens"] for s in r["sessions"]}
                check(
                    len(rows) == 36
                    and len(tokens) == 4
                    and all(len(t) == 5 for t in tokens.values()),
                    "probe size",
                )
                samples.append((rows, tokens))
                if enabled:
                    status = r["observation"]
                    check(
                        not status["error"]
                        and status["layers"] == [36] * 43
                        and status["predictions"] == 20
                        and status["bytes"] == (obs.stat().st_size if archive else 0),
                        str(status),
                    )
                    for (s, p), ids in rows.items():
                        batch, seq, pos, live_ids, *_ = FRAME.unpack(
                            (root / f"{s}-{p}.frame").read_bytes()
                        )
                        check(
                            (batch, seq, pos, live_ids) == (b"b" * 32, s, p, ids),
                            "live route mismatch",
                        )
                    if not archive:
                        check(
                            (root / "scores.bin").stat().st_size == 36 * 40 * 256 * 4,
                            "score count",
                        )
                        continue
                    expected = {
                        (kind, s, p, l)
                        for s, p in rows
                        for l in range(43)
                        for kind in (1, 5, 6)
                    }
                    expected.update((2, s, p, -1) for s, p in rows if p >= 4)
                    expected.update({(3, 0, 4, 42), (4, 0, 4, -1)})
                    for k, s, p, l, data in frames(obs):
                        expected.remove((k, s, p, l))
                        if k == 2:
                            check(
                                json.loads(data)["selected"] == tokens[s][p - 4],
                                "predictor mismatch",
                            )
                        if k == 1 and l >= 3:
                            scores = layer_stats(l, data)["scores"]
                            chosen = set(rows[s, p][6 * l : 6 * l + 6])
                            check(
                                len(chosen) == 6
                                and min(scores[i] for i in chosen)
                                >= max(
                                    x for i, x in enumerate(scores) if i not in chosen
                                ),
                                "router/packet mismatch",
                            )
                    check(not expected, "missing observation rows")
            rpc(cmd="quit")
            check(proc.wait(timeout=30) == 0, "daemon exit")
        finally:
            if proc.poll() is None:
                proc.kill()
    return samples, statistics.median(times)


def compare(daemon, model, backend_defaults=False):
    """Run after the caller validates the GGUF against SHA."""
    flags = ("GGML_CUDA_DISABLE_FUSION", "GGML_CUDA_DISABLE_GRAPHS")
    for key in flags:
        if backend_defaults:
            os.environ.pop(key, None)
        else:
            os.environ[key] = "1"
    with tempfile.TemporaryDirectory() as tmp:
        ref, a = probe(daemon, model, Path(tmp), False)
        observed, b = probe(daemon, model, Path(tmp), True)
        archived, c = probe(daemon, model, Path(tmp), True, True)
        result = {
            "cuda_flags": {k: os.environ.get(k) for k in flags},
            "archive_s": c,
            "archive_ratio": c / a,
            "engine": digest(daemon),
            "model": SHA,
            "tokens_equal": all(x[1] == ref[0][1] for x in ref + observed + archived),
            "routes_equal": all(x[0] == ref[0][0] for x in ref + observed + archived),
            "baseline_s": a,
            "observed_s": b,
            "elapsed_ratio": b / a,
        }
        check(
            result["tokens_equal"] and result["routes_equal"],
            "diagnostic changed trajectory",
        )
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("daemon", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--backend-defaults",
        action="store_true",
        help="diagnose the backend defaults instead of the archive configuration",
    )
    args = parser.parse_args()
    check(digest(args.model) == SHA, "unexpected GGUF")
    print(json.dumps(compare(args.daemon, args.model, args.backend_defaults), indent=2))


if __name__ == "__main__":
    main()
