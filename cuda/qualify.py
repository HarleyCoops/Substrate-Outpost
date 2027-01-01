"""Sequential Blackwell probe for output parity, coverage and diagnostic overhead."""

import argparse
import json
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


def probe(daemon, model, root, enabled):
    cmd = [str(daemon.resolve()), "-m", str(model), "--no-mmap", "--kv-type", "f32"]
    if enabled:
        cmd.append("--observe")
    routes = root / "forward.routes"
    obs = root / "forward.obs"
    times = []
    samples = []
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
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
                    "bytes": 1 << 30,
                    "reserve": 1 << 30,
                    "window": {"slot": 0, "start": 4, "stop": 5, "layer": 42},
                }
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
                        and status["bytes"] == obs.stat().st_size,
                        str(status),
                    )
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("daemon", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    check(digest(args.model) == SHA, "unexpected GGUF")
    with tempfile.TemporaryDirectory() as tmp:
        ref, a = probe(args.daemon, args.model, Path(tmp), False)
        observed, b = probe(args.daemon, args.model, Path(tmp), True)
        result = {
            "engine": digest(args.daemon),
            "model": SHA,
            "tokens_equal": all(x[1] == ref[0][1] for x in ref + observed),
            "routes_equal": all(x[0] == ref[0][0] for x in ref + observed),
            "baseline_s": a,
            "observed_s": b,
            "elapsed_ratio": b / a,
        }
        print(json.dumps(result, indent=2))
        check(
            result["tokens_equal"] and result["routes_equal"],
            "diagnostic changed trajectory",
        )


if __name__ == "__main__":
    main()
