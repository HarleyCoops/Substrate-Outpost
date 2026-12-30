"""Run short, deterministic checks against a local INTELLECT-4 daemon."""

import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path

RECORD = struct.Struct("<iiiiQ258s6x")


def check(ok, what):
    if not ok:
        raise RuntimeError(what)


def exercise(proc, temp):
    def read():
        line = proc.stdout.readline()
        check(line, "daemon stopped, inspect stderr")
        return json.loads(line)

    def rpc(cmd, **fields):
        print(json.dumps(dict(cmd=cmd, **fields)), file=proc.stdin, flush=True)
        resp = read()
        check(resp.get("ok"), f"{cmd} failed {resp.get('error')}")
        return resp

    check(read().get("status") == "ready", "bad banner")
    rpc("set_tracing", enabled=False)
    rpc("clear_seq", seq_id=-1)
    prompts = [
        {
            "seq_id": i,
            "pos_start": 0,
            "clear_seq": True,
            "prompt_tokens": [0, 17 + i, 10, 18, 28],
            "max_new_tokens": 3,
            "ignore_eos": True,
        }
        for i in range(4)
    ]
    single = rpc("generate", **prompts[0], trace_out="", trace_format="bin")
    first = single["generated_tokens"]
    check(len(first) == 3 and single["pos_end"] == 7, "single sequence")
    print("single", first, flush=True)
    rpc("clear_seq", seq_id=-1)
    group = rpc(
        "generate_concurrent", sessions=prompts, trace_out="", trace_format="bin"
    )
    rows = sorted(group["sessions"], key=lambda s: s["seq_id"])
    check(
        [s["seq_id"] for s in rows] == list(range(4))
        and all(len(s["generated_tokens"]) == 3 and s["pos_end"] == 7 for s in rows),
        "four sequences",
    )
    print("concurrent", [s["generated_tokens"] for s in rows], flush=True)
    rpc("clear_seq", seq_id=-1)
    rpc("set_tracing", enabled=True)
    trace = temp / "routes.bin"
    scores = temp / "scores.bin"
    tokens = prompts[0]["prompt_tokens"]
    r = rpc(
        "replay_positions",
        tokens=tokens,
        seq_id=0,
        pos_start=0,
        clear_seq=True,
        chunk_size=len(tokens),
        all_logits_argmax=True,
        trace_out=str(trace),
        trace_format="bin",
        scores_out=str(scores),
    )
    check(len(r["argmax_per_pos"]) == len(tokens), "replay logits")
    records = list(RECORD.iter_unpack(trace.read_bytes()))
    check(len(records) == len(tokens), "route count")
    for i, (seq, pos, n, offset, _, ids) in enumerate(records):
        check((seq, pos, n, offset) == (0, i, len(tokens), i), "route metadata")
    check(scores.stat().st_size == len(tokens) * 40 * 256 * 4, "score count")
    print("replay", r["argmax_per_pos"])
    print(
        "route IDs SHA256",
        hashlib.sha256(b"".join(row[-1] for row in records)).hexdigest(),
    )
    print("router scores SHA256", hashlib.sha256(scores.read_bytes()).hexdigest())
    rpc("clear_seq", seq_id=-1)
    # BOS + "The Wow! signal was first detected on" with the pinned tokenizer.
    prompt = [0, 671, 84788, 3, 6323, 515, 1257, 15756, 377]
    wow = temp / "wow.bin"
    result = rpc(
        "generate",
        seq_id=0,
        pos_start=0,
        clear_seq=True,
        prompt_tokens=prompt,
        max_new_tokens=12,
        ignore_eos=True,
        trace_out=str(wow),
        trace_format="bin",
    )
    records = list(RECORD.iter_unpack(wow.read_bytes()))
    check(len(result["generated_tokens"]) == 12 and len(records) == 20, "Wow! trace")
    check([r[1] for r in records] == list(range(20)), "Wow! positions")
    print("Wow! continuation", result["generated_tokens"])
    print(
        "Wow! route IDs SHA256",
        hashlib.sha256(b"".join(r[-1] for r in records)).hexdigest(),
    )
    # Position 8 predicts the first continuation token. Position 10 predicts
    # the third, the day of the month in the recorded Blackwell run.
    print("Third predicted token", result["generated_tokens"][2])
    print("Position 10, layer 42", list(records[10][-1][-6:]))
    rpc("quit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("daemon", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--partial",
        type=int,
        metavar="N",
        help="mmap weights and offload N layers for diagnostics",
    )
    args = parser.parse_args()
    cmd = [
        str(args.daemon.resolve()),
        "-m",
        str(args.model),
        "--kv-type",
        "f32",
        "--n-seq-max",
        "4",
    ]
    if args.partial is None:
        cmd.extend(
            [
                "-ngl",
                "999",
                "--no-mmap",
                "-c",
                "32768",
                "-b",
                "512",
                "-ub",
                "512",
                "-t",
                "8",
            ]
        )
    else:
        cmd.extend(f"--mmap -ngl {args.partial} -c 2048 -b 64 -ub 64 -t 4".split())
    with (
        tempfile.TemporaryDirectory() as tmp,
        subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as proc,
    ):
        try:
            exercise(proc, Path(tmp))
            check(proc.wait(timeout=30) == 0, "daemon exit")
        finally:
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    main()
