"""Run fresh agent sessions. The controller alone holds the GSM8K answer key."""

import hashlib
import json
import re
import secrets
import time
from pathlib import Path
from urllib.request import urlopen

from common import SHA, check, engine_sha, save

REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
URL = f"https://raw.githubusercontent.com/openai/grade-school-math/{REVISION}/grade_school_math/data/test.jsonl"
DIGEST = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
NUMBER = re.compile(
    r"(?:####[ \t]*)?([+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+))(?:\.0+)?"
)
INSTRUCTIONS = """Solve the following math problem. Use the local Python tool to check your arithmetic with print(integer_expression). Use only integer arithmetic with +, -, *, // and %. Do not look up the question. End your answer with a separate line containing #### followed by the final integer without units.

"""


def number(answer):
    lines = answer.strip().splitlines()
    if (
        lines
        and len(lines[-1]) <= 128
        and (match := NUMBER.fullmatch(lines[-1].strip()))
    ):
        return int(match[1].replace(",", ""))
    return None


def dataset(path):
    if path:
        raw = Path(path).read_bytes()
    else:
        with urlopen(URL, timeout=45) as f:
            raw = f.read(4 * 1024**2)
    check(hashlib.sha256(raw).hexdigest() == DIGEST, "unexpected GSM8K test split")
    rows = [json.loads(line) for line in raw.splitlines()]
    check(
        len(rows) == 1319 and all(number(r["answer"]) is not None for r in rows),
        "bad GSM8K data",
    )
    return rows


def options(parser):
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--file", type=Path, help="local copy of the pinned test.jsonl")


def run(args, root, ask):
    check(
        0 <= args.offset < 1319 and 0 < args.count <= 1319 - args.offset,
        "invalid test range",
    )
    rows = dataset(args.file)
    tag = "gsm-" + secrets.token_hex(6)
    folder = root / "experiments" / tag
    folder.mkdir(mode=0o700, parents=True)
    results = []
    run = {
        "dataset": URL,
        "sha256": DIGEST,
        "model": SHA,
        "engine": engine_sha(),
        "offset": args.offset,
        "requested": args.count,
        "results": results,
    }
    save(folder / "pilot.json", run)
    print("Private results", folder, flush=True)
    for i in range(args.offset, args.offset + args.count):
        check(
            not any((root / f).exists() for f in ("stop", "released")), "lease stopping"
        )
        row = rows[i]
        session = f"{tag}-{i}"
        print(f"GSM8K test[{i}]  {row['question']}", flush=True)
        start = time.monotonic()
        # Leave answer key, gold derivation and task index out of the model input.
        reply = ask(
            {
                "action": "ask",
                "session": session,
                "prompt": INSTRUCTIONS + row["question"],
            }
        )
        value = number(reply.get("answer", ""))
        expected = number(row["answer"])
        turns = reply.get("turns", [])
        gids = [t.get("route_id") for t in turns]
        ok = reply.get("ok", False)
        status = (
            "error"
            if not ok
            else "unparsed"
            if value is None
            else "correct"
            if value == expected
            else "wrong"
        )
        result = {
            "index": i,
            "session": session,
            "expected": expected,
            "predicted": value,
            "status": status,
            "tool_calls": reply.get("calls"),
            "tool_errors": reply.get("errors"),
            "verified": reply.get("verified"),
            "generations": gids,
            "traced": bool(gids) and all(gids),
            "tokens": sum(t["samples"] for t in turns) if turns else None,
            "elapsed_s": round(time.monotonic() - start, 2),
        }
        results.append(result)
        run["correct"] = sum(r["status"] == "correct" for r in results)
        save(folder / "pilot.json", run)
        print(json.dumps(result), flush=True)
        print(f"Exact final numbers {run['correct']}/{len(results)}", flush=True)
    return run
