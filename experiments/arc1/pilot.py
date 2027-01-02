"""One first answer on each of the first three public ARC-AGI-1 training tasks."""

import argparse
import fcntl
import hashlib
import json
import os
import secrets
import sys
import time
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from common import check, save
from harness import DEFAULT_DEPTH, DEPTHS

REV = "399030444e0ab0cc8b4e199870fb20b863846f34"
URL = f"https://raw.githubusercontent.com/fchollet/ARC-AGI/{REV}/data/training/"
TASKS = {
    "007bbfb7": "11ca5ce82ff2bf9ee978dd9b52c07b060b44ddb98ceee0deaf462bb09599e3a5",
    "00d62c1b": "af6a4a252abfeab5982f19cc4f5f649da37516c633fca5a9b0ffc4ab9c9aab7e",
    "017c7c7b": "d626ec83850d920e98cab6e9da9a0de6af02c90f68091169e7016305e77d9e4b",
}
INSTRUCTIONS = """Infer a single transformation from the example input and output grids and apply it to the test input. Each digit 0 through 9 is a color. Preserve leading zeros. Infer the output size from the rule. Give your best answer even if uncertain.

Return only the output grid, with one row of digits per line. Do not add spaces, labels, code fences or explanations."""


def load(directory=None):
    for name, expected in TASKS.items():
        if directory is None:
            with urlopen(URL + name + ".json", timeout=30) as response:
                raw = response.read(100000)
        else:
            raw = (directory / (name + ".json")).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == expected, "wrong ARC input")
        task = json.loads(raw)
        (test,) = task["test"]
        yield name, prompt(task["train"], test["input"]), test["output"]


def grid(rows):
    return "\n".join("".join(map(str, row)) for row in rows)


def prompt(train, test_input):
    examples = [
        "Input\n" + grid(pair["input"]) + "\nOutput\n" + grid(pair["output"])
        for pair in train
    ]
    return "\n\n".join([INSTRUCTIONS, *examples, "Test input\n" + grid(test_input)])


def parse(text):
    rows = text.strip().splitlines()
    if not 1 <= len(rows) <= 30 or not 1 <= len(rows[0]) <= 30:
        return None
    if any(
        len(row) != len(rows[0]) or not row.isascii() or not row.isdecimal()
        for row in rows
    ):
        return None
    return [[int(cell) for cell in row] for row in rows]


def score(receipt, target):
    answer = receipt.get("answer", "") if receipt.get("ok") else ""
    predicted = parse(answer)
    return {
        "answered": bool(answer.strip()),
        "grid": predicted is not None,
        "correct": predicted == target,
        "status": (
            "budget_exhausted"
            if receipt.get("budget_exhausted")
            else "error"
            if not receipt.get("ok")
            else "empty"
            if not answer.strip()
            else "invalid_grid"
            if predicted is None
            else "correct"
            if predicted == target
            else "wrong"
        ),
    }


def run(rows, root, ask, limit, *, depth=DEFAULT_DEPTH, request_budget=False):
    check(depth in DEPTHS, "unknown depth")
    tag = "arc1-" + secrets.token_hex(6)
    folder = root / "experiments" / tag
    folder.mkdir(mode=0o700, parents=True)
    results = []
    report = {
        "revision": REV,
        "split": "training",
        "max_tokens": limit,
        "depth": depth,
        "reasoning_depth": DEPTHS[depth],
        "request_budget": request_budget,
        "results": results,
    }
    save(folder / "pilot.json", report)
    for i, (name, text, gold) in enumerate(rows):
        check(
            not any((root / f).exists() for f in ("stop", "released")), "lease stopping"
        )
        start = time.monotonic()
        req = {
            "action": "ask",
            "session": f"{tag}-{i}",
            "prompt": text,
            "max_tokens": limit,
            "depth": depth,
            "request_budget": request_budget,
        }
        print(f"Starting ARC training task {name}", flush=True)
        reply = ask(req)
        # Each job gets only the demonstrations, test input and rendering instructions.
        save(folder / f"receipt-{i}.json", reply)
        turns = reply.get("turns", [])
        check(
            all(t.get("reasoning_depth") == DEPTHS[depth] for t in turns),
            "worker did not confirm requested depth",
        )
        predictions = sum(t["samples"] for t in turns) if turns else None
        if request_budget and predictions is not None:
            check(predictions <= limit, "worker exceeded request budget")
        outcome = score(reply, gold)
        # A retry or a tool call gets another per-turn ceiling. Count all
        # samples across the agent request before claiming a within-budget reply.
        prefilled = any(t["answer_prefilled"] for t in turns) if turns else None
        row = {
            "task": name,
            **outcome,
            "tool_calls": reply.get("calls"),
            "predictions": predictions,
            "answer_prefilled": prefilled,
            "unassisted_in_budget": (
                outcome["answered"] and predictions is not None
                and predictions <= limit and not prefilled
            ),
            "elapsed_s": round(time.monotonic() - start, 2),
            "generations": [t.get("route_id") for t in turns],
        }
        results.append(row)
        save(folder / "pilot.json", report)
        print(name, row["status"], row["predictions"], row["elapsed_s"], flush=True)
    return report


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, help="local copy of data/training")
    p.add_argument(
        "--submit", action="store_true", help="use the existing full-capture worker"
    )
    p.add_argument("--max-tokens", type=int, choices=(1536, 3072), default=3072)
    p.add_argument("--depth", choices=tuple(DEPTHS), default=DEFAULT_DEPTH)
    p.add_argument(
        "--request-budget", action="store_true",
        help="share the sample ceiling across all model turns for each puzzle",
    )
    p.add_argument("--task", choices=tuple(TASKS), help="run just this training task")
    args = p.parse_args()
    rows = list(load(args.directory))
    if args.task:
        rows = [row for row in rows if row[0] == args.task]
    if not args.submit:
        for name, text, _ in rows:
            print(name, len(text), "prompt characters")
        print("Inputs verified. No job submitted.")
        return
    import controller as c

    root, sid = c.active()
    state = json.loads((root / "status.json").read_bytes())
    check(
        state.get("capture_mode") == "full" and state.get("vector_archive"),
        "full capture required",
    )
    check(
        args.max_tokens in state.get("generation_limits", []),
        "worker lacks requested token support",
    )
    check(
        state.get("reasoning_depths", {}).get(args.depth) == DEPTHS[args.depth],
        "worker lacks requested reasoning depth",
    )
    check(not args.request_budget or state.get("request_budget"), "worker lacks request budget")
    client = c.SandboxClient(c.APIClient())
    c.check_lease(client, sid, c.worker_name())
    with (root / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        run(
            rows,
            root,
            lambda job: c.exchange(client, sid, root, job, interactive=True),
            args.max_tokens,
            depth=args.depth,
            request_budget=args.request_budget,
        )


if __name__ == "__main__":
    main()
