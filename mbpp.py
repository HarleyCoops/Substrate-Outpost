"""One native Prime Agent workspace per MBPP task. Keep grading on the controller."""

import json
import os
import time
from pathlib import Path

import controller as c
from common import check, save

MBPP = "google-research-datasets/mbpp"
REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"


def prompt(problem):
    return f"""Solve this Python 3 programming task in your current working directory.
{problem["prompt"]}

Example and required interface:
{problem["test_list"][0]}

Use your local Python tool to write the complete, general solution to solution.py in the current directory and run the example. Use only the Python standard library. No network, dataset lookup, other sessions or hard-coded test answers. The external grader imports the file. Do not include tests or print statements in it. When written, respond briefly with the file name."""


def agent_turn(client, sid, root, task, session, number, message):
    attempt = task / str(number)
    attempt.mkdir(mode=0o700, parents=True, exist_ok=True)
    result = attempt / "agent.json"
    if result.exists():
        return json.loads(result.read_bytes())
    job = {
        "action": "ask",
        "session": session,
        "prompt": message,
        "thinking": "low",
        "subagent_effort": "off",
        "timeout": None,
    }
    ticket = attempt / "ticket.json"
    if (attempt / "started.json").exists():
        start = json.loads((attempt / "started.json").read_bytes())
        check(
            start["job"] == job and ticket.exists(),
            "unconfirmed submission, inspect before retrying",
        )
        started = start["started"]
    else:
        started = time.time()
        save(attempt / "started.json", {"started": started, "job": job})
    response = c.exchange(client, sid, root, job, wait_s=None, ticket=ticket)
    record = {
        "started": started,
        "elapsed": time.time() - started,
        "response": response,
    }
    save(result, record)
    return record


def grade(source, imports, assertion):
    """No network, home, controller files or credentials. One clean process per assertion."""
    import secrets
    import subprocess
    import tempfile

    nonce = secrets.token_hex(24)
    code = f"""import os,resource
resource.setrlimit(resource.RLIMIT_NPROC,(1,1))
write = os.write
student = {{}}
exec(compile({source!r},'solution.py','exec'), student)
exec({chr(10).join(imports)!r},student)
exec({assertion!r},student)
write(1, {nonce.encode()!r})
"""
    cmd = [
        "prlimit",
        "--cpu=2:2",
        "--as=268435456:268435456",
        "--fsize=65536:65536",
        "--nofile=64:64",
        "--core=0:0",
        "--",
        "bwrap",
        "--unshare-all",
        "--new-session",
        "--die-with-parent",
        "--clearenv",
        "--ro-bind",
        "/usr/lib",
        "/usr/lib",
        "--symlink",
        "usr/lib",
        "/lib",
        "--ro-bind",
        "/usr/bin/python3.13",
        "/usr/bin/python3.13",
        "--dev",
        "/dev",
        "--size",
        "4194304",
        "--tmpfs",
        "/tmp",
        "--chdir",
        "/tmp",
        "--cap-drop",
        "ALL",
        "/usr/bin/python3.13",
        "-ISB",
        "-",
    ]
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            proc = subprocess.run(
                cmd,
                input=code.encode(),
                check=False,
                stdout=out,
                stderr=err,
                timeout=5,
                env={"PATH": "/usr/bin:/bin"},
            )
        except subprocess.TimeoutExpired:
            return "Timeout"
        out.seek(0)
        if proc.returncode == 0 and out.read().endswith(nonce.encode()):
            return "pass"
        err.seek(0)
        last = err.read().decode(errors="replace").strip().splitlines()
        if last and last[0].startswith(("bwrap:", "prlimit:")):
            raise RuntimeError("grader isolation unavailable")
        kind = last[-1].partition(":")[0] if last else ""
        return (
            kind
            if kind.isidentifier() and kind.endswith("Error") and len(kind) < 48
            else "ExecutionError"
        )


def evaluate(client, sid, root, session, problem, task, number, record):
    folder = task / str(number)
    source = folder / "solution.py"
    if (folder / "grade.json").exists():
        return json.loads((folder / "grade.json").read_text())
    if not source.exists():
        try:
            file = Path(
                c.exchange(
                    client,
                    sid,
                    root,
                    {"action": "fetch", "session": session, "path": "solution.py"},
                    wait_s=90,
                )["local"]
            )
        except ValueError as e:
            if "missing or oversized file" not in str(e):
                raise
        else:
            if file.stat().st_size <= 65536:
                source.write_bytes(file.read_bytes())
    solution = source.read_bytes() if source.is_file() else None
    checks = [
        grade(solution, problem["test_imports"], t) if solution else "MissingSolution"
        for t in problem["test_list"]
    ]
    resp = record["response"]
    turns = resp["turns"]
    result = {
        "attempt": number,
        "checks": checks,
        "development_pass": all(x == "pass" for x in checks[:-1]),
        "heldout_pass": checks[-1] == "pass",
        "passed": all(x == "pass" for x in checks),
        "tokens": sum(t["samples"] for t in turns),
        "generations": [t.get("route_id") for t in turns],
        "elapsed_s": round(record["elapsed"], 3),
        "calls": resp["calls"],
        "tool_errors": resp["errors"],
        "harness_completed": resp["verified"],
        "lease": root.name,
        "session": session,
    }
    save(folder / "grade.json", result)
    return result


def prepare(base):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    for split, count, total in [("validation", 43, 129), ("test", 257, 776)]:
        path = hf_hub_download(
            MBPP,
            f"sanitized/{split}-00000-of-00001.parquet",
            repo_type="dataset",
            revision=REVISION,
        )
        rows = pq.read_table(
            path, columns=["task_id", "prompt", "test_imports", "test_list"]
        ).to_pylist()
        check(len(rows) == len({d["task_id"] for d in rows}) == count, "wrong split")
        check(sum(len(d["test_list"]) for d in rows) == total, "assertion count")
        save(base / (split + ".json"), rows)


def repair(problem, result):
    errors = [
        f"{issue}: {test}"
        for test, issue in zip(
            problem["test_list"][:-1], result["checks"][:-1], strict=True
        )
        if issue != "pass"
    ]
    check(errors, "no repair required")
    return (
        "The external development checks failed. Repair solution.py in place. "
        "Run the failing examples locally and keep the general interface. No network or external solutions. "
        "Respond briefly when finished.\n" + "\n".join(errors)
    )


def session_name(split, task):
    name = f"mbpp-{split[0]}-{int(task.name)}"
    restarts = len(list((task / "interrupted").glob("run-*")))
    return f"{name}-retry{restarts}" if restarts else name


def retry_timeouts(base, root, *, released=False):
    """Archive confirmed timeouts or unfinished work from a released lease."""
    from workspace import label

    for split in ("validation", "test"):
        for ticket_path in sorted((base / split).glob("*/*/ticket.json")):
            attempt = ticket_path.parent
            if attempt.name not in ("1", "2", "3"):
                continue
            task = attempt.parent
            marker = task / "incomplete.json"
            if (task / "result.json").exists() or (attempt / "grade.json").exists():
                continue
            ticket = json.loads(ticket_path.read_bytes())
            if ticket["job"]["session"] != session_name(split, task):
                continue
            ident = label(ticket["id"])
            if released:
                previous = root.parent / label(ticket["root"])
                if previous == root or not (previous / "released").is_file():
                    continue
                check(
                    (previous / "released").read_text().strip()
                    in {"TERMINATED", "ERROR", "TIMEOUT", "PREEMPTED"},
                    "unconfirmed lease release",
                )
            else:
                if ticket["root"] != root.name or not marker.exists():
                    continue
                path = root / "requests" / ident / "result.json"
                if not path.exists():
                    continue
                result = json.loads(path.read_bytes())
                if result.get("ok") is not False or not result.get(
                    "error", ""
                ).startswith("TimeoutExpired:"):
                    continue
            saved = task / "interrupted" / ("run-" + ident)
            saved.parent.mkdir(mode=0o700, exist_ok=True)
            attempt.rename(saved)
            if marker.exists():
                marker.rename(saved / "incomplete.json")
            print("Retry in fresh session", session_name(split, task), flush=True)


def task_run(base, root, sid, client, split, problem):
    from datetime import datetime

    deadline = datetime.fromisoformat(
        json.loads((root / "lease.json").read_text())["stop_utc"]
    ).timestamp()
    tid = problem["task_id"]
    task = base / split / str(tid)
    session = session_name(split, task)
    task.mkdir(mode=0o700, parents=True, exist_ok=True)
    attempts = []
    for n in range(1, 4):
        folder = task / str(n)
        if (folder / "grade.json").exists():
            result = json.loads((folder / "grade.json").read_text())
        else:
            if (
                time.time() + 900 >= deadline
                or (base / "pause").exists()
                or (root / "stop").exists()
            ):
                print("Paused at", split, tid, n)
                return False
            message = prompt(problem) if not attempts else repair(problem, attempts[-1])
            if attempts and (
                attempts[-1]["lease"] != root.name
                or attempts[-1].get("session", session) != session
            ):
                previous = task / str(n - 1) / "solution.py"
                message = (
                    prompt(problem)
                    + "\nPrevious candidate:\n"
                    + (
                        previous.read_text(errors="replace")
                        if previous.exists()
                        else "missing"
                    )
                    + "\n"
                    + message
                )
            print("Starting", split, tid, n, flush=True)
            record = agent_turn(client, sid, root, task, session, n, message)
            result = evaluate(client, sid, root, session, problem, task, n, record)
        attempts.append(result)
        if result["development_pass"]:
            break
    outcome = {
        "split": split,
        "task_id": tid,
        "session": session,
        "first_pass": attempts[0]["passed"],
        "final_pass": attempts[-1]["passed"],
        "repairs": len(attempts) - 1,
        "attempts": attempts,
    }
    save(task / "result.json", outcome)
    print(
        "Graded",
        split,
        tid,
        outcome["first_pass"],
        outcome["final_pass"],
        len(attempts),
        flush=True,
    )
    return True


def run(base, root, sid, client):
    check(grade(b"def f():return 1", [], "assert f()==1") == "pass", "grader broken")
    check(
        grade(b"def f():return 1", [], "assert f()==0") == "AssertionError",
        "grader accepts wrong result",
    )
    for split in ["validation", "test"]:
        for problem in json.loads((base / (split + ".json")).read_text()):
            task = base / split / str(problem["task_id"])
            if (task / "result.json").exists():
                continue
            for trial in range(3):
                try:
                    if not task_run(base, root, sid, client, split, problem):
                        return
                    break
                except Exception as exc:  # noqa: BLE001 - preserve independent tasks on transport or harness failure
                    print(
                        "Attempt interrupted",
                        split,
                        problem["task_id"],
                        type(exc).__name__,
                        flush=True,
                    )
                    if trial < 2 and not isinstance(exc, ValueError):
                        time.sleep(10)
                        continue
                    task.mkdir(exist_ok=True, parents=True)
                    save(
                        task / "incomplete.json",
                        {"error": type(exc).__name__, "time": time.time()},
                    )
                    break
    save(base / "sweep.json", {"ended": time.time()})


def main():
    import argparse
    import fcntl

    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument(
        "--retry-timeouts",
        action="store_true",
        help="archive and relaunch confirmed timed-out submissions in fresh workspaces",
    )
    parser.add_argument(
        "--resume-released",
        action="store_true",
        help="restart ungraded submissions only from a confirmed released lease",
    )
    args = parser.parse_args()
    args.base.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (args.base / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.prepare:
            prepare(args.base)
            return
        client = c.SandboxClient(c.APIClient())
        root, sid = c.active()
        c.check_lease(client, sid, c.NAME)
        check(
            json.loads((root / "status.json").read_text()).get("expert_routing")
            == "top6-43x6-v1",
            "need traced worker",
        )
        if args.resume_released:
            retry_timeouts(args.base, root, released=True)
        if args.retry_timeouts:
            retry_timeouts(args.base, root)
        run(args.base, root, sid, client)


if __name__ == "__main__":
    main()
