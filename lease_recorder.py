"""Tie one independent event collector to the rented worker's lifetime."""

import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from common import check, save

HERE = Path(__file__).resolve().parent
RESERVE = 180


def settings(profile):
    repo = os.environ.get("OUTPOST_TRACE_REPO", profile.get("trace_repo", ""))
    interval = profile.get("trace_interval", 90)
    check(
        type(interval) is int and 30 <= interval <= 600,
        "trace_interval must be 30..600 seconds",
    )
    check(isinstance(repo, str), "expected trace_repo string")
    mirror = profile.get("prime_traces", False)
    check(
        type(mirror) is bool and (not mirror or repo),
        "prime_traces requires trace_repo",
    )
    if repo:
        libraries = "import huggingface_hub, prime_sandboxes"
        if mirror:
            libraries += ", prime_traces, verifiers.v1.trace"
        interpreter = os.environ.get("OUTPOST_TRACE_PYTHON")
        venv = HERE / ".venv/bin/python"
        if interpreter or (
            venv.is_file()
            and subprocess.run(
                [str(venv), "-c", libraries],
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=45,
            ).returncode
            == 0
        ):
            cmd = [interpreter or str(venv)]
        else:
            # Use a persistent interpreter so the collector can restart offline.
            requirements = HERE / (
                "requirements-prime-traces.txt"
                if mirror
                else "requirements-recorder.txt"
            )
            key = hashlib.sha256(
                requirements.read_bytes()
                + (HERE / "requirements-recorder.txt").read_bytes()
                + (HERE / "requirements.txt").read_bytes()
            ).hexdigest()[:16]
            env = Path.home() / ".local/share/substrate-outpost" / ("collector-" + key)
            env.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            py = env / "bin/python"
            with (env.parent / "install.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not py.is_file():
                    subprocess.run(
                        ["uv", "venv", "--python", "3.13", str(env)],
                        check=True,
                        timeout=120,
                    )
                if not (env / "installed").exists():
                    subprocess.run(
                        [
                            "uv",
                            "pip",
                            "install",
                            "--python",
                            str(py),
                            "-r",
                            str(requirements),
                        ],
                        check=True,
                        timeout=180,
                    )
                    (env / "installed").touch()
            cmd = [str(py)]
    else:
        cmd = [sys.executable]
    cmd += ["-Bu", str(HERE / "lease_sync.py")]
    extra = ["--repo", repo] if repo else []
    if mirror:
        extra.append("--prime-traces")
    subprocess.run([*cmd, "check", *extra], check=True, timeout=120)
    print(
        "Automatic event capture, CUDA expert routing and final checkpoints enabled.",
        "Private dataset " + repo + (" and personal Prime Traces" if mirror else "")
        if repo
        else "Local only. Set trace_repo for private Hub sync.",
        flush=True,
    )
    return [*cmd, "follow", "--interval", str(interval), *extra]


def status(root):
    path = root / "collector.json"
    if path.exists():
        result = json.loads(path.read_bytes())
        with (root / "collector.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                result["active"] = True
            else:
                result["active"] = False
        return result
    return {"status": "waiting"}


class Recorder:
    def __init__(self, cmd, root, worker, finish):
        self.cmd = [*cmd, "--root", str(root.resolve()), "--worker", worker]
        self.root = root
        self.finish = finish
        self.proc = None
        self.last_start = 0

    def __enter__(self):
        return self

    def start(self):
        if self.proc is not None:
            if self.proc.poll() is None or time.monotonic() - self.last_start < 30:
                return
            print("Restarting collector for this lease", flush=True)
        self.last_start = time.monotonic()
        with (self.root / "collector.log").open("ab") as log:
            self.proc = subprocess.Popen(
                self.cmd,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        (self.root / "collector.pid").write_text(str(self.proc.pid) + "\n")

    def __exit__(self, *exc):
        if self.proc is None:
            return
        try:
            (self.root / "finish").touch()
            if (
                self.proc.poll() is not None
                and status(self.root).get("status") != "finished"
            ):
                self.proc = None
                self.start()
            seconds = max(1, min(RESERVE, self.finish - time.time() - 3))
            self.proc.wait(timeout=seconds)
            result = status(self.root)
            if result["status"] not in {"finished", "incomplete"}:
                result.update(status="incomplete", collector_exit=self.proc.returncode)
                save(self.root / "collector.json", result)
            print("Final collection", result, flush=True)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)
            save(
                self.root / "collector.json",
                dict(status(self.root), status="incomplete", timeout=True),
            )
            print("Final collection timed out. Check collector.log.", flush=True)
        except (OSError, ValueError, subprocess.SubprocessError) as err:
            print("Final collection failed", type(err).__name__, flush=True)


def terminate(signum, frame):
    raise SystemExit(128 + signum)


def handle_shutdown():
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, terminate)
