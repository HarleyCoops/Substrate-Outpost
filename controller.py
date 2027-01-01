"""Control Outpost through the Prime sandbox gateway. No public model listener."""

import argparse
import contextlib
import fcntl
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from prime_sandboxes import (
    APIClient,
    APIError,
    CreateSandboxRequest,
    SandboxClient,
    SandboxError,
    SandboxFileNotFoundError,
    SandboxNotRunningError,
)
from prime_sandboxes.models import VolumeMount

import gsm8k
import lease_recorder
import observability
import observation_volumes
import watch
from bundle import pack
from common import check, digest, engine_sha, save
from outpost_tools import HOSTS
from outpost_tools import PROFILE as TOOL_PROFILE
from workspace import label

REMOTE = "/workspace/outpost"
DEFAULT_WORKER = "substrate-outpost"
WORKERS = (DEFAULT_WORKER, "substrate-outpost-yolo")
WORKER_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,62}")
CHAT_LINK = f"ln -sT {REMOTE}/chat.py /usr/local/bin/outpost"
GPU = "RTX_PRO_6000B_96GB"
STATE = Path(
    os.environ.get("OUTPOST_STATE", Path.home() / ".local/state/substrate-outpost")
)
PROFILE = Path(
    os.environ.get(
        "OUTPOST_PROFILE", Path.home() / ".config/substrate-outpost/profile.json"
    )
)
RUN = 'export PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4; ./pa/python/bin/python3.12 -SBu engine.py'


def checked_worker(name):
    check(isinstance(name, str) and WORKER_NAME.fullmatch(name), "invalid worker name")
    return name


def worker_name(profile=None):
    name = os.environ.get("OUTPOST_WORKER")
    if not name and profile is None:
        try:
            loaded = json.loads(PROFILE.read_bytes())
        except (OSError, ValueError):
            loaded = None
        if isinstance(loaded, dict):
            profile = loaded
    if not name and profile:
        name = profile.get("worker")
    return checked_worker(name or DEFAULT_WORKER)


def request(profile):
    cfg = observability.config(profile)
    writable = (
        []
        if not cfg or "volumes" not in cfg
        else [
            VolumeMount(name=n, mount_path=str(path), read_only=False)
            for n, path in zip(cfg["volumes"], observability.MOUNTS, strict=True)
        ]
    )
    return CreateSandboxRequest(
        name=worker_name(profile),
        docker_image="nvidia/cuda:12.8.1-devel-ubuntu24.04",
        cpu_cores=8,
        memory_gb=48,
        disk_size_gb=(cfg or {}).get("disk_gib", 110),
        gpu_type="RTX_PRO_6000",
        gpu_count=1,
        spot=True,
        timeout_minutes=300,
        # Prime represents unrestricted egress as an empty denylist.
        network_denylist=[],
        volumes=[
            VolumeMount(name=profile["weights"], mount_path="/weights", read_only=True),
            VolumeMount(name=profile["engine"], mount_path="/traces", read_only=True),
            *writable,
        ],
    )


def active():
    root = STATE / label((STATE / "current").read_text().strip())
    return root, label((root / "sandbox.id").read_text().strip())


def release(client, sid, out):
    for i in range(24):
        try:
            if i % 6 == 0:
                try:
                    client.delete(sid)
                except (APIError, SandboxError, OSError, RuntimeError, ValueError) as e:
                    print("delete:", type(e).__name__, flush=True)
            state = client.get(sid).status.upper()
            if state in ("TERMINATED", "ERROR", "TIMEOUT", "PREEMPTED"):
                (out / "released").write_text(state + "\n")
                print("Final status:", state, flush=True)
                return
        except (APIError, SandboxError, OSError, RuntimeError, ValueError) as e:
            print("release status:", type(e).__name__, flush=True)
        time.sleep(3)
    raise RuntimeError("check this sandbox manually: " + sid)


@contextlib.contextmanager
def lease(client, out, req):
    sid = client.create(req).id
    try:
        (out / "sandbox.id").write_text(sid + "\n")
        yield sid
    finally:
        release(client, sid, out)


def repository(slug, commit, dest):
    """Clone a pinned public HEAD in isolation, retaining tracked files only."""
    check(
        re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,38}/[a-zA-Z0-9][a-zA-Z0-9._-]{0,99}", slug
        )
        and re.fullmatch("[a-f0-9]{40}", commit),
        "expected owner/repo and full commit",
    )
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        clone = home / "source"
        env = {
            "HOME": tmp,
            "PATH": "/usr/bin:/bin",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_ALLOW_PROTOCOL": "https",
        }
        # Keep the controller's HTTPS route, without inheriting Git helpers,
        # extra headers or tokens. Only the tracked snapshot goes to the GPU.
        for key in ("HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
            for name in (key, key.lower()):
                if name in os.environ:
                    env[name] = os.environ[name]
        ca = os.environ.get("GIT_SSL_CAINFO") or os.environ.get("SSL_CERT_FILE")
        if ca:
            env["GIT_SSL_CAINFO"] = ca

        def git(*argv):
            return subprocess.check_output(
                ["git", *argv], env=env, cwd=home, timeout=300
            )

        git(
            "clone",
            "-q",
            "--depth=1",
            "--no-tags",
            "--no-checkout",
            "https://github.com/" + slug + ".git",
            str(clone),
        )
        check(
            git("-C", str(clone), "rev-parse", "HEAD").decode().strip() == commit,
            "HEAD moved",
        )
        git(
            "-C",
            str(clone),
            "archive",
            "--format=tar.gz",
            "--output",
            str(dest.resolve()),
            commit,
        )


def cli(argv=None, *, live=False):
    parser = argparse.ArgumentParser(
        prog="outpost-live" if live else "outpost",
        description="Connect to one running personal Outpost." if live else __doc__,
    )
    subs = parser.add_subparsers(dest="cmd")
    parser.set_defaults(cmd="status")
    if live:
        parser.add_argument("--worker", default=worker_name())
        subs.add_parser(
            "install-chat", help="install the SSH chat client on this worker"
        )
    else:
        start = subs.add_parser(
            "start", help="preflight only without explicit paid option"
        )
        start.add_argument(
            "--rent-five-hours",
            action="store_true",
            help="BILLABLE one spot GPU, maximum 300 minutes",
        )
        subs.add_parser("stop")
        subs.add_parser("network").add_argument(
            "profile", choices=("off", TOOL_PROFILE)
        )
    subs.add_parser("status")
    gsm8k.options(
        subs.add_parser("gsm8k", help="grade a fresh agent session per test question")
    )
    watch.options(
        subs.add_parser("watch", help="watch the resident model by slot and layer")
    )
    for name in ("sync", "ask", "chat", "clone", "restore", "fetch"):
        p = subs.add_parser(name)
        p.add_argument("session", type=label)
        if name == "ask":
            p.add_argument("prompt", help="use - for stdin")
        if name in ("ask", "chat"):
            p.add_argument("--tools", choices=[TOOL_PROFILE])
        if name == "clone":
            p.add_argument("repo")
            p.add_argument("commit")
        if name in ("restore", "fetch"):
            p.add_argument("path")
    return parser.parse_args(argv)


def command(client, sid, cmd, timeout=90):
    response = client.execute_command(sid, cmd, timeout=timeout)
    check(response.exit_code == 0, "sandbox command failed: " + response.stderr[-650:])
    return response.stdout.strip()


def setup(client, sid, out):
    state = client.get(sid)
    check(
        state.gpu_count == 1
        and state.gpu_type in (GPU, "RTX_PRO_6000")
        and state.timeout_minutes == 300,
        "wrong allocation",
    )
    print("GPU allocation", state.gpu_type, state.status, flush=True)
    command(client, sid, f"umask 077; mkdir -p {REMOTE}")
    archive = out / "box.tgz"
    with archive.open("rb") as f:
        i = 0
        while chunk := f.read(8 * 1024**2):
            local = out / f"pkg{i:03}"
            local.write_bytes(chunk)
            client.upload_file(sid, REMOTE + "/" + local.name, str(local), timeout=110)
            local.unlink()
            i += 1
    cmd = f'cd {REMOTE} && umask 077 && cat pkg??? > box.tgz && echo "{digest(archive)}  box.tgz" | sha256sum -c - && tar xzf box.tgz && ./pa/prime-agent --version && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv && stat -Lc %s /weights/final/intellect-4-i4-iq1s-q8.gguf'
    print(command(client, sid, cmd), flush=True)
    command(client, sid, f"{CHAT_LINK} && /usr/local/bin/outpost chat --help")


def check_lease(client, sid, worker=DEFAULT_WORKER):
    state = client.get(sid)
    check(
        checked_worker(worker) == worker
        and state.name == worker
        and state.status.upper() == "RUNNING"
        and state.gpu_count == 1
        and state.gpu_type in ("RTX_PRO_6000", GPU)
        and state.timeout_minutes == 300,
        "expected a running 300-minute Outpost with one RTX PRO 6000",
    )
    return state


def network(client, sid, profile):
    hosts = [] if profile == "off" else HOSTS
    check(profile in ("off", TOOL_PROFILE), "unknown egress profile")
    status = client.set_network(sid, allow=hosts)
    for _ in range(30):
        if status.applied:
            check(
                sorted(status.policy.allowlist) == sorted(hosts),
                "unexpected network policy",
            )
            return hosts
        time.sleep(1)
        status = client.get_network(sid)
    raise TimeoutError("network policy not confirmed")


def deadline(start):
    return start + 300 * 60


def upload(client, sid, file, remote):
    check(file.stat().st_size <= 1024**3, "transfer too large")
    parts = []
    with tempfile.TemporaryDirectory() as td, file.open("rb") as stream:
        while chunk := stream.read(8 * 1024**2):
            part = Path(td) / str(len(parts))
            part.write_bytes(chunk)
            name = remote + ".part" + part.name
            client.upload_file(sid, name, str(part), timeout=100)
            parts.append(name)
    check(parts, "empty upload")
    files = " ".join(parts)
    command(
        client, sid, f"umask 077; cat {files} > {remote} && rm -- {files}", timeout=160
    )


def download_ready(client, sid, remote, local, timeout):
    """Retry a newly published queue file without repeating the job."""
    for delay in (0.5, 1, 2, None):
        try:
            return client.download_file(sid, remote, str(local), timeout=timeout)
        except SandboxFileNotFoundError:
            if delay is None:
                raise
            time.sleep(delay)


def exchange(client, sid, root, job, source=None, *, interactive=False):
    ident = secrets.token_hex(12)
    folder = root / "requests" / ident
    folder.mkdir(parents=True)
    prefix = REMOTE + "/queue/" + ident
    if source:
        job["sha"] = digest(source)
        upload(client, sid, source, prefix + ".tgz")
    save(folder / "request.json", job)
    client.upload_file(sid, prefix + ".in", str(folder / "request.json"), timeout=40)
    command(client, sid, f"cd {REMOTE} && mv {prefix}.in {prefix}.request")
    end = time.monotonic() + 3780
    while time.monotonic() < end:
        result = command(
            client, sid, f"if test -f {prefix}.result; then printf done;fi"
        )
        if result == "done":
            break
        time.sleep(1.5)
    else:
        raise TimeoutError("request may still be running: " + ident)
    download_ready(client, sid, prefix + ".result", folder / "result.json", timeout=40)
    response = json.loads((folder / "result.json").read_bytes())
    if not interactive:
        check(response["ok"], response.get("error", "remote request failed"))
    if "download_sha" in response:
        tmp = folder / "download.tmp"
        download_ready(client, sid, prefix + ".tgz", tmp, timeout=240)
        check(
            tmp.stat().st_size == response["size"]
            and digest(tmp) == response["download_sha"],
            "download mismatch",
        )
        dest = folder / (
            "checkpoint.tgz" if job["action"] == "sync" else Path(job["path"]).name
        )
        check(not dest.exists(), "name collision")
        tmp.rename(dest)
        response["local"] = str(dest)
    command(client, sid, f"rm -f -- {prefix}.tgz {prefix}.result")
    return response


@contextlib.contextmanager
def capture_disks(client, sid, out, disks, finish):
    if not disks:
        yield None
        return
    checkpoints = observation_volumes.Checkpoints(client, sid, out, disks)
    previous = out / "volume-checkpoints.json"
    if previous.is_file():
        saved = json.loads(previous.read_bytes())
        check(set(saved) == set(disks), "observation volume mismatch")
        checkpoints.disks = saved
        for disk in saved.values():
            disk.pop("final_id", None)
    else:
        checkpoints.store()
    try:
        yield checkpoints
    finally:
        # No new work. Only a cleanly stopped process can produce a final receipt.
        stopped = False
        try:
            stopped = (
                command(
                    client,
                    sid,
                    f"cd {REMOTE} && touch stop && for i in $(seq 1 60); do "
                    "if test -f exitcode; then cat exitcode; break; fi; sleep 1; done",
                    timeout=70,
                )
                == "0"
            )
        except observation_volumes.CHECKPOINT_ERRORS as exc:
            print("Worker drain failed", type(exc).__name__, flush=True)
        checkpoints.finish(
            min(time.time() + 300, finish - lease_recorder.RESERVE), stopped
        )


def supervise(client, settings, paid):
    pin = engine_sha()
    STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (STATE / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (STATE / "current").is_file():
            prev, _ = active()
            check(
                (prev / "released").exists(),
                "an Outpost may already exist; check it before a new rental",
            )
        recorder_cmd = lease_recorder.settings(settings)
        req = request(settings)
        cfg = observability.config(settings)
        print(
            "Observation mode:",
            cfg["mode"] if cfg else "routes",
            "worker disk GiB:",
            req.disk_size_gb,
            "daemon:",
            pin,
            flush=True,
        )
        if cfg and "volumes" not in cfg:
            print(
                "Private vectors use the worker disk. Checkpoint before release to retain them.",
                flush=True,
            )
        observation_volumes.validate(client, req, settings["owner"])
        disks = [m.name for m in req.volumes if not m.read_only]
        out = Path(tempfile.mkdtemp(dir=STATE, prefix="lease-" if paid else "check-"))
        print("State:", out, flush=True)
        archive = pack(out, settings)
        available = any(
            g.gpu_type == GPU and g.available
            for g in client.get_gpu_availability(gpu_count=1, spot=True)
        )
        print(
            "Archive bytes:",
            archive.stat().st_size,
            "spot available:",
            available,
            flush=True,
        )
        if not paid:
            print("Preflight only. No rental.")
            return
        check(available, "no spot capacity; no retry")
        finish = deadline(time.time())
        cutoff = datetime.fromtimestamp(finish, UTC).isoformat()
        save(
            out / "lease.json",
            {
                "stop_utc": cutoff,
                "archive_sha": digest(archive),
                "worker": req.name,
            },
        )
        print("Hard stop (UTC):", cutoff, flush=True)
        with (
            lease(client, out, req) as sid,
            lease_recorder.Recorder(recorder_cmd, out, req.name, finish) as recorder,
            contextlib.ExitStack() as resources,
        ):
            marker = STATE / "starting"
            marker.write_text(out.name + "\n")
            marker.replace(STATE / "current")
            print("Allocation recorded", flush=True)
            client.wait_for_creation(
                sid, max_attempts=100, image_build_timeout_seconds=480
            )
            check_lease(client, sid, req.name)
            setup(client, sid, out)
            start = (
                f"cd {REMOTE} || exit 1; umask 077; "
                f"export OUTPOST_ENGINE_SHA256={pin}; "
                + RUN
                + ' >host.log 2>&1; code=$?; echo "$code" >exitcode; exit "$code"'
            )
            job = client.start_background_job(sid, start)
            checkpoints = resources.enter_context(
                capture_disks(client, sid, out, disks, finish)
            )
            print("Worker:", job.job_id, flush=True)
            failures = 0
            last = None
            drain = finish - lease_recorder.RESERVE - (390 if disks else 0)
            while time.time() < drain and not (out / "stop").exists():
                recorder.start()
                try:
                    state = command(
                        client,
                        sid,
                        f"cd {REMOTE} && if test -f exitcode; then printf exited; elif test -f status.json; then cat status.json; else printf booting; fi",
                        timeout=20,
                    )
                    failures = 0
                except Exception as exc:
                    failures += 1
                    print("Gateway check:", type(exc).__name__, flush=True)
                    if failures >= 6:
                        raise
                    time.sleep(8)
                    continue
                if state == "exited":
                    client.download_file(
                        sid, REMOTE + "/host.log", str(out / "host.log"), timeout=20
                    )
                    raise RuntimeError(
                        "worker exited unexpectedly; inspect private host.log"
                    )
                if state.startswith("{"):
                    data = json.loads(state)
                    save(out / "status.json", data)
                    state = data["state"]
                if checkpoints and state in ("ready", "busy"):
                    checkpoints.tick()
                if state != last:
                    print("Worker:", state, flush=True)
                    last = state
                for _ in range(15 if state == "ready" else 4):
                    if (out / "stop").exists() or time.time() >= drain:
                        break
                    time.sleep(min(1, max(0, drain - time.time())))


def watch_ended(root):
    """An expired stream alone says nothing about the state of its archive."""
    marker = root / "released"
    status = marker.read_text().strip() if marker.is_file() else ""
    if status == "TERMINATED" or (not status and (root / "stop").exists()):
        print("Live view ended. This worker was released.", file=sys.stderr)
        print(f"Local run records: {root}", file=sys.stderr)
        return
    raise SystemExit(
        f"Live view interrupted. Worker unavailable ({status or 'disconnected'}). "
        f"Check collection status and checkpoints in {root}."
    )


def main():
    os.umask(0o077)
    args = cli()
    client = SandboxClient(APIClient())
    check(not client.client.config.team_id, "select personal scope")
    if args.cmd == "start":
        settings = json.loads(PROFILE.read_bytes())
        lease_recorder.handle_shutdown()
        supervise(client, settings, args.rent_five_hours)
        return
    if not (STATE / "current").exists() and args.cmd == "status":
        print("No recorded Outpost.")
        return
    root, sid = active()
    worker = json.loads((root / "lease.json").read_bytes()).get(
        "worker", DEFAULT_WORKER
    )
    if args.cmd == "status":
        print("Collector", json.dumps(lease_recorder.status(root)))
        if (root / "volume-checkpoints.json").is_file():
            print("Volume checkpoints", (root / "volume-checkpoints.json").read_text())
        state = client.get(sid)
        print(
            state.status,
            state.gpu_type,
            "controller stop:",
            json.loads((root / "lease.json").read_bytes())["stop_utc"],
        )
        if state.status.upper() == "RUNNING":
            print(
                command(
                    client,
                    sid,
                    f"if test -e {REMOTE}/status.json; then cat {REMOTE}/status.json; else printf preparing; fi; "
                    f"if test -e {REMOTE}/observation-status.json; then cat {REMOTE}/observation-status.json; fi",
                )
            )
        return
    if args.cmd == "watch" and (root / "released").is_file():
        return watch_ended(root)
    check_lease(client, sid, worker)
    if args.cmd == "network":
        print("Allowed destinations", network(client, sid, args.profile))
        return
    if args.cmd == "stop":
        (root / "stop").touch()
        for _ in range(
            lease_recorder.RESERVE
            + 25
            + (390 if (root / "volume-checkpoints.json").exists() else 0)
        ):
            if (root / "released").exists():
                print((root / "released").read_text().strip())
                return
            time.sleep(1)
        # A live supervisor owns the final flush and deletion.
        with (STATE / "supervisor.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("shutdown still in progress, check status") from None
            if not (root / "released").exists():
                receipt = root / "volume-checkpoints.json"
                if receipt.is_file():
                    # A dead supervisor cannot drain the three private volumes.
                    saved = json.loads(receipt.read_bytes())
                    until = datetime.fromisoformat(
                        json.loads((root / "lease.json").read_bytes())["stop_utc"]
                    ).timestamp()
                    with capture_disks(client, sid, root, list(saved), until):
                        pass
                release(client, sid, root)
        return
    submit(client, sid, root, args)


def submit(client, sid, root, args):
    """Submit a session command to a checked lease and keep local receipts."""
    if args.cmd == "gsm8k":
        with (root / "submit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            gsm8k.run(
                args,
                root,
                lambda job: exchange(client, sid, root, job, interactive=True),
            )
        return
    if args.cmd == "watch":

        def fetch(slot, back):
            cmd = f"cd {REMOTE} && ./pa/python/bin/python3.12 -SB watch.py --packet --slot {slot} --back {back}"
            return json.loads(command(client, sid, cmd, timeout=20))

        try:
            watch.watch(args, fetch)
        except SandboxNotRunningError:
            watch_ended(root)
        return
    session = label(args.session)
    if args.cmd == "chat":
        from workspace_chat import chat

        def send_message(message):
            with (root / "submit.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_SH)
                return exchange(client, sid, root, message, interactive=True)

        chat(session, args.tools, send_message)
        return
    job = {"action": args.cmd, "session": session}
    with (root / "submit.lock").open("a") as lock, tempfile.TemporaryDirectory() as td:
        fcntl.flock(lock, fcntl.LOCK_SH)
        check(
            command(client, sid, f"test -d {REMOTE}/queue && printf ready") == "ready",
            "not ready",
        )
        source = None
        if args.cmd == "ask":
            job["prompt"] = sys.stdin.read(6001) if args.prompt == "-" else args.prompt
            check(0 < len(job["prompt"]) <= 6000, "prompt size")
            if args.tools:
                job["tools"] = args.tools
        elif args.cmd == "clone":
            source = Path(td) / "repo.tgz"
            repository(args.repo, args.commit, source)
            job["commit"] = args.commit
        elif args.cmd == "restore":
            source = Path(args.path).resolve(strict=True)
        elif args.cmd == "fetch":
            job["path"] = args.path
        reply = exchange(client, sid, root, job, source)
        print(json.dumps(reply, ensure_ascii=False, indent=2), flush=True)
        if args.cmd in ("ask", "clone", "restore"):
            backup = exchange(client, sid, root, {"session": session, "action": "sync"})
            print("Checkpoint:", backup["local"])
        if args.cmd == "ask" and not reply["verified"]:
            raise SystemExit("one or more tool calls failed")


if __name__ == "__main__":
    main()
