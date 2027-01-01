"""Control Outpost through the Prime sandbox gateway. No public model listener."""

import argparse
import contextlib
from concurrent.futures import ThreadPoolExecutor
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
    SandboxNotRunningError,
)
from prime_sandboxes.models import VolumeMount

import lease_recorder
import watch
import gsm8k
import observability
import observation_volumes
from bundle import pack
from common import LEGACY_ENGINE_SHA, check, digest, engine_sha, save
from workspace import label

REMOTE = "/workspace/outpost"
GPU = "RTX_PRO_6000B_96GB"
HOPPER = "H100_80GB"
NAME = os.environ.get("OUTPOST_NAME", "substrate-outpost")
STATE = Path(
    os.environ.get("OUTPOST_STATE", Path.home() / ".local/state/substrate-outpost")
)
PROFILE = Path(
    os.environ.get(
        "OUTPOST_PROFILE", Path.home() / ".config/substrate-outpost/profile.json"
    )
)
RUN = 'export PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4; ./pa/python/bin/python3.12 -SBu engine.py'


def request(profile, hours=5):
    check(type(hours) is int and 5 <= hours <= 24, "expected 5 to 24 hours")
    gpu = profile.get("gpu_type", "RTX_PRO_6000")
    check(gpu == "RTX_PRO_6000" or (gpu == HOPPER and "bfcl" in profile), "invalid GPU for profile")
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
        name=profile.get("name") or NAME,
        docker_image="nvidia/cuda:12.8.1-devel-ubuntu24.04",
        cpu_cores=8,
        memory_gb=48,
        disk_size_gb=512 if "bfcl" in profile else (cfg or {}).get("disk_gib", 110),
        gpu_type=gpu,
        gpu_count=1,
        spot=profile.get("spot", True),
        timeout_minutes=hours * 60,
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
    except SandboxNotRunningError:
        state = client.get(sid)
        reason = state.error_type or state.termination_reason or state.status
        save(out / "interruption.json", {"sandbox": sid, "reason": reason, "status": state.status})
        raise SystemExit(f"Worker interrupted ({reason}). See {out} for saved progress.") from None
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
    if live:
        parser.add_argument("--name", default=NAME, help="sandbox name to connect to")
        parser.add_argument("--sandbox", help="explicit sandbox ID")
    subs = parser.add_subparsers(dest="cmd")
    parser.set_defaults(cmd="status")
    if not live:
        start = subs.add_parser(
            "start", help="preflight only without explicit paid option"
        )
        paid = start.add_mutually_exclusive_group()
        paid.add_argument(
            "--rent-hours",
            type=int,
            choices=range(5, 25),
            metavar="HOURS",
            help="BILLABLE one GPU as configured for 5 to 24 total hours",
        )
        paid.add_argument(
            "--rent-five-hours",
            action="store_true",
            help="BILLABLE one GPU as configured, maximum 300 minutes",
        )
        subs.add_parser("stop")
    subs.add_parser("status")
    gsm8k.options(
        subs.add_parser("gsm8k", help="grade a fresh agent session per test question")
    )
    watch.options(
        subs.add_parser("watch", help="watch the resident model by slot and layer")
    )
    for name in ("sync", "ask", "raw", "clone", "restore", "fetch"):
        p = subs.add_parser(name)
        p.add_argument("session", type=label)
        if name in ("ask", "raw"):
            p.add_argument("prompt", help="use - for stdin")
            p.add_argument(
                "--thinking",
                choices=("off", "minimal", "low", "medium", "high", "xhigh", "max"),
            )
            p.add_argument("--timeout", type=int, default=1200)
        if name == "ask":
            p.add_argument(
                "--subagent-effort",
                choices=("off", "low", "medium", "high"),
            )
        if name == "raw":
            p.add_argument("--max-new-tokens", type=int, default=512)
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


def upload_package(client, sid, archive, *, parallel=False):
    """Use independent, numbered gateway writes. Verify the reassembled archive before execution."""
    workers = 8 if parallel else 1
    block = (1 if parallel else 8) * 1024**2
    count = (archive.stat().st_size + block - 1) // block
    check(0 < count <= 1000, "invalid package size")
    with archive.open("rb") as source, tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
        def upload_part(i):
            part = Path(tmp) / f"pkg{i:03}"
            part.write_bytes(os.pread(source.fileno(), block, i * block))
            try:
                client.upload_file(sid, REMOTE + "/" + part.name, str(part), timeout=140)
            finally:
                part.unlink()
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(upload_part, range(count)))


def setup(client, sid, out, minutes=300, gpu="RTX_PRO_6000"):
    state = client.get(sid)
    check(
        state.gpu_count == 1
        and state.gpu_type in ((HOPPER,) if gpu == HOPPER else (GPU, "RTX_PRO_6000"))
        and state.timeout_minutes == minutes,
        "wrong allocation",
    )
    save(out / "allocation.json", {"gpu": state.gpu_type, "name": state.name,
                                   "timeout_minutes": minutes, "sandbox": sid})
    print("GPU allocation", state.gpu_type, state.status, flush=True)
    command(client, sid, f"umask 077; mkdir -p {REMOTE}")
    archive = out / "box.tgz"
    upload_package(client, sid, archive, parallel=gpu == HOPPER)
    cmd = f'cd {REMOTE} && umask 077 && cat pkg??? > box.tgz && echo "{digest(archive)}  box.tgz" | sha256sum -c - && tar xzf box.tgz && ./pa/prime-agent --version && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv && stat -Lc %s /weights/final/intellect-4-i4-iq1s-q8.gguf'
    print(command(client, sid, cmd), flush=True)


def check_lease(client, sid, expected_name=None):
    state = client.get(sid)
    valid_name = (
        state.name == expected_name
        if expected_name
        else (
            state.name == NAME
            or state.name == "substrate-outpost"
            or state.name.startswith("substrate-outpost-")
        )
    )
    check(
        valid_name
        and state.status.upper() == "RUNNING"
        and state.gpu_count == 1
        and state.gpu_type in ("RTX_PRO_6000", GPU, HOPPER)
        and state.timeout_minutes in range(300, 1441, 60),
        "expected a running 5–24 hour Outpost with one supported GPU",
    )
    return state


def deadline(start, minutes=300):
    return start + minutes * 60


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


def exchange(
    client, sid, root, job, source=None, wait_s=1380, ticket=None, interactive=False
):
    # On a controller retry, follow the same queue entry instead of issuing
    # another model turn. A ticket is scoped to its original lease and prompt.
    check(ticket is None or job["action"] == "ask", "tickets are only for agent turns")
    resume = ticket is not None and ticket.is_file()
    if resume:
        prior = json.loads(ticket.read_bytes())
        check(
            prior["root"] == root.name and prior["job"] == job,
            "request ticket mismatch",
        )
        ident = label(prior["id"])
    else:
        ident = secrets.token_hex(12)
    folder = root / "requests" / ident
    folder.mkdir(parents=True, exist_ok=resume)
    prefix = REMOTE + "/queue/" + ident
    if source:
        job["sha"] = digest(source)
        upload(client, sid, source, prefix + ".tgz")
    if not resume:
        save(folder / "request.json", job)
        client.upload_file(
            sid, prefix + ".in", str(folder / "request.json"), timeout=40
        )
        if ticket is not None:
            save(ticket, {"id": ident, "job": job, "root": root.name})
    if resume and (folder / "result.json").is_file():
        response = json.loads((folder / "result.json").read_bytes())
        check(response["ok"], response.get("error", "remote request failed"))
        return response
    command(
        client,
        sid,
        f"cd {REMOTE} && if test -f {prefix}.in; then mv {prefix}.in {prefix}.request; fi",
    )
    end = None if wait_s is None else time.monotonic() + wait_s
    while end is None or time.monotonic() < end:
        if end is None and any((root / flag).exists() for flag in ("stop", "released")):
            raise InterruptedError("lease stopping with an outstanding agent turn")
        result = command(
            client, sid, f"if test -f {prefix}.result; then printf done;fi"
        )
        if result == "done":
            break
        time.sleep(1.5)
    else:
        raise TimeoutError("request may still be running: " + ident)
    local = folder / "result.part"
    client.download_file(sid, prefix + ".result", str(local), timeout=40)
    response = json.loads(local.read_bytes())
    local.replace(folder / "result.json")
    if not interactive:
        check(response["ok"], response.get("error", "remote request failed"))
    if "download_sha" in response:
        tmp = folder / "download.tmp"
        client.download_file(sid, prefix + ".tgz", str(tmp), timeout=240)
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


def supervise(client, settings, paid, hours=5):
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
        req = request(settings, hours)
        cfg = observability.config(settings)
        print("Capture mode", cfg["mode"] if cfg else "routes", "disk GiB", req.disk_size_gb, flush=True)
        if cfg and "volumes" not in cfg:
            print("Checkpoint the private worker archive before release.", flush=True)
        observation_volumes.validate(client, req, settings["owner"])
        disks = [m.name for m in req.volumes if not m.read_only]
        out = Path(tempfile.mkdtemp(dir=STATE, prefix="lease-" if paid else "check-"))
        print("State:", out, flush=True)
        archive = pack(out, settings)
        available = any(
            g.gpu_type == (HOPPER if req.gpu_type == HOPPER else GPU) and g.available
            for g in client.get_gpu_availability(gpu_count=1, spot=req.spot)
        )
        print(
            "Archive bytes:",
            archive.stat().st_size,
            "spot available:" if req.spot else "on-demand available:",
            available,
            flush=True,
        )
        if not paid:
            print("Preflight only. No rental.")
            return
        check(available, "no capacity for requested GPU class")
        finish = deadline(time.time(), req.timeout_minutes)
        cutoff = datetime.fromtimestamp(finish, UTC).isoformat()
        save(out / "lease.json", {"stop_utc": cutoff, "archive_sha": digest(archive)})
        print("Hard stop (UTC):", cutoff, flush=True)
        with (
            lease(client, out, req) as sid,
            lease_recorder.Recorder(recorder_cmd, out, req.name, finish) as recorder,
        ):
            marker = STATE / "starting"
            marker.write_text(out.name + "\n")
            marker.replace(STATE / "current")
            print("Allocation recorded", flush=True)
            client.wait_for_creation(
                sid, max_attempts=100, image_build_timeout_seconds=480
            )
            check_lease(client, sid, expected_name=req.name)
            setup(client, sid, out, req.timeout_minutes, req.gpu_type)
            env_parts = [f"OUTPOST_ENGINE_SHA256={pin}"]
            if "bfcl" in settings:
                env_parts.append("OUTPOST_BFCL=1")
                if req.gpu_type == HOPPER:
                    env_parts.append("OUTPOST_HOPPER=1")
            if pin != LEGACY_ENGINE_SHA:
                env_parts.extend(["OUTPOST_CONTEXT=8192", "OUTPOST_BATCH=512"])
            for key, var in (
                ("context", "OUTPOST_CONTEXT"),
                ("slots", "OUTPOST_SLOTS"),
                ("kv_type", "OUTPOST_KV_TYPE"),
                ("max_tokens", "OUTPOST_MAX_TOKENS"),
                ("thinking", "OUTPOST_THINKING"),
                ("subagent_effort", "OUTPOST_SUBAGENT_EFFORT"),
                ("api_port", "OUTPOST_API_PORT"),
            ):
                if key in settings and settings[key] is not None:
                    env_parts.append(f"{var}={settings[key]}")
            env_prefix = ("export " + " ".join(env_parts) + "; ") if env_parts else ""
            start = (
                f"cd {REMOTE} || exit 1; umask 077; "
                + env_prefix
                + RUN
                + ' >host.log 2>&1; code=$?; echo "$code" >exitcode; exit "$code"'
            )
            job = client.start_background_job(sid, start)
            print("Worker:", job.job_id, flush=True)
            with capture_disks(client, sid, out, disks, finish) as checkpoints:
                monitor(client, sid, out, recorder, finish, checkpoints)


def monitor(client, sid, out, recorder, finish, checkpoints=None):
    failures = 0
    last = None
    drain = finish - lease_recorder.RESERVE - (390 if checkpoints else 0)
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
        except SandboxNotRunningError:
            raise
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
            with contextlib.suppress(Exception):
                client.download_file(
                    sid, REMOTE + "/engine.log", str(out / "engine.log"), timeout=20
                )
            raise RuntimeError("worker exited unexpectedly; inspect private host.log")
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
        supervise(
            client,
            settings,
            args.rent_five_hours or bool(args.rent_hours),
            args.rent_hours or 5,
        )
        return
    if not (STATE / "current").exists() and args.cmd == "status":
        print("No recorded Outpost.")
        return
    root, sid = active()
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
    check_lease(client, sid)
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
    job = {"action": args.cmd, "session": session}
    with (root / "submit.lock").open("a") as lock, tempfile.TemporaryDirectory() as td:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(
            command(client, sid, f"test -d {REMOTE}/queue && printf ready") == "ready",
            "not ready",
        )
        source = None
        if args.cmd in ("ask", "raw"):
            job["prompt"] = (
                sys.stdin.read(200001) if args.prompt == "-" else args.prompt
            )
            check(0 < len(job["prompt"]) <= 200000, "prompt size")
            if getattr(args, "thinking", None):
                job["thinking"] = args.thinking
            if getattr(args, "subagent_effort", None):
                job["subagent_effort"] = args.subagent_effort
            if getattr(args, "timeout", 1200) != 1200:
                job["timeout"] = args.timeout
            if args.cmd == "raw" and getattr(args, "max_new_tokens", 512) != 512:
                job["max_new_tokens"] = args.max_new_tokens
        elif args.cmd == "clone":
            source = Path(td) / "repo.tgz"
            repository(args.repo, args.commit, source)
            job["commit"] = args.commit
        elif args.cmd == "restore":
            source = Path(args.path).resolve(strict=True)
        elif args.cmd == "fetch":
            job["path"] = args.path
        wait_s = max(1380, getattr(args, "timeout", 1200) + 180)
        reply = exchange(client, sid, root, job, source, wait_s=wait_s)
        print(json.dumps(reply, ensure_ascii=False, indent=2), flush=True)
        if args.cmd in ("ask", "clone", "restore"):
            backup = exchange(client, sid, root, {"session": session, "action": "sync"})
            print("Checkpoint:", backup["local"])
        if args.cmd == "ask" and not reply["verified"]:
            raise SystemExit("agent run did not complete with a verified answer")


if __name__ == "__main__":
    main()
