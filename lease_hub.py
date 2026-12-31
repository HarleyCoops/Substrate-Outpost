"""Publish only a fixed metadata schema. Keep each lease in its own private shard."""

import hashlib
import hmac
import json
import re
from pathlib import Path

from common import check
from route_dataset import STREAM

LIVE_CONFIG = """- config_name: live
  data_files:
  - split: events
    path: data/live/*.jsonl
"""
ROUTE_CONFIG = """- config_name: routing
  data_files:
  - split: events
    path: data/routing/*.jsonl
"""
ROUTE_NOTE = """
## Expert routing

The routing view joins live tool starts and outcomes by stream_id and live_sequence.
Match call_id to the call and feedback rows. Each packet row identifies a file under
packets/ containing 288-byte little-endian records, one per forwarded position.
The 43 layers each supply six selected expert IDs. A call's predictor positions
are [predictor_start, predictor_stop). A cached prefix points to its parent generation.
No text, tool arguments, token IDs or router scores are included.
"""
ROUTE_SHARD = re.compile(r"data/routing/[0-9a-f]{32}\.jsonl")
BINARY = re.compile(r"packets/[0-9a-f]{32}/[0-9a-f]{32}\.bin")
LIVE_NOTE = """
## Live Outpost events

The [live view](https://huggingface.co/datasets/{repo}/viewer/live/events) contains
pseudonymous event metadata, including in-progress requests. The sequence is per
event stream. Repeated identical tool inputs share a call attempt counter.
A repeated input can be intentional. Tool success describes execution only.
The controller retains text locally. Live events carry no training approval.
"""
SHARD = re.compile(r"data/live/[0-9a-f]{32}\.jsonl")
EVENTS = {
    "agent_start",
    "agent_end",
    "turn_start",
    "turn_end",
    "message",
    "tool_proposed",
    "tool_returned",
    "tool_execution_start",
    "tool_execution_end",
    "rejection",
    "malformed",
    "error",
    "retry",
    "auto_retry_start",
    "auto_retry_end",
    "agent_error",
}
TOOLS = {
    "python_repl",
    "bash",
    "apply_patch",
    "read",
    "write",
    "edit",
    "mcp",
    "subagent",
    "git_clone",
}


def metadata(rows, key):
    """Never trust worker-supplied strings as exportable fields."""

    def anon(value):
        return hmac.digest(key, value.encode(), "sha256").hex()[:32]

    attempts = {}
    calls = {}
    lease = anon("lease")
    for stream, index, obj in rows:
        event = obj["event"]
        check(event in EVENTS, "unknown event")
        turn = anon("turn/" + stream)
        session = anon(
            "session/"
            + (stream if stream.startswith("@api/") else stream.split("/")[0])
        )
        role = obj.get("role")
        tool = obj.get("tool") if isinstance(obj.get("tool"), str) else ""
        action = (turn, str(obj.get("call")))
        status = "observed"
        if event == "message":
            status = (
                "failed"
                if obj.get("error") or obj.get("stop") in ("error", "aborted")
                else "recorded"
            )
        elif event == "tool_proposed":
            status = "proposed"
        elif event == "tool_returned":
            status = "returned"
        elif event == "tool_execution_start":
            signature = (session, tool, json.dumps(obj.get("args"), sort_keys=True))
            attempts[signature] = attempts.get(signature, 0) + 1
            calls[action] = attempts[signature]
            status = "started"
        elif event == "tool_execution_end":
            status = "failed" if obj.get("error") else "completed"
        elif event == "rejection":
            status = "rejected"
        elif event in {"error", "agent_error", "malformed"}:
            status = "failed"
        elif "retry" in event:
            status = "retry"
        yield {
            "lease_id": lease,
            "session_id": session,
            "stream_id": turn,
            "sequence": index,
            "event": event,
            "status": status,
            "role": role if role in ("assistant", "user") else "",
            "tool": tool if tool in TOOLS else ("other" if tool else ""),
            "attempt": calls.get(action, 0)
            if event.startswith("tool_execution_")
            else 0,
            "training_approved": False,
        }


def with_live(card, repo):
    if LIVE_CONFIG in card:
        return card
    header, sep, body = card.partition("\n---\n")
    check(
        header.startswith("---\n")
        and "configs:\n" in header
        and sep
        and "config_name: live" not in header,
        "unexpected dataset card",
    )
    return (
        header
        + "\n"
        + LIVE_CONFIG
        + "---\n"
        + body.rstrip()
        + "\n"
        + LIVE_NOTE.format(repo=repo)
    )


def with_routes(card):
    if ROUTE_CONFIG in card:
        return card
    check(
        LIVE_CONFIG in card and "config_name: routing" not in card,
        "unexpected route config",
    )
    return (
        card.replace(LIVE_CONFIG, LIVE_CONFIG + ROUTE_CONFIG, 1).rstrip()
        + "\n"
        + ROUTE_NOTE
    )


def route_rows(rows, key):
    """Append-only fixed schema, including outcome pointers into the live view."""

    def anon(value):
        return hmac.digest(key, value.encode(), "sha256").hex()[:32]

    packets = {}
    lease = anon("lease")
    for stream, seq, obj in rows:
        event = obj["event"]
        row = {
            "lease_id": lease,
            "event": event,
            "stream_id": "",
            "live_sequence": 0,
            "call_id": "",
            "generation": "",
            "batch": "",
            "slot": -1,
            "start": -1,
            "end": -1,
            "inputs": -1,
            "parent": "",
            "previous": "",
            "model": "",
            "engine": "",
            "path": "",
            "sha256": "",
            "status": "",
            "tool": "",
            "score_status": "",
            "predictor_start": -1,
            "predictor_stop": -1,
            "training_approved": False,
        }
        if stream == STREAM:
            gid = obj["generation"]
            row["generation"] = gid
            if event == "packet":
                packets[gid] = obj
                row.update(
                    {
                        k: obj[k]
                        for k in (
                            "batch",
                            "slot",
                            "start",
                            "end",
                            "inputs",
                            "parent",
                            "model",
                            "engine",
                            "sha256",
                            "score_status",
                        )
                    }
                )
                row["path"] = f"packets/{lease}/{gid}.bin"
                yield row
                continue
            stream = obj["stream"]
            row.update(event=obj["kind"], previous=obj["previous"])
            if obj["kind"] == "call":
                last = packets[gid]["inputs"] - 1
                row.update(
                    predictor_start=last + obj["begin"],
                    predictor_stop=last + obj["stop"],
                )
        elif event in {
            "tool_execution_start",
            "tool_execution_end",
            "tool_proposed",
            "tool_returned",
        }:
            info = next(metadata([(stream, seq, obj)], key))
            row.update(live_sequence=seq, status=info["status"], tool=info["tool"])
        else:
            continue
        if stream:
            row["stream_id"] = anon("turn/" + stream)
        if obj.get("call"):
            row["call_id"] = anon("call/" + stream + "/" + obj["call"])
        yield row


def identity(repo):
    from huggingface_hub import HfApi

    check(re.fullmatch(r"[\w.-]+/[\w.-]+", repo), "invalid trace_repo")
    api = HfApi(endpoint="https://huggingface.co", token=True)
    check(api.whoami()["name"] == repo.split("/")[0], "use your personal HF namespace")
    return api


def publish(repo, rows, key, packet=None):
    from huggingface_hub import CommitOperationAdd

    api = identity(repo)
    rows = list(rows)
    lease = hmac.digest(key, b"lease", "sha256").hex()[:32]
    live = list(metadata((r for r in rows if r[0] != STREAM), key))
    routes = list(route_rows(rows, key)) if any(r[0] == STREAM for r in rows) else []

    def encode(items):
        return "".join(json.dumps(r, sort_keys=True) + "\n" for r in items).encode()

    shards = {}
    if live:
        shards["data/live/" + lease + ".jsonl"] = encode(live)
    if routes:
        shards["data/routing/" + lease + ".jsonl"] = encode(routes)
    if not api.repo_exists(repo, repo_type="dataset"):
        api.create_repo(repo, repo_type="dataset", private=True)
    remote = api.dataset_info(repo)
    check(remote.private is True, "refusing public dataset")
    paths = {s.rfilename for s in remote.siblings} - {".gitattributes"}

    def read(name):
        return Path(
            api.hf_hub_download(repo, name, repo_type="dataset", revision=remote.sha)
        ).read_bytes()

    additions = {}
    if not paths:
        card = (
            "---\nconfigs:\n"
            + LIVE_CONFIG
            + "---\n\n# Substrate Outpost trajectories\n"
            + LIVE_NOTE.format(repo=repo)
        )
        additions["README.md"] = (with_routes(card) if routes else card).encode()
    else:
        check(
            "README.md" in paths
            and (
                "manifest.json" in paths
                or any(SHARD.fullmatch(p) or ROUTE_SHARD.fullmatch(p) for p in paths)
            ),
            "unmanaged dataset",
        )
        card = read("README.md")
        updated = with_live(card.decode(), repo)
        updated = (with_routes(updated) if routes else updated).encode()
        if updated != card:
            additions["README.md"] = updated
        if updated != card and "manifest.json" in paths:
            manifest = json.loads(read("manifest.json"))
            check(
                manifest["schema"] == 1
                and "lineage" in manifest
                and manifest["files"]["README.md"] == hashlib.sha256(card).hexdigest(),
                "unverified card",
            )
            manifest["files"]["README.md"] = hashlib.sha256(updated).hexdigest()
            additions["manifest.json"] = (
                json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n"
            ).encode()
    for path, body in shards.items():
        if path in paths:
            previous = read(path)
            check(body.startswith(previous), "refusing divergent event history")
            if previous == body:
                continue
        additions[path] = body
    for item in routes:
        path = item["path"]
        if path and path not in paths:
            data = packet(item["generation"])
            check(
                hashlib.sha256(data).hexdigest() == item["sha256"],
                "damaged local route file",
            )
            additions[path] = data
    if not additions:
        return remote.sha
    result = api.create_commit(
        repo_id=repo,
        repo_type="dataset",
        parent_commit=remote.sha,
        operations=[
            CommitOperationAdd(path_in_repo=p, path_or_fileobj=b)
            for p, b in additions.items()
        ],
        commit_message="Sync private Outpost events and expert routing",
    )
    check(
        api.dataset_info(repo, revision=result.oid).private is True,
        "unexpected visibility",
    )
    return result.oid
