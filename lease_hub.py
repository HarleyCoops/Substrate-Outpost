"""Publish only a fixed metadata schema. Keep each lease in its own private shard."""

import hashlib
import hmac
import json
import re
from pathlib import Path

from common import check

LIVE_CONFIG = """- config_name: live
  data_files:
  - split: events
    path: data/live/*.jsonl
"""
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
        session = anon("session/" + stream.split("/")[0])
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


def identity(repo):
    from huggingface_hub import HfApi

    check(re.fullmatch(r"[\w.-]+/[\w.-]+", repo), "invalid trace_repo")
    api = HfApi(endpoint="https://huggingface.co", token=True)
    check(api.whoami()["name"] == repo.split("/")[0], "use your personal HF namespace")
    return api


def publish(repo, rows, key):
    from huggingface_hub import CommitOperationAdd

    api = identity(repo)
    items = metadata(rows, key)
    first = next(items)
    path = "data/live/" + first["lease_id"] + ".jsonl"
    body = "".join(
        json.dumps(r, sort_keys=True) + "\n" for r in [first, *items]
    ).encode()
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
        additions["README.md"] = card.encode()
    else:
        check(
            "README.md" in paths
            and ("manifest.json" in paths or any(SHARD.fullmatch(p) for p in paths)),
            "unmanaged dataset",
        )
        card = read("README.md")
        updated = with_live(card.decode(), repo).encode()
        if updated != card:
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
            additions["README.md"] = updated
    if path in paths:
        previous = read(path)
        check(body.startswith(previous), "refusing divergent event history")
        if previous == body and not additions:
            return remote.sha
    additions[path] = body
    result = api.create_commit(
        repo_id=repo,
        repo_type="dataset",
        parent_commit=remote.sha,
        operations=[
            CommitOperationAdd(path_in_repo=p, path_or_fileobj=b)
            for p, b in additions.items()
        ],
        commit_message="Sync private Outpost event metadata",
    )
    check(
        api.dataset_info(repo, revision=result.oid).private is True,
        "unexpected visibility",
    )
    return result.oid
