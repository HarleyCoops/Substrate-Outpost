"""Build a safe projection and publish a versioned private Hugging Face dataset."""

import hashlib
import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from common import check, digest
from lease_hub import BINARY, ROUTE_SHARD, SHARD, with_live, with_routes
from trace_decisions import CATEGORIES, CONFIDENCE, SIGNALS, VERSION, cached, signal
from trace_store import home, salt

SCHEMA_VERSION = 1


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def fingerprint(row):
    return hashlib.sha256(canonical(row).encode()).hexdigest()


def reviewable(row):
    check(
        row["kind"] == "turn" and row.get("prompt") and not signal(row),
        "only completed turns without tool errors can enter training",
    )
    check(row["model"] == "INTELLECT-4", "unexpected model")
    for t in row["tools"]:
        check(
            t["name"] == "python_repl"
            and set(t["arguments"]) == {"code"}
            and t.get("error") is False,
            "unreviewable tool",
        )
    exposed = canonical([row["prompt"], row["answer"], row["tools"]])
    check(
        not re.search(
            r"(?i)(?:bearer\s|api[_-]?key|password|secret|access[_-]?token|https?://|/home/|"
            r"[\w.+-]+@[\w.-]+\.[a-z]+|(?:hf_|ghp_|sk-)[a-z0-9_-]{12,}|-----BEGIN)",
            exposed,
        ),
        "possible sensitive content, keep private",
    )


def approve(row, confirmation):
    reviewable(row)
    check(fingerprint(row) == confirmation, "review hash changed")
    folder = home() / "approved"
    folder.mkdir(exist_ok=True, mode=0o700)
    (folder / confirmation).touch(mode=0o600)


def chat_turn(row):
    seq = [{"role": "user", "content": row["prompt"]}]
    for i, tool in enumerate(row["tools"]):
        call_id = f"call_{row['id'][:12]}_{i}"
        call = {
            "id": call_id,
            "type": "function",
            "function": {
                "name": tool["name"],
                "arguments": canonical(tool["arguments"]),
            },
        }
        seq += [
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call_id, "content": tool["output"]},
        ]
    return seq + [{"role": "assistant", "content": row["answer"]}]


def number(value):
    return value if type(value) is int and 0 <= value < 2**63 else None


def project(rows, decisions):
    traces, sft = [], []
    histories = defaultdict(list)
    order = Counter()
    for row in sorted(
        rows, key=lambda r: (r["session"], r.get("start_ms") or 0, r["id"])
    ):
        reason = signal(row)
        label = decisions.get(reason, {})
        check(not reason or reason in SIGNALS, "invalid signal")
        if label:
            check(
                label["category"] in CATEGORIES
                and label["confidence"] in CONFIDENCE
                and label["version"] == VERSION
                and label["classifier"] == "codex"
                and re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", label["model"]),
                "invalid decision cache",
            )
        turn = row["kind"] == "turn"
        session = row["session"]
        if turn:
            order[session] += 1
        status = (
            "rejected"
            if not turn
            else "failed"
            if row["stop"] != "stop"
            or not row["answer"]
            or reason == "reference_mismatch"
            else "tool_error"
            if reason
            else "completed"
        )
        start, end = number(row.get("start_ms")), number(row.get("end_ms"))
        approved = turn and (home() / "approved" / fingerprint(row)).is_file()
        if approved:
            reviewable(row)
            histories[session].extend(chat_turn(row))
            sft.append(
                {
                    "trace_id": row["id"],
                    "session_id": session,
                    "messages_json": canonical(histories[session]),
                    "answer": row["answer"],
                }
            )
        elif turn:
            # Do not silently stitch together non-contiguous reviewed history.
            histories[session].clear()
        traces.append(
            {
                "trace_id": row["id"],
                "session_id": session,
                "event_type": "turn" if turn else "rejection",
                "turn_index": order[session] if turn else None,
                "model": "INTELLECT-4" if row.get("model") == "INTELLECT-4" else None,
                "status": status,
                "signal": reason,
                "failure_class": label.get("category", "pending" if reason else None),
                "confidence": label.get("confidence"),
                "classifier": label.get("classifier"),
                "classifier_model": label.get("model"),
                "classifier_version": label.get("version"),
                "tool_calls": len(row["tools"]) if turn else None,
                "tool_errors": sum(t.get("error") is True for t in row["tools"])
                if turn
                else None,
                "input_tokens": number(row.get("usage", {}).get("input")),
                "output_tokens": number(row.get("usage", {}).get("output")),
                "elapsed_ms": end - start if end and start and end >= start else None,
                "training_approved": approved,
            }
        )
    return traces, sft


def card(repo, traces, sft, groups):
    counts = Counter(r["status"] for r in traces)
    configs = []
    for name, splits in groups.items():
        configs.append(f"- config_name: {name}")
        if name == "traces":
            configs.append("  default: true")
        configs.append("  data_files:")
        for split in splits:
            configs.append(f"  - split: {split}\n    path: data/{name}/{split}.parquet")
    return (
        """---
tags:
- agent-trajectories
- error-analysis
- INTELLECT-4
configs:
"""
        + "\n".join(configs)
        + f"""
---

# Substrate Outpost trajectories

Private observations from [Substrate Outpost](https://github.com/HarleyCoops/Substrate-Outpost).
This snapshot contains {len(traces)} records from {len({r["session_id"] for r in traces})} sessions.

| Observation | Count |
| --- | ---: |
| Completed agent turns | {counts["completed"]} |
| Failed turns | {counts["failed"]} |
| Turns with a tool error | {counts["tool_error"]} |
| Rejected actions | {counts["rejected"]} |
| Reviewed training examples | {len(sft)} |

## Load a snapshot

Sign in with `hf auth login`. Pin `revision` to a dataset commit for reproducible training.

```python
from datasets import load_dataset
traces = load_dataset("{repo}", "traces")
failures = traces["train"].filter(lambda r: r["status"] != "completed")
"""
        + (
            f"""import json
sft = load_dataset("{repo}", "sft", split="train")
conversation = json.loads(sft[0]["messages_json"])
"""
            if sft
            else ""
        )
        + """```

## How to interpret the rows

- **traces** contains pseudonymous session and record IDs, status, diagnostic signal,
  Codex classification, tool counts, reported token usage and elapsed milliseconds.
  Tokens sum the CLI's reported input and output across calls. Repeated context counts
  each time. Elapsed time spans the user message and last assistant event, excluding queue time.
  Missing measurements are null. A completed turn can still contain a wrong answer.
- A rejection is an individual blocked action. It can occur in a successful session.
  The worker logs rejections by session without a reliable parent turn. Count failed turns
  and rejected actions separately. No exact prompt pairing is inferred.
- Codex classifies distinct normalized error signals using a versioned rubric. Equivalent
  signals share a decision. Categories are model_format, harness_policy, tool_execution,
  infrastructure, incorrect_answer and unknown. The incorrect_answer class requires an
  external reference check. Pending means no decision has been recorded. Confidence
  describes the classification, not factual accuracy. A generic provider error stays unknown.
- **sft**, when present, contains only individually reviewed successes. Parse messages_json
  for a conversation ending in the target answer, including any tool calls and observations.
  For overlapping histories train on the latest turn or mask earlier targets. No rejected
  action is automatically a negative example. No preference pairs are inferred.
- The test split holds out whole sessions using a stable pseudonym bucket. Tiny samples
  and missing failure categories limit evaluation. A restored session with a new name can
  repeat previous content. Deduplicate before drawing benchmark conclusions.

## Privacy and limits

This is a private research dataset. Keep access restricted. No raw event files, worker IDs,
session names, hidden reasoning, credentials or unreviewed text are intended for publication.
Review content and rights before sharing. Collection covers retained completed event streams
and available rejection logs. Interrupted requests without an agent end event, controller-only
network errors and wrong answers without independent grading are outside this snapshot.
"""
    )


def build(rows, repo, folder):
    import pyarrow as pa
    import pyarrow.parquet as pq

    check(re.fullmatch(r"[\w.-]+/[\w.-]+", repo), "expected owner/dataset")
    traces, sft = project(rows, cached())
    check(traces, "nothing to export")
    groups = {}
    files = {}
    numeric = {
        "turn_index",
        "elapsed_ms",
        "input_tokens",
        "output_tokens",
        "tool_calls",
        "tool_errors",
    }
    for name, data in (("traces", traces), ("sft", sft)):
        if not data:
            continue
        schema = pa.schema(
            [
                (
                    k,
                    pa.int64()
                    if k in numeric
                    else pa.bool_()
                    if k == "training_approved"
                    else pa.string(),
                )
                for k in data[0]
            ]
        )
        groups[name] = []
        for split in ("train", "test"):
            chunk = [
                r
                for r in data
                if (int(r["session_id"][:8], 16) % 5 == 0) == (split == "test")
            ]
            if not chunk:
                continue
            path = f"data/{name}/{split}.parquet"
            target = folder / path
            target.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(
                pa.Table.from_pylist(chunk, schema=schema), target, compression="zstd"
            )
            check(
                pq.read_table(target).to_pylist() == chunk, "Parquet round trip failed"
            )
            groups[name].append(split)
            files[path] = digest(target)
    (folder / "README.md").write_text(card(repo, traces, sft, groups))
    files["README.md"] = digest(folder / "README.md")
    meta = {
        "schema": SCHEMA_VERSION,
        "lineage": hashlib.sha256(salt()).hexdigest(),
        "traces": len(traces),
        "sft": len(sft),
        "files": files,
    }
    (folder / "manifest.json").write_text(canonical(meta) + "\n")
    return meta


def publish(rows, repo):
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(endpoint="https://huggingface.co", token=True)
    check(
        repo.split("/")[0] == api.whoami()["name"],
        "expected your personal HF namespace",
    )
    with tempfile.TemporaryDirectory(dir=home()) as temp:
        folder = Path(temp)
        meta = build(rows, repo, folder)
        if not api.repo_exists(repo, repo_type="dataset"):
            api.create_repo(repo, repo_type="dataset", private=True)
        remote = api.dataset_info(repo)
        check(remote.private, "refusing a public repository")
        paths = {f.rfilename for f in remote.siblings} - {".gitattributes"}
        live_paths = {p for p in paths if SHARD.fullmatch(p) or ROUTE_SHARD.fullmatch(p) or BINARY.fullmatch(p)}
        if live_paths:
            # The lease publisher owns only its live shards. Preserve the viewer
            # configuration during a reviewed-dataset refresh.
            card_path = folder / "README.md"
            card_path.write_text(with_live(card_path.read_text(), repo))
            if any(ROUTE_SHARD.fullmatch(p) for p in paths):
                card_path.write_text(with_routes(card_path.read_text()))
            meta["files"]["README.md"] = digest(card_path)
            (folder / "manifest.json").write_text(canonical(meta) + "\n")
        legacy_paths = paths - live_paths
        if legacy_paths and not (live_paths and legacy_paths == {"README.md"}):
            check("manifest.json" in paths, "unmanaged dataset")
            prior = json.loads(
                Path(
                    api.hf_hub_download(
                        repo, "manifest.json", repo_type="dataset", revision=remote.sha
                    )
                ).read_text()
            )
            check(
                prior["lineage"] == meta["lineage"]
                and prior["schema"] == SCHEMA_VERSION,
                "different collector or schema",
            )
            check(
                prior["traces"] <= meta["traces"]
                and prior["sft"] <= meta["sft"]
                and legacy_paths <= set(meta["files"]) | {"manifest.json"},
                "refusing to shrink a dataset",
            )
            if prior == meta:
                return remote.sha
        operations = [
            CommitOperationAdd(path_in_repo=p, path_or_fileobj=folder / p)
            for p in [*meta["files"], "manifest.json"]
        ]
        commit = api.create_commit(
            repo_id=repo,
            repo_type="dataset",
            operations=operations,
            parent_commit=remote.sha,
            commit_message="Refresh reviewed Outpost dataset",
        )
        check(
            api.dataset_info(repo, revision=commit.oid).private, "unexpected visibility"
        )
        return commit.oid
