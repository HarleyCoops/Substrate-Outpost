"""Batch equivalent failure signals for Codex without submitting trace content."""

import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from common import check, save
from trace_store import home

VERSION = "outpost-error-v3"
CATEGORIES = (
    "model_format",
    "incorrect_answer",
    "harness_policy",
    "tool_execution",
    "infrastructure",
    "unknown",
)
CONFIDENCE = ("low", "medium", "high")
ERRORS = {
    "not a complete single turn": "incomplete_turn",
    "bad tool boundary": "bad_tool_boundary",
    "invalid tool frame": "invalid_tool_frame",
    "single expression required": "single_expression_required",
    "open required": "open_required",
    "file operation required": "file_operation_required",
    "Select a read-only tool from mcp_connect": "read_only_tool_required",
}
SIGNALS = {
    **{
        k: (
            "Model frame parser: "
            if k in ("incomplete_turn", "bad_tool_boundary", "invalid_tool_frame")
            else "Tool authorization rejected the requested operation before execution: "
        )
        + msg
        for msg, k in ERRORS.items()
    },
    "provider_400": "Loopback provider returned 400 Invalid or incomplete agent turn. Root cause unavailable.",
    "tool_error": "Prime Agent reported isError=true at tool_execution_end.",
    "tool_unfinished": "Tool execution started but no end event was observed.",
    "timeout": "Agent request timed out. No causal evidence.",
    "reference_mismatch": "An independent reference check marked the completed answer incorrect.",
    "unclassified_rejection": "Worker rejected action with an unrecognized reason.",
    "unclassified_failure": "Agent failed without a recognized reason.",
}


def signal(row):
    if row["kind"] == "rejection":
        return ERRORS.get(row["errors"][0], "unclassified_rejection")
    if row["stop"] != "stop" or not row.get("answer"):
        for error in row["errors"]:
            if "Invalid or incomplete agent turn" in error and "400" in error:
                return "provider_400"
            if "timed out" in error.lower() or "timeout" in error.lower():
                return "timeout"
        return "unclassified_failure"
    if any(t.get("error") is None for t in row["tools"]):
        return "tool_unfinished"
    if any(t["error"] for t in row["tools"]):
        return "tool_error"
    if row.get("incorrect"):
        return "reference_mismatch"
    return None


def schema():
    def obj(fields):
        return {
            "type": "object",
            "properties": fields,
            "required": list(fields),
            "additionalProperties": False,
        }

    item = obj(
        {
            "id": {"type": "integer"},
            "category": {"type": "string", "enum": list(CATEGORIES)},
            "confidence": {"type": "string", "enum": list(CONFIDENCE)},
        }
    )
    return obj({"labels": {"type": "array", "items": item}})


def validate(labels, count):
    check(len(labels) == count, "wrong label count")
    check(all(type(d["id"]) is int for d in labels), "invalid ID")
    check(
        {d["id"] for d in labels} == set(range(count)), "incomplete or duplicate labels"
    )
    for d in labels:
        check(
            d["category"] in CATEGORIES and d["confidence"] in CONFIDENCE,
            "invalid Codex decision",
        )


def decide(keys):
    descriptions = [{"id": i, "signal": SIGNALS[k]} for i, k in enumerate(keys)]
    prompt = """Classify Outpost runtime failure signals. Return one label for each numeric id.
Use model_format for invalid model frame grammar or turn boundaries, harness_policy for
denied operations, tool_execution for a tool that ran and failed, infrastructure for a
confirmed transport/service failure, incorrect_answer only for an independent reference
mismatch. Use unknown when the cause is ambiguous, including a generic provider 400.
Do not infer answer correctness from execution status.
No tools, commands, external data or explanations. Input follows.\n"""
    env = os.environ.copy()
    for name in (
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "PRIME_API_KEY",
        "GITHUB_TOKEN",
        "GH_TOKEN",
    ):
        env.pop(name, None)
    isolated = home().parent / "decision-codex"
    if isolated.is_dir():
        env["CODEX_HOME"] = str(isolated)
    with tempfile.TemporaryDirectory(dir=home()) as tmp:
        path = Path(tmp)
        (path / "schema.json").write_text(json.dumps(schema()))
        cmd = [
            "codex",
            "exec",
            "--skip-git-repo-check",
            "--ephemeral",
            "--ignore-user-config",
            "--sandbox",
            "read-only",
            "-c",
            'model_reasoning_effort="low"',
            "--output-schema",
            "schema.json",
            "--color",
            "never",
            "-o",
            "labels.json",
        ]
        if env.get("OUTPOST_CODEX_MODEL"):
            cmd.extend(["--model", env["OUTPOST_CODEX_MODEL"]])
        proc = subprocess.run(
            cmd + ["-"],
            input=prompt + json.dumps(descriptions),
            env=env,
            cwd=tmp,
            text=True,
            capture_output=True,
            check=False,
            timeout=180,
        )
        check(
            proc.returncode == 0, "Codex failed. Check codex login and retry classify."
        )
        labels = json.loads((path / "labels.json").read_text())["labels"]
        validate(labels, len(keys))
        found = re.search(r"^model: ([a-zA-Z0-9._-]+)$", proc.stderr, re.MULTILINE)
        model = found[1] if found else "codex-default"
        return {
            keys[d["id"]]: {
                "category": d["category"],
                "confidence": d["confidence"],
                "classifier": "codex",
                "model": model,
                "version": VERSION,
                "at": int(time.time()),
            }
            for d in labels
        }


def cached():
    path = home() / (VERSION + ".json")
    return json.loads(path.read_text()) if path.exists() else {}


def classify(rows, refresh=False):
    decisions = cached()
    signatures = {signal(r) for r in rows} - {None}
    keys = sorted(signatures if refresh else signatures - decisions.keys())
    if keys:
        decisions.update(decide(keys))
        save(home() / (VERSION + ".json"), decisions)
    return decisions
