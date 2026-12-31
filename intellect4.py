"""Official INTELLECT-4 token rendering and lenient response parsing."""

from __future__ import annotations

import json
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from common import check, digest

TOKENIZER_SHA = "d530214eb867f380ca0f76c1f2064439b4b1bd6e5056cbff1100fb4088b695ac"

BOS = 0
EOS = 1
ENV_OPEN = 128000
ENV_CLOSE = 128001
SYS_OPEN = 128002
SYS_CLOSE = 128003
USER_OPEN = 128004
USER_CLOSE = 128005
TOOL_OPEN = 128006
TOOL_CLOSE = 128007
NAME_OPEN = 128008
NAME_CLOSE = 128009
CONTENT_OPEN = 128010
CONTENT_CLOSE = 128011
META_OPEN = 128012
META_CLOSE = 128013
ARG_OPEN = 128014
ARG_CLOSE = 128015
RETURN = 128016

STOP_TOKENS = [RETURN, EOS]
STRUCTURAL = frozenset({BOS, EOS, *range(ENV_OPEN, RETURN + 1)})

OPEN_TAG = {
    "environment": ENV_OPEN,
    "system": SYS_OPEN,
    "user": USER_OPEN,
    "tool": TOOL_OPEN,
    "name": NAME_OPEN,
    "content": CONTENT_OPEN,
    "metadata": META_OPEN,
    "arg": ARG_OPEN,
}
CLOSE_TAG = {
    "environment": ENV_CLOSE,
    "system": SYS_CLOSE,
    "user": USER_CLOSE,
    "tool": TOOL_CLOSE,
    "name": NAME_CLOSE,
    "content": CONTENT_CLOSE,
    "metadata": META_CLOSE,
    "arg": ARG_CLOSE,
}
ENVIRONMENT_ROLES = {
    "system": "system",
    "developer": "system",
    "user": "user",
    "tool": "tool",
}
DEPTH_ALIASES = {
    "minimal": 16,
    "low": 16,
    "medium": 24,
    "high": 32,
    "xhigh": 64,
    "max": 128,
}
_TEXT_PARTS = ("text", "input_text", "output_text")


@dataclass
class ParsedToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    span: tuple[int, int] | None = None


@dataclass
class ParsedTurn:
    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[ParsedToolCall] = field(default_factory=list)
    malformed_calls: list[str] = field(default_factory=list)
    finish_reason: str = "stop"
    hit_stop: bool = True
    raw_ids: list[int] = field(default_factory=list)


def tokenizer(path):
    from tokenizers import Tokenizer

    check(digest(path) == TOKENIZER_SHA, "wrong tokenizer")
    tok = Tokenizer.from_file(str(path))
    check(tok.token_to_id("<｜return｜>") == RETURN, "wrong token map")
    if hasattr(tok, "encode_special_tokens"):
        tok.encode_special_tokens = True
    return tok


def enc_text(tok, text: str) -> list[int]:
    """Encode plain text without ever producing INTELLECT-4 structural tokens."""
    if not text:
        return []
    ids = list(tok.encode(text, add_special_tokens=False).ids)
    if any(i in STRUCTURAL for i in ids):
        sanitized = text.replace("<｜", "<|").replace("｜>", "|>")
        ids = list(tok.encode(sanitized, add_special_tokens=False).ids)
        if any(i in STRUCTURAL for i in ids):
            ids = [i for i in ids if i not in STRUCTURAL]
    return ids


def decode_ids(tok, ids: Sequence[int]) -> str:
    if not ids:
        return ""
    return tok.decode(list(ids), skip_special_tokens=False)


def resolve_depth(effort: Any) -> int | float | None:
    if effort is None:
        return 32
    if isinstance(effort, str):
        key = effort.strip().lower()
        if key in ("", "off", "none", "disabled"):
            return None
        if key in DEPTH_ALIASES:
            return DEPTH_ALIASES[key]
        try:
            effort = float(key)
        except ValueError:
            return 32
    if isinstance(effort, (int, float)) and not isinstance(effort, bool):
        if effort <= 0:
            return None
        return int(effort) if float(effort).is_integer() else effort
    return 32


def message_text(message: Mapping[str, Any]) -> str:
    body = message.get("content")
    if body is None:
        return ""
    if isinstance(body, str):
        return body
    if isinstance(body, list):
        parts = []
        for item in body:
            if isinstance(item, Mapping) and item.get("type") in _TEXT_PARTS:
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(body)


def _function(spec: Any) -> Mapping[str, Any]:
    if isinstance(spec, Mapping) and isinstance(spec.get("function"), Mapping):
        return spec["function"]
    if isinstance(spec, Mapping):
        return spec
    raise TypeError("Tool definitions and tool calls must be mappings.")


def _arguments(call: Mapping[str, Any]) -> Mapping[str, Any]:
    raw = _function(call).get("arguments")
    if raw is None or raw == "":
        return {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return {"raw": raw}
    return raw if isinstance(raw, Mapping) else {"value": raw}


def _argument_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _is_string_schema(schema: Any) -> bool:
    if not isinstance(schema, Mapping):
        return False
    kind = schema.get("type")
    if isinstance(kind, list):
        return [k for k in kind if k != "null"] == ["string"]
    return kind == "string"


def _field(tok, element: str, text: str) -> list[int]:
    return [OPEN_TAG[element], *enc_text(tok, text), CLOSE_TAG[element]]


def _tool_names(messages: Sequence[Mapping[str, Any]]) -> list[str | None]:
    calls: list[tuple[str | None, str]] = []
    names: list[str | None] = []
    pos = 0
    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            calls = [
                (c.get("id"), str(_function(c).get("name", "")))
                for c in (msg.get("tool_calls") or [])
            ]
            pos = 0
        name = None
        if role == "tool":
            name = msg.get("name")
            if not name:
                cid = msg.get("tool_call_id")
                by_id = [n for call_id, n in calls if call_id and call_id == cid]
                if by_id:
                    name = by_id[0]
                elif pos < len(calls):
                    name = calls[pos][1]
                else:
                    name = "python_repl"
            pos += 1
        names.append(name)
    return names


def assistant_signature(message: Mapping[str, Any]) -> tuple[Any, ...]:
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    content = message_text(message)
    calls = tuple(
        (
            str(_function(c).get("name", "")),
            json.dumps(_arguments(c), sort_keys=True, ensure_ascii=False),
        )
        for c in (message.get("tool_calls") or [])
    )
    return (reasoning, content, calls)


def assistant_call_ids(message: Mapping[str, Any]) -> tuple[str, ...]:
    ids = [
        str(c.get("id"))
        for c in (message.get("tool_calls") or [])
        if c.get("id")
    ]
    return tuple(ids)


def _render_system(
    tok,
    message: Mapping[str, Any],
    tools: Sequence[Mapping[str, Any]] | None,
    depth: int | float | None,
) -> list[int]:
    ids = [SYS_OPEN]
    meta = message.get("metadata")
    meta = dict(meta) if isinstance(meta, Mapping) else {}
    if depth is not None:
        meta["depth"] = depth
    if meta:
        ids += _field(tok, "metadata", json.dumps(meta, ensure_ascii=False))
    for spec in tools or ():
        fn = _function(spec)
        definition = {k: v for k, v in fn.items() if k not in ("name", "type")}
        ids.append(TOOL_OPEN)
        ids += _field(tok, "name", str(fn["name"]))
        ids += _field(tok, "content", json.dumps(definition, ensure_ascii=False))
        ids.append(TOOL_CLOSE)
    if message:
        ids += _field(tok, "content", message_text(message))
    ids.append(SYS_CLOSE)
    return ids


def _render_env_item(
    tok, message: Mapping[str, Any], tool_name: str | None
) -> list[int]:
    role = message.get("role") or "user"
    element = ENVIRONMENT_ROLES.get(role, "user")
    name = tool_name if role == "tool" else message.get("name")
    ids = [OPEN_TAG[element]]
    if name:
        ids += _field(tok, "name", str(name))
    meta = message.get("metadata")
    if meta is not None:
        ids += _field(tok, "metadata", _argument_text(meta))
    ids += _field(tok, "content", message_text(message))
    ids.append(CLOSE_TAG[element])
    return ids


def _render_assistant(
    tok, message: Mapping[str, Any], turn_cache: Mapping[Any, list[int]] | None = None
) -> list[int]:
    if turn_cache:
        cids = assistant_call_ids(message)
        cached = turn_cache.get(("ids", cids)) if cids else None
        if cached is None:
            cached = turn_cache.get(("sig", assistant_signature(message)))
        if cached is not None:
            if cached and cached[-1] == RETURN:
                return list(cached)
            return [*cached, RETURN]
    ids: list[int] = []
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    if reasoning:
        ids += enc_text(tok, str(reasoning))
    content = message_text(message)
    if content:
        ids.append(USER_OPEN)
        ids += _field(tok, "content", content)
        ids.append(USER_CLOSE)
    for call in message.get("tool_calls") or ():
        fn = _function(call)
        ids.append(TOOL_OPEN)
        ids += _field(tok, "name", str(fn["name"]))
        ids.append(CONTENT_OPEN)
        for key, val in _arguments(call).items():
            ids.append(ARG_OPEN)
            ids += _field(tok, "name", str(key))
            ids += _field(tok, "content", _argument_text(val))
            ids.append(ARG_CLOSE)
        ids.append(CONTENT_CLOSE)
        ids.append(TOOL_CLOSE)
    ids.append(RETURN)
    return ids


def _render_raw(
    tok,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None,
    depth: int | float | None,
    turn_cache: Mapping[Any, list[int]] | None,
) -> list[int]:
    check(bool(messages), "no messages provided")
    tool_names = _tool_names(messages)
    ids = [BOS]
    in_env = False
    if messages[0].get("role") not in ("system", "developer") and (
        tools or depth is not None
    ):
        ids.append(ENV_OPEN)
        in_env = True
        ids += _render_system(tok, {}, tools, depth)
    for index, msg in enumerate(messages):
        role = msg.get("role")
        if role == "assistant":
            if in_env:
                ids.append(ENV_CLOSE)
                in_env = False
            ids += _render_assistant(tok, msg, turn_cache)
            continue
        if not in_env:
            ids.append(ENV_OPEN)
            in_env = True
        if index == 0 and role in ("system", "developer"):
            ids += _render_system(tok, msg, tools, depth)
        else:
            ids += _render_env_item(tok, msg, tool_names[index])
    if in_env:
        ids.append(ENV_CLOSE)
    return ids


def _trim_middle(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    keep = max(64, (max_chars - 40) // 2)
    return text[:keep] + "\n... [truncated to fit context] ...\n" + text[-keep:]


def render_messages(
    tok,
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    reasoning_effort: Any = None,
    turn_cache: Mapping[Any, list[int]] | None = None,
    max_context: int | None = None,
    min_gen: int = 1024,
) -> list[int]:
    """Render an OpenAI chat conversation into INTELLECT-4 token IDs."""
    depth = resolve_depth(reasoning_effort)
    msgs = list(messages)
    ids = _render_raw(tok, msgs, tools, depth, turn_cache)
    if max_context is None:
        return ids
    budget = max(256, max_context - min_gen)
    if len(ids) <= budget:
        return ids
    # Preserve leading system/developer prompt and drop oldest middle turns first.
    head_end = 1 if msgs and msgs[0].get("role") in ("system", "developer") else 0
    head = msgs[:head_end]
    tail = msgs[head_end:]
    groups: list[list[Mapping[str, Any]]] = []
    for m in tail:
        role = m.get("role")
        if role == "tool" and groups and groups[-1][0].get("role") == "assistant":
            groups[-1].append(m)
        else:
            groups.append([m])
    while len(groups) > 1:
        groups.pop(0)
        cand = head + [m for g in groups for m in g]
        ids = _render_raw(tok, cand, tools, depth, turn_cache)
        if len(ids) <= budget:
            return ids
    # Still over budget: compress the largest remaining non-system message bodies.
    cand = [dict(m) for m in (head + [m for g in groups for m in g])]
    for _ in range(12):
        ids = _render_raw(tok, cand, tools, depth, turn_cache)
        if len(ids) <= budget:
            return ids
        candidates = [
            (len(message_text(m)), idx)
            for idx, m in enumerate(cand)
            if idx >= head_end and len(message_text(m)) > 512
        ]
        if not candidates:
            break
        size, idx = max(candidates)
        cand[idx]["content"] = _trim_middle(message_text(cand[idx]), max(256, size // 2))
    return _render_raw(tok, cand, tools, depth, turn_cache)


def _take_field(tok, element: str, ids: list[int]) -> tuple[str | None, list[int]]:
    open_id, close_id = OPEN_TAG[element], CLOSE_TAG[element]
    if ids[:1] != [open_id] or close_id not in ids:
        return None, ids
    close = ids.index(close_id)
    inner = ids[1:close]
    if any(t in STRUCTURAL for t in inner):
        return None, ids
    return decode_ids(tok, inner), ids[close + 1 :]


def _argument_value(text: str, schema: Any) -> Any:
    if schema is None or _is_string_schema(schema):
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _message_text(tok, inner: list[int]) -> str:
    _, rest = _take_field(tok, "name", inner)
    text, leftover = _take_field(tok, "content", rest)
    if text is not None and not leftover:
        return text
    if rest[:1] == [CONTENT_OPEN] and CONTENT_CLOSE not in rest:
        return decode_ids(tok, rest[1:])
    clean = [t for t in inner if t not in STRUCTURAL]
    return decode_ids(tok, clean)


def _skip_ws(tok, ids: list[int]) -> list[int]:
    pos = 0
    while pos < len(ids) and ids[pos] not in STRUCTURAL:
        if decode_ids(tok, [ids[pos]]).strip():
            break
        pos += 1
    return ids[pos:]


def _parse_call(
    tok, ids: list[int], start: int, end: int, schemas: Mapping[str, Any]
) -> ParsedToolCall | None:
    body = ids[start + 1 : end - 1]
    name, rest = _take_field(tok, "name", body)
    if not name:
        return None
    name = name.strip()
    rest = _skip_ws(tok, rest)
    if len(rest) < 2 or rest[0] != CONTENT_OPEN or rest[-1] != CONTENT_CLOSE:
        return None
    rest = rest[1:-1]
    properties = (schemas.get(name) or {}).get("properties") or {}
    arguments: dict[str, Any] = {}
    while rest:
        rest = _skip_ws(tok, rest)
        if not rest:
            break
        if rest[0] != ARG_OPEN:
            return None
        if ARG_CLOSE in rest:
            close = rest.index(ARG_CLOSE)
            inner = rest[1:close]
            rest = rest[close + 1 :]
        else:
            # Tolerate missing </arg> on the final argument right before </content>.
            inner = rest[1:]
            rest = []
        key, val_ids = _take_field(tok, "name", inner)
        if not key:
            return None
        key = key.strip()
        val_ids = _skip_ws(tok, val_ids)
        value, leftover = _take_field(tok, "content", val_ids)
        if value is None or any(t in STRUCTURAL for t in leftover) or key in arguments:
            return None
        arguments[key] = _argument_value(value, properties.get(key))
    return ParsedToolCall(
        id="call_" + secrets.token_hex(10),
        name=name,
        arguments=arguments,
        span=(start, end),
    )


def parse_completion(
    tok,
    token_ids: Sequence[int],
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> ParsedTurn:
    """Parse an INTELLECT-4 completion leniently without raising on truncation."""
    raw = [int(x) for x in token_ids]
    stop_pos = next((k for k, t in enumerate(raw) if t in (RETURN, EOS)), None)
    hit_stop = stop_pos is not None
    ids = raw if stop_pos is None else raw[:stop_pos]
    schemas = {
        str(_function(spec).get("name", "")): _function(spec).get("parameters")
        for spec in (tools or ())
    }
    reasoning: list[int] = []
    messages: list[str] = []
    calls: list[ParsedToolCall] = []
    malformed: list[str] = []
    pos = 0
    while pos < len(ids):
        token = ids[pos]
        if token not in (USER_OPEN, TOOL_OPEN):
            if token not in STRUCTURAL:
                reasoning.append(token)
            pos += 1
            continue
        closer = USER_CLOSE if token == USER_OPEN else TOOL_CLOSE
        close = next((k for k in range(pos + 1, len(ids)) if ids[k] == closer), None)
        if token == USER_OPEN:
            body = ids[pos + 1 : len(ids) if close is None else close]
            messages.append(_message_text(tok, body))
        elif close is None:
            malformed.append(decode_ids(tok, ids[pos:]))
        else:
            parsed = _parse_call(tok, ids, pos, close + 1, schemas)
            if parsed is not None:
                calls.append(parsed)
            else:
                malformed.append(decode_ids(tok, ids[pos : close + 1]))
        if close is None:
            break
        pos = close + 1
    finish = "tool_calls" if calls else ("stop" if hit_stop else "length")
    return ParsedTurn(
        content="".join(messages),
        reasoning_content=decode_ids(tok, reasoning),
        tool_calls=calls,
        malformed_calls=malformed,
        finish_reason=finish,
        hit_stop=hit_stop,
        raw_ids=raw,
    )
