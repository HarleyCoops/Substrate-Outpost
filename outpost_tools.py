"""Reviewed connectors executed in Prime Agent's own Python kernel on the worker."""

import io
import json
import tempfile
from pathlib import Path

PROFILE = "workspacealberta"
REPOSITORY = "WarreAndVavasour/WorkspaceAlberta"
HOST = "elbowsupknivesout.warreandvavasour.com"
HOSTS = ["github.com", HOST]
SETTINGS = {"mcpServers": {PROFILE: {"type": "http", "url": f"https://{HOST}/mcp"}}}
# Read-only, anonymous operations. Never grant new capabilities on discovery alone.
READ = frozenset(
    [
        "get_server_guide",
        "search_contracts",
        "get_contract_details",
        "list_upcoming_deadlines",
        "summarize_contracts",
        "search_opportunities",
        "get_opportunity_details",
        "list_deadlines",
        "daily_bid_brief",
        "search_alberta_opportunities",
        "get_alberta_opportunity_details",
        "list_alberta_deadlines",
        "summarize_alberta_opportunities",
    ]
)


def spec(tool_name, about, **fields):
    return {
        "name": tool_name,
        "description": about,
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                k: {"type": "string", "description": v} for k, v in fields.items()
            },
            "required": list(fields),
        },
    }


TOOLS = (
    spec(
        "git_clone",
        f"Clone public {REPOSITORY} HEAD into repo/ on this machine.",
        repo="WorkspaceAlberta",
    ),
    spec(
        "mcp_connect",
        "Connect and list available live MCP tools and parameters. * means required.",
        server=PROFILE,
    ),
    spec(
        "mcp_schema",
        "Get one live tool's input schema and description.",
        name="MCP tool name",
    ),
    spec(
        "mcp_call",
        "Execute one of the tools returned by mcp_connect.",
        request='One JSON string of the form {"name":"TOOL_NAME","arguments":{}}',
    ),
)


def adapter(name, args):
    """Turn parsed model fields into a fixed function call, never interpolate code."""
    if name in READ:
        return adapter(
            "mcp_call", {"request": json.dumps({"name": name, "arguments": args})}
        )
    spec = next((s for s in TOOLS if s["name"] == name), None)
    if spec is None or not isinstance(args, dict):
        raise ValueError("Unknown tool")
    keys = set(spec["parameters"]["required"])
    if set(args) != keys or not all(isinstance(v, str) for v in args.values()):
        raise ValueError(f"Expected string fields {sorted(keys)}")
    if name == "git_clone" and args["repo"].lower() not in {
        "workspacealberta",
        REPOSITORY.lower(),
        f"https://github.com/{REPOSITORY}".lower(),
        f"https://github.com/{REPOSITORY}.git".lower(),
    }:
        raise ValueError("Only WorkspaceAlberta is enabled")
    if name == "mcp_connect" and args["server"].lower() != PROFILE:
        raise ValueError(f"Use server {PROFILE}")
    if name == "mcp_schema" and args["name"] not in READ:
        raise ValueError("Select a read-only tool from mcp_connect")
    if name == "mcp_call":
        decode_request(args["request"])
    return {
        "code": f"from outpost_tools import execute\nprint(await execute({name!r}, {args!r}))"
    }


def decode_request(request):
    data = json.loads(request)
    if not isinstance(data, dict) or set(data) not in ({"name"}, {"name", "arguments"}):
        raise ValueError("Expected name and arguments")
    if not isinstance(data["name"], str) or data["name"] not in READ:
        raise ValueError("Select a read-only tool from mcp_connect")
    params = data.get("arguments", {})
    if not isinstance(params, dict) or len(params) > 64:
        raise ValueError("arguments must be a JSON object with at most 64 keys")
    return data["name"], params


def discovered(reply):
    """Advertise the reviewed subset returned by the live Prime MCP connection."""
    try:
        catalog = json.loads(reply)["tools"]
    except (ValueError, KeyError, TypeError):
        return ()
    if not isinstance(catalog, dict):
        return ()
    result = []
    for name, fields in catalog.items():
        if name not in READ or not isinstance(fields, list):
            continue
        props = {
            k.rstrip("*"): {"type": "string"}
            for k in fields
            if isinstance(k, str) and k.rstrip("*").isidentifier()
        }
        result.append(
            {
                "name": name,
                "description": "Live WorkspaceAlberta MCP operation.",
                "parameters": {
                    "type": "object",
                    "properties": props,
                    "required": [k for k in props if k + "*" in fields],
                },
            }
        )
    return tuple(result)


def clone():
    from dulwich import porcelain
    from dulwich.config import ConfigDict
    from dulwich.object_store import iter_tree_contents

    dest = Path("repo")
    if dest.exists() or dest.is_symlink():
        raise ValueError("repo/ already exists")
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        root = Path(tmp) / "files"
        root.mkdir()
        with porcelain.clone(
            f"https://github.com/{REPOSITORY}.git",
            target=Path(tmp) / "git",
            checkout=False,
            depth=1,
            config=ConfigDict(),
            errstream=io.BytesIO(),
        ) as repo:
            sha = repo.head()
            total = count = 0
            for item in iter_tree_contents(repo.object_store, repo[sha].tree):
                parts = item.path.decode().split("/")
                if (
                    item.mode not in (0o100644, 0o100755)
                    or any(
                        p in ("", ".", "..", ".git", ".env", ".ssh", ".netrc")
                        or "\\" in p
                        or not p.isprintable()
                        for p in parts
                    )
                    or len(parts) >= 30
                ):
                    raise ValueError("unsafe repository entry")
                data = repo[item.sha].data
                total += len(data)
                count += 1
                if total > 512 * 1024**2 or count > 20000:
                    raise ValueError("repository exceeds limits")
                path = root.joinpath(*parts)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as file:
                    file.write(data)
        root.rename(dest)
    return {"commit": sha.decode(), "files": count, "path": "repo/"}


async def execute(name, args):
    from rlm import mcp

    adapter(name, args)
    if name == "git_clone":
        data = clone()
    else:
        live = {
            t["name"]: t for t in await mcp.list_tools(PROFILE) if t["name"] in READ
        }
        if name == "mcp_connect":
            data = {
                "tools": {},
                "usage": "Call these tools directly by their names. A * marks required fields.",
            }
            for key, t in live.items():
                schema = t["inputSchema"]
                data["tools"][key] = [
                    k + ("*" if k in schema.get("required", []) else "")
                    for k in schema.get("properties", {})
                ]
        elif name == "mcp_schema":
            tool = live[args["name"]]
            schema = tool["inputSchema"]
            data = {
                "name": tool["name"],
                "usage": "Run with mcp_call using one request JSON string. This schema is documentation only.",
                "description": tool.get("description", "")[:220],
                "required": schema.get("required", []),
                "properties": {
                    k: {
                        f: v[f]
                        for f in ("type", "enum", "default", "minimum", "maximum")
                        if f in v
                    }
                    for k, v in schema.get("properties", {}).items()
                },
            }
        else:
            tool, params = decode_request(args["request"])
            if tool not in live:
                raise ValueError("Not in server inventory")
            from jsonschema import ValidationError, validate

            schema = live[tool]["inputSchema"]
            for key, value in list(params.items()):
                kind = schema.get("properties", {}).get(key, {}).get("type")
                if isinstance(value, str) and kind in (
                    "integer",
                    "number",
                    "boolean",
                    "array",
                    "object",
                ):
                    params[key] = json.loads(value)
            try:
                validate(params, schema)
            except ValidationError as exc:
                raise ValueError(exc.message[:240]) from None
            data = await mcp.call_tool(PROFILE, tool, params)
    text = json.dumps(data, ensure_ascii=False)
    return (text if len(text) <= 2600 else text[:2550] + " … [truncated]").replace(
        "<", "‹"
    )
