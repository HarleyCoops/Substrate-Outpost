"""Narrow policy for the upstream python_repl. No subprocess or shell commands."""

import ast
import re
from pathlib import Path


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def label(s):
    require(
        isinstance(s, str) and re.fullmatch(r"[a-zA-Z0-9][\w-]{0,47}", s, re.ASCII),
        "bad session or request id",
    )
    return s


def safe(root, name):
    require(
        isinstance(name, str)
        and 0 < len(name) <= 240
        and "\\" not in name
        and not Path(name).is_absolute(),
        "not a relative path",
    )
    p = root
    for part in name.split("/"):
        if part == ".":
            continue
        require(
            part and not part.startswith(".") and all(c.isprintable() for c in part),
            "hidden or invalid component",
        )
        p = p / part
        require(not p.is_symlink(), "symlink")
    require(p.resolve().is_relative_to(root.resolve()), "outside workspace")
    return p


def literal(node):
    require(
        isinstance(node, ast.Constant) and isinstance(node.value, str),
        "literal string required",
    )
    return node.value


def arithmetic(x):
    if isinstance(x, ast.Constant):
        return type(x.value) is int and abs(x.value) < 10**12
    return (
        isinstance(x, ast.BinOp)
        and isinstance(x.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod))
        and arithmetic(x.left)
        and arithmetic(x.right)
    )


def call(x):
    return isinstance(x, ast.Call) and not x.keywords


def authorize(root, name, args):
    require(
        name == "python_repl" and isinstance(args, dict) and set(args) == {"code"},
        "only python_repl(code)",
    )
    code = args["code"]
    require(
        isinstance(code, str) and 0 < len(code) <= 10000 and "\x00" not in code,
        "invalid code size",
    )
    try:
        body = ast.parse(code).body
    except (SyntaxError, RecursionError) as e:
        raise ValueError("syntax") from e
    listing = len(body) == 2 and ast.dump(body[0]) == ast.dump(
        ast.parse("import os").body[0]
    )
    require(
        (len(body) == 1 or listing) and isinstance(body[-1], ast.Expr),
        "single expression required",
    )
    x = body[-1].value
    printed = (
        call(x)
        and isinstance(x.func, ast.Name)
        and x.func.id == "print"
        and len(x.args) == 1
    )
    if printed:
        x = x.args[0]
    if listing:
        require(
            printed
            and call(x)
            and isinstance(x.func, ast.Attribute)
            and isinstance(x.func.value, ast.Name)
            and x.func.value.id == "os"
            and x.func.attr == "listdir"
            and len(x.args) <= 1,
            "only listdir",
        )
        p = safe(root, literal(x.args[0]) if x.args else ".")
        require(
            p.is_dir() and len(list(p.iterdir())) <= 300, "list a smaller directory"
        )
        return
    if printed and len(code) <= 220 and arithmetic(x):
        return
    require(call(x) and isinstance(x.func, ast.Attribute), "file operation required")
    op = x.func.attr
    handle = x.func.value
    require(
        call(handle)
        and isinstance(handle.func, ast.Name)
        and handle.func.id == "open"
        and len(handle.args) in (1, 2),
        "open required",
    )
    p = safe(root, literal(handle.args[0]))
    mode = literal(handle.args[1]) if len(handle.args) == 2 else "r"
    if op == "read":
        require(
            printed and mode == "r" and p.is_file() and len(x.args) <= 1,
            "read text file",
        )
        if x.args:
            n = x.args[0]
            require(
                isinstance(n, ast.Constant)
                and type(n.value) is int
                and 0 < n.value <= 4096,
                "read 1..4096 characters",
            )
        else:
            require(p.stat().st_size <= 4096, "use read(2048) on longer files")
        return
    require(
        op == "write" and mode in ("w", "a", "x") and len(x.args) == 1,
        "write text only",
    )
    require(
        p.parent.is_dir() and (not p.exists() or p.is_file()),
        "missing parent or not a file",
    )
    allowed = {".txt", ".md", ".json", ".csv", ".tex", ".srt"}
    if p.parent != root:
        allowed.update({".py", ".toml", ".yaml", ".yml", ".svg"})
    require(p.suffix in allowed, "write scripts under artifacts/ or repo/")
    require(
        (p.stat().st_size if mode == "a" and p.exists() else 0)
        + len(literal(x.args[0]).encode())
        <= 256 * 1024,
        "file limit",
    )
