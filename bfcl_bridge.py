"""BFCL v3 base pilot. Prime Agent transports calls to local simulators by ID."""

import copy
import fcntl
import importlib
import json
import re
import time
from dataclasses import replace
from pathlib import Path

from common import check, save

ROOT = Path(__file__).resolve().parent
MODULES = {
    "GorillaFileSystem": "gorilla_file_system",
    "TwitterAPI": "posting_api",
    "TicketAPI": "ticket_api",
}
SYSTEM = (
    "Use the provided simulated tools to carry out each user request. "
    "Inspect results, correct errors, and continue until the task is done. "
    "Use one function at a time when the next action depends on its result. "
    "Never invent tool results. Answer concisely when finished."
)


def folder(session):
    check(re.fullmatch(r"bfcl-v3-[0-4]", session), "unknown pilot scenario")
    return ROOT / "state" / session


def load(session):
    folder(session)
    return json.loads((ROOT / "bfcl" / (session + ".json")).read_bytes())


def simulation(case):
    instances = {}
    for name in case["involved_classes"]:
        module = importlib.import_module(
            "bfcl_eval.eval_checker.multi_turn_eval.func_source_code." + MODULES[name]
        )
        obj = getattr(module, name)()
        obj._load_scenario(
            copy.deepcopy(case["initial_config"].get(name, {})), long_context=False
        )
        instances[name] = obj
    return instances


def dispatch(case, instances, call):
    """Only public functions from the scenario's supplied schemas are callable."""
    name, args = call["name"], call["arguments"]
    try:
        if name.startswith("_") or name not in case["owners"]:
            raise ValueError("unknown function")
        if not isinstance(args, dict):
            raise TypeError("expected named arguments")
        result = getattr(instances[case["owners"][name]], name)(**args)
        ok = not (isinstance(result, dict) and "error" in result)
        return (json.dumps(result) if isinstance(result, dict) else str(result)), ok
    except Exception as exc:  # noqa: BLE001 - report simulator errors as tool feedback
        return f"Error during execution: {exc}", False


def path_for(session, turn, cid):
    check(re.fullmatch("[0-9a-f]{24}", turn), "invalid turn")
    check(re.fullmatch("call_[0-9a-f]{20}", cid), "invalid call ID")
    return folder(session) / "turns" / turn / ("bfcl-" + cid + ".json")


def invoke(session, turn, cid):
    """Prime's Python tool sees fixed code and three trusted IDs, never model code."""
    path = path_for(session, turn, cid)
    call = json.loads(path.read_bytes())
    case = load(session)
    with (folder(session) / "simulation.jsonl").open("a+") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        log.seek(0)
        world = simulation(case)
        for line in log:
            prior = json.loads(line)
            if prior["id"] == cid:
                return prior["output"]
            dispatch(case, world, prior)
        output, ok = dispatch(case, world, call)
        call.update(turn=turn, output=output, ok=ok, time_ns=time.time_ns())
        log.write(json.dumps(call) + "\n")
        log.flush()
        save(path, call)
        return output


def prepare(stream, messages):
    session, _, _turn, _ = stream.split("/")
    case = load(session)
    items = [{"role": "system", "content": SYSTEM}]
    names = {}
    for m in copy.deepcopy(messages):
        if m["role"] in ("system", "developer"):
            continue
        for tc in m.get("tool_calls") or ():
            cid = tc["id"]
            check(re.fullmatch("call_[0-9a-f]{20}", cid), "unexpected transport ID")
            (path,) = (folder(session) / "turns").glob("*/bfcl-" + cid + ".json")
            data = json.loads(path.read_bytes())
            names[cid] = data["name"]
            tc["function"] = {
                "name": data["name"],
                "arguments": json.dumps(data["arguments"]),
            }
        if m["role"] == "tool":
            m["name"] = names[m["tool_call_id"]]
        items.append(m)
    return items, case["tools"]


def transport(stream, calls):
    session, _, turn, _ = stream.split("/")
    result = []
    for c in calls:
        path = path_for(session, turn, c.id)
        save(path, {"id": c.id, "name": c.name, "arguments": c.arguments})
        code = (
            f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
            f"from bfcl_bridge import invoke; print(invoke({session!r}, {turn!r}, {c.id!r}))"
        )
        result.append(replace(c, name="python_repl", arguments={"code": code}))
    return result


def actions_for(turn_folder, actions):
    for a in actions:
        record = path_for(turn_folder.parent.parent.name, turn_folder.name, a["id"])
        data = json.loads(record.read_bytes())
        a.update(
            name=data["name"], arguments=data["arguments"], transport="python_repl"
        )
        a["ok"] = a["ok"] and data.get("ok", False)
        a["executed"] = "output" in data
        if a["executed"]:
            a["output"] = data["output"]
            a["time_ns"] = data["time_ns"]
    actions.sort(key=lambda a: a.get("time_ns", 0))
