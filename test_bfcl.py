"""The local simulator adapter never passes model code or a reference to the agent."""

import io
import json
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bfcl_bridge as bridge
import bfcl_pilot
import controller
import lease_capture
import observability as obs
from intellect4 import ParsedToolCall


class Bridge(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(bridge, "ROOT", root))
        self.session = "bfcl-v3-0"
        self.turn = "a" * 24
        self.cid = "call_" + "b" * 20
        self.stream = f"{self.session}/turns/{self.turn}/events.jsonl"
        self.folder = bridge.folder(self.session) / "turns" / self.turn
        self.folder.mkdir(parents=True)
        (root / "bfcl").mkdir()
        spec = {"tools": [], "owners": {"lookup": "Directory"}}
        (root / "bfcl" / (self.session + ".json")).write_text(json.dumps(spec))

    def test_id_transport(self):
        args = {"name": "'); arbitrary_python(); #"}
        tool = ParsedToolCall(self.cid, "lookup", args, (0, 12))
        (proxy,) = bridge.transport(self.stream, [tool])
        self.assertEqual(proxy.name, "python_repl")
        self.assertNotIn("arbitrary_python", proxy.arguments["code"])
        self.assertEqual(proxy.id, self.cid)
        self.assertEqual(proxy.span, tool.span)
        world = {"Directory": SimpleNamespace(lookup=lambda name: {"found": name})}
        with patch.object(bridge, "simulation", return_value=world):
            for _ in range(2):
                output = bridge.invoke(self.session, self.turn, self.cid)
                self.assertEqual(json.loads(output)["found"], args["name"])
        self.assertEqual(
            len(
                (bridge.folder(self.session) / "simulation.jsonl")
                .read_text()
                .splitlines()
            ),
            1,
        )
        history = [
            {"role": "system", "content": "unrelated harness tools"},
            {
                "role": "assistant",
                "tool_calls": [{"id": proxy.id, "function": {"name": proxy.name}}],
            },
            {"role": "tool", "tool_call_id": self.cid, "content": output},
        ]
        messages, _ = bridge.prepare(self.stream, history)
        self.assertEqual(messages[0]["content"], bridge.SYSTEM)
        self.assertEqual(messages[1]["tool_calls"][0]["function"]["name"], tool.name)
        self.assertEqual(messages[2]["name"], tool.name)
        actions = [{"id": self.cid, "ok": True}]
        bridge.actions_for(self.folder, actions)
        self.assertTrue(actions[0]["executed"])
        self.assertEqual(actions[0]["name"], tool.name)
        log = self.folder / "events.jsonl"
        log.write_text(
            "".join(
                json.dumps(
                    {"type": kind, "toolName": proxy.name, "toolCallId": self.cid}
                )
                + "\n"
                for kind in ("tool_execution_start", "tool_execution_end")
            )
        )
        out = io.StringIO()
        lease_capture.collect(bridge.ROOT / "state", out, {})
        start, end, *_ = [json.loads(row)[2] for row in out.getvalue().splitlines()]
        self.assertEqual((start["tool"], start["args"]), ("lookup", args))
        self.assertFalse(end["error"])

    def test_disallowed_calls(self):
        spec = bridge.load(self.session)
        for name in ("__class__", "bash", "python_repl"):
            _, ok = bridge.dispatch(spec, {}, {"name": name, "arguments": {}})
            self.assertFalse(ok)
        with self.assertRaises(ValueError):
            bridge.path_for("../bfcl-v3-0", self.turn, self.cid)

    def test_no_future_or_oracle(self):
        entry = {
            "id": "a",
            "involved_classes": [],
            "initial_config": {},
            "question": ["hidden"],
            "path": ["oracle"],
        }
        spec = bfcl_pilot.spec(entry, Path("."))
        self.assertFalse({"question", "path"} & spec.keys())


class Recording(unittest.TestCase):
    def test_scratch_pilot(self):
        with (
            tempfile.TemporaryDirectory() as td,
            chdir(td),
            patch.object(obs, "Device"),
            patch("shutil.disk_usage", return_value=SimpleNamespace(free=512 * obs.GIB)),
        ):
            rec = obs.Recorder({}, "engine", pilot=True)
            session = {
                "seq_id": 0,
                "pos_start": 51,
                "prompt_tokens": [5, 6],
                "max_new_tokens": 100,
            }
            with patch(
                "shutil.disk_usage", return_value=SimpleNamespace(free=16 * obs.GIB)
            ):
                self.assertEqual(
                    rec.begin("batch", [session])["window"],
                    {"slot": 0, "start": 52, "stop": 152, "layer": -1},
                )
            with (
                patch(
                    "shutil.disk_usage", return_value=SimpleNamespace(free=obs.RESERVE)
                ),
                self.assertRaises(ValueError),
            ):
                rec.begin("batch2", [session])

    def test_pilot_and_regular_workers_reserve_capture_space(self):
        cfg = {"weights": "w", "engine": "e"}
        self.assertEqual(controller.request(cfg).disk_size_gb, 512)
        req = controller.request(dict(cfg, bfcl={}))
        self.assertEqual(req.disk_size_gb, 512)
        self.assertTrue(all(m.read_only for m in req.volumes))

    def test_h100_requires_pilot(self):
        cfg = {"weights": "w", "engine": "e", "gpu_type": "H100_80GB"}
        with self.assertRaises(ValueError):
            controller.request(cfg)
        req = controller.request(dict(cfg, bfcl={}))
        self.assertEqual(req.gpu_type, "H100_80GB")
        self.assertTrue(req.spot)

    def test_parallel_deployment(self):
        import os

        import engine

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "bytes"
            src.write_bytes(bytes(range(256)) * 8192 + b"unaligned")
            parts = {}

            def accept(_sid, name, local, **kw):
                parts[name] = Path(local).read_bytes()

            controller.upload_package(
                SimpleNamespace(upload_file=accept), "test", src, parallel=True
            )
            self.assertEqual(len(parts), 3)
            self.assertEqual(
                b"".join(parts[k] for k in sorted(parts)), src.read_bytes()
            )
            with patch.dict(os.environ, {"OUTPOST_HOPPER": "1"}):
                engine.stage(src, root / "result", src.stat().st_size)
            self.assertEqual((root / "result").read_bytes(), src.read_bytes())
