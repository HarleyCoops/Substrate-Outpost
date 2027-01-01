"""Offline behavior checks with measured-frame-shaped fixtures, no model or lease."""

import json
import tempfile
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import controller
import gsm8k
import routing
import watch
from common import ENGINE_SHA, save
from test_routing import IDS, rpc


class Watch(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.enterContext(chdir(temp.name))
        self.query = {
            "cmd": "generate",
            "seq_id": 0,
            "prompt_tokens": [1],
            "pos_start": 0,
            "max_new_tokens": 3,
        }

    def test_slot_position_and_batch(self):
        def generate(cmd, **kw):
            if cmd != "generate":
                return rpc(cmd, **kw)
            self.assertIn("scores_out", kw)
            cfg = kw["observation"]
            self.assertNotIn("path", cfg)
            batch = cfg["batch"]
            root = Path(cfg["live"])
            save(
                root / "0.json",
                {"batch": batch, "position": 2, "selected": 47, "slot": 0},
            )
            for pos in (1, 2):
                row = (
                    [0.2] * 6
                    + [0.0] * 35
                    + [3, 4, 5, -1, 0.1, 99]
                    + [783, 0.5, 0.25, 2048, 0, 0, 0, 0, 0, 0] * 7
                )
                data = watch.FRAME.pack(batch.encode(), 0, pos, IDS, *row * 43)
                (root / f"0-{pos}.frame").write_bytes(data)
            live = watch.decode(watch.packet(0, 0))
            self.assertEqual(live["state"]["status"], "running")
            self.assertNotIn("selected", live["prediction"])
            self.assertEqual(live["layers"][42]["swiglu"][0]["peak_index"], 783)
            self.assertEqual(live["layers"][0]["input"], 99)
            self.assertIn("783", watch.render(live, 42, False))
            return rpc(cmd, **kw) | {"observation": {"error": ""}}

        traced = routing.TracedRPC(generate, ENGINE_SHA, live=True)
        reply = traced(**self.query)
        routing.link(reply, "task", "call", [("test", 0, 2)], tool="python_repl")
        report = watch.decode(watch.packet(0, 1))
        self.assertEqual(report["position"], 1)
        self.assertEqual(report["activity"]["tool"], "python_repl")
        self.assertEqual(report["state"]["generation"], reply["route_id"])
        self.assertNotIn("prediction", report)
        self.assertNotIn("frame", watch.packet(1, 0))
        watch.mark(0, report["state"] | {"batch": "b" * 32})
        self.assertNotIn("frame", watch.packet(0, 0))

    def test_legacy(self):
        traced = routing.TracedRPC(rpc, ENGINE_SHA, live=False)
        traced(**self.query)
        report = watch.decode(watch.packet(0, 0))
        self.assertEqual(report["state"]["ids"], list(IDS))
        self.assertIn("routes only", watch.render(report, 42, False))
        self.assertNotIn("layers", report)

    def test_watch_ends_when_controller_releases_worker(self):
        args = controller.cli(["watch", "--once", "--json"])
        Path("stop").touch()
        err = controller.SandboxNotRunningError("sandbox")
        with (
            patch.object(controller, "command", side_effect=err),
            redirect_stderr(StringIO()) as log,
            redirect_stdout(StringIO()) as data,
        ):
            controller.submit(None, "sandbox", Path.cwd(), args)
        self.assertIn("worker was released", log.getvalue())
        self.assertEqual(data.getvalue(), "")

    def test_watch_reports_unexpected_disconnect(self):
        args = controller.cli(["watch", "--once"])
        err = controller.SandboxNotRunningError("sandbox")
        with patch.object(controller, "command", side_effect=err):
            with self.assertRaisesRegex(SystemExit, "Live view interrupted"):
                controller.submit(None, "sandbox", Path.cwd(), args)

    def test_cli(self):
        for live in (True, False):
            self.assertEqual(
                controller.cli(["watch", "--back", "15"], live=live).back, 15
            )
            self.assertEqual(controller.cli(["gsm8k"], live=live).count, 3)


class Pilot(unittest.TestCase):
    def test_grade(self):
        for value in ("1,234", "abc\n#### 1,234", "1234.00"):
            self.assertEqual(gsm8k.number(value), 1234)
        for value in ("1234.3", "12,34", "", "1234 or 90", "#### 20 dollars"):
            self.assertIsNone(gsm8k.number(value))

    def test_key_stays_local_and_grade_is_independent(self):
        requests = []

        def ask(job):
            requests.append(job)
            return {
                "ok": True,
                "answer": "#### 12" if len(requests) == 1 else "#### 100",
                "verified": True,
                "errors": 0,
                "calls": 1,
                "turns": [{"route_id": "x", "samples": 3}],
            }

        args = controller.cli(["gsm8k", "--count", "2"])
        data = [{"question": "How many?", "answer": "private solution\n#### 12"}] * 2
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(gsm8k, "dataset", return_value=data),
            redirect_stdout(StringIO()),
        ):
            run = gsm8k.run(args, Path(d), ask)
            self.assertEqual(run["correct"], 1)
            self.assertEqual(
                run, json.loads(next(Path(d).rglob("pilot.json")).read_text())
            )
        self.assertNotEqual(requests[0]["session"], requests[1]["session"])
        self.assertNotIn("private solution", json.dumps(requests))
        self.assertNotIn("#### 12", json.dumps(requests))
        self.assertEqual(run["results"][1]["status"], "wrong")
