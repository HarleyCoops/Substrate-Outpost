"""Offline tests for the regular Outpost launch and full-recording path."""

import json
import os
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bundle
import common
import controller
import observability as obs
import observe
import routing
from test_routing import rpc


class CapturePolicy(unittest.TestCase):
    def test_basic_launch_and_explicit_opt_out(self):
        profile = {"weights": "weights", "engine": "engine"}
        cfg = obs.config(profile)
        self.assertEqual(cfg, {"mode": "full", "disk_gib": 512})
        self.assertEqual(controller.request(profile).disk_size_gb, 512)
        self.assertEqual(len(controller.request(profile).volumes), 2)
        small = profile | {"observability": {"mode": "routes"}}
        self.assertIsNone(obs.config(small))
        self.assertEqual(controller.request(small).disk_size_gb, 110)
        for bad in (
            False,
            None,
            {"mode": "ful"},
            {"mode": "routes", "disk_gib": 512},
            {"mode": "full", "repeat_layer": 42},
            {"disk_gib": 110},
            {"disk_gib": True},
        ):
            with self.subTest(config=bad), self.assertRaises(ValueError):
                obs.config(profile | {"observability": bad})

    def test_preflight_checks_pin_and_worker_files(self):
        files = {}

        def add(name, raw, executable=False):
            files[name] = raw

        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, clear=True):
            binary = Path(d) / "daemon"
            with (
                patch.object(bundle, "LOCAL_DAEMON", binary),
                self.assertRaisesRegex(ValueError, "OUTPOST_DAEMON"),
            ):
                bundle.recording_files(add, {})
            binary.write_bytes(b"inert test executable")
            with self.assertRaisesRegex(ValueError, "pin mismatch"):
                bundle.recording_files(add, {"daemon": str(binary)})
            os.environ["OUTPOST_ENGINE_SHA256"] = common.LEGACY_ENGINE_SHA
            with self.assertRaisesRegex(ValueError, "routes-only"):
                bundle.recording_files(add, {})
            files.clear()
            bundle.recording_files(add, {"observability": {"mode": "routes"}})
            self.assertEqual(set(files), {"observability.json"})
            os.environ["OUTPOST_ENGINE_SHA256"] = common.digest(binary)
            bundle.recording_files(add, {"daemon": str(binary)})
            self.assertEqual(files["bundled-daemon"], binary.read_bytes())
            self.assertIn("qualify.py", files)
            self.assertIn("observe.py", bundle.WORKER_FILES)
            self.assertEqual(json.loads(files["observability.json"])["mode"], "full")


def write_frames(path, slot, start, end, tokens, fault=""):
    # Sparse payloads exercise actual I4OBS001 frame sizes without GPU access.
    first = end - len(tokens)
    with path.open("wb") as f:
        f.write(b"I4OBS001")

        def frame(kind, p, layer, count):
            f.write(observe.HEADER.pack(kind, slot, p, layer, count * 4))
            f.seek(count * 4 - 1, 1)
            f.write(b"\0")

        for pos in range(start, end):
            for layer in range(43):
                frame(1, pos, layer, 513 if layer < 3 else 1538)
                frame(5, pos, layer, 4096)
                if fault != "residual":
                    frame(6, pos, layer, 16384)
                if pos >= first and fault != "vector":
                    frame(3, pos, layer, 149504)
            if pos < first:
                continue
            row = json.dumps(
                {"selected": tokens[pos - first] + int(fault == "token"), "logp": -0.5}
            ).encode()
            f.write(observe.HEADER.pack(2, slot, pos, -1, len(row)))
            f.write(row)
            if fault != "logits":
                frame(4, pos, -1, 129280)
            if fault == "duplicate":
                frame(4, pos, -1, 129280)


def full_rpc(cmd, **kw):
    reply = rpc(cmd, **kw)
    if cmd == "generate":
        cfg = kw["observation"]
        path = Path(cfg["path"])
        write_frames(
            path,
            kw["seq_id"],
            kw["pos_start"],
            reply["pos_end"],
            reply["generated_tokens"],
        )
        reply["observation"] = {
            "bytes": path.stat().st_size,
            "layers": [reply["pos_end"] - kw["pos_start"]] * 43,
            "predictions": 3,
            "error": "",
        }
    return reply


class FullCapture(unittest.TestCase):
    def setUp(self):
        td = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(td))
        self.enterContext(patch.object(obs, "Device"))
        self.enterContext(patch.object(obs, "hardware", return_value={}))
        self.enterContext(
            patch("shutil.disk_usage", return_value=SimpleNamespace(free=20 * obs.GIB))
        )
        self.rec = obs.Recorder(obs.config({}), common.ENGINE_SHA)
        self.gpu = routing.TracedRPC(full_rpc, common.ENGINE_SHA, self.rec)
        self.job = {
            "seq_id": 0,
            "prompt_tokens": [0, 7, 8],
            "pos_start": 0,
            "max_new_tokens": 4,
        }

    def test_all_slots_are_covered(self):
        reply = self.gpu(
            cmd="generate_concurrent", sessions=[self.job, self.job | {"seq_id": 1}]
        )
        self.assertTrue(reply["serialized"])
        self.assertEqual(self.rec.completed, 2)
        for path in self.rec.roots[0].glob("*.obs"):
            m = observe.checked(path)
            (s,) = m["sessions"]
            self.assertEqual(
                m["window"], {"slot": s["slot"], "start": 2, "stop": 6, "layer": -1}
            )
            self.assertEqual(
                m["coverage"],
                {
                    "layers": 215,
                    "predictions": 3,
                    "vector_layers": 129,
                    "vocabulary_rows": 3,
                },
            )
            self.assertEqual(s["generation"], reply["sessions"][s["slot"]]["route_id"])
        self.assertEqual(
            json.loads(Path("observation-status.json").read_bytes())["coverage"][
                "predictions"
            ],
            6,
        )

    def test_cached_position_and_incomplete_payload(self):
        packet = self.rec.begin("example", [self.job | {"pos_start": 10, "seq_id": 2}])
        self.assertEqual(
            packet["window"], {"slot": 2, "start": 12, "stop": 16, "layer": -1}
        )
        p = Path(packet["path"])
        for fault in ("vector", "logits", "residual", "duplicate", "token"):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                write_frames(p, 2, 10, 13, [1], fault)
                obs.check_frames(p, 2, 10, 13, [1])
        write_frames(p, 2, 10, 13, [1])
        self.assertEqual(obs.check_frames(p, 2, 10, 13, [1])["layers"], 129)

    def test_full_never_silently_downgrades(self):
        with (
            patch(
                "shutil.disk_usage", return_value=SimpleNamespace(free=obs.RESERVE + 1)
            ),
            self.assertRaisesRegex(ValueError, "full capture blocked"),
        ):
            self.gpu(cmd="generate", **self.job)
        self.assertFalse(Path("routing/index.jsonl").exists())
        self.assertEqual(self.rec.skipped, 1)
        self.assertFalse(list(self.rec.roots[0].glob("*.obs")))
