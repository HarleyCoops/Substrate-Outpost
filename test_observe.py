"""No credentials, allocated disks, model or accelerator required."""

import json
import os
import struct
import tempfile
import time
import unittest
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import controller
import observability as obs
import observation_volumes as disks
import observe
import route_dataset
import routing
from common import ENGINE_SHA
from test_routing import rpc

PROFILE = json.loads(
    Path(__file__).with_name("profile.observations.example.json").read_text()
) | {"weights": "weights", "engine": "engine"}


class Volumes(unittest.TestCase):
    def test_plan(self):
        req = controller.request(PROFILE)
        self.assertEqual(
            [m.read_only for m in req.volumes], [True, True, False, False, False]
        )
        self.assertEqual(
            [m.mount_path for m in req.volumes[2:]], list(map(str, obs.MOUNTS))
        )
        self.assertGreater(3 * (obs.VOLUME_GIB * obs.GIB - obs.RESERVE), obs.TARGET)
        client = Mock()
        v = client.volumes.get.return_value
        v.namespace = "owner"
        v.visibility.value = "PRIVATE"
        v.size_gb = 8192
        with (
            patch.dict(os.environ, OUTPOST_ENGINE_SHA256=ENGINE_SHA),
            self.assertRaises(ValueError),
        ):
            disks.validate(client, req, "owner")
        with patch.dict(os.environ, OUTPOST_ENGINE_SHA256="a" * 64):
            disks.validate(client, req, "owner")
            v.size_gb = 100
            with self.assertRaises(ValueError):
                disks.validate(client, req, "owner")
            v.visibility.value = "PUBLIC"
            with self.assertRaises(ValueError):
                disks.validate(client, req, "owner")
        client.create.assert_not_called()
        client.volumes.create.assert_not_called()

    def test_bad_config(self):
        for names in [
            ["v", "v", "t"],
            ["weights", "t", "z"],
            ["x", "y"],
            ["a", "b", "../t"],
        ]:
            with self.assertRaises(ValueError):
                controller.request(PROFILE | {"observability": {"volumes": names}})
        with self.assertRaises(ValueError):
            controller.request(
                PROFILE
                | {"observability": PROFILE["observability"] | {"window": {"slot": 0}}}
            )

    def test_no_root_fallback(self):
        with (
            patch.object(obs, "MOUNTS", [Path("/nonexistent-obs-volume")]),
            self.assertRaises(ValueError),
        ):
            obs.Recorder({}, "demo")

    def test_drain_reconciles_earlier_checkpoint(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("controller.command", return_value="0"),
        ):
            client = Mock()
            root = Path(tmp)
            client.volumes.publish.side_effect = [
                SimpleNamespace(id="first"),
                SimpleNamespace(id="last"),
            ]
            with controller.capture_disks(
                client, "sandbox", root, ["disk"], time.time() + 900
            ) as manager:
                manager.tick()
                manager.tick()
                self.assertEqual(client.volumes.publish.call_count, 1)
            receipt = json.loads((root / "volume-checkpoints.json").read_bytes())
            self.assertEqual(receipt["disk"]["durable"], "last")
            self.assertTrue(receipt["disk"]["final"])
            self.assertEqual(client.wait_for_checkpoint.call_count, 2)

    def test_checkpoint_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = Mock()
            client.volumes.publish.side_effect = [
                SimpleNamespace(id=x) for x in ("one", "two", "three")
            ]
            client.wait_for_checkpoint.side_effect = [None, TimeoutError(), None]
            ck = disks.Checkpoints(client, "sandbox", Path(tmp), ["a", "b", "c"])
            with self.assertRaises(ValueError):
                ck.finish(time.time() + 10, True)
            receipt = json.loads((Path(tmp) / "volume-checkpoints.json").read_bytes())
            self.assertTrue(receipt["a"]["final"])
            self.assertFalse(receipt["b"]["final"])
            self.assertEqual(receipt["b"]["pending"], "two")
            self.assertEqual(receipt["c"]["durable"], "three")


def fake(cmd, **kwargs):
    row = rpc(cmd, **kwargs)
    if "observation" not in kwargs:
        return row
    path = Path(kwargs["observation"]["path"])
    with path.open("wb") as f:
        f.write(b"I4OBS001")
        for slot, pos, *_ in routing.PACKET.iter_unpack(
            Path(kwargs["trace_out"]).read_bytes()
        ):
            for l in range(43):
                for k, n in [(1, 513 if l < 3 else 1538), (5, 4096), (6, 16384)]:
                    f.write(observe.HEADER.pack(k, slot, pos, l, n * 4))
                    f.write(struct.pack("<f", 1.0) * n)
            data = json.dumps(
                {
                    "logp": -1,
                    "entropy_nats": 2,
                    "top_margin": 1,
                    "stop_mass": 0.1,
                    "selected": row["generated_tokens"][pos],
                }
            ).encode()
            f.write(observe.HEADER.pack(2, slot, pos, -1, len(data)) + data)
    row["observation"] = {
        "bytes": path.stat().st_size,
        "layers": [3] * 43,
        "predictions": 3,
        "error": "",
    }
    return row


class Recording(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.enterContext(chdir(td.name))
        self.rec = obs.Recorder.__new__(obs.Recorder)
        self.rec.pilot = False
        self.rec.target = obs.TARGET
        self.rec.used = self.rec.skipped = self.rec.completed = 0
        self.rec.roots = [Path("volume")]
        self.rec.roots[0].mkdir()
        self.rec.default_window = {}
        self.rec.repeat_layer = 42
        self.rec.run = "test"
        self.rec.engine = ENGINE_SHA
        self.rec.device = Mock()
        self.rec.device.sample.return_value = {"energy_mj": None}
        self.generate = routing.TracedRPC(fake, ENGINE_SHA, self.rec)
        self.query = {
            "cmd": "generate",
            "seq_id": 0,
            "prompt_tokens": [1],
            "pos_start": 0,
            "max_new_tokens": 3,
        }

    def test_reserve_continues_inference(self):
        with patch("shutil.disk_usage", return_value=SimpleNamespace(free=obs.RESERVE)):
            out = self.generate(**self.query)
        self.assertTrue(out["route_id"])
        self.assertEqual(self.rec.skipped, 1)
        self.assertFalse(list(self.rec.roots[0].iterdir()))

    def test_aligned_frames(self):
        db = route_dataset.database(Path("."))
        self.addCleanup(db.close)
        with patch(
            "shutil.disk_usage",
            return_value=SimpleNamespace(free=obs.RESERVE + obs.GIB),
        ):
            for i in range(2):
                out = self.generate(**self.query)
                self.assertNotIn("observation", out)
                routing.link(out, "task", "call", [(str(i), 0, 2)])
                db.execute(
                    "insert into events values (?,?,?,?)",
                    (
                        "task",
                        2 * i,
                        2 * i,
                        json.dumps(
                            {
                                "event": "tool_execution_start",
                                "call": str(i),
                                "tool": "python",
                                "args": {"private": 1},
                            }
                        ),
                    ),
                )
                db.execute(
                    "insert into events values (?,?,?,?)",
                    (
                        "task",
                        2 * i + 1,
                        2 * i + 1,
                        json.dumps(
                            {
                                "event": "tool_execution_end",
                                "call": str(i),
                                "error": False,
                                "output": "private",
                            }
                        ),
                    ),
                )
        for i, line in enumerate(Path("routing/index.jsonl").read_text().splitlines()):
            obj = json.loads(line)
            self.assertNotIn("volume", line)
            if obj["event"] == "packet":
                gid = obj["generation"]
                db.execute(
                    "insert into packets values(?,?,?,?,?)",
                    (gid, 0, 1, 3, Path(f"routing/{gid}.bin").read_bytes()),
                )
                db.execute(
                    "insert into forwards values(?,?,?)",
                    (gid, struct.pack("<4I", *obj.pop("tokens")), b""),
                )
            db.execute(
                "insert into events values(?,?,?,?)",
                ("@routing", i, i, json.dumps(obj)),
            )
        (report,) = observe.comparisons(db, self.rec.roots, 42, {})
        self.assertNotIn("private", json.dumps(report))
        self.assertAlmostEqual(report["numerical"]["ffn_cos"], 1)
        self.assertEqual(report["numerical"]["current"]["frame_logp"], -2)
        self.assertEqual(report["learned"]["comparisons"], 80)
        self.assertEqual(report["hash"]["comparisons"], 6)
        path = next(Path("volume").glob("*.obs"))
        self.assertEqual(observe.inspect(path, 0, 0, 42)["ids"], list(range(6)))
        path.write_bytes(b"I4OBS001" + bytes(7))
        with self.assertRaises(ValueError):
            list(observe.frames(path))
        with self.assertRaises(ValueError):
            observe.checked(path)

    def test_repeat_trigger(self):
        call = [128006, 128008, 3, 128009, 128010, 128011, 128007, 128016]
        result = [128000, 128006, 128008, 3, 128009, 128010, 128011, 128007, 128001]
        tokens = call + result + call + result
        request = self.query | {"prompt_tokens": tokens}
        self.assertEqual(
            obs.repeat_window([request], 42),
            {"slot": 0, "layer": 42, "start": len(tokens) - 1, "stop": len(tokens) + 2},
        )
        tokens[2] = 4
        self.assertIsNone(obs.repeat_window([request], 42))
        self.assertIsNone(
            obs.repeat_window([self.query | {"prompt_tokens": result * 2}], 42)
        )

    def test_power_and_comparison(self):
        def measure(a, b):
            return obs.hardware({"energy_mj": a}, {"energy_mj": b}, 4)

        self.assertEqual(measure(0, 4184000)["kcal"], 1)
        self.assertEqual(measure(1000, 9000)["joules_per_generated_token"], 2)
        self.assertIsNone(measure(None, 0)["joules"])
        self.assertIsNone(measure(2, 1)["joules"])
        a = bytes(range(6)) * 43
        h, l = observe.churn([a], [a[:18] + bytes(range(6, 12)) * 40])
        self.assertEqual(h["changed"], 0)
        self.assertEqual(l["changed"], 1)
        self.assertEqual(l["retention"], 0)
