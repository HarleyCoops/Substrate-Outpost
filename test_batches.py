import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

import batches


class TestBatches(unittest.TestCase):
    def test_four_callers_one_batch(self):
        commands = []

        def rpc(cmd, **kw):
            commands.append(cmd)
            if cmd == "clear_seq":
                self.assertEqual(kw["seq_id"], -1)
                return {}
            self.assertEqual(cmd, "generate_concurrent")
            rows = []
            for s in kw["sessions"]:
                self.assertEqual(s["stop_tokens"], [128016, 1])
                rows.append(
                    {
                        "seq_id": s["seq_id"],
                        "generated_tokens": [s["prompt_tokens"][0], 1],
                        "pos_start": 0,
                        "pos_end": len(s["prompt_tokens"]) + 1,
                    }
                )
            return {"sessions": rows[::-1]}

        gate = threading.Barrier(4)
        with (
            batches.Batcher(rpc, 0.5) as generate,
            ThreadPoolExecutor(max_workers=4) as pool,
        ):

            def submit(i):
                gate.wait(2)
                return generate([i] * i, 8, False)

            results = list(pool.map(submit, range(1, 5)))
            self.assertEqual(generate.largest, 4)
        self.assertEqual([r[0][0] for r in results], [1, 2, 3, 4])
        self.assertEqual(len({r[1]["batch_id"] for r in results}), 1)
        self.assertEqual(commands, ["clear_seq", "generate_concurrent"])

    def test_bad_results_rejected(self):
        def rpc(cmd, **kw):
            return {"sessions": [{"seq_id": 0}] * 2}

        with self.assertRaisesRegex(ValueError, "duplicate"):
            batches.generate_batch(rpc, [([10], 2, False)] * 2)

    def test_cache_isolation_and_invalidations(self):
        sent = []
        fail = False

        def rpc(cmd, **s):
            if cmd == "clear_seq":
                return {}
            sent.append(s)
            if fail:
                raise ValueError("daemon reset")
            return dict(
                generated_tokens=[373, 128016], pos_start=s["pos_start"],
                pos_end=s["pos_start"] + len(s["prompt_tokens"]) + 1,
                ttft_ms=2, prefill_ms=2, decode_span_ms=1, total_ms=3,
            )

        with batches.Batcher(rpc, 0) as b:
            a, other = b.for_ask(), b.for_ask()
            out, _ = a([1, 2], 8, False)
            full = [1, 2, *out, 900]
            other(full, 8, False)
            self.assertTrue(sent[-1]["clear_seq"])
            a(full, 8, False)
            self.assertEqual(sent[-1]["seq_id"], sent[0]["seq_id"])
            self.assertEqual(sent[-1]["prompt_tokens"], [128016, 900])
            self.assertEqual(sent[-1]["pos_start"], 3)
            self.assertFalse(sent[-1]["clear_seq"])
            changed = [7, *full[1:], *out, 10]
            a(changed, 8, False)
            self.assertTrue(sent[-1]["clear_seq"])
            fail = True
            with self.assertRaisesRegex(ValueError, "reset"):
                a(changed + out, 8, False)
            fail = False
            other(full + out, 8, False)
            self.assertTrue(sent[-1]["clear_seq"])

    def test_mixed_batch_preserves_slot_and_checks_full_context(self):
        contexts = [batches.Prefix() for _ in range(4)]
        slots = dict(enumerate(contexts))
        for slot, owner in slots.items():
            owner.tokens = [10 + slot]
        jobs = [([13, 21], 1, False), ([10, 23], 1, False)]
        owners = [contexts[3], contexts[0]]
        sessions = batches.prepare(jobs, owners, slots)
        self.assertEqual([s["seq_id"] for s in sessions], [3, 0])
        self.assertEqual([s["prompt_tokens"] for s in sessions], [[21], [23]])
        self.assertTrue(batches.prepare([([13], 1, False)], owners[:1], slots)[0]["clear_seq"])
        with self.assertRaisesRegex(ValueError, "context limit"):
            batches.prepare([([13] * 8192, 1, False)], owners[:1], slots)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            batches.prepare(jobs, [owners[0]] * 2, slots)

    def test_single(self):
        def rpc(cmd, **kw):
            if cmd == "generate":
                self.assertEqual(kw["seq_id"], 0)
                return {
                    "generated_tokens": [1],
                    "pos_end": 2,
                    "ttft_ms": 8,
                    "prefill_ms": 7,
                    "decode_span_ms": 0,
                    "total_ms": 9,
                }
            self.assertEqual(cmd, "clear_seq")
            return {}

        with batches.Batcher(rpc, 0.01) as generate:
            with self.assertRaises(ValueError):
                generate([3] * 8192, 1, False)
            values, stats = generate([3, 4], 1, False)
            self.assertEqual(values, [1])
            self.assertEqual(stats["batch_size"], 1)
