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
