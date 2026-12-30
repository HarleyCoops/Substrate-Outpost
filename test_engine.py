import hashlib
import tempfile
import unittest
from pathlib import Path

import engine


class Integrity(unittest.TestCase):
    def test_bytes_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "weights"
            f.write_bytes(b"GGUFtest")
            h = hashlib.sha256(b"GGUFtest").hexdigest()
            rows = [[4, 4, hashlib.sha256(b"test").hexdigest()]]
            self.assertEqual(engine.verify(f, rows, h), 1)
            f.write_bytes(b"GGUFrest")
            with self.assertRaises(ValueError):
                engine.verify(f, rows, h)

    def test_partial(self):
        with self.assertRaises(ValueError):
            engine.audit("offloaded 43/44 layers to GPU", 68000)
        with self.assertRaises(ValueError):
            engine.audit("offloaded 44/44 layers to GPU", 3)
