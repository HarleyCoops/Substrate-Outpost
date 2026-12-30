import io
import tarfile
import tempfile
import unittest
from pathlib import Path

import station as st
from common import digest


class Disk(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.p = Path(d.name)

    def test_checkpoint(self):
        session = self.p / "ws"
        work = session / "work"
        work.mkdir(parents=True)
        (work / "test.txt").write_text("abc")
        (session / "sessions").mkdir()
        (session / "sessions/chat.jsonl").write_text("{}")
        (session / "home").mkdir()
        (session / "home/models.json").write_text("not for export")
        f = self.p / "save.tgz"
        st.snapshot(session, f)
        path = self.p / "restored"
        st.unpack(f, path, restore=True)
        self.assertEqual((path / "work/test.txt").read_text(), "abc")
        self.assertTrue((path / "sessions/chat.jsonl").is_file())
        self.assertFalse((path / "home").exists())
        with self.assertRaises(ValueError):
            st.unpack(f, path, restore=True)

    def test_archive_guard(self):
        for name in (
            "../escape",
            "/x",
            "a/../../x",
            "hook/.git/config",
            "work/../../evil",
            "symlink",
        ):
            f = self.p / "in.tar"
            with tarfile.open(f, "w") as t:
                m = tarfile.TarInfo(name)
                if name == "symlink":
                    m.type = tarfile.SYMTYPE
                    m.linkname = "outside"
                t.addfile(m, io.BytesIO(b""))
            with self.assertRaises(ValueError, msg=name):
                st.unpack(f, self.p / "dest")
            self.assertFalse((self.p / "dest").exists())

    def test_import_fetch(self):
        src = self.p / "data"
        src.write_text("Hello")
        f = self.p / "repo.tgz"
        with tarfile.open(f, "w:gz") as t:
            t.add(src, "README.md")
        dest = self.p / "s"
        job = {"action": "clone", "sha": digest(f), "commit": "a" * 40}
        st.handle(dest, job, f, None, None)
        self.assertEqual((dest / "work/repo/README.md").read_text(), "Hello")
        with self.assertRaises(ValueError):
            st.handle(dest, job, f, None, None)
        with self.assertRaises(ValueError):
            st.handle(dest, {"action": "fetch", "path": "../x"}, f, None, None)
