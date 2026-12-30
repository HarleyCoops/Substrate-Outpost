import tempfile
import unittest
from pathlib import Path

import workspace as w


class Policy(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        (self.root / "README.md").write_text("hello")

    def test_files(self):
        for code in [
            "print(317 * 248 + 93)",
            "print(open('README.md').read(30))",
            "print(open('README.md').read())",
            "print(open('answer.txt','w').write('OK'))",
            "import os\nprint(os.listdir('.'))",
        ]:
            w.authorize(self.root, "python_repl", {"code": code})

    def test_refuse(self):
        (self.root / "link").symlink_to("/etc")
        for code in [
            "open('../secret','w').write('bad')",
            "print(open('link/passwd').read())",
            "open('sitecustomize.py','w').write('bad')",
            "open('.git/config','w').write('bad')",
            "print(open('/etc/passwd').read())",
            "print(9**99999999)",
            "print(3);print(4)",
            'import os; os.system("uname")',
            'print(eval("17"))',
            "print(1) #\\\nimport os",
            "print(open('README.md','w').read())",
        ]:
            with self.assertRaises(ValueError, msg=code):
                w.authorize(self.root, "python_repl", {"code": code})
        for name in ("../abc", "ab;c", "a/b", "", ".", "1" * 80):
            with self.assertRaises(ValueError):
                w.label(name)
