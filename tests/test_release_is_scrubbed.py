"""Apply the publication policy to tracked files in the current checkout."""

import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_publication import check_tree, pinned_inputs


class ReleaseIsScrubbed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        listed = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
        cls.files = {os.fsdecode(name): ROOT / os.fsdecode(name)
                     for name in listed.split(b"\0") if name}

    def test_public_tree(self):
        def read(path):
            if path.is_symlink():
                return os.fsencode(os.readlink(path))
            return path.read_bytes()

        pins = pinned_inputs(read(ROOT / ".gitignore"))
        check_tree(self.files, "worktree", set(), read, pins)

    def test_every_shell_script_still_parses(self):
        for name, path in self.files.items():
            if name.endswith(".sh"):
                with self.subTest(script=name):
                    self.assertEqual(subprocess.run(["bash", "-n", path], capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
