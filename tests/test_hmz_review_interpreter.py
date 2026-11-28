"""Virtual environment interpreter symlinks must retain their environment."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from orchestrate import hmz_review


class InterpreterIdentityTests(unittest.TestCase):
    def test_cli_keeps_virtual_environment_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / 'base-python'
            base.write_text('fixture')
            interpreter = root / 'env' / 'bin' / 'python'
            interpreter.parent.mkdir(parents=True)
            interpreter.symlink_to(base)
            argv = ['hmz-review', '--evidence', str(root), '--deadline', '12345', '--python', str(interpreter)]
            with patch('sys.argv', argv), patch.object(hmz_review, 'launch') as launch:
                hmz_review.main()
            actual = launch.call_args.args[2]
            self.assertEqual(actual, interpreter.absolute())
            self.assertNotEqual(actual, interpreter.resolve())

    def test_relative_interpreter_is_absolute_without_dereference(self):
        with patch('sys.argv', ['hmz-review', '--evidence', '.', '--deadline', '12345', '--python', 'env/bin/python']), patch.object(hmz_review, 'launch') as launch:
            hmz_review.main()
        self.assertEqual(launch.call_args.args[2], Path('env/bin/python').absolute())
