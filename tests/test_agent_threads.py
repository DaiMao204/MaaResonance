"""Check the BLAS setting at the first import that may transitively load NumPy."""
from pathlib import Path
import subprocess
import sys
import unittest


class AgentStartupTest(unittest.TestCase):
    def test_windows_only_default_is_set_before_maa_and_respects_user_override(self):
        # Stop at the first Maa import. Never register a server or touch a controller.
        code = """
import os, runpy, sys
from unittest.mock import patch
from pathlib import Path
class FirstLibrary:
    def find_spec(self, name, path=None, target=None):
        if name in ('maa', 'numpy'):
            print(os.environ.get('OPENBLAS_NUM_THREADS'))
            raise SystemExit(0)
entry=Path('agent/main.py').resolve()
os.environ.pop('OPENBLAS_NUM_THREADS',None)
if sys.argv[2]:
    os.environ['OPENBLAS_NUM_THREADS']=sys.argv[2]
sys.meta_path.insert(0, FirstLibrary())
with patch.object(sys, 'platform', sys.argv[1]):
    runpy.run_path(str(entry), run_name='__main__')
raise AssertionError('entry did not exercise import order')
"""
        for platform, override, expected in (("win32", "", "1"), ("win32", "4", "4"), ("linux", "", "None")):
            with self.subTest(platform=platform, override=override):
                result = subprocess.run(
                    [sys.executable, "-B", "-c", code, platform, override],
                    cwd=Path(__file__).resolve().parents[1], text=True, capture_output=True, timeout=15,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), expected)
