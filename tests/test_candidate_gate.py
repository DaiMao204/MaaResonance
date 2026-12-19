from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import candidate_gate as gate


class CandidateGateTest(unittest.TestCase):
    def test_detects_added_tests_tool_changes_model_and_snapshot_drift(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            out = root/"run"
            (root/gate.OCR).mkdir(parents=True)
            (root/gate.OCR/"model").write_bytes(b"model")
            names = ["agent/main.py", "tests/test_one.py", "tools/install.py"]
            for name in names:
                (root/name).parent.mkdir()
                (root/name).write_bytes(b"original")
            def ls(*args, **kwargs):
                return b"\x00".join(name.encode() for name in names)
            with patch.object(gate.subprocess, "check_output", ls):
                files = gate.freeze(root, out, [])
                gate.check_stage(files, out/"snapshot")
                names.append("tests/test_two.py")
                (root/names[-1]).write_bytes(b"new")
                with self.assertRaisesRegex(ValueError, "test_two"):
                    gate.verify(root, out)
                names.pop()
                for p in (root/names[2], root/gate.OCR/"model", out/"snapshot"/names[1]):
                    before = p.read_bytes()
                    p.write_bytes(b"changed")
                    with self.assertRaises(ValueError):
                        gate.verify(root, out)
                    p.write_bytes(before)
                (out/"snapshot"/"agent"/"extra.py").write_bytes(b"stale")
                with self.assertRaisesRegex(ValueError, "extra"):
                    gate.check_stage(files, out/"snapshot")
