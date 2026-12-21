from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import candidate_gate as gate


class CandidateGateTest(unittest.TestCase):
    def test_acceptance_rules_and_workflows_are_verified_but_not_shipped(self):
        for name in ("AGENTS.md", "docs/zh_cn/develop/device_regression.md",
                     "docs/zh_cn/changelog", ".github/workflows/check.yml",
                     ".github/workflows/install.yml", ".github/workflows/release.yml",
                     ".github/workflows/mirrorchyan_release.yml",
                     ".github/workflows/mirrorchyan_release_note.yml"):
            self.assertIn(name, gate.CHECKS)
            self.assertFalse(gate.is_build_input(name))

    def test_only_validation_schemas_are_frozen_from_deps(self):
        schemas = {f"deps/tools/{name}.schema.json" for name in (
            "custom.action", "custom.recognition", "interface", "interface_config",
            "interface_import", "pipeline",
        )}
        self.assertEqual({p for p in gate.CHECKS if Path(p).parts[0] == "deps"}, schemas)
        for name in schemas:
            self.assertFalse(gate.is_build_input(name))

    def test_detects_added_tests_tool_changes_model_and_snapshot_drift(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            out = root/"run"
            (root/gate.OCR).mkdir(parents=True)
            (root/gate.OCR/"model").write_bytes(b"model")
            names = ["agent/main.py", "tests/test_one.py", "tools/install.py",
                     ".github/workflows/release.yml", "docs/zh_cn/changelog/v1.0.0.md",
                     "deps/tools/pipeline.schema.json"]
            for name in names:
                (root/name).parent.mkdir(parents=True)
                (root/name).write_bytes(b"original")
            def ls(command, **kwargs):
                paths = command[command.index("--") + 1:]
                return b"\x00".join(name.encode() for name in names
                                    if any(name == p or name.startswith(p + "/") for p in paths))
            with patch.object(gate.subprocess, "check_output", ls):
                files = gate.freeze(root, out, [])
                self.assertTrue(set(names).issubset(files))
                gate.check_stage(files, out/"snapshot")
                names.append("tests/test_two.py")
                (root/names[-1]).write_bytes(b"new")
                with self.assertRaisesRegex(ValueError, "test_two"):
                    gate.verify(root, out)
                names.pop()
                changed = [root/name for name in names[2:]]
                for p in [*changed, root/gate.OCR/"model", out/"snapshot"/names[1]]:
                    before = p.read_bytes()
                    p.write_bytes(b"changed")
                    with self.assertRaises(ValueError):
                        gate.verify(root, out)
                    p.write_bytes(before)
                (out/"snapshot"/"agent"/"extra.py").write_bytes(b"stale")
                with self.assertRaisesRegex(ValueError, "extra"):
                    gate.check_stage(files, out/"snapshot")
