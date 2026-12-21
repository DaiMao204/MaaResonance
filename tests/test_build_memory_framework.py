from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from tools import build_memory_framework as memory


class FrameworkBundleTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.archive = self.root / memory.ARCHIVE
        self.sources = {"LICENSE.md": b"test-license", "source/MaaFramework/a.cpp": b"old\n"}
        with zipfile.ZipFile(self.archive, "w") as archive:
            for name, data in self.sources.items():
                archive.writestr(name, data)
        expected = patch.object(memory, "SOURCES_SHA", memory.tree_hash(self.sources))
        expected.start()
        self.addCleanup(expected.stop)
        self.patch = self.root / "tools/maafw" / memory.PATCH
        self.patch.parent.mkdir(parents=True)
        self.patch.write_bytes(
            b"--- a/source/MaaFramework/a.cpp\n+++ b/source/MaaFramework/a.cpp\n"
            b"@@ -1 +1 @@\n-old\n+MaaResonanceMemoryV1\n"
        )
        for name in ("README.md", "GPL-3.0.txt"):
            (self.patch.parent / name).write_text(name, "utf-8")
        (self.root / "tools/build_memory_framework.py").write_text("script", "utf-8")
        self.sdk = self.root / memory.SDK
        self.wheel = self.root / memory.WHEEL
        self.host = self.root / memory.HOST
        self.dll = self.root / "MaaFramework.dll"
        self.dll.write_bytes(b"MZ...MaaResonanceMemoryV1")
        for p in (self.sdk, self.wheel):
            p.parent.mkdir(parents=True)
            p.write_bytes(b"stock")

    def stage(self):
        memory.stage(self.root, self.archive, self.dll)

    def install(self):
        self.stage()
        self.host.parent.mkdir(parents=True)
        shutil.copyfile(self.sdk, self.host)
        memory.install_notices(self.root)

    def test_exact_tree_and_patch_required_even_inside_project(self):
        destination = self.root / "tree"
        memory.prepare_source(self.archive, self.patch, destination)
        self.assertEqual((destination / "source/MaaFramework/a.cpp").read_bytes(),
                         b"MaaResonanceMemoryV1\n")
        self.patch.write_bytes(self.patch.read_bytes().replace(b"-old", b"-absent"))
        with self.assertRaises(subprocess.CalledProcessError):
            memory.prepare_source(self.archive, self.patch, self.root / "bad-patch")
        with zipfile.ZipFile(self.archive, "a") as archive:
            archive.writestr("../escape.cpp", b"extra source")
        with self.assertRaises(ValueError):
            memory.prepare_source(self.archive, self.patch, self.root / "bad-source")
        self.assertFalse((self.root / "escape.cpp").exists())

    def test_missing_wheel_or_unmarked_build_rejected_before_copy(self):
        self.dll.write_bytes(b"stock")
        with self.assertRaises(ValueError):
            self.stage()
        self.dll.write_bytes(b"MZ...MaaResonanceMemoryV1")
        self.wheel.unlink()
        with self.assertRaises(FileNotFoundError):
            self.stage()
        self.assertEqual(self.sdk.read_bytes(), b"stock")

    def test_all_three_copies_and_corresponding_source_required(self):
        self.install()
        memory.verify(self.root, installed=True)
        for p in (self.sdk, self.wheel, self.host, self.patch,
                  self.root / memory.NOTICES / memory.ARCHIVE,
                  self.root / memory.NOTICES / "build_memory_framework.py"):
            with self.subTest(path=p):
                previous = p.read_bytes()
                p.write_bytes(b"modified ...MaaResonanceMemoryV1")
                with self.assertRaises(ValueError):
                    memory.verify(self.root, installed=True)
                p.write_bytes(previous)
        (self.root / "install/MaaFramework.dll").write_bytes(b"stock")
        with self.assertRaises(ValueError):
            memory.verify(self.root, installed=True)

    def test_reinstall_stock_wheel_or_replace_sdk_blocked_before_install(self):
        self.stage()
        for path in (self.wheel, self.sdk):
            path.write_bytes(b"stock")
            with self.assertRaises(ValueError):
                memory.verify(self.root)
            path.write_bytes(self.dll.read_bytes())
        self.patch.write_bytes(b"different")
        with self.assertRaises(ValueError):
            memory.verify(self.root)

    def test_dependency_digest_checked_before_extraction(self):
        with patch.object(memory, "MAADEPS", {"devel": "incorrect"}):
            local = self.root / "MaaDeps-x64-windows-devel.tar.xz"
            local.write_bytes(b"partial download")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                memory.prepare_deps(self.root, self.root, download=False)

    def test_no_network_by_default(self):
        with patch.object(memory.urllib.request, "urlopen", side_effect=AssertionError):
            with self.assertRaises(FileNotFoundError):
                memory.prepare_deps(self.root, self.root, download=False)
