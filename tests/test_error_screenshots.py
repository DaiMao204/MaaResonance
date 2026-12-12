import os
from pathlib import Path
import struct
import tempfile
import threading
import unittest
from unittest.mock import patch
import zlib

from agent.utils import error_screenshots as retention


def _chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


PNG = (
    b"\x89PNG\r\n\x1a\n"
    + _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    + _chunk(b"IDAT", zlib.compress(b"\0\0\0\0"))
    + _chunk(b"IEND", b"")
)
NOW = 1_800_000_000


class ErrorScreenshotTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.debug = self.root / "debug"
        self.frames = self.debug / "on_error"
        self.frames.mkdir(parents=True)

    def frame(self, n, *, directory=None, age=0, data=PNG):
        name = f"2026.12.13-01.02.03.{n:03d}_TravelMonitor.png"
        path = (self.frames if directory is None else directory) / name
        path.write_bytes(data)
        os.utime(path, (NOW - age, NOW - age))
        return path

    def test_keeps_newest_300(self):
        paths = [self.frame(n, age=n) for n in range(303)]
        self.assertEqual(retention.prune_error_screenshots(self.debug, now=NOW), 3)
        self.assertTrue(all(path.exists() for path in paths[:300]))
        self.assertFalse(any(path.exists() for path in paths[300:]))

    def test_byte_limit_and_age_boundary(self):
        self.assertEqual(retention.MAX_BYTES, 500 * 1024 * 1024)
        boundary = self.frame(1, age=3 * 86400)
        old = self.frame(2, age=3 * 86400 + 1)
        recent = self.frame(3, age=20)
        with patch.object(retention, "MAX_BYTES", 2 * len(PNG)):
            self.assertEqual(retention.prune_error_screenshots(self.debug, now=NOW), 1)
            self.assertTrue(boundary.exists())
            self.assertFalse(old.exists())
            newest = self.frame(4)
            self.assertEqual(retention.prune_error_screenshots(self.debug, now=NOW), 1)
            self.assertTrue(newest.exists())
            self.assertTrue(recent.exists())
            self.assertFalse(boundary.exists())

    def test_keeps_user_files_exports_and_nested_files(self):
        nested = self.frames / "investigation"
        nested.mkdir()
        kept = [
            self.frame(1, directory=nested), self.frame(2, directory=self.debug),
            self.frame(3, data=b"handwritten", age=9 * 86400),
            self.frames / "notes.png", self.frames / "2026.12.13-01.02.03.004_TravelMonitor.jpg",
            self.frames / "2026.99.99-01.02.03.004_TravelMonitor.png",
        ]
        for path in kept[-3:]:
            path.write_bytes(PNG)
            os.utime(path, (NOW - 9 * 86400, NOW - 9 * 86400))
        victim = self.frame(8, age=4 * 86400)
        self.assertEqual(retention.prune_error_screenshots(self.debug, now=NOW), 1)
        self.assertFalse(victim.exists())
        self.assertTrue(all(path.exists() for path in kept))
        missing = self.root / "missing"
        self.assertEqual(retention.prune_error_screenshots(missing), 0)
        self.assertFalse(missing.exists())

    def test_skips_directory_links_including_ancestors(self):
        outside = self.root / "outside"
        outside_frames = outside / "on_error"
        outside_frames.mkdir(parents=True)
        old = self.frame(1, directory=outside_frames, age=4 * 86400)
        self.frames.rmdir()
        second_root = self.root / "other_debug"
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(outside_frames), str(self.frames))
            _winapi.CreateJunction(str(outside), str(second_root))
        else:
            self.frames.symlink_to(outside_frames, target_is_directory=True)
            second_root.symlink_to(outside, target_is_directory=True)
        self.assertEqual(retention.prune_error_screenshots(self.debug, now=NOW), 0)
        self.assertEqual(retention.prune_error_screenshots(second_root, now=NOW), 0)
        self.assertTrue(old.exists())

    def test_skips_hardlinked_frame(self):
        original = self.frame(1, directory=self.root, age=4 * 86400)
        link = self.frames / original.name
        os.link(original, link)
        self.assertEqual(retention.prune_error_screenshots(self.debug, now=NOW), 0)
        self.assertTrue(link.exists())
        self.assertTrue(original.exists())

    def test_skips_file_symlink(self):
        original = self.frame(1, directory=self.root, age=4 * 86400)
        link = self.frames / original.name
        try:
            link.symlink_to(original)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                self.skipTest("Windows user cannot create file symlinks")
            raise
        self.assertEqual(retention.prune_error_screenshots(self.debug, now=NOW), 0)
        self.assertTrue(link.is_symlink())
        self.assertTrue(original.exists())

    def test_concurrently_replaced_frame_is_kept(self):
        old = self.frame(5, age=4 * 86400)
        replacement = self.root / "new.png"
        replacement.write_bytes(PNG + b"new")
        original_stat = os.stat
        calls = 0

        def replace_before_removal(path, *args, **kwargs):
            nonlocal calls
            if Path(path).name == old.name:
                calls += 1
                if calls == 2:
                    os.replace(replacement, old)
            return original_stat(path, *args, **kwargs)

        with patch.object(retention.os, "stat", side_effect=replace_before_removal):
            self.assertEqual(retention.prune_error_screenshots(self.debug, now=NOW), 0)
        self.assertEqual(old.read_bytes(), PNG + b"new")

    def test_busy_frame_survives_until_next_sweep(self):
        old = self.frame(1, age=4 * 86400)
        other = self.frame(2, age=4 * 86400)
        original_unlink = os.unlink

        def busy(path, **kwargs):
            if Path(path).name == old.name:
                raise PermissionError("image is being exported")
            return original_unlink(path, **kwargs)

        with patch.object(retention.os, "unlink", side_effect=busy):
            self.assertEqual(retention.prune_error_screenshots(self.debug, now=NOW), 1)
        self.assertFalse(other.exists())
        self.assertTrue(old.exists())
        self.assertEqual(retention.prune_error_screenshots(self.debug, now=NOW), 1)

    def test_runs_immediately_periodically_and_stops(self):
        repeated = threading.Event()
        calls = []

        def sweep(directory, *, stopped):
            calls.append(directory)
            if len(calls) >= 2:
                repeated.set()

        with patch.object(retention, "prune_error_screenshots", side_effect=sweep), \
                patch.object(retention, "SWEEP_INTERVAL_SECONDS", 0.01):
            with retention.maintain_error_screenshots(self.debug):
                self.assertTrue(repeated.wait(5))
        self.assertTrue(all(path == self.debug for path in calls))
        self.assertFalse(any(t.name == "maa-error-screenshot-retention" for t in threading.enumerate()))


if __name__ == "__main__":
    unittest.main()
