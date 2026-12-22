"""Offline OCR verifier contracts. Geometry from PC and MuMu map replays, 2026-12-21."""
import os
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

from tests import verify_ocr_replay as replay


class ReplayStartupTests(unittest.TestCase):
    def test_windows_default_precedes_any_package_import(self):
        # Stop before the first build helper. No DLL, package, input files or controller needed.
        entry = str(Path(replay.__file__).resolve())
        for platform, explicit, expected in (("win32", None, "1"), ("win32", "4", "4"), ("linux", None, None)):
            with (self.subTest(platform=platform, explicit=explicit),
                  patch.dict(os.environ), patch.dict(sys.modules, {"tools.build_memory_framework": None}),
                  patch.object(sys, "path", list(sys.path)), patch.object(sys, "platform", platform),
                  patch.object(sys, "argv", [entry, "--package", ".", "--out", ".", "--direct-only"])):
                os.environ.pop("OPENBLAS_NUM_THREADS", None)
                if explicit is not None:
                    os.environ["OPENBLAS_NUM_THREADS"] = explicit
                runpy.run_path(entry, run_name="import_only")
                self.assertEqual(os.environ.get("OPENBLAS_NUM_THREADS"), explicit)
                with self.assertRaises(ModuleNotFoundError) as caught:
                    runpy.run_path(entry, run_name="__main__")
                self.assertEqual(caught.exception.name, "tools.build_memory_framework")
                self.assertEqual(os.environ.get("OPENBLAS_NUM_THREADS"), expected)


class ReplayStressTests(unittest.TestCase):
    def test_only_explicit_empty_ocr_results_can_prove_no_boxes(self):
        self.assertEqual(replay.ocr_rows({"all": []}), [])
        for detail in (None, [], {}, {"all": None}, {"all": [{}]}, {"all": [{"box": None}]}):
            with self.subTest(detail=detail):
                self.assertIsNone(replay.ocr_rows(detail))

    def test_both_layouts_use_fixed_gaps(self):
        self.assertEqual((replay.DENSE_GAP, replay.MULTI_GAP), (25, 48))
        # Top counters were 83x19 on PC and 67x19 on MuMu. Two pixels of padding on each side.
        for width in (83, 67):
            for scale in (2, 3):
                tile = (width + 4) * scale
                for gap in (25, 48):
                    starts = replay.tile_starts(tile, gap)
                    self.assertGreaterEqual(len(starts), 2)
                    self.assertEqual(list(starts), list(range(10, 1270 - tile, tile + gap)))

    def test_dense_join_is_a_negative_control_only(self):
        # PC 2x, old spacing. The warm detector joined the row. The 6px crop must be rejected.
        merged = [[14, 15, 1160, 33]]
        self.assertEqual(replay.expected_stress_boxes(merged, 174, 25, 42), [])
        for gap, boxes in ((48, merged), (25, []), (25, [[14, 15, 167, 33]]),
                           (25, [[14, 15, 1160, 32]]), (25, [[14, 15, 1160, 68]]),
                           (48, [[14, 15, 167, 33]]), (25, [[14, 15, 1160, 33], [112, 15, 170, 33]])):
            with self.subTest(gap=gap, boxes=boxes), self.assertRaises(AssertionError):
                replay.expected_stress_boxes(boxes, 174, gap, 42)

    def test_order_and_batch_pressure_are_required(self):
        boxes = [[234, 15, 168, 31], [14, 15, 168, 33], [457, 15, 169, 33]]
        for gap in (25, 48):
            self.assertEqual(replay.expected_stress_boxes(boxes, 174, gap, 40),
                             [[234, 40, 168, 6], [120, 40, 62, 8], [457, 40, 169, 8]])
            with self.assertRaises(AssertionError):
                replay.expected_stress_boxes([[234, 15, 15, 31], [457, 15, 12, 33]], 174, gap, 40)
