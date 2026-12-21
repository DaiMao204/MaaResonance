"""Keep MaaFramework 5's native OCR away from thin intersections during travel."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from tests.offline_agent import offline_agent_import


ROOT = Path(__file__).resolve().parents[1]
GRAPH = json.loads((ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json").read_text("utf8"))
PREFIX = "ManualTwoCityBusiness"


class TravelRegionOCRTests(unittest.TestCase):
    def check_pipeline(self, suffix):
        reco = GRAPH[PREFIX + suffix]["recognition"]
        self.assertEqual(reco["type"], "And")
        ocr, check = reco["param"]["all_of"]
        self.assertEqual(ocr["recognition"], "OCR")
        self.assertNotIn("roi", ocr)
        self.assertTrue(ocr["expected"])
        self.assertEqual(check["recognition"], "Custom")
        self.assertEqual(check["custom_recognition"], "travel_region_ocr")
        self.assertEqual(check["roi"], ocr["sub_name"])
        return ocr, check["custom_recognition_param"]

    def test_travel_regions_do_not_reuse_partial_boxes_from_the_batch(self):
        # Local candidate 119. A cached line touching the next region was
        # submitted to native OCR as a 1-3px-high strip.
        cases = (
            ("WaitImpactDrillWindow", (1024, 222, 241, 29), (241, 1)),
            ("ImpactDrillWindowClosed", (1024, 222, 241, 29), (241, 1)),
            ("TrainManageScreenRecovery", (790, 13, 482, 70), (470, 3)),
            # Height below the edge reconstructed from the recorded 127x2 cut.
            ("FightFormationReady", (901, 153, 127, 28), (127, 2)),
        )
        for suffix, (x, y, w, h), expected in cases:
            with self.subTest(node=suffix):
                _, params = self.check_pipeline(suffix)
                left, top, width, height = params["region"]
                self.assertEqual((min(x + w, left + width) - max(x, left),
                                  min(y + h, top + height) - max(y, top)), expected)
                self.assertIsNone(self.detect(params, (x, y, w, h)))

    def detect(self, params, box, shape=(720, 1280, 3)):
        with offline_agent_import():
            from agent.travel_ocr import TravelRegionOCR
        ctx = Mock()
        argv = SimpleNamespace(image=np.zeros(shape, np.uint8) if shape else None, roi=box,
                               custom_recognition_param=json.dumps(params))
        result = TravelRegionOCR().analyze(ctx, argv)
        self.assertFalse(ctx.mock_calls, "Validating a box must not rescan the screen or issue input")
        return result.box if result else None

    def test_wheel_and_overlapping_instruction_on_same_frame(self):
        # Reconstructed wheel + HUD, 5.12.1 reads both 撞击脱离 and 请下达指示是否撞击脱离.
        message, wheel = (553, 536, 171, 18), (1088, 377, 109, 43)
        for suffix, inverse in (("WaitImpactDrillWindow", False), ("ImpactDrillWindowClosed", True)):
            ocr, params = self.check_pipeline(suffix)
            self.assertEqual(ocr["order_by"], "Horizontal")
            self.assertEqual(ocr["index"], -1)
            self.assertEqual(GRAPH[PREFIX + suffix].get("inverse", False), inverse)
            self.assertEqual(self.detect(params, wheel), wheel)
            self.assertIsNone(self.detect(params, message))

    def test_current_frame_only_with_complete_text_inside_original_region(self):
        for suffix, box in (("TrainManageScreenRecovery", (841, 177, 119, 37)),
                            ("FightFormationReady", (812, 33, 116, 37))):
            with self.subTest(node=suffix):
                _, params = self.check_pipeline(suffix)
                self.assertEqual(self.detect(params, box), box)
                self.assertIsNone(self.detect(params, box, shape=None))
                self.assertIsNone(self.detect(params, box, shape=(310, 510, 3)))
                for invalid in (None, (0, 0, 0, 0), (0, 0, 1280, 720), (230, 471, 100, 30)):
                    self.assertIsNone(self.detect(params, invalid))
                self.assertIsNone(self.detect({}, box))

    def test_battle_error_uses_one_standalone_region_and_keeps_exact_method_and_code(self):
        # 5.12.1 reads a synthetic "start_battle" as "start battle" at full
        # screen scale. The local read preserves the underscore.
        with offline_agent_import():
            from agent.travel_ocr import TravelBattleErrorOCR
        name = PREFIX + "FightRoadblockMismatch"
        params = GRAPH[name]["recognition"]["param"]
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[324:397, 315:965] = 42
        argv = SimpleNamespace(node_name=name, image=frame, roi=params["roi"],
                               custom_recognition_param=params["custom_recognition_param"])
        ctx = Mock()
        ctx.run_recognition.return_value = SimpleNamespace(hit=True, box=(25, 15, 513, 40))
        result = TravelBattleErrorOCR().analyze(ctx, argv)
        self.assertEqual(result.box, (340, 339, 513, 40))
        ctx.run_recognition.assert_called_once()
        probe, submitted, override = ctx.run_recognition.call_args.args
        self.assertEqual(submitted.shape, (73, 650, 3))
        self.assertTrue(np.all(submitted == 42))
        self.assertEqual(override[probe]["expected"], params["custom_recognition_param"]["expected"])
        self.assertNotIn("roi", override[probe])
        for reply in (None, SimpleNamespace(hit=False), SimpleNamespace(hit=True, box=(24, 38, 88, 43))):
            ctx.run_recognition.return_value = reply
            self.assertIsNone(TravelBattleErrorOCR().analyze(ctx, argv))
        argv.image = None
        ctx.reset_mock()
        self.assertIsNone(TravelBattleErrorOCR().analyze(ctx, argv))
        ctx.run_recognition.assert_not_called()
