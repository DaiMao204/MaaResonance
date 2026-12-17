"""Top-bar fatigue replays from the PC and MuMu trade screens."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_trade_runtime_fix import trade


def entry(text, score=.954150, box=(964, 13, 87, 26)):
    return dict(text=text, score=score, box=list(box))


class TradeFatigueGaugeTests(unittest.TestCase):
    def read(self, first, cropped):
        self.calls = []
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        def recognize(name, image, nodes):
            self.assertIs(image, frame)
            cfg = nodes[name]
            self.calls.append(name)
            if name.endswith("Gauge"):
                self.assertEqual(cfg["roi"], [963, 18, 69, 19])
                self.assertTrue(cfg["only_rec"])
                rows = cropped
            else:
                rows = first
            return SimpleNamespace(all_results=rows)

        with patch.object(trade, "_manual_two_city_screencap", return_value=frame) as capture:
            status, _ = trade._manual_two_city_read_strength_status(SimpleNamespace(run_recognition=recognize), "Check")
            if status:
                capture.assert_called_once()
            return status

    def test_mumu_merged_one_is_resolved_by_same_frame_slash(self):
        first = [entry("7771904+"), entry("15192676186", .999823, (1134, 20, 122, 23))]
        cropped = [entry("777/904", .979, (963, 18, 69, 19))]
        self.assertEqual(self.read(first, cropped), dict(current=777, total=904, remaining=127))
        self.assertEqual(self.calls, ["Check", "CheckGauge"])
        self.assertIsNone(trade.strength_status_from_texts(["7771904+"]))

    def test_pc_ratio_uses_no_second_read(self):
        rows = [entry("303/920 +", .942, (965, 14, 86, 23)), entry("127641321", .998, (1155, 20, 101, 22))]
        self.assertEqual(self.read(rows, []), dict(current=303, total=920, remaining=617))
        self.assertEqual(self.calls, ["Check"])

    def test_rejects_conflicts_weak_scores_and_non_fatigue_fields(self):
        merged, valid = entry("7771904+"), entry("777/904")
        for first, cropped in (
            ([merged], []), ([merged], [merged]), ([merged], [entry("777/904", .15)]),
            ([entry("7771904+", .12)], [valid]), ([merged], [entry("77/904")]),
            ([merged], [valid, entry("776/904")]), ([merged, entry("7761904+")], [valid]),
            ([entry("7771904+", box=(1134, 20, 122, 23))], [valid]),
            ([entry("777/904", box=(1134, 20, 122, 23)), entry("0/1170", box=(1180, 387, 75, 20))], [valid]),
        ):
            with self.subTest(first=first, cropped=cropped):
                self.assertIsNone(self.read(first, cropped))
