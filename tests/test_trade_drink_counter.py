"""Daily free drinks. Both signs of the 0/6 error, material count and frame conflicts."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tests.test_trade_runtime_fix import trade

# Binary foreground rows from the PC 5/6 information bubble. The right six
# substitutes for the missed left six. Zero connects the sides at the top.
FIVE = (262143, 262143, 262143, 262143, 262143, 262142, 258048, 258048, 258048, 258048,
        258048, 258048, 258528, 259064, 262140, 262142, 262143, 261247, 260159, 258111,
        258079, 31, 31, 31, 31, 31, 31, 31, 31, 31, 253983, 258111, 258111, 260159,
        131071, 131070, 65532, 65532, 16368, 8160)
SIX = (1920, 8176, 32760, 65532, 65534, 131070, 129151, 127039, 258111, 258111, 258048,
       258048, 258048, 258048, 258048, 258048, 259040, 262136, 262140, 262142, 262142,
       260223, 258111, 258111, 258111, 258111, 258111, 258111, 258111, 258111, 258111,
       258111, 258111, 258111, 129151, 131070, 131070, 65532, 32764, 16368, 8160)
SLASH = (15, 15, 31, 30, 62, 60, 60, 124, 120, 248, 248, 240, 496, 480, 480, 992,
         960, 1984, 1984, 1920, 3968, 3840, 3840, 7936, 7680, 15872, 15872, 15360,
         31744, 30720, 63488, 63488, 61440, 126976, 126976, 253952, 253952, 245760,
         507904, 507904, 491520, 1015808, 983040, 983040)
ZERO = SIX[:10] + (258111,) * 12 + SIX[22:]


def bubble(left, right=SIX, slash=SLASH, dx=0, dy=0):
    frame = np.zeros((720, 1280, 3), np.uint8)
    for x, y, digits, width in ((944, 227, left, 18), (968, 225, slash, 20), (993, 227, right, 18)):
        mask = np.asarray(digits)[:, None] >> np.arange(width-1, -1, -1) & 1
        x, y = x + dx, y + dy
        frame[y:y+len(digits), x:x+width][mask.astype(bool)] = [0, 189, 255]
    return frame


class DrinkCountTest(unittest.TestCase):
    def setUp(self):
        self.state = {}
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.enterContext(patch.object(trade, "_json_payload"))
        self.enterContext(patch.object(trade, "_append_user_log"))

    def observe(self, image, number, material="27/1", score=.92135, *, raw=True, extra=None, heading="免材料次数"):
        self.state.clear()
        self.state["drink_resume_phase"] = "sell"
        rows = [
            {"text": "银枝", "box": [863, 261, 34, 19], "score": .9884},
            {"text": material, "box": [884, 233, 40, 23], "score": .995},
            {"text": "*银枝气泡水*", "box": [934, 174, 87, 18], "score": .9816},
            {"text": number, "box": [936, 216, 82, 58], "score": score},
            {"text": heading, "box": [939, 192, 77, 18], "score": .9977},
        ]
        if extra:
            rows.append(dict(rows[3], text=extra))
        detail = SimpleNamespace(all_results=rows, raw_image=image if raw else None)
        ctx = SimpleNamespace(tasker=SimpleNamespace(controller=SimpleNamespace(cached_image=image)))
        result = trade.ManualTwoCityBusinessDrinkInfoReadyAction().run(ctx, SimpleNamespace(reco_detail=detail))
        count = self.state.get("drink_info_observed", {}).get("remaining")
        self.assertEqual(result, bool(count))
        self.assertEqual(bool(self.state.get("drink_exhausted_day")), count == 0)
        return count

    def test_pc_wrong_zero_is_verified_against_denominator_before_caching(self):
        for image in (bubble(SIX), bubble(SIX, dx=2, dy=-2)):
            self.assertEqual(self.observe(image, "0/6"), 6)
            self.assertEqual(self.observe(image, "０／６", material="0/1", raw=False), 6)

    def test_true_zero_never_authorizes_silver_branch_even_with_wrong_six(self):
        for value in ("0/6", "6/6", "5/6"):
            self.assertEqual(self.observe(bubble(ZERO, dx=-2, dy=1), value, material="0/1"), 0)
            self.assertEqual(self.observe(bubble(ZERO), value, material="27/1"), 0)

    def test_conflicting_weak_and_wrong_column_do_not_authorize_drinks(self):
        self.assertIsNone(self.observe(bubble(SIX), "0/6", extra="1/6"))
        self.assertIsNone(self.observe(bubble(SIX), "0/6", score=.2))
        self.assertIsNone(self.observe(bubble(SIX), "0/1", material="6/6"))
        self.assertIsNone(self.observe(bubble(SIX), "66", material="6/6"))
        self.assertIsNone(self.observe(bubble(SIX), "0/6", heading="休息区"))

    def test_spurious_or_shifting_strokes_cannot_turn_zero_into_six(self):
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, 0, 2):
                frame = bubble(ZERO, dx=dx, dy=dy)
                frame[238+dy:243+dy, 956+dx:962+dx] = 0
                self.assertIsNone(self.observe(frame, "6/6"))
                real = bubble(SIX, dx=dx, dy=dy)
                self.assertEqual(self.observe(real, "0/6", heading="材料次数"), 6)
                self.assertEqual(self.observe(bubble(ZERO, dx=dx, dy=dy), "6/6"), 0)
                self.assertEqual(self.observe(bubble(FIVE, dx=dx, dy=dy), "5/6"), 5)

    def test_stale_or_corrupt_frames_do_not_promote_zero_or_cache_it_for_the_day(self):
        for frame in [bubble(FIVE), bubble(SIX, right=ZERO), bubble(SIX, slash=SLASH[::-1]),
                      bubble(SIX, dx=17), bubble(SIX, right=FIVE)]:
            self.assertIsNone(self.observe(frame, "0/6"))
            self.assertIsNone(self.observe(frame, "6/6"))

    def test_material_limit_and_coin_discount_are_separate(self):
        self.assertEqual(self.observe(bubble(FIVE), "5/6"), 5)
        with patch.object(trade, "_run_fatigue_drink_until_cost", return_value=5) as start:
            self.assertTrue(trade.ManualTwoCityBusinessDrinkUntilCostAction().run(
                None, SimpleNamespace(custom_action_param={"max_attempts": 6})))
            self.assertEqual(start.call_args.kwargs["max_attempts"], 5)
        self.assertEqual(self.state["drink_used_count"], 5)
        self.assertEqual(self.state["drink_exhausted_day"], self.state["drink_info_day"])
