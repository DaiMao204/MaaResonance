"""Clarity picker when a single digit is missing from full-frame OCR."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.test_auto_battle_clarity import entry, recovery, restore_case


def image(x=80):
    im = np.zeros((720, 1280, 3), dtype=np.uint8)
    im[625:645, x-17:x+18] = (0, 210, 252)
    im[630:640, x:x+3] = 14
    im[630:632, x-3:x+3] = 14
    return im


def stock(value, score=.997):
    return SimpleNamespace(all_results=[entry(str(value), 390, 326, score)])


def picker(pc):
    return restore_case(pc)[0][:2] + [
        entry("剩余时间7天", 100, 522), entry("仙人掌能量棒棒糖", 264, 558), entry("+40", 216, 619),
        entry("117", 380, 637), entry("69982", 680, 637), entry("每日限购8/8", 1009, 523),
    ]


class ClarityPickerStockTest(unittest.TestCase):
    def select(self, frames, readings, *, limits=None, excluded=None, used=None):
        ctx = SimpleNamespace(run_recognition=Mock(side_effect=readings))
        with (
            patch.object(recovery, "_EXHAUSTED_TASKS", set()),
            patch.object(recovery, "safe_screencap", side_effect=[im for im, _ in frames]),
            patch.object(recovery, "ocr_roi", side_effect=[rows for _, rows in frames]),
            patch.object(recovery, "sleep_with_stop", return_value=True),
            patch.object(recovery, "tap_point") as tap,
        ):
            result = recovery._select_from_picker(
                ctx, "EventStageFarmClarityRecovery", None, task_key=99, excluded_keys=excluded or set(),
                limits=limits or dict(lollipop=2, roll=2, candy=1, huashi=0), used_counts=used or {},
            )
        tap.assert_not_called()
        self.assertEqual(ctx.run_recognition.call_count, len(readings))
        return result

    def test_two_consecutive_complete_badges_and_current_priority(self):
        for pc in (False, True):
            frames = [(image(), picker(pc))] * 4
            for value in range(1, 10):
                result = self.select(frames, [stock(value), stock(value)])
                self.assertEqual((result[1]["key"], result[1]["count"]), ("lollipop", value))
                self.assertTrue(result[1]["stock_probed"])
            for reads in ([stock(0)] * 4, [stock("17")] * 4, [stock(7), stock(1)] * 2,
                          [stock(7), stock(7, .6)] * 2, [stock("O")] * 4):
                self.assertIsNone(self.select(frames, reads))
            for options in (dict(excluded={"lollipop"}), dict(used={"lollipop": 2})):
                self.assertEqual(self.select(frames, [], **options)[1]["key"], "roll")
            self.assertIsNone(self.select(frames, [stock(0)] * 4,
                                          limits=dict(lollipop=1, roll=0, candy=0, huashi=1)))

    def test_never_overwrite_weak_split_or_multiple_digits(self):
        for pc in (False, True):
            rows = picker(pc)
            for altered in (rows + [entry("0", 80, 639, .31)], rows + [entry("2", 80, 638), entry("7", 83, 638)],
                            rows + [entry("库存不足", 140, 605, .44)], rows[:3] + rows[4:],
                            rows[:4] + rows[5:]):
                self.assertIsNone(self.select([(image(), altered)] * 4, []))
            for cut in (slice(65, 70), slice(89, 94), slice(64, 96)):
                im = image()
                im[632:641, cut] = 0
                self.assertIsNone(self.select([(im, rows)] * 4, []))
            self.assertIsNone(self.select([(image(), rows), (image(), rows[:-4])] * 2, [stock(7)] * 2))
            actual = self.select([(image(), rows + [entry("8", 80, 637)])], [])
            self.assertEqual(actual[1]["count"], 8)
            self.assertNotIn("stock_probed", actual[1])

    def test_popup_must_match_stock_and_a_single_dose(self):
        for pc in (False, True):
            for value in (1, 7):
                for override in (None, "持有数量：8", "持有数量：0", "", "2/7", "1/10"):
                    _, popup, toast = restore_case(pc)
                    popup[2] = dict(popup[2], text=override if override and "/" in override else f"1/{value}")
                    pos = next(i for i, row in enumerate(popup) if row["text"].startswith("持有数量"))
                    label = override if override is not None and "/" not in override else f"持有数量：{value}"
                    popup[pos] = dict(popup[pos], text=label)
                    success = override is None
                    ctx = SimpleNamespace(run_recognition=Mock(return_value=stock(value)))
                    args = SimpleNamespace(task_detail=SimpleNamespace(task_id=99), node_name="EventStageFarmClarityRecovery",
                                           custom_action_param={"lollipop_use_limit": 1, "roll_use_limit": 1})
                    with (
                        patch.object(recovery, "_CLARITY_USED_BY_TASK", {}),
                        patch.object(recovery, "_PENDING_RECOVERY_TASKS", set()),
                        patch.object(recovery, "_EXHAUSTED_TASKS", set()),
                        patch.object(recovery, "safe_screencap", side_effect=[image()] * 5),
                        patch.object(recovery, "sleep_with_stop", return_value=True),
                        patch.object(recovery, "ocr_roi", side_effect=[picker(pc)] * 3 + [popup, [toast]]),
                        patch.object(recovery, "tap_point", return_value=True) as tap,
                    ):
                        self.assertIs(recovery.ClarityRecoveryAction().run(ctx, args), success)
                        self.assertEqual(recovery.confirmed_clarity_uses(99), int(success))
                        self.assertEqual([t.args[2] for t in tap.call_args_list],
                                         [(195, 585), (983, 583) if success else (348, 583)])

    def test_visual_dose_selector_requires_one_slash_and_left_handle(self):
        # Thresholded 1 and slash from MuMu #117 and PC #116 single-dose previews.
        for pc in (False, True):
            x, sx, maximum = (618, 632, 10) if pc else (624, 637, 7)
            im = image()
            im[478:503, 500:513] = 255
            im[490:492, 500:774] = 255
            im[459:473, x+4:x+6] = 255
            for dy, width in enumerate((2, 3, 4, 5, 6)):
                im[459+dy, x+6-width:x+6] = 255
            for dy, dx in enumerate((3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 0, 0)):
                im[459+dy, sx+dx:sx+dx+2] = 255
            im[460:473, 653:656] = 255
            if pc:
                im[460:473, 644:648] = 255
            count = 77 if pc else 7
            row = entry(f"11{maximum}", 639, 466, .943, 54 if pc else 42)
            controls = [entry("最少", 385, 478), entry("最多", 886, 478)]
            card = dict(kind="medicine", count=count)
            fix = recovery.recover_clarity_selector
            for text in (f"11{maximum}", f"1{maximum}"):
                source = [*controls, dict(row, text=text)]
                repaired = fix(im, source, card)
                self.assertEqual(repaired[-1]["text"], f"1/{maximum}")
                self.assertEqual(source[-1]["text"], text)
            for rows in ([row], [*controls, row, row], [*controls, dict(row, score=.32)],
                         [*controls, dict(row, text=f"2{maximum}")],
                         [*controls, dict(row, text=f"2/{maximum}")], [*controls, dict(row, text="115")]):
                self.assertIsNone(fix(im, rows, card))
            for top, bottom, left, right in ((478, 504, 500, 514), (459, 474, x, x+6),
                                             (459, 474, sx, sx+5), (459, 474, 653, 658)):
                damaged = im.copy()
                damaged[top:bottom, left:right] = 0
                self.assertIsNone(fix(damaged, [*controls, row], card))
            self.assertIsNone(fix(im, [*controls, row], dict(card, kind="huashi")))
            self.assertIsNone(fix(im, [*controls, row], dict(card, count=3)))
