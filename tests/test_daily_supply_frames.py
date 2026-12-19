"""Late MuMu supply titles and PC mall tabs from builds 89–96."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import daily_routine_action as daily


def text(label, box, score=.99):
    return {"text": label, "box": box, "score": score}


class DailySupplyFramesTest(unittest.TestCase):
    # Build 91 MuMu prep first saw the title on frame four. Only the second
    # day's trailing character survived the status strip reread. The full grid
    # below comes from prep2, not the partial lobby scan that followed prep.
    late = ["recommend"] * 3 + ["partial"]
    partial = [(498, 518, 63, 26), (847, 421, 63, 27), (849, 519, 61, 23),
               (1193, 423, 60, 23), (1193, 519, 61, 23), (1198, 321, 55, 24)]
    ready = [(1190, 319, 64, 30), (498, 420, 65, 27), (846, 421, 65, 27),
             (1191, 422, 64, 26), (497, 518, 64, 26), (848, 518, 63, 27), (1190, 514, 65, 32)]
    tabs = [text("特惠礼包", [597, 23, 80, 27]), text("限定服装", [743, 22, 79, 28]),
            text("外观车间", [886, 25, 77, 23])]

    def replay(self, sequence, *, absent=False, retry_found=True):
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        seen, delays = [], []
        image = np.zeros((720, 1280, 3), np.uint8)
        image[404:464, 842:912] = (35, 155, 240)
        image[500:550, 844:912] = (35, 155, 240)

        def capture(context):
            state = sequence[len(seen)]
            seen.append(state)
            if state == "stop":
                context.tasker.stopping = True
            return image if state is not None else None

        def sleep(context, delay):
            delays.append(delay)
            return not context.tasker.stopping

        def ocr(_, frame, tag, roi):
            self.assertIs(frame, image)
            state = seen[-1] if seen else "tabs"
            if isinstance(state, dict):
                return state.get(roi, [])
            if roi == daily.MALL_WIDE_BAR_ROI:
                return self.tabs if state == "tabs" else []
            if roi == daily.ETERNAL_SUPPLY_HEADER_ROI:
                if state == "recommend":
                    return [text("可累计购买", [1104, 146, 78, 17])]
                return [text("无垠补给礼包7日", [907, 141, 356, 54])]
            if roi == daily.ETERNAL_SUPPLY_STATUS_ROI:
                return [text("锁", [537, 426, 21, 15], .959)] if state == "partial" else []
            if roi != daily.ETERNAL_SUPPLY_GRID_ROI:
                return []
            if state == "partial":
                return [text("未解锁", box) for box in self.partial]
            cells = [text("未解锁", box) for box in self.ready]
            if state == "day2only":
                return [cells[1]]
            if state == "wrong_day":
                cells[1] = text("已领取", self.ready[1])
            if state in ("claim", "claimed", "weak", "missing_claim", "conflict_claim", "next", "both"):
                cells[2] = text("已领取" if state in ("claimed", "next", "both") else "领取",
                                self.ready[2], .1 if state == "weak" else .99)
            if state == "missing_claim":
                return cells[1:]
            if state == "conflict_claim":
                cells.append(text("已领取", self.ready[1]))
            if state in ("next", "both", "regressed"):
                cells[5] = text("领取" if state == "next" else "已领取", self.ready[5])
            return cells + [text("领取", [1090, 600, 60, 32])]

        def select_tab(_ctx, tag, keywords, *, drag_left_if_missing):
            self.assertEqual(keywords, ("无垠补给",))
            if tag.endswith("Reopen"):
                self.assertFalse(drag_left_if_missing)
                return retry_found, image, None
            return not absent, image, None

        with (
            patch.object(daily, "open_mall_from_lobby", return_value=(True, "")),
            patch.object(daily, "select_mall_tab", side_effect=select_tab) as select,
            patch.object(daily, "safe_screencap", side_effect=capture),
            patch.object(daily, "sleep_with_stop", side_effect=sleep),
            patch.object(daily, "_ocr_roi", side_effect=ocr),
            patch.object(daily, "_tap_point", return_value=True) as tap,
            patch.object(daily, "_return_to_lobby", return_value=True) as home,
        ):
            result = daily.DailyRoutineEternalSupplyAction().run(ctx, SimpleNamespace(node_name="DailyPrep"))
        self.assertEqual(seen, sequence)
        self.assertEqual(home.call_count, int(seen[-1] not in (None, "stop")))
        self.assertLessEqual(select.call_count, 2)
        return result.success, select.call_count, len(tap.call_args_list), delays

    def test_mumu_waits_for_a_late_title_then_a_full_grid_including_after_reopen(self):
        for delay in (3, 8, 15, 16, 24, 31):
            with self.subTest(delay=delay):
                ok, tabs, taps, _ = self.replay(["recommend"] * delay + ["partial"] * 3 + ["locked"])
                self.assertEqual((ok, tabs, taps), (True, 1 + (delay >= 16), 0))

    def test_missing_title_has_only_one_relocation_and_can_stop(self):
        for delays, last, tabs in ((32, [], 2), (7, ["stop"], 1), (15, [None], 1), (20, ["stop"], 2)):
            self.assertEqual(self.replay(["recommend"] * delays + last)[:3], (False, tabs, 0))
        self.assertEqual(self.replay(["recommend"] * 16, retry_found=False)[:3], (False, 2, 0))

    def test_partial_rows_never_merge_across_frames_and_lost_title_cannot_authorize_input(self):
        for last in ("day2only", "partial", "weak", "recommend", "stop", None, "missing_claim", "conflict_claim"):
            with self.subTest(last=last):
                tail = [last] * (1 if last in ("stop", None) else 3)
                self.assertEqual(self.replay(self.late + tail)[:3], (False, 1, 0))

    def test_fast_and_late_complete_grids_and_pc_absent_tab_add_no_delay(self):
        self.assertEqual(self.replay(["locked"]), (True, 1, 0, []))
        self.assertEqual(self.replay(["recommend"] * 3 + ["locked"]), (True, 1, 0, [.45] * 3))
        self.assertEqual(self.replay(["partial"] * 4), (False, 1, 0, [.45] * 3))
        self.assertEqual(self.replay(["tabs"], absent=True), (True, 1, 0, []))
        self.assertEqual(self.replay(["recommend"], absent=True), (False, 1, 0, []))

    def test_after_a_claim_only_the_original_day_can_confirm_it(self):
        for last in ("claim", "claimed", "locked", "wrong_day", "partial", "recommend"):
            with self.subTest(last=last):
                sequence = ["claim"] + self.late + [last]
                self.assertEqual(self.replay(sequence)[:3], (last == "claimed", 1, 1))

    def test_late_grid_then_two_claims_must_keep_every_prior_day_confirmed(self):
        prefix = ["recommend"] * 8 + ["missing_claim", "conflict_claim", "claim", "next"]
        self.assertEqual(self.replay(prefix + ["both"])[:3], (True, 1, 2))
        self.assertEqual(self.replay(prefix + ["regressed"] * 4)[:3], (False, 1, 2))
