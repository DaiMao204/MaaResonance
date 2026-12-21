"""Replay cold loads and ambiguous sources without touching a running game."""
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import daily_routine_action as daily
    from agent.utils import mall_nav as mall


DEVICES = {
    "pc": ([462, 421, 68, 21], [749, 391, 170, 31], (834, 406)),
    "adb": ([463, 422, 66, 21], [769, 394, 169, 27], (854, 408)),
}
ACTIVE = ([], [{"text": "100"}, {"text": "200"}])
BLANK = ([], [{"text": "S"}])
TAB = ([{"text": "每日活跃", "box": [406, 40, 90, 33]}], [])


def manual(drawer, frames, *, fresh=None, stop_at=None, overlay=False):
    ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    board = np.zeros((720, 1280, 3), dtype=np.uint8)
    marks, taps, back, waits, out = [], [], [], [], StringIO()

    def sleep(_ctx, delay):
        waits.append(delay)
        return stop_at is None or len(waits) < stop_at

    def ocr(_ctx, _frame, tag, roi):
        if roi == daily.ACTIVITY_MILESTONE_LABEL_ROI:
            marks.append(tag)
            return frames[min(len(marks), len(frames)) - 1][1]
        if roi == daily.ACTIVITY_TOP_TABS_ROI:
            return frames[min(len(marks), len(frames)) - 1][0]
        if roi == daily.ACTIVITY_CARD_BOTTOM_ROI and "InitCards" in tag:
            return [{"text": "可领取", "box": [202, 606, 67, 20]}]
        return []

    with (
        redirect_stdout(out),
        patch.object(daily, "_open_drawer", return_value=(board, drawer)),
        patch.object(daily, "_is_drawer", return_value=(bool(fresh), fresh or [])),
        patch.object(daily, "has_lobby_overlay", return_value=overlay),
        patch.object(daily, "safe_screencap", return_value=board),
        patch.object(daily, "_ocr_roi", side_effect=ocr),
        patch.object(daily, "_tap_point", side_effect=lambda _, tag, pt: taps.append((tag, pt)) or True),
        patch.object(daily, "_return_to_lobby", side_effect=lambda _, tag: back.append(tag) or True),
        patch.object(daily, "_dismiss_reward_popup_if_present", return_value=True),
        patch.object(daily, "sleep_with_stop", side_effect=sleep),
    ):
        result = daily.DailyRoutineActivityAction().run(ctx, SimpleNamespace(node_name="Demo"))
    return dict(ok=result.success, taps=taps, reads=len(marks), lobby=back, waits=waits, log=out.getvalue())


def chamber(records, *, stop_at=None):
    ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    taps, back, waits, reads, out = [], [], [], [], StringIO()

    def sleep(_ctx, delay):
        waits.append(delay)
        return stop_at is None or len(waits) < stop_at

    def ocr(_ctx, _frame, tag, roi, *, include_score=False):
        reads.append(tag)
        return records.get(tag, [])

    with (
        redirect_stdout(out),
        patch.object(mall, "return_to_lobby", side_effect=lambda _, tag: back.append(tag) or True),
        patch.object(mall, "safe_screencap", return_value=object()),
        patch.object(mall, "ocr_roi", side_effect=ocr),
        patch.object(mall, "tap_point", side_effect=lambda _, tag, pt: taps.append((tag, pt)) or True),
        patch.object(mall, "sleep_with_stop", side_effect=sleep),
    ):
        ok, reason = mall.enter_current_city_chamber_exchange(ctx, "")
    return dict(ok=ok, reason=reason, taps=taps, reads=reads, lobby=back, waits=waits, log=out.getvalue())


class NavigationColdLoadTest(unittest.TestCase):
    city = {
        "VisitCity": [{"text": "访问城市", "box": [1129, 473, 85, 25]}],
        "City0": [{"text": "商会", "box": [866, 249, 40, 21]}],
    }

    def test_early_and_last_menu_frames_use_only_the_observed_location(self):
        for device, (_, box, expected) in DEVICES.items():
            for blanks in (0, 4, 13):
                with self.subTest(device=device, blanks=blanks):
                    result = chamber({
                        **self.city,
                        f"ChamberMenu{blanks}": [{"text": "8里程點數兌換", "box": box}],
                        "Exch0Title": [{"text": "EXCHANGE STATION"}],
                    })
                    self.assertTrue(result["ok"])
                    self.assertEqual(len(result["taps"]), 3)
                    self.assertEqual(result["taps"][-1], ("TapMileageExchange", expected))
                    self.assertEqual(result["lobby"], ["ToLobby"])

    def test_click_effect_cannot_hide_same_frame_menu_or_revive_a_previous_point(self):
        # #98 MuMu. The two passes are crops of the same screenshot.
        wide = [
            {"text": "里程点数兑换", "box": [792, 393, 123, 26], "score": .86},
            {"text": "运输订单", "box": [789, 306, 86, 27], "score": .99},
            {"text": "列车家具商店", "box": [789, 475, 126, 26], "score": .99},
        ]
        narrow = [dict(wide[0], text="星程点数兑换", box=[789, 391, 128, 30]), *wide[1:]]
        data = {**self.city, "ChamberMenu4": [{"text": "里程点数兑换", "box": [748, 394, 169, 28]}],
                "Exch2List": wide, "ChamberMenuRetry": narrow,
                "ExchR1_0Title": [{"text": "EXCHANGE STATION"}]}
        for bad in ([], wide[:2], wide[1:], narrow, [dict(wide[0], score=.39), *wide[1:]],
                    [*wide, dict(wide[0], box=[756, 484, 123, 26])]):
            result = chamber({**data, "Exch3List": bad})
            self.assertFalse(result["ok"])
            self.assertEqual(len(result["taps"]), 3)
        for shift in (0, 20):
            shifted = [dict(r, box=[r["box"][0] + shift, *r["box"][1:]]) for r in wide]
            result = chamber({**data, "Exch3List": shifted})
            self.assertTrue(result["ok"])
            self.assertEqual([xy for _, xy in result["taps"][2:]], [(832, 408), (854 + shift, 406)])
        self.assertIsNone(mall._mileage_retry_point([dict(wide[0], box=[780, 480, 128, 26])], wide))
        opened = chamber({**data, "Exch3List": wide, "Exch3Title": [{"text": "里程点数兑换"}]})
        self.assertTrue(opened["ok"])
        self.assertEqual(len(opened["taps"]), 3)

    def test_menu_timeout_and_stop_never_reclick_npc_or_guess_a_button(self):
        for stop in (None, 7):
            result = chamber({
                **self.city,
                "ChamberMenu4": [{"text": "里程点数兑换", "box": b} for _, b, _ in DEVICES.values()],
                "ChamberMenu5": [{"text": "里程点数兑换", "box": [2, 40, 40, 30]}],
            }, stop_at=stop)
            self.assertFalse(result["ok"])
            self.assertEqual(result["reason"], "stopped" if stop else "exchange_open_failed")
            self.assertEqual([t[0] for t in result["taps"]], ["TapVisitCity", "TapChamberNpc"])
            self.assertEqual(result["lobby"], ["ToLobby"] if stop else ["ToLobby", "NoExchangeMenuBack"])
            self.assertLessEqual(len(result["reads"]), 16)

    def test_manual_slow_load_uses_one_click_and_no_early_back(self):
        for device, (box, _, _) in DEVICES.items():
            for blanks in (0, 5, 13, 14, 15, 22, 23, 24):
                with self.subTest(device=device, blanks=blanks):
                    result = manual([{"text": "导航手册", "box": box}], [BLANK] * blanks + [ACTIVE])
                    self.assertTrue(result["ok"])
                    self.assertEqual(result["reads"], blanks + 1)
                    self.assertEqual(len(result["taps"]), 1)
                    self.assertEqual(result["lobby"], ["Demo_ActDone"])
                    self.assertNotIn("误入", result["log"])
                    if blanks >= 13:
                        self.assertGreater(sum(result["waits"]), 9.3)
                    if blanks >= 23:
                        self.assertGreater(sum(result["waits"]), 15.3)

    def test_no_fixed_position_when_title_only_or_drawer_is_missing(self):
        drawer = [{"text": "导航手册", "box": DEVICES["adb"][0]}]
        self.assertFalse(manual([], [ACTIVE])["taps"])
        self.assertFalse(manual([], [ACTIVE], fresh=drawer, overlay=True)["taps"])
        self.assertTrue(manual([], [ACTIVE], fresh=drawer)["ok"])
        for page in (BLANK, ([{"text": "导航手册"}], []), ([{"text": "环游手册"}], []),
                     ([{"text": "每日活跃度领奖", "box": [406, 40, 90, 33]}], []),
                     ([{"text": "每日活跃", "box": [406, 540, 90, 33]}], []),
                     (TAB[0] + [{"text": "每日活跃", "box": [606, 40, 90, 33]}], [])):
            result = manual(drawer, [page])
            self.assertFalse(result["ok"])
            self.assertEqual(result["reads"], 25)
            self.assertEqual(len(result["taps"]), 1)
            self.assertNotIn("误入", result["log"])
            self.assertIn("超时", result["log"])

    def test_relocated_drawer_is_required_for_the_single_retry(self):
        original = [{"text": "导航手册", "box": DEVICES["pc"][0]}]
        shifted = [{"text": "导航手册", "box": [358, 421, 68, 21]}]
        for overlay, stop in ((True, None), (False, 7), (False, None)):
            result = manual(original, [BLANK] * 25 + [ACTIVE], fresh=shifted, overlay=overlay, stop_at=stop)
            self.assertEqual(result["ok"], not (overlay or stop))
            self.assertEqual([pt for _, pt in result["taps"]], [(496, 432)] + ([] if overlay or stop else [(392, 432)]))
        stuck = manual(original, [BLANK], fresh=shifted)
        self.assertFalse(stuck["ok"])
        self.assertEqual((len(stuck["taps"]), stuck["reads"]), (2, 49))

    def test_late_manual_preempts_retry_even_if_old_source_remains_recognizable(self):
        for box, _, _ in DEVICES.values():
            drawer = [{"text": "导航手册", "box": box}]
            for stop_at in (None, 15, 17, 22):
                result = manual(drawer, [BLANK] * 22 + [ACTIVE], fresh=drawer, stop_at=stop_at)
                self.assertEqual(result["ok"], stop_at is None)
                self.assertEqual(len(result["taps"]), 1)
                self.assertEqual(bool(result["lobby"]), stop_at is None)

    def test_tab_switch_requires_visible_milestones_before_claiming(self):
        for frames, expected in (([TAB, BLANK, ACTIVE], True), ([TAB, BLANK], False)):
            result = manual([{"text": "导航手册", "box": DEVICES["pc"][0]}], frames)
            self.assertEqual(result["ok"], expected)
            self.assertEqual(result["taps"][1:], [("Demo_ActSelectTab", (451, 56))])
            self.assertLessEqual(result["reads"], 6)
