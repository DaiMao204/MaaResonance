"""Replay high-speed capture during a release report and a workshop overflow."""
import unittest
from unittest.mock import Mock, patch

from tests.offline_agent import offline_agent_import
from maa_resonance.logic.planning import AccountSnapshot, build_prison_execution_plan, plan_prison
from maa_resonance.logic.planning.prison_auto_guards import (
    confirmed_prison_release_cards, confirmed_prison_reward, find_warehouse_overflow_cancel_point,
)

with offline_agent_import():
    from agent import prison_plan_action as action


def box(text, x, y, w, h, score=.999):
    return {"text": text, "box": [x, y, w, h], "score": score}


CARDS = [
    box("ARREST WARRANT TSSUED BY B.C.R.I.", 264, 691, 184, 13, .89),
    box("编号：002311", 852, 377, 136, 27, .99),
]
TITLE = box("获得物品", 592, 185, 168, 47, .98)
TIP = box("触碰空白区域退出", 600, 673, 110, 17)
OPENING = [box("仓库容量即将达到上限，领取后将丢失部分物品", 403, 379, 472, 24, .998)]
OVERFLOW = [
    box("仓库容量即将达到上限，领取后将丢失部分物品", 403, 347, 473, 25, .998),
    box("取消", 319, 486, 53, 32), box("确认", 957, 486, 53, 32),
]


class PrisonEntryRecoveryTest(unittest.TestCase):
    def setUp(self):
        for name, value in (("sleep_with_stop", True), ("is_stopping", False)):
            self.enterContext(patch.object(action, name, return_value=value))
        self.swipe = self.enterContext(patch.object(action, "swipe_points", return_value=True))
        self.tap = self.enterContext(patch.object(action, "tap_point", return_value=True))
        self.capture = self.enterContext(patch.object(action, "safe_screencap", return_value="lost"))
        self.enterContext(patch.object(action, "ocr_roi", side_effect=self.read))

    @staticmethod
    def read(_, frame, name, roi, **kwargs):
        if frame == "opening":
            return OPENING
        if frame == "overflow":
            return OVERFLOW
        if frame == "workshop":
            return [box("车间编辑", 957, 673, 80, 23), box("全部领取", 1168, 673, 75, 19)] if "Interior" in name else []
        if frame == "cards" and roi == action.PRISON_OVERVIEW_GRID_ROI:
            return CARDS
        if frame == "quotations" and roi == action.PRISON_OVERVIEW_GRID_ROI:
            return [box("离开这里，风继续吹，人生继续走。", 388, 315, 260, 23),
                    box("自由的钟声为我而鸣。", 389, 201, 160, 22)]
        if frame in ("reward", "title") and roi == action.PRISON_CLAIM_REWARD_ROI:
            return [TITLE]
        if frame == "reward" and roi == action.PRISON_TOOLTIP_EXIT_ROI:
            return [TIP]
        if frame in ("before", "restored", "partial"):
            if roi == action.PRISON_TOP_BAR_ROI:
                if frame == "partial":
                    return [box("帮助", 280, 24, 38, 24)]
                return [box("Lv60", 429, 7, 63, 38), box("56/216", 932, 27, 58, 21)]
            if roi == action.PRISON_BOTTOM_DOCK_ROI:
                return [box("仓库", 45, 595, 60, 25), box("订单站", 143, 595, 60, 25)]
            if roi == action.PRISON_OVERVIEW_GRID_ROI:
                return [box("医务室 LV10" if frame == "before" else "电力中心 LV60", 640, 410, 130, 28)]
        return []

    def test_infirmary_return_with_partial_dock_does_not_tap_stability(self):
        # 18:08:51，放大状态已退出，底栏仅仓库可辨，右上事项一览仍在。
        top = [box("帮助", 280, 25, 38, 23), box("Lv60", 432, 13, 58, 29, .903),
               box("19991/2170", 510, 18, 86, 25), box("56/216", 932, 27, 57, 21),
               box("41000/67000", 1113, 28, 100, 17)]
        dock = [box("仓库", 55, 663, 40, 23), box("证单立", 138, 668, 43, 13, .852)]
        todo = box("事项一览", 1081, 114, 174, 47, .981)
        entries = {action.PRISON_TOP_BAR_ROI: top, action.PRISON_BOTTOM_DOCK_ROI: dock,
                   action.PRISON_TODO_BTN_ROI: [todo]}
        with patch.object(action, "ocr_roi", side_effect=lambda _, f, n, roi, **kw: entries[roi]):
            self.assertTrue(action._unzoom_room_to_overview(None, "InfirmaryDone"))
            self.assertTrue(action._ensure_on_prison_overview(None, "PreStage"))
        self.tap.assert_called_once()
        for header, buttons, markers in (
            (top[:-1], dock, [todo]), (top, dock[1:], [todo]), (top, dock, []),
            (top, dock, [dict(todo, score=.65)]), (top, dock, [dict(todo, text="事项")]),
            (top + [dict(todo, text="编队")], dock, [todo]),
            (top + [dict(todo, text="越狱报告")], dock, [todo]),
            (top[:-1] + [dict(top[-1], text="71000/67000")], dock, [todo]),
        ):
            with self.subTest(header=header, dock=buttons, markers=markers), patch.object(
                action, "ocr_roi", return_value=markers
            ):
                self.assertFalse(action._confirm_overview(None, "f", "Test", header, buttons))

    def test_release_during_first_pan_discards_all_partial_results_and_restarts(self):
        self.capture.side_effect = ["before", "quotations", "cards", "reward", "partial"] + ["restored"] * 6
        hud, _, grid = action._scan_prison_grid(None, "Test", Mock())
        self.assertEqual(hud["level"], 60)
        self.assertEqual(grid["buildings"].get("power_center"), 60)
        self.assertNotIn("infirmary", grid["buildings"])
        self.assertEqual(self.swipe.call_count, 5)
        self.assertEqual([c.args[2] for c in self.tap.call_args_list], [action.PRISON_BREAKOUT_DISMISS_POINT] * 2)

    def test_release_on_dorm_return_or_between_modules_resumes_after_reward(self):
        # 18:16:06，退出二号宿舍时触发整顿中心日报。
        report = [box("共有1名囚犯刑满释放并留下了改造得", 369, 62, 405, 25),
                  box("整顿中心日报", 366, 15, 175, 40)]

        def read(ctx, frame, name, roi, **kw):
            if frame == "daily" and roi == action.PRISON_TOP_BAR_ROI:
                return report
            return self.read(ctx, frame, name, roi, **kw)

        for child in (True, False):
            self.tap.reset_mock()
            self.capture.side_effect = (["宿舍"] if child else []) + ["daily", "daily", "reward", "restored"]
            with self.subTest(child=child), patch.object(action, "ocr_roi", side_effect=read), patch.object(
                action, "_known_prison_child", side_effect=lambda _, tag, frame: frame == "宿舍"
            ):
                recover = action._back_to_prison_overview if child else action._ensure_on_prison_overview
                self.assertTrue(recover(None, "Dorm"))
                expected = [action.PRISON_BACK_POINT] if child else []
                self.assertEqual([c.args[2] for c in self.tap.call_args_list],
                                 expected + [action.PRISON_BREAKOUT_DISMISS_POINT] * 2)
                self.swipe.assert_not_called()

    def test_entry_prisoners_recovered_from_a_complete_pan_frame_only(self):
        initial = [box("Lv60", 429, 7, 63, 38), box("19991/2170", 510, 18, 87, 25),
                   box("41000/67000", 1113, 28, 100, 17)]
        count = box("56/216", 932, 25, 58, 21)
        for kind, expected, checks in (("stable", 56, 1), ("late", 56, 2), ("weak", None, 2),
                                       ("wrong_level", None, 2), ("wrong_page", None, 2)):
            reads = []

            def read(ctx, frame, name, roi, **kwargs):
                if roi == action.PRISON_TOP_BAR_ROI:
                    if "HudRecheck" not in name:
                        return initial
                    reads.append(name)
                    if kind == "late" and len(reads) == 1:
                        return initial
                    if kind == "wrong_level":
                        return [dict(initial[0], text="Lv59"), *initial[1:], count]
                    return [*initial, dict(count, score=.4) if kind == "weak" else count]
                if "HudRecheck" in name and kind == "wrong_page":
                    return []
                return self.read(ctx, frame, name, roi, **kwargs)

            with self.subTest(kind=kind), patch.object(action, "ocr_roi", side_effect=read):
                self.capture.return_value = "restored"
                hud, _, _ = action._scan_prison_grid(None, "Test", Mock())
                self.assertEqual(hud.get("prisoners_current"), expected)
                self.assertEqual(hud.get("prisoners_capacity"), 216 if expected else None)
                self.assertEqual(hud["exp"], 19991)
                self.assertEqual(len(reads), checks)

    def test_partial_or_unrelated_modal_never_authorizes_a_click(self):
        for entries in ([TITLE], [TIP], [TITLE, dict(TIP, score=.25)], [TITLE, TIP, box("确认", 958, 484, 56, 22)]):
            self.assertFalse(confirmed_prison_reward(entries))
        self.assertFalse(confirmed_prison_release_cards(CARDS[:1]))
        self.assertFalse(confirmed_prison_release_cards(CARDS[1:]))
        self.assertFalse(confirmed_prison_release_cards([*CARDS, box("取消", 319, 486, 53, 32)]))
        self.capture.side_effect = ["before", "quotations"] + ["title"] * 7
        self.assertIsNone(action._scan_prison_grid(None, "Test", Mock()))
        self.tap.assert_not_called()
        self.swipe.assert_called_once()

    def test_reward_resume_needs_verified_overview_not_just_an_empty_frame(self):
        self.capture.side_effect = ["lost", "partial", "restored"]
        self.assertTrue(action._recover_prison_reward(None, "reward", "Warehouse"))
        self.tap.assert_called_once()
        self.capture.side_effect = ["lost"] * 4
        self.assertFalse(action._recover_prison_reward(None, "reward", "Warehouse"))
        self.assertEqual(self.tap.call_count, 2)

    def test_overflow_waits_until_cancel_appears_and_requires_workshop_return(self):
        for after, ok in (("workshop", True), ("lost", False), ("overflow", False)):
            self.tap.reset_mock()
            self.capture.side_effect = ["opening", "overflow"] + [after] * 4
            seen, frame = action._dismiss_warehouse_overflow_modal_if_present(
                None, "opening", "Ws", panel="workshop",
            )
            self.assertTrue(seen)
            self.assertEqual(frame, "workshop" if ok else None)
            self.tap.assert_called_once_with(None, "WsWhOverflowCancel", (346, 502))

    def test_never_fall_back_to_blind_cancel(self):
        for rows in (OPENING, OVERFLOW[:1], OVERFLOW[1:], [OVERFLOW[0], dict(OVERFLOW[1], score=.3)],
                     [OVERFLOW[0], dict(OVERFLOW[2], text="取消")], [*OPENING, OVERFLOW[1]]):
            self.assertIsNone(find_warehouse_overflow_cancel_point(rows))
        self.capture.return_value = "opening"
        self.assertEqual(action._dismiss_warehouse_overflow_modal_if_present(None, "opening", "Ws"), (True, None))
        self.tap.assert_not_called()

    def test_missing_raw_workshop_not_treated_as_level_zero(self):
        snap = AccountSnapshot.model_validate({
            "uid": "123456789", "wallet": {"coins": 15_185_275_187},
            "prison": {"level": 60, "buildings": {"research_center": 60, "power_center": 60, "raw_plant": 10}},
        })
        report = plan_prison(snap, scanned_locked_buildings=["raw_sewing"])
        plan = build_prison_execution_plan(snap, report)
        self.assertEqual(set(report.unverified_raw_workshops), {"raw_animal", "raw_synthetic"})
        self.assertFalse(any(r.building_id in report.unverified_raw_workshops for r in report.building_recommendations))
        unlocks = [s.target for s in plan.build_actions if s.action_type == "building_unlock"]
        self.assertIn("缝纫工具原料车间", unlocks)
        self.assertNotIn("动物纤维原料车间", unlocks)
        self.assertNotIn("人造纤维原料车间", unlocks)
