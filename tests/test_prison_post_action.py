"""第 95 包原料领取、开工后余电的跨端时序回归。"""
import unittest
from unittest.mock import patch

from maa_resonance.logic.planning import (
    format_planning_report_html, format_prison_plan_markdown, plan_prison,
)
from tests.test_prison_live_regression import action, row, snapshot


def read_power(frames):
    def read(ctx, frame, node, roi, **kwargs):
        if node.endswith("Top"):
            assert kwargs["include_score"]
            return frame[0]
        return frame[1] if node.endswith("Dock") else []

    with (
        patch.object(action, "safe_screencap", side_effect=frames),
        patch.object(action, "is_stopping", return_value=False),
        patch.object(action, "sleep_with_stop", return_value=True),
        patch.object(action, "ocr_roi", side_effect=read),
    ):
        return action._read_exit_power(None, "Test", 60)


def drive_raw(frames, start=False, *, bid="raw_synthetic"):
    """顺序为气泡、进页、领取、关奖、领取后轮询。不允许真正拉滑杆或确认。"""
    snap = snapshot()
    snap.prison.buildings = {bid: 10}
    modules = {"raw_predeposit", "raw_start"} if start else {"raw_predeposit"}
    state = action._ExecState(15_000_000_000, 3400, 691363, 15_000_000, enabled_modules=frozenset(modules))
    taps, reads = [], []

    def button(_, node, point):
        taps.append(node)
        return "TapPreBtn" not in node and "RawSelPrisoner" not in node

    def read(_, frame, node, roi, **kwargs):
        if "PreBubble_" in node:
            return [row("生产", 600, 210)]
        if "PreBal_" in node:
            assert kwargs["include_score"]
            reads.append(frame)
        return frame.get(roi, [])

    with (
        patch.object(action, "safe_screencap", side_effect=frames),
        patch.object(action, "is_stopping", return_value=False),
        patch.object(action, "sleep_with_stop", return_value=True),
        patch.object(action, "tap_point", side_effect=button),
        patch.object(action, "ocr_roi", side_effect=read),
        patch.object(action, "_pan_and_find_room", return_value=((410, 260), "ok")),
        patch.object(action, "_exit_zoomed_panel_to_overview", return_value=True),
        patch.object(action, "_ensure_on_prison_overview", return_value=True),
    ):
        action._exec_predeposit_raw_workshops(None, state, snap, 2_500_000, "T")
    return state, snap, taps, reads


class PrisonPostActionTests(unittest.TestCase):
    def test_final_power_requires_two_consecutive_overviews(self):
        def screen(value, score=.99, level=60):
            top = [row(f"Lv{level}", 463, 21), row("20005/2170", 553, 29),
                   row("53/216", 961, 37), row(value, 1162, 36, score)]
            return top, [row("仓库"), row("订单市")]

        for old, new, total in ((43000, 43100, 67000), (40500, 36600, 65000)):
            first, final = screen(f"{old}/{total}"), screen(f"{new}/{total}")
            self.assertEqual(read_power([first, final, final]), (new, total))
            self.assertIsNone(read_power([first, final, first]))
            for bad in (screen(f"{new}/{total}", .47), screen(f"{new}/{total}", level=59),
                        (final[0], [row("开始生产")]), screen("68500/67000"),
                        (final[0] + [row("1", 1095, 34, .15)], final[1])):
                self.assertIsNone(read_power([bad] * 3))
            snap = snapshot()
            snap.prison.power_used, snap.prison.power_max = read_power([final, final])
            report = plan_prison(snap)
            self.assertEqual(report.power_free, total - new)
            for source, label in (("scan", "扫描时余电"), ("exit", "离场前余电"), ("cached", "上次记录余电")):
                report.power_source = source
                self.assertEqual(report.model_dump()["power_source"], source)
                self.assertIn(label, format_prison_plan_markdown(report))
                self.assertIn(label, format_planning_report_html(report))

    @staticmethod
    def panel(bal, status="开始生产", score=.99):
        return {
            action.RAW_PROD_CLAIM_ROI: [row("可领取", 255, 302)],
            action.RAW_PROD_ACTION_ROI: [row(status)],
            action.RAW_PROD_WORKERS_ROI: [row("工作名单13/15")],
            action.RAW_PROD_WAREHOUSE_ROI: [row("原料仓库容量"), row("5263/8500")],
            action.RAW_PREDEPOSIT_BAL_ROI: [row(str(bal), 125, 450, score)],
        }

    def test_delayed_reward_reloads_balance_before_predeposit(self):
        for title in ([row("製作完成", 675, 209, .89)], [row("制作"), row("完成", 750)]):
            for old, new, status, click in ((100, 2456125, "开始生产", False),
                                            (2456125, 100, "开始生产", True),
                                            (2456125, 100, "终止", False)):
                before = self.panel(old, "终止")
                overlay = {**before, action.PRISON_CLAIM_REWARD_ROI: title}
                final = self.panel(new, status)
                state, _, taps, reads = drive_raw([{}, before, overlay, overlay, overlay, {}, before, final, final])
                self.assertEqual(sum("RawPanelClaimDismiss" in t for t in taps), 1)
                self.assertEqual(sum("RawPanelClaimIcon" in t for t in taps), 1)
                self.assertFalse(any(frame is overlay for frame in reads))
                self.assertEqual(state.predeposit_balances["人造纤维原料车间"], new)
                self.assertEqual(sum("TapPreBtn" in t for t in taps), int(click))
                self.assertEqual(state.live_coins, 15_000_000_000)
                self.assertEqual([r.action_type for r in state.executed], ["raw_claim"])

    def test_neither_old_balance_nor_faded_reward_can_arm_spending_or_start(self):
        before = self.panel(100)
        reward = {**before, action.PRISON_CLAIM_REWARD_ROI: [row("製作完成")]}
        blocked = {**before, action.PRISON_WAREHOUSE_OVERFLOW_MODAL_ROI: [row("取消"), row("确认")]}
        for after in ([reward] * 6, [blocked] * 6, [self.panel(100, score=.12)] * 6,
                      [self.panel(100, "")] * 6, [before, self.panel(2456125)] * 3,
                      [before, {}, before, reward, before, blocked]):
            state, _, taps, _ = drive_raw([{}, before, reward, reward, *after], start=True)
            self.assertIsNone(state.predeposit_balances["人造纤维原料车间"])
            self.assertFalse(any(any(key in t for key in ("TapPreBtn", "RawSelPrisoner", "Start", "Confirm")) for t in taps))
            self.assertIn("未核实", state.skipped[-1].detail)
            self.assertEqual(state.live_coins, 15_000_000_000)

    def test_unreadable_claim_receipt_is_not_success_and_invalidates_preclaim_value(self):
        state, _, taps, _ = drive_raw([{}, self.panel(100), {}, *([{}] * 6)], start=True)
        self.assertFalse(state.executed)
        self.assertIsNone(state.predeposit_balances["人造纤维原料车间"])
        self.assertFalse(any("TapPreBtn" in t or "RawSelPrisoner" in t or "RawPanelClaimBadge" in t for t in taps))
