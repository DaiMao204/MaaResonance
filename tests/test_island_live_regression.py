"""Replay selected OCR rows from the 1280×720 island run without a device."""
import json
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from tests.offline_agent import offline_agent_import
from maa_resonance.logic.planning import AccountSnapshot, plan_island
from maa_resonance.logic.planning.island_planner import IslandRunReceipt, format_island_mxu_summary
from maa_resonance.logic.planning.island_scanner import (
    evaluate_island_expand_safe,
    find_island_todo_claim_points,
    is_island_exchange_shop_entries,
    parse_island_expand_modal,
    parse_island_invest_cards,
    parse_island_main_hud,
    parse_island_ops_invest,
    parse_island_report_overview,
    parse_island_trash_screen,
)

with offline_agent_import():
    from agent import island_plan_action as action
    from agent import planning_lobby


def row(text, x=700, y=200):
    return {"text": text, "box": [x - 5, y - 5, 10, 10], "score": .99}


class IslandLiveRegressionTests(unittest.TestCase):
    def test_trash_only_task_reports_failed_entry_or_collect_tap(self):
        for failure in ("TapBroom", "TapCollect"):
            with self.subTest(failure=failure), TemporaryDirectory() as tmp, ExitStack() as stack:
                scan = action._scan_and_maybe_collect_trash
                fake = self._mock_daily_run(stack, tmp)
                fake["_resolve_plan_params"].return_value.update(enabled_modules=["collect_trash"],
                                                                 mod_pick_collect_trash=True)
                fake["_scan_and_maybe_collect_trash"].side_effect = scan
                fake["tap_point"].side_effect = lambda ctx, node, pt: not node.endswith(failure)

                def read(_, frame, name, roi, **kwargs):
                    if name.endswith("TrashBtns"):
                        return [row("一键收取", 1168, 644)]
                    if name.endswith("TrashSto"):
                        return [row("400/2700")]
                    return []

                fake["ocr_roi"].side_effect = read
                receipt = self._daily_result(tmp, False)
                self.assertEqual([(s["stage"], s["status"]) for s in receipt["skipped"]],
                                 [("collect_trash", "failed")])
                self.assertTrue(fake["tap_point"].call_args.args[1].endswith(failure))
                fake["_return_to_lobby_from_island"].assert_called_once()

    def test_pc_slow_drawer_mumu_empty_drawer_and_changed_page(self):
        # 第 47 包 PC 两次早期轮询只读到 SUPERMAN，回主页时才出现好友页签。
        header = [row("FRIEND"), row("好友"), row("清扫"), row("治安"), row("访问记录")]
        for case, expected in (
            ("PC", ["OpenDrawer0", "SelectTab", "VisitFirst"]),
            ("PC-late", ["OpenDrawer0", "SelectTab", "VisitFirst"]),
            ("MuMu", ["OpenDrawer0", "SelectTab"]),
            ("retry", ["OpenDrawer0", "OpenDrawer1", "SelectTab", "VisitFirst"]),
            ("PC-unchanged", ["OpenDrawer0", "OpenDrawer1"]),
            ("other-page", ["OpenDrawer0"]), ("lost-after-tab", ["OpenDrawer0", "SelectTab"]),
        ):
            def read(_, frame, name, roi, **kwargs):
                if case == "PC-unchanged" and name.startswith("FHdr"):
                    return [row("SUPERMAN TACI")]
                if name.startswith("FHdr0_"):
                    if case == "PC" and name in ("FHdr0_0", "FHdr0_1"):
                        return [row("SUPERMAN TACH")]
                    if case == "PC-late" and not name.endswith("late"):
                        return []
                    if case in ("retry", "other-page"):
                        return []
                if case == "lost-after-tab" and "AfterTab" in name:
                    return [row("管理中心")]
                if name.startswith("FHdr"):
                    return header
                if name == "List":
                    return [row("2", 155, 670), row("/", 161, 461)] if case == "MuMu" else [row("访问", 515, 237)]
                if case in ("retry", "PC-unchanged"):
                    return {"RetryMainTop": [row("管理中心"), row("装修商店")],
                            "RetryMainDock": [row("巡逻"), row("导航")]}.get(name, [])
                return []

            with self.subTest(case=case), ExitStack() as stack:
                for key, value in (("safe_screencap", object()), ("sleep_with_stop", True), ("is_stopping", False),
                                   ("_ensure_on_island_main", True), ("_is_on_friend_island", True)):
                    stack.enter_context(patch.object(action, key, return_value=value))
                stack.enter_context(patch.object(action, "ocr_roi", side_effect=read))
                tap = stack.enter_context(patch.object(action, "tap_point", return_value=True))
                state = action._IslandExecState()
                ok = action._open_friends_drawer_and_visit_first(
                    None, "", action.ISLAND_FRIENDS_SECURITY_TAB_POINT, state=state,
                )
                self.assertEqual(ok, "VisitFirst" in expected)
                self.assertEqual([c.args[1] for c in tap.call_args_list], expected)
                self.assertEqual(state.failed("friends_social"), case in ("other-page", "lost-after-tab", "PC-unchanged"))
                if "OpenDrawer1" in expected:
                    self.assertEqual(tap.call_args_list[1].kwargs["duration_ms"], 270)
                self.assertEqual(any(s.status == "skipped" for s in state.skipped), case == "MuMu")

    def test_pc_full_trash_station_late_capacity_notice_vetoes_apparent_decrease(self):
        for late in (False, True):
            def read(_, frame, name, roi, **kwargs):
                if name == "TrashBtns":
                    return [row("一键收取", 1168, 644)]
                if name == "TrashFeedback":
                    return [row("x100", 600, 342)]
                if late and name == "TrashFeedbackAfter0":
                    return [row("压缩垃圾暂存区容量不足", 640, 359)]
                if name.startswith("TrashSto"):
                    return [row("400/2700" if late and "After" in name else "5400/2700")]
                return []

            with self.subTest(late=late), ExitStack() as stack:
                state = action._IslandExecState()
                tap = self._simulate(stack, read)
                info = action._scan_and_maybe_collect_trash(None, "", collect_trash=True, state=state)
                self.assertEqual(bool(info.get("collection_blocked")), late)
                self.assertEqual(state.trash_blocks_collected, 0)
                self.assertFalse(state.executed)
                self.assertEqual([c.args[1] for c in tap.call_args_list], ["TapBroom", "TapCollect"])

    def test_pc_and_mumu_pending_trash_uses_only_the_matching_field(self):
        label = row("待压缩垃圾数量：", 665, 174)
        low = dict(row("2", 739, 176), score=.1904)
        high = dict(row("25954572", 805, 173), score=.9994)
        for device, entries, expected in (
            ("PC", [label, low, high], 25_954_572),
            ("PC", [high, low, label, high], 25_954_572),
            ("MuMu", [row("待压缩垃圾数量：9,863,037", 735, 175)], 9_863_037),
            ("MuMu", [label, row("0", 801, 173), row("256", 798, 147), row("4", 565, 172)], 0),
            ("冲突", [label, dict(low, score=.98), high], None),
            ("低分", [label, low], None),
            ("缺分", [label, dict(high, score=None)], None),
            ("缺少标题", [high], None),
            ("金额残缺", [label, row("25,954,57", 805, 173)], None),
        ):
            def read(_, frame, name, roi, **kwargs):
                if name == "TrashPend":
                    self.assertTrue(kwargs.get("include_score"))
                    return entries
                return []

            with self.subTest(device=device, entries=entries), ExitStack() as stack:
                self._simulate(stack, read)
                data = action._scan_and_maybe_collect_trash(
                    None, "", collect_trash=False, state=action._IslandExecState(),
                )
                self.assertEqual(data.get("trash_pending_raw"), expected)
                snap = AccountSnapshot()
                snap.island.trash_pending_raw = data.get("trash_pending_raw")
                report = plan_island(snap)
                self.assertEqual(any("一键收取" in a.title for a in report.daily_actions), (expected or 0) >= 100)
                for rendered in (format_island_mxu_summary(report), action.format_island_plan_markdown(report),
                                 action.format_island_report_html(report)):
                    self.assertIn("待压缩 未核实" if expected is None else f"待压缩 {expected:,}", rendered)

    def test_visitors_report_slot_rejects_noise_low_score_and_conflict(self):
        valid = {"box": [719, 433, 62, 21], "score": .9999, "text": "93392"}
        noise = [row("游客人数", 757, 421), row("1", 802, 415), row("35/200", 966, 445)]
        self.assertEqual(parse_island_report_overview([], [], [valid, *noise])["total_visitors"], 93_392)
        for candidates in ([dict(valid, score=.4)], [valid, row("93515", 753, 444)], [dict(valid, text="93/392")]):
            self.assertNotIn("total_visitors", parse_island_report_overview([], [], candidates))

    def test_visitors_cross_page_conflict_reuses_claim_readback_or_verifies_before_invest(self):
        # 第30包报表 93,392，营运页领取前后两帧均为 93,515。
        for report, claim, second, expected in (
            (93392, True, 93515, 93515), (93392, False, 93515, 93515),
            (93392, False, 93516, None), (93392, False, None, None),
            (94515, False, 93515, None), (93515, False, None, 93515),
        ):
            observed = []

            def read(_, frame, name, roi, **kwargs):
                observed.append(name)
                if name in ("OpsMetrics", "OpsAfterMet", "OpsVisitorsCheck"):
                    count = 93515 if name == "OpsMetrics" else second
                    return [row("当前营业概况"), row("当前分成比例"), row("游客人数累计", 960, 285)] + (
                        [{"text": str(count), "box": [1121, 272, 81, 36], "score": .9999}] if count else [])
                if name == "OpsFooter":
                    return [row("当前收益", 723, 644), row("38359", 980, 632), row("收钱", 1169, 646)]
                if name == "OpsAfterFoot":
                    return [row("当前收益", 723, 644), row("0", 980, 632), row("收钱", 1169, 646)]
                return []

            with self.subTest(report=report, claim=claim, second=second), ExitStack() as stack:
                tap = self._simulate(stack, read)
                state = action._IslandExecState()
                ops, _ = action._scan_and_maybe_claim_ops(
                    None, "", report_visitors=report, claim_revenue=claim, state=state)
                self.assertEqual(ops["total_visitors"], expected)
                self.assertEqual("OpsVisitorsCheck" in observed, not claim and report != 93515)
                self.assertEqual("visitor_note" in ops, report != 93515)
                if report != 93515:
                    self.assertIn(f"{report:,}", ops["visitor_note"])
                    self.assertIn("93,515", ops["visitor_note"])
                self.assertEqual(state.revenue_claimed_coins, 38359 if claim else 0)
                self.assertEqual(sum(c.args[1] == "ClaimRev" for c in tap.call_args_list), int(claim))

    def test_management_limit_toast_is_evidence_but_no_modal_is_not(self):
        # 04:24:48. Only the first frame contains the limit notification.
        for label, score, expected in (("海岛规模已达上限", 1., 6), ("管理", .827, None),
                                       ("海岛规模已达上限", .3, None), ("暂存区存储达到上限", .99, None)):
            def read(_, frame, name, roi, **kwargs):
                return [dict(row(label, 640, 359), score=score)] if name == "ExpChk0" else []
            with self.subTest(label=label, score=score), ExitStack() as stack:
                tap = stack.enter_context(patch.object(action, "tap_point", return_value=True))
                stack.enter_context(patch.object(action, "safe_screencap", return_value=object()))
                stack.enter_context(patch.object(action, "ocr_roi", side_effect=read))
                stack.enter_context(patch.object(action, "sleep_with_stop", return_value=True))
                stack.enter_context(patch.object(action, "_ensure_on_island_main", return_value=True))
                state = action._IslandExecState()
                info = action._scan_and_maybe_expand_island(
                    None, "", allow_execute=True, current_level=41, live_coins=15_181_745_200,
                    live_tickets=223342, reserve_coins=15_000_000, state=state)
                self.assertEqual(info.get("unlocked_islands"), expected)
                self.assertEqual("已达上限" in state.skipped[0].detail, expected == 6)
                self.assertEqual([c.args[1] for c in tap.call_args_list], ["OpenExp"])
                self.assertEqual(state.islands_expanded, 0)

    def test_management_trash_notice_and_missing_leftmost_production(self):
        header = self.production_header()
        header[1] = row("总计：306/h", 1190, 66)
        header[7]["score"] = .792
        self.assertNotIn("producing_islands", parse_island_trash_screen(header, [], [], []))
        columns = self.production_header()[2:] + [row("10/h", 613, 118)]
        for toast in ("压缩垃圾暂存区容量不足 method=playground.clean rc=1",
                      "宿垃圾暂存区容量不method=playground.cleanro",
                      "压缩垃圾暂存区容量不method=playground.clean rc=1"):
            def read(_, frame, name, roi, **kwargs):
                if name == "TrashFeedback":
                    self.assertLess(roi[0], 282)
                    self.assertGreater(roi[0] + roi[2], 995)
                    return [row(toast, 640, 359), row("停止压缩，暂存区存储达到上限", 810, 215)]
                if name.startswith("TrashSto"):
                    return [row("1000/500")]
                return {"TrashHdr": header, "TrashColumns": columns,
                        "TrashBtns": [row("一键收取", 1168, 644), row("一键处理", 1010, 644)]}.get(name, [])
            with self.subTest(toast=toast), ExitStack() as stack:
                state = action._IslandExecState()
                tap = self._simulate(stack, read)
                info = action._scan_and_maybe_collect_trash(None, "", collect_trash=True, state=state)
                self.assertEqual(info["producing_islands"], 6)
                self.assertTrue(info["collection_blocked"])
                self.assertIn("压缩垃圾暂存区容量不足", state.skipped[0].detail)
                self.assertNotIn("列车", state.skipped[0].detail)
                self.assertFalse(state.executed)
                self.assertEqual([c.args[1] for c in tap.call_args_list], ["TapBroom", "TapCollect"])
                self.assertEqual(state.trash_blocks_collected, 0)

    def test_management_unread_footer_and_explicit_zero_are_distinct(self):
        for amount, expected, label in (([], None, "未读"), ([row("0", 980, 632)], 0, "为 0")):
            def read(_, frame, name, roi, **kwargs):
                if name == "OpsFooter":
                    return [row("当前收益", 723, 644), row("（税后分成）", 1033, 660), row("收钱", 1169, 646), *amount]
                return []
            with self.subTest(value=expected), ExitStack() as stack:
                tap = self._simulate(stack, read)
                state = action._IslandExecState()
                ops, _ = action._scan_and_maybe_claim_ops(None, "", claim_revenue=True, state=state)
                self.assertEqual(ops.get("pending_revenue_coins"), expected)
                self.assertIn(label, state.skipped[0].detail)
                self.assertFalse(any(c.args[1] == "ClaimRev" for c in tap.call_args_list))
                snapshot = AccountSnapshot()
                snapshot.island.pending_revenue_coins = expected
                snapshot.island.today_revenue_coins = 4000
                report = plan_island(snapshot)
                for rendered in (format_island_mxu_summary(report), action.format_island_plan_markdown(report),
                                 action.format_island_report_html(report)):
                    self.assertIn("待领 未读" if expected is None else "待领 0 币", rendered)

    def test_management_trash_empty_and_unread_are_not_collection_failures(self):
        for storage, label in (([], "未读到"), ([row("0/500")], "暂存区为空")):
            with self.subTest(label=label), ExitStack() as stack:
                tap = self._simulate(stack, lambda _, frame, name, roi, **kw: storage if name == "TrashSto" else [])
                state = action._IslandExecState()
                action._scan_and_maybe_collect_trash(None, "", collect_trash=True, state=state)
                self.assertIn(label, state.skipped[0].detail)
                self.assertEqual([c.args[1] for c in tap.call_args_list], ["TapBroom"])

    def test_trash_capacity_uses_whole_number_and_rejects_conflicts(self):
        for text in ("1000/500", "1,000/500", "压缩垃圾暂存区 １，０００／５００"):
            info = parse_island_trash_screen([], [], [], [row(text)])
            self.assertEqual((info["trash_blocks_stored"], info["trash_blocks_cap"]), (1000, 500))
        for entries in ([row("1,00/500")], [row("1000/500.8")], [row("0/0")], [row("1000500")],
                        [row("1000/500"), row("0/500")], [dict(row("0/500"), score=.23)]):
            self.assertNotIn("trash_blocks_stored", parse_island_trash_screen([], [], [], entries))

    def test_management_wide_report_recovers_missing_pet_score_only_in_score_slot(self):
        def read(_, img, name, roi, **kwargs):
            if name == "RepChk0":
                return [row("海岛经营报表"), row("0", 1060, 238), row("0", 643, 238),
                        dict(row("4", 938, 238), score=.29), row("19", 530, 554)]
            if name == "RepScores":
                return [row("8869", 696, 238), row("919", 818, 238), row("30%", 1060, 288)]
            return []
        with ExitStack() as stack:
            for name in ("tap_point", "sleep_with_stop", "_ensure_on_island_main", "safe_screencap"):
                stack.enter_context(patch.object(action, name, return_value=True))
            stack.enter_context(patch.object(action, "ocr_roi", side_effect=read))
            result = action._scan_report_modal(None, "")
        self.assertEqual(result["scores"], {"宠物": 0, "舒适": 8869, "娱乐": 919})

    def test_dual_hud_zero_noisy_footer_and_unverified_amounts(self):
        # PC and MuMu #92. Keep daily income distinct from the independent amount underneath.
        pc = [row("今日收益396k", 183, 640), dict(row("®", 153, 667), score=.131),
              dict(row("0", 172, 668), score=.941)]
        adb = [row("今日收益17k", 182, 639), dict(row("国", 148, 667), score=.155),
               dict(row("0", 173, 667), score=.970)]
        footer = [row("当前收益", 724, 644), row("（税后分成）", 1033, 660), row("收钱", 1169, 646),
                  dict(text="1", box=[1034, 633, 9, 7], score=.112),
                  dict(text="-", box=[1057, 634, 8, 10], score=.241)]
        cases = (
            (pc, [pc[0], dict(row("0", 158, 668), score=.868)], footer, {}, 0),
            (adb, adb, footer[:3], {}, 0),
            (adb, adb, footer, {"pending_revenue_coins": 23000}, 23000),
            (pc, pc, footer, {"pending_revenue_coins": None}, None),
            (pc, pc, footer + [dict(row("1", 1060, 640), score=.12)], {}, None),
            (pc, pc, footer[1:], {}, None),
            (adb, adb + [dict(row("3", 158, 669), score=.14)], footer, {}, None),
            (adb, adb[:-1], footer, {}, None),
            (pc[:-1], pc, footer, {}, None),
            (pc, [pc[0], dict(pc[-1], score=.2)], footer, {}, None),
        )
        for mode, (first, last, rows, pending, expected) in (
            (mode, case) for mode in ("plan_only", "execute_safe_auto") for case in cases
        ):
            with self.subTest(mode=mode, expected=expected, last=last), TemporaryDirectory() as tmp, ExitStack() as stack:
                fake = self._mock_daily_run(stack, tmp)
                stack.enter_context(patch.object(action, "_is_on_island_main", side_effect=[False, True, True]))
                fake["_resolve_plan_params"].return_value["exec_mode"] = mode
                fake["_resolve_plan_params"].return_value["enabled_modules"] = ["claim_revenue"]
                def read(_, frame, name, roi, **kwargs):
                    if name.endswith("HudLeft"):
                        return last if "Post" in name else first
                    return []
                fake["ocr_roi"].side_effect = read
                def ops(*args, state, **kwargs):
                    state.zero_footer_candidate = action.island_footer_zero_candidate(rows)
                    return pending, {}
                fake["_scan_and_maybe_claim_ops"].side_effect = ops
                self._daily_result(tmp, True)
                path = action._island_state_path_for_uid("123456789")
                stored = action.load_merged_module_snapshot(path).island
                self.assertEqual(stored.pending_revenue_coins, expected)
                if expected == 0:
                    text = (path.parent / "latest_island_report_123456789.md").read_text("utf8")
                    self.assertIn("待领 0 币", text)
                self.assertFalse(any("ClaimRev" in c.args[1] for c in fake["tap_point"].call_args_list))

    def test_visible_todo_advice_tracks_results_and_ignores_mixed_labels(self):
        for labels, expected in (
            ([row("已领取", 1211, y) for y in (134, 278, 421, 564, 701)], "clear"),
            ([row("追踪", 1211, 134), row("已领取", 1211, 278)], "clear"),
            ([row("追踪", 1211, 134), row("领取", 1211, 135)], "unverified"),
            ([row("已", 1180, 134), row("领取", 1211, 134)], "unverified"),
            ([row("已领取", 1211, 278), dict(row("领取", 1211, 134), score=.1)], "unverified"),
            ([], "unverified"),
        ):
            with self.subTest(labels=labels), ExitStack() as stack:
                tap = self._simulate(stack, lambda *a, **k: labels)
                stack.enter_context(patch.object(action, "poll_screen", return_value=(object(), True, False)))
                state = action._IslandExecState()
                self.assertEqual(action._exec_claim_todo_rewards(None, "", state), 0)
                self.assertEqual(state.todo_state, expected)
                self.assertEqual([c.args[1] for c in tap.call_args_list], ["OpenTodo"])
                report = plan_island(AccountSnapshot(), action.IslandPlanOptions(todo_state=state.todo_state))
                todo = [d for d in report.daily_actions if "事项一览" in d.title]
                self.assertEqual(len(todo), 1)
                self.assertEqual(todo[0].priority, "optional")
                self.assertIn("本屏" if expected == "clear" else "待核实", todo[0].title)

    def test_post_todo_claim_needs_unambiguous_same_row_or_reward(self):
        for y in (134, 278):
            for label in ("追踪", "已领取"):
                for pending, popup, expected in (
                    ([], False, 1),
                    ([row("领取", 1211, y + 1)], False, 0),
                    ([dict(row("领 取", 1139, y + 12), score=.13)], False, 0),
                    ([row("可领取", 1211, y - 22)], True, 1),
                    ([row("领奖", 1211, y - 22)], False, 0),
                ):
                    def read(_, frame, name, roi, **kwargs):
                        if name == "TodoBtns0":
                            return [row("领取", 1211, y)]
                        if name.startswith("TodoBtns"):
                            return [row(label, 1211, y), row("追踪", 1211, y + 144), *pending]
                        return [row("海岛等级")] if "TodoLvl" in name else []
                    with self.subTest(y=y, label=label, pending=pending, popup=popup), ExitStack() as stack:
                        tap = self._simulate(stack, read)
                        stack.enter_context(patch.object(action, "has_reward_popup_entries", return_value=popup))
                        state = action._IslandExecState()
                        self.assertEqual(action._exec_claim_todo_rewards(None, "", state), expected)
                        self.assertEqual(state.todo_state, "unverified" if pending else "clear")
                        self.assertEqual([c.args[1] for c in tap.call_args_list], ["OpenTodo", "TodoClaim0"])

    def test_management_no_current_hud_does_not_reuse_cached_revenue_or_monsters(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            fake = self._mock_daily_run(stack, tmp)
            fake["_resolve_plan_params"].return_value["enabled_modules"] = ["auto_expand"]
            fake["_scan_and_maybe_expand_island"].return_value = {"unlocked_islands": 6}
            fake["_scan_report_modal"].return_value = {"cabin_level": 6, "stability_current": 189}
            fake["_scan_and_maybe_collect_trash"].return_value = {"collection_blocked": True}
            path = action._island_state_path_for_uid("123456789")
            action.save_account_snapshot_sections(path, uid="123456789", island={
                "pending_revenue_coins": 15800, "active_monsters": 4, "trash_pending_raw": 25954572,
            })
            self._daily_result(tmp, True)
            stored = action.load_merged_module_snapshot(path).island
            report = plan_island(AccountSnapshot(island=stored))
            self.assertEqual((report.stage, report.unlocked_islands), ("transition", 6))
            self.assertIsNone(report.pending_revenue_coins)
            self.assertIsNone(report.trash_pending_raw)
            self.assertIsNone(report.active_monsters)
            rendered = (path.parent / "latest_island_report_123456789.md").read_text(encoding="utf-8")
            self.assertIn("待领 未读", rendered)
            self.assertIn("压缩垃圾暂存区容量不足", rendered)
            self.assertNotIn("请优先运行【一键收取】", rendered)

    @staticmethod
    def production_header():
        return ([row("海岛垃圾产出总览"), row("总计：296/h", 1191, 66)]
                + [row(f"{i:02d}", 1220 - i * 100, 102) for i in range(1, 7)]
                + [row("256/h" if i == 1 else "10/h", 1220 - i * 100, 119) for i in range(1, 6)])

    def test_production_count_requires_contiguous_numbered_columns_and_agreeing_total(self):
        def count(header):
            return parse_island_trash_screen(header, [], [], []).get("producing_islands")
        header = self.production_header()
        self.assertEqual(count(header), 5)
        for cut in (header[:-1], header[:3] + header[4:], header + [row("10/h", 620, 119)],
                    header[:-1] + [row("10/h", 620, 119)], header[:-1] + [dict(header[-1], score=.4)]):
            self.assertIsNone(count(cut))
        header[1] = row("总计：306/h", 1191, 66)
        self.assertEqual(count(header + [row("10/h", 620, 119)]), 6)

    def test_post_hud_icon_noise_and_missing_monster_label_are_not_counts(self):
        labels = [row("X182", 295, 674), dict(row("9", 296, 634), score=.199526), row("30%", 416, 675)]
        self.assertNotIn("active_monsters", parse_island_main_hud([], [], labels))
        with patch.object(action, "ocr_roi", return_value=labels):
            self.assertIsNone(action._read_live_own_monster_count(None, None, ""))
            labels.append(dict(row("X0", 354, 675), score=.577686))
            self.assertEqual(action._read_live_own_monster_count(None, None, ""), 0)
        self.assertEqual(parse_island_main_hud([], [], labels),
                         {"active_monsters": 0, "visitors_current": 182, "cleanliness_pct": 30})

    def test_no_investment_attempt_when_remaining_zero_or_unread(self):
        summary = [row("1,300,000", 560), row("已投资金额", 560), row("160", 1120)]
        for value in ([], [row("0", 1226, 169)]):
            info = parse_island_ops_invest([row("剩余投资次数：", 1159, 169), *value], summary)
            self.assertEqual(info["invested_total"], 1300000)
            state = action._IslandExecState()
            with patch.object(action, "tap_point") as tap:
                action._maybe_exec_island_invest(None, "", ops_data={}, invest_data=info, reserve_coins=0, state=state)
                tap.assert_not_called()
            self.assertIn("为 0" if value else "未读清", state.skipped[0].detail)

    def test_visible_todo_with_clipped_claim_and_tracking_does_not_click_either(self):
        def read(_, frame, name, roi, **kwargs):
            return [row("已领取", 1211, 420), row("口领取", 1211, 701), row("追踪", 1212, 133)]
        with ExitStack() as stack:
            tap = self._simulate(stack, read)
            state = action._IslandExecState()
            self.assertEqual(action._exec_claim_todo_rewards(None, "", state), 0)
            self.assertIn("已进入事项一览", state.skipped[0].detail)
            self.assertEqual([call.args[1] for call in tap.call_args_list], ["OpenTodo"])

    def test_late_expansion_debit_only_reconciles_with_complete_battle_and_two_balances(self):
        before, after = 15_180_604_818, 15_179_640_698
        award = dict(coins=35880, tickets=900, shells=30)
        for balance, tickets, rewards, todo, expected in (
            (after, 223342, [award], 0, 1),
            (after + 1, 223342, [award], 0, 0),
            (after, 223341, [award], 0, 0),
            (None, 223342, [award], 0, 0),
            (after, 223342, [dict(coins=35880)], 0, 0),
            (after, 223342, [], 0, 0),
            (after, 223342, [award], 1, 0),
        ):
            def read(_, frame, name, roi, **kwargs):
                if name.endswith("ExpModal"):
                    return [row("海岛扩建"), row("15B/1M", 570, 363), row("232K/10K", 708, 362), row("需求：海岛LV30")]
                if name.endswith("ExpBtns"):
                    return [row("取消", 347, 542), row("确认", 982, 542)]
                if "DebitTickets" in name or name.endswith(("ExpAfterTickets", "HudTkt")):
                    return [row(str(tickets if "Post" in name else 232442), 890, 76)]
                if name.endswith("HudShl"):
                    return [row("1620" if "Post" in name else "1590", 1085, 76)]
                if "LobbyAssets" in name and balance:
                    return [row("资产", 222, 691), row(str(balance), 307, 692)]
                return []

            def fight(*args, state, **kwargs):
                self.assertTrue(state.expansion_pending)
                self.assertEqual(action._scan_and_maybe_expand_island(
                    None, "Again", allow_execute=True, current_level=41, live_coins=before,
                    live_tickets=232442, reserve_coins=15_000_000, state=state), {})
                state.own_monsters_cleared = 1
                state.todo_rewards_claimed = todo
                state.battle_rewards.extend(rewards)

            with self.subTest(balance=balance, tickets=tickets, rewards=rewards, todo=todo), TemporaryDirectory() as tmp, ExitStack() as stack:
                stack.enter_context(patch.object(action, "ROOT_PATH", Path(tmp)))
                tap = self._simulate(stack, read)
                for name, value in {
                    "_resolve_plan_params": {"exec_mode": "execute_safe_auto", "auto_scope": "custom",
                        "mod_pick_auto_expand": True, "mod_pick_clear_own_monsters": True,
                        "auto_open_report": False, "diag_export_mode": "off"},
                    "_navigate_lobby_to_island": (True, "123456789", {"coins": before}, "ok"),
                    "_scan_report_modal": {"level": 41}, "_scan_and_maybe_claim_ops": ({}, {"live_coins": before}),
                    "_scan_and_maybe_collect_trash": parse_island_trash_screen(self.production_header(), [], [], []),
                    "_scan_exchange_shop_readonly": {}, "_return_to_lobby_from_island": True,
                }.items():
                    stack.enter_context(patch.object(action, name, return_value=value))
                stack.enter_context(patch.object(action, "_is_on_island_main", side_effect=lambda _, f, tag: not tag.endswith("Init")))
                stack.enter_context(patch.object(action, "_exec_clear_own_monsters", side_effect=fight))
                self.assertTrue(action.IslandPlanScanAction().run(None, None).success)
                path = Path(tmp) / "config/planning/latest_island_report_123456789.json"
                report = json.loads(path.read_text(encoding="utf-8"))
                receipt = report["run_receipt"]
                self.assertEqual((receipt["islands_expanded"], receipt["expand_spent_coins"], receipt["expand_spent_tickets"]),
                                 (expected, expected * 1000000, expected * 10000))
                self.assertEqual((receipt["coins_after"], receipt["tickets_after"]), (balance, tickets))
                self.assertEqual(report["island"]["unlocked_islands"], 6 if expected else None)
                self.assertEqual([c.args[1] for c in tap.call_args_list],
                                 ["IslandPlanExpandOpenExp", "IslandPlanExpandExpConfirm"])

    def test_battle_visitor_overlay_dismisses_once_and_reads_rewards_before_next(self):
        for own in (True, False):
            state = action._IslandExecState()
            frames = iter(["编队", "游客", "游客", "结算", "主页"])
            def read(_, frame, node, roi, **kwargs):
                if "FormBtn" in node:
                    return [row("开始作战")]
                if "FormCost" in node:
                    return [row("-0", 1200, 436)]
                if "SettleCenter" in node:
                    return ([row("战胜利", 213, 451), row("游客数量+2", 657, 256)] if frame == "游客"
                            else [row("作战胜利", 190, 451)])
                if "SettleRight" in node:
                    return [row("下一步", 1179, 665)]
                if node.endswith("Stability"):
                    return [row("蜃息岛稳定指数：188/200", 245, 366)]
                for key, value in (("coins", "25117"), ("tickets", "900"), ("shells", "30")):
                    if node.endswith("Reward" + key):
                        return [row(value)]
                return []
            with (
                self.subTest(own=own),
                patch.object(action, "safe_screencap", side_effect=lambda _: next(frames)),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "ocr_roi", side_effect=read),
                patch.object(action, "_is_on_island_main", side_effect=lambda _, frame, __: frame == "主页"),
                patch.object(action, "tap_point", return_value=True) as taps,
                patch.object(action.BattleAutoplayLoopAction, "victory_seen", True),
                patch.object(action.BattleAutoplayLoopAction, "run", return_value=True) as play,
            ):
                self.assertEqual(action._run_zero_cost_monster_battle(None, "T", state=state, is_friend_island=not own),
                                 (True, "ok"))
                self.assertFalse(json.loads(play.call_args.args[-1].custom_action_param)["read_option_nodes"])
                self.assertEqual([c.args[1] for c in taps.call_args_list], ["TStartBattle", "TVisitorDismiss", "TSettleNext2"])
                self.assertEqual(state.own_stability_after, 188 if own else None)
                self.assertEqual(state.battle_rewards, [dict(visitors=2, coins=25117, shells=30, tickets=900,
                                                              stability_current=188, stability_max=200)])
        for false_positive in (row("游客数量+2", 185, 245), row("游客数量-2", 657, 256), row("游客数量", 657, 256)):
            self.assertIsNone(action.island_visitor_bonus([false_positive]))

    def test_island_victory_can_precede_rewards_and_next_is_located_again(self):
        # 17:24:00 作战胜利、MVP、下一步均可见，稳定指数区域只有「宝」。
        for late, retries in ((True, 1), (False, 2)):
            state = action._IslandExecState()
            frames = iter(["编队", *range(retries + 1), "主页"])

            def read(_, frame, node, roi, **kwargs):
                if "FormBtn" in node:
                    return [row("开始作战")]
                if "FormCost" in node:
                    return [row("-0", 1200, 436)]
                if "SettleCenter" in node:
                    return [row("作战胜利", 190, 451), row("MVP")]
                if "SettleRight" in node:
                    return [row("下一步", 1179 - frame * 8, 665)]
                if node.endswith("Stability"):
                    return [row("蜃息岛稳定指数：198/200" if late and frame else "宝")]
                if node.endswith("Rewardcoins"):
                    return [row("26746")]
                return []

            with (
                self.subTest(late=late),
                patch.object(action, "safe_screencap", side_effect=lambda _: next(frames)),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "ocr_roi", side_effect=read),
                patch.object(action, "_is_on_island_main", side_effect=lambda _, f, tag: f == "主页"),
                patch.object(action, "tap_point", return_value=True) as taps,
                patch.object(action.BattleAutoplayLoopAction, "run", return_value=True) as play,
            ):
                self.assertEqual(action._run_zero_cost_monster_battle(None, "T", state=state), (True, "ok"))
                play.assert_called_once()
                self.assertEqual([c.args[1] for c in taps.call_args_list], ["TStartBattle", f"TSettleNext{retries}"])
                self.assertEqual(taps.call_args.args[2], action._entry_center(row("下一步", 1179 - retries * 8, 665)))
                self.assertEqual(state.own_stability_after, 198 if late else None)
                self.assertEqual(state.battle_rewards, [dict(coins=26746, stability_current=198, stability_max=200)]
                                 if late else [])

    def test_expand_and_battle_currency_deltas_are_reconciled_separately(self):
        before = 15_183_684_068
        def read(_, frame, name, roi, **kwargs):
            if name.endswith("ExpModal"):
                return [row("海岛扩建"), row("15B/900K", 570, 363), row("240K/9K", 708, 362), row("需求：海岛LV24")]
            if name.endswith("ExpBtns"):
                return [row("取消", 347, 542), row("确认", 982, 542)]
            if "DebitTickets" in name:
                return [row("231542" if name.endswith("3") else "240542", 890, 76)]
            if name.endswith(("HudTkt", "ExpAfterTickets")):
                return [row("232442" if "Post" in name else "240542", 890, 76)]
            if name.endswith("HudShl"):
                return [row("1590" if "Post" in name else "1560", 1085, 76)]
            if "LobbyAssets" in name:
                return [row("资产", 222, 691), row("15182809185", 307, 692)]
            return []

        def fight(*args, state, **kwargs):
            self.assertEqual(state.islands_expanded, 1)
            state.own_monsters_cleared = 1
            state.own_stability_after = 188
            state.battle_rewards.append(dict(coins=25117, shells=30, tickets=900, visitors=2))

        with TemporaryDirectory() as tmp, ExitStack() as stack:
            stack.enter_context(patch.object(action, "ROOT_PATH", Path(tmp)))
            tap = self._simulate(stack, read)
            for name, value in {
                "_resolve_plan_params": {"exec_mode": "execute_safe_auto", "auto_scope": "custom",
                    "mod_pick_auto_expand": True, "mod_pick_clear_own_monsters": True,
                    "auto_open_report": False, "diag_export_mode": "off"},
                "_navigate_lobby_to_island": (True, "123456789", {"coins": before}, "ok"),
                "_scan_report_modal": {"level": 41, "stability_current": 187},
                "_scan_and_maybe_claim_ops": ({}, {"live_coins": before}),
                "_scan_and_maybe_collect_trash": {}, "_scan_exchange_shop_readonly": {},
                "_return_to_lobby_from_island": True,
            }.items():
                stack.enter_context(patch.object(action, name, return_value=value))
            stack.enter_context(patch.object(action, "_is_on_island_main", side_effect=lambda _, f, tag: not tag.endswith("Init")))
            stack.enter_context(patch.object(action, "_exec_clear_own_monsters", side_effect=fight))
            self.assertTrue(action.IslandPlanScanAction().run(None, None).success)
            path = Path(tmp) / "config/planning/latest_island_report_123456789.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            receipt = data["run_receipt"]
            self.assertEqual(receipt["battle_rewards"][0]["coins"], 25117)
            self.assertEqual((receipt["expand_spent_coins"], receipt["expand_spent_tickets"]), (900000, 9000))
            self.assertEqual((receipt["coins_after"], receipt["tickets_after"], receipt["shells_after"]),
                             (15_182_809_185, 232442, 1590))
            self.assertEqual(data["island"]["stability_current"], 188)
            self.assertEqual(sum(c.args[1].endswith("ExpConfirm") for c in tap.call_args_list), 1)

    def test_drawer_must_close_even_when_main_hud_is_visible(self):
        opened = True
        def read(_, frame, name, roi, **kwargs):
            if roi == action.ISLAND_FRIENDS_HEADER_ROI and opened:
                return [row("FRIEND"), row("好友"), row("清扫"), row("治安")]
            if roi == action.ISLAND_TOP_BAR_ROI:
                return [row("装修商店"), row("管理中心")]
            if roi == action.ISLAND_BOTTOM_DOCK_ROI:
                return [row("巡逻"), row("导航"), row("装修")]
            return []

        def click(_, name, pt):
            nonlocal opened
            self.assertEqual(pt, action.ISLAND_FRIENDS_CLOSE_POINT)
            opened = False
            return True
        with (
            patch.object(action, "safe_screencap", return_value=object()),
            patch.object(action, "is_stopping", return_value=False),
            patch.object(action, "ocr_roi", side_effect=read),
            patch.object(action, "tap_point", side_effect=click) as taps,
            patch.object(action, "dismiss_reward_popup_if_present", return_value=True),
            patch.object(action, "sleep_with_stop", return_value=True),
        ):
            self.assertFalse(action._is_on_island_main(None, object(), "Open"))
            self.assertTrue(action._ensure_on_island_main(None, "NoFriendsBack"))
            self.assertEqual(taps.call_count, 1)
            self.assertFalse(opened)

    def test_exchange_header_after_four_stale_frames_and_dropped_capture(self):
        for label, delay in (("海岛兑换", 0), ("海岛兌换", 4), ("海島兌換", 8), (None, 4), ("", 12)):
            with self.subTest(label=label), ExitStack() as stack:
                def read(_, frame, name, roi):
                    if frame == "island":
                        return [row("管理中心"), row("装修商店")]
                    if "Hdr" in name:
                        return [row(label)]
                    if "Cur" in name:
                        return [row("10", 1034, 35), row("1590", 1234, 34)]
                    return [row("EXCHANGE")]
                captures = ["island"] * delay + [None if label is None else "shop"]
                stack.enter_context(patch.object(action, "safe_screencap", side_effect=captures))
                stack.enter_context(patch.object(action, "ocr_roi", side_effect=read))
                stack.enter_context(patch.object(action, "sleep_with_stop", return_value=True))
                back = stack.enter_context(patch.object(action, "_ensure_on_island_main", return_value=True))
                taps = stack.enter_context(patch.object(action, "tap_point", return_value=True))
                result = action._scan_exchange_shop_readonly(None, "Island")
                taps.assert_called_once_with(None, "IslandOpenExch", action.ISLAND_EXCHANGE_BTN_POINT)
                self.assertEqual(back.call_count, int(label is not None))
                if label:
                    self.assertEqual(result["shell_coins"], 1590)
                else:
                    self.assertEqual(result, {})

    def test_exchange_delayed_balance_and_card_button_noise(self):
        def read(_, frame, name, roi, **kwargs):
            if "RetryHdr" in name:
                return [row("海岛兌换")]
            if "List" in name:
                return [row("EXCHANGE PROPS"), row("10/240"), row("剩余1次")]
            if "RetryCur" in name:
                return [row("809245", 803, 35), row("10", 1034, 35), row("1590", 1234, 34)]
            return []
        with ExitStack() as stack:
            tap = self._simulate(stack, read)
            balances = action._scan_exchange_shop_readonly(None, "Island")
            self.assertEqual(tap.call_count, 1)
            self.assertNotIn("coins", balances)
            self.assertEqual((balances["volleyball_coins"], balances["shell_coins"]), (10, 1590))
        source = [
            row("投资160000铁盟币", 1149, 477), row("获得-0.4%税率奖励", 1149, 513),
            row("投资", 1165, 607), row("160000", 1161, 650), dict(row("K", 1127, 607), score=.47),
        ]
        card, = parse_island_invest_cards(source)
        self.assertEqual((card["cost_coins"], card["tap_point"]), (160000, (1165, 607)))
        self.assertIsNone(parse_island_invest_cards(source + [row("150000", 1161, 644)])[0]["tap_point"])

    def test_coast_success_overlay_dismisses_once_then_rechecks_cost_and_totals(self):
        before, after = 15_183_685_673, 15_183_485_673
        result = [
            row("投资成功", 639, 385), row("票价", 490, 427), row("20", 483, 450),
            row("分成", 656, 427), row("0.5%", 660, 450), row("税率", 824, 427), row("-0.2%", 834, 450),
        ]
        for overlay, timing, balance, executed in (
            (result, "direct", after, True),
            (result, "delayed", after, True),
            (result, "direct", before, False),
            (result[:1], "direct", None, False),
            ([dict(result[0], score=.2), *result[1:]], "direct", None, False),
            ([row("投资成功", 639, 280), *result[1:]], "direct", None, False),
            ([*result, row("取消"), row("确认")], "direct", None, False),
        ):
            def read(_, frame, name, roi, **kwargs):
                if name in ("OpsMetrics", "RefreshOpsMetrics0"):
                    updated = name.startswith("Refresh")
                    return [
                        row("当前分成比例", 673, 235), row("4.5%" if updated else "4%", 787, 236),
                        row("560" if updated else "540", 1012, 234), row("4.4%" if updated else "4.6%", 1209, 234),
                    ]
                if name == "InvCards":
                    return [row("投资200000铁盟币", 709, 477), row("获得0.5%分成奖励", 709, 533),
                            row("投资", 726, 607), row("200000", 721, 650)]
                if name == "InvCoins":
                    return [row(f"{before}+", 1188, 34)]
                if name == "InvRem":
                    return [row("剩余投资次数：1")]
                if name == "InvSum":
                    return [row("已投资金额", 734, 248), row("400,000", 736, 216)]
                if name == ("InvConf0" if timing == "direct" else "InvResult0"):
                    return overlay
                if balance is not None and name.startswith("InvAfter") and (timing == "direct" or "Retry" in name):
                    if "Coins" in name:
                        return [row(f"{balance}+", 1188, 34)]
                    if "Rem" in name:
                        return [row("剩余投资次数：0")]
                    if "Sum" in name:
                        return [row("已投资金额", 734, 248), row("600,000", 736, 216), row("60", 1182, 214)]
                if name in ("RefreshTabs", "RefreshOpsTabs0"):
                    return [row("营收概览"), row("投资")]
                if name == "RefreshSummary":
                    return [row("已投资金额")]
                return []

            with self.subTest(overlay=overlay, timing=timing, balance=balance), ExitStack() as stack:
                tap = self._simulate(stack, read)
                state = action._IslandExecState()
                ops, inv = action._scan_and_maybe_claim_ops(None, "", claim_revenue=False, auto_invest=True, state=state)
                taps = [c.args[1:] for c in tap.call_args_list]
                self.assertEqual(taps.count(("ExecInv0", (726, 607))), 1)
                self.assertNotIn("InvConfirm0", [name for name, _ in taps])
                self.assertEqual(taps.count(("InvDismissResult0", (173, 550))), int(balance is not None))
                self.assertEqual((state.invest_executed_count, state.invest_spent_coins), (int(executed), 200000 if executed else 0))
                if executed:
                    self.assertEqual((inv["live_coins"], inv["invested_total"], inv["invest_remaining"]), (after, 600000, 0))
                    self.assertEqual((ops["share_ratio_pct"], ops["ticket_price"], ops["tax_rate_pct"]), (4.5, 560, 4.4))
                else:
                    self.assertNotIn("RefreshOverview", [name for name, _ in taps])

    def test_interrupted_result_preserves_known_start_values_and_unknown_capacity(self):
        snapshot = AccountSnapshot.model_validate({"uid": "123456789", "island": {
            "trash_blocks_stored": 1000, "material_tickets": 248542, "shell_coins": 1560, "cleanliness_pct": 30,
        }})
        report = plan_island(snapshot)
        receipt = IslandRunReceipt(exec_mode="execute_safe_auto", interrupted_reason="管理中心后未返回",
                                   tickets_before=248542, shells_before=1560)
        for text in (format_island_mxu_summary(report, receipt), action.format_island_plan_markdown(report, receipt),
                     action.format_island_report_html(report, receipt)):
            self.assertIn("1000（容量未读）", text)
            self.assertNotIn("1000/0", text)
            self.assertNotIn("1000/1", text)
            self.assertIn("资材券 入场 248,542（结束未读）", text)
            self.assertIn("贝币 入场 1,560（结束未读）", text)
        self.assertIsNone(receipt.tickets_after)
        self.assertIsNone(receipt.shells_after)

    def test_lobby_assets_wait_for_fresh_balance_and_require_the_assets_label(self):
        old = [row("资产"), row("15184210409")]
        current = [row("资产"), row("15183510409")]
        for frames, expected in (([old, old, current], 15_183_510_409), ([current[1:]] * 3, None)):
            with self.subTest(expected=expected), ExitStack() as stack:
                tap = self._simulate(stack, frames)
                self.assertEqual(action._read_expansion_lobby_coins(None, "After", 15_183_510_409), expected)
                tap.assert_not_called()

    def test_expansion_reconciles_delayed_debit_and_reads_actual_wallet_once(self):
        before, after = 15_184_210_409, 15_183_510_409
        for first, post, recheck, balance, count in (
            (255542, 248542, None, after, 1),      # 实机，奖励关闭后尚未刷新
            (255542, 255542, 248542, after, 1),    # 离场前再等一帧
            (248542, 248542, None, after, 1),      # 立即生效，不能重复记账
            (255542, 248542, None, before, 0),     # 余额互相矛盾
            (255542, 255542, 255542, before, 0),   # 未扣款
            (255542, 248541, 248541, after, 0),    # 券差额与报价不符
            (255542, 248542, None, None, 1),       # 大厅读数缺失，不能虚构实测余额
        ):
            def read(_, frame, name, roi, **kwargs):
                if name.endswith("ExpModal"):
                    return [row("海岛扩建"), row("15B/700K", 570, 363), row("255K/7K", 708, 362), row("需求：海岛LV12")]
                if name.endswith("ExpBtns"):
                    return [row("取消", 347, 542), row("确认", 981, 542)]
                if name.endswith("ExpAfterTickets"):
                    return [row(str(first), 890, 76)]
                if "RecheckTickets" in name and recheck is not None:
                    return [row(str(recheck), 890, 76)]
                if name.endswith("HudTkt"):
                    return [row(str(post if "Post" in name else 255542), 890, 76)]
                if "LobbyAssets" in name:
                    if balance is None:
                        return [row("资产", 222, 691), dict(row(str(after), 307, 692), score=0.45)]
                    return [row("资产", 222, 691), row(str(balance), 307, 692)]
                return []

            with self.subTest(first=first, post=post, balance=balance), TemporaryDirectory() as tmp, ExitStack() as stack:
                stack.enter_context(patch.object(action, "ROOT_PATH", Path(tmp)))
                tap = self._simulate(stack, read)
                for name, value in {
                    "_resolve_plan_params": {"exec_mode": "execute_safe_auto", "auto_scope": "custom",
                        "mod_pick_auto_expand": True, "auto_open_report": False, "diag_export_mode": "off"},
                    "_navigate_lobby_to_island": (True, "123456789", {"coins": before}, "ok"),
                    "_scan_report_modal": {"level": 40}, "_scan_and_maybe_claim_ops": ({}, {"live_coins": before}),
                    "_scan_and_maybe_collect_trash": {}, "_scan_exchange_shop_readonly": {"coins": before},
                    "_return_to_lobby_from_island": True,
                }.items():
                    stack.enter_context(patch.object(action, name, return_value=value))
                stack.enter_context(patch.object(action, "_is_on_island_main", side_effect=lambda _, frame, tag: not tag.endswith("Init")))
                self.assertTrue(action.IslandPlanScanAction().run(None, None).success)
                self.assertEqual([c.args[1] for c in tap.call_args_list], ["IslandPlanExpandOpenExp", "IslandPlanExpandExpConfirm"])
                path = Path(tmp) / "config/planning/latest_island_report_123456789.json"
                receipt = json.loads(path.read_text(encoding="utf-8"))["run_receipt"]
                self.assertEqual((receipt["coins_before"], receipt["coins_after"]), (before, balance))
                self.assertEqual((receipt["tickets_before"], receipt["tickets_after"]), (255542, recheck or post))
                self.assertEqual(receipt["islands_expanded"], count)
                self.assertEqual((receipt["expand_spent_coins"], receipt["expand_spent_tickets"]), (700000 * count, 7000 * count))
                self.assertEqual(len([e for e in receipt["executed"] if e["action_type"] == "auto_expand"]), count)
                self.assertEqual(len([e for e in receipt["skipped"] if e["action_type"] == "auto_expand"]), 1 - count)
                if balance is not None:
                    snapshot = action.load_merged_module_snapshot(action._island_state_path_for_uid("123456789"))
                    self.assertEqual(snapshot.wallet.coins, balance)
                    self.assertEqual(snapshot.island.material_tickets, recheck or post)

    def test_ops_totals_are_independent_of_the_investment_bonus(self):
        metrics = action.parse_island_ops_overview([], [
            row("当前分成比例", 673, 235), row("4%", 787, 236), row("3%", 719, 294), row("1%", 718, 379),
            row("当前票价", 890, 235), row("540", 1012, 234), row("税率", 1084, 235), row("4.6%", 1209, 234),
        ], [])
        bonus = parse_island_ops_invest([], [
            row("400,000", 736, 216), row("已投资金额", 734, 248), row("1%", 925, 217),
            row("-0.4%", 1057, 218), row("票价提升", 1182, 248), row("40", 1182, 215),
        ])
        self.assertEqual({**metrics, **bonus}, {
            "share_ratio_pct": 4.0, "ticket_price": 540, "tax_rate_pct": 4.6, "invested_total": 400_000,
        })

    def test_city_requirement_stops_investment_without_confirm_or_retry(self):
        card, = parse_island_invest_cards([
            row("投资300000铁盟币", 1160, 344), row("获得0.8%分成奖励", 1160, 430),
            row("投资", 1165, 607), row("300000", 1161, 650),
        ])
        for repeat_balance in (None, 15_184_276_207):
            def read(_, frame, name, roi, **kwargs):
                if name == "InvConf0":
                    return [row("只有在海角城才能投资！", 631, 359), row("投资80000铁盟币")]
                if name == "InvRejectedCoins0" and repeat_balance is not None:
                    return [row(f"{repeat_balance}+", 1188, 34)]
                return []

            with self.subTest(balance=repeat_balance), ExitStack() as stack:
                tap = self._simulate(stack, read)
                state = action._IslandExecState()
                data = {"invest_remaining": 2, "invested_total": 400_000, "cards": [card], "live_coins": 15_184_276_207}
                action._maybe_exec_island_invest(None, "", ops_data={"share_ratio_pct": 1},
                    invest_data=data, reserve_coins=15_000_000, state=state)
                tap.assert_called_once_with(None, "ExecInv0", (1165, 607))
                self.assertEqual((state.invest_executed_count, state.invest_spent_coins), (0, 0))
                self.assertEqual(data["live_coins"], repeat_balance)
                self.assertEqual(data["invest_remaining"], 2)
                self.assertEqual(state.investment_balance_unread, repeat_balance is None)
                receipt = IslandRunReceipt(exec_mode="execute_safe_auto", skipped=state.skipped)
                summary = format_island_mxu_summary(plan_island(AccountSnapshot(uid="123456789")), receipt)
                self.assertIn("只有在海角城才能投资", summary)

    def test_billion_balance_on_expansion_needs_exact_live_coin_read(self):
        def parse(text):
            return parse_island_expand_modal(
                [row("海岛扩建"), row(text, 570, 363), row("255K/7K", 708, 362), row("需求：海岛LV12", 639, 425)],
                [row("取消", 347, 542), row("确认", 981, 542)],
            )
        modal = parse("15B/700K")
        self.assertEqual((modal["have_coins"], modal["cost_coins"], modal["cost_tickets"]),
                         (15_000_000_000, 700_000, 7_000))
        for coins, allowed in ((15_184_276_207, True), (None, False), (15_699_999, False)):
            self.assertEqual(evaluate_island_expand_safe(
                modal, current_level=40, live_coins=coins, live_tickets=255_542, reserve_coins=15_000_000,
            )[0], allowed)
        for malformed in ("15B/700B", "15BB/700K", "15B/7.00.0K"):
            self.assertEqual(parse(malformed)["cost_coins"], 0)

    def test_claim_list_rejects_claimed_and_truncated_rows(self):
        rows = [row("已领取", 1211, 277), row("追踪", 1211, 133), row("口领取", 1211, 701),
                row("不可领取", 1211, 420), row("领取", 1211, 563)]
        self.assertEqual(find_island_todo_claim_points(rows), [(1211, 563)])

    def test_lobby_transition_after_loading_only_observes_new_frames(self):
        with (
            patch.object(action, "return_to_lobby", return_value=False) as navigate,
            patch.object(planning_lobby, "is_stopping", return_value=False),
            patch.object(planning_lobby, "sleep_with_stop", return_value=True),
            patch.object(planning_lobby, "can_tap_lobby", side_effect=[False, True]) as check,
        ):
            self.assertTrue(action._return_to_lobby_from_island(None, "Finish"))
            navigate.assert_called_once()
            self.assertEqual(check.call_count, 2)

    def test_entry_from_island_waits_out_89_percent_loading_without_another_back(self):
        for frames, reason in (
            ([False, True], "drawer_uid_unreadable"),
            ([False] * 5, "not_in_lobby"),
        ):
            with (
                self.subTest(reason=reason),
                patch.object(action, "return_to_lobby", return_value=False) as navigate,
                patch.object(planning_lobby, "sleep_with_stop", return_value=True),
                patch.object(planning_lobby, "can_tap_lobby", side_effect=frames) as check,
                patch.object(action, "open_drawer", return_value=(None, [])) as drawer,
                patch.object(action, "tap_point") as tap,
            ):
                self.assertEqual(action._navigate_lobby_to_island(None, "Start")[3], reason)
            navigate.assert_called_once()
            self.assertEqual(check.call_count, len(frames))
            self.assertEqual(drawer.call_count, int(frames[-1]))
            tap.assert_not_called()

    def test_slow_island_exit_waits_for_a_clear_lobby_without_new_inputs(self):
        # #98 MuMu was still at 89% after all five checks and reached 94%
        # after the task reported failure. PC #95 also passed through 89%.
        loading = np.zeros((720, 1280, 3), dtype=np.uint8)
        loading[666:670, 40:1180] = 255
        blank, lobby = object(), object()
        self.assertFalse(action._island_loading_bar(np.full_like(loading, 255)))
        self.assertFalse(action._island_loading_bar(np.roll(loading, -40, axis=0)))
        self.assertFalse(action._can_return_from_island(None, "Load", loading))
        for frames, ready, count in (
            ([loading, loading, blank, lobby], True, 2),
            ([loading] * 81, False, 0),
            ([loading, None], False, 0),
            ([loading] + [blank] * 4, False, 4),
            ([blank], False, 1),
            ([lobby], True, 1),
        ):
            with (
                self.subTest(frames=len(frames), ready=ready),
                patch.object(action, "return_to_lobby", return_value=False) as navigate,
                patch.object(planning_lobby, "sleep_with_stop", return_value=True),
                patch.object(planning_lobby, "can_tap_lobby", return_value=False) as fast,
                patch.object(action, "safe_screencap", side_effect=frames) as cap,
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "unobstructed_lobby", side_effect=lambda c, p, f: f is lobby) as check,
                patch.object(action, "tap_point") as tap,
            ):
                self.assertEqual(action._return_to_lobby_from_island(None, "Finish"), ready)
                navigate.assert_called_once()
                self.assertEqual(fast.call_count, 5)
                self.assertEqual(cap.call_count, len(frames))
                self.assertEqual(check.call_count, count)
                tap.assert_not_called()

    def test_slow_island_exit_honours_stop_and_deadline(self):
        loading = np.zeros((720, 1280, 3), dtype=np.uint8)
        loading[666:670, 40:1180] = 255
        for stopped, slept, calls in ((True, True, 0), (False, False, 1), (False, True, 1)):
            with (
                patch.object(action, "return_to_lobby", return_value=False),
                patch.object(action, "wait_for_planning_lobby", return_value=False),
                patch.object(action, "is_stopping", return_value=stopped),
                patch.object(action, "safe_screencap", return_value=loading) as cap,
                patch.object(action, "sleep_with_stop", return_value=slept),
                patch.object(action.time, "monotonic", side_effect=[1, 1, 122]),
                patch.object(action, "unobstructed_lobby") as check,
            ):
                self.assertFalse(action._return_to_lobby_from_island(None, "Return"))
                self.assertEqual(cap.call_count, calls)
                check.assert_not_called()

    def test_exchange_variants_and_list_prove_return_button(self):
        for header in ("海岛兌换", "海島兌換", "海岛兑换"):
            self.assertTrue(is_island_exchange_shop_entries([row(header)]))

        def read(_, frame, name, roi):
            return {"TestExchange": [row("海岛")], "TestExchangeList": [row("EXCHANGE"), row("剩余次数")]}.get(name, [])

        with patch.object(action, "ocr_roi", side_effect=read):
            self.assertTrue(action._has_island_back_button(None, object(), "Test"))

    def test_investment_price_fare_and_mixed_benefits_are_separate(self):
        self.assertEqual(parse_island_ops_invest([row("剩余投资次数1")], [
            row("400,000", 736, 216), row("已投资金额", 734, 248),
            row("票价提升", 1182, 248), row("40", 1182, 215),
        ]), {"invest_remaining": 1, "invested_total": 400_000})
        entries = [
            row("投资300000铁盟币", 1160, 344), row("获得30票价奖励", 1160, 395),
            row("获得0.8%分成奖励", 1160, 430), row("获得-0.3%税率奖励", 1160, 465),
            row("投资", 1165, 607), row("300000", 1161, 650),
        ]
        card, = parse_island_invest_cards(entries)
        self.assertEqual((card["kind"], card["benefit_value"]), ("share_ratio", .8))
        self.assertEqual((card["cost_coins"], card["tap_point"]), (300_000, (1165, 607)))
        self.assertIsNone(parse_island_invest_cards(entries + [row("投资", 1150, 609)])[0]["tap_point"])
        self.assertIsNone(parse_island_invest_cards(entries + [row("400000", 1161, 649)])[0]["tap_point"])

    def _simulate(self, stack, read, *, cleared=True):
        for name, value in {
            "safe_screencap": object(), "poll_screen": (object(), True, False),
            "_ensure_on_island_main": True, "dismiss_reward_popup_if_present": cleared,
            "sleep_with_stop": True, "is_stopping": False,
        }.items():
            stack.enter_context(patch.object(action, name, return_value=value))
        stack.enter_context(patch.object(action, "ocr_roi", side_effect=read))
        return stack.enter_context(patch.object(action, "tap_point", return_value=True))

    def test_blank_footer_needs_exact_matching_balance_delta_before_investment(self):
        def read(_, frame, name, roi, **kwargs):
            return {"OpsFooter": [row("当前收益4,316,265")], "OpsAfterFoot": [row("当前收益")]}.get(name, [])

        for delta, expected in ((4_316_265, 4_316_265), (4_316_264, 0), (0, 0)):
            with self.subTest(delta=delta), ExitStack() as stack:
                self._simulate(stack, read)
                state = action._IslandExecState()
                stack.enter_context(patch.object(action, "_read_investment",
                    return_value={"cards": [], "live_coins": 15_180_036_582 + delta}))
                action._scan_and_maybe_claim_ops(None, "", claim_revenue=True, drawer_coins=15_180_036_582, state=state)
                self.assertEqual(state.revenue_claimed_coins, expected)

    def test_trash_total_and_delayed_transfer_only_one_collect_tap(self):
        rates = [row("10/h"), row("256/h"), row("总计：266/h")]
        self.assertEqual(parse_island_trash_screen(rates, [], [], [])["trash_rate_per_hour"], 266)
        self.assertNotIn("trash_rate_per_hour", parse_island_trash_screen(rates[:2], [], [], []))
        for final in (0, 1000):
            def read(_, frame, name, roi, **kwargs):
                if name == "TrashBtns":
                    return [row("一键处理", 909, 644), row("一键收取", 1168, 644)]
                if "TrashSto" in name:
                    return [row(f"{final if name.endswith('After2') else 1000}/60")]
                return []
            with self.subTest(final=final), ExitStack() as stack:
                tap = self._simulate(stack, read)
                state = action._IslandExecState()
                action._scan_and_maybe_collect_trash(None, "", collect_trash=True, state=state)
                self.assertEqual([c.args[-1] for c in tap.call_args_list], [action.ISLAND_BROOM_BTN_POINT, (1168, 644)])
                self.assertEqual(state.trash_blocks_collected, 1000 - final)
                if final:
                    self.assertFalse(state.executed)
                    self.assertIn("压缩区", state.skipped[0].detail)

    def test_uncleared_popup_cannot_supply_trash_receipt_or_duplicate_tap(self):
        def read(_, frame, name, roi, **kwargs):
            self.assertNotIn("TrashStoAfter", name)
            if name == "TrashBtns":
                return [row("一键收取", 1168, 644)]
            return [row("1000/500")] if name == "TrashSto" else []

        with ExitStack() as stack:
            tap = self._simulate(stack, read, cleared=False)
            state = action._IslandExecState()
            action._scan_and_maybe_collect_trash(None, "", collect_trash=True, state=state)
            self.assertEqual([c.args[-1] for c in tap.call_args_list], [action.ISLAND_BROOM_BTN_POINT, (1168, 644)])
            self.assertEqual(state.trash_blocks_collected, 0)
            self.assertFalse(state.executed)
            self.assertIn("未读到可靠暂存量", state.skipped[0].detail)

    def test_trash_full_island_and_train_message_are_separate_and_no_second_tap(self):
        for message in ("停止压缩，暂存区存储达到上限", "列车压缩区已满"):
            def read(_, frame, name, roi, **kwargs):
                if name == "TrashBtns":
                    return [row("一键处理", 1012, 643), row("一键收取", 1168, 644)]
                if name == "TrashFeedback":
                    return [row(message)]
                return [row("1000/500")] if name.startswith("TrashSto") else []
            with self.subTest(message=message), ExitStack() as stack:
                tap = self._simulate(stack, read)
                state = action._IslandExecState()
                action._scan_and_maybe_collect_trash(None, "", collect_trash=True, state=state)
                self.assertEqual(state.trash_blocks_collected, 0)
                self.assertIn("1000/500", state.skipped[0].detail)
                self.assertIn(message if message.startswith("列车") else "列车压缩区余量未知", state.skipped[0].detail)
                self.assertEqual([c.args[-1] for c in tap.call_args_list], [action.ISLAND_BROOM_BTN_POINT, (1168, 644)])

    def test_lost_exchange_and_failed_lobby_return_write_failed_receipt(self):
        for lost_exchange, started_on_island, expected in (
            (True, False, "兑换后"), (False, False, "大厅"), (False, True, "大厅"),
        ):
            with self.subTest(lost_exchange=lost_exchange, inside=started_on_island), TemporaryDirectory() as tmp, ExitStack() as stack:
                stack.enter_context(patch.object(action, "ROOT_PATH", Path(tmp)))
                for name, value in {
                    "_resolve_plan_params": {"exec_mode": "plan_only", "auto_open_report": False, "diag_export_mode": "off"},
                    "safe_screencap": object(), "is_stopping": False,
                    "_navigate_lobby_to_island": (True, "123456789", {}, "ok"), "ocr_roi": [],
                    "_scan_report_modal": {}, "_scan_and_maybe_claim_ops": ({}, {}),
                    "_scan_and_maybe_collect_trash": {}, "_scan_exchange_shop_readonly": {},
                    "_return_to_lobby_from_island": lost_exchange,
                }.items():
                    stack.enter_context(patch.object(action, name, return_value=value))
                stack.enter_context(patch.object(action, "_is_on_island_main", side_effect=[started_on_island, True]))
                stack.enter_context(patch.object(action, "_ensure_on_island_main",
                    side_effect=lambda _, key: not (lost_exchange and key.endswith("BeforeExpand"))))
                expand = stack.enter_context(patch.object(action, "_scan_and_maybe_expand_island", return_value={}))
                self.assertFalse(action.IslandPlanScanAction().run(None, None).success)
                self.assertEqual(expand.called, not lost_exchange)
                path = Path(tmp) / "config/planning/latest_island_report_123456789.json"
                receipt = json.loads(path.read_text(encoding="utf-8"))["run_receipt"]
                self.assertIn(expected, receipt["interrupted_reason"])

    def test_todo_unopened_is_failure_even_when_lobby_recovers(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            stack.enter_context(patch.object(action, "ROOT_PATH", Path(tmp)))
            for name, value in {
                "_resolve_plan_params": {"exec_mode": "execute_safe_auto", "auto_scope": "custom",
                    "mod_pick_claim_todo": True, "auto_open_report": False, "diag_export_mode": "off"},
                "_navigate_lobby_to_island": (True, "123456789", {}, "ok"),
                "_scan_report_modal": {}, "_scan_and_maybe_claim_ops": ({}, {}),
                "_scan_and_maybe_collect_trash": {}, "_scan_exchange_shop_readonly": {},
                "_scan_and_maybe_expand_island": {}, "_return_to_lobby_from_island": True,
                "safe_screencap": object(), "sleep_with_stop": True, "is_stopping": False,
                "_ensure_on_island_main": True,
            }.items():
                stack.enter_context(patch.object(action, name, return_value=value))
            def read(_, frame, name, roi, **kwargs):
                if "TodoChk" in name:
                    return [row("事项一览", 1186, 149)]
                if "TodoLvl" in name:
                    return [row("今日收益", 169, 641), row("X182", 295, 674)]
                return []
            stack.enter_context(patch.object(action, "_is_on_island_main", side_effect=[False, True]))
            stack.enter_context(patch.object(action, "ocr_roi", side_effect=read))
            tap = stack.enter_context(patch.object(action, "tap_point", return_value=True))
            self.assertFalse(action.IslandPlanScanAction().run(None, None).success)
            self.assertEqual([c.args[2] for c in tap.call_args_list], [action.ISLAND_TODO_BTN_POINT])
            path = Path(tmp) / "config/planning/latest_island_report_123456789.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn("未能进入事项一览", data["run_receipt"]["interrupted_reason"])
            self.assertIsNone(data["island"]["coins_total"])
            self.assertIn("铁盟币 未读", path.with_suffix(".html").read_text(encoding="utf-8"))

    def _mock_daily_run(self, stack, root):
        stack.enter_context(patch.object(action, "ROOT_PATH", Path(root)))
        stack.enter_context(patch.object(action, "_is_on_island_main", side_effect=[False, True]))
        params = {"exec_mode": "execute_safe_auto", "auto_scope": "custom",
                  "enabled_modules": ["claim_todo", "friend_clean_trash", "friend_help_monsters",
                                      "clear_own_monsters", "auto_expand", "auto_invest"],
                  "auto_open_report": False, "diag_export_mode": "off"}
        return {name: stack.enter_context(patch.object(action, name, return_value=value))
                for name, value in {
                    "_resolve_plan_params": params,
                    "_navigate_lobby_to_island": (True, "123456789", {"coins": 15_500_000}, "ok"),
                    "safe_screencap": object(), "sleep_with_stop": True, "is_stopping": False,
                    "tap_point": True, "ocr_roi": [], "poll_screen": (object(), True, False),
                    "_ensure_on_island_main": True, "_return_to_lobby_from_island": True,
                    "_scan_report_modal": {}, "_scan_and_maybe_claim_ops": ({}, {}),
                    "_scan_and_maybe_collect_trash": {}, "_scan_exchange_shop_readonly": {},
                    "_scan_and_maybe_expand_island": {}, "_exec_clear_own_monsters": None,
                    "_exec_claim_todo_rewards": None,
                }.items()}

    def _daily_result(self, root, expected):
        self.assertEqual(action.IslandPlanScanAction().run(None, None).success, expected)
        path = Path(root) / "config/planning/latest_island_report_123456789.json"
        receipt = json.loads(path.read_text(encoding="utf-8"))["run_receipt"]
        self.assertEqual(bool(receipt["interrupted_reason"]), not expected)
        return receipt

    def test_friend_tabs_without_visits_can_continue_but_failed_entry_is_not_empty(self):
        # Management run 02:34:01 and 02:34:11 returned just "2" and "/" on both tabs.
        for case in ("empty", "timeout", "tap_failed", "drawer_failed", "missing_list"):
            with self.subTest(case=case), TemporaryDirectory() as tmp, ExitStack() as stack:
                fake = self._mock_daily_run(stack, tmp)
                rows = [row("2"), row("/")] if case == "empty" else [row("访问", 514, 250)]
                fake["ocr_roi"].side_effect = lambda _, frame, node, roi, **kw: rows if node.endswith("List") else []
                if case == "timeout":
                    # 已打开并复核目标列表，点击访问后才超时。
                    fake["poll_screen"].side_effect = [(object(), True, False), (object(), True, False),
                                                       (object(), False, False)]
                elif case == "tap_failed":
                    fake["tap_point"].side_effect = lambda _, name, pt: not name.endswith("VisitFirst")
                elif case == "drawer_failed":
                    fake["poll_screen"].return_value = (None, None, False)
                elif case == "missing_list":
                    fake["poll_screen"].side_effect = [(object(), True, False), (None, None, True)]
                receipt = self._daily_result(tmp, case == "empty")
                nodes = [c.args[1] for c in fake["tap_point"].call_args_list]
                self.assertEqual(any("Pass2Sec" in n for n in nodes), case == "empty")
                self.assertEqual(sum(n.endswith("VisitFirst") for n in nodes), int(case in ("timeout", "tap_failed")))
                self.assertEqual(receipt["friend_visits"], 0)
                self.assertEqual([s["status"] for s in receipt["skipped"]],
                                 ["skipped", "skipped"] if case == "empty" else ["failed"])
                fake["_exec_claim_todo_rewards"].assert_called_once()

    def test_unverified_help_stops_both_tabs_without_losing_a_verified_win(self):
        for entered, won, reason, expected in (
            (True, False, "victory_unconfirmed", False),
            (True, False, "battle_failed", False),
            (True, True, "settlement_timeout", False),
            (False, False, "restore_failed", False),
            (True, False, "defeated", True),
            (False, False, "not_free_formation", True),
            (True, True, "ok", True),
        ):
            with self.subTest(reason=reason), TemporaryDirectory() as tmp, ExitStack() as stack:
                fake = self._mock_daily_run(stack, tmp)
                fake["_resolve_plan_params"].return_value.update(max_friend_help_fights=1, max_friend_clean_count=1)
                fake["ocr_roi"].return_value = [row("访问", 514, 250)]
                for name, value in {
                    "_is_on_friend_island": True, "detect_island_monster_tap_points": [(600, 400)],
                    "_read_expansion_lobby_coins": 15_525_117,
                    "parse_friend_island_status": dict(friend_name="甲", active_monsters=1,
                        help_remaining_known=True, help_remaining=1, clean_remaining_known=True, clean_remaining=0),
                }.items():
                    stack.enter_context(patch.object(action, name, return_value=value))
                fight = stack.enter_context(patch.object(action, "_try_enter_and_fight_monster",
                                                          return_value=(entered, won, reason)))
                receipt = self._daily_result(tmp, expected)
                self.assertEqual(receipt["friend_monsters_helped"], int(won))
                if not expected:
                    self.assertEqual(len(receipt["skipped"]), 1)
                    self.assertEqual(receipt["skipped"][0]["status"], "failed")
                if entered or not expected:
                    fight.assert_called_once()
                    self.assertFalse(any("Pass2Sec" in c.args[1] for c in fake["tap_point"].call_args_list))
                if reason == "defeated":
                    self.assertEqual(receipt["guard_aborts"][0]["status"], "aborted")

    def test_empty_friend_quota_and_already_liked_do_not_trigger_more_actions(self):
        state = action._IslandExecState()
        cfg = action.IslandRuntimeConfig(exec_mode="execute_safe_auto", auto_scope="full_safe",
            enabled_modules=frozenset({"friend_clean_trash", "friend_help_monsters", "friend_like"}))
        with ExitStack() as stack:
            tap = self._simulate(stack, lambda *a, **kw: [row("访问", 514, 250)])
            stack.enter_context(patch.object(action, "_is_on_friend_island", return_value=True))
            stack.enter_context(patch.object(action, "parse_friend_island_status", return_value={
                "friend_name": "甲", "active_monsters": 2, "help_remaining_known": True, "help_remaining": 0,
                "clean_remaining_known": True, "clean_remaining": 0, "like_point": (785, 640), "already_liked": True,
            }))
            action._exec_friends_social_routine(None, "T", runtime_cfg=cfg, state=state)
            self.assertEqual(state.friend_visits, 1)
            self.assertFalse(state.failed("friends_social"))
            self.assertFalse(any(any(k in call.args[1] for k in ("Clean", "Like", "Raccoon", "Pass2Sec"))
                                 for call in tap.call_args_list))

    def test_confirmed_victory_survives_lost_settlement_frame_or_failed_click(self):
        for frame, seen, reason in (
            (None, False, "settlement_unreadable"), (None, True, "settlement_unreadable"),
            ("游客", True, "visitor_dismiss_failed"), ("结算", True, "settlement_tap_failed"),
        ):
            def read(_, img, node, roi, **kw):
                if "SettleCenter" in node and img == "游客":
                    return [row("战胜利", 213, 451), row("游客数量+2", 657, 256)]
                return [row("下一步", 1179, 665)] if "SettleRight" in node else []

            with self.subTest(reason=reason, victory=seen), ExitStack() as stack:
                taps = self._simulate(stack, read)
                taps.side_effect = lambda _, node, pt: node.endswith("StartBattle")
                stack.enter_context(patch.object(action, "safe_screencap", return_value=frame))
                stack.enter_context(patch.object(action, "_is_on_island_main", return_value=False))
                stack.enter_context(patch.object(action.BattleAutoplayLoopAction, "victory_seen", seen))
                stack.enter_context(patch.object(action.BattleAutoplayLoopAction, "run", return_value=True))
                result = action._run_zero_cost_monster_battle(None, "Help", is_friend_island=True)
                self.assertEqual(result, (seen, reason))
                self.assertEqual(taps.call_count, 1 if frame is None else 2)

    def test_help_never_uses_stale_controls_after_returning_home_or_losing_view(self):
        for home in (False, True):
            with self.subTest(home=home), ExitStack() as stack:
                tap = self._simulate(stack, lambda *a, **kw: [])
                stack.enter_context(patch.object(action, "_open_friends_drawer_and_visit_first", return_value=True))
                stack.enter_context(patch.object(action, "_is_on_friend_island", side_effect=[True, False]))
                stack.enter_context(patch.object(action, "_is_on_island_main", return_value=home))
                stack.enter_context(patch.object(action, "detect_island_monster_tap_points", return_value=[(600, 400)]))
                stack.enter_context(patch.object(action, "parse_friend_island_status", return_value={
                    "friend_name": "甲", "active_monsters": 2, "help_remaining_known": True, "help_remaining": 2,
                }))
                battle = stack.enter_context(patch.object(action, "_try_enter_and_fight_monster",
                                                          return_value=(True, True, "ok")))
                cfg = action.IslandRuntimeConfig(exec_mode="execute_safe_auto", auto_scope="custom",
                                                enabled_modules=frozenset({"friend_help_monsters"}))
                state = action._IslandExecState()
                action._exec_friends_social_routine(None, "T", runtime_cfg=cfg, state=state)
                self.assertEqual([c.args[1] for c in tap.call_args_list], ["TPass1Raccoon0_0"])
                battle.assert_called_once()
                self.assertEqual(state.friend_monsters_helped, 1)
                self.assertEqual(state.failed("friends_social"), not home)

    def test_module_exception_survives_recovery_with_diagnostics_disabled(self):
        for function, stage in (
            ("_scan_report_modal", "report_modal"),
            ("_scan_and_maybe_claim_ops", "ops_and_invest"),
            ("_scan_and_maybe_collect_trash", "collect_trash"),
            ("_scan_exchange_shop_readonly", "exchange_shop"),
            ("_scan_and_maybe_expand_island", "auto_expand"),
            ("_exec_clear_own_monsters", "clear_own_monsters"),
            ("_exec_friends_social_routine", "friends_social"),
            ("_exec_claim_todo_rewards", "claim_todo"),
        ):
            with self.subTest(stage=stage), TemporaryDirectory() as tmp, ExitStack() as stack:
                fake = self._mock_daily_run(stack, tmp)
                fake["_exec_friends_social_routine"] = stack.enter_context(
                    patch.object(action, "_exec_friends_social_routine"))
                fake[function].side_effect = RuntimeError("diagnostic only")
                receipt = self._daily_result(tmp, False)
                self.assertEqual([(s["stage"], s["status"]) for s in receipt["skipped"]], [(stage, "failed")])
                self.assertNotIn("diagnostic only", receipt["interrupted_reason"])
                fake[function].assert_called_once()
                fake["_return_to_lobby_from_island"].assert_called_once()
                if stage == "ops_and_invest":
                    self.assertIsNone(receipt["coins_after"])
                    self.assertFalse(fake["_scan_and_maybe_expand_island"].call_args.kwargs["allow_execute"])
