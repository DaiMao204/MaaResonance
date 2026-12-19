from __future__ import annotations

from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from tests.offline_agent import offline_agent_import

from maa_resonance.logic.daily_routine import (
    ACTIVITY_CHEST_XS,
    DRAWER_FRIEND_ICON_POINT,
    FRIEND_SUPPORT_COIN_ROI,
    LOBBY_REVENUE_PILL_POINT,
    PASS_SIDEBAR_ROI,
    PASS_TITLE_ROI,
    REVENUE_LIKE_BTN_X,
    REVENUE_LIKE_ROW_YS,
    REVENUE_RANKING_STAMP_POINT,
    REWARD_POPUP_TOP_SAFE_POINT,
    classify_activity_chest,
    classify_leaderboard_like_slot,
    find_all_players_tab_point,
    find_battle_pass_claim_all_point,
    find_battle_pass_daily_tab_point,
    find_battle_pass_rewards_tab_point,
    find_battle_pass_sidebar_cards,
    find_battle_pass_single_claim_point,
    find_battle_pass_tasks_tab_point,
    find_battle_pass_weekly_tab_point,
    find_claimable_activity_chests,
    find_completed_dispatch_card_point,
    find_daily_activity_claim_point,
    find_daily_activity_tab_point,
    find_dispatch_claim_button_point,
    find_dispatch_report_action_point,
    find_drawer_entry_point,
    find_eternal_supply_claim_point,
    find_event_checkin_first_card_point,
    find_friend_support_coin_point,
    find_generic_checkin_claim_point,
    find_lobby_revenue_pill_point,
    find_mail_claim_all_point,
    find_revenue_ranking_stamp_point,
    find_ribbon_checkin_claim_point,
    find_unliked_leaderboard_points,
    has_friend_support_coin_bubble,
    has_like_limit_toast,
    has_mall_tab_red_dot,
    has_reward_popup_entries,
    images_differ_in_roi,
    is_all_players_tab_selected,
    is_battle_pass_daily_tab_selected,
    is_battle_pass_rewards_tab_selected,
    is_battle_pass_screen_entries,
    is_battle_pass_tasks_tab_selected,
    is_battle_pass_title_visited,
    is_battle_pass_weekly_tab_selected,
    is_daily_activity_panel_entries,
    is_daily_activity_tab_active,
    is_dispatch_report_entries,
    is_dispatch_screen_entries,
    is_drawer_entries,
    is_eternal_supply_page_entries,
    is_event_checkin_first_card_highlighted,
    is_event_checkin_screen_entries,
    is_friend_card_screen_entries,
    is_lobby_entries,
    is_mail_screen_entries,
    is_mall_top_bar_entries,
    is_revenue_ranking_entries,
    is_revenue_report_entries,
    is_ribbon_checkin_screen_entries,
    is_tiger_wealth_ranking_entries,
    is_top_back_button_visible,
    is_top_home_button_visible,
    parse_battle_pass_title,
    parse_daily_activity_score,
    parse_drawer_uid,
    parse_like_progress,
    parse_ribbon_checkin_columns,
    should_scroll_ribbon_checkin_right,
)

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def _real_maa_resource():
    saved = {}
    maa_mod = sys.modules.get("maa")
    stashed = maa_mod is not None and not hasattr(maa_mod, "__path__")
    if stashed:
        for name in list(sys.modules):
            if name == "maa" or name.startswith("maa."):
                saved[name] = sys.modules.pop(name)
    try:
        try:
            resource_mod = importlib.import_module("maa.resource")
            with offline_agent_import():
                yield resource_mod.Resource
        except ImportError:
            yield None
    finally:
        if stashed:
            for name in list(sys.modules):
                if name == "maa" or name.startswith("maa."):
                    sys.modules.pop(name, None)
            sys.modules.update(saved)


class DailyRoutineLogicTest(unittest.TestCase):
    def test_lobby_and_drawer_do_not_collide(self) -> None:
        # Both _ocr_entries (x/y/w/h/center_x/center_y) and box: [x,y,w,h] formats are supported.
        lobby_bottom = [
            {"text": "整备列车", "x": 934, "y": 694, "w": 43, "h": 15, "center_x": 955.5, "center_y": 701.5},
            {"text": "客运管理", "box": [1002, 694, 42, 15]},
        ]
        self.assertTrue(is_lobby_entries(lobby_bottom))
        self.assertFalse(is_drawer_entries(lobby_bottom))
        self.assertTrue(is_lobby_entries([{"text": "START ENSINE", "box": [1169, 671, 73, 10]}]))
        self.assertTrue(is_lobby_entries([], [{"text": "访问地区", "box": [1120, 480, 90, 24]}]))

        drawer = [
            {"text": "查看更多信息", "box": [344, 300, 84, 18]},
            {"text": "委托", "x": 250, "y": 420, "w": 38, "h": 22, "center_x": 269, "center_y": 431},
            {"text": "营运总览", "box": [349, 420, 68, 22]},
            {"text": "导航手册", "box": [462, 422, 68, 21]},
            {"text": "客运管理", "box": [576, 648, 68, 21]},
        ]
        self.assertTrue(is_drawer_entries(drawer))
        self.assertFalse(is_lobby_entries([], []))
        self.assertEqual(find_drawer_entry_point(drawer, ("委托",)), (269, 431))
        self.assertEqual(find_drawer_entry_point(drawer, ("营运总览", "运营总览")), (383, 431))
        self.assertEqual(find_drawer_entry_point(drawer, ("导航手册",)), (496, 432))

        pill = [{"text": "TODAY", "box": [1105, 546, 37, 13]}]
        self.assertEqual(find_lobby_revenue_pill_point(pill), LOBBY_REVENUE_PILL_POINT)
        self.assertIsNone(find_lobby_revenue_pill_point([{"text": "4529885", "box": [1105, 558, 85, 24]}]))

    def test_mail_and_reward_popup_parsers(self) -> None:
        bottom = [
            {"text": "删除已读", "box": [770, 655, 86, 27]},
            {"text": "一键领取", "box": [1026, 653, 84, 29]},
        ]
        self.assertTrue(is_mail_screen_entries(bottom))
        self.assertEqual(find_mail_claim_all_point(bottom), (1068, 668))
        # Must never select 删除已读 when 一键领取 is missing.
        self.assertIsNone(find_mail_claim_all_point([{"text": "删除已读", "box": [770, 655, 86, 27]}]))
        self.assertIsNone(find_mail_claim_all_point([{"text": "一键领取", "box": [770, 655, 86, 27]}]))
        self.assertIsNone(find_mail_claim_all_point([{"text": "不可一键领取", "box": [1026, 653, 84, 29]}]))
        self.assertIsNone(find_mail_claim_all_point([{"text": "删除已读一键领取", "box": [770, 655, 340, 27]}]))

        self.assertTrue(has_reward_popup_entries([{"text": "获得物品", "box": [592, 93, 168, 48]}]))
        self.assertTrue(has_reward_popup_entries([], [{"text": "触碰空白区域退出", "box": [601, 673, 109, 19]}]))
        self.assertFalse(has_reward_popup_entries([{"text": "每日活跃", "box": [405, 38, 92, 34]}]))

    def test_mail_claim_uses_drawer_badge_all_rows_and_receipt(self) -> None:
        with _real_maa_resource() as Resource:
            if Resource is None:
                self.skipTest("maafw is not installed")
            import agent.daily_routine_action as dra

        # In the Dec 17 capture the claim button is bright even with all four
        # rows marked claimed. The old lobby probe saw only the bottom two.
        drawer = np.zeros((720, 1280, 3), dtype=np.uint8)
        drawer[477:546, 4:79] = (210, 96, 42)
        drawer[499:525, 20:60] = 245
        notified = drawer.copy()
        notified[491:499, 56:64] = (25, 30, 236)
        self.assertIs(dra.drawer_mail_badge(drawer), False)
        self.assertIs(dra.drawer_mail_badge(notified), True)
        self.assertIsNone(dra.drawer_mail_badge(np.zeros_like(drawer)))
        rows = [{"text": "已领取", "box": [1097, y, 65, 25]} for y in (127, 267, 404, 547)]
        pending = [{"text": "未领取", "box": [1097, 127, 65, 25]}, *rows[1:]]
        delete = [{"text": "删除已读", "box": [771, 656, 84, 25]}]
        button = [{"text": "一键领取", "box": [1025, 655, 83, 27]}]
        self.assertEqual(dra.mail_attachment_state(rows[2:] * 2), "unknown")
        self.assertEqual(dra.mail_attachment_state(pending), "pending")

        def replay(icon, before, *, button_visible=True, after=None, reward=False):
            clicks = []
            title_reads = 0

            def recognize(name, image, override):
                nonlocal title_reads
                roi = tuple(override[name]["roi"])
                result = []
                if roi == dra.MAIL_BOTTOM_ROI:
                    result = delete + (button if button_visible else [])
                elif roi == dra.MAIL_STATUS_ROI:
                    result = after if clicks and after is not None else before
                elif roi == dra.REWARD_POPUP_TITLE_ROI:
                    title_reads += 1
                    if reward and title_reads == 2:
                        result = [{"text": "获得物品", "box": [592, 93, 168, 48]}]
                return SimpleNamespace(all_results=[dict(e, score=.99) for e in result])

            def tap(_ctx, name, pt):
                if "RailMail" not in name:
                    clicks.append(pt)
                return True

            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False), run_recognition=recognize)
            argv = SimpleNamespace(node_name="DailyPrepMailStep", custom_action_param={})
            with (
                patch.object(dra, "_open_drawer", return_value=(icon, [])),
                patch.object(dra, "safe_screencap", return_value=drawer),
                patch.object(dra, "_tap_point", side_effect=tap),
                patch.object(dra, "sleep_with_stop", return_value=True),
                patch.object(dra, "_dismiss_reward_popup_if_present", return_value=True) as dismiss,
                patch.object(dra, "_return_to_lobby", return_value=True) as home,
                patch("builtins.print") as log,
            ):
                result = dra.DailyRoutineMailAction().run(ctx, argv)
            home.assert_called_once()
            self.assertEqual(dismiss.call_count, int(reward))
            self.assertEqual("已确认「获得物品」" in str(log.call_args_list), reward)
            return result.success, clicks

        clicked = [(1066, 668)]
        self.assertEqual(replay(drawer, rows), (True, []))
        self.assertEqual(replay(drawer, rows, button_visible=False), (True, []))
        self.assertEqual(replay(notified, rows, reward=True), (True, clicked))
        self.assertEqual(replay(drawer, pending, after=rows, reward=True), (True, clicked))
        self.assertEqual(replay(drawer, pending, reward=True), (False, clicked))
        self.assertEqual(replay(drawer, pending, button_visible=False), (False, []))
        self.assertEqual(replay(drawer, pending), (False, clicked))
        self.assertEqual(replay(drawer, pending, after=rows), (True, clicked))
        self.assertEqual(replay(drawer, rows[2:], reward=True), (True, clicked))
        self.assertEqual(replay(drawer, []), (False, clicked))
        self.assertEqual(replay(drawer, [], button_visible=False), (False, []))

    def test_dispatch_parsers_never_hit_instant_complete_or_recall(self) -> None:
        self.assertTrue(is_dispatch_screen_entries([{"text": "派遣委托", "box": [438, 11, 115, 35]}]))
        self.assertTrue(is_dispatch_screen_entries([{"text": "当前委托队伍3/3", "box": [438, 42, 163, 26]}]))

        # Safety check: 立即完成 and 召回 must return None.
        in_progress_btns = [
            {"text": "立即完成", "box": [777, 620, 115, 28]},
            {"text": "召回", "box": [1029, 619, 80, 29]},
        ]
        self.assertIsNone(find_dispatch_claim_button_point(in_progress_btns))

        claim_btns = [{"text": "领取奖励", "box": [958, 628, 98, 24]}]
        self.assertEqual(find_dispatch_claim_button_point(claim_btns), (1007, 640))

        card_strip = [{"text": "已完成", "box": [114, 250, 58, 23]}]
        self.assertEqual(find_completed_dispatch_card_point(card_strip), (143, 262))

        self.assertTrue(is_dispatch_report_entries([{"text": "委托报告", "box": [556, 39, 174, 41]}]))
        self.assertTrue(is_dispatch_report_entries([{"text": "SETTLEMENT REPORT", "box": [576, 100, 126, 19]}]))
        report_btns = [
            {"text": "关闭", "box": [461, 624, 81, 33]},
            {"text": "再次委托", "box": [734, 627, 122, 28]},
        ]
        self.assertEqual(find_dispatch_report_action_point(report_btns, reassign=True), (795, 641))
        self.assertEqual(find_dispatch_report_action_point(report_btns, reassign=False), (502, 640))

    def test_revenue_and_like_parsers(self) -> None:
        report_title = [{"text": "近期营收统计", "box": [458, 228, 167, 28]}]
        report_bot = [{"text": "营收统计", "box": [532, 615, 96, 29]}]
        self.assertTrue(is_revenue_report_entries(report_title, report_bot))
        self.assertFalse(is_revenue_ranking_entries(report_title, report_bot))

        rank_title = [{"text": "营收总和排行榜", "box": [440, 215, 196, 28]}]
        rank_bot = [
            {"text": "好友", "box": [552, 614, 53, 30]},
            {"text": "全部玩家", "box": [844, 612, 94, 32]},
        ]
        self.assertFalse(is_revenue_report_entries(rank_title, rank_bot))
        self.assertTrue(is_revenue_ranking_entries(rank_title, rank_bot))
        self.assertEqual(find_all_players_tab_point(rank_bot), (891, 628))

        # OCR may confuse 排行榜 as 排行磅, and must shift tap into upper-right stamp circle
        # well clear of 虎闰千富 below-left.
        stamp_pt = find_revenue_ranking_stamp_point([{"text": "排行磅", "box": [1182, 84, 55, 29]}])
        self.assertEqual(stamp_pt, (1228, 70))
        self.assertGreaterEqual(REVENUE_RANKING_STAMP_POINT[0], 1220)
        self.assertLessEqual(REVENUE_RANKING_STAMP_POINT[1], 74)
        self.assertEqual(parse_like_progress([{"text": "1/3?", "box": [674, 218, 74, 24]}]), (1, 3))
        self.assertEqual(parse_like_progress([{"text": "3/3？", "box": [657, 217, 91, 25]}]), (3, 3))
        self.assertEqual(parse_like_progress([{"text": "O/3", "box": [657, 217, 91, 25]}]), (0, 3))
        self.assertTrue(has_like_limit_toast([{"text": "点赞数量已达上限", "box": [542, 346, 194, 28]}]))
        self.assertFalse(has_like_limit_toast([{"text": "1/3?", "box": [674, 218, 74, 24]}]))

    def test_daily_activity_parsers(self) -> None:
        tabs = [
            {"text": "每日活跃", "box": [405, 38, 92, 34]},
            {"text": "导航手册", "box": [578, 46, 123, 34]},
        ]
        self.assertTrue(is_daily_activity_panel_entries(tabs))
        self.assertEqual(find_daily_activity_tab_point(tabs), (451, 55))

        milestones = [{"text": "100"}, {"text": "200"}, {"text": "300"}]
        self.assertTrue(is_daily_activity_tab_active(milestones))

        # Must only return 可领取, never 前往 / 未完成 / 已领取.
        non_claimable = [
            {"text": "未完成", "box": [210, 607, 60, 24]},
            {"text": "前往", "box": [440, 606, 45, 25]},
            {"text": "已领取", "box": [1072, 604, 54, 29]},
        ]
        self.assertIsNone(find_daily_activity_claim_point(non_claimable))

        claimable = non_claimable + [{"text": "可领取", "box": [181, 604, 91, 28]}]
        self.assertEqual(find_daily_activity_claim_point(claimable), (226, 618))
        self.assertEqual(parse_daily_activity_score([{"text": "650", "box": [202, 190, 43, 32]}]), 650)

    def test_pixel_classifiers_on_synthetic_bgr_frames(self) -> None:
        # 1. Top home button visible vs dark screen
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertFalse(is_top_home_button_visible(img))
        self.assertFalse(is_top_back_button_visible(img))
        img[22:50, 175:220] = (180, 180, 180)
        self.assertTrue(is_top_home_button_visible(img))

        # 1b. Top-left white back pill ('↩') vs solid white / dimmed gray
        def _make_back_pill_frame(width: int = 1280, height: int = 720, pill_val: int = 245) -> np.ndarray:
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            sx = width / 1280.0
            sy = height / 720.0
            frame[int(round(14 * sy)) : int(round(59 * sy)), int(round(16 * sx)) : int(round(148 * sx))] = (
                pill_val,
                pill_val,
                pill_val,
            )
            # Draw dark '↩' strokes inside arrow center [62..104, 22..50]
            frame[int(round(28 * sy)) : int(round(32 * sy)), int(round(72 * sx)) : int(round(96 * sx))] = (15, 15, 15)
            frame[int(round(32 * sy)) : int(round(44 * sy)), int(round(92 * sx)) : int(round(96 * sx))] = (15, 15, 15)
            frame[int(round(40 * sy)) : int(round(44 * sy)), int(round(74 * sx)) : int(round(92 * sx))] = (15, 15, 15)
            return frame

        self.assertTrue(is_top_back_button_visible(_make_back_pill_frame(1280, 720)))
        self.assertTrue(is_top_back_button_visible(_make_back_pill_frame(1024, 576)))
        self.assertFalse(is_top_back_button_visible(np.full((720, 1280, 3), 245, dtype=np.uint8)))
        self.assertFalse(is_top_back_button_visible(_make_back_pill_frame(1280, 720, pill_val=100)))

        # 2. 全部玩家 tab blue highlight vs unselected dark gray
        img[610:645, 760:830] = (56, 59, 57)  # BGR dark gray
        self.assertFalse(is_all_players_tab_selected(img))
        img[610:645, 760:830] = (255, 126, 63)  # BGR active blue
        self.assertTrue(is_all_players_tab_selected(img))

        # 3. Leaderboard like slots: row 1 liked (pink), row 2 unliked (white + gray thumb), row 3 none (dark)
        cy1, cy2, cy3, cy4 = REVENUE_LIKE_ROW_YS
        img[cy1 - 18 : cy1 + 18, 770:812] = (171, 145, 223)  # BGR pink
        img[cy2 - 18 : cy2 + 18, 770:812] = (250, 250, 250)  # BGR white card
        img[cy2 - 8 : cy2 + 8, 782:798] = (115, 115, 115)  # gray thumb inside
        img[cy3 - 18 : cy3 + 18, 770:812] = (49, 49, 49)  # self-row dark
        img[cy4 - 18 : cy4 + 18, 770:812] = (250, 250, 250)
        img[cy4 - 8 : cy4 + 8, 782:798] = (115, 115, 115)
        self.assertEqual(classify_leaderboard_like_slot(img, cy1), "liked")
        self.assertEqual(classify_leaderboard_like_slot(img, cy2), "unliked")
        self.assertEqual(classify_leaderboard_like_slot(img, cy3), "none")
        self.assertEqual(classify_leaderboard_like_slot(img, cy4), "unliked")
        self.assertEqual(
            find_unliked_leaderboard_points(img),
            [(REVENUE_LIKE_BTN_X, cy2), (REVENUE_LIKE_BTN_X, cy4)],
        )

        # 4. Daily activity chests: 100=claimed (slate), 200=claimable (yellow), 300..600=locked (blue)
        img[160:196, ACTIVITY_CHEST_XS[0] - 16 : ACTIVITY_CHEST_XS[0] + 16] = (127, 79, 59)
        img[160:196, ACTIVITY_CHEST_XS[1] - 16 : ACTIVITY_CHEST_XS[1] + 16] = (25, 195, 250)
        for cx in ACTIVITY_CHEST_XS[2:]:
            img[160:196, cx - 16 : cx + 16] = (240, 140, 60)
        self.assertEqual(classify_activity_chest(img, ACTIVITY_CHEST_XS[0]), "claimed")
        self.assertEqual(classify_activity_chest(img, ACTIVITY_CHEST_XS[1]), "claimable")
        self.assertEqual(classify_activity_chest(img, ACTIVITY_CHEST_XS[2]), "locked")
        chests = find_claimable_activity_chests(img)
        self.assertEqual([c["milestone"] for c in chests], [200])

    def test_battle_pass_parsers_and_pixel_classifiers(self) -> None:
        header = [{"text": "环游手册等级", "box": [440, 42, 126, 28]}]
        bottom_tabs = [
            {"text": "环游手册", "box": [429, 655, 95, 27]},
            {"text": "任务列表", "box": [672, 655, 93, 27]},
        ]
        self.assertTrue(is_battle_pass_screen_entries(header, bottom_tabs))
        self.assertTrue(is_battle_pass_screen_entries([], bottom_tabs))
        self.assertFalse(is_battle_pass_screen_entries([{"text": "每日活跃"}], []))

        title_entries = [
            {"text": "环游手册", "box": [128, 457, 92, 31]},
            {"text": "自箱庭来", "box": [96, 495, 161, 50]},
        ]
        self.assertEqual(parse_battle_pass_title(title_entries), "自箱庭来")
        self.assertEqual(find_battle_pass_rewards_tab_point(bottom_tabs), (476, 668))
        self.assertEqual(find_battle_pass_tasks_tab_point(bottom_tabs), (718, 668))

        subtabs = [
            {"text": "每日任务", "box": [468, 141, 110, 24]},
            {"text": "每周任务", "box": [892, 141, 112, 24]},
        ]
        self.assertEqual(find_battle_pass_daily_tab_point(subtabs), (523, 153))
        self.assertEqual(find_battle_pass_weekly_tab_point(subtabs), (948, 153))

        # Safety: must never match 购买等级 or 进阶无垠手册
        unsafe_btns = [
            {"text": "购买等级", "box": [1118, 48, 104, 32]},
            {"text": "进阶无垠手册", "box": [114, 575, 123, 23]},
        ]
        self.assertIsNone(find_battle_pass_claim_all_point(unsafe_btns))
        self.assertEqual(
            find_battle_pass_claim_all_point(unsafe_btns + [{"text": "一键领取", "box": [1118, 655, 68, 27]}]),
            (1152, 668),
        )

        # Single card claim must strictly match 领取, never 已领取 / 一键领取 / 前往
        non_single = [
            {"text": "已领取", "box": [450, 530, 36, 21]},
            {"text": "一键领取", "box": [1118, 655, 68, 27]},
            {"text": "前往", "box": [657, 530, 37, 21]},
        ]
        self.assertIsNone(find_battle_pass_single_claim_point(non_single))
        self.assertEqual(
            find_battle_pass_single_claim_point(non_single + [{"text": "领取", "box": [865, 530, 36, 21]}]),
            (883, 540),
        )

        # Synthetic BGR tab highlight & ROI diff checks
        img_a = np.zeros((720, 1280, 3), dtype=np.uint8)
        img_a[655:695, 365:405] = (252, 252, 252)  # rewards tab white
        img_a[655:695, 760:810] = (1, 1, 1)
        img_a[135:175, 380:460] = (220, 236, 253)  # BGR daily cream
        img_a[135:175, 820:880] = (18, 40, 75)     # BGR weekly dark brown
        self.assertTrue(is_battle_pass_rewards_tab_selected(img_a))
        self.assertFalse(is_battle_pass_tasks_tab_selected(img_a))
        self.assertTrue(is_battle_pass_daily_tab_selected(img_a))
        self.assertFalse(is_battle_pass_weekly_tab_selected(img_a))

        img_b = img_a.copy()
        img_b[655:695, 365:405] = (1, 1, 1)
        img_b[655:695, 760:810] = (246, 246, 246)
        img_b[135:175, 380:460] = (18, 40, 75)
        img_b[135:175, 820:880] = (220, 236, 253)
        self.assertFalse(is_battle_pass_rewards_tab_selected(img_b))
        self.assertTrue(is_battle_pass_tasks_tab_selected(img_b))
        self.assertFalse(is_battle_pass_daily_tab_selected(img_b))
        self.assertTrue(is_battle_pass_weekly_tab_selected(img_b))

        self.assertFalse(images_differ_in_roi(img_a, img_b, PASS_TITLE_ROI))
        img_b[495:545, 96:250] = (200, 180, 160)
        self.assertTrue(images_differ_in_roi(img_a, img_b, PASS_TITLE_ROI))

    def test_daily_routine_pipeline_task_interface_and_sync_integrity(self) -> None:
        pipe_path = ROOT / "assets/resource/base/pipeline/daily/daily_routine.json"
        task_path = ROOT / "assets/resource/tasks/DailyRoutine.json"
        iface_path = ROOT / "assets/interface.json"
        sync_path = ROOT / "tools/sync_to_packaged.py"

        pipeline = json.loads(pipe_path.read_text(encoding="utf-8"))
        task_cfg = json.loads(task_path.read_text(encoding="utf-8"))
        iface_cfg = json.loads(iface_path.read_text(encoding="utf-8"))

        missing_refs: list[tuple[str, str]] = []
        for node_name, node_def in pipeline.items():
            for field in ("next", "on_error"):
                refs = node_def.get(field) or []
                for ref in refs:
                    if ref not in pipeline:
                        missing_refs.append((node_name, ref))
        self.assertEqual(missing_refs, [])

        task_entry = task_cfg["task"][0]
        self.assertEqual(task_entry["name"], "DailyRoutine")
        self.assertIn(task_entry["entry"], pipeline)
        self.assertIn("DailyBattlePassEnabled", task_entry["option"])
        start_next = pipeline["DailyRoutineStart"]["next"]
        self.assertLess(
            start_next.index("DailyRoutineActivityStep"),
            start_next.index("DailyRoutineBattlePassStep"),
        )
        self.assertLess(
            start_next.index("DailyRoutineBattlePassStep"),
            start_next.index("DailyRoutineComplete"),
        )
        for opt_name in task_entry["option"]:
            self.assertIn(opt_name, task_cfg["option"])

        for opt_name, opt_def in task_cfg["option"].items():
            for case in opt_def.get("cases", []):
                for target_node in (case.get("pipeline_override") or {}):
                    self.assertIn(target_node, pipeline, msg=f"{opt_name}.{case['name']} -> {target_node}")

        self.assertIn("resource/tasks/DailyRoutine.json", iface_cfg["import"])
        group_names = {g["name"] for g in iface_cfg["group"]}
        self.assertIn("daily", group_names)
        preset_names = {p["name"] for p in iface_cfg["preset"]}
        self.assertIn("daily-routine", preset_names)

        if sync_path.is_file():
            sync_text = sync_path.read_text(encoding="utf-8")
            self.assertIn('"daily"', sync_text)

        with _real_maa_resource() as Resource:
            if Resource is None:
                self.skipTest("maafw is not installed in current interpreter")
            res = Resource()
            self.assertTrue(res.post_bundle(ROOT / "assets" / "resource" / "base").wait().succeeded)
            for node_name in pipeline:
                self.assertIsNotNone(res.get_node_data(node_name), msg=f"Missing node in Resource: {node_name}")

    def test_live_pc_log_regressions(self) -> None:
        # 1. Dropped leading '一' -> '键领取' in Battle Pass & Mail claim-all ROI.
        self.assertEqual(
            find_battle_pass_claim_all_point([{"text": "键领取", "box": [1121, 657, 65, 24]}]),
            (1154, 669),
        )
        self.assertIsNone(
            find_battle_pass_claim_all_point(
                [
                    {"text": "购买等级", "box": [1118, 48, 104, 32]},
                    {"text": "进阶无垠手册", "box": [114, 575, 123, 23]},
                    {"text": "已领取", "box": [1120, 657, 65, 24]},
                ]
            )
        )
        self.assertEqual(
            find_mail_claim_all_point([{"text": "键领取", "box": [1030, 655, 76, 26]}]),
            (1068, 668),
        )
        self.assertIsNone(find_mail_claim_all_point([{"text": "删除已读", "box": [770, 655, 86, 27]}]))

        # 2. Revenue '排行榜' stamp shifts up-right into the clear upper circle, never text center (1210, 98).
        stamp_pt = find_revenue_ranking_stamp_point([{"text": "排行榜", "box": [1181, 84, 59, 29]}])
        self.assertEqual(stamp_pt, (1228, 70))
        self.assertNotEqual(stamp_pt, (1210, 98))
        self.assertGreaterEqual(stamp_pt[0], 1220)
        self.assertGreaterEqual(stamp_pt[1], 52)
        self.assertLessEqual(stamp_pt[1], 74)

        # 3. 虎闰千富榜 / 虎润千富榜 / 闰千富榜 must be rejected even with 好友 / 全部玩家 tabs visible.
        rank_tabs = [
            {"text": "好友", "box": [553, 612, 53, 31]},
            {"text": "全部玩家", "box": [843, 612, 97, 32]},
        ]
        self.assertTrue(is_tiger_wealth_ranking_entries([{"text": "虎闰千富榜"}]))
        self.assertTrue(is_tiger_wealth_ranking_entries([{"text": "虎润千富榜"}]))
        self.assertTrue(is_tiger_wealth_ranking_entries([{"text": "闰千富榜"}]))
        self.assertFalse(
            is_revenue_ranking_entries(
                [{"text": "虎闰千富榜", "box": [433, 215, 149, 28]}],
                rank_tabs,
            )
        )
        self.assertTrue(is_revenue_ranking_entries([{"text": "营收总和排行榜"}], rank_tabs))
        self.assertTrue(is_revenue_ranking_entries([], rank_tabs))

    def test_battle_pass_sidebar_cards_visited_guard_and_guarded_input(self) -> None:
        self.assertEqual(PASS_SIDEBAR_ROI, (10, 100, 220, 360))
        sidebar_entries = [
            {"text": "SELECT", "box": [18, 220, 12, 40]},
            {"text": "自箱庭来", "box": [34, 255, 54, 14]},
            {"text": "解惑之旅", "box": [34, 328, 57, 18]},
        ]
        cards = find_battle_pass_sidebar_cards(sidebar_entries)
        self.assertEqual([c["label"] for c in cards], ["自箱庭来", "解惑之旅"])
        self.assertEqual(cards[0]["card_point"], (110, 244))
        self.assertEqual(cards[1]["card_point"], (110, 319))

        shifted_entries = [
            {"text": "自箱庭来", "box": [27, 168, 64, 14]},
            {"text": "解惑之旅", "box": [27, 245, 64, 14]},
        ]
        shifted_cards = find_battle_pass_sidebar_cards(shifted_entries)
        self.assertEqual([c["label"] for c in shifted_cards], ["自箱庭来", "解惑之旅"])
        self.assertEqual(shifted_cards[0]["card_point"], (110, 157))
        self.assertEqual(shifted_cards[1]["card_point"], (110, 234))

        visited = {"自箱庭来"}
        self.assertTrue(is_battle_pass_title_visited("自箱庭来", visited))
        self.assertTrue(is_battle_pass_title_visited("自箱庭", visited))
        self.assertTrue(is_battle_pass_title_visited("自箱庭未", visited))
        self.assertFalse(is_battle_pass_title_visited("解惑之旅", visited))

        with _real_maa_resource():
            import agent.daily_routine_action as dra
        import agent.utils.input_guard as ig

        ran_actions: list[tuple[str, dict[str, object]]] = []

        def fake_run_action(name, _box, _detail, override):
            ran_actions.append((name, override[name]))
            return SimpleNamespace(success=True)

        ctx = SimpleNamespace(
            tasker=SimpleNamespace(
                stopping=False,
                controller=SimpleNamespace(info={"type": "win32", "mouse_method": 256},
                                           cached_image=np.full((720, 1280, 3), 80, np.uint8)),
            ),
            run_action=fake_run_action,
        )
        ig.clear_recorded_controller_info()
        try:
            with patch(
                "agent.utils.input_guard.wait_mouse_button_released",
                return_value=True,
            ) as wait_mock:
                self.assertTrue(dra._tap_point(ctx, "SidebarTest", (110, 319)))
                self.assertTrue(dra._swipe_points(ctx, "ScrollTest", 700, 470, 700, 290, duration=380))
        finally:
            ig.clear_recorded_controller_info()

        self.assertEqual(wait_mock.call_count, 2)
        self.assertEqual([name for name, _cfg in ran_actions], ["SidebarTestTap", "ScrollTestSwipe"])
        self.assertEqual(ran_actions[0][1]["action"], "LongPress")
        self.assertEqual(ran_actions[1][1]["action"], "Swipe")
        self.assertEqual(ran_actions[1][1]["duration"], 380)

    def test_friend_support_event_checkin_and_split_pipelines(self) -> None:
        self.assertEqual(DRAWER_FRIEND_ICON_POINT, (39, 289))
        self.assertEqual(REWARD_POPUP_TOP_SAFE_POINT, (640, 120))
        self.assertTrue(
            is_friend_card_screen_entries(
                [{"text": "我的名片"}, {"text": "好友列表"}, {"text": "添加好友"}]
            )
        )
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertFalse(has_friend_support_coin_bubble(img))
        img[225:320, 455:550] = (245, 245, 245)
        self.assertTrue(has_friend_support_coin_bubble(img))
        self.assertEqual(
            find_friend_support_coin_point([{"text": "40K", "box": [481, 292, 41, 28]}]),
            (502, 288),
        )

        self.assertTrue(
            is_event_checkin_screen_entries(
                [{"text": "启程签到", "box": [870, 93, 195, 56]}],
                [{"text": "17 DAY", "box": [648, 190, 166, 52]}],
            )
        )
        self.assertEqual(
            find_event_checkin_first_card_point(
                [
                    {"text": "18 DAY", "box": [822, 189, 175, 57]},
                    {"text": "17 DAY", "box": [648, 190, 166, 52]},
                ]
            ),
            (731, 336),
        )
        self.assertFalse(is_event_checkin_first_card_highlighted(img))
        img[178:200, 580:820] = (240, 200, 60)
        self.assertTrue(is_event_checkin_first_card_highlighted(img))

        prep_pipe = json.loads((ROOT / "assets/resource/base/pipeline/daily/daily_prep.json").read_text(encoding="utf-8"))
        claim_pipe = json.loads((ROOT / "assets/resource/base/pipeline/daily/daily_claim.json").read_text(encoding="utf-8"))
        prep_task = json.loads((ROOT / "assets/resource/tasks/DailyPrep.json").read_text(encoding="utf-8"))
        claim_task = json.loads((ROOT / "assets/resource/tasks/DailyClaim.json").read_text(encoding="utf-8"))
        self.assertIn("DailyPrepFriendSupportStep", prep_pipe)
        self.assertIn("DailyPrepEventCheckinStep", prep_pipe)
        self.assertIn("DailyPrepEternalSupplyStep", prep_pipe)
        self.assertIn("DailyPrepEternalSupplyEnabled", prep_task["option"])
        self.assertIn("DailyClaimActivityStep", claim_pipe)
        self.assertIn("DailyClaimBattlePassStep", claim_pipe)
        self.assertEqual(prep_task["task"][0]["name"], "DailyPrep")
        self.assertEqual(claim_task["task"][0]["name"], "DailyClaim")

        with _real_maa_resource() as Resource:
            if Resource is None:
                self.skipTest("maafw is not installed")
            res = Resource()
            self.assertTrue(res.post_bundle(ROOT / "assets" / "resource" / "base").wait().succeeded)
            for node_name in (*prep_pipe.keys(), *claim_pipe.keys()):
                self.assertIsNotNone(res.get_node_data(node_name), msg=f"Missing node: {node_name}")

    def test_daily_activity_chest_claiming_left_to_right_retry_and_skip_stuck(self) -> None:
        with _real_maa_resource() as Resource:
            if Resource is None:
                self.skipTest("maafw is not installed")
            import agent.daily_routine_action as dra

            def _make_board(yellow_indices: tuple[int, ...], slate_indices: tuple[int, ...] = ()) -> np.ndarray:
                frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                for idx, cx in enumerate(ACTIVITY_CHEST_XS):
                    if idx in yellow_indices:
                        frame[160:196, cx - 16 : cx + 16] = (25, 195, 250)
                    elif idx in slate_indices:
                        frame[160:196, cx - 16 : cx + 16] = (127, 79, 59)
                    else:
                        frame[160:196, cx - 16 : cx + 16] = (240, 140, 60)
                return frame

            # Scenario 1: after card claim, chests light up 1 frame later -> retries and claims 100 then 200 left-to-right.
            frames_s1 = [
                _make_board(()),
                _make_board(()),
                _make_board(()),
                _make_board(()),
                _make_board((0, 1)),
                _make_board((1,), (0,)),
                _make_board((), (0, 1)),
            ]
            cap_idx_1 = {"i": 0}
            tapped_1: list[tuple[str, tuple[int, int]]] = []

            def fake_screencap_1(_ctx):
                idx = min(cap_idx_1["i"], len(frames_s1) - 1)
                cap_idx_1["i"] += 1
                return frames_s1[idx]

            def fake_ocr_1(_ctx, _img, name: str, _roi):
                if "TopTabs" in name:
                    return [{"text": "每日活跃", "box": [406, 40, 92, 33]}]
                if "Milestones" in name:
                    return [{"text": "100"}, {"text": "200"}]
                if "InitCards" in name or name.endswith("Cards0"):
                    return [{"text": "可领取", "box": [200, 605, 80, 30]}]
                if name.endswith("Cards1"):
                    return [{"text": "前往", "box": [440, 605, 60, 26]}]
                if name.endswith("Score"):
                    return [{"text": "200", "box": [205, 193, 38, 27]}]
                return []

            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
            argv = SimpleNamespace(node_name="DailyClaimActivityStep", custom_action_param={})
            action = dra.DailyRoutineActivityAction()
            with (
                patch.object(dra, "_open_drawer", return_value=(frames_s1[0], [{"text": "导航手册", "box": [450, 420, 90, 24]}])),
                patch.object(dra, "safe_screencap", side_effect=fake_screencap_1),
                patch.object(dra, "_ocr_roi", side_effect=fake_ocr_1),
                patch.object(dra, "_tap_point", side_effect=lambda _c, n, pt: tapped_1.append((n, pt)) or True),
                patch.object(dra, "sleep_with_stop", return_value=True),
                patch.object(dra, "_dismiss_reward_popup_if_present", return_value=True),
                patch.object(dra, "_return_to_lobby", return_value=True),
            ):
                res1 = action.run(ctx, argv)

            self.assertTrue(getattr(res1, "success", True))
            chest_taps_1 = [pt for name, pt in tapped_1 if "ActChest" in name]
            self.assertEqual(chest_taps_1, [(441, 173), (562, 173)])

            # Scenario 2: chest 100 remains yellow after 2 taps -> skips 100 and advances to 200 without looping.
            stuck_frame = _make_board((0, 1))
            tapped_2: list[tuple[str, tuple[int, int]]] = []

            def fake_ocr_2(_ctx, _img, name: str, _roi):
                if "TopTabs" in name:
                    return [{"text": "每日活跃", "box": [406, 40, 92, 33]}]
                if "Milestones" in name:
                    return [{"text": "100"}, {"text": "200"}]
                if "Cards" in name:
                    return [{"text": "前往", "box": [440, 605, 60, 26]}]
                if name.endswith("Score"):
                    return [{"text": "200", "box": [205, 193, 38, 27]}]
                return []

            with (
                patch.object(dra, "_open_drawer", return_value=(stuck_frame, [{"text": "导航手册", "box": [450, 420, 90, 24]}])),
                patch.object(dra, "safe_screencap", return_value=stuck_frame),
                patch.object(dra, "_ocr_roi", side_effect=fake_ocr_2),
                patch.object(dra, "_tap_point", side_effect=lambda _c, n, pt: tapped_2.append((n, pt)) or True),
                patch.object(dra, "sleep_with_stop", return_value=True),
                patch.object(dra, "_dismiss_reward_popup_if_present", return_value=True),
                patch.object(dra, "_return_to_lobby", return_value=True),
            ):
                res2 = action.run(ctx, argv)

            self.assertTrue(getattr(res2, "success", True))
            chest_taps_2 = [pt for name, pt in tapped_2 if "ActChest" in name]
            self.assertEqual(chest_taps_2, [(441, 173), (441, 173), (562, 173), (562, 173)])

    def test_open_drawer_waits_for_slide_animation_and_reocrs_settled_entries(self) -> None:
        with _real_maa_resource() as Resource:
            if Resource is None:
                self.skipTest("maafw is not installed")
            import agent.utils.lobby_nav as lobby_nav

            lobby_img = np.zeros((720, 1280, 3), dtype=np.uint8)
            mid_slide_img = np.zeros((720, 1280, 3), dtype=np.uint8)
            mid_slide_img[410:450, 380:460] = 90
            settled_img = np.zeros((720, 1280, 3), dtype=np.uint8)
            settled_img[410:450, 440:530] = 200

            frames = [lobby_img, lobby_img, mid_slide_img, settled_img, settled_img]
            cap = {"i": 0}

            def fake_screencap(_ctx):
                idx = min(cap["i"], len(frames) - 1)
                cap["i"] += 1
                return frames[idx]

            def fake_ocr(_ctx, image, name: str, _roi, *, include_score=False):
                if np.array_equal(image, lobby_img):
                    if "LobbyBot" in name:
                        return [{"text": "整备列车"}, {"text": "客运管理"}, {"text": "启程"}]
                    return []
                if "DrawerIdent" in name:
                    return [{"text": "查看更多信息"}, {"text": "列车长形象"}]
                if "DrawerGrid" in name:
                    if np.array_equal(image, mid_slide_img):
                        return [{"text": "营运总览", "box": [286, 423, 65, 18]}, {"text": "导航手册", "box": [399, 423, 66, 18]}]
                    return [{"text": "营运总览", "box": [349, 422, 65, 18]}, {"text": "导航手册", "box": [463, 423, 66, 18]}]
                return []

            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
            with (
                patch.object(lobby_nav, "safe_screencap", side_effect=fake_screencap),
                patch.object(lobby_nav, "ocr_roi", side_effect=fake_ocr),
                patch.object(lobby_nav, "tap_point", return_value=True),
                patch.object(lobby_nav, "sleep_with_stop", return_value=True),
            ):
                img, entries = lobby_nav.open_drawer(ctx, "Test")

            self.assertIs(img, settled_img)
            self.assertEqual(find_drawer_entry_point(entries, ("导航手册",)), (496, 432))

    def test_poll_screen_exits_early_on_hit_and_respects_stop(self) -> None:
        with _real_maa_resource() as Resource:
            if Resource is None:
                self.skipTest("maafw is not installed")
            from agent.utils.action_helpers import poll_screen

            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
            f0 = np.zeros((10, 10, 3), dtype=np.uint8)
            f1 = np.ones((10, 10, 3), dtype=np.uint8)
            f2 = np.full((10, 10, 3), 2, dtype=np.uint8)
            seen_attempts: list[int] = []

            def check_hit_second(_img, attempt: int):
                seen_attempts.append(attempt)
                return ("hit", attempt) if attempt == 1 else None

            caps = iter([f0, f1, f2])
            sleeps: list[float] = []
            img, res, aborted = poll_screen(
                ctx,
                check_hit_second,
                initial_delay=1.0,
                interval=0.5,
                max_checks=5,
                screencap_fn=lambda _c: next(caps),
                sleep_fn=lambda _c, sec: sleeps.append(sec) or True,
            )
            self.assertFalse(aborted)
            self.assertIs(img, f1)
            self.assertEqual(res, ("hit", 1))
            self.assertEqual(seen_attempts, [0, 1])
            self.assertEqual(sleeps, [1.0, 0.5])

            # Stop during initial sleep aborts cleanly.
            img_stop, res_stop, aborted_stop = poll_screen(
                ctx,
                lambda _i, _a: True,
                initial_delay=1.0,
                screencap_fn=lambda _c: f0,
                sleep_fn=lambda _c, _s: False,
            )
            self.assertTrue(aborted_stop)
            self.assertIsNone(img_stop)
            self.assertIsNone(res_stop)

            # All misses returns last frame without aborting.
            caps_miss = iter([f0, f1, f2])
            img_miss, res_miss, aborted_miss = poll_screen(
                ctx,
                lambda _i, _a: None,
                initial_delay=0.0,
                interval=0.5,
                max_checks=3,
                screencap_fn=lambda _c: next(caps_miss),
                sleep_fn=lambda _c, _s: True,
            )
            self.assertFalse(aborted_miss)
            self.assertIs(img_miss, f2)
            self.assertIsNone(res_miss)

    def test_battle_pass_live_claim_and_repeat_with_uncertain_first_title(self) -> None:
        with _real_maa_resource() as Resource:
            if Resource is None:
                self.skipTest("maafw is not installed")
            import agent.daily_routine_action as dra

        titles = ["无尽童话", "童真之旅", "自箱庭来"]
        frames = [np.zeros((720, 1280, 3), dtype=np.uint8) for _ in titles]
        for idx, frame in enumerate(frames):
            frame[495:545, 96:258] = 50 * (idx + 1)

        # Dec 17 DailyClaim and DailyRoutine. Also inject a high-confidence
        # misread on a stationary last page with a stale claim button.
        for node, stale_last in (("DailyClaim", False), ("DailyRoutine", False), ("DailyRoutine", True)):
            with self.subTest(node=node, stale_last=stale_last):
                current = 0
                last_probe = False
                first_reads = []
                claims = []
                slots = []

                def tap(_ctx, name, pt):
                    nonlocal current, last_probe
                    if "PassSlot" in name:
                        slots.append(pt)
                        if pt == (110, 308):
                            current = 1
                        elif pt == (110, 242):
                            current = 2
                        else:
                            last_probe = True
                    if "ClaimAllTap" in name:
                        claims.append((current, "Weekly" if "Weekly" in name else "Rewards"))
                    return True

                def recognize(name, image, override):
                    # Use the real ocr_roi adapter to exercise propagation of score.
                    roi = tuple(override[name]["roi"])
                    rows = []
                    if roi == dra.PASS_HEADER_ROI:
                        rows = [{"text": "环游手册等级", "box": [441, 43, 124, 25]}]
                    elif roi == PASS_TITLE_ROI:
                        label, score = titles[current], 0.99
                        box = [96, 497, 162, 48]
                        if current == 0:
                            if not first_reads:
                                box = list(PASS_TITLE_ROI)
                                label, score = ("尽童话", 0.988175) if node == "DailyClaim" else ("尼尽童话", 0.795220)
                            first_reads.append(image)
                        if last_probe and stale_last:
                            label = "误认新页"
                        rows = [{"text": label, "score": score, "box": box}]
                    elif roi == PASS_SIDEBAR_ROI and current == 0:
                        rows = [{"text": "童真之", "box": [30, 318, 45, 15]}]
                    elif roi == dra.PASS_CLAIM_ALL_ROI and name.endswith("ClaimAll0"):
                        if node == "DailyClaim" or (last_probe and stale_last):
                            if "Weekly" in name:
                                rows = [{"text": "键领取", "box": [1121, 656, 66, 24]}]
                            elif "Rewards" in name:
                                rows = [{"text": "一键领取", "box": [1120, 654, 66, 26]}]
                    return SimpleNamespace(all_results=rows)

                ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False), run_recognition=recognize)
                argv = SimpleNamespace(node_name=node + "BattlePassStep", custom_action_param={})
                action = dra.DailyRoutineBattlePassAction()
                with (
                    patch.object(dra, "_open_drawer", return_value=(frames[0], [])),
                    patch.object(dra, "safe_screencap", side_effect=lambda _ctx: frames[current].copy()),
                    patch.object(dra, "_tap_point", side_effect=tap),
                    patch.object(dra, "sleep_with_stop", return_value=True),
                    patch.object(dra, "_dismiss_reward_popup_if_present", return_value=True),
                    patch.object(dra, "_return_to_lobby", return_value=True),
                    patch.object(action, "_claim_current_pass", wraps=action._claim_current_pass) as visit,
                ):
                    result = action.run(ctx, argv)
                self.assertTrue(result.success)
                self.assertEqual([call.args[-1] for call in visit.call_args_list], titles)
                self.assertEqual(slots[:3], [(110, 308), (110, 242), (110, 394)])
                self.assertEqual(len(first_reads), 2)
                self.assertIsNot(first_reads[0], first_reads[1])
                if node == "DailyRoutine":
                    self.assertEqual(claims, [])
                else:
                    self.assertEqual(claims, [(i, tab) for i in range(3) for tab in ("Weekly", "Rewards")])

    def test_battle_pass_retries_unlocalized_titles_without_a_name_or_length_rule(self) -> None:
        for box in ({"box": [70, 488, 210, 65]}, {"x": 70, "y": 488, "w": 210, "h": 65}):
            self.assertEqual(parse_battle_pass_title([{"text": "尽童话", "score": 0.988175, **box}]), "")
        for title, box in (("无尽童话", [70, 498, 170, 54]), ("新篇章", [102, 498, 127, 48])):
            self.assertEqual(parse_battle_pass_title([{"text": title, "score": 0.99, "box": box}]), title)

    def test_battle_pass_rejects_weak_fragments_and_inactive_claim_text(self) -> None:
        self.assertEqual(parse_battle_pass_title([{"text": "异乡", "score": 0.71}, {"text": "之旅"}]), "")
        self.assertEqual(parse_battle_pass_title([{"text": "异乡之旅", "score": 0.97}]), "异乡之旅")
        for label in ("领取完毕", "已领取", "暂无可领取奖励", "购买后领取", "明日领取"):
            self.assertIsNone(find_battle_pass_claim_all_point([{"text": label, "box": [1121, 656, 66, 24]}]))

    def test_battle_pass_polls_across_slow_loading_frames_instead_of_skipping(self) -> None:
        with _real_maa_resource() as Resource:
            if Resource is None:
                self.skipTest("maafw is not installed")
            import agent.daily_routine_action as dra

            blank_img = np.zeros((720, 1280, 3), dtype=np.uint8)
            pass_img = np.full((720, 1280, 3), 20, dtype=np.uint8)
            cap = {"i": 0}
            ocr_names: list[str] = []

            def fake_screencap(_ctx):
                idx = cap["i"]
                cap["i"] += 1
                return blank_img if idx < 2 else pass_img

            def fake_ocr(_ctx, image, name: str, _roi):
                ocr_names.append(name)
                if np.array_equal(image, blank_img):
                    return []
                if "Hdr" in name:
                    return [{"text": "环游手册等级", "box": [120, 45, 160, 28]}]
                if "Bot" in name:
                    return [
                        {"text": "环游手册", "box": [110, 665, 110, 30]},
                        {"text": "任务列表", "box": [280, 665, 110, 30]},
                    ]
                if "Title" in name:
                    return [{"text": "自箱庭来", "box": [80, 110, 140, 36]}]
                return []

            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
            argv = SimpleNamespace(node_name="DailyClaimBattlePassStep", custom_action_param={})
            action = dra.DailyRoutineBattlePassAction()
            tapped: list[str] = []
            with (
                patch.object(
                    dra,
                    "_open_drawer",
                    return_value=(blank_img, [{"text": "环游手册", "box": [110, 535, 90, 24]}]),
                ) as open_mock,
                patch.object(dra, "safe_screencap", side_effect=fake_screencap),
                patch.object(dra, "_ocr_roi", side_effect=fake_ocr),
                patch.object(dra, "_tap_point", side_effect=lambda _c, n, _pt: tapped.append(n) or True),
                patch.object(dra, "sleep_with_stop", return_value=True),
                patch.object(dra, "_dismiss_reward_popup_if_present", return_value=True),
                patch.object(dra, "_return_to_lobby", return_value=True) as ret_mock,
            ):
                res = action.run(ctx, argv)

            self.assertTrue(getattr(res, "success", True))
            self.assertEqual(open_mock.call_count, 1)
            self.assertIn("DailyClaimBattlePassStep_PassInit0_2Hdr", ocr_names)
            self.assertTrue(any("ClaimAll" in name for name in ocr_names))
            ret_mock.assert_called_once_with(ctx, "DailyClaimBattlePassStep_PassDone")

    def test_dispatch_polls_across_slow_loading_frames_instead_of_skipping(self) -> None:
        with _real_maa_resource() as Resource:
            if Resource is None:
                self.skipTest("maafw is not installed")
            import agent.daily_routine_action as dra

            blank_img = np.zeros((720, 1280, 3), dtype=np.uint8)
            dispatch_img = np.full((720, 1280, 3), 30, dtype=np.uint8)
            cap = {"i": 0}
            tapped: list[str] = []

            def fake_screencap(_ctx):
                idx = cap["i"]
                cap["i"] += 1
                return blank_img if idx < 2 else dispatch_img

            def fake_ocr(_ctx, image, name: str, _roi):
                if np.array_equal(image, blank_img):
                    return []
                if "InitHeader" in name or "Header" in name:
                    return [{"text": "派遣委托", "box": [440, 12, 114, 33]},
                            {"text": "当前委托队伍1/3", "box": [399, 45, 202, 24]}]
                if "ClaimBtn0" in name:
                    return [{"text": "领取奖励", "box": [950, 610, 120, 36]}]
                if "VerifyButtons" in name:
                    return [{"text": "召回", "box": [1029, 619, 80, 29]}]
                return []

            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
            argv = SimpleNamespace(node_name="DailyPrepDispatchStep", custom_action_param={"reassign": True})
            action = dra.DailyRoutineDispatchAction()
            with (
                patch.object(
                    dra,
                    "_open_drawer",
                    return_value=(blank_img, [{"text": "委托", "box": [230, 420, 70, 24]}]),
                ),
                patch.object(dra, "safe_screencap", side_effect=fake_screencap),
                patch.object(dra, "_ocr_roi", side_effect=fake_ocr),
                patch.object(dra, "_tap_point", side_effect=lambda _c, n, _pt: tapped.append(n) or True),
                patch.object(dra, "sleep_with_stop", return_value=True),
                patch.object(dra, "_dismiss_reward_popup_if_present", return_value=True),
                patch.object(dra, "_return_to_lobby", return_value=True) as ret_mock,
            ):
                res = action.run(ctx, argv)

            self.assertTrue(getattr(res, "success", True))
            self.assertIn("DailyPrepDispatchStep_DispatchOpenTile", tapped)
            self.assertIn("DailyPrepDispatchStep_DispatchClaim0", tapped)
            ret_mock.assert_called_once_with(ctx, "DailyPrepDispatchStep_DispatchDone")

    def test_drawer_uid_prefers_one_labeled_value_and_rejects_conflicts(self) -> None:
        for texts, expected in (
            (["9876543210", "UID:1234567890"], "1234567890"),
            (["uid：12345O7890", "9876543210"], "1234507890"),
            (["账号 UID ：1234567890", "9876543210"], "1234567890"),
            (["UID:123456 987654"], ""),
            (["UID:1234567890", "UID:9876543210"], ""),
            (["UID:???", "9876543210"], ""),
            (["0：1234567890", "9876543210"], ""),
            (["O:", "9876543210"], ""),
            (["UID:123456789012345", "9876543210"], ""),
            (["UID:", "1234567890", "9876543210"], ""),
            (["1234567890", "9876543210"], ""),
            (["1234567890", "1234567890"], "1234567890"),
            (["资产9876543210", "Lv.120"], ""),
        ):
            for ordered in (texts, list(reversed(texts))):
                with self.subTest(items=ordered):
                    self.assertEqual(parse_drawer_uid([{"text": text} for text in ordered]), expected)
        split = [
            {"text": "9876543210", "box": [145, 35, 75, 11]},
            {"text": "1234567890", "box": [145, 15, 75, 11]},
            {"text": "UID:", "box": [108, 12, 34, 17]},
        ]
        self.assertEqual(parse_drawer_uid(split), "1234567890")
        split[0]["box"] = [145, 15, 75, 11]
        self.assertEqual(parse_drawer_uid(split), "")

    def test_drawer_uid_split_prefixes_and_partial_numbers_in_any_order(self) -> None:
        from itertools import permutations

        def entry(text, x, y, width):
            return {"text": text, "box": [x, y, width, 14]}

        other_row = entry("9876543210", 102, 32, 70)
        for tokens, expected in (
            ([entry("UI", 100, 10, 10), entry("D:1234567890", 111, 10, 78), other_row], "1234567890"),
            ([entry("U", 100, 10, 8), entry("ID:1234567890", 109, 10, 81), other_row], "1234567890"),
            ([entry("U", 100, 10, 8), entry("I", 109, 10, 4), entry("D:", 114, 10, 12),
              entry("1234567890", 127, 10, 70), other_row], "1234567890"),
            ([entry("UID", 100, 10, 25), entry(":1234567890", 126, 10, 76), other_row], "1234567890"),
            ([entry("UI", 100, 32, 10), entry("D:1234567890", 111, 10, 78), other_row], ""),
            ([entry("UID:", 100, 10, 25), entry("12", 126, 10, 10), entry("34567890", 137, 10, 52)], ""),
            ([entry("UID:123456", 100, 10, 55), entry("7890", 156, 10, 28)], ""),
            ([entry("UID:", 100, 10, 25), entry("1234567", 126, 10, 45), entry("890123", 172, 10, 39)], ""),
        ):
            for ordered in permutations(tokens):
                with self.subTest(items=[item["text"] for item in ordered]):
                    self.assertEqual(parse_drawer_uid(list(ordered)), expected)

    def test_drawer_uid_mall_bar_and_eternal_supply_helpers(self) -> None:
        self.assertEqual(
            parse_drawer_uid(
                [{"text": "UID:", "box": [109, 12, 33, 18]}, {"text": "8820083699", "box": [143, 17, 75, 10]}]
            ),
            "8820083699",
        )
        self.assertTrue(is_mall_top_bar_entries([{"text": "无垠补给", "box": [383, 23, 77, 29]}]))
        self.assertTrue(is_eternal_supply_page_entries([{"text": "无垠补给礼包7日"}]))

        img = np.full((720, 1280, 3), 25, dtype=np.uint8)
        tab = {"text": "无垠补给", "box": [383, 23, 77, 29]}
        self.assertFalse(has_mall_tab_red_dot(img, tab))
        img[10:35, 455:478] = (30, 30, 220)  # BGR red dot
        self.assertTrue(has_mall_tab_red_dot(img, tab))

        # Orange claim button at day 3 (878, 435), ignoring '已领取' and bottom-right area (y>=565)
        img[405:455, 845:910] = (35, 155, 240)  # BGR orange button
        entries = [
            {"text": "已领取", "box": [1194, 323, 60, 23]},
            {"text": "领取", "box": [859, 425, 38, 21]},
            {"text": "领取", "box": [1120, 605, 50, 25]},
        ]
        self.assertEqual(find_eternal_supply_claim_point(img, entries), (878, 436))
        # Grey/non-orange button must be ignored
        img_grey = np.full((720, 1280, 3), 80, dtype=np.uint8)
        self.assertIsNone(find_eternal_supply_claim_point(img_grey, entries))

    def test_battle_pass_switches_to_shifted_second_pass_even_when_first_missed_in_sidebar(self) -> None:
        with _real_maa_resource() as Resource:
            if Resource is None:
                self.skipTest("maafw is not installed")
            import agent.daily_routine_action as dra

            img0 = np.full((720, 1280, 3), 10, dtype=np.uint8)
            img1 = np.full((720, 1280, 3), 20, dtype=np.uint8)
            cur = {"pass": 0}
            tapped: list[tuple[str, tuple[int, int]]] = []

            def fake_screencap(_ctx):
                return img0 if cur["pass"] == 0 else img1

            def fake_tap(_ctx, name: str, pt: tuple[int, int]) -> bool:
                tapped.append((name, pt))
                if name.startswith("DailyClaimBattlePassStep_PassSlot0_"):
                    cur["pass"] = 1
                return True

            def fake_ocr(_ctx, _img, name: str, _roi):
                if "Hdr" in name:
                    return [{"text": "环游手册等级", "box": [441, 43, 124, 25]}]
                if "Bot" in name:
                    return [{"text": "环游手册", "box": [433, 654, 90, 27]}, {"text": "任务列表", "box": [648, 650, 116, 34]}]
                if "Title" in name:
                    if cur["pass"] == 0:
                        return [{"text": "自箱庭来", "box": [99, 499, 159, 46]}]
                    return [{"text": "解惑之旅", "box": [99, 499, 159, 46]}]
                if "InitSidebar" in name or "Sidebar" in name:
                    # 2026-11-24 real log: first pass absent in sidebar OCR, second pass shifted up to y=245
                    return [{"text": "解惑之旅", "box": [27, 245, 64, 14]}]
                return []

            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
            argv = SimpleNamespace(node_name="DailyClaimBattlePassStep", custom_action_param={})
            action = dra.DailyRoutineBattlePassAction()
            with (
                patch.object(
                    dra,
                    "_open_drawer",
                    return_value=(img0, [{"text": "环游手册", "box": [121, 535, 69, 21]}]),
                ),
                patch.object(dra, "safe_screencap", side_effect=fake_screencap),
                patch.object(dra, "_ocr_roi", side_effect=fake_ocr),
                patch.object(dra, "_tap_point", side_effect=fake_tap),
                patch.object(dra, "sleep_with_stop", return_value=True),
                patch.object(dra, "_dismiss_reward_popup_if_present", return_value=True),
                patch.object(dra, "_return_to_lobby", return_value=True),
            ):
                res = action.run(ctx, argv)

            self.assertTrue(getattr(res, "success", True))
            self.assertIn(("DailyClaimBattlePassStep_PassSlot0_0", (110, 234)), tapped)
            self.assertEqual(cur["pass"], 1)

    def test_friend_support_10k_bubble_and_noise_rejection(self) -> None:
        self.assertEqual(FRIEND_SUPPORT_COIN_ROI, (400, 185, 220, 185))
        real_like_entries = [
            {"text": "总城市声望：234232", "box": [134, 195, 157, 11]},
            {"text": "Lv.81", "box": [152, 284, 45, 22]},
            {"text": "Lv.80", "box": [258, 285, 45, 19]},
            {"text": "虚演进程：2970", "box": [339, 195, 106, 12]},
            {"text": "10K", "box": [484, 254, 35, 25]},
        ]
        dark_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertTrue(has_friend_support_coin_bubble(dark_img, real_like_entries))
        self.assertEqual(find_friend_support_coin_point(real_like_entries), (502, 248))

        noise_only = [
            {"text": "-", "box": [445, 215, 120, 125]},
            {"text": "Lv.80", "box": [450, 260, 45, 20]},
            {"text": "虚演进程：2970", "box": [450, 220, 106, 12]},
            {"text": "10K", "box": [200, 260, 40, 20]},  # wrong x outside bubble slot
        ]
        self.assertFalse(has_friend_support_coin_bubble(dark_img, noise_only))

    def test_unavailable_ribbon_badges_never_override_the_available_day(self) -> None:
        days = [{"text": "DAY", "box": [299, 340, 77, 34]}, {"text": "DAY", "box": [432, 337, 77, 39]}]
        past_box = [314, 637, 54, 20]
        today = {"text": "可签到", "box": [436, 635, 73, 23]}
        for label in ("不可领取", "不可签到", "不可补签", "已补签", "今日不能补签", "消耗道具补签"):
            past = {"text": label, "box": past_box}
            with self.subTest(label=label):
                self.assertIsNone(find_ribbon_checkin_claim_point(days[:1], [past], allow_unlabeled_fallback=True))
                self.assertEqual(find_ribbon_checkin_claim_point(days, [past, today]), (472, 645))
        same_column = {"text": "领取", "box": past_box}
        for badges in ([past, same_column], [same_column, past]):
            self.assertIsNone(find_ribbon_checkin_claim_point(days[:1], badges, allow_unlabeled_fallback=True))

    def test_ribbon_and_generic_checkin_parsers_with_real_layout(self) -> None:
        day_entries = [
            {"text": "DAY", "box": [299, 340, 77, 34]},
            {"text": "REWARD", "box": [309, 376, 60, 15]},
            {"text": "DAY", "box": [432, 337, 77, 39]},
            {"text": "REWARD", "box": [442, 378, 58, 12]},
            {"text": "DAY", "box": [567, 338, 75, 36]},
            {"text": "REWARD", "box": [575, 378, 57, 12]},
            {"text": "DAY", "box": [698, 340, 77, 35]},
            {"text": "REWARD", "box": [708, 378, 58, 12]},
            {"text": "DAY", "box": [833, 338, 75, 36]},
            {"text": "REWARD", "box": [842, 378, 57, 12]},
            {"text": "DAY", "box": [966, 338, 74, 36]},
            {"text": "REWARD", "box": [975, 378, 58, 12]},
            {"text": "DAY", "box": [1098, 337, 77, 39]},
            {"text": "REWARD", "box": [1108, 378, 58, 12]},
        ]
        status_all_done = [
            {"text": "已签到", "box": [314, 637, 54, 20]},
            {"text": "未到时间", "box": [436, 635, 73, 23]},
            {"text": "2", "box": [509, 579, 6, 7]},
            {"text": "未到时间", "box": [571, 636, 72, 23]},
            {"text": "未到时间", "box": [704, 636, 73, 23]},
            {"text": "未到时间", "box": [838, 636, 73, 23]},
            {"text": "未到时间", "box": [970, 636, 74, 23]},
            {"text": "未到时间", "box": [1103, 636, 75, 23]},
        ]
        self.assertTrue(is_ribbon_checkin_screen_entries(day_entries, status_all_done))
        cols = parse_ribbon_checkin_columns(day_entries, status_all_done)
        self.assertEqual([c["status"] for c in cols], ["claimed"] + ["locked"] * 6)
        self.assertIsNone(find_ribbon_checkin_claim_point(day_entries, status_all_done, allow_unlabeled_fallback=True))
        self.assertFalse(should_scroll_ribbon_checkin_right(day_entries, status_all_done))

        # Day 2 claimable via explicit text
        status_day2_claim = [{"text": "已签到", "box": [314, 637, 54, 20]}, {"text": "可签到", "box": [436, 635, 73, 23]}]
        self.assertEqual(find_ribbon_checkin_claim_point(day_entries, status_day2_claim), (472, 645))

        # Day 2 unlabeled + red dot fallback
        self.assertEqual(
            find_ribbon_checkin_claim_point(day_entries, [{"text": "已签到", "box": [314, 637, 54, 20]}], allow_unlabeled_fallback=True),
            (470, 540),
        )
        self.assertIsNone(
            find_ribbon_checkin_claim_point(day_entries, [{"text": "已签到", "box": [314, 637, 54, 20]}], allow_unlabeled_fallback=False)
        )

        # All 7 columns claimed -> suggests scrolling left to inspect day 8+
        status_seven_claimed = [{"text": "已签到", "box": [314 + i * 133, 637, 54, 20]} for i in range(7)]
        self.assertTrue(should_scroll_ribbon_checkin_right(day_entries, status_seven_claimed))

        # Generic button excludes sidebar and top '前往招募'
        self.assertIsNone(
            find_generic_checkin_claim_point(
                [
                    {"text": "前往招募", "box": [260, 140, 69, 25]},
                    {"text": "签到", "box": [100, 300, 60, 24]},
                    {"text": "已签到", "box": [400, 600, 60, 24]},
                ]
            )
        )
        self.assertEqual(
            find_generic_checkin_claim_point([{"text": "点击签到", "box": [600, 580, 90, 30]}]),
            (645, 595),
        )

    def test_universal_event_checkin_scans_multiple_cards_in_single_visit(self) -> None:
        with _real_maa_resource() as Resource:
            if Resource is None:
                self.skipTest("maafw is not installed")
            import agent.daily_routine_action as dra

            img_hub = np.full((720, 1280, 3), 15, dtype=np.uint8)
            img_rib_before = np.full((720, 1280, 3), 25, dtype=np.uint8)
            img_rib_after = np.full((720, 1280, 3), 40, dtype=np.uint8)
            state = {"card": "none", "claimed_rib": False}
            tapped: list[tuple[str, tuple[int, int]]] = []

            def fake_screencap(_ctx):
                if state["card"] == "ribbon":
                    return img_rib_after if state["claimed_rib"] else img_rib_before
                return img_hub

            def fake_tap(_ctx, name: str, pt: tuple[int, int]) -> bool:
                tapped.append((name, pt))
                if name == "DailyPrepEventCheckinStep_CheckinSelectCard0":
                    state["card"] = "qicheng"
                elif name == "DailyPrepEventCheckinStep_CheckinSelectCard1":
                    state["card"] = "ribbon"
                elif "RibTap" in name:
                    state["claimed_rib"] = True
                return True

            def fake_ocr(_ctx, _img, name: str, _roi):
                if "Sidebar" in name:
                    return [
                        {"text": "▼限时活动", "box": [114, 83, 115, 28]},
                        {"text": "启程签到", "box": [30, 175, 60, 18]},
                        {"text": "开启箱庭签到", "box": [25, 249, 97, 23]},
                        {"text": "常规活动", "box": [142, 565, 85, 25]},
                    ]
                if state["card"] == "qicheng":
                    if "HdrReady" in name:
                        return [{"text": "启程签到", "box": [814, 94, 252, 58]}]
                    if "CardsReady" in name:
                        return [{"text": "21 DAY", "box": [649, 189, 70, 57]}]
                if state["card"] == "ribbon":
                    if "RibDay" in name or "RibAfterDay" in name:
                        return [
                            {"text": "DAY", "box": [299, 340, 77, 34]},
                            {"text": "DAY", "box": [432, 337, 77, 39]},
                        ]
                    if "RibStat" in name or "RibAfterStat" in name:
                        if state["claimed_rib"]:
                            return [
                                {"text": "已签到", "box": [314, 637, 54, 20]},
                                {"text": "已签到", "box": [436, 635, 73, 23]},
                            ]
                        return [
                            {"text": "不可补签", "box": [314, 637, 54, 20]},
                            {"text": "可签到", "box": [436, 635, 73, 23]},
                        ]
                return []

            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
            argv = SimpleNamespace(node_name="DailyPrepEventCheckinStep", custom_action_param={})
            action = dra.DailyRoutineEventCheckinAction()
            with (
                patch.object(dra, "open_activity_hub", return_value=True) as hub_mock,
                patch.object(dra, "safe_screencap", side_effect=fake_screencap),
                patch.object(dra, "_ocr_roi", side_effect=fake_ocr),
                patch.object(dra, "_tap_point", side_effect=fake_tap),
                patch.object(dra, "_swipe_points", return_value=True),
                patch.object(dra, "sleep_with_stop", return_value=True),
                patch.object(dra, "_dismiss_reward_popup_if_present", return_value=True),
                patch.object(dra, "_return_to_lobby", return_value=True) as ret_mock,
            ):
                res = action.run(ctx, argv)

            self.assertTrue(getattr(res, "success", True))
            hub_mock.assert_called_once()
            self.assertIn(("DailyPrepEventCheckinStep_CheckinSelectCard0", (108, 166)), tapped)
            self.assertIn(("DailyPrepEventCheckinStep_CheckinSelectCard1", (108, 242)), tapped)
            self.assertIn(("DailyPrepEventCheckinStep_CheckinCard1RibTap0", (472, 645)), tapped)
            ret_mock.assert_called_once_with(
                ctx,
                "DailyPrepEventCheckinStep_CheckinDone",
                dismiss_point=REWARD_POPUP_TOP_SAFE_POINT,
            )


if __name__ == "__main__":
    unittest.main()
