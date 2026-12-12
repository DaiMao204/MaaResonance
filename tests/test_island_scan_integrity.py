"""Regression tests for the observable effects of the island scan entry point."""
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from tests.offline_agent import offline_agent_import

from maa_resonance.logic.planning import (
    AccountSnapshot,
    IslandSnapshot,
    format_island_plan_markdown,
    format_island_report_html,
    parse_drawer_wallet,
    plan_island,
    resolve_island_runtime_config,
)
from maa_resonance.logic.planning.island_scanner import (
    evaluate_island_expand_safe,
    island_invest_confirm_point,
    parse_island_expand_modal,
    parse_island_invest_cards,
    parse_island_main_hud,
    parse_island_ops_invest,
    parse_island_ops_overview,
    parse_island_report_overview,
)
try:
    with offline_agent_import():
        from agent import island_plan_action as action
except ModuleNotFoundError as error:
    if error.name != "maa":
        raise
    action = None


def entry(text, x=0, y=0):
    return {"text": text, "center_x": x, "center_y": y}


class IslandObservations(unittest.TestCase):
    def test_unknown_scopes_and_empty_selections_enable_nothing(self):
        for params in (
            {"auto_scope": None},
            {"auto_scope": ""},
            {"auto_scope": "discontinued", "mod_pick_auto_invest": True},
            {"auto_scope": "custom"},
            {"auto_scope": "custom", "enabled_modules": []},
            {"auto_scope": "custom", "modules_ui_configured": True},
            {"auto_scope": "custom", "mod_pick_auto_invest": False, "enabled_modules": ["auto_invest"]},
        ):
            self.assertFalse(resolve_island_runtime_config(params).enabled_modules, params)
        default = resolve_island_runtime_config({"exec_mode": "execute_safe_auto"})
        self.assertTrue(default.is_enabled("claim_revenue"))
        self.assertFalse(default.is_enabled("auto_expand"))

    def test_missing_values_and_actual_zero(self):
        self.assertEqual(parse_island_main_hud([], [], []), {})
        self.assertEqual(parse_island_report_overview([], [], []), {"scores": {}})
        self.assertEqual(parse_island_ops_invest([], []), {})
        self.assertEqual(parse_island_ops_overview([], [], []), {})
        parsed = parse_island_report_overview([], [entry("0", 775, 236)], [entry("0/200", 990, 420)])
        self.assertEqual(parsed, {"scores": {"娱乐": 0}, "stability_current": 0, "stability_max": 200})
        wallet = parse_drawer_wallet([entry("资产", 97, 220), entry("15.2M", 250, 220), entry("0", 450, 220)])
        self.assertEqual(wallet, {"coins": 15_200_000, "huashi": 0})

    def test_unknown_count_does_not_recommend_island_two(self):
        report = plan_island(AccountSnapshot(island=IslandSnapshot(unlocked_islands=1, cabin_level=6)))
        self.assertEqual(report.stage, "unverified")
        self.assertIsNone(report.unlocked_islands)
        self.assertIn("岛数待核实", format_island_report_html(report))
        self.assertIn("岛数待核实", format_island_plan_markdown(report))
        self.assertFalse(any("解锁第" in step.title for step in report.construction_milestones))
        self.assertEqual(parse_island_main_hud([entry("已解锁6/6")], [], [])["unlocked_islands"], 6)
        self.assertNotIn("unlocked_islands", parse_island_main_hud([entry("海岛LV6")], [], []))
        modal = parse_island_expand_modal([entry("海岛扩建"), entry("是否确认解锁05号岛?")], [])
        self.assertEqual(modal["unlocked_islands"], 4)

    def test_expansion_respects_both_observed_balances(self):
        modal = {"is_expand_modal": True, "required_level": 6, "cost_coins": 600_000,
                 "cost_tickets": 6000, "have_coins": 15_200_000, "have_tickets": 20_000,
                 "confirm_point": (989, 526)}
        def safe(coins, tickets):
            return evaluate_island_expand_safe(modal, current_level=14, live_coins=coins,
                                              live_tickets=tickets, reserve_coins=15_000_000)[0]
        self.assertFalse(safe(20_000_000, 20_000))
        modal["have_coins"] = 20_000_000
        self.assertFalse(safe(15_200_000, 20_000))
        self.assertFalse(safe(None, 0))
        self.assertTrue(safe(None, None))
        modal["have_coins"] = 0
        self.assertFalse(safe(20_000_000, None))

    def test_investment_price_and_currency_agreement(self):
        description = entry("投资120000铁盟币 获得20票价奖励", 1152, 395)
        for entries in ([description, entry("12000", 1152, 650)], [description]):
            card = parse_island_invest_cards(entries)[0]
            self.assertEqual(card["cost_coins"], 0)
            self.assertIsNone(card["tap_point"])
        button = entry("确定", 850, 520)
        for text in ("确认投资?", "消耗12000铁盟币", "消耗120000桦石", "消耗120000铁盟币并使用5桦石"):
            self.assertIsNone(island_invest_confirm_point([entry(text), button], 120_000))
        self.assertEqual(island_invest_confirm_point([entry("消耗120,000铁盟币"), button], 120_000), (850, 520))


@unittest.skipIf(action is None, "requires MaaFramework")
class IslandActionIntegrity(unittest.TestCase):
    def test_live_maa_ocr_results_keep_optional_confidence_for_battle_cost(self):
        from maa.define import OCRResult, Rect
        from maa_resonance.logic.planning.island_scanner import is_free_island_formation_entries

        for text, score, allowed in (("-0", .99, True), ("-0", .54, False), ("-20", .54, False)):
            with self.subTest(text=text, score=score):
                result = OCRResult(Rect(1200, 428, 28, 17), score, text)
                detail = SimpleNamespace(all_results=[result], filtered_results=[result], best_result=result)
                context = SimpleNamespace(run_recognition=lambda *args: detail)
                roi = action.ISLAND_FORMATION_COST_ROI
                legacy = action.ocr_roi(context, object(), "Default", roi)
                self.assertNotIn("score", legacy[0])
                cost = action.ocr_roi(context, object(), "Cost", roi, include_score=True)
                self.assertEqual(len(cost), 1)
                self.assertEqual(cost[0]["score"], score)
                self.assertEqual(is_free_island_formation_entries([entry("开始作战")], cost), allowed)

    def test_monster_requires_readable_free_quote_and_victory(self):
        cases = [
            ([], True, [], False, False),
            ([{"text": "-20", "score": .54}], True, [], False, False),
            ([{"text": "-0", "score": .74}], True, [], False, False),
            ([{"text": "-0"}], True, [], False, False),
            ([{"text": "-0", "score": .99}, {"text": "-20", "score": .54}], True, [], False, False),
            ([{"text": "-0", "score": .99}], False, [], True, False),
            ([{"text": "-0", "score": .99}], True, ["主页"], True, False),
            ([{"text": "-0", "score": .99}], True, ["作战失败"], True, False),
            ([{"text": "-0", "score": .99}], True, ["作战胜利", "主页"], True, True),
        ]
        for cost, autoplay, settlement, start, won in cases:
            frames = iter(["编队"] * (1 if start else 3) + settlement)

            def read(_context, frame, node, _roi, *, include_score=False):
                if "FormBtn" in node:
                    return [entry("开始作战")]
                if "FormCost" in node:
                    self.assertTrue(include_score)
                    return cost
                return [entry(frame)] if "SettleCenter" in node else []

            with (
                self.subTest(cost=cost, autoplay=autoplay, settlement=settlement),
                patch.object(action, "safe_screencap", side_effect=lambda _: next(frames)),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "ocr_roi", side_effect=read),
                patch.object(action, "_is_on_island_main", side_effect=lambda _, frame, __: frame == "主页"),
                patch.object(action, "tap_point", return_value=True) as tap,
                patch.object(action.BattleAutoplayLoopAction, "run", return_value=autoplay) as battle,
            ):
                self.assertEqual(action._run_zero_cost_monster_battle(None, "T")[0], won)
                self.assertEqual(any(c.args[1] == "TStartBattle" for c in tap.call_args_list), start)
                self.assertEqual(battle.called, start)

    def test_friend_like_counts_only_confirmed_new_like(self):
        cfg = resolve_island_runtime_config({
            "auto_scope": "custom", "enabled_modules": ["friend_like"],
            "max_friend_clean_count": 0, "max_friend_visits": 1,
        })
        for before, after, tapped, count in (
            ("已点赞", "已点赞", False, 0), ("", "", False, 0),
            ("点赞", "点赞", True, 0), ("点赞", "", True, 0), ("点赞", "已点赞", True, 1),
        ):
            def read(_context, _frame, node, _roi):
                if "Bot" in node:
                    return [entry(after if "AfterLike" in node else before, 860, 664)]
                return []

            state = action._IslandExecState()
            with (
                self.subTest(before=before, after=after),
                patch.object(action, "_open_friends_drawer_and_visit_first", return_value=True),
                patch.object(action, "_is_on_friend_island", return_value=True),
                patch.object(action, "_ensure_on_island_main", return_value=True),
                patch.object(action, "is_stopping", return_value=False),
                patch.object(action, "safe_screencap", return_value=object()),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "ocr_roi", side_effect=read),
                patch.object(action, "tap_point", return_value=True) as tap,
            ):
                action._exec_friends_social_routine(None, "T", runtime_cfg=cfg, state=state)
                self.assertEqual(tap.called, tapped)
                self.assertEqual(state.friend_likes_sent, count)

    def test_explicit_action_params_override_pipeline_defaults(self):
        from types import SimpleNamespace
        context = SimpleNamespace(get_node_data=lambda _: {"attach": {"auto_scope": "daily_fast"}})
        argv = SimpleNamespace(custom_action_param={"auto_scope": "custom", "enabled_modules": []})
        self.assertFalse(resolve_island_runtime_config(action._resolve_plan_params(context, argv)).enabled_modules)

    def test_public_entry_returns_failure_without_loading_an_account(self):
        for started_on_island in (True, False):
            with (
                self.subTest(started_on_island=started_on_island),
                patch.object(action, "_resolve_plan_params", return_value={"exec_mode": "plan_only"}),
                patch.object(action, "safe_screencap", return_value=object()),
                patch.object(action, "_is_on_island_main", return_value=started_on_island),
                patch.object(action, "_navigate_lobby_to_island", return_value=(False, "unknown", {}, "drawer_uid_unreadable")) as nav,
                patch.object(action, "load_merged_module_snapshot") as load,
                patch.object(action, "save_account_snapshot_sections") as save,
            ):
                self.assertFalse(action.IslandPlanScanAction().run(None, None).success)
                nav.assert_called_once()
                load.assert_not_called()
                save.assert_not_called()
        pipeline = Path(__file__).resolve().parents[1] / "assets/resource/base/pipeline/daily/island_plan.json"
        self.assertFalse(json.loads(pipeline.read_text(encoding="utf-8"))["IslandPlanStart"].get("on_error"))

    def test_unreadable_live_uid_prevents_activity_navigation(self):
        with (
            patch.object(action, "return_to_lobby", return_value=True),
            patch.object(action, "open_drawer", return_value=(object(), [])),
            patch.object(action, "read_drawer_uid", return_value=""),
            patch.object(action, "tap_point", return_value=True),
            patch.object(action, "sleep_with_stop", return_value=True),
            patch.object(action, "open_activity_hub") as open_hub,
        ):
            ok, _, _, reason = action._navigate_lobby_to_island(None, "T")
            self.assertFalse(ok)
            self.assertEqual(reason, "drawer_uid_unreadable")
            open_hub.assert_not_called()

    def test_plan_only_merges_partial_scores_and_keeps_cached_wallet_read_only(self):
        uid = "8820083699"
        with TemporaryDirectory() as dirname, ExitStack() as scope:
            root = Path(dirname)
            scope.enter_context(patch.object(action, "ROOT_PATH", root))
            state_path = action._island_state_path_for_uid(uid)
            scores = dict.fromkeys(("娱乐", "绿植", "宠物", "水族", "美食", "医疗"), 15_000)
            scores["舒适"] = 30_000
            action.save_account_snapshot_sections(state_path, uid=uid, island={
                "scores": scores, "stability_current": 199, "stability_max": 200, "shell_coins": 91, "material_tickets": 73_000,
                "share_ratio_pct": 14.5, "tax_rate_pct": 0, "unlocked_islands": 1,
            }, wallet={"coins": 20_000_000, "huashi": 3})
            for name, value in {
                "_resolve_plan_params": {"exec_mode": "plan_only", "auto_open_report": False, "diag_export_mode": "off"},
                "safe_screencap": object(), "_is_on_island_main": True, "is_stopping": False,
                "_navigate_lobby_to_island": (True, uid, {"huashi": 0}, "ok"),
                "_ensure_on_island_main": True, "ocr_roi": [],
                "_scan_report_modal": parse_island_report_overview([], [entry("0", 775, 236)], []),
                "_scan_and_maybe_claim_ops": ({}, {}), "_scan_and_maybe_collect_trash": {},
                "_scan_exchange_shop_readonly": {},
            }.items():
                scope.enter_context(patch.object(action, name, return_value=value))
            expand = scope.enter_context(patch.object(action, "_scan_and_maybe_expand_island",
                                                       return_value={"unlocked_islands": 4}))
            self.assertTrue(action.IslandPlanScanAction().run(None, None).success)
            self.assertIsNone(expand.call_args.kwargs["live_coins"])
            self.assertIsNone(expand.call_args.kwargs["live_tickets"])
            self.assertFalse(expand.call_args.kwargs["allow_execute"])
            stored = action.load_merged_module_snapshot(state_path, expected_uid=uid)
            self.assertEqual(stored.wallet.coins, 20_000_000)
            self.assertEqual(stored.wallet.huashi, 0)
            self.assertEqual(stored.island.scores, {**scores, "娱乐": 0})
            self.assertEqual(stored.island.stability_current, 199)
            self.assertEqual(stored.island.share_ratio_pct, 14.5)
            self.assertTrue(stored.island.unlocked_islands_verified)
            self.assertEqual(stored.island.unlocked_islands, 4)
            report = json.loads((state_path.parent / f"latest_island_report_{uid}.json").read_text(encoding="utf-8"))
            self.assertIsNone(report["run_receipt"]["coins_after"])
            self.assertEqual((stored.island.material_tickets, stored.island.shell_coins), (73_000, 91))
            for key in ("tickets_before", "tickets_after", "shells_before", "shells_after"):
                self.assertIsNone(report["run_receipt"][key])
            for ext in ("md", "html"):
                rendered = (state_path.parent / f"latest_island_report_{uid}.{ext}").read_text(encoding="utf-8")
                self.assertIn("资材券 未读 · 贝币 未读", rendered)

            with patch.object(action, "parse_island_main_hud", return_value={"material_tickets": 0, "shell_coins": 37}):
                self.assertTrue(action.IslandPlanScanAction().run(None, None).success)
            report = json.loads((state_path.parent / f"latest_island_report_{uid}.json").read_text(encoding="utf-8"))
            self.assertEqual([report["run_receipt"][key] for key in (
                "tickets_before", "tickets_after", "shells_before", "shells_after",
            )], [0, 0, 37, 37])

    def test_expansion_records_only_the_verified_ticket_deduction(self):
        frame = object()
        modal = [entry("海岛扩建"), entry("是否确认解锁02号岛?"), entry("46M/600K", 510, 350),
                 entry("70K/6K", 770, 350), entry("需求：海岛LV6")]
        buttons = [entry("取消", 320, 545), entry("确认", 960, 545)]
        for after_frame, after_tickets, expected in ((None, [], 0), (frame, [], 0),
                (frame, [entry("70000")], 0), (frame, [entry("64000")], 1)):
            def observe(_, image, name, roi):
                if name.endswith("ExpModal"):
                    return modal
                if name.endswith("ExpBtns"):
                    return buttons
                return after_tickets if name.endswith("ExpAfterTickets") else []

            state = action._IslandExecState()
            with (
                self.subTest(frame=after_frame, tickets=after_tickets),
                patch.object(action, "poll_screen", return_value=(frame, True, False)),
                patch.object(action, "safe_screencap", return_value=after_frame),
                patch.object(action, "_is_on_island_main", return_value=True),
                patch.object(action, "_ensure_on_island_main", return_value=True),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "dismiss_reward_popup_if_present"),
                patch.object(action, "tap_point", return_value=True),
                patch.object(action, "ocr_roi", side_effect=observe),
            ):
                action._scan_and_maybe_expand_island(None, "T", allow_execute=True, current_level=14,
                    live_coins=None, live_tickets=70_000, reserve_coins=15_000_000, state=state)
                self.assertEqual(state.islands_expanded, expected)
                self.assertEqual(state.expand_spent_coins, 600_000 * expected)
                self.assertEqual(state.expand_spent_tickets, 6000 * expected)

    def test_unknown_screen_sends_no_back_but_known_subpages_can_return(self):
        for visible, should_return in (({}, False), ({"Trash": "海岛垃圾产出总览"}, True),
                ({"Tabs": "营收概览", "Metrics": "当前分成比例"}, True),
                ({"Tabs": "投资", "Invest": "已投资金额"}, True),
                ({"Exchange": "海岛兑换处"}, True), ({"Todo": "海岛管理局"}, True)):
            tapped = []

            def observe(_, frame, name, roi):
                return [entry(value) for key, value in visible.items() if name.endswith(key)]

            with (
                self.subTest(visible=visible),
                patch.object(action, "is_stopping", return_value=False),
                patch.object(action, "safe_screencap", return_value=object()),
                patch.object(action, "_is_on_island_main", side_effect=lambda *args: bool(tapped)),
                patch.object(action, "dismiss_reward_popup_if_present", return_value=True),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "ocr_roi", side_effect=observe),
                patch.object(action, "tap_point", side_effect=lambda _, key, pt: tapped.append(pt) or True),
            ):
                self.assertEqual(action._ensure_on_island_main(None, "Scan"), should_return)
                self.assertEqual(tapped, [action.ISLAND_BACK_POINT] if should_return else [])

    def test_read_only_cleanup_will_not_open_card_packs(self):
        with (
            patch.object(action, "is_stopping", return_value=False),
            patch.object(action, "safe_screencap", return_value=object()),
            patch.object(action, "_is_on_island_main", return_value=False),
            patch.object(action, "ocr_roi", return_value=[entry("请用手指滑动屏幕")]),
            patch.object(action, "swipe_points") as swipe,
            patch.object(action, "tap_point") as tap,
        ):
            self.assertFalse(action._ensure_on_island_main(None, "Plan"))
            swipe.assert_not_called()
            tap.assert_not_called()

    def test_claim_requires_an_observed_decrease(self):
        for after, expected in (([], 0), ([entry("当前收益1000000")], 0), ([entry("当前收益0")], 1_000_000)):
            def observe(_, frame, name, roi):
                if "OpsFooter" in name:
                    return [entry("当前收益1000000")]
                return after if "OpsAfterFoot" in name else []

            state = action._IslandExecState()
            with (
                self.subTest(after=after),
                patch.object(action, "poll_screen", return_value=(object(), True, False)),
                patch.object(action, "safe_screencap", return_value=object()),
                patch.object(action, "tap_point", side_effect=lambda _, name, pt: "InvestTab" not in name),
                patch.object(action, "ocr_roi", side_effect=observe),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "dismiss_reward_popup_if_present"),
                patch.object(action, "_ensure_on_island_main", return_value=True),
            ):
                action._scan_and_maybe_claim_ops(None, "T", claim_revenue=True, state=state)
                self.assertEqual(state.revenue_claimed_coins, expected)
                self.assertEqual(bool(state.executed), bool(expected))

    def test_does_not_pay_conflicting_confirm_or_book_blank_ocr(self):
        card = parse_island_invest_cards([entry("投资120000铁盟币 获得20票价奖励", 1152, 395),
                                         entry("120000", 1152, 650)])[0]
        for modal in ([entry("消耗12000铁盟币"), entry("确定", 850, 520)], []):
            state = action._IslandExecState()
            with (
                self.subTest(modal=modal),
                patch.object(action, "is_stopping", return_value=False),
                patch.object(action, "safe_screencap", return_value=object()),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "dismiss_reward_popup_if_present"),
                patch.object(action, "tap_point", return_value=True) as tap,
                patch.object(action, "ocr_roi", side_effect=lambda c, f, n, r: modal if "InvConf" in n else []),
            ):
                action._maybe_exec_island_invest(None, "T", ops_data={"ticket_price": 500},
                    invest_data={"invest_remaining": 1, "invested_total": 0, "cards": [card], "live_coins": 20_000_000},
                    reserve_coins=15_000_000, state=state)
                self.assertEqual([call.args[1] for call in tap.call_args_list], ["TExecInv0"])
                self.assertEqual(state.invest_spent_coins, 0)
                self.assertEqual(state.investment_balance_unread, not bool(modal))

    def test_zero_tax_or_missing_live_balance_never_starts_investment(self):
        card = {"kind": "tax_reduce", "benefit_value": 1, "cost_coins": 120000, "tap_point": (1130, 650)}
        for coins, tax in ((20_000_000, 0), (None, 5)):
            state = action._IslandExecState(revenue_claimed_coins=2_000_000)
            with (
                self.subTest(coins=coins, tax=tax),
                patch.object(action, "is_stopping", return_value=False),
                patch.object(action, "tap_point") as tap,
            ):
                action._maybe_exec_island_invest(None, "T", ops_data={"tax_rate_pct": tax},
                    invest_data={"invest_remaining": 1, "cards": [card], "live_coins": coins},
                    reserve_coins=15_000_000, state=state)
                tap.assert_not_called()
                self.assertEqual(state.invest_spent_coins, 0)

    def test_clean_one_caps_attempts_when_three_friends_have_unreadable_results(self):
        def observe(_, frame, name, roi):
            if "AfterDash" in name:
                return []
            if "Dash" in name:
                return [entry("5/5", 900, 80), entry("3/3", 1100, 80)]
            return [entry("好友" + name[-1], 120, 680)] if "Info" in name else []

        state = action._IslandExecState()
        cfg = resolve_island_runtime_config({"exec_mode": "execute_safe_auto", "auto_scope": "daily_fast",
                                             "max_friend_clean_count": 1, "max_friend_visits": 3})
        with (
            patch.object(action, "_open_friends_drawer_and_visit_first", return_value=True),
            patch.object(action, "_is_on_friend_island", return_value=True),
            patch.object(action, "_ensure_on_island_main", return_value=True),
            patch.object(action, "is_stopping", return_value=False),
            patch.object(action, "sleep_with_stop", return_value=True),
            patch.object(action, "safe_screencap", return_value=object()),
            patch.object(action, "dismiss_reward_popup_if_present"),
            patch.object(action, "tap_point", return_value=True) as tap,
            patch.object(action, "ocr_roi", side_effect=observe),
        ):
            action._exec_friends_social_routine(None, "Friend", runtime_cfg=cfg, state=state)
            self.assertEqual(sum("Clean" in call.args[1] for call in tap.call_args_list), 1)
            self.assertEqual(state.friend_trash_cleaned, 0)
            self.assertEqual(state.friend_clean_attempts, 1)
