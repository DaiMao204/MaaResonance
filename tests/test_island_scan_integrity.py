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
        for text in ("消耗12,0000铁盟币", "铁盟币：120，00", "消耗12.0.0K铁盟币"):
            self.assertIsNone(island_invest_confirm_point([entry(text), button], 120_000))
        self.assertEqual(island_invest_confirm_point([entry("铁盟币：120，000"), button], 120_000), (850, 520))

    def test_payments_distinguish_punctuation_from_conflicting_prices(self):
        button = entry("确定", 850, 520)
        for text in ("消耗120000铁盟币，确认投资吗？", "确认投资，120,000铁盟币",
                     "确定投资，120，000铁盟币。", "消耗铁盟币：120,000，是否继续？"):
            with self.subTest(text=text):
                self.assertEqual(island_invest_confirm_point([entry(text), button], 120_000), (850, 520))
        quote = entry("消耗120,000铁盟币", 550, 320)
        conflict = dict(entry("投资600000铁盟币", 710, 395), score=.10)
        self.assertIsNone(island_invest_confirm_point([quote, conflict, button], 120_000))
        self.assertIsNone(island_invest_confirm_point([conflict, button], 600_000))
        self.assertEqual(island_invest_confirm_point([quote, dict(quote, score=.1), button], 120_000), (850, 520))
        for fragments in (("消耗6", "120000铁盟币"), ("铁盟币：120000", ",000"),
                          ("消耗60", "0000铁盟", "币"), ("消耗6O120000铁盟币",)):
            self.assertIsNone(island_invest_confirm_point([*(entry(s) for s in fragments), button], 120_000))

    def test_low_scores_and_conflicting_operating_metrics(self):
        for text, x, field in (("500", 990, "ticket_price"), ("2%", 760, "share_ratio_pct"),
                               ("5%", 1180, "tax_rate_pct")):
            with self.subTest(field=field):
                metric = entry(text, x, 230)
                self.assertNotIn(field, parse_island_ops_overview([], [dict(metric, score=.1)], []))
                self.assertIn(field, parse_island_ops_overview([], [dict(metric, score=.99)], []))
                conflict = dict(entry("2,000" if x == 990 else "35%", x, 230), score=.1)
                self.assertNotIn(field, parse_island_ops_overview([], [metric, conflict], []))

    def test_split_ticket_price_never_authorizes_investment_from_the_suffix(self):
        for left, right, expected in (("2,", "500", 2500), ("2，", "000", 2000), ("1", "，500", 1500)):
            for score in (.98, .1, None):
                with self.subTest(left=left, right=right, score=score):
                    ticket = [entry(right, 999, 230), dict(entry(left, 965, 231), score=score)]
                    ops = parse_island_ops_overview([], ticket, [])
                    self.assertEqual(ops.get("ticket_price"), expected if score == .98 else None)

    def test_interleaved_ocr_cannot_hide_a_conflicting_price_on_another_row(self):
        low = dict(entry("消耗600000", 600, 320), score=.1)
        good = entry("投资120000铁盟币", 710, 395)
        currency = entry("铁盟币", 660, 319)
        for fragments in ([low, good, currency], [currency, good, low]):
            self.assertIsNone(island_invest_confirm_point([*fragments, entry("确认", 850, 530)], 120_000))
        card = parse_island_invest_cards([
            dict(entry("投资600000", 1100, 395), score=.1),
            entry("获得20票价奖励", 1150, 432), entry("铁盟币", 1160, 395), entry("120000", 1162, 649),
        ])[0]
        self.assertIsNone(card["tap_point"])
        self.assertEqual(card["cost_coins"], 0)

    def test_fullwidth_grouping_survives_accounting(self):
        for separator in (",", "，"):
            value = f"120{separator}000"
            self.assertEqual(parse_island_main_hud([], [], [], ticket_entries=[
                entry("资材券：" + value)])["material_tickets"], 120_000)
            self.assertEqual(parse_island_main_hud([], [entry("今日收益" + value)], [])["today_revenue_coins"], 120_000)
            for text in ("当前收益" + value, "税后分成）" + value, "当前收益：" + value):
                self.assertEqual(parse_island_ops_overview([], [], [entry(text)])["pending_revenue_coins"], 120_000)
        self.assertNotIn("pending_revenue_coins", parse_island_ops_overview([], [], [entry("当前收益120，00")]))

    def test_expansion_never_uses_a_partial_or_conflicting_quote(self):
        header = [entry("海岛扩建"), entry("是否确认解锁02号岛?"), entry("需求：海岛LV6")]
        buttons = [entry("确认", 960, 545)]
        for text in ("15.2M/600K", "15.2M/600,000", "15,200,000/600,000", "15，200，000/600，000"):
            modal = parse_island_expand_modal(header + [entry(text, 510), entry("70,000/6,000", 770)], buttons)
            self.assertEqual((modal["have_coins"], modal["cost_coins"]), (15_200_000, 600_000), text)
            self.assertEqual((modal["have_tickets"], modal["cost_tickets"]), (70_000, 6000), text)
            self.assertFalse(evaluate_island_expand_safe(
                modal, current_level=14, live_coins=None, live_tickets=None, reserve_coins=15_000_000,
            )[0], text)
        for quotes in ([entry("16M/600,00", 510)], [entry("16M/600.0.0", 510)], [entry("16M/60O,000", 510)],
                       [entry("16M/600K", 510), entry("16M/600", 510)], [entry("16M/600,000/100", 510)]):
            modal = parse_island_expand_modal(header + quotes + [entry("70K/6K", 770)], buttons)
            self.assertFalse(evaluate_island_expand_safe(
                modal, current_level=14, live_coins=None, live_tickets=None, reserve_coins=15_000_000,
            )[0], quotes)


@unittest.skipIf(action is None, "requires MaaFramework")
class IslandActionIntegrity(unittest.TestCase):
    def test_investment_requires_trusted_ocr_before_click_and_on_each_receipt(self):
        from maa.define import OCRResult, Rect

        def replay(bad_node, score, extra=()):
            def recognize(name, frame, overrides):
                def row(txt, x, y):
                    confidence = score if name == bad_node and not extra else .98
                    return OCRResult(Rect(x - 10, y - 10, 20, 20), confidence, txt)

                if "Cards" in name:
                    rows = [row("投资120,000铁盟币 获得20票价奖励", 1152, 395), row("120，000", 1162, 649)]
                elif name.startswith("InvConf"):
                    rows = [row("消耗120,000铁盟币", 530, 340), row("确定", 850, 520)]
                else:
                    values = {
                        "OpsMetrics": "500", "InvRem": "剩余投资次数2", "InvCoins": "20,000,000",
                        "InvAfterCoins0": "19,880,000", "InvAfterRem0": "剩余投资次数1",
                        "InvAfterCoins1": "19,760,000", "InvAfterRem1": "剩余投资次数0",
                    }
                    rows = [row(values[name], 990, 230)] if name in values else []
                if extra and name == bad_node:
                    rows.extend(OCRResult(Rect(x - 10, y - 10, 20, 20), score, t) for t, x, y in extra)
                # Real recognition details may retain rejected candidates in all_results.
                filtered = [e for e in rows if (e.score or 0) >= 0.5]
                return SimpleNamespace(all_results=rows, filtered_results=filtered, hit=bool(filtered),
                                       best_result=filtered[0] if filtered else None)

            state = action._IslandExecState()
            with (
                patch.object(action, "is_stopping", return_value=False),
                patch.object(action, "safe_screencap", return_value=object()),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "poll_screen", return_value=(object(), True, False)),
                patch.object(action, "_ensure_on_island_main", return_value=True),
                patch.object(action, "dismiss_reward_popup_if_present"),
                patch.object(action, "tap_point", return_value=True) as tap,
            ):
                action._scan_and_maybe_claim_ops(SimpleNamespace(run_recognition=recognize), "",
                    claim_revenue=False, auto_invest=True, reserve_coins=15_000_000, state=state)
                calls = [c.args[1] for c in tap.call_args_list]
                return (sum(n.startswith("ExecInv") for n in calls),
                        sum(n.startswith("InvConfirm") for n in calls), state.invest_spent_coins)

        self.assertEqual(replay(None, .98), (2, 2, 240_000))
        for node, x, expected in (("InvCards", 1152, (0, 0, 0)), ("InvConf0", 630, (1, 0, 0))):
            for extra in ((("投资600000铁盟币", x, 396),), (("石", x + 30, 442), ("另需5桦", x, 440))):
                for score in (.1, .98):
                    with self.subTest(node=node, extra=extra, score=score):
                        self.assertEqual(replay(node, score, extra), expected)
        self.assertEqual(replay("InvCards", .1, (("600000", 1152, 650),)), (0, 0, 0))
        for node, expected in (
            ("OpsMetrics", (0, 0, 0)),
            ("InvCoins", (0, 0, 0)), ("InvCards", (0, 0, 0)), ("InvRem", (0, 0, 0)),
            ("InvConf0", (1, 0, 0)), ("InvAfterCoins0", (1, 1, 0)),
            ("InvAfterRem0", (1, 1, 0)), ("InvAfterCards0", (1, 1, 120_000)),
        ):
            for score in (.1, None):
                with self.subTest(node=node, score=score):
                    self.assertEqual(replay(node, score), expected)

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
        for started_on_island, result in (
            (True, (False, "unknown", {}, "drawer_uid_unreadable")),
            (False, (False, "unknown", {}, "drawer_uid_unreadable")),
            (True, (True, "12O456789", {}, "ok")),
        ):
            with (
                self.subTest(started_on_island=started_on_island, result=result),
                patch.object(action, "_resolve_plan_params", return_value={"exec_mode": "plan_only"}),
                patch.object(action, "safe_screencap", return_value=object()),
                patch.object(action, "_is_on_island_main", return_value=started_on_island),
                patch.object(action, "_navigate_lobby_to_island", return_value=result) as nav,
                patch.object(action, "_return_to_lobby_from_island") as finish,
                patch.object(action, "load_merged_module_snapshot") as load,
                patch.object(action, "save_account_snapshot_sections") as save,
            ):
                self.assertFalse(action.IslandPlanScanAction().run(None, None).success)
                nav.assert_called_once()
                finish.assert_not_called()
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
            finish = scope.enter_context(patch.object(action, "_return_to_lobby_from_island", return_value=True))
            self.assertTrue(action.IslandPlanScanAction().run(None, None).success)
            finish.assert_called_once_with(None, "IslandPlanFinishLobby")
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
                (frame, [entry("70000")], 0), (frame, [entry("64000")], 1),
                (frame, [entry("64,000")], 1), (frame, [entry("64，000")], 1),
                (frame, [entry("，000", 924, 74), entry("64", 878, 75)], 1),
                (frame, [entry("64,", 878, 74), entry("000", 924, 74)], 1),
                (frame, [entry("64", 878, 74), entry("000", 924, 74)], 0),
                (frame, [entry("64，00")], 0)):
            def observe(_, image, name, roi, *, include_score=False):
                if name.endswith("ExpModal"):
                    return [dict(e, score=.98) for e in modal]
                if name.endswith("ExpBtns"):
                    return [dict(e, score=.98) for e in buttons]
                return [dict(e, score=.98) for e in after_tickets] if name.endswith("ExpAfterTickets") else []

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

    def test_expansion_cancel_on_low_reserve_or_weak_quote(self):
        for value, score, authorized, fragment in (
            ("15.2M/600,000", .98, False, ""), ("15.2M/600，000", .98, False, ""),
            ("16M/600,00", .98, False, ""), ("16M/600K", .1, False, ""),
            ("16M/600K", None, False, ""), ("16M/600，000", .98, True, ""),
            ("15.2M/600", .98, False, ",000"), ("15.2M/600", .98, False, "，000"),
            ("15.2M/600", .98, False, "K"), ("15.2M/60", .98, False, "0000"),
        ):
            def read(_, image, name, roi, *, include_score=False):
                if name == "ExpModal":
                    return [entry("海岛扩建"), entry("是否确认解锁02号岛?"), entry("需求：海岛LV6"),
                            dict(entry(value, 510, 350), score=score), dict(entry("70K/6K", 770, 350), score=.98),
                            dict(entry(fragment, 599, 352), score=.1)]
                if name == "ExpBtns":
                    return [dict(entry("确认", 960, 545), score=.98)]
                return []

            with (
                self.subTest(value=value, score=score, fragment=fragment),
                patch.object(action, "poll_screen", return_value=(object(), True, False)),
                patch.object(action, "safe_screencap", return_value=None),
                patch.object(action, "_ensure_on_island_main", return_value=True),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "dismiss_reward_popup_if_present"),
                patch.object(action, "tap_point", return_value=True) as tap,
                patch.object(action, "ocr_roi", side_effect=read),
            ):
                action._scan_and_maybe_expand_island(None, "", allow_execute=True, current_level=14,
                    live_coins=None, live_tickets=70_000, reserve_coins=15_000_000, state=action._IslandExecState())
                self.assertEqual([c.args[1] for c in tap.call_args_list],
                                 ["OpenExp", "ExpConfirm" if authorized else "ExpGuardCancel"])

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
        for after, expected in (([], 0), ([entry("当前收益1000000")], 0), ([entry("当前收益0")], 1_000_000),
                                ([entry("当前收益120，000")], 880_000),
                                ([entry("，000", 1028, 650), entry("当前收益120", 940, 650)], 880_000),
                                ([entry("当前收益120", 940, 650), dict(entry("，000", 1028, 650), score=.1)], 0),
                                ([entry("当前收益120，")], 0),
                                ([dict(entry("当前收益0"), score=.1)], 0),
                                ([dict(entry("当前收益0"), score=None)], 0),
                                ([entry("当前收益0"), dict(entry("当前收益150"), score=.1)], 0)):
            def observe(_, frame, name, roi, *, include_score=False):
                if "OpsFooter" in name:
                    self.assertTrue(include_score)
                    return [dict(entry("当前收益1,000,000"), score=.98)]
                if "OpsAfterFoot" in name:
                    self.assertTrue(include_score)
                    return [{"score": .98, **e} for e in after]
                return []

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
                patch.object(action, "ocr_roi", side_effect=lambda c, f, n, r, **kw:
                             [dict(e, score=.98) for e in modal] if "InvConf" in n else []),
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
