"""Offline OCR and transition replays from the PC and MuMu beta report."""
import json
import time
import unittest
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from agent.utils import input_guard
from tests.test_trade_live_checkout import entry, params
from tests.test_trade_live_followup import box, page
from tests.test_trade_runtime_fix import ROOT, isolated_book_account, trade


def frame(*entries):
    return True, list(entries), [e["text"] for e in entries]


class TradeClickTests(unittest.TestCase):
    def setUp(self):
        self.state = {"trade_phase": "sell", "current_city": "修格里城",
                      "result": {"summary": {"legs": [{"buy_city": "7号自由港", "sell_city": "修格里城"}]}}}
        self.controller = SimpleNamespace(info={"type": "win32", "mouse_method": 64}, post_click=Mock())
        self.context = SimpleNamespace(tasker=SimpleNamespace(controller=self.controller, stopping=False),
                                       run_action=Mock(return_value=SimpleNamespace(success=True)))
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.enterContext(patch.object(trade, "_append_user_log"))
        self.enterContext(patch.object(input_guard, "_LAST_CONTROLLER_INFO", None))
        self.enterContext(patch.object(trade.time, "sleep"))
        self.release = self.enterContext(patch.object(input_guard, "wait_mouse_button_released", return_value=True))
        self.pin = self.enterContext(patch.object(input_guard, "pin_cursor_for_win32_click", return_value=nullcontext()))

    def _strength_frame(self, *extra):
        # 23:49:48 PC. The middle fraction is cargo, the top one fatigue.
        return frame(entry("7号自由港", 238, 611), entry("买入总价（含税）", 933, 547),
                     entry("预计买入", 921, 102), entry("砍价幅度 0%", 965, 461),
                     entry("303/920+", 1007, 26), entry("1/1096", 1196, 395), *extra)

    def test_strength_entry_guards_click_and_skips_only_confirmed_unchanged_drink_tab(self):
        self.state.update(current_city="7号自由港", drink_resume_phase="buy", drink_used_count=1)
        act = trade.ManualTwoCityBusinessOpenStrengthAction()
        with patch.object(trade, "_manual_two_city_ocr_entries", return_value=self._strength_frame()), \
                patch.object(trade, "sleep_with_stop", return_value=True):
            for step in ("open", "retry", "skip"):
                self.assertTrue(act.run(self.context, params(mode="drink", step=step)))
            self.assertFalse(act.run(self.context, params(mode="drink", step="retry")))
        self.assertEqual(self.context.run_action.call_count, 2)
        self.assertEqual(self.state["drink_used_count"], 1)
        self.assertTrue(self.state["skip_next_drink_check"])
        self.assertFalse(self.state.get("drink_unavailable"))
        self.controller.post_click.assert_not_called()

    def test_strength_recovery_cannot_replay_on_dialog_transition_or_other_city(self):
        self.state.update(current_city="7号自由港", strength_recovery_phase="buy")
        act = trade.ManualTwoCityBusinessOpenStrengthAction()
        for changed in (frame(), self._strength_frame(entry("前往便当柜", 1100, 560)),
                        self._strength_frame(entry("确定", 750, 525)),
                        self._strength_frame(entry("澄明数据中心", 209, 606)),
                        self._strength_frame(entry("304/920", 999, 33))):
            with patch.object(trade, "_manual_two_city_ocr_entries", side_effect=[self._strength_frame(), changed]), \
                    patch.object(trade, "sleep_with_stop", return_value=True):
                self.assertTrue(act.run(self.context, params(mode="recover", step="open")))
                self.assertFalse(act.run(self.context, params(mode="recover", step="retry")))
                self.assertFalse(act.run(self.context, params(mode="recover", step="skip")))
        self.assertEqual(self.context.run_action.call_count, 5)

    def test_open_strength_cannot_use_stale_retry_after_abort_or_pending_trade(self):
        action = trade.ManualTwoCityBusinessOpenStrengthAction()
        for mode in ("drink", "recover"):
            for phase, pending, stop in (("buy", True, False), (None, False, False), ("sell", False, True)):
                with self.subTest(mode=mode, phase=phase, pending=pending, stop=stop):
                    self.state.update(drink_resume_phase=phase, strength_recovery_phase=phase,
                                      transaction_verification_required=pending,
                                      strength_entry_sent=(mode, "open", phase))
                    with patch.object(trade, "_manual_two_city_bento_stopping", return_value=stop):
                        self.assertFalse(action.run(self.context, params(mode=mode, step="open")))
                    self.assertNotIn("strength_entry_sent", self.state)
        self.context.run_action.assert_not_called()
        self.controller.post_click.assert_not_called()

    def test_late_picker_after_entry_timeout_continues_without_new_input(self):
        # MuMu 119, 01:43:06. The 3.5 s timeout had expired on the old trade
        # frame. Recheck 1 already showed the destination. Keep only landmarks.
        picker = frame(entry("FATIGUE", 239, 151), entry("列车长疲劳值", 163, 259),
                       entry("请选择恢复疲劳值方式", 680, 126), entry("前往便当柜", 1115, 605))
        for mode in ("recover", "drink"):
            for sequence in ([picker], [self._strength_frame(), picker]):
                with self.subTest(mode=mode, reads=len(sequence)):
                    self.state.update(current_city="7号自由港", strength_recovery_phase="buy",
                                      drink_resume_phase="buy", strength_entry_sent=(mode, "open", "buy"))
                    action = trade.ManualTwoCityBusinessOpenStrengthAction()
                    with patch.object(trade, "_manual_two_city_ocr_entries", side_effect=sequence), \
                            patch.object(trade, "sleep_with_stop", return_value=True):
                        self.assertTrue(action.run(self.context, params(mode=mode, step="retry")))
                    self.assertNotIn("strength_entry_sent", self.state)
                    self.assertFalse(self.state.get("skip_next_drink_check"))
        self.context.run_action.assert_not_called()
        self.controller.post_click.assert_not_called()

    def test_picker_needs_independent_controls_and_no_conflicting_evidence(self):
        title = entry("FATIGUE", 239, 151)
        prompt = entry("请选择恢复疲劳值方式", 680, 126)
        for obs in (frame(title), frame(prompt, prompt), frame(title, entry("前往便当柜", 100, 100)),
                    frame(title, prompt, entry("支付", 750, 530)),
                    frame(title, prompt, entry("预计买入", 932, 109)),
                    (True, [], ["FATIGUE", "请选择恢复疲劳值方式", "前往便当柜"])):
            self.state.update(strength_recovery_phase="sell", strength_entry_sent=("recover", "open", "sell"))
            with patch.object(trade, "_manual_two_city_ocr_entries", return_value=obs):
                self.assertFalse(trade.ManualTwoCityBusinessOpenStrengthAction().run(
                    self.context, params(mode="recover", step="retry")))
        self.context.run_action.assert_not_called()
        self.controller.post_click.assert_not_called()

    def test_drink_last_recheck_can_arrive_but_must_not_open_or_skip_twice(self):
        self.state.update(drink_resume_phase="sell", strength_entry_sent=("drink", "retry", "sell"))
        late = frame(entry("列车长疲劳值", 163, 260), entry("前往便当柜", 1110, 605))
        action = trade.ManualTwoCityBusinessOpenStrengthAction()
        with patch.object(trade, "_manual_two_city_ocr_entries", return_value=late) as read:
            self.assertTrue(action.run(self.context, params(mode="drink", step="skip")))
            self.assertFalse(action.run(self.context, params(mode="drink", step="skip")))
            self.assertEqual(read.call_count, 1)
        self.assertFalse(self.state.get("skip_next_drink_check"))
        self.context.run_action.assert_not_called()

    def test_stop_on_second_observation_cannot_authorize_retry(self):
        self.state.update(current_city="7号自由港", strength_recovery_phase="buy",
                          strength_entry_sent=("recover", "open", "buy"))
        def read(_ctx, name, *_args, **_kwargs):
            if name.endswith("2"):
                self.context.tasker.stopping = True
            return self._strength_frame()

        with patch.object(trade, "_manual_two_city_ocr_entries", side_effect=read), \
                patch.object(trade, "sleep_with_stop", return_value=True):
            self.assertFalse(trade.ManualTwoCityBusinessOpenStrengthAction().run(
                self.context, params(mode="recover", step="retry")))
        self.context.run_action.assert_not_called()
        self.controller.post_click.assert_not_called()

    def test_picker_recognition_uses_supplied_frame_and_scored_landmarks(self):
        # PC 119 bridgeauto. The English heading and the label below it
        # belong to the same panel. A repeated heading alone cannot pass.
        heading = dict(text="FATIGUE", box=[90, 116, 299, 73], score=.992372)
        label = dict(text="列车长疲劳值", box=[101, 248, 124, 23], score=.998645)
        title = dict(text="请选择恢复疲劳值方式", box=[572, 115, 222, 22], score=.99614)
        overlay = dict(text="确认", box=[834, 511, 55, 24], score=.3)
        image = object()
        for extra, expected in (([], False), ([title], True), ([dict(title, score=.4)], False),
                                ([title, overlay], False), ([dict(title, box=[62, 90, 200, 22])], False)):
            boxes = [heading, label, *extra]
            ctx = SimpleNamespace(run_recognition=Mock(return_value=SimpleNamespace(
                hit=True, all_results=boxes, filtered_results=boxes)))
            result = trade.ManualTwoCityStrengthPickerRecognition().analyze(ctx, SimpleNamespace(image=image))
            self.assertIs(result.box is not None, expected)
            self.assertIs(ctx.run_recognition.call_args.args[1], image)

    def test_strength_retry_is_bound_to_open_node_not_the_unreached_ready_node(self):
        graph = json.loads((ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json").read_text("utf8"))
        prefix = "ManualTwoCityBusiness"
        for purpose in ("Drink", "Recovery"):
            node = graph[prefix + "OpenStrengthFor" + purpose]
            retry = graph[node["on_error"]]
            self.assertEqual(node["next"], retry["next"])
            ready = graph[node["next"]]["recognition"]
            self.assertEqual(ready["param"]["custom_recognition"], "manual_two_city_strength_picker")
            for branch in (node, retry):
                self.assertLessEqual(branch["timeout"], 4000)
                self.assertEqual(branch["action"]["param"]["custom_action"], "manual_two_city_business_open_strength")
            if purpose == "Recovery":
                self.assertNotIn("on_error", retry)
            else:
                fallback = graph[retry["on_error"]]
                self.assertEqual(fallback["action"]["param"]["custom_action_param"]["step"], "skip")
                self.assertEqual(fallback["next"][0], node["next"])
        for suffix in ("CloseDailyCheckInForRouteMapReady", "CloseGenericPopupForRouteMapReady",
                       "CloseDailyCheckInForTapGoDestination", "CloseGenericPopupForTapGoDestination",
                       "TapHighLevelDepartDoNotRemind", "TapDepartDoNotRemindWeekly"):
            self.assertEqual(graph[prefix + suffix]["on_error"], prefix + "DepartFailed")

    def test_both_arrival_paths_retry_only_the_station_button_once_before_city_entry(self):
        base = ROOT / "assets/resource/base/pipeline/business"
        graph = json.loads((base / "trade/manual_two_city_business.json").read_text("utf8"))
        overlay = json.loads((ROOT / "assets/resource/pc/pipeline/pc_manual_business.json").read_text("utf8"))
        visit = "ManualTwoCityBusinessArrivedVisitCity"
        retry = visit + "Retry"
        for name in (visit, visit + "ByStatus", retry):
            node = graph[name]
            self.assertEqual(node["action"]["param"]["custom_action"], "guarded_click")
            self.assertEqual(node["action"]["param"]["custom_action_param"]["target"], [900, 357])
            for options in (node, overlay[name]):
                nxt = options["next"]
                if name == retry:
                    self.assertNotIn(retry, nxt)
                else:
                    self.assertEqual(nxt[-1], retry)
                self.assertIn("ManualTwoCityBusinessArrivedMainMap", nxt)
            self.assertEqual(overlay[name]["next"][0], "ManualTwoCityBusinessDestinationCityReady")
            self.assertEqual(overlay[name]["on_error"], "PcManualBusinessArrivalFailed")
        self.assertEqual(graph[retry]["recognition"], graph[visit]["recognition"])
        self.assertNotIn("列车已经到站", graph[retry]["recognition"]["param"]["expected"])

    def test_city_outlet_guard_preserves_icon_offset_on_every_page(self):
        doc = ROOT / "assets/resource/base/pipeline/business/common/city_trade_outlet.json"
        graph = json.loads(doc.read_text("utf8"))
        for i in range(1, 6):
            for label, point in (("ByOcr", (119, 415)), ("WulinMarket", (119, 350))):
                params = graph[f"CityTradeOutletTap{label}{i:03d}"]["action"]["param"]
                self.assertEqual(params["custom_action"], "guarded_click")
                self.assertEqual(input_guard.resolve_click_target_point(
                    (94, 340, 50, 20), params.get("custom_action_param")), point)

    def test_pc_return_from_exchange_can_only_retry_a_visible_home_icon_once(self):
        graph = json.loads((ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json").read_text("utf8"))
        prefix = "ManualTwoCityBusiness"
        home = prefix + "ReturnHomeAfterBuy"
        route = prefix + "OpenRouteMap"
        self.assertEqual(graph[home]["next"], [route, home + "Retry"])
        self.assertEqual(graph[home + "Retry"]["next"], route)
        for name in (home, home + "Retry"):
            self.assertEqual(graph[name]["recognition"]["param"]["template"], "go_home.png")
            self.assertLessEqual(graph[name]["timeout"], 4000)
            self.assertEqual(graph[name]["on_error"], prefix + "DepartFailed")
        for name in (home, home + "Retry", route, prefix + "TapGoDestination", prefix + "TapDepartNow",
                     prefix + "ArrivedMainMap", prefix + "RouteMapZoomOut001"):
            self.assertEqual(graph[name]["action"]["param"]["custom_action"], "guarded_click")
        self.assertEqual(graph[route]["recognition"]["param"]["expected"][0], "启程")
        self.assertEqual(graph[prefix + "TapGoDestination"]["action"]["param"]["custom_action_param"]["target"], [1080, 642])

    def test_lobby_station_name_cannot_authorize_departure_cargo_check(self):
        graph = json.loads((ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json").read_text("utf8"))
        prefix = "ManualTwoCityBusiness"
        ready = graph[prefix + "RouteMapReady"]
        expected = ready["recognition"]["param"]["expected"]
        # The PC lobby at 02:41 showed both the current city and the next story destination.
        for lobby in ("澄明数据中心 前往7号自由港 启程", "贡露城 远星大桥 访问城市", "当前城市 当前站点"):
            self.assertFalse(any(token in lobby for token in expected))
        for route in ("图示 帮助", "图际 导航至主线任务车站", "导航至 贡露城", "路线图"):
            self.assertTrue(any(token in route for token in expected))
        self.assertEqual(ready["next"], prefix + "VerifyCargoAfterBuy")

    def test_ignored_departure_click_only_retries_on_two_lobby_anchors(self):
        graph = json.loads((ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json").read_text("utf8"))
        prefix = "ManualTwoCityBusiness"
        start = prefix + "OpenRouteMap"
        check = prefix + "StillInLobbyAfterMapTap"
        retry = start + "Retry"
        common = [prefix + name for name in ("RouteMapReady", "CloseDailyCheckInForRouteMapReady",
                                              "CloseGenericPopupForRouteMapReady")]
        self.assertNotIn("roi", graph[start]["recognition"]["param"])  # wallet in bottom left
        self.assertEqual(graph[start]["action"]["param"]["custom_action_param"]["target"], [1190, 660])
        for node, extra in ((start, [check]), (check, [retry]), (retry, [])):
            self.assertEqual(graph[node]["next"], common + extra)
            self.assertEqual(graph[node]["on_error"], prefix + "DepartFailed")
            self.assertLessEqual(graph[node]["timeout"], 4500)
        for node, label, px, py in ((check, "整备列车", 934, 694), (check, "客运管理", 1002, 694),
                                    (retry, "启程", 1170, 652)):
            params = graph[node]["recognition"]["param"]
            self.assertIn(label, params["expected"])
            x, y, w, h = params["roi"]
            self.assertTrue(x <= px < x + w and y <= py < y + h)
        self.assertEqual(graph[retry]["action"]["param"]["custom_action"], "guarded_click")
        self.assertEqual(graph[retry]["recognition"]["param"]["expected"], ["启程"])

    def test_pc_sell_and_cleanup_switch_share_stable_press(self):
        preview = {"side": "sell", "target": (1075, 646), "selected": True, "total": 861369, "profit": 362720,
                   "load": {"initial": 1085, "delta": 1075, "capacity": 1096}}
        with patch.object(trade, "_manual_two_city_trade_preview", return_value=preview), \
                patch.object(trade, "_manual_two_city_read_sell_wallet", return_value=1234567):
            self.assertTrue(trade.ManualTwoCityBusinessSubmitTradeAction().run(self.context, params(side="sell")))
        with patch.object(trade, "_manual_two_city_ocr_entries", side_effect=[
                frame(entry("我要卖", 318, 669)), frame(entry("预计卖出", 924, 103))]):
            self.assertTrue(trade._manual_two_city_cleanup_switch(self.context, selling=True)[0])
        self.assertEqual(self.context.run_action.call_count, 2)
        self.assertEqual((self.release.call_count, self.pin.call_count), (2, 2))
        for call, point in zip(self.context.run_action.call_args_list, [(1075, 646), (318, 669)]):
            name, target, _, nodes = call.args
            self.assertEqual(target, (*point, 1, 1))
            self.assertEqual(nodes[name]["action"], "LongPress")
            self.assertEqual(nodes[name]["duration"], input_guard.WIN32_BG_CLICK_DURATION_MS)
        self.controller.post_click.assert_not_called()

    def test_background_guard_failure_never_falls_back_to_another_click(self):
        self.release.return_value = False
        with self.assertRaises(RuntimeError):
            trade._manual_two_city_click(self.context, (1075, 646), 0)
        self.release.return_value = True
        self.controller.info["mouse_method"] = 128
        self.controller.cached_image = np.full((720, 1280, 3), 100, np.uint8)
        self.controller.cached_image[:, :260] = 0
        with self.assertRaises(RuntimeError):
            trade._manual_two_city_click(self.context, (1075, 646), 0)
        self.context.run_action.assert_not_called()
        self.controller.info["mouse_method"] = 32
        for receipt in (None, SimpleNamespace(success=False)):
            self.context.run_action.return_value = receipt
            with self.assertRaises(RuntimeError):
                trade._manual_two_city_click(self.context, (1075, 646), 0)
        del self.context.run_action
        with self.assertRaises(RuntimeError):
            trade._manual_two_city_click(self.context, (1075, 646), 0)
        self.controller.post_click.assert_not_called()

    def test_adb_still_requires_explicit_success_from_post_click(self):
        self.controller.info = {"type": "adb"}
        for receipt in (None, SimpleNamespace(), SimpleNamespace(succeeded=1), SimpleNamespace(succeeded=False)):
            self.controller.post_click.return_value.wait.return_value = receipt
            with self.assertRaises(RuntimeError):
                trade._manual_two_city_click(self.context, (1075, 646), 0)
        self.controller.post_click.return_value.wait.return_value = SimpleNamespace(succeeded=True)
        trade._manual_two_city_click(self.context, (1075, 646), 0)
        self.controller.post_click.assert_called_with(1075, 646)
        self.context.run_action.assert_not_called()
        self.release.assert_not_called()
        self.pin.assert_not_called()


class CrossDeviceTradeTests(unittest.TestCase):
    # MuMu 00:09:25–29. The apprentice continues talking behind the drawer.
    npc_buy = [
        {"text": "老板吩咐我让您多多购买特产，合理使用【进", "box": [24, 382, 369, 23], "score": .99},
        {"text": "货采买书】加量交易特产品的话应该能快速积", "box": [22, 410, 370, 22], "score": 1.0},
        {"text": "预计买入", "box": [877, 90, 87, 27], "score": .999},
        {"text": "使用道具", "box": [1048, 93, 68, 19], "score": .999},
        {"text": "全部买入", "box": [1164, 93, 64, 19], "score": .999},
        {"text": "0/1170", "box": [1181, 386, 65, 19], "score": .95},
    ]
    book_drawer = [
        {"text": "使用道具", "box": [602, 72, 144, 32], "score": .999},
        {"text": "进货采买书", "box": [680, 156, 104, 22], "score": .999},
        {"text": "使用", "box": [900, 157, 42, 25], "score": .999},
    ]

    def test_book_advice_cannot_open_tools_or_back_out_of_the_exchange(self):
        for extra in ([], [box("进货采买书", 200, 420), box("确认", 980, 535)],
                      [box("进货采买书", 730, 167, .3)], [box("是否使用", 210, 401)]):
            with self.subTest(extra=extra):
                argv = page(*self.npc_buy, *extra)
                self.assertTrue(trade.ManualTwoCityBusinessBuyPageReadyAction().run(self.context, argv))
                self.context.run_recognition.return_value = argv.reco_detail
                self.assertTrue(trade._manual_two_city_close_buy_book_menu(self.context, "Retry")[0])
                self.assertEqual(self.state["buy_selection_initial_cargo_load"]["used"], 0)
                self.click.assert_not_called()

    def test_real_drawer_closes_once_even_while_the_apprentice_mentions_books(self):
        opened = page(*self.npc_buy, *self.book_drawer)
        closed = page(*self.npc_buy)
        self.context.run_recognition.side_effect = [opened.reco_detail, closed.reco_detail, closed.reco_detail]
        self.assertTrue(trade.ManualTwoCityBusinessBuyPageReadyAction().run(self.context, opened))
        self.click.assert_called_once_with(self.context, (1082, 104), .55)

    def test_real_picker_uses_only_the_visible_cancel_button(self):
        prompt = {"text": "是否使用进货采买书增加交易品库存？", "box": [445, 432, 375, 28], "score": .98}
        cancel = {"text": "取消", "box": [318, 520, 53, 31], "score": .999}
        picker = [prompt, box("确认", 982, 534), box("1/10", 638, 371), box("拥有：1028", 639, 317)]
        self.context.run_recognition.side_effect = [page(*picker).reco_detail, page(*picker, cancel).reco_detail,
                                                    page(*self.book_drawer).reco_detail, page(*self.npc_buy).reco_detail]
        self.assertFalse(trade._manual_two_city_close_buy_book_menu(self.context, "MissingCancel")[0])
        self.click.assert_not_called()
        self.assertTrue(trade._manual_two_city_close_buy_book_menu(self.context, "Verify")[0])
        self.assertEqual([c.args[1] for c in self.click.call_args_list], [(344, 535), (450, 100)])

    def test_npc_after_confirmation_does_not_replace_the_real_inventory_check(self):
        from tests.test_trade_book_exhaustion_regression import BookDialog
        ui = BookDialog(2)
        self.leg["restock"] = 1
        isolated_book_account(self.enterContext(ExitStack()), self.state, self.leg)
        npc = trade._ocr_entries_from_detail(page(*self.npc_buy).reco_detail, verified=True)

        def read(ctx, name, expected, **kwargs):
            if "OverlayAfterBook" in name:
                return True, npc, [e["text"] for e in npc]
            return ui.ocr(ctx, name, expected, **kwargs)

        with (patch.object(trade, "_manual_two_city_ocr_entries", side_effect=read) as ocr,
              patch.object(trade, "_manual_two_city_click", side_effect=ui.click),
              patch.object(trade, "_manual_two_city_click_ocr_text", side_effect=ui.click_text),
              patch.object(trade, "_manual_two_city_close_buy_book_menu", side_effect=ui.close)):
            self.assertTrue(trade.ManualTwoCityBusinessUseBuyBooksAction().run(self.context, None))
            self.assertEqual(ui.confirmed, [1])
            self.assertTrue(any("VerifyBook001Menu" in c.args[1] for c in ocr.call_args_list))
            self.assertEqual(self.state["buy_books_current_usage"]["used"], 1)

    # PC 澄明数据中心, ProductScanPage004. The coin between the two
    # investment fields becomes a low-score symbol.
    locked_card = [
        {"text": "录音带", "box": [777, 460, 55, 22], "score": .998632},
        {"text": "花呢上衣", "box": [759, 579, 73, 23], "score": .999515},
        {"text": "澄明数据中心-管", "box": [572, 600, 143, 21], "score": .987442},
        {"text": "投资", "box": [582, 628, 41, 19], "score": .999933},
        {"text": "®", "box": [619, 627, 25, 20], "score": .169488},
        {"text": "2100000解锁", "box": [641, 628, 110, 21], "score": .998531},
        {"text": "1749", "box": [781, 640, 50, 22], "score": .999899},
    ]

    def setUp(self):
        self.leg = {"buy_city": "修格里城", "sell_city": "7号自由港", "goods": ["红茶"]}
        self.state = {
            "current_city": "修格里城", "active_leg_index": 0, "trade_phase": "buy",
            "result": {
                "start_city": "修格里城", "target_city": "7号自由港", "summary": {"legs": [self.leg]},
                "market": {"source": "live", "interval": 600, "refresh_time": int(time.time())},
            },
        }
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.enterContext(patch.object(trade, "_json_payload"))
        self.enterContext(patch.object(trade.time, "sleep"))
        self.log = self.enterContext(patch.object(trade, "_append_user_log"))
        self.click = self.enterContext(patch.object(trade, "_manual_two_city_click"))
        self.image = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.capture = self.enterContext(patch.object(trade, "_manual_two_city_screencap", return_value=self.image))
        self.context = Mock()

    # PC return trip, 00:13:59–00:14:11. The first narrow crop read
    # "1+746 / 1096". Full frames split the slash off as a leading 1.
    pc_cart = [
        {"text": "澄明数据中心", "box": [193, 602, 87, 18], "score": .99},
        {"text": "预计买入", "box": [878, 91, 87, 24], "score": .999},
        {"text": "买入总价(含税)", "box": [868, 536, 130, 22], "score": .99},
        {"text": "买入", "box": [1050, 632, 48, 31], "score": 1.0},
        {"text": "1+746", "box": [1145, 387, 51, 15], "score": .997},
        {"text": "128406673", "box": [1156, 22, 101, 19], "score": .999},
        {"text": "全部取消", "box": [1162, 92, 68, 21], "score": 1.0},
        {"text": "455692", "box": [1184, 538, 61, 19], "score": 1.0},
        {"text": "11096", "box": [1194, 386, 52, 19], "score": .971},
        {"text": "5.0%", "box": [1201, 502, 47, 24], "score": .999},
    ]

    def submit_pc_cart(self):
        lots = dict(zip(["银矿石", "游戏机", "扬声器", "录像带", "游戏卡带", "火车玩具", "荧光棒", "录音带"],
                        [36, 36, 71, 95, 107, 126, 117, 158]))
        offers = [dict(name=g, buy_price=611, single_profit=290) for g in lots]
        self.leg.update(buy_city="澄明数据中心", goods=list(lots), purchase_candidates=offers)
        self.state.update(current_city="澄明数据中心", buy_page_wallet=128406673, selected_buy_goods=list(lots),
                          selected_buy_goods_actual_load=lots, buy_selection_initial_cargo_load={"used": 1, "capacity": 1096},
                          buy_selection_verified_cargo_load={"used": 747, "capacity": 1096})
        self.state["result"]["start_city"] = "澄明数据中心"
        self.context.run_recognition.return_value = page(
            box("买入", 1074, 647), box("1+746 / 1096", 1195, 395), box("全部取消", 1195, 102),
            box("455692", 1215, 547), box("5.0%", 1225, 515),
        ).reco_detail
        self.quote = self.enterContext(patch.object(trade, "quote_trade_cart",
                                                    return_value=(self.state["result"]["market"], offers)))
        self.assertTrue(trade.ManualTwoCityBusinessSubmitTradeAction().run(self.context, params(side="buy")))
        self.quote.assert_not_called()
        self.click.assert_called_once_with(self.context, (1074, 647), 0)
        self.click.reset_mock()
        self.capture.reset_mock()
        self.context.run_recognition.return_value = page(*self.pc_cart).reco_detail
        return trade.ManualTwoCityBusinessRecheckBuyAction()

    def test_buy_timeout_split_known_capacity_allows_one_click_and_still_requires_report(self):
        act = self.submit_pc_cart()
        self.assertTrue(act.run(self.context, None))
        self.assertEqual(self.capture.call_count, 2)
        self.quote.assert_called_once()
        self.assertEqual(self.state["trade_preview"]["retry_reason"], "not_applied")
        self.assertTrue(self.state["trade_preview"]["dispatched"])
        self.assertFalse(act.run(self.context, None))
        self.click.assert_called_once_with(self.context, (1074, 647), 0)
        self.assertFalse(self.state.get("buy_cargo_verification_pending"))
        self.assertNotIn("last_buy_settlement", self.state)
        graph = json.loads((ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json").read_text("utf8"))
        retry = "ManualTwoCityBusinessRecheckBuy"
        self.assertEqual([name for name, node in graph.items() if node.get("on_error") == retry],
                         ["ManualTwoCityBusinessTapBuyButton"])
        self.assertEqual(graph[retry]["next"], "ManualTwoCityBusinessBuyReportReady")
        self.assertEqual(graph[retry]["on_error"], "RunManualTwoCityBusinessDone")

    def test_buy_timeout_late_report_delegates_without_click_or_claiming_settlement(self):
        act = self.submit_pc_cart()
        report = page(box("买入结算报告", 647, 279)).reco_detail
        for reads in ([report], [page(*self.pc_cart).reco_detail, report]):
            self.context.run_recognition.side_effect = reads
            self.assertTrue(act.run(self.context, None))
            self.assertFalse(self.state["trade_preview"]["retried"])
            self.assertFalse(self.state.get("buy_cargo_verification_pending"))
        self.click.assert_not_called()

    def test_buy_timeout_requires_two_complete_unchanged_frames_without_overlay(self):
        act = self.submit_pc_cart()
        original = page(*self.pc_cart).reco_detail
        altered = [
            [dict(e, text=after) if e["text"] == before else e for e in self.pc_cart]
            for before, after in (("128406673", "127950981"), ("455692", "455693"), ("5.0%", "4.0%"),
                                  ("1+746", "1+745"), ("1+746", "747"), ("11096", "11097"),
                                  ("澄明数据中心", "7号自由港"), ("全部取消", "全部买入"), ("买入", "卖出"))
        ]
        altered.append([dict(e, score=.25) if e["text"] == "455692" else e for e in self.pc_cart])
        altered.extend([*self.pc_cart, box(word, 900, 530, .3)] for word in
                       ("确认", "支付", "取消", "交易所行情已经发生变动", "结算报告"))
        for rows in altered:
            changed = page(*rows).reco_detail
            for frames in ([changed, original], [original, changed]):
                self.state["market_replan_failed"] = False
                self.context.run_recognition.side_effect = frames
                self.assertFalse(act.run(self.context, None), rows)
        self.click.assert_not_called()

    def test_buy_timeout_blocks_missing_acknowledgement_completed_or_already_retried_orders(self):
        act = self.submit_pc_cart()
        preview = self.state["trade_preview"]
        for changes in ({"dispatched": None}, {"retried": True}, {"transfer": True}, {"buy_leg": "previous"}):
            with patch.dict(preview, changes):
                self.assertFalse(act.run(self.context, None))
        for changes in ({"initial_transfer_pending": True}, {"buy_cargo_verification_pending": True},
                        {"last_buy_settlement": {"preview": preview}}, {"transaction_verification_required": True}):
            with patch.dict(self.state, changes):
                self.assertFalse(act.run(self.context, None))
        self.capture.assert_not_called()
        self.click.assert_not_called()

    def test_buy_timeout_missing_stale_incomplete_or_losing_quote_stops_without_click(self):
        act = self.submit_pc_cart()
        market, offers = self.quote.return_value
        for result in ((market, []), (dict(market, refresh_time=1), offers), (market, offers[:-1]),
                       (market, [dict(item, buy_price=100, single_profit=-5) for item in offers])):
            self.state["market_replan_failed"] = False
            self.quote.return_value = result
            self.assertFalse(act.run(self.context, None))
        self.click.assert_not_called()

    def transfer(self, *, left="1+942", right="211217", total="790988", row=None, glyph=True):
        self.state.update(
            current_city="岚心城", buy_on_transfer=True, initial_transfer_pending=True,
            initial_transfer_source_city="岚心城", initial_transfer_destination_city="修格里城",
            buy_selection_initial_cargo_load={"used": 1, "capacity": 1217},
            market_replan_failed=False,
        )
        self.state.pop("buy_selection_verified_cargo_load", None)
        fields = page(box("全部取消", 1190, 102), box("买入", 1074, 647), box(total, 1212, 548),
                      box(left, 1164, 395), box(right, 1215, 395))
        self.context.run_recognition.side_effect = [fields.reco_detail, page(*(row or [])).reco_detail]
        with patch.object(trade, "matches_numeric_strip", return_value=glyph):
            return trade.ManualTwoCityBusinessSubmitTradeAction().run(self.context, params(side="buy"))

    def test_pc_bottom_investment_scan_ignores_coin_and_keeps_neighbor(self):
        self.state.update(product_scan_city="澄明数据中心", product_scan_targets=["录音带", "花呢上衣"],
                          product_scan_buy_lots={"花呢上衣": 36})
        argv = page(*self.locked_card)
        argv.custom_action_param = {"page_index": 4}
        with patch.object(trade, "_manual_two_city_update_city_product_statuses") as save:
            trade.ManualTwoCityBusinessProductScanPageAction().run(self.context, argv)
        self.assertEqual(save.call_args.args[:2], ("澄明数据中心", {"录音带": "normal", "花呢上衣": "locked"}))
        self.assertNotIn("花呢上衣", self.state["product_scan_buy_lots"])
        self.assertEqual(trade.visible_product_unlock_status_from_texts(
            [e["text"] for e in self.locked_card], ["花呢上衣", "录音带"]), {})

    def test_investment_lock_must_belong_to_one_overlay_not_a_menu_or_neighbor(self):
        titles = [entry("珍珠", 795, 180), entry("大龙虾", 795, 299)]
        for parts, locked in (
            ([entry("投资2,100,000解锁", 656, 227)], True),
            ([entry("投资", 607, 228), entry("12100000解锁", 697, 227)], True),
            ([entry("投资", 607, 228), entry("300000", 681, 226), entry("解锁", 740, 227)], True),
            ([entry("交易品投资", 821, 227), entry("300000解锁", 690, 227)], False),
            ([entry("投资", 607, 227), entry("300000解锁", 696, 346)], False),
            ([entry("已投资300000解锁", 657, 227)], False),
            ([entry("投资", 607, 228), entry("2100000", 693, 227)], False),
        ):
            rows = trade.visible_product_unlock_status(titles + parts, ["珍珠", "大龙虾"])
            with self.subTest(parts=parts):
                self.assertEqual(rows["珍珠"]["locked"], locked)
                self.assertFalse(rows["大龙虾"]["locked"])

    def test_pc_lock_probe_reanchors_after_scroll_and_reaches_last_line(self):
        self.context.run_recognition.return_value = page(*self.locked_card).reco_detail
        for good, locked in (("花呢上衣", True), ("录音带", False)):
            result, _ = trade._manual_two_city_product_locked_after_click(
                self.context, "Lock", center_y=622, good=good,
            )
            self.assertEqual(result, locked)
            _, top, _, height = self.context.run_recognition.call_args.args[2]["Lock"]["roi"]
            self.assertLessEqual(top, 579)
            self.assertGreaterEqual(top + height, 680)

    def test_pc_selection_does_not_click_retry_or_restore_investment_goods(self):
        self.leg.update(buy_city="澄明数据中心", goods=["花呢上衣"])
        self.state.update(current_city="澄明数据中心")
        argv = page(*self.locked_card)
        with (
            patch.object(trade, "_manual_two_city_set_active_leg_by_visible_goods", return_value=self.leg),
            patch.object(trade, "_manual_two_city_configured_locked_goods", return_value=[]) as configured,
            patch.object(trade, "_manual_two_city_update_product_status") as update,
            patch.object(trade, "_manual_two_city_probe_buy_page_cargo_load_with_retry",
                         return_value=({"capacity": 1096, "used": 36}, [], [])),
        ):
            action = trade.ManualTwoCityBusinessSelectBuyGoodsAction()
            argv.custom_action_param = {"page_index": 2}
            action.run(self.context, argv)
            self.assertEqual(self.state["buy_selection_locked_goods"], ["花呢上衣"])
            self.assertEqual(self.state["transient_product_status_by_city"]["澄明数据中心"]["花呢上衣"], "locked")
            partial = page(self.locked_card[1])
            partial.custom_action_param = {"page_index": 4}
            action.run(self.context, partial)
            self.assertEqual(self.state["buy_selection_replan_locked"], ["花呢上衣"])
            self.leg["goods"] = ["红茶"]
            configured.return_value = ["花呢上衣"]
            action.run(self.context, argv)
            update.assert_not_called()
            self.click.assert_not_called()

    def test_opening_cart_uses_original_capacity_and_same_frame_glyphs(self):
        self.assertTrue(self.transfer())
        self.capture.assert_called_once()
        self.click.assert_called_once()
        self.assertEqual(self.state["buy_selection_verified_cargo_load"], {"used": 943, "capacity": 1217})
        self.assertEqual(self.state["trade_preview"]["total"], 790988)

    def test_opening_load_rejects_conflicts_and_never_splits_a_bare_capacity(self):
        for texts in (("1/1217", "0/1217"), ("1/1217", "1/1199"), ("1217",), ("1+942/1217",)):
            rows = [box(t, 1195, 395) for t in texts]
            self.state.update(market_replan_failed=False, buy_selection_initial_cargo_load={"used": 1, "capacity": 1217})
            self.context.run_recognition.return_value = page(*rows).reco_detail
            with self.subTest(texts=texts):
                self.assertFalse(trade.ManualTwoCityBusinessBuyPageReadyAction().run(self.context, page(*rows)))
                self.assertTrue(self.state["market_replan_failed"])
                self.assertNotIn("buy_selection_initial_cargo_load", self.state)
                self.assertNotIn("pre_buy_cleanup", self.state)
                self.click.assert_not_called()

    def test_opening_load_accepts_only_consistent_narrow_confirmation(self):
        rows = [entry("1/1217", 1195, 395), entry("0/1217", 1195, 395)]
        for text, valid in (("0／1217", True), ("1/1217", True), ("1/1199", False), ("1217", False)):
            with self.subTest(text=text):
                self.context.run_recognition.return_value = page(box(text, 1195, 395)).reco_detail
                result, _, probed = trade._manual_two_city_read_buy_page_cargo_load(self.context, rows)
                self.assertTrue(probed)
                self.assertEqual(bool(result), valid)
                if valid:
                    self.assertEqual((result["used"], result["capacity"]), (int(text[0]), 1217))
        result, _, probed = trade._manual_two_city_read_buy_page_cargo_load(
            None, [rows[0], rows[0], dict(rows[1], score=.2)],
        )
        self.assertFalse(probed)
        self.assertEqual(result["used"], 1)

    def test_opening_cart_cannot_supply_its_own_missing_baseline(self):
        self.state.update(current_city="岚心城", buy_on_transfer=True, initial_transfer_pending=True,
                          initial_transfer_source_city="岚心城", initial_transfer_destination_city="修格里城")
        for text in ("1+942/1217", "1217"):
            self.context.run_recognition.return_value = page(
                box("全部取消", 1190, 102), box("买入", 1074, 647), box("790988", 1212, 548),
                box(text, 1195, 395),
            ).reco_detail
            self.state["market_replan_failed"] = False
            with self.subTest(text=text):
                self.assertFalse(trade.ManualTwoCityBusinessSubmitTradeAction().run(self.context, params(side="buy")))
                self.assertNotIn("buy_selection_initial_cargo_load", self.state)
                self.click.assert_not_called()

    def test_split_or_overlapping_cart_is_not_a_clean_initial_inventory(self):
        # The first pair is an actual ADB cart. Its second box repeats
        # the last digit of 703 before the slash.
        for left, right in (("5+703", "3/1170"), ("1+", "941/1096"), ("1+942/1096", "941/1096"),
                            ("1", "941/1096"), ("+", "941/1096"), ("－", "941/1096")):
            fields = [box(left, 1140, 395), box(right, 1205, 395)]
            self.context.run_recognition.return_value = page(*fields).reco_detail
            self.state.update(market_replan_failed=False)
            with self.subTest(left=left, right=right), patch.object(trade, "_manual_two_city_cleanup_switch") as switch:
                self.assertFalse(trade.ManualTwoCityBusinessBuyPageReadyAction().run(self.context, page(*fields)))
                self.assertEqual(self.context.run_recognition.call_args.args[0], "ManualTwoCityBuyPageCargoLoadProbe")
                self.assertTrue(self.state["market_replan_failed"])
                self.assertNotIn("buy_selection_initial_cargo_load", self.state)
                switch.assert_not_called()
        self.click.assert_not_called()

    def test_clean_narrow_read_restores_empty_or_partially_occupied_initial_inventory(self):
        for used in (0, 5, 34):
            with self.subTest(used=used):
                label = f"{used}/1170"
                self.context.run_recognition.return_value = page(box(label, 1190, 395)).reco_detail
                result, _, probed = trade._manual_two_city_read_buy_page_cargo_load(
                    self.context, [entry("5+703", 1140, 395), entry("3/1170", 1205, 395)],
                )
                self.assertTrue(probed)
                self.assertEqual(result["used"], used)
                result, _, probed = trade._manual_two_city_read_buy_page_cargo_load(None, [
                    entry(label, 1190, 395), entry("载货量", 1080, 395), entry("8", 1200, 465),
                    dict(entry("+", 1140, 395), score=.2), entry(".", 1142, 395),
                ])
                self.assertFalse(probed)
                self.assertEqual(result["used"], used)

    def test_mixed_scores_never_promote_cart_suffix_to_opening_inventory(self):
        # MuMu overlapping 703/3 and PC 1096-capacity layouts. Change
        # confidence only on the detached piece, including absent metadata.
        for left, right in (("5+703", "3/1170"), ("1+", "941/1096"),
                            ("１＋", "９４１／１０９６"), ("1", "941/1096"), ("1+942", "2/1096")):
            for score in (.65, .2, None, float("nan")):
                fields = [box(left, 1140, 395, score), box(right, 1205, 395)]
                self.context.run_recognition.reset_mock()
                self.context.run_recognition.return_value = page(*reversed(fields)).reco_detail
                self.state.update(market_replan_failed=False)
                with self.subTest(left=left, score=score), patch.object(trade, "_manual_two_city_cleanup_switch") as switch:
                    self.assertFalse(trade.ManualTwoCityBusinessBuyPageReadyAction().run(self.context, page(*fields)))
                    self.context.run_recognition.assert_called_once()
                    self.assertNotIn("buy_selection_initial_cargo_load", self.state)
                    self.assertNotIn("pre_buy_cleanup", self.state)
                    switch.assert_not_called()
        self.click.assert_not_called()

    def test_only_clean_new_counter_can_resolve_a_partial_opening_load(self):
        mixed = page(box("1+", 1140, 395, .65), box("941/1096", 1205, 395))
        clean = page(box("5/1096", 1205, 395))
        for drawer in (False, True):
            self.context.run_recognition.reset_mock()
            self.context.run_recognition.side_effect = ([mixed.reco_detail] if drawer else []) + [clean.reco_detail]
            with self.subTest(drawer=drawer), patch.object(
                trade, "_manual_two_city_close_buy_book_menu", return_value=(True, []),
            ), patch.object(trade, "_manual_two_city_cleanup_switch") as switch:
                opening = page(*self.book_drawer) if drawer else mixed
                self.assertTrue(trade.ManualTwoCityBusinessBuyPageReadyAction().run(self.context, opening))
                self.assertEqual(self.context.run_recognition.call_count, 1 + int(drawer))
                self.assertEqual(self.state["buy_selection_initial_cargo_load"]["used"], 5)
                switch.assert_not_called()
        self.click.assert_not_called()

    def test_transfer_checkout_and_sell_receipt_cannot_drop_a_weak_numeric_fragment(self):
        self.state.update(initial_transfer_pending=True, buy_selection_initial_cargo_load={"used": 0, "capacity": 1096})
        for left, right in (("1+", "941/1096"), ("3", "0+941/1096")):
            self.context.run_recognition.return_value = page(
                box("全部取消", 1190, 102), box("买入", 1074, 647), box("790988", 1212, 548),
                box(left, 1140, 395, .65), box(right, 1205, 395),
            ).reco_detail
            with self.subTest(left=left):
                preview = trade._manual_two_city_trade_preview(self.context, "buy")
                self.assertIsNone(preview["load"])
        for score in (None, .65, .99):
            for prefix in ("1096-", "１０９６－", "9"):
                entries = [dict(entry(prefix, 1137, 395), score=score), entry("0/1096", 1206, 395)]
                with self.subTest(prefix=prefix, score=score):
                    self.assertIsNone(trade._manual_two_city_sell_inventory(entries, 1096))
        self.click.assert_not_called()

    def test_exchange_field_ignores_the_other_rows_and_weak_isolated_symbols(self):
        # PC #61 had a weak 3 at y=360 above the cargo row.
        sample = page(box("3", 1179, 360, .19), box("-", 1140, 395, .18), box("0/1096", 1210, 395))
        self.assertTrue(trade.ManualTwoCityBusinessBuyPageReadyAction().run(self.context, sample))
        self.assertEqual(self.state["buy_selection_initial_cargo_load"]["used"], 0)
        self.context.run_recognition.assert_not_called()
        self.click.assert_not_called()

    def test_mid_selection_crop_requires_the_entire_delta_or_a_clean_second_crop(self):
        for prefix in ("1+", "１＋", "1", "＋"):
            fields = page(box(prefix, 1140, 395), box("941/1096", 1205, 395)).reco_detail
            raw = trade._ocr_entries_from_detail(fields, include_score=True)
            with self.subTest(prefix=prefix):
                self.assertIsNone(trade._manual_two_city_parse_buy_page_cargo_load(raw))
                self.context.run_recognition.side_effect = [
                    fields, page(box("1+941/1096", 1190, 395)).reco_detail,
                ]
                cargo, _ = trade._manual_two_city_probe_buy_page_cargo_load(self.context, "Check", 1096)
                self.assertEqual((cargo["used"], cargo["capacity"]), (942, 1096))
        for left, right, total in (("1+1095", "5/1096", 1096), ("5+703", "3/1170", 708)):
            fields = page(box(left, 1140, 395), box(right, 1205, 395)).reco_detail
            raw = trade._ocr_entries_from_detail(fields, include_score=True)
            self.assertEqual(trade._manual_two_city_parse_buy_page_cargo_load(raw)["used"], total)

    def test_opening_cart_detection_recovers_only_the_same_load(self):
        self.assertTrue(self.transfer(row=[box("1+942/1217", 1190, 395)], glyph=False))
        self.capture.assert_called_once()
        name, image, pipeline = self.context.run_recognition.call_args.args
        self.assertIs(image, self.image)
        self.assertEqual(pipeline[name]["roi"], [1100, 370, 170, 60])
        self.assertFalse(pipeline[name].get("only_rec"))
        self.click.assert_called_once()

    def test_transfer_never_trims_an_unverified_digit_or_reconstructs_from_plan(self):
        for options in ({"left": "2+942"}, {"right": "211218"}, {"right": "311217"}, {"total": ""},
                        {"glyph": False}, {"glyph": False, "row": [box("1+941/1217", 1190, 395)]},
                        {"glyph": False, "row": [box("1+942/1217", 1190, 395, 0.42)]}):
            with self.subTest(options=options):
                self.assertFalse(self.transfer(**options))
                self.click.assert_not_called()
                self.assertNotIn("buy_selection_verified_cargo_load", self.state)

    def test_haggle_percentage_wide_roi_and_labelled_fallback_use_same_image(self):
        fields = page(box("12.59", 1019, 465)).reco_detail
        row = page(box("砍价幅度", 933, 465), box("12.5%", 1020, 465)).reco_detail
        self.context.run_recognition.side_effect = [fields, row]
        self.assertEqual(trade._manual_two_city_read_buy_haggle_percent(self.context), 12.5)
        self.capture.assert_called_once()
        first, second = self.context.run_recognition.call_args_list
        name, image, pipeline = first.args
        self.assertIs(image, second.args[1])
        self.assertEqual(pipeline[name]["roi"], [988, 446, 68, 33])
        self.assertIsNone(trade._manual_two_city_read_percent_from_texts(["12.59"]))

    def test_haggle_refuses_weak_conflicting_or_unrelated_percentage(self):
        for label, percent, score in (("税率", "12.5%", 1), ("抬价幅度", "12.5%", 0.4),
                                      ("砍价幅度", "13.5%", 1), ("砍价幅度", "12.59", 1)):
            with self.subTest(label=label, percent=percent, score=score):
                self.context.run_recognition.side_effect = [
                    page(box("12.59", 1019, 465)).reco_detail,
                    page(box(label, 930, 465), box(percent, 1020, 465, score)).reco_detail,
                ]
                self.assertIsNone(trade._manual_two_city_read_buy_haggle_percent(self.context))
        self.click.assert_not_called()

    def test_haggle_exit_button_requires_exact_warning_and_full_button(self):
        self.enterContext(patch.object(trade.CustomRecognition, "AnalyzeResult", SimpleNamespace, create=True))
        warning = box("退出后议价幅度将重置，是否继续？", 622, 336)
        confirm = {"text": "确认", "box": [954, 516, 56, 30], "score": .99}
        action = trade.ManualTwoCityBusinessHaggleExitPopupRecognition()
        for rows, allowed in (([warning, confirm], True), ([confirm], False),
                              ([warning, box("确", 963, 536)], False),
                              ([warning, confirm, box("消耗1本", 625, 392, .4)], False),
                              ([warning, {**confirm, "score": .6}], False),
                              ([warning, confirm, box("确定", 922, 493)], False)):
            with self.subTest(rows=rows):
                self.context.run_recognition.return_value = page(*rows).reco_detail
                outcome = action.analyze(self.context, SimpleNamespace(image=self.image))
                self.assertEqual(outcome.box, tuple(confirm["box"]) if allowed else None)
        path = ROOT / "assets/resource/base/pipeline/business/common/state_recovery.json"
        recovery = json.loads(path.read_text("utf8"))
        generic, dedicated = "StateRecoveryConfirmPlainPopup", "StateRecoveryConfirmHaggleExitPopup"
        self.assertEqual(recovery[generic]["recognition"]["param"]["roi"], [300, 240, 680, 320])
        self.assertIn(dedicated, recovery["StateRecoveryStart"]["next"])
        for node in recovery.values():
            choices = node.get("next", [])
            if generic in choices:
                self.assertLess(choices.index(dedicated), choices.index(generic))

    def test_transfer_progress_uses_hud_then_transfer_target_and_never_the_sale_city(self):
        for fields, hud, wanted in [
            ({"initial_transfer_in_progress": True, "initial_transfer_destination_city": "修格里城"}, "", "修格里城"),
            ({"initial_transfer_pending": True, "initial_transfer_destination_city": "修格里城"}, "", "修格里城"),
            ({"trade_phase": "transfer"}, "", "目的地未识别"),
            ({"startup_travel_in_progress": True, "startup_travel_target_city": "岚心城"}, "", "岚心城"),
            ({"initial_transfer_in_progress": True}, "修格里城", "修格里城"),
            ({}, "", "7号自由港"),
        ]:
            with self.subTest(fields=fields), patch.object(trade, "_MANUAL_TWO_CITY_STATE", fields):
                trade._manual_two_city_log_travel_progress({"destination": hud, "remaining_km": 26}, self.leg)
                message = self.log.call_args.args[1]
                self.assertIn(wanted, message)
                if fields:
                    self.assertNotIn("7号自由港", message)

    def cleanup_request(self, frames):
        argv = page(box("预计买入", 924, 103), box("修格里城", 238, 612), box("941/1096", 1196, 395))
        with patch.object(trade, "_manual_two_city_check_stock_before_cleanup", return_value=True), \
                patch.object(trade, "_manual_two_city_click_ocr_text", return_value=(True, ["我要卖"])) as click, \
                patch.object(trade, "_manual_two_city_ocr_entries", side_effect=frames):
            result = trade.ManualTwoCityBusinessBuyPageReadyAction().run(None, argv)
        return result, click.call_count

    def test_unconfirmed_cleanup_is_terminal_before_full_cargo_transfer_or_scan(self):
        buy = frame(entry("预计买入", 924, 103))
        self.assertEqual(self.cleanup_request([buy] * 6), (False, 2))
        self.assertTrue(self.state["market_replan_failed"])
        self.assertTrue(self.state["pre_buy_cleanup"])
        for action in (trade.ManualTwoCityBusinessSkipBuyDueFullCargoAction,
                       trade.ManualTwoCityBusinessInitialTransferNeededAction,
                       trade.ManualTwoCityBusinessProductScanNeededAction):
            self.assertFalse(action().run(None, None))
        path = ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json"
        pipeline = json.loads(path.read_text("utf8"))
        prefix = "ManualTwoCityBusiness"
        self.assertEqual(pipeline[prefix + "BuyPageReady"]["next"][-1], prefix + "SkipBuyDueFullCargo")
        for key in ("SkipBuyDueFullCargo", "InitialTransferNeeded", "ProductScanNeeded", "SellGoodsMissing"):
            self.assertEqual(pipeline[prefix + key]["on_error"][0], prefix + "MarketReplanFailed")

    def test_transfer_rejects_another_station_or_disappearing_cargo_before_selection(self):
        for city, amount in (("7号自由港", "941/1096"), ("修格里城", "94/1096"), ("修格里城", "941/1196")):
            self.state.update(last_verified_purchase={"transfer": True, "cargo_load": {"used": 941, "capacity": 1096}},
                              initial_transfer_destination_city="修格里城", market_replan_failed=False)
            argv = page(box("预计买入", 924, 103), box(city, 238, 612), box(amount, 1196, 395))
            with self.subTest(city=city, amount=amount):
                self.assertFalse(trade.ManualTwoCityBusinessBuyPageReadyAction().run(None, argv))
                self.assertNotIn("pre_buy_cleanup", self.state)
                self.assertTrue(self.state["market_replan_failed"])
                self.assertEqual(self.state["active_leg_index"], 0)
        self.state.update(initial_transfer_pending=True, initial_transfer_source_city="岚心城", market_replan_failed=False)
        self.state.pop("last_verified_purchase")
        self.assertFalse(trade.ManualTwoCityBusinessBuyPageReadyAction().run(None, argv))
        self.click.assert_not_called()

    def test_only_exclusive_old_tab_allows_one_retry(self):
        buy = frame(entry("预计买入", 924, 103))
        sell = frame(entry("预计卖出", 924, 103))
        self.assertEqual(self.cleanup_request([buy] * 3 + [sell]), (True, 2))
        self.assertEqual(self.state["pre_buy_cleanup_cargo"]["used"], 941)
        self.assertFalse(self.state.get("market_replan_failed"))
        with patch.object(trade, "_manual_two_city_click_ocr_text", return_value=(True, ["我要卖"])) as click, \
                patch.object(trade, "_manual_two_city_ocr_entries", return_value=frame()):
            self.assertFalse(trade._manual_two_city_cleanup_switch(None, selling=True)[0])
            click.assert_called_once()

    def test_conflicting_exchange_labels_block_cleanup_without_using_cached_arrival(self):
        self.state.update(last_verified_purchase={"transfer": True, "cargo_load": {"used": 941, "capacity": 1096}},
                          initial_transfer_destination_city="修格里城")
        labels = [box("修格里城", 227, 611), box("7号自由港", 240, 613)]
        buy = page(box("预计买入", 924, 103), box("941/1096", 1196, 395), *labels)
        with patch.object(trade, "_manual_two_city_cleanup_switch") as switch:
            self.assertFalse(trade.ManualTwoCityBusinessBuyPageReadyAction().run(None, buy))
            switch.assert_not_called()
        self.state.update(market_replan_failed=False, pre_buy_cleanup=True, pre_buy_cleanup_city="修格里城",
                          pre_buy_cleanup_cargo={"used": 941, "capacity": 1096})
        sell = page(box("预计卖出", 924, 103), box("941/1096", 1196, 395),
                    box("当前货仓中没有可出售的交易品", 630, 320), *labels)
        with patch.object(trade, "_manual_two_city_clear_top_all_sell_selection") as clear:
            self.assertFalse(trade.ManualTwoCityBusinessSellPageReadyAction().run(None, sell))
            clear.assert_not_called()
        self.state["market_replan_failed"] = False
        self.context.run_recognition.return_value = sell.reco_detail
        self.assertFalse(trade._manual_two_city_cleanup_no_sale(self.context, self.state))
        self.click.assert_not_called()

    def test_missing_or_duplicate_sign_does_not_conflict_with_verified_arrival(self):
        for labels in ([], [box("修格里城", 227, 611), box("修格里城", 240, 613)]):
            argv = page(box("预计买入", 924, 103), box("5/1170", 1196, 395), *labels,
                        box("7号自由港", 227, 510), box("7号自由港", 820, 615), box("7号自由港", 228, 614, .3))
            with self.subTest(labels=labels):
                self.assertTrue(trade.ManualTwoCityBusinessBuyPageReadyAction().run(None, argv))
                self.assertEqual(self.state["current_city"], "修格里城")
                self.assertEqual(self.state["buy_selection_initial_cargo_load"]["used"], 5)
        self.click.assert_not_called()

    def test_select_all_miss_is_not_evidence_of_local_goods(self):
        sell = entry("预计卖出", 924, 103)
        self.assertTrue(self.cleanup_request([frame(sell)])[0])
        action = trade.ManualTwoCityBusinessSellGoodsMissingAction()
        reason = entry("当前货仓中没有可出售的交易品", 630, 320)
        cargo = entry("941/1096", 1196, 395)
        for rows in ([sell, cargo], [sell, cargo, reason, entry("全部取消", 1180, 103)],
                     [sell, reason, entry("8/1096", 1196, 395)]):
            with self.subTest(rows=rows), patch.object(trade, "_manual_two_city_ocr_entries", return_value=frame(*rows)), \
                    patch.object(trade, "_manual_two_city_cleanup_switch") as switch:
                self.assertFalse(action.run(None, None))
                switch.assert_not_called()
                self.assertTrue(self.state["pre_buy_cleanup"])
                self.assertNotIn("pre_buy_cleanup_skip_signature", self.state)
        self.state["market_replan_failed"] = False
        with patch.object(trade, "_manual_two_city_ocr_entries", return_value=frame(sell, cargo, reason)), \
                patch.object(trade, "_manual_two_city_cleanup_switch", return_value=(True, ["预计买入"])):
            self.assertTrue(action.run(None, None))
        self.assertNotIn("pre_buy_cleanup", self.state)
        self.assertIn("pre_buy_cleanup_skip_signature", self.state)

    def test_current_receipt_is_required_even_after_successful_tab_switch(self):
        self.state.update(last_verified_purchase={"transfer": True, "cargo_load": {"used": 941, "capacity": 1096}},
                          initial_transfer_destination_city="修格里城")
        self.assertTrue(self.cleanup_request([frame(entry("预计卖出", 924, 103))])[0])
        preview = {"side": "sell", "target": (1074, 647), "selected": True, "total": 965000, "profit": 65000,
                   "load": {"initial": 941, "delta": 933, "capacity": 1096}}
        with patch.object(trade, "_manual_two_city_trade_preview", return_value=preview), \
                patch.object(trade, "_manual_two_city_read_sell_wallet", return_value=1200000):
            self.assertTrue(trade.ManualTwoCityBusinessSubmitTradeAction().run(None, params(side="sell")))
        action = trade.ManualTwoCityBusinessAfterSellAction()
        for receipt in ({}, {"preview": dict(preview), "total": 965000}, {"preview": preview, "total": 96500}):
            self.state.update(last_sell_settlement={"side": "sell", **receipt}, market_replan_failed=False)
            self.assertFalse(action.run(None, None))
            self.assertTrue(self.state["pre_buy_cleanup"])
        self.state["market_replan_failed"] = False
        trade._manual_two_city_record_settlement("sell", [entry("965000", 655, 543)])
        self.assertTrue(action.run(None, None))
        self.assertNotIn("pre_buy_cleanup", self.state)
        self.assertEqual(self.state["trade_phase"], "buy")
        self.assertEqual(self.state["active_leg_index"], 0)
        argv = page(box("预计买入", 924, 103), box("修格里城", 238, 612), box("8/1096", 1196, 395))
        self.assertTrue(trade.ManualTwoCityBusinessBuyPageReadyAction().run(None, argv))
        self.assertEqual(self.state["buy_selection_initial_cargo_load"]["used"], 8)
        self.click.assert_called_once()

    def test_cleanup_does_not_advance_if_receipt_cannot_be_dismissed(self):
        for response in ((False, ["卖出结算报告"]), RuntimeError("controller stopped")):
            with self.subTest(response=response), patch.object(
                trade, "_manual_two_city_close_settlement_report", side_effect=[response],
            ):
                self.state.update(pre_buy_cleanup=True, market_replan_failed=False)
                self.assertFalse(trade.ManualTwoCityBusinessCloseSellReportAction().run(None, None))
                self.assertTrue(self.state["market_replan_failed"])
                self.assertTrue(self.state["pre_buy_cleanup"])
