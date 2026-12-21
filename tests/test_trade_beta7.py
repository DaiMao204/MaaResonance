from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from maa_resonance.logic.profile_parser import parse_account_uid
from tests import test_trade_book_exhaustion_regression as books
from tests.test_trade_runtime_fix import trade


class TradeBeta7Test(unittest.TestCase):
    def test_uid_split_asset_requires_drawer(self):
        self.assertIsNone(parse_account_uid(["资产", "1234567890"]))
        self.assertEqual(parse_account_uid(["UID", "1234567890", "资产", "9876543210"]), "1234567890")

    def test_ambiguous_instances_decrement_only_current_run(self):
        for name in (trade.AUTO_TWO_CITY_TASK_ENTRY, trade.MANUAL_TWO_CITY_TASK_ENTRY):
            def task(count):
                return {"tasks": [{"taskName": name, "optionValues": {"ManualTwoCityMedicineLimits":
                            {"values": {"lollipop_use_limit": str(count)}}}}]}
            config = {"instances": [task(3), task(9)]}
            path = Mock()
            path.exists.return_value = True
            path.read_text.return_value = json.dumps(config)
            for api in (None, "mock://config"):
                state = {"task_entry": name, "lollipop_use_limit": 3}
                with self.subTest(task=name, api=api), (
                    patch.object(trade, "_mxu_find_config_api", return_value=(api, {}))
                ), patch.object(trade, "_mxu_http_json", return_value=deepcopy(config)) as http, (
                    patch.object(trade, "_fatigue_option_config_paths", return_value=[path])
                ), patch.object(trade, "_append_user_log"):
                    trade._manual_two_city_resource_used(state, "提神棒棒糖", "medicine")
                self.assertEqual(state["lollipop_use_limit"], 2)
                path.write_text.assert_not_called()
                self.assertTrue(all(call.kwargs.get("method", "GET") == "GET" for call in http.call_args_list))

    def test_failed_capture_and_click_cannot_authorize_trade(self):
        controller = Mock()
        ctx = SimpleNamespace(tasker=SimpleNamespace(controller=controller), run_recognition=Mock())
        with patch.dict(trade._MANUAL_TWO_CITY_STATE, {"trade_phase": "buy"}, clear=True):
            for receipt in (SimpleNamespace(succeeded=False), SimpleNamespace(), None):
                controller.post_screencap.return_value.wait.return_value = receipt
                self.assertFalse(trade._manual_two_city_click_ocr_text(ctx, "Confirm", ["确认"], fallback=(22, 33))[0])
                ctx.run_recognition.assert_not_called()
                controller.post_click.assert_not_called()
            entry = {"text": "确认", "center_x": 50, "center_y": 60}
            with patch.object(trade, "_manual_two_city_ocr_entries", return_value=(True, [entry], ["确认"])):
                for receipt in (SimpleNamespace(succeeded=False), None):
                    controller.post_click.return_value.wait.return_value = receipt
                    self.assertFalse(trade._manual_two_city_click_ocr_text(ctx, "Confirm", ["确认"], delay=0)[0])

    def test_trade_interrupted_with_guard_enabled_or_disabled_stops_before_any_more_input(self):
        from agent.utils import network_guard
        from tests.test_network_guard import _make_network_popup_bgr
        image = _make_network_popup_bgr()
        for phase in ("buy", "sell"):
            for status in ("reconnected", "restarted_to_lobby", "stopped", "clean"):
                state = {"trade_phase": phase}
                ctx = SimpleNamespace(tasker=SimpleNamespace(controller=Mock()))
                with ExitStack() as stack:
                    stack.enter_context(patch.object(trade, "_MANUAL_TWO_CITY_STATE", state))
                    stack.enter_context(patch.object(trade, "_manual_two_city_raw_screencap", return_value=image))
                    stack.enter_context(patch.object(network_guard, "handle_network_poor_popup", return_value=(image, status)))
                    stack.enter_context(patch.object(network_guard, "detect_network_poor_popup", return_value=(True, None)))
                    stop = stack.enter_context(patch.object(network_guard, "request_task_stop"))
                    stack.enter_context(patch.object(trade, "_append_user_log"))
                    self.assertIsNone(trade._manual_two_city_screencap(ctx))
                    self.assertIsNone(trade._manual_two_city_screencap(ctx))
                    with self.assertRaises(RuntimeError):
                        trade._manual_two_city_click(ctx, (10, 10), 0)
                    self.assertEqual(state["terminal_status"], "failed")
                    stop.assert_called_once_with(ctx)
                    ctx.tasker.controller.post_click.assert_not_called()

    def test_all_buy_requires_current_button_and_successful_receipt(self):
        ctx = Mock()
        entry = {"text": "全部买入", "center_x": 1192, "center_y": 104}
        with patch.dict(trade._MANUAL_TWO_CITY_STATE, clear=True), patch.object(trade, "_manual_two_city_ocr_entries") as ocr:
            ocr.return_value = False, [], []
            with self.assertRaises(RuntimeError):
                trade._manual_two_city_click_top_all_buy_target(ctx)
            ctx.tasker.controller.post_click.assert_not_called()
            ocr.return_value = True, [entry], ["全部买入"]
            receipt = ctx.tasker.controller.post_click.return_value.wait.return_value
            receipt.succeeded = False
            with self.assertRaises(RuntimeError):
                trade._manual_two_city_click_top_all_buy_target(ctx)
            receipt.succeeded = True
            self.assertEqual(trade._manual_two_city_click_top_all_buy_target(ctx), (1192, 104))

    def test_rejected_shelf_selection_blocks_cart_confirmation(self):
        state = {}
        route = {"buy_city": "海角城", "goods": ["珍珠"], "goods_detail": [{"name": "珍珠", "num": 50}]}
        ctx = Mock()
        ctx.tasker.stopping = False
        ctx.tasker.controller.post_click.return_value.wait.return_value.succeeded = False
        row = {"text": "珍珠", "center_x": 670, "center_y": 220}
        with ExitStack() as stack:
            for name, value in (("_manual_two_city_state", state), ("_manual_two_city_active_leg", route),
                                ("_manual_two_city_set_active_leg_by_visible_goods", route),
                                ("_manual_two_city_configured_locked_goods", []), ("_ocr_entries", [row]),
                                ("_manual_two_city_probe_buy_page_cargo_load", ({"used": 0, "capacity": 100}, []))):
                stack.enter_context(patch.object(trade, name, return_value=value))
            stack.enter_context(patch.object(trade, "_append_user_log"))
            stack.enter_context(patch.object(trade, "_json_payload"))
            self.assertFalse(trade.ManualTwoCityBusinessSelectBuyGoodsAction().run(ctx, None))
            self.assertIn("buy_selection_quick_cancel_failed", state)
            ctx.tasker.controller.post_click.assert_called_once_with(670, 220)

    def test_book_confirmation_no_inventory_change_or_unreadable_zero_is_pending(self):
        class Dialog(books.BookDialog):
            def click_text(self, ctx, name, expected, **kw):
                if self.owned == 8 and "确认" in expected:
                    self.overlay = ""
                    return True, expected
                return super().click_text(ctx, name, expected, **kw)

            def ocr(self, ctx, name, expected, **kw):
                if name.endswith("Counter") and self.owned == 0:
                    return False, [], []
                return super().ocr(ctx, name, expected, **kw)

        for inventory in (1, 8):
            ui = Dialog(inventory, menu_readable=False)
            fixture = books.BookExhaustionRegressionTest()
            fixture.setUp()
            with ExitStack() as stack:
                fixture.patch_books(stack, ui)
                action = trade.ManualTwoCityBusinessUseBuyBooksAction()
                self.assertFalse(action.run(None, None))
                self.assertFalse(action.run(None, None))
                self.assertEqual(fixture.usage()["used"], 0)
                self.assertIn("pending_confirmation", fixture.usage())
                self.assertLessEqual(len(ui.confirmed), 1)

    def test_departure_recovers_without_rebuy_and_unverified_popup_is_failure(self):
        for mode in ("one_round", "until_fatigue_exhausted"):
            for ready in (True, False):
                state = {"run_mode": mode, "use_bento": True}
                def recover(_context, _argv):
                    state["strength_recovery_last_resource"] = "便当"
                    return True
                with ExitStack() as stack:
                    stack.enter_context(patch.object(trade, "_manual_two_city_state", return_value=state))
                    stack.enter_context(patch.object(trade, "_manual_two_city_active_leg", return_value={"tired": 22}))
                    stack.enter_context(patch.object(trade, "_manual_two_city_ocr_entries", return_value=(ready, [], [])))
                    stack.enter_context(patch.object(trade, "_manual_two_city_read_strength_status_with_retry",
                                                     return_value=({"remaining": 3}, [])))
                    use = stack.enter_context(patch.object(trade.ManualTwoCityBusinessRecoverStrengthOnceAction, "run", side_effect=recover))
                    stack.enter_context(patch.object(trade, "_append_user_log"))
                    stack.enter_context(patch.object(trade, "_json_payload"))
                    action = trade.ManualTwoCityBusinessDepartFatiguePopupAction()
                    self.assertTrue(action.run(None, None))
                    if ready:
                        self.assertEqual(state["recovery_target"], "depart")
                        self.assertTrue(action.run(None, None))
                        self.assertEqual(use.call_count, 1)
                    self.assertEqual(state["terminal_status"], "failed")
                    self.assertFalse(state["recovery_target"])
        pipeline = json.loads((Path(trade.PROJECT_ROOT) / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json").read_text("utf-8"))
        route = pipeline["ManualTwoCityBusinessDepartFatiguePopup"]["next"][0]
        self.assertEqual(pipeline[route]["custom_recognition_param"], {"target": "depart"})
        self.assertEqual(pipeline[route]["next"], "StateRecoveryStart")
