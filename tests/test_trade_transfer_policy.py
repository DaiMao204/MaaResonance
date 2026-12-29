"""Offline manual/auto opening station, with independent simulated 1280x720 observations."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_trade_live_followup import box, page
from tests.test_trade_live_checkout import params
from tests.test_trade_runtime_fix import ROOT, trade


PREFIX = "ManualTwoCityBusiness"
SOURCE, START, END = "汇流塔", "海角城", "修格里城"
OPTION = "ManualTwoCityBuyOnTransfer"
NODES = json.loads((ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json").read_text("utf8"))


class TransferPolicyTest(unittest.TestCase):
    def setUp(self):
        self.state = {}
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.enterContext(patch.object(trade, "_append_user_log"))
        self.enterContext(patch.object(trade, "_json_payload"))
        self.enterContext(patch.object(trade.CustomRecognition, "AnalyzeResult", SimpleNamespace, create=True))
        self.enterContext(patch.object(trade, "_manual_two_city_choose_initial_transfer_destination",
                                       return_value={"city": START, "fatigue": 20}))
        self.enterContext(patch.object(trade, "_manual_two_city_strength_from_detail",
                                       return_value=({"remaining": 99}, ["1/100"])))
        self.enterContext(patch.object(trade, "_manual_two_city_strength_enough", return_value=True))
        self.cleanup = self.enterContext(patch.object(trade, "_manual_two_city_cleanup_switch"))
        self.click = self.enterContext(patch.object(trade, "_manual_two_city_click"))
        self.guard = self.enterContext(patch.object(trade, "run_guarded_click", return_value=True))

    def setup_transfer(self, auto, **options):
        self.state.clear()
        leg = {"buy_city": START, "sell_city": END, "goods": ["珍珠"]}
        self.state.update(current_city=SOURCE, trade_phase="buy", auto_route_enabled=auto,
                          task_entry=trade.AUTO_TWO_CITY_TASK_ENTRY if auto else trade.MANUAL_TWO_CITY_TASK_ENTRY,
                          result={"start_city": START, "target_city": END, "summary": {"legs": [leg]},
                                  "available_cities": [START, END]},
                          buy_selection_initial_cargo_load={"used": 8, "capacity": 725}, **options)
        self.click.reset_mock()
        self.guard.reset_mock()

    def test_shared_switch_defaults_to_off_and_preserves_haggle_book_setting(self):
        for source in ("Auto", "Manual"):
            task = json.loads((ROOT / f"assets/resource/tasks/{source}TwoCityBusiness.json").read_text("utf8"))
            self.assertIn(OPTION, task["task"][0]["option"])
        setting = task["option"][OPTION]
        self.assertEqual(setting["default_case"], "No")
        step = PREFIX + "SetBuyOnTransfer"
        self.assertEqual(NODES[PREFIX + "SetUseHaggleBook"]["next"], step)
        self.assertEqual(NODES[step]["next"], PREFIX + "SetWulinyuanEnabled")
        self.assertIs(NODES[step]["action"]["param"]["custom_action_param"]["buy_on_transfer"], False)
        self.assertIs(trade._manual_two_city_defaults()["buy_on_transfer"], False)
        for case in setting["cases"]:
            self.setup_transfer(True, use_haggle_book=True)
            override = case["pipeline_override"][step]["custom_action_param"]
            self.assertTrue(trade.ManualTwoCityBusinessConfigAction().run(None, params(**override)))
            self.assertIs(self.state["buy_on_transfer"], case["name"] == "Yes")
            self.assertTrue(self.state["use_haggle_book"])

    def test_every_preset_explicitly_disables_opening_purchases(self):
        interface = json.loads((ROOT / "assets/interface.json").read_text("utf8"))
        presets = {preset["label"]: task for preset in interface["preset"] for task in preset["task"]
                   if task["name"] in ("AutoTwoCityBusiness", "ManualTwoCityBusiness")}
        self.assertTrue({"一键自动日常", "自动跑商", "手动跑商"}.issubset(presets))
        for task in presets.values():
            self.assertEqual(task["option"].get(OPTION), "No")
        self.assertFalse(presets["一键自动日常"]["enabled"])

    def test_no_purchase_keeps_destination_and_fatigue_checks_without_local_cleanup(self):
        for auto, options in ((False, {}), (True, {}), (False, {"buy_on_transfer": False}),
                              (True, {"buy_on_transfer": True, "exclude_city_001": SOURCE}),
                              (True, {"buy_on_transfer": True, "auto_route_params": {"exclude_cities": [SOURCE]}})):
            with self.subTest(auto=auto, options=options):
                self.setup_transfer(auto, **options)
                frame = page(box(SOURCE, 240, 612), box("预计买入", 924, 103),
                             box("全部买入", 1195, 102), box("650/725", 1190, 395))
                with patch.object(trade, "_manual_two_city_check_stock_before_cleanup", return_value=False) as stock:
                    self.assertTrue(trade.ManualTwoCityBusinessBuyPageReadyAction().run(None, frame))
                    stock.assert_not_called()
                self.cleanup.assert_not_called()
                self.assertFalse(trade.ManualTwoCityBusinessSkipBuyDueFullCargoAction().run(None, None))
                self.assertTrue(trade.ManualTwoCityBusinessInitialTransferNeededAction().run(None, None))
                self.assertTrue(self.state["initial_transfer_pending"])
                self.assertEqual(self.state["initial_transfer_destination_city"], START)
                self.assertTrue(trade.ManualTwoCityBusinessInitialTransferStrengthCheckAction().run(None, frame))
                self.assertFalse(self.state["initial_transfer_pending"])
                self.assertTrue(self.state["initial_transfer_in_progress"])
                self.assertEqual(self.state["trade_phase"], "transfer")
                self.assertEqual(trade._manual_two_city_travel_target_city(), START)
                self.assertTrue(trade.ManualTwoCityBusinessTransferWithoutPurchaseRecognition().analyze(None, None).box)
                self.assertNotIn("trade_preview", self.state)
                self.click.assert_not_called()
        depart = PREFIX + "TransferWithoutPurchase"
        self.assertEqual(NODES[PREFIX + "InitialTransferStrengthCheck"]["next"][0], depart)
        self.assertEqual(NODES[depart]["next"], PREFIX + "ReturnHomeAfterBuy")

    def test_stale_cart_stop_and_guard_failure_do_not_fall_back_to_direct_tap(self):
        for kind in ("stop", "overlay", "conflict", "weak", "button_only", "other_city", "guard_failed"):
            self.setup_transfer(True, buy_on_transfer=True, initial_transfer_pending=True,
                                initial_transfer_source_city=SOURCE, initial_transfer_destination_city=START)
            self.guard.return_value = False
            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=kind == "stop"))
            rows = [box("预计买入", 924, 103), box("全部买入", 1195, 102, .55 if kind == "weak" else .99)]
            if kind == "button_only":
                rows.pop(0)
            if kind == "other_city":
                rows.append(box(END, 240, 612))
            if kind in ("overlay", "conflict"):
                rows.append(box("确认" if kind == "overlay" else "全部取消", 930, 490))
            self.assertFalse(trade.ManualTwoCityBusinessTransferSelectAllAction().run(ctx, page(*rows)))
            self.assertEqual(self.guard.call_count, int(kind == "guard_failed"))
            self.click.assert_not_called()

    def test_insufficient_fatigue_never_implies_transfer_or_purchase(self):
        self.setup_transfer(True)
        self.assertTrue(trade.ManualTwoCityBusinessInitialTransferNeededAction().run(None, None))
        with patch.object(trade, "_manual_two_city_strength_enough", return_value=False), \
                patch.object(trade, "_manual_two_city_strength_recovery_methods", return_value=[]):
            self.assertFalse(trade.ManualTwoCityBusinessInitialTransferStrengthCheckAction().run(None, None))
        self.assertFalse(self.state.get("initial_transfer_in_progress"))
        self.click.assert_not_called()

    def test_selection_and_payment_recheck_permission_independently_after_recovery(self):
        for auto in (False, True):
            for enabled, excluded in ((False, False), (True, True), (True, False)):
                with self.subTest(auto=auto, enabled=enabled, excluded=excluded):
                    options = dict(buy_on_transfer=enabled, initial_transfer_pending=True,
                                   initial_transfer_source_city=SOURCE, initial_transfer_destination_city=START,
                                   exclude_cities=[SOURCE] if excluded else [])
                    allowed = enabled and not excluded
                    self.setup_transfer(auto, **options)
                    frame = page(box("预计买入", 924, 103), box("全部买入", 1195, 102))
                    picker = trade.ManualTwoCityBusinessTransferSelectAllAction()
                    self.assertEqual(picker.run(None, frame), allowed)
                    self.assertEqual(self.guard.call_count, int(allowed))
                    if allowed:
                        self.assertEqual(self.guard.call_args.args[2:], (1195, 102))
                    self.click.assert_not_called()
                    self.setup_transfer(auto, **options)
                    preview = dict(selected=True, target=(1074, 647), side="buy", total=367196,
                                   load=dict(initial=8, delta=473, capacity=725))
                    with patch.object(trade, "_manual_two_city_trade_preview", return_value=preview):
                        ok = trade.ManualTwoCityBusinessSubmitTradeAction().run(None, params(side="buy"))
                    self.assertEqual(ok, allowed)
                    self.assertEqual(self.click.call_count, int(allowed))
        for suffix in ("", "Retry"):
            node = NODES[PREFIX + "InitialTransferTapBuyAll" + suffix]
            self.assertEqual(node["action"]["param"]["custom_action"], "manual_two_city_business_transfer_select_all")
