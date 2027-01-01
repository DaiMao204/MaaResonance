"""Simulated observations in capture order. Never advance a frame on input."""
import json
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from tests.test_trade_live_followup import box, page
from tests.test_trade_runtime_fix import ROOT, trade


class ScanStopTest(unittest.TestCase):
    def setUp(self):
        self.state = dict(product_scan_city="岚心城", product_scan_missing_trade_field_retry_count=1)
        self.swipe = Mock(return_value=NS(wait=lambda: NS(succeeded=True)))
        self.capture = Mock(return_value=NS(wait=lambda: NS(succeeded=False)))
        self.ctx = NS(tasker=NS(stopping=False, controller=NS(post_swipe=self.swipe,
                      post_screencap=self.capture, info={"type": "adb"})))
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.enterContext(patch.object(trade, "_known_buy_goods_for_city", return_value=["坚果", "红茶", "牛奶"]))
        self.log = self.enterContext(patch.object(trade, "_append_user_log"))
        self.enterContext(patch.object(trade, "_json_payload"))
        self.enterContext(patch.object(trade.time, "sleep"))

    def prepare(self):
        return trade.ManualTwoCityBusinessProductScanPrepareAction().run(self.ctx, NS())

    def assert_stopped(self):
        self.assertFalse(self.prepare())
        self.swipe.assert_not_called()
        self.assertNotIn("manual_two_city_product_scan_prepare", [c.kwargs.get("event") for c in self.log.call_args_list])

    def test_failed_captures_pending_order_and_stop_are_input_free(self):
        self.assert_stopped()
        self.state["transaction_verification_required"] = True
        self.assert_stopped()
        self.state.clear()
        self.ctx.tasker.stopping = True
        self.assert_stopped()
        with self.assertRaises(RuntimeError):
            trade._manual_two_city_swipe(self.ctx, (690, 230), (690, 512))
        self.swipe.assert_not_called()

    def test_input_guard_denial_cannot_fall_back_to_unprotected_swipe(self):
        with patch.object(trade, "_manual_two_city_ocr_detail", return_value=self.shelf("红茶")), \
                patch("agent.utils.input_guard.wait_mouse_button_released", return_value=False) as guard:
            self.assert_stopped()
            guard.assert_called_once()

    def shelf(self, good, *extra):
        return page(box("预计买入", 924, 103), box("全部买入", 1190, 102), box(good, 790, 170), *extra).reco_detail

    def test_stopped_during_observation_and_during_input(self):
        def interrupted(*a, **kw):
            self.ctx.tasker.stopping = True
            return self.shelf("红茶")

        with patch.object(trade, "_manual_two_city_ocr_detail", side_effect=interrupted):
            self.assert_stopped()
        self.ctx.tasker.stopping = False

        def stop_after_input():
            self.ctx.tasker.stopping = True
            return NS(succeeded=True)

        self.swipe.return_value = NS(wait=stop_after_input)
        with patch.object(trade, "_manual_two_city_ocr_detail", return_value=self.shelf("红茶")):
            self.assertFalse(self.prepare())
        self.swipe.assert_called_once()

    def test_unknown_and_obscured_frames_are_not_shelves(self):
        for frame in (page(box("红茶", 790, 170)).reco_detail, self.shelf("红茶", box("确认", 790, 450)),
                      self.shelf("红茶", box("重新交易", 642, 360)), self.shelf("其他物品")):
            with self.subTest(frame=frame), patch.object(trade, "_manual_two_city_ocr_detail", return_value=frame):
                self.assert_stopped()

    def test_top_requires_positive_evidence_and_no_unnecessary_swipe(self):
        with patch.object(trade, "_manual_two_city_ocr_detail", return_value=self.shelf("坚果")):
            self.assertTrue(self.prepare())
        self.swipe.assert_not_called()
        with patch.object(trade, "_manual_two_city_ocr_detail", side_effect=[self.shelf("牛奶"), self.shelf("坚果")]):
            self.assertTrue(self.prepare())
        self.swipe.assert_called_once()
        self.swipe.reset_mock()
        with patch.object(trade, "_manual_two_city_ocr_detail", return_value=self.shelf("红茶")):
            self.assertFalse(self.prepare())
        self.swipe.assert_called_once()

    def test_cleanup_blocks_on_lost_source_or_failed_return_before_marking_stock_checked(self):
        for frames in ([page(box("牛奶", 790, 170)).reco_detail],
                       [self.shelf("坚果", box("红茶", 790, 320), box("牛奶", 790, 460)), None]):
            with self.subTest(frames=frames), patch.object(trade, "_manual_two_city_ocr_detail", side_effect=frames):
                self.assertFalse(trade._manual_two_city_check_stock_before_cleanup(self.ctx, self.state, "岚心城"))
                self.assertNotIn("product_scan_stock_checked_leg", self.state)
                self.swipe.assert_not_called()

    def test_priority_resume_lost_page_never_sets_resume(self):
        self.state.update(buy_selection_market_stock={"lots": ["红茶"]}, buy_selection_unread_goods=["红茶"])
        with patch.object(trade, "_manual_two_city_active_leg", return_value={"buy_city": "岚心城"}):
            self.assertFalse(trade.ManualTwoCityBusinessResumeBuyPriorityScanAction().run(self.ctx, NS()))
        self.assertFalse(self.state.get("buy_selection_resume_priority_scan"))
        self.swipe.assert_not_called()

    def test_scan_waits_for_the_list_only_after_the_interruptible_buffer(self):
        nodes = json.loads((ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json").read_text("utf8"))
        prefix = "ManualTwoCityBusinessProductScan"
        scans = {name for name in nodes if name.startswith(prefix + "Scroll")}
        self.assertEqual(scans, {f"{prefix}Scroll{i:03d}" for i in range(1, 8)})
        for i in range(1, 8):
            item = nodes[f"{prefix}Scroll{i:03d}"]
            self.assertEqual(item["next"], f"{prefix}Page{i+1:03d}")
            self.assertEqual(item["on_error"], "RunManualTwoCityBusinessDone")
            params = item["action"]["param"]["custom_action_param"]
            self.assertEqual(params, {"scan": True, "operation": "scan"})
            self.assertEqual(item["post_delay"], 0)
            self.assertEqual(item["post_wait_freezes"], {
                "target": nodes[item["next"]]["recognition"]["param"]["roi"],
                "method": 5, "threshold": .98, "time": 200, "rate_limit": 50, "timeout": 800,
            })
        action = trade.ManualTwoCityBusinessSwipeShelfAction()
        arg = NS(custom_action_param=params, reco_detail=self.shelf("红茶"))
        with patch.object(trade, "_manual_two_city_swipe") as swipe:
            self.assertTrue(action.run(self.ctx, arg))
            swipe.assert_called_once_with(self.ctx, trade.PRODUCT_SCAN_PAGE_SCROLL_BEGIN,
                                          trade.PRODUCT_SCAN_PAGE_SCROLL_END, duration=600, delay=.65)

    def test_stop_in_scan_buffer_cannot_swipe_again(self):
        action = trade.ManualTwoCityBusinessSwipeShelfAction()
        arg = NS(custom_action_param={"operation": "scan", "scan": True}, reco_detail=self.shelf("红茶"))
        with patch.object(trade.time, "sleep", side_effect=lambda _: setattr(self.ctx.tasker, "stopping", True)) as pause:
            self.assertFalse(action.run(self.ctx, arg))
            pause.assert_called_once_with(.1)
            self.assertFalse(action.run(self.ctx, arg))
        self.swipe.assert_called_once()
        self.capture.assert_not_called()

    def test_pipeline_swipes_require_fresh_shelf_and_stop_ends_the_flow(self):
        nodes = json.loads((ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json").read_text("utf8"))
        prefix = "ManualTwoCityBusiness"
        done = "RunManualTwoCityBusinessDone"
        self.assertEqual(nodes[prefix + "ProductScanPrepare"]["on_error"], done)
        self.assertFalse([k for k, n in nodes.items() if isinstance(n.get("action"), dict) and n["action"]["type"] == "Swipe"])
        self.state.update(current_city="岚心城")
        for name in ("ProductScanScroll001", "ScrollBuyGoods001", "BuySelectionResetTop001"):
            item = nodes[prefix + name]
            self.assertEqual(item["on_error"], done)
            self.assertEqual(item["action"]["param"]["custom_action"], "manual_two_city_business_swipe_shelf")
            action = trade.ManualTwoCityBusinessSwipeShelfAction()
            argv = NS(custom_action_param=item["action"]["param"]["custom_action_param"], reco_detail=self.shelf("红茶"))
            self.ctx.tasker.stopping = False
            self.state.pop("market_replan_failed", None)
            self.assertTrue(action.run(self.ctx, argv))
            self.swipe.assert_called_once()
            self.swipe.reset_mock()
            self.ctx.tasker.stopping = True
            self.assertFalse(action.run(self.ctx, argv))
            self.ctx.tasker.stopping = False
            self.state.pop("market_replan_failed", None)
            argv.reco_detail = self.shelf("牛奶", box("确定", 967, 507))
            self.assertFalse(action.run(self.ctx, argv))
            self.swipe.assert_not_called()
