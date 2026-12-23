"""PC 2026-12-22 14:10:02, Win32BackgroundCursorPos, logical 1280x720.

Frames 258..261 are shelf-only OCR from the original DLL. The original tap
at (813,379) fell between 258 and 259 and left 555/1096 unchanged. Reuse
the recorded motion without that tap. Only the positive post-tap cargo,
synthetic recognition IDs and explicit counterexamples are simulated.
MuMu ADB 12:57:47 frames 657/658 and cargo are real (720p logical).
Only the soap row is planned in that control to isolate the repeated read.

PC 2026-12-23 15:36:01, Win32BackgroundCursorPos, 1280x720 logical.
The return leg stopped before tapping 扇贝. Frames 434..438 are native
shelf OCR. Frames 439, 440 and after were read offline from the same
run with the same packaged DLL and ROI. No checkout was submitted.
The repeated final frame, post-tap loads and recognition IDs are simulated.
"""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_trade_goods_identity import replay
from tests.test_trade_runtime_fix import trade


FRAMES = json.loads(Path(__file__).with_name("fixtures").joinpath("trade_shelf_scroll.json").read_text("utf8"))
RETURN = json.loads(Path(__file__).with_name("fixtures").joinpath("trade_shelf_settle_pc.json").read_text("utf8"))
LOTS = {"象拔蚌": 54, "陨铁矿": 101, "玄武岩": 126, "扇贝": 161, "竹荚鱼": 107, "水泥": 176}


class MovingShelfTest(unittest.TestCase):
    def setUp(self):
        selected = dict(list(LOTS.items())[:-1])
        leg = dict(buy_city="远星大桥", sell_city="海角城", goods=list(LOTS), restock=0,
                   goods_detail=[dict(name=k, num=v) for k, v in LOTS.items()])
        self.leg = leg
        self.state = dict(
            result={"market": {"source": "live"}}, trade_phase="buy", buy_selection_had_cargo=True,
            selected_buy_goods=list(selected), selected_buy_goods_actual_load=selected,
            buy_selection_last_cargo_load={"used": 555, "capacity": 1096},
            buy_selection_market_stock=dict(lots=LOTS.copy(), initial_used=6, capacity=1096,
                                            expected_load=725, restock=0, unseen_goods=[]),
        )
        self.ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.enterContext(patch.object(trade, "_manual_two_city_set_active_leg_by_visible_goods", return_value=leg))
        self.enterContext(patch.object(trade, "_manual_two_city_active_leg", return_value=leg))
        self.enterContext(patch.object(trade, "_manual_two_city_configured_locked_goods", return_value=[]))
        self.enterContext(patch.object(trade, "_manual_two_city_update_product_status"))
        self.enterContext(patch.object(trade, "_json_payload"))
        self.enterContext(patch.object(trade, "_manual_two_city_product_locked_after_click", return_value=(False, [])))
        self.log = self.enterContext(patch.object(trade, "_append_user_log"))
        self.tap = self.enterContext(patch.object(trade, "_manual_two_city_click"))
        self.read = self.enterContext(patch.object(trade, "_manual_two_city_ocr_detail"))
        self.cargo = self.enterContext(patch.object(trade, "_manual_two_city_probe_buy_page_cargo_load_with_retry"))

    def play(self, readings, after=731, *, first=None, loads=None):
        self.cargo.side_effect = [({"used": n, "capacity": 1096}, [], []) for n in (loads or (555, after))]
        timeline = iter(enumerate(readings, 1))

        def observe(*args, **kwargs):
            index, frame = next(timeline)
            if frame is None:
                return None
            if frame == "stop":
                self.ctx.tasker.stopping = True
                frame = "258"
            if frame == "disconnect":
                self.state["transaction_verification_required"] = True
                frame = "258"
            detail = replay(FRAMES[frame] if isinstance(frame, str) else frame).reco_detail
            detail.reco_id = 900 + index
            return detail

        self.read.side_effect = observe
        result = trade.ManualTwoCityBusinessSelectBuyGoodsAction().run(self.ctx, replay(first or FRAMES["258"], 2))
        self.records = [c.kwargs["data"] for c in self.log.call_args_list
                        if c.kwargs.get("event") == "manual_two_city_buy_good_click"]
        return result

    def return_leg(self, tail):
        selected = {"象拔蚌": 54, "陨铁矿": 101, "索具": 76, "玄武岩": 126}
        lots = {**selected, "扇贝": 161, "水泥": 176}
        self.leg.update(goods=list(lots), goods_detail=[dict(name=k, num=v) for k, v in lots.items()])
        self.state.update(
            selected_buy_goods=list(selected), selected_buy_goods_actual_load=selected,
            buy_selection_last_cargo_load={"used": 366, "capacity": 1096},
            buy_selection_market_stock=dict(lots=lots, initial_used=9, capacity=1096,
                                            expected_load=694, restock=0, unseen_goods=[]),
        )
        sequence = [RETURN[str(i)] for i in range(435, 439)]
        return self.play(sequence + tail, first=RETURN["434"], loads=(366, 527, 703))

    def test_pc_return_waits_for_sixth_read_and_uses_each_new_title(self):
        self.assertTrue(self.return_leg([RETURN["439"], RETURN["440"], RETURN["after"], RETURN["after"]]))
        self.assertEqual([c.args[1] for c in self.tap.call_args_list], [(812, 178), (813, 296)])
        self.assertEqual([(r["good"], r["reco_id"], r["before_used"], r["after_used"]) for r in self.records],
                         [("扇贝", 906, 366, 527), ("水泥", 908, 527, 703)])
        self.assertEqual(self.read.call_count, 8)

    def test_pc_return_stop_before_shelf_settles(self):
        self.assertFalse(self.return_leg(["stop"]))
        self.assertEqual(self.read.call_count, 5)
        self.assert_stopped()
        self.assertNotIn("扇贝", self.state["selected_buy_goods_actual_load"])

    def test_late_stable_frame_cannot_bypass_four_second_deadline(self):
        with patch.object(trade, "time") as clock:
            clock.monotonic.side_effect = [0, .2, .5, .8, 1.1, 1.4, 4.0]
            self.assertFalse(self.return_leg([RETURN["439"], RETURN["440"]]))
        self.assertEqual(self.read.call_count, 6)
        self.assert_stopped()

    def test_pc_cement_uses_final_frame_and_receipt(self):
        self.assertTrue(self.play(["259", "260", "261"]))
        self.tap.assert_called_once_with(self.ctx, (813, 334), 0.35)
        self.assertEqual(self.read.call_count, 3)
        row, = self.records
        self.assertEqual((row["good"], row["reco_id"], row["target"]), ("水泥", 903, [813, 334]))
        self.assertTrue(row["node"].startswith("ManualTwoCityBusinessSelectBuyGoodsPage"))
        self.assertEqual((row["before_used"], row["after_used"], row["cargo_delta"]), (555, 731, 176))
        self.assertEqual(self.state["selected_buy_goods_actual_load"], LOTS)
        self.assertEqual(self.state["buy_selection_no_delta_goods"], [])

    def test_no_delta_never_replays_the_tap_or_credits_the_load(self):
        self.play(["259", "260", "261"], after=555)
        self.tap.assert_called_once_with(self.ctx, (813, 334), 0.35)
        self.assertEqual([r["result"] for r in self.records], ["no_delta"])
        self.assertNotIn("水泥", self.state["selected_buy_goods_actual_load"])

    def test_mumu_stable_shelf_needs_only_one_fresh_read(self):
        self.leg.update(buy_city="云岫桥基地", sell_city="岚心城", goods=["肥皂"],
                        goods_detail=[dict(name="肥皂", num=221)])
        self.state.clear()
        self.state.update(trade_phase="buy", auto_route_enabled=True)
        self.cargo.side_effect = [({"used": n, "capacity": 1217}, [], []) for n in (832, 1053)]
        fresh = replay(FRAMES["658"], 3).reco_detail
        fresh.reco_id = 658
        self.read.return_value = fresh
        self.assertTrue(trade.ManualTwoCityBusinessSelectBuyGoodsAction().run(self.ctx, replay(FRAMES["657"], 3)))
        self.tap.assert_called_once_with(self.ctx, (814, 591), 0.35)
        self.read.assert_called_once()
        self.assertEqual(self.state["selected_buy_goods_actual_load"], {"肥皂": 221})
        row, = [c.kwargs["data"] for c in self.log.call_args_list
                if c.kwargs.get("event") == "manual_two_city_buy_good_click"]
        self.assertEqual((row["mode"], row["reco_id"], row["cargo_delta"]), ("auto", 658, 221))

    def test_fresh_lock_vetoes_visible_title(self):
        self.assertFalse(self.play([FRAMES["258"] + [["需要解锁", [575, 413, 80, 22], .99]]]))
        self.assert_stopped()

    def test_fresh_low_confidence_name(self):
        weak = [[name, box, .4 if name == "水泥" else score] for name, box, score in FRAMES["258"]]
        self.assertFalse(self.play([weak]))
        self.assert_stopped()

    def test_moving_until_budget_exhausted(self):
        self.assertFalse(self.play(["259", "260"] * 4))
        self.assertEqual(self.read.call_count, 8)
        self.assert_stopped()

    def test_missing_screen(self):
        self.assertFalse(self.play([None] * 5))
        self.assert_stopped()

    def test_conflicting_name(self):
        self.assertFalse(self.play([FRAMES["258"] + [["扇贝", [793, 368, 41, 22], .99]]] * 5))
        self.assert_stopped()

    def test_overlay(self):
        self.assertFalse(self.play([FRAMES["258"] + [["确认", [620, 470, 42, 22], .99]]] * 5))
        self.assert_stopped()

    def test_book_prompt_without_confirm_button_in_shelf_roi(self):
        prompt = ["是否使用进货书增加交易品库存", [540, 430, 250, 24], .99]
        self.assertFalse(self.play([FRAMES["258"] + [prompt]]))
        self.assert_stopped()

    def test_only_target_row_depleted(self):
        self.assertFalse(self.play([FRAMES["258"] + [["已售罄", [543, 423, 50, 24], .99]]]))
        self.assert_stopped()

    def test_stop_during_observation(self):
        self.assertFalse(self.play(["stop"]))
        self.assert_stopped()

    def test_interrupted_transaction(self):
        self.assertFalse(self.play(["disconnect"]))
        self.assertTrue(self.state["transaction_verification_required"])
        self.assert_stopped()

    def assert_stopped(self):
        self.tap.assert_not_called()
        self.assertFalse(self.records)
        self.assertTrue(self.state["market_replan_failed"])
        self.assertNotIn("水泥", self.state["selected_buy_goods_actual_load"])
        self.assertNotIn("水泥", self.state.get("buy_selection_no_delta_goods", []))
        self.cargo.assert_called_once()
