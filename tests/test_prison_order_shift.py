"""2026-12-22 热修 b753ccb，PC 后台移光标与 MuMu ADB 各一次真实免费删除。

1920×1080 输入转为 1280×720。保留进入、选中、删除后的原生 OCR 和所需 BGR 窄条。
按实测首扫重建身份，模拟零库存、导航和单槽授权。反例只替换明确指出的读数。
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import prison_plan_action as action


class ShiftedOrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = np.load(Path(__file__).parent / "fixtures/prison_order_shift.npz", allow_pickle=False)
        cls.addClassCleanup(cls.samples.close)

    def setup_case(self, device):
        self.idx = 5 if device == "pc" else 2
        self.ocr = json.loads(str(self.samples[device + "_ocr"]))
        self.scan = [
            action.PrisonOrder(item_name=name, quantity=qty, slot_number=i, stock_owned=0,
                               stock_source="screen", stock_for_planning_only=only)
            for i, (name, qty, only) in enumerate(json.loads(str(self.samples[device + "_scan"])), 1)
        ]
        self.frames = {}
        for step in ("initial", "selected", "after"):
            frame = np.zeros((720, 1280, 3), np.uint8)
            frame[640:656, 814:874] = self.samples[f"{device}_{step}_stock"]
            for crop, (_, y) in zip(self.samples[f"{device}_{step}_rows"], action.ORDERS_SLOT_POINTS):
                frame[y-20:y+20, 1100:1180] = crop
            self.frames[step] = frame
        self.context = SimpleNamespace(run_recognition=self.recognize)

    def recognize(self, node, image, override):
        if "OrdDock" in node:
            return SimpleNamespace(all_results=[], filtered_results=[])
        if image is self.frames["initial"]:
            key = "Slots"
        else:
            key = max((k for k in self.ocr if k != "Slots" and node.endswith(k)), key=len)
        return SimpleNamespace(**self.ocr[key])

    def execute(self):
        snapshot = SimpleNamespace(
            wallet=SimpleNamespace(coins=0, huashi=0),
            prison=SimpleNamespace(level=60, finished_warehouse_cap=8500, finished_warehouse_used=0,
                                   work_tickets=0, active_orders=self.scan))
        config = action.resolve_prison_runtime_config(dict(
            exec_mode="execute_safe_auto", auto_scope="custom",
            modules_ui_configured=True, mod_pick_order_delete_free=True))
        taps, back = Mock(return_value=True), Mock(return_value=True)
        first = self.frames["initial"]
        point = action.ORDERS_SLOT_POINTS[self.idx]
        with patch.multiple(
            action, _enter_daily_orders_screen=Mock(return_value=(first, True, False, False)),
            _unlocked_order_slot_points=Mock(return_value=[(self.idx, point)]),
            safe_screencap=Mock(side_effect=list(self.frames.values())), is_stopping=Mock(return_value=False),
            sleep_with_stop=Mock(return_value=True), tap_point=taps, _back_to_prison_overview=back,
            _ensure_on_prison_overview=Mock(return_value=True),
        ):
            receipt = action._execute_safe_auto_actions(
                self.context, snapshot=snapshot, prison_report=SimpleNamespace(phase="rush_leveling"),
                execution_plan=SimpleNamespace(reserve_coins=0), auto_scope="custom", prefix="T",
                orders_scanned=True, scanned_orders=self.scan, runtime_config=config)
        self.assertEqual([c.args[2] for c in taps.call_args_list], [point, (646, 666)])
        self.assertEqual(back.call_count, int(not receipt.interrupted_reason))
        return receipt

    def test_both_devices_remove_only_verified_card_and_renumber_later_orders(self):
        for device in ("pc", "adb"):
            with self.subTest(device=device):
                self.setup_case(device)
                receipt = self.execute()
                self.assertFalse(receipt.interrupted_reason)
                self.assertIsNone(receipt.unverified_daily_order)
                self.assertEqual([row.action_type for row in receipt.executed], ["order_delete_free"])
                target = self.scan[self.idx]
                self.assertEqual(receipt.completed_daily_orders, [(self.idx + 1, target.item_name, target.quantity)])
                others = [target.model_copy(update=change) for change in (
                    {"order_type": "weekly"}, {"stock_source": "manual", "slot_number": 8})]
                expected = [o.model_copy(update={"slot_number": i}) for i, o in
                            enumerate(self.scan[:self.idx] + self.scan[self.idx+1:], 1)]
                saved = type(receipt).model_validate_json(receipt.model_dump_json())
                self.assertEqual(saved.remaining_orders(self.scan + others), expected + others)
                self.assertEqual([o.slot_number for o in self.scan], list(range(1, 9)))

    def test_partial_stale_ambiguous_or_weak_receipts_never_replay(self):
        for device in ("pc", "adb"):
            for mode in ("stale", "missing", "unrelated", "prefix", "conflict", "weak"):
                with self.subTest(device=device, mode=mode):
                    self.setup_case(device)
                    pre = self.ocr[f"CurrentSlots{self.idx}_0"]
                    post = self.ocr[f"DelSlots{self.idx}_0"]
                    for key, rows in post.items():
                        before = pre[key]
                        tail = self.scan[-1].item_name
                        target = self.scan[self.idx].item_name
                        if mode == "stale":
                            post[key] = before
                        elif mode == "missing":
                            post[key] = [e for e in rows if e["text"] != tail]
                        elif mode == "unrelated":
                            post[key] = ([e for e in before if e["text"] != tail]
                                         + [e for e in rows if e["text"] == "订单调度中"])
                        elif mode == "prefix":
                            post[key] = [dict(e, text="法兰绒") if e["text"] == self.scan[0].item_name else e for e in rows]
                        elif mode == "conflict":
                            post[key] = rows + [e for e in before if e["text"] == target]
                        elif mode == "weak":
                            post[key] = [dict(e, score=.4) if e["text"] == "订单调度中" else e for e in rows]
                    receipt = self.execute()
                    self.assertTrue(receipt.interrupted_reason)
                    self.assertFalse(receipt.executed)
                    self.assertFalse(receipt.completed_daily_orders)
                    self.assertIsNone(receipt.remaining_orders(self.scan)[self.idx].stock_owned)

    def test_moving_queue_uses_original_ids_and_stops_on_lost_final_receipt(self):
        # 模拟第 6、7 两单依次完成，末单前移后回执丢失。三次均在第 6 行操作。
        self.setup_case("pc")
        dispatch = "订单调度中"
        source = tuple(o.item_name for o in self.scan)
        layouts = [source[:5] + source[5+i:] + (dispatch,) * i for i in range(3)]
        cards = [dict(item_name=o.item_name, quantity=o.quantity, stock_owned=0, deliverable=False,
                      _slot_titles=layout) for o, layout in zip(self.scan[5:], layouts)]
        images = iter([source, "select6", layouts[1], "select7", layouts[2], "select8", None])

        def read(context, frame, node, roi):
            if "Slots" in node:
                return [dict(text=name, box=[1100, y - 10, 105, 20], score=.99)
                        for name, (_, y) in zip(frame, action.ORDERS_SLOT_POINTS)]
            if "DelBtn" in node:
                return [dict(text="删除订单", box=[596, 656, 100, 20], score=.99)]
            return []

        taps = Mock(return_value=True)
        with patch.multiple(
            action, _enter_daily_orders_screen=Mock(return_value=(source, True, False, False)),
            _unlocked_order_slot_points=Mock(return_value=list(enumerate(action.ORDERS_SLOT_POINTS))[5:]),
            safe_screencap=Mock(side_effect=images), is_stopping=Mock(return_value=False),
            sleep_with_stop=Mock(return_value=True), tap_point=taps,
            _read_daily_order_card=Mock(side_effect=cards), _order_action_ocr=Mock(side_effect=read),
            _order_popup=Mock(return_value=""),
            evaluate_black_moon_order=Mock(return_value=Mock(action="delete_free")),
        ):
            state = action._ExecState(0, 0, 0, 0)
            action._exec_deliver_orders(self.context, state, SimpleNamespace(prison=None), "rush_leveling", "T", self.scan)
        self.assertEqual([c.args[2] for c in taps.call_args_list], [(1165, 490), (646, 666)] * 3,
                         (state.completed_daily_orders, state.interrupted_reason, state.skipped))
        self.assertEqual(state.completed_daily_orders, [(6, "岚心锦服", 180), (7, "冲锋衣", 120)])
        self.assertEqual(state.shifted_daily_order_slots, [6, 7])
        self.assertTrue(state.interrupted_reason)
        self.assertEqual(state.unverified_daily_order, (8, "雪金锦袍", 120))
        receipt = action.PrisonRunReceipt(
            mode="execute_safe_auto", completed_daily_orders=state.completed_daily_orders,
            shifted_daily_order_slots=state.shifted_daily_order_slots,
            unverified_daily_order=state.unverified_daily_order)
        remaining = receipt.remaining_orders(self.scan)
        self.assertEqual(remaining[:5], self.scan[:5])
        self.assertEqual(len(remaining), 6)
        self.assertEqual((remaining[-1].slot_number, remaining[-1].stock_owned), (6, None))

    def test_adjacent_same_titles_and_non_tail_dispatch_are_ambiguous(self):
        d = "订单调度中"
        before = ("甲", "甲", "乙", "丙", "丁", "戊", "己", "庚")
        after = before[1:] + (d,)
        for index in (0, 1):
            self.assertFalse(action.confirmed_order_shift(before, after, index))
        gap = before[:4] + (d,) + before[5:]
        self.assertFalse(action.confirmed_order_shift(gap, gap[:2] + gap[3:] + (d,), 2))

    def test_changed_order_on_reentry_blocks_all_submissions(self):
        self.setup_case("pc")
        self.scan[0].item_name = "防弹背心"
        taps = Mock(return_value=True)
        first = self.frames["initial"]
        with patch.multiple(
            action, _enter_daily_orders_screen=Mock(return_value=(first, True, False, False)),
            safe_screencap=Mock(return_value=first), is_stopping=Mock(return_value=False),
            tap_point=taps, _back_to_prison_overview=Mock(return_value=True),
        ):
            state = action._ExecState(0, 0, 0, 0)
            action._exec_deliver_orders(self.context, state, SimpleNamespace(), "rush_leveling", "T", self.scan)
        taps.assert_not_called()
        self.assertTrue(state.skipped)

    def test_snapshot_and_final_report_use_reordered_screen_rows(self):
        self.setup_case("pc")
        first = self.frames["initial"]
        params = dict(exec_mode="execute_safe_auto", scan_subpages=True, auto_scope="custom",
                      modules_ui_configured=True, mod_pick_order_delete_free=True, auto_open_report=False)
        points = list(enumerate(action.ORDERS_SLOT_POINTS))
        cards = [(i, point, self.scan[i].model_dump()) for i, point in points]
        taps = Mock(side_effect=lambda _, node, pt: not node.endswith("TapWarehouse"))
        with TemporaryDirectory() as folder, patch.multiple(
            action, ROOT_PATH=Path(folder), _resolve_plan_params=Mock(return_value=params),
            _navigate_lobby_to_prison=Mock(return_value=(True, "999999", {}, "ok_drawer")),
            _confirm_overview=Mock(return_value=True),
            _scan_prison_grid=Mock(return_value=({"level": 60}, [], {"buildings": {}})),
            _is_on_prison_overview=Mock(return_value=True), _ensure_on_prison_overview=Mock(return_value=True),
            _scan_exchange_shop_overview=Mock(return_value=({}, [])), _return_prison_to_lobby=Mock(return_value=True),
            _enter_daily_orders_screen=Mock(return_value=(first, True, False, False)), _read_exit_power=Mock(return_value=None),
            _unlocked_order_slot_points=Mock(side_effect=[points, [points[self.idx]]]),
            _scan_daily_orders_slots=Mock(return_value=cards), _back_to_prison_overview=Mock(return_value=True),
            safe_screencap=Mock(side_effect=[first] * 3 + list(self.frames.values()) + [None]),
            is_stopping=Mock(return_value=False), sleep_with_stop=Mock(return_value=True), tap_point=taps,
            _push_complete_focus=Mock(), _open_report_in_browser=Mock(),
        ):
            result = action.PrisonPlanScanAction._run_scan(None, self.context, SimpleNamespace())
            self.assertTrue(result.success)
            self.assertEqual(sum("ExecOrdDelete" in c.args[1] for c in taps.call_args_list), 1)
            reports = Path(folder) / "config/planning"
            stored = action.load_merged_module_snapshot(reports / "prison_state_999999.json")
            report = json.loads((reports / "latest_report_999999.json").read_text("utf8"))
            self.assertEqual(report["run_receipt"]["shifted_daily_order_slots"], [6])
            expected = [(i, o.item_name, o.quantity) for i, o in enumerate(self.scan[:5] + self.scan[6:], 1)]
            self.assertEqual([(o.slot_number, o.item_name, o.quantity) for o in stored.prison.active_orders], expected)
            self.assertEqual([(o["slot_number"], o["item_name"], o["quantity"])
                              for o in report["prison"]["order_decisions"]], expected)
