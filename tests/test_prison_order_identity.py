"""v2.1.0 PC 后台移光标 / MuMu 只读扫描，逻辑坐标 1280×720。

双端各八张，保留相关原始 OCR 候选、右侧蓝色选中行和库存数字的 BGR 像素。
各帧初始槽位列表使用同批初始 OCR。模拟延迟、错位和提交后的画面。
未在实机提交过订单。删除按钮取卡片大区内的同帧识别，交付和调度回执使用合成文本。
"""
from pathlib import Path
from types import SimpleNamespace
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import prison_plan_action as action


ROOT = Path(__file__).resolve().parents[1]


class OrderIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = np.load(ROOT / "tests/fixtures/prison_orders.npz", allow_pickle=False)
        cls.addClassCleanup(cls.fixture.close)

    def setUp(self):
        self.frames = {}
        self.select("adb")
        self.enterContext(patch.object(action, "sleep_with_stop", return_value=True))
        self.back = self.enterContext(patch.object(action, "_back_to_prison_overview", return_value=True))
        self.stop = self.enterContext(patch.object(action, "is_stopping", return_value=False))
        self.capture = self.enterContext(patch.object(action, "safe_screencap"))
        self.tap = self.enterContext(patch.object(action, "tap_point", return_value=True))
        self.context = SimpleNamespace(run_recognition=self.recognize)
        self.snapshot = SimpleNamespace(prison=SimpleNamespace(level=60, finished_warehouse_cap=8500,
                                                               finished_warehouse_used=0))

    def select(self, device):
        self.device = device
        self.ocr = json.loads(str(self.fixture[device + "_ocr"]))
        self.expected = json.loads(str(self.fixture[device + "_expected"]))

    def frame(self, number, *, retry=False, heading=None, highlight=None, slots=None):
        key = ("Retry" if retry else "") + str(number - 1)
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[640:656, 814:874] = self.fixture[self.device + key + "_stock"]
        rows = self.fixture[self.device + key + "_rows"]
        for idx, y in enumerate((115, 185, 258, 340, 415, 490, 564, 639)):
            frame[y-20:y+20, 1100:1180] = rows[idx]
        if highlight is not None:
            frame[:, 1100:1180] = 0
            for index in highlight:
                y = action.ORDERS_SLOT_POINTS[index-1][1]
                frame[y-20:y+20, 1100:1180] = (255, 140, 70)
        self.frames[id(frame)] = (key, heading, slots)
        return frame

    def recognize(self, node, image, override):
        key, heading, slots = self.frames[id(image)]
        if "Slots" in node:
            if slots is not None:
                return SimpleNamespace(all_results=slots, filtered_results=slots)
            return SimpleNamespace(**self.ocr["Slots"])
        if "Body" in node or "DelBtn" in node:
            src = self.ocr["Body" + key]
            def replace(entries):
                if "DelBtn" in node:
                    return [e for e in entries if e["text"] == "删除订单"]
                return [dict(e, text=heading) if heading and 150 <= e["box"][1] <= 190 else e for e in entries]
            return SimpleNamespace(all_results=replace(src["all_results"]),
                                   filtered_results=replace(src["filtered_results"]))
        if "Btn" in node:
            return SimpleNamespace(**self.ocr["Btn" + key])
        if "Stock" in node:
            return SimpleNamespace(**self.ocr["Stock" + key + node[-2:]])
        return SimpleNamespace(all_results=[], filtered_results=[])

    def test_all_sixteen_cards_keep_identity_stock_and_order(self):
        for dev, retries in (("pc", (1, 8)), ("adb", (1,))):
            self.select(dev)
            self.tap.reset_mock()
            frames = [self.frame(i, retry=retry) for i in range(1, 9)
                      for retry in ([False, True] if i in retries else [False])]
            self.capture.side_effect = frames[1:]
            cards = action._scan_daily_orders_slots(self.context, frames[0], "T")
            self.assertEqual([idx for idx, _, _ in cards], list(range(8)))
            for idx, _, card in cards:
                expected = self.expected[idx]
                for field in ("item_name", "quantity", "stock_owned"):
                    self.assertEqual(card[field], expected[field], (dev, idx, field))
                self.assertEqual(bool(card.get("stock_for_planning_only")), expected["stock_for_planning_only"])
            self.assertEqual([c.args[2] for c in self.tap.call_args_list], list(action.ORDERS_SLOT_POINTS[1:]))

    def scan(self, index, *frames):
        self.tap.reset_mock()
        self.capture.side_effect = frames
        point = action.ORDERS_SLOT_POINTS[index - 1]
        result = action._scan_daily_orders_slots(self.context, self.frame(1), "T", slot_points=[(index-1, point)])
        self.assertEqual([c.args[2] for c in self.tap.call_args_list], [point])
        return result

    def test_stale_capture_waits_without_reclick_even_for_two_identical_titles(self):
        for dev in ("pc", "adb"):
            self.select(dev)
            for i in range(2, 9):
                with self.subTest(device=dev, slot=i):
                    latest = self.frame(i)
                    result = self.scan(i, self.frame(i-1), latest, latest)
                    self.assertEqual(result[0][2]["item_name"], self.expected[i-1]["item_name"])
        self.select("pc")
        cards = self.scan(7, self.frame(3), self.frame(7))
        self.assertEqual(cards[0][2]["quantity"], 120)

    def test_reopening_orders_with_last_row_selected_also_visits_first(self):
        self.capture.side_effect = [self.frame(1), self.frame(1, retry=True)]
        point = action.ORDERS_SLOT_POINTS[0]
        cards = action._scan_daily_orders_slots(self.context, self.frame(8), "T", slot_points=[(0, point)])
        self.assertEqual([c.args[2] for c in self.tap.call_args_list], [point])
        self.assertEqual(cards[0][2]["item_name"], self.expected[0]["item_name"])

    def test_missing_conflicting_or_stale_selection_does_not_claim_a_slot(self):
        for bad in (self.frame(7), self.frame(8, highlight=[]), self.frame(8, highlight=[7, 8]),
                    self.frame(8, heading="冲锋衣"), self.frame(7, highlight=[8]), self.frame(8, slots=[])):
            self.assertEqual(self.scan(8, bad, bad), [])
        self.assertEqual(self.scan(8, self.frame(7), None), [])

    def execute(self, *frames):
        # 入口只保留末行，切槽后提供完整列表。
        label = [e for e in self.ocr["Slots"]["filtered_results"] if e["box"][1] >= 610]
        first = self.frame(7, slots=label)
        self.tap.reset_mock()
        self.capture.side_effect = [first, *frames]
        state = action._ExecState(0, 0, 0, 0)
        expected = self.expected[7]
        scanned = action.PrisonOrder(item_name=expected["item_name"], quantity=expected["quantity"],
                                     slot_number=8, stock_source="screen")
        with patch.object(action, "_enter_daily_orders_screen", return_value=(first, True, False, False)):
            action._exec_deliver_orders(self.context, state, self.snapshot, "rush_leveling", "T", [scanned])
        self.assertEqual([c.args[2] for c in self.tap.call_args_list], [action.ORDERS_SLOT_POINTS[7]])
        self.assertFalse(state.executed)

    def test_never_delete_previous_card_or_mix_title_and_demand(self):
        for dev in ("pc", "adb"):
            self.select(dev)
            for bad in (self.frame(7), self.frame(8, heading="冲锋衣"), self.frame(7, highlight=[8])):
                with self.subTest(device=dev):
                    self.execute(bad, self.frame(8), self.frame(8))
                    self.execute(bad, bad, bad)

    def test_new_card_conflicting_with_initial_row_is_not_an_authorization(self):
        label = {"text": "冲锋衣", "score": .99, "box": [1100, 620, 116, 20]}
        changed = self.frame(7, highlight=[8], slots=[label])
        self.execute(changed, changed, changed)

    def test_same_title_stale_demand_must_agree_with_this_scan_before_auto_delete(self):
        # PC 第三和第七张都是冲锋衣。模拟右侧高亮已更新，详情仍是第三张的 60 件。
        self.select("pc")
        initial = [e for e in self.ocr["Slots"]["filtered_results"] if 540 <= e["box"][1] < 570]
        first = self.frame(3, slots=initial)
        dispatch = [{"text": "订单调度中", "score": .99, "box": [1100, 544, 108, 21]}]
        scanned = action.PrisonOrder(item_name="冲锋衣", quantity=120, stock_owned=0,
                                     slot_number=7, stock_source="screen")
        self.snapshot.wallet = SimpleNamespace(coins=0, huashi=0)
        self.snapshot.prison.work_tickets = 0
        config = action.resolve_prison_runtime_config({
            "exec_mode": "execute_safe_auto", "auto_scope": "custom",
            "modules_ui_configured": True, "mod_pick_order_delete_free": True,
        })
        for frame, count in ((self.frame(3, highlight=[7]), 0), (self.frame(7), 1)):
            self.capture.side_effect = [first, frame, self.frame(7, slots=dispatch)]
            self.tap.reset_mock()
            with (patch.object(action, "_ensure_on_prison_overview", return_value=True),
                  patch.object(action, "_enter_daily_orders_screen", return_value=(first, True, False, False))):
                receipt = action._execute_safe_auto_actions(
                    self.context, snapshot=self.snapshot, prison_report=SimpleNamespace(phase="rush_leveling"),
                    execution_plan=SimpleNamespace(reserve_coins=0), auto_scope="custom", prefix="T",
                    orders_scanned=True, scanned_orders=[scanned], runtime_config=config,
                )
            self.assertEqual([c.args[1] for c in self.tap.call_args_list],
                             ["TExecOrdSlot6_0"] + ["TExecOrdDelete6_0"] * count)
            self.assertEqual(len(receipt.executed), count)
            self.assertFalse(receipt.interrupted_reason)

    def test_missing_duplicate_or_wrong_source_cannot_authorize_same_name(self):
        self.select("pc")
        first = self.frame(3, slots=[dict(text="冲锋衣", score=.99, box=[1100, 544, 84, 21])])
        row = action.PrisonOrder(item_name="冲锋衣", quantity=60, slot_number=7, stock_source="screen")
        for orders in ([], [row.model_copy(update={"slot_number": 3})], [row, row],
                       [row.model_copy(update={"stock_source": "manual"})],
                       [row.model_copy(update={"order_type": "weekly"})]):
            with self.subTest(orders=orders):
                self.capture.side_effect = [first, self.frame(3, highlight=[7]), None]
                self.tap.reset_mock()
                state = action._ExecState(0, 0, 0, 0)
                with patch.object(action, "_enter_daily_orders_screen", return_value=(first, True, False, False)):
                    action._exec_deliver_orders(self.context, state, self.snapshot, "rush_leveling", "T", orders)
                self.assertEqual([c.args[1] for c in self.tap.call_args_list], ["TExecOrdSlot6_0"])
                self.assertFalse(state.executed)

    def test_delivery_needs_scan_and_receipt_and_removes_only_the_exact_order(self):
        item = "牛仔布"
        order = action.PrisonOrder(item_name=item, quantity=180, stock_owned=210, slot_number=7, stock_source="screen")
        others = [order.model_copy(update=change) for change in (
            {"slot_number": 3}, {"quantity": 60}, {"order_type": "weekly"}, {"stock_source": "manual"},
        )]
        title = dict(text=item, score=.99, box=[1100, 544, 84, 21])
        first = self.frame(3, slots=[title])
        after = self.frame(7, slots=[dict(title, text="订单调度中")])
        self.snapshot.wallet = SimpleNamespace(coins=0, huashi=0)
        self.snapshot.prison.level = 7
        self.snapshot.prison.work_tickets = 0
        config = action.resolve_prison_runtime_config({
            "exec_mode": "execute_safe_auto", "auto_scope": "custom",
            "modules_ui_configured": True, "mod_pick_order_deliver": True,
        })
        for mode in ("absent", "exception", "rejected", "ok"):
            with self.subTest(mode=mode):
                def read(node, image, override):
                    if image is after and mode == "exception":
                        raise RuntimeError("receipt unavailable")
                    if "Body" in node:
                        rows = [dict(title, box=[610, 164, 106, 34]), dict(title, box=[751, 272, 70, 23]),
                                dict(title, text="180", box=[940, 272, 54, 32])]
                    elif "Btn" in node:
                        rows = [dict(title, text="交付", box=[921, 608, 97, 29])]
                    elif "Stock" in node:
                        rows = [dict(title, text="210", box=[830, 640, 26, 11])]
                    else:
                        return self.recognize(node, image, override)
                    return SimpleNamespace(all_results=rows, filtered_results=rows)

                self.context.run_recognition = read
                self.tap.reset_mock()
                self.tap.side_effect = lambda _, name, pt: not (mode == "rejected" and "ExecOrdDeliver" in name)
                self.capture.side_effect = [first, self.frame(7, slots=[title]), after, None]
                with (patch.object(action, "_ensure_on_prison_overview", return_value=True),
                      patch.object(action, "_enter_daily_orders_screen", return_value=(first, True, False, False))):
                    receipt = action._execute_safe_auto_actions(
                        self.context, snapshot=self.snapshot, prison_report=SimpleNamespace(phase="rush_leveling"),
                        execution_plan=SimpleNamespace(reserve_coins=0), auto_scope="custom", prefix="T",
                        orders_scanned=False, scanned_orders=[] if mode == "absent" else [order], runtime_config=config,
                    )
                self.assertEqual(sum("ExecOrdDeliver" in c.args[1] for c in self.tap.call_args_list), int(mode != "absent"))
                self.assertEqual(bool(receipt.interrupted_reason), mode in ("exception", "rejected"))
                self.assertEqual(bool(receipt.executed), mode == "ok")
                pending = order.model_copy(update={"stock_owned": None}) if mode in ("exception", "rejected") else order
                self.assertEqual(receipt.remaining_orders([order, *others]), others if mode == "ok" else [pending, *others])

    def test_cancel_requires_a_button_acknowledgement_and_same_card_without_popup(self):
        self.select("pc")
        labels = [e for e in self.ocr["Slots"]["filtered_results"] if e["box"][1] >= 540]
        first = self.frame(3, slots=labels)
        popup, normal = self.frame(7), self.frame(7)
        orders = [action.PrisonOrder(item_name="冲锋衣", quantity=120, slot_number=7, stock_source="screen")]
        cancel = dict(text="取消", score=.99, box=[291, 521, 62, 30])
        confirm = dict(text="确认", score=.99, box=[830, 521, 62, 30])
        for mode in ("absent", "weak", "rejected", "persistent", "lost", "ok"):
            with self.subTest(mode=mode):
                def read(node, image, override):
                    if image is popup and "Pop" in node:
                        rows = [confirm]
                        if mode != "absent":
                            rows.append(dict(cancel, score=.5 if mode == "weak" else .99))
                        return SimpleNamespace(all_results=rows, filtered_results=rows)
                    return self.recognize(node, image, override)

                self.context.run_recognition = read
                self.tap.reset_mock()
                self.tap.side_effect = lambda _, name, pt: not (mode == "rejected" and "Cancel" in name)
                self.back.reset_mock()
                post = {"persistent": popup, "lost": None}.get(mode, normal)
                self.capture.side_effect = [first, self.frame(7), popup, post, self.frame(8), self.frame(8)]
                state = action._ExecState(0, 0, 0, 0)
                with patch.object(action, "_enter_daily_orders_screen", return_value=(first, True, False, False)):
                    action._exec_deliver_orders(self.context, state, self.snapshot, "rush_leveling", "T", orders)
                taps = [c.args[1] for c in self.tap.call_args_list]
                expected = ["TExecOrdSlot6_0", "TExecOrdDelete6_0"]
                if mode not in ("absent", "weak"):
                    expected.append("TExecOrdDelCancelPay6")
                if mode == "ok":
                    expected.append("TExecOrdSlot7_1")
                self.assertEqual(taps, expected)
                self.assertEqual(bool(state.interrupted_reason), mode != "ok")
                self.assertEqual(self.back.called, mode == "ok")
                self.assertFalse(state.executed)

    def test_final_report_and_disk_after_delete_or_uncertain_request(self):
        self.select("pc")
        titles = [e for e in self.ocr["Slots"]["filtered_results"] if 540 <= e["box"][1] < 570]
        first = self.frame(3, slots=titles)
        after = self.frame(7, slots=[dict(text="订单调度中", score=.99, box=[1100, 544, 108, 21])])
        params = dict(exec_mode="execute_safe_auto", scan_subpages=True, auto_scope="custom",
                      modules_ui_configured=True, mod_pick_order_delete_free=True, auto_open_report=False)
        for mode in ("ok", "rejected", "exception", "lost"):
            with self.subTest(mode=mode), TemporaryDirectory() as folder:
                def read(node, image, override):
                    if image is after and mode == "exception":
                        raise RuntimeError("receipt unavailable")
                    return self.recognize(node, image, override)

                self.context.run_recognition = read
                self.tap.reset_mock()
                self.tap.side_effect = lambda _, name, pt: not (
                    name.endswith("TapWarehouse") or (mode == "rejected" and "ExecOrdDelete" in name)
                )
                self.capture.side_effect = [first] * 3 + [self.frame(7), first, self.frame(7),
                                                          None if mode == "lost" else after, None]
                lobby = Mock(return_value=True)
                power = Mock(return_value=None)
                with patch.multiple(
                    action, ROOT_PATH=Path(folder), _resolve_plan_params=Mock(return_value=params),
                    _navigate_lobby_to_prison=Mock(return_value=(True, "999999", {}, "ok_drawer")),
                    _confirm_overview=Mock(return_value=True),
                    _scan_prison_grid=Mock(return_value=({"level": 7}, [], {"buildings": {}})),
                    _is_on_prison_overview=Mock(return_value=True), _ensure_on_prison_overview=Mock(return_value=True),
                    _scan_exchange_shop_overview=Mock(return_value=({}, [])), _return_prison_to_lobby=lobby,
                    _enter_daily_orders_screen=Mock(return_value=(first, True, False, False)), _read_exit_power=power,
                    _push_complete_focus=Mock(), _open_report_in_browser=Mock(),
                ):
                    result = action.PrisonPlanScanAction._run_scan(None, self.context, SimpleNamespace())
                report_dir = Path(folder) / "config/planning"
                info = json.loads((report_dir / "latest_report_999999.json").read_text("utf8"))
                stored = action.load_merged_module_snapshot(report_dir / "prison_state_999999.json")
                self.assertEqual(sum("ExecOrdDelete" in c.args[1] for c in self.tap.call_args_list), 1)
                self.assertEqual(result.success, mode == "ok")
                self.assertEqual(bool(info["run_receipt"]["interrupted_reason"]), mode != "ok")
                self.assertEqual(len(info["run_receipt"]["executed"]), int(mode == "ok"))
                self.assertEqual(len(stored.prison.active_orders), int(mode != "ok"))
                self.assertFalse(any(s["action_type"] == "order_delete_free" and s["allowed"]
                                     for s in info["execution_plan"]["do_actions"]))
                if mode == "ok":
                    self.assertFalse(info["prison"]["order_decisions"])
                else:
                    self.assertEqual(info["run_receipt"]["skipped"][-1]["status"], "failed")
                    self.assertIsNone(stored.prison.active_orders[0].stock_owned)
                    self.assertEqual(info["prison"]["order_decisions"][0]["action"], "verify_stock")
                    guides = str(info["semi_auto_guides"])
                    self.assertNotIn("垃圾桶", guides)
                    self.assertNotIn("直接重跑", guides)
                    power.assert_not_called()
                    lobby.assert_not_called()

    def test_unverified_deletion_halts_remaining_slots_without_repeating_input(self):
        titles = [e for e in self.ocr["Slots"]["filtered_results"] if e["box"][1] >= 540]
        first = self.frame(7, slots=titles)
        scanned = action.PrisonOrder(item_name="冲锋衣", quantity=60, slot_number=7, stock_source="screen")
        for after in (None, self.frame(8), self.frame(7)):
            self.tap.reset_mock()
            self.capture.side_effect = [first, self.frame(7), after]
            state = action._ExecState(0, 0, 0, 0)
            with patch.object(action, "_enter_daily_orders_screen", return_value=(first, True, False, False)):
                action._exec_deliver_orders(self.context, state, self.snapshot, "rush_leveling", "T", [scanned])
            self.assertEqual([c.args[1] for c in self.tap.call_args_list], ["TExecOrdSlot6_0", "TExecOrdDelete6_0"])
            self.assertFalse(state.executed)
            self.assertTrue(state.interrupted_reason)
            self.assertEqual(state.skipped[-1].status, "failed")
            self.back.assert_not_called()

    def test_stop_during_delete_button_read_never_sends_delete_or_back(self):
        titles = [e for e in self.ocr["Slots"]["filtered_results"] if e["box"][1] >= 540]
        first = self.frame(7, slots=titles)
        self.capture.side_effect = [first, self.frame(7)]
        state = action._ExecState(0, 0, 0, 0)

        def read(node, image, override):
            if "DelBtn" in node:
                self.stop.return_value = True
            return self.recognize(node, image, override)

        self.context.run_recognition = read
        scanned = action.PrisonOrder(item_name="冲锋衣", quantity=60, slot_number=7, stock_source="screen")
        with patch.object(action, "_enter_daily_orders_screen", return_value=(first, True, False, False)):
            action._exec_deliver_orders(self.context, state, self.snapshot, "rush_leveling", "T", [scanned])
        self.assertTrue(self.stop.return_value)
        self.assertEqual([c.args[1] for c in self.tap.call_args_list], ["TExecOrdSlot6_0"])
        self.back.assert_not_called()

    def test_changed_title_or_quantity_is_not_a_receipt(self):
        for delivered in (False, True):
            for name in ("冲锋衣", "灯芯绒休闲裤"):
                previous = dict(item_name=name, quantity=60, stock_owned=60)
                self.assertFalse(action._order_receipt_confirmed(
                    self.context, self.frame(8), "T", "7", 639, previous, delivered=delivered,
                ))

    def test_other_slot_or_contradictory_dispatching_text_cannot_confirm_deletion(self):
        row = {"text": "订单调度中", "score": .99, "box": [1100, 620, 116, 20]}
        target = {"text": "灯芯绒休闲裤", "score": .99, "box": [1100, 620, 116, 20]}
        previous = dict(item_name="灯芯绒休闲裤", quantity=120, stock_owned=0)
        for rows, expected in (([row], True), ([row, target], False), ([dict(row, text="非订单调度中")], False),
                               ([dict(row, box=[1100, 540, 116, 20])], False)):
            self.assertEqual(action._order_receipt_confirmed(
                self.context, self.frame(8, slots=rows), "T", "7", 639, previous, delivered=False,
            ), expected)

    def test_automatic_presets_describe_deletion_without_enabling_automation_by_default(self):
        options = json.loads((ROOT / "assets/resource/tasks/PrisonPlanScan.json").read_text("utf-8"))["option"]
        self.assertEqual(options["PrisonPlanExecMode"]["default_case"], "PlanOnly")
        for case in options["PrisonPlanAutoScope"]["cases"]:
            if case["name"] in ("FullSafe", "OrdersAndProdOnly"):
                self.assertIn("免费删单", case["label"])
