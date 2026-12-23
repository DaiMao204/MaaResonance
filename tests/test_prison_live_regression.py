"""Replay post-pan HUD, entry balances and residual pages from the level-60 run."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from tests.offline_agent import offline_agent_import
from maa_resonance.logic.planning import (
    AccountSnapshot,
    PrisonActionOutcome,
    PrisonOrder,
    PrisonRunReceipt,
    build_prison_execution_plan,
    build_semi_auto_guidance,
    format_mxu_plain_summary,
    format_planning_report_html,
    format_prison_plan_markdown,
    parse_drawer_wallet,
    parse_prison_grid_buildings,
    parse_prison_top_bar,
    plan_prison,
)
from maa_resonance.logic.planning.prison_planner import RAW_WORKSHOP_IDS
from maa_resonance.logic.planning.prison_auto_guards import (
    is_warehouse_purchase_exhausted,
    parse_exchange_shop_recipe_rows,
    parse_room_build_panel,
)
from maa_resonance.logic.planning.prison_scanner import (
    PRISON_OVERVIEW_GRID_ROI,
    is_prison_overview_entries,
    is_prison_room_zoomed_entries,
)

with offline_agent_import():
    from agent import prison_plan_action as action
    from agent import planning_lobby


def row(text, x=700, y=200, score=.99):
    return {"text": text, "box": [x - 5, y - 5, 10, 10], "score": score}


def flat(text, x, y, w, h, score):
    """ocr_roi returns these coordinates after decomposing the raw box."""
    return dict(text=text, x=x, y=y, w=w, h=h, center_x=x + w // 2, center_y=y + h // 2, score=score)


def white_strip(x, y, width, masks):
    """Only the white number pixels from a 720p capture, one integer per row."""
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    for line, bits in enumerate(masks, y):
        for offset in range(width):
            if bits & (1 << offset):
                frame[line, x + offset] = 255
    return frame


def order_stock_one():
    return white_strip(814, 640, 60, (
        0, 0, 0, 3758096384, 3221225472, 3221225472, 3221225472, 3221225472,
        3221225472, 3221225472, 3221225472, 3221225472, 16911433728, 8053063680, 0, 0,
    ))


def pc_order_stock_zero():
    # #63 PC 真丝睡衣和雪金锦袍的 60×16 库存条经 min(RGB)>135 后逐像素相同。
    return white_strip(814, 640, 60, (
        0, 0, 4026531840, 8321499136, 15435038720, 13287555072, 13287555072, 13287555072,
        13287555072, 13287555072, 13287555072, 13287555072, 8321499136, 3758096384, 0, 0,
    ))


def selected_order_frame(frame, idx):
    """旧库存样本仅保留数字像素，在对应槽位补上合成选中背景。"""
    result = frame.copy()
    y = action.ORDERS_SLOT_POINTS[idx][1]
    result[y - 20:y + 20, 1100:1180] = (255, 140, 70)
    return result


TOP = [
    row("帮助", 299, 36), row("Lv60", 461, 26), row("19951/2170", 553, 30),
    row("88/216", 961, 35), row("41000/67000", 1163, 36),
]
DOCK = [row("采购", 253, 674), row("安全度：", 726, 629), row("服从度：", 726, 564)]


def snapshot(research=60):
    return AccountSnapshot.model_validate({
        "uid": "123456789",
        "wallet": {"coins": 15_183_587_047, "huashi": 691_303},
        "prison": {
            **parse_prison_top_bar(TOP), "dorm_count": 3, "production_workshop_count": 3,
            "buildings": {"research_center": research, "power_center": 60, **dict.fromkeys(RAW_WORKSHOP_IDS, 10)},
        },
    })


class PrisonLiveRegressionTests(unittest.TestCase):
    def test_free_order_deletion_and_receipt_require_filtered_confident_text(self):
        # Keep the rejected candidate in both all_results and best_result, as in Maa.
        for stage, score, filtered in (
            ("button", .12, False), ("button", .96, False), ("button", .12, True),
            ("receipt", .12, False), ("receipt", .98, False), ("receipt", None, True),
            ("ok", .99, True),
        ):
            deleted = False

            def recognize(name, frame, override):
                if "Stock" in name:
                    rows = [row("0", 844, 646)]
                elif "Slots" in name:
                    rows = [row("订单调度中" if deleted else "冲锋衣", 1165, 115)]
                elif "DelBtn" in name:
                    rows = [row("删除订单", 648, 628)]
                elif "Body" in name:
                    rows = [row("冲锋衣", 518, 186), row("冲锋衣", 775, 280), row("120", 965, 288)]
                elif "Btn" in name:
                    rows = [row("0", 648, 631), row("物资不足", 915, 623)]
                else:
                    rows = []
                passed = rows
                if ((stage == "button" and "DelBtn" in name)
                        or (stage == "receipt" and deleted and "Slots" in name)):
                    rows[0]["score"] = score
                    if not filtered:
                        passed = []
                return SimpleNamespace(all_results=rows, filtered_results=passed, best_result=rows[0] if rows else None)

            def tap(_, node, point):
                nonlocal deleted
                if "ExecOrdDelete" in node:
                    self.assertFalse(deleted)
                    deleted = True
                return True

            state = action._ExecState(30_000_000, 7500, 0, 15_000_000)
            frame = selected_order_frame(np.zeros((720, 1280, 3), np.uint8), 0)
            with (
                self.subTest(stage=stage, score=score, filtered=filtered),
                patch.object(action, "_enter_daily_orders_screen", return_value=(frame, True, False, False)),
                patch.object(action, "_back_to_prison_overview", return_value=True),
                patch.object(action, "is_stopping", return_value=False),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "safe_screencap", return_value=frame),
                patch.object(action, "tap_point", side_effect=tap),
            ):
                ctx = SimpleNamespace(run_recognition=recognize)
                scanned = action.PrisonOrder(item_name="冲锋衣", quantity=120, slot_number=1, stock_source="screen")
                action._exec_deliver_orders(ctx, state, snapshot(), "rush_leveling", "T", [scanned])
                self.assertEqual(deleted, stage != "button")
                self.assertEqual(bool(state.executed), stage == "ok")
                if stage != "ok":
                    self.assertTrue(state.skipped)

    def test_missing_titles_are_unconfirmed_only_between_visible_rows(self):
        slots = [row("牛仔布", x, y) for x, y in action.ORDERS_SLOT_POINTS]
        for label, expected in (("", [4]), ("?", [4]), ("空槽", []), ("暂无订单", []), ("订单调度中", [])):
            rows = slots[:3] + slots[4:]
            if label:
                rows.append(row(label, *action.ORDERS_SLOT_POINTS[3]))
            with self.subTest(label=label):
                found = {idx for idx, _ in action._unlocked_order_slot_points(rows)}
                self.assertEqual(found, set(range(8)) - {3})
                self.assertEqual(action._unread_order_slots(rows, found), expected)
                self.assertEqual(action._unread_order_slots(rows, found - {5}), expected + [6])
        self.assertEqual(action._unread_order_slots(slots[:2], {0, 1}), [])
        locked = slots[:2] + [row("未解锁", *action.ORDERS_SLOT_POINTS[3])]
        self.assertEqual(action._unread_order_slots(locked, {0, 1}), [3])

    def test_same_box_stock_conflicts_block_delivery_and_deletion_even_with_button_digits(self):
        for name, button, first, second in (
            ("轻奢女装", "交付订单", "120", "0"),
            ("冲锋衣", "物资不足", "0", "120"),
        ):
            body = [row(name, 643, 181), row("120", 967, 288)]
            buttons = [row(button, 968, 622), row(first, 844, 646)]
            a, b = row(first, 844, 646), row(second, 844, 646)
            for detail in (
                {"all": [a, b]},
                SimpleNamespace(filtered_results=[a], all_results=[b], best_result=a),
                {"raw_detail": {"filtered": [b], "best": a}},
            ):
                for supplemental in (False, True):
                    ctx = Mock()
                    weak = {"all": [row(first, 844, 646, .76)]}
                    ctx.run_recognition.side_effect = ([weak, weak] if supplemental else []) + [detail] * 4
                    with self.subTest(name=name, supplemental=supplemental, detail=detail), patch.object(
                        action, "ocr_roi", side_effect=[body, buttons],
                    ):
                        card = action._read_daily_order_card(ctx, None, "OrdCard", "0", keep_unverified=True)
                        self.assertEqual(card["item_name"], name)
                        self.assertIsNone(card["stock_owned"])
                        self.assertFalse(card["deliverable"])
                        decision = action.evaluate_black_moon_order(
                            action._scanned_daily_order(0, card), snapshot().prison, "rush_leveling",
                        )
                        self.assertEqual(decision.action, "verify_stock")

    def test_only_rec_stock_rejects_invalid_scores_and_counts_a_crop_once(self):
        body = [row("轻奢女装", 643, 181), row("120", 967, 288)]
        buttons = [row("交付订单", 968, 622)]
        for score in (True, False, None, 0, -1, 1.01, float("nan"), float("inf"), "invalid"):
            ctx = Mock()
            ctx.run_recognition.return_value = {"all": [row("120", 844, 646, score)]}
            with self.subTest(score=score), patch.object(action, "ocr_roi", side_effect=[body, buttons]):
                self.assertIsNone(action._read_daily_order_card(ctx, None, "OrdCard", "0"))

        same = SimpleNamespace(
            filtered_results=[row("120", 844, 646, .70)],
            all_results=[row("0", 844, 646, .15), row("120", 844, 646, .99)],
            best_result=SimpleNamespace(text="120件", score=.98),
        )
        for repeated in (False, True):
            ctx = Mock()
            ctx.run_recognition.side_effect = [same, same if repeated else None, None, None]
            with self.subTest(repeated=repeated), patch.object(action, "ocr_roi", side_effect=[body, buttons]):
                card = action._read_daily_order_card(ctx, None, "OrdCard", "0")
                self.assertEqual(card and card["stock_owned"], 120 if repeated else None)
                if card:
                    self.assertTrue(card["deliverable"])
                    self.assertFalse(card.get("stock_for_planning_only"))

    def test_pc_and_mumu_keep_eight_cards_when_only_the_stock_fails(self):
        # 双端报告的异常候选，另补同名订单和已核实的库存作为对照。
        zero = white_strip(814, 640, 60, (
            0, 0, 3221225472, 8321499136, 13690208256, 13153337344, 8992587776, 8992587776,
            8992587776, 13287555072, 13153337344, 13690208256, 8321499136, 3221225472, 0, 0,
        ))
        for device, samples, planning, unknown in (
            ("PC", [
                ("法兰绒睡衣", "", (("0", .3497), ("0", .65), ("0", .71), ("0", .45))),
                ("花呢上衣", "T", (("0", .7),) * 4),
                ("雪金锦袍", "C", (("0", .7),) * 4),
            ], [1, 2, 3], []),
            ("MuMu", [
                ("天鹅绒椅披", "C", (("0", .72), ("0", .63), ("", 0), ("", 0))),
                ("防弹背心", "", (("1-10", .73), ("0-10", .64), ("1-10", .8), ("-1", .4))),
                ("抗污染防护服", "2", (("0", .3),) * 4),
            ], [], [1, 2, 3]),
        ):
            cases = samples + [("锦缎", "", (("1059", .99),) * 2)] * 5
            ctx = Mock()

            def read(_, frame, node, roi, *, include_score, filtered_only=False):
                self.assertTrue(include_score)
                name, noise, probes = cases[int(node[-1])]
                if "CurrentSlots" in node:
                    return [row(name, *action.ORDERS_SLOT_POINTS[int(node[-1])])]
                if "Body" in node:
                    return [row(name, 643, 181), row(name, 775, 280), row("120", 967, 288)]
                buttons = [row("物资不足" if len(probes) == 4 else "交付订单", 968, 622)]
                if noise:
                    buttons.append(row(noise, 844 if noise == "2" else 980, 646 if noise == "2" else 622, .21))
                return buttons

            def probe(node, frame, config):
                idx, crop = int(node[-3]), int(node[-1])
                value, score = cases[idx][2][crop]
                return {"all": [row(value, 844, 646, score)]}

            ctx.run_recognition.side_effect = probe
            frames = [selected_order_frame(zero, i) for i in range(8)
                      for _ in range(2 if i + 1 in unknown else 1)]
            with (
                self.subTest(device=device),
                patch.object(action, "ocr_roi", side_effect=read),
                patch.object(action, "is_stopping", return_value=False),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "safe_screencap", side_effect=frames[1:]),
                patch.object(action, "tap_point", return_value=True),
            ):
                cards = action._scan_daily_orders_slots(ctx, frames[0], "T", slot_points=list(enumerate(action.ORDERS_SLOT_POINTS)))
                orders = [action._scanned_daily_order(idx, card) for idx, _, card in cards]
                self.assertEqual([o.slot_number for o in orders], list(range(1, 9)))
                self.assertEqual([o.item_name for o in orders], [c[0] for c in cases])
                self.assertEqual([o.slot_number for o in orders if o.stock_for_planning_only], planning)
                self.assertEqual([o.slot_number for o in orders if o.stock_owned is None], unknown)
                self.assertTrue(all(o.quantity == 120 and o.stock_owned == 1059 for o in orders[3:]))
                self.assertEqual(ctx.run_recognition.call_count, 22 + 4 * len(unknown))
                snap = snapshot()
                snap.prison.active_orders = orders
                snap.prison.inventory_by_item = {o.item_name: 9999 for o in orders}
                snap = AccountSnapshot.model_validate_json(snap.model_dump_json())
                report = plan_prison(snap)
                plan = build_prison_execution_plan(snap, report)
                self.assertFalse(any(o.action in ("deliver", "delete_free") for o in report.order_decisions[:3]))
                self.assertTrue(all(o.action == "verify_stock" for o in report.order_decisions if o.slot_number in unknown))
                self.assertFalse(any(s.action_type.startswith("order_") and s.allowed and s.target != "锦缎"
                                     for s in plan.do_actions))
                self.assertEqual(report.order_decisions[3].stock_owned, 1059)
                for rendered in (format_prison_plan_markdown(report), format_planning_report_html(report),
                                 " ".join(format_mxu_plain_summary(report))):
                    self.assertIn(f"记录 8 张，库存未核实 {len(unknown)} 张", rendered)
                    for slot in unknown:
                        self.assertIn(f"槽位#{slot}", rendered)
                    self.assertNotIn("库存None", rendered)

    def test_retry_does_not_erase_order_or_turn_unknown_into_zero(self):
        frame = selected_order_frame(np.zeros((720, 1280, 3), np.uint8), 0)
        body = [row("冲锋衣", 643, 181), row("冲锋衣", 775, 280), row("120", 967, 288)]
        slots = [row("冲锋衣", 1165, 115)]
        for second, expected in (([], None), (body, 0)):
            with (
                self.subTest(second=second),
                patch.object(action, "ocr_roi", side_effect=[
                    body, [row("物资不足", 968, 622)], slots, second, [row("0", 844, 646), row("物资不足", 968, 622)], slots,
                ]),
                patch.object(action, "is_stopping", return_value=False),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "safe_screencap", return_value=frame),
            ):
                cards = action._scan_daily_orders_slots(None, frame, "T", slot_points=[(0, action.ORDERS_SLOT_POINTS[0])])
                self.assertEqual(len(cards), 1)
                self.assertEqual(cards[0][2]["stock_owned"], expected)
                self.assertEqual(cards[0][2]["stock_known"], expected is not None)

    def test_conflicting_demand_and_unknown_stock_are_different_report_states(self):
        name = row("冲锋衣", 643, 181)
        btn = [row("物资不足", 968, 622), row("2", 844, 646, .57)]
        for quantities in ([row("120", 967, 288), row("180", 967, 288)], [row("1,20", 967, 288)]):
            self.assertIsNone(action.parse_single_order_card([name, *quantities], btn))
        stock_unknown = action.parse_single_order_card([name, row("120", 967, 288)], btn)
        self.assertFalse(stock_unknown["stock_known"])
        snap = snapshot()
        for orders in ([], [action._scanned_daily_order(5, stock_unknown)]):
            snap.prison.active_orders = orders
            report = plan_prison(snap)
            report.unread_order_slots = [4]
            for rendered in (format_prison_plan_markdown(report), format_planning_report_html(report),
                             " ".join(format_mxu_plain_summary(report))):
                self.assertIn("槽位#4详情未识别", rendered)
                if orders:
                    self.assertIn("库存未核实 1 张（槽位#6）", rendered)

    def test_level60_report_distinguishes_strategy_disabled_module_and_zero_capacity(self):
        snap = snapshot()
        snap.prison.raw_warehouse_used, snap.prison.raw_warehouse_cap = 5858, 6000
        snap.prison.finished_warehouse_used, snap.prison.finished_warehouse_cap = 5898, 6000
        snap.prison.active_orders = [
            PrisonOrder(item_name=name, quantity=qty, stock_owned=stock)
            for name, qty, stock in [
                ("锦缎", 120, 1059), ("西服面料", 180, 60), ("牛仔布", 120, 5),
                ("防弹背心", 120, 0), ("轻奢女装", 120, 0), ("雪金锦袍", 120, 221),
                ("锦缎", 120, 1059), ("牛仔裤", 120, 0),
            ]
        ]
        receipt = PrisonRunReceipt(
            mode="execute_safe_auto", scope="custom", exhausted_warehouses=["原料仓库扩容", "成品仓库扩容"],
            tickets_before=3400, tickets_after=3400, huashi_before=691363,
        )
        report = plan_prison(snap, enabled_modules=["order_deliver", "ws_start_prod", "warehouse_coin_expand"],
                             exhausted_warehouses=receipt.exhausted_warehouses)
        plan = build_prison_execution_plan(snap, report, receipt=receipt)
        with patch.object(action, "_return_prison_to_lobby", return_value=True):
            action._finish_prison_scan(None, "", drawer_wallet={}, fresh_assets={"work_tickets": 3400},
                                       report=report, receipt=receipt, diag=Mock())
        self.assertEqual(report.order_decisions[5].action, "delete_free")
        deletes = [s for s in plan.do_actions if s.action_type == "order_delete_free"]
        self.assertEqual(len(deletes), 7)
        self.assertTrue(all(s.module_enabled is False and not s.allowed and s in plan.blocked_actions for s in deletes))
        self.assertTrue(any(s.target == "轻奢女装" and s.allowed for s in plan.do_actions))
        self.assertFalse(receipt.executed)
        for content in (format_prison_plan_markdown(report),
                        format_planning_report_html(report, execution_plan=plan, run_receipt=receipt),
                        format_planning_report_html(report),
                        " ".join(format_mxu_plain_summary(report, run_receipt=receipt)),
                        " ".join(format_mxu_plain_summary(report, execution_plan=plan, run_receipt=receipt))):
            self.assertIn("本次未启用免费删单", content)
            self.assertIn("两仓本次可购买容量均为 0", content)
            self.assertNotIn("先点满", content)
            self.assertIn("账本", content)
            self.assertIn("未复测", content)

    def test_empty_scope_cannot_reserve_coins_or_hide_enabled_warehouse(self):
        snap = snapshot()
        snap.prison.active_orders = [PrisonOrder(item_name="雪金锦袍", quantity=120, stock_owned=221)]
        for modules in (None, [], ["order_delete_free", "warehouse_coin_expand"]):
            with self.subTest(modules=modules):
                report = plan_prison(snap, enabled_modules=modules, exhausted_warehouses=["原料仓库扩容"])
                plan = build_prison_execution_plan(snap, report)
                step = next(s for s in plan.do_actions if s.action_type == "order_delete_free")
                self.assertEqual(step.allowed, modules != [])
                self.assertIn("原料仓本次可购买容量为 0", report.warehouse_advice[0])
                self.assertNotIn("两仓本次", report.warehouse_advice[0])
                if modules is not None:
                    self.assertEqual(plan.coins_before - plan.simulated_coins_after, 10_000 if modules else 0)

    def test_warehouse_currency_icon_cannot_replace_huashi_or_create_extra_tickets(self):
        gold = flat("15181745200", 931, 19, 121, 20, .999855)
        gems = flat("691363+", 1170, 9, 92, 24, .993316)
        for h, score in ((33, .074521), (35, .043547)):
            with self.subTest(h=h):
                self.assertEqual(action.parse_warehouse_screen([gold, flat("1", 1079, 7, 37, h, score), gems], []),
                                 {"coins": 15181745200, "huashi": 691363})
        self.assertEqual(action.parse_warehouse_screen([gold, flat("1", 1098, 8, 10, 18, .999)], [])["huashi"], 1)

    def test_slot_four_zero_requires_a_single_hollow_digit_and_three_ocr_votes(self):
        # 第 34 包真实数字条，第 37 包同卡四框 OCR 与该帧完全一致。
        zero = white_strip(814, 640, 60, (
            0, 0, 3221225472, 8321499136, 13690208256, 13153337344, 8992587776, 8992587776,
            8992587776, 13287555072, 13153337344, 13690208256, 8321499136, 3221225472, 0, 0,
        ))
        one = order_stock_one()
        five = white_strip(814, 640, 60, (
            0, 0, 3758096384, 8321499136, 805306368, 805306368, 1879048192, 8321499136,
            12884901888, 12884901888, 12884901888, 12884901888, 8321499136, 3758096384, 0, 0,
        ))
        ten = np.maximum(np.roll(one, -5, axis=1), np.roll(zero, 4, axis=1))
        eight = zero.copy()
        eight[647:649, 842:847] = 255
        broken = zero.copy()
        broken[647, 840:844] = 0
        body = [flat("防弹背心", 608, 166, 112, 33, .997365), flat("需求物资", 648, 206, 72, 23, .999802),
                flat("防弹背心", 753, 273, 68, 23, .997422), flat("120", 940, 272, 54, 32, .999789)]
        crops = (("0", .433263), ("0", .665503), ("0", .659323), ("10", .370837))

        def read(img=zero, samples=crops, button="物资不足", stock=None):
            ctx = Mock()
            ctx.run_recognition.side_effect = [
                {"all": [row(value, 844, 646, prob)]} for value, prob in samples
            ]
            buttons = [flat(button, 921, 608, 95, 29, .999017)]
            if stock:
                buttons.append(row(stock[0], 844, 646, stock[1]))
            with patch.object(action, "ocr_roi", side_effect=[body, buttons]):
                return action._read_daily_order_card(ctx, img, "OrdCard", "3")

        card = read()
        self.assertEqual((card["item_name"], card["stock_owned"], card["quantity"]), ("防弹背心", 0, 120))
        self.assertTrue(card["stock_known"])
        self.assertTrue(card["stock_for_planning_only"])
        self.assertFalse(card["deliverable"])
        self._assert_planning_stock_cannot_act(card, zero, 3)
        for img in (None, np.zeros_like(zero), zero[:650], one, five, eight, ten, broken):
            self.assertIsNone(read(img))
        for value, score in (("10", .65), ("10", .99), ("1", .36), ("", 0), ("120", .3)):
            with self.subTest(value=value, score=score):
                self.assertIsNone(read(samples=crops[:3] + ((value, score),)))
        self.assertIsNone(read(samples=(("0", .3),) * 4))
        self.assertIsNone(read(samples=crops[:2] + (("10", .32), crops[3])))
        self.assertIsNone(read(button="交付订单"))
        self.assertIsNone(read(button=""))
        self.assertEqual(read(ten, (("10", .98),) * 2)["stock_owned"], 10)
        self.assertEqual(read(one, (("1", .98),) * 2)["stock_owned"], 1)
        # 第 37 包第 3、8 槽：按钮弱数字本身不可信，但不应粘在“物资不足”上阻断字形核实。
        for image, stock, samples in (
            (five, ("5", .576538), (("5", .921717), ("5", .946826), ("5", .960890), ("54", .595272))),
            (zero, ("0", .592452), (("0", .797467), ("0", .913707), ("0", .934627), ("0", .687816))),
        ):
            verified = read(image, samples, stock=stock)
            self.assertEqual(verified["stock_owned"], int(stock[0]))
            self.assertTrue(verified["stock_for_planning_only"])
            self.assertIsNone(read(None, samples, stock=stock))

    def test_pc63_zero_needs_four_crops_and_independent_box_on_both_scans(self):
        # 第 5 行的右侧笔画向内多占一列，严格的双列留白检查不通过。
        zero = pc_order_stock_zero()
        multi = np.maximum(np.roll(order_stock_one(), -6, axis=1), np.roll(zero, 4, axis=1))
        eight = zero.copy()
        eight[646:648, 840:848] = 255

        def scan(idx, name, scores, *, after_name=None, other=None, extra="", retry=zero, support=True):
            ctx = Mock()
            def probe(node, frame, config):
                items = [row("0", 844, 646, scores[int(node[-1])])]
                if extra and "Retry" in node and node.endswith("_2"):
                    items.append(row(extra, 844, 646, .25))
                return {"all": items}
            ctx.run_recognition.side_effect = probe
            def read(_, img, node, roi, **kwargs):
                title = after_name if after_name and "Retry" in node else name
                if "CurrentSlots" in node:
                    return [row(title, *action.ORDERS_SLOT_POINTS[idx])]
                if "Body" in node:
                    fields = [row(title, 643, 181), row(title, 775, 280), row("120", 967, 288)]
                    if idx and support:
                        fields.append(flat("0", 840, 641, 9, 10, .854118))
                    if other:
                        fields.append(row(other, 844, 646, .36))
                    return fields
                buttons = [row("物资不足", 968, 622)]
                if not idx and support:
                    buttons.append(flat("0", 838, 641, 9, 10, .745609))
                if idx:
                    buttons.append(flat("C", 840, 643, 6, 8, .297404))
                return buttons
            first = selected_order_frame(zero, idx)
            last = selected_order_frame(retry, idx) if retry is not None else None
            with (patch.object(action, "ocr_roi", side_effect=read),
                  patch.object(action, "is_stopping", return_value=False),
                  patch.object(action, "tap_point", return_value=True),
                  patch.object(action, "sleep_with_stop", return_value=True),
                  patch.object(action, "safe_screencap", side_effect=([first] if idx else []) + [last])):
                items = action._scan_daily_orders_slots(ctx, first, "T", slot_points=[(idx, action.ORDERS_SLOT_POINTS[idx])])
                return items[0][2]

        for idx, name, scores in (
            (0, "真丝睡衣", (.630232, .779469, .782450, .626676)),
            (7, "雪金锦袍", (.648129, .816943, .774217, .674417)),
        ):
            card = scan(idx, name, scores)
            self.assertEqual(card["stock_owned"], 0)
            self.assertTrue(card["stock_for_planning_only"])
            self.assertFalse(card["deliverable"])
            self.assertNotIn("_retry_zero", card)
            for changed in (dict(after_name="冲锋衣"), dict(other="10"), dict(extra="10"), dict(support=False),
                            dict(retry=None), dict(retry=multi), dict(retry=eight), dict(retry=order_stock_one()),
                            dict(retry=np.zeros_like(zero))):
                self.assertIsNone(scan(idx, name, scores, **changed)["stock_owned"])
            self.assertIsNone(scan(idx, name, (.52, *scores[1:]))["stock_owned"])
            if idx:
                self._assert_planning_stock_cannot_act(card, zero, idx)

    def test_pc66_zero_combines_two_independent_boxes_only_for_planning(self):
        # #66 PC 第 8 槽两帧的原生 OCR。沿用 #63 同卡像素，不把裁剪的 0 当独立框。
        zero = pc_order_stock_zero()
        strong = {"text": "0", "box": [840, 641, 9, 10], "score": .854118}
        weak = {"text": "0", "box": [837, 638, 12, 13], "score": .128807}
        scores = (.648129, .816943, .774217, .674417)

        def scan(first, second, *, quantity="120", button="物资不足", extra=False):
            ctx = Mock()

            def recognize(node, img, config):
                retry = "Retry" in node
                if "Body" in node:
                    entry = second if retry else first
                    items = [row("雪金锦袍", 664, 181), row("雪金锦袍", 775, 280), row(quantity if retry else "120", 967, 288)]
                    if entry:
                        items.append(entry)
                    if extra and retry:
                        items.append(row("10", 844, 646, .15))
                elif "CurrentSlots" in node:
                    items = [row("雪金锦袍", 1165, 639)]
                elif "Btn" in node:
                    items = [row("C", 843, 647, .297404), row(button if retry else "物资不足", 969, 622)]
                else:
                    items = [row("0", 844, 646, scores[int(node[-1])])]
                return SimpleNamespace(all_results=items, filtered_results=items)

            ctx.run_recognition.side_effect = recognize
            with (patch.object(action, "is_stopping", return_value=False),
                  patch.object(action, "tap_point", return_value=True),
                  patch.object(action, "sleep_with_stop", return_value=True),
                  patch.object(action, "safe_screencap", side_effect=[selected_order_frame(zero, 7), selected_order_frame(zero, 7)])):
                cards = action._scan_daily_orders_slots(ctx, zero, "T", slot_points=[(7, action.ORDERS_SLOT_POINTS[7])])
            self.assertEqual(ctx.run_recognition.call_count, 14)
            card = cards[0][2]
            self.assertNotIn("_retry_zero", card)
            self.assertFalse(card["deliverable"])
            return card

        for a, b in ((strong, weak), (weak, strong)):
            card = scan(a, b)
            self.assertTrue(card["stock_known"])
            self.assertEqual(card["stock_owned"], 0)
            self.assertTrue(card["stock_for_planning_only"])
            self._assert_planning_stock_cannot_act(card, zero, 7)
        for bad in (None, dict(weak, text="10"), dict(weak, box=[820, 638, 12, 13]),
                    dict(weak, score=None), dict(weak, score=0), {"text": "0", "box": weak["box"]}):
            self.assertIsNone(scan(strong, bad)["stock_owned"])
            self.assertIsNone(scan(bad, strong)["stock_owned"])
        self.assertIsNone(scan(weak, weak)["stock_owned"])
        for kwargs in (dict(quantity="60"), dict(button="交付订单"), dict(extra=True)):
            self.assertIsNone(scan(strong, weak, **kwargs)["stock_owned"])

    def test_slot_five_insufficient_stock_replays_four_real_crops_without_enabling_actions(self):
        # 第 34 包首扫及执行帧，保留库存条白字像素和同帧 OCR，去掉其余画面。
        frame = order_stock_one()
        body = [flat("轻奢女装", 608, 166, 112, 33, .999738), flat("需求物资", 648, 206, 72, 23, .999802),
                flat("轻奢女装", 752, 273, 68, 20, .998613), flat("120", 940, 272, 54, 32, .999789)]
        crops = (("1", .890335), ("1", .953848), ("1", .943106), ("11", .683756))

        def read(img=frame, button="物资不足", samples=crops, stock=None):
            ctx = Mock()
            ctx.run_recognition.side_effect = [
                {"all": [row(value, 844, 646, prob)]} for value, prob in samples
            ]
            buttons = [flat(button, 921, 608, 95, 29, .999017)]
            if stock is not None:
                buttons.append(flat(stock, 839, 640, 10, 12, .960422))
            with patch.object(action, "ocr_roi", side_effect=[body, buttons]):
                return action._read_daily_order_card(ctx, img, "OrdCard", "4")

        card = read()
        self.assertTrue(card["stock_known"])
        self.assertEqual((card["item_name"], card["stock_owned"], card["quantity"]), ("轻奢女装", 1, 120))
        self.assertTrue(card["stock_for_planning_only"])
        self.assertFalse(card["deliverable"])
        self.assertIsNone(read(button="交付订单"))
        self.assertIsNone(read(button="交付订单物资不足"))
        self.assertIsNone(read(img=None))
        self.assertIsNone(read(stock="0"))
        self.assertIsNone(read(samples=crops[:2] + (("1", .89), crops[3])))
        self.assertIsNone(read(samples=crops[:3] + (("11", .91),)))
        self.assertIsNone(read(samples=crops[:3] + (("21", .68),)))
        self.assertIsNone(read(samples=crops[:2] + (("11", .94), crops[3])))
        self.assertIsNone(read(samples=(("0", .79),) * 4))
        # 第 30 包原图的按钮明确给出 0，应与没有库存数字区分。
        self.assertEqual(read(stock="0", samples=(("0", .79),) * 4)["stock_owned"], 0)

        self._assert_planning_stock_cannot_act(card, frame, 4)

    def _assert_planning_stock_cannot_act(self, card, frame, idx):
        state = action._ExecState(15_185_490_111, 3400, 691423, 15_000_000)
        slot = action.ORDERS_SLOT_POINTS[idx]
        with (
            patch.object(action, "_enter_daily_orders_screen", return_value=(frame, True, False, False)),
            patch.object(action, "_read_daily_order_card", return_value=card),
            patch.object(action, "evaluate_black_moon_order", return_value=Mock(action="delete_free")) as evaluate,
            patch.object(action, "_back_to_prison_overview", return_value=True),
            patch.object(action, "ocr_roi", return_value=[row(card["item_name"], 1117, slot[1])]),
            patch.object(action, "is_stopping", return_value=False),
            patch.object(action, "sleep_with_stop", return_value=True),
            patch.object(action, "safe_screencap", return_value=frame),
            patch.object(action, "tap_point", return_value=True) as tap,
        ):
            scanned = action._scanned_daily_order(idx, card)
            action._exec_deliver_orders(None, state, snapshot(), "rush_leveling", "T", [scanned])
            self.assertEqual([c.args[2] for c in tap.call_args_list], [slot])
            self.assertFalse(state.executed)
            self.assertIn(f"{card['stock_owned']}/120", state.skipped[0].detail)
            evaluate.assert_not_called()
            before = dict(card, stock_owned=120 + card["stock_owned"])
            self.assertFalse(action._order_receipt_confirmed(None, frame, "T", str(idx), slot[1], before, delivered=True))
            self.assertFalse(action._order_receipt_confirmed(
                None, frame, "T", str(idx), slot[1], dict(before, item_name="锦缎"), delivered=False,
            ))

    def test_slot_six_weak_crops_require_three_votes_and_visible_digit_count(self):
        frame = white_strip(814, 640, 60, (
            0, 0, 828407545856, 1039280898048, 839993262080, 562699436032, 562691047424, 556223430656,
            556206653440, 552989622272, 551372718080, 826515914752, 4277719793664, 0, 0, 0,
        ))
        four = frame.copy()
        four[642:653, 858:863] = 255
        body = [flat("雪金锦袍", 608, 164, 110, 35, .999924), flat("需求物资", 648, 206, 72, 23, .999802),
                flat("雪金锦袍", 748, 274, 80, 20, .999), flat("120", 940, 272, 54, 32, .999789)]
        for img, bad, score, weak, button, want in (
            (frame, "2214", .853994, .629498, "交付订单", 221),
            (four, "2214", .853994, .629498, "交付订单", None),
            (None, "2214", .853994, .629498, "交付订单", None),
            (frame, "2214", .953994, .629498, "交付订单", None),
            (frame, "2214", .853994, .359498, "交付订单", None),
            (frame, "1221", .853994, .629498, "交付订单", None),
            (frame, "2214", .853994, .629498, "物资不足", None),
        ):
            ctx = Mock()
            ctx.run_recognition.side_effect = [
                {"all": [row(value, 844, 646, prob)]}
                for value, prob in ((bad, score), ("221", .912231), ("221", .986302), ("221", weak))
            ]
            with self.subTest(bad=bad, expected=want), patch.object(
                action, "ocr_roi", side_effect=[body, [flat(button, 923, 608, 93, 29, .999393)]],
            ):
                card = action._read_daily_order_card(ctx, img, "OrdCard", "5")
                self.assertEqual(card and card["stock_owned"], want)

        # 换成第 5 槽的冲突顺序和置信度，即使真实可交付也不能借缺货分支放行。
        for button in ("交付订单", "物资不足"):
            ctx = Mock()
            ctx.run_recognition.side_effect = [
                {"all": [row(value, 844, 646, prob)]}
                for value, prob in (("221", .890335), ("221", .953848), ("221", .943106), ("2214", .683756))
            ]
            with self.subTest(button=button), patch.object(
                action, "ocr_roi", side_effect=[body, [flat(button, 923, 608, 93, 29, .999393)]],
            ):
                self.assertIsNone(action._read_daily_order_card(ctx, frame, "OrdCard", "5"))

    def test_synthetic_predeposit_flat_rows_use_real_slash_or_verified_crop(self):
        frame = white_strip(580, 357, 120, (
            58061495906882287902392320, 2434483668456315288984839551728640, 2556198245022296410625673449717248,
            2576490490562115574976784812228352, 2312680431803661603445873747964160, 2272105786447296434892012873854976,
            2272105534858532254554100374450176, 2272105534858569149168147633287168, 2272105824934719734977830175387648,
            2272106327814793753552887836848128, 2272106327798265470862844045045760, 2272106330207852966495280701648896,
            2272106422096186731466729487085568, 2272105861437955335654098870480896, 1947586836298402754241940252798976,
        ))
        whole = [flat("1", 587, 356, 11, 14, .998901), flat("11762311", 595, 353, 98, 20, .957345)]
        for img, raw, limit, expected in (
            (frame, whole, 1762311, (1, 1762311)),
            (frame, whole, 1762312, None),
            (np.zeros_like(frame), whole, 1762311, None),
            (frame, [whole[0], dict(whole[1], score=.54)], 1762311, None),
        ):
            with self.subTest(limit=limit, expected=expected), patch.object(
                action, "ocr_roi", side_effect=[raw, [], []],
            ) as read:
                self.assertEqual(action._read_predeposit_pair(None, img, "P", expected_limit=limit), expected)
                self.assertTrue(all(call.kwargs["include_score"] for call in read.call_args_list))
        ctx = Mock()
        ctx.run_recognition.return_value = {"all": [row("1/1762311", score=.99)]}
        with patch.object(action, "ocr_roi", return_value=whole):
            self.assertEqual(action._read_predeposit_pair(ctx, object(), "P", expected_limit=1762311), (1, 1762311))
        self.assertEqual(ctx.run_recognition.call_args.args[2]["PLine"]["roi"], [585, 352, 110, 22])
        with patch.object(action, "ocr_roi", side_effect=[whole, [row("1/")], [row("1762311")]]) as read:
            self.assertEqual(action._read_predeposit_pair(None, object(), "P", expected_limit=1762311), (1, 1762311))
            self.assertEqual([call.args[2] for call in read.call_args_list], ["P", "PLeft", "PRight"])

    def test_synthetic_workshop_clipped_first_character_requires_room_name_and_level(self):
        for name, expected in (
            ("造纤维原料车间LV10", 10), ("人造纤维原料车间LV10", 10),
            ("造纤维车间LV7", 7), ("人造纤维厂", None), ("造纤维原料车间", None),
            ("造纤维原料车间LV100", None), ("造纤维原料车间LV10未解锁", None),
        ):
            with self.subTest(name=name):
                grid = parse_prison_grid_buildings([row(name, 781, 518)])
                self.assertEqual(grid["buildings"].get("raw_synthetic"), expected)
        locked = parse_prison_grid_buildings([row("造纤维原料车间LV10", 781, 518), row("未解锁", 780, 555)])
        self.assertNotIn("raw_synthetic", locked["buildings"])

    def test_late_workshop_observation_rechecks_only_missed_predeposit_and_corrects_plan(self):
        snap = snapshot()
        snap.prison.buildings.pop("raw_synthetic")
        report = plan_prison(snap)
        plan = build_prison_execution_plan(snap, report)
        initial = [name for name in snap.prison.buildings if name.startswith("raw_")]
        self.assertEqual(len(initial), 3)
        for allow_raw in (True, False):
            visits = []
            def fake_room(_, prefix, *args, state, **kwargs):
                if "Pre_" in prefix:
                    visits.append(prefix.split("Pre_")[-1])
                    return None, "not_found"
                return (797, 306), "ok"

            def late_grid(_, frame, name, roi, **kwargs):
                if "BuildLevelBefore_raw_synthetic" in name:
                    return [row("人造纤维原料车间LV10", 781, 274)]
                return []

            cfg = action.PrisonRuntimeConfig(enabled_modules=frozenset(
                ["building_upgrade"] + (["raw_predeposit"] if allow_raw else [])
            ))
            with (
                self.subTest(allow_raw=allow_raw),
                patch.object(action, "safe_screencap", return_value=object()),
                patch.object(action, "is_stopping", return_value=False),
                patch.object(action, "_ensure_on_prison_overview", return_value=True),
                patch.object(action, "ocr_roi", side_effect=late_grid),
                patch.object(action, "tap_point", return_value=False) as taps,
                patch.object(action, "_pan_and_find_room", side_effect=fake_room),
            ):
                receipt = action._execute_safe_auto_actions(
                    None, snapshot=snap, prison_report=report, execution_plan=plan, auto_scope="custom",
                    runtime_config=cfg, prefix="Exec",
                )
                self.assertFalse(receipt.interrupted_reason)
                self.assertEqual(visits, [*initial, "raw_synthetic"] if allow_raw else [])
                self.assertEqual(receipt.observed_raw_levels["raw_synthetic"], 10)
                self.assertFalse(any("TapRoom_raw_synthetic" in c.args[1] for c in taps.call_args_list))
                updated = snap.model_copy(deep=True)
                updated.prison.buildings = receipt.updated_building_levels(snap.prison.buildings)
                post_report = plan_prison(updated)
                self.assertFalse(any(r.building_id == "raw_synthetic" for r in post_report.building_recommendations))
                post_plan = build_prison_execution_plan(updated, post_report, receipt=receipt)
                self.assertFalse(any(step.target == "人造纤维原料车间" for step in post_plan.build_actions))
                if allow_raw:
                    self.assertFalse(any(step.action_type == "raw_predeposit" for step in post_plan.do_actions))
                self.assertFalse(any(o.status == "failed" for o in receipt.skipped))
        receipt = PrisonRunReceipt(mode="execute_safe_auto", observed_raw_levels={"raw_synthetic": 10},
                                   upgraded_buildings={"raw_synthetic": 1})
        self.assertEqual(receipt.updated_building_levels({"raw_synthetic": 9})["raw_synthetic"], 10)

    def test_late_grid_is_merged_while_finding_different_room(self):
        state = action._ExecState(15_184_444_159, 3400, 691363, 15_000_000)
        with (
            patch.object(action, "safe_screencap", return_value=object()),
            patch.object(action, "ocr_roi", return_value=[
                row("动物纤维原料车间LV10", 790, 155), row("人造纤维原料车间LV10", 794, 260),
            ]),
        ):
            pt, status = action._pan_and_find_room(
                None, "ExecPre_raw_animal", action.PRISON_RIGHT_WING_PAN_SWIPE, ("动物纤维原料车间",), state=state,
            )
        self.assertEqual(status, "ok")
        self.assertIsNotNone(pt)
        self.assertEqual(state.observed_raw_levels, {"raw_animal": 10, "raw_synthetic": 10})

    def test_slot_six_conflicting_inventory_needs_two_independent_agreeing_crops(self):
        body = [row("雪金锦袍", 664, 181), row("需求物资", 684, 217), row("雪金锦袍", 788, 284),
                row("120", 967, 288), row("212", 676, 442), row("181", 793, 442), row("2240", 912, 442)]
        buttons = [row("交付订单", 969, 622)]
        for a, b, expected in (
            ("221", "221件", 221), ("221/120", "２２１／１２０", 221), ("库存：221", "×221", 221),
            ("2214", "221", None), ("221/12", "221", None), ("", "", None),
            ("21", "21", None), ("021", "021", None),
        ):
            ctx = Mock()
            ctx.run_recognition.side_effect = [
                {"all": [row(text, 844, 646, score)]}
                for text, score in (("2214", .854), ("221", .912), (a, .99), (b, .99))
            ]
            with self.subTest(a=a, b=b), patch.object(action, "ocr_roi", side_effect=[body, buttons]):
                card = action._read_daily_order_card(ctx, object(), "OrdCard", "5")
                self.assertEqual(card and card["stock_owned"], expected)
                crops = [tuple(c.args[2][c.args[0]]["roi"]) for c in ctx.run_recognition.call_args_list]
                self.assertEqual(len(set(crops)), 4)
                self.assertTrue(all(x + w < 900 and y >= 635 for x, y, w, h in crops))

    def test_post_run_summary_distinguishes_exhausted_capacity_and_disabled_deletion(self):
        snap = snapshot()
        snap.prison.prisoners_current = 59
        snap.prison.prisoners_capacity = 216
        report = plan_prison(snap)
        receipt = PrisonRunReceipt(
            mode="execute_safe_auto", exhausted_warehouses=["原料仓库扩容", "成品仓库扩容"],
            coins_before=15_184_444_159, coins_after=15_180_604_818,
            skipped=[
                PrisonActionOutcome(category="do", action_type="order_deliver", target="槽位#6",
                                    status="skipped", detail="未能核实订单详情或库存。"),
                PrisonActionOutcome(category="do", action_type="order_delete_free", target="锦缎",
                                    status="skipped", detail="已关闭「低效订单免费删除」。"),
                PrisonActionOutcome(category="build", action_type="building_unlock", target="人造纤维原料车间",
                                    status="skipped", detail="条件未满足或已升级：已升级"),
                PrisonActionOutcome(category="do", action_type="raw_start_production", target="植物纤维原料车间",
                                    status="skipped", detail="未核实新增配员，暂缓启动原料车间采集，请检查人员选择与空闲人数。"),
            ],
        )
        snap.prison.work_tickets = 3400
        plan = build_prison_execution_plan(snap, report, receipt=receipt, scanned_shop_rows=[
            {"base_good_name": "牛仔裤", "remaining": 0, "locked": True},
        ])
        summary = " ".join(format_mxu_plain_summary(report, execution_plan=plan, run_receipt=receipt))
        self.assertIn("可购买容量均为 0", summary)
        self.assertNotIn("资金触底", summary)
        self.assertIn("无可兑配方", summary)
        self.assertIn("槽位#6库存未核实", summary)
        self.assertIn("3,839,341", summary)
        guides = build_semi_auto_guidance(snap, report, plan, receipt)
        self.assertFalse(any(g.category in ("orders", "unlock") for g in guides))
        self.assertNotIn("无剩余空闲", str(guides))
        self.assertIn("未能确认新增配员", str(guides))

    def test_checkin_empty_returns_via_roster_without_selecting_or_confirming(self):
        empty = [row("办理入住", 308, 34), row("暂无囚犯", 639, 442),
                 row("一键全选", 951, 686), row("确认办理", 1153, 686)]
        status = [row("未整顿囚犯数量 0/ 32", 132, 684), row("整顿中囚犯数量59/ 216", 409, 685)]
        roster = [row("办理囚犯入住", 1155, 686)]
        pages = {"checkin": empty + status, "roster": roster}
        for lost in (False, True):
            page = "overview"
            state = action._ExecState(15_183_655_931, 3400, 691363, 15_000_000)

            def click(_, name, pt):
                nonlocal page
                if name.endswith("TapPrisonerBar"):
                    page = "roster"
                elif name.endswith("TapCheckinBtn"):
                    page = "checkin"
                elif "CheckinDoneBack" in name:
                    page = "missing" if lost else ("roster" if page == "checkin" else "overview")
                else:
                    self.fail(name)
                return True

            def read(_, frame, name, roi):
                if frame == "overview":
                    return TOP if "Top" in name else DOCK
                return pages.get(frame, [])

            with (
                self.subTest(lost=lost),
                patch.object(action, "safe_screencap", side_effect=lambda _: page),
                patch.object(action, "is_stopping", return_value=False),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "tap_point", side_effect=click) as taps,
                patch.object(action, "ocr_roi", side_effect=read),
                patch.object(action, "_dismiss_prison_tooltip_if_present", return_value=(False, None)),
            ):
                action._exec_checkin_prisoners(None, state, snapshot(), "Exec")
                self.assertFalse(state.executed)
                self.assertIn("暂无", state.skipped[0].detail)
                if lost:
                    self.assertIn("入住", state.interrupted_reason)
                    self.assertEqual(state.guard_aborts[0].target, "囚犯入住")
                else:
                    self.assertEqual(page, "overview")
                    self.assertTrue(action._ensure_on_prison_overview(None, "NextWarehouse"))
                    self.assertEqual(taps.call_count, 4)
                    self.assertFalse(state.interrupted_reason)

    def test_child_explicit_checkin_roster_and_reward_anchors(self):
        for rows, ok in (
            ([row("暂无囚犯"), row("一键全选")], False), ([row("整顿中心等级LV11")], False),
            ([row("办理入住"), row("确认办理")], True), ([row("办理囚犯入住", 1155, 686)], True),
            ([row("办理囚犯入住", 1155, 180)], False), ([row("整顿中心等级奖励"), row("未达成")], True),
        ):
            with self.subTest(rows=rows), patch.object(action, "ocr_roi", return_value=rows):
                self.assertEqual(action._known_prison_child(None, "C", object()), ok)

    def test_eight_visible_order_rows_and_nonconsecutive_room_ids(self):
        names = ("锦缎", "西服面料", "牛仔布", "防弹背心", "轻奢女装", "雪金锦袍", "锦缎", "牛仔裤")
        rows = [row(name, 1134, y) for name, y in zip(names, (106, 181, 256, 330, 405, 480, 554, 629))]
        rows += [row("CHEONG SAM PURCHASE", 1144, 119), row("✔", 1257, 464)]
        with (
            patch.object(action, "ocr_roi", return_value=rows),
            patch.object(action, "_read_daily_order_card", side_effect=[{"item_name": name} for name in names]),
            patch.object(action, "is_stopping", return_value=False),
            patch.object(action, "sleep_with_stop", return_value=True),
            patch.object(action, "safe_screencap", return_value=object()),
            patch.object(action, "tap_point", return_value=True) as tap,
        ):
            cards = action._scan_daily_orders_slots(None, object(), "PrisonPlan")
            self.assertEqual(tuple(c[2]["item_name"] for c in cards), names)
            self.assertEqual(tap.call_count, 7)
        self.assertEqual(len(action._unlocked_order_slot_points(rows + [row("LV10解锁", 1144, 330)])), 3)
        self.assertEqual(action._unlocked_order_slot_points([]), [])
        for kind in ("生产车间", "整顿宿舍"):
            self.assertEqual([label for label, _ in action._room_specs((3, 1), 2, kind)],
                             ["1号" + kind, "3号" + kind])
            self.assertEqual(len(action._room_specs((), 3, kind)), 3)

    def test_predeposit_missing_slash_requires_independent_split_and_limit(self):
        for text, qty, limit, x, width in (
            ("11762311", 1, 1_762_311, 595, 98),
            ("239558212499000", 2_395_582, 2_499_000, 548, 183),
            ("146424911543608", 1_464_249, 1_543_608, 550, 181),
        ):
            whole = [dict(row(text), box=[x, 353, width, 20])]
            if qty == 1:
                whole.insert(0, row("1", 592, 363))
            self.assertIsNone(action.parse_predeposit_modal_qty(whole))
            for slash, right, expected in (("/", limit, (qty, limit)), ("", limit, None), ("/", limit + 1, None)):
                with self.subTest(text=text, slash=slash, right=right), patch.object(
                    action, "_spending_ocr", side_effect=[whole, [row(str(qty) + slash)], [row(str(right))]],
                ):
                    self.assertEqual(action._read_predeposit_pair(None, object(), "Pre", expected_limit=limit), expected)
        self.assertEqual(action.parse_predeposit_modal_qty([row("1549358/1633330")]), (1549358, 1633330))
        self.assertIsNone(action.parse_predeposit_modal_qty([row("1549358/1633330", score=.4)]))
        self.assertIsNone(action.parse_predeposit_modal_qty([row("1999999/1633330")]))
        self.assertIsNone(action.parse_predeposit_balance([row("866670"), row("2416028", y=300)]))

    def test_post_run_plan_excludes_exhausted_and_already_handled_costs(self):
        snap = snapshot()
        report = plan_prison(snap)
        receipt = PrisonRunReceipt(
            mode="execute_safe_auto", exhausted_warehouses=["原料仓库扩容", "成品仓库扩容"],
            predeposit_balances={"缝纫工具原料车间": 2416028, "人造纤维原料车间": None},
        )
        plan = build_prison_execution_plan(snap, report, receipt=receipt,
            scanned_shop_rows=[{"base_good_name": "牛仔裤", "remaining": 0, "locked": True}])
        allowed = {step.target for step in (*plan.build_actions, *plan.buy_actions, *plan.do_actions) if step.allowed}
        self.assertFalse({"原料仓库扩容", "仓库铁盟币扩容", "研发配方", "缝纫工具原料车间", "人造纤维原料车间", "禁闭室"} & allowed)
        self.assertFalse(any(r.priority == "blocker" and r.building_id == "confinement_room"
                             for r in report.building_recommendations))

    def test_sewing_balance_retries_animation_and_checks_predeposit_cancel(self):
        snap = snapshot()
        snap.prison.buildings = {"raw_sewing": 10}
        label = "缝纫工具原料车间"
        self.assertEqual(action.parse_predeposit_balance([row("盟币存量 489693")]), 489693)
        for outcome in ("late", "unreadable", "canceled", "stuck", "changed", "tap_failed"):
            state = action._ExecState(15_181_745_200, 3400, 691363, 15_000_000,
                                      enabled_modules=frozenset({"raw_predeposit"}))
            first_balance = 2416028 if outcome == "late" else 737689
            taps = []
            balances = []

            def button(_, node, pt):
                taps.append(node)
                return not ("PreCancel" in node and outcome == "tap_failed")

            def read(_, frame, node, roi, **kwargs):
                if "PreBubble" in node:
                    return [row("生产", 600, 210)]
                if "RawAct" in node:
                    return [row("预计生产时间00:00:00")]
                if "RawWorkers" in node:
                    return [row("工作名单0/15")]
                if "RawPanelWhChk" in node:
                    return [row("原料仓库5858/6000")]
                if "PreBal_" in node:
                    self.assertTrue(kwargs["include_score"])
                    balances.append(frame)
                    if len(balances) == 1 or outcome == "unreadable":
                        return [flat("额外生产率", 225, 408, 93, 21, .999168)]
                    delta = int(outcome == "changed" and any("PreCancel" in tag for tag in taps))
                    return [flat(str(first_balance + delta), 92, 431, 85, 24, .999784)]
                if "PreExitButtons" in node and outcome == "stuck":
                    return [row("取消", 345, 550)]
                return []

            with (
                self.subTest(outcome=outcome),
                patch.object(action, "safe_screencap", side_effect=lambda ctx: object()),
                patch.object(action, "is_stopping", return_value=False),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "tap_point", side_effect=button),
                patch.object(action, "swipe_points") as swipe,
                patch.object(action, "_pan_and_find_room", return_value=((700, 350), "ok")),
                patch.object(action, "ocr_roi", side_effect=read),
                patch.object(action, "_try_claim_raw_prod_panel_output", return_value=(False, None)),
                patch.object(action, "_exit_zoomed_panel_to_overview", return_value=True),
            ):
                action._exec_predeposit_raw_workshops(None, state, snap, 2_500_000, "T")
                self.assertIsNot(balances[0], balances[1])
                self.assertEqual(state.predeposit_balances[label], None if outcome == "unreadable" else first_balance)
                self.assertEqual(sum("TapPreProd" in t for t in taps), 1)
                self.assertEqual(sum("PreCancel" in t for t in taps), int(outcome not in ("late", "unreadable")))
                self.assertFalse(any("PreConfirm" in t for t in taps))
                self.assertEqual(state.live_coins, 15_181_745_200)
                self.assertFalse(state.executed)
                swipe.assert_not_called()
                if outcome in ("stuck", "changed", "tap_failed"):
                    self.assertIn("未能确认取消", state.interrupted_reason)
                    self.assertEqual(state.skipped[-1].status, "failed")
                    self.assertNotIn("已取消", state.skipped[-1].detail)
                    self.assertIn("PreCancel", taps[-1])
                elif outcome == "canceled":
                    self.assertIn("已取消", state.skipped[-1].detail)
                    self.assertFalse(state.interrupted_reason)
                elif outcome == "unreadable":
                    self.assertIn("未核实铁盟币存量", state.skipped[-1].detail)
                else:
                    self.assertFalse(state.skipped)

    def test_raw_overflow_cancel_needs_fresh_panel_and_no_modal_buttons(self):
        modal = [flat("仓库容量即将达到上限，领取后将丢失部分物品", 403, 347, 472, 25, .999),
                 flat("取消", 319, 486, 53, 32, .999), flat("确认", 957, 486, 53, 32, .999)]
        for outcome in ("closed", "stuck", "blank", "buttons", "failed"):
            state = action._ExecState(15_181_745_200, 3400, 691363, 15_000_000)
            def read(_, frame, node, roi, **kwargs):
                if "RawPanelClaimChk" in node:
                    return [row("可领取", 255, 302)]
                if "WhOverflowExit" in node:
                    if outcome == "stuck" or node.endswith("0"):
                        return modal
                    return modal[1:] if outcome == "buttons" else []
                if "WhOverflow" in node:
                    return modal
                if "RawPanelWhBack" in node and outcome != "blank":
                    return [row("原料仓库容量"), row("5858/6000")]
                return []
            with (
                self.subTest(outcome=outcome),
                patch.object(action, "safe_screencap", return_value=object()),
                patch.object(action, "is_stopping", return_value=False),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "tap_point", side_effect=[True, outcome != "failed"]) as tap,
                patch.object(action, "ocr_roi", side_effect=read),
            ):
                claimed, image = action._try_claim_raw_prod_panel_output(
                    None, state, snapshot(), "raw_animal", "动物纤维原料车间", object(), "P",
                )
                self.assertFalse(claimed)
                self.assertEqual(tap.call_count, 2)
                self.assertEqual(tap.call_args.args[2], (346, 502))
                self.assertEqual(bool(state.interrupted_reason), outcome != "closed")
                self.assertEqual(image is None, outcome != "closed")
                self.assertEqual(state.skipped[-1].status, "skipped" if outcome == "closed" else "failed")

    def test_predeposit_records_only_exact_balance_increase_and_never_reconfirms(self):
        snap = snapshot()
        snap.prison.buildings = {"raw_sewing": 10}
        for slid, after, count in (
            ("1549358/1633330", "2416028", 1),
            ("1549358/1633330", "2416029", 0),
            ("1549358/1633331", "2416028", 0),
            ("154935811633330", "2416028", 0),
            ("1/1633330", "866670", 0),
        ):
            state = action._ExecState(15_183_655_931, 3400, 691363, 15_000_000,
                                      enabled_modules=frozenset({"raw_predeposit"}))
            def read(_, frame, node, roi, **kwargs):
                if "PreBubble" in node:
                    return [row("生产", 600, 210)]
                if "PreBal_" in node:
                    return [row("866670", 117, 450)]
                if "PreModalQty" in node:
                    return [row("1/1633330", 639, 363)]
                if "PreSlidQty" in node:
                    return [row(slid, 640, 363)]
                if "PreAfterBal" in node:
                    return [row("866670" if node.endswith("_0") else after, 121, 450)]
                return []
            with (
                self.subTest(slid=slid, after=after),
                patch.object(action, "safe_screencap", return_value=object()),
                patch.object(action, "is_stopping", return_value=False),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "tap_point", return_value=True) as tap,
                patch.object(action, "swipe_points", return_value=True),
                patch.object(action, "_pan_and_find_room", return_value=((700, 350), "ok")),
                patch.object(action, "ocr_roi", side_effect=read),
                patch.object(action, "is_raw_prod_detail_entries", return_value=True),
                patch.object(action, "_try_claim_raw_prod_panel_output", return_value=(False, None)),
                patch.object(action, "_exit_zoomed_panel_to_overview", return_value=True),
            ):
                action._exec_predeposit_raw_workshops(None, state, snap, 2_500_000, "T")
                self.assertEqual(state.live_coins, 15_183_655_931 - count * 1_549_358)
                self.assertEqual(len(state.executed), count)
                confirms = [c for c in tap.call_args_list if "PreConfirm" in c.args[1]]
                self.assertEqual(len(confirms), int(slid == "1549358/1633330"))
                if count:
                    self.assertEqual(state.predeposit_balances["缝纫工具原料车间"], 2416028)
                elif confirms:
                    self.assertTrue(state.interrupted_reason)
                else:
                    self.assertTrue(any("PreCancel" in c.args[1] for c in tap.call_args_list))

    def test_order_execution_visits_all_eight_even_with_repeated_goods(self):
        rows = [row("锦缎", 1117, y) for y in (106, 181, 256, 330, 405, 480, 554, 629)]
        state = action._ExecState(15_183_655_931, 3400, 691363, 15_000_000)
        card = dict(item_name="锦缎", quantity=120, stock_owned=1059, deliverable=True)
        with (
            patch.object(action, "_enter_daily_orders_screen", return_value=(object(), True, False, False)),
            patch.object(action, "_read_daily_order_card", return_value=card),
            patch.object(action, "evaluate_black_moon_order", return_value=Mock(action="deliver")),
            patch.object(action, "_order_receipt_confirmed", return_value=True),
            patch.object(action, "_back_to_prison_overview", return_value=True),
            patch.object(action, "ocr_roi", return_value=rows),
            patch.object(action, "is_stopping", return_value=False),
            patch.object(action, "sleep_with_stop", return_value=True),
            patch.object(action, "safe_screencap", return_value=object()),
            patch.object(action, "tap_point", return_value=True) as tap,
        ):
            scanned = [action._scanned_daily_order(idx, card) for idx in range(8)]
            action._exec_deliver_orders(None, state, snapshot(), "rush_leveling", "T", scanned)
            self.assertEqual(len(state.executed), 8)
            self.assertEqual([c.args[2] for c in tap.call_args_list if "OrdSlot" in c.args[1]],
                             list(action.ORDERS_SLOT_POINTS))


    def test_order_stock_uses_complete_digit_line_and_requires_consistent_button(self):
        body = [row("锦缎", 637, 181), row("需求物资", 684, 217), row("120", 967, 288), row("059", 845, 647)]
        for raw, button, readings, expected in (
            ("50", "交付订单", ("1059", "1059"), 1059),
            ("50", "交付订单", ("1059", "10594"), None),
            ("50", "交付订单", ("059", "059"), None),
            ("50", "交付订单", ("50", "50"), None),
            ("60", "物资不足", ("60", "60"), 60),
            ("60", "物资不足", ("160", "160"), None),
        ):
            ctx = Mock()
            ctx.run_recognition.side_effect = [{"all": [row(value, 844, 646)]} for value in readings]
            buttons = [row(raw, 852, 646), row(button, 969, 622)]
            with self.subTest(button=button, readings=readings), patch.object(action, "ocr_roi", side_effect=[body, buttons]):
                card = action._read_daily_order_card(ctx, object(), "OrdCard", "0")
                self.assertEqual(card and card["stock_owned"], expected)
                if card:
                    self.assertEqual(card["quantity"], 120)
                self.assertEqual(ctx.run_recognition.call_count, 2)
                for call in ctx.run_recognition.call_args_list:
                    self.assertTrue(call.args[2][call.args[0]]["only_rec"])

    def test_exhausted_capacity_never_opens_the_purchase_or_premium_tabs(self):
        cards = [row("仓库容量购买", 495, 434), row("可购买容量数", 493, 482),
                 row("0", 494, 520), row("仓库容量扩建计划", 792, 434)]
        self.assertTrue(is_warehouse_purchase_exhausted(cards))
        self.assertFalse(is_warehouse_purchase_exhausted(cards[:2] + [row("0", 792, 520)]))
        self.assertFalse(is_warehouse_purchase_exhausted(cards + [row("30", 535, 520)]))

        def read(_, frame, name, roi, *, include_score=False):
            if "WhCards" in name:
                self.assertTrue(include_score)
                return cards
            if "ExecWhChk" in name:
                return [row("原料仓库"), row("成品仓库")]
            return []

        state = action._ExecState(80_000_000, 3400, 0, 15_000_000)
        with (
            patch.object(action, "safe_screencap", return_value=object()),
            patch.object(action, "is_stopping", return_value=False),
            patch.object(action, "sleep_with_stop", return_value=True),
            patch.object(action, "poll_screen", return_value=(object(), True, False)),
            patch.object(action, "ocr_roi", side_effect=read),
            patch.object(action, "_back_to_prison_overview", return_value=True),
            patch.object(action, "tap_point", return_value=True) as tap,
        ):
            action._exec_expand_warehouses_coins_only(None, state, "Wh")
        self.assertFalse(state.guard_aborts)
        self.assertEqual(len(state.skipped), 2)
        self.assertTrue(all("可购买容量数为 0" in outcome.detail for outcome in state.skipped))
        self.assertFalse(any("BuyCard" in call.args[1] or "Confirm" in call.args[1] for call in tap.call_args_list))

    def test_sale_and_construction_quotes_keep_billion_units_on_balance_side_only(self):
        rows = parse_exchange_shop_recipe_rows([
            row("牛仔裤缝制法", 577, 252), row("已兑换完", 642, 211),
            row("15.2b/180k", 743, 249), row("3.4k/1.8k", 827, 250),
        ])
        self.assertEqual((rows[0]["locked"], rows[0]["remaining"]), (True, 0))
        self.assertEqual((rows[0]["coin_cost"], rows[0]["ticket_cost"]), (180_000, 1_800))
        quote = parse_room_build_panel([row("1.8m / 15.2b", 798, 490)], [row("已升级")])
        self.assertEqual(quote["required_coins"], 1_800_000)
        self.assertFalse(quote["can_build"])
        self.assertIsNone(parse_room_build_panel([row("15.2b/1.8m", 798, 490)], [row("建造")])["required_coins"])

    def test_order_card_returns_via_foyer_after_top_and_dock_disappear(self):
        foyer = [row("黑月订单站"), row("运输订单"), row("每周订单")]
        with (
            patch.object(action, "safe_screencap", return_value=object()),
            patch.object(action, "is_stopping", return_value=False),
            patch.object(action, "poll_screen", side_effect=[(object(), None, False), (object(), "overview", False)]),
            patch.object(action, "_dismiss_prison_tooltip_if_present", return_value=(False, None)),
            patch.object(action, "ocr_roi", side_effect=[
                [row("需求物资"), row("删除订单"), row("物资不足")], foyer, foyer,
            ]),
            patch.object(action, "tap_point", return_value=True) as tap,
        ):
            self.assertTrue(action._back_to_prison_overview(None, "Ord"))
            self.assertEqual(tap.call_count, 2)

    def test_lobby_transition_is_bounded_and_does_not_retry_back(self):
        for stopped, retries in ((True, 0), (False, 5)):
            with (
                self.subTest(stopped=stopped),
                patch.object(action, "return_to_lobby", return_value=False) as navigate,
                patch.object(planning_lobby, "is_stopping", return_value=stopped),
                patch.object(planning_lobby, "sleep_with_stop", return_value=True),
                patch.object(planning_lobby, "can_tap_lobby", return_value=False) as check,
            ):
                self.assertFalse(action._return_prison_to_lobby(None, "Finish"))
                navigate.assert_called_once()
                self.assertEqual(check.call_count, retries)

    def test_entry_from_prison_waits_for_lobby_before_reading_uid(self):
        with (
            patch.object(action, "return_to_lobby", return_value=False) as navigate,
            patch.object(planning_lobby, "sleep_with_stop", return_value=True),
            patch.object(planning_lobby, "can_tap_lobby", side_effect=[False, True]) as check,
            patch.object(action, "safe_screencap", return_value=object()),
            patch.object(action, "open_drawer", return_value=(None, [])) as drawer,
            patch.object(action, "tap_point") as tap,
        ):
            self.assertEqual(action._navigate_lobby_to_prison(None, "Start")[3], "uid_unverified")
        navigate.assert_called_once()
        self.assertEqual(check.call_count, 2)
        drawer.assert_called_once()
        tap.assert_not_called()

    def test_drawer_excludes_icons_even_if_framework_strips_scores(self):
        entries = [
            row("资产", 139, 215), row("15184352847", 248, 216), row("0", 328, 215, .41),
            row("2", 367, 216, .05), row("691303+", 439, 214), row("25/904+", 413, 267),
        ]
        for rows in (entries, [{k: v for k, v in e.items() if k != "score"} for e in entries]):
            wallet = parse_drawer_wallet(rows)
            self.assertEqual((wallet["coins"], wallet["huashi"]), (15_184_352_847, 691_303))
        self.assertNotIn("huashi", parse_drawer_wallet(entries + [row("123", 455, 212)]))

    def test_level_60_power_and_single_dock_after_warehouse(self):
        parsed = parse_prison_top_bar(TOP)
        self.assertEqual((parsed["level"], parsed["exp"], parsed["exp_next"]), (60, 19951, 2170))
        self.assertEqual((parsed["prisoners_current"], parsed["prisoners_capacity"]), (88, 216))
        self.assertEqual((parsed["power_used"], parsed["power_max"]), (41000, 67000))
        self.assertTrue(is_prison_overview_entries(TOP, DOCK))
        self.assertFalse(is_prison_room_zoomed_entries(TOP, DOCK))
        self.assertFalse(is_prison_overview_entries(TOP[:-1], DOCK))
        self.assertFalse(is_prison_overview_entries(TOP, DOCK + [row("整顿中心")]))

    def test_post_pan_overview_never_clicks_back_even_with_room_names(self):
        grid = [row("研发中心LV60", 993, 666), row("1号整顿宿舍"), row("1号生产车间"), row("事项一览")]
        _, y, _, height = PRISON_OVERVIEW_GRID_ROI
        self.assertGreaterEqual(y + height, 671)
        self.assertEqual(parse_prison_grid_buildings(grid)["buildings"]["research_center"], 60)
        with (
            patch.object(action, "safe_screencap", return_value=object()),
            patch.object(action, "ocr_roi", side_effect=[TOP + DOCK + grid, TOP, DOCK]),
            patch.object(action, "tap_point") as tap,
        ):
            self.assertTrue(action._back_to_prison_overview(None, "Warehouse"))
            tap.assert_not_called()

    def test_todo_and_orders_are_known_return_pages(self):
        for labels in (
            ("整顿中心任务", "奖励物品", "追踪", "已领取"),
            ("订单记录", "需求物资", "删除订单", "物资不足", "ITEM PURCHASE"),
        ):
            with self.subTest(labels=labels), patch.object(action, "ocr_roi", return_value=[row(s) for s in labels]):
                self.assertTrue(action._known_prison_child(None, "Finish", object()))

    def test_stop_before_prison_finish_does_not_press_back(self):
        with (
            patch.object(action, "is_stopping", return_value=True),
            patch.object(action, "_return_prison_to_lobby") as back,
        ):
            action._finish_prison_scan(
                None, "Finish", drawer_wallet={}, fresh_assets={}, report=plan_prison(snapshot()),
                receipt=PrisonRunReceipt(mode="execute_safe_auto"), diag=Mock(),
            )
        back.assert_not_called()

    def test_entry_money_change_and_lobby_failure_survive_in_receipt(self):
        report = plan_prison(snapshot())
        receipt = PrisonRunReceipt(mode="execute_safe_auto", coins_before=15_183_587_047, coins_after=15_183_587_047)
        with (
            patch.object(action, "is_stopping", return_value=False),
            patch.object(action, "_return_prison_to_lobby", return_value=False),
            patch.object(action, "safe_screencap", return_value=None),
        ):
            receipt = action._finish_prison_scan(
                None, "Finish", drawer_wallet={"coins": 15_184_352_847},
                fresh_assets={"coins": 15_183_587_047}, report=report, receipt=receipt, diag=Mock(),
            )
        self.assertEqual(receipt.entry_coins_delta, -765800)
        self.assertIn("大厅", receipt.interrupted_reason)
        self.assertIsNone(report.work_tickets)
        for output in (format_prison_plan_markdown(report), "\n".join(format_mxu_plain_summary(report, run_receipt=receipt))):
            self.assertIn("-765,800", output)
            self.assertIn("未核实", output)
            self.assertIn("大厅", output)

    def test_max_or_unknown_research_does_not_undo_built_workshops(self):
        for research in (60, 0):
            snap = snapshot(research)
            report = plan_prison(snap)
            plan = build_prison_execution_plan(snap, report)
            self.assertEqual(report.power_free, 26000)
            self.assertEqual(report.recommended_dorm_and_workshop_cap, 6)
            self.assertNotIn("已达上限", format_prison_plan_markdown(report))
            for rec in report.building_recommendations:
                self.assertNotIn(rec.building_id, ("research_center", "power_center"))
                if rec.building_id in RAW_WORKSHOP_IDS:
                    self.assertNotIn("未解锁", rec.action)
            self.assertFalse(any(s.target in ("研发中心", "电力中心") for s in plan.build_actions))

    def test_lost_overview_is_not_a_premium_currency_guard(self):
        snap = snapshot()
        report = plan_prison(snap)
        receipt = PrisonRunReceipt(mode="execute_safe_auto", guard_aborts=[
            PrisonActionOutcome(category="guard", action_type="overview_lost", target="事项一览", status="guard_abort"),
        ])
        guides = build_semi_auto_guidance(snap, report, run_receipt=receipt)
        self.assertNotIn("huashi", [g.category for g in guides])

    def test_quick_cancel_only_reads_count_without_clearing_preselected_workers(self):
        for after, expected in (("0/15", 0), ("3/15", 3), ("21/15", 0), ("5/19", 0)):
            with (
                self.subTest(count=after),
                patch.object(action, "is_stopping", return_value=False),
                patch.object(action, "ocr_roi", side_effect=[[row("一键取消")], [row("车间囚犯数量" + after)]]),
                patch.object(action, "tap_point") as tap,
            ):
                _, count, added, stopped = action._pick_prisoners_with_filter_and_quick_select(
                    None, object(), initial_assigned=0, capacity=15, preferred_specialty="", node_prefix="Raw_",
                )
                self.assertFalse(stopped)
                self.assertEqual((count, added), (expected, expected))
                tap.assert_not_called()
