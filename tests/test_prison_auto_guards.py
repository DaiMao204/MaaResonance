from __future__ import annotations

from contextlib import contextmanager
import importlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from tests.offline_agent import offline_agent_import

from maa_resonance.logic.planning import (
    AccountSnapshot,
    PrisonActionOutcome,
    PrisonOrder,
    PrisonPlanOptions,
    PrisonRunReceipt,
    compute_predeposit_slider_x,
    find_production_recipe_card_point,
    find_production_select_all_point,
    find_room_bubble_point,
    format_mxu_plain_summary,
    format_planning_report_html,
    is_exchange_shop_entries,
    is_orders_foyer_entries,
    parse_exchange_shop_recipe_rows,
    parse_exchange_shop_top_bar,
    parse_predeposit_balance,
    parse_predeposit_modal_qty,
    parse_production_ready_panel,
    parse_room_build_panel,
    parse_single_order_card,
    parse_warehouse_modal_remaining,
    plan_prison,
    sample_roi_mean_brightness,
    snapshot_from_account_payload,
    verify_power_room_upgrade_tab_safe,
    verify_warehouse_coins_tab_safe,
)

ROOT = Path(__file__).resolve().parents[1]


def production_receipt(name, count="4/4"):
    label = next(f"{n}号生产车间" for n in (1, 2, 3) if f"{n}号生产车间" in name)
    title = dict(text=label, score=.999, box=[462, 22, 110, 23])
    if "ProdAfterChk" in name:
        return [title, dict(text="全部加速", score=.99, box=[1185, 668, 84, 29])]
    return [title, dict(text="成品仓库容量", score=.99, box=[801, 21, 101, 22]),
            dict(text="0/8500", score=.99, box=[940, 22, 58, 20]),
            dict(text="已选中人数", score=.99, box=[824, 484, 118, 22]),
            dict(text=count, score=.99, box=[1009, 485, 44, 23]),
            dict(text="一键取消", score=.99, box=[1156, 485, 76, 19])]


@contextmanager
def _real_maa_agent_env():
    """临时移除测试桩 `maa.*` 模块，确保导入实装 CustomAction 并避免污染后续发现测试。"""
    saved: dict[str, object] = {}
    maa_mod = sys.modules.get("maa")
    stashed = maa_mod is not None and not hasattr(maa_mod, "__path__")
    if stashed:
        for name in list(sys.modules):
            if name == "maa" or name.startswith("maa."):
                saved[name] = sys.modules.pop(name)
    try:
        try:
            ca_mod = importlib.import_module("maa.custom_action")
            if not hasattr(ca_mod.CustomAction, "RunResult"):
                yield False
                return
            with offline_agent_import():
                yield True
        except ImportError:
            yield False
    finally:
        if stashed:
            for name in list(sys.modules):
                if name == "maa" or name.startswith("maa."):
                    sys.modules.pop(name, None)
            sys.modules.update(saved)


def _make_tab_frame(
    left_roi: tuple[int, int, int, int],
    right_roi: tuple[int, int, int, int],
    *,
    left_rgb: tuple[int, int, int],
    right_rgb: tuple[int, int, int],
    height: int = 720,
    width: int = 1280,
) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    for roi, color in ((left_roi, left_rgb), (right_roi, right_rgb)):
        rx, ry, rw, rh = roi
        x1 = int(round(rx * width / 1280.0))
        y1 = int(round(ry * height / 720.0))
        x2 = int(round((rx + rw) * width / 1280.0))
        y2 = int(round((ry + rh) * height / 720.0))
        img[y1:y2, x1:x2] = np.array(color, dtype=np.uint8)
    return img


class PrisonAutoPixelGuardsTests(unittest.TestCase):
    def test_warehouse_coins_tab_guard_passes_and_fails_closed(self) -> None:
        left_roi = (372, 436, 40, 16)
        right_roi = (870, 436, 40, 16)
        ok_ocr = [{"text": "铁盟币 10000 剩余100次", "box": [380, 430, 180, 30]}]

        # 720p 与 1080p 下均识别左侧白底 + 右侧暗灰
        for h, w in ((720, 1280), (1080, 1920)):
            safe_img = _make_tab_frame(
                left_roi,
                right_roi,
                left_rgb=(253, 253, 251),
                right_rgb=(42, 42, 42),
                height=h,
                width=w,
            )
            ok, msg = verify_warehouse_coins_tab_safe(safe_img, ok_ocr)
            self.assertTrue(ok, msg=msg)

        # 页签反转（不小心切到右侧桦石页签）：右白左黑必须硬拦截
        swapped_img = _make_tab_frame(
            left_roi,
            right_roi,
            left_rgb=(42, 42, 42),
            right_rgb=(253, 253, 251),
        )
        ok_swap, reason_swap = verify_warehouse_coins_tab_safe(swapped_img, ok_ocr)
        self.assertFalse(ok_swap)
        self.assertIn("拦截", reason_swap)

        # 两边同白或同黑、缺铁盟币 OCR、空图全部 fail-closed
        both_dark = _make_tab_frame(left_roi, right_roi, left_rgb=(42, 42, 42), right_rgb=(42, 42, 42))
        self.assertFalse(verify_warehouse_coins_tab_safe(both_dark, ok_ocr)[0])
        both_white = _make_tab_frame(left_roi, right_roi, left_rgb=(250, 250, 250), right_rgb=(250, 250, 250))
        self.assertFalse(verify_warehouse_coins_tab_safe(both_white, ok_ocr)[0])
        safe_img = _make_tab_frame(left_roi, right_roi, left_rgb=(253, 253, 251), right_rgb=(42, 42, 42))
        self.assertFalse(verify_warehouse_coins_tab_safe(safe_img, [{"text": "桦石"}])[0])
        self.assertFalse(verify_warehouse_coins_tab_safe(None, ok_ocr)[0])
        self.assertIsNone(sample_roi_mean_brightness(None, left_roi))

    def test_power_room_upgrade_tab_guard_passes_and_fails_closed(self) -> None:
        left_roi = (805, 24, 40, 14)
        right_roi = (1180, 24, 40, 14)
        ok_ocr = [{"text": "房间升级", "box": [830, 22, 110, 32]}, {"text": "安装电机 0/20", "box": [1080, 22, 120, 32]}]

        safe_img = _make_tab_frame(left_roi, right_roi, left_rgb=(252, 252, 250), right_rgb=(36, 39, 46))
        self.assertTrue(verify_power_room_upgrade_tab_safe(safe_img, ok_ocr)[0])

        motor_tab_active = _make_tab_frame(left_roi, right_roi, left_rgb=(36, 39, 46), right_rgb=(252, 252, 250))
        ok, msg = verify_power_room_upgrade_tab_safe(motor_tab_active, ok_ocr)
        self.assertFalse(ok)
        self.assertIn("电力中心护栏", msg)
        self.assertFalse(verify_power_room_upgrade_tab_safe(safe_img, [])[0])
        self.assertFalse(verify_power_room_upgrade_tab_safe(None, ok_ocr)[0])


class PrisonAutoParsersTests(unittest.TestCase):
    def test_incomplete_machine_and_exchange_quotes_are_not_prices(self):
        from maa_resonance.logic.planning.prison_auto_guards import (
            parse_exchange_shop_item_rows,
            parse_workshop_machine_upgrade_cost,
        )

        for score, suffix in ((.1, ""), (.98, ",000"), (.98, "K"), (.98, "000")):
            def quote(x, y):
                values = [{"text": "30M/100", "box": [x, y, 55, 20], "score": score}]
                if suffix:
                    values.append({"text": suffix, "box": [x + 64, y, 10, 20], "score": .1})
                return values
            with self.subTest(score=score, suffix=suffix):
                machine = parse_workshop_machine_upgrade_cost(
                    quote(951, 670) + [{"text": "2.6k/100", "box": [1050, 675, 65, 20]}],
                    [{"text": "机器升级", "box": [1145, 645, 90, 28]}],
                )
                self.assertIsNone(machine["required_coins"])
                self.assertEqual(parse_exchange_shop_recipe_rows([
                    {"text": "牛仔裤缝制法", "box": [510, 202, 110, 24]},
                    *quote(700, 205), {"text": "7.7k/1,800", "box": [805, 205, 70, 20]},
                ]), [])
                self.assertEqual(parse_exchange_shop_item_rows([
                    {"text": "拉普拉斯协议", "box": [480, 455, 110, 24]}, *quote(680, 460),
                ]), [])

    def test_build_cost_real_ocr_blocks_split_zero_and_low_confidence(self):
        with _real_maa_agent_env() as available:
            if not available:
                self.skipTest("maafw is not installed")
            from maa.define import OCRResult, Rect
            import agent.prison_plan_action as ppa

            for prefix, gap, quote, score, balance, expected in (
                ("", 0, "50K/32M", .98, 32_000_000, 50_000),
                ("", 0, "0/30M", .98, 30_000_000, 0),
                ("", 0, "50K/32M", .1, 32_000_000, 0),
                ("", 0, "50K/32M", None, 32_000_000, 0),
                ("50,", 4, "000/30M", .98, 30_000_000, 0),
                ("50,", 8, "000/30M", .98, 30_000_000, 0),
                ("50,", 8, "100/30M", .98, 30_000_500, 0),
                ("50,", 4, "000/32M", .1, 32_000_000, 0),
                ("50,", 4, "000/32M", .98, 32_000_000, 50_000),
            ):
                def recognize(name, image, params):
                    rows = []
                    if name.startswith("BuildPanel_research_center"):
                        if prefix:
                            rows.append(OCRResult(Rect(779, 527, 22, 20), score, prefix))
                        rows.append(OCRResult(Rect(801 + gap, 527, 60, 20), .98 if prefix else score, quote))
                        rows.append(OCRResult(Rect(898, 527, 80, 20), .98, "500/2.6K"))
                    elif name.startswith("BuildBtn_research_center"):
                        rows = [OCRResult(Rect(980, 595, 40, 20), .98, "建造")]
                    elif name.startswith("BuildResult_research_center"):
                        rows = [OCRResult(Rect(470, 477, 60, 20), .98, "升级成功")]
                    filtered = [e for e in rows if (e.score or 0) >= .5]
                    return SimpleNamespace(all_results=rows, filtered_results=filtered,
                                           hit=bool(filtered), best_result=filtered[0] if filtered else None)

                state = ppa._ExecState(balance, 2600, 150, 30_000_000, core_upgrade_cap=1)
                with (
                    self.subTest(prefix=prefix, gap=gap, quote=quote, score=score, balance=balance),
                    patch.object(ppa, "is_stopping", return_value=False),
                    patch.object(ppa, "safe_screencap", return_value=object()),
                    patch.object(ppa, "sleep_with_stop", return_value=True),
                    patch.object(ppa, "_exit_zoomed_panel_to_overview", return_value=True),
                    patch.object(ppa, "_pan_and_find_room", side_effect=[((800, 230), "ok"), (None, "absent")]),
                    patch.object(ppa, "poll_screen", side_effect=[
                        (object(), [{"text": "建设", "box": [788, 368, 48, 27]}], False), (object(), True, False),
                    ]),
                    patch.object(ppa, "tap_point", return_value=True) as tap,
                ):
                    ppa._exec_upgrade_core_buildings(SimpleNamespace(run_recognition=recognize), state,
                        SimpleNamespace(phase="rush_leveling", build_actions=[]), "")
                    self.assertEqual(any("ConfirmBuild" in c.args[1] for c in tap.call_args_list), bool(expected))
                    self.assertEqual(balance - state.live_coins, expected)

    def test_complete_build_and_machine_quotes_keep_both_columns(self):
        from maa_resonance.logic.planning.prison_auto_guards import parse_workshop_machine_upgrade_cost

        def build(quote):
            # The original OCR boxes overlap slightly. They must remain distinct price columns.
            return parse_room_build_panel(
                [{"text": quote, "box": [798, 529, 91, 17]}, {"text": "500/2,600", "box": [885, 529, 87, 17]}],
                [{"text": "建造", "box": [978, 594, 55, 31]}],
            )

        def machine(quote):
            return parse_workshop_machine_upgrade_cost(
                [{"text": quote, "box": [965, 675, 65, 20]}, {"text": "2,600/100", "box": [1050, 675, 65, 20]}],
                [{"text": "机器升级", "box": [1145, 645, 90, 28]}],
            )

        for text in ("50K/15M", "50,000/15,000,000", "50，000/15M", "5万/0"):
            result = build(text)
            self.assertEqual((result["required_coins"], result["required_tickets"]), (50_000, 500), text)
        for text in ("15.02M/100K", "15,020,000/100,000", "15.02M/100，000", "15.02M/10万"):
            result = machine(text)
            self.assertEqual((result["required_coins"], result["required_tickets"]), (100_000, 100), text)
        for malformed in ("50,00", "5O,000", "5..0K", "-50000", "50K/300", "5,00,000", "50,000?"):
            self.assertIsNone(build(malformed + "/15M")["required_coins"], malformed)
            self.assertIsNone(machine("15M/" + malformed)["required_coins"], malformed)

    def test_exchange_quotes_do_not_drop_digits(self):
        from maa_resonance.logic.planning.prison_auto_guards import parse_exchange_shop_item_rows

        for price, expected in (("180,000", 180_000), ("180，000", 180_000), ("180K", 180_000), ("18,0000", None)):
            recipes = parse_exchange_shop_recipe_rows([
                {"text": "牛仔裤缝制法", "box": [510, 202, 110, 24]},
                {"text": "31.8M/" + price, "box": [715, 205, 80, 20]},
                {"text": "7.7k/1,800", "box": [805, 205, 70, 20]},
            ])
            items = parse_exchange_shop_item_rows([
                {"text": "拉普拉斯协议", "box": [480, 455, 110, 24]},
                {"text": "200,000/" + price, "box": [680, 460, 80, 20]},
            ])
            self.assertEqual([row["coin_cost"] for row in recipes], [expected] if expected else [], price)
            self.assertEqual([row["ticket_cost"] for row in items], [expected] if expected else [], price)

    def test_orders_foyer_and_single_card_parsers(self) -> None:
        foyer = [{"text": "黑月订单站"}, {"text": "运输订单"}, {"text": "每周订单"}, {"text": "交谈"}]
        self.assertTrue(is_orders_foyer_entries(foyer))
        self.assertFalse(is_orders_foyer_entries(foyer + [{"text": "需求物资"}]))

        body_entries = [
            {"text": "牛仔布", "box": [470, 172, 95, 28]},
            {"text": "需求物资", "box": [475, 208, 100, 24]},
            {"text": "180", "box": [735, 248, 60, 30]},
            {"text": "奖励物品", "box": [475, 450, 90, 24]},
            {"text": "73143", "box": [480, 505, 65, 22]},
        ]
        insufficient_btn = [
            {"text": "0", "box": [630, 620, 25, 22]},
            {"text": "物资不足", "box": [705, 608, 95, 26]},
        ]
        parsed_short = parse_single_order_card(body_entries, insufficient_btn)
        self.assertIsNotNone(parsed_short)
        assert parsed_short is not None
        self.assertEqual(parsed_short["item_name"], "牛仔布")
        self.assertEqual(parsed_short["quantity"], 180)
        self.assertEqual(parsed_short["stock_owned"], 0)
        self.assertFalse(parsed_short["deliverable"])

        ready_btn = [
            {"text": "210", "box": [630, 620, 35, 22]},
            {"text": "交付", "box": [720, 608, 60, 26]},
        ]
        parsed_ok = parse_single_order_card(body_entries, ready_btn)
        assert parsed_ok is not None
        self.assertTrue(parsed_ok["deliverable"])
        self.assertEqual(parsed_ok["stock_owned"], 210)

    def test_exchange_shop_top_bar_and_recipe_rows(self) -> None:
        self.assertTrue(is_exchange_shop_entries([{"text": "研发配方"}, {"text": "兑换道具"}]))
        top_vals = parse_exchange_shop_top_bar(
            ticket_entries=[
                {"text": "1", "box": [875, 20, 18, 36]},  # 高框图标噪点 & x < 920
                {"text": "7700", "box": [975, 22, 65, 24]},
            ],
            coin_entries=[
                {"text": "0", "box": [1088, 22, 20, 24]},  # x < 1125 图标误读
                {"text": "31771061", "box": [1175, 22, 95, 24]},
            ],
        )
        self.assertEqual(top_vals, {"work_tickets": 7700, "coins": 31_771_061})

        body_entries = [
            {"text": "牛仔裤缝制法", "box": [510, 202, 120, 24]},
            {"text": "31.8m/180k", "box": [715, 205, 80, 20]},
            {"text": "7.7k/1.8k", "box": [805, 205, 70, 20]},
            {"text": "剩余1次", "box": [1115, 210, 75, 20]},
            {"text": "无纺布粘制法", "box": [510, 332, 120, 24]},
            {"text": "31.8m/180k", "box": [715, 335, 80, 20]},
            {"text": "7.7k/1.8k", "box": [805, 335, 70, 20]},
            {"text": "剩余1次", "box": [1115, 340, 75, 20]},
            {"text": "纯棉布料织造法", "box": [510, 462, 130, 24]},
            {"text": "LEVEL 4", "box": [800, 442, 90, 26]},
            {"text": "31.8m/180k", "box": [715, 465, 80, 20]},
            {"text": "剩余1次", "box": [1115, 470, 75, 20]},
        ]
        rows = parse_exchange_shop_recipe_rows(body_entries)
        self.assertEqual(len(rows), 3)
        self.assertFalse(rows[0]["locked"])
        self.assertEqual(rows[0]["base_good_name"], "牛仔裤")
        self.assertEqual(rows[0]["coin_cost"], 180_000)
        self.assertEqual(rows[0]["ticket_cost"], 1800)
        self.assertEqual(rows[0]["exchange_point"][0], 1152)
        self.assertTrue(rows[2]["locked"])

    def test_room_bubble_build_panel_and_warehouse_remaining(self) -> None:
        bubble = [
            {"text": "生产", "box": [740, 305, 90, 28]},
            {"text": "建设", "box": [740, 368, 90, 28]},
        ]
        self.assertEqual(find_room_bubble_point(bubble, "建设", (792, 382)), (785, 382))
        self.assertIsNone(find_room_bubble_point(bubble, "详情", (792, 319)))

        panel_ok = [
            {"text": "40k / 31.8m", "box": [785, 520, 95, 24]},
            {"text": "400 / 7.7k", "box": [895, 520, 90, 24]},
        ]
        parsed_ok = parse_room_build_panel(panel_ok, [{"text": "建造", "box": [980, 595, 80, 30]}])
        self.assertTrue(parsed_ok["can_build"])
        self.assertEqual(parsed_ok["required_coins"], 40_000)
        self.assertEqual(parsed_ok["required_tickets"], 400)
        button = [{"text": "建造", "box": [980, 595, 80, 30]}]
        self.assertIsNone(parse_room_build_panel(panel_ok[:1], button)["required_tickets"])
        self.assertEqual(parse_room_build_panel(
            [panel_ok[0], {"text": "0 / 7.7k", "box": [895, 520, 90, 24]}], button,
        )["required_tickets"], 0)

        parsed_merged = parse_room_build_panel(
            [
                {"text": "50k / 32.0m", "box": [798, 529, 91, 17]},
                {"text": "500/2.6k", "box": [885, 529, 87, 17]},
            ],
            [{"text": "建造", "box": [978, 594, 55, 31]}],
        )
        self.assertTrue(parsed_merged["can_build"])
        self.assertEqual(parsed_merged["required_coins"], 50_000)
        self.assertEqual(parsed_merged["required_tickets"], 500)

        parsed_blocked = parse_room_build_panel(
            panel_ok + [{"text": "研发中心等级不足", "box": [860, 595, 160, 28]}],
            [{"text": "研发中心等级不足", "box": [860, 595, 160, 28]}],
        )
        self.assertFalse(parsed_blocked["can_build"])
        self.assertFalse(parse_room_build_panel(panel_ok, [{"text": "已升级", "box": [980, 595, 90, 30]}])["can_build"])

        # 只读左侧 x < 645 的剩余次数，忽略右侧桦石页签剩余 350 次
        rem = parse_warehouse_modal_remaining(
            [
                {"text": "剩余350次", "box": [740, 465, 95, 22]},
                {"text": "剩余100次", "box": [455, 465, 95, 22]},
            ]
        )
        self.assertEqual(rem, 100)
        self.assertIsNone(parse_warehouse_modal_remaining([{"text": "剩余350次", "box": [740, 465, 95, 22]}]))

    def test_predeposit_and_production_dynamic_parsers(self) -> None:
        self.assertEqual(parse_predeposit_balance([{"text": "铁盟币存量"}, {"text": "0"}]), 0)
        self.assertEqual(parse_predeposit_balance([{"text": "500,000"}]), 500_000)
        self.assertEqual(parse_predeposit_modal_qty([{"text": "1 / 2500000"}]), (1, 2_500_000))
        self.assertGreater(compute_predeposit_slider_x(500_000, 2_500_000), 506)
        self.assertEqual(compute_predeposit_slider_x(5_000_000, 2_500_000), 773)

        # 选配方前 y=559，选配方后上移至 y=496 并切换为「一键取消」
        pt_pre, mode_pre = find_production_select_all_point([{"text": "一键全选", "box": [1135, 545, 96, 28]}])
        self.assertEqual((pt_pre, mode_pre), ((1183, 559), "select_all"))
        pt_post, mode_post = find_production_select_all_point([{"text": "一键取消", "box": [1135, 482, 96, 28]}])
        self.assertEqual((pt_post, mode_post), ((1183, 496), "cancel_all"))

        cards = [
            {"text": "牛仔布织造法", "box": [35, 685, 110, 22]},
            {"text": "尼龙晴雨伞缝制法", "box": [365, 685, 130, 22]},
            {"text": "获取途径", "box": [380, 640, 90, 24]},
        ]
        pick = find_production_recipe_card_point(cards, ["尼龙晴雨伞", "牛仔布"])
        self.assertIsNotNone(pick)
        assert pick is not None
        self.assertEqual(pick[0], "牛仔布")

        # 原料不足 (1/12) vs 充足 (20/12)，同时过滤上方 6/6 人数标签
        short_panel = parse_production_ready_panel(
            [
                {"text": "6/6", "box": [1015, 520, 40, 20]},
                {"text": "1/12", "box": [800, 610, 45, 22]},
                {"text": "确定", "box": [1150, 660, 65, 28]},
            ]
        )
        self.assertTrue(short_panel["has_confirm"])
        self.assertFalse(short_panel["materials_sufficient"])

        ready_panel = parse_production_ready_panel(
            [
                {"text": "20/12", "box": [800, 610, 50, 22]},
                {"text": "确定", "box": [1150, 660, 65, 28]},
            ]
        )
        self.assertTrue(ready_panel["has_confirm"])
        self.assertTrue(ready_panel["materials_sufficient"])

        # 实机缺料红字 "0/48" / "0/12" 被 PaddleOCR 吞成孤立整数 "48"/"12"，绝不能误判充足
        red_zero_12 = parse_production_ready_panel(
            [
                {"text": "12", "box": [822, 622, 23, 12]},
                {"text": "150/1", "box": [890, 621, 42, 14]},
                {"text": "确定", "box": [1150, 660, 65, 28]},
            ]
        )
        self.assertFalse(red_zero_12["materials_sufficient"])
        red_zero_48 = parse_production_ready_panel(
            [
                {"text": "48", "box": [826, 622, 19, 13]},
                {"text": "150/48", "box": [890, 621, 51, 14]},
                {"text": "确定", "box": [1150, 660, 65, 28]},
            ]
        )
        self.assertFalse(red_zero_48["materials_sufficient"])
        slash_zero_48 = parse_production_ready_panel(
            [
                {"text": "/48", "box": [826, 622, 30, 13]},
                {"text": "150/48", "box": [890, 621, 51, 14]},
                {"text": "确定", "box": [1150, 660, 65, 28]},
            ]
        )
        self.assertFalse(slash_zero_48["materials_sufficient"])

        # 底栏时长数字与上方工位人数分数不误触发红字缺料
        with_time_labels = parse_production_ready_panel(
            [
                {"text": "6/6", "box": [1015, 520, 40, 20]},
                {"text": "150/48", "box": [890, 621, 51, 14]},
                {"text": "8小时", "box": [1010, 668, 45, 18]},
                {"text": "4", "box": [922, 668, 16, 18]},
                {"text": "确定", "box": [1150, 660, 65, 28]},
            ]
        )
        self.assertTrue(with_time_labels["materials_sufficient"])

        # 实机无纺布充足白字 "196/15" 被误识斜杠为 "1967"+"5"：纯白像素时判充足，带红字像素时必判缺料
        import numpy as np
        from maa_resonance.logic.planning import PROD_READY_MAT_ROW_ROI

        white_panel_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        mx, my, mw, mh = PROD_READY_MAT_ROW_ROI
        white_panel_img[my + 4 : my + 18, mx + 10 : mx + 45] = (240, 240, 240)
        nonwoven_ok = parse_production_ready_panel(
            [
                {"text": "1967", "box": [795, 621, 36, 14]},
                {"text": "5", "box": [831, 626, 5, 5]},
                {"text": "确定", "box": [1156, 655, 54, 35]},
            ],
            image=white_panel_img,
        )
        self.assertTrue(nonwoven_ok["materials_sufficient"])
        self.assertTrue(
            parse_production_ready_panel(
                [{"text": "1967", "box": [795, 621, 36, 14]}, {"text": "确定", "box": [1156, 655, 54, 35]}]
            )["materials_sufficient"]
        )

        red_panel_img = white_panel_img.copy()
        red_panel_img[my + 4 : my + 16, mx + 20 : mx + 42] = (30, 30, 235)
        self.assertFalse(
            parse_production_ready_panel(
                [
                    {"text": "12", "box": [822, 622, 23, 12]},
                    {"text": "150/1", "box": [890, 621, 42, 14]},
                    {"text": "确定", "box": [1150, 660, 65, 28]},
                ],
                image=red_panel_img,
            )["materials_sufficient"]
        )
        self.assertFalse(
            parse_production_ready_panel(
                [{"text": "1967", "box": [795, 621, 36, 14]}, {"text": "确定", "box": [1156, 655, 54, 35]}],
                image=red_panel_img,
            )["materials_sufficient"]
        )

    def test_html_and_mxu_summary_with_execution_receipt(self) -> None:
        snap = snapshot_from_account_payload(
            {
                "uid": "8820083699",
                "wallet": {"coins": 31_000_000, "huashi": 14_880},
                "prison": {
                    "level": 7,
                    "work_tickets": 5900,
                    "power_used": 5150,
                    "power_max": 13800,
                    "dorm_count": 2,
                    "production_workshop_count": 2,
                    "buildings": {"power_center": 4, "research_center": 4, "raw_sewing": 1},
                },
            }
        )
        report = plan_prison(snap, PrisonPlanOptions())
        receipt = PrisonRunReceipt(
            mode="execute_safe_auto",
            scope="full_safe",
            coins_before=31_771_061,
            coins_after=31_000_000,
            tickets_before=7700,
            tickets_after=5900,
            huashi_before=14_880,
            huashi_after=14_880,
            executed=[
                PrisonActionOutcome(
                    category="build",
                    action_type="building_upgrade",
                    target="研发中心<test>",
                    status="executed",
                    detail="升级 LV3→LV4",
                    coins_delta=-40_000,
                )
            ],
            guard_aborts=[
                PrisonActionOutcome(
                    category="guard",
                    action_type="warehouse_huashi_guard",
                    target="原料仓库扩容",
                    status="guard_abort",
                    detail="右侧高亮异常已拦截",
                )
            ],
        )
        html_doc = format_planning_report_html(report, run_receipt=receipt, generated_at="2026-11-23 16:15:00")
        self.assertIn("本次自动执行回执", html_doc)
        self.assertIn("研发中心&lt;test&gt;", html_doc)
        self.assertIn("31,771,061 → 31,000,000", html_doc)
        self.assertIn("14,880 → 14,880", html_doc)
        self.assertNotIn("http://", html_doc)
        self.assertNotIn("https://", html_doc)

        lines = format_mxu_plain_summary(report, run_receipt=receipt)
        self.assertTrue(any("本次执行：完成 1 项 / 跳过 0 项 / 护栏拦截 1 项" in line for line in lines))


class PrisonSafeAutoExecutionUnitTests(unittest.TestCase):
    def test_orders_require_action_button_and_selected_slot_receipt(self):
        with _real_maa_agent_env() as available:
            if not available:
                self.skipTest("requires MaaFramework")
            from agent import prison_plan_action as action

        snapshot = snapshot_from_account_payload({"uid": "1111222233", "prison": {"level": 7}})
        for operation, button, receipt, expected in (
            ("delete", False, "blank", False),
            ("delete", True, "blank", False),
            ("delete", True, "other_slot", False),
            ("delete", True, "current_slot", True),
            ("delete", True, "already_dispatching", False),
            ("delete", True, "unknown_before", False),
            ("deliver", True, "unknown_before", False),
            ("deliver", True, "blank", False),
            ("deliver", True, "stock_missing", False),
            ("deliver", True, "stock_deducted", True),
            ("deliver", True, "unchanged", False),
            ("deliver", True, "current_slot", True),
        ):
            item = "冲锋衣" if operation == "delete" else "牛仔布"
            qty = "120" if operation == "delete" else "180"
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            frame[95:135, 1100:1180] = (255, 140, 70)
            body = [{"text": item, "box": [470,172,95,28]}, {"text": item, "box": [735,268,90,24]},
                    {"text": qty, "box": [938,272,58,32]}]
            done = False

            def read(_context, _frame, node, _roi, *, include_score=False, filtered_only=False):
                if receipt == "already_dispatching" and "CurrentSlots" in node:
                    return [{"text": "订单调度中", "box": [1100, 103, 130, 24]}]
                if "Slots" in node and (not done or receipt in ("stock_deducted", "stock_missing", "unchanged")):
                    return [{"text": item, "box": [1100, 103, 110, 20]}]
                if done:
                    if "Slots" in node and receipt in ("current_slot", "other_slot"):
                        top = 103 if receipt == "current_slot" else 250
                        return [{"text":"订单调度中", "box":[1100,top,130,24]}]
                    if receipt in ("unchanged", "stock_missing", "stock_deducted"):
                        if "AfterBody" in node:
                            return body
                        if "AfterBtn" in node:
                            if receipt == "stock_missing":
                                return [{"text":"物资不足", "box":[870,610,90,26]}]
                            stock = "30" if receipt == "stock_deducted" else "210"
                            return [{"text":stock, "box":[630,620,35,22]}, {"text":"物资不足", "box":[870,610,90,26]}]
                    return []
                if "ExecOrdDelBtn" in node:
                    return [{"text":"删除订单", "box":[620,618,56,20]}] if button else []
                if "ExecOrdBody" in node:
                    return body
                if "ExecOrdBtn" in node:
                    if receipt == "unknown_before":
                        label = "物资不足" if operation == "delete" else "交付"
                        return [{"text":label, "box":[870,610,90,26]}, {"text":"210", "box":[630,620,35,22], "score":.2}]
                    if operation == "delete":
                        return [{"text":"0", "box":[630,620,35,22]}, {"text":"物资不足", "box":[870,610,90,26]}]
                    return [{"text":"210", "box":[630,620,35,22]}, {"text":"交付", "box":[870,610,90,26]}]
                return []

            def tap(_context, node, _point):
                nonlocal done
                if "ExecOrdDelete" in node or "ExecOrdDeliver" in node:
                    done = True
                return True

            state = action._ExecState(30_000_000, 7500, 0, 15_000_000)
            with (
                self.subTest(operation=operation, button=button, receipt=receipt),
                patch.object(action, "_enter_daily_orders_screen", return_value=(frame, True, False, False)),
                patch.object(action, "_unlocked_order_slot_points", return_value=[(0, (1165,115))]),
                patch.object(action, "_back_to_prison_overview", return_value=True),
                patch.object(action, "is_stopping", return_value=False),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action, "safe_screencap", return_value=frame),
                patch.object(action, "ocr_roi", side_effect=read),
                patch.object(action, "tap_point", side_effect=tap),
            ):
                scanned = action.PrisonOrder(item_name=item, quantity=int(qty), slot_number=1, stock_source="screen")
                action._exec_deliver_orders(None, state, snapshot, "rush_leveling", "T", [scanned])
                self.assertEqual(done, button and receipt not in ("already_dispatching", "unknown_before"))
                self.assertEqual(bool(state.executed), expected)

    def test_merge_shop_data_overrides_noisy_drawer_and_warehouse(self) -> None:
        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            import agent.prison_plan_action as ppa

            prev = AccountSnapshot(uid="8820083699")
            wallet, prison = ppa._merge_scanned_prison_and_wallet(
                prev,
                uid="8820083699",
                top_data={"level": 7},
                grid_data={"buildings": {"research_center": 3, "power_center": 3}},
                warehouse_data={"coins": 317_710_611, "huashi": 14_880},
                orders_scanned=False,
                scanned_orders=[],
                shop_data={"coins": 31_771_061, "work_tickets": 7700},
            )
            self.assertEqual(wallet["coins"], 31_771_061)
            self.assertEqual(wallet["huashi"], 14_880)
            self.assertEqual(prison["work_tickets"], 7700)

    def test_huashi_tab_swap_aborts_warehouse_and_power_never_clicks_confirm(self) -> None:
        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            import agent.prison_plan_action as ppa
            from maa_resonance.logic.planning import build_prison_execution_plan

            snap = snapshot_from_account_payload(
                {
                    "uid": "guard_test",
                    "wallet": {"coins": 31_771_061, "huashi": 14_880},
                    "prison": {
                        "level": 7,
                        "work_tickets": 7700,
                        "power_used": 5150,
                        "power_max": 13800,
                        "dorm_count": 2,
                        "production_workshop_count": 2,
                        "buildings": {"power_center": 3, "research_center": 3, "confinement_room": 1, "infirmary": 1},
                    },
                }
            )
            report = plan_prison(snap, PrisonPlanOptions(reserve_coins=15_000_000))
            plan = build_prison_execution_plan(snap, report, PrisonPlanOptions(reserve_coins=15_000_000))

            # 构造一张电力中心和仓库都误停在「安装电机 / 右侧桦石页签」的危险画面
            danger_img = np.zeros((720, 1280, 3), dtype=np.uint8)
            danger_img[24:38, 1180:1220] = 252  # 右侧 安装电机 白底
            danger_img[436:452, 870:910] = 253  # 右侧 桦石页签 白底

            taps: list[tuple[str, tuple[int, int]]] = []

            def fake_tap(_ctx, name: str, pt):
                taps.append((name, (int(pt[0]), int(pt[1]))))
                return True

            def fake_ocr(_ctx, _img, node_name: str, _roi, *, include_score=False):
                if "Grid" in node_name:
                    return [{"text": "电力中心 LV3", "box": [760, 410, 120, 24]}]
                if "Bubble" in node_name:
                    return [{"text": "建设", "box": [740, 336, 90, 28]}]
                if "PowerTabs" in node_name:
                    return [{"text": "安装电机", "box": [1080, 22, 120, 32]}]
                if "WhExecDock" in node_name or "ShopExecDock" in node_name or "BackDock" in node_name:
                    return [{"text": "仓库", "box": [55, 600, 40, 24]}, {"text": "订单", "box": [140, 600, 40, 24]}]
                if "WhChk" in node_name:
                    return [
                        {"text": "原料仓库 0/250", "box": [220, 130, 160, 28]},
                        {"text": "成品仓库 0/250", "box": [640, 130, 160, 28]},
                    ]
                if "WhModalTabs" in node_name:
                    return [{"text": "桦石", "box": [740, 430, 60, 24]}]
                if "BackTop" in node_name or "Top" in node_name:
                    return [{"text": "整顿中心 LV7", "box": [370, 20, 120, 28]}]
                if "Dock" in node_name:
                    return [{"text": "仓库", "box": [55, 600, 40, 24]}, {"text": "订单", "box": [140, 600, 40, 24]}]
                return []

            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
            with (
                patch.object(ppa, "safe_screencap", return_value=danger_img),
                patch.object(ppa, "ocr_roi", side_effect=fake_ocr),
                patch.object(ppa, "tap_point", side_effect=fake_tap),
                patch.object(ppa, "swipe_points", return_value=True),
                patch.object(ppa, "sleep_with_stop", return_value=True),
            ):
                receipt = ppa._execute_safe_auto_actions(
                    ctx,
                    snapshot=snap,
                    prison_report=report,
                    execution_plan=plan,
                    auto_scope="build_and_buy",
                    prefix="GuardTest",
                )

            self.assertEqual(receipt.coins_before, 31_771_061)
            self.assertEqual(receipt.coins_after, 31_771_061)
            self.assertIsNone(receipt.huashi_after)
            self.assertEqual(len(receipt.executed), 0)
            abort_types = {o.action_type for o in receipt.guard_aborts}
            self.assertIn("power_center_guard", abort_types)
            self.assertIn("warehouse_huashi_guard", abort_types)
            tap_names = [n for n, _pt in taps]
            self.assertFalse(any("ConfirmBuild_power_center" in n for n in tap_names))
            self.assertFalse(any("WhConfirm" in n for n in tap_names))
            self.assertTrue(any("WhCancelGuard" in n for n in tap_names))

    def test_reserve_coins_floor_blocks_spending_in_auto_mode(self) -> None:
        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            import agent.prison_plan_action as ppa
            from maa_resonance.logic.planning import build_prison_execution_plan

            snap = snapshot_from_account_payload(
                {
                    "uid": "floor_auto_test",
                    "wallet": {"coins": 15_020_000, "huashi": 14_880},
                    "prison": {
                        "level": 7,
                        "work_tickets": 500,
                        "power_used": 5150,
                        "power_max": 13800,
                        "dorm_count": 2,
                        "production_workshop_count": 2,
                        "buildings": {"power_center": 3, "research_center": 3, "confinement_room": 1, "infirmary": 1},
                    },
                }
            )
            opts = PrisonPlanOptions(reserve_coins=15_000_000)
            report = plan_prison(snap, opts)
            plan = build_prison_execution_plan(snap, report, opts)

            # 仅剩 20,000 可花：研发中心升级 40,000 必须跳过，不能突破 15,000,000 底线
            safe_img = np.zeros((720, 1280, 3), dtype=np.uint8)
            safe_img[436:452, 372:412] = 253
            safe_img[436:452, 870:910] = 42
            taps: list[tuple[str, tuple[int, int]]] = []

            def fake_ocr(_ctx, _img, node_name: str, _roi, *, include_score=False):
                if "Grid" in node_name:
                    return [
                        {"text": "研发中心 LV3", "box": [320, 385, 120, 24]},
                        {"text": "电力中心 LV3", "box": [760, 410, 120, 24]},
                    ]
                if "Bubble" in node_name:
                    return [{"text": "建设", "box": [740, 356, 90, 28]}]
                if "BuildPanel_research_center" in node_name:
                    return [
                        {"text": "40,000 / 15.0m", "score": 0.98, "box": [785, 520, 95, 24]},
                        {"text": "400 / 500", "score": 0.98, "box": [895, 520, 90, 24]},
                    ]
                if "BuildPanel_power_center" in node_name:
                    return [{"text": "50k / 15.0m", "score": 0.98, "box": [785, 520, 95, 24]}]
                if "BuildBtn" in node_name:
                    return [{"text": "建造", "box": [980, 595, 80, 30]}]
                if "PowerTabs" in node_name:
                    return [{"text": "房间升级", "box": [830, 22, 110, 32]}]
                if "WhChk" in node_name:
                    return [{"text": "原料仓库 0/250", "box": [220, 130, 160, 28]}, {"text": "成品仓库 0/250", "box": [640, 130, 160, 28]}]
                if "WhModalTabs" in node_name or "WhReChk" in node_name:
                    return [{"text": "铁盟币 10000", "score": .99, "box": [410, 430, 140, 24]},
                            {"text": "剩余100次", "score": .99, "box": [410,495,100,24]}]
                if "WhPreQty" in node_name:
                    return [{"text": "2/100", "score": .99}]
                if "WhPostBalance" in node_name:
                    return [{"text":"铁盟币15000000", "score": .99, "box":[1070,20,150,25]}]
                if "Top" in node_name:
                    return [{"text": "整顿中心 LV7", "box": [370, 20, 120, 28]}]
                if "Dock" in node_name:
                    return [{"text": "仓库", "box": [55, 600, 40, 24]}, {"text": "订单", "box": [140, 600, 40, 24]}]
                return []

            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
            safe_img[24:38, 805:845] = 252
            safe_img[24:38, 1180:1220] = 40
            with (
                patch.object(ppa, "safe_screencap", return_value=safe_img),
                patch.object(ppa, "ocr_roi", side_effect=fake_ocr),
                patch.object(ppa, "tap_point", side_effect=lambda _c, n, p: taps.append((n, (int(p[0]), int(p[1])))) or True),
                patch.object(ppa, "swipe_points", return_value=True),
                patch.object(ppa, "sleep_with_stop", return_value=True),
            ):
                receipt = ppa._execute_safe_auto_actions(
                    ctx,
                    snapshot=snap,
                    prison_report=report,
                    execution_plan=plan,
                    auto_scope="build_and_buy",
                    prefix="FloorTest",
                )

            # 研发/电力 40k/50k 被保底线拦截，仓库左侧仅余 20k 预算 → 原料仓买2次花完 20k，成品仓触发底线跳过
            self.assertGreaterEqual(receipt.coins_after, 15_000_000)
            self.assertEqual(receipt.coins_after, 15_000_000)
            self.assertFalse(any("ConfirmBuild" in n for n, _ in taps))
            self.assertTrue(any(o.target == "研发中心" and "底线" in o.detail for o in receipt.skipped))


class PrisonLiveLogRegressionTests(unittest.TestCase):
    """基于 2026-11-23 16:57-16:58 实机 MXU 日志（maafw.log）沉淀的回归测试。"""

    def test_warehouse_coins_tab_accepts_live_price_ocr_and_rejects_huashi_swap(self) -> None:
        import numpy as np
        from maa_resonance.logic.planning import (
            WAREHOUSE_MODAL_COIN_PATCH_ROI,
            WAREHOUSE_MODAL_HUASHI_PATCH_ROI,
            has_warehouse_left_coin_price,
            verify_warehouse_coins_tab_safe,
        )

        img = np.full((720, 1280, 3), 40, dtype=np.uint8)
        cx, cy, cw, ch = WAREHOUSE_MODAL_COIN_PATCH_ROI
        img[cy : cy + ch, cx : cx + cw] = 245

        live_entries = [
            {"text": "中", "box": [462, 432, 18, 28]},
            {"text": "10000", "box": [484, 432, 67, 30]},
            {"text": "福", "box": [554, 432, 18, 28]},
        ]
        self.assertTrue(has_warehouse_left_coin_price(live_entries))
        self.assertTrue(has_warehouse_left_coin_price([{"text": "100k", "box": [484, 432, 60, 28]}]))
        self.assertFalse(has_warehouse_left_coin_price([{"text": "剩余100次", "box": [484, 495, 80, 24]}]))
        ok, msg = verify_warehouse_coins_tab_safe(img, live_entries)
        self.assertTrue(ok, msg)

        huashi_only_entries = [{"text": "100", "box": [780, 432, 42, 30]}]
        self.assertFalse(has_warehouse_left_coin_price(huashi_only_entries))
        ok_huashi, _ = verify_warehouse_coins_tab_safe(img, huashi_only_entries)
        self.assertFalse(ok_huashi)

        left_huashi_kw = [{"text": "桦石", "box": [490, 432, 44, 28]}]
        ok_kw, _ = verify_warehouse_coins_tab_safe(img, left_huashi_kw)
        self.assertFalse(ok_kw)

        swapped_img = np.full((720, 1280, 3), 40, dtype=np.uint8)
        hx, hy, hw, hh = WAREHOUSE_MODAL_HUASHI_PATCH_ROI
        swapped_img[hy : hy + hh, hx : hx + hw] = 245
        ok_swapped, _ = verify_warehouse_coins_tab_safe(swapped_img, live_entries)
        self.assertFalse(ok_swapped)

    def test_single_order_card_parses_live_03b_coords(self) -> None:
        from maa_resonance.logic.planning import parse_single_order_card

        body_entries = [
            {"text": "需求物资", "box": [460, 210, 90, 24]},
            {"text": "牛仔布", "box": [760, 271, 64, 28]},
            {"text": "180", "box": [938, 272, 48, 28]},
        ]
        btn_insufficient = [
            {"text": "0", "box": [841, 641, 20, 22]},
            {"text": "物资不足", "box": [922, 609, 96, 28]},
        ]
        parsed = parse_single_order_card(body_entries, btn_insufficient, order_type="daily")
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["item_name"], "牛仔布")
        self.assertEqual(parsed["quantity"], 180)
        self.assertEqual(parsed["stock_owned"], 0)
        self.assertFalse(parsed["deliverable"])

        btn_ready = [
            {"text": "220", "box": [841, 641, 36, 22]},
            {"text": "交付", "box": [935, 609, 60, 28]},
        ]
        parsed_ready = parse_single_order_card(body_entries, btn_ready, order_type="daily")
        self.assertIsNotNone(parsed_ready)
        assert parsed_ready is not None
        self.assertEqual(parsed_ready["stock_owned"], 220)
        self.assertTrue(parsed_ready["deliverable"])

    def test_exchange_shop_recipe_rows_parse_live_y_bands(self) -> None:
        from maa_resonance.logic.planning import parse_exchange_shop_recipe_rows

        entries = [
            {"text": "EXCHANGE", "box": [1100, 181, 88, 24]},
            {"text": "牛皮粘制法", "box": [510, 232, 110, 24]},
            {"text": "31.8m/180k", "box": [690, 232, 75, 22]},
            {"text": "7.7k/1.8k", "box": [805, 232, 68, 22]},
            {"text": "剩余1次", "box": [940, 232, 70, 22]},
            {"text": "EXCHANGE", "box": [1100, 312, 88, 24]},
            {"text": "毛毡缝制法", "box": [510, 361, 110, 24]},
            {"text": "31.8m/300k", "box": [690, 361, 75, 22]},
            {"text": "7.7k/3.0k", "box": [805, 361, 68, 22]},
            {"text": "剩余1次", "box": [940, 361, 70, 22]},
            {"text": "EXCHANGE", "box": [1100, 445, 88, 24]},
            {"text": "蕾丝织造法", "box": [510, 490, 110, 24]},
            {"text": "31.8m/500k", "box": [690, 490, 75, 22]},
            {"text": "7.7k/5.0k", "box": [805, 490, 68, 22]},
            {"text": "剩余1次", "box": [940, 490, 70, 22]},
            {"text": "EXCHANGE", "box": [1100, 565, 88, 24]},
            {"text": "海草布剪裁法", "box": [510, 623, 120, 24]},
            {"text": "31.8m/800k", "box": [690, 623, 75, 22]},
            {"text": "7.7k/8.0k", "box": [805, 623, 68, 22]},
            {"text": "等级不足", "box": [940, 623, 80, 22]},
        ]
        rows = parse_exchange_shop_recipe_rows(entries)
        self.assertEqual([r["recipe_name"] for r in rows], ["牛皮粘制法", "毛毡缝制法", "蕾丝织造法", "海草布剪裁法"])
        self.assertEqual([(r["coin_cost"], r["ticket_cost"]) for r in rows], [
            (180_000, 1800),
            (300_000, 3000),
            (500_000, 5000),
            (800_000, 8000),
        ])
        self.assertFalse(rows[0]["locked"])
        self.assertTrue(rows[3]["locked"])
        self.assertEqual([r["exchange_point"][1] for r in rows], [193, 324, 457, 577])

    def test_columba_foyer_routes_through_two_hop_entry(self) -> None:
        from unittest import mock
        import numpy as np
        from maa_resonance.logic.planning import ORDERS_FOYER_DAILY_POINT

        with _real_maa_agent_env():
            import agent.prison_plan_action as ppa

            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            taps: list[tuple[int, int]] = []

            class _FakeCtx:
                def run_recognition(self, name, img, param=None):
                    return None

                def run_action(self, name, param=None):
                    return None

            def fake_ocr(_ctx, _img, name, _roi):
                if "OrdChk" in name:
                    return [{"text": "COLUMBA", "box": [120, 30, 140, 30]}, {"text": "帮助", "box": [400, 30, 40, 26]}]
                if "OrdFoyerChk" in name:
                    return [
                        {"text": "运输订单", "box": [880, 310, 110, 28]},
                        {"text": "每周订单", "box": [880, 390, 110, 28]},
                        {"text": "交谈", "box": [880, 470, 70, 28]},
                    ]
                if "OrdDailyCard" in name:
                    return [{"text": "需求物资", "box": [460, 210, 90, 24]}, {"text": "牛仔布", "box": [760, 271, 64, 28]}]
                return []

            def fake_tap(_ctx, _name, pt):
                taps.append(tuple(pt))
                return True

            with (
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr),
                mock.patch.object(ppa, "tap_point", side_effect=fake_tap),
            ):
                img, entered, legacy, aborted = ppa._enter_daily_orders_screen(
                    _FakeCtx(),
                    [{"text": "黑月订单", "box": [880, 650, 90, 30]}],
                    "RegTest_",
                )
            self.assertIsNotNone(img)
            self.assertTrue(entered)
            self.assertFalse(legacy)
            self.assertFalse(aborted)
            self.assertIn(ORDERS_FOYER_DAILY_POINT, taps)

            # 还原 19:36:12 实机：首次点击 ORDERS_FOYER_DAILY_POINT 被门面滑入动画吞没，第 2 轮改点 OCR 真实「运输订单」(831, 319) 成功进入
            taps_retry: list[tuple[int, int]] = []
            swallowed = {"clicks": 0}

            def fake_ocr_retry(_ctx, _img, name, _roi):
                if "OrdChk" in name:
                    return [{"text": "COLUMBA", "box": [120, 30, 140, 30]}, {"text": "帮助", "box": [400, 30, 40, 26]}]
                if "OrdFoyerChk" in name:
                    return [
                        {"text": "运输订单", "box": [821, 308, 80, 24]},
                        {"text": "每周订单", "box": [829, 392, 83, 25]},
                        {"text": "交谈", "box": [834, 478, 34, 17]},
                    ]
                if "OrdDailyCard" in name:
                    if swallowed["clicks"] < 2:
                        return [
                            {"text": "黑月工作人员", "box": [254, 369, 112, 23]},
                            {"text": "运输订单", "box": [786, 305, 90, 29]},
                            {"text": "每周订单", "box": [790, 391, 83, 25]},
                            {"text": "交谈", "box": [788, 471, 48, 28]},
                        ]
                    return [{"text": "需求物资", "box": [460, 210, 90, 24]}, {"text": "牛仔布", "box": [760, 271, 64, 28]}]
                return []

            def fake_tap_retry(_ctx, name, pt):
                coord = (int(pt[0]), int(pt[1]))
                taps_retry.append(coord)
                if "TapOrdersDaily" in name:
                    swallowed["clicks"] += 1
                return True

            with (
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_retry),
                mock.patch.object(ppa, "tap_point", side_effect=fake_tap_retry),
            ):
                img_r, entered_r, legacy_r, aborted_r = ppa._enter_daily_orders_screen(
                    _FakeCtx(),
                    [{"text": "黑月订单", "box": [880, 650, 90, 30]}],
                    "RegRetry_",
                )
            self.assertIsNotNone(img_r)
            self.assertTrue(entered_r)
            self.assertFalse(legacy_r)
            self.assertFalse(aborted_r)
            self.assertEqual(taps_retry[1:], [ORDERS_FOYER_DAILY_POINT, (831, 320)])

    def test_exchange_shop_ndarray_screencap_and_stage_isolation(self) -> None:
        from unittest import mock
        import numpy as np
        from maa_resonance.logic.planning import (
            AccountSnapshot,
            PrisonPlanOptions,
            PrisonSnapshot,
            WalletSnapshot,
            build_prison_execution_plan,
            plan_prison,
        )

        with _real_maa_agent_env():
            import agent.prison_plan_action as ppa

            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            state = ppa._ExecState(
                live_coins=31_731_061,
                live_tickets=7_300,
                huashi_baseline=14_880,
                reserve_coins=30_000_000,
            )

            class _FakeCtx:
                pass

            def fake_ocr(_ctx, _img, name, _roi, *, include_score=False):
                if "ShopChk" in name:
                    return [{"text": "研发配方", "box": [220, 80, 120, 30]}]
                if "ExecShopTix" in name:
                    return [{"text": "7.3k", "box": [960, 22, 60, 24]}]
                if "ExecShopCoins" in name:
                    return [{"text": "31.7m", "box": [1145, 22, 70, 24]}]
                return []

            with (
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr),
                mock.patch.object(ppa, "tap_point", return_value=True),
            ):
                ppa._exec_exchange_rush_recipes(
                    _FakeCtx(),
                    state,
                    "rush_leveling",
                    "RegShop_",
                )

            snapshot = AccountSnapshot(
                uid="8820083699",
                wallet=WalletSnapshot(coins=31_731_061, huashi=14_880),
                prison=PrisonSnapshot(prison_level=7, work_tickets=7_300),
            )
            opts = PrisonPlanOptions(reserve_coins=30_000_000)
            report = plan_prison(snapshot, opts)
            plan = build_prison_execution_plan(snapshot, report, opts)
            ran: list[str] = []

            def boom(*_args, **_kwargs):
                raise RuntimeError("mock crash")

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "_ensure_on_prison_overview", return_value=True),
                mock.patch.object(ppa, "_back_to_prison_overview", return_value=True),
                mock.patch.object(ppa, "_exec_claim_todo_tasks"),
                mock.patch.object(ppa, "_exec_checkin_prisoners"),
                mock.patch.object(ppa, "_exec_ensure_finance_auto_refill"),
                mock.patch.object(ppa, "_exec_deliver_orders", side_effect=boom),
                mock.patch.object(ppa, "_exec_upgrade_core_buildings", side_effect=lambda *a: ran.append("bld")),
                mock.patch.object(ppa, "_exec_expand_warehouses_coins_only", side_effect=lambda *a: ran.append("wh")),
                mock.patch.object(ppa, "_exec_exchange_rush_recipes", side_effect=lambda *a: ran.append("shop")),
                mock.patch.object(ppa, "_exec_predeposit_raw_workshops", side_effect=lambda *a: ran.append("raw")),
                mock.patch.object(ppa, "_exec_start_workshop_production", side_effect=lambda *a: ran.append("prod")),
            ):
                receipt = ppa._execute_safe_auto_actions(
                    _FakeCtx(),
                    snapshot=snapshot,
                    prison_report=report,
                    execution_plan=plan,
                    auto_scope="full_safe",
                    prefix="RegIso_",
                )
            self.assertEqual(ran, ["wh", "raw", "bld", "shop", "prod"])
            self.assertTrue(any(o.status == "failed" and o.action_type == "order_deliver" for o in receipt.skipped))

    def test_pan_and_find_room_checks_current_screen_before_swiping(self) -> None:
        from unittest import mock
        import numpy as np
        from maa_resonance.logic.planning import PRISON_RIGHT_WING_PAN_SWIPE

        with _real_maa_agent_env():
            import agent.prison_plan_action as ppa

            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            swipes: list[str] = []

            class _FakeCtx:
                pass

            def fake_ocr(_ctx, _img, name, _roi):
                if name.endswith("GridCur"):
                    return [{"text": "电力中心", "box": [780, 310, 90, 26]}]
                return []

            with (
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr),
                mock.patch.object(ppa, "swipe_points", side_effect=lambda *a, **kw: swipes.append(a[1]) or True),
            ):
                pt, status = ppa._pan_and_find_room(
                    _FakeCtx(),
                    "RegCur_",
                    PRISON_RIGHT_WING_PAN_SWIPE,
                    ("电力中心",),
                )
            self.assertEqual(status, "ok")
            self.assertIsNotNone(pt)
            self.assertEqual(swipes, [])

    def test_prison_overview_rejects_dormitory_3d_interior(self) -> None:
        from maa_resonance.logic.planning import is_prison_overview_entries

        dorm_top = [
            {"text": "帮助", "box": [281, 25, 39, 23]},
            {"text": "LV7", "box": [434, 39, 44, 33]},
            {"text": "整顿中心", "box": [436, 15, 89, 31]},
            {"text": "1号整顿宿舍", "box": [656, 21, 104, 21]},
            {"text": "已解锁床位：", "box": [658, 45, 96, 21]},
            {"text": "12/36", "box": [760, 45, 52, 21]},
        ]
        dorm_dock = [
            {"text": "宿舍导航", "box": [126, 658, 69, 19]},
            {"text": "已解锁生活区域：2/6", "box": [402, 676, 174, 19]},
            {"text": "下一区场", "box": [596, 678, 61, 16]},
        ]
        self.assertFalse(is_prison_overview_entries(dorm_top, dorm_dock))

        overview_top = [{"text": "整顿中心"}, {"text": "LV7"}]
        overview_dock = [{"text": "仓库"}, {"text": "订单站"}, {"text": "兑换商店"}]
        self.assertTrue(is_prison_overview_entries(overview_top, overview_dock))
        self.assertTrue(is_prison_overview_entries([{"text": "整顿中心 LV7"}], []))
        self.assertFalse(is_prison_overview_entries([{"text": "整顿中心 LV7"}], [{"text": "未知底栏"}]))

    def test_find_room_rejects_edge_clipped_and_clicks_room_interior(self) -> None:
        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            import agent.prison_plan_action as ppa

            pt_bottom, st_bottom = ppa._find_room_in_overview_grid(
                [{"text": "研发中心LV4", "box": [976, 608, 113, 23]}],
                ("研发中心",),
            )
            self.assertIsNone(pt_bottom)
            self.assertEqual(st_bottom, "edge_clipped_bottom")

            pt_right, st_right = ppa._find_room_in_overview_grid(
                [{"text": "电力中心", "box": [1196, 230, 77, 19]}],
                ("电力中心",),
            )
            self.assertIsNone(pt_right)
            self.assertEqual(st_right, "edge_clipped_right")

            pt_ok, st_ok = ppa._find_room_in_overview_grid(
                [{"text": "研发中心LV3", "box": [840, 230, 110, 19]}],
                ("研发中心",),
            )
            self.assertEqual(st_ok, "ok")
            self.assertIsNotNone(pt_ok)
            assert pt_ok is not None
            self.assertEqual(pt_ok[0], 910)
            self.assertGreaterEqual(pt_ok[1], 270)
            self.assertLessEqual(pt_ok[1], 274)

    def test_pan_and_find_room_nudges_left_on_right_edge_clip(self) -> None:
        from unittest import mock
        import numpy as np
        from maa_resonance.logic.planning import PRISON_RIGHT_WING_PAN_SWIPE

        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            import agent.prison_plan_action as ppa

            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            swipes: list[tuple[tuple[int, int], tuple[int, int]]] = []

            class _FakeCtx:
                pass

            def fake_ocr(_ctx, _img, name, _roi):
                if name.endswith("GridCur"):
                    return [{"text": "电力中心", "box": [1196, 230, 77, 19]}]
                if name.endswith("Grid"):
                    return [{"text": "电力中心", "box": [820, 230, 90, 22]}]
                return []

            def fake_swipe(_ctx, _name, start_pt, end_pt, **_kwargs):
                swipes.append((tuple(start_pt), tuple(end_pt)))
                return True

            with (
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr),
                mock.patch.object(ppa, "swipe_points", side_effect=fake_swipe),
            ):
                pt, status = ppa._pan_and_find_room(
                    _FakeCtx(),
                    "RegRight_",
                    PRISON_RIGHT_WING_PAN_SWIPE,
                    ("电力中心",),
                )
            self.assertEqual(status, "ok")
            self.assertIsNotNone(pt)
            self.assertEqual(swipes, [((980, 360), (340, 360))])

    def test_missing_build_bubble_on_overview_never_taps_unzoom_room(self) -> None:
        from unittest import mock
        import numpy as np
        from maa_resonance.logic.planning import (
            ROOM_UNZOOM_LEFT_COL_POINT,
            AccountSnapshot,
            PrisonPlanOptions,
            PrisonSnapshot,
            WalletSnapshot,
            build_prison_execution_plan,
            plan_prison,
        )

        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            import agent.prison_plan_action as ppa

            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            taps: list[tuple[str, tuple[int, int]]] = []
            snap = AccountSnapshot(
                uid="8820083699",
                wallet=WalletSnapshot(coins=31_731_061, huashi=14_880),
                prison=PrisonSnapshot(
                    prison_level=7,
                    work_tickets=7_300,
                    buildings={"research_center": 4, "power_center": 3},
                ),
            )
            opts = PrisonPlanOptions(reserve_coins=30_000_000)
            report = plan_prison(snap, opts)
            plan = build_prison_execution_plan(snap, report, opts)
            state = ppa._ExecState(
                live_coins=31_731_061,
                live_tickets=7_300,
                huashi_baseline=14_880,
                reserve_coins=30_000_000,
            )

            class _FakeCtx:
                pass

            def fake_ocr(_ctx, _img, name, _roi):
                if "research_center" in name and "GridCur" in name:
                    return [{"text": "研发中心LV4", "box": [840, 230, 110, 19]}]
                if "Bubble" in name:
                    return []
                if "Top" in name:
                    return [{"text": "整顿中心"}, {"text": "LV7"}]
                if "Dock" in name:
                    return [{"text": "仓库"}, {"text": "订单站"}]
                return []

            def fake_tap(_ctx, name, pt):
                taps.append((name, (int(pt[0]), int(pt[1]))))
                return True

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr),
                mock.patch.object(ppa, "tap_point", side_effect=fake_tap),
                mock.patch.object(ppa, "swipe_points", return_value=True),
            ):
                ppa._exec_upgrade_core_buildings(_FakeCtx(), state, plan, "NoBlind_")

            self.assertFalse(any("UnzoomMissing" in n for n, _ in taps))
            self.assertFalse(any(pt == ROOM_UNZOOM_LEFT_COL_POINT for _, pt in taps))

    def test_unlockable_raw_workshop_treated_as_locked_not_lv1(self) -> None:
        from maa_resonance.logic.planning import parse_prison_grid_buildings

        entries = [
            {"text": "植物纤维原料车间", "box": [932, 475, 140, 23]},
            {"text": "可解锁", "box": [974, 498, 52, 19]},
        ]
        parsed = parse_prison_grid_buildings(entries)
        self.assertNotIn("raw_plant", parsed["buildings"])
        self.assertIn("raw_plant", parsed["locked_buildings"])

        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            import agent.prison_plan_action as ppa

            pt, status = ppa._find_room_in_overview_grid(
                entries,
                ("植物纤维原料车间", "植物纤维车间"),
            )
            self.assertIsNone(pt)
            self.assertEqual(status, "locked")

    def test_find_modal_confirm_ignores_prompt_sentence_and_hits_bottom_button(self) -> None:
        from maa_resonance.logic.planning import find_modal_confirm_button_point

        prompt_only = [
            {"text": "确认消耗以上素材兑换牛仔裤缝制法×1吗？", "box": [442, 432, 383, 23]},
            {"text": "取消", "box": [295, 522, 54, 28]},
        ]
        self.assertIsNone(find_modal_confirm_button_point(prompt_only))

        with_confirm = prompt_only + [{"text": "确定", "box": [930, 522, 54, 28]}]
        self.assertEqual(find_modal_confirm_button_point(with_confirm), (957, 536))

    def test_exchange_shop_requires_confirm_and_balance_change(self) -> None:
        from unittest import mock
        import numpy as np
        from maa_resonance.logic.planning import SHOP_MODAL_CANCEL_POINT

        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            import agent.prison_plan_action as ppa

            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            shop_row_entries = [
                {"text": "EXCHANGE", "box": [1095, 185, 90, 29]},
                {"text": "牛仔裤缝制法", "box": [521, 240, 102, 24]},
                {"text": "33.7m/180k", "score": 0.98, "box": [697, 242, 82, 17]},
                {"text": "6.8k/1.8k", "score": 0.98, "box": [792, 242, 64, 17]},
                {"text": "剩余1次", "box": [1116, 241, 68, 22]},
            ]

            class _FakeCtx:
                pass

            def _run_case(mode: str):
                taps: list[tuple[str, tuple[int, int]]] = []
                state = ppa._ExecState(
                    live_coins=33_733_271,
                    live_tickets=6_800,
                    huashi_baseline=15_130,
                    reserve_coins=30_000_000,
                )

                def fake_ocr(_ctx, _img, name, _roi, *, include_score=False):
                    if "ShopChk" in name or name.endswith("Tabs"):
                        return [{"text": "研发配方", "box": [903, 92, 73, 26]}]
                    if "ExecShopTix" in name:
                        return [{"text": "6800", "box": [999, 25, 51, 21], "score": .99}]
                    if "ExecShopCoins" in name:
                        if mode == "missing_balance":
                            return []
                        if mode == "modal_over_floor":
                            return [{"text": "30200000", "box": [1165, 23, 95, 23], "score": .99}]
                        if mode == "reserve_floor":
                            return [{"text": "30010000", "box": [1165, 23, 95, 23], "score": .99}]
                        return [{"text": "33733271", "box": [1165, 23, 95, 23], "score": .99}]
                    if "ExecShopBody_0" in name:
                        if mode == "missing_coin_price":
                            return [row for row in shop_row_entries if "/180k" not in row["text"]]
                        if mode == "missing_ticket_price":
                            return [row for row in shop_row_entries if "/1.8k" not in row["text"]]
                        return shop_row_entries
                    if "ExecShopBody_1" in name:
                        return []
                    if "ShopPop_0" in name:
                        entries = [{"text": "确认消耗以上素材兑换牛仔裤缝制法×1吗？", "box": [442, 432, 383, 23]}]
                        if mode == "other_item":
                            entries[0]["text"] = "确认兑换无纺布粘制法吗？"
                        prompts = {
                            "modal_over_floor": "确认消耗300000铁盟币和1800工票兑换牛仔裤缝制法×1吗？",
                            "other_ticket_price": "确认消耗180000铁盟币和2000工票兑换牛仔裤缝制法×1吗？",
                            "unlabeled_price": "确认消耗300000和1800兑换牛仔裤缝制法×1吗？",
                            "explicit_ok": "确认消耗180,000铁盟币和1.8k工票兑换牛仔裤缝制法×1吗？",
                        }
                        if mode in prompts:
                            entries[0]["text"] = prompts[mode]
                        if mode != "missing_confirm":
                            entries.append({"text": "确定", "box": [930, 522, 54, 28]})
                        return entries
                    if "ShopPostTix_0" in name:
                        return [{"text": "5000" if mode in ("ok", "explicit_ok") else "6800", "box": [999, 25, 51, 21], "score": .99}]
                    if "ShopPostCoins_0" in name:
                        return [{"text": "33553271" if mode in ("ok", "explicit_ok") else "33733271", "box": [1165, 23, 95, 23], "score": .99}]
                    if "ShopStuckChk" in name and mode == "unchanged":
                        return [{"text": "确认消耗以上素材", "box": [442, 432, 200, 23]}]
                    if "BackTop" in name:
                        return [{"text": "整顿中心 LV7", "box": [370, 20, 120, 28]}]
                    if "BackDock" in name:
                        return [{"text": "仓库", "box": [55, 600, 40, 24]}, {"text": "订单站", "box": [140, 600, 40, 24]}]
                    return []

                with (
                    mock.patch.object(ppa, "is_stopping", return_value=False),
                    mock.patch.object(ppa, "safe_screencap", return_value=frame),
                    mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                    mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr),
                    mock.patch.object(ppa, "tap_point", side_effect=lambda _c, n, p: taps.append((n, (int(p[0]), int(p[1])))) or True),
                ):
                    ppa._exec_exchange_rush_recipes(_FakeCtx(), state, "rush_leveling", "ShopCase_")
                return state, taps

            st_a, taps_a = _run_case("missing_confirm")
            self.assertEqual(len(st_a.executed), 0)
            self.assertFalse(any("PopOk" in name for name, _ in taps_a))
            self.assertEqual(len(st_a.skipped), 1)

            st_b, taps_b = _run_case("unchanged")
            self.assertEqual(len(st_b.executed), 0)
            self.assertTrue(st_b.interrupted_reason)
            self.assertTrue(any("未与标价" in s.detail for s in st_b.skipped))

            st_c, _taps_c = _run_case("ok")
            self.assertEqual(len(st_c.executed), 1)
            self.assertEqual(st_c.live_tickets, 5000)
            self.assertEqual(st_c.live_coins, 33_553_271)
            explicit, taps = _run_case("explicit_ok")
            self.assertEqual(len(explicit.executed), 1)
            self.assertTrue(any("PopOk" in name for name, _ in taps))
            for mode in ("missing_balance", "missing_coin_price", "missing_ticket_price", "reserve_floor", "other_item",
                         "modal_over_floor", "other_ticket_price", "unlabeled_price"):
                with self.subTest(mode=mode):
                    state, taps = _run_case(mode)
                    self.assertEqual(state.executed, [])
                    self.assertFalse(any("PopOk" in name for name, _ in taps))

    def test_workshop_prod_button_shifts_text_label_up_to_icon_and_polls_drawer(self) -> None:
        from unittest import mock
        import numpy as np
        from maa_resonance.logic.planning import (
            AccountSnapshot,
            PrisonPlanOptions,
            PrisonSnapshot,
            WalletSnapshot,
            build_prison_execution_plan,
            plan_prison,
        )

        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            import agent.prison_plan_action as ppa

            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            taps: list[tuple[str, tuple[int, int]]] = []
            drawer_checks = {"n": 0}
            snap = AccountSnapshot(
                uid="8820083699",
                wallet=WalletSnapshot(coins=33_000_000, huashi=15_130),
                prison=PrisonSnapshot(prison_level=7, production_workshop_count=1, work_tickets=6_800),
            )
            opts = PrisonPlanOptions(reserve_coins=30_000_000)
            report = plan_prison(snap, opts)
            plan = build_prison_execution_plan(snap, report, opts)
            state = ppa._ExecState(
                live_coins=33_000_000,
                live_tickets=6_800,
                huashi_baseline=15_130,
                reserve_coins=30_000_000,
            )

            class _FakeCtx:
                pass

            def fake_ocr(_ctx, _img, name, _roi, *, include_score=False):
                if "Ws_1号生产车间GridCur" in name:
                    return [{"text": "1号生产车间", "box": [849, 223, 101, 23]}]
                if "WsInterior_1号生产车间" in name:
                    return [
                        {"text": "车间编辑", "box": [1092, 670, 81, 25]},
                        {"text": "生产", "box": [1202, 665, 50, 34]},
                    ]
                if "ProdSel_1号生产车间" in name:
                    drawer_checks["n"] += 1
                    if drawer_checks["n"] == 1:
                        return []
                    return [{"text": "一键全选", "box": [1135, 545, 96, 28]}]
                if "ProdSelRe_" in name or "ProdAfterChk" in name:
                    return production_receipt(name)
                if "ProdCards_1号生产车间" in name:
                    return [{"text": "牛仔布", "box": [120, 620, 80, 30]}]
                if "ReadyPanel_1号生产车间" in name:
                    return [{"text": "确定", "box": [1150, 660, 64, 28]}, {"text": "100/20", "box": [900, 580, 60, 22]}]
                if "DurChk_8_1号生产车间" in name:
                    return [{"text": "确定", "box": [1150, 660, 64, 28]}, {"text": "100/80", "box": [900, 580, 60, 22]}]
                if "BackTop" in name:
                    return [{"text": "整顿中心 LV7", "box": [370, 20, 120, 28]}]
                if "BackDock" in name:
                    return [{"text": "仓库", "box": [55, 600, 40, 24]}, {"text": "订单站", "box": [140, 600, 40, 24]}]
                return []

            def fake_tap(_ctx, name, pt):
                taps.append((name, (int(pt[0]), int(pt[1]))))
                return True

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr),
                mock.patch.object(ppa, "tap_point", side_effect=fake_tap),
            ):
                ppa._exec_start_workshop_production(_FakeCtx(), state, snap, plan, "WsCase_")

            prod_taps = [pt for n, pt in taps if n == "WsCase_TapProd_1号生产车间"]
            self.assertEqual(prod_taps, [(1227, 634)])
            self.assertEqual(len(state.executed), 1)
            self.assertEqual(state.executed[0].target, "牛仔布")

    def test_find_all_production_recipe_cards_orders_and_excludes_started(self) -> None:
        from maa_resonance.logic.planning import (
            find_all_production_recipe_card_points,
            find_production_recipe_card_point,
        )

        cards = [
            {"text": "牛仔裤缝制法", "box": [14, 665, 99, 19]},
            {"text": "牛仔布织造法", "box": [193, 665, 99, 19]},
            {"text": "无纺布粘制法", "box": [370, 663, 101, 22]},
            {"text": "真丝睡衣缝制法", "box": [550, 665, 110, 19]},
            {"text": "获取途径", "box": [570, 630, 60, 18]},
        ]
        self.assertIsNone(find_production_recipe_card_point(cards, ["岚心锦"]))
        all_pts = find_all_production_recipe_card_points(
            cards,
            ["无纺布", "牛仔布"],
            exclude_targets=["无纺布"],
        )
        names = [name for name, _pt in all_pts]
        self.assertNotIn("无纺布", names)
        self.assertNotIn("真丝睡衣", names)
        self.assertGreaterEqual(len(names), 1)
        self.assertEqual(names[0], "牛仔布")

    def test_workshop_rotates_to_second_recipe_when_first_lacks_materials_and_avoids_duplicate(self) -> None:
        from unittest import mock
        import numpy as np
        from maa_resonance.logic.planning import (
            AccountSnapshot,
            PrisonPlanOptions,
            PrisonSnapshot,
            WalletSnapshot,
            build_prison_execution_plan,
            plan_prison,
        )

        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            import agent.prison_plan_action as ppa

            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            snap = AccountSnapshot(
                uid="8820083699",
                wallet=WalletSnapshot(coins=33_000_000, huashi=15_130),
                prison=PrisonSnapshot(prison_level=7, production_workshop_count=2, work_tickets=2_600),
            )
            opts = PrisonPlanOptions(reserve_coins=30_000_000)
            report = plan_prison(snap, opts)
            plan = build_prison_execution_plan(snap, report, opts)

            class _FakeCtx:
                pass

            # 子用例 1：1号车间的首张「牛仔布」缺料后自动切到第二张「无纺布」启动；2号车间自动排除已开「无纺布」改为启动「牛仔布」
            state = ppa._ExecState(33_000_000, 2_600, 15_130, 30_000_000)

            def fake_ocr(_ctx, _img, name, _roi, *, include_score=False):
                if "GridCur" in name:
                    return [
                        {"text": "1号生产车间", "box": [849, 223, 101, 23]},
                        {"text": "2号生产车间", "box": [848, 105, 105, 26]},
                    ]
                if "WsInterior" in name:
                    return [{"text": "生产", "box": [1202, 665, 50, 34]}]
                if "ProdEmpty_" in name or "ProdAfterChk" in name:
                    return production_receipt(name)
                if "ProdSel_" in name:
                    return [{"text": "一键取消", "box": [1137, 482, 94, 24]}]
                if "ProdCards_" in name:
                    return [
                        {"text": "牛仔布织造法", "box": [193, 665, 99, 19]},
                        {"text": "无纺布粘制法", "box": [370, 663, 101, 22]},
                    ]
                if "ReadyPanel_1号生产车间_a1_" in name:
                    return [{"text": "确定", "box": [1150, 660, 64, 28]}, {"text": "100/20", "box": [900, 580, 60, 22]}]
                if "ReadyPanel_1号生产车间_" in name:
                    return [{"text": "确定", "box": [1150, 660, 64, 28]}, {"text": "1/12", "box": [900, 580, 60, 22]}]
                if "DurChk_8_1号生产车间_a1" in name:
                    return [{"text": "确定", "box": [1150, 660, 64, 28]}, {"text": "100/80", "box": [900, 580, 60, 22]}]
                if "ReadyPanel_2号生产车间_" in name:
                    return [{"text": "确定", "box": [1150, 660, 64, 28]}, {"text": "100/20", "box": [900, 580, 60, 22]}]
                if "DurChk_8_2号生产车间" in name:
                    return [{"text": "确定", "box": [1150, 660, 64, 28]}, {"text": "100/80", "box": [900, 580, 60, 22]}]
                if "BackTop" in name:
                    return [{"text": "整顿中心 LV7"}]
                if "BackDock" in name:
                    return [{"text": "仓库"}, {"text": "订单站"}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr),
                mock.patch.object(ppa, "tap_point", return_value=True),
            ):
                ppa._exec_start_workshop_production(_FakeCtx(), state, snap, plan, "RotCase_")

            self.assertEqual(len(state.executed), 2)
            self.assertEqual(state.executed[0].target, "无纺布")
            self.assertEqual(state.executed[1].target, "牛仔布")

            # 子用例 2：车间提示与刚才已核实的选人状态矛盾，不复用旧坐标重新点击。
            snap1 = snap.model_copy(update={"prison": snap.prison.model_copy(update={"production_workshop_count": 1})})
            state_nw = ppa._ExecState(33_000_000, 2_600, 15_130, 30_000_000)
            taps_nw: list[str] = []

            def fake_ocr_nw(_ctx, _img, name, _roi, *, include_score=False):
                if "GridCur" in name:
                    return [{"text": "1号生产车间", "box": [849, 223, 101, 23]}]
                if "WsInterior" in name:
                    return [{"text": "生产", "box": [1202, 665, 50, 34]}]
                if "ProdEmpty_" in name or "ProdAfterChk" in name:
                    return production_receipt(name)
                if "ProdSel_" in name:
                    return [{"text": "一键取消", "box": [1137, 482, 94, 24]}]
                if "ReSelChk" in name:
                    return [{"text": "一键全选", "box": [1136, 545, 97, 26]}]
                if "ProdCards_" in name:
                    return [{"text": "牛仔布织造法", "box": [193, 665, 99, 19]}]
                if "ReadyPanel" in name:
                    return [{"text": "请先选择生产人员和配方", "box": [930, 624, 180, 21]}]
                if "BackTop" in name:
                    return [{"text": "整顿中心 LV7"}]
                if "BackDock" in name:
                    return [{"text": "仓库"}, {"text": "订单站"}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_nw),
                mock.patch.object(ppa, "tap_point", side_effect=lambda _c, nm, _p: taps_nw.append(nm) or True),
            ):
                ppa._exec_start_workshop_production(_FakeCtx(), state_nw, snap1, plan, "NoWrk_")

            self.assertEqual(len(state_nw.executed), 0)
            self.assertFalse(any("ToggleCancelAll" in t for t in taps_nw))
            self.assertFalse(any("ReSelAll" in t for t in taps_nw))
            self.assertTrue(any("未核实新增配员" in s.detail for s in state_nw.skipped))
            self.assertFalse(any("暂无空闲可用囚犯" in s.detail for s in state_nw.skipped))

    def test_single_pass_skips_redundant_orders_and_shop_reentry(self) -> None:
        from unittest import mock
        from maa_resonance.logic.planning import (
            AccountSnapshot,
            PrisonOrder,
            PrisonPlanOptions,
            PrisonSnapshot,
            WalletSnapshot,
            build_prison_execution_plan,
            plan_prison,
        )

        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            import agent.prison_plan_action as ppa

            snapshot = AccountSnapshot(
                uid="8820083699",
                wallet=WalletSnapshot(coins=32_000_000, huashi=15_130),
                prison=PrisonSnapshot(prison_level=7, work_tickets=2_600),
            )
            opts = PrisonPlanOptions(reserve_coins=30_000_000)
            report = plan_prison(snapshot, opts)
            plan = build_prison_execution_plan(snapshot, report, opts)
            scanned_orders = [PrisonOrder(item_name="牛仔布", quantity=180, order_type="daily", stock_owned=0)]
            scanned_shop_rows = [
                {
                    "row_index": 0,
                    "recipe_name": "海草布剪裁法",
                    "base_good_name": "海草布",
                    "locked": True,
                    "remaining": 1,
                    "coin_cost": 800_000,
                    "ticket_cost": 8_000,
                    "exchange_point": (1140, 200),
                }
            ]

            class _FakeCtx:
                pass

            calls_a: list[str] = []
            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "_ensure_on_prison_overview", return_value=True),
                mock.patch.object(ppa, "_exec_claim_todo_tasks"),
                mock.patch.object(ppa, "_exec_checkin_prisoners"),
                mock.patch.object(ppa, "_exec_ensure_finance_auto_refill"),
                mock.patch.object(ppa, "_exec_deliver_orders", side_effect=lambda *a: calls_a.append("ord")),
                mock.patch.object(ppa, "_exec_upgrade_core_buildings", side_effect=lambda *a: calls_a.append("bld")),
                mock.patch.object(ppa, "_exec_expand_warehouses_coins_only", side_effect=lambda *a: calls_a.append("wh")),
                mock.patch.object(ppa, "_exec_exchange_rush_recipes", side_effect=lambda *a: calls_a.append("shop")),
                mock.patch.object(ppa, "_exec_predeposit_raw_workshops", side_effect=lambda *a: calls_a.append("raw")),
                mock.patch.object(ppa, "_exec_start_workshop_production", side_effect=lambda *a: calls_a.append("prod")),
            ):
                receipt_a = ppa._execute_safe_auto_actions(
                    _FakeCtx(),
                    snapshot=snapshot,
                    prison_report=report,
                    execution_plan=plan,
                    auto_scope="full_safe",
                    prefix="DedupA_",
                    orders_scanned=True,
                    scanned_orders=scanned_orders,
                    scanned_shop_rows=scanned_shop_rows,
                )
            self.assertNotIn("ord", calls_a)
            self.assertNotIn("shop", calls_a)
            self.assertTrue(any(o.action_type == "order_deliver" for o in receipt_a.skipped))
            self.assertTrue(any(o.action_type == "exchange_ticket_buy" and "跳过二次进店" in o.detail for o in receipt_a.skipped))

            # 若研发中心刚在本趟升过级，即使首轮扫店无可买项仍应进店重查新解锁配方
            calls_b: list[str] = []

            def fake_bld(_ctx, st, *_args):
                calls_b.append("bld")
                st.upgraded_buildings["research_center"] = 1

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "_ensure_on_prison_overview", return_value=True),
                mock.patch.object(ppa, "_exec_claim_todo_tasks"),
                mock.patch.object(ppa, "_exec_checkin_prisoners"),
                mock.patch.object(ppa, "_exec_ensure_finance_auto_refill"),
                mock.patch.object(ppa, "_exec_deliver_orders", side_effect=lambda *a: calls_b.append("ord")),
                mock.patch.object(ppa, "_exec_upgrade_core_buildings", side_effect=fake_bld),
                mock.patch.object(ppa, "_exec_expand_warehouses_coins_only", side_effect=lambda *a: calls_b.append("wh")),
                mock.patch.object(ppa, "_exec_exchange_rush_recipes", side_effect=lambda *a: calls_b.append("shop")),
                mock.patch.object(ppa, "_exec_predeposit_raw_workshops", side_effect=lambda *a: calls_b.append("raw")),
                mock.patch.object(ppa, "_exec_start_workshop_production", side_effect=lambda *a: calls_b.append("prod")),
            ):
                receipt_b = ppa._execute_safe_auto_actions(
                    _FakeCtx(),
                    snapshot=snapshot,
                    prison_report=report,
                    execution_plan=plan,
                    auto_scope="full_safe",
                    prefix="DedupB_",
                    orders_scanned=True,
                    scanned_orders=scanned_orders,
                    scanned_shop_rows=scanned_shop_rows,
                )
            self.assertNotIn("ord", calls_b)
            self.assertIn("shop", calls_b)
            self.assertEqual(receipt_b.upgraded_buildings, {"research_center": 1})

    def test_core_building_upgrades_multiple_rounds_and_tracks_deltas(self) -> None:
        from unittest import mock
        import numpy as np
        from maa_resonance.logic.planning import (
            AccountSnapshot,
            PrisonPlanOptions,
            PrisonSnapshot,
            WalletSnapshot,
            build_prison_execution_plan,
            plan_prison,
        )

        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            import agent.prison_plan_action as ppa

            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            snap = AccountSnapshot(
                uid="8820083699",
                wallet=WalletSnapshot(coins=32_000_000, huashi=15_130),
                prison=PrisonSnapshot(prison_level=7, work_tickets=2_600, buildings={"research_center": 3, "power_center": 3}),
            )
            opts = PrisonPlanOptions(reserve_coins=30_000_000)
            report = plan_prison(snap, opts)
            plan = build_prison_execution_plan(snap, report, opts)
            state = ppa._ExecState(32_000_000, 2_600, 15_130, 30_000_000)

            class _FakeCtx:
                pass

            def fake_ocr(_ctx, _img, name, _roi, *, include_score=False):
                if "BuildResult_" in name:
                    return [{"text": "升级成功", "box": [440, 475, 83, 23]}]
                if "Bld_research_centerGridCur" in name:
                    return [{"text": "研发中心LV3", "box": [840, 230, 110, 19]}]
                if "Bubble_research_center_r2" in name:
                    return []
                if "Bubble_research_center" in name:
                    return [{"text": "建设", "box": [788, 368, 48, 27]}]
                if "BuildPanel_research_center_r1" in name:
                    return [{"text": "50k / 32.0m", "score": 0.98, "box": [798, 529, 85, 17]}, {"text": "500/2.6k", "score": 0.98, "box": [898, 529, 87, 17]}]
                if "BuildPanel_research_center" in name:
                    return [{"text": "40k / 32.0m", "score": 0.98, "box": [798, 529, 85, 17]}, {"text": "400/2.6k", "score": 0.98, "box": [898, 529, 87, 17]}]
                if "BuildBtn_research_center" in name:
                    return [{"text": "建造", "box": [978, 594, 55, 31]}]
                if "Top" in name and "AfterOv_" not in name:
                    return [{"text": "整顿中心 LV7"}]
                if "Dock" in name and "AfterOv_" not in name:
                    return [{"text": "仓库"}, {"text": "订单站"}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr),
                mock.patch.object(ppa, "tap_point", return_value=True),
                mock.patch.object(ppa, "swipe_points", return_value=True),
            ):
                ppa._exec_upgrade_core_buildings(_FakeCtx(), state, plan, "Multi_")

                def missing_ticket_ocr(ctx, image, name, roi, *, include_score=False):
                    entries = fake_ocr(ctx, image, name, roi)
                    if "BuildPanel_" in name:
                        return entries[:1]
                    return entries

                missing_state = ppa._ExecState(32_000_000, 2600, 15130, 30_000_000)
                with (
                    mock.patch.object(ppa, "ocr_roi", side_effect=missing_ticket_ocr),
                    mock.patch.object(ppa, "tap_point", return_value=True) as tap,
                ):
                    ppa._exec_upgrade_core_buildings(_FakeCtx(), missing_state, plan, "Multi_")
                self.assertFalse(any("ConfirmBuild" in call.args[1] for call in tap.call_args_list))
                self.assertEqual(missing_state.executed, [])
                self.assertTrue(any(o.action_type == "building_cost_guard" for o in missing_state.guard_aborts))

            self.assertEqual(len(state.executed), 2)
            self.assertEqual(state.upgraded_buildings, {"research_center": 2})
            self.assertEqual(state.live_coins, 32_000_000 - 90_000)
            self.assertEqual(state.live_tickets, 2_600 - 900)

    def test_full_auto_new_parsers_planners_and_finance_toggle_pixel(self) -> None:
        import numpy as np
        from maa_resonance.logic.planning import (
            detect_finance_auto_refill_state,
            find_idle_prisoner_card_points,
            find_todo_claim_button_points,
            has_unset_workshop_leader,
            has_workshop_leader_set,
            parse_exchange_shop_item_rows,
            parse_prisoner_checkin_counts,
            parse_raw_workshop_prod_status,
            parse_workshop_machine_upgrade_cost,
            plan_prisoner_worker_allocation,
        )

        # 1. 事项一览领取坐标按 Y 升序且排除「已领取」
        pts = find_todo_claim_button_points(
            [
                {"text": "领取", "box": [1160, 380, 60, 30]},
                {"text": "已领取", "box": [1160, 240, 70, 30]},
                {"text": "领取", "box": [1160, 95, 60, 30]},
            ]
        )
        self.assertEqual(pts, [(1190, 110), (1190, 395)])

        # 2. 办理入住计数解析
        self.assertEqual(
            parse_prisoner_checkin_counts(
                [{"text": "未整顿囚犯数量 4/32"}, {"text": "整顿中囚犯数量 11/24"}]
            ),
            (4, 11, 24),
        )
        self.assertEqual(parse_prisoner_checkin_counts([{"text": "暂无囚犯"}]), (0, None, None))

        # 3. 财务中心自动补满像素开关（10a OFF: left~140, mid~39; 11a ON: left~145, mid~145）
        off_img = np.full((720, 1280, 3), 39, dtype=np.uint8)
        off_img[415:426, 1026:1038] = (180, 140, 90)
        self.assertIs(detect_finance_auto_refill_state(off_img), False)

        on_img = np.full((720, 1280, 3), 39, dtype=np.uint8)
        on_img[415:426, 1026:1058] = (190, 150, 95)
        self.assertIs(detect_finance_auto_refill_state(on_img), True)
        self.assertIsNone(detect_finance_auto_refill_state(None))

        # 4. 兑换道具严格白名单（拦截逮捕令/超级帮帮券/桦石/锁定，仅留协议与胶卷）
        items = parse_exchange_shop_item_rows(
            [
                {"text": "逮捕令", "box": [480, 200, 80, 22]},
                {"text": "100/200", "box": [680, 210, 80, 20]},
                {"text": "EXCHANGE", "box": [1110, 185, 80, 32]},
                {"text": "超级帮帮券", "box": [480, 330, 110, 22]},
                {"text": "15.1k/10 桦石", "box": [680, 340, 120, 20]},
                {"text": "拉普拉斯协议", "box": [480, 455, 110, 24]},
                {"text": "8k/8k", "box": [680, 460, 80, 20]},
                {"text": "剩余2次", "box": [1115, 495, 70, 20]},
                {"text": "EXCHANGE", "box": [1110, 450, 80, 32]},
                {"text": "自观测胶卷", "box": [480, 585, 110, 24]},
                {"text": "LEVEL 15", "box": [720, 585, 90, 22]},
                {"text": "100/4k", "box": [680, 610, 80, 20]},
            ]
        )
        self.assertEqual([r["item_name"] for r in items], ["拉普拉斯协议"])
        self.assertEqual(items[0]["ticket_cost"], 8000)

        # 5. 原料车间运行态、囚犯动态配比、空闲卡片筛选、机台升级与组长判断
        self.assertTrue(parse_raw_workshop_prod_status([{"text": "终止"}, {"text": "加速"}], [{"text": "工作名单 2/6"}])["running"])
        st_idle = parse_raw_workshop_prod_status([{"text": "开始生产"}], [{"text": "工作名单 0/6"}])
        self.assertFalse(st_idle["running"])
        self.assertTrue(st_idle["can_start"])

        self.assertEqual(plan_prisoner_worker_allocation(11, 4, 0, 2), {"raw_per_room": 2, "prod_reserve": 3})
        self.assertEqual(plan_prisoner_worker_allocation(11, 4, 100, 2), {"raw_per_room": 1, "prod_reserve": 7})
        self.assertEqual(plan_prisoner_worker_allocation(30, 4, 0, 2), {"raw_per_room": 6, "prod_reserve": 6})

        picked = find_idle_prisoner_card_points(
            [
                {"text": "10% 刑期 13天", "box": [80, 120, 100, 30]},
                {"text": "3% 选中", "box": [290, 250, 90, 28]},
                {"text": "12% 生产中", "box": [80, 400, 100, 30]},
                {"text": "6% 刑期 7天 剪裁", "box": [300, 400, 110, 30]},
            ],
            max_pick=3,
        )
        self.assertEqual(picked, [(118, 190), (326, 420)])

        mach_ok = parse_workshop_machine_upgrade_cost(
            [{"text": "31M/10K", "box": [965, 675, 65, 20]}, {"text": "100/100", "box": [1050, 675, 65, 20]}],
            [{"text": "机器升级", "box": [1145, 645, 90, 28]}],
        )
        self.assertTrue(mach_ok["can_upgrade"])
        self.assertEqual(mach_ok["required_coins"], 10_000)
        self.assertEqual(mach_ok["required_tickets"], 100)
        machine_coins = {"text": "31M/10K", "box": [965, 675, 65, 20]}
        machine_button = [{"text": "机器升级", "box": [1145, 645, 90, 28]}]
        self.assertIsNone(parse_workshop_machine_upgrade_cost([machine_coins], machine_button)["required_tickets"])
        self.assertEqual(parse_workshop_machine_upgrade_cost(
            [machine_coins, {"text": "100/0", "box": [1050, 675, 65, 20]}], machine_button,
        )["required_tickets"], 0)
        mach_hs = parse_workshop_machine_upgrade_cost(
            [{"text": "桦石", "box": [975, 675, 50, 20]}],
            [{"text": "机器升级", "box": [1145, 645, 90, 28]}],
        )
        self.assertTrue(mach_hs["huashi_blocked"])
        self.assertFalse(mach_hs["can_upgrade"])
        mach_locked = parse_workshop_machine_upgrade_cost(
            [{"text": "70M/30K", "box": [957, 681, 58, 17]}, {"text": "3K/300", "box": [1049, 680, 48, 20]}],
            [{"text": "研发中心LV11解锁", "box": [1132, 660, 121, 18]}, {"text": "机器升级", "box": [1153, 640, 74, 22]}],
        )
        self.assertFalse(mach_locked["can_upgrade"])

        self.assertTrue(has_unset_workshop_leader([{"text": "车间组长 未设置"}]))
        self.assertFalse(has_unset_workshop_leader([{"text": "车间组长 鼹鼠"}]))
        self.assertTrue(has_workshop_leader_set([{"text": "车间组长"}, {"text": "鼹鼠"}]))
        self.assertFalse(has_workshop_leader_set([{"text": "车间组长"}, {"text": "未设置"}]))
        self.assertFalse(has_workshop_leader_set([{"text": "车间组长"}]))
        self.assertFalse(has_workshop_leader_set([]))

        # 实机日志回归：截断的「产中」、合1/金1/合2/金2/仓1 角标以及右下角误识单字 '8' 均不得误选
        picked_cross_ws = find_idle_prisoner_card_points(
            [
                # (0,0) 本车间已有工位
                {"text": "4号工位", "box": [85, 226, 70, 22]},
                {"text": "000011", "box": [170, 262, 42, 14]},
                # (0,1) 已被 2 号车间占用 合2
                {"text": "合2", "box": [170 + 208, 228, 30, 22]},
                {"text": "刑期 7天 000008", "box": [240, 100, 120, 24]},
                # (0,2) 已被 1 号车间占用 金1
                {"text": "金1", "box": [170 + 416, 228, 30, 22]},
                {"text": "刑期 6天 000004", "box": [450, 100, 120, 24]},
                # (0,3) 真正空闲囚犯
                {"text": "10% 刑期 6天", "box": [660, 110, 110, 24]},
                {"text": "000001", "box": [800, 262, 42, 14]},
                # (1,0) 实机右下角角标被误识成单字符 '8'
                {"text": "消防斧暴徒", "box": [30, 476, 81, 26]},
                {"text": "刑期", "box": [134, 317, 39, 20]},
                {"text": "000011", "box": [170, 484, 42, 14]},
                {"text": "8", "box": [172, 456, 14, 13]},
                # (1,1) 原料车间被截断成「产中」
                {"text": "12% 000009", "box": [240, 320, 90, 24]},
                {"text": "产中", "box": [333, 417, 39, 15]},
                # (1,2) 真正空闲囚犯
                {"text": "6% 刑期 7天 剪裁", "box": [470, 400, 110, 30]},
                # (1,3) 已被 1 号仓库占用 仓1
                {"text": "刑期 5天", "box": [660, 320, 80, 24]},
                {"text": "仓1", "box": [680, 445, 34, 20]},
            ],
            max_pick=6,
        )
        self.assertEqual(picked_cross_ws, [(742, 190), (534, 420)])

    def test_exec_upgrade_dynamically_unlocks_raw_and_orders_free_delete(self) -> None:
        from unittest import mock
        import numpy as np
        from maa_resonance.logic.planning import (
            ORDERS_DELETE_BTN_POINT,
            AccountSnapshot,
            PrisonPlanOptions,
            PrisonSnapshot,
            WalletSnapshot,
            build_prison_execution_plan,
            plan_prison,
        )

        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            import agent.prison_plan_action as ppa

            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            snap = AccountSnapshot(
                uid="8820083699",
                wallet=WalletSnapshot(coins=32_000_000, huashi=15_130),
                prison=PrisonSnapshot(
                    prison_level=7,
                    work_tickets=2_600,
                    buildings={"research_center": 6, "power_center": 7, "raw_sewing": 1},
                ),
            )
            opts = PrisonPlanOptions(reserve_coins=30_000_000)
            report = plan_prison(snap, opts)
            plan = build_prison_execution_plan(snap, report, opts)
            state = ppa._ExecState(32_000_000, 2_600, 15_130, 30_000_000)

            class _FakeCtx:
                pass

            def fake_bld_ocr(_ctx, _img, name, _roi, *, include_score=False):
                if "Top" in name and "AfterOv_" not in name:
                    return [{"text": "整顿中心 LV7"}]
                if "Dock" in name and "AfterOv_" not in name:
                    return [{"text": "仓库"}, {"text": "订单站"}]
                if "BuildResult_" in name:
                    return [{"text": "升级成功", "box": [440, 475, 83, 23]}]
                if "Bld_research_centerGridCur" in name:
                    return [{"text": "研发中心LV6", "box": [840, 230, 110, 19]}]
                if "Bld_raw_sewingGridCur" in name:
                    return [{"text": "缝纫工具原料车间LV1", "box": [840, 230, 145, 19]}]
                if "Bubble_research_center_r1" in name or "Bubble_raw_sewing_r1" in name:
                    return []
                if "Bubble_research_center" in name or "Bubble_raw_sewing" in name:
                    return [{"text": "建设", "box": [788, 368, 48, 27]}]
                if "BuildPanel_research_center_r1" in name or "BuildPanel_research_center_r2" in name:
                    return []
                if "BuildPanel_research_center" in name:
                    return [{"text": "70k / 32.0m", "score": 0.98, "box": [798, 529, 85, 17]}, {"text": "700/2.6k", "score": 0.98, "box": [898, 529, 87, 17]}]
                if "BuildBtn_research_center" in name and "_r1" not in name and "_r2" not in name:
                    return [{"text": "建造", "box": [978, 594, 55, 31]}]
                if "BuildPanel_raw_sewing_r1" in name or "BuildPanel_raw_sewing_r2" in name:
                    return []
                if "BuildPanel_raw_sewing" in name:
                    return [{"text": "100k / 32.0m", "score": 0.98, "box": [798, 529, 85, 17]},
                            {"text": "0/2.6k", "score": 0.98, "box": [898, 529, 87, 17]}]
                if "BuildBtn_raw_sewing" in name and "_r1" not in name and "_r2" not in name:
                    return [{"text": "建造", "box": [978, 594, 55, 31]}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_bld_ocr),
                mock.patch.object(ppa, "tap_point", return_value=True),
                mock.patch.object(ppa, "swipe_points", return_value=True),
            ):
                ppa._exec_upgrade_core_buildings(_FakeCtx(), state, plan, "DynRaw_", snap)

            self.assertEqual(state.upgraded_buildings.get("research_center"), 1)
            self.assertEqual(state.upgraded_buildings.get("raw_sewing"), 1)
            self.assertEqual(state.live_coins, 32_000_000 - 170_000)

            # 免费删单闭环（无二次确认直接进入订单调度中）
            ord_state = ppa._ExecState(32_000_000, 2_600, 15_130, 30_000_000)
            ord_taps: list[tuple[str, tuple[int, int]]] = []
            deleted_flag = {"done": False}
            order_frame = frame.copy()
            order_frame[95:135, 1100:1180] = (255, 140, 70)

            def fake_ord_ocr(_ctx, _img, name, _roi, *, include_score=False, filtered_only=False):
                if "Top" in name:
                    return [{"text": "整顿中心 LV7"}]
                if "Dock" in name:
                    return [{"text": "仓库"}, {"text": "订单站"}]
                if "OrdChk" in name or "OrdHdr" in name:
                    return [{"text": "运输订单", "box": [900, 310, 100, 24]}]
                if "OrdDailyCard" in name:
                    return [{"text": "需求物资", "box": [550, 200, 90, 24]}]
                if "ExecOrdSlots" in name:
                    return [{"text": "整顿中心Lv10解锁", "box": [1100, 330, 120, 20]}]
                if "ExecOrdCurrentSlots" in name:
                    return [{"text": "冲锋衣", "box": [1100, 103, 116, 20]}]
                if "ExecOrdBody" in name:
                    if not deleted_flag["done"]:
                        return [{"text": "冲锋衣", "box": [550, 180, 80, 24]}, {"text": "冲锋衣", "box": [736, 269, 84, 21]},
                                {"text": "120", "box": [940, 272, 54, 32]}]
                    return []
                if "ExecOrdBtn" in name:
                    return [{"text": "0", "box": [630, 620, 35, 22]}, {"text": "物资不足", "box": [850, 610, 90, 26]}]
                if "ExecOrdDelBtn" in name:
                    return [{"text": "删除订单", "box": [620, 618, 56, 20]}]
                if "ExecOrdDelSlots" in name:
                    return [{"text": "订单调度中 00:04:59", "box": [1100, 103, 130, 24]}]
                return []

            def fake_ord_tap(_ctx, name, pt):
                ord_taps.append((name, (int(pt[0]), int(pt[1]))))
                if "ExecOrdDelete" in name:
                    deleted_flag["done"] = True
                return True

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=order_frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ord_ocr),
                mock.patch.object(ppa, "tap_point", side_effect=fake_ord_tap),
            ):
                scanned = ppa.PrisonOrder(item_name="冲锋衣", quantity=120, slot_number=1, stock_source="screen")
                ppa._exec_deliver_orders(_FakeCtx(), ord_state, snap, "rush_leveling", "DelOrd_", [scanned])

            self.assertEqual(len(ord_state.executed), 1)
            self.assertEqual(ord_state.executed[0].action_type, "order_delete_free")
            self.assertEqual(ord_state.executed[0].target, "冲锋衣")
            self.assertTrue(any(n.startswith("DelOrd_ExecOrdDelete") for n, _ in ord_taps))

            # 事项一览领取坐标上移至按钮主体 + 无奖励/数量未降时防假连刷
            for with_reward in (True, False):
                td_state = ppa._ExecState(32_000_000, 0, 15_130, 30_000_000)
                td_taps: list[tuple[str, tuple[int, int]]] = []
                phase_box = {"claimed_once": False}

                def fake_td_ocr(_ctx, _img, name, _roi):
                    if "TodoBtn" in name:
                        return [{"text": "事项一览", "box": [1145, 122, 70, 30]}]
                    if "TodoTitle" in name:
                        return [{"text": "整顿中心任务"}]
                    if "TodoClaimList_0" in name:
                        return [{"text": "领取", "box": [1176, 123, 53, 32]}]
                    if "TodoClaimList_" in name:
                        return [] if (with_reward and phase_box["claimed_once"]) else [{"text": "领取", "box": [1176, 123, 53, 32]}]
                    if "TodoReward_0" in name and with_reward:
                        return [{"text": "获得物品"}, {"text": "触碰空白区域退出"}]
                    if "TodoClaimAfter_0" in name and not with_reward:
                        return [{"text": "领取", "box": [1176, 123, 53, 32]}]
                    if "Top" in name:
                        return [{"text": "整顿中心 LV7"}]
                    if "Dock" in name:
                        return [{"text": "仓库"}, {"text": "订单站"}]
                    return []

                def fake_td_tap(_ctx, name, pt):
                    td_taps.append((name, (int(pt[0]), int(pt[1]))))
                    if "TapTodoClaim_0" in name and with_reward:
                        phase_box["claimed_once"] = True
                    return True

                with (
                    mock.patch.object(ppa, "is_stopping", return_value=False),
                    mock.patch.object(ppa, "safe_screencap", return_value=frame),
                    mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                    mock.patch.object(ppa, "ocr_roi", side_effect=fake_td_ocr),
                    mock.patch.object(ppa, "tap_point", side_effect=fake_td_tap),
                ):
                    ppa._exec_claim_todo_tasks(_FakeCtx(), td_state, "TdChk_")

                claim_pts = [pt for n, pt in td_taps if n == "TdChk_TapTodoClaim_0"]
                self.assertEqual(claim_pts, [(1202, 113)])
                if with_reward:
                    self.assertEqual(len(td_state.executed), 1)
                    self.assertEqual(td_state.live_tickets, 200)
                    self.assertTrue(any(n == "TdChk_TodoRewardDismiss_0" for n, _ in td_taps))
                else:
                    self.assertEqual(len(td_state.executed), 0)
                    self.assertEqual(td_state.live_tickets, 0)

    def test_custom_modules_tuning_options_and_action_issue_bundle_export(self) -> None:
        from contextlib import redirect_stderr, redirect_stdout
        import io
        from unittest import mock
        import zipfile
        from maa_resonance.logic.planning import (
            PROD_DUR_2H_POINT,
            AccountSnapshot,
            PrisonDiagnosticRecorder,
            PrisonOrder,
            PrisonPlanOptions,
            PrisonSnapshot,
            WalletSnapshot,
            build_prison_execution_plan,
            plan_prison,
            resolve_prison_runtime_config,
        )

        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            import agent.prison_plan_action as ppa

            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            snap = AccountSnapshot(
                uid="8820083699",
                wallet=WalletSnapshot(coins=32_000_000, huashi=15_130),
                prison=PrisonSnapshot(
                    prison_level=7,
                    work_tickets=2_600,
                    production_workshop_count=1,
                    buildings={"research_center": 6, "power_center": 6},
                    active_orders=[PrisonOrder(item_name="冲锋衣", quantity=120, order_type="daily", stock_owned=0)],
                ),
            )
            opts = PrisonPlanOptions(reserve_coins=30_000_000)
            report = plan_prison(snap, opts)
            plan = build_prison_execution_plan(snap, report, opts)

            # 1. custom 范围只启用 order_deliver（禁用 order_delete_free）和 ws_start_prod + 2h 偏好 + cap=1
            cfg_custom = resolve_prison_runtime_config(
                {
                    "exec_mode": "execute_safe_auto",
                    "auto_scope": "custom",
                    "modules_ui_configured": True,
                    "mod_pick_order_deliver": True,
                    "mod_pick_order_delete_free": False,
                    "mod_pick_ws_start_prod": True,
                    "prod_duration_pref": "2h",
                    "warehouse_batch_cap": 1,
                    "core_upgrade_cap": 1,
                    "diag_export_mode": "bundle",
                }
            )
            diag_custom = PrisonDiagnosticRecorder(export_mode="bundle", root_path=ROOT, raw_uid="8820083699")

            calls_custom: list[str] = []
            taps_custom: list[tuple[str, tuple[int, int]]] = []

            class _FakeCtx:
                pass

            def fake_prod_ocr(_ctx, _img, name, _roi, *, include_score=False):
                if "GridCur" in name:
                    return [{"text": "1号生产车间", "box": [849, 223, 101, 23]}]
                if "WsInterior" in name:
                    return [
                        {"text": "车间编辑", "box": [1100, 665, 80, 34]},
                        {"text": "生产", "box": [1202, 665, 50, 34]},
                    ]
                if "ProdEmpty_" in name or "ProdAfterChk" in name:
                    return production_receipt(name)
                if "ProdSel_" in name:
                    return [{"text": "一键取消", "box": [1137, 482, 94, 24]}]
                if "ProdCards_" in name:
                    return [{"text": "牛仔布织造法", "box": [193, 665, 99, 19]}]
                if "ReadyPanel_" in name or "DurChk_2_" in name:
                    return [{"text": "确定", "box": [1150, 660, 64, 28]}, {"text": "100/20", "box": [900, 580, 60, 22]}]
                if "Top" in name or "BackTop" in name:
                    return [{"text": "整顿中心 LV7"}]
                if "Dock" in name or "BackDock" in name:
                    return [{"text": "仓库"}, {"text": "订单站"}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "_ensure_on_prison_overview", return_value=True),
                mock.patch.object(ppa, "_exec_claim_todo_tasks", side_effect=lambda *a: calls_custom.append("todo")),
                mock.patch.object(ppa, "_exec_checkin_prisoners", side_effect=lambda *a: calls_custom.append("checkin")),
                mock.patch.object(ppa, "_exec_ensure_finance_auto_refill", side_effect=lambda *a: calls_custom.append("fin")),
                mock.patch.object(ppa, "_exec_upgrade_core_buildings", side_effect=lambda *a: calls_custom.append("bld")),
                mock.patch.object(ppa, "_exec_expand_warehouses_coins_only", side_effect=lambda *a: calls_custom.append("wh")),
                mock.patch.object(ppa, "_exec_exchange_rush_recipes", side_effect=lambda *a: calls_custom.append("shop")),
                mock.patch.object(ppa, "_exec_predeposit_raw_workshops", side_effect=lambda *a: calls_custom.append("raw")),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_prod_ocr),
                mock.patch.object(ppa, "tap_point", side_effect=lambda _c, n, p: taps_custom.append((n, (int(p[0]), int(p[1])))) or True),
            ):
                receipt_c = ppa._execute_safe_auto_actions(
                    _FakeCtx(),
                    snapshot=snap,
                    prison_report=report,
                    execution_plan=plan,
                    auto_scope="custom",
                    prefix="Cust_",
                    orders_scanned=True,
                    scanned_orders=snap.prison.active_orders,
                    runtime_config=cfg_custom,
                    diag=diag_custom,
                )

            # 只运行了车间排产；未勾选阶段与未勾选 order_delete_free 均不触碰
            self.assertEqual(calls_custom, [])
            tap_names = [n for n, _ in taps_custom]
            self.assertFalse(any("TapWsEdit" in n for n in tap_names))
            self.assertFalse(any("Dur_8h" in n or "Dur_4h" in n for n in tap_names))
            self.assertIn(("Cust_Dur_2h_1号生产车间", PROD_DUR_2H_POINT), taps_custom)
            self.assertEqual(len(receipt_c.executed), 1)
            self.assertIn("2小时", receipt_c.executed[0].detail)

            # 2. PrisonPlanScanAction 正常退出导出 zip，且异常崩溃时导出带 traceback 的紧急排错包
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_root = Path(tmp_dir)
                acc_dir = tmp_root / "config" / "accounts"
                acc_dir.mkdir(parents=True, exist_ok=True)
                acc_file = acc_dir / "8820083699.json"
                acc_file.write_text(json.dumps({"uid": "8820083699"}), encoding="utf-8")

                ctx_ok = SimpleNamespace(
                    tasker=SimpleNamespace(stopping=False),
                    get_node_data=lambda name: {
                        "PrisonPlanOptExecMode": {"attach": {"exec_mode": "plan_only"}},
                        "PrisonPlanOptAutoOpenReport": {"attach": {"auto_open_report": False}},
                        "PrisonPlanOptDebugExport": {"attach": {"diag_export_mode": "bundle_screenshots"}},
                    }.get(name),
                )
                buf = io.StringIO()
                with (
                    patch.object(ppa, "ROOT_PATH", tmp_root),
                    patch.object(ppa, "_navigate_lobby_to_prison", return_value=(True, "8820083699", {}, "ok_drawer")),
                    patch.object(ppa, "return_to_lobby", return_value=True),
                    patch.object(ppa, "tap_point", return_value=True),
                    patch.object(ppa, "swipe_points", return_value=True),
                    patch.object(ppa, "safe_screencap", return_value=frame),
                    patch.object(ppa, "ocr_roi", side_effect=lambda _c, _f, name, _r, *, include_score=False:
                                 [{"text": "整顿中心 LV7"}] if "Top" in name else
                                 [{"text": "仓库"}, {"text": "订单站"}] if "Dock" in name else []),
                    patch.object(ppa, "sleep_with_stop", return_value=True),
                    redirect_stdout(buf),
                ):
                    res_ok = ppa.PrisonPlanScanAction().run(ctx_ok, SimpleNamespace(custom_action_param="{}"))

                self.assertTrue(res_ok.success)
                logs_dir = tmp_root / "config" / "planning" / "logs"
                zips = list(logs_dir.glob("prison_issue_*.zip"))
                self.assertEqual(len(zips), 1)
                self.assertIn(zips[0].name, buf.getvalue())
                html_saved = (tmp_root / "config" / "planning" / "latest_report_8820083699.html").read_text(encoding="utf-8")
                self.assertIn(zips[0].name, html_saved)
                self.assertNotIn("http://", html_saved)
                self.assertNotIn("https://", html_saved)

                with zipfile.ZipFile(zips[0], "r") as zf:
                    self.assertTrue(any(n.startswith("screenshots/") for n in zf.namelist()))

                # 模拟未捕获异常 -> 自动生成带堆栈的紧急排错包并在日志中输出包名
                buf_err = io.StringIO()
                buf_stderr = io.StringIO()
                with (
                    patch.object(ppa, "ROOT_PATH", tmp_root),
                    patch.object(ppa, "safe_screencap", return_value=frame),
                    patch.object(ppa, "ocr_roi", side_effect=RuntimeError("mock_ocr_crash")),
                    redirect_stdout(buf_err),
                    redirect_stderr(buf_stderr),
                ):
                    res_err = ppa.PrisonPlanScanAction().run(ctx_ok, SimpleNamespace(custom_action_param="{}"))

                self.assertFalse(res_err.success)
                zips_after = sorted(logs_dir.glob("prison_issue_*.zip"))
                self.assertEqual(len(zips_after), 2)
                self.assertIn("mock_ocr_crash", buf_err.getvalue())
                self.assertIn("prison_issue_", buf_err.getvalue())

    def test_workshop_skips_edit_when_leader_set_and_scans_slots_for_leader(self) -> None:
        from unittest import mock
        from maa_resonance.logic.planning import (
            AccountSnapshot,
            PrisonDiagnosticRecorder,
            PrisonPlanOptions,
            PrisonSnapshot,
            WS_EDIT_MACHINE_SLOT_CENTERS,
            WalletSnapshot,
            build_prison_execution_plan,
            plan_prison,
        )

        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            import agent.prison_plan_action as ppa

            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            snap = AccountSnapshot(
                uid="8820083699",
                wallet=WalletSnapshot(coins=33_000_000, huashi=15_130),
                prison=PrisonSnapshot(
                    prison_level=7,
                    work_tickets=2_600,
                    prisoners_current=5,
                    production_workshop_count=1,
                    buildings={"research_center": 4, "power_center": 6},
                ),
            )
            opts = PrisonPlanOptions(reserve_coins=30_000_000)
            report = plan_prison(snap, opts)
            plan = build_prison_execution_plan(snap, report, opts)

            class _FakeCtx:
                pass

            # 1. 车间组长已设、本次未新入住、机台升级不触发 -> 跳过车间编辑，直接点「生产」
            diag_skip = PrisonDiagnosticRecorder(export_mode="log_only", root_path=ROOT, raw_uid="8820083699")
            state_skip = ppa._ExecState(
                33_000_000,
                2_600,
                15_130,
                30_000_000,
                prisoners_checked_in=0,
                diag=diag_skip,
            )
            taps_skip: list[str] = []

            def fake_ocr_skip(_ctx, _img, name, _roi, *, include_score=False):
                if "GridCur" in name:
                    return [{"text": "1号生产车间", "box": [849, 223, 101, 23]}]
                if "WsInterior" in name:
                    return [
                        {"text": "车间编辑", "box": [1100, 665, 80, 34]},
                        {"text": "生产", "box": [1202, 665, 50, 34]},
                    ]
                if "WsLeaderTop" in name:
                    return [{"text": "车间组长"}, {"text": "鼹鼠"}]
                if "ProdEmpty_" in name or "ProdAfterChk" in name:
                    return production_receipt(name)
                if "ProdSel_" in name:
                    return [{"text": "一键取消", "box": [1137, 482, 94, 24]}]
                if "ProdCards_" in name:
                    return [{"text": "牛仔布织造法", "box": [193, 665, 99, 19]}]
                if "ReadyPanel_" in name or "DurChk_8_" in name:
                    return [{"text": "确定", "box": [1150, 660, 64, 28]}, {"text": "100/80", "box": [900, 580, 60, 22]}]
                if "BackTop" in name:
                    return [{"text": "整顿中心 LV7"}]
                if "BackDock" in name:
                    return [{"text": "仓库"}, {"text": "订单站"}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_skip),
                mock.patch.object(ppa, "tap_point", side_effect=lambda _c, nm, _p: taps_skip.append(nm) or True),
            ):
                ppa._exec_start_workshop_production(_FakeCtx(), state_skip, snap, plan, "SkipEd_")

            self.assertFalse(any("TapWsEdit" in t for t in taps_skip))
            self.assertIn("SkipEd_TapProd_1号生产车间", taps_skip)
            self.assertTrue(any(e["event"] == "ws_edit_skipped" for e in diag_skip.events))
            self.assertEqual([e.target for e in state_skip.executed], ["牛仔布"])

            # 2. 虽然组长已设，但本次有新入住囚犯 -> 仍需进入车间编辑并打开快速编队
            state_ci = ppa._ExecState(33_000_000, 2_600, 15_130, 30_000_000, prisoners_checked_in=1)
            taps_ci: list[str] = []

            def fake_ocr_ci(_ctx, _img, name, _roi, *, include_score=False):
                if "WsEditChk" in name:
                    return [{"text": "快速编队", "box": [80, 480, 80, 28]}]
                if "QtCnt" in name:
                    return [{"text": "囚犯 5/6", "box": [40, 660, 80, 26]}]
                if "QtGrid" in name:
                    return []
                if "WsEditLeaderChk" in name:
                    return [{"text": "车间组长"}, {"text": "鼹鼠"}]
                return fake_ocr_skip(_ctx, _img, name, _roi)

            machine_snap = snap.model_copy(update={"prison": snap.prison.model_copy(update={
                "buildings": {**snap.prison.buildings, "research_center": 6},
            })})
            for ticket_column, quote, cost in ((False, "33M/10K", 0), (True, "33M/10K", 10_000),
                                                (True, "33M/10，000", 10_000), (True, "33M/3,100,000", 0),
                                                (True, "33M/10,00", 0)):
                def machine_ocr(ctx, img, name, roi, *, include_score=False):
                    if "MachCost_" in name and name.endswith("_0"):
                        coins = {"text": quote, "score": 0.98, "box": [965, 675, 65, 20]}
                        tickets = {"text": "2600/100", "score": 0.98, "box": [1050, 675, 65, 20]}
                        return [coins, tickets] if ticket_column else [coins]
                    if "MachBtn_" in name and name.endswith("_0"):
                        return [{"text": "机器升级", "box": [1145, 645, 90, 28]}]
                    if "MachResult_" in name:
                        return [{"text": "升级成功"}]
                    return fake_ocr_ci(ctx, img, name, roi)

                machine_state = ppa._ExecState(33_000_000, 2600, 15130, 30_000_000,
                                               enabled_modules=frozenset({"ws_machine_upgrade"}))
                with (
                    self.subTest(ticket_column=ticket_column, quote=quote),
                    mock.patch.object(ppa, "is_stopping", return_value=False),
                    mock.patch.object(ppa, "safe_screencap", return_value=frame),
                    mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                    mock.patch.object(ppa, "ocr_roi", side_effect=machine_ocr),
                    mock.patch.object(ppa, "tap_point", return_value=True) as tap,
                ):
                    ppa._exec_start_workshop_production(_FakeCtx(), machine_state, machine_snap, plan, "Machine_")
                    confirmed = [c for c in tap.call_args_list if "MachUpgrade_" in c.args[1]]
                    self.assertEqual(len(confirmed), int(bool(cost)))
                    self.assertEqual(machine_state.live_coins, 33_000_000 - cost)
                    self.assertEqual(machine_state.live_tickets, 2500 if cost else 2600)
                    if not ticket_column:
                        self.assertTrue(any(o.action_type == "ws_machine_cost_guard" for o in machine_state.guard_aborts))

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_ci),
                mock.patch.object(ppa, "tap_point", side_effect=lambda _c, nm, _p: taps_ci.append(nm) or True),
            ):
                ppa._exec_start_workshop_production(_FakeCtx(), state_ci, snap, plan, "NewCi_")

            self.assertIn("NewCi_TapWsEdit_1号生产车间", taps_ci)
            self.assertIn("NewCi_TapQuickTeam_1号生产车间", taps_ci)

            # 3. 组长未设置且 1~3 号槽无组员，仅 4 号槽有组员 -> 顺序探测到槽 3 并点击「设为组长」+ 应用
            state_ld = ppa._ExecState(33_000_000, 2_600, 15_130, 30_000_000, prisoners_checked_in=0)
            taps_ld: list[tuple[str, tuple[int, int]]] = []

            def fake_ocr_ld(_ctx, _img, name, _roi, *, include_score=False):
                if "WsLeaderTop" in name or "WsEditLeaderChk" in name:
                    return [{"text": "车间组长"}, {"text": "未设置"}]
                if "WsEditChk" in name:
                    return [{"text": "快速编队", "box": [80, 480, 80, 28]}]
                if "QtCnt" in name:
                    return [{"text": "囚犯 1/6", "box": [40, 660, 80, 26]}]
                if "QtGrid" in name:
                    return []
                if "WsLeaderSaved_" in name:
                    return [{"text": "车间组长", "score": .99}, {"text": "鼹鼠", "score": .99}]
                if "WsSetLeaderBtn_1号生产车间_3" in name:
                    return [{"text": "设为组长", "box": [635, 642, 80, 28]}]
                if "WsSetLeaderBtn_" in name:
                    return []
                return fake_ocr_skip(_ctx, _img, name, _roi)

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_ld),
                mock.patch.object(ppa, "tap_point", side_effect=lambda _c, nm, pt: taps_ld.append((nm, (int(pt[0]), int(pt[1])))) or True),
            ):
                ppa._exec_start_workshop_production(_FakeCtx(), state_ld, snap, plan, "LdScan_")

            slot_taps = [n for n, _ in taps_ld if "Leader_" in n and "WsSlot" in n]
            self.assertEqual(
                slot_taps,
                [
                    "LdScan_WsSlot0Leader_1号生产车间",
                    "LdScan_WsSlot1Leader_1号生产车间",
                    "LdScan_WsSlot2Leader_1号生产车间",
                    "LdScan_WsSlot3Leader_1号生产车间",
                ],
            )
            self.assertIn(("LdScan_WsSlot3Leader_1号生产车间", WS_EDIT_MACHINE_SLOT_CENTERS[3]), taps_ld)
            self.assertTrue(any(n == "LdScan_WsSetLeader_1号生产车间" for n, _ in taps_ld))
            self.assertTrue(any(n == "LdScan_WsEditApply_1号生产车间" for n, _ in taps_ld))
            self.assertTrue(any(e.action_type == "ws_set_leader" for e in state_ld.executed))

    def test_zoomed_room_exit_unzoom_and_pan_stall_recovery(self) -> None:
        from unittest import mock
        import numpy as np
        from maa_resonance.logic.planning import (
            PRISON_BACK_POINT,
            PRISON_RIGHT_WING_PAN_SWIPE,
            ROOM_BUBBLE_ROI,
            ROOM_UNZOOM_LEFT_COL_POINT,
            ROOM_UNZOOM_RIGHT_COL_POINT,
            find_room_bubble_point,
        )

        # 1. ROOM_BUBBLE_ROI 垂直范围覆盖电力中心退回放大态后上移到 y=244 的「建设」气泡
        rx, ry, rw, rh = ROOM_BUBBLE_ROI
        self.assertLessEqual(ry, 244)
        self.assertGreaterEqual(ry + rh, 244 + 25)
        self.assertLessEqual(rx, 788)
        self.assertGreaterEqual(rx + rw, 788 + 48)
        self.assertEqual(
            find_room_bubble_point([{"text": "建设", "box": [788, 244, 48, 25]}], "建设", (793, 349)),
            (812, 256),
        )

        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            import agent.prison_plan_action as ppa

            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            full_dock = [
                {"text": "仓库", "box": [58, 665, 35, 19]},
                {"text": "订单站", "box": [137, 664, 54, 21]},
                {"text": "采购", "box": [235, 664, 36, 19]},
                {"text": "生活技能兑换商店", "box": [308, 662, 158, 24]},
                {"text": "拼单单", "box": [496, 664, 53, 20]},
            ]
            normal_top = [{"text": "帮助"}, {"text": "Lv8•"}, {"text": "40/90"}, {"text": "11/24"}, {"text": "7200/16800"}]

            class _FakeCtx:
                pass

            # 2a. 电力中心退出侧面板后仅 Dock 可见、Top 为空 -> 必须点空白解除放大态，不得跳过
            taps_pwr: list[tuple[str, tuple[int, int]]] = []

            def fake_ocr_pwr(_ctx, _img, name, _roi):
                if name.endswith("Chk1Top"):
                    return []
                if name.endswith("Chk2Top"):
                    return normal_top
                if "Dock" in name:
                    return full_dock
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_pwr),
                mock.patch.object(ppa, "tap_point", side_effect=lambda _c, nm, pt: taps_pwr.append((nm, (int(pt[0]), int(pt[1])))) or True),
            ):
                ok_pwr = ppa._exit_zoomed_panel_to_overview(_FakeCtx(), "Pwr_", ROOM_UNZOOM_RIGHT_COL_POINT)

            self.assertTrue(ok_pwr)
            self.assertEqual(
                taps_pwr,
                [("Pwr_ExitPanel", PRISON_BACK_POINT), ("Pwr_Unzoom", ROOM_UNZOOM_RIGHT_COL_POINT)],
            )

            # 2b. UnzoomAlt 生效后立即返回 True，不再盲调 FallbackBack 误点左上角返回
            taps_alt: list[tuple[str, tuple[int, int]]] = []

            def fake_ocr_alt(_ctx, _img, name, _roi):
                if name.endswith("Chk3Top"):
                    return normal_top
                if "Dock" in name:
                    return full_dock
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_alt),
                mock.patch.object(ppa, "tap_point", side_effect=lambda _c, nm, pt: taps_alt.append((nm, (int(pt[0]), int(pt[1])))) or True),
            ):
                ok_alt = ppa._exit_zoomed_panel_to_overview(_FakeCtx(), "Alt_", ROOM_UNZOOM_RIGHT_COL_POINT)

            self.assertTrue(ok_alt)
            self.assertEqual(
                taps_alt,
                [
                    ("Alt_ExitPanel", PRISON_BACK_POINT),
                    ("Alt_Unzoom", ROOM_UNZOOM_RIGHT_COL_POINT),
                    ("Alt_UnzoomAlt", ROOM_UNZOOM_LEFT_COL_POINT),
                ],
            )
            self.assertFalse(any("FallbackBack" in nm for nm, _ in taps_alt))

            # 3. _ensure_on_prison_overview 与 _back_to_prison_overview 识别放大聚焦态后先点空白解除
            taps_ens: list[tuple[str, tuple[int, int]]] = []

            def fake_ocr_ens(_ctx, _img, name, _roi):
                if name.endswith("OvChkTop"):
                    return [{"text": "12", "box": [130, 48, 18, 12]}]
                if name.endswith("Chk2Top"):
                    return normal_top
                if "Dock" in name:
                    return full_dock
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_ens),
                mock.patch.object(ppa, "tap_point", side_effect=lambda _c, nm, pt: taps_ens.append((nm, (int(pt[0]), int(pt[1])))) or True),
            ):
                ok_ens = ppa._ensure_on_prison_overview(_FakeCtx(), "Ens_")

            self.assertTrue(ok_ens)
            self.assertEqual(taps_ens, [("Ens_OvUnzoomUnzoom", ROOM_UNZOOM_RIGHT_COL_POINT)])

            taps_bk: list[tuple[str, tuple[int, int]]] = []

            def fake_ocr_bk(_ctx, _img, name, _roi):
                if "BeforeBack0Child" in name:
                    return [{"text": "原料仓库 成品仓库"}]
                if name.endswith("BackTop0_0"):
                    return []
                if name.endswith("Chk2Top"):
                    return normal_top
                if "Dock" in name:
                    return full_dock
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_bk),
                mock.patch.object(ppa, "tap_point", side_effect=lambda _c, nm, pt: taps_bk.append((nm, (int(pt[0]), int(pt[1])))) or True),
            ):
                ok_bk = ppa._back_to_prison_overview(_FakeCtx(), "Bk_")

            self.assertTrue(ok_bk)
            self.assertEqual(
                taps_bk,
                [("Bk_Back0", PRISON_BACK_POINT), ("Bk_ZoomExit0Unzoom", ROOM_UNZOOM_RIGHT_COL_POINT)],
            )

            # 4a. _pan_and_find_room 检测到放大态气泡提示后先点空白解除再定位，不执行无效拖拽
            taps_hint: list[tuple[str, tuple[int, int]]] = []
            swipes_hint: list[str] = []

            def fake_ocr_hint(_ctx, _img, name, _roi):
                if name.endswith("GridCur"):
                    return [
                        {"text": "电力中心LV8", "box": [105, 161, 219, 37]},
                        {"text": "建设", "box": [788, 244, 48, 25]},
                    ]
                if name.endswith("ZoomHintTop"):
                    return []
                if name.endswith("Chk2Top"):
                    return normal_top
                if name.endswith("GridUnzoom"):
                    return [{"text": "缝纫工具原料车间LV2", "box": [332, 227, 145, 21]}]
                if "Dock" in name:
                    return full_dock
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_hint),
                mock.patch.object(ppa, "tap_point", side_effect=lambda _c, nm, pt: taps_hint.append((nm, (int(pt[0]), int(pt[1])))) or True),
                mock.patch.object(ppa, "swipe_points", side_effect=lambda _c, nm, *_a, **_kw: swipes_hint.append(nm) or True),
            ):
                hint_pt, hint_st = ppa._pan_and_find_room(
                    _FakeCtx(),
                    "Hint_",
                    PRISON_RIGHT_WING_PAN_SWIPE,
                    ("缝纫工具原料车间",),
                )

            self.assertEqual(hint_st, "ok")
            self.assertIsNotNone(hint_pt)
            self.assertEqual(swipes_hint, [])
            self.assertEqual(taps_hint, [("Hint_HintUnzoomUnzoom", ROOM_UNZOOM_RIGHT_COL_POINT)])

            # 4b. 连续 2 次拖拽后网格签名完全不变 -> 提前熔断返回 (None, "pan_stalled")
            swipes_stall: list[str] = []
            static_grid = [
                {"text": "电力中心LV8", "box": [105, 161, 219, 37]},
                {"text": "转运中心", "box": [337, 447, 143, 43]},
                {"text": "整顿中心等级", "box": [276, 492, 200, 38]},
            ]

            def fake_ocr_stall(_ctx, _img, name, _roi):
                if "Grid" in name:
                    return static_grid
                if "Top" in name:
                    return normal_top
                if "Dock" in name:
                    return full_dock
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_stall),
                mock.patch.object(ppa, "tap_point", return_value=True),
                mock.patch.object(ppa, "swipe_points", side_effect=lambda _c, nm, *_a, **_kw: swipes_stall.append(nm) or True),
            ):
                stall_pt, stall_st = ppa._pan_and_find_room(
                    _FakeCtx(),
                    "Stall_",
                    PRISON_RIGHT_WING_PAN_SWIPE,
                    ("缝纫工具原料车间",),
                )

            self.assertIsNone(stall_pt)
            self.assertEqual(stall_st, "pan_stalled")
            self.assertEqual(len(swipes_stall), 2)

    def test_raw_claim_predeposit_skip_and_remote_checkin_guard_regressions(self) -> None:
        from unittest import mock

        import numpy as np

        from maa_resonance.logic.planning import (
            PRISON_REWARD_DISMISS_POINT,
            RAW_PREDEPOSIT_BTN_POINT,
            find_raw_prod_claim_points,
            find_zoomed_room_claim_points,
            has_overview_room_claim_badge,
            has_prisoner_checkin_pending_preview,
            is_claimable_badge_text,
            is_prison_reward_popup_entries,
            is_warehouse_full_hint_entries,
            parse_raw_prod_warehouse_usage,
            should_predeposit_raw_workshop,
            snapshot_from_account_payload,
        )

        with self.subTest("pure_helpers"):
            for ok_badge in ("可领取", "可银取", "可辐取", "山可销取", "山可箱取"):
                self.assertTrue(is_claimable_badge_text(ok_badge), ok_badge)
            for no_badge in ("已领取", "无法领取", "不可领取", "项取", ""):
                self.assertFalse(is_claimable_badge_text(no_badge), no_badge)

            self.assertEqual(
                find_zoomed_room_claim_points([{"text": "可领取", "box": [108, 297, 93, 28]}]),
                ((154, 359), (154, 311)),
            )
            self.assertEqual(find_zoomed_room_claim_points([{"text": "已领取", "box": [108, 297, 93, 28]}]), (None, None))
            self.assertEqual(
                find_raw_prod_claim_points([{"text": "可领取", "box": [238, 244, 78, 19]}]),
                ((277, 307), (277, 254)),
            )
            self.assertEqual(find_raw_prod_claim_points([{"text": "已领取", "box": [238, 244, 78, 19]}]), (None, None))
            self.assertEqual(
                parse_raw_prod_warehouse_usage([{"text": "原料仓库容量"}, {"text": "150/400"}]),
                (150, 400),
            )
            self.assertEqual(parse_raw_prod_warehouse_usage([{"text": "原料仓库容量"}]), (None, None))

            ov_live = [
                {"text": "缝纫工具原料车间LV2", "box": [333, 229, 180, 19]},
                {"text": "可银取", "box": [333, 249, 48, 22]},
                {"text": "动物纤维原料车间LV1", "box": [685, 111, 176, 19]},
                {"text": "人造纤维原料车间LV2", "box": [698, 229, 168, 19]},
                {"text": "可领取", "box": [686, 248, 51, 23]},
            ]
            self.assertTrue(has_overview_room_claim_badge(ov_live, ("缝纫工具原料车间",)))
            self.assertTrue(has_overview_room_claim_badge(ov_live, ("人造纤维原料车间",)))
            self.assertFalse(has_overview_room_claim_badge(ov_live, ("动物纤维原料车间",)))

            self.assertTrue(is_prison_reward_popup_entries([{"text": "获得物品"}, {"text": "点击空白处关闭"}]))
            self.assertFalse(is_prison_reward_popup_entries([{"text": "生产"}]))
            self.assertTrue(is_warehouse_full_hint_entries([{"text": "原料仓库已满，无法领取"}]))
            self.assertFalse(is_warehouse_full_hint_entries([{"text": "缝纫工具原料车间"}]))

            self.assertEqual(
                should_predeposit_raw_workshop(489_693, 500_000, is_running=True),
                (False, "already_running"),
            )
            self.assertEqual(
                should_predeposit_raw_workshop(489_693, 500_000, is_running=False),
                (False, "balance_sufficient"),
            )
            self.assertEqual(
                should_predeposit_raw_workshop(100_000, 500_000, is_running=False),
                (True, "need_refill"),
            )
            self.assertEqual(
                should_predeposit_raw_workshop(None, 500_000, is_running=False),
                (False, "invalid_or_unknown"),
            )

            self.assertTrue(
                has_prisoner_checkin_pending_preview(
                    [{"text": "未整顿囚犯数量 6-6/ 32 整顿中囚犯数量 11+6/ 24"}]
                )
            )
            self.assertFalse(
                has_prisoner_checkin_pending_preview(
                    [{"text": "未整顿囚犯数量 4/ 32 整顿中囚犯数量 11/ 24"}]
                )
            )

        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            import agent.prison_plan_action as ppa
            class _FakeCtx:
                pass

            snap = snapshot_from_account_payload(
                {
                    "uid": "8820083699",
                    "wallet": {"coins": 58_603_804, "huashi": 7915},
                    "prison": {
                        "level": 8,
                        "prisoners_current": 11,
                        "prisoners_capacity": 24,
                        "raw_warehouse_used": 0,
                        "production_workshop_count": 2,
                        "buildings": {"raw_sewing": 2},
                    },
                }
            )
            frame_a = np.zeros((720, 1280, 3), dtype=np.uint8)
            frame_b = np.ones((720, 1280, 3), dtype=np.uint8)

            # A. 进「生产」详情页后点击左侧 (277, 307) 收取并关掉获得物品弹窗、同步仓库用量 150->340，不再误点总览放大齿轮
            with self.subTest("claim_popup_and_skip_running_predeposit"):
                taps: list[tuple[str, tuple[int, int]]] = []
                state = ppa._ExecState(
                    live_coins=58_603_804,
                    live_tickets=1800,
                    huashi_baseline=7915,
                    reserve_coins=50_000_000,
                    entry_source="ok_drawer",
                )
                claimed_flag = False
                popup_dismissed = False

                def fake_screencap(_ctx):
                    return frame_b if claimed_flag else frame_a

                def fake_tap(_ctx, name, pt):
                    nonlocal claimed_flag, popup_dismissed
                    coord = (int(pt[0]), int(pt[1]))
                    taps.append((name, coord))
                    if "RawPanelClaimIcon" in name:
                        claimed_flag = True
                    elif "RawPanelClaimDismiss" in name:
                        popup_dismissed = True
                    return True

                def fake_ocr(_ctx, _img, name, _roi, *, include_score=False):
                    if "PreBubble_" in name:
                        return [{"text": "生产", "box": [786, 301, 52, 32]}]
                    if "RawPanelClaimChk_" in name:
                        return [{"text": "可领取", "box": [238, 244, 78, 19]}]
                    if "RawPanelWhChk_" in name:
                        return [{"text": "340/400" if claimed_flag else "150/400", "score": .99}]
                    if "RawPanelWhBefore_" in name:
                        return [{"text": "原料仓库容量"}, {"text": "150/400"}]
                    if "RawPanelWhAfter_" in name:
                        return [{"text": "原料仓库容量"}, {"text": "340/400" if claimed_flag else "150/400"}]
                    if "RawPanelClaimReward_" in name:
                        return [{"text": "获得物品"}, {"text": "点击空白处关闭"}]
                    if "RawPanelClaimDismissChk_" in name:
                        return [] if popup_dismissed else [{"text": "获得物品"}]
                    if "PreBal_" in name:
                        return [{"score": 0.99, "text": "盟币存量 489693"}]
                    if "RawAct_" in name:
                        return [{"text": "终止"}, {"text": "加速"}]
                    if "RawWorkers_" in name:
                        return [{"text": "工作名单2/7"}]
                    return []

                with (
                    mock.patch.object(ppa, "is_stopping", return_value=False),
                    mock.patch.object(ppa, "_pan_and_find_room", return_value=((410, 260), "ok")),
                    mock.patch.object(ppa, "_exit_zoomed_panel_to_overview", return_value=True),
                    mock.patch.object(ppa, "safe_screencap", side_effect=fake_screencap),
                    mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                    mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr),
                    mock.patch.object(ppa, "tap_point", side_effect=fake_tap),
                ):
                    ppa._exec_predeposit_raw_workshops(_FakeCtx(), state, snap, 500_000, "T_")

                self.assertIn(("T_RawPanelClaimIcon_raw_sewing", (277, 307)), taps)
                self.assertIn(("T_RawPanelClaimDismiss_raw_sewing_Icon_0", PRISON_REWARD_DISMISS_POINT), taps)
                self.assertFalse(any("RawClaimGear" in n for n, _ in taps))
                self.assertFalse(any(coord == RAW_PREDEPOSIT_BTN_POINT for _, coord in taps))
                self.assertTrue(any(o.action_type == "raw_claim" and o.status == "executed" for o in state.executed))
                self.assertEqual(snap.prison.raw_warehouse_used, 340)
                self.assertEqual(snap.prison.raw_warehouse_cap, 400)
                self.assertFalse(any(o.action_type == "raw_predeposit" for o in state.skipped))

            # B. 无获得物品弹窗时通过生产页「可领取」消失确认收取成功，停工但存量>=50%亦不点预存
            with self.subTest("claim_direct_vanish_and_balance_sufficient"):
                taps_b: list[tuple[str, tuple[int, int]]] = []
                state_b = ppa._ExecState(
                    live_coins=58_603_804,
                    live_tickets=1800,
                    huashi_baseline=7915,
                    reserve_coins=50_000_000,
                    enabled_modules=frozenset({"raw_predeposit"}),
                )
                claimed_b = False

                def fake_tap_b(_ctx, name, pt):
                    nonlocal claimed_b
                    taps_b.append((name, (int(pt[0]), int(pt[1]))))
                    if "RawPanelClaimIcon" in name:
                        claimed_b = True
                    return True

                def fake_ocr_b(_ctx, _img, name, _roi, *, include_score=False):
                    if "PreBubble_" in name:
                        return [{"text": "生产", "box": [786, 301, 52, 32]}]
                    if "RawPanelClaimChk_" in name:
                        return [{"text": "可领取", "box": [238, 244, 78, 19]}]
                    if "RawPanelClaimAfter_" in name:
                        return [] if claimed_b else [{"text": "可领取", "box": [238, 244, 78, 19]}]
                    if "RawPanelWhChk_" in name:
                        return [{"text": "220/400" if claimed_b else "150/400", "score": .99}]
                    if "RawPanelWhBefore_" in name:
                        return [{"text": "150/400"}]
                    if "RawPanelWhAfter_" in name:
                        return [{"text": "220/400" if claimed_b else "150/400"}]
                    if "PreBal_" in name:
                        return [{"score": 0.99, "text": "489693"}]
                    if "RawAct_" in name:
                        return [{"text": "开始生产"}]
                    if "RawWorkers_" in name:
                        return [{"text": "工作名单2/7"}]
                    return []

                with (
                    mock.patch.object(ppa, "is_stopping", return_value=False),
                    mock.patch.object(ppa, "_pan_and_find_room", return_value=((410, 260), "ok")),
                    mock.patch.object(ppa, "_exit_zoomed_panel_to_overview", return_value=True),
                    mock.patch.object(ppa, "safe_screencap", side_effect=lambda _c: frame_b if claimed_b else frame_a),
                    mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                    mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_b),
                    mock.patch.object(ppa, "tap_point", side_effect=fake_tap_b),
                ):
                    ppa._exec_predeposit_raw_workshops(_FakeCtx(), state_b, snap, 500_000, "T2_")

                self.assertIn(("T2_RawPanelClaimIcon_raw_sewing", (277, 307)), taps_b)
                self.assertFalse(any(coord == RAW_PREDEPOSIT_BTN_POINT for _, coord in taps_b))
                self.assertTrue(any(o.action_type == "raw_claim" and o.status == "executed" for o in state_b.executed))

            # C. 仓库已满或点击后状态未变化时诚实记 skipped，不报假成功
            with self.subTest("claim_warehouse_full_not_fake_success"):
                taps_full: list[tuple[str, tuple[int, int]]] = []
                state_full = ppa._ExecState(
                    live_coins=58_603_804,
                    live_tickets=1800,
                    huashi_baseline=7915,
                    reserve_coins=50_000_000,
                    enabled_modules=frozenset({"raw_predeposit"}),
                )

                def fake_ocr_full(_ctx, _img, name, _roi, *, include_score=False):
                    if "PreBubble_" in name:
                        return [{"text": "生产", "box": [786, 301, 52, 32]}]
                    if "RawPanelClaimChk_" in name or "RawPanelClaimAfter_" in name:
                        return [{"text": "可领取", "box": [238, 244, 78, 19]}]
                    if "RawPanelWhBefore_" in name or "RawPanelWhAfter_" in name:
                        return [{"text": "400/400"}]
                    if "PreBal_" in name:
                        return [{"score": 0.99, "text": "489693"}]
                    if "RawAct_" in name:
                        return [{"text": "终止"}]
                    if "RawWorkers_" in name:
                        return [{"text": "工作名单2/7"}]
                    return []

                with (
                    mock.patch.object(ppa, "is_stopping", return_value=False),
                    mock.patch.object(ppa, "_pan_and_find_room", return_value=((410, 260), "ok")),
                    mock.patch.object(ppa, "_exit_zoomed_panel_to_overview", return_value=True),
                    mock.patch.object(ppa, "safe_screencap", return_value=frame_a),
                    mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                    mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_full),
                    mock.patch.object(ppa, "tap_point", side_effect=lambda _c, n, p: taps_full.append((n, (int(p[0]), int(p[1])))) or True),
                ):
                    ppa._exec_predeposit_raw_workshops(_FakeCtx(), state_full, snap, 500_000, "TFull_")

                self.assertEqual(len([o for o in state_full.executed if o.action_type == "raw_claim"]), 0)
                self.assertTrue(any(o.action_type == "raw_claim" and o.status == "skipped" and "已满" in o.detail for o in state_full.skipped))

            # C. 异地抽屉办理入住停在 6-6/32 11+6/24 预览态 -> 不报假成功、不递增 prisoners_checked_in
            with self.subTest("remote_checkin_preview_not_fake_success"):
                state_c = ppa._ExecState(
                    live_coins=58_603_804,
                    live_tickets=1800,
                    huashi_baseline=7915,
                    reserve_coins=50_000_000,
                    entry_source="ok_drawer",
                )

                def fake_ocr_c(_ctx, _img, name, _roi):
                    if "RosterBtn_" in name:
                        return [{"text": "办理囚犯入住", "box": [1074, 675, 161, 22]}]
                    if "CheckinStatus_" in name:
                        return [{"text": "未整顿囚犯数量 6/ 32"}, {"text": "整顿中囚犯数量 11/ 24"}]
                    if "CheckinPostStatus" in name:
                        return [{"text": "未整顿囚犯数量 6-6/ 32 整顿中囚犯数量 11+6/ 24"}]
                    return []

                with (
                    mock.patch.object(ppa, "is_stopping", return_value=False),
                    mock.patch.object(ppa, "_back_to_prison_overview", return_value=True),
                    mock.patch.object(ppa, "safe_screencap", return_value=frame_a),
                    mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                    mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_c),
                    mock.patch.object(ppa, "tap_point", return_value=True),
                ):
                    ppa._exec_checkin_prisoners(_FakeCtx(), state_c, snap, "Ck_")

                self.assertEqual(state_c.prisoners_checked_in, 0)
                self.assertEqual(state_c.executed, [])
                self.assertTrue(
                    any(
                        o.action_type == "prisoner_checkin"
                        and o.status == "skipped"
                        and "云岫桥基地" in o.detail
                        for o in state_c.skipped
                    )
                )

    def test_prison_fix_batch_raw_lv_warehouse_and_stage_order(self) -> None:
        from unittest import mock
        import numpy as np
        from maa_resonance.logic.planning import (
            AccountSnapshot,
            PRISON_BACK_POINT,
            PRISON_TOP_LEVEL_BADGE_POINT,
            PRISON_TOP_LEVEL_RED_DOT_ROI,
            PRISON_REWARD_DISMISS_POINT,
            PRISON_RIGHT_WING_PAN_SWIPE,
            PrisonPlanOptions,
            PrisonSnapshot,
            WAREHOUSE_MODAL_COIN_PATCH_ROI,
            WAREHOUSE_MODAL_MAX_POINT,
            WAREHOUSE_MODAL_PLUS1_POINT,
            WalletSnapshot,
            build_prison_execution_plan,
            compute_warehouse_slider_x,
            has_red_notification_dot,
            is_constructing_bubble_entries,
            parse_warehouse_modal_qty,
            plan_prison,
        )

        # 1. 纯函数：仓库滑条、1/0 数量、红点检测、施工气泡判断
        self.assertEqual(parse_warehouse_modal_qty([{"text": "1/0", "box": [616, 352, 47, 27]}]), (1, 0))
        self.assertEqual(parse_warehouse_modal_qty([{"text": "45/100"}]), (45, 100))
        self.assertEqual(compute_warehouse_slider_x(1, 100), 507)
        self.assertEqual(compute_warehouse_slider_x(100, 100), 773)
        self.assertGreater(compute_warehouse_slider_x(50, 100), 620)
        self.assertTrue(is_constructing_bubble_entries([{"text": "加速"}, {"text": "立即完成"}]))
        self.assertFalse(is_constructing_bubble_entries([{"text": "生产"}, {"text": "建设"}]))

        dark_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertFalse(has_red_notification_dot(dark_img, PRISON_TOP_LEVEL_RED_DOT_ROI))
        red_img = dark_img.copy()
        rx, ry, rw, rh = PRISON_TOP_LEVEL_RED_DOT_ROI
        red_img[ry + 6 : ry + 14, rx + 6 : rx + 14] = (20, 20, 230)
        self.assertTrue(has_red_notification_dot(red_img, PRISON_TOP_LEVEL_RED_DOT_ROI))

        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            import agent.prison_plan_action as ppa

            class _FakeCtx:
                pass

            snap = AccountSnapshot(
                uid="fix_batch_test",
                wallet=WalletSnapshot(coins=70_885_293, huashi=4_895),
                prison=PrisonSnapshot(
                    prison_level=9,
                    work_tickets=3_000,
                    prisoners_current=18,
                    prisoners_capacity=24,
                    production_workshop_count=2,
                    buildings={"research_center": 7, "power_center": 8, "raw_plant": 2, "raw_synthetic": 2},
                ),
            )
            opts = PrisonPlanOptions(reserve_coins=30_000_000)
            report = plan_prison(snap, opts)
            plan = build_prison_execution_plan(snap, report, opts)

            # 2. 下缘裁切改用上推，且识别「造纤维原料车间LV2」别名与「事项一览」右上防遮挡
            pt_occ, st_occ = ppa._find_room_in_overview_grid(
                [{"text": "2号生产车间", "box": [1048, 125, 110, 24]}],
                ("2号生产车间",),
            )
            self.assertIsNone(pt_occ)
            self.assertEqual(st_occ, "edge_clipped_right")

            swipes_raw: list[tuple[tuple[int, int], tuple[int, int]]] = []
            scan_step = {"n": 0}

            def fake_ocr_edge(_ctx, _img, name, _roi):
                if "GridCur" in name:
                    return [{"text": "造纤维原料车间LV2", "box": [692, 545, 174, 19]}]
                scan_step["n"] += 1
                return [{"text": "造纤维原料车间LV2", "box": [692, 340, 174, 19]}]

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=dark_img),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_edge),
                mock.patch.object(
                    ppa,
                    "swipe_points",
                    side_effect=lambda _c, _n, s, e, **_kw: swipes_raw.append((s, e)) or True,
                ),
            ):
                pt_raw, st_raw = ppa._pan_and_find_room(
                    _FakeCtx(),
                    "EdgeRaw_",
                    PRISON_RIGHT_WING_PAN_SWIPE,
                    ("人造纤维原料车间", "人造纤维车间", "造纤维原料车间", "造纤维车间"),
                )
            self.assertEqual(st_raw, "ok")
            self.assertIsNotNone(pt_raw)
            self.assertEqual(swipes_raw[0], ((640, 560), (640, 220)))

            # 3. 原料车间正在施工升级中（仅弹 加速/立即完成）-> 安全跳过且绝不点击加速/立即完成
            taps_const: list[tuple[str, tuple[int, int]]] = []
            state_const = ppa._ExecState(70_885_293, 3_000, 4_895, 30_000_000)
            snap_plant = snap.model_copy(
                update={"prison": snap.prison.model_copy(update={"buildings": {"raw_plant": 2}})}
            )

            def fake_ocr_const(_ctx, _img, name, _roi):
                if "PreBubble_" in name:
                    return [
                        {"text": "加速", "box": [789, 298, 46, 28]},
                        {"text": "立即完成", "box": [773, 357, 85, 26]},
                    ]
                if "Top" in name:
                    return [{"text": "整顿中心 LV9"}]
                if "Dock" in name:
                    return [{"text": "仓库"}, {"text": "订单站"}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "_pan_and_find_room", return_value=((420, 310), "ok")),
                mock.patch.object(ppa, "_is_on_prison_overview", return_value=False),
                mock.patch.object(ppa, "_unzoom_room_to_overview", return_value=True),
                mock.patch.object(ppa, "safe_screencap", return_value=dark_img),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_const),
                mock.patch.object(ppa, "tap_point", side_effect=lambda _c, n, p: taps_const.append((n, (int(p[0]), int(p[1])))) or True),
            ):
                ppa._exec_predeposit_raw_workshops(_FakeCtx(), state_const, snap_plant, 500_000, "Const_")

            self.assertFalse(any("TapPreProd" in n for n, _ in taps_const))
            self.assertTrue(any("正在施工升级中" in s.detail for s in state_const.skipped))

            # 4. LV9 顶栏红点等级奖励：无红点跳过；有红点时点击领取奖励、关获得弹窗并点左上角返回退出
            taps_no_dot: list[str] = []
            state_lv0 = ppa._ExecState(70_885_293, 3_000, 4_895, 30_000_000)
            with (
                mock.patch.object(ppa, "safe_screencap", return_value=dark_img),
                mock.patch.object(ppa, "tap_point", side_effect=lambda _c, n, _p: taps_no_dot.append(n) or True),
            ):
                ppa._exec_claim_level_rewards(_FakeCtx(), state_lv0, "NoDot_")
            self.assertEqual(taps_no_dot, [])

            taps_lv: list[tuple[str, tuple[int, int]]] = []
            lv_claimed = {"done": False}
            state_lv = ppa._ExecState(70_885_293, 3_000, 4_895, 30_000_000)

            def fake_tap_lv(_ctx, n, pt):
                taps_lv.append((n, (int(pt[0]), int(pt[1]))))
                if "TapLvClaim" in n:
                    lv_claimed["done"] = True
                return True

            def fake_ocr_lv(_ctx, _img, name, _roi):
                if "LvModalHdr" in name:
                    return [{"text": "整顿中心等级奖励", "box": [772, 47, 200, 27]}]
                if "LvClaimChk" in name:
                    return [] if lv_claimed["done"] else [{"text": "领取奖励", "box": [830, 645, 83, 24]}]
                if "LvRewardPop" in name:
                    return [{"text": "获得物品", "box": [550, 180, 120, 32]}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=red_img),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_lv),
                mock.patch.object(ppa, "tap_point", side_effect=fake_tap_lv),
                mock.patch.object(ppa, "_back_to_prison_overview", side_effect=lambda _c, n: taps_lv.append((n, PRISON_BACK_POINT)) or True),
            ):
                ppa._exec_claim_level_rewards(_FakeCtx(), state_lv, "Lv_")

            self.assertIn(("Lv_TapLvBadge", PRISON_TOP_LEVEL_BADGE_POINT), taps_lv)
            self.assertIn(("Lv_TapLvClaim_0", (872, 657)), taps_lv)
            self.assertIn(("Lv_LvRewardDismiss_0", PRISON_REWARD_DISMISS_POINT), taps_lv)
            self.assertIn(("Lv_LvRewardDone", PRISON_BACK_POINT), taps_lv)
            self.assertTrue(any(o.action_type == "level_reward_claim" for o in state_lv.executed))

            # 5. 仓库扩容批量化：剩余0次/1/0秒跳过；充足预算点「最多」一次完成；超预算强制取消
            safe_wh_img = np.zeros((720, 1280, 3), dtype=np.uint8)
            cx, cy, cw, ch = WAREHOUSE_MODAL_COIN_PATCH_ROI
            safe_wh_img[cy : cy + ch, cx : cx + cw] = 245

            # 5a. 剩余0次 + 1/0 立刻取消跳过，绝不点最多/确定
            taps_zero: list[tuple[str, tuple[int, int]]] = []
            state_zero = ppa._ExecState(70_885_293, 3_000, 4_895, 30_000_000)

            def fake_ocr_wh_zero(_ctx, _img, name, _roi, *, include_score=False):
                if "WhExecDock" in name or "BackDock" in name:
                    return [{"text": "仓库", "box": [55, 600, 40, 24]}]
                if "WhChk" in name:
                    return [
                        {"text": "原料仓库 0/400", "box": [220, 130, 160, 28]},
                        {"text": "成品仓库 0/400", "box": [640, 130, 160, 28]},
                    ]
                if "WhModalTabs" in name:
                    return [{"text": "10000", "score": .99, "box": [486, 436, 64, 25]},
                            {"text": "剩余0次", "score": .99, "box": [463, 497, 71, 25]}]
                if "WhInitQty" in name:
                    return [{"text": "1/0", "score": .99, "box": [616, 352, 47, 27]}]
                if "BackTop" in name:
                    return [{"text": "整顿中心 LV9"}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "_back_to_prison_overview", return_value=True),
                mock.patch.object(ppa, "safe_screencap", return_value=safe_wh_img),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_wh_zero),
                mock.patch.object(ppa, "tap_point", side_effect=lambda _c, n, p: taps_zero.append((n, (int(p[0]), int(p[1])))) or True),
            ):
                ppa._exec_expand_warehouses_coins_only(_FakeCtx(), state_zero, "CaseZero_")
            self.assertEqual(state_zero.live_coins, 70_885_293)
            self.assertTrue(any("WhCancelEmpty" in n for n, _ in taps_zero))
            self.assertFalse(any("WhConfirm" in n or "_WhMax_" in n for n, _ in taps_zero))

            # 5b. 剩余50次、总上限100、预算充足 -> 点「最多」一次直买 50 次
            taps_max: list[tuple[str, tuple[int, int]]] = []
            state_max = ppa._ExecState(70_885_293, 3_000, 4_895, 30_000_000, warehouse_batch_cap=10)
            max_clicked = {"原料仓库扩容": False, "成品仓库扩容": False}

            def fake_tap_wh_max(_ctx, name, pt):
                taps_max.append((name, (int(pt[0]), int(pt[1]))))
                if "_WhMax_原料仓库扩容" in name:
                    max_clicked["原料仓库扩容"] = True
                elif "_WhMax_成品仓库扩容" in name:
                    max_clicked["成品仓库扩容"] = True
                return True

            def fake_ocr_wh_max(_ctx, _img, name, _roi, *, include_score=False):
                if "WhPostBalance" in name:
                    coins = 70_385_293 if "原料仓库" in name else 69_885_293
                    return [{"text": str(coins), "score": .99, "box": [956, 23, 95, 23]},
                            {"text": "4895+", "score": .99, "box": [1191, 25, 70, 21]}]
                if "WhExecDock" in name or "BackDock" in name:
                    return [{"text": "仓库", "box": [55, 600, 40, 24]}]
                if "WhChk" in name or "WhExitWhChk" in name:
                    return [
                        {"text": "原料仓库 0/400", "box": [220, 130, 160, 28]},
                        {"text": "成品仓库 0/400", "box": [640, 130, 160, 28]},
                    ]
                if "WhModalTabs" in name or "WhReChk" in name:
                    return [{"text": "10000", "score": .99, "box": [486, 436, 64, 25]},
                            {"text": "剩余50次", "score": .99, "box": [463, 497, 71, 25]}]
                if "WhInitQty" in name:
                    return [{"text": "1/50", "score": .99}]
                if "WhPreQty_原料仓库扩容" in name:
                    return [{"text": "50/50" if max_clicked["原料仓库扩容"] else "1/50", "score": .99}]
                if "WhPreQty_成品仓库扩容" in name:
                    return [{"text": "50/50" if max_clicked["成品仓库扩容"] else "1/50", "score": .99}]
                if "BackTop" in name:
                    return [{"text": "整顿中心 LV9"}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "_back_to_prison_overview", return_value=True),
                mock.patch.object(ppa, "safe_screencap", return_value=safe_wh_img),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_wh_max),
                mock.patch.object(ppa, "tap_point", side_effect=fake_tap_wh_max),
            ):
                ppa._exec_expand_warehouses_coins_only(_FakeCtx(), state_max, "CaseMax_")
            self.assertEqual([pt for n, pt in taps_max if "_WhMax_" in n], [WAREHOUSE_MODAL_MAX_POINT, WAREHOUSE_MODAL_MAX_POINT])
            self.assertFalse(any(pt == WAREHOUSE_MODAL_PLUS1_POINT for _, pt in taps_max))
            self.assertEqual(state_max.live_coins, 70_885_293 - 1_000_000)

            # 5c. 滑块超预算（剩余100次、预算允许25次，假装滑到50/100）-> 必须强制取消绝不点确定
            taps_over: list[str] = []
            state_over = ppa._ExecState(30_250_000, 3_000, 4_895, 30_000_000, warehouse_batch_cap=10)

            def fake_ocr_wh_over(_ctx, _img, name, _roi, *, include_score=False):
                if "WhExecDock" in name or "BackDock" in name:
                    return [{"text": "仓库", "box": [55, 600, 40, 24]}]
                if "WhChk" in name or "WhExitWhChk" in name:
                    return [
                        {"text": "原料仓库 0/400", "box": [220, 130, 160, 28]},
                        {"text": "成品仓库 0/400", "box": [640, 130, 160, 28]},
                    ]
                if "WhModalTabs" in name or "WhReChk" in name:
                    return [{"text": "10000", "score": .99, "box": [486, 436, 64, 25]},
                            {"text": "剩余100次", "score": .99, "box": [463, 497, 71, 25]}]
                if "WhInitQty" in name:
                    return [{"text": "1/100", "score": .99}]
                if "WhSlidQty" in name or "WhPreQty" in name:
                    return [{"text": "50/100", "score": .99}]
                if "BackTop" in name:
                    return [{"text": "整顿中心 LV9"}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "_back_to_prison_overview", return_value=True),
                mock.patch.object(ppa, "safe_screencap", return_value=safe_wh_img),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "swipe_points", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_wh_over),
                mock.patch.object(ppa, "tap_point", side_effect=lambda _c, n, _p: taps_over.append(n) or True),
            ):
                ppa._exec_expand_warehouses_coins_only(_FakeCtx(), state_over, "CaseOver_")
            self.assertEqual(state_over.live_coins, 30_250_000)
            self.assertFalse(any("WhConfirm" in n for n in taps_over))
            self.assertTrue(any("WhCancelOverBudget" in n for n in taps_over))

            # 6. 全流程阶段执行顺序：领奖 -> 入住 -> 财务 -> 扩仓 -> 原料 -> 升级 -> 兑换 -> 生产 -> 交单
            order_trace: list[str] = []
            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "_ensure_on_prison_overview", return_value=True),
                mock.patch.object(ppa, "_exec_claim_todo_tasks", side_effect=lambda *a: order_trace.append("todo")),
                mock.patch.object(ppa, "_exec_checkin_prisoners", side_effect=lambda *a: order_trace.append("checkin")),
                mock.patch.object(ppa, "_exec_ensure_finance_auto_refill", side_effect=lambda *a: order_trace.append("fin")),
                mock.patch.object(ppa, "_exec_expand_warehouses_coins_only", side_effect=lambda *a: order_trace.append("wh")),
                mock.patch.object(ppa, "_exec_predeposit_raw_workshops", side_effect=lambda *a: order_trace.append("raw")),
                mock.patch.object(ppa, "_exec_upgrade_core_buildings", side_effect=lambda *a: order_trace.append("bld")),
                mock.patch.object(ppa, "_exec_exchange_rush_recipes", side_effect=lambda *a: order_trace.append("shop")),
                mock.patch.object(ppa, "_exec_start_workshop_production", side_effect=lambda *a: order_trace.append("prod")),
                mock.patch.object(ppa, "_exec_deliver_orders", side_effect=lambda *a: order_trace.append("ord")),
            ):
                ppa._execute_safe_auto_actions(
                    _FakeCtx(),
                    snapshot=snap,
                    prison_report=report,
                    execution_plan=plan,
                    auto_scope="full_safe",
                    prefix="OrdSeq_",
                )
            self.assertEqual(order_trace, ["todo", "checkin", "fin", "wh", "raw", "bld", "shop", "prod", "ord"])

    def test_prison_lag_redundancy_and_page_identity_guards(self) -> None:
        from unittest import mock
        import numpy as np
        from maa_resonance.logic.planning import (
            AccountSnapshot,
            PRISON_REWARD_DISMISS_POINT,
            PROD_READY_MAT_ROW_ROI,
            PrisonSnapshot,
            RAW_PREDEPOSIT_BTN_POINT,
            RAW_PROD_PICKER_CARD_CENTERS,
            WalletSnapshot,
            is_prison_reward_popup_entries,
            is_prisoner_picker_entries,
            is_raw_prod_detail_entries,
            parse_production_ready_panel,
        )

        # 1. 「制作完成」弹窗判定 + 20:43:29.711 白字充足误识 'Q' 防误杀
        self.assertTrue(is_prison_reward_popup_entries([{"text": "制作完成"}]))
        white_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        mx, my, mw, mh = PROD_READY_MAT_ROW_ROI
        white_img[my + 4 : my + 16, mx + 12 : mx + 36] = (235, 235, 235)
        q_entries = [
            {"text": "2小时", "box": [789, 654, 89, 32]},
            {"text": "Q", "box": [801, 624, 16, 7]},
            {"text": "所需材料", "box": [921, 525, 70, 23]},
            {"text": "确定", "box": [1156, 655, 54, 35]},
            {"text": "24", "box": [1160, 563, 50, 49]},
        ]
        self.assertTrue(parse_production_ready_panel(q_entries, image=white_img)["materials_sufficient"])
        red_img = white_img.copy()
        red_img[my + 6 : my + 16, mx + 15 : mx + 30] = (25, 25, 230)
        self.assertFalse(parse_production_ready_panel(q_entries, image=red_img)["materials_sufficient"])

        # 2. 严格页面身份校验：禁止总览当原料页、禁止原料生产页当选人页
        self.assertFalse(
            is_raw_prod_detail_entries(
                [{"text": "仓库"}, {"text": "订单站"}, {"text": "生活技能"}, {"text": "兑换商店"}],
                [{"text": "700"}],
                [],
            )
        )
        self.assertTrue(is_raw_prod_detail_entries([{"text": "开始生产"}], [{"text": "工作名单0/6"}], []))
        self.assertFalse(
            is_prisoner_picker_entries(
                [{"text": "482074"}],
                [{"text": "铁盟币存量"}, {"text": "额外生产率"}, {"text": "2%"}],
            )
        )
        self.assertTrue(
            is_prisoner_picker_entries(
                [{"text": "车间囚犯数量5/6"}],
                [{"text": "刑期 26天"}, {"text": "000009"}],
            )
        )

        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            import agent.prison_plan_action as ppa

            class _FakeCtx:
                pass

            snap = AccountSnapshot(
                uid="lag_guard_test",
                wallet=WalletSnapshot(coins=70_625_293, huashi=4_895),
                prison=PrisonSnapshot(
                    prison_level=9,
                    prisoners_current=18,
                    prisoners_capacity=24,
                    production_workshop_count=2,
                    buildings={"raw_sewing": 2},
                ),
            )

            # 3. TapPreProd 卡顿时，PreBal 仅凭总览 '4' 不得放行；应自动重试 TapPreProd 并成功进页
            with self.subTest("retry_raw_detail_when_overview_lag"):
                entered_detail = {"ok": False}
                taps: list[tuple[str, tuple[int, int]]] = []
                state = ppa._ExecState(70_625_293, 3_000, 4_895, 50_000_000, raw_worker_mode="raw_priority")

                def fake_tap(_ctx, name, pt):
                    taps.append((name, (int(pt[0]), int(pt[1]))))
                    if "TapPreProdRetry" in name:
                        entered_detail["ok"] = True
                    return True

                def fake_ocr(_ctx, _img, name, _roi, *, include_score=False):
                    if "PreBubble" in name:
                        return [{"text": "生产", "box": [786, 300, 52, 34]}]
                    if not entered_detail["ok"]:
                        if "PreBal_" in name:
                            return [{"score": 0.99, "text": "4", "box": [119, 414, 45, 23]}]
                        if "RawAct_" in name:
                            return [{"text": "仓库"}, {"text": "订单站"}, {"text": "生活技能"}]
                        return []
                    if "PreBal_" in name:
                        return [{"score": 0.99, "text": "482074"}]
                    if "RawAct_" in name:
                        return [{"text": "终止"}, {"text": "加速"}]
                    if "RawWorkers_" in name:
                        return [{"text": "工作名单4/7"}]
                    return []

                with (
                    mock.patch.object(ppa, "is_stopping", return_value=False),
                    mock.patch.object(ppa, "_pan_and_find_room", return_value=((437, 272), "ok")),
                    mock.patch.object(ppa, "_exit_zoomed_panel_to_overview", return_value=True),
                    mock.patch.object(ppa, "safe_screencap", return_value=white_img),
                    mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                    mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr),
                    mock.patch.object(ppa, "tap_point", side_effect=fake_tap),
                ):
                    ppa._exec_predeposit_raw_workshops(_FakeCtx(), state, snap, 500_000, "LagDet_")

                self.assertTrue(any("TapPreProdRetry_raw_sewing" in n for n, _ in taps))
                self.assertFalse(any(coord == RAW_PREDEPOSIT_BTN_POINT for _, coord in taps))

            # 4. RawSelPrisoner 被「制作完成」或卡顿吞没停留在生产页时，严禁盲点卡片中心
            with self.subTest("abort_picker_when_still_on_raw_detail"):
                taps2: list[tuple[str, tuple[int, int]]] = []
                state2 = ppa._ExecState(70_625_293, 3_000, 4_895, 50_000_000, raw_worker_mode="raw_priority")

                def fake_ocr2(_ctx, _img, name, _roi, *, include_score=False):
                    if "PreBubble_" in name:
                        return [{"text": "生产", "box": [786, 300, 52, 34]}]
                    if "PreBal_" in name:
                        return [{"score": 0.99, "text": "482074"}]
                    if "RawAct_" in name:
                        return [{"text": "开始生产"}]
                    if "RawWorkers_" in name:
                        return [{"text": "0/7"}]
                    if "RawPickPopChk_" in name:
                        return [{"text": "制作完成"}]
                    if "RawPickGrid_" in name:
                        return [{"text": "铁盟币存量"}, {"text": "额外生产率"}, {"text": "2%"}]
                    if "RawPickCnt_" in name:
                        return [{"text": "482074"}]
                    return []

                with (
                    mock.patch.object(ppa, "is_stopping", return_value=False),
                    mock.patch.object(ppa, "_pan_and_find_room", return_value=((437, 272), "ok")),
                    mock.patch.object(ppa, "_exit_zoomed_panel_to_overview", return_value=True),
                    mock.patch.object(ppa, "safe_screencap", return_value=white_img),
                    mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                    mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr2),
                    mock.patch.object(ppa, "tap_point", side_effect=lambda _c, n, p: taps2.append((n, (int(p[0]), int(p[1])))) or True),
                ):
                    ppa._exec_predeposit_raw_workshops(_FakeCtx(), state2, snap, 500_000, "NoBlindPick_")

                self.assertTrue(any("RawPickDismissPop_raw_sewing" in n for n, _ in taps2))
                self.assertTrue(any("RawSelPrisonerRetry_raw_sewing" in n for n, _ in taps2))
                self.assertFalse(any(coord in RAW_PROD_PICKER_CARD_CENTERS for _, coord in taps2))
                self.assertTrue(any("中止选人防止空点" in s.detail for s in state2.skipped))

    def test_workshop_claim_all_pagination_and_exit_guards(self) -> None:
        from unittest import mock
        import numpy as np
        from maa_resonance.logic.planning import (
            AccountSnapshot,
            PRISONER_PICKER_FILTER_BTN_POINT,
            PRISONER_PICKER_FILTER_CONFIRM_POINT,
            PRISONER_PICKER_FILTER_SPEC_ALL_POINT,
            PRISONER_PICKER_FILTER_SPEC_CUT_POINT,
            PRISONER_PICKER_FILTER_SPEC_WEAVE_POINT,
            PRISONER_PICKER_SCROLL_DOWN_SWIPE,
            PrisonPlanOptions,
            PrisonSnapshot,
            RAW_PROD_PICKER_CONFIRM_POINT,
            RAW_PROD_PICKER_QUICK_BTN_POINT,
            WalletSnapshot,
            build_prison_execution_plan,
            find_idle_prisoner_card_points,
            find_workshop_claim_all_point,
            has_workshop_accelerate_all,
            has_workshop_leader_set,
            is_prison_reward_popup_entries,
            plan_prison,
        )

        # 1. 纯函数断言：全部领取 / 全部加速 / 实机顶栏组长 / 触碰空白 / 翻页选人
        self.assertEqual(
            find_workshop_claim_all_point([{"text": "全部领取", "box": [1168, 673, 75, 19]}]),
            (1206, 634),
        )
        self.assertIsNone(find_workshop_claim_all_point([{"text": "车间编辑"}, {"text": "生产"}]))
        self.assertTrue(has_workshop_accelerate_all([{"text": "全部加速", "box": [1185, 668, 84, 29]}]))
        self.assertFalse(has_workshop_accelerate_all([{"text": "全部领取"}]))
        self.assertTrue(
            has_workshop_leader_set([{"text": "安全主管", "box": [852, 21, 76, 22]}, {"text": "生产违规事件下降5%"}])
        )
        self.assertFalse(has_workshop_leader_set([{"text": "车间组长"}, {"text": "未设置"}]))
        self.assertFalse(has_workshop_leader_set([{"text": "车间组长"}]))
        self.assertTrue(is_prison_reward_popup_entries([{"text": "触碰空白区域退出"}]))

        scrolled_picked = find_idle_prisoner_card_points(
            [
                # 顶部半截裁切行 (cy < 195) 必须跳过
                {"text": "1% 刑期 4天", "box": [70, 120, 90, 25]},
                # 中行 col=0 忙碌，col=1 空闲
                {"text": "7% 生产中", "box": [70, 275, 90, 25]},
                {"text": "6% 刑期 8天", "box": [280, 275, 90, 25]},
                # 底行 col=0 忙碌，col=2 和 col=3 空闲
                {"text": "5% 生产中", "box": [70, 495, 90, 25]},
                {"text": "4% 刑期 9天 织造", "box": [480, 495, 110, 25]},
                {"text": "3% 刑期 5天", "box": [690, 495, 100, 25]},
            ],
            max_pick=2,
            allow_scrolled_layout=True,
        )
        self.assertEqual(scrolled_picked, [(534, 515), (742, 515)])

        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            import agent.prison_plan_action as ppa

            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            snap = AccountSnapshot(
                uid="ws_guard_test",
                wallet=WalletSnapshot(coins=60_000_000, huashi=4_895),
                prison=PrisonSnapshot(
                    prison_level=11,
                    work_tickets=5_000,
                    prisoners_current=18,
                    production_workshop_count=1,
                    buildings={"research_center": 4, "power_center": 6},
                ),
            )
            opts = PrisonPlanOptions(reserve_coins=30_000_000)
            report = plan_prison(snap, opts)
            plan = build_prison_execution_plan(snap, report, opts)

            class _FakeCtx:
                pass

            # 2. 场景 A：存在「全部领取」-> 先领成品、关「制作完成」，刷新右移后的「生产」坐标 (1227, 634)
            claimed = {"done": False}
            taps_a: list[tuple[str, tuple[int, int]]] = []
            state_a = ppa._ExecState(60_000_000, 5_000, 4_895, 30_000_000, prisoners_checked_in=0)

            def fake_tap_a(_ctx, name, pt):
                coord = (int(pt[0]), int(pt[1]))
                taps_a.append((name, coord))
                if "TapWsClaimAll" in name:
                    claimed["done"] = True
                return True

            def fake_ocr_a(_ctx, _img, name, _roi, *, include_score=False):
                if "GridCur" in name:
                    return [{"text": "1号生产车间", "box": [849, 223, 101, 23]}]
                if "WsClaimPop0" in name:
                    return [{"text": "制作完成", "box": [592, 183, 166, 50]}, {"text": "触碰空白区域退出", "box": [602, 672, 107, 19]}]
                if "WsClaimPop" in name:
                    return []
                if "WsInterior" in name:
                    if not claimed["done"]:
                        return [
                            {"text": "车间编辑", "box": [960, 673, 74, 21]},
                            {"text": "生产", "box": [1067, 671, 45, 24]},
                            {"text": "全部领取", "box": [1168, 673, 75, 19]},
                        ]
                    return [
                        {"text": "车间编辑", "box": [1100, 665, 80, 34]},
                        {"text": "生产", "box": [1202, 665, 50, 34]},
                    ]
                if "WsLeaderTop" in name:
                    return [{"text": "安全主管"}, {"text": "生产违规事件下降5%"}]
                if "ProdEmpty_" in name or "ProdAfterChk" in name:
                    return production_receipt(name)
                if "ProdSel_" in name:
                    return [{"text": "一键取消", "box": [1137, 482, 94, 24]}]
                if "ProdCards_" in name:
                    return [{"text": "牛仔布织造法", "box": [193, 665, 99, 19]}]
                if "ReadyPanel_" in name or "DurChk_8_" in name:
                    return [{"text": "确定", "box": [1150, 660, 64, 28]}, {"text": "100/80", "box": [900, 580, 60, 22]}]
                if "BackTop" in name:
                    return [{"text": "整顿中心 LV11"}]
                if "BackDock" in name:
                    return [{"text": "仓库"}, {"text": "订单站"}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_a),
                mock.patch.object(ppa, "tap_point", side_effect=fake_tap_a),
            ):
                ppa._exec_start_workshop_production(_FakeCtx(), state_a, snap, plan, "ClaimA_")

            self.assertIn(("ClaimA_TapWsClaimAll_1号生产车间", (1206, 634)), taps_a)
            self.assertIn(("ClaimA_TapProd_1号生产车间", (1227, 634)), taps_a)
            self.assertFalse(any("TapWsEdit" in n for n, _ in taps_a))
            self.assertEqual([e.action_type for e in state_a.executed], ["ws_claim_finished", "produce_good"])

            # 3. 场景 B：快速编队改走「筛选(剪裁) -> 一键选中」直接满员 2/4 -> 4/4，首次 QtConfirm 被吞后重按恢复
            qt_state = {"picked": 2, "confirm_clicks": 0, "in_qt": True}
            taps_b: list[tuple[str, tuple[int, int]]] = []
            swipes_b: list[tuple[tuple[int, int], tuple[int, int]]] = []
            state_b = ppa._ExecState(60_000_000, 5_000, 4_895, 30_000_000, prisoners_checked_in=1)

            def fake_tap_b(_ctx, name, pt):
                coord = (int(pt[0]), int(pt[1]))
                taps_b.append((name, coord))
                if "QuickSpecTap" in name:
                    qt_state["picked"] = 4
                if "QtConfirm" in name:
                    qt_state["confirm_clicks"] += 1
                    if qt_state["confirm_clicks"] >= 2:
                        qt_state["in_qt"] = False
                return True

            def fake_swipe_b(_ctx, _name, p0, p1, **_kw):
                swipes_b.append((tuple(p0), tuple(p1)))
                return True

            def fake_ocr_b(_ctx, _img, name, _roi, *, include_score=False):
                if "GridCur" in name:
                    return [{"text": "1号生产车间", "box": [849, 223, 101, 23]}]
                if "WsInteriorEditExitChk" in name:
                    return []
                if "WsInterior" in name:
                    return [{"text": "车间编辑", "box": [1100, 665, 80, 34]}, {"text": "生产", "box": [1202, 665, 50, 34]}]
                if "WsLeaderTop" in name or "WsEditLeaderChk" in name:
                    return [{"text": "安全主管"}, {"text": "生产违规事件下降5%"}]
                if "WsEditChk" in name:
                    return [] if (qt_state["in_qt"] and "TapQuickTeam" in [n.split("_")[1] for n, _ in taps_b]) else [
                        {"text": "快速编队", "box": [80, 480, 80, 28]}
                    ]
                if "QtCnt" in name or "QuickSpecCnt" in name:
                    return [{"text": f"车间囚犯数量{qt_state['picked']}/4", "box": [34, 659, 178, 21]}]
                if "FltSpec_Modal" in name:
                    return [
                        {"text": "全部", "box": [330, 170, 62, 30]},
                        {"text": "特长", "box": [190, 368, 52, 28]},
                        {"text": "全部", "box": [330, 368, 62, 28]},
                        {"text": "剪裁", "box": [491, 368, 62, 28]},
                        {"text": "织造", "box": [654, 368, 62, 28]},
                        {"text": "全部", "box": [330, 442, 62, 28]},
                        {"text": "确认", "box": [922, 547, 62, 28]},
                    ]
                if "QuickSpecBtn" in name:
                    return [{"text": "一键选中", "box": [870, 654, 124, 36]}]
                if "ProdEmpty_" in name or "ProdAfterChk" in name:
                    return production_receipt(name)
                if "ProdSel_" in name:
                    return [{"text": "一键取消", "box": [1137, 482, 94, 24]}]
                if "ProdCards_" in name:
                    return [{"text": "牛仔布织造法", "box": [193, 665, 99, 19]}]
                if "ReadyPanel_" in name or "DurChk_8_" in name:
                    return [{"text": "确定", "box": [1150, 660, 64, 28]}, {"text": "100/80", "box": [900, 580, 60, 22]}]
                if "BackTop" in name:
                    return [{"text": "整顿中心 LV11"}]
                if "BackDock" in name:
                    return [{"text": "仓库"}, {"text": "订单站"}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_b),
                mock.patch.object(ppa, "tap_point", side_effect=fake_tap_b),
                mock.patch.object(ppa, "swipe_points", side_effect=fake_swipe_b),
            ):
                ppa._exec_start_workshop_production(_FakeCtx(), state_b, snap, plan, "QtPage_")

            self.assertNotIn(PRISONER_PICKER_SCROLL_DOWN_SWIPE, swipes_b)
            self.assertIn(("QtPage_Qt_1号生产车间_FltSpec_Open", PRISONER_PICKER_FILTER_BTN_POINT), taps_b)
            self.assertIn(("QtPage_Qt_1号生产车间_FltSpec_SpecAll", PRISONER_PICKER_FILTER_SPEC_ALL_POINT), taps_b)
            self.assertIn(("QtPage_Qt_1号生产车间_FltSpec_SpecTarget", PRISONER_PICKER_FILTER_SPEC_CUT_POINT), taps_b)
            self.assertIn(("QtPage_Qt_1号生产车间_FltSpec_Confirm", PRISONER_PICKER_FILTER_CONFIRM_POINT), taps_b)
            self.assertIn(("QtPage_Qt_1号生产车间_QuickSpecTap", RAW_PROD_PICKER_QUICK_BTN_POINT), taps_b)
            self.assertFalse(any("FltAll_" in n for n, _ in taps_b))
            self.assertIn(("QtPage_QtConfirm_1号生产车间", RAW_PROD_PICKER_CONFIRM_POINT), taps_b)
            self.assertIn(("QtPage_QtConfirmRetry_1号生产车间", RAW_PROD_PICKER_CONFIRM_POINT), taps_b)
            self.assertEqual([e.action_type for e in state_b.executed], ["ws_assign_workers", "produce_good"])

            # 4. 场景 C：WsEditBack 卡在车间编辑无法返回 3D 内景 -> 绝不点 TapProd
            taps_c: list[str] = []
            state_c = ppa._ExecState(60_000_000, 5_000, 4_895, 30_000_000, prisoners_checked_in=0)

            def fake_ocr_c(_ctx, _img, name, _roi, *, include_score=False):
                if "GridCur" in name:
                    return [{"text": "1号生产车间", "box": [849, 223, 101, 23]}]
                if "WsInteriorEditExitChk" in name:
                    return [{"text": "快速编队", "box": [80, 480, 80, 28]}]
                if "WsInterior" in name:
                    return [{"text": "车间编辑", "box": [1100, 665, 80, 34]}, {"text": "生产", "box": [1202, 665, 50, 34]}]
                if "WsLeaderTop" in name or "WsEditLeaderChk" in name:
                    return [{"text": "车间组长"}, {"text": "未设置"}]
                if "WsEditChk" in name:
                    return [{"text": "快速编队", "box": [80, 480, 80, 28]}]
                if "QtCnt" in name:
                    return [{"text": "囚犯 1/6", "box": [40, 660, 80, 26]}]
                if "BackTop" in name:
                    return [{"text": "整顿中心 LV11"}]
                if "BackDock" in name:
                    return [{"text": "仓库"}, {"text": "订单站"}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_c),
                mock.patch.object(ppa, "tap_point", side_effect=lambda _c, nm, _p: taps_c.append(nm) or True),
            ):
                ppa._exec_start_workshop_production(_FakeCtx(), state_c, snap, plan, "StuckEd_")

            self.assertFalse(any("TapProd" in n for n in taps_c))
            self.assertTrue(any("退出车间编辑后未确认返回车间界面" in s.detail for s in state_c.skipped))

            # 5. 场景 D：「全部加速」在场且车间编辑点不开 -> 不触发 TapWsEditRetry
            taps_d: list[str] = []
            state_d = ppa._ExecState(60_000_000, 5_000, 4_895, 30_000_000, prisoners_checked_in=1)

            def fake_ocr_d(_ctx, _img, name, _roi, *, include_score=False):
                if "GridCur" in name:
                    return [{"text": "1号生产车间", "box": [849, 223, 101, 23]}]
                if "WsInterior" in name:
                    return [
                        {"text": "车间编辑", "box": [998, 668, 84, 29]},
                        {"text": "生产", "box": [1106, 665, 56, 34]},
                        {"text": "全部加速", "box": [1185, 668, 84, 29]},
                    ]
                if "WsLeaderTop" in name:
                    return [{"text": "安全主管"}, {"text": "生产违规事件下降5%"}]
                if "BackTop" in name:
                    return [{"text": "整顿中心 LV11"}]
                if "BackDock" in name:
                    return [{"text": "仓库"}, {"text": "订单站"}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_d),
                mock.patch.object(ppa, "tap_point", side_effect=lambda _c, nm, _p: taps_d.append(nm) or True),
            ):
                ppa._exec_start_workshop_production(_FakeCtx(), state_d, snap, plan, "AccelEd_")

            self.assertIn("AccelEd_TapWsEdit_1号生产车间", taps_d)
            self.assertFalse(any("TapWsEditRetry" in n for n in taps_d))

            # 6. 场景 E：组长已设且无新入住，但「车间编辑」按钮右上角带空位红点 -> 仍进入快速编队
            dot_frame = frame.copy()
            dot_frame[588:612, 1152:1174] = (30, 30, 230)
            taps_e: list[str] = []
            state_e = ppa._ExecState(60_000_000, 5_000, 4_895, 30_000_000, prisoners_checked_in=0)

            def fake_ocr_e(_ctx, _img, name, _roi, *, include_score=False):
                if "GridCur" in name:
                    return [{"text": "1号生产车间", "box": [849, 223, 101, 23]}]
                if "WsInterior" in name and "EditExitChk" not in name:
                    return [{"text": "车间编辑", "box": [1100, 665, 80, 34]}, {"text": "生产", "box": [1202, 665, 50, 34]}]
                if "WsLeaderTop" in name or "WsEditLeaderChk" in name:
                    return [{"text": "安全主管"}, {"text": "生产违规事件下降5%"}]
                if "WsEditChk" in name:
                    return [{"text": "快速编队", "box": [80, 480, 80, 28]}]
                if "QtCnt" in name:
                    return [{"text": "囚犯 2/6", "box": [40, 660, 80, 26]}]
                return fake_ocr_a(_ctx, _img, name, _roi)

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=dot_frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_e),
                mock.patch.object(ppa, "tap_point", side_effect=lambda _c, nm, _p: taps_e.append(nm) or True),
            ):
                ppa._exec_start_workshop_production(_FakeCtx(), state_e, snap, plan, "DotEd_")

            self.assertIn("DotEd_TapWsEdit_1号生产车间", taps_e)
            self.assertIn("DotEd_TapQuickTeam_1号生产车间", taps_e)

            # 7. 场景 F：_pan_and_find_room 从底翼搜索上翼房间时，首滑未命中须继续第二次纵向拖拽（不被去重删掉）
            pan_swipes_f: list[tuple[tuple[int, int], tuple[int, int]]] = []

            def fake_swipe_f(_ctx, _name, p0, p1, **_kw):
                pan_swipes_f.append((tuple(p0), tuple(p1)))
                return True

            def fake_ocr_f(_ctx, _img, name, _roi, *, include_score=False):
                if "GridCur" in name:
                    return [{"text": "原料仓库 LV1", "box": [300, 350, 120, 24]}]
                if name.endswith("Grid"):
                    return [{"text": "医务室 LV2", "box": [300, 250, 120, 24]}]
                if "GridRec1" in name:
                    return [{"text": "2号生产车间", "box": [849, 150, 101, 23]}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr_f),
                mock.patch.object(ppa, "swipe_points", side_effect=fake_swipe_f),
            ):
                found_pt, found_status = ppa._pan_and_find_room(
                    _FakeCtx(),
                    "PanUp2_",
                    ppa.PRISON_UPPER_WING_PAN_SWIPE,
                    ("2号生产车间",),
                )

            self.assertIsNotNone(found_pt)
            self.assertEqual(found_status, "ok")
            self.assertEqual(pan_swipes_f, [((640, 220), (640, 560)), ((640, 190), (640, 570))])

    def test_workshop_event_dorm_heal_and_infirmary_care(self) -> None:
        from unittest import mock
        import numpy as np
        from maa_resonance.logic.planning import (
            AccountSnapshot,
            DORM_HEAL_ALL_FALLBACK,
            INFIRMARY_REPORT_DISMISS_POINT,
            PrisonPlanOptions,
            PrisonSnapshot,
            ROOM_BUBBLE_TOP_FALLBACK,
            WalletSnapshot,
            build_prison_execution_plan,
            find_dorm_heal_all_point,
            find_infirmary_enter_bubble_point,
            find_workshop_event_or_heal_button,
            is_dorm_interior_entries,
            is_infirmary_interior_entries,
            is_infirmary_report_modal_entries,
            plan_prison,
        )

        # 1. 6 个新纯函数正/负样本
        self.assertEqual(
            find_workshop_event_or_heal_button([{"text": "事件处理", "box": [315, 672, 65, 22]}]),
            ((348, 635), "event"),
        )
        self.assertEqual(
            find_workshop_event_or_heal_button([{"text": "救治", "box": [325, 670, 44, 22]}]),
            ((347, 633), "heal"),
        )
        self.assertEqual(
            find_workshop_event_or_heal_button([{"text": "医疗处理", "box": [311, 674, 74, 19]}]),
            ((348, 636), "heal"),
        )
        self.assertEqual(find_workshop_event_or_heal_button([{"text": "订单记录", "box": [220, 674, 65, 18]}]), (None, "none"))

        self.assertEqual(
            find_dorm_heal_all_point([{"text": "全部治疗", "box": [1110, 644, 80, 24]}]),
            (1150, 656),
        )
        self.assertEqual(find_dorm_heal_all_point([{"text": "治疗"}]), DORM_HEAL_ALL_FALLBACK)
        self.assertIsNone(find_dorm_heal_all_point([{"text": "宿舍导航"}]))

        self.assertTrue(is_dorm_interior_entries([{"text": "1号整顿宿舍"}, {"text": "已解锁床位36/36"}], []))
        self.assertTrue(is_dorm_interior_entries([], [{"text": "宿舍导航"}]))
        self.assertFalse(is_dorm_interior_entries([{"text": "整顿中心 LV11"}], [{"text": "仓库"}, {"text": "订单站"}]))

        self.assertTrue(is_infirmary_report_modal_entries([{"text": "医务室情况报告"}, {"text": "诊断病情"}]))
        self.assertTrue(is_infirmary_report_modal_entries([{"text": "报告完毕"}]))
        self.assertFalse(is_infirmary_report_modal_entries([{"text": "等待治疗队列"}]))

        self.assertTrue(is_infirmary_interior_entries([{"text": "医务室LV2"}, {"text": "保健室"}, {"text": "等待治疗队列"}]))
        self.assertFalse(is_infirmary_interior_entries([{"text": "整顿中心 LV11"}, {"text": "医务室LV2"}]))

        self.assertEqual(
            find_infirmary_enter_bubble_point([{"text": "进入", "box": [768, 305, 48, 28]}, {"text": "建设", "box": [768, 370, 48, 28]}]),
            (792, 319),
        )
        self.assertEqual(find_infirmary_enter_bubble_point([{"text": "建设", "box": [768, 370, 48, 28]}]), ROOM_BUBBLE_TOP_FALLBACK)
        self.assertIsNone(find_infirmary_enter_bubble_point([{"text": "加速", "box": [768, 340, 48, 28]}]))

        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            import agent.prison_plan_action as ppa

            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            snap = AccountSnapshot(
                uid="care_flow_test",
                wallet=WalletSnapshot(coins=60_000_000, huashi=4_895),
                prison=PrisonSnapshot(
                    prison_level=11,
                    work_tickets=5_000,
                    prisoners_current=18,
                    dorm_count=1,
                    production_workshop_count=1,
                    buildings={"research_center": 4, "power_center": 6, "infirmary": 2},
                ),
            )
            opts = PrisonPlanOptions(reserve_coins=30_000_000)
            report = plan_prison(snap, opts)
            plan = build_prison_execution_plan(snap, report, opts)
            state = ppa._ExecState(60_000_000, 5_000, 4_895, 30_000_000, prisoners_checked_in=0)

            flow = {
                "event_done": False,
                "claimed": False,
                "dorm_healed": False,
                "inf_bubble_entered": False,
                "inf_report_closed": False,
            }
            taps: list[tuple[str, tuple[int, int]]] = []

            class _FakeCtx:
                pass

            def fake_tap(_ctx, name, pt):
                coord = (int(pt[0]), int(pt[1]))
                taps.append((name, coord))
                if "TapWsEvent" in name:
                    flow["event_done"] = True
                elif "TapWsClaimAll" in name:
                    flow["claimed"] = True
                elif "TapDormHeal" in name:
                    flow["dorm_healed"] = True
                elif "TapInfirmaryBubble" in name:
                    flow["inf_bubble_entered"] = True
                elif "InfReportDismiss" in name:
                    flow["inf_report_closed"] = True
                return True

            def fake_ocr(_ctx, _img, name, _roi, *, include_score=False):
                if "GridCur" in name:
                    if name.startswith("Care_Ws_"):
                        return [{"text": "1号生产车间", "box": [849, 223, 101, 23]}]
                    if name.startswith("Care_Dorm_"):
                        return [{"text": "1号整顿宿舍", "box": [220, 220, 110, 24]}]
                    if name.startswith("Care_Infirmary"):
                        return [{"text": "医务室LV2", "box": [220, 480, 95, 22]}]
                if "WsEvent_" in name:
                    return [] if flow["event_done"] else [{"text": "事件处理", "box": [315, 672, 65, 22]}]
                if "WsClaimPop0" in name:
                    return [{"text": "制作完成", "box": [592, 183, 166, 50]}, {"text": "触碰空白区域退出", "box": [602, 672, 107, 19]}]
                if "WsInterior" in name:
                    if not flow["claimed"]:
                        return [
                            {"text": "车间编辑", "box": [960, 673, 74, 21]},
                            {"text": "生产", "box": [1067, 671, 45, 24]},
                            {"text": "全部领取", "box": [1168, 673, 75, 19]},
                        ]
                    return [{"text": "车间编辑", "box": [1100, 665, 80, 34]}, {"text": "生产", "box": [1202, 665, 50, 34]}]
                if "WsLeaderTop" in name:
                    return [{"text": "安全主管"}, {"text": "生产违规事件下降5%"}]
                if "ProdEmpty_" in name or "ProdAfterChk" in name:
                    return production_receipt(name)
                if "ProdSel_" in name:
                    return [{"text": "一键取消", "box": [1137, 482, 94, 24]}]
                if "ProdCards_" in name:
                    return [{"text": "牛仔布织造法", "box": [193, 665, 99, 19]}]
                if "ReadyPanel_" in name or "DurChk_8_" in name:
                    return [{"text": "确定", "box": [1150, 660, 64, 28]}, {"text": "100/80", "box": [900, 580, 60, 22]}]
                if "DormTop" in name:
                    return [{"text": "1号整顿宿舍"}, {"text": "已解锁床位36/36"}]
                if "DormHeal" in name:
                    return [] if flow["dorm_healed"] else [{"text": "全部治疗", "box": [1108, 644, 80, 24]}]
                if "InfBubble" in name and not flow["inf_bubble_entered"]:
                    return [{"text": "进入", "box": [768, 305, 48, 28]}, {"text": "建设", "box": [768, 370, 48, 28]}]
                if "InfReport" in name and flow["inf_bubble_entered"] and not flow["inf_report_closed"]:
                    return [{"text": "医务室情况报告"}, {"text": "报告完毕"}]
                if "InfTop" in name and flow["inf_bubble_entered"] and flow["inf_report_closed"]:
                    return [{"text": "医务室LV2"}, {"text": "保健室"}, {"text": "查看报告"}]
                if "BackTop" in name:
                    return [{"text": "整顿中心 LV11"}]
                if "BackDock" in name:
                    return [{"text": "仓库"}, {"text": "订单站"}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ocr),
                mock.patch.object(ppa, "tap_point", side_effect=fake_tap),
            ):
                ppa._exec_start_workshop_production(_FakeCtx(), state, snap, plan, "Care_")

            self.assertIn(("Care_TapWsEvent_1号生产车间_0", (348, 635)), taps)
            self.assertIn(("Care_TapWsClaimAll_1号生产车间", (1206, 634)), taps)
            self.assertIn(("Care_TapDormHeal_1号整顿宿舍", (1148, 656)), taps)
            self.assertIn(("Care_TapInfirmaryBubble", (792, 319)), taps)
            self.assertIn(("Care_InfReportDismiss", INFIRMARY_REPORT_DISMISS_POINT), taps)
            # 事件处理必须早于全部领取，医务室入内关报告后不再乱点多余按钮
            idx_evt = next(i for i, (n, _) in enumerate(taps) if n == "Care_TapWsEvent_1号生产车间_0")
            idx_claim = next(i for i, (n, _) in enumerate(taps) if n == "Care_TapWsClaimAll_1号生产车间")
            self.assertLess(idx_evt, idx_claim)
            action_types = [e.action_type for e in state.executed]
            self.assertEqual(
                action_types,
                ["ws_handle_event", "ws_claim_finished", "produce_good", "dorm_heal_all", "infirmary_settle"],
            )
            self.assertTrue(all(e.coins_delta == 0 and e.tickets_delta == 0 for e in state.executed))
            self.assertEqual(state.huashi_baseline, 4_895)

    def test_prisoner_picker_filter_and_quick_select_flow(self) -> None:
        from unittest import mock
        import numpy as np
        from maa_resonance.logic.planning import (
            AccountSnapshot,
            PRISONER_PICKER_FILTER_BTN_POINT,
            PRISONER_PICKER_FILTER_CONFIRM_POINT,
            PRISONER_PICKER_FILTER_SPEC_ALL_POINT,
            PRISONER_PICKER_FILTER_SPEC_CUT_POINT,
            PRISONER_PICKER_FILTER_SPEC_WEAVE_POINT,
            PRISONER_PICKER_SCROLL_DOWN_SWIPE,
            PrisonPlanOptions,
            PrisonSnapshot,
            RAW_PROD_PICKER_CONFIRM_POINT,
            RAW_PROD_PICKER_QUICK_BTN_POINT,
            WalletSnapshot,
            build_prison_execution_plan,
            find_prisoner_filter_confirm_point,
            find_prisoner_filter_specialty_point,
            is_prisoner_filter_modal_entries,
            parse_picker_quick_select_mode,
            plan_prison,
        )

        # 1. 纯函数校验：一键按钮模式、筛选弹窗识别、三行同名「全部」严禁串行、确认坐标
        self.assertEqual(parse_picker_quick_select_mode([{"text": "一键选中", "box": [870, 654, 124, 36]}]), "select")
        self.assertEqual(parse_picker_quick_select_mode([{"text": "一键取消", "box": [870, 654, 124, 36]}]), "cancel")
        self.assertEqual(parse_picker_quick_select_mode([{"text": ""}]), "unknown")

        modal_entries = [
            {"text": "性格", "box": [190, 172, 52, 26]},
            {"text": "全部", "box": [360, 172, 62, 26]},
            {"text": "特长", "box": [190, 383, 52, 26]},
            {"text": "全部", "box": [360, 383, 62, 26]},
            {"text": "剪裁", "box": [521, 383, 62, 26]},
            {"text": "织造", "box": [684, 383, 62, 26]},
            {"text": "稀有度", "box": [175, 456, 70, 26]},
            {"text": "全部", "box": [360, 456, 62, 26]},
            {"text": "确认", "box": [949, 561, 62, 28]},
        ]
        self.assertTrue(is_prisoner_filter_modal_entries(modal_entries))
        self.assertFalse(is_prisoner_filter_modal_entries([{"text": "车间囚犯数量0/7"}, {"text": "一键选中"}]))
        self.assertEqual(find_prisoner_filter_specialty_point(modal_entries, "全部"), (391, 396))
        self.assertEqual(find_prisoner_filter_specialty_point(modal_entries, "剪裁"), (552, 396))
        self.assertEqual(find_prisoner_filter_specialty_point(modal_entries, "织造"), (715, 396))
        self.assertEqual(find_prisoner_filter_confirm_point(modal_entries), (980, 575))
        self.assertEqual(find_prisoner_filter_specialty_point([], "织造"), PRISONER_PICKER_FILTER_SPEC_WEAVE_POINT)
        self.assertEqual(find_prisoner_filter_confirm_point([]), PRISONER_PICKER_FILTER_CONFIRM_POINT)

        with _real_maa_agent_env() as ok_maa:
            if not ok_maa:
                self.skipTest("maafw is not installed")
            import agent.prison_plan_action as ppa

            frame = np.zeros((720, 1280, 3), dtype=np.uint8)

            class _FakeCtx:
                pass

            # 2. 原料车间两段式补齐：阶段1 筛选「织造」一键选中 0/7->4/7，阶段2 清空为「全部」一键补齐 4/7->7/7
            raw_snap = AccountSnapshot(
                uid="raw_two_stage",
                wallet=WalletSnapshot(coins=60_000_000, huashi=4_895),
                prison=PrisonSnapshot(
                    prison_level=11,
                    work_tickets=5_000,
                    prisoners_current=18,
                    buildings={"raw_sewing": 2},
                ),
            )
            raw_state = ppa._ExecState(60_000_000, 5_000, 4_895, 30_000_000, enabled_modules=frozenset({"raw_start"}))
            raw_flow = {"picked": 0, "confirmed": False, "started": False}
            raw_taps: list[tuple[str, tuple[int, int]]] = []

            def fake_raw_tap(_ctx, name, pt):
                coord = (int(pt[0]), int(pt[1]))
                raw_taps.append((name, coord))
                if "QuickSpecTap" in name:
                    raw_flow["picked"] = 4
                elif "QuickAllTap" in name:
                    raw_flow["picked"] = 7
                elif "RawPickOk" in name:
                    raw_flow["confirmed"] = True
                elif "RawStart" in name:
                    raw_flow["started"] = True
                return True

            def fake_raw_ocr(_ctx, _img, name, _roi, *, include_score=False):
                if "PreBubble_" in name:
                    return [{"text": "生产", "box": [786, 301, 52, 32]}]
                if "PreBal_" in name:
                    return [{"score": 0.99, "text": "490000"}]
                if "RawWorkersReturn_" in name or "RawWorkers" in name:
                    return [{"text": f"工作名单 {raw_flow['picked']}/7"}]
                if "RawActReturn_" in name or "RawAfterAct_" in name:
                    return [{"text": "终止" if raw_flow["started"] else "开始生产"}]
                if "RawAct" in name:
                    return [{"text": "开始生产"}]
                if "RawWhReturn_" in name:
                    return [{"text": "原料仓库"}]
                if "RawPickCntInit_" in name or "QuickSpecCnt" in name or "QuickAllCnt" in name:
                    return [{"text": f"车间囚犯数量 {raw_flow['picked']}/7", "box": [34, 659, 178, 21]}]
                if "RawPickGrid_" in name:
                    return [{"text": "刑期 10天", "box": [80, 120, 80, 24]}]
                if "FltSpec_Modal" in name or "FltAll_Modal" in name:
                    return [
                        {"text": "特长", "box": [190, 368, 52, 28]},
                        {"text": "全部", "box": [330, 368, 62, 28]},
                        {"text": "剪裁", "box": [491, 368, 62, 28]},
                        {"text": "织造", "box": [654, 368, 62, 28]},
                        {"text": "确认", "box": [922, 547, 62, 28]},
                    ]
                if "QuickSpecBtn" in name or "QuickAllBtn" in name:
                    return [{"text": "一键选中", "box": [870, 654, 124, 36]}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "_pan_and_find_room", return_value=((410, 260), "ok")),
                mock.patch.object(ppa, "_exit_zoomed_panel_to_overview", return_value=True),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_raw_ocr),
                mock.patch.object(ppa, "tap_point", side_effect=fake_raw_tap),
            ):
                ppa._exec_predeposit_raw_workshops(_FakeCtx(), raw_state, raw_snap, 500_000, "Raw2S_")

            raw_names = [n for n, _ in raw_taps]
            self.assertLess(
                raw_names.index("Raw2S_RawPick_raw_sewing_FltSpec_SpecAll"),
                raw_names.index("Raw2S_RawPick_raw_sewing_FltSpec_SpecTarget"),
            )
            self.assertIn(("Raw2S_RawPick_raw_sewing_FltSpec_SpecTarget", PRISONER_PICKER_FILTER_SPEC_WEAVE_POINT), raw_taps)
            self.assertIn(("Raw2S_RawPick_raw_sewing_QuickSpecTap", RAW_PROD_PICKER_QUICK_BTN_POINT), raw_taps)
            self.assertIn(("Raw2S_RawPick_raw_sewing_FltAll_SpecAll", PRISONER_PICKER_FILTER_SPEC_ALL_POINT), raw_taps)
            self.assertFalse(any("FltAll_SpecTarget" in n for n in raw_names))
            self.assertIn(("Raw2S_RawPick_raw_sewing_QuickAllTap", RAW_PROD_PICKER_QUICK_BTN_POINT), raw_taps)
            self.assertTrue(any(e.action_type == "raw_start_production" and "开工名单共 7 名" in e.detail and "分配" not in e.detail for e in raw_state.executed))

            # 3. 生产车间一段式满编：阶段1 筛选「剪裁」直接 1/6 -> 6/6，不重开「全部」二次筛选
            ws_snap = AccountSnapshot(
                uid="ws_one_stage",
                wallet=WalletSnapshot(coins=60_000_000, huashi=4_895),
                prison=PrisonSnapshot(
                    prison_level=11,
                    work_tickets=5_000,
                    prisoners_current=18,
                    production_workshop_count=1,
                    buildings={"research_center": 4, "power_center": 6},
                ),
            )
            opts = PrisonPlanOptions(reserve_coins=30_000_000)
            ws_plan = build_prison_execution_plan(ws_snap, plan_prison(ws_snap, opts), opts)
            ws_state = ppa._ExecState(60_000_000, 5_000, 4_895, 30_000_000, prisoners_checked_in=1)
            ws_flow = {"picked": 1, "in_qt": True}
            ws_taps: list[tuple[str, tuple[int, int]]] = []

            def fake_ws_tap(_ctx, name, pt):
                coord = (int(pt[0]), int(pt[1]))
                ws_taps.append((name, coord))
                if "QuickSpecTap" in name:
                    ws_flow["picked"] = 6
                elif "QtConfirm" in name:
                    ws_flow["in_qt"] = False
                return True

            def fake_ws_ocr(_ctx, _img, name, _roi, *, include_score=False):
                if "GridCur" in name:
                    return [{"text": "1号生产车间", "box": [849, 223, 101, 23]}]
                if "WsInteriorEditExitChk" in name:
                    return []
                if "WsInterior" in name:
                    return [{"text": "车间编辑", "box": [1100, 665, 80, 34]}, {"text": "生产", "box": [1202, 665, 50, 34]}]
                if "WsLeaderTop" in name or "WsEditLeaderChk" in name:
                    return [{"text": "安全主管"}, {"text": "生产违规事件下降5%"}]
                if "WsEditChk" in name:
                    return [] if (ws_flow["in_qt"] and any("TapQuickTeam" in n for n, _ in ws_taps)) else [
                        {"text": "快速编队", "box": [80, 480, 80, 28]}
                    ]
                if "QtCnt" in name or "QuickSpecCnt" in name:
                    return [{"text": f"车间囚犯数量{ws_flow['picked']}/6", "box": [34, 659, 178, 21]}]
                if "FltSpec_Modal" in name:
                    return [
                        {"text": "特长", "box": [190, 368, 52, 28]},
                        {"text": "全部", "box": [330, 368, 62, 28]},
                        {"text": "剪裁", "box": [491, 368, 62, 28]},
                        {"text": "织造", "box": [654, 368, 62, 28]},
                        {"text": "确认", "box": [922, 547, 62, 28]},
                    ]
                if "QuickSpecBtn" in name:
                    return [{"text": "一键选中", "box": [870, 654, 124, 36]}]
                if "ProdEmpty_" in name or "ProdAfterChk" in name:
                    return production_receipt(name, "6/6")
                if "ProdSel_" in name:
                    return [{"text": "一键取消", "box": [1137, 482, 94, 24]}]
                if "ProdCards_" in name:
                    return [{"text": "牛仔布织造法", "box": [193, 665, 99, 19]}]
                if "ReadyPanel_" in name or "DurChk_8_" in name:
                    return [{"text": "确定", "box": [1150, 660, 64, 28]}, {"text": "100/80", "box": [900, 580, 60, 22]}]
                if "BackTop" in name:
                    return [{"text": "整顿中心 LV11"}]
                if "BackDock" in name:
                    return [{"text": "仓库"}, {"text": "订单站"}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_ws_ocr),
                mock.patch.object(ppa, "tap_point", side_effect=fake_ws_tap),
            ):
                ppa._exec_start_workshop_production(_FakeCtx(), ws_state, ws_snap, ws_plan, "Ws1S_")

            self.assertIn(("Ws1S_Qt_1号生产车间_FltSpec_Open", PRISONER_PICKER_FILTER_BTN_POINT), ws_taps)
            self.assertIn(("Ws1S_Qt_1号生产车间_FltSpec_SpecTarget", PRISONER_PICKER_FILTER_SPEC_CUT_POINT), ws_taps)
            self.assertIn(("Ws1S_Qt_1号生产车间_QuickSpecTap", RAW_PROD_PICKER_QUICK_BTN_POINT), ws_taps)
            self.assertFalse(any("FltAll_" in n for n, _ in ws_taps))
            self.assertIn(("Ws1S_QtConfirm_1号生产车间", RAW_PROD_PICKER_CONFIRM_POINT), ws_taps)
            self.assertEqual([e.action_type for e in ws_state.executed], ["ws_assign_workers", "produce_good"])

            # 4. 硬护栏：按钮文字显示「一键取消」时严禁点击 (932, 672) 清空已有员工
            cancel_taps: list[tuple[str, tuple[int, int]]] = []

            def fake_cancel_ocr(_ctx, _img, name, _roi):
                if "Quick" in name and "Btn" in name:
                    return [{"text": "一键取消", "box": [870, 654, 124, 36]}]
                if "Modal" in name:
                    return [{"text": "特长"}, {"text": "确认"}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_cancel_ocr),
                mock.patch.object(ppa, "tap_point", side_effect=lambda _c, n, p: cancel_taps.append((n, (int(p[0]), int(p[1])))) or True),
            ):
                _img, end_cnt, added, aborted = ppa._pick_prisoners_with_filter_and_quick_select(
                    _FakeCtx(),
                    frame,
                    initial_assigned=3,
                    capacity=7,
                    preferred_specialty="织造",
                    node_prefix="NoCancel_",
                )

            self.assertFalse(aborted)
            self.assertEqual(added, 0)
            self.assertEqual(end_cnt, 3)
            self.assertFalse(any(coord == RAW_PROD_PICKER_QUICK_BTN_POINT for _, coord in cancel_taps))

            # 5. 前期人数少（总计 2 人 < 4 个原料车间）仍优先为第一间原料车间一键分配并开工
            low_snap = AccountSnapshot(
                uid="raw_low_prisoners",
                wallet=WalletSnapshot(coins=60_000_000, huashi=4_895),
                prison=PrisonSnapshot(
                    prison_level=6,
                    work_tickets=2_000,
                    prisoners_current=2,
                    buildings={"raw_sewing": 1, "raw_synthetic": 1, "raw_plant": 1, "raw_animal": 1},
                ),
            )
            low_state = ppa._ExecState(60_000_000, 2_000, 4_895, 30_000_000, enabled_modules=frozenset({"raw_start"}))
            low_flow = {"picked": 0, "started": False}
            low_taps: list[tuple[str, tuple[int, int]]] = []

            def fake_low_tap(_ctx, name, pt):
                coord = (int(pt[0]), int(pt[1]))
                low_taps.append((name, coord))
                if "QuickSpecTap" in name and "raw_sewing" in name:
                    low_flow["picked"] = 2
                elif "RawStart_raw_sewing" in name:
                    low_flow["started"] = True
                return True

            def fake_low_ocr(_ctx, _img, name, _roi, *, include_score=False):
                if "raw_sewing" not in name and "PreBubble_" in name:
                    return [{"text": "详情"}]
                if "PreBubble_raw_sewing" in name:
                    return [{"text": "生产", "box": [786, 301, 52, 32]}]
                if "PreBal_" in name:
                    return [{"score": 0.99, "text": "490000"}]
                if "RawWorkersReturn_" in name or "RawWorkers" in name:
                    return [{"text": f"工作名单 {low_flow['picked']}/7"}]
                if "RawActReturn_" in name or "RawAfterAct_" in name:
                    return [{"text": "终止" if low_flow["started"] else "开始生产"}]
                if "RawAct" in name:
                    return [{"text": "开始生产"}]
                if "RawWhReturn_" in name:
                    return [{"text": "原料仓库"}]
                if "RawPickCntInit_" in name or "QuickSpecCnt" in name or "QuickAllCnt" in name:
                    return [{"text": f"车间囚犯数量 {low_flow['picked']}/7"}]
                if "RawPickGrid_" in name:
                    return [{"text": "刑期 10天"}]
                if "Modal" in name:
                    return [{"text": "特长"}, {"text": "确认"}]
                if "QuickSpecBtn" in name:
                    return [{"text": "一键选中"}]
                return []

            with (
                mock.patch.object(ppa, "is_stopping", return_value=False),
                mock.patch.object(ppa, "_pan_and_find_room", return_value=((410, 260), "ok")),
                mock.patch.object(ppa, "_exit_zoomed_panel_to_overview", return_value=True),
                mock.patch.object(ppa, "safe_screencap", return_value=frame),
                mock.patch.object(ppa, "sleep_with_stop", return_value=True),
                mock.patch.object(ppa, "ocr_roi", side_effect=fake_low_ocr),
                mock.patch.object(ppa, "tap_point", side_effect=fake_low_tap),
            ):
                ppa._exec_predeposit_raw_workshops(_FakeCtx(), low_state, low_snap, 500_000, "LowP_")

            self.assertIn(("LowP_RawSelPrisoner_raw_sewing", ppa.RAW_PROD_SELECT_PRISONER_POINT), low_taps)
            self.assertTrue(
                any(e.action_type == "raw_start_production" and e.target == "缝纫工具原料车间" and "开工名单共 2 名" in e.detail and "分配" not in e.detail for e in low_state.executed)
            )

    def test_warehouse_overflow_confirm_modal_cancels_safely_without_stall(self) -> None:
        from maa_resonance.logic.planning import (
            PRISON_WAREHOUSE_OVERFLOW_CONFIRM_POINT,
            PrisonSnapshot,
            WalletSnapshot,
            build_prison_execution_plan,
            find_warehouse_overflow_cancel_point,
            is_warehouse_full_hint_entries,
            is_warehouse_overflow_confirm_modal_entries,
        )

        # 1. 纯函数回放 2026-11-27 23:39 实机 OCR：弹出「仓库容量即将达到上限，领取后将丢失部分物品」+「取消」
        live_entries = [
            {"box": [403, 347, 276, 25], "text": "仓库容量即将达到上限，领"},
            {"box": [319, 486, 52, 31], "text": "取消"},
        ]
        self.assertTrue(is_warehouse_full_hint_entries(live_entries))
        self.assertTrue(is_warehouse_overflow_confirm_modal_entries(live_entries))
        cancel_pt = find_warehouse_overflow_cancel_point(live_entries)
        self.assertTrue(335 <= cancel_pt[0] <= 355 and 495 <= cancel_pt[1] <= 510)

        normal_wh = [{"text": "成品仓库"}, {"text": "222/240"}]
        self.assertFalse(is_warehouse_full_hint_entries(normal_wh))
        self.assertFalse(is_warehouse_overflow_confirm_modal_entries(normal_wh))

        try:
            import agent.prison_plan_action as ppa
        except ModuleNotFoundError:
            self.skipTest("maafw is not installed")
        from unittest import mock

        class _FakeCtx:
            def get_node_data(self, _name):
                return {}

            def override_pipeline(self, _patch):
                return True

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        snap = AccountSnapshot(
            uid="wh_ovf_test",
            wallet=WalletSnapshot(coins=60_000_000, huashi=5_750),
            prison=PrisonSnapshot(
                prison_level=16,
                work_tickets=3_150,
                prisoners_current=24,
                production_workshop_count=1,
                buildings={"research_center": 16, "power_center": 15, "production_workshop": 1},
            ),
        )
        opts = PrisonPlanOptions(reserve_coins=30_000_000)
        plan = build_prison_execution_plan(snap, plan_prison(snap, opts), opts)

        # 2. 生产车间「全部领取」弹出上限确认框 -> 点左侧「取消」，绝不点右侧「确认」，跳过本车间并正常回总览
        ws_state = ppa._ExecState(60_000_000, 3_150, 5_750, 30_000_000)
        ws_flow = {"modal_open": False}
        ws_taps: list[tuple[str, tuple[int, int]]] = []

        def fake_ws_tap(_ctx, name, pt):
            coord = (int(pt[0]), int(pt[1]))
            ws_taps.append((name, coord))
            if "TapWsClaimAll" in name:
                ws_flow["modal_open"] = True
            elif "WhOverflowCancel" in name:
                ws_flow["modal_open"] = False
            return True

        def fake_ws_ocr(_ctx, _img, name, _roi, *, include_score=False):
            if "GridCur" in name:
                return [{"text": "1号生产车间", "box": [849, 223, 101, 23]}]
            if "WsInterior" in name:
                return [
                    {"text": "车间编辑", "box": [960, 673, 80, 34]},
                    {"text": "生产", "box": [1067, 671, 50, 34]},
                    {"text": "全部领取", "box": [1168, 673, 75, 19]},
                ]
            if "WhOverflow" in name and ws_flow["modal_open"]:
                return [
                    {"box": [403, 347, 480, 25], "text": "仓库容量即将达到上限，领取后将丢失部分物品"},
                    {"box": [319, 486, 52, 31], "text": "取消"},
                    {"box": [932, 486, 52, 31], "text": "确认"},
                ]
            if "OvChk" in name or "BackTop" in name:
                return [{"text": "整顿中心 LV16"}]
            if "BackDock" in name or "OvDock" in name:
                return [{"text": "仓库"}, {"text": "订单站"}]
            return []

        with (
            mock.patch.object(ppa, "is_stopping", return_value=False),
            mock.patch.object(ppa, "safe_screencap", return_value=frame),
            mock.patch.object(ppa, "sleep_with_stop", return_value=True),
            mock.patch.object(ppa, "ocr_roi", side_effect=fake_ws_ocr),
            mock.patch.object(ppa, "tap_point", side_effect=fake_ws_tap),
            mock.patch.object(ppa, "_ensure_on_prison_overview", return_value=True) as mock_ov,
        ):
            ppa._exec_start_workshop_production(_FakeCtx(), ws_state, snap, plan, "OvfWs_")

        self.assertIn(("OvfWs_WsClaimOvf_1号生产车间WhOverflowCancel", (345, 502)), ws_taps)
        self.assertFalse(any(pt[0] >= 640 and pt[1] in range(470, 530) for _, pt in ws_taps))
        self.assertNotIn(PRISON_WAREHOUSE_OVERFLOW_CONFIRM_POINT, [pt for _, pt in ws_taps])
        self.assertFalse(any("TapWsEdit" in n or "TapProd" in n for n, _ in ws_taps))
        self.assertTrue(
            any(
                e.action_type == "ws_claim_finished" and e.target == "1号生产车间" and "即将达到上限" in e.detail
                for e in ws_state.skipped
            )
        )
        self.assertGreaterEqual(mock_ov.call_count, 1)

        # 3. 原料车间生产页「可领取」弹上限框 & _dismiss_prison_tooltip_if_present 通用兜底均能点取消脱困
        raw_state = ppa._ExecState(60_000_000, 3_150, 5_750, 30_000_000)
        raw_taps: list[tuple[str, tuple[int, int]]] = []
        raw_flow = {"modal_open": False}

        def fake_raw_tap(_ctx, name, pt):
            coord = (int(pt[0]), int(pt[1]))
            raw_taps.append((name, coord))
            if "RawPanelClaimIcon" in name:
                raw_flow["modal_open"] = True
            elif "WhOverflowCancel" in name:
                raw_flow["modal_open"] = False
            return True

        def fake_raw_ocr(_ctx, _img, name, _roi, *, include_score=False):
            if "RawPanelClaimChk" in name:
                return [{"text": "可领取", "box": [220, 290, 70, 24]}]
            if "RawPanelWhBefore" in name or "RawPanelWhBack" in name:
                return [{"text": "原料仓库 239/240"}]
            if "WhOverflow" in name and raw_flow["modal_open"]:
                return [
                    {"box": [403, 347, 480, 25], "text": "仓库容量即将达到上限，领取后将丢失部分物品"},
                    {"box": [319, 486, 52, 31], "text": "取消"},
                    {"box": [932, 486, 52, 31], "text": "确认"},
                ]
            return []

        with (
            mock.patch.object(ppa, "is_stopping", return_value=False),
            mock.patch.object(ppa, "safe_screencap", return_value=frame),
            mock.patch.object(ppa, "sleep_with_stop", return_value=True),
            mock.patch.object(ppa, "ocr_roi", side_effect=fake_raw_ocr),
            mock.patch.object(ppa, "tap_point", side_effect=fake_raw_tap),
        ):
            claimed, _ = ppa._try_claim_raw_prod_panel_output(
                _FakeCtx(), raw_state, snap, "raw_plant", "植物纤维原料车间", frame, "OvfRaw_"
            )

        self.assertFalse(claimed)
        self.assertIn(("OvfRaw_RawPanelClaimOvf_raw_plant_IconWhOverflowCancel", (345, 502)), raw_taps)
        self.assertTrue(
            any(
                e.action_type == "raw_claim" and e.target == "植物纤维原料车间" and "即将达到上限" in e.detail
                for e in raw_state.skipped
            )
        )

        # _dismiss_prison_tooltip_if_present 兜底清理上限弹窗
        tip_taps: list[tuple[str, tuple[int, int]]] = []

        def fake_tip_ocr(_ctx, _img, name, _roi, *, include_score=False):
            if "WhOverflow" in name:
                return [
                    {"box": [403, 347, 276, 25], "text": "仓库容量即将达到上限，领"},
                    {"box": [319, 486, 52, 31], "text": "取消"},
                ]
            return []

        with (
            mock.patch.object(ppa, "safe_screencap", return_value=frame),
            mock.patch.object(ppa, "sleep_with_stop", return_value=True),
            mock.patch.object(ppa, "ocr_roi", side_effect=fake_tip_ocr),
            mock.patch.object(ppa, "tap_point", side_effect=lambda _c, n, p: tip_taps.append((n, (int(p[0]), int(p[1])))) or True),
        ):
            dismissed, _ = ppa._dismiss_prison_tooltip_if_present(_FakeCtx(), frame, "OvfTip_")

        self.assertTrue(dismissed)
        self.assertEqual(tip_taps, [("OvfTip_WhOverflowCancel", (345, 502))])


if __name__ == "__main__":
    unittest.main()
