"""Exercise the actual read-only scan route up to its in-memory merge boundary."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import prison_plan_action as action


def entry(text, x=220, y=170, w=80):
    return {"text": text, "box": [x, y, w, 22], "score": .99}


OV = {"top": [entry("LV60"), entry("20005/2170"), entry("53/216"), entry("43300/67000")],
      "dock": [entry("仓库", 55, 656), entry("订单站", 140, 656), entry("兑换商店", 394, 660)],
      "body": [entry("1号整顿宿舍"), entry("卫生度"), entry("安全度")]}
WH = {"top": [entry("15268365064", 933, 25, 119), entry("691703+", 1170, 22, 91)],
      "dock": [entry("载货量")],
      "body": [entry("原料仓库", 1121, 206), entry("成品仓库", 1121, 540),
               entry("5932/6000", 1161, 267), entry("5898/6000", 1161, 602)]}
SHOP = {"body": [entry("研发配方"), entry("兑换道具")],
        "coins": [entry("15268365064", 1144, 18, 114)], "tickets": [entry("3400", 990, 18, 55)]}
ORDER = {"header": [entry("黑月服装订单站")], "body": [entry("需求物资"), entry("删除订单")]}


def scan(warehouse, shop, *, overview=OV, orders=(ORDER,), stop_at=None):
    """Drive real polling, dock checks, page guards, balance and order entry without any persistence."""
    ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    result = SimpleNamespace(taps=[], reads=[], waits=[], merged={}, stopped=False)
    frames = iter([overview])
    frame = None
    page = "init"

    class ReachedMerge(Exception):
        pass

    def capture(_):
        nonlocal frame
        frame = next(frames, frame)
        return frame

    def read(_, image, name, roi, **kwargs):
        result.reads.append(name.removeprefix("PrisonPlan"))
        if "Child" in name:
            return deepcopy(image.get("header", []) + image.get("body", []))
        elif roi in (action.PRISON_TOP_BAR_ROI, action.WAREHOUSE_TOP_BAR_ROI):
            key = "top"
        elif roi == action.PRISON_BOTTOM_DOCK_ROI:
            key = "dock"
        elif roi == action.SHOP_WORK_TICKETS_ROI:
            key = "tickets"
        elif roi == action.SHOP_COINS_ROI:
            key = "coins"
        elif roi == action.ORDERS_HEADER_ROI:
            key = "header"
        else:
            key = "body"
        return deepcopy(image.get(key, []))

    def tap(_, name, pt, **kwargs):
        nonlocal frames, page
        tag = name.removeprefix("PrisonPlan")
        result.taps.append(tag)
        sequence = {"TapWarehouse": warehouse, "TapShop": shop, "TapOrders": orders,
                    "TapOrdersDaily": orders[-1:]}
        if tag in sequence:
            page = tag
            frames = iter(sequence[tag])
        elif tag in ("WhBackBack0", "ShopBackBack0", "OrdBackBack0"):
            page = "Back"
            frames = iter([overview])
        else:
            raise AssertionError(f"unexpected input {tag} on {page}")
        return True

    def wait(_, seconds):
        result.waits.append((page, seconds))
        if stop_at and result.reads[-1] == stop_at:
            ctx.tasker.stopping = True
        return not ctx.tasker.stopping

    def merge(_, **kwargs):
        result.merged = kwargs
        raise ReachedMerge

    with (
        patch.object(action, "safe_screencap", side_effect=capture),
        patch.object(action, "print", create=True),
        patch.object(action, "ocr_roi", side_effect=read),
        patch.object(action, "tap_point", side_effect=tap),
        patch.object(action, "sleep_with_stop", side_effect=wait),
        patch.object(action, "_resolve_plan_params", return_value={"scan_subpages": True, "exec_mode": "execute_safe_auto"}),
        patch.object(action, "_navigate_lobby_to_prison", return_value=(True, "12345", {}, "ok_drawer")),
        patch.object(action, "load_merged_module_snapshot", return_value=action.AccountSnapshot()),
        patch.object(action, "_scan_prison_grid", return_value=({"level": 60}, overview["dock"], {})),
        patch.object(action, "_scan_daily_orders_slots", return_value=[]),
        patch.object(action, "_merge_scanned_prison_and_wallet", side_effect=merge),
        patch.object(action, "save_account_snapshot_sections", side_effect=AssertionError("no writes")),
        patch.object(action, "_execute_safe_auto_actions", side_effect=AssertionError("no execution")),
    ):
        try:
            outcome = action.PrisonPlanScanAction._run_scan(None, ctx, SimpleNamespace())
        except ReachedMerge:
            return result
        result.stopped = not outcome.success
        return result


class DockLoadTests(unittest.TestCase):
    def test_both_pages_late_still_reach_orders_once(self):
        for a, b in ((4, 0), (0, 5), (6, 7), (7, 7)):
            with self.subTest(warehouse_old=a, shop_old=b):
                out = scan([OV] * a + [WH], [OV] * b + [SHOP])
                self.assertEqual(out.taps, ["TapWarehouse", "WhBackBack0", "TapShop", "ShopBackBack0", "TapOrders", "OrdBackBack0"])
                self.assertEqual(out.merged["warehouse_data"]["raw_warehouse_used"], 5932)
                self.assertEqual(out.merged["warehouse_data"]["finished_warehouse_used"], 5898)
                self.assertEqual(out.merged["shop_data"]["work_tickets"], 3400)
                self.assertTrue(out.merged["orders_scanned"])

    def test_no_extra_wait_on_immediate_entry(self):
        out = scan([WH], [SHOP])
        for page in ("TapWarehouse", "TapShop"):
            self.assertEqual([t for p, t in out.waits if p == page], [.9])
        self.assertTrue(out.merged["orders_scanned"])

    def test_unidentified_screen_never_authorizes_a_click_or_spend(self):
        for frames in ([OV] * 4 + [{}], [OV] * 4 + [{"body": [entry("原料仓库")]}]):
            out = scan(frames, [SHOP])
            self.assertEqual(out.taps, ["TapWarehouse"])
            self.assertEqual([r for r in out.reads if r.startswith("WhChk")], [f"WhChk{i}" for i in range(8)])
            self.assertFalse(out.merged["warehouse_data"] or out.merged["shop_data"] or out.merged["orders_scanned"])
        out = scan([WH], [OV] * 4 + [{}])
        self.assertEqual(out.taps, ["TapWarehouse", "WhBackBack0", "TapShop"])
        self.assertFalse(out.merged["shop_data"] or out.merged["orders_scanned"])

    def test_blank_capture_or_user_stop_in_tail_prevents_input_on_other_pages(self):
        for cut in (None, "WhChk4"):
            out = scan([OV] * 5 + [None if cut is None else WH], [SHOP], stop_at=cut)
            self.assertTrue(out.stopped)
            self.assertFalse(out.merged)
            self.assertEqual(out.taps, ["TapWarehouse"])
            out = scan([WH], [OV] * 5 + [None if cut is None else SHOP], stop_at="ShopChk4" if cut else None)
            if cut:
                self.assertTrue(out.stopped)
                self.assertFalse(out.merged)
            else:
                self.assertFalse(out.merged["shop_data"] or out.merged["orders_scanned"])
            self.assertEqual(out.taps, ["TapWarehouse", "WhBackBack0", "TapShop"])

    def test_exec_enters_once_and_never_opens_spending_ui_before_recognition(self):
        for wh in (True, False):
            ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
            state = action._ExecState(80_000_000, 3400, 0, 15_000_000)
            entered = WH if wh else SHOP
            taps = []
            frames = [OV] * 8 + [entered]

            def tap(_, name, point):
                taps.append(name)
                if len(taps) == 1:
                    return True
                self.assertFalse(frames)
                raise StopIteration("before any purchase controls")

            with (
                patch.object(action, "safe_screencap", side_effect=lambda _: frames.pop(0)),
                patch.object(action, "ocr_roi", side_effect=lambda _, f, name, roi: f["dock" if "Dock" in name else "body"]),
                patch.object(action, "tap_point", side_effect=tap),
                patch.object(action, "sleep_with_stop", return_value=True),
                patch.object(action._ExecState, "is_enabled", return_value=True),
                self.assertRaisesRegex(StopIteration, "before any purchase controls"),
            ):
                if wh:
                    action._exec_expand_warehouses_coins_only(ctx, state, "")
                else:
                    action._exec_exchange_rush_recipes(ctx, state, "rush_leveling", "")
            self.assertEqual(taps, ["ExecTapWh", "TapExpand_原料仓库扩容"] if wh else ["ExecTapShop", "ShopRecipesTab"])
