"""A stale gift page must never start an exchange or a scan."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import auto_shop_action as shop


class ShopLoadingTest(TestCase):
    def run_page(self, kind, frames):
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        taps, swipes, trace = [], [], []
        rule = shop.ShopBuyRule("自观测胶卷:日", "自观测胶卷", "daily", "gold" if kind == "hq" else None)
        target = dict(name=rule.item_name, period="daily", sold_out=True, remaining=0, currency="gold")
        stale = dict(name="仙人掌能量棒棒糖", period="unlimited", sold_out=False, currency="huashi_or_unknown",
                     remaining=None, costs=[], button_visible=False)

        def grab(_):
            item = frames[min(len(trace), len(frames) - 1)]
            trace.append(item)
            if item == "stop":
                ctx.tasker.stopping = True
            return item

        def parse(_, img, **kwargs):
            if img == "blank":
                return []
            return [target] if img in ("ok", "stop") else [stale]

        with patch.multiple(
            shop, safe_screencap=grab, ocr_roi=lambda *args: [], sleep_with_stop=lambda *_: True,
            parse_hq_balances=lambda rows: {}, parse_hq_shop_cards=parse, parse_exchange_shop_rows=parse,
            tap_point=lambda *args: taps.append(args) or False, swipe_points=lambda *args, **kw: swipes.append(args) or False,
        ):
            if kind == "hq":
                result = shop._run_black_moon_hq(ctx, "HQ", [rule], 0, False, [], 0)
            else:
                result = shop._run_exchange_shop(ctx, "Exchange", [rule], 0, shop_kind=kind)
        self.assertFalse(taps or swipes or result[1])
        self.assertLessEqual(len(trace), 14)
        return result[0]

    def test_advertisement_then_blank_then_fresh_shelf_without_scroll(self):
        for kind in ("hq", "fuming", "chamber"):
            for delay in (0, 2, 7):
                with self.subTest(kind=kind, delay=delay):
                    self.assertTrue(self.run_page(kind, ["gift"] * delay + ["blank", "ok", "gift", "blank", "ok"]))

    def test_stale_tabs_lost_frames_and_stop_do_not_finish_orders(self):
        for kind in ("hq", "fuming", "chamber"):
            for frame in ("gift", "blank", "stop", None):
                for lead in ([], ["ok"]):
                    with self.subTest(kind=kind, frame=frame, lead=lead):
                        self.assertFalse(self.run_page(kind, lead + [frame]))
