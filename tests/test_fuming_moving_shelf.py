"""Selection must wait for the same Fuming offer, never replay a payment."""
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from maa_resonance.logic.auto_shop import parse_shop_buy_rules
from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import auto_shop_action as shop


ITEM = "特殊武装改造特许"


def shelf(y, *, name=ITEM, button=True, price="93.1k/150", badge="当日剩余2次",
          medal="purple", output=1, offset=0, scale=1):
    image = np.zeros((720, 1280, 3), np.uint8)
    image[y-86:y-60, 824:866] = (215, 115, 52) if medal == "purple" else (45, 140, 235)
    entries = [
        dict(text=f"{name}×{output}", box=[633, y-10, 155, 20], score=.96),
        dict(text=price, box=[814, y-10, 80, 20], score=.99),
        dict(text=badge, box=[1142, y-10, 97, 20], score=.99),
    ]
    if button:
        entries.append(dict(text="EXCHANGE", box=[1135 + offset, y-61, 84, 18], score=.98))
    if scale != 1:
        image = image.repeat(scale, 0).repeat(scale, 1)
    return entries, image


def run_shelf(frames, *, scroll=True, popup=True, delivered=True, reserve=2000):
    """Replay the original action with a memory-only screen and recorded inputs."""
    ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    before = shelf(382, name="逮捕令") if scroll else frames[0]
    screens = [before] + ([before] if scroll else []) + list(frames)
    reads, submitted = [], []
    dialog = dict(item_name=ITEM, cur_qty=1, max_qty=2, exchange_quote=((150,), 1),
                  exchange_medal="purple_medal", confirm_pt=(983, 534), cancel_pt=(349, 534))
    if isinstance(popup, dict):
        dialog.update(popup)

    def read(context, image, tag, roi):
        entries, expected = screens[len(reads)]
        assert image is expected and roi == shop.EXCHANGE_LIST_ROI
        reads.append(tag)
        return entries

    with (
        redirect_stdout(StringIO()),
        patch.object(shop, "safe_screencap", side_effect=lambda _: screens[len(reads)][1]),
        patch.object(shop, "ocr_roi", side_effect=read),
        patch.object(shop, "sleep_with_stop", return_value=True),
        patch.object(shop, "swipe_points", return_value=True),
        patch.object(shop, "tap_point", return_value=True) as taps,
        patch.object(shop, "_wait_popup", return_value=(None, dialog if popup else None, False)),
        patch.object(shop, "_confirm_shop_receipt", return_value=delivered) as receipt,
    ):
        result = shop._run_exchange_shop(ctx, "Offline", parse_shop_buy_rules(ITEM + ":日*1"),
                                         reserve, shop_kind="fuming", submitted_orders=submitted)
    return dict(ok=result[0], bought=result[1], submitted=len(submitted), receipts=receipt.call_count,
                taps=[c.args[2] for c in taps.call_args_list], polls=sum("Settle" in s for s in reads))


class FumingShelfTest(unittest.TestCase):
    def test_edge_and_visible_swipes_need_two_stable_buttons_before_one_payment(self):
        for y, scale in ((190, 1), (408, 2)):
            with self.subTest(y=y):
                first = shelf(y, name="持" + ITEM[1:], button=y != 190, scale=scale)
                moving = shelf(y + 42, name=ITEM[1:], scale=scale)
                end = shelf(y + 44, name=ITEM[1:], offset=1, scale=scale)
                for frames, polls in (([first, moving, end], 2),
                                      ([first, moving, ([], moving[1]), moving, end], 4)):
                    r = run_shelf(frames)
                    self.assertEqual(r, dict(ok=True, bought=[f"{ITEM}(daily)x1"], submitted=1,
                                             receipts=1, taps=[(1178, y-8), (983, 534)], polls=polls))
                self.assertEqual(run_shelf([first, moving, end], scroll=False)["polls"], 2 if y == 190 else 0)

    def test_previous_gift_tab_delays_the_first_settled_button(self):
        banner = ([{"box": [663, 335, 155, 25], "score": .99, "text": "提神棒棒糖×1"}], shelf(372)[1])
        first = shelf(390)
        second = shelf(360)
        steady = shelf(361)
        result = run_shelf([banner, first, second, steady], scroll=False)
        self.assertTrue(result["ok"])
        self.assertEqual((result["polls"], result["submitted"]), (2, 1))
        self.assertEqual(result["taps"], [(1135 + 42, 361 - 61 + 9), (983, 534)])
        wrong = shelf(361, price="93.1k/15")
        self.assertFalse(run_shelf([banner, first, second, wrong], scroll=False)["taps"])

    def test_unstable_missing_or_conflicting_rows_do_not_authorize_selection(self):
        first = shelf(190, button=False)
        complete = shelf(234)
        for fault in (dict(price="93.1k/15"), dict(price="93.2k/150"), dict(medal="gold"),
                      dict(output=2), dict(badge="当日剩余1次"), dict(badge="当日剩余0次"),
                      dict(badge="本周剩余2次"), dict(name="一般武装改造凭证"), dict(button=False)):
            with self.subTest(fault=fault):
                self.assertEqual(run_shelf([first, complete] + [shelf(234, **fault)] * 4)["taps"], [])
        second = shelf(365)
        dup = (complete[0] + second[0], np.maximum(complete[1], second[1]))
        for trace in ([first] * 6, [first, complete, dup], [first, shelf(365)],
                      [first] + [shelf(205 + j * 8) for j in range(5)],
                      [first] + [shelf(234, offset=(j % 2) * 12) for j in range(5)]):
            result = run_shelf(trace)
            self.assertFalse(result["ok"])
            self.assertEqual(result["taps"], [])
            self.assertLessEqual(result["polls"], 5)

    def test_same_name_and_period_with_gold_does_not_replace_or_hide_purple(self):
        first = shelf(190, button=False)
        purple = shelf(234)
        gold = shelf(365, price="500/30", medal="gold")
        both = gold[0] + purple[0], np.maximum(gold[1], purple[1])
        r = run_shelf([first, both, both])
        self.assertEqual(r["taps"], [(1177, 182), (983, 534)])
        self.assertEqual(run_shelf([first, both, gold])["taps"], [])

    def test_no_reselection_after_tap_no_resubmit_or_weaker_guard(self):
        trace = [shelf(190, button=False), shelf(232), shelf(234)]
        self.assertEqual(run_shelf(trace, reserve=93000)["taps"], [])
        for params, extra in [({"popup": False}, []), ({"delivered": False}, [(983, 534)]),
                              ({"popup": {"exchange_medal": "gold_medal"}}, [(349, 534)]),
                              ({"popup": {"exchange_quote": ((15,), 1)}}, [(349, 534)])]:
            with self.subTest(params=params):
                result = run_shelf(trace, **params)
                self.assertFalse(result["ok"])
                self.assertEqual(result["taps"], [(1177, 182)] + extra)
                self.assertEqual(result["submitted"], int("delivered" in params))
                self.assertEqual(result["bought"], [])
