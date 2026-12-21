"""A split Fuming label needs a same-frame button and the complete offer."""
import unittest

import numpy as np

from maa_resonance.logic.auto_shop import (
    exchange_quote_matches, parse_exchange_shop_rows, parse_shop_confirm_popup,
)
from tests.test_fuming_moving_shelf import run_shelf, shelf


def split(y=646, *, suffix="NGI", scale=1, ref=True, **fields):
    entries, image = shelf(y, button=False, **fields)
    entries.extend([
        dict(text="EXCHAN", box=[1135, y-59, 59, 14], score=.98),
        dict(text=suffix, box=[1193, y-58, 19, 11], score=.84),
    ])
    if ref:
        entries.append(dict(text="EXCHANGE", box=[1134, 191, 88, 18], score=.98))
    # Each band has to match on its own. Actual arrows and letters are
    # covered by the retained PC and MuMu shelf captures in the replay.
    for center in (200, y-52):
        image[center-30:center-21, 1132:1224] = (0, 143, 244)
        image[center-6:center+6, 1136:1220:2] = (0, 143, 244)
        image[center+21:center+30, 1132:1224] = (0, 143, 244)
    if scale != 1:
        iy = np.floor(np.arange(int(720 * scale)) / scale).astype(int)
        ix = np.floor(np.arange(int(1280 * scale)) / scale).astype(int)
        image = image[iy][:, ix]
    return entries, image


def visible(frame):
    rows = parse_exchange_shop_rows(*frame, classify_medal=True)
    return bool(rows and rows[0]["button_visible"])


class FumingButtonTest(unittest.TestCase):
    def test_two_complete_images_before_opening_even_on_first_page(self):
        for scale, suffix in ((1, "NGE"), (1.5, "NGI"), (2, "NGI")):
            with self.subTest(scale=scale):
                frame = split(scale=scale, suffix=suffix)
                self.assertTrue(visible(frame))
                for kwargs in ({}, dict(delivered=False), dict(popup=False)):
                    r = run_shelf([frame, frame], scroll=False, **kwargs)
                    self.assertEqual(r["polls"], 1)
                    self.assertEqual(r["taps"], [(1178, 594)] + ([] if "popup" in kwargs else [(983, 534)]))
                    self.assertEqual(r["submitted"], int("popup" not in kwargs))
                    self.assertEqual(r["ok"], not kwargs)

    def test_absent_or_clipped_artwork_or_bad_reference_never_selects(self):
        self.assertFalse(visible(split(ref=False)))
        self.assertFalse(visible(split(190)))
        self.assertFalse(visible(split(badge="")))
        self.assertFalse(visible(split(badge="当日剩余0次")))
        entries, image = split()
        self.assertFalse(visible((entries, None)))
        self.assertFalse(visible(([dict(e, score=.31) if e["text"] == "EXCHANGE" else e for e in entries], image)))
        self.assertFalse(visible((entries + [entries[3]], image)))
        self.assertFalse(visible(([e for e in entries if e["text"] != "EXCHAN"], image)))
        for y1, y2, x1, x2 in ((160, 239, 1128, 1228), (560, 571, 1128, 1228),
                               (588, 600, 1128, 1228), (616, 627, 1128, 1228),
                               (556, 632, 1190, 1228), (556, 632, 1128, 1228)):
            with self.subTest(band=(y1, y2, x1, x2)):
                broken = image.copy()
                broken[y1:y2, x1:x2] = 0
                self.assertFalse(visible((entries, broken)))
                r = run_shelf([(entries, image)] + [(entries, broken)] * 5, scroll=False)
                self.assertEqual(r["taps"], [])

    def test_complete_button_cannot_resolve_a_changed_quote_or_unknown_period(self):
        for fault in (dict(price="93.1k/15"), dict(price="93.2k/150"), dict(medal="gold"),
                      dict(output=2), dict(badge="当日剩余1次"), dict(badge="本周剩余2次"),
                      dict(badge=""), dict(price="93.1k/")):
            with self.subTest(fault=fault):
                result = run_shelf([split()] + [split(**fault)] * 5, scroll=False)
                self.assertEqual(result["taps"], [])
        for popup in (dict(exchange_medal="gold_medal"), dict(exchange_quote=((15,), 1))):
            self.assertEqual(run_shelf([split(), split()], scroll=False, popup=popup)["taps"],
                             [(1178, 594), (349, 534)])

    def test_only_one_optional_leading_colon_and_no_weaker_quote(self):
        image = np.zeros((720, 1280, 3), np.uint8)
        image[197:214, 452:514] = (215, 115, 52)
        sentence = "确认消耗以上素材兑换星云物质（4钛）×1吗？"
        row = dict(costs=[dict(unit_cost=100, medal="purple_medal")])

        def valid(text, price="100", score=.95):
            entries = [
                dict(text="取消", box=[327, 524, 40, 20], score=.95),
                dict(text="确定", box=[962, 524, 40, 20], score=.95),
                dict(text=text, box=[404, 440, 470, 20], score=score),
                dict(text=price, box=[479, 283, 40, 20], score=.95),
            ]
            popup = parse_shop_confirm_popup(entries, image, shop_kind="fuming")
            return popup["item_name"] == "星云物质(4钛)" and exchange_quote_matches(popup, row, 1)

        for prefix in ("", ":", "："):
            self.assertTrue(valid(prefix + sentence))
        for prefix in ("::", "：：", "充值", "100", "其他", "桦石"):
            self.assertFalse(valid(prefix + sentence))
        for key in ("星云物质", "×1", "以上", "吗"):
            self.assertFalse(valid("：" + sentence.replace(key, "")))
        self.assertFalse(valid("：" + sentence, score=.79))
        self.assertFalse(valid("：" + sentence, price="10"))
        self.assertFalse(valid("：" + sentence, price="1OO"))
        self.assertFalse(valid("：" + sentence.replace("×1", "×2")))
