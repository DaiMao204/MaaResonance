"""PC sale rejected before dispatch. Real OCR boxes with simulated image and control events."""
from __future__ import annotations

from contextlib import nullcontext
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.test_trade_checkout_amounts import ROOT, detail, params, trade


def _sale_frame():
    # Controlled six-digit amount against a simulated coin. Use the public
    # templates only. No PC screenshot or account data from the incident.
    from maa_resonance.logic.sale_digit_rows import AMOUNT_ROWS

    image = np.zeros((720, 1280, 3), np.uint8)
    y, x = np.ogrid[:35, :136]
    row = image[563:598, 1135:1271]
    row[(x-35)**2 + (y-18)**2 <= 114] = [22, 175, 214]
    left = 1187
    for label in "413451":
        rows = AMOUNT_ROWS[label][0]
        bits = ((np.asarray(rows)[:, None] >> np.arange(13)) & 1).astype(bool)
        glyph = bits[:, :max(rows).bit_length()]
        image[576:576+len(rows), left:left+glyph.shape[1]][glyph] = 240
        left += glyph.shape[1] + 1
    return image


class SaleAmountTests(unittest.TestCase):
    def test_generated_money_templates_match_the_public_annotated_rows(self):
        from maa_resonance.logic.sale_digit_rows import AMOUNT_ROWS
        from tools.extract_amount_digits import build

        self.assertEqual(set(AMOUNT_ROWS), set("0123456789"))
        self.assertEqual(sum(map(len, AMOUNT_ROWS.values())), 66)
        target = ROOT / "maa_resonance/logic/sale_digit_rows.py"
        self.assertEqual(target.read_text("utf8"), build(ROOT / "tests/fixtures"))

    def test_complete_sale_amount_rejects_every_single_digit_substitution_and_extra_ink(self):
        from maa_resonance.logic.sale_amount import sale_amount_agrees

        sample = _sale_frame()[570:593, 1183:1244].copy()
        expected = "413451"
        self.assertIs(sale_amount_agrees(sample, expected), True)
        for pos, true in enumerate(expected):
            for digit in "0123456789":
                if digit != true:
                    wrong = expected[:pos] + digit + expected[pos+1:]
                    with self.subTest(wrong=wrong):
                        if wrong.startswith("0"):
                            self.assertIsNone(sale_amount_agrees(sample, wrong))
                        else:
                            self.assertIs(sale_amount_agrees(sample, wrong), False)
        for malformed in ("", "13451", "5413451", "-13451", "41345+"):
            self.assertIsNone(sale_amount_agrees(sample, malformed))
        marked = sample.copy()
        marked[9:11, :2] = 255
        self.assertIsNone(sale_amount_agrees(marked, expected))
        joined = sample.copy()
        joined[10, 3:43] = 255
        self.assertIsNone(sale_amount_agrees(joined, expected))
        # Two cuts can see a bridge; never guess its split. Only the
        # remaining complete, unmodified segmentation may confirm a row.
        linked = sample.copy()
        linked[10, 4:32] = np.maximum(linked[10, 4:32], 170)
        self.assertIs(sale_amount_agrees(linked, expected), True)

    def test_sale_coin_alignment_needs_same_image_detector_and_line_before_dispatch(self):
        # PC at Mande. Values, field coordinates and scores refer to the
        # three independent post-stop observations. Buttons, city, labels,
        # wallet and initial cargo below are controlled test inputs.
        # Two reads on the same picture can repeat an error. Keep every
        # pixel classifier active for both the true amount and all 54 faults.
        original = "413451"
        wrong_reads = [original[:i] + c + original[i+1:] for i, true in enumerate(original)
                       for c in "0123456789" if c != true]
        for mode in ("ok", "wrong_field", "wrong_line", "weak_field", "weak_line",
                     "clipped", "no_field", "no_line", "extra_box", "leading", "weak_number",
                     "sign", "minus", "weak_profit", "profit_coin", "coin_outside",
                     "no_coin", "margin", "extra_stroke", "stop", "pending", "bad_capacity",
                     "unselected", "mixed_selection", "different_amount", "pending_line", "stop_line",
                     original, *wrong_reads):
            paired = mode.isdecimal()
            reading = mode if paired else original
            state = dict(current_city="曼德矿场", trade_phase="sell", active_leg_index=0,
                         sell_page_cargo={"used": 857, "capacity": 1096},
                         result={"summary": {"legs": [{"buy_city": "远星大桥", "sell_city": "曼德矿场"}]}})
            ctx = Mock()
            ctx.tasker.stopping = False
            image = _sale_frame()
            mark = dict(text="5", box=[1163, 575, 14, 13], score=.088642)
            amount = dict(text=reading, box=[1183, 570, 61, 23], score=.999645)
            if mode == "leading":
                mark["score"] = .91
            if mode == "weak_number":
                amount["score"] = .72
            if mode == "different_amount":
                amount["text"] = "413491"
            if mode == "coin_outside":
                mark["box"] = [1179, 575, 14, 13]
            if mode == "no_coin":
                image[565:595, 1135:1182] = 0
            if mode == "extra_stroke":
                image[578:580, 1151:1157] = 255
            cart = [
                dict(text="预计卖出", box=[879, 91, 88, 24], score=.999),
                dict(text="卖出", box=[1050, 633, 48, 27], score=.9999),
                dict(text="857−852/1095" if mode == "bad_capacity" else "857−852/1096",
                     box=[1129, 387, 116, 17], score=.956590),
                dict(text="全部取消", box=[1160, 89, 69, 24], score=.999),
                dict(text="5.0%", box=[1202, 504, 46, 22], score=.9993),
                dict(text="利润", box=[866, 536, 40, 22], score=.9999),
                dict(text="卖出总价（税后）", box=[868, 573, 129, 19], score=.9743),
                dict(text="160754", box=[1187, 540, 58, 17], score=.6 if mode == "weak_profit" else .999825),
                mark, amount,
            ]
            if mode == "profit_coin":
                cart.append(dict(mark, box=[1163, 542, 14, 13]))
            if mode == "unselected":
                cart[3]["text"] = "全部卖出"
            if mode == "mixed_selection":
                cart.append(dict(cart[3], text="全部卖出"))
            if mode == "sign":
                cart.append(dict(text="-", box=[1151, 578, 7, 4], score=.21))
            seen = []

            def recognize(name, observed, overrides):
                self.assertIs(observed, image)
                if name == "ManualTwoCityCheckoutSellLocation":
                    return detail([dict(text="曼德矿场", box=[217, 602, 74, 18], score=.999)])
                if name == "ManualTwoCityCheckoutSell":
                    return detail(cart)
                roi = overrides[name]["roi"]
                self.assertEqual(roi, [1135, 563, 136, 35])
                only = bool(overrides[name].get("only_rec"))
                seen.append(only)
                if only:
                    if mode == "pending_line":
                        state["transaction_verification_required"] = True
                    if mode == "stop_line":
                        ctx.tasker.stopping = True
                    line = dict(text="413481" if mode == "wrong_line" else reading,
                                box=[1136, 563, 135, 35] if mode == "clipped" else roi,
                                score=.70 if mode == "weak_line" else .987523)
                    return detail([] if mode == "no_line" else [line])
                if mode == "stop":
                    ctx.tasker.stopping = True
                if mode == "pending":
                    state["transaction_verification_required"] = True
                field = dict(text=reading if mode != "wrong_field" else "413491",
                             box=[1198, 571, 46, 20] if mode == "margin" else [1183, 571, 61, 20],
                             score=.70 if mode == "weak_field" else .999576)
                rows = [] if mode == "no_field" else [field]
                if mode == "extra_box":
                    rows.append(mark)
                if mode == "minus":
                    rows.append(dict(text="-", box=[1151, 578, 7, 4], score=.99))
                return detail(rows)

            ctx.run_recognition.side_effect = recognize
            with (self.subTest(mode=mode), patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
                  patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload"),
                  patch.object(trade.time, "sleep"), patch.object(trade, "_manual_two_city_click") as tap,
                  patch.object(trade, "_manual_two_city_read_sell_wallet", return_value=1200000),
                  patch.object(trade, "_manual_two_city_screencap", return_value=image) as capture,
                  # Only the non-paired cases simulate rejection by the
                  # original 11px shapes. Coin and native digits are real.
                  nullcontext() if paired else
                  patch("maa_resonance.logic.numeric_glyphs.matches_numeric_strip", return_value=False)):
                result = trade.ManualTwoCityBusinessSubmitTradeAction().run(ctx, params(side="sell", retry=False))
                if mode in ("ok", original):
                    self.assertTrue(result, state.get("terminal_reason"))
                    self.assertEqual(seen, [False] if paired else [False, True])
                    capture.assert_called_once()
                    tap.assert_called_once_with(ctx, (1074, 646), 0)
                    self.assertEqual(state["trade_preview"]["total"], 413451)
                    self.assertEqual(state["trade_preview"]["profit"], 160754)
                    self.assertTrue(state["trade_preview"]["dispatched"])
                else:
                    self.assertFalse(result)
                    tap.assert_not_called()
                    self.assertNotIn("trade_preview", state)
                    if mode in ("stop", "pending"):
                        self.assertEqual(seen, [False])
                    if mode in ("pending_line", "stop_line"):
                        self.assertEqual(seen, [False, True])
                    if mode in ("leading", "weak_number", "coin_outside", "no_coin", "extra_stroke", "sign",
                                "unselected", "mixed_selection", "different_amount"):
                        self.assertEqual(seen, [])
