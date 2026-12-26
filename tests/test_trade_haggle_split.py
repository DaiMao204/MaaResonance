"""Issue #26. Only the two redacted PC OCR regions are retained.
Geometry for the icon is approximate. Buy labels and all conflicts are simulated.
"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_trade_runtime_fix import trade


def box(text, xywh, score=.99):
    return {"text": text, "box": xywh, "score": score}


DIGITS = [box("7", [996, 457, 10, 11], .987517), box(".4%", [1003, 453, 40, 20], .989252)]
ICONS = [box("A", [871, 454, 14, 18], .4456), box("A", [883, 449, 13, 14], .5073)]
LABEL = box("抬价幅度7.4%", [905, 448, 139, 27], .994298)


class HaggleSplitTest(unittest.TestCase):
    def read(self, digits, row):
        frame = object()

        def capture(*args, snapshots, **kwargs):
            snapshots.append(frame)
            return SimpleNamespace(hit=True, all_results=digits)

        def reread(context, name, expected, image, **kwargs):
            self.assertIs(image, frame)
            return SimpleNamespace(hit=True, all_results=row)

        with patch.object(trade, "_manual_two_city_ocr_detail", side_effect=capture) as first, \
                patch.object(trade, "_manual_two_city_ocr_detail_from_image", side_effect=reread) as second:
            value = trade._manual_two_city_read_buy_haggle_percent(None)
        first.assert_called_once()
        self.assertLessEqual(second.call_count, 1)
        return value

    def test_issue_26_and_buy_counterpart(self):
        self.assertEqual(self.read(DIGITS, ICONS + [LABEL]), 7.4)
        self.assertEqual(self.read(DIGITS[::-1], [dict(LABEL, text="砍价幅度7.4%")]), 7.4)

    def test_no_inference_from_partial_ambiguous_or_unrelated_rows(self):
        first, last = DIGITS
        for digits, row in (
            (DIGITS, []),
            (DIGITS, [dict(LABEL, text="税率7.4%")]),
            (DIGITS, [dict(LABEL, text="抬价幅度7.5%")]),
            (DIGITS, [dict(LABEL, text="0%>7.4%")]),
            (DIGITS, [dict(LABEL, score=.65)]),
            (DIGITS, [dict(LABEL, box=[905, 478, 139, 20])]),
            (DIGITS, [dict(LABEL, box=[855, 448, 120, 27])]),
            (DIGITS, [LABEL, dict(LABEL, text="砍价幅度7.4%")]),
            (DIGITS, [LABEL, dict(ICONS[0], text="1")]),
            (DIGITS, [LABEL, dict(ICONS[0], box=[1000, 453, 12, 17])]),
            (DIGITS + [dict(ICONS[0], text="0")], [LABEL]),
            ([dict(first, score=.71), last], [LABEL]),
            ([first, dict(last, score=.43)], [LABEL]),
            ([first, dict(last, box=[1033, 453, 40, 20])], [LABEL]),
            ([first, dict(last, box=[1003, 475, 40, 20])], [LABEL]),
            ([first, dict(last, text="4%")], [LABEL]),
        ):
            with self.subTest(digits=digits, row=row):
                self.assertIsNone(self.read(digits, row))
