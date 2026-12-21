"""Package 102. A partial EXCHANGE can only follow a complete, stationary, independently matched button."""
import unittest

from tests.test_fuming_button import split, visible
from tests.test_fuming_moving_shelf import ITEM, run_shelf, shelf


def views(*, scale=1, movement=3, **fields):
    def make(y, suffix, **overrides):
        entries, frame = split(y, scale=scale, name=ITEM[1:], **overrides)
        entries = [entry for entry in entries if entry["text"] not in ("EXCHAN", "NGI")]
        if suffix:
            entries[0]["box"][1] += 1  # OCR's item center moved one pixel more than its actual button
            entries += [
                dict(text="EYC", box=[1138, y-56, 22, 7], score=.595534),
                dict(text="HANGE", box=[1173, y-61, 45, 17], score=.975561),
            ]
        else:
            entries.append(dict(text="EXCHANGE", box=[1137, y-60, 78, 14], score=.992819))
        return entries, frame

    return shelf(340, name="持" + ITEM[1:]), make(385, False), make(385 + movement, True, **fields)


def rejected(frames, **kwargs):
    trace = [*frames, *([frames[-1]] * (6-len(frames)))]
    return run_shelf(trace, **kwargs)["taps"]


class TrackedButtonTest(unittest.TestCase):
    def test_suffix_needs_a_prior_full_button_and_same_frame_reference_each_time(self):
        for scale in (1, 1.5, 2):
            with self.subTest(scale=scale):
                anchor, first, tail = views(scale=scale)
                self.assertFalse(visible(tail))
                result = run_shelf([anchor, first, tail])
                self.assertTrue(result["ok"])
                self.assertEqual(result["taps"], [(1178, 336), (983, 534)])
                self.assertEqual((result["submitted"], result["receipts"]), (1, 1))
                self.assertEqual(rejected([anchor, tail]), [])
                self.assertEqual(rejected([anchor, first, ([], tail[1]), tail]), [])
                for idx in (1, 2):
                    frames = [anchor, first, tail]
                    entries, image = frames[idx]
                    frames[idx] = [e for e in entries if e["box"][1] != 191], image
                    self.assertEqual(rejected(frames), [])

    def test_no_motion_no_artwork_no_conflicting_suffix(self):
        self.assertEqual(rejected(views(movement=4)), [])
        anchor, first, tail = views()
        entries, frame = tail
        for bad in (dict(text="IANGI"), dict(score=.4), dict(score=None), dict(box=[1160, 326, 40, 14])):
            self.assertEqual(rejected([anchor, first, (entries[:-1] + [dict(entries[-1], **bad)], frame)]), [])
        for extra in (entries[-1], dict(entries[-1], text="取消", score=.7), dict(entries[-1], score=.3)):
            self.assertEqual(rejected([anchor, first, (entries + [extra], frame)]), [])
        for begin, end in ((302, 318), (330, 342), (354, 370), (160, 240)):
            damaged = frame.copy()
            damaged[begin:end, 1128:1228] = 0
            self.assertEqual(rejected([anchor, first, (entries, damaged)]), [])

    def test_exact_dialog_and_single_submission_still_required(self):
        for change in (dict(price="93.1k/15"), dict(price="93.2k/150"), dict(medal="gold"),
                       dict(output=2), dict(badge="当日剩余1次"), dict(badge="本周剩余2次")):
            self.assertEqual(rejected(views(**change)), [])
        trace = list(views())
        self.assertEqual(run_shelf(trace, reserve=93000)["taps"], [])
        self.assertEqual(run_shelf(trace, popup=False)["taps"], [(1178, 336)])
        for change in (dict(item_name=ITEM[1:]), dict(exchange_medal="gold_medal"),
                       dict(exchange_quote=((15,), 1))):
            result = run_shelf(trace, popup=change)
            self.assertEqual(result["taps"], [(1178, 336), (349, 534)])
            self.assertEqual(result["submitted"], 0)
        failed = run_shelf(trace, delivered=False)
        self.assertEqual((failed["submitted"], failed["receipts"], failed["bought"]), (1, 1, []))
