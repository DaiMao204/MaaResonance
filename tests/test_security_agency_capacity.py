"""#102 MuMu full-prison response and PC-sized layout perturbations."""
import unittest

from tests.test_security_agency_arrest import VICTORY, panel, row, run_frames


NOTICE = "囚犯已达上限，无法逮捕"
RESULT = [*VICTORY, row("MVP", 97, 493, 51, 21)]


def toast(text=NOTICE, *, offset=0, score=.997):
    return [row(text, 512 + offset, 348, 257, 24, score=score)]


class ArrestCapacityTests(unittest.TestCase):
    def check(self, frames, expected, **options):
        ok, taps, _ = run_frames(frames, **options)
        self.assertEqual(ok, expected)
        self.assertEqual([name for name, _ in taps], ["TapArrest"])

    def test_two_clear_notices_skip_only_this_arrest_and_wait_for_victory(self):
        for offset in (0, 4):
            for mode in ("auto_one", "auto_max"):
                first = toast(offset=offset)
                second = toast(NOTICE.replace("，", ","), score=.996, offset=offset)
                self.check([[], first, second, first + RESULT, RESULT], True, mode=mode)
                self.check([first, second, RESULT], True, mode=mode)

    def test_an_incomplete_or_conflicting_notice_cannot_enable_an_input(self):
        for noise in (toast(score=.69), toast(score=None), toast(offset=128), toast("囚犯已达上限"),
                      toast("无法逮捕"), toast("囚犯未达上限，无法逮捕"), []):
            self.check([noise, noise, RESULT], False)
            self.check([toast(), noise, RESULT], False)
        self.check([toast(), panel(), RESULT], False)
        self.check([toast() + panel(), RESULT], False)
        self.check([toast(), None, RESULT], False)
        self.check([toast(), toast(), None], False)
        for at in range(1, 5):
            self.check([toast(), toast(), RESULT], False, stop_on=at)

    def test_no_modal_hub_loading_or_partial_victory_can_release_next(self):
        for blocked in (toast() + RESULT, panel() + RESULT, [row("最多", 871, 365)] + RESULT,
                        [row("取消", 290, 530), row("确认", 945, 530)] + RESULT,
                        [row("城市悬赏任务", 500, 100)], [row("95%", 650, 360)], VICTORY, []):
            self.check([toast(), toast()] + [blocked] * 10, False)

    def test_capacity_after_max_is_not_a_valid_quantity_receipt(self):
        ok, taps, _ = run_frames([panel(), toast(), toast(), RESULT], mode="auto_max")
        self.assertFalse(ok)
        self.assertEqual([name for name, _ in taps], ["TapArrest", "MaxWarrant"])
