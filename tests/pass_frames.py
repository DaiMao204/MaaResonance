"""Battle Pass screen sequences. Frames advance independently of the tap recorder."""
import numpy as np

from maa_resonance.logic.daily_routine import (
    PASS_BOTTOM_TABS_ROI, PASS_CLAIM_ALL_ROI, PASS_HEADER_ROI, PASS_TASK_SUBTABS_ROI,
    REWARD_POPUP_HINT_ROI, REWARD_POPUP_TITLE_ROI,
)


def tab_image(tab, image=None):
    """Synthetic highlights using the existing 1280×720 BGR reference regions."""
    image = np.zeros((720, 1280, 3), dtype=np.uint8) if image is None else image.copy()
    if tab in ("rewards", "conflict"):
        image[655:695, 365:405] = 252
    if tab in ("daily", "weekly", "conflict", "mixed"):
        image[655:695, 760:810] = 246
        if tab in ("daily", "mixed"):
            image[135:175, 380:460] = (220, 236, 253)
        if tab in ("weekly", "mixed"):
            image[135:175, 820:880] = (220, 236, 253)
    return image


# Both devices, local candidate 118 DailyClaim. Header and tab OCR came from
# separate frames. The pixel highlights and their timing are simulated.
PASS_OCR = {
    "pc": {
        PASS_HEADER_ROI: [dict(text="环游手册等级", score=.999043, box=[440, 43, 125, 23])],
        PASS_BOTTOM_TABS_ROI: [
            dict(text="环游手册", score=.99911, box=[419, 655, 104, 27]),
            dict(text="任务列表", score=.998739, box=[646, 647, 119, 41]),
        ],
        PASS_TASK_SUBTABS_ROI: [
            dict(text="每日任务每天05：00刷新", score=.962985, box=[469, 141, 253, 23]),
            dict(text="每周任务每周一05：00刷新", score=.973584, box=[891, 140, 275, 26]),
        ],
    },
    "adb": {
        PASS_HEADER_ROI: [dict(text="环游手册等级", score=.99881, box=[441, 43, 124, 25])],
        PASS_BOTTOM_TABS_ROI: [
            dict(text="环游手册", score=.998542, box=[429, 654, 93, 27]),
            dict(text="√任务列表", score=.862898, box=[646, 648, 120, 37]),
        ],
        PASS_TASK_SUBTABS_ROI: [
            dict(text="每日任务每天05：00刷新", score=.957289, box=[471, 140, 250, 25]),
            dict(text="每周任务 每周一05：00刷新", score=.924816, box=[894, 138, 269, 27]),
        ],
    },
}


def pass_frame(tab="daily", *, button=(), title=(), hints=(), ready=True, device="pc"):
    rows = dict(PASS_OCR[device])
    if not ready:
        rows[PASS_HEADER_ROI] = rows[PASS_TASK_SUBTABS_ROI] = []
    rows[PASS_CLAIM_ALL_ROI] = button
    rows[REWARD_POPUP_TITLE_ROI] = title
    rows[REWARD_POPUP_HINT_ROI] = hints
    return tab_image(tab), rows


class PassReplay:
    """A scripted pass carousel. The input recorder never changes the observed page."""

    def __init__(self, count, *, claims=False, retry_title=False, blank_frames=0):
        self.frames = []
        self.index = -1
        self.slot = 0
        self.rows = {}
        self.last_probe = False
        idle = pass_frame("rewards")
        self.frames.extend([(0, (tab_image(None), {}))] * blank_frames)
        for slot in range(count):
            self.frames.append((slot, idle))  # first page / sidebar switch
            if slot == 0 and retry_title:
                self.frames.append((slot, idle))
            # Tasks source, destination, daily source and two reads, weekly source.
            pages = [idle] + [pass_frame()] * 5
            for tab in ("weekly", "rewards"):
                target = pass_frame(tab)
                pages.append(target)
                if claims:
                    row = (dict(text="键领取", box=[1121, 656, 66, 24], score=.98) if tab == "weekly"
                           else dict(text="一键领取", box=[1120, 654, 66, 26], score=.99))
                    pages.extend([pass_frame(tab, button=[row])] * 2)
                    pages.append(pass_frame(None, title=[dict(text="获得物品", score=.99, box=[550, 90, 100, 26])]))
                pages.extend([target] * 3)  # empty twice, next source or sidebar
            self.frames.extend((slot, page) for page in pages)

    def capture(self, _ctx):
        self.index += 1
        self.last_probe = self.index >= len(self.frames)
        self.slot, (frame, self.rows) = self.frames[min(self.index, len(self.frames) - 1)]
        image = frame.copy()
        image[495:545, 96:258] = 50 * (self.slot + 1)
        return image
