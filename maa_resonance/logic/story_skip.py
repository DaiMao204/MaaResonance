from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from maa_resonance.logic.numeric_ocr import trusted_entry

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None


STORY_HUD_KEYWORDS = ("回顾", "隐藏", "自动", "跳过")
STORY_DEFAULT_SKIP_POINT = (1190, 36)
STORY_TOP_Y_MAX = 100

CHOICE_X1 = 357
CHOICE_X2 = 922
CHOICE_Y1 = 150
CHOICE_Y2 = 560
CHOICE_CENTER_X = 640
CHOICE_MIN_HEIGHT = 40
CHOICE_MAX_HEIGHT = 95
CHOICE_X_TOLERANCE = 28


def _entry_text(entry: Any) -> str:
    if isinstance(entry, dict):
        return str(entry.get("text") or "").strip()
    return str(getattr(entry, "text", "") or "").strip()


def _entry_box(entry: Any) -> tuple[int, int, int, int]:
    if isinstance(entry, dict):
        box = entry.get("box")
        if isinstance(box, (list, tuple)) and len(box) >= 4:
            return int(box[0]), int(box[1]), int(box[2]), int(box[3])
        return (
            int(entry.get("x", 0) or 0),
            int(entry.get("y", 0) or 0),
            int(entry.get("w", 0) or 0),
            int(entry.get("h", 0) or 0),
        )
    box = getattr(entry, "box", None)
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        return int(box[0]), int(box[1]), int(box[2]), int(box[3])
    return (0, 0, 0, 0)


def _entry_center(entry: Any) -> tuple[int, int]:
    x, y, w, h = _entry_box(entry)
    return int(round(x + w / 2.0)), int(round(y + h / 2.0))


def has_story_hud(top_entries: list[dict[str, Any]]) -> bool:
    """Return True when top HUD entries indicate an active story dialogue screen."""
    hits: set[str] = set()
    skip_top_hit = False
    for entry in top_entries:
        if not trusted_entry(entry):
            continue
        text = _entry_text(entry)
        if not text:
            continue
        cx, cy = _entry_center(entry)
        if cy > STORY_TOP_Y_MAX:
            continue
        for kw in STORY_HUD_KEYWORDS:
            if kw in text:
                hits.add(kw)
                if kw == "跳过" and cx >= 1000:
                    skip_top_hit = True
    return skip_top_hit or len(hits) >= 2


def find_story_skip_point(top_entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Locate the top-right '跳过' button when story HUD is present."""
    for entry in top_entries:
        text = _entry_text(entry)
        if "跳过" not in text or not trusted_entry(entry):
            continue
        cx, cy = _entry_center(entry)
        if cy <= STORY_TOP_Y_MAX and cx >= 1000:
            # Story replay can merge 自动、连播、跳过 into one OCR box.
            # Its center hits 连播. The actual skip control stays on the right.
            if cx < 1140 or "连播" in text or "自动" in text:
                return STORY_DEFAULT_SKIP_POINT
            return cx, cy
    if has_story_hud(top_entries):
        return STORY_DEFAULT_SKIP_POINT
    return None


def find_story_confirm_point(center_entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Require skip-specific copy and exactly one affirmative button."""
    # Weak text cannot authorize a tap. Keep it for detecting purchase prompts.
    text = "".join("".join(_entry_text(entry).split()) for entry in center_entries)
    intent = "".join("".join(_entry_text(e).split()) for e in center_entries if trusted_entry(e, min_score=.7))
    if not re.search(r"跳过(?:当前|本段|这段|本次|本节|此段)?(?:的)?(?:剧情|对话|动画|故事|演出)", intent):
        return None
    if any(token in text for token in ("桦石", "消耗", "购买", "支付", "花费", "兑换", "付费", "不确定", "不跳过")):
        return None
    buttons = []
    cancels = []
    for entry in center_entries:
        label = "".join(_entry_text(entry).split())
        if label in ("确认", "确定", "确认跳过", "确定跳过"):
            if not trusted_entry(entry, min_score=.7):
                return None
            buttons.append(_entry_center(entry))
        elif label == "取消":
            cancels.append(_entry_center(entry))
    if len(buttons) != 1:
        return None
    cx, cy = buttons[0]
    if not (360 <= cy <= 588 and 300 <= cx <= 1020):
        return None
    if cancels and (len(cancels) != 1 or cancels[0][0] >= cx or abs(cancels[0][1] - cy) > 24):
        return None
    return cx, cy


def _ordinary_dialogue(top_entries: list[dict[str, Any]], center_entries: list[dict[str, Any]]) -> bool:
    """Require a readable dialogue line and actual skip control before ignoring a rim artifact."""
    controls = set()
    for entry in top_entries:
        x, y = _entry_center(entry)
        if y > STORY_TOP_Y_MAX or not trusted_entry(entry, min_score=.7):
            continue
        for word in STORY_HUD_KEYWORDS:
            if word in _entry_text(entry) and (word != "跳过" or x >= 1000):
                controls.add(word)
    if "跳过" not in controls or len(controls) < 3:
        return False
    dialogue = False
    for entry in center_entries:
        x, y = _entry_center(entry)
        text = _entry_text(entry)
        # Even a single weak reply or ellipsis can belong to a sliding option.
        if 220 <= y <= 520 and CHOICE_X1 <= x <= CHOICE_X2 and text:
            return False
        if 575 <= y <= 610 and trusted_entry(entry, min_score=.7) and re.search(r"[\u4e00-\u9fff]", text):
            dialogue = True
    return dialogue


def _dialogue_advance_visible(image: Any, entries: Sequence[dict[str, Any]]) -> bool:
    """Distinguish bright costume edges from reply bars during spoken dialogue."""
    if np is None or getattr(image, "shape", ()) != (720, 1280, 3):
        return False
    if not any(250 <= _entry_center(e)[0] <= 490 and 546 <= _entry_center(e)[1] <= 574
               and trusted_entry(e, min_score=.8) and re.search(r"[\u4e00-\u9fff]", _entry_text(e))
               for e in entries):
        return False
    # The animated advance arrow moves a few pixels sideways. A partial
    # option border anywhere in the list still vetoes the skip.
    arrow = image[645:685, 1060:1110].min(axis=2) > 210
    ys, xs = np.nonzero(arrow)
    if not (80 <= len(xs) <= 155 and 12 <= int(xs.max()-xs.min()) <= 20
            and 14 <= int(ys.max()-ys.min()) <= 22 and abs(float(ys.mean()) - 20) <= 3):
        return False
    white = image[CHOICE_Y1:CHOICE_Y2, CHOICE_X1:CHOICE_X2].min(axis=2) >= 195
    return bool(white.mean(axis=1).max() < .2)


def _confirmed_choice_gap(
    points: list[tuple[int, int]], fragments: list[tuple[int, int]], entries: Sequence[dict[str, Any]],
) -> bool:
    """An extra rim can be scenery only if it fits between regular, legible rows."""
    if len(points) < 2:
        return False
    centers = [y for _, y in points]
    pitches = [b - a for a, b in zip(centers, centers[1:])]
    if not all(85 <= pitch <= 96 for pitch in pitches):
        return False
    # A full row is 65–66px high at 720p. Even a clipped neighbouring row
    # can start half a row above its expected center.
    for top, bottom in fragments:
        if not any(max(abs(y - top), abs(y - bottom)) < min(pitches) - 34 for y in centers):
            return False
    matched = set()
    for entry in entries:
        x, y = _entry_center(entry)
        if not (CHOICE_X1 <= x <= CHOICE_X2 and 220 <= y <= 520 and _entry_text(entry)):
            continue
        row = min(centers, key=lambda cy: abs(y - cy))
        if abs(y - row) > 24:
            return False
        if abs(x - CHOICE_CENTER_X) <= 130 and trusted_entry(entry, min_score=.7):
            matched.add(row)
    return len(matched) == len(points)


def _choice_rows(
    image: Any, *, ordinary_dialogue: bool = False, entries: Sequence[dict[str, Any]] = (),
) -> list[tuple[int, int]] | None:
    """None means a possible partial list. Never reindex the remaining rows."""
    if np is None or image is None:
        return []
    arr = np.asarray(image)
    pad = CHOICE_X_TOLERANCE
    if arr.ndim != 3 or arr.shape[0] < CHOICE_Y2 or arr.shape[1] < CHOICE_X2 + pad:
        return []
    roi = arr[CHOICE_Y1:CHOICE_Y2, CHOICE_X1 - pad:CHOICE_X2 + pad, :3]
    lo, hi = roi.min(axis=2), roi.max(axis=2)
    white = (lo >= 195) & (hi - lo <= 35)
    # The outer rims are beyond both the speech bubble and the arrow.
    # Long text can fill the entire interior, even next to the bubble.
    # The two bars can slide in independently. Match both rims at the same
    # offset, then measure the bubble and text using each band's best offset.
    width = CHOICE_X2 - CHOICE_X1
    starts = sorted(range(0, 2 * pad + 1, 2), key=lambda x: abs(x - pad))
    rims = np.stack([
        (white[:, x + 6:x + 15].mean(axis=1) >= .7)
        & (white[:, x + width - 12:x + width - 4].mean(axis=1) >= .7)
        for x in starts
    ])
    rows = np.flatnonzero(rims.any(axis=0))
    if not rows.size:
        return []

    def measure(start: int, end: int):
        height = end - start
        coverage = rims[:, start:end].sum(axis=1)
        x = starts[int(coverage.argmax())]
        middle = slice(start + height // 4, end - height // 4)
        dark = hi[middle, x:x + width] < 135
        bubble = dark[:, 15:52].mean() > 0.18
        arrow = dark[:, -37:-12].mean() > 0.06
        text = dark[:, 54:-45].sum() >= 16
        borders = white[start:end, x:x + width].mean(axis=1) >= 0.72
        framed = borders[:10].sum() >= 4 and borders[-10:].sum() >= 4
        return bubble, arrow, text, framed, coverage.max()

    points = []
    fragments = []
    strong_rows = True
    for band in np.split(rows, np.flatnonzero(np.diff(rows) > 4) + 1):
        start, end = int(band[0]), int(band[-1]) + 1
        height = end - start
        if height < 8:
            continue
        bubble, arrow, text, framed, coverage = measure(start, end)
        if not framed and height >= CHOICE_MIN_HEIGHT:
            # A white costume can extend both thin rims well past one edge.
            # Locate the two full-width borders independently of that offset.
            # Keep the interior intact: long lines can break the white run.
            wide = np.flatnonzero(white[start:end, pad:pad + width].mean(axis=1) >= .72)
            if wide.size:
                first, last = start + int(wide[0]), start + int(wide[-1]) + 1
                span = last - first
                # A real bar spans 65–66 pixels on both 720p clients. Only
                # correct one connected end, never split a merged list or
                # rescue a partial bar from the middle of a bright panel.
                if 60 <= span <= 72 and min(first - start, end - last) <= 3:
                    icon, pointer, ink, frame, coverage = measure(first, last)
                    if icon and pointer and ink and frame and coverage >= .85 * span:
                        points.append((CHOICE_CENTER_X, CHOICE_Y1 + (first + last) // 2))
                        continue
                    if icon or pointer or (frame and ink):
                        return None
        if not (bubble or arrow or (framed and text)):
            continue
        if not (CHOICE_MIN_HEIGHT <= height <= CHOICE_MAX_HEIGHT and framed and bubble and text):
            # Scenery can mimic both thin rims and the left dark bubble.
            # Defer only short, unframed fragments until the entire list is known.
            if (bubble and not arrow and not framed
                    and (height < CHOICE_MIN_HEIGHT // 2 or (height < 30 and coverage < height / 2))
                    and white[start:end, pad:pad + width].mean(axis=1).max() < .5):
                fragments.append((CHOICE_Y1 + start, CHOICE_Y1 + end))
                continue
            return None
        strong_rows = strong_rows and arrow and 60 <= height <= 72 and coverage >= .85 * height
        points.append((CHOICE_CENTER_X, CHOICE_Y1 + (start + end) // 2))
    if fragments:
        if not points:
            if not (ordinary_dialogue and len(fragments) == 1
                    and white[:, pad:pad + width].mean(axis=1).max() < .5):
                return None
        elif not strong_rows or not _confirmed_choice_gap(points, fragments, entries):
            return None
    return points


def detect_dialogue_choices(image: Any) -> list[tuple[int, int]]:
    """Return only complete choice lists in visual order."""
    return _choice_rows(image) or []


def _missing_choice_row(entries: list[dict[str, Any]], choices: list[tuple[int, int]]) -> bool:
    """A centered line outside the detected bars can reveal a clipped option."""
    unmatched = []
    for entry in entries:
        # A weak neighbouring line can veto reindexing, but never authorizes a
        # click. Short replies like “好” can also be a complete first option.
        if not trusted_entry(entry, min_score=.5 if choices else .7):
            continue
        x, y = _entry_center(entry)
        if abs(x - CHOICE_CENTER_X) > 130 or not 220 <= y <= 500:
            continue
        if any(abs(y - cy) <= 40 for _, cy in choices):
            continue
        text = _entry_text(entry)
        if not re.search(r"[\u4e00-\u9fff]{2}", text):
            if not (re.search(r"[\u4e00-\u9fff]|…|\.{3}", text)
                    and any(60 <= abs(y - cy) <= 120 for _, cy in choices)):
                continue
        if choices or any(60 <= abs(y - other) <= 120 for other in unmatched):
            return True
        unmatched.append(y)
    return False


def plan_story_skip_step(
    image: Any,
    top_entries: list[dict[str, Any]],
    center_entries: list[dict[str, Any]] = (),
    *,
    choice_index: int = 0,
) -> dict[str, Any]:
    """Plan the next action while skipping story dialogue."""
    confirm_point = find_story_confirm_point(list(center_entries))
    if confirm_point is not None:
        return {
            "action": "click",
            "reason": "confirm_skip",
            "point": confirm_point,
        }

    # A modal can leave the previous story HUD visible behind it.
    if any("".join(_entry_text(e).split()) in ("确定", "确认", "取消", "不确定", "确认跳过", "确定跳过")
           for e in center_entries):
        return {"action": "stop", "reason": "unverified_dialog"}

    ordinary = _ordinary_dialogue(top_entries, center_entries)
    choices = _choice_rows(image, ordinary_dialogue=ordinary, entries=center_entries)
    if not has_story_hud(top_entries):
        # A missed top bar must not count towards the exit streak while the
        # dialogue is still visible. Never select an option on visual evidence alone.
        if choices or (choices is None and _missing_choice_row(center_entries, [])):
            return {"action": "wait", "reason": "unverified_choice_hud"}
        return {
            "action": "exit",
            "reason": "not_in_story",
        }

    if choices is None and ordinary and _dialogue_advance_visible(image, center_entries):
        skip = find_story_skip_point(top_entries)
        if skip is not None:
            return {"action": "click", "reason": "dialogue_skip", "point": skip}
    if choices is None or _missing_choice_row(center_entries, choices):
        return {"action": "wait", "reason": "partial_choices"}
    if choices:
        idx = max(0, min(choice_index, len(choices) - 1))
        return {
            "action": "click",
            "reason": "select_choice",
            "point": choices[idx],
            "choice_count": len(choices),
        }

    skip_point = find_story_skip_point(top_entries)
    if skip_point is not None:
        return {
            "action": "click",
            "reason": "click_skip",
            "point": skip_point,
        }

    return {
        "action": "wait",
        "reason": "story_hud_transition",
    }
