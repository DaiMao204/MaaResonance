from __future__ import annotations

import re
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


def _choice_rows(image: Any) -> list[tuple[int, int]] | None:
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
    points = []
    for band in np.split(rows, np.flatnonzero(np.diff(rows) > 4) + 1):
        start, end = int(band[0]), int(band[-1]) + 1
        height = end - start
        if height < 8:
            continue
        x = starts[int(rims[:, start:end].sum(axis=1).argmax())]
        middle = slice(start + height // 4, end - height // 4)
        dark = hi[middle, x:x + width] < 135
        bubble = dark[:, 15:52].mean() > 0.18
        arrow = dark[:, -37:-12].mean() > 0.06
        text = dark[:, 54:-45].sum() >= 16
        borders = white[start:end, x:x + width].mean(axis=1) >= 0.72
        framed = borders[:10].sum() >= 4 and borders[-10:].sum() >= 4
        if not (bubble or arrow or (framed and text)):
            continue
        if not (CHOICE_MIN_HEIGHT <= height <= CHOICE_MAX_HEIGHT and framed and bubble and text):
            return None
        points.append((CHOICE_CENTER_X, CHOICE_Y1 + (start + end) // 2))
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

    choices = _choice_rows(image)
    if not has_story_hud(top_entries):
        # A missed top bar must not count towards the exit streak while the
        # dialogue is still visible. Never select an option on visual evidence alone.
        if choices or (choices is None and _missing_choice_row(center_entries, [])):
            return {"action": "wait", "reason": "unverified_choice_hud"}
        return {
            "action": "exit",
            "reason": "not_in_story",
        }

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
