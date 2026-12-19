"""Pure logic helpers for mainline quest tracking, target offset, and city search."""
from __future__ import annotations

import re
from typing import Any

from maa_resonance.logic.numeric_ocr import trusted_entry

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

SCREEN_WIDTH = 1280
SCREEN_HEIGHT = 720

CITY_INTERACTIVE_ROI = (0, 20, 1280, 620)
TOP_RIGHT_TASK_PANEL_ROI = (960, 110, 320, 200)
LOBBY_RIGHT_PANEL_ROI = (900, 290, 380, 310)

EXCLUDED_HUD_ZONES: tuple[tuple[int, int, int, int], ...] = (
    TOP_RIGHT_TASK_PANEL_ROI,
    (0, 565, 420, 155),  # bottom-left city development & reputation bar
    (0, 0, 380, 48),     # top-left back / train-home / manual buttons strip (icon near y>=54 can still match)
)

CITY_QUEST_TO_AVATAR_OFFSET = (-42, 42)
DEFAULT_ICON_MIN_SCORE = 0.70
PULSE_RETRY_DELAY_SEC = 0.48

# Gentle horizontal pans to inspect off-screen parts of large cities, then recenter.
CITY_PAN_SWIPES: tuple[tuple[int, int, int, int], ...] = (
    (880, 360, 540, 360),   # pan right side into view
    (380, 360, 1040, 360),  # pan across center to left side
    (880, 360, 540, 360),   # return near center
)


def _normalize_box(box: Any) -> tuple[int, int, int, int] | None:
    if box is None:
        return None
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        try:
            x, y, w, h = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            if w > 0 and h > 0:
                return x, y, w, h
        except (TypeError, ValueError):
            return None
    try:
        x = int(getattr(box, "x"))
        y = int(getattr(box, "y"))
        w = int(getattr(box, "w"))
        h = int(getattr(box, "h"))
        if w > 0 and h > 0:
            return x, y, w, h
    except (TypeError, ValueError, AttributeError):
        return None
    return None


def box_center(box: tuple[int, int, int, int]) -> tuple[int, int]:
    """Return integer ``(cx, cy)`` for an ``(x, y, w, h)`` box."""
    x, y, w, h = box
    return int(round(x + w / 2.0)), int(round(y + h / 2.0))


def boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    """Return True when two ``(x, y, w, h)`` rectangles intersect."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by


def is_in_excluded_hud_zone(
    box: tuple[int, int, int, int],
    excluded_zones: tuple[tuple[int, int, int, int], ...] = EXCLUDED_HUD_ZONES,
) -> bool:
    """Check whether the center of ``box`` falls inside any HUD exclusion zone."""
    cx, cy = box_center(box)
    for zx, zy, zw, zh in excluded_zones:
        if zx <= cx < zx + zw and zy <= cy < zy + zh:
            return True
    return False


def compute_city_avatar_target(
    icon_box: tuple[int, int, int, int],
    *,
    offset: tuple[int, int] = CITY_QUEST_TO_AVATAR_OFFSET,
    bounds: tuple[int, int] = (SCREEN_WIDTH, SCREEN_HEIGHT),
    tap_size: int = 24,
) -> tuple[int, int, int, int]:
    """Shift from the top-right quest diamond to the circular NPC/node avatar center."""
    cx, cy = box_center(icon_box)
    dx, dy = int(offset[0]), int(offset[1])
    max_w, max_h = int(bounds[0]), int(bounds[1])
    size = max(4, int(tap_size))
    half = size // 2

    tx = max(half, min(max_w - half - 1, cx + dx))
    # Keep tap below the top-left back/home button bar (y <= 66) so top-edge NPCs don't accidentally hit go_home.
    ty = max(max(half, 74), min(max_h - half - 1, cy + dy))
    return (tx - half, ty - half, size, size)


def is_quest_icon_color_valid(
    image_bgr: Any,
    box: tuple[int, int, int, int],
    *,
    min_red_ratio: float = 0.14,
    min_white_ratio: float = 0.08,
) -> bool:
    """Verify the matched patch contains both vivid red diamond pixels and white book pixels."""
    if np is None or image_bgr is None:
        return True
    arr = np.asarray(image_bgr)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return True

    h_img, w_img = int(arr.shape[0]), int(arr.shape[1])
    x, y, w, h = box
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(w_img, x + w)
    y2 = min(h_img, y + h)
    if x2 <= x1 or y2 <= y1:
        return False

    patch = arr[y1:y2, x1:x2, :3].astype(np.int16)
    b = patch[..., 0]
    g = patch[..., 1]
    r = patch[..., 2]

    red_mask = (r >= 170) & ((r - g) >= 70) & ((r - b) >= 70)
    white_mask = (r >= 205) & (g >= 205) & (b >= 205)

    red_ratio = float(red_mask.mean())
    white_ratio = float(white_mask.mean())
    return red_ratio >= float(min_red_ratio) and white_ratio >= float(min_white_ratio)


def select_best_quest_icon(
    candidates: list[Any],
    *,
    image_bgr: Any = None,
    excluded_zones: tuple[tuple[int, int, int, int], ...] = EXCLUDED_HUD_ZONES,
    min_score: float = DEFAULT_ICON_MIN_SCORE,
) -> dict[str, Any] | None:
    """Pick the highest-scoring valid quest icon candidate outside HUD exclusion zones."""
    parsed: list[tuple[float, tuple[int, int, int, int]]] = []
    for item in candidates or ():
        if isinstance(item, dict):
            box = _normalize_box(item.get("box"))
            raw_score = item.get("score", 0.0)
        else:
            box = _normalize_box(getattr(item, "box", None))
            raw_score = getattr(item, "score", 0.0)
        try:
            score = float(raw_score)
        except (TypeError, ValueError):
            score = 0.0
        if box is None or score < float(min_score):
            continue
        parsed.append((score, box))

    parsed.sort(key=lambda pair: pair[0], reverse=True)
    for score, box in parsed:
        if is_in_excluded_hud_zone(box, excluded_zones=excluded_zones):
            continue
        if image_bgr is not None and not is_quest_icon_color_valid(image_bgr, box):
            continue
        return {
            "box": box,
            "score": score,
            "center": box_center(box),
        }
    return None


def select_mainline_chapter(
    icon_box: tuple[int, int, int, int],
    entries: list[dict[str, Any]],
) -> tuple[int, int, int, int] | None:
    """Accept just the numbered dialogue on the same row as the active quest book."""
    ix, iy = box_center(icon_box)
    if not 1130 <= ix <= 1220:
        return None
    matches = set()
    for entry in entries:
        text = "".join(str(entry.get("text") or "").split())
        if not re.fullmatch(r"\d{1,2}[-－—]\d{1,2}[\u4e00-\u9fff].*", text):
            continue
        if any(w in text for w in ("购买", "消耗", "兑换", "领取")):
            continue
        try:
            if not 0.75 <= float(entry.get("score")) <= 1:
                continue
        except (TypeError, ValueError):
            continue
        box = _normalize_box(entry.get("box") or [entry.get(k) for k in ("x", "y", "w", "h")])
        if box is None:
            continue
        x, y = box_center(box)
        if 780 <= x <= 1070 and 260 <= y <= 690 and 12 <= y - iy <= 55:
            matches.add(box)
    return next(iter(matches)) if len(matches) == 1 else None


def is_agency_menu_without_chapter(entries: list[dict[str, Any]]) -> bool:
    """The regular 交谈 row replaces the numbered quest after the last local encounter."""
    expected = {
        "铁安局": (965, 178),
        "驱逐任务": (832, 324),
        "悬赏任务": (833, 408),
        "案件处理": (835, 492),
        "赴命奖章兑换": (833, 578),
        "交谈": (815, 660),
    }
    seen = set()
    for entry in entries:
        text = "".join(str(entry.get("text") or "").split())
        box = _normalize_box(entry.get("box") or [entry.get(k) for k in ("x", "y", "w", "h")])
        if not text or not box:
            continue
        x, y = box_center(box)
        if 720 <= x <= 1210 and 260 <= y <= 705 and re.search(r"\d+[-－—]\d+", text):
            return False
        if text in ("取消", "确定", "确认", "返回", "下一步", "跳过", "开始作战"):
            return False
        if text not in expected:
            continue
        try:
            if not 0.8 <= float(entry.get("score")) <= 1:
                continue
        except (ValueError, TypeError):
            continue
        px, py = expected[text]
        if abs(x - px) <= 50 and abs(y - py) <= 24:
            seen.add(text)
    return seen == expected.keys()


def select_lobby_quest_button(
    icon_box: tuple[int, int, int, int],
    button_entries: list[dict[str, Any]] | None = None,
) -> tuple[int, int, int, int]:
    """Resolve which right-side lobby action button owns the quest icon."""
    ix, iy = box_center(icon_box)
    best_box: tuple[int, int, int, int] | None = None
    best_dist: float | None = None

    for entry in button_entries or ():
        if not isinstance(entry, dict):
            continue
        box = _normalize_box(entry.get("box"))
        if box is None and all(k in entry for k in ("x", "y", "w", "h")):
            box = _normalize_box((entry.get("x"), entry.get("y"), entry.get("w"), entry.get("h")))
        if box is None:
            continue
        bx, by = box_center(box)
        dist = ((bx - ix) ** 2 + (by - iy) ** 2) ** 0.5
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_box = box

    if best_box is not None and best_dist is not None and best_dist <= 220.0:
        return best_box

    # Fallback anchors in 1280x720 lobby right-hand column when OCR missed button label.
    if iy < 415:
        return (1100, 355, 140, 50)  # 作战终端
    if iy < 570:
        return (1090, 455, 160, 60)  # 访问城市 / 访问地区
    return (1135, 625, 110, 60)      # 启程 / START ENGINE


def parse_mainline_task_summary(ocr_entries: list[dict[str, Any]]) -> str:
    """Join visible top-right quest panel lines into a compact summary string."""
    lines = []
    for entry in ocr_entries or ():
        if not isinstance(entry, dict) or not trusted_entry(entry, min_score=.65):
            continue
        text = str(entry.get("text") or "").strip()
        if not text or text in {"任务", "主线", "支线", "NEW"}:
            continue
        box = _normalize_box(entry.get("box") or [entry.get(k) for k in ("x", "y", "w", "h")])
        if box:
            x, y = box_center(box)
            if x < 1040 or not 161 <= y < 222:
                continue
        else:
            x, y = 0, 0
        lines.append((y, x, text))
    return " | ".join(row[2] for row in sorted(lines, key=lambda row: row[:2])[:3])


def is_freeport_battle_task(panel: list[dict[str, Any]]) -> bool:
    for row in panel:
        if not trusted_entry(row, min_score=.85):
            continue
        box = _normalize_box(row.get("box") or [row.get(k) for k in ("x", "y", "w", "h")])
        if box and 1090 <= box_center(box)[0] <= 1200 and 166 <= box_center(box)[1] <= 193:
            if "".join(str(row.get("text") or "").split()).rstrip("。") == "在7号自由港迎战桦树生物":
                return True
    return False


def freeport_battle_target(image: Any, labels: list[dict[str, Any]]) -> tuple[int, int] | None:
    """8-2 uses a red sight beside 莉薇娅 instead of a quest book over the portrait."""
    if np is None or getattr(image, "shape", ()) != (720, 1280, 3):
        return None
    city = False
    names = []
    for item in labels:
        if not trusted_entry(item, min_score=.85):
            continue
        box = _normalize_box(item.get("box") or [item.get(k) for k in ("x", "y", "w", "h")])
        if not box:
            continue
        x, y = box_center(box)
        if item.get("text") == "7号自由港" and 195 <= x <= 308 and 516 <= y <= 577:
            city = True
        if item.get("text") == "莉薇娅" and 95 <= x <= 960 and 135 <= y <= 462:
            names.append((x, y))
    if not city or len(names) != 1:
        return None
    x, y = names[0]
    b, g, r = image[y-16:y+17, x-62:x-8].astype(np.int16).transpose(2, 0, 1)
    red = (r >= 170) & (r - g > 75) & (r - b > 75)
    yy, xx = np.nonzero(red)
    if not 150 <= len(xx) <= 290:
        return None
    cx, cy = int(round(xx.mean())), int(round(yy.mean()))
    if not (11 <= cx <= 40 and 12 <= cy <= 20):
        return None
    dy, dx = np.ogrid[-11:12, -11:12]
    radius = dx * dx + dy * dy
    patch = red[cy-11:cy+12, cx-11:cx+12]
    if patch[(radius >= 70) & (radius <= 105)].mean() < .55 or patch[radius <= 36].mean() > .50:
        return None
    return x - 62 + cx + 30, y - 16 + cy + 68


def quest_panel_candidates(entries: list[dict[str, Any]], *, lobby: bool) -> set[tuple[int, int]]:
    """Keep ambiguity distinct from a missed caption when trying another crop."""
    points = set()
    for entry in entries:
        if not trusted_entry(entry, min_score=.7):
            continue
        text = "".join(str(entry.get("text") or "").split()).upper()
        box = _normalize_box(entry.get("box") or [entry.get(k) for k in ("x", "y", "w", "h")])
        if not box:
            continue
        x, y = box_center(box)
        if lobby and text in ("任务", "任务NEW") and 1010 <= x <= 1140 and 115 <= y <= 175:
            points.add((x, y))
        if not lobby and "主线任务" in text and 840 <= x <= 1090 and 90 <= y <= 162:
            points.add((x, y))
    return points


def quest_panel_anchor(entries: list[dict[str, Any]], *, lobby: bool) -> tuple[int, int] | None:
    """Find a unique task caption, excluding task descriptions and other categories."""
    points = quest_panel_candidates(entries, lobby=lobby)
    return next(iter(points)) if len(points) == 1 else None


def mainline_tracking_status(entries: list[dict[str, Any]]) -> str:
    """Only trust the left tracking button for the matching expanded mainline row."""
    if not quest_panel_anchor(entries, lobby=False):
        return "unknown"
    row, title, buttons = [], [], set()
    for entry in entries:
        if not trusted_entry(entry, min_score=.7):
            continue
        box = _normalize_box(entry.get("box") or [entry.get(k) for k in ("x", "y", "w", "h")])
        if not box:
            continue
        x, y = box_center(box)
        text = "".join(str(entry.get("text") or "").split())
        text = re.sub("[－—–]", "-", text)
        if 235 <= x <= 580 and 590 <= y <= 680:
            # PC can attach the right bracket of the target icon to the caption.
            label = text.lstrip("]】□")
            if label in ("追踪任务", "取消追踪"):
                buttons.add(label)
        if not re.search(r"[\u4e00-\u9fff0-9]", text):
            continue
        if 820 <= x <= 1230 and 170 <= y <= 242:
            row.append((x, text))
        if 65 <= x <= 590 and 100 <= y <= 165:
            title.append((x, text))
    detail = "".join(t for _, t in sorted(row))
    if "支线任务" in detail:
        return "collapsed"
    if "未完待续" in detail:
        return "finished"
    # The right column also lists a city. An icon, location or a stale
    # tracking button left by a side quest cannot identify the selected row.
    task = "".join(t for x, t in sorted(row) if x < 1080)
    selected = "".join(t for _, t in sorted(title))
    if not task or task != selected:
        return "unknown"
    if buttons == {"追踪任务"}:
        return "untracked"
    if buttons == {"取消追踪"}:
        return "tracked"
    return "unknown"
