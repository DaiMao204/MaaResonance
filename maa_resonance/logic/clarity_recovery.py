"""Pure logic helpers for Clarity recovery before combat."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from maa_resonance.logic.consumption_ocr import trusted_entry
from maa_resonance.logic.numeric_ocr import NumericReading, entry_score, normalize_number, parse_integer, read_fraction


@dataclass(frozen=True)
class ClarityCardSpec:
    """Static layout metadata for a Clarity recovery card on a 1280x720 screen."""

    key: str
    name: str
    kind: str  # "medicine" | "huashi"
    restore: int
    card_roi: tuple[int, int, int, int]
    count_roi: tuple[int, int, int, int]
    tap_point: tuple[int, int]
    order: int


CLARITY_CARDS: tuple[ClarityCardSpec, ...] = (
    ClarityCardSpec(
        key="lollipop",
        name="仙人掌能量棒棒糖",
        kind="medicine",
        restore=40,
        card_roi=(40, 495, 295, 175),
        count_roi=(45, 610, 90, 45),
        tap_point=(195, 585),
        order=0,
    ),
    ClarityCardSpec(
        key="roll",
        name="仙人掌跳跳卷",
        kind="medicine",
        restore=60,
        card_roi=(345, 495, 290, 175),
        count_roi=(350, 610, 90, 45),
        tap_point=(495, 585),
        order=1,
    ),
    ClarityCardSpec(
        key="candy",
        name="仙人掌能量跳糖",
        kind="medicine",
        restore=180,
        card_roi=(640, 495, 295, 175),
        count_roi=(645, 610, 90, 45),
        tap_point=(790, 585),
        order=2,
    ),
    ClarityCardSpec(
        key="huashi",
        name="桦石",
        kind="huashi",
        restore=100,
        card_roi=(940, 495, 310, 175),
        count_roi=(940, 505, 150, 40),
        tap_point=(1085, 585),
        order=3,
    ),
)

CLARITY_BACK_POINT = (63, 32)
CLARITY_POPUP_ROI = (220, 120, 840, 540)
HUASHI_USE_CAP = 8

_UNAVAILABLE_KEYWORDS = ("获取途径", "库存不足", "数量不足", "无库存", "没有可用", "已达上限", "次数不足")
# The timer icon can be merged into the first glyph of 剩余时间. Only
# accept a complete duration in the medicine's top-left expiry badge.
_LIMITED_BADGE = re.compile(
    r"(?:剩|[（(]?[0-9]?刺)?余时间[:：]?[1-9][0-9]{0,2}(?:天|小时)"
    r"|[1-9][0-9]{0,2}(?:天后|小时后?)(?:到期|过期|失效)?"
)
_CONFIRM_KEYWORDS = ("确定", "确认", "使用", "补充", "确认使用", "确定使用", "确认补充", "确定补充", "立即使用")
_CANCEL_KEYWORDS = ("取消", "关闭")


def _entry_box(entry: dict[str, Any]) -> tuple[int, int, int, int] | None:
    box = entry.get("box")
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        try:
            return int(box[0]), int(box[1]), int(box[2]), int(box[3])
        except (TypeError, ValueError):
            return None
    if all(k in entry for k in ("x", "y", "w", "h")):
        try:
            return int(entry["x"]), int(entry["y"]), int(entry["w"]), int(entry["h"])
        except (TypeError, ValueError):
            return None
    return None


def _entry_center(entry: dict[str, Any]) -> tuple[int, int] | None:
    if "center_x" in entry and "center_y" in entry:
        try:
            return int(round(float(entry["center_x"]))), int(round(float(entry["center_y"])))
        except (TypeError, ValueError):
            pass
    box = _entry_box(entry)
    if box is None:
        return None
    return int(round(box[0] + box[2] / 2.0)), int(round(box[1] + box[3] / 2.0))


def _point_in_roi(pt: tuple[int, int] | None, roi: tuple[int, int, int, int]) -> bool:
    if pt is None:
        return False
    x, y = pt
    rx, ry, rw, rh = roi
    return rx <= x <= rx + rw and ry <= y <= ry + rh


def clarity_prompt_confirm_point(entries: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Require the free navigation question and both buttons on this frame."""
    question = False
    confirm, cancel = set(), set()
    for entry in entries:
        text = normalize_number(entry.get("text"))
        if any(word in text for word in ("购买", "花费", "消耗", "支付", "兑换", "桦石", "充值")):
            return None
        point = _entry_center(entry)
        if not point or not trusted_entry(entry, min_score=.8):
            continue
        if _point_in_roi(point, (350, 295, 600, 130)) and re.fullmatch(
            r"(?:您当前的|当前)?澄明度不足[,。]?是否补充澄明度[?？]?", text,
        ):
            question = True
        if text in ("确认", "确定", "前往") and _point_in_roi(point, (800, 460, 300, 100)):
            confirm.add(point)
        if text == "取消" and _point_in_roi(point, (200, 460, 300, 100)):
            cancel.add(point)
    if not question or len(confirm) != 1 or len(cancel) != 1:
        return None
    right, left = confirm.pop(), cancel.pop()
    return right if abs(left[1] - right[1]) <= 20 else None


def is_clarity_return_to_formation(entries: list[dict[str, Any]]) -> bool:
    """A formation authorizes a fresh start check, never a consumption receipt."""
    title = False
    start = set()
    for entry in entries:
        text = normalize_number(entry.get("text"))
        if any(word in text for word in ("确认", "取消", "不足", "请选择恢复", "购买", "兑换", "补充后")):
            return False
        if not trusted_entry(entry, min_score=.8):
            continue
        point = _entry_center(entry)
        if _point_in_roi(point, (940, 0, 340, 120)) and text in ("快速编队", "清空编队"):
            title = True
        if _point_in_roi(point, (1110, 240, 170, 340)):
            start.add(text.upper())
    return title and bool(start & {"开始作战", "STARTBATTLE"} or {"开始", "作战"} <= start)


def _restore_line(
    entries: list[dict[str, Any]], prefix: str, restore: int, roi: tuple[int, int, int, int],
    *, require_score: bool = False,
) -> bool | None:
    """Read a complete recovery line. A partial or contradictory line is never a receipt."""
    parts = []
    anchors = []
    for entry in entries:
        text = normalize_number(entry.get("text"))
        if not text:
            continue
        point = _entry_center(entry)
        if not _point_in_roi(point, roi):
            if text.startswith(prefix):
                return False
            continue
        if text.startswith(prefix) or prefix.startswith(text):
            anchors.append(point)
        elif not re.fullmatch(r"[0-9恢复后点澄明度]+", text):
            continue
        parts.append((point, text, entry))
    if not anchors:
        return None
    if len(anchors) != 1:
        return False
    # Join only adjacent boxes from the same row and frame, in geometric
    # order. A number elsewhere on the formation page cannot complete a toast.
    row = sorted((part for part in parts if abs(part[0][1] - anchors[0][1]) <= 10), key=lambda p: p[0][0])
    if "".join(text for _, text, _ in row) != f"{prefix}{restore}点澄明度":
        return False
    previous_right = None
    for _, _, entry in row:
        score = entry_score(entry, require_score=require_score)
        if score is None or score < .8:
            return False
        if len(row) > 1:
            box = _entry_box(entry)
            if not box or min(box[2:]) <= 0:
                return False
            if previous_right is not None and not -3 <= box[0] - previous_right <= 14:
                return False
            previous_right = box[0] + box[2]
    return True


def clarity_restore_receipt(entries: list[dict[str, Any]], restore: int) -> bool | None:
    """True for the selected item's toast, False for contradictory evidence, None if absent."""
    return _restore_line(entries, "已恢复", restore, (400, 290, 480, 140))


def read_clarity_preview(
    entries: list[dict[str, Any]], restore: int, *, verified_current: int | None = None,
) -> NumericReading[int]:
    """Return the same-frame starting value only for a consistent one-dose preview."""
    dose = _restore_line(entries, "使用后恢复", restore, (390, 258, 500, 60),
                         require_score=verified_current is not None)
    if dose is False or (verified_current is not None and dose is not True):
        return NumericReading("conflict")
    fields: dict[str, int] = {}
    seen: set[str] = set()
    labels: set[str] = set()
    has_preview = False
    for entry in entries:
        text = normalize_number(entry.get("text"))
        point = _entry_center(entry)
        if text.startswith(("补充后澄明度", "恢复后澄明度", "使用后澄明度")):
            has_preview = True
        if text in ("当前澄明度", "补充后澄明度", "恢复后澄明度", "使用后澄明度"):
            side = "before" if text == "当前澄明度" else "after"
            x = 497 if side == "before" else 782
            if (_point_in_roi(point, (x - 40, 405, 80, 35))
                    and (entry_score(entry, require_score=True) or 0) >= .8):
                labels.add(side)
            continue
        if _point_in_roi(point, (410, 350, 175, 62)):
            side = "before"
        elif _point_in_roi(point, (695, 350, 175, 62)):
            side = "after"
        else:
            continue
        if side in seen:
            return NumericReading("conflict")
        seen.add(side)
        if not re.search(r"[0-9]", text):
            # A weak, non-numeric detection is a failed read, not a digit.
            # Never drop an extra box or replace any conflicting numeral.
            score = entry_score(entry, require_score=True)
            if (side != "before" or score is None or score >= .5
                    or not _point_in_roi(point, (465, 370, 64, 40))):
                return NumericReading("invalid")
            continue
        value = parse_integer(text, max_digits=6)
        score = entry_score(entry, require_score=verified_current is not None)
        if score is None:
            return NumericReading("weak")
        if score < .8:
            if side != "before" or verified_current is None:
                return NumericReading("weak")
            if text != str(verified_current):
                # The detector can box only the small hole inside a digit.
                # The full current line (at least 17 px high) has already
                # been read independently and matched to the picker. Treat
                # only a tiny central fragment like a missing field. Keep
                # it in 'seen' so any second box still vetoes the preview.
                box = _entry_box(entry)
                if (score < .5 and len(text) == 1 and text.isdecimal()
                        and box and 0 < box[2] <= 9 and 0 < box[3] <= 12
                        and _point_in_roi(point, (489, 382, 16, 17))):
                    continue
                return NumericReading("weak")
        if value is None:
            return NumericReading("invalid")
        fields[side] = value
    # Some single-use confirmation dialogs have no before/after panel.
    if not has_preview and not seen:
        return NumericReading("missing")
    if "before" not in fields and "after" in fields and len(labels) == 2 and dose is True:
        # A missing box and a lone weak glyph both require an independent
        # full-line read on this exact frame. Never infer it by subtraction.
        if verified_current is None:
            return NumericReading("weak")
        fields["before"] = verified_current
    if len(fields) != 2:
        return NumericReading("invalid")
    if verified_current is not None and fields["before"] != verified_current:
        return NumericReading("conflict")
    if fields["after"] - fields["before"] != restore:
        return NumericReading("conflict")
    return NumericReading("ok", fields["before"])


def parse_clarity_status(
    ocr_entries: list[dict[str, Any]], *, require_strong: bool = False,
) -> dict[str, int] | None:
    """Use just the picker gauge, retaining conflicting digits and low-score fragments."""
    field = []
    for entry in ocr_entries or ():
        if not isinstance(entry, dict):
            continue
        center = _entry_center(entry)
        if center is not None and not _point_in_roi(center, (140, 405, 340, 65)):
            continue
        text = normalize_number(entry.get("text")).replace("O", "0").replace("o", "0")
        if re.search(r"[0-9/]", text):
            if require_strong and center is None:
                return None
            field.append(dict(entry, text=text))
    pair = read_fraction(field, min_score=.9 if require_strong else .75, max_digits=6,
                         allow_split=True, require_score=require_strong).value
    if not pair or not 10 <= pair[1] <= 9999:
        return None
    # The picker can show over twice the natural recovery cap (1022/318).
    current, total = pair
    return {"current": current, "total": total, "remaining_gap": max(0, total - current)}


def parse_clarity_cards(ocr_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Inspect OCR entries on the Clarity recovery screen and build per-card state."""
    cards: list[dict[str, Any]] = []
    for spec in CLARITY_CARDS:
        card_texts: list[str] = []
        counts: set[int] = set()
        daily_limit = []
        is_limited = False
        unavailable = False
        uncertain = False

        for entry in ocr_entries or ():
            if not isinstance(entry, dict):
                continue
            text = str(entry.get("text") or "").strip()
            if not text:
                continue
            center = _entry_center(entry)
            if not _point_in_roi(center, spec.card_roi):
                continue
            in_count = _point_in_roi(center, spec.count_roi)
            if not trusted_entry(entry):
                if (in_count and re.search(r"[\dOo]", text)) or any(kw in text for kw in _UNAVAILABLE_KEYWORDS):
                    uncertain = True
                continue
            card_texts.append(text)
            if (
                spec.kind == "medicine"
                and _point_in_roi(center, (spec.card_roi[0] + 5, 500, 140, 43))
                and trusted_entry(entry, min_score=.8)
                and _LIMITED_BADGE.fullmatch(normalize_number(text))
            ):
                is_limited = True
            if any(kw in text for kw in _UNAVAILABLE_KEYWORDS):
                unavailable = True

            if spec.kind == "huashi" and in_count:
                digits = normalize_number(text).removeprefix("每日限购").replace("O", "0").replace("o", "0")
                if re.search(r"[0-9/]", digits):
                    daily_limit.append(dict(entry, text=digits))
            elif in_count:
                norm = text.replace("O", "0").replace("o", "0").strip()
                if re.fullmatch(r"\d{1,9}|\d{1,3}(?:[,，]\d{3}){1,2}", norm):
                    counts.add(int(norm.replace(",", "").replace("，", "")))
                elif re.search(r"\d", norm):
                    uncertain = True

        if daily_limit:
            pair = read_fraction(daily_limit, min_score=.75, max_digits=1, allow_split=True, require_score=False).value
            if pair and pair[1] == HUASHI_USE_CAP and pair[0] <= pair[1]:
                counts.add(pair[0])
            else:
                uncertain = True
        if uncertain or len(counts) > 1 or (unavailable and any(counts)):
            count, unavailable = None, False
        else:
            count = next(iter(counts), None)
            unavailable = unavailable or count == 0

        cards.append(
            {
                "key": spec.key,
                "name": spec.name,
                "kind": spec.kind,
                "restore": spec.restore,
                "order": spec.order,
                "count": count,
                "is_limited": is_limited,
                "unavailable": unavailable,
                "tap_point": spec.tap_point,
                "texts": card_texts,
            }
        )
    return cards


def missing_medicine_digit(image: Any, entries: list[dict[str, Any]], card: dict[str, Any]) -> Any:
    """Crop a single centered digit only when the detector missed the whole label."""
    if (card["kind"] != "medicine" or card["count"] is not None or card["unavailable"]
            or getattr(image, "shape", ()) != (720, 1280, 3)):
        return None
    spec = CLARITY_CARDS[card["order"]]
    labels = set()
    for entry in entries:
        text = str(entry.get("text") or "").strip()
        point = _entry_center(entry)
        if not text or not _point_in_roi(point, spec.card_roi):
            continue
        # Do not override weak, split, conflicting or unavailable readings.
        if _point_in_roi(point, spec.count_roi) or any(k in text for k in _UNAVAILABLE_KEYWORDS):
            return None
        if trusted_entry(entry, min_score=.85):
            labels.add(text)
    if not {spec.name, f"+{spec.restore}"} <= labels:
        return None
    # The yellow badge bobs vertically. Keep its full width when checking
    # the ink bounds so that the right digit of e.g. 17 cannot pass as 7.
    x = 80 + 300 * spec.order
    area = image[610:655, x-16:x+17]
    yellow = (area[:, :, 2] > 160) & (area[:, :, 1] > 120) & (area[:, :, 0] < 100)
    rows = (yellow.sum(axis=1) >= 19).nonzero()[0]
    if not 18 <= len(rows) <= 21 or rows[-1] - rows[0] + 1 != len(rows):
        return None
    top = int(rows[0])
    tag = area[top+2:top+18, 1:-1]
    ys, xs = (tag[:, :, 2] < 130).nonzero()
    if (not len(xs) or not 3 <= xs.max()-xs.min()+1 <= 9 or not 8 <= ys.max()-ys.min()+1 <= 12
            or abs((xs.min()+xs.max())/2-15) > 2 or ys.min() < 1 or ys.max() > 14
            or not yellow[top+2:top+18, :8].all() or not yellow[top+2:top+18, -8:].all()):
        return None
    return area[top+3:top+18, 8:24]


def parse_clarity_limits(params: dict[str, Any] | None) -> dict[str, int]:
    """Interpret -1 as unlimited for medicines and as the eight-use maximum for Huashi."""
    mapping = {
        "lollipop": ("lollipop_use_limit", None),
        "roll": ("roll_use_limit", None),
        "candy": ("candy_use_limit", None),
        "huashi": ("huashi_use_limit", HUASHI_USE_CAP),
    }
    limits: dict[str, int] = {}
    raw_params = params if isinstance(params, dict) else {}
    for card_key, (param_key, max_cap) in mapping.items():
        raw_val = raw_params.get(param_key, 0)
        if isinstance(raw_val, bool) or not isinstance(raw_val, (str, int)):
            raw_val = 0
        try:
            parsed = int(raw_val)
        except (TypeError, ValueError):
            parsed = 0
        if parsed < -1:
            parsed = 0
        if max_cap is not None and (parsed == -1 or parsed > max_cap):
            parsed = max_cap
        limits[card_key] = parsed
    return limits


def choose_clarity_card(
    cards: list[dict[str, Any]],
    *,
    allow_huashi: bool = False,
    excluded_keys: set[str] | frozenset[str] = frozenset(),
    limits: dict[str, int] | None = None,
    used_counts: dict[str, int] | None = None,
    require_ready: bool = False,
) -> dict[str, Any] | None:
    """Pick the best Clarity recovery card respecting limits, time-limited priority, and stock."""
    candidates: list[dict[str, Any]] = []
    used_map = used_counts or {}
    unknown_medicines = []
    for card in cards:
        key = str(card.get("key") or "")
        if key in excluded_keys:
            continue
        kind = str(card.get("kind") or "")
        if key == "huashi" and int(used_map.get(key, 0)) >= HUASHI_USE_CAP:
            continue
        if limits is not None:
            limit = int(limits.get(key, 0))
            if limit == 0:
                continue
            if limit > 0 and int(used_map.get(key, 0)) >= limit:
                continue
        elif kind == "huashi" and not allow_huashi:
            continue
        count = card.get("count")
        if count is None:
            if kind == "medicine" and not (card.get("unavailable") and card.get("texts")):
                unknown_medicines.append(card)
            continue
        if card.get("unavailable") or int(count) <= 0:
            continue
        if kind == "huashi" and int(count) > HUASHI_USE_CAP:
            continue
        candidates.append(card)

    # Do not switch to premium currency because an enabled medicine was unreadable.
    if unknown_medicines:
        candidates = [card for card in candidates if card["kind"] != "huashi"]
    if not candidates:
        return None

    def priority(c):
        return (
            0 if c.get("kind") == "medicine" else 1,
            0 if c.get("is_limited") else 1,
            int(c.get("restore") or 0),
            int(c.get("order") or 0),
        )

    best = min(candidates, key=priority)
    # An unreadable smaller dose may still be missing its expiry label.
    # Also wait for any explicitly time-limited medicine ahead of this choice.
    if require_ready and any(priority(c) < priority(best) or c["restore"] < best["restore"]
                             for c in unknown_medicines):
        return None
    return best


def popup_reports_no_stock(ocr_entries: list[dict[str, Any]]) -> bool:
    """Return True when the confirmation/item popup reports missing inventory or limit reached."""
    joined = "".join(str(e.get("text") or "").strip() for e in (ocr_entries or ()) if isinstance(e, dict))
    return any(kw in joined for kw in _UNAVAILABLE_KEYWORDS)


_CONFIRM_POPUP_CONTEXT_KEYWORDS = ("当前澄明度", "补充后澄明度", "恢复后澄明度", "使用后澄明度", "补充次数", "恢复次数")


def recover_clarity_selector(
    image: Any, entries: list[dict[str, Any]], card: dict[str, Any],
) -> list[dict[str, Any]] | None:
    """Repair a merged 1/N only when the slider and the actual 1/ prefix agree."""
    if (card["kind"] != "medicine" or not card.get("count")
            or getattr(image, "shape", ()) != (720, 1280, 3)):
        return None
    maximum = min(10, card["count"])
    rows = [e for e in entries if _point_in_roi(_entry_center(e), (480, 435, 320, 65))]
    if len(rows) != 1 or (entry_score(rows[0], require_score=True) or 0) < .8:
        return None
    quantity = rows[0]
    text = "".join(str(quantity.get("text", "")).split())
    if (not re.fullmatch(rf"1[1Il|]?{maximum}", text)
            or not _point_in_roi(_entry_center(quantity), (630, 456, 20, 20))):
        return None
    for label, x in (("最少", 385), ("最多", 887)):
        if not any(e.get("text") == label and _point_in_roi(_entry_center(e), (x-28, 458, 56, 40))
                   and (entry_score(e, require_score=True) or 0) >= .8 for e in entries):
            return None

    # The grip must be at the minimum. A second grip or a displaced grip
    # vetoes the OCR repair, even when a clipped numeral resembles a one.
    slider = image[476:506, 490:790].min(axis=2) > 155
    grips = slider.sum(axis=0) > 14
    if (grips[:8].any() or grips[26:].any() or grips[10:23].sum() < 11
            or (slider.sum(axis=1) > 245).sum() < 2):
        return None
    # One- and two-digit denominators have slightly different centering.
    x, slash = (618, 632) if maximum == 10 else (624, 637)
    mask = image[459:473].min(axis=2) > 155
    one = mask[:, x:x+6]
    mark = mask[:, slash:slash+5]
    if (mask[:, 607:x-1].any() or mask[:, x+7:slash-1].any()
            or mask[:, slash+6:slash+9].any() or not mask[:, 648:662].any()
            or one[:, 4:].mean() < .8 or one[2:6, :4].sum() < 4 or one[6:, :3].any()
            or mark[:4, 3:].sum() < 4 or mark[-4:, :2].sum() < 4
            or mark[:4, :2].any() or mark[-4:, 3:].any()
            or not 14 <= mark.sum() <= 38 or mark[4:10, 1:4].sum() < 6):
        return None
    return [dict(e, text=f"1/{maximum}") if e is quantity else e for e in entries]


def clarity_popup_single_use(entries: list[dict[str, Any]], *, require_selector: bool = False) -> bool:
    """A quantity selector must positively show one use before submitting."""
    controls = {"最少", "最多", "-1", "+1"}
    control_rows: list[int] = []
    status_rows: list[int] = []
    for entry in entries:
        point = _entry_center(entry)
        if point is None or not _point_in_roi(point, CLARITY_POPUP_ROI):
            continue
        text = "".join(str(entry.get("text") or "").split())
        if text in controls:
            control_rows.append(point[1])
        elif "澄明度" in text:
            status_rows.append(point[1])
    selector = bool(control_rows)
    quantity = []
    for entry in entries:
        text = normalize_number(entry.get("text"))
        center = _entry_center(entry)
        if center and not _point_in_roi(center, CLARITY_POPUP_ROI):
            continue
        if text in controls or any(label in text for label in ("补充次数", "恢复次数", "使用次数")):
            selector = True
        if text in controls:
            continue
        if any(word in text for word in ("兑换", "购买", "充值", "前往获取", "支付")):
            return False
        # OCR can detach the multiplier from the item name above the slider.
        # A bare multiplication sign alongside the Cancel button is its icon.
        named = bool(clarity_popup_item_keys([entry]))
        if named or center is None or center[1] < CLARITY_CARDS[0].card_roi[1]:
            for amount in re.findall(r"[xX×ｘＸ*＊]([0-9]*)|(?:使用|消耗)([0-9]+)", text):
                if not trusted_entry(entry, min_score=.8) or (amount[0] or amount[1]) != "1":
                    return False
        if named:
            continue
        if center and not (480 <= center[0] <= 800 and 250 <= center[1] <= 500):
            continue
        if center and control_rows and not any(abs(center[1] - y) <= 24 for y in control_rows):
            continue
        if center and not control_rows and any(abs(center[1] - y) <= 16 for y in status_rows):
            continue
        field = re.sub(r"^(?:请选择)?(?:补充|使用|恢复)次数[:：]?", "", text).removesuffix("次")
        if re.search(r"[0-9/]", field):
            quantity.append(dict(entry, text=field))
    if not quantity:
        return not selector and not require_selector
    if len(quantity) == 1 and parse_integer(quantity[0]["text"]) == 1:
        return trusted_entry(quantity[0], min_score=.8)
    pair = read_fraction(quantity, min_score=.8, max_digits=3, allow_split=True, require_score=False).value
    return bool(pair and pair[0] == 1)


def clarity_popup_item_keys(ocr_entries: list[dict[str, Any]]) -> set[str]:
    """Read item names in the dialog, ignoring the picker cards visible behind it."""
    keys = set()
    for entry in ocr_entries:
        text = "".join(str(entry.get("text") or "").split())
        center = _entry_center(entry)
        if center is not None:
            if not _point_in_roi(center, CLARITY_POPUP_ROI):
                continue
            if center[1] >= CLARITY_CARDS[0].card_roi[1] and not any(
                word in text for word in ("消耗", "花费", "扣除", "使用")
            ):
                continue
        for spec in CLARITY_CARDS:
            if spec.name.removeprefix("仙人掌") in text:
                keys.add(spec.key)
    return keys


def has_clarity_popup_context(ocr_entries: list[dict[str, Any]]) -> bool:
    joined = "".join(str(e.get("text") or "").strip() for e in ocr_entries)
    return any(kw in joined for kw in _CONFIRM_POPUP_CONTEXT_KEYWORDS) or bool(clarity_popup_item_keys(ocr_entries))


def pending_clarity_detail(
    entries: list[dict[str, Any]], card: dict[str, Any], *, verified_current: int | None = None,
) -> tuple[int, int] | None:
    """Identify the original medicine detail for passive waiting only.

    The pressed button can fade. Never use it as a new click target or treat
    the preview as a receipt. Bind title, stock and dose to the selected card,
    then compare the starting value and selector maximum across frames.
    """
    if (card["kind"] != "medicine" or not card.get("count")
            or clarity_popup_item_keys(entries) != {card["key"]}
            or popup_reports_no_stock(entries)
            or clarity_restore_receipt(entries, card["restore"]) is not None
            or not clarity_popup_single_use(entries, require_selector=True)):
        return None
    preview = read_clarity_preview(entries, card["restore"], verified_current=verified_current)
    if (preview.value is None
            or _restore_line(entries, "使用后恢复", card["restore"], (390, 258, 500, 60),
                             require_score=True) is not True):
        return None
    title, stock, selector = [], [], []
    for entry in entries:
        text = normalize_number(entry.get("text"))
        if not text:
            continue
        if any(word in text for word in ("不足", "请选择恢复", "购买", "兑换", "支付", "桦石",
                                         "恢复成功", "补充成功", "使用成功", "充值", "花费")):
            return None
        point = _entry_center(entry)
        if _point_in_roi(point, (480, 207, 245, 50)):
            title.append(text)
        elif _point_in_roi(point, (730, 207, 205, 50)):
            stock.append(text.replace("：", ":"))
        elif _point_in_roi(point, (480, 435, 320, 65)):
            selector.append(entry)
        elif verified_current is not None and _point_in_roi(point, (410, 350, 175, 62)):
            continue  # read_clarity_preview already checked this unique field against the local OCR.
        elif not (_point_in_roi(point, (410, 350, 175, 62))
                  or _point_in_roi(point, (695, 350, 175, 62))):
            continue
        if (entry_score(entry, require_score=True) or 0) < .8:
            return None
    if title != [card["name"]] or stock != [f"持有数量:{card['count']}"]:
        return None
    pair = read_fraction(selector, min_score=.8, max_digits=3, allow_split=True, require_score=True).value
    return (preview.value, pair[1]) if pair and pair[0] == 1 else None


def is_clarity_confirm_popup(ocr_entries: list[dict[str, Any]]) -> bool:
    """Return True when OCR entries indicate the Clarity item confirmation dialog is open."""
    if find_clarity_popup_button(ocr_entries, kind="confirm") is None:
        return False
    return has_clarity_popup_context(ocr_entries)


def find_clarity_popup_button(
    ocr_entries: list[dict[str, Any]],
    *,
    kind: str = "confirm",
) -> tuple[int, int] | None:
    """Locate confirm/cancel button center inside an item-use confirmation popup."""
    keywords = _CONFIRM_KEYWORDS if kind == "confirm" else _CANCEL_KEYWORDS
    matches: list[tuple[int, int, str]] = []
    for entry in ocr_entries or ():
        if not isinstance(entry, dict):
            continue
        text = "".join(str(entry.get("text") or "").split())
        if text not in keywords:
            continue
        center = _entry_center(entry)
        if center is None:
            continue
        cx, cy = center
        if not (240 <= cx <= 1120 and 320 <= cy <= 660):
            continue
        if (kind == "confirm") != (cx >= 640):
            continue
        matches.append((cx, cy, text))

    if not matches:
        return None
    # Confirm buttons sit on the right half; cancel buttons sit on the left half.
    matches.sort(key=lambda item: item[0], reverse=(kind == "confirm"))
    return matches[0][0], matches[0][1]
