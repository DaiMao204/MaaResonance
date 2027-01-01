from __future__ import annotations

import re
from typing import Any

from .profile_parser import clean_text
from .numeric_glyphs import matches_total_coin
from .numeric_ocr import (
    entry_score, normalize_number, parse_amount, parse_fraction, parse_integer, parse_percentage, read_number,
    trusted_entry, unique_value,
)


def _rate_field(entries: list[dict[str, Any]], *, haggle: bool) -> float | None:
    def parse(text: str) -> float | None:
        text = normalize_number(text)
        if haggle and text.startswith(("+", "-")):
            text = text[1:]
        if not haggle:
            text = re.sub(r"^税率[:：]?", "", text)
        return parse_percentage(text)

    numeric = [e for e in entries if re.search(r"[%\d+–—﹣-]", normalize_number(e["text"]))]
    return read_number(numeric, parse).value


def haggle_percent(texts: list[str]) -> float | None:
    rate = _rate_field([{"text": t} for t in texts], haggle=True)
    return None if rate is None else round(rate * 100, 2)


def exchange_tax_rate(entries: list[dict[str, Any]]) -> float | None:
    """Buy/sell preview tax field. Never borrow the haggle or a product percentage."""
    return _rate_field([e for e in entries if 1150 <= e["center_x"] < 1265 and 496 <= e["center_y"] < 529],
                       haggle=False)


def trade_amount(entries: list[dict[str, Any]], *, tax_row: bool = False) -> int | None:
    """Read one wallet, price or settlement field, including any detached sign."""
    numbers, signs = [], []
    for entry in entries:
        text = normalize_number(entry["text"])
        # Detached rate labels are reconciled against the tax, subtotals
        # and preview separately. Never apply the tax-label exception to a wallet.
        if tax_row and re.fullmatch(r"[0-9]税率[)）]?", text):
            continue
        if re.fullmatch(r"[(（]?[0-9.]+%(?:税率|砍价|抬价)?[)）]?", text) and (
            tax_row or re.search(r"税率|砍价|抬价", text)
        ):
            continue
        if re.search(r"\d", text):
            numbers.append(entry)
        elif re.search(r"[-+‐‑‒–—﹣]", text):
            signs.append(entry)
    # The OCR adapter has already merged exact duplicates of the same
    # box. Two distinct "123" boxes could be parts of "123123".
    if len(numbers) != 1:
        return None
    value = read_number(numbers, parse_amount).value
    if not signs or value is None:
        return value
    if (len(signs) != 1 or not trusted_entry(signs[0], min_score=.7)
            or normalize_number(signs[0]["text"]) not in {"-", "–", "—", "﹣"}
            or any(normalize_number(e["text"]).startswith(("+", "-")) for e in numbers)):
        return None
    return -value


_HAGGLE_ROW = re.compile(r"(?:砍价|抬价|议价)幅度[:：]?(\d{1,3}(?:\.\d+)?[%％])")


def labelled_haggle_percent(
    entries: list[dict[str, Any]], texts: list[str], row: list[dict[str, Any]],
) -> float | None:
    """Cross-check two overlapping crops of one frame. Never infer a missing decimal or %."""
    numeric = [t for t in texts if re.search(r"[%％\d]", t)]
    row = sorted(row, key=lambda e: e["center_x"])
    if len(numeric) < 2:
        # Some PC frames clip the percent sign into a digit.
        if any(not trusted_entry(e, min_score=.7) for e in row):
            return None
        match = _HAGGLE_ROW.fullmatch("".join(clean_text(e["text"]) for e in row))
        if not match or (numeric and not re.fullmatch(re.escape(match[1][:-1]) + r"\d?", clean_text(numeric[0]))):
            return None
        return haggle_percent([match[1]])

    if len(entries) != 2 or len(texts) != 2 or not row:
        return None
    left, right = sorted(entries, key=lambda e: e["center_x"])
    label = row[-1]
    if any(e.get("score") is None or not trusted_entry(e, min_score=.9) for e in (left, right, label)):
        return None
    # In PC issue #26 the arrow left of the label produces weak "A" boxes.
    # No numbers, labels or characters inside the value may be ignored.
    if any(e["text"] != "A" or e.get("score") is None or e["score"] >= .7
           or e["x"] + e["w"] > label["x"] for e in row[:-1]):
        return None
    whole, fraction = (normalize_number(e["text"]) for e in (left, right))
    if not re.fullmatch(r"[0-9]{1,2}", whole) or not re.fullmatch(r"\.[0-9]{1,2}%", fraction):
        return None
    match = _HAGGLE_ROW.fullmatch(clean_text(label["text"]))
    if not match or normalize_number(match[1]) != whole + fraction:
        return None
    gap = right["x"] - left["x"] - left["w"]
    if not (-left["w"] / 2 <= gap <= min(left["h"], right["h"])
            and abs(left["center_y"] - right["center_y"]) <= min(left["h"], right["h"]) / 2):
        return None
    if any(not (label["x"] <= e["center_x"] <= label["x"] + label["w"]
                and label["y"] <= e["center_y"] <= label["y"] + label["h"]) for e in (left, right)):
        return None
    return haggle_percent([match[1]])


PRODUCT_LOCKED_TEXTS = (
    "需要解锁",
    "未解锁",
    "本城声望达到",
    "声望达到",
    "投资方案",
)
PRODUCT_OUT_OF_STOCK_TEXTS = ("可补充", "库存不足", "已售罄", "已售完", "已售空")


def stock_overlays(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep each left-hand icon label on its own line, including split OCR boxes."""
    labels = []
    fragments = []
    for item in entries:
        x, y = item.get("center_x", 0), item.get("center_y", 0)
        if not (498 <= x <= 630 and 130 <= y <= 680 and trusted_entry(item, min_score=.7)):
            continue
        text = clean_text(item.get("text"))
        if not text:
            continue
        if any(marker in text for marker in PRODUCT_OUT_OF_STOCK_TEXTS):
            labels.append(item)
        elif any(text in marker for marker in PRODUCT_OUT_OF_STOCK_TEXTS):
            fragments.append((x, y, text, item.get("w", 0)))

    # MuMu can overlap the boxes for 可补 and 充 by eight pixels. Require
    # adjacent fragments in reading order, all supported by this one frame.
    fragments.sort()
    for i, (left, top, text, width) in enumerate(fragments):
        previous = left
        for x, y, part, w in fragments[i+1:]:
            if abs(y - top) > 8:
                continue
            gap = x - previous - (width + w) / 2
            if (x - left > 68 or not 6 <= x - previous <= 44
                    or (width and w and not -12 <= gap <= 13)):
                break
            text += part
            if text in PRODUCT_OUT_OF_STOCK_TEXTS:
                labels.append({"text": text, "center_x": (left + x) / 2, "center_y": (top + y) / 2})
                break
            if not any(marker.startswith(text) for marker in PRODUCT_OUT_OF_STOCK_TEXTS):
                break
            previous, width = x, w
    return labels


def initial_stock_depleted(entries: list[dict[str, Any]]) -> bool:
    return bool(stock_overlays(entries))


def in_exchange_cargo_row(entry: dict[str, Any]) -> bool:
    """The right-hand load counter, excluding the cart slots above and the gauge below."""
    x = entry.get("center_x", entry.get("x", 0))
    y = entry.get("center_y", entry.get("y", 0))
    return 1070 <= x < 1280 and 376 <= y < 420


SALE_TOTAL_ROI = (1135, 563, 136, 35)


class SaleTotalNeedsCheck(ValueError):
    """An unresolved coin conflict. Only two clean reads of this frame can clear it."""

    def __init__(self, mark: dict[str, Any], digits: str):
        super().__init__("卖出总价需要同帧完整检测和整行复核")
        self.mark = mark
        self.digits = digits

    def agrees(self, rows: list[dict[str, Any]], labels: list[str], *, image: Any = None) -> bool:
        if len(rows) != 1 or labels != [self.digits] or rows[0].get("text") != self.digits:
            return False
        entry = rows[0]
        if (entry_score(entry, require_score=True) or 0) < .95:
            return False
        if image is None:
            return tuple(entry.get(key) for key in ("x", "y", "w", "h")) == SALE_TOTAL_ROI
        return matches_total_coin(image, 565, self.mark, entry, self.digits, native_sale=True)


def checkout_amount(
    entries: list[dict[str, Any]], top: int, *, profit: bool = False,
    image: Any = None, row_recheck: bool = False,
) -> tuple[int | None, bool]:
    """Return the amount and whether a same-frame row check is required.

    Inspect raw boxes before score filtering. A missing profit can trigger a
    cost-based estimate on repricing, so ambiguous profit must fail explicitly.
    """
    numbers, signs = [], []
    for item in entries:
        if not (1135 <= item["center_x"] < 1271 and top <= item["center_y"] < top + 31):
            continue
        text = normalize_number(item["text"])
        if re.search(r"\d", text):
            numbers.append(item)
        elif re.search(r"[-+‐‑‒–—﹣]", text):
            signs.append(item)
    if not numbers and not signs:
        return None, False
    # The same coin can read as a weak digit on both passes. Require
    # independent pixel evidence on every ambiguous pass, even the reread.
    if len(numbers) == 2 and not signs and not profit and image is not None:
        mark, amount = sorted(numbers, key=lambda item: item["center_x"])
        score = entry_score(mark, require_score=True)
        digits = normalize_number(amount["text"])
        value = parse_amount(digits)
        if (score is not None and score < .35 and re.fullmatch(r"[0-9]", normalize_number(mark["text"]))
                and (entry_score(amount, require_score=True) or 0) >= .9 and 1150 <= amount["center_x"] < 1265
                and value is not None and value > 0 and str(value) == digits):
            if matches_total_coin(image, top, mark, amount, digits):
                return value, not row_recheck
            # Never turn the second template set into a price. Keep the
            # default rejection unless the caller can verify the entire row.
            if (top == 565 and not row_recheck and amount["text"] == digits
                    and (entry_score(amount, require_score=True) or 0) >= .95
                    and matches_total_coin(image, top, mark, amount, digits, native_sale=True)):
                raise SaleTotalNeedsCheck(mark, digits)
    if len(numbers) != 1 or len(signs) > 1:
        raise ValueError("交易金额或正负号拆分、缺失或冲突")
    number = numbers[0]
    reading = read_number(numbers, parse_amount)
    if reading.status == "weak":
        if not profit and not signs:
            return None, False
        raise ValueError("交易金额识别置信度不足")
    value = reading.value
    if value is None or not 1150 <= number["center_x"] < 1265:
        raise ValueError("无法确认完整的交易金额")
    if not signs:
        return value, False
    sign = signs[0]
    if (normalize_number(sign["text"]) not in {"-", "–", "—", "﹣"}
            or normalize_number(number["text"]).startswith(("+", "-"))):
        raise ValueError("交易金额正负号不明确")
    if trusted_entry(sign, min_score=.7):
        return -abs(value), False
    # The coin left of an unsigned total can produce a tiny, isolated
    # dash. Only a second OCR pass over the entire row may rule it out.
    height = number.get("h", 0)
    if (not profit and value > 0 and entry_score(sign) is not None
            and 0 < sign.get("w", 0) <= height / 2 and 0 < sign.get("h", 0) <= height / 2
            and number["x"] - sign["x"] - sign["w"] >= .4 * height):
        return value, True
    raise ValueError("交易金额存在未能核实的负号")


def checkout_overlay(texts: list[str]) -> bool:
    """The cart may remain readable under a dialog. 全部取消 is a cart control."""
    for text in texts:
        label = clean_text(text)
        if (label in {"取消", "确认", "确定", "支付"}
                or any(marker in label for marker in ("结算报告", "是否确认", "重新交易"))
                or re.search(r"(行情|价格).*(变动|变化)", label)):
            return True
    return False


def checkout_total_is_suffix(total: int, reference: int | None) -> bool:
    """An intact final box can still omit the leading digits of the same cart's cost."""
    return bool(reference and 0 < total < reference and str(reference).endswith(str(total)))


def verified_exchange_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Verify the cargo row as a unit before filtering individual OCR boxes.

    A weak '1+' and a strong '941/1096' must not become 941 items of
    inventory. An isolated weak symbol or an alternate full reading of
    the exact same box does not add a digit to the field.
    """
    trusted = [e for e in entries if trusted_entry(e, min_score=.7)]

    def field_box(e: dict[str, Any]) -> tuple[Any, ...]:
        return (e.get("center_x", e.get("x")), e.get("center_y", e.get("y")), e.get("w"), e.get("h"))

    for e in entries:
        if not in_exchange_cargo_row(e) or trusted_entry(e, min_score=.7) or not re.search(r"\d", e["text"]):
            continue
        if parse_fraction(e["text"], max_digits=5) and any(
            field_box(t) == field_box(e) and parse_fraction(t["text"], max_digits=5) for t in trusted
        ):
            continue
        return [t for t in trusted if not in_exchange_cargo_row(t)]
    return trusted


def classify_product_unlock_texts(texts: list[str]) -> str:
    cleaned = [clean_text(text) for text in texts if str(text).strip()]
    if any(any(keyword in text for keyword in PRODUCT_LOCKED_TEXTS) for text in cleaned):
        return "locked"
    return "unknown"


def normalize_trade_good_text(text: Any) -> str:
    value = clean_text(str(text or "")).replace(" ", "")
    # Only correct complete labels. A radical substitution in an arbitrary
    # string (or a fragment at the edge of the list) is not a product ID.
    if value in {"煙熏橡木", "烟燻橡木", "煙燻橡木"}:
        return "烟熏橡木"
    return value


def match_trade_good(text: Any, targets: list[str]) -> str | None:
    """Resolve a full title against the city catalogue, never a substring."""
    normalized = normalize_trade_good_text(text)
    if not normalized:
        return None
    matches = {str(good) for good in targets if normalize_trade_good_text(good) == normalized}
    # 竹英鱼 is a one-way OCR correction. An exact catalogue entry takes
    # precedence. Script variants of a name still require a unique identity.
    if not matches and normalized == "竹英鱼" and "竹荚鱼" in targets:
        return "竹荚鱼"
    return next(iter(matches)) if len(matches) == 1 else None


def trade_good_labels(entries: list[dict[str, Any]], catalogue: list[str]) -> dict[str, dict[str, Any]]:
    """Return at most one unambiguous, unclipped title per visible product."""
    titles = [
        row for row in entries
        if 610 <= row.get("center_x", 0) <= 860 and 132 <= row.get("center_y", 0) <= 671
        and re.search(r"[\u4e00-\u9fff]", str(row.get("text") or ""))
    ]
    labels: dict[str, dict[str, Any]] = {}
    ambiguous = set()
    for row in titles:
        if not trusted_entry(row, min_score=.7):
            continue
        good = match_trade_good(row.get("text"), catalogue)
        if not good:
            continue
        # The list clips the first/last card before it clips the OCR region.
        # The name at y=645 is complete even though its stock is below view.
        if "h" in row and (row["h"] < 12 or row["y"] < 130 or row["y"] + row["h"] > 682):
            continue
        others = [other for other in titles if abs(other["center_y"] - row["center_y"]) <= 10
                  and match_trade_good(other["text"], catalogue) != good]
        if any(trusted_entry(other, min_score=.7) for other in others):
            continue
        # Weak neighbouring fragments can veto a short name, never supply one.
        longer = [name for name in catalogue if name != good and good in name]
        if any(normalize_trade_good_text(other["text"]) in name
               and abs(other["center_x"] - row["center_x"]) <= 90
               for name in longer for other in others):
            continue
        if good in labels and abs(labels[good]["center_y"] - row["center_y"]) > 10:
            ambiguous.add(good)
        else:
            labels.setdefault(good, row)
    # Titles are right-aligned at x≈831. A name ending a whole character
    # early can be a clipped prefix. Resolve duplicate rows before this veto.
    for good, row in labels.items():
        if "w" in row and row["x"] + row["w"] < 814 and any(
            good in name and not name.endswith(good) for name in catalogue
        ):
            ambiguous.add(good)
    return {good: row for good, row in labels.items() if good not in ambiguous}


def trade_shelf_top_title(labels: dict[str, dict[str, Any]]) -> str | None:
    """Return a unique title in the first-row band of a settled 720p shelf."""
    first = [name for name, row in labels.items() if row["center_y"] <= 179]
    if len(first) == 1 and labels[first[0]]["center_y"] >= 154:
        return first[0]
    return None


def trade_good_clipped_below(center_y: float, bottom: int) -> bool:
    """A full title may still lack the lower part of its card and lock overlay."""
    return center_y + 60 > bottom


def trade_good_position_stable(previous: dict[str, Any], current: dict[str, Any]) -> bool:
    """Compare two already identified titles. Allow OCR jitter, not the 8px tail of a swipe."""
    return all(abs(previous[axis] - current[axis]) <= 4 for axis in ("center_x", "center_y"))


def trade_good_row_entries(entries: list[dict[str, Any]], center_y: float) -> list[dict[str, Any]]:
    row_entries = [
        item
        for item in entries
        if -34 <= float(item.get("center_y") or 0) - center_y <= 78
    ]
    row_entries.sort(key=lambda item: (int(item.get("y") or 0), int(item.get("x") or 0)))
    return row_entries


def trade_good_row_texts(entries: list[dict[str, Any]], center_y: float) -> list[str]:
    row_entries = trade_good_row_entries(entries, center_y)
    texts: list[str] = []
    for item in row_entries:
        text = str(item.get("text") or "")
        if text and text not in texts:
            texts.append(text)
    return texts[:16]


def trade_good_row_locked(entries: list[dict[str, Any]], center_y: float, row_texts: list[str]) -> bool:
    if classify_product_unlock_texts(row_texts) == "locked":
        return True
    # The investment line is about 47px below the name on a 119px card.
    # OCR may split around the coin and report its icon as a third symbol.
    # Keep both halves on one line, within the overlay, away from the price.
    parts = []
    for item in entries:
        x, y = float(item.get("center_x") or 0), float(item.get("center_y") or 0)
        if not (520 <= x <= 775 and 26 <= y - center_y <= 68):
            continue
        text = normalize_number(clean_text(item.get("text")))
        if re.fullmatch(r"(?:投资)?[0-9]*(?:解锁)?", text) and text:
            parts.append((x, y, text))
    parts.sort()
    for index, (_, y, text) in enumerate(parts):
        if not text.startswith("投资"):
            continue
        line = "".join(t for _, cy, t in parts[index:] if abs(cy - y) <= 10)
        if re.fullmatch(r"投资[0-9]+解锁", line):
            return True
    return False


def parse_trade_good_buy_lot(
    entries: list[dict[str, Any]],
    center_y: float,
    *,
    good_entry: dict[str, Any] | None = None,
    expected_lot: Any = None,
) -> int | None:
    """Read the small buy-lot number at the lower-right of a product card."""
    row_entries = trade_good_row_entries(entries, center_y)
    # Keep expected_lot for compatibility. A saved lot must not decide between
    # conflicting amounts on the same card.
    try:
        good_x = float((good_entry or {}).get("center_x") or 0)
    except (TypeError, ValueError):
        good_x = 0
    candidates = set()
    for item in row_entries:
        try:
            center_x = float(item.get("center_x") or 0)
            item_center_y = float(item.get("center_y") or 0)
        except (TypeError, ValueError):
            continue
        # The available quantity is printed at the lower-right of the product
        # image. The paper-number column to the right of the good name is price.
        icon_lot_region = (555 <= center_x <= 640 and 40 <= item_center_y - center_y <= 78
                           and (not good_x or center_x < good_x - 80))
        if not icon_lot_region:
            continue
        raw = normalize_number(item.get("text"))
        if not re.search(r"[0-9]", raw):
            continue
        value = parse_integer(re.sub(r"^[×xX]", "", raw), max_digits=4)
        if not trusted_entry(item, min_score=0.7) or not value:
            return None
        candidates.add(value)
    return unique_value(candidates)


def parse_trade_tax_rate(texts: list[str]) -> float | None:
    candidates: list[tuple[int, float, str]] = []
    for raw_text in texts:
        text = normalize_number(clean_text(raw_text))
        if not text:
            continue
        priority = 1 if "税率" in text else 0
        for match in re.finditer(r"(?<![\d.+-])\d{1,3}(?:\.\d{1,2})?%", text):
            value = parse_percentage(match[0])
            if value is not None:
                candidates.append((priority, value, raw_text))
        if "税率" in text and "%" not in text:
            match = re.fullmatch(r"税率[:：]?(\d{1,2}(?:\.\d{1,2})?)", text)
            if match:
                value = float(match.group(1))
                if value > 1:
                    value /= 100
                if 0 <= value <= 1:
                    candidates.append((priority, value, raw_text))
    if not candidates:
        return None
    top = max(item[0] for item in candidates)
    return unique_value(value for priority, value, _ in candidates if priority == top)


def visible_product_unlock_status(
    entries: list[dict[str, Any]],
    targets: list[str],
    *,
    expected_buy_lots: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    matched: dict[str, dict[str, Any]] = {}
    for good, entry in trade_good_labels(entries, targets).items():
        center_y = float(entry.get("center_y") or 0)
        row_texts = trade_good_row_texts(entries, center_y)
        buy_lot = parse_trade_good_buy_lot(
            entries,
            center_y,
            good_entry=entry,
            expected_lot=(expected_buy_lots or {}).get(good),
        )
        locked = trade_good_row_locked(entries, center_y, row_texts)
        out_of_stock = initial_stock_depleted(trade_good_row_entries(entries, center_y))
        matched[good] = {
            "unlocked": not locked and not out_of_stock,
            "locked": locked,
            "out_of_stock": out_of_stock,
            "texts": row_texts[:12],
            "center_y": center_y,
            "buy_lot": None if locked else buy_lot,
        }
    return matched


def visible_product_unlock_status_from_texts(texts: list[str], targets: list[str]) -> dict[str, dict[str, Any]]:
    matched: dict[str, dict[str, Any]] = {}
    cleaned = [clean_text(text) for text in texts if str(text or "").strip()]
    has_lock_hint = any(
        any(keyword in text for keyword in PRODUCT_LOCKED_TEXTS)
        for text in cleaned
    )
    # A flat OCR list cannot assign an investment lock to a specific row.
    if has_lock_hint or (any("投资" in t for t in cleaned) and any("解锁" in t for t in cleaned)):
        return matched
    for text in texts:
        good = match_trade_good(text, targets)
        if not good or good in matched:
            continue
        matched[good] = {
            "unlocked": True,
            "texts": [str(text)],
            "center_y": 0,
            "source": "text_fallback",
        }
    return matched


def trade_list_page_signature(entries: list[dict[str, Any]]) -> list[str]:
    rows: list[tuple[int, str]] = []
    for entry in entries:
        text = normalize_trade_good_text(entry.get("text"))
        if not text:
            continue
        center_y = int(round(float(entry.get("center_y") or 0) / 24) * 24)
        rows.append((center_y, text))
    rows.sort()
    return [f"{y}:{text}" for y, text in rows[:32]]


def trade_list_text_signature(texts: list[str]) -> list[str]:
    return [normalize_trade_good_text(text) for text in texts if normalize_trade_good_text(text)][:32]
