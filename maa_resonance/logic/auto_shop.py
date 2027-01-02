"""Pure logic, pixel/OCR parsers, and per-UID scheduling for AutoShop (自动商店采购)."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
import hashlib
import json
import re
from typing import Any

import numpy as np

from maa_resonance.logic.auto_shop_store import (
    DEFAULT_AUTO_SHOP_STATE_PATH, AutoShopBusy, AutoShopStateError,
    auto_shop_account_lock, load_auto_shop_state, save_auto_shop_state,
)
from maa_resonance.logic.consumption_ocr import entry_score, trusted_entry
from maa_resonance.logic.numeric_ocr import normalize_ratio, parse_compact_amount, parse_fraction, read_fraction

# ---------------------------------------------------------------------------
# Default conservative user configuration
# ---------------------------------------------------------------------------

DEFAULT_HQ_GOLD_ITEMS: str = (
    "拉普拉斯协议:周, 拉普拉斯协议:月, 追加注资申请书:月, 进货采买书:周, 仙人掌能量棒棒糖:周, 提神棒棒糖:周"
)
DEFAULT_HQ_GOLD_RESERVE: int = 3000000
DEFAULT_HQ_TICKET_ITEMS: str = ""
DEFAULT_HQ_TICKET_RESERVE: int = 0
DEFAULT_FUMING_ITEMS: str = "追加注资申请书:月, 进货采买书:周, 进货采买书:月"
DEFAULT_FUMING_PURPLE_RESERVE: int = 2000
DEFAULT_CHAMBER_ITEMS: str = "进货采买书:周, 进货采买书:月"
DEFAULT_CHAMBER_RESERVE: int = 1000


# ---------------------------------------------------------------------------
# 1280x720 ROIs and fallback tap/swipe coordinates (verified on MuMu)
# ---------------------------------------------------------------------------

HQ_BALANCE_ROI: tuple[int, int, int, int] = (830, 88, 335, 52)
HQ_GRID_ROI: tuple[int, int, int, int] = (580, 145, 695, 505)
HQ_SCROLL_DOWN_SWIPE: tuple[int, int, int, int] = (900, 560, 900, 290)

EXCHANGE_LIST_ROI: tuple[int, int, int, int] = (580, 145, 695, 560)
EXCHANGE_SCROLL_DOWN_SWIPE: tuple[int, int, int, int] = (900, 560, 900, 320)

SHOP_POPUP_ROI: tuple[int, int, int, int] = (280, 160, 740, 430)
# Keep the slider and +/- buttons out of the single-line read.
SHOP_QUANTITY_ROI = (598, 354, 84, 22)
SHOP_SHORT_QUANTITY_ROI = (609, 354, 62, 22)
SHOP_WIDE_QUANTITY_ROI = (560, 350, 160, 30)
SHOP_QUANTITY_PROBE_ROI = (565, 330, 150, 69)
SHOP_QUANTITY_GRAY_ROI = (540, 318, 200, 92)
SHOP_POPUP_CANCEL_FALLBACK: tuple[int, int] = (349, 534)
SHOP_POPUP_CONFIRM_FALLBACK: tuple[int, int] = (983, 534)
SHOP_POPUP_MIN_FALLBACK: tuple[int, int] = (386, 377)
SHOP_POPUP_DEC_FALLBACK: tuple[int, int] = (447, 377)
SHOP_POPUP_INC_FALLBACK: tuple[int, int] = (826, 377)
SHOP_POPUP_MAX_FALLBACK: tuple[int, int] = (892, 377)

_DIGIT_CONFUSIONS = str.maketrans({
    "O": "0",
    "o": "0",
    "I": "1",
    "l": "1",
    "|": "1",
})

PERIOD_KEYS: tuple[str, ...] = ("daily", "weekly", "monthly")
_PRICE_FRAGMENT = re.compile(r"[\d.,，．/／kKmMwWｋＫｍＭｗＷ万亿]+")


@dataclass(frozen=True)
class ShopBuyRule:
    """Single user-configured priority purchase rule."""

    raw: str
    item_name: str
    period: str | None = None
    currency: str | None = None
    max_buy: int | None = None
    pin_top: bool = False


def _clean(text: Any) -> str:
    return re.sub(r"\s+", "", str(text or "")).strip()


def _entry_box(entry: dict[str, Any]) -> tuple[int, int, int, int] | None:
    if not isinstance(entry, dict):
        return None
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
    if isinstance(entry, dict) and "center_x" in entry and "center_y" in entry:
        try:
            return int(round(float(entry["center_x"]))), int(round(float(entry["center_y"])))
        except (TypeError, ValueError):
            pass
    box = _entry_box(entry)
    if box is None:
        return None
    x, y, w, h = box
    return int(round(x + w / 2.0)), int(round(y + h / 2.0))


def _slice_720(image: Any, x1: int, y1: int, x2: int, y2: int) -> np.ndarray | None:
    if not isinstance(image, np.ndarray) or image.ndim < 2 or image.shape[0] <= 0 or image.shape[1] <= 0:
        return None
    h, w = image.shape[:2]
    sx = w / 1280.0
    sy = h / 720.0
    ix1 = max(0, min(w - 1, int(round(x1 * sx))))
    ix2 = max(ix1 + 1, min(w, int(round(x2 * sx))))
    iy1 = max(0, min(h - 1, int(round(y1 * sy))))
    iy2 = max(iy1 + 1, min(h, int(round(y2 * sy))))
    return image[iy1:iy2, ix1:ix2]


# ---------------------------------------------------------------------------
# Rule & name normalization
# ---------------------------------------------------------------------------

def _cjk_count(text: Any) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", str(text or "")))


def normalize_shop_item_name(text: Any) -> str:
    """Normalize shop item names by stripping quotes, spaces, trailing '×N', and width variants."""
    cleaned = _clean(text)
    cleaned = (
        cleaned.replace("（", "(")
        .replace("）", ")")
        .replace("“", "")
        .replace("”", "")
        .replace('"', "")
        .replace("'", "")
    )
    cleaned = re.sub(r"[×xX]\d+$", "", cleaned)
    # The Fuming shelf OCR can alternate between 一 and a hyphen on this
    # item. Keep the same identity for purchase deduplication and receipts.
    if cleaned == "-般武装改造凭证":
        return "一般武装改造凭证"
    return cleaned


def shop_item_name_matches(ocr_name: Any, rule_name: Any) -> bool:
    """Match an OCR item name against a configured rule name, tolerating 1-char edge clips on long names."""
    ocr_norm = normalize_shop_item_name(ocr_name)
    rule_norm = normalize_shop_item_name(rule_name)
    if not ocr_norm or not rule_norm:
        return False
    if ocr_norm == rule_norm:
        return True
    if len(rule_norm) >= 6 and ocr_norm in rule_norm and len(ocr_norm) >= len(rule_norm) - 1:
        return True
    # Also tolerate single leading/trailing OCR misread on long names (e.g. '寺殊...' vs '特殊...').
    if len(rule_norm) >= 6 and len(ocr_norm) == len(rule_norm) and ocr_norm[1:] == rule_norm[1:]:
        return True
    return False


def _parse_period_tag(tag: str) -> str | None:
    t = _clean(tag).lower()
    if t in ("日", "每日", "当日", "daily", "day", "d"):
        return "daily"
    if t in ("周", "每周", "本周", "weekly", "week", "w"):
        return "weekly"
    if t in ("月", "每月", "本月", "monthly", "month", "m"):
        return "monthly"
    return None


def _parse_currency_tag(tag: str) -> str | None:
    t = _clean(tag).lower()
    if t in ("铁盟币", "金币", "gold", "coin"):
        return "gold"
    if t in ("采购券", "黑月采购券", "券", "ticket"):
        return "ticket"
    if t in ("桦石", "huashi", "stone", "crystal"):
        return "huashi"
    return None


def _strip_max_buy_suffix(text: str) -> tuple[str, int | None]:
    m = re.search(r"\s*[*＊xX×]\s*([1-9]\d*)$", text)
    if m is None:
        return text, None
    return text[: m.start()].strip(), int(m.group(1))


def _parse_shop_rule(token: str, default_currency: str | None) -> ShopBuyRule:
    pin_top = token.startswith(("^", "＾"))
    body = token.lstrip("^＾").strip().replace("＠", "@").replace("：", ":")
    bad_limit = "数量须为无前导零的正整数，例如 提神棒棒糖:周*3"
    # Support *N before the period, before the currency or at the end, exactly once.
    body, limit = _strip_max_buy_suffix(body)
    currency = default_currency
    if "@" in body:
        body, tag = body.rsplit("@", 1)
        if re.search(r"[*＊xX×]", tag):
            raise ValueError(bad_limit)
        currency = _parse_currency_tag(tag)
        if currency not in ("gold", "ticket"):
            raise ValueError("币种仅支持铁盟币或采购券，不可使用桦石")
        if limit is None:
            body, limit = _strip_max_buy_suffix(body)
    period = None
    if ":" in body:
        body, tag = body.rsplit(":", 1)
        if re.search(r"[*＊xX×]", tag):
            raise ValueError(bad_limit)
        period = _parse_period_tag(tag)
        if period is None:
            raise ValueError("周期请填写日、周或月")
        if limit is None:
            body, limit = _strip_max_buy_suffix(body)
    # OCR normalization strips even ×0. Never let it erase an invalid user limit.
    if re.search(r"[*＊×]|[xX](?:\s*[+\-\d]|\s*$)", body):
        raise ValueError(bad_limit)
    name = normalize_shop_item_name(body)
    if not name or re.search(r"[@:^＾]", body):
        raise ValueError("请检查商品名、周期和币种，不能重复指定")
    return ShopBuyRule(token, name, period, currency, limit, pin_top)


def parse_shop_buy_rules(
    raw_text: Any, *, default_currency: str | None = None, errors: list[str] | None = None,
) -> list[ShopBuyRule]:
    """Parse comma/semicolon/newline-separated priority item rules.

    Supports ``^`` prefix (explicit pin-to-top), suffixes ``:日/:周/:月``, ``@铁盟币/@采购券``,
    and quantity limit suffix ``*N`` / ``xN`` / ``×N``. Any explicit ``@桦石`` rule is rejected.
    """
    rules: list[ShopBuyRule] = []
    for line_no, line in enumerate(str(raw_text or "").splitlines(), 1):
        for token in re.split(r"[,，;；]", line):
            token = token.strip()
            if not token:
                continue
            try:
                rules.append(_parse_shop_rule(token, default_currency))
            except ValueError as exc:
                if errors is not None:
                    errors.append(f"第 {line_no} 行「{token[:80]}」{exc}")
    return rules


def compute_rule_remaining_quota(
    rule: ShopBuyRule,
    *,
    remaining: int | None,
    limit_total: int | None = None,
    confirmed: int = 0,
) -> int | None:
    """Compute remaining buyable quantity under ``rule.max_buy``."""
    if rule.max_buy is None:
        return remaining
    cap = max(0, int(rule.max_buy))
    if limit_total is not None and limit_total > 0 and remaining is not None:
        rem = max(0, int(remaining))
        # Shelf and receipts describe the same purchases. Do not add them.
        already_bought = max(confirmed, int(limit_total) - rem)
        return min(rem, max(0, cap - already_bought))
    cap = max(0, cap - confirmed)
    if remaining is not None:
        return min(max(0, int(remaining)), cap)
    return cap


class ShopOffers:
    """Resolve shelf and popup names to the same configured offer for one shop.

    A rule without a period covers each refresh period independently. Apply
    overlapping caps before the first click, even if an uncapped checkbox was
    listed before the extra input. Only HQ distinguishes currencies.
    """

    def __init__(self, rules: list[ShopBuyRule], *, hq: bool = False):
        self._offers: dict[tuple[str, str, str | None], ShopBuyRule] = {}
        for rule in rules:
            currency = (rule.currency or "gold") if hq else None
            for period in PERIOD_KEYS:
                if rule.period is not None and rule.period != period:
                    continue
                key = (rule.item_name, period, currency)
                previous = self._offers.get(key)
                if previous and previous.max_buy is not None and (
                    rule.max_buy is None or rule.max_buy >= previous.max_buy
                ):
                    continue
                self._offers[key] = replace(rule, period=period, currency=currency)

    def resolve(self, name: str, period: str, currency: str | None = None) -> ShopBuyRule | None:
        exact = self._offers.get((name, period, currency))
        if exact is not None:
            return exact
        # A clipped name may be shared by two distinct configured products.
        matches = [offer for (product, cycle, payment), offer in self._offers.items()
                   if cycle == period and payment == currency and shop_item_name_matches(name, product)]
        return matches[0] if len(matches) == 1 else None

    def matches_fuming_marquee(
        self, offer: ShopBuyRule, anchor: dict[str, Any], row: dict[str, Any], first: Any, frame: Any,
    ) -> bool:
        """Track a label already identified by resolve(). Never discover an offer by suffix."""
        name = offer.item_name
        if (row["period"] != offer.period or not row.get("marquee_label")
                or not anchor.get("marquee_label") or abs(row["cy"] - anchor["cy"]) > 64):
            return False
        # Only these glyph remnants have been observed sliding past the left
        # clipping boundary. They are not aliases in rules, dialogs or receipts.
        remnants = {"特殊武装改造特许": "朱卡", "一般武装改造凭证": "股投设"}
        if name not in remnants or not anchor["name"].endswith(name[1:]):
            return False
        core = name[2:]
        if any(other != name and period == offer.period and other.endswith(core)
               for other, period, _ in self._offers):
            return False
        # Keep the six-character item core and output count intact. The
        # beginning of the next cycle can reappear to the right of ×1.
        label = re.fullmatch(r"([\u4e00-\u9fff]*)[×xX]([1-9][0-9]{0,3})([\u4e00-\u9fff]{0,2})",
                             row["marquee_label"])
        if (not label or not label[1].endswith(core) or int(label[2]) != anchor["output_per_exchange"]
                or not name.startswith(label[3])):
            return False
        prefix = label[1][:-len(core)]
        if prefix and (len(prefix) != 1 or prefix not in remnants[name] + name[1]):
            return False
        return _same_fuming_marquee(first, anchor["cy"], frame, row["cy"])

    def hq_purchases(self, receipts: dict[tuple[str, str, str], int]) -> dict[ShopBuyRule, int]:
        """Also recognize older receipts written with the original shelf OCR."""
        amounts: dict[ShopBuyRule, int] = {}
        for (name, period, currency), quantity in receipts.items():
            offer = self.resolve(name, period, currency)
            if offer is not None:
                amounts[offer] = amounts.get(offer, 0) + quantity
        return amounts


_PERIOD_LABELS: dict[str, str] = {
    "daily": "日",
    "weekly": "周",
    "monthly": "月",
}

_CURRENCY_LABELS: dict[str, str] = {
    "gold": "铁盟币",
    "ticket": "采购券",
}


def format_shop_buy_rules(rules: list[ShopBuyRule], *, default_currency: str | None = None) -> str:
    """Format parsed purchase rules into a canonical comma-separated signature string."""
    parts: list[str] = []
    for rule in rules:
        part = rule.item_name
        period_tag = _PERIOD_LABELS.get(str(rule.period or ""))
        if period_tag:
            part = f"{part}:{period_tag}"
        if rule.currency and rule.currency != default_currency:
            cur_tag = _CURRENCY_LABELS.get(rule.currency)
            if cur_tag:
                part = f"{part}@{cur_tag}"
        if rule.max_buy is not None:
            part = f"{part}*{rule.max_buy}"
        parts.append(part)
    return ", ".join(parts)


def resolve_shop_buy_rules(
    params: dict[str, Any],
    *,
    pick_prefix: str,
    extra_key: str,
    legacy_key: str,
    ui_configured_key: str,
    default_items: str,
    default_currency: str | None = None,
    errors: list[str] | None = None,
) -> list[ShopBuyRule]:
    """Resolve priority purchase rules from checkbox picks, extra input, or legacy list."""
    ui_configured = bool(params.get(ui_configured_key))
    extra_raw = str(params.get(extra_key) or "")
    invalid: list[str] = []

    def parse(raw: Any) -> list[ShopBuyRule]:
        parsed = parse_shop_buy_rules(raw, default_currency=default_currency, errors=invalid)
        if default_currency is None:
            for rule in parsed:
                if rule.currency is not None:
                    invalid.append(f"「{rule.raw}」仅黑月总部支持指定币种")
        return parsed

    def rejected() -> bool:
        if invalid and errors is not None:
            errors.extend(invalid)
        return bool(invalid)

    picked_entries = sorted(
        (str(key), str(val).strip())
        for key, val in params.items()
        if str(key).startswith(pick_prefix) and val is not None and not isinstance(val, bool) and str(val).strip()
    )

    if legacy_key in params and not ui_configured and not picked_entries and not extra_raw.strip():
        legacy_rules = parse(params.get(legacy_key))
        return [] if rejected() else legacy_rules

    if ui_configured or picked_entries or extra_raw.strip():
        dedup_picked: list[ShopBuyRule] = []
        picked_keys: set[tuple[str, str | None, str | None]] = set()
        for _key, raw_item in picked_entries:
            for rule in parse(raw_item):
                dedup_key = (rule.item_name, rule.period, rule.currency)
                if dedup_key not in picked_keys:
                    picked_keys.add(dedup_key)
                    dedup_picked.append(rule)

        extra_rules = parse(extra_raw)
        # An invalid override must not expose the uncapped checkbox underneath it.
        if rejected():
            return []
        pinned_rules: list[ShopBuyRule] = []
        pinned_keys: set[tuple[str, str | None, str | None]] = set()
        in_place_overrides: dict[tuple[str, str | None, str | None], ShopBuyRule] = {}
        append_rules: list[ShopBuyRule] = []
        append_keys: set[tuple[str, str | None, str | None]] = set()

        for rule in extra_rules:
            dedup_key = (rule.item_name, rule.period, rule.currency)
            if rule.pin_top:
                if dedup_key not in pinned_keys:
                    pinned_keys.add(dedup_key)
                    pinned_rules.append(rule)
            elif dedup_key in picked_keys:
                if dedup_key not in pinned_keys:
                    in_place_overrides.setdefault(dedup_key, rule)
            else:
                if dedup_key not in append_keys:
                    append_keys.add(dedup_key)
                    append_rules.append(rule)

        merged: list[ShopBuyRule] = []
        seen: set[tuple[str, str | None, str | None]] = set()
        for rule in pinned_rules:
            dedup_key = (rule.item_name, rule.period, rule.currency)
            seen.add(dedup_key)
            merged.append(rule)
        for rule in dedup_picked:
            dedup_key = (rule.item_name, rule.period, rule.currency)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            merged.append(in_place_overrides.get(dedup_key, rule))
        for rule in append_rules:
            dedup_key = (rule.item_name, rule.period, rule.currency)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            merged.append(rule)
        # A duplicate or pinned input may change order but cannot erase a
        # stricter quantity cap for the exact same product, cycle and payment.
        caps: dict[tuple[str, str | None, str | None], int] = {}
        for rule in extra_rules:
            if rule.max_buy is not None:
                key = (rule.item_name, rule.period, rule.currency)
                caps[key] = min(rule.max_buy, caps.get(key, rule.max_buy))
        return [
            replace(rule, max_buy=caps.get((rule.item_name, rule.period, rule.currency), rule.max_buy))
            for rule in merged
        ]

    return parse_shop_buy_rules(default_items, default_currency=default_currency)


def parse_reserve_amount(raw_value: Any, default: int = 0) -> int:
    """Parse currency reserve threshold safely (>= 0)."""
    parsed = parse_compact_number(raw_value)
    if parsed is None or parsed < 0:
        return max(0, int(default))
    return parsed


# ---------------------------------------------------------------------------
# Numeric, limit, and currency parsers
# ---------------------------------------------------------------------------

def parse_compact_number(text: Any, *, balance_floor: bool = False) -> int | None:
    """Parse integers or compact suffixes like '30.3k', '33.6m', '1.5w', '50万'."""
    raw = str(text if text is not None else "").strip()
    if not re.search(r"\d", raw):
        return None
    # Never turn a ratio separator into a digit when reading a price.
    return parse_compact_amount(raw.replace("O", "0").replace("o", "0"),
                                balance_floor=balance_floor, allow_yi=False)


def parse_exchange_cost_pair(text: Any) -> tuple[int, int] | None:
    """Parse the first 'balance/cost' pair such as '30.3k/150'."""
    pairs = parse_exchange_cost_pairs(text)
    return pairs[0] if pairs else None


def parse_exchange_cost_pairs(text: Any) -> list[tuple[int, int]]:
    """Parse one or more 'balance/cost' pairs from an exchange cost OCR string."""
    return [(balance, cost) for balance, cost, _ in _exchange_cost_fields(text)]


def _exchange_cost_fields(text: Any) -> list[tuple[int, int, str]]:
    """Preserve the balance label. 95.3k is not an exact count of 95,300."""
    raw = re.sub(r"\s*[/／]\s*", "/", str(text or "").strip())
    # In a merged multi-currency box, whitespace is the pair boundary. If
    # there are extra fragments, the split is ambiguous: reject the whole row.
    fields = raw.split() if raw.count("/") > 1 else [raw]
    out: list[tuple[int, int, str]] = []
    for field in fields:
        lhs, _, rhs = field.partition("/")
        bal = parse_compact_number(lhs)
        cost = parse_compact_number(rhs)
        if bal is None or cost is None or cost <= 0:
            return []
        out.append((bal, cost, lhs))
    return out


def parse_hq_limit_badge(text: Any) -> tuple[str, int, int] | None:
    """Parse HQ limit badge like '每日限购5/5', '每周限购0/3' (including OCR typo '每固'), '每月限购4/4'."""
    cleaned = normalize_ratio(_clean(text)).translate(_DIGIT_CONFUSIONS)
    m = re.search(r"每([日周固月])限购(.+)$", cleaned)
    if not m:
        return None
    pair = parse_fraction(m[2])
    if not pair or pair[0] > pair[1]:
        return None
    ch = m.group(1)
    period = "daily" if ch == "日" else "monthly" if ch == "月" else "weekly"
    return period, *pair


def parse_exchange_limit_badge(text: Any) -> tuple[str, int] | None:
    """Parse exchange shop limit text into ('daily'|'weekly'|'monthly'|'account', remaining)."""
    cleaned = _clean(text).translate(_DIGIT_CONFUSIONS)
    if "已兑换完" in cleaned or "已售罄" in cleaned or "已售馨" in cleaned:
        return "soldout", 0
    m = re.search(r"(当日|每日|本周|每周|本月|每月)?剩余(\d+)次", cleaned)
    if not m:
        return None
    prefix = m.group(1) or ""
    rem = int(m.group(2))
    if prefix in ("当日", "每日"):
        return "daily", rem
    if prefix in ("本周", "每周"):
        return "weekly", rem
    if prefix in ("本月", "每月"):
        return "monthly", rem
    return "account", rem


def _hq_currency_patch_candidates(
    price_box: tuple[int, int, int, int] | None,
    unit_cost: int | None,
    col_idx: int,
    name_cy: int,
) -> list[tuple[int, int, int, int]]:
    """Return candidate icon patches for an HQ price box.

    When OCR merges the currency icon and short digits into one wide box
    (e.g. ``'圓20'`` or ``'20'`` with ``pw=55..61``), ``px`` marks the icon's
    left edge rather than the digits' left edge. Derive an icon-centered patch
    anchored from the right edge of the digits alongside the standard patch.
    """
    if price_box is None:
        base_x = 875 if col_idx == 0 else 1205
        return [(base_x - 32, name_cy + 14, base_x + 22, name_cy + 52)]

    px, py, pw, ph = price_box

    def icon_patch(digits_left: int) -> tuple[int, int, int, int]:
        # Keep the same sampling area for both anchors. Shrinking the merged
        # crop can turn a few coloured pixels on a grey icon into a ticket.
        return digits_left - 32, py - 4, digits_left + 22, py + max(24, ph + 8)

    primary = icon_patch(px)
    if unit_cost is not None:
        est_digits_w = max(14, len(str(max(0, int(unit_cost)))) * 11)
        if pw >= est_digits_w + 20:
            return [icon_patch(px + pw - est_digits_w), primary]
    return [primary]


def _classify_hq_card_currency(
    bgr_image: Any,
    patch_candidates: list[tuple[int, int, int, int]],
    *,
    sold_out: bool,
    unit_cost: int | None = None,
) -> str:
    if not isinstance(bgr_image, np.ndarray):
        return "huashi_or_unknown"
    found: set[str] = set()
    for bounds in patch_candidates:
        cur = classify_hq_currency_patch(bgr_image, *bounds, dimmed=sold_out)
        if cur != "huashi_or_unknown":
            found.add(cur)
    # The sold-out price fallback may fill a missing icon, never override conflicting icons.
    if not found and sold_out and unit_cost is not None and unit_cost >= 1000:
        return "gold"
    return next(iter(found)) if len(found) == 1 else "huashi_or_unknown"


def classify_hq_currency_patch(
    bgr_image: Any,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    dimmed: bool = False,
) -> str:
    """Classify HQ price icon patch into 'gold', 'ticket', or 'huashi_or_unknown'."""
    patch = _slice_720(bgr_image, x1, y1, x2, y2)
    if patch is None or patch.size == 0:
        return "huashi_or_unknown"
    b = patch[:, :, 0].astype(np.float32)
    g = patch[:, :, 1].astype(np.float32)
    r = patch[:, :, 2].astype(np.float32)
    gold_ratio = float(np.mean((r > 165) & (g > 120) & (b < 95) & ((r - b) > 80)))
    purple_ratio = float(np.mean((b > 135) & (r > 95) & ((b - g) > 30)))
    if gold_ratio >= 0.04 and purple_ratio < 0.03:
        return "gold"
    if purple_ratio >= 0.06 and gold_ratio < 0.03:
        return "ticket"
    if dimmed:
        dim_gold = float(np.mean((r > 80) & (g > 55) & (b < 65) & ((r - b) > 30)))
        dim_purple = float(np.mean((b > 75) & (r > 55) & ((b - g) > 18)))
        if dim_gold >= 0.04 and dim_purple < 0.03:
            return "gold"
        if dim_purple >= 0.05 and dim_gold < 0.03:
            return "ticket"
    return "huashi_or_unknown"


def classify_fuming_medal_slot(bgr_image: Any, cost_box: tuple[int, int, int, int] | None) -> str:
    """Classify the Fuming medal icon directly above a cost text box ('purple_medal' | 'gold_medal' | 'unknown')."""
    if (cost_box is None or not isinstance(bgr_image, np.ndarray)
            or bgr_image.ndim != 3 or bgr_image.shape[2] < 3):
        return "unknown"
    cx, cy, _cw, _ch = cost_box
    ribbon = _slice_720(bgr_image, cx + 5, max(0, cy - 78), cx + 60, max(1, cy - 50))
    glow = _slice_720(bgr_image, cx + 5, max(0, cy - 28), cx + 60, max(1, cy - 4))
    if ribbon is None or glow is None or ribbon.size == 0 or glow.size == 0:
        return "unknown"

    rb, rg, rr = ribbon[:, :, 0].astype(np.float32), ribbon[:, :, 1].astype(np.float32), ribbon[:, :, 2].astype(np.float32)
    gb, gg, gr = glow[:, :, 0].astype(np.float32), glow[:, :, 1].astype(np.float32), glow[:, :, 2].astype(np.float32)

    orange_ribbon = float(np.mean((rr > 185) & (rg > 95) & (rg < 185) & (rb < 85)))
    blue_ribbon = float(np.mean((rb > 140) & (rr < 115) & ((rb - rr) > 35)))
    yellow_glow = float(np.mean((gr > 155) & (gg > 120) & (gb < 95) & ((gr - gb) > 65)))
    purple_glow = float(np.mean((gb > 130) & (gr > 90) & ((gb - gg) > 25)))

    purple_score = blue_ribbon + purple_glow
    gold_score = orange_ribbon + yellow_glow
    if purple_score >= 0.08 and gold_score < 0.06:
        return "purple_medal"
    if gold_score >= 0.08 and purple_score < 0.06:
        return "gold_medal"
    if purple_score > gold_score and purple_score >= 0.06:
        return "purple_medal"
    if gold_score > purple_score and gold_score >= 0.06:
        return "gold_medal"
    return "unknown"


# ---------------------------------------------------------------------------
# Shelf & Popup Parsers
# ---------------------------------------------------------------------------

def parse_hq_balances(entries: list[dict[str, Any]]) -> dict[str, int | None]:
    """Extract HQ shop top-bar balances {'ticket': int|None, 'gold': int|None}."""
    balances: dict[str, list[int | None]] = {"ticket": [], "gold": []}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        raw = str(entry.get("text") or "").strip()
        if not re.search(r"\d", raw):
            continue
        center = _entry_center(entry)
        if center is None:
            continue
        val = parse_compact_number(raw, balance_floor=True) if trusted_entry(entry) else None
        balances["ticket" if center[0] < 985 else "gold"].append(val)
    return {key: values[0] if len(values) == 1 else None for key, values in balances.items()}


def _is_hq_noise_text(cleaned: str) -> bool:
    if not cleaned:
        return True
    upper = cleaned.upper()
    if upper in ("SOLDOUT", "UNITOFGOODS", "RESTAREA", "Q", "C", "O", "X"):
        return True
    if "已售" in cleaned:
        return True
    if re.fullmatch(r"\d{1,3}%", upper) or "OFF" in upper:
        return True
    return False


def parse_hq_shop_cards(
    entries: list[dict[str, Any]],
    bgr_image: Any = None,
) -> list[dict[str, Any]]:
    """Parse visible 2-column HQ shop cards into structured items with period, currency, and tap point."""
    parsed_items: list[dict[str, Any]] = []
    # Split entries into columns: col 0 (x < 925), col 1 (x >= 925)
    for col_idx in (0, 1):
        col_entries: list[tuple[tuple[int, int, int, int], tuple[int, int], str]] = []
        for entry in entries:
            if not isinstance(entry, dict) or not trusted_entry(entry):
                continue
            box = _entry_box(entry)
            center = _entry_center(entry)
            if box is None or center is None:
                continue
            cx, cy = center
            if col_idx == 0 and cx >= 925:
                continue
            if col_idx == 1 and cx < 925:
                continue
            if cy < 155 or cy > 645:
                continue
            cleaned = _clean(entry.get("text"))
            if not cleaned:
                continue
            col_entries.append((box, center, cleaned))

        # Identify candidate item-name anchors (contain >= 2 CJK chars, or parenthesized fragment like '（4钛）')
        name_rows: list[tuple[int, int, tuple[int, int, int, int], str]] = []
        name_min_x = 740 if col_idx == 0 else 1070
        for box, (cx, cy), cleaned in col_entries:
            if (_is_hq_noise_text(cleaned) or parse_hq_limit_badge(cleaned) is not None
                    or cleaned.startswith("每目限购")):
                continue
            cjk_len = _cjk_count(cleaned)
            is_name_frag = cjk_len >= 2 or (("(" in cleaned or "（" in cleaned) and cjk_len >= 1)
            if is_name_frag and cx >= name_min_x and 172 <= cy <= 622:
                name_rows.append((cy, cx, box, cleaned))

        # Group same-line name fragments like '星云物质' + '（8钛）'
        name_rows.sort(key=lambda item: (item[0], item[1]))
        merged_names: list[dict[str, Any]] = []
        for cy, cx, box, text in name_rows:
            if merged_names and abs(cy - merged_names[-1]["cy"]) <= 14:
                merged_names[-1]["parts"].append((cx, text))
                merged_names[-1]["cy"] = int(round((merged_names[-1]["cy"] + cy) / 2.0))
            else:
                merged_names.append({"cy": cy, "cx": cx, "parts": [(cx, text)]})

        for group in merged_names:
            group["parts"].sort(key=lambda p: p[0])
            item_name = normalize_shop_item_name("".join(p[1] for p in group["parts"]))
            if _cjk_count(item_name) < 2:
                continue
            name_cy = group["cy"]
            limits: set[tuple[str, int, int]] = set()
            sold_out = False
            unit_cost: int | None = None
            price_box: tuple[int, int, int, int] | None = None

            for box, (cx, cy), cleaned in col_entries:
                badge = parse_hq_limit_badge(cleaned)
                if badge is not None and -42 <= (cy - name_cy) <= -8:
                    limits.add(badge)
                    continue
                if ("已售" in cleaned or "SOLDOUT" in cleaned.upper()) and -25 <= (cy - name_cy) <= 55:
                    sold_out = True
                    continue
                digits_str = cleaned.translate(_DIGIT_CONFUSIONS).replace(",", "").replace("，", "")
                m_price = re.fullmatch(r"[^\d/\s]?(\d+)", digits_str)
                # Price sits below the item name on the right side of the card.
                if (
                    m_price is not None
                    and 14 <= (cy - name_cy) <= 58
                    and cx >= (800 if col_idx == 0 else 1130)
                ):
                    parsed_cost = int(m_price.group(1))
                    if unit_cost is None or parsed_cost > 0:
                        unit_cost = parsed_cost
                        price_box = box

            if len(limits) > 1:
                continue
            period, remaining, limit_total = next(iter(limits), (None, None, None))
            if remaining is not None and remaining <= 0:
                sold_out = True

            patch_candidates = _hq_currency_patch_candidates(price_box, unit_cost, col_idx, name_cy)
            currency = _classify_hq_card_currency(
                bgr_image, patch_candidates, sold_out=sold_out, unit_cost=unit_cost,
            )

            tap_x = 780 if col_idx == 0 else 1110
            parsed_items.append(
                {
                    "name": item_name,
                    "period": period or "unlimited",
                    "remaining": remaining,
                    "limit_total": limit_total,
                    "sold_out": sold_out,
                    "unit_cost": unit_cost,
                    "currency": currency,
                    "tap_point": (tap_x, name_cy),
                    "col": col_idx,
                    "cy": name_cy,
                }
            )

    parsed_items.sort(key=lambda item: (item["cy"], item["col"]))
    return parsed_items


def _hq_daily_fields(
    entries: list[dict[str, Any]], card: dict[str, Any], *, original: bool,
) -> tuple[str, int, int] | None:
    """Check one card only. A malformed badge can constrain, never supply, its period."""
    cy, col = card["cy"], card["col"]
    badge = None
    names = prices = 0
    for entry in entries:
        center = _entry_center(entry)
        if not center or int(center[0] >= 925) != col:
            continue
        x, y = center
        dy = y - cy
        if not -42 <= dy <= 58:
            continue
        text = _clean(entry.get("text"))
        if "已售" in text or "SOLDOUT" in text.upper() or "桦石" in text:
            return None
        if "限购" in text:
            prefix = "每目限购" if original else "每日限购"
            if (badge or not -42 <= dy <= -8 or x < (740 if not col else 1070)
                    or not re.fullmatch(prefix + r"[0-9]{1,4}/[0-9]{1,4}", text)):
                return None
            badge = (text[len(prefix):], x, y)
        elif abs(dy) <= 10 and normalize_shop_item_name(text) == card["name"]:
            names += 1
        elif 14 <= dy <= 58 and x >= (800 if not col else 1130) and re.search(r"\d", text):
            # A stray stroke on the coin can prefix the first price. Require
            # clean, unsigned digits from the separate card read.
            price = str(card["unit_cost"])
            if text != price and not (original and text == "-" + price):
                return None
            prices += 1
        else:
            continue
        if (entry_score(entry, require_score=True) or 0) < .9:
            return None
    return badge if names == prices == 1 else None


def hq_daily_probe(
    entries: list[dict[str, Any]], card: dict[str, Any],
) -> tuple[int, int, int, int] | None:
    if (card.get("period") != "unlimited" or card.get("sold_out") or not card.get("unit_cost")
            or card.get("currency") not in ("gold", "ticket") or not _hq_daily_fields(entries, card, original=True)):
        return None
    left, right = (580, 925) if card["col"] == 0 else (925, 1275)
    top, bottom = max(145, card["cy"] - 52), min(650, card["cy"] + 68)
    return left, top, right - left, bottom - top


def confirm_hq_daily_card(
    entries: list[dict[str, Any]], card: dict[str, Any], reread: list[dict[str, Any]], image: Any,
) -> dict[str, Any] | None:
    first = _hq_daily_fields(entries, card, original=True)
    second = _hq_daily_fields(reread, card, original=False)
    if (not first or not second or first[0] != second[0]
            or abs(first[1] - second[1]) > 6 or abs(first[2] - second[2]) > 4):
        return None
    matches = parse_hq_shop_cards(reread, image)
    if len(matches) != 1:
        return None
    fresh = matches[0]
    if (fresh["period"] != "daily" or fresh["sold_out"] or abs(fresh["cy"] - card["cy"]) > 4
            or any(fresh[key] != card[key] for key in ("name", "col", "currency", "unit_cost"))):
        return None
    return fresh


def _is_exchange_limit_clock(image: Any, box: tuple[int, int, int, int]) -> bool:
    """The pink time badge can be read as a tiny digit beside the limit."""
    x, y, w, h = box
    if not (1124 <= x + w / 2 <= 1135 and 0 < w <= 12 and 0 < h <= 12):
        return False
    cy = y + h // 2
    patch = _slice_720(image, 1119, cy - 10, 1140, cy + 11)
    if patch is None or patch.ndim != 3 or patch.shape[2] < 3:
        return False
    b, g, r = patch[:, :, :3].astype(np.int16).transpose(2, 0, 1)
    return bool(((b > 150) & (r > 180) & (g < 180) & (r > g + 50) & (b > g + 30)).mean() > .18)


def _same_fuming_marquee(first: Any, first_y: int, frame: Any, row_y: int) -> bool:
    """Match the same fixed icon and a leftward translation of the actual lettering."""
    def sample(image: Any, y: int) -> np.ndarray | None:
        if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] < 3
                or image.shape[0] < 360 or image.shape[1] < 640 or not 239 <= y <= 670):
            return None
        ys = np.ceil(np.arange(y - 88, y + 17) * image.shape[0] / 720).astype(int)
        xs = np.ceil(np.arange(638, 788) * image.shape[1] / 1280).astype(int)
        return image[ys[:, None], xs, :3].astype(np.int16)

    base, current = sample(first, first_y), sample(frame, row_y)
    if base is None or current is None:
        return False
    icon = base[6:67, 26:134]
    letters = base[76:101].min(axis=2) > 135
    if icon.std() < 20 or not 350 <= letters.sum() <= 1300:
        return False
    # Compensate for small OCR-box jitter, using the same vertical offset
    # for both regions. A static or missing text strip proves no scrolling.
    error, dy = min((np.abs(icon - current[6+j:67+j, 26:134]).mean(), j) for j in range(-4, 5))
    if error > 10:
        return False
    moved = current[76+dy:101+dy].min(axis=2) > 135
    if (not 350 <= moved.sum() <= 1300
            or 2 * (letters & moved).sum() >= .72 * (letters.sum() + moved.sum())):
        return False
    for dx in range(3, 33):
        left, right = letters[:, dx:], moved[:, :-dx]
        if 2 * (left & right).sum() >= .82 * (left.sum() + right.sum()):
            return True
    return False


def _fuming_clock_outline(image: Any, box: tuple[int, int, int, int]) -> bool:
    """A wider OCR box needs both the pink dial and its white circular rim."""
    x, y, w, h = box
    if not (1126 <= x + w / 2 <= 1132 and 0 < w <= 16 and 0 < h <= 16):
        return False
    cy = y + h // 2
    patch = _slice_720(image, 1116, cy - 14, 1144, cy + 14)
    if patch is None or patch.ndim != 3 or patch.shape[2] < 3 or min(patch.shape[:2]) < 14:
        return False
    b, g, r = patch[:, :, :3].astype(np.int16).transpose(2, 0, 1)
    pink = (b > 150) & (r > 180) & (g < 180) & (r > g + 50) & (b > g + 30)
    if not .14 <= pink.mean() <= .24:
        return False
    ys, xs = np.nonzero(pink)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    iy, ix = np.indices(pink.shape)
    distance = ((iy - cy) * 28 / len(pink)) ** 2 + ((ix - cx) * 28 / pink.shape[1]) ** 2
    white = (r > 178) & (g > 178) & (b > 178)
    rim = white[(distance >= 64) & (distance < 100)]
    needle = white[distance < 36]
    return bool(rim.size and rim.mean() > .52 and needle.size and .22 <= needle.mean() <= .68)


def _split_fuming_button(
    image: Any, name_y: int, entries: list[tuple[tuple[int, int, int, int], tuple[int, int], str]],
) -> tuple[int, int] | None:
    """Check a split EXCHANGE label against a complete orange button in this same frame."""
    # PC reads EXCHAN + NGE, MuMu EXCHAN + NGI. A fragment only locates the
    # text. Verify both arrows and the actual lettering, not the guessed suffix.
    fragments = [cy for _, (cx, cy), text in entries
                 if 1140 <= cx <= 1180 and 46 <= name_y - cy <= 57
                 and (_clean(text).upper() in ("EXCH", "EXCHA", "EXCHAN", "EXCHANG")
                      or (_clean(text).upper() == "EX" and cx <= 1152
                          and any(_clean(t).upper() == "HANGE" and 1190 <= x <= 1202 and abs(y - cy) <= 3
                                  for _, (x, y), t in entries)))]
    if len(fragments) != 1:
        return None

    return _verified_fuming_button(image, fragments[0], entries)


def _verified_fuming_button(
    image: Any, center_y: int, entries: list[tuple[tuple[int, int, int, int], tuple[int, int], str]],
) -> tuple[int, int] | None:
    """Measure an orange button and match a separate complete button on this frame."""
    column = _slice_720(image, 1128, 0, 1228, 720)
    if column is None or column.ndim != 3 or column.shape[2] < 3:
        return None
    # At 1.5x scale independently rounded top and bottom can make the
    # exact same button 110 or 112 pixels tall. Fix the crop height.
    radius = round(37 * len(column) / 720)
    if radius < 12:
        return None

    def bands(ink: np.ndarray) -> list[np.ndarray]:
        return np.split(ink, [len(ink) * 30 // 74, len(ink) * 44 // 74])

    def orange_button(y: int) -> tuple[int, np.ndarray] | None:
        if not 182 <= y <= 665:
            return None
        center = round(y * len(column) / 720)
        patch = column[center-radius:center+radius]
        b, g, r = patch[:, :, :3].astype(np.int16).transpose(2, 0, 1)
        ink = (r > 182) & (g > 105) & (b < 85) & (r > g + 32)
        h, w = ink.shape
        ys, xs = np.nonzero(ink)
        if (not len(ys) or not .78 * h <= ys[-1] - ys[0] + 1 <= .86 * h
                or not .89 * w <= xs.max() - xs.min() + 1 <= .95 * w):
            return None
        shift = round((ys[0] + ys[-1] + 1 - h) / 2)
        if abs(shift) > .06 * h:
            return None
        # Neither a matching arrow nor a matching text strip alone suffices.
        ink = np.roll(ink, -shift, axis=0)
        if any(not .14 <= band.mean() <= .56 for band in bands(ink)):
            return None
        return y + round(74 * shift / h), ink

    target = orange_button(center_y)
    if target:
        for _, (cx, cy), text in entries:
            if _clean(text).upper() != "EXCHANGE" or not 1170 <= cx <= 1184 or abs(cy - target[0]) < 110:
                continue
            reference = orange_button(cy)
            if reference:
                # Rounding at the two row centers may differ by a single
                # pixel. Align the whole button, never the three bands separately.
                for delta in (0, -1, 1):
                    aligned = np.roll(reference[1], delta, axis=0)
                    if all(2 * (a & b).sum() >= .82 * (a.sum() + b.sum())
                           for a, b in zip(bands(target[1]), bands(aligned))):
                        return 1178, target[0]
    return None


def tracked_fuming_button(
    previous: dict[str, Any], previous_view: tuple[Any, list[dict[str, Any]]],
    row: dict[str, Any], frame: Any, entries: list[dict[str, Any]],
) -> tuple[int, int] | None:
    """A suffix can track one complete EXCHANGE, never identify a button on its own."""
    if (previous.get("split_button") or not previous["button_visible"] or row["button_visible"]
            or not row.get("marquee_label") or row["marquee_label"] != previous.get("marquee_label")
            or abs(row["cy"] - previous["cy"]) > 4 or not row.get("remaining")
            or len(row["costs"]) != 1 or row["costs"] != previous["costs"]):
        return None

    def locate(image: Any, boxes: list[dict[str, Any]], y: int, suffix: bool) -> tuple[int, int] | None:
        refs, hits = [], []
        left = False
        for entry in boxes:
            if not isinstance(entry, dict):
                continue
            box, pt = _entry_box(entry), _entry_center(entry)
            if not box or not pt:
                continue
            x, cy = pt
            text = _clean(entry.get("text")).upper()
            strong = entry.get("score") is not None and trusted_entry(entry, min_score=.90)
            if text == "EXCHANGE" and strong:
                refs.append((box, pt, text))
            if 1120 <= x <= 1230 and 40 <= y - cy <= 65:
                # A separate weak prefix on the left (EYC in the capture)
                # is not evidence. Any conflict at the right-hand label vetoes it.
                if (suffix and not left and box[0] >= 1130 and box[0] + box[2] <= 1168
                        and re.fullmatch(r"[A-Z]{1,4}", text) and trusted_entry(entry, min_score=0)
                        and not trusted_entry(entry, min_score=.7)):
                    left = True
                    continue
                if not strong or not 46 <= y - cy <= 57:
                    return None
                if suffix:
                    if text != "HANGE" or not 1190 <= x <= 1202 or not 36 <= box[2] <= 56:
                        return None
                elif text != "EXCHANGE" or not 1170 <= x <= 1184:
                    return None
                hits.append(cy)
        return _verified_fuming_button(image, hits[0], refs) if len(hits) == 1 else None

    # The item box shifted four pixels on MuMu, but the button artwork
    # shifted only three. Retain the original three-pixel movement limit.
    current = locate(frame, entries, row["cy"], True)
    if current:
        prior = locate(*previous_view, previous["cy"], False)
        if (prior and abs(prior[1] - current[1]) <= 3
                and all(abs(a - b) <= 5 for a, b in zip(previous["exchange_point"], current))):
            return current
    return None


def parse_exchange_shop_rows(
    entries: list[dict[str, Any]],
    bgr_image: Any = None,
    *,
    classify_medal: bool = False,
) -> list[dict[str, Any]]:
    """Parse vertical EXCHANGE STATION rows (Fuming Shop / Chamber Mileage)."""
    norm_entries: list[tuple[tuple[int, int, int, int], tuple[int, int], str]] = []
    uncertain_cost_rows: list[int] = []
    possible_clock_marks: list[tuple[int, int]] = []
    wide_clocks: list[int] = []
    marquee_labels: list[tuple[int, str]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        box = _entry_box(entry)
        center = _entry_center(entry)
        if box is None or center is None:
            continue
        raw = str(entry.get("text") or "").strip()
        if not raw:
            continue
        if classify_medal and 620 <= center[0] <= 810 and _cjk_count(raw) >= 2:
            strong = entry.get("score") is not None and trusted_entry(entry, min_score=.8)
            marquee_labels.append((center[1], _clean(raw) if strong else ""))
        in_price_column = 805 <= center[0] <= 1115
        # A clipped suffix may sit just outside the normal price column.
        if not in_price_column and 755 <= center[0] <= 1165 and _PRICE_FRAGMENT.fullmatch(_clean(raw)):
            # Defer possible clock artifacts until the badge, price and
            # exchange button have been located on this same row.
            # A chamber clock can also read as a single weak digit. Unlike a
            # dot, require the pink icon in this frame as well as row checks.
            if classify_medal:
                # The same pink icon was read as 2 and 5 on different
                # passes. Verify its pixels and the same-row badge below.
                clock_mark = len(raw) == 1 and raw.isdecimal() and _is_exchange_limit_clock(bgr_image, box)
                if (not clock_mark and len(raw) == 1 and raw.isdecimal() and max(box[2:]) > 12
                        and trusted_entry(entry, min_score=0) and not trusted_entry(entry)
                        and _fuming_clock_outline(bgr_image, box)):
                    clock_mark = True
                    wide_clocks.append(center[1])
            else:
                clock_mark = (
                    box[0] > 1115 and 0 < box[2] <= 12 and 0 < box[3] <= 12
                    and trusted_entry(entry, min_score=0) and not trusted_entry(entry)
                    and (raw == "." or (len(raw) == 1 and raw.isdigit() and _is_exchange_limit_clock(bgr_image, box)))
                )
            if clock_mark:
                possible_clock_marks.append((box[0] + box[2], center[1]))
            else:
                uncertain_cost_rows.append(center[1])
            continue
        if not trusted_entry(entry):
            if in_price_column and _PRICE_FRAGMENT.search(raw):
                uncertain_cost_rows.append(center[1])
            continue
        norm_entries.append((box, center, raw))

    # Item names live in x in [620..810] and contain CJK (excluding '已兑换完').
    anchors: list[tuple[int, str, int]] = []
    for _box, (cx, cy), raw in norm_entries:
        if not (620 <= cx <= 810 and 190 <= cy <= 690):
            continue
        cleaned = _clean(raw)
        if "已兑换完" in cleaned or "已售" in cleaned:
            continue
        if re.search(r"[\u4e00-\u9fff]", cleaned):
            units = re.search(r"[×xX]([0-9]{1,4})$", cleaned)
            anchors.append((cy, normalize_shop_item_name(cleaned), int(units[1]) if units else 1))

    anchors.sort(key=lambda item: item[0])
    # Deduplicate close anchors on the same row.
    dedup_anchors: list[tuple[int, str, int]] = []
    for cy, name, units in anchors:
        if _cjk_count(name) < 2:
            continue
        if dedup_anchors and abs(cy - dedup_anchors[-1][0]) <= 24:
            continue
        dedup_anchors.append((cy, name, units))

    rows: list[dict[str, Any]] = []
    for name_cy, item_name, units in dedup_anchors:
        period = "unlimited"
        remaining: int | None = None
        sold_out = False
        exchange_btn_pt: tuple[int, int] | None = None
        badge_points: list[tuple[int, int]] = []
        limits: set[tuple[str, int]] = set()
        cost_entries: list[tuple[int, tuple[int, int, int, int], tuple[int, int, str]]] = []
        incomplete_cost = any(-24 <= y - name_cy <= 26 for y in uncertain_cost_rows)

        for box, (cx, cy), raw in norm_entries:
            cleaned = _clean(raw)
            if "已兑换完" in cleaned and 620 <= cx <= 810 and -65 <= (cy - name_cy) <= 15:
                sold_out = True
                continue
            badge = parse_exchange_limit_badge(cleaned)
            if badge is not None and cx >= 1110 and abs(cy - name_cy) <= 22:
                b_period, b_rem = badge
                if b_period == "soldout":
                    sold_out = True
                else:
                    limits.add(badge)
                    badge_points.append((box[0], cy))
                    period = b_period
                    remaining = b_rem
                    if b_rem <= 0:
                        sold_out = True
                continue
            if cx >= 1110 and -82 <= (cy - name_cy) <= -14 and "EXCHANGE" in cleaned.upper():
                exchange_btn_pt = (cx, cy)
                continue
            if 805 <= cx <= 1115 and -24 <= (cy - name_cy) <= 26:
                # Preserve spaces separating two currencies in a single OCR box.
                pairs = _exchange_cost_fields(raw)
                if not pairs and (re.search(r"[\d/／]", raw) or _PRICE_FRAGMENT.fullmatch(cleaned)):
                    incomplete_cost = True
                for idx_p, pair in enumerate(pairs):
                    sub_box = (box[0] + idx_p * 88, box[1], max(60, box[2] // max(1, len(pairs))), box[3])
                    cost_entries.append((cx + idx_p * 88, sub_box, pair))

        # Never act on a conflicting badge or count it as a stock receipt.
        # At the clipped lower edge accept only a same-row zero limit, never
        # an offer to buy or a sold-out label from the row above.
        if len(limits) > 1 or (sold_out and remaining):
            continue
        if name_cy > 670 and (remaining != 0 or period not in PERIOD_KEYS):
            continue
        split_button = False
        if (classify_medal and not exchange_btn_pt and period in PERIOD_KEYS and remaining
                and not sold_out and not incomplete_cost and cost_entries):
            exchange_btn_pt = _split_fuming_button(bgr_image, name_cy, norm_entries)
            split_button = exchange_btn_pt is not None
        cost_entries.sort(key=lambda item: item[0])
        marks = [(x, y) for x, y in possible_clock_marks if -24 <= y - name_cy <= 26]
        pending_button_quote = None
        if marks:
            # A single mileage cost occupies the first of three 88px slots.
            # Never drop a possible suffix near that slot or use a fallback tap.
            if (len(marks) != 1 or len(badge_points) != 1 or len(cost_entries) > 1
                    or (not cost_entries and not classify_medal)):
                incomplete_cost = True
            else:
                mark_right, mark_y = marks[0]
                badge_left, badge_y = badge_points[0]
                if not 0 <= badge_left - mark_right <= 16 or abs(badge_y - mark_y) > 10:
                    incomplete_cost = True
                if cost_entries:
                    cost_x, _, cost_width, _ = cost_entries[0][1]
                    if cost_x + cost_width > 930:
                        incomplete_cost = True
                if exchange_btn_pt is None and not classify_medal:
                    # A moving shelf can show "NG" instead of EXCHANGE. Keep
                    # this amount only as a constraint on later complete reads.
                    if not incomplete_cost:
                        pending_button_quote = cost_entries[0][2]
                    incomplete_cost = True
        costs: list[dict[str, Any]] = []
        balance_texts: dict[str, str | None] = {}
        for _cx, cbox, (bal, cost, label) in cost_entries:
            medal = classify_fuming_medal_slot(bgr_image, cbox) if classify_medal else "mileage"
            costs.append({"balance": bal, "unit_cost": cost, "medal": medal})
            # Two inputs labelled mileage can include an unrelated material.
            balance_texts[medal] = None if medal in balance_texts else label

        # A second medal icon can survive OCR even when its balance/cost text disappears.
        if classify_medal and len(cost_entries) == 1:
            _, (x, y, w, h), _ = cost_entries[0]
            for adjacent_x in (x - 88, x + 88):
                if 805 <= adjacent_x + w // 2 <= 1115:
                    adjacent_medal = classify_fuming_medal_slot(bgr_image, (adjacent_x, y, w, h))
                    if adjacent_medal != "unknown" and adjacent_medal != costs[0]["medal"]:
                        incomplete_cost = True

        button_visible = exchange_btn_pt is not None
        if exchange_btn_pt is None:
            exchange_btn_pt = (1177, max(150, name_cy - 48))

        # Keep readable parts as constraints only. A fresh, complete quote
        # must repeat before selection. Never recover a split price or an
        # ambiguous multi-currency offer by discarding one of its fields.
        labels = [label for y, label in marquee_labels if abs(y - name_cy) <= 24]
        if len({label for label in labels if label}) > 1:
            # Deduplicating OCR anchors cannot settle conflicting names.
            incomplete_cost = True
        pending_fuming_quote = None
        if classify_medal and not incomplete_cost and remaining and not sold_out:
            if not costs:
                medal = classify_fuming_medal_slot(bgr_image, (816, name_cy - 10, 78, 20))
                adjacent = classify_fuming_medal_slot(bgr_image, (904, name_cy - 10, 78, 20))
                if adjacent == "unknown":
                    pending_fuming_quote = (medal if medal != "unknown" else None, None, None, None)
            elif len(costs) == 1 and (costs[0]["medal"] == "unknown" or (marks and not button_visible)):
                medal = costs[0]["medal"]
                pending_fuming_quote = (medal if medal != "unknown" else None, costs[0]["unit_cost"],
                                        costs[0]["balance"], balance_texts[medal])
        if pending_fuming_quote or (marks and not button_visible):
            incomplete_cost = True
        rows.append(
            {
                "name": item_name,
                "output_per_exchange": units,
                "period": period,
                "remaining": remaining,
                "sold_out": sold_out,
                "costs": [] if incomplete_cost else costs,
                "balance_texts": {} if incomplete_cost else balance_texts,
                "require_chamber_quote": bool(marks) and not classify_medal,
                "pending_button_quote": pending_button_quote,
                "pending_fuming_quote": pending_fuming_quote,
                "wide_clock": any(abs(name_cy - y) <= 24 for y in wide_clocks),
                "marquee_label": labels[0] if len(labels) == 1 else None,
                "button_visible": button_visible,
                "split_button": split_button,
                "exchange_point": exchange_btn_pt,
                "cy": name_cy,
            }
        )
    return rows


def exchange_balance_after(item: dict[str, Any], rows: list[dict[str, Any]], currency: str) -> str | None:
    """Read a shelf label only from consistent, unambiguous slots of this currency."""
    labels: set[str] = set()
    names: set[str] = set()
    for row in rows:
        label = row.get("balance_texts", {}).get(currency)
        if not label:
            continue
        labels.add(label)
        names.add(row["name"])
    # A sold-out item can vanish. Require two other items to agree then.
    if len(labels) == 1 and (item["name"] in names or item.get("shelf_name") in names or len(names) >= 2):
        return next(iter(labels))
    return None


def exact_exchange_debit(before: str | None, after: str | None) -> int | None:
    """Shortened labels can remain unchanged or move by more than the bill."""
    amounts = []
    for label in (before, after):
        if not isinstance(label, str) or not re.fullmatch(r"[\d,，\s]+", label):
            return None
        amount = parse_compact_amount(label)
        if amount is None:
            return None
        amounts.append(amount)
    return amounts[0] - amounts[1]


def read_shop_quantity(entries: list[dict[str, Any]], *, local: bool = False) -> tuple[int, int] | None:
    """Read the slider value, never deriving the separator from a cost or shelf count."""
    if len(entries) > 1 and any(_entry_box(e) is None for e in entries):
        return None
    result = read_fraction(entries, min_score=.8, max_digits=4, allow_split=True, require_score=local)
    if result.value and 1 <= result.value[0] <= result.value[1]:
        return result.value
    return None


def merged_exchange_slider(popup: dict[str, Any], wide: dict[str, Any]) -> bool:
    """Two bare reads may request a clearer image. Neither supplies a quantity."""
    raw = popup.get("quantity_bare") or ""
    box = _entry_box(wide)
    if (not box or not popup.get("exchange_quote") or (popup.get("quantity_bare_score") or 0) < .9
            or (entry_score(wide, require_score=True) or 0) < .8
            or not re.fullmatch(r"[1-9]1?[1-9]", raw) or _clean(wide.get("text")) != raw):
        return False
    x, y, w, h = box
    # A complete box must straddle the separator and both digit centres.
    return 609 <= x <= 625 and 653 <= x + w <= 671 and 354 <= y <= 359 and 370 <= y + h <= 376


def shop_quantity_left_digit(entry: dict[str, Any]) -> bool:
    """A crop may isolate just the numerator. Keep it only as a veto."""
    box = _entry_box(entry)
    if not box or entry_score(entry, require_score=True) is None:
        return False
    x, y, w, h = box
    return bool(617 <= x < x + w <= 635 and 354 <= y < y + h <= 376
                and w >= 5 and h >= 7 and re.fullmatch("[1-9]", _clean(entry.get("text"))))


def shop_quantity_clipped_digits(image: Any, entries: list[dict[str, Any]]) -> bool:
    """Detect only rejected boxes over the middle of separate slider digits."""
    if (len(entries) not in (1, 2) or not isinstance(image, np.ndarray)
            or image.dtype != np.uint8 or image.shape != (720, 1280, 3)):
        return False
    slash_rows = np.flatnonzero((image[353:376, 635:645].min(axis=2) >= 140).any(axis=1)) + 353
    sides = set()
    for entry in entries:
        box = _entry_box(entry)
        score = entry_score(entry, require_score=True)
        if not box or score is None or score >= .25 or not re.fullmatch("[0-9]", _clean(entry.get("text"))):
            return False
        x, y, w, h = box
        side = 615 if x < 635 else 645
        if (side in sides or not side <= x < x + w <= side + 20 or not 357 <= y < y + h <= 373
                or not 6 <= w <= 16 or not 5 <= h <= 11):
            return False
        sides.add(side)
        # Verify real strokes beyond both ends of this box. A complete digit,
        # two competing reads on the same side, or a broken glyph must veto.
        ink = image[353:376, side:side+20].min(axis=2) >= 140
        ys = np.flatnonzero(ink.any(axis=1)) + 353
        covered = ink[y-353:y+h-353, x-side:x+w-side].sum()
        if not (14 <= len(ys) <= 16 and np.array_equal(ys, slash_rows) and np.all(np.diff(ys) == 1)
                and ys[0] < y and ys[-1] >= y + h and h * 4 <= len(ys) * 3
                and .4 * ink.sum() <= covered <= .9 * ink.sum()):
            return False
    # Always retain a lone numerator for the existing numeric veto.
    return 645 in sides


def shop_quantity_fragment(entries: list[dict[str, Any]]) -> int | None:
    """Identify a faint separator followed by a clear denominator, never a quantity."""
    if len(entries) != 2:
        return None
    marks = []
    for entry in entries:
        box = _entry_box(entry)
        score = entry_score(entry, require_score=True)
        if not box or score is None:
            return None
        x, y, w, h = box
        if not (620 <= x < x + w <= 665 and 352 <= y < y + h <= 377
                and 5 <= w <= 21 and 5 <= h <= 21 and 359 <= y + h / 2 <= 370):
            return None
        marks.append((x, x + w, x + w / 2, score, _clean(entry.get("text"))))
    (_, end, cx, score, mark), (x2, _, cx2, score2, mark2) = sorted(marks)
    if (end <= x2 + 1 and 635 <= cx <= 644 and 648 <= cx2 <= 657
            and score < .35 and score2 >= .9 and mark == "/" and re.fullmatch("[1-9]", mark2)):
        return int(mark2)
    return None


def shop_quantity_probe(image: Any, *, mode: str = "binary") -> tuple[np.ndarray, bool] | None:
    """Verify a visible single-digit fraction before enlarging its original pixels."""
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.shape != (720, 1280, 3):
        return None
    # PC and MuMu have a one-pixel offset. Inspect the entire quantity line
    # so a clipped or extra digit cannot turn a larger quantity into a smaller one.
    gray = image[353:376, 560:720].min(axis=2)
    ink = gray >= 140
    spans = np.flatnonzero(np.diff(np.r_[False, ink.any(axis=0), False]))
    if len(spans) != 6:
        return None
    left, left_end, middle, middle_end, right, right_end = spans
    if not (60 <= left < left_end <= 73 and 75 <= middle < middle_end <= 85
            and 87 <= right < right_end <= 101 and min(left_end - left, right_end - right) >= 5):
        return None
    # Require one unbroken narrow stroke sloping down to the left, not "1",
    # a bar or stray slider pixels. All three glyphs must share a baseline.
    slash = ink[:, middle:middle_end]
    rows = np.flatnonzero(slash.any(axis=1))
    if not 14 <= len(rows) <= 16 or rows[-1] - rows[0] + 1 != len(rows):
        return None
    widths = slash[rows].sum(axis=1)
    centers = slash[rows] @ np.arange(slash.shape[1]) / widths
    if (widths.max() > 4 or not 4 <= centers[0] - centers[-1] <= 7
            or np.max(np.abs(centers - np.linspace(centers[0], centers[-1], len(rows)))) > 1):
        return None
    lhs, rhs = ink[:, 55:74], ink[:, 85:104]
    for glyph in (lhs, rhs):
        ys = np.flatnonzero(glyph.any(axis=1))
        if abs(ys[0] - rows[0]) > 1 or abs(ys[-1] - rows[-1]) > 1 or np.any(np.diff(ys) > 1):
            return None
    # Equal digits on either side (e.g. 7/7) should also look alike.
    overlap = max((lhs & np.roll(rhs, shift, axis=1)).sum() for shift in range(1, 6))
    alike = 2 * overlap >= .85 * (lhs.sum() + rhs.sum())
    x, y, w, h = SHOP_QUANTITY_GRAY_ROI if mode == "gray" else SHOP_QUANTITY_PROBE_ROI
    probe = np.zeros_like(image)
    if mode == "gray":
        pixels = gray
    elif mode == "threshold":
        pixels = (gray >= 130) * 255
    elif mode == "contrast":
        pixels = np.clip((gray.astype(np.int16) - 70) * 2, 0, 255).astype(np.uint8)
    else:
        pixels = ink * 255
    scale = h // 23
    probe[y:y+h, x:x+w] = pixels[:, 55:105, None].repeat(scale, axis=0).repeat(scale, axis=1)
    return probe, bool(alike)


def parse_chamber_minimum(entries: list[dict[str, Any]]) -> int | None:
    pair = read_shop_quantity(entries, local=True)
    return pair[1] if pair and pair[0] == 1 else None


def _exchange_quote(
    entries: list[dict[str, Any]], item_name: str,
) -> tuple[tuple[int, ...], int] | None:
    """Read the costs left of the exchange arrow and the named output on the same frame."""
    prices = []
    counts = []
    for entry in entries:
        center = _entry_center(entry)
        if not center:
            continue
        cx, cy = center
        text = _clean(entry.get("text"))
        if "桦石" in text or "充值" in text:
            return None
        if (285 <= cx <= 580 and 275 <= cy <= 315
                and (re.search(r"[\d.,，/]", text) or _PRICE_FRAGMENT.fullmatch(text))):
            if not trusted_entry(entry, min_score=.8) or not re.fullmatch(r"[1-9][0-9]{0,7}", text):
                return None
            prices.append((cx, int(text)))
        if 320 <= cx <= 960 and 410 <= cy <= 475 and "兑换" in text:
            # A particle from the 最少 tap can be joined to the left edge as
            # a single colon. Keep the entire confirmation sentence mandatory.
            match = re.fullmatch(r"[:：]?确认消耗以上素材兑换(.+?)[×xX]([1-9][0-9]{0,3})吗[?？]?", text)
            if not trusted_entry(entry, min_score=.8) or not match or normalize_shop_item_name(match[1]) != item_name:
                return None
            counts.append(int(match[2]))
    prices.sort()
    if len(counts) != 1 or not 1 <= len(prices) <= 2:
        return None
    if len(prices) == 2 and prices[1][0] - prices[0][0] < 70:
        return None
    return tuple(value for _, value in prices), counts[0]


def exchange_quote_matches(popup: dict[str, Any], row: dict[str, Any], quantity: int) -> bool:
    """All input costs must scale with the chosen quantity. No summing across currencies."""
    expected = tuple(c["unit_cost"] * quantity for c in row["costs"])
    if len(expected) == 2:
        medals = tuple(c["medal"] for c in row["costs"])
        if set(medals) != {"purple_medal", "gold_medal"} or popup.get("exchange_medals") != medals:
            return False
    if len(expected) == 1 and row["costs"][0]["medal"] in ("purple_medal", "gold_medal"):
        if popup.get("exchange_medal") != row["costs"][0]["medal"]:
            return False
    return bool(expected and popup.get("exchange_quote") == (expected, quantity * row.get("output_per_exchange", 1)))


def _exchange_medal(image: Any, center_x: int = 483) -> str:
    """The medal body is yellow on both items. Identify the ribbon above it."""
    ribbon = _slice_720(image, center_x - 31, 197, center_x + 31, 214)
    if ribbon is None or ribbon.ndim != 3 or ribbon.shape[2] < 3:
        return "unknown"
    b, g, r = ribbon[:, :, :3].astype(np.int16).transpose(2, 0, 1)
    blue = ((b > 140) & (r < 115) & (b > r + 35)).mean()
    orange = ((r > 185) & (g > 95) & (g < 185) & (b < 85)).mean()
    if blue >= .22 and orange < .05:
        return "purple_medal"
    if orange >= .22 and blue < .05:
        return "gold_medal"
    return "unknown"


def parse_shop_confirm_popup(
    entries: list[dict[str, Any]],
    bgr_image: Any = None,
    *,
    shop_kind: str = "hq",
) -> dict[str, Any] | None:
    """Parse quantity & price confirmation modal for HQ shop or Exchange shop."""
    cancel_pt: tuple[int, int] | None = None
    confirm_pt: tuple[int, int] | None = None
    min_pt: tuple[int, int] | None = None
    dec_pt: tuple[int, int] | None = None
    inc_pt: tuple[int, int] | None = None
    max_pt: tuple[int, int] | None = None
    cur_qty: int | None = None
    max_qty: int | None = None
    price: int | None = None
    hq_price_box: tuple[int, int, int, int] | None = None
    item_name: str = ""
    hq_name_candidates: list[str] = []
    invalid_price = False
    quantity_entries = []

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        box = _entry_box(entry)
        center = _entry_center(entry)
        if center is None:
            continue
        cx, cy = center
        cleaned = _clean(entry.get("text"))
        if not cleaned:
            continue
        # The slider thumb at y=389 can look like a bracket or digit.
        # Keep it out of the number above it, including after a quantity change.
        if 480 <= cx <= 800 and 345 <= cy <= 380:
            quantity_entries.append(entry)
            continue
        if not trusted_entry(entry):
            if 625 <= cx <= 860 and 425 <= cy <= 475 and _PRICE_FRAGMENT.search(cleaned):
                invalid_price = True
            continue

        if 495 <= cy <= 565:
            if cleaned == "取消" and 300 <= cx <= 395 and trusted_entry(entry, min_score=.8):
                if cancel_pt is not None:
                    return None
                cancel_pt = center
                continue
            if cleaned == "确定" and 930 <= cx <= 1030 and trusted_entry(entry, min_score=.8):
                if confirm_pt is not None:
                    return None
                confirm_pt = center
                continue

        if 345 <= cy <= 405:
            if cleaned == "最少" and 350 <= cx <= 425 and trusted_entry(entry, min_score=.8):
                min_pt = center
                continue
            if cleaned in ("-1", "一1", "-I") and 425 <= cx < 480:
                dec_pt = center
                continue
            if cleaned in ("+1", "+I", "十1") and 800 < cx <= 855:
                inc_pt = center
                continue
            if cleaned == "最多" and 855 <= cx <= 930:
                max_pt = center
                continue

        if shop_kind == "hq":
            if 420 <= cx <= 860 and 285 <= cy <= 340 and re.search(r"[\u4e00-\u9fff]", cleaned):
                hq_name_candidates.append(normalize_shop_item_name(cleaned))
            if 625 <= cx <= 860 and 425 <= cy <= 475:
                if _PRICE_FRAGMENT.search(cleaned):
                    if price is not None:
                        invalid_price = True
                    price = parse_compact_number(entry["text"])
                    if price is None:
                        invalid_price = True
                    hq_price_box = box
        else:
            if 320 <= cx <= 960 and 410 <= cy <= 475:
                m_ex = re.search(r"兑换(.+?)(?:[×xX]\d+)?吗", cleaned)
                if m_ex:
                    item_name = normalize_shop_item_name(m_ex.group(1))

    if cancel_pt is None or confirm_pt is None:
        return None

    pair = read_shop_quantity(quantity_entries)
    if pair:
        cur_qty, max_qty = pair
    # A single bare OCR number (e.g. 114) has no quantity meaning. Allow
    # focused rereading, but never override a conflicting or malformed ratio.
    missing_separator = (len(quantity_entries) == 1
                         and re.fullmatch(r"\d+", _clean(quantity_entries[0]["text"])) is not None)
    invalid_qty = bool(quantity_entries and not pair and not missing_separator)

    if shop_kind == "hq" and hq_name_candidates:
        item_name = "".join(hq_name_candidates)

    currency = "unknown"
    if shop_kind == "hq":
        currency = "huashi_or_unknown"
        if (isinstance(bgr_image, np.ndarray) and hq_price_box is not None and not invalid_price
                and not any("桦石" in _clean(e.get("text")) for e in entries if isinstance(e, dict))):
            # The icon is centered at x≈615 even when the number is only
            # two digits. A price-relative crop may see only its right edge.
            fixed = classify_hq_currency_patch(bgr_image, 575, 430, 650, 472)
            px, py, _pw, ph = hq_price_box
            relative = classify_hq_currency_patch(
                bgr_image,
                px - 40,
                py - 6,
                px + 8,
                py + max(28, ph + 8),
            )
            # A mixed relative crop is also classified as unknown. Require
            # the combined area to exclude a second adjacent currency.
            combined = classify_hq_currency_patch(bgr_image, 575, 430, max(650, px + 8), 472)
            if combined == fixed and relative in (fixed, "huashi_or_unknown"):
                currency = fixed

    popup = {
        "item_name": item_name,
        "cur_qty": cur_qty,
        "invalid_quantity": invalid_qty,
        "minimum_visible": min_pt is not None,
        "max_qty": max_qty,
        "price": None if invalid_price else price,
        "currency": currency,
        "min_pt": min_pt or SHOP_POPUP_MIN_FALLBACK,
        "dec_pt": dec_pt or SHOP_POPUP_DEC_FALLBACK,
        "inc_pt": inc_pt or SHOP_POPUP_INC_FALLBACK,
        "max_pt": max_pt or SHOP_POPUP_MAX_FALLBACK,
        "cancel_pt": cancel_pt or SHOP_POPUP_CANCEL_FALLBACK,
        "confirm_pt": confirm_pt or SHOP_POPUP_CONFIRM_FALLBACK,
    }
    if shop_kind in ("hq", "fuming") and missing_separator:
        popup["quantity_bare"] = _clean(quantity_entries[0]["text"])
        popup["quantity_bare_score"] = entry_score(quantity_entries[0], require_score=True)
    if shop_kind == "hq" and invalid_qty:
        popup["quantity_fragment"] = shop_quantity_fragment(quantity_entries)
    if shop_kind in ("chamber", "fuming"):
        popup["exchange_quote"] = _exchange_quote(entries, item_name)
        if shop_kind == "fuming":
            quote = popup["exchange_quote"]
            if quote and len(quote[0]) == 2:
                # Each amount is right-aligned in its icon. Locate each ribbon
                # independently, in the same left-to-right order as the costs.
                centers = []
                for entry in entries:
                    center = _entry_center(entry)
                    box = _entry_box(entry)
                    if (center and box and 285 <= center[0] <= 580 and 275 <= center[1] <= 315
                            and _clean(entry.get("text")).isdigit()):
                        centers.append(box[0] + box[2] - 58)
                popup["exchange_medals"] = tuple(_exchange_medal(bgr_image, x) for x in sorted(centers))
            else:
                popup["exchange_medal"] = _exchange_medal(bgr_image)
    return popup


def hq_quote_consistent(
    quantity: int, total: int, unit_cost: int, previous: tuple[int, int] | None = None,
) -> bool:
    """HQ tiers can raise the price. A quote must still cover every unit."""
    if any(type(n) is not int or n <= 0 for n in (quantity, total, unit_cost)):
        return False
    if total < quantity * unit_cost:
        return False
    if previous is None:
        return True
    old_qty, old_total = previous
    # A stale total can be above the floor, especially after a decrement.
    if quantity == old_qty:
        return total == old_total
    if quantity > old_qty:
        return total - old_total >= (quantity - old_qty) * unit_cost
    return old_total - total >= (old_qty - quantity) * unit_cost


def plan_affordable_quantity(balance: int, reserve: int, unit_cost: int, max_qty: int) -> int:
    """Compute maximum affordable quantity without crossing ``reserve``."""
    if unit_cost <= 0 or max_qty <= 0:
        return 0
    budget = int(balance) - int(reserve)
    if budget < unit_cost:
        return 0
    return min(int(max_qty), budget // int(unit_cost))


def affordable_exchange_quantity(
    costs: list[dict[str, Any]],
    reserve: int,
    *,
    shop_kind: str,
    allow_gold_medal: bool,
    balance_texts: dict[str, str | None] | None = None,
    available: dict[str, int] | None = None,
) -> int | None:
    """Validate a quote, updating only the caller's provisional balance copy."""
    known = {"mileage"} if shop_kind == "chamber" else {"purple_medal", "gold_medal"}
    limits: list[int] = []
    balances: dict[str, int] = {}
    for slot in costs:
        medal = slot.get("medal")
        balance = slot.get("balance")
        unit_cost = slot.get("unit_cost")
        if medal not in known or medal in balances or type(balance) is not int or balance < 0:
            return None
        if type(unit_cost) is not int or unit_cost <= 0:
            return None
        if balance_texts is not None:
            label = balance_texts.get(medal)
            if parse_compact_number(label) != balance:
                return None
            balance = parse_compact_number(label, balance_floor=True)
            if balance is None:
                return None
        if available is not None:
            # A delayed or rounded label must not restore already spent funds.
            balance = min(balance, available.get(medal, balance))
        balances[medal] = balance
        keep = 0 if medal == "gold_medal" else reserve
        limits.append(max(0, balance - keep) // unit_cost)
    if "gold_medal" in balances and not allow_gold_medal:
        return 0
    quantity = min(limits, default=None)
    if quantity and available is not None:
        available.update(balances)
    return quantity


# ---------------------------------------------------------------------------
# ALAS-style per-UID schedule & persistence
# ---------------------------------------------------------------------------

def compute_next_refresh_time(now: datetime, period: str, reset_hour: int = 5) -> datetime:
    """Return the next game refresh timestamp strictly after ``now`` (05:00 boundary)."""
    today_reset = now.replace(hour=reset_hour, minute=0, second=0, microsecond=0)
    if period == "weekly":
        days_since_mon = now.weekday()  # Monday = 0
        this_mon_reset = today_reset - timedelta(days=days_since_mon)
        return this_mon_reset + timedelta(days=7) if now >= this_mon_reset else this_mon_reset
    if period == "monthly":
        this_month_reset = today_reset.replace(day=1)
        if now < this_month_reset:
            return this_month_reset
        if now.month == 12:
            return this_month_reset.replace(year=now.year + 1, month=1, day=1)
        return this_month_reset.replace(month=now.month + 1, day=1)
    # Default: daily
    return today_reset + timedelta(days=1) if now >= today_reset else today_reset


def compute_shop_next_run(
    now: datetime,
    periods: set[str] | tuple[str, ...] | list[str],
    *,
    partial_due_to_budget: bool = False,
) -> datetime:
    """Choose the earliest upcoming refresh across observed/configured periods."""
    if partial_due_to_budget:
        return compute_next_refresh_time(now, "daily")
    valid = [p for p in periods if p in PERIOD_KEYS]
    if not valid:
        valid = ["daily"]
    return min(compute_next_refresh_time(now, p) for p in valid)


def compute_shop_config_hash(config_payload: dict[str, Any]) -> str:
    """Compute a short deterministic hash of a shop's configuration."""
    encoded = json.dumps(config_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def format_timestamp(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def parse_timestamp(text: Any) -> datetime | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    try:
        return datetime.strptime(raw, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def should_run_shop(
    state: dict[str, Any],
    uid: str,
    shop_key: str,
    config_hash: str,
    now: datetime,
    *,
    force_run: bool = False,
) -> tuple[bool, str]:
    """Return ``(should_run, reason_or_next_run_str)`` for a UID + shop."""
    if force_run:
        return True, "force"
    uid_key = str(uid or "default").strip() or "default"
    accounts = state.get("accounts")
    if not isinstance(accounts, dict):
        return True, "first_run"
    acct = accounts.get(uid_key)
    if not isinstance(acct, dict):
        return True, "first_run"
    record = acct.get(shop_key)
    if not isinstance(record, dict):
        return True, "first_run"
    if record.get("incomplete"):
        return True, "incomplete"
    if str(record.get("config_hash") or "") != str(config_hash):
        return True, "config_changed"
    next_run_str = str(record.get("next_run_at") or "").strip()
    next_run_dt = parse_timestamp(next_run_str)
    if next_run_dt is None:
        return True, "missing_timestamp"
    if now >= next_run_dt:
        return True, "due"
    return False, next_run_str


def _shop_record(state: dict[str, Any], uid: str, shop_key: str) -> dict[str, Any]:
    uid_key = str(uid or "default").strip() or "default"
    accounts = state.setdefault("accounts", {})
    if not isinstance(accounts, dict):
        accounts = {}
        state["accounts"] = accounts
    acct = accounts.setdefault(uid_key, {})
    if not isinstance(acct, dict):
        acct = {}
        accounts[uid_key] = acct
    if not isinstance(acct.get(shop_key), dict):
        acct[shop_key] = {}
    return acct[shop_key]


def record_shop_receipt(
    state: dict[str, Any], uid: str, shop_key: str, now: datetime,
    item: dict[str, Any], quantity: int, evidence: str, total_price: int | None,
) -> dict[str, Any]:
    """Keep confirmed purchases independent of the last *completed* scan."""
    record = _shop_record(state, uid, shop_key)
    receipts = record.get("receipts")
    if not isinstance(receipts, list):
        receipts = []
    receipt = {
        "time": format_timestamp(now), "name": item["name"], "period": item["period"],
        "quantity": quantity, "evidence": evidence,
        "reset_at": format_timestamp(compute_next_refresh_time(now, item["period"])),
    }
    if shop_key == "black_moon_hq":
        receipt.update(currency=item["currency"], total_price=total_price)
    else:
        receipt["quoted_costs"] = [
            {"currency": c["medal"], "total_price": c["unit_cost"] * quantity,
             "balance_before_text": item.get("balance_texts", {}).get(c["medal"])}
            for c in item["costs"]
        ]
    record["receipts"] = [
        r for r in receipts if isinstance(r, dict) and str(r.get("reset_at", "")) > receipt["time"]
    ] + [receipt]
    record["incomplete"] = True
    return receipt


def current_hq_purchases(state: dict[str, Any], uid: str, now: datetime) -> dict[tuple[str, str, str], int]:
    """The HQ caps are per refresh. Exchange caps are per invocation."""
    record = state
    for key in ("accounts", str(uid), "black_moon_hq"):
        record = record.get(key)
        if not isinstance(record, dict):
            return {}
    totals: dict[tuple[str, str, str], int] = {}
    receipts = record.get("receipts")
    if isinstance(receipts, list):
        for r in receipts:
            if (isinstance(r, dict) and isinstance(r.get("quantity"), int) and r["quantity"] > 0
                    and str(r.get("reset_at", "")) > format_timestamp(now)):
                key = (str(r.get("name")), str(r.get("period")), str(r.get("currency")))
                totals[key] = totals.get(key, 0) + r["quantity"]
    return totals


def update_shop_schedule_state(
    state: dict[str, Any],
    uid: str,
    shop_key: str,
    config_hash: str,
    now: datetime,
    next_run: datetime,
    *,
    summary: str = "",
) -> None:
    """Update per-UID shop scheduling entry in-place."""
    record = _shop_record(state, uid, shop_key)
    record.pop("incomplete", None)
    record.update({
        "config_hash": str(config_hash),
        "last_run_at": format_timestamp(now),
        "next_run_at": format_timestamp(next_run),
        "summary": str(summary),
    })
