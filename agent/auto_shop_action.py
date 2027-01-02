"""Custom MaaFramework action for AutoShop (自动商店周期采购)."""
from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime
from typing import Any, Callable

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from agent.consumption_ocr import ocr_roi
from agent.utils.action_helpers import parse_action_param, poll_screen, swipe_points, tap_point
from agent.utils.input_guard import safe_screencap, sleep_with_stop
from agent.utils.lobby_nav import dismiss_reward_popup_if_present, is_stopping, open_drawer, return_to_lobby
from agent.utils.network_guard import request_task_stop, retry_on_network_restart
from agent.utils.mall_nav import (
    enter_current_city_chamber_exchange,
    enter_mall_from_open_drawer,
    read_drawer_uid,
    select_mall_tab,
)
from maa_resonance.logic.task_log import mask_uid
from maa_resonance.logic.auto_shop import (
    SHOP_QUANTITY_GRAY_ROI,
    SHOP_QUANTITY_PROBE_ROI,
    SHOP_QUANTITY_ROI,
    SHOP_SHORT_QUANTITY_ROI,
    SHOP_WIDE_QUANTITY_ROI,
    DEFAULT_AUTO_SHOP_STATE_PATH,
    AutoShopBusy,
    AutoShopStateError,
    auto_shop_account_lock,
    DEFAULT_CHAMBER_ITEMS,
    DEFAULT_CHAMBER_RESERVE,
    DEFAULT_FUMING_ITEMS,
    DEFAULT_FUMING_PURPLE_RESERVE,
    DEFAULT_HQ_GOLD_ITEMS,
    DEFAULT_HQ_GOLD_RESERVE,
    DEFAULT_HQ_TICKET_ITEMS,
    DEFAULT_HQ_TICKET_RESERVE,
    EXCHANGE_LIST_ROI,
    EXCHANGE_SCROLL_DOWN_SWIPE,
    HQ_BALANCE_ROI,
    HQ_GRID_ROI,
    HQ_SCROLL_DOWN_SWIPE,
    PERIOD_KEYS,
    SHOP_POPUP_ROI,
    ShopBuyRule,
    ShopOffers,
    affordable_exchange_quantity,
    compute_rule_remaining_quota,
    compute_shop_config_hash,
    compute_shop_next_run,
    confirm_hq_daily_card,
    current_hq_purchases,
    exact_exchange_debit,
    exchange_balance_after,
    exchange_quote_matches,
    format_shop_buy_rules,
    format_timestamp,
    hq_daily_probe,
    hq_quote_consistent,
    load_auto_shop_state,
    merged_exchange_slider,
    read_shop_quantity,
    parse_exchange_shop_rows,
    parse_hq_balances,
    parse_hq_shop_cards,
    parse_reserve_amount,
    parse_shop_confirm_popup,
    plan_affordable_quantity,
    record_shop_receipt,
    resolve_shop_buy_rules,
    save_auto_shop_state,
    shop_item_name_matches,
    shop_quantity_clipped_digits,
    shop_quantity_left_digit,
    shop_quantity_probe,
    should_run_shop,
    tracked_fuming_button,
    update_shop_schedule_state,
)
from maa_resonance.logic.consumption_ocr import trusted_entry
from maa_resonance.logic.daily_routine import (
    DRAWER_CLOSE_POINT,
    REWARD_POPUP_HINT_ROI,
    REWARD_POPUP_TITLE_ROI,
    REWARD_POPUP_TOP_SAFE_POINT,
)

AUTO_SHOP_ATTACH_NODES: tuple[str, ...] = (
    "AutoShopOptScheduleMode",
    "AutoShopOptBlackMoonHqEnabled",
    "AutoShopOptHqGoldItems",
    "AutoShopOptHqGoldConfig",
    "AutoShopOptHqTicketEnabled",
    "AutoShopOptHqTicketItems",
    "AutoShopOptHqTicketConfig",
    "AutoShopOptFumingEnabled",
    "AutoShopOptFumingItems",
    "AutoShopOptFumingConfig",
    "AutoShopOptFumingAllowGoldMedal",
    "AutoShopOptChamberEnabled",
    "AutoShopOptChamberItems",
    "AutoShopOptChamberConfig",
)


def _resolve_shop_params(context: Context, argv: Any) -> dict[str, Any]:
    merged = dict(parse_action_param(getattr(argv, "custom_action_param", None)))
    get_node_data = getattr(context, "get_node_data", None)
    if callable(get_node_data):
        for node_name in AUTO_SHOP_ATTACH_NODES:
            try:
                node_data = get_node_data(node_name)
            except Exception:
                node_data = None
            if isinstance(node_data, dict) and isinstance(node_data.get("attach"), dict):
                merged.update(node_data["attach"])
    return merged


ReceiptWriter = Callable[[str, dict[str, Any], int, str, int | None], dict[str, Any] | None]


def _confirm_shop_receipt(
    context: Context, prefix: str, item: dict[str, Any], quantity: int, shop_kind: str,
    *, write_receipt: ReceiptWriter | None = None, total_price: int | None = None,
    receipt_name: str | None = None,
) -> bool:
    stock_rows: list[dict[str, Any]] = []

    def receipt(frame: Any, index: int) -> str | None:
        title = ocr_roi(context, frame, f"{prefix}Title{index}", REWARD_POPUP_TITLE_ROI)
        if any(trusted_entry(e) and "获得物品" == "".join(str(e.get("text") or "").split()) for e in title):
            return "reward"
        remaining = item.get("remaining")
        if not isinstance(remaining, int) or remaining < quantity:
            return None
        if shop_kind == "hq":
            entries = ocr_roi(context, frame, f"{prefix}Shelf{index}", HQ_GRID_ROI)
            rows = parse_hq_shop_cards(entries, frame)
        else:
            entries = ocr_roi(context, frame, f"{prefix}Shelf{index}", EXCHANGE_LIST_ROI)
            rows = parse_exchange_shop_rows(entries, frame, classify_medal=shop_kind == "fuming")
        # Stock changes are evidence only for a unique listing. Accept the
        # original spelling or the name independently verified in the popup.
        matches = [r for r in rows if r["name"] in (item["name"], receipt_name)
                   and r["period"] == item["period"] and r.get("currency") == item.get("currency")]
        if len(matches) != 1:
            return None
        row = matches[0]
        if row.get("remaining") == remaining - quantity or (row["sold_out"] and remaining == quantity):
            stock_rows.extend(rows)
            return "stock"
        return None

    frame, received, aborted = poll_screen(
        context, receipt, initial_delay=0, interval=0.4, max_checks=4,
        screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
    )
    if aborted or not received:
        print("[AutoShop] 已提交付款，但未能确认获得物品，停止采购以便核对。", flush=True)
        return False
    # Retain both spellings without rewriting the raw shelf.
    receipt_item = item
    if receipt_name and receipt_name != item["name"]:
        receipt_item = dict(item, name=receipt_name, shelf_name=item["name"])
    # A subsequent dialog dismissal or a later order may fail or restart.
    # Commit the verified receipt before issuing another input.
    saved = None
    if write_receipt:
        try:
            saved = write_receipt(shop_kind, receipt_item, quantity, received, total_price)
        except OSError as exc:
            print(f"[AutoShop] 已确认购买 {receipt_item['name']} × {quantity}，保存回执失败，停止采购。{exc}", flush=True)
            return False
    if received != "stock" and not dismiss_reward_popup_if_present(
        context, prefix, image=frame, dismiss_point=REWARD_POPUP_TOP_SAFE_POINT,
    ):
        return False
    if shop_kind != "hq" and saved and saved.get("quoted_costs"):
        # A missing/rounded shelf reading must never lead to resubmission.
        # The next normal state save will include the post-receipt observation.
        def read_balances(tag: str) -> list[dict[str, Any]]:
            shelf = safe_screencap(context)
            if shelf is None:
                return []
            entries = ocr_roi(context, shelf, f"{prefix}{tag}", EXCHANGE_LIST_ROI)
            return parse_exchange_shop_rows(entries, shelf, classify_medal=shop_kind == "fuming")

        rows = stock_rows if received == "stock" else read_balances("BalanceAfter")
        mismatch = False
        for quote in saved["quoted_costs"]:
            currency = quote["currency"]
            before = quote.get("balance_before_text")
            after = exchange_balance_after(receipt_item, rows, currency)
            debit = exact_exchange_debit(before, after)
            if debit is not None and debit != quote["total_price"]:
                # A just-dismissed reward can expose the previous shelf for a frame.
                if not sleep_with_stop(context, .3):
                    return False
                second = exchange_balance_after(receipt_item, read_balances("BalanceRecheck"), currency)
                if (checked := exact_exchange_debit(before, second)) is not None:
                    after, debit = second, checked
            if debit is not None:
                quote["observed_balance_change"] = -debit
                mismatch |= debit != quote["total_price"]
            quote["balance_after_text"] = after
            unit = {"mileage": "里程", "purple_medal": "蓝带紫章", "gold_medal": "橙带金章"}.get(currency, currency)
            print(f"[AutoShop] {receipt_item['name']} × {quantity} 标价 {quote['total_price']} {unit}，"
                  f"货架余额显示 {before or '未读取'} → {after or '未读取'}。", flush=True)
        if mismatch:
            print("[AutoShop] 已记录兑换回执，余额变化与报价不符，停止后续兑换。", flush=True)
            return False
    return True


def _wait_popup(
    context: Context,
    prefix: str,
    shop_kind: str,
) -> tuple[Any | None, dict[str, Any] | None, bool]:
    def _check(frame: Any, idx: int) -> dict[str, Any] | None:
        entries = ocr_roi(context, frame, f"{prefix}Pop{idx}", SHOP_POPUP_ROI)
        return parse_shop_confirm_popup(entries, frame, shop_kind=shop_kind)

    return poll_screen(
        context,
        _check,
        initial_delay=0.75,
        interval=0.35,
        max_checks=3,
        screencap_fn=safe_screencap,
        sleep_fn=sleep_with_stop,
    )


def _hq_slider_pair(
    context: Context, image: Any, name: str, popup: dict[str, Any], maximum: int,
) -> tuple[int, int] | None:
    """Use complete reads instead of the narrow crop that breaks small glyphs."""
    wide = ocr_roi(context, image, f"{name}Qty0", SHOP_QUANTITY_ROI)
    clipped = shop_quantity_clipped_digits(image, wide)
    if len(wide) > 1 and not clipped:
        return None
    local = read_shop_quantity(wide, local=True)
    text = str(wide[0].get("text", "")).strip() if wide else ""
    only_left = bool(wide and shop_quantity_left_digit(wide[0]))
    if clipped and (not popup.get("quantity_bare") or (popup.get("quantity_bare_score") or 0) < .9):
        return None
    if wide and not local and not only_left and not clipped and not (text.isdigit() and len(text) >= 2):
        return None
    if popup.get("quantity_fragment") and not local:
        return None
    observed = None
    # Rejected partial boxes require a third unthresholded grayscale read
    # at a different scale. The requested amount never supplies a digit.
    modes = ("contrast", "threshold", "gray") if clipped else ("contrast", "threshold")
    for mode in modes:
        probe = shop_quantity_probe(image, mode=mode)
        if probe is None:
            return None
        frame, alike = probe
        roi = SHOP_QUANTITY_GRAY_ROI if mode == "gray" else SHOP_QUANTITY_PROBE_ROI
        entries = ocr_roi(context, frame, f"{name}Qty{mode.title()}", roi)
        if len(entries) != 1 or not trusted_entry(entries[0], min_score=.9):
            return None
        pair = read_shop_quantity(entries, local=True)
        if not pair or pair[1] != maximum or (pair[0] == pair[1]) != alike:
            return None
        if entries[0].get("text") != f"{pair[0]}/{pair[1]}" or observed not in (None, pair):
            return None
        observed = pair
    current, total = observed
    if local not in (None, observed) or popup.get("quantity_fragment") not in (None, total):
        return None
    # Bare OCR and the surviving denominator can only veto a verified pair.
    allowed = {f"{current}1{total}", f"{current}{total}"}
    if popup.get("quantity_bare") and popup["quantity_bare"] not in allowed:
        return None
    if wide and not local and not clipped and text not in ({str(current)} if only_left else allowed):
        return None
    return observed


def _local_quantity(
    context: Context, image: Any, name: str, *, maximum: int, hq_popup: dict[str, Any] | None = None,
    exchange_popup: dict[str, Any] | None = None,
) -> tuple[int, int] | None:
    """Retry a missing slash with an isolated crop, never by splitting a digit string."""
    if hq_popup and hq_popup.get("quantity_fragment"):
        if not 1 <= maximum < 10:
            return None
        return _hq_slider_pair(context, image, name, hq_popup, maximum)
    if (hq_popup and hq_popup.get("quantity_bare") and 1 <= maximum < 10
            and shop_quantity_probe(image) is not None):
        return _hq_slider_pair(context, image, name, hq_popup, maximum)
    if maximum >= 100:
        regions = (SHOP_WIDE_QUANTITY_ROI,)
    elif maximum >= 10:
        regions = (SHOP_QUANTITY_ROI, SHOP_WIDE_QUANTITY_ROI)
    else:
        # The second crop fits single-digit pairs only. In the PC replay
        # the wider field reads 214 at 97% even though the display is 2/4.
        regions = (SHOP_QUANTITY_ROI, SHOP_SHORT_QUANTITY_ROI)
    bare: set[str] = set()
    mode = "binary"
    for idx, roi in enumerate(regions):
        if is_stopping(context):
            return None
        entries = ocr_roi(context, image, f"{name}Qty{idx}", roi)
        pair = read_shop_quantity(entries, local=True)
        if pair:
            return pair
        if not entries:
            continue
        if len(entries) != 1:
            return None
        text = str(entries[0].get("text", "")).strip()
        if text.isdigit():
            if len(text) > 1:
                bare.add(text)
            if (idx == 0 and 1 <= maximum < 10 and exchange_popup
                    and merged_exchange_slider(exchange_popup, entries[0])):
                # The short crop can retain only a numerator and a speck of
                # the denominator. Read the entire original slider instead.
                mode = "contrast"
                break
        # On MuMu 6/7 the narrow reread contains a single weak "O".
        # Allow a pixel check in this case, never overriding a fraction.
        elif maximum >= 10 or idx != 1 or text != "O" or trusted_entry(entries[0]):
            return None  # Never discard a conflicting or weak fraction.
    if maximum >= 10 or is_stopping(context) or (probe := shop_quantity_probe(image, mode=mode)) is None:
        return None
    frame, alike = probe
    enlarged = ocr_roi(context, frame, f"{name}QtyContrast", SHOP_QUANTITY_PROBE_ROI)
    if is_stopping(context) or len(enlarged) != 1 or not trusted_entry(enlarged[0], min_score=.9):
        return None
    pair = read_shop_quantity(enlarged, local=True)
    if not pair or pair[1] != maximum or (pair[0] == pair[1]) != alike:
        return None
    current, total = pair
    # Only a literal slash read from the enlarged image can supply a value.
    # Prior bare strings may veto it but never supply either quantity.
    if enlarged[0].get("text") != f"{current}/{total}" or bare - {f"{current}1{total}", f"{current}{total}"}:
        return None
    return pair


def _read_shop_popup(context: Context, name: str, shop_kind: str, *, maximum: int) -> dict[str, Any] | None:
    image = safe_screencap(context)
    if image is None:
        return None
    entries = ocr_roi(context, image, name, SHOP_POPUP_ROI)
    popup = parse_shop_confirm_popup(entries, image, shop_kind=shop_kind)
    if (popup and popup.get("cur_qty") is None
            and (not popup.get("invalid_quantity") or popup.get("quantity_fragment"))):
        pair = _local_quantity(context, image, name, maximum=maximum,
                               hq_popup=popup if shop_kind == "hq" else None,
                               exchange_popup=popup if shop_kind == "fuming" else None)
        if is_stopping(context):
            return None
        if pair and pair[1] == maximum:
            popup.update(cur_qty=pair[0], max_qty=pair[1], invalid_quantity=False)
    return popup


def _exceeds_shelf_limit(popup: dict[str, Any], item: dict[str, Any]) -> bool:
    """The wallet can lower a modal's maximum, but never raise the shelf limit."""
    stock = item.get("remaining")
    maximum = popup.get("max_qty")
    return type(stock) is int and type(maximum) is int and maximum > stock


def _verified_popup_quantity(
    popup: dict[str, Any], item_name: str, currency: str | None = None
) -> int | None:
    quantity = popup.get("cur_qty")
    maximum = popup.get("max_qty")
    if popup.get("invalid_quantity") or type(quantity) is not int or type(maximum) is not int or not 1 <= quantity <= maximum:
        return None
    if not shop_item_name_matches(popup.get("item_name"), item_name):
        return None
    if currency is not None and popup.get("currency") != currency:
        return None
    return quantity


def _recheck_shop_minimum(
    context: Context, prefix: str, popup: dict[str, Any], row: dict[str, Any], shop_kind: str,
    *, image: Any = None,
) -> dict[str, Any] | None:
    """Verify split glyphs in place, or recheck a missing fraction on a fresh minimum."""
    stock = row.get("remaining")

    def matches_unit(offer: dict[str, Any]) -> bool:
        if offer["item_name"] != row["name"]:
            return False
        if shop_kind == "hq":
            return (offer["currency"] == row["currency"] and offer["price"] == row.get("unit_cost")
                    and type(offer["price"]) is int and offer["price"] > 0)
        return exchange_quote_matches(offer, row, 1)

    if (
        type(stock) is not int or stock < 1
        or not popup.get("minimum_visible")
        or not matches_unit(popup)
    ):
        return popup
    if popup.get("invalid_quantity"):
        if shop_kind == "hq" and popup.get("quantity_fragment") and image is not None and stock < 10:
            pair = _local_quantity(context, image, f"{prefix}Initial", maximum=stock, hq_popup=popup)
            if pair == (1, stock):
                return dict(popup, cur_qty=pair[0], max_qty=pair[1], invalid_quantity=False)
        return popup
    if not tap_point(context, f"{prefix}Minimum", popup["min_pt"]) or not sleep_with_stop(context, 0.45):
        return None
    frame = safe_screencap(context)
    if frame is None:
        return None
    entries = ocr_roi(context, frame, f"{prefix}VerifyPopup", SHOP_POPUP_ROI)
    refreshed = parse_shop_confirm_popup(entries, frame, shop_kind=shop_kind)
    if refreshed is None:
        return None
    pair = _local_quantity(context, frame, f"{prefix}Verify", maximum=stock,
                           hq_popup=refreshed if shop_kind == "hq" else None)
    # The pressed 最少 button can fade to 最. Its label only authorizes the
    # preceding tap, while the fresh quantity, quote and stock verify the result.
    if (
        pair != (1, stock) or (refreshed.get("invalid_quantity") and not refreshed.get("quantity_fragment"))
        or not matches_unit(refreshed)
        or refreshed.get("cur_qty") not in (None, 1) or refreshed.get("max_qty") not in (None, stock)
    ):
        return dict(refreshed, cur_qty=None)
    print(f"[AutoShop] {shop_kind}「{row['name']}」复核最少数量为 1/{stock}，单件报价与货架一致。", flush=True)
    return dict(refreshed, cur_qty=pair[0], max_qty=pair[1], invalid_quantity=False)


def _recheck_hq_quote(
    context: Context, prefix: str, popup: dict[str, Any], unit_cost: int,
    previous: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """A slider can update before the total. Recheck the same order without another input."""
    qty = popup["cur_qty"]
    prior = (previous["cur_qty"], previous["price"]) if previous else None
    if hq_quote_consistent(qty, popup.get("price"), unit_cost, prior):
        return popup
    if not sleep_with_stop(context, .3):
        return None
    fresh = _read_shop_popup(context, f"{prefix}QuoteRecheck", "hq", maximum=popup["max_qty"])
    if fresh is None or is_stopping(context):
        return None
    if (fresh["item_name"] != popup["item_name"] or fresh["max_qty"] != popup["max_qty"]
            or _verified_popup_quantity(fresh, popup["item_name"], popup["currency"]) != qty
            or not hq_quote_consistent(qty, fresh.get("price"), unit_cost, prior)):
        return dict(fresh, price=None)
    return fresh


def _adjust_popup_quantity(
    context: Context,
    prefix: str,
    popup: dict[str, Any],
    target_qty: int,
    *,
    shop_kind: str,
    exchange_row: dict[str, Any] | None = None,
    hq_unit_cost: int | None = None,
) -> dict[str, Any] | None:
    """Read the actual quantity after each batch of at most 40 adjustment taps."""
    item_name = popup["item_name"]
    currency = popup.get("currency") if shop_kind == "hq" else None
    cur_qty = _verified_popup_quantity(popup, item_name, currency)
    if cur_qty is None or not 1 <= target_qty <= popup["max_qty"] or target_qty == cur_qty:
        return popup
    max_qty = popup["max_qty"]
    routes = [
        (abs(target_qty - cur_qty), cur_qty, None),
        (target_qty, 1, "min_pt"),
        (1 + max_qty - target_qty, max_qty, "max_pt"),
    ]
    _, position, jump = min(routes, key=lambda route: route[0])
    if jump:
        if not tap_point(context, f"{prefix}Jump", popup[jump]) or not sleep_with_stop(context, 0.3):
            return None
    while True:
        step = 1 if target_qty > position else -1
        button = "inc_pt" if step == 1 else "dec_pt"
        for _ in range(min(abs(target_qty - position), 40)):
            if not tap_point(context, f"{prefix}Step", popup[button]) or not sleep_with_stop(context, 0.16):
                return None
            position += step
        previous = popup
        popup = _read_shop_popup(context, f"{prefix}PopRefreshed", shop_kind, maximum=max_qty)
        if popup is None:
            return None
        observed = _verified_popup_quantity(popup, item_name, currency)
        if (observed != position or popup["max_qty"] != max_qty or popup["item_name"] != item_name
                or (exchange_row is not None and not exchange_quote_matches(popup, exchange_row, position))):
            return dict(popup, cur_qty=None, invalid_quantity=True)
        if hq_unit_cost is not None:
            popup = _recheck_hq_quote(context, prefix, popup, hq_unit_cost, previous)
            if popup is None or popup.get("price") is None:
                return popup
        if position == target_qty:
            return popup


def _plan_scan_directions(
    rule: ShopBuyRule,
    seen_page_hint: dict[tuple[Any, ...], int],
    *,
    scroll_pos: int,
    at_top: bool,
    at_bottom: bool,
    expected_currency: str | None = None,
) -> list[str]:
    """Choose the initial scan direction from page hints and boundary state, plus optional reverse pass."""
    hint_pos: int | None = None
    for hkey, hpos in seen_page_hint.items():
        h_name, h_period = hkey[0], hkey[1]
        h_cur = hkey[2] if len(hkey) >= 3 else None
        if expected_currency is not None and h_cur is not None and h_cur != expected_currency:
            continue
        if _rule_matches_item(rule, h_name, h_period, h_cur):
            hint_pos = hpos
            break

    if hint_pos is not None and hint_pos < scroll_pos and not at_top:
        initial_dir = "up"
    elif hint_pos is not None and hint_pos > scroll_pos and not at_bottom:
        initial_dir = "down"
    elif at_bottom and not at_top:
        initial_dir = "up"
    else:
        initial_dir = "down"

    started_at_opposite = (initial_dir == "down" and at_top) or (initial_dir == "up" and at_bottom)
    if started_at_opposite:
        return [initial_dir]
    reverse_dir = "up" if initial_dir == "down" else "down"
    return [initial_dir, reverse_dir]


def _step_shop_scroll(
    context: Context,
    tag: str,
    swipe_down_coords: tuple[int, int, int, int],
    direction: str,
    *,
    scroll_pos: int,
) -> tuple[bool, int]:
    """Swipe down or up one shop page and return ``(ok, updated_scroll_pos)``."""
    x1, y1, x2, y2 = swipe_down_coords
    start, end = ((x1, y1), (x2, y2)) if direction == "down" else ((x2, y2), (x1, y1))
    if not swipe_points(context, tag, start, end, duration=480):
        return False, scroll_pos
    if not sleep_with_stop(context, 0.7):
        return False, scroll_pos
    # Position zero is the first observed page, which can be mid-list.
    next_pos = scroll_pos + 1 if direction == "down" else scroll_pos - 1
    return True, next_pos


def _rule_matches_item(rule: ShopBuyRule, item_name: str, period: str, currency: str | None = None) -> bool:
    if period not in ("daily", "weekly", "monthly"):
        return False
    if rule.period is not None and rule.period != period:
        return False
    if rule.currency is not None and currency is not None and rule.currency != currency:
        return False
    return shop_item_name_matches(item_name, rule.item_name)


def _scrolling_shop_label(before: str, after: str) -> bool:
    # A marquee wraps the name around ×1. Its leading character is often
    # clipped. Use this only for paging, never for identifying a purchase.
    left, right = ("".join(c for c in name if "\u4e00" <= c <= "\u9fff") for name in (before, after))
    width = min(len(left), len(right)) - 1
    return width >= 4 and any((left * 2)[i:i + width] in right * 2 for i in range(len(left)))


def _same_shop_page(previous: list[dict[str, Any]], current: list[dict[str, Any]]) -> bool:
    """Detect a stationary shelf without using its animated labels as purchase evidence."""
    if not previous or len(previous) != len(current):
        return False
    changed = []
    for before, after in zip(previous, current):
        if (abs(before.get("cy", 0) - after.get("cy", 0)) > 3
                or any(before.get(key) != after.get(key)
                       for key in ("col", "period", "currency", "sold_out", "remaining"))):
            return False
        if before["name"] != after["name"]:
            changed.append((before["name"], after["name"]))
    if not changed:
        return True
    # PC can put both vouchers between two stationary rows. If multiple
    # labels move, each must also overlap its own previous scrolling text.
    return len(current) - len(changed) >= 2 and (
        len(changed) == 1 or all(_scrolling_shop_label(*pair) for pair in changed)
    )


def _all_cycles_settled(
    rule: ShopBuyRule, settled: set[ShopBuyRule], currency: str | None = None,
) -> bool:
    """Unqualified rules can still have a different weekly or monthly offer."""
    periods = {o.period for o in settled if o.item_name == rule.item_name and o.currency == currency}
    return all(period in periods for period in PERIOD_KEYS)


def _run_black_moon_hq(
    context: Context,
    prefix: str,
    gold_rules: list[ShopBuyRule],
    gold_reserve: int,
    ticket_enabled: bool,
    ticket_rules: list[ShopBuyRule],
    ticket_reserve: int,
    *,
    submitted_orders: list[str] | None = None,
    write_receipt: ReceiptWriter | None = None,
    confirmed: dict[tuple[str, str, str], int] | None = None,
) -> tuple[bool, list[str], set[str], bool]:
    """Execute priority purchases inside '总部商店'.

    Returns ``(ok, bought_logs, matched_periods, partial_due_to_budget)``.
    """
    active_rules: list[ShopBuyRule] = list(gold_rules)
    if ticket_enabled:
        active_rules.extend(ticket_rules)
    if not active_rules:
        return True, [], set(), False

    def read_page(
        tag: str, step: int | None = None, rule: ShopBuyRule | None = None,
    ) -> tuple[dict[str, int | None], list[dict[str, Any]]] | None:
        def ready(frame: Any, idx: int) -> tuple[dict[str, int | None], list[dict[str, Any]]] | None:
            suffix = str(idx) if step is None else str(step) + (f"Retry{idx}" if idx else "")
            bal = parse_hq_balances(ocr_roi(context, frame, f"{tag}Bal{suffix}", HQ_BALANCE_ROI))
            grid = ocr_roi(context, frame, f"{tag}Grid{suffix}", HQ_GRID_ROI)
            cards = parse_hq_shop_cards(grid, frame)
            if rule and rule.period in (None, "daily"):
                for index, card in enumerate(cards):
                    if card["name"] != rule.item_name or card["currency"] != (rule.currency or "gold"):
                        continue
                    roi = hq_daily_probe(grid, card)
                    if roi and not is_stopping(context):
                        local = ocr_roi(context, frame, f"{tag}DailyCard{suffix}", roi)
                        checked = confirm_hq_daily_card(grid, card, local, frame)
                        if checked:
                            cards[index] = checked
                        break
            # During a tab switch the previous banner can yield plausible names.
            # Require a limit badge or an identifiable shelf currency on this frame.
            if any(c.get("period") in PERIOD_KEYS and c["period"] != "unlimited"
                   or c.get("currency") in ("gold", "ticket") and bal.get(c["currency"]) is not None
                   for c in cards):
                return bal, cards
            return None

        _, result, aborted = poll_screen(
            context, ready, initial_delay=0, interval=.45, max_checks=12,
            screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
        )
        return None if aborted or is_stopping(context) else result

    ready_res = read_page(f"{prefix}Init")
    if ready_res is None:
        print("[AutoShop] 黑月总部商店货架未加载，跳过。", flush=True)
        return False, [], set(), False

    bought_logs: list[str] = []
    matched_periods: set[str] = set()
    partial_due_to_budget = False
    offers = ShopOffers(active_rules, hq=True)
    purchased = offers.hq_purchases(confirmed or {})
    settled: set[ShopBuyRule] = set()
    available: dict[str, int] = {}
    seen_page_hint: dict[tuple[str, str, str], int] = {}
    scroll_pos = 0
    at_top = False
    at_bottom = False

    for rule_idx, rule in enumerate(active_rules):
        expected_currency = rule.currency or "gold"
        if expected_currency == "huashi" or (expected_currency == "ticket" and not ticket_enabled):
            continue
        reserve = ticket_reserve if expected_currency == "ticket" else gold_reserve

        if rule.period is not None and offers.resolve(rule.item_name, rule.period, expected_currency) in settled:
            matched_periods.add(rule.period)
            continue

        directions = _plan_scan_directions(
            rule,
            seen_page_hint,
            scroll_pos=scroll_pos,
            at_top=at_top,
            at_bottom=at_bottom,
            expected_currency=expected_currency,
        )
        rule_done = False
        # A prior period-specific order may have moved off the shelf. Still
        # scan for any other cycles covered by a period-free rule.
        rule_matched = rule.period is None and any(
            o.item_name == rule.item_name and o.currency == expected_currency for o in settled
        )

        for direction in directions:
            if rule_done:
                break
            previous = []
            page_step = 0
            while True:
                page = read_page(f"{prefix}R{rule_idx}", page_step, rule)
                if page is None:
                    print("[AutoShop] 黑月总部列表读取中断，本次检查未完成。", flush=True)
                    return False, bought_logs, matched_periods, partial_due_to_budget
                bal, cards = page
                if _same_shop_page(previous, cards):
                    if direction == "down":
                        at_bottom = True
                        scroll_pos -= 1
                    else:
                        at_top = True
                        scroll_pos += 1
                previous = cards

                for card_info in cards:
                    if card_info["period"] in PERIOD_KEYS:
                        ckey = (card_info["name"], card_info["period"], card_info["currency"])
                        seen_page_hint[ckey] = scroll_pos
                        if card_info["sold_out"] and (sold := offers.resolve(*ckey)) is not None:
                            settled.add(sold)

                rescan_same_page = False
                for card in cards:
                    if not _rule_matches_item(rule, card["name"], card["period"], card["currency"]):
                        continue
                    if card["currency"] != expected_currency:
                        continue
                    offer = offers.resolve(card["name"], card["period"], expected_currency)
                    if offer is None or offer.item_name != rule.item_name:
                        continue
                    rule_matched = True
                    matched_periods.add(card["period"])
                    if offer in settled:
                        if rule.period is not None:
                            rule_done = True
                            break
                        continue

                    allowed_qty = compute_rule_remaining_quota(
                        offer,
                        remaining=card.get("remaining"),
                        limit_total=card.get("limit_total"),
                        confirmed=purchased.get(offer, 0),
                    )
                    if allowed_qty is not None and allowed_qty <= 0:
                        print(
                            f"[AutoShop] 黑月总部「{card['name']}」({card['period']}) 已达设定上限 *{offer.max_buy}，跳过。",
                            flush=True,
                        )
                        settled.add(offer)
                        if rule.period is not None:
                            rule_done = True
                            break
                        continue

                    cur_balance = bal.get(expected_currency)
                    if cur_balance is None:
                        print(f"[AutoShop] 黑月总部「{card['name']}」余额未读清，本次检查未完成。", flush=True)
                        return False, bought_logs, matched_periods, partial_due_to_budget
                    cur_balance = min(cur_balance, available.get(expected_currency, cur_balance))
                    est_unit = card.get("unit_cost") or 1
                    if card.get("unit_cost") and cur_balance - est_unit < reserve:
                        print(
                            f"[AutoShop] 黑月总部跳过「{card['name']}」({card['period']}): "
                            f"余额 {cur_balance} 扣单价 {est_unit} 将低于保留下限 {reserve}。",
                            flush=True,
                        )
                        partial_due_to_budget = True
                        settled.add(offer)
                        if rule.period is not None:
                            rule_done = True
                            break
                        continue

                    if not tap_point(context, f"{prefix}TapR{rule_idx}", card["tap_point"]):
                        return False, bought_logs, matched_periods, partial_due_to_budget
                    _pop_img, popup, pop_aborted = _wait_popup(context, f"{prefix}R{rule_idx}", "hq")
                    if pop_aborted:
                        return False, bought_logs, matched_periods, partial_due_to_budget
                    if popup is None:
                        print(f"[AutoShop] 黑月总部「{card['name']}」未识别到购买确认窗，停止采购。", flush=True)
                        return False, bought_logs, matched_periods, partial_due_to_budget

                    if offers.resolve(popup["item_name"], card["period"], expected_currency) != offer:
                        print(
                            f"[AutoShop] 安全拦截：弹窗商品名「{popup['item_name']}」与预期「{rule.item_name}」不符，已取消。",
                            flush=True,
                        )
                        tap_point(context, f"{prefix}CancelMismatch{rule_idx}", popup["cancel_pt"])
                        sleep_with_stop(context, 0.55)
                        return False, bought_logs, matched_periods, partial_due_to_budget

                    if popup["currency"] != expected_currency:
                        print(
                            f"[AutoShop] 安全拦截：弹窗货币「{popup['currency']}」非预期「{expected_currency}」（严禁桦石），已取消。",
                            flush=True,
                        )
                        tap_point(context, f"{prefix}CancelCurrency{rule_idx}", popup["cancel_pt"])
                        sleep_with_stop(context, 0.55)
                        return False, bought_logs, matched_periods, partial_due_to_budget

                    if popup.get("cur_qty") is None and popup.get("max_qty") is None:
                        popup = _recheck_shop_minimum(context, f"{prefix}R{rule_idx}", popup, card, "hq",
                                                       image=_pop_img)
                        if popup is None:
                            return False, bought_logs, matched_periods, partial_due_to_budget
                    if _exceeds_shelf_limit(popup, card):
                        tap_point(context, f"{prefix}CancelMismatch{rule_idx}", popup["cancel_pt"])
                        sleep_with_stop(context, 0.55)
                        print(f"[AutoShop] 总部「{card['name']}」弹窗上限超过货架余量，未提交。", flush=True)
                        return False, bought_logs, matched_periods, partial_due_to_budget
                    # A lower modal reading must not enlarge the budget. HQ
                    # tier increases are allowed, using the actual higher price.
                    initial_qty = _verified_popup_quantity(popup, rule.item_name, expected_currency)
                    unit_cost = card.get("unit_cost") or (popup.get("price") if initial_qty == 1 else 0)
                    if initial_qty and unit_cost:
                        popup = _recheck_hq_quote(context, f"{prefix}R{rule_idx}", popup, unit_cost)
                        if popup is None:
                            return False, bought_logs, matched_periods, partial_due_to_budget
                    if not initial_qty or not unit_cost or not popup.get("price"):
                        tap_point(context, f"{prefix}CancelQuote{rule_idx}", popup["cancel_pt"])
                        print(f"[AutoShop] 黑月总部「{card['name']}」未能核实初始数量或报价，停止采购。", flush=True)
                        return False, bought_logs, matched_periods, partial_due_to_budget
                    if initial_qty == 1:
                        unit_cost = popup["price"]
                    max_qty = popup.get("max_qty") or card.get("remaining") or 1
                    desired_qty = min(max_qty, allowed_qty) if allowed_qty is not None else max_qty
                    target_qty = plan_affordable_quantity(cur_balance, reserve, unit_cost, desired_qty)
                    if target_qty <= 0:
                        if not tap_point(context, f"{prefix}CancelReserve{rule_idx}", popup["cancel_pt"]):
                            return False, bought_logs, matched_periods, partial_due_to_budget
                        if not sleep_with_stop(context, 0.55) or unit_cost <= 0:
                            return False, bought_logs, matched_periods, partial_due_to_budget
                        partial_due_to_budget = True
                        settled.add(offer)
                        if rule.period is not None:
                            rule_done = True
                            break
                        continue

                    adjusted = _adjust_popup_quantity(
                        context,
                        f"{prefix}AdjR{rule_idx}",
                        popup,
                        target_qty,
                        shop_kind="hq",
                        hq_unit_cost=unit_cost,
                    )
                    if adjusted is None:
                        return False, bought_logs, matched_periods, partial_due_to_budget

                    # Read the actual total after each decrement; tiered prices cannot be extrapolated.
                    expected_qty = target_qty
                    verified = False
                    for dec_try in range(13):
                        final_qty = _verified_popup_quantity(adjusted, rule.item_name, expected_currency)
                        total_price = adjusted.get("price")
                        valid_quote = (final_qty == expected_qty and adjusted.get("max_qty") == max_qty
                                       and adjusted.get("item_name") == popup["item_name"]
                                       and type(total_price) is int and total_price > 0
                                       and (final_qty != 1 or popup.get("cur_qty") != 1 or total_price == unit_cost))
                        if not valid_quote:
                            break
                        if cur_balance - total_price >= reserve:
                            verified = True
                            break
                        if final_qty <= 1 or dec_try == 12:
                            break
                        if not tap_point(context, f"{prefix}EscDec{rule_idx}_{dec_try}", adjusted["dec_pt"]):
                            return False, bought_logs, matched_periods, partial_due_to_budget
                        if not sleep_with_stop(context, 0.25):
                            return False, bought_logs, matched_periods, partial_due_to_budget
                        previous = adjusted
                        adjusted = _read_shop_popup(context, f"{prefix}EscChk{rule_idx}_{dec_try}", "hq",
                                                    maximum=max_qty)
                        if adjusted is None:
                            return False, bought_logs, matched_periods, partial_due_to_budget
                        expected_qty -= 1
                        if (_verified_popup_quantity(adjusted, popup["item_name"], expected_currency) == expected_qty
                                and adjusted["item_name"] == popup["item_name"] and adjusted["max_qty"] == max_qty):
                            adjusted = _recheck_hq_quote(
                                context, f"{prefix}Esc{rule_idx}_{dec_try}", adjusted, unit_cost, previous,
                            )
                            if adjusted is None:
                                return False, bought_logs, matched_periods, partial_due_to_budget

                    if not verified:
                        if not tap_point(context, f"{prefix}CancelEsc{rule_idx}", adjusted["cancel_pt"]):
                            return False, bought_logs, matched_periods, partial_due_to_budget
                        if not sleep_with_stop(context, 0.55):
                            return False, bought_logs, matched_periods, partial_due_to_budget
                        if not valid_quote:
                            print(f"[AutoShop] 黑月总部「{card['name']}」未能核实购买数量或价格，停止采购。", flush=True)
                            return False, bought_logs, matched_periods, partial_due_to_budget
                        partial_due_to_budget = True
                        settled.add(offer)
                        if rule.period is not None:
                            rule_done = True
                            break
                        continue

                    if not tap_point(context, f"{prefix}ConfirmR{rule_idx}", adjusted["confirm_pt"]):
                        return False, bought_logs, matched_periods, partial_due_to_budget
                    if submitted_orders is not None:
                        submitted_orders.append(f"黑月总部 {card['name']} × {final_qty}")
                    if not sleep_with_stop(context, 0.95):
                        return False, bought_logs, matched_periods, partial_due_to_budget
                    receipt_name = offer.item_name if adjusted["item_name"] == offer.item_name else card["name"]
                    if not _confirm_shop_receipt(
                        context, f"{prefix}AfterBuy{rule_idx}", card, final_qty, "hq",
                        write_receipt=write_receipt, total_price=total_price, receipt_name=receipt_name,
                    ):
                        return False, bought_logs, matched_periods, partial_due_to_budget
                    available[expected_currency] = cur_balance - total_price
                    bought_logs.append(f"{receipt_name}({card['period']})x{final_qty}@{total_price}")
                    if final_qty < desired_qty:
                        partial_due_to_budget = True
                    if final_qty >= max_qty:
                        at_bottom = False
                    settled.add(offer)
                    if rule.period is not None:
                        rule_done = True
                    else:
                        rescan_same_page = True
                    break

                if rule.period is None and _all_cycles_settled(rule, settled, expected_currency):
                    rule_done = True
                if rule_done:
                    break
                if rescan_same_page:
                    previous = []
                    continue
                if (direction == "down" and at_bottom) or (direction == "up" and at_top):
                    break
                if page_step >= 8:
                    print("[AutoShop] 黑月总部达到翻页上限，本次检查未完成。", flush=True)
                    return False, bought_logs, matched_periods, partial_due_to_budget
                dir_tag = "Down" if direction == "down" else "Up"
                swiped, scroll_pos = _step_shop_scroll(
                    context,
                    f"{prefix}R{rule_idx}{dir_tag}{page_step}",
                    HQ_SCROLL_DOWN_SWIPE,
                    direction,
                    scroll_pos=scroll_pos,
                )
                if not swiped:
                    return False, bought_logs, matched_periods, partial_due_to_budget
                page_step += 1
                if direction == "down":
                    at_top = False
                else:
                    at_bottom = False

        if not rule_matched:
            print(f"[AutoShop] 黑月总部未核实「{rule.raw}」的商品、周期和货币，本次检查未完成。", flush=True)
            return False, bought_logs, matched_periods, partial_due_to_budget

    return True, bought_logs, matched_periods, partial_due_to_budget


def _settled_mileage_row(context: Context, prefix: str, item: dict[str, Any]) -> dict[str, Any] | None:
    """Reacquire a clipped exchange button without reusing a swipe-time price or position."""
    pending = item.get("pending_button_quote")
    if not pending:
        return None
    previous = None
    for idx in range(4):
        if not sleep_with_stop(context, .28):
            return None
        frame = safe_screencap(context)
        if frame is None or is_stopping(context):
            return None
        entries = ocr_roi(context, frame, f"{prefix}Settle{idx}", EXCHANGE_LIST_ROI)
        matches = [r for r in parse_exchange_shop_rows(entries, frame)
                   if r["name"] == item["name"] and r["period"] == item["period"]]
        if len(matches) != 1:
            return None
        row = matches[0]
        if row["sold_out"] or any(row[k] != item[k] for k in ("remaining", "output_per_exchange")):
            return None
        if row.get("pending_button_quote") == pending:
            previous = None
            continue
        if len(row["costs"]) != 1:
            return None
        cost = row["costs"][0]
        if (cost["balance"], cost["unit_cost"], row["balance_texts"].get("mileage")) != pending:
            return None
        if not row["button_visible"]:
            previous = None
            continue
        if (previous and abs(row["cy"] - previous["cy"]) <= 3
                and all(abs(a - b) <= 5 for a, b in zip(row["exchange_point"], previous["exchange_point"]))):
            row["require_chamber_quote"] = True
            return row
        previous = row
    return None


def _fuming_quote(row: dict[str, Any]) -> tuple[tuple[Any, ...], ...]:
    """A partial read can veto a later quote, but can never authorize a tap."""
    if row.get("pending_fuming_quote"):
        return (row["pending_fuming_quote"],)
    return tuple((c["medal"], c["unit_cost"], c["balance"], row["balance_texts"].get(c["medal"]))
                 for c in row["costs"])


def _settled_fuming_row(
    context: Context, prefix: str, item: dict[str, Any], offers: ShopOffers, offer: ShopBuyRule,
    first_frame: Any,
) -> dict[str, Any] | None:
    """Require two stable, visible buttons on the same priced offer before any input."""
    def needs_exact_name(row: dict[str, Any]) -> bool:
        return bool(row["name"] != offer.item_name or row.get("pending_fuming_quote")
                    or row.get("wide_clock") or row.get("split_button"))

    previous = item if item["button_visible"] and not item.get("pending_fuming_quote") else None
    previous_view = None
    expected = _fuming_quote(item)
    exact_dialog = needs_exact_name(item)
    if item.get("pending_fuming_quote") and not item.get("marquee_label"):
        return None
    normal_reads = 5
    verify_last = False
    for idx in range(normal_reads + 1):
        if idx == normal_reads and not verify_last:
            break
        if not sleep_with_stop(context, .25):
            return None
        frame = safe_screencap(context)
        if frame is None or is_stopping(context):
            return None
        entries = ocr_roi(context, frame, f"{prefix}Settle{idx}", EXCHANGE_LIST_ROI)
        matches = []
        for candidate in parse_exchange_shop_rows(entries, frame, classify_medal=True):
            resolved = offers.resolve(candidate["name"], candidate["period"])
            if resolved == offer:
                matches.append(candidate)
            elif resolved is None and offers.matches_fuming_marquee(offer, item, candidate, first_frame, frame):
                matches.append(candidate)
                exact_dialog = True
        if not matches:
            previous = None
            continue
        # A gold and a purple offer can have identical names and periods.
        compatible = []
        for match in matches:
            quote = _fuming_quote(match)
            if len(quote) == len(expected) and all(
                a[0] is None or b[0] is None or a[0] == b[0] for a, b in zip(expected, quote)
            ):
                compatible.append((match, quote))
        if len(compatible) != 1:
            return None
        row, quote = compatible[0]
        # Adjacent shelf rows are 131px apart. Never follow the other medal
        # variant, or use a changed stock, price or balance for this order.
        if (row["sold_out"] or abs(row["cy"] - item["cy"]) > 64
                or any(row[key] != item[key] for key in ("remaining", "output_per_exchange"))):
            return None
        if any(a is not None and b is not None and a != b
               for old, fresh in zip(expected, quote) for a, b in zip(old, fresh)):
            return None
        expected = tuple(tuple(a if a is not None else b for a, b in zip(old, fresh))
                         for old, fresh in zip(expected, quote))
        exact_dialog |= needs_exact_name(row)
        if (previous and previous_view and not row.get("pending_fuming_quote") and not row["button_visible"]
                and offers.resolve(row["name"], row["period"]) == offer):
            point = tracked_fuming_button(previous, previous_view, row, frame, entries)
            if point:
                return dict(row, name=offer.item_name, exact_fuming_name=True,
                            exchange_point=point, button_visible=True, split_button=True)
        if row.get("pending_fuming_quote") or not row["button_visible"]:
            previous = None
            continue
        if (previous and abs(row["cy"] - previous["cy"]) <= 3
                and all(abs(a - b) <= 5 for a, b in zip(row["exchange_point"], previous["exchange_point"]))):
            # A moving label may locate one previously verified row. Never
            # use it as the name on the dialog, the payment or the receipt.
            return dict(row, name=offer.item_name, exact_fuming_name=True) if exact_dialog else row
        # A blank or clipped interval may end on the last normal read. Only
        # then take one more frame to confirm this complete row. No extension
        # for a missing row, inconsistent quote or continuing vertical motion.
        if idx == normal_reads - 1 and previous is None:
            verify_last = exact_dialog = True
        previous = row
        previous_view = (frame, entries)
    return None


def _run_exchange_shop(
    context: Context,
    prefix: str,
    rules: list[ShopBuyRule],
    reserve: int,
    *,
    shop_kind: str,
    allow_gold_medal: bool = False,
    submitted_orders: list[str] | None = None,
    write_receipt: ReceiptWriter | None = None,
) -> tuple[bool, list[str], set[str], bool]:
    """Execute priority exchanges inside Fuming Shop or Chamber Mileage Exchange."""
    if not rules:
        return True, [], set(), False

    classify_medal = shop_kind == "fuming"
    # Fuming moves exhausted daily offers behind the account-wide items.
    # Count movements, not the opening frame or a repeated boundary probe.
    move_limit = 12 if classify_medal else 8
    def read_rows(tag: str, *, initial: bool = False) -> tuple[Any, list[dict[str, Any]] | None, bool]:
        delayed = False

        def ready(frame: Any, idx: int) -> list[dict[str, Any]]:
            nonlocal delayed
            delayed = idx > 0
            suffix = str(idx) if initial else (f"Retry{idx}" if idx else "")
            rows = parse_exchange_shop_rows(
                ocr_roi(context, frame, f"{tag}{suffix}", EXCHANGE_LIST_ROI),
                frame, classify_medal=classify_medal,
            )
            if any(row.get("sold_out") or row.get("costs") or row.get("remaining") is not None
                   or row.get("pending_button_quote") or row.get("pending_fuming_quote")
                   for row in rows):
                return rows
            return []

        frame, rows, aborted = poll_screen(
            context, ready, initial_delay=0, interval=.45, max_checks=12,
            screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
        )
        return frame, None if aborted or is_stopping(context) else rows, delayed

    opening, ready_rows, late_open = read_rows(f"{prefix}Init", initial=True)
    if not ready_rows:
        print(f"[AutoShop] {shop_kind} 列表未加载，跳过。", flush=True)
        return False, [], set(), False

    bought_logs: list[str] = []
    matched_periods: set[str] = set()
    partial_due_to_budget = False
    offers = ShopOffers(rules)
    settled: set[ShopBuyRule] = set()
    available: dict[str, int] = {}
    seen_page_hint: dict[tuple[str, str], int] = {}
    # Only a sweep covering both ends without a purchase can settle another
    # period-free rule. A receipt or a configured cap is not proof of zero stock.
    exhausted: dict[str, set[str]] = {}
    uncertain_or_available: set[str] = set()
    scroll_pos = 0
    at_top = False
    at_bottom = False

    for rule_idx, rule in enumerate(rules):
        if rule.period is not None and offers.resolve(rule.item_name, rule.period) in settled:
            matched_periods.add(rule.period)
            continue
        if rule.period is None and rule.item_name in exhausted and rule.item_name not in uncertain_or_available:
            matched_periods.update(exhausted[rule.item_name])
            continue

        empty_rows: dict[str, set[str]] = {}
        reached_top, reached_bottom = at_top, at_bottom
        purchases_before_scan = len(bought_logs)
        directions = _plan_scan_directions(
            rule,
            seen_page_hint,
            scroll_pos=scroll_pos,
            at_top=at_top,
            at_bottom=at_bottom,
        )
        rule_done = False
        rule_matched = rule.period is None and any(o.item_name == rule.item_name for o in settled)

        for direction in directions:
            if rule_done:
                break
            previous = []
            stationary = 0
            page_step = 0
            moves = 0
            while True:
                # The first real page after a gift banner may still be sliding.
                # Keep its quote as a constraint and require a settled button.
                if late_open and classify_medal and rule_idx == 0 and page_step == 0:
                    img, rows, delayed = opening, ready_rows, True
                    late_open = False
                else:
                    img, rows, delayed = read_rows(f"{prefix}R{rule_idx}List{page_step}")
                if not rows:
                    print(f"[AutoShop] {shop_kind} 列表读取中断，本次检查未完成。", flush=True)
                    return False, bought_logs, matched_periods, partial_due_to_budget
                # A short scroll can leave the same names at new positions.
                # On PC one background swipe can also fail to move the list.
                stationary = stationary + 1 if _same_shop_page(previous, rows) else 0
                if stationary:
                    scroll_pos += -1 if direction == "down" else 1
                elif previous:
                    moves += 1
                if stationary >= (2 if classify_medal else 1):
                    if direction == "down":
                        at_bottom = reached_bottom = True
                    else:
                        at_top = reached_top = True
                # Process this frame too: a scrolling label can become readable
                # just as the fixed rows confirm the end of the list.
                previous = rows

                for row_info in rows:
                    if row_info["period"] in PERIOD_KEYS:
                        rkey = (row_info["name"], row_info["period"])
                        seen_page_hint[rkey] = scroll_pos
                        candidate = offers.resolve(*rkey)
                        if candidate is not None:
                            if row_info["sold_out"]:
                                settled.add(candidate)
                            if row_info["sold_out"] and row_info.get("remaining") == 0:
                                empty_rows.setdefault(candidate.item_name, set()).add(row_info["period"])
                            else:
                                uncertain_or_available.add(candidate.item_name)

                rescan_same_page = False
                for row in rows:
                    if not _rule_matches_item(rule, row["name"], row["period"]):
                        continue
                    offer = offers.resolve(row["name"], row["period"])
                    if offer is None or offer.item_name != rule.item_name:
                        continue
                    rule_matched = True
                    matched_periods.add(row["period"])
                    if offer in settled:
                        if rule.period is not None:
                            rule_done = True
                            break
                        continue

                    if shop_kind == "chamber" and row.get("pending_button_quote"):
                        fresh = _settled_mileage_row(context, f"{prefix}R{rule_idx}", row)
                        if fresh is not None:
                            row = fresh
                    pending = classify_medal and row.get("pending_fuming_quote")
                    if pending:
                        fresh = _settled_fuming_row(context, f"{prefix}R{rule_idx}", row, offers, offer, img)
                        if fresh is None:
                            print(f"[AutoShop] 赴命商店「{offer.item_name}」未能核实兑换价格或币种，停止兑换。", flush=True)
                            return False, bought_logs, matched_periods, partial_due_to_budget
                        row = fresh
                    costs = row.get("costs") or []
                    # A skipped quote (for example a clipped balance) is not
                    # a payment. Only carry its budget forward after a receipt.
                    quote_balances = available.copy()
                    affordable = affordable_exchange_quantity(
                        costs, reserve, shop_kind=shop_kind, allow_gold_medal=allow_gold_medal,
                        balance_texts=row.get("balance_texts"), available=quote_balances,
                    )
                    if affordable is None:
                        print(f"[AutoShop] {shop_kind}「{row['name']}」未能核实兑换价格或币种，停止兑换。", flush=True)
                        return False, bought_logs, matched_periods, partial_due_to_budget
                    if not allow_gold_medal and any(c["medal"] == "gold_medal" for c in costs):
                        settled.add(offer)
                        if rule.period is not None:
                            rule_done = True
                            break
                        continue

                    allowed_qty = compute_rule_remaining_quota(offer, remaining=row.get("remaining"))
                    if allowed_qty is not None and allowed_qty <= 0:
                        settled.add(offer)
                        if rule.period is not None:
                            rule_done = True
                            break
                        continue

                    # The shelf may omit the limit. The modal supplies the actual maximum.
                    if affordable <= 0:
                        print(
                            f"[AutoShop] {shop_kind} 跳过「{row['name']}」({row['period']}): "
                            f"可用余额不足或将低于保留下限 {reserve}。",
                            flush=True,
                        )
                        partial_due_to_budget = True
                        settled.add(offer)
                        if rule.period is not None:
                            rule_done = True
                            break
                        continue

                    if classify_medal and not pending and (
                        page_step or delayed or not row["button_visible"] or row.get("split_button") or row.get("wide_clock")
                    ):
                        fresh = _settled_fuming_row(context, f"{prefix}R{rule_idx}", row, offers, offer, img)
                        if fresh is None:
                            print(f"[AutoShop] 赴命商店「{offer.item_name}」未确认货架报价与按钮位置稳定，停止兑换。", flush=True)
                            return False, bought_logs, matched_periods, partial_due_to_budget
                        row = fresh
                    if not tap_point(context, f"{prefix}TapR{rule_idx}", row["exchange_point"]):
                        return False, bought_logs, matched_periods, partial_due_to_budget
                    _pop_img, popup, pop_aborted = _wait_popup(context, f"{prefix}R{rule_idx}", shop_kind)
                    if pop_aborted:
                        return False, bought_logs, matched_periods, partial_due_to_budget
                    if popup is None:
                        print(f"[AutoShop] {shop_kind}「{row['name']}」未识别到兑换确认窗，停止兑换。", flush=True)
                        return False, bought_logs, matched_periods, partial_due_to_budget

                    if (offers.resolve(popup["item_name"], row["period"]) != offer
                            or (row.get("exact_fuming_name") and popup["item_name"] != offer.item_name)):
                        print(
                            f"[AutoShop] 安全拦截：兑换弹窗「{popup['item_name']}」与预期「{rule.item_name}」不符，已取消。",
                            flush=True,
                        )
                        tap_point(context, f"{prefix}CancelMismatch{rule_idx}", popup["cancel_pt"])
                        sleep_with_stop(context, 0.55)
                        return False, bought_logs, matched_periods, partial_due_to_budget

                    if popup.get("cur_qty") is None and popup.get("max_qty") is None:
                        popup = _recheck_shop_minimum(context, f"{prefix}R{rule_idx}", popup, row, shop_kind)
                        if popup is None:
                            return False, bought_logs, matched_periods, partial_due_to_budget
                    initial_qty = _verified_popup_quantity(popup, rule.item_name)
                    if (initial_qty is None or _exceeds_shelf_limit(popup, row)
                            or not exchange_quote_matches(popup, row, initial_qty)
                            or (row.get("require_chamber_quote") and popup["item_name"] != row["name"])):
                        tap_point(context, f"{prefix}CancelMismatch{rule_idx}", popup["cancel_pt"])
                        sleep_with_stop(context, 0.55)
                        print(f"[AutoShop] {shop_kind}「{row['name']}」未能核实兑换数量或报价，已取消。", flush=True)
                        return False, bought_logs, matched_periods, partial_due_to_budget
                    max_qty = popup.get("max_qty") or row.get("remaining") or 1
                    desired_qty = min(max_qty, allowed_qty) if allowed_qty is not None else max_qty
                    target_qty = min(affordable, desired_qty)

                    adjusted = _adjust_popup_quantity(
                        context,
                        f"{prefix}AdjR{rule_idx}",
                        popup,
                        target_qty,
                        shop_kind=shop_kind,
                        exchange_row=row,
                    )
                    if adjusted is None:
                        return False, bought_logs, matched_periods, partial_due_to_budget
                    final_qty = _verified_popup_quantity(adjusted, rule.item_name)
                    if (final_qty != target_qty or adjusted.get("max_qty") != max_qty
                            or adjusted.get("item_name") != popup["item_name"]
                            or not exchange_quote_matches(adjusted, row, target_qty)):
                        tap_point(context, f"{prefix}CancelMismatch{rule_idx}", adjusted["cancel_pt"])
                        sleep_with_stop(context, 0.55)
                        print(f"[AutoShop] {shop_kind}「{row['name']}」未能核实兑换数量或报价，停止兑换。", flush=True)
                        return False, bought_logs, matched_periods, partial_due_to_budget
                    if not tap_point(context, f"{prefix}ConfirmR{rule_idx}", adjusted["confirm_pt"]):
                        return False, bought_logs, matched_periods, partial_due_to_budget
                    if submitted_orders is not None:
                        shop_label = "赴命商店" if shop_kind == "fuming" else "商会里程兑换"
                        submitted_orders.append(f"{shop_label} {row['name']} × {final_qty}")
                    if not sleep_with_stop(context, 0.95):
                        return False, bought_logs, matched_periods, partial_due_to_budget
                    receipt_name = offer.item_name if adjusted["item_name"] == offer.item_name else row["name"]
                    if not _confirm_shop_receipt(
                        context, f"{prefix}AfterBuy{rule_idx}", row, final_qty, shop_kind,
                        write_receipt=write_receipt, receipt_name=receipt_name,
                    ):
                        return False, bought_logs, matched_periods, partial_due_to_budget
                    for cost in costs:
                        medal = cost["medal"]
                        available[medal] = quote_balances[medal] - cost["unit_cost"] * final_qty
                    bought_logs.append(f"{receipt_name}({row['period']})x{final_qty}")
                    # The exchange can jump back to the top even after a
                    # partial purchase. Never reuse boundaries from before it.
                    exhausted.clear()
                    at_top = at_bottom = False
                    if final_qty < desired_qty:
                        partial_due_to_budget = True
                    settled.add(offer)
                    if rule.period is not None:
                        rule_done = True
                    else:
                        rescan_same_page = True
                    break

                if rule.period is None and _all_cycles_settled(rule, settled):
                    rule_done = True
                if rule_done:
                    break
                if rescan_same_page:
                    # Each receipt settles one distinct period. A same-page
                    # recheck consumes no swipe, including on the final page.
                    previous = []
                    stationary = 0
                    continue
                if (direction == "down" and at_bottom) or (direction == "up" and at_top):
                    break
                # One swallowed swipe is not a movement. A second stationary
                # reading ends the pass, so retries are bounded per movement.
                if moves >= move_limit:
                    print(f"[AutoShop] {shop_kind} 达到翻页上限，本次检查未完成。", flush=True)
                    return False, bought_logs, matched_periods, partial_due_to_budget
                dir_tag = "Down" if direction == "down" else "Up"
                swiped, scroll_pos = _step_shop_scroll(
                    context,
                    f"{prefix}R{rule_idx}{dir_tag}{page_step}",
                    EXCHANGE_SCROLL_DOWN_SWIPE,
                    direction,
                    scroll_pos=scroll_pos,
                )
                if not swiped:
                    return False, bought_logs, matched_periods, partial_due_to_budget
                page_step += 1
                if direction == "down":
                    at_top = False
                else:
                    at_bottom = False

        if not rule_matched:
            print(f"[AutoShop] {shop_kind} 未核实「{rule.raw}」的商品和周期，本次检查未完成。", flush=True)
            return False, bought_logs, matched_periods, partial_due_to_budget
        if reached_top and reached_bottom and len(bought_logs) == purchases_before_scan:
            exhausted = empty_rows

    return True, bought_logs, matched_periods, partial_due_to_budget


def _hq_quote_closed(context: Context, prefix: str) -> bool:
    """A cancelled quote also shows the tap-blank hint. Wait without dismissing it."""
    def closed(frame: Any, idx: int) -> bool:
        modal = ocr_roi(context, frame, f"{prefix}Quote{idx}", SHOP_POPUP_ROI)
        hint = ocr_roi(context, frame, f"{prefix}Hint{idx}", REWARD_POPUP_HINT_ROI)
        labels = ["".join(str(e.get("text") or "").split()) for e in modal]
        hints = ["".join(str(e.get("text") or "").split()) for e in hint]
        if (any(word in label for label in labels for word in ("取消", "确定", "售价", "最少", "最多"))
                or any("空白" in text or "区域退出" in text for text in hints)):
            return False
        shelf = ocr_roi(context, frame, f"{prefix}Shelf{idx}", HQ_GRID_ROI)
        return bool(parse_hq_shop_cards(shelf, frame))

    _, ready, aborted = poll_screen(
        context, closed, initial_delay=.4, interval=.4, max_checks=4,
        screencap_fn=safe_screencap, sleep_fn=sleep_with_stop,
    )
    return bool(ready and not aborted)


@AgentServer.custom_action("auto_shop_run")
class AutoShopRunAction(CustomAction):
    """Run periodic AutoShop across Black Moon HQ, Fuming Shop, and Chamber Mileage with per-UID caching."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        return self._run_from_lobby(context, argv, [])

    @retry_on_network_restart(failure_value=CustomAction.RunResult(success=False))
    def _run_from_lobby(
        self, context: Context, argv: CustomAction.RunArg, submitted_orders: list[str]
    ) -> CustomAction.RunResult:
        try:
            # A network restart reopens the drawer. Release the old identity
            # first, and never replay an order from the interrupted attempt.
            with ExitStack() as session:
                return self._run_shops(context, argv, submitted_orders, session)
        except AutoShopBusy as exc:
            print(f"[AutoShop] {exc}。", flush=True)
        except AutoShopStateError as exc:
            print(f"[AutoShop] {exc}，停止采购。", flush=True)
            if submitted_orders:
                request_task_stop(context)
        return CustomAction.RunResult(success=False)

    def _run_shops(
        self, context: Context, argv: CustomAction.RunArg, submitted_orders: list[str], session: ExitStack,
    ) -> CustomAction.RunResult:
        if submitted_orders:
            print(f"[AutoShop] 网络重启前已提交购买（最后一笔：{submitted_orders[-1]}），已停止，请核对交易记录。", flush=True)
            request_task_stop(context)
            return CustomAction.RunResult(success=False)
        prefix = f"{argv.node_name}"
        params = _resolve_shop_params(context, argv)

        force_run = str(params.get("schedule_mode") or "smart").strip().lower() == "force"
        hq_enabled = bool(params.get("hq_enabled", True))
        rule_errors: dict[str, list[str]] = {}
        gold_rules = resolve_shop_buy_rules(
            params,
            pick_prefix="hq_gold_pick_",
            extra_key="hq_gold_extra",
            legacy_key="hq_gold_items",
            ui_configured_key="hq_gold_ui_configured",
            default_items=DEFAULT_HQ_GOLD_ITEMS,
            default_currency="gold",
            errors=rule_errors.setdefault("黑月总部铁盟币", []) if hq_enabled else None,
        )
        hq_gold_reserve = parse_reserve_amount(params.get("hq_gold_reserve"), DEFAULT_HQ_GOLD_RESERVE)
        hq_ticket_enabled = bool(params.get("hq_ticket_enabled", False))
        ticket_rules = (
            resolve_shop_buy_rules(
                params,
                pick_prefix="hq_ticket_pick_",
                extra_key="hq_ticket_extra",
                legacy_key="hq_ticket_items",
                ui_configured_key="hq_ticket_ui_configured",
                default_items=DEFAULT_HQ_TICKET_ITEMS,
                default_currency="ticket",
                errors=rule_errors.setdefault("黑月总部采购券", []) if hq_enabled else None,
            )
            if hq_ticket_enabled
            else []
        )
        hq_ticket_reserve = parse_reserve_amount(params.get("hq_ticket_reserve"), DEFAULT_HQ_TICKET_RESERVE)

        fuming_enabled = bool(params.get("fuming_enabled", True))
        fuming_rules = resolve_shop_buy_rules(
            params,
            pick_prefix="fuming_pick_",
            extra_key="fuming_extra",
            legacy_key="fuming_items",
            ui_configured_key="fuming_ui_configured",
            default_items=DEFAULT_FUMING_ITEMS,
            errors=rule_errors.setdefault("赴命商店", []) if fuming_enabled else None,
        )
        fuming_purple_reserve = parse_reserve_amount(
            params.get("fuming_purple_reserve"), DEFAULT_FUMING_PURPLE_RESERVE
        )
        fuming_allow_gold = bool(params.get("fuming_allow_gold_medal", False))

        chamber_enabled = bool(params.get("chamber_enabled", True))
        chamber_rules = resolve_shop_buy_rules(
            params,
            pick_prefix="chamber_pick_",
            extra_key="chamber_extra",
            legacy_key="chamber_items",
            ui_configured_key="chamber_ui_configured",
            default_items=DEFAULT_CHAMBER_ITEMS,
            errors=rule_errors.setdefault("商会里程", []) if chamber_enabled else None,
        )
        chamber_reserve = parse_reserve_amount(params.get("chamber_reserve"), DEFAULT_CHAMBER_RESERVE)

        if not (hq_enabled or fuming_enabled or chamber_enabled):
            print("[AutoShop] 三个自动商店子开关均已关闭，跳过。", flush=True)
            return CustomAction.RunResult(success=True)

        if any(rule_errors.values()):
            for shop, errors in rule_errors.items():
                for error in errors:
                    print(f"[AutoShop] {shop}清单{error}。", flush=True)
            print("[AutoShop] 采购清单有误，本次未购买任何商品，请修正后重试。", flush=True)
            return CustomAction.RunResult(success=False)

        drawer_img, drawer_entries = open_drawer(context, f"{prefix}Drawer")
        if drawer_img is None:
            if is_stopping(context):
                return CustomAction.RunResult(success=False)
            print("[AutoShop] 未能打开个人抽屉，安全跳过本次商店检查。", flush=True)
            return_to_lobby(context, f"{prefix}DrawerAbort")
            return CustomAction.RunResult(success=False)

        uid = read_drawer_uid(context, f"{prefix}Uid", drawer_img)
        if not uid:
            print("[AutoShop] 无法核实当前账号 UID，停止采购。", flush=True)
            return_to_lobby(context, f"{prefix}UidAbort")
            return CustomAction.RunResult(success=False)
        session.enter_context(auto_shop_account_lock(DEFAULT_AUTO_SHOP_STATE_PATH, uid))
        if is_stopping(context):
            return CustomAction.RunResult(success=False)
        now = datetime.now()
        state = load_auto_shop_state(DEFAULT_AUTO_SHOP_STATE_PATH)

        hq_hash = compute_shop_config_hash(
            {
                "gold_items": format_shop_buy_rules(gold_rules, default_currency="gold"),
                "gold_reserve": hq_gold_reserve,
                "ticket_enabled": hq_ticket_enabled,
                "ticket_items": format_shop_buy_rules(ticket_rules, default_currency="ticket") if hq_ticket_enabled else "",
                "ticket_reserve": hq_ticket_reserve,
            }
        )
        fuming_hash = compute_shop_config_hash(
            {
                "items": format_shop_buy_rules(fuming_rules),
                "purple_reserve": fuming_purple_reserve,
                "allow_gold": fuming_allow_gold,
            }
        )
        chamber_hash = compute_shop_config_hash(
            {
                "items": format_shop_buy_rules(chamber_rules),
                "reserve": chamber_reserve,
            }
        )

        run_hq, hq_reason = (
            should_run_shop(state, uid, "black_moon_hq", hq_hash, now, force_run=force_run)
            if hq_enabled
            else (False, "disabled")
        )
        run_fuming, fuming_reason = (
            should_run_shop(state, uid, "fuming", fuming_hash, now, force_run=force_run)
            if fuming_enabled
            else (False, "disabled")
        )
        run_chamber, chamber_reason = (
            should_run_shop(state, uid, "chamber_mileage", chamber_hash, now, force_run=force_run)
            if chamber_enabled
            else (False, "disabled")
        )

        for label, enabled_flag, due_flag, reason in (
            ("黑月总部商店", hq_enabled, run_hq, hq_reason),
            ("赴命商店", fuming_enabled, run_fuming, fuming_reason),
            ("商会里程兑换", chamber_enabled, run_chamber, chamber_reason),
        ):
            if enabled_flag and not due_flag:
                print(f"[AutoShop] UID={mask_uid(uid)} {label}未到下次运行时间（{reason}），跳过。", flush=True)

        if not (run_hq or run_fuming or run_chamber):
            closed = tap_point(context, f"{prefix}CloseDrawer", DRAWER_CLOSE_POINT)
            return CustomAction.RunResult(success=closed and sleep_with_stop(context, 0.7))

        state_dirty = False
        confirmed_orders = 0

        def save_receipt(kind: str, item: dict[str, Any], qty: int, evidence: str, total: int | None) -> dict[str, Any]:
            nonlocal confirmed_orders, state_dirty
            key = {"hq": "black_moon_hq", "chamber": "chamber_mileage", "fuming": "fuming"}[kind]
            receipt = record_shop_receipt(state, uid, key, datetime.now(), item, qty, evidence, total)
            if "shelf_name" in item:
                receipt["shelf_name"] = item["shelf_name"]
                if submitted_orders:
                    shop_label = {"hq": "黑月总部", "fuming": "赴命商店", "chamber": "商会里程兑换"}[kind]
                    submitted_orders[-1] = f"{shop_label} {item['name']} × {qty}"
            save_auto_shop_state(DEFAULT_AUTO_SHOP_STATE_PATH, state)
            if kind != "hq":
                # Balance observations are attached to this same receipt after
                # dismissal. Keep them even if a later cost check aborts.
                state_dirty = True
            confirmed_orders += 1
            print(f"[AutoShop] 已保存购买回执 {item['name']} × {qty}（{evidence}）。", flush=True)
            return receipt

        def failed(*, check_hq: bool = False) -> CustomAction.RunResult:
            if state_dirty:
                save_auto_shop_state(DEFAULT_AUTO_SHOP_STATE_PATH, state)
            if (len(submitted_orders) == confirmed_orders and not is_stopping(context)
                    and (not check_hq or _hq_quote_closed(context, f"{prefix}Abort"))):
                return_to_lobby(context, f"{prefix}Abort", dismiss_point=REWARD_POPUP_TOP_SAFE_POINT)
            return CustomAction.RunResult(success=False)

        if run_hq or run_fuming:
            entered_mall = enter_mall_from_open_drawer(context, f"{prefix}Mall", drawer_entries)
            if not entered_mall:
                if is_stopping(context):
                    return CustomAction.RunResult(success=False)
                print("[AutoShop] 未能进入商城，跳过黑月总部与赴命商店。", flush=True)
                return failed()
            if run_hq:
                tab_ok, _tab_img, _tab = select_mall_tab(context, f"{prefix}HqTab", ("总部商店",))
                if not tab_ok:
                    return failed()
                ok, logs, periods, partial = _run_black_moon_hq(
                    context,
                    f"{prefix}Hq",
                    gold_rules,
                    hq_gold_reserve,
                    hq_ticket_enabled,
                    ticket_rules,
                    hq_ticket_reserve,
                    submitted_orders=submitted_orders,
                    write_receipt=save_receipt,
                    confirmed=current_hq_purchases(state, uid, now),
                )
                if not ok:
                    return failed(check_hq=True)
                if not periods:
                    periods = {r.period for r in (*gold_rules, *ticket_rules) if r.period} or {"weekly"}
                next_dt = compute_shop_next_run(now, periods, partial_due_to_budget=partial)
                summary = ", ".join(logs) if logs else "无可购项"
                update_shop_schedule_state(
                    state, uid, "black_moon_hq", hq_hash, now, next_dt, summary=summary
                )
                state_dirty = True
                print(
                    f"[AutoShop] UID={mask_uid(uid)} 黑月总部商店完成（{summary}），下次运行: {format_timestamp(next_dt)}",
                    flush=True,
                )

            if run_fuming and not is_stopping(context):
                tab_ok, _tab_img, _tab = select_mall_tab(context, f"{prefix}FumingTab", ("赴命商店",))
                if not tab_ok:
                    return failed()
                ok, logs, periods, partial = _run_exchange_shop(
                    context,
                    f"{prefix}Fuming",
                    fuming_rules,
                    fuming_purple_reserve,
                    shop_kind="fuming",
                    allow_gold_medal=fuming_allow_gold,
                    submitted_orders=submitted_orders,
                    write_receipt=save_receipt,
                )
                if not ok:
                    return failed()
                if not periods:
                    periods = {r.period for r in fuming_rules if r.period} or {"weekly"}
                next_dt = compute_shop_next_run(now, periods, partial_due_to_budget=partial)
                summary = ", ".join(logs) if logs else "无可购项"
                update_shop_schedule_state(
                    state, uid, "fuming", fuming_hash, now, next_dt, summary=summary
                )
                state_dirty = True
                print(
                    f"[AutoShop] UID={mask_uid(uid)} 赴命商店完成（{summary}），下次运行: {format_timestamp(next_dt)}",
                    flush=True,
                )

        if run_chamber and not is_stopping(context):
            entered_ch, ch_reason = enter_current_city_chamber_exchange(context, f"{prefix}ChamberNav")
            if not entered_ch:
                if is_stopping(context) or ch_reason not in {"not_at_city", "no_chamber"}:
                    return failed()
                print(f"[AutoShop] 当前站点未进入「商会里程兑换」（{ch_reason}），本次跳过且不推进周期时间。", flush=True)
            else:
                ok, logs, periods, partial = _run_exchange_shop(
                    context,
                    f"{prefix}Chamber",
                    chamber_rules,
                    chamber_reserve,
                    shop_kind="chamber",
                    submitted_orders=submitted_orders,
                    write_receipt=save_receipt,
                )
                if not ok:
                    return failed()
                if not periods:
                    periods = {r.period for r in chamber_rules if r.period} or {"weekly"}
                next_dt = compute_shop_next_run(now, periods, partial_due_to_budget=partial)
                summary = ", ".join(logs) if logs else "无可购项"
                update_shop_schedule_state(
                    state, uid, "chamber_mileage", chamber_hash, now, next_dt, summary=summary
                )
                state_dirty = True
                print(
                    f"[AutoShop] UID={mask_uid(uid)} 商会里程兑换完成（{summary}），下次运行: {format_timestamp(next_dt)}",
                    flush=True,
                )

        if state_dirty:
            save_auto_shop_state(DEFAULT_AUTO_SHOP_STATE_PATH, state)

        returned = return_to_lobby(context, f"{prefix}Done", dismiss_point=REWARD_POPUP_TOP_SAFE_POINT)
        return CustomAction.RunResult(success=returned and not is_stopping(context))
