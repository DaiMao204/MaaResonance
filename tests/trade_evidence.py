"""Independent trade audit. No imports from the task, OCR parser, or planner.

Use the controller's native log to recover the actual click and the row under it.
Never infer a product identity from wallet or cargo change alone.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re


def catalog():
    goods = Path(__file__).resolve().parents[1] / "resources/goods"
    market = json.loads((goods / "ColumbaLocalMarketData2026.json").read_text("utf-8-sig"))
    cities = {k: set(v) for k, v in market["buy_prices"].items()}
    for item in json.loads((goods / "ColumbaTradeData2026.json").read_text("utf-8-sig"))["products"]:
        for city in item["buyPrices"]:
            cities.setdefault(city, set()).add(item["name"])
    return cities


def product(text):
    text = "".join(text.split())
    if text in ("煙熏橡木", "烟燻橡木", "煙燻橡木"):
        return "烟熏橡木"
    return "竹荚鱼" if text == "竹英鱼" else text


def _entries(row):
    for e in row:
        x, y, w, h = e["box"]
        if w > 0 and h > 0 and .65 <= e["score"] <= 1:
            yield x + w / 2, y + h / 2, product(e["text"])


def _depleted_rows(row):
    """Read the complete icon line independently from the task's OCR parser."""
    parts = sorted((x+w/2, y+h/2, product(e["text"])) for e in row for x, y, w, h in [e["box"]]
                   if .7 <= e["score"] <= 1 and 498 <= x+w/2 <= 630 and 130 <= y+h/2 <= 680
                   and re.fullmatch(r"[可补充库存不足已售罄完空]+", product(e["text"])))
    for x, y, label in parts:
        last = x
        for u, v, name in parts:
            if x < u <= x + 68 and abs(v - y) <= 8 and 6 <= u-last <= 44:
                label += name
                last = u
        if label in ("可补充", "库存不足", "已售罄", "已售完", "已售空"):
            yield y


def recover_clicks(folder, start, end, *, stock_issues=None):
    """Return taps paired with OCR before and after the physical action, including rotated logs."""
    taps = []
    page = pending = active = None
    page_id = None
    decoder = json.JSONDecoder()
    logs = sorted((folder / "host").glob("maafw*.log"), key=lambda f: (f.stat().st_mtime_ns, f.name))
    for path in logs:
        with path.open(encoding="utf8", errors="replace") as lines:
            for number, line in enumerate(lines, 1):
                if not start <= line[1:24] <= end:
                    continue
                if "[msg=Node.Recognition.Starting]" in line and "BusinessSelectBuyGoodsPage" in line:
                    page_id = decoder.raw_decode(line.split("[details=", 1)[1])[0].get("reco_id")
                if "OCRer::analyze]" in line and "[all_results_=" in line:
                    name = line.split("analyze] ")[1].split(" ")[0]
                    if stock_issues is not None and name.startswith((
                        "ManualTwoCityBusinessProductScanPage", "ManualTwoCityLoadedStock",
                        "ManualTwoCityInitialStockAfterCancel", "ManualTwoCityBusinessBuyPageReady",
                    )):
                        scan = decoder.raw_decode(line.split("[all_results_=", 1)[1])[0]
                        # A selected item also shows 可补充. For a full page,
                        # require positive evidence that the cart is empty.
                        if name == "ManualTwoCityBusinessBuyPageReady":
                            controls = {s for u, v, s in _entries(scan) if 1100 <= u < 1260 and 80 <= v < 145}
                            if "全部买入" not in controls or "全部取消" in controls:
                                continue
                        if any(_depleted_rows(scan)):
                            stock_issues.append(f"{path.name}#{number} 初始货架有售罄标记")
                    if name.startswith("ManualTwoCityBusinessSelectBuyGoodsPage"):
                        page = decoder.raw_decode(line.split("[all_results_=", 1)[1])[0]
                        pending = active = None
                    elif name.startswith("ManualTwoCityProductLockCheck") and pending:
                        pending["post"] = decoder.raw_decode(line.split("[all_results_=", 1)[1])[0]
                        taps.append(pending)
                        active, pending = pending, None
                    elif active and name.startswith("ManualTwoCityBuySelectionCargoAfter"):
                        a = decoder.raw_decode(line.split("[all_results_=", 1)[1])[0]
                        active["cargo"].extend(e["text"] for e in a)
                    elif name.startswith(("ManualTwoCityBusinessScrollBuyGoods", "ManualTwoCityBusinessConfirmBuy")):
                        page = active = pending = None
                if page and "[req=" in line and ("_ContextRunActionReverseRequest" in line
                                               or "_ControllerPostClickReverseRequest" in line):
                    r = decoder.raw_decode(line.split("[req=", 1)[1])[0]
                    xy = r.get("box", [r.get("x"), r.get("y")])[:2]
                    if len(xy) == 2 and None not in xy and 610 <= xy[0] <= 860 and 130 <= xy[1] <= 681:
                        pending = dict(target=xy, page=page, post=[], cargo=[], reco_id=page_id,
                                       source=f"{path.name}#{number}")
    return taps


def verify_row(tap, record, city_goods):
    x, y = tap["target"]
    problems = []
    names = {name for u, v, name in _entries(tap["page"])
             if abs(y - v) <= 10 and abs(x - u) <= 15 and name in city_goods}
    actual = next(iter(names)) if len(names) == 1 else None
    # Inspect the whole label, including boxes suppressed in filtered OCR.
    # Never certify a short product just because its fragment was tapped.
    longer = [s for s in city_goods if actual and actual != s and actual in s]
    if longer:
        line = [(u+w, product(e["text"])) for e in tap["page"] for u, v, w, h in [e["box"]]
                if 610 <= u+w/2 <= 860 and abs(v+h/2-y) <= 10 and e["text"].strip()]
        for entry in tap["post"]:
            left, top, width, height = entry["box"]
            if not (680 <= left + width / 2 <= 850 and abs(top + height / 2 - y) <= 16):
                continue
            word = product(entry["text"])
            if word not in city_goods:
                word = re.sub(r"[.．。·]$", "", word)
            if word and word != actual and (actual in word or any(word in title for title in longer)):
                actual = None
                break
        if actual and (any(s != actual and s in title and abs(edge - x) <= 100 for edge, s in line for title in longer)
                       or any(s == actual and right < 814 for right, s in line)):
            actual = None
    if actual != record["good"] or actual is None:
        problems.append("商品行不符或不唯一")
    if record.get("target") != [x, y] or not record.get("reco_id") or tap["reco_id"] != record["reco_id"]:
        problems.append("点击坐标或识别帧不符")
    before, after, delta = record["before_used"], record["after_used"], record["cargo_delta"]
    if not (all(isinstance(n, int) for n in (before, after, delta, record["capacity"]))
            and 0 <= before < after <= record["capacity"] and delta == after - before):
        problems.append("载量变化不符")
    post = list(_entries(tap["post"]))
    after_names = {name for u, v, name in post if abs(v-y) <= 16 and 610 <= u <= 865 and name in city_goods}
    if after_names and after_names != {actual}:
        problems.append("选中后同一行商品发生变化")
    sold = any(27 <= v-y <= 76 for v in _depleted_rows(tap["post"]))

    def stock(entries):
        numbers = {int(name) for u, v, name in entries
                   if 560 <= u <= 616 and 59 <= v-y <= 91 and name.isdecimal() and len(name) < 5}
        return next(iter(numbers)) if len(numbers) == 1 else None

    old, new = stock(_entries(tap["page"])), stock(post)
    changes = old is not None and new is not None and old - new == delta
    cargo = set()
    for text in tap["cargo"]:
        hit = re.fullmatch(r"(?:(\d+)[+＋])?(\d+)[/／](\d+)", "".join(text.split()))
        if hit and int(hit[3]) == record["capacity"]:
            cargo.add(int(hit[1] or 0) + int(hit[2]))
    # A cropped stock glyph can lose either end (e.g. 123 -> 23). Retain the
    # difference even when the row marker and full load independently agree.
    clipped = (old is not None and isinstance(delta, int) and 0 < old < delta and
               (str(delta).startswith(str(old)) or str(delta).endswith(str(old))))
    next_row = any(610 <= u <= 865 and 45 <= v-y <= 80 and name in city_goods for u, v, name in post)
    moved = old == delta or (old is None and after in cargo and next_row)
    shifted = moved and any(494 <= u <= 616 and -20 <= v-y < 27 and name == "可补充"
                                   for u, v, name in post)
    if not (sold or changes or shifted or (after in cargo and
            (after_names == {actual} or old == delta or y > 594 or after == record["capacity"]))):
        problems.append("缺少该行库存变化或点击后装载证据")
    if old is not None and sold and old != delta and not (clipped and after in cargo):
        problems.append("售空前数量与实装有差异")
    return dict(source=tap.get("source"), good=record["good"], observed=actual, target=[x, y],
                before=before, after=after, delta=delta, sold=sold, stock=[old, new],
                cargo=sorted(cargo), shifted=shifted, clipped=clipped, problems=problems)


def inspect_round(events, taps, mode):
    cities = catalog()
    issues, legs = [], []
    clicks, priority = [], []
    tap_index = 0
    plan = {}
    confirm = None
    required_ids = {"manual_two_city_" + name for name in (
        "buy_good_click", "buy_goods_page", "confirm_buy_selection_ok", "post_buy_cargo_verified")}
    runs = {ev.get("run_id") for ev in events if ev["event"] in required_ids or (
        ev["event"].startswith("manual_two_city_") and ev.get("run_id"))}
    ready = None
    if len(runs) != 1 or not all(runs):
        issues.append("任务编号缺失或混合了多次调用")
    for ev in events:
        kind, data = ev["event"].removeprefix("manual_two_city_"), ev.get("data") or {}
        if kind == "product_scan_complete":
            confirmed = {k for k, v in data.get("updates", {}).items() if v == "normal"}
            if set(data.get("saved_product_buy_lots", {})) - confirmed:
                issues.append(f"{data['city']} 存入非正常商品批量")
        if kind == "buy_page_ready":
            ready = data
        if kind == "market_stock_plan":
            plan = data
        if kind == "buy_good_click":
            clicks.append(data)
        if kind == "buy_goods_page" and not priority:
            priority = data.get("planned_goods", [])
        if kind == "confirm_buy_selection_ok":
            confirm = data
        if kind != "post_buy_cargo_verified":
            continue
        if not confirm or not clicks:
            issues.append("缺少选货确认或点击明细")
            continue
        city = confirm["leg"]["buy_city"]
        target = confirm["leg"]["sell_city"]
        selected = confirm["actual_loads"]
        checked = []
        used = data["initial_used"]
        index = ready.get("active_leg_index") if ready else None
        route = ready.get("leg") if ready else None
        if (index not in (0, 1) or not route or (route.get("buy_city"), route.get("sell_city")) != (city, target)
                or (legs and legs[-1]["index"] == index)):
            issues.append(f"{city} 买入页与路段不符")
        for r in clicks:
            if (r["buy_city"], r["sell_city"], r["mode"], r["leg"]) != (city, target, mode, index):
                issues.append(f"{city} 点击所属任务或路段冲突")
            if tap_index >= len(taps):
                issues.append(f"{city} 控制器记录不完整")
                break
            tap = taps[tap_index]
            tap_index += 1
            if r.get("capacity") != data["cargo_load"]["capacity"]:
                issues.append(f"{city} 车厢容量发生变化")
            if r["result"] != "selected":
                issues.append(f"{city} 点击后未确认，需要检查 {r['good']}")
                continue
            result = verify_row(tap, r, cities.get(city, set()))
            checked.append(result)
            if result["before"] != used:
                issues.append(f"{city} 点击载量不连续")
            used = result["after"]
            if result["problems"]:
                issues.append(f"{city} {r['good']} " + "、".join(result["problems"]))
        counted = Counter()
        for row in checked:
            counted[row["observed"]] += row["delta"]
        if (dict(counted) != selected or set(selected) != set(confirm["selected"])
                or len(checked) != len(selected) or not checked):
            issues.append(f"{city} 商品与选货确认不一致")
        prefix_ok = bool(priority) and len(set(priority)) == len(priority) and set(selected) == set(priority[:len(selected)])
        if not prefix_ok:
            issues.append(f"{city} 选货未覆盖计划优先顺序，需逐行检查")
        if (sum(counted.values()) != data["added"] or used != data["cargo_load"]["used"]
                or used != confirm["cargo_load"]["used"] or data["added"] != confirm["added"]):
            issues.append(f"{city} 实装和发车前数量不一致")
        capacity = data["cargo_load"]["capacity"]
        skipped = [name for name in priority if name not in selected]
        near_full_skipped = []
        if used < capacity and skipped:
            # Recompute the 99.5% cutoff from the independently verified load.
            # Require the declared omission to match the unselected suffix.
            if (prefix_ok and 0 < capacity and used * 1000 >= capacity * 995
                    and confirm["cargo_load"].get("capacity") == capacity
                    and confirm.get("capacity_ok") is True and confirm.get("planned_load_ok") is True
                    and confirm.get("missing") == skipped):
                near_full_skipped = skipped
            else:
                issues.append(f"{city} 仍有空位，部分计划商品未购入")
        if confirm["initial_used"] != data["initial_used"] or (
                plan and plan.get("initial_used") != data["initial_used"]):
            issues.append(f"{city} 计划初始装载不一致")
        legs.append(dict(index=index, city=city, destination=target, priority=priority, actual=selected,
                         planned=plan.get("lots", {}), checked=checked, departure=used,
                         near_full_skipped=near_full_skipped))
        clicks, priority, confirm, plan, ready = [], [], None, {}, None
    if (len(legs) != 2 or legs[0]["city"] != legs[1]["destination"]
            or legs[0]["destination"] != legs[1]["city"] or clicks or tap_index != len(taps)):
        issues.append("往返路段或实际点击数不符")
    return {"legs": legs, "issues": issues}


def review(folder, row):
    label = row["label"]
    path = folder / (label + "-trade.jsonl")
    if not path.exists() or "start_at" not in row or "end_at" not in row:
        return {"issues": ["未保存本次操作的独立记录"], "legs": []}
    events = [json.loads(s) for s in path.read_text("utf8").splitlines() if s.strip()]
    stock_issues = []
    taps = recover_clicks(folder, row["start_at"], row["end_at"], stock_issues=stock_issues)
    result = inspect_round(events, taps, "auto" if "-Auto" in label else "manual")
    result["issues"].extend(stock_issues)
    return result
