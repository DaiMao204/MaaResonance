"""Audit a run directory containing results.json plus per-call byte ranges into agent.log.

Each row includes label (<index>-<task>), success, stop, nodes and log_range
([start, end), measured in bytes). Never borrow a receipt from a previous call.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

if __package__:
    from .trade_evidence import review
else:
    from trade_evidence import review


def _settled_rounds(task: str, nodes: list[str]) -> int | None:
    """Each submission needs its own fight and settlement. A second Next is not a new round."""
    submitted = active = False
    rounds = 0
    for node in nodes:
        if node == task + "FormationStartBattle":
            if submitted:
                return None
            submitted = True
        elif node == task + "BattleAuto":
            if not submitted:
                return None
            active = True
        elif node in (task + "SettleNextTemplate", task + "SettleNextOcr"):
            if not submitted and rounds:
                continue
            if not active:
                return None
            rounds += 1
            submitted = active = False
    return None if submitted else rounds


def _round_trip_difference(mode: str, nodes: list[str], log: str) -> int | None:
    """Check the two ordinary legs independently of an opening transfer or sale."""
    if nodes[-1:] != ["RunManualTwoCityBusinessDone"]:
        return None
    leg = ["BuyReportReady", "VerifyCargoAfterBuy", "TravelStarted", "SellReportReady", "AfterSell"]
    steps = [n.removeprefix("ManualTwoCityBusiness") for n in nodes if n.startswith("ManualTwoCityBusiness")]
    # A wallet-only recovery does not supply a settlement report for this audit.
    if [s for s in steps if s in leg or s == "SaleAlreadySettled"][-2 * len(leg):] != leg * 2:
        return None

    # Keep unreadable reports in sequence. Skipping them can substitute a
    # completed transfer and its liquidation for a missing return receipt.
    receipts = list(re.finditer(r"(买入|卖出)结算，", log))[-4:]
    if [m[1] for m in receipts] != ["买入", "卖出"] * 2 or log.count("已出发：") != 2:
        return None
    done = list(re.finditer(r"(手动|自动)双城跑商完成", log))
    if len(done) != 1 or done[0][1] != mode or done[0].start() <= receipts[-1].end():
        return None
    amounts = []
    for receipt in receipts:
        amount = re.match(r"总价[ \t]*([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?=[，。\s]|$)", log[receipt.end():])
        if not amount:
            return None
        amounts.append(int(amount[1].replace(",", "")))
    if min(amounts) <= 0:
        return None

    routes = []
    for buy, sell in zip(receipts[::2], receipts[1::2]):
        section = log[buy.end():sell.start()]
        check = re.search(r"买入后货仓复核[^\n]+。复核通过。", section)
        departures = list(re.finditer(r"已出发：([^\s，]+) -> ([^\s，]+)，", section))
        arrivals = list(re.finditer(r"行车到站：已到达 ([^\s，]+)，", section))
        if not (check and section.count("买入后货仓复核") == len(departures) == len(arrivals) == 1
                and check.end() <= departures[0].start() < arrivals[0].start()):
            return None
        start, end = departures[0].groups()
        if start == end or "-" in (start, end) or arrivals[0][1] != end:
            return None
        routes.append((start, end))
    if routes[0] != routes[1][::-1]:
        return None
    buy1, sell1, buy2, sell2 = amounts
    return sell1 + sell2 - buy1 - buy2


def evaluate(task: str, success: bool, nodes: list[str], log: str) -> tuple[str, str]:
    if re.search(r"(?m)^\[WindowPos\] [^\n]*停止当前任务", log):
        return "failed", "移窗主动停止，须复核已执行步骤和窗口状态"
    if not success:
        if task in ("ManualTwoCityBusiness", "AutoTwoCityBusiness"):
            guard = re.search(r"剩余疲劳 (\d+) 低于安全需求 (\d+)，且恢复手段不可用，已阻止本次买入/抬砍", log)
            if (guard and int(guard[1]) < int(guard[2])
                    and not re.search(r"待核实|未核实|未确认成交|重复扣|交易状态异常", log)):
                return "blocked", f"剩余疲劳 {guard[1]} 低于需求 {guard[2]}，已阻止本次买入，此前的交易需另核"
        if (task in ("ManualTwoCityBusiness", "AutoTwoCityBusiness")
                and "进店时已有商品售罄，初始库存为 0，停止本次跑商" in log):
            return "sold_out", "本次跑商因初始售罄结束，此前的交易需另核"
        return "failed", "任务未正常结束，已提交的操作仍须核账"
    if task in ("ManualTwoCityBusiness", "AutoTwoCityBusiness"):
        mode = "手动" if task.startswith("Manual") else "自动"
        difference = _round_trip_difference(mode, nodes, log)
        if difference is not None:
            return "settled", f"两买两卖差额 {difference:,}，不含开局清仓和行车成本，选货待独立核对"
    if task == "MainlineAdvance" and "MainlineManualStory" in nodes:
        return "paused", "按配置停在剧情，未证明剧情完成"
    if task == "AutoShop":
        receipts = log.count("已保存购买回执")
        if re.search("未能核实|未核实|未加载|未完成|未确认|停止(?:后续)?兑换|停止采购|未识别到购买确认窗|未能确认获得物品|安全拦截", log):
            return "partial", f"有 {receipts} 笔回执，另有项目未核实"
        skipped = []
        if "将低于保留下限" in log:
            skipped.append("余额或保留下限限制")
        if "当前站点未进入「商会里程兑换」" in log:
            skipped.append("本站未进入商会")
        if skipped:
            return ("partial" if receipts else "not_applicable"), f"有 {receipts} 笔回执，另有项目跳过（{'、'.join(skipped)}）"
        if receipts:
            return "confirmed", f"有 {receipts} 笔购买回执"
        if re.search("无可购项|售罄|已达设定上限|未到.*时间", log):
            return "not_applicable", "无可购项或本期已购"
    if task in {"DailyPrep", "DailyClaim", "DailyRoutine"}:
        if "无法判断购买状态" in log:
            return "partial", "补给购买状态不明，未确认领取"
        if re.search("未找到|无法确认|未核实|未识别|未能|未完成|未定位|未确认|未进入|未读清", log):
            return "partial", "有子项未核实"
        if re.search(r"邮箱已确认「获得物品」回执|已核实领取\s*[1-9]\d*\s*次奖励|已核实本次领取\s*[1-9]\d*\s*项", log):
            return "confirmed", "有领取证据，其他子项需分别核实"
        if re.search("均已领取|已复核四封可见邮件均显示已领取|无可领取|检查完毕|检查完成|已签", log):
            return "checked", "已检查相关页面，未据此推断新增奖励"
    if task == "EventStoryDaily" and "无待取景" in log:
        return "not_applicable", "当前无待取景卡片"
    if task == "SecurityAgency" and re.search("澄明度不足或体力药配额已用尽|且未开启体力药，结束悬赏任务", log):
        if "已确认第 1 场悬赏结算" in log:
            return "partial", "有悬赏结算，后续因澄明度不足或药剂配额用尽停止"
        return "not_applicable", "澄明度不足或药剂配额用尽，未确认悬赏结算"
    if task == "EventStageFarm":
        counts = list(re.finditer(r"已完成指定次数\s*(\d+)/(\d+)", log))
        receipts = list(re.finditer(r"本轮已完成第\s*(\d+)\s*场结算", log))
        if (len(counts) == 1 and receipts and receipts[-1].end() <= counts[0].start()
                and int(counts[0][1]) == int(counts[0][2]) == len(receipts)
                and all(int(m[1]) == i for i, m in enumerate(receipts, 1))
                and nodes[-2:] == ["EventStageFarmDoneCheck", "EventStageFarmComplete"]
                and _settled_rounds(task, nodes) == len(receipts)):
            return "confirmed", f"已确认 {len(receipts)} 场结算"
    if task == "CoopAssault" and nodes[-2:] == ["CoopAssaultDoneCheck", "CoopAssaultComplete"]:
        if ("今日众志攻坚次数已耗尽（0/5）且无需领奖" in log
                and "CoopAssaultFormationStartBattle" not in nodes):
            return "not_applicable", "今日次数已耗尽，未出击"
        if ("众志攻坚讨伐与战果检查已全部完成" in log
                and [n for n in nodes[:-2] if n != "CoopAssaultLoop"][-1:] == ["CoopAssaultMapFinish"]):
            rounds = _settled_rounds(task, nodes)
            if rounds:
                return "confirmed", f"已确认 {rounds} 场讨伐结算，领奖另核"
            if rounds == 0:
                return "checked", "已完成检查，未确认新增讨伐或领奖"
    if task == "AutoBattle":
        if (nodes[-1:] == ["AutoBattleDone"] and "AutoBattleStart" in nodes
                and nodes[-2] in {"AutoBattleSettleExitedToTraining", "AutoBattleSettleExitedToCity",
                                  "AutoBattleSettleExitedToFormation", "AutoBattleSettleExitedToMainMap",
                                  "AutoBattleSettleExitedToCruise", "AutoBattleSettleExitedToDungeon",
                                  "AutoBattleSettleExitedToPollution", "AutoBattleSettleExitedToEventOrBounty"}):
            last_start = len(nodes) - 1 - nodes[::-1].index("AutoBattleStart")
            settlement = nodes[last_start + 1:-2]
            taps = {"AutoBattleSettleNextTapByTemplate", "AutoBattleSettleNextTapByOcr"}
            # Stage selectors also appear before combat. Only a direct return
            # from this fight's report proves a settlement.
            pages = {"AutoBattleSettleExitedToDungeon": "副本",
                     "AutoBattleSettleExitedToPollution": "形态污染选关页",
                     "AutoBattleSettleExitedToEventOrBounty": "活动关卡或悬赏详情页"}
            if nodes[-2] in pages:
                if (len(settlement) < 3 or settlement[0] != "AutoBattleSettlementPoll01"
                        or settlement[-2] not in taps or settlement[-1] != "AutoBattleSettlementAfterNext"):
                    return "unverified", f"缺少本场结算后返回{pages[nodes[-2]]}的连续证据"
            if nodes[-2] in {"AutoBattleSettleExitedToPollution", "AutoBattleSettleExitedToEventOrBounty"}:
                # A stale receipt, an unrelated task or a failed tap cannot
                # connect the current fight to its stage selection screen.
                overlays = {"AutoBattleDismissTrainingRecords", "AutoBattlePostStorySkip",
                            "AutoBattleSettleMissionTap", "AutoBattleSettleBannerWait01"}
                if len(settlement) % 2 == 0 or any(
                    not ((action in taps and wait == "AutoBattleSettlementAfterNext")
                         or (action in overlays and wait == "AutoBattleSettlementPoll01"))
                    for action, wait in zip(settlement[1::2], settlement[2::2])
                ):
                    return "unverified", f"本场战斗和{pages[nodes[-2]]}之间的结算记录不连续"
            if any(n in taps for n in settlement):
                return "confirmed", "已进入结算并退出，胜负另核"
            return "checked", "已进入并退出战斗，未确认结算"
    if task == "AutoTeamFormation" and "AutoTeamFormationDone" in nodes:
        return "checked", "已确认编队，具体成员需另核"
    if (task == "StorySkip" and "click_skip" in log
            and log.rfind("Exited story dialogue") > max(log.rfind("click_skip"), log.rfind("select_choice"))):
        return "confirmed", f"退出对话，选择 {log.count('select_choice')} 次"
    if task in {"PrisonPlanScan", "IslandPlanScan"}:
        summary = re.search(r"本次执行：完成 [^（\n]+|本次收钱[^\n]+", log)
        issues = re.findall(
            r"库存未核实\s*[1-9]\d*\s*张|未能确认新增配员|未核实新增配员|未确认(?:交付|删除|升级|启动)成功"
            r"|待领\s*未读|未能收取|未核实收取|未核实待领收益减少|未核实扩建扣款|未核实战后变化", log)
        if issues:
            detail = [summary[0].strip()] if summary else []
            return "partial", "，".join(detail + list(dict.fromkeys(issues)))
        if summary:
            return "checked", summary[0].strip()
    markers = {
        "LaunchGame": "启动游戏完成", "WakeUp": "已稳定停在列车大厅",
        "SecurityAgency": "已确认第 1 场悬赏结算",
    }
    if task in markers and markers[task] in log:
        return "confirmed", markers[task]
    return "unverified", "未找到本次调用的独立证据"


def audit(folder: Path):
    data = (folder / "agent.log").read_bytes()
    previous = 0
    for row in json.loads((folder / "results.json").read_text("utf8")):
        start, end = row.get("log_range", [previous, previous])
        if not 0 <= previous <= start <= end <= len(data):
            raise ValueError(f"{folder.name} {row['label']} invalid log offsets")
        previous = end
        log = data[start:end].decode("utf8", errors="replace")
        state, reason = evaluate(row["label"].split("-", 1)[1], row["success"] and not row["stop"], row["nodes"], log)
        extra = {}
        if state == "settled":
            try:
                result = review(folder, row)
            except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as ex:
                result = {"issues": [f"记录不完整 {type(ex).__name__}"], "legs": []}
            extra["evidence"] = result
            if not result["issues"]:
                state = "confirmed"
                reason = reason.replace("选货待独立核对", "选货已逐笔核对")
                for leg in result["legs"]:
                    if leg.get("near_full_skipped"):
                        reason += f"。{leg['city']} 达到 99.5% 停选阈值，跳过{'、'.join(leg['near_full_skipped'])}"
            else:
                reason += "。" + "，".join(result["issues"])
        yield dict(batch=folder.name, label=row["label"], framework=row["success"], state=state, detail=reason, **extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("devices", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = {
        dev.name: [row for path in sorted(dev.glob("*/results.json")) for row in audit(path.parent)]
        for dev in args.devices
    }
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), "utf8")
