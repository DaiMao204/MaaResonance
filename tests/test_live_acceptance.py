import json
from pathlib import Path
import tempfile
import unittest

from tests.live_acceptance import audit, evaluate


class InterruptedWindowTest(unittest.TestCase):
    def test_framework_success_does_not_cancel_an_explicit_stop(self):
        for task in ("DailyPrep", "AutoShop", "WakeUp"):
            log = "[WindowPos] 释放临时移窗超时，停止当前任务。请检查游戏窗口是否正常响应。"
            self.assertEqual(evaluate(task, True, [], log)[0], "failed")
        log = "[WindowPos] 已回到输入前位置。\n已稳定停在列车大厅"
        self.assertEqual(evaluate("WakeUp", True, [], log)[0], "confirmed")


class TradeAcceptanceTest(unittest.TestCase):
    def test_resource_guard_is_distinct_from_completion_and_unexplained_failure(self):
        log = "[error] 跑 1 轮失败：剩余疲劳 62 低于安全需求 74，且恢复手段不可用，已阻止本次买入/抬砍。"
        for task in ("AutoTwoCityBusiness", "ManualTwoCityBusiness"):
            self.assertEqual(evaluate(task, False, [], log)[0], "blocked")
            self.assertEqual(evaluate(task, False, [], log.replace("62", "92"))[0], "failed")
            self.assertEqual(evaluate(task, False, [], "准备按顺序使用便当、体力药、桦石。")[0], "failed")
            self.assertEqual(evaluate(task, False, [], log + "\n[error] 交易状态待核实")[0], "failed")

    # Condensed PC / MuMu events from #63. Both modes share the same pipeline.
    leg_nodes = ["ManualTwoCityBusiness" + name for name in (
        "BuyReportReady", "VerifyCargoAfterBuy", "TravelStarted", "ArrivedMainMap",
        "DestinationCityReady", "SellReportReady", "AfterSell")]
    nodes = leg_nodes * 2 + ["RunManualTwoCityBusinessDone"]
    check = "买入后货仓复核，实读 816/1096。复核通过。\n"

    def leg(self, a, b, paid="1,235", sold="2,000"):
        return (f"[info] 买入结算，总价 {paid}，税额 22。\n[info] {self.check}"
                f"[info] 已出发：{a} -> {b}，开始监听行车状态。\n"
                f"[info] 行车到站：已到达 {b}，准备进入交易所卖出。\n"
                f"[info] 卖出结算，总价 {sold}。\n")

    def test_trade_needs_round_trip_not_initial_cleanup(self):
        first = self.leg("贡露城", "远星大桥")
        second = self.leg("远星大桥", "贡露城")
        def review(rows, ok=True):
            return evaluate("ManualTwoCityBusiness", ok, self.nodes,
                            "卖出结算，总价 900。\n" + rows + "手动双城跑商完成")
        self.assertEqual(review(first)[0], "unverified")
        self.assertEqual(review(first + second, False)[0], "failed")
        self.assertEqual(review((first + second).replace("复核通过", "未核实", 1))[0], "unverified")
        self.assertEqual(review(first + second)[0], "settled")
        self.assertIn("1,530", review(first + second)[1])

    def test_cargo_readback_must_be_between_its_own_buy_and_sale(self):
        first = self.leg("7号自由港", "澄明数据中心")
        second = self.leg("澄明数据中心", "7号自由港")
        check = self.check
        done = "自动双城跑商完成"
        def audit_trade(s):
            return evaluate("AutoTwoCityBusiness", True, self.nodes, s)[0]
        self.assertEqual(audit_trade(first + second + done), "settled")
        for s in (first.replace(check, check * 2) + second.replace(check, "") + done,
                  first.replace(check, "") + second.replace(check, check * 2) + done,
                  first + second.replace("复核通过", "未复核通过") + done,
                  first + second.replace(check, check.replace("复核通过", "停止发车") + check) + done,
                  first + second.replace(check, "") + check + done,
                  first + second.replace(check, "").replace("行车到站", check + "行车到站") + done,
                  first + done + second):
            self.assertEqual(audit_trade(s), "unverified")

    def test_same_direction_missing_travel_and_wrong_return_are_not_a_round(self):
        for task, mode, a, b in (("Auto", "自动", "7号自由港", "澄明数据中心"),
                                 ("Manual", "手动", "贡露城", "远星大桥")):
            def audit_trade(rows, nodes=self.nodes):
                return evaluate(task + "TwoCityBusiness", True, nodes, rows + mode + "双城跑商完成")[0]
            first, second = self.leg(a, b), self.leg(b, a)
            self.assertEqual(audit_trade(first + second), "settled")
            self.assertEqual(audit_trade(first + first + second), "unverified")
            for other in (first, self.leg(b, "修格里城"), self.leg(b, b),
                          second.replace("已出发：", ""), second.replace("行车到站：", ""),
                          second.replace(f"已到达 {a}", f"已到达 {b}"),
                          second.replace("行车到站", f"行车到站：已到达 {b}，\n行车到站")):
                with self.subTest(task=task, other=other):
                    self.assertEqual(audit_trade(first + other), "unverified")
            for nodes in (self.nodes[-1:], self.nodes[len(self.leg_nodes):], self.nodes[:-1],
                          self.nodes[:2] + self.nodes[3:]):
                self.assertEqual(audit_trade(first + second, nodes), "unverified")

    def test_unreadable_return_must_not_borrow_the_opening_transfer(self):
        first = self.leg("7号自由港", "澄明数据中心", "819,919", "1,439,797")
        second = self.leg("澄明数据中心", "7号自由港", "789,028", "1,329,729")
        transfer = ("买入结算，总价 100。\n" + self.check + "异地开局：已出发前往最近端点 7号自由港。\n"
                    "异地开局中转到站：已到达 7号自由港，准备进入交易所。\n"
                    "卖出结算，总价 300。\n买入前清仓完成，继续本段买入。\n")
        def review(rows):
            return evaluate("AutoTwoCityBusiness", True, self.leg_nodes + self.nodes,
                            transfer + first + rows + "自动双城跑商完成")
        self.assertIn("1,160,579", review(second)[1])
        for other in (second.replace("总价 789,028", "未读到总价").replace("总价 1,329,729", "未读到总价"),
                      second.replace("789,028", "0"), second.replace("1,329,729", "1,32,729"),
                      second + "卖出结算，未读到总价。\n"):
            self.assertEqual(review(other)[0], "unverified")


class LiveAcceptanceTest(unittest.TestCase):
    def test_daily_and_planning_keep_unverified_details(self):
        prison = "本次执行：完成 0 项 / 跳过 18 项"
        island = "本次收钱0 / 收垃圾0"
        for task, summary, warning in (
            ("DailyPrep", "今日已签", "无法判断购买状态"),
            ("PrisonPlanScan", prison, "库存未核实 2 张"),
            ("PrisonPlanScan", prison, "未能确认新增配员"),
            ("PrisonPlanScan", prison, "点击交付槽位#1 后状态未变化，未确认交付成功。"),
            ("PrisonPlanScan", prison, "未确认删除成功"),
            ("IslandPlanScan", island, "待领 未读"),
            ("IslandPlanScan", island, "未能收取"),
            ("IslandPlanScan", island, "未核实收取，列车压缩区余量未知"),
            ("IslandPlanScan", island, "领取后未核实待领收益减少，尚未计入到账金额。"),
            ("IslandPlanScan", island, "扩建已提交，但未核实扩建扣款"),
            ("IslandPlanScan", island, "当前记录未核实战后变化"),
        ):
            with self.subTest(task=task, warning=warning):
                self.assertEqual(evaluate(task, True, [], summary + "\n" + warning)[0], "partial")
        self.assertEqual(evaluate("PrisonPlanScan", True, [], prison + "\n库存未核实 0 张")[0], "checked")

    def test_mail_status_is_not_a_new_reward(self):
        status = "已复核四封可见邮件均显示已领取。"
        receipt = "邮箱已确认「获得物品」回执。"
        for task in ("DailyPrep", "DailyClaim", "DailyRoutine"):
            with self.subTest(task=task):
                def check(log):
                    return evaluate(task, True, [], log)[0]
                self.assertEqual(check(status), "checked")
                self.assertEqual(check("邮箱无红点，四封可见邮件均已领取，跳过一键领取。"), "checked")
                self.assertEqual(check("限时签到「启程签到」已领取 0 次奖励。"), "unverified")
                self.assertEqual(check(receipt), "confirmed")
                self.assertEqual(check(status + "\n限时签到「启程签到」已领取 2 次奖励。"), "checked")
                self.assertEqual(check(status + "\n限时签到「启程签到」已核实领取 1 次奖励。"), "confirmed")
                self.assertEqual(check("已核实本次领取 1 项。"), "confirmed")
                for warning in ("已检查邮箱，附件状态未能完整读取。", "未确认派遣处理完成。", "领取后未能核实结果",
                                "未能打开个人抽屉，跳过邮箱领取。", "未进入派遣委托界面，跳过。"):
                    self.assertEqual(check(receipt + "\n" + warning), "partial")

    def test_coop_requires_a_settled_battle_before_map_finish(self):
        # PC tail and MuMu wakeother (#57, #58). The same MapFinish action also runs at 0/5.
        fight = ["CoopAssaultMapFight", "CoopAssaultFormationReadyCheck", "CoopAssaultFormationStartBattle",
                 "CoopAssaultBattleAuto", "CoopAssaultSettleNextTemplate"]
        end = ["CoopAssaultMapFinish", "CoopAssaultLoop", "CoopAssaultDoneCheck", "CoopAssaultComplete"]
        marker = "[CoopAssault] 众志攻坚讨伐与战果检查已全部完成。"
        def check(nodes, log=marker):
            return evaluate("CoopAssault", True, ["CoopAssaultStart", "CoopAssaultLoop"] + nodes, log)[0]
        self.assertEqual(check(fight + end), "confirmed")
        self.assertEqual(check(fight + fight[:-1] + ["CoopAssaultSettleNextOcr"] + end), "confirmed")
        self.assertEqual(check(end), "checked")
        self.assertEqual(check(end[-2:], "今日众志攻坚次数已耗尽（0/5）且无需领奖，返回大厅。"), "not_applicable")
        self.assertEqual(check(fight + end, ""), "unverified")
        for nodes in ([], fight + end[:-1], fight[:-1] + end, fight + fight[:-1] + end,
                      end[:1] + fight + end[1:], fight[:3] + fight[4:] + end):
            self.assertEqual(check(nodes), "unverified")

    def test_event_farm_requires_ordered_receipts_and_distinct_fights(self):
        fight = ["EventStageFarmDetailStep", "EventStageFarmFormationReadyCheck", "EventStageFarmFormationStartBattle",
                 "EventStageFarmBattleAuto", "EventStageFarmSettleNextTemplate"]
        end = ["EventStageFarmDetailStep", "EventStageFarmDoneCheck", "EventStageFarmComplete"]
        first, second = (f"[EventStageFarm] 本轮已完成第 {i} 场结算。\n" for i in (1, 2))
        done = "[EventStageFarm] 已完成指定次数 2/2，返回大厅。"
        good = first + second + done
        def check(log, nodes):
            return evaluate("EventStageFarm", True, nodes, log)[0]
        # MuMu runs from formation. PC also goes through medicine recovery before each fight.
        for prefix in ([], ["EventStageFarmDetailStep", "EventStageFarmClarityRecovery"]):
            nodes = ["EventStageFarmStart"] + (prefix + fight) * 2 + end
            self.assertEqual(check(good, nodes), "confirmed")
            for log in (first * 2 + done, second + first + done, first + done + second,
                        good + done, first + second + done.replace("2/2", "2/3")):
                self.assertEqual(check(log, nodes), "unverified")
        self.assertEqual(check(first + done.replace("2/2", "1/1"), fight + end), "confirmed")
        for nodes in ([], fight * 2, fight + [fight[-1]] + end, fight + fight[:-1] + end):
            self.assertEqual(check(good, nodes), "unverified")

    def test_auto_battle_needs_start_settlement_then_exit(self):
        start = ["AutoBattleStart", "AutoBattleSettlementPoll01"]
        receipt = ["AutoBattleSettleNextTapByTemplate", "AutoBattleSettlementAfterNext"]
        training = ["AutoBattleSettleExitedToTraining", "AutoBattleDone"]
        city = ["AutoBattleSettleExitedToCity", "AutoBattleDone"]
        formation = ["AutoBattleSettleExitedToFormation", "AutoBattleDone"]
        def check(nodes):
            return evaluate("AutoBattle", True, nodes, "已识别到战斗结果或退出画面。")[0]
        # #57 PC / #58 MuMu training, and #57 MuMu's post-recovery story battle.
        self.assertEqual(check(start + receipt * 2 + training), "confirmed")
        recovery = ["AutoBattleClarityRecovery", "AutoBattleRetryFormation", "AutoBattleWaitRetriedCombat"]
        story = ["AutoBattlePostStorySkip", "AutoBattleSettlementPoll01", "AutoBattleSettleBannerWait01",
                 "AutoBattleSettlementPoll01"]
        self.assertEqual(check(recovery + start + story + receipt + ["AutoBattleSettleMissionTap",
                               "AutoBattleSettlementPoll01"] + receipt + city), "confirmed")
        self.assertEqual(check(start + ["AutoBattleSettleNextTapByOcr"] + formation), "confirmed")
        for nodes in (formation, receipt + training, start + receipt + city[::-1], start + training + receipt):
            self.assertEqual(check(nodes), "unverified")
        for nodes in (start + formation, start + story + training, receipt + start + training,
                      start + receipt + start + training):
            self.assertEqual(check(nodes), "checked")

    def test_dungeon_exit_requires_the_current_fight_and_direct_next_return(self):
        # MuMu #68 recovered clarity and tapped Next, but timed out on the dungeon page.
        recovery = ["AutoBattleEntry", "AutoBattleEnterFromFormation", "AutoBattleWaitCombatReady",
                    "AutoBattleClarityRecovery", "AutoBattleWaitAfterClarity", "AutoBattleRetryFormation",
                    "AutoBattleWaitRetriedCombat"]
        start = ["AutoBattleStart", "AutoBattleSettlementPoll01"]
        receipt = ["AutoBattleSettleNextTapByTemplate", "AutoBattleSettlementAfterNext"]
        end = ["AutoBattleSettleExitedToDungeon", "AutoBattleDone"]

        def check(nodes, success=True):
            return evaluate("AutoBattle", success, nodes, "已识别到战斗结果或退出画面。")[0]

        self.assertEqual(check(recovery + start + receipt + ["", "AutoBattleSettlementFailed"], False), "failed")
        self.assertEqual(check(recovery + start + receipt + end), "confirmed")
        self.assertEqual(check(start + ["AutoBattleSettleNextTapByOcr"] + receipt[1:] + end), "confirmed")
        for prefix in ([], recovery, start, receipt, start + receipt[:1], start + receipt[1:],
                       start + receipt[::-1], start + receipt + start, start + receipt + ["AutoBattleSettlementPoll01"]):
            with self.subTest(prefix=prefix):
                self.assertEqual(check(prefix + end), "unverified")

    def test_story_exit_must_follow_the_last_action(self):
        skip, choice, exit_story = "click_skip @ (1192, 36)\n", "select_choice @ (640, 288)\n", "Exited story dialogue.\n"
        def check(log):
            return evaluate("StorySkip", True, ["StorySkipStart"], log)[0]
        self.assertEqual(check(skip + choice + skip + exit_story), "confirmed")
        for log in (exit_story + skip, skip + exit_story + choice, skip + exit_story + skip):
            self.assertEqual(check(log), "unverified")

    def test_paused_checked_and_partial_are_not_confirmed(self):
        bounty = "已确认第 1 场悬赏结算：贡露城 / 治安紧急委托。\n"
        for task, nodes, log, state in (
            ("MainlineAdvance", ["MainlineManualStory"], "", "paused"),
            ("AutoShop", [], "已保存购买回执，但未核实下一项", "partial"),
            ("DailyClaim", [], "检查完毕", "checked"),
            ("EventStoryDaily", [], "当前无待取景卡片", "not_applicable"),
            ("EventStageFarm", [], "已完成指定次数 2/2", "unverified"),
            ("AutoBattle", ["AutoBattleDone"], "已识别到战斗结果或退出画面", "unverified"),
            ("SecurityAgency", [], bounty + "已达到指定刷取次数上限 (1 次)，任务完成。", "confirmed"),
            ("SecurityAgency", [], bounty + "澄明度不足或体力药配额已用尽，安全结束悬赏任务。", "partial"),
            ("SecurityAgency", [], "当前澄明度 9 < 20 且未开启体力药，结束悬赏任务。", "not_applicable"),
        ):
            self.assertEqual(evaluate(task, True, nodes, log)[0], state)

    def test_other_shop_rejections_are_not_masked_by_a_receipt(self):
        for warning in ("停止采购", "未识别到购买确认窗", "未能确认获得物品", "安全拦截", "余额变化与报价不符，停止后续兑换",
                        "可用余额不足或将低于保留下限 500。", "当前站点未进入「商会里程兑换」（no_chamber）"):
            with self.subTest(warning=warning):
                state, detail = evaluate("AutoShop", True, [], "已保存购买回执\n" + warning)
                self.assertEqual(state, "partial")
                self.assertIn("1 笔", detail)
        state, detail = evaluate("AutoShop", True, [], "余额 500 扣单价 50 将低于保留下限 500。\n商店完成（无可购项）")
        self.assertEqual(state, "not_applicable")
        self.assertIn("保留下限", detail)

    def test_no_receipt_reuse_in_repeated_shops(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            receipt = "已保存购买回执".encode("utf8")
            (path / "agent.log").write_bytes(receipt)
            rows = [
                dict(label=f"{i}-AutoShop", success=True, stop=None, nodes=[], log_range=[start, len(receipt)])
                for i, start in enumerate((0, len(receipt)))
            ]
            def run():
                (path / "results.json").write_text(json.dumps(rows), "utf8")
                return [r["state"] for r in audit(path)]
            self.assertEqual(run(), ["confirmed", "unverified"])
            rows[1]["log_range"][0] = 0
            with self.assertRaises(ValueError):
                run()
