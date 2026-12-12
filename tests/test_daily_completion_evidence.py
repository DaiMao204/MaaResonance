"""Offline regressions for purchase receipts, activity limits and completion evidence."""
from contextlib import ExitStack
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import auto_shop_action as shop, clarity_recovery_action as clarity
    from agent import coop_assault_action as coop, event_stage_farm_action as stage
    from agent import event_story_daily_action as story, security_agency_action as security


PIPE = Path(__file__).resolve().parents[1] / "assets/resource/base/pipeline"


class DailyCompletionEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        self.argv = SimpleNamespace(node_name="Offline", task_detail=SimpleNamespace(task_id=id(self)),
                                    custom_action_param={}, image=object(), box=[5, 5, 20, 20])
        self.mocks = self.enterContext(ExitStack())

    def stub(self, module, **values):
        return {key: self.mocks.enter_context(patch.object(module, key, return_value=value)) for key, value in values.items()}

    def test_ticket_master_switch_rejects_gold_list_currency_override(self):
        self.argv.custom_action_param = {"hq_ticket_enabled": False, "hq_enabled": True,
            "hq_gold_extra": "本源之弦:月@采购券*1", "hq_gold_ui_configured": True,
            "fuming_enabled": False, "chamber_enabled": False}
        row = dict(name="本源之弦", currency="ticket", period="monthly", sold_out=False, remaining=1,
                   limit_total=1, unit_cost=10, tap_point=(320, 300))
        bal = {"ticket": 772, "gold": 3000000}
        stubs = self.stub(shop, open_drawer=(object(), []), read_drawer_uid="123456789",
            enter_mall_from_open_drawer=True, select_mall_tab=(True, object(), []),
            load_auto_shop_state={}, save_auto_shop_state=True, return_to_lobby=True, ocr_roi=[],
            safe_screencap=object(), parse_hq_shop_cards=[row], parse_hq_balances=bal, tap_point=True)
        self.assertTrue(shop.AutoShopRunAction().run(self.ctx, self.argv).success)
        stubs["tap_point"].assert_not_called()

    def test_shop_unknown_account_or_drawer_failure_never_uses_shared_cache(self):
        stubs = self.stub(shop, open_drawer=(object(), []), read_drawer_uid="", load_auto_shop_state={},
                          return_to_lobby=False)
        self.assertFalse(shop.AutoShopRunAction().run(self.ctx, self.argv).success)
        stubs["open_drawer"].return_value = (None, [])
        self.assertFalse(shop.AutoShopRunAction().run(self.ctx, self.argv).success)
        stubs["load_auto_shop_state"].assert_not_called()
        self.assertFalse(json.loads((PIPE/"daily/auto_shop.json").read_text(encoding="utf-8"))["AutoShopStart"].get("on_error"))

    def test_purchase_needs_receipt_or_exact_stock_change(self):
        before = dict(name="采买书", period="weekly", remaining=4, sold_out=False)
        stubs = self.stub(shop, safe_screencap=object(), sleep_with_stop=True, ocr_roi=[],
                          parse_exchange_shop_rows=[before], dismiss_reward_popup_if_present=True)
        def verify():
            return shop._confirm_shop_receipt(self.ctx, "paid", before, 1, "chamber")
        self.assertFalse(verify())
        stubs["parse_exchange_shop_rows"].return_value = [dict(before, remaining=2)]
        self.assertFalse(verify())
        stubs["parse_exchange_shop_rows"].return_value = [dict(before, remaining=3)]
        self.assertTrue(verify())
        stubs["dismiss_reward_popup_if_present"].assert_not_called()
        stubs["ocr_roi"].return_value = [{"text":"获得物品"}]
        self.assertTrue(verify())
        stubs["dismiss_reward_popup_if_present"].assert_called_once()

    def test_stage_restart_and_repeated_settlement_keep_fixed_count(self):
        self.stub(stage, _resolve_stage_params={"target":"current_stage_detail","run_mode":"fixed_count","run_count":2},
                  safe_screencap=object(), ocr_roi=[], run_guarded_click=True, tap_point=True, sleep_with_stop=True)
        start, settle = stage.EventStageFarmNavigateAction(), stage.EventStageFarmSettleNextAction()
        self.assertTrue(start.run(self.ctx,self.argv).success)
        self.assertTrue(settle.run(self.ctx,self.argv).success)
        self.assertTrue(start.run(self.ctx,self.argv).success)
        self.assertTrue(settle.run(self.ctx,self.argv).success)
        self.assertEqual(stage._stage_state(self.ctx,self.argv)["completed_runs"],1)
        self.assertTrue(stage.EventStageFarmDetailStepAction().run(self.ctx,self.argv).success)
        self.assertTrue(settle.run(self.ctx,self.argv).success)
        self.assertEqual(stage._stage_state(self.ctx,self.argv)["completed_runs"],2)
        self.stub(stage, return_to_lobby=False)
        self.assertFalse(stage.EventStageFarmDetailStepAction().run(self.ctx,self.argv).success)
        self.assertFalse(stage._stage_state(self.ctx,self.argv)["done"])

    def test_coop_unknown_attempts_and_failed_rewards_do_not_complete(self):
        stubs = self.stub(coop, ocr_roi=[{"text":"当前剩余讨伐次数 5/5"}], safe_screencap=object(),
            _resolve_coop_params={"max_runs":1}, tap_point=True, return_to_lobby=False, poll_screen=(object(),False,False))
        start = coop.CoopAssaultEnterHubAction()
        fight = coop.CoopAssaultShouldFightRecognition()
        finish = coop.CoopAssaultShouldFinishRecognition()
        self.assertTrue(start.run(self.ctx,self.argv).success)
        self.assertIsNotNone(fight.analyze(self.ctx,self.argv))
        stubs["ocr_roi"].return_value = [{"text":"当前剩余讨伐次数 4/5"}]
        self.assertTrue(start.run(self.ctx,self.argv).success)
        self.assertIsNone(fight.analyze(self.ctx,self.argv))
        self.assertIsNotNone(finish.analyze(self.ctx,self.argv))
        self.assertFalse(coop.CoopAssaultClaimAndFinishAction().run(self.ctx,self.argv).success)
        self.assertFalse(coop._task_state(self.ctx,self.argv)["done"])
        stubs["ocr_roi"].return_value = [{"text":"当前剩余讨伐次数"}]
        self.assertIsNone(finish.analyze(self.ctx,self.argv))

    def test_story_requires_all_six_statuses_and_successful_return(self):
        stubs = self.stub(story, return_to_lobby=False, safe_screencap=object(), ocr_roi=[], sleep_with_stop=True)
        state = story._story_state(self.ctx,self.argv)
        state.update(steps=8,done=False)
        step=story.EventStoryDailyCardStepAction()
        self.assertFalse(step.run(self.ctx,self.argv).success)
        stubs["return_to_lobby"].assert_not_called()
        labels = [{"text":"取景完成","center_x":165+200*i,"center_y":570} for i in range(6)]
        stubs["ocr_roi"].return_value = labels
        self.assertFalse(step.run(self.ctx,self.argv).success)
        self.assertFalse(state["done"])
        stubs["return_to_lobby"].return_value = True
        self.assertTrue(step.run(self.ctx,self.argv).success)

    def test_security_failed_reads_or_swipes_never_mark_complete(self):
        stubs=self.stub(security, safe_screencap=object(), _ocr_roi=[], _swipe_points=False,
                        _scroll_cities_to_top=object(), sleep_with_stop=True)
        self.assertIsNone(security._scan_all_bounties(self.ctx,"scan",{}))
        self.assertFalse(security.SecurityAgencySwitchTabAction().run(self.ctx,self.argv))
        self.assertNotIn(security._task_key(self.ctx,self.argv),security._ALL_100_VERIFIED_TASKS)
        stubs["safe_screencap"].return_value=None
        self.assertFalse(security.SecurityAgencyRemoteAdvanceAction().run(self.ctx,self.argv))
        self.assertIsNone(security.SecurityAgencyExpulsionCompleteRecognition().analyze(self.ctx,self.argv))
        nodes=json.loads((PIPE/"combat/security_agency.json").read_text(encoding="utf-8"))
        for name in ("SecurityAgencyRemoteAdvance","SecurityAgencySwitchTab"):
            self.assertFalse(nodes[name].get("on_error"))
            self.assertEqual(nodes[nodes[name]["next"][0]]["custom_recognition"], "security_agency_expulsion_complete")

    def test_local_all_100_completes_only_after_two_readable_pages(self):
        self.argv.custom_action_param={"stop_when_all_complete": True}
        stubs=self.stub(security, safe_screencap=object(), _ocr_roi=[{"text":"100%","box":[750,630,55,28]}],
                        _swipe_points=False, sleep_with_stop=True)
        action=security.SecurityAgencySwitchTabAction()
        self.assertFalse(action.run(self.ctx,self.argv))
        stubs["_swipe_points"].return_value=True
        self.assertTrue(action.run(self.ctx,self.argv))
        check=security.SecurityAgencyExpulsionCompleteRecognition()
        self.assertIsNotNone(check.analyze(self.ctx,self.argv))
        self.assertIsNone(check.analyze(self.ctx,self.argv))

    def test_only_verified_quota_exhaustion_takes_normal_stage_exit(self):
        picker = [{"text":"请选择恢复方式","center_x":450,"center_y":360}]
        self.stub(clarity, safe_screencap=object(), ocr_roi=picker)
        result=clarity.ClarityRecoveryAction()
        check=clarity.ClarityRecoveryExhausted()
        self.assertFalse(result.run(self.ctx,self.argv))
        self.assertIsNotNone(check.analyze(self.ctx,self.argv))
        self.argv.custom_action_param={"candy_use_limit":1}
        self.assertFalse(result.run(self.ctx,self.argv))
        self.assertIsNone(check.analyze(self.ctx,self.argv))
