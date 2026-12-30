"""Offline regressions for purchase receipts, activity limits and completion evidence."""
from contextlib import ExitStack
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import auto_shop_action as shop, clarity_recovery_action as clarity
    from agent import coop_assault_action as coop, event_stage_farm_action as stage
    from agent import daily_routine_action as daily
    from agent import event_story_daily_action as story, security_agency_action as security


PIPE = Path(__file__).resolve().parents[1] / "assets/resource/base/pipeline"


class MailTransitionEvidenceTest(unittest.TestCase):
    # MuMu #67 09:05:56–59. The old fourth-frame timeout sent the next
    # screenshot (claim button + two visible claimed labels) to lobby recovery.
    loading = ["克士行为"] * 3 + ["blank"]
    rail = daily.DRAWER_MAIL_ICON_POINT
    claim = (1066, 668)

    def replay(self, frames, *, badge=False):
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        captures = iter(frames)
        observed = []

        def capture(_ctx):
            frame = next(captures)
            observed.append(frame)
            if frame == "stop":
                ctx.tasker.stopping = True
            return frame

        def label(text, x, y):
            return dict(text=text, center_x=x, center_y=y, score=.99)

        def ocr(_ctx, frame, tag, roi):
            if roi == daily.MAIL_BOTTOM_ROI:
                if frame == "克士行为":
                    return [label(frame, 816, 675)]
                if frame in ("button", "partial", "claimed", "pending"):
                    return [label("一键领取", *self.claim)]
            if roi == daily.MAIL_STATUS_ROI:
                if frame in ("partial", "claimed"):
                    ys = (140, 280) if frame == "partial" else (140, 280, 420, 560)
                    return [label("已领取", 1129, y) for y in ys]
                if frame == "pending":
                    return [label("未领取", 1129, 140)]
            if roi == daily.REWARD_POPUP_TITLE_ROI and frame == "receipt":
                return [label("获得物品", 640, 106)]
            return []

        with (
            patch.object(daily, "_open_drawer", return_value=(object(), [])),
            patch.object(daily, "drawer_mail_badge", return_value=badge),
            patch.object(daily, "safe_screencap", side_effect=capture),
            patch.object(daily, "sleep_with_stop", side_effect=lambda c, delay: not c.tasker.stopping),
            patch.object(daily, "_ocr_roi", side_effect=ocr),
            patch.object(daily, "_is_drawer", side_effect=lambda c, n, f: (f == "drawer", [])),
            patch.object(daily, "_tap_point", return_value=True) as tap,
            patch.object(daily, "_dismiss_reward_popup_if_present", return_value=True) as dismiss,
            patch.object(daily, "_return_to_lobby", return_value=True) as home,
        ):
            result = daily.DailyRoutineMailAction().run(ctx, SimpleNamespace(node_name="DailyRoutineMailStep"))
        self.assertEqual(observed, frames)
        self.assertEqual(dismiss.call_count, frames.count("receipt"))
        return result.success, [call.args[2] for call in tap.call_args_list], home.call_count

    def test_fast_pc_and_late_mumu_skip_without_reopening_or_claiming(self):
        for frames in (["claimed"], self.loading + ["partial", "claimed"], ["blank"] * 6 + ["claimed"]):
            with self.subTest(frames=frames):
                self.assertEqual(self.replay(frames), (True, [self.rail], 1))

    def test_claim_once_even_if_receipt_or_uncovered_rows_are_late(self):
        for stale in (self.loading, ["pending"] * 4):
            with self.subTest(stale=stale):
                frames = self.loading + ["pending"] + stale + ["receipt"] + self.loading + ["claimed"]
                self.assertEqual(self.replay(frames, badge=True), (True, [self.rail, self.claim], 1))

    def test_only_fresh_drawer_can_authorize_a_single_retry(self):
        self.assertEqual(self.replay(["blank"] * 6 + ["drawer", "claimed"]), (True, [self.rail] * 2, 1))
        self.assertEqual(self.replay(["drawer"] * 13), (False, [self.rail] * 2, 1))
        for frames in (["drawer"] * 6 + ["blank"], self.loading + ["blank"] * 3,
                       self.loading + ["button"] * 3, self.loading + ["partial", "blank", "drawer"]):
            with self.subTest(frames=frames):
                self.assertEqual(self.replay(frames, badge="button" in frames), (False, [self.rail], 1))

    def test_capture_failure_and_stop_do_not_trigger_recovery_taps(self):
        for frames in (self.loading + [None], self.loading + ["stop"], ["blank"] * 6 + ["stop"]):
            with self.subTest(frames=frames):
                self.assertEqual(self.replay(frames), (False, [self.rail], 0))
        self.assertEqual(self.replay(["pending"] + self.loading + ["stop"]), (False, [self.rail, self.claim], 0))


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

    def test_missing_shop_modal_remains_due_until_a_purchase_is_confirmed(self):
        row = dict(name="本源之弦", period="monthly", sold_out=False, remaining=4, limit_total=4,
                   unit_cost=5000000, currency="gold", tap_point=(780, 265), exchange_point=(1177, 260),
                   button_visible=True)
        popup = dict(item_name=row["name"], currency="gold", cur_qty=1, max_qty=4, price=5000000,
                     exchange_quote=((50,), 1), exchange_medal="purple_medal",
                     cancel_pt=(350, 540), confirm_pt=(980, 540))
        stubs = self.stub(shop, open_drawer=(object(), []), read_drawer_uid="123456789",
                          enter_mall_from_open_drawer=True, select_mall_tab=(True, object(), []),
                          enter_current_city_chamber_exchange=(True, ""), load_auto_shop_state={},
                          save_auto_shop_state=None, return_to_lobby=True, ocr_roi=[], sleep_with_stop=True,
                          safe_screencap=object(), parse_hq_balances={"gold": 30000000}, parse_hq_shop_cards=[row],
                          parse_exchange_shop_rows=[row], parse_shop_confirm_popup=None, tap_point=True,
                          _confirm_shop_receipt=True)
        action = shop.AutoShopRunAction()
        rule = "本源之弦:月*1"
        for kind, currency in (("hq", "gold"), ("fuming", "purple_medal"), ("chamber", "mileage")):
            with self.subTest(shop=kind):
                state = {"accounts": {}}
                stubs["load_auto_shop_state"].return_value = state
                stubs["parse_shop_confirm_popup"].return_value = None
                for key in ("save_auto_shop_state", "tap_point", "_confirm_shop_receipt"):
                    stubs[key].reset_mock()
                self.argv.custom_action_param = {
                    "hq_enabled": kind == "hq", "fuming_enabled": kind == "fuming", "chamber_enabled": kind == "chamber",
                    "hq_gold_items": rule, "chamber_items": rule, "fuming_items": rule,
                }
                row["costs"] = [{"medal": currency, "unit_cost": 50, "balance": 5000}]
                self.assertFalse(action.run(self.ctx, self.argv).success)
                self.assertEqual(state["accounts"], {})
                stubs["save_auto_shop_state"].assert_not_called()
                stubs["_confirm_shop_receipt"].assert_not_called()
                self.assertEqual(stubs["tap_point"].call_count, 1)
                stubs["parse_shop_confirm_popup"].return_value = popup
                self.assertTrue(action.run(self.ctx, self.argv).success)
                self.assertTrue(action.run(self.ctx, self.argv).success)
                stubs["save_auto_shop_state"].assert_called_once()
                stubs["_confirm_shop_receipt"].assert_called_once()
                self.assertEqual(sum("ConfirmR" in c.args[1] for c in stubs["tap_point"].call_args_list), 1)

    def stage_replay(self):
        nodes = json.loads((PIPE / "daily/event_stage_farm.json").read_text(encoding="utf-8"))
        nodes["EventStageFarmOptTarget"]["attach"]["target"] = "current_stage_detail"
        nodes["EventStageFarmOptRunMode"]["attach"]["run_mode"] = "fixed_count"
        nodes["EventStageFarmOptRunCount"]["attach"]["run_count"] = 2
        self.ctx.get_node_data = nodes.get
        self.mocks.enter_context(patch.object(stage, "_STAGE_STATE_BY_TASK", {}))
        stubs = self.stub(stage, safe_screencap=object(), ocr_roi=[], run_guarded_click=True, tap_point=True,
                          sleep_with_stop=True, swipe_points=False, open_activity_hub=False)
        screen = {
            stage.STAGE_DETAIL_TITLE_ROI: [{"text": "调查报告6", "box": [844, 105, 188, 43]}],
            stage.STAGE_ENTER_BTN_ROI: [{"text": "破坏箱庭", "box": [986, 557, 120, 33]}],
        }
        stubs["ocr_roi"].side_effect = lambda ctx, img, name, roi, **kw: [
            {"score": 0.99, **e} for e in screen.get(tuple(roi), [])
        ]
        return screen, stubs

    def test_stage_detail_requires_scored_evidence_but_ignores_rejected_symbols(self):
        screen, stubs = self.stage_replay()
        title, button = stage.STAGE_DETAIL_TITLE_ROI, stage.STAGE_ENTER_BTN_ROI
        action = stage.EventStageFarmNavigateAction()
        detail = stage.EventStageFarmDetailStepAction()
        screen[title].append({"text": "△", "score": 0.1})
        self.assertTrue(action.run(self.ctx, self.argv).success)
        self.assertTrue(detail.run(self.ctx, self.argv).success)
        stubs["tap_point"].reset_mock()
        for roi in (title, button):
            for score in (0.1, None, float("nan")):
                with self.subTest(roi=roi, score=score):
                    screen[roi][0]["score"] = score
                    self.assertFalse(detail.run(self.ctx, self.argv).success)
            screen[roi][0]["score"] = 0.99
        for score in (0.1, 0.99):
            screen[title][1] = {"text": "调查报告7", "score": score}
            self.assertFalse(detail.run(self.ctx, self.argv).success)
        stubs["tap_point"].assert_not_called()
        stubs["open_activity_hub"].assert_not_called()
        self.assertTrue(all(call.kwargs.get("include_score") for call in stubs["ocr_roi"].call_args_list))

    def test_fixed_stage_checks_repeat_switch_again_before_entering_or_finishing(self):
        screen, stubs = self.stage_replay()
        self.assertTrue(stage.EventStageFarmNavigateAction().run(self.ctx, self.argv).success)
        state = stage._stage_state(self.ctx, self.argv)
        finish = self.mocks.enter_context(patch.object(stage, "_finish_to_lobby", return_value=True))
        before = np.zeros((720, 1280, 3), np.uint8)
        before[652:678, 1106:1134] = 255
        off = np.zeros_like(before)
        stubs["safe_screencap"].return_value = before
        self.assertFalse(stage.EventStageFarmDetailStepAction().run(self.ctx, self.argv).success)
        stubs["tap_point"].assert_not_called()
        split = [
            {"text": "自动战斗", "box": [966, 653, 83, 24]},
            {"text": "开始战斗", "box": [1040, 682, 82, 27]},
            {"text": "2秒后", "box": [980, 682, 57, 27]},
        ]
        screen[stage.STAGE_AUTO_TEXT_ROI] = split
        stubs["safe_screencap"].return_value = off
        self.assertFalse(stage.EventStageFarmDetailStepAction().run(self.ctx, self.argv).success)
        self.assertEqual(stubs["tap_point"].call_count, 1)
        self.assertIn("TurnOffAuto", stubs["tap_point"].call_args.args[1])
        stubs["tap_point"].reset_mock()
        split[2]["score"] = 0.1
        self.assertFalse(stage.EventStageFarmDetailStepAction().run(self.ctx, self.argv).success)
        stubs["tap_point"].assert_not_called()
        for done in (0, 2):
            for frame, label, expected in (
                (before, "自动战斗", False), (off, "2秒后开始", False),
                (off, "", False), (None, "自动战斗", False), (off, "自动战斗", True),
            ):
                with self.subTest(done=done, label=label, expected=expected):
                    state["completed_runs"] = done
                    finish.reset_mock()
                    stubs["tap_point"].reset_mock()
                    def capture(_ctx):
                        tapped = stubs["tap_point"].called
                        screen[stage.STAGE_AUTO_TEXT_ROI] = [{"text": label if tapped else "自动战斗"}]
                        return frame if tapped else before
                    stubs["safe_screencap"].side_effect = capture
                    result = stage.EventStageFarmDetailStepAction().run(self.ctx, self.argv)
                    self.assertEqual(result.success, expected)
                    self.assertEqual(stubs["tap_point"].call_count, 1 + int(expected and not done))
                    self.assertEqual(finish.called, expected and bool(done))

    def test_current_stage_survives_list_and_reentry_without_using_hidden_default(self):
        screen, stubs = self.stage_replay()
        start = stage.EventStageFarmNavigateAction()
        detail = stage.EventStageFarmDetailStepAction()
        ready = stage.EventStageFarmDetailReadyRecognition()
        select = stage.EventStageFarmSelectStageFromListAction()
        self.assertTrue(start.run(self.ctx, self.argv).success)
        self.assertIsNotNone(ready.analyze(self.ctx, self.argv))
        self.assertTrue(detail.run(self.ctx, self.argv).success)
        self.assertTrue(stage.EventStageFarmSettleNextAction().run(self.ctx, self.argv).success)
        titles = screen.pop(stage.STAGE_DETAIL_TITLE_ROI)
        buttons = screen.pop(stage.STAGE_ENTER_BTN_ROI)
        cards = [{"text": "调查报告7", "box": [549, 476, 115, 32]},
                 {"text": "调查报告6", "box": [124, 393, 113, 27]}]
        screen[(20, 20, 1240, 560)] = screen[(0, 80, 1280, 560)] = cards
        for action in (select, start):
            stubs["tap_point"].reset_mock()
            self.assertTrue(action.run(self.ctx, self.argv).success)
            self.assertEqual(stubs["tap_point"].call_count, 1)
            self.assertEqual(stubs["tap_point"].call_args.args[-1], (180, 351))
        # A wrong detail can appear after selecting, or between recognition and action.
        screen[stage.STAGE_DETAIL_TITLE_ROI] = titles
        screen[stage.STAGE_ENTER_BTN_ROI] = buttons
        self.assertIsNotNone(ready.analyze(self.ctx, self.argv))
        stubs["tap_point"].reset_mock()
        screen[stage.STAGE_DETAIL_TITLE_ROI] = [{"text": "调查报告7"}]
        self.assertFalse(detail.run(self.ctx, self.argv).success)
        self.assertIsNone(ready.analyze(self.ctx, self.argv))
        self.assertFalse(start.run(self.ctx, self.argv).success)
        stubs["tap_point"].assert_not_called()
        screen[stage.STAGE_DETAIL_TITLE_ROI] = titles
        self.assertTrue(detail.run(self.ctx, self.argv).success)
        self.assertEqual(stage._stage_state(self.ctx, self.argv)["completed_runs"], 1)

    def test_current_stage_requires_title_and_button_before_any_input(self):
        screen, stubs = self.stage_replay()
        for roi in (stage.STAGE_DETAIL_TITLE_ROI, stage.STAGE_ENTER_BTN_ROI):
            saved = screen.pop(roi)
            self.assertFalse(stage.EventStageFarmNavigateAction().run(self.ctx, self.argv).success)
            self.assertFalse(stage.EventStageFarmSelectStageFromListAction().run(self.ctx, self.argv).success)
            self.assertFalse(stage.EventStageFarmDetailStepAction().run(self.ctx, self.argv).success)
            screen[roi] = saved
        stubs["tap_point"].assert_not_called()
        stubs["swipe_points"].assert_not_called()
        stubs["open_activity_hub"].assert_not_called()

    def test_stage_restart_and_repeated_settlement_keep_fixed_count(self):
        self.stage_replay()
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
        coop._task_state(self.ctx, self.argv)["prepared"] = 5
        self.assertTrue(coop.CoopAssaultStartBattleAction().run(self.ctx, self.argv))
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
        stubs["ocr_roi"].side_effect = lambda _ctx, _img, _name, roi: (
            [{"text": "07"}] if roi == story.FROSTING_LAST_NUMBER_ROI else labels
        )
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

    @staticmethod
    def _local_expulsion_rows(_context, _image, _tag, roi, **_kwargs):
        if roi == security.SECURITY_TITLE_ROI:
            return [{"text": "铁安局"}]
        if roi == security.SECURITY_TABS_ROI:
            return [{"text": "100%", "box": [750, 630, 55, 28]}]
        return []

    def test_local_all_100_completes_only_after_two_readable_pages(self):
        self.argv.custom_action_param={"stop_when_all_complete": True}
        stubs=self.stub(security, safe_screencap=object(), _ocr_roi=[{"text":"100%","box":[750,630,55,28]}],
                        _swipe_points=False, sleep_with_stop=True)
        action=security.SecurityAgencySwitchTabAction()
        self.assertFalse(action.run(self.ctx,self.argv))
        # A percentage alone does not establish that we are on the local page.
        stubs["_swipe_points"].assert_not_called()
        stubs["_ocr_roi"].side_effect = self._local_expulsion_rows
        self.assertFalse(action.run(self.ctx, self.argv))
        stubs["_swipe_points"].assert_called_once()
        stubs["_swipe_points"].return_value=True
        self.assertTrue(action.run(self.ctx,self.argv))
        check=security.SecurityAgencyExpulsionCompleteRecognition()
        self.assertIsNotNone(check.analyze(self.ctx,self.argv))
        self.assertIsNone(check.analyze(self.ctx,self.argv))

    def test_cancelled_expulsion_results_expire_without_consuming_recent_receipts(self):
        self.mocks.enter_context(patch.object(security, "_ALL_100_VERIFIED_TASKS", set()))
        self.mocks.enter_context(patch.object(security, "_EXPULSION_COMPLETE_TASKS", {}))
        self.mocks.enter_context(patch.object(security, "_BOUNTY_STATE_BY_TASK", {}))
        self.mocks.enter_context(patch.object(security, "_EXCLUDED_CITIES_BY_TASK", {}))
        self.mocks.enter_context(patch("builtins.print"))
        self.argv.custom_action_param = {"stop_when_all_complete": True}
        stubs = self.stub(security, safe_screencap=object(), _ocr_roi=[], _swipe_points=True, sleep_with_stop=True)
        stubs["_ocr_roi"].side_effect = self._local_expulsion_rows
        action = security.SecurityAgencySwitchTabAction()
        check = security.SecurityAgencyExpulsionCompleteRecognition()
        # Simulate cancellation between recording the receipt and consuming it.
        for task_id in range(1, 70):
            self.argv.task_detail.task_id = task_id
            self.assertTrue(action.run(self.ctx, self.argv))
        self.assertEqual(len(security._EXPULSION_COMPLETE_TASKS), 64)
        for task_id in (1, 5, 70):
            self.argv.task_detail.task_id = task_id
            self.assertIsNone(check.analyze(self.ctx, self.argv))
        for task_id in (6, 69):
            self.argv.task_detail.task_id = task_id
            self.assertIsNotNone(check.analyze(self.ctx, self.argv))
            self.assertIsNone(check.analyze(self.ctx, self.argv))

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

    def test_bounty_recovery_failure_requires_exhaustion_and_daily_mode(self):
        # Exercise the real on_error branch so an unrelated recovery failure cannot
        # be converted to success merely by returning to the lobby.
        import numpy as np
        from maa.controller import CustomController
        from maa.resource import Resource
        from maa.tasker import Tasker
        with offline_agent_import():
            from agent.battle_autoplay_action import CombatTaskFailedAction

        class OfflineController(CustomController):
            def connect(self):
                return True

            def request_uuid(self):
                return "offline-bounty-clarity"

            def screencap(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)

        controller = OfflineController()
        self.assertTrue(controller.post_connection().wait().succeeded)
        resource = Resource()
        self.assertTrue(resource.post_bundle(PIPE.parent).wait().succeeded)
        for name, action in (
            ("clarity_recovery_action", clarity.ClarityRecoveryAction()),
            ("security_agency_bounty_clarity_finish", security.SecurityAgencyBountyClarityFinishAction()),
            ("combat_task_failed", CombatTaskFailedAction()),
        ):
            self.assertTrue(resource.register_custom_action(name, action))
        for name, recognition in (
            ("security_agency_daily_bounty_mode", security.SecurityAgencyDailyBountyModeRecognition()),
            ("clarity_recovery_exhausted", clarity.ClarityRecoveryExhausted()),
        ):
            self.assertTrue(resource.register_custom_recognition(name, recognition))
        tasker = Tasker()
        self.assertTrue(tasker.bind(resource, controller))
        self.mocks.enter_context(patch.object(clarity, "_EXHAUSTED_TASKS", set()))
        self.mocks.enter_context(patch.object(clarity, "_PENDING_RECOVERY_TASKS", set()))
        self.mocks.enter_context(patch.object(clarity, "_CLARITY_USED_BY_TASK", {}))
        self.mocks.enter_context(patch.object(security, "_BOUNTY_STATE_BY_TASK", {}))
        recovery = self.stub(clarity, ocr_roi=[], safe_screencap=object(), sleep_with_stop=True, tap_point=True)
        finish = self.stub(security, safe_screencap=object(), _ocr_roi=[], return_to_lobby=True)
        picker = [{"text": "请选择恢复方式", "box": [350, 350, 100, 24]}]
        empty = picker + [{"text": "0", "box": [655, 617, 32, 24]}]
        available = picker + [{"text": "1", "box": [655, 617, 32, 24]}]
        popup = [{"text": "使用仙人掌能量跳糖", "box": [510, 220, 100, 24]},
                 {"text": "确认", "box": [760, 460, 100, 24]}]
        for mode, frames, expected, taps in (
            ("daily_bounty", [empty], True, 0),
            ("daily_bounty", [picker + [dict(empty[-1], score=0.10)]] * 4, False, 0),
            ("daily_bounty", [picker] * 4, False, 0),
            ("daily_bounty", [available, popup, []], False, 2),
            ("remote_expulsion", [empty], False, 0),
        ):
            with self.subTest(mode=mode, frames=frames):
                finish["return_to_lobby"].reset_mock()
                recovery["tap_point"].reset_mock()
                recovery["ocr_roi"].side_effect = frames
                job = tasker.post_task("SecurityAgencyClarityRecovery", {
                    "SecurityAgencyClarityRecovery": {"recognition": "DirectHit", "enabled": True,
                                                      "custom_action_param": {"candy_use_limit": 1}},
                    "SecurityAgencyOptUseMedicine": {"attach": {"use_medicine": True}},
                    "SecurityAgencyOptRunMode": {"attach": {"run_mode": mode}},
                }).wait()
                self.assertEqual(job.succeeded, expected)
                self.assertEqual(job.get().nodes[-1].name,
                                 "SecurityAgencyComplete" if expected else "SecurityAgencyClarityStopWithAlert")
                self.assertEqual(recovery["tap_point"].call_count, taps)
                self.assertEqual(finish["return_to_lobby"].call_count, int(expected))
