from __future__ import annotations

import copy
import json
import types
import unittest
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from unittest.mock import Mock, patch

from tests.test_trade_runtime_fix import trade
from maa_resonance.logic import manual_trade


ROOT = Path(__file__).resolve().parents[1]


class AccountIdentityRegressionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.state = trade._manual_two_city_defaults()
        self.state.update(
            result={"uid": "11111111", "account_config": "11111111.json"},
            manual_params={"uid": "", "start_city": "修格里城", "target_city": "7号自由港"},
            auto_route_params={"uid": ""},
        )
        self.stack.enter_context(patch.object(trade, "_MANUAL_TWO_CITY_STATE", self.state))
        self.stack.enter_context(patch.object(trade, "_PROFILE_UID", "11111111"))
        self.stack.enter_context(patch.object(trade, "_append_user_log"))
        self.stack.enter_context(patch.object(trade, "_json_payload"))
        self.save_profile = self.stack.enter_context(patch.object(trade, "_save_profile_result"))
        self.argv = types.SimpleNamespace(custom_action_param={"source": "main_map"})

    def account(self, uid: str = "22222222") -> dict:
        return {
            "uid": uid,
            "trade": {"city_unlock_probe": {city: {"status": "available"} for city in trade.CITY_UNLOCK_TARGETS}},
            "account_profile_read": {
                "last_smart_scan_date": date.today().isoformat(),
                "role_catalog_fingerprint": trade._role_catalog_fingerprint(),
            },
        }

    def test_startup_planners_do_not_choose_the_latest_account_without_uid(self) -> None:
        for calculate, params in (
            (manual_trade.calculate_auto_two_city_trade, {}),
            (manual_trade.calculate_manual_two_city_trade, {"start_city": "修格里城", "target_city": "7号自由港"}),
        ):
            with self.subTest(calculate=calculate.__name__), patch.object(
                manual_trade, "find_account_config", side_effect=AssertionError("must not load latest account")
            ) as find, patch.object(manual_trade, "build_default_account_config", return_value={}) as default, patch.object(
                manual_trade, "load_trade_market_data", side_effect=RuntimeError("market boundary")
            ):
                with self.assertRaisesRegex(RuntimeError, "market boundary"):
                    calculate(**params, uid="", require_uid=True, allow_default_account=True)
                find.assert_not_called()
                default.assert_called_once_with("")

    def test_same_day_account_switch_confirms_uid_before_using_smart_cache(self) -> None:
        with patch.object(trade, "_manual_two_city_smart_scan_status") as scan:
            self.assertTrue(trade.ManualTwoCityBusinessAccountProfileWarmupStartAction().run(None, self.argv))
            scan.assert_not_called()
        self.assertTrue(self.state["account_identity_pending"])
        account = self.account()
        with patch.object(trade, "_load_account_config", return_value=account) as load:
            self.assertTrue(trade._manual_two_city_confirm_account_identity(["UID:22222222"]))
            load.assert_called_once_with("22222222")
        self.assertEqual(self.state["result"]["uid"], "22222222")
        self.assertEqual(self.state["manual_params"]["uid"], "22222222")
        self.assertEqual(self.state["auto_route_params"]["uid"], "22222222")
        with patch.object(
            trade, "_manual_two_city_known_account_context", return_value=(Path("22222222.json"), account, "22222222", True)
        ), patch.object(trade, "_manual_two_city_recalculate_after_account_profile", return_value=True) as recalculate:
            self.assertFalse(trade.ManualTwoCityBusinessAccountProfileWarmupStartAction().run(None, self.argv))
            recalculate.assert_called_once_with()
        self.assertTrue(self.state["account_profile_warmup_done"])
        self.save_profile.assert_not_called()

    def test_uid_failure_clears_old_identity_and_stops_without_writing(self) -> None:
        self.assertFalse(trade._manual_two_city_confirm_account_identity(["主界面"]))
        self.assertEqual(trade._PROFILE_UID, "")
        self.assertTrue(self.state["account_identity_failed"])
        self.assertFalse(self.state["account_identity_confirmed"])
        self.assertEqual(self.state["terminal_status"], trade.MANUAL_TWO_CITY_TERMINAL_FAILED)
        self.assertFalse(trade._record_profile_uid([])["ok"])
        self.save_profile.assert_not_called()

    def test_main_map_ocr_binds_and_saves_uid_without_adjacent_level(self) -> None:
        entries = [
            {"box": [124, 705, 69, 10], "text": "UID:8822020153"},
            {"box": [150, 686, 21, 10], "text": "079"},
            {"box": [202, 681, 124, 20], "text": "资产14604739"},
        ]
        argv = types.SimpleNamespace(reco_detail={"all": entries, "filtered": entries, "best": entries[0]})
        with patch.object(trade, "_load_account_config", return_value=self.account("8822020153")) as load:
            self.assertTrue(trade.ManualTwoCityBusinessAccountIdentityReadAction().run(None, argv))
        load.assert_called_once_with("8822020153")
        self.assertEqual(self.state["account_identity_uid"], "8822020153")
        self.assertEqual(self.state["manual_params"]["uid"], "8822020153")
        self.assertEqual(self.state["auto_route_params"]["uid"], "8822020153")
        self.assertTrue(trade.ProfileUidReadAction().run(None, argv))
        self.save_profile.assert_called_once()
        self.assertEqual(self.save_profile.call_args.args[0]["uid"], "8822020153")

    def test_ambiguous_uid_stops_before_loading_or_writing_account(self) -> None:
        with patch.object(trade, "_load_account_config") as load:
            self.assertFalse(trade._manual_two_city_confirm_account_identity(["UID:11111111", "UID:22222222"]))
        load.assert_not_called()
        self.assertTrue(self.state["account_identity_failed"])
        self.assertEqual(self.state["terminal_status"], trade.MANUAL_TWO_CITY_TERMINAL_FAILED)
        self.save_profile.assert_not_called()

    def test_profile_uid_reread_must_match_the_confirmed_account(self) -> None:
        for texts in (["UID:33333333"], []):
            with self.subTest(texts=texts):
                self.state.update(account_identity_confirmed=True, account_identity_uid="22222222")
                trade._PROFILE_UID = "22222222"
                self.assertFalse(trade._record_profile_uid(texts)["ok"])
                self.assertEqual(trade._PROFILE_UID, "")
                self.assertTrue(self.state["account_identity_failed"])
                self.assertEqual(self.state["terminal_status"], trade.MANUAL_TWO_CITY_TERMINAL_FAILED)
        self.save_profile.assert_not_called()

    def test_none_mode_still_confirms_uid_but_skips_profile_scan(self) -> None:
        self.state["account_profile_read_mode"] = trade.MANUAL_TWO_CITY_ACCOUNT_READ_NONE
        with patch.object(trade, "_manual_two_city_recalculate_after_account_profile") as recalculate:
            self.assertTrue(trade.ManualTwoCityBusinessAccountProfileWarmupStartAction().run(None, self.argv))
            recalculate.assert_not_called()
        with patch.object(trade, "_load_account_config", return_value={}):
            self.assertTrue(trade._manual_two_city_confirm_account_identity(["UID:22222222"]))
        with patch.object(trade, "_manual_two_city_recalculate_after_account_profile", return_value=True) as recalculate:
            self.assertFalse(trade.ManualTwoCityBusinessAccountProfileWarmupStartAction().run(None, self.argv))
            recalculate.assert_called_once_with(allow_default_account=True)
        self.assertTrue(self.state["account_profile_warmup_done"])
        self.assertFalse(self.state.get("account_profile_warmup_pending", False))

    def test_cache_for_another_uid_never_allows_fast_path(self) -> None:
        self.state.update(account_identity_confirmed=True, account_identity_uid="22222222")
        with patch.object(
            trade, "_manual_two_city_known_account_context",
            return_value=(Path("11111111.json"), self.account("11111111"), "11111111", True),
        ):
            status = trade._manual_two_city_smart_scan_status(self.state, trade.MANUAL_TWO_CITY_SMART_SCAN_DAILY)
        self.assertTrue(status["due"])
        self.assertEqual(status["reason"], "account_identity_mismatch")

    def test_stale_result_account_path_is_not_written_after_identity_switch(self) -> None:
        self.state.update(account_identity_confirmed=True, account_identity_uid="22222222")
        with patch.object(Path, "read_text", return_value=json.dumps(self.account("11111111"))), patch.object(
            trade, "_load_account_config", return_value=self.account()
        ) as load, patch.object(trade, "_manual_two_city_persist_account_product_status_defaults", side_effect=lambda path, account: account) as persist:
            path, account = trade._manual_two_city_load_account_config_for_result(self.state["result"])
        load.assert_called_once_with("22222222")
        self.assertEqual(path.stem, "22222222")
        self.assertEqual(account["uid"], "22222222")
        self.assertEqual(persist.call_count, 1)
        self.assertEqual(persist.call_args.args[0].stem, "22222222")

    def test_replan_after_completed_transfer_uses_current_city(self) -> None:
        new_result = {
            "uid": "22222222", "start_city": "修格里城", "target_city": "7号自由港",
            "summary": {"legs": [
                {"buy_city": "修格里城", "sell_city": "7号自由港"},
                {"buy_city": "7号自由港", "sell_city": "修格里城"},
            ]},
        }
        self.state.update(
            auto_route_enabled=True, current_city="修格里城", initial_transfer_source_city="云岫桥基地",
            initial_transfer_done=True, initial_transfer_in_progress=False, result=copy.deepcopy(new_result),
        )
        with patch.object(trade, "calculate_auto_two_city_trade", return_value=new_result), patch.object(
            trade, "_manual_two_city_choose_initial_transfer_destination"
        ) as transfer, patch.object(trade, "save_manual_two_city_result", return_value=Path("unused.json")):
            result = trade._manual_two_city_replan_after_unavailable_destination("岚心城")
        self.assertTrue(result["ok"])
        self.assertEqual(result["current_city"], "修格里城")
        self.assertEqual(result["next_destination"], "7号自由港")
        self.assertFalse(self.state["initial_transfer_in_progress"])
        transfer.assert_not_called()

    def test_visit_region_is_available_without_distance_ocr(self) -> None:
        self.assertEqual(trade.classify_city_unlock_probe(["访问地区"]), "available")
        self.assertEqual(trade.classify_city_unlock_probe(["访问地区", "声望10级"]), "available")
        self.assertEqual(trade.classify_city_unlock_probe(["访问地区", "驭照等级60级开放"]), "unavailable")

    def test_uid_failure_pipeline_has_no_trade_continuation(self) -> None:
        pipeline = json.loads((ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json").read_text(encoding="utf-8"))
        self.assertEqual(pipeline["ManualTwoCityBusinessAccountIdentityRead"]["on_error"], "ManualTwoCityBusinessAccountIdentityReadFailed")
        self.assertEqual(pipeline["ManualTwoCityBusinessAccountIdentityReadFailed"]["next"], "RunManualTwoCityBusinessDone")
        read_start = pipeline[pipeline["ManualTwoCityBusinessAccountIdentityMainMapReady"]["next"]]
        self.assertEqual(read_start["recognition"], "DirectHit")
        self.assertEqual(read_start["next"], "ManualTwoCityBusinessAccountIdentityRead")
        self.assertEqual(read_start["on_error"], "ManualTwoCityBusinessAccountIdentityReadFailed")
        for task_name in ("AutoTwoCityBusiness", "ManualTwoCityBusiness"):
            task = json.loads((ROOT / f"assets/resource/tasks/{task_name}.json").read_text(encoding="utf-8"))
            overrides = task["task"][0]["pipeline_override"]
            self.assertEqual(overrides["AccountProfileReadStart"]["on_error"], "ManualTwoCityBusinessAccountIdentityReadFailed")
            self.assertEqual(overrides["AccountProfileUidRead"]["on_error"], "ManualTwoCityBusinessAccountIdentityReadFailed")
        for name in ("ManualTwoCityBusinessAccountProfileWarmupStart", "ManualTwoCityBusinessAccountProfileWarmupStartFromMainMap"):
            self.assertEqual(pipeline[name]["next"], "ManualTwoCityBusinessAccountIdentityDispatch")
            self.assertEqual(pipeline[name]["on_error"][0], "ManualTwoCityBusinessAccountIdentityFailedStop")

    def test_empty_main_map_ocr_dispatches_drawer_for_both_uid_actions(self) -> None:
        from unittest.mock import Mock

        argv = types.SimpleNamespace(reco_detail=None)
        image = object()
        for action, prefix in ((trade.ManualTwoCityBusinessAccountIdentityReadAction, "TradeUidDrawer"),
                               (trade.ProfileUidReadAction, "ProfileUidDrawer")):
            for uid in ("", "1234567890"):
                self.state["account_identity_confirmed"] = False
                ctx = types.SimpleNamespace(run_recognition=Mock(return_value=None))
                with (self.subTest(action=action, drawer_ok=bool(uid)),
                      patch.object(trade, "_raw_screencap", return_value=image),
                      patch.object(trade, "_read_uid_via_avatar_drawer", return_value=uid) as drawer,
                      patch.object(trade, "_load_account_config", return_value={})):
                    self.assertEqual(action().run(ctx, argv), bool(uid))
                    ctx.run_recognition.assert_called_once_with("AccountProfileMainMapUidOcr", image)
                    drawer.assert_called_once_with(ctx, prefix)
                    if not uid:
                        self.save_profile.assert_not_called()
                        if prefix == "TradeUidDrawer":
                            self.assertTrue(self.state["account_identity_failed"])
                    self.save_profile.reset_mock()

    def test_garbled_prefix_and_cached_second_number_require_drawer_for_both_actions(self) -> None:
        ctx = types.SimpleNamespace(tasker=types.SimpleNamespace(stopping=False))
        for label in ("0：", "UD:"):
            entries = [{"text": label + "1234567890", "score": 0.99},
                       {"text": "9876543210", "score": 0.99}]
            argv = types.SimpleNamespace(reco_detail={"all": entries, "filtered": entries, "best": entries[0]})
            for action in (trade.ManualTwoCityBusinessAccountIdentityReadAction, trade.ProfileUidReadAction):
                for confirmed in ("1234567890", ""):
                    self.state.update(account_identity_confirmed=False, account_identity_uid="")
                    self.save_profile.reset_mock()
                    with (self.subTest(label=label, action=action, confirmed=bool(confirmed)),
                          patch.object(trade, "_load_account_config", side_effect=lambda uid: self.account(uid)) as load,
                          patch.object(trade, "_read_uid_via_avatar_drawer", return_value=confirmed) as drawer):
                        self.assertEqual(action().run(ctx, argv), bool(confirmed))
                        drawer.assert_called_once()
                        self.assertNotIn(("9876543210",), [call.args for call in load.call_args_list])
                        if not confirmed:
                            self.save_profile.assert_not_called()

    def test_dash_label_is_only_a_cross_check_and_cannot_override_switch(self) -> None:
        sample = json.loads((ROOT / "tests/fixtures/numeric_ocr/account_uid.json").read_text(encoding="utf-8"))
        lobby = sample["lobby"]
        uid = lobby[1]["text"]
        ctx = types.SimpleNamespace(tasker=types.SimpleNamespace(stopping=False))
        argv = types.SimpleNamespace(reco_detail={"all": lobby, "filtered": lobby, "best": lobby[0]})
        for drawer_uid in ("", "9999999999", uid):
            with (self.subTest(drawer=drawer_uid),
                  patch.object(trade, "_load_account_config", side_effect=self.account) as load,
                  patch.object(trade, "_read_uid_via_avatar_drawer", return_value=drawer_uid) as drawer):
                ok = trade.ManualTwoCityBusinessAccountIdentityReadAction().run(ctx, argv)
                drawer.assert_called_once()
                self.assertEqual(ok, drawer_uid == uid)
                if ok:
                    load.assert_called_once_with(uid)
                else:
                    load.assert_not_called()
                    self.assertFalse(self.state["account_identity_confirmed"])
                    self.assertEqual(trade._PROFILE_UID, "")
                    self.save_profile.assert_not_called()

    def test_lobby_hint_and_weak_drawer_tail_use_only_this_run_before_binding(self) -> None:
        sample = json.loads((ROOT / "tests/fixtures/numeric_ocr/account_uid.json").read_text(encoding="utf-8"))
        uid = sample["lobby"][1]["text"]
        raw = sample["drawer"]
        line = sample["replays"][0]["line"]
        # Simulate only the frame capture and OCR responses, leaving both parsers in the path.
        responses = [
            types.SimpleNamespace(all_results=sample["lobby"][::-1]),
            types.SimpleNamespace(all_results=raw, filtered_results=raw[:2]),
            types.SimpleNamespace(hit=True, all_results=[line], filtered_results=[line]),
        ]
        ctx = types.SimpleNamespace(tasker=types.SimpleNamespace(stopping=False), run_recognition=Mock(side_effect=responses))
        with (patch.object(trade, "_raw_screencap", return_value=object()),
              patch("agent.utils.lobby_nav.open_drawer", return_value=(object(), [])),
              patch("agent.utils.lobby_nav.return_to_lobby", return_value=True) as restore,
              patch.object(trade, "_load_account_config", side_effect=self.account) as load):
            self.assertTrue(trade.ManualTwoCityBusinessAccountIdentityReadAction().run(ctx, self.argv))
            self.assertEqual([call.args[0] for call in ctx.run_recognition.call_args_list],
                             ["AccountProfileMainMapUidOcr", "TradeUidDrawerUid", "TradeUidDrawerUidLine"])
            restore.assert_called_once()
            load.assert_called_once_with(uid)
            self.assertEqual(self.state["account_identity_uid"], uid)

    def test_confident_main_and_drawer_conflict_cannot_select_another_account(self) -> None:
        ctx = types.SimpleNamespace(tasker=types.SimpleNamespace(stopping=False))
        entry = {"text": "UID:22222222", "score": .99, "box": [123, 706, 74, 9]}
        argv = types.SimpleNamespace(reco_detail={"all": [entry], "filtered": [entry], "best": entry})
        with (patch.object(trade, "_load_account_config", return_value={}) as load,
              patch.object(trade, "_read_uid_via_avatar_drawer", return_value="33333333")):
            self.assertFalse(trade.ManualTwoCityBusinessAccountIdentityReadAction().run(ctx, argv))
            self.assertTrue(self.state["account_identity_failed"])
            self.assertNotIn(("33333333",), [call.args for call in load.call_args_list])
            self.save_profile.assert_not_called()

    def test_other_digits_cannot_downgrade_a_confident_main_uid(self) -> None:
        ctx = types.SimpleNamespace(tasker=types.SimpleNamespace(stopping=False))
        main = {"text": "UID:2222222222", "score": .99, "box": [123, 706, 74, 9]}
        weak = {"text": "444444", "score": .18, "box": [203, 706, 42, 9]}
        second = dict(main, text="UID:3333333333")
        for other in (weak, second):
            filtered = [main] if other == weak else [main, other]
            argv = types.SimpleNamespace(reco_detail={"all": [main, other], "filtered": filtered, "best": main})
            with (self.subTest(other=other),
                  patch.object(trade, "_load_account_config", return_value={}) as load,
                  patch.object(trade, "_read_uid_via_avatar_drawer", return_value="3333333333")):
                self.assertFalse(trade.ManualTwoCityBusinessAccountIdentityReadAction().run(ctx, argv))
                self.assertTrue(self.state["account_identity_failed"])
                self.assertEqual(trade._PROFILE_UID, "")
                self.assertNotIn(("3333333333",), [call.args for call in load.call_args_list])
                self.save_profile.assert_not_called()

    def test_clean_mumu_map_stays_fast_but_unscored_map_cannot_use_an_account_cache(self) -> None:
        sample = json.loads((ROOT / "tests/fixtures/numeric_ocr/account_uid.json").read_text(encoding="utf-8"))
        ctx = types.SimpleNamespace(tasker=types.SimpleNamespace(stopping=False))
        main = sample["mumu_lobby"][0]
        uid = sample["mumu_drawer"][1]["text"]
        for score in (main["score"], None, float("nan"), float("inf"), 1.1, True, "invalid"):
            valid = score == main["score"]
            entry = dict(main, score=score)
            argv = types.SimpleNamespace(reco_detail={"all": [entry], "filtered": [entry], "best": entry})
            with (self.subTest(score=score),
                  patch.object(trade, "_load_account_config", return_value=self.account(uid)),
                  patch.object(trade, "_read_uid_via_avatar_drawer", return_value="") as drawer):
                self.assertEqual(trade.ManualTwoCityBusinessAccountIdentityReadAction().run(ctx, argv), valid)
                self.assertEqual(drawer.call_count, int(not valid))
                self.assertEqual(trade._PROFILE_UID, uid if valid else "")
                self.save_profile.assert_not_called()

    def test_required_drawer_failure_rejects_even_a_well_formed_uid(self) -> None:
        ctx = types.SimpleNamespace(tasker=types.SimpleNamespace(stopping=False))
        uid = "8020083699"
        for score, local_account in ((0.6, self.account(uid)), (0.99, {})):
            entry = {"text": f"UID:{uid}", "score": score, "box": [123, 706, 74, 9]}
            argv = types.SimpleNamespace(reco_detail={"all": [entry], "filtered": [entry], "best": entry})
            with (
                self.subTest(score=score),
                patch.object(trade, "_read_uid_via_avatar_drawer", return_value="") as drawer,
                patch.object(trade, "_load_account_config", return_value=local_account),
            ):
                self.assertFalse(trade.ManualTwoCityBusinessAccountIdentityReadAction().run(ctx, argv))
                self.assertTrue(self.state["account_identity_failed"])
                self.assertFalse(self.state["account_identity_confirmed"])
                self.assertFalse(trade.ProfileUidReadAction().run(ctx, argv))
                self.assertEqual(drawer.call_count, 2)
                self.save_profile.assert_not_called()

    def test_drawer_uid_requires_return_to_lobby_before_use(self) -> None:
        uid = "8820083699"
        for stopping, restored, expected in ((False, True, uid), (False, False, ""), (True, True, "")):
            ctx = types.SimpleNamespace(tasker=types.SimpleNamespace(stopping=stopping))
            with (
                self.subTest(stopping=stopping, restored=restored),
                patch("agent.utils.lobby_nav.open_drawer", return_value=(object(), [])),
                patch("agent.utils.mall_nav.read_drawer_uid", return_value=uid),
                patch("agent.utils.lobby_nav.return_to_lobby", return_value=restored) as restore,
            ):
                self.assertEqual(trade._read_uid_via_avatar_drawer(ctx, "ProfileUidDrawer"), expected)
                if stopping:
                    restore.assert_not_called()
                else:
                    restore.assert_called_once_with(ctx, "ProfileUidDrawerBackLobby", max_steps=4)

    def test_emulator_blurry_uid_falls_back_to_avatar_drawer(self) -> None:
        fake_ctx = types.SimpleNamespace(tasker=types.SimpleNamespace(stopping=False))

        # A. 模拟器主界面小字读成 UD:8020083699 -> 自动进头像抽屉核验为 8820083699
        blurry_entries = [{"box": [123, 706, 74, 9], "score": 0.905623, "text": "UD:8020083699"}]
        blurry_argv = types.SimpleNamespace(reco_detail={"all": blurry_entries, "filtered": blurry_entries, "best": blurry_entries[0]})
        with (
            patch.object(trade, "_read_uid_via_avatar_drawer", return_value="8820083699") as drawer,
            patch.object(trade, "_load_account_config", return_value=self.account("8820083699")) as load,
        ):
            self.assertTrue(trade.ManualTwoCityBusinessAccountIdentityReadAction().run(fake_ctx, blurry_argv))
        drawer.assert_called_once_with(fake_ctx, "TradeUidDrawer")
        load.assert_called_once_with("8820083699")
        self.assertEqual(self.state["account_identity_uid"], "8820083699")
        self.assertTrue(self.state["account_identity_confirmed"])

        # B. 即使前缀恰好认成 UID: 且本地误存了错号 8020083699，低置信度仍触发抽屉纠偏
        self.state["account_identity_confirmed"] = False
        self.state["account_identity_uid"] = ""
        low_score_entries = [{"box": [123, 706, 74, 9], "score": 0.908, "text": "UID:8020083699"}]
        low_score_argv = types.SimpleNamespace(reco_detail={"all": low_score_entries, "filtered": low_score_entries, "best": low_score_entries[0]})
        with (
            patch.object(trade, "_read_uid_via_avatar_drawer", return_value="8820083699") as drawer_b,
            patch.object(trade, "_load_account_config", side_effect=lambda u: self.account(u)),
        ):
            self.assertTrue(trade.ManualTwoCityBusinessAccountIdentityReadAction().run(fake_ctx, low_score_argv))
        drawer_b.assert_called_once_with(fake_ctx, "TradeUidDrawer")
        self.assertEqual(self.state["account_identity_uid"], "8820083699")

        # C. PC 端高置信度且本地已有配置 -> 不触发头像抽屉，保持零额外点击快读
        pc_entries = [
            {"box": [125, 706, 24, 7], "score": 0.657, "text": "WID:"},
            {"box": [145, 706, 49, 7], "score": 0.988, "text": "8820083699"},
        ]
        pc_argv = types.SimpleNamespace(reco_detail={"all": pc_entries, "filtered": pc_entries, "best": pc_entries[0]})
        with (
            patch.object(trade, "_read_uid_via_avatar_drawer") as drawer_c,
            patch.object(trade, "_load_account_config", return_value=self.account("8820083699")),
        ):
            self.assertTrue(trade.ManualTwoCityBusinessAccountIdentityReadAction().run(fake_ctx, pc_argv))
        drawer_c.assert_not_called()

        # D. ProfileUidReadAction 在已确认 8820083699 后若遇到主界面糊字，同样通过抽屉确认并保存正确账号
        with (
            patch.object(trade, "_read_uid_via_avatar_drawer", return_value="8820083699") as drawer_d,
            patch.object(trade, "_load_account_config", return_value=self.account("8820083699")),
        ):
            self.assertTrue(trade.ProfileUidReadAction().run(fake_ctx, blurry_argv))
        drawer_d.assert_called_once_with(fake_ctx, "ProfileUidDrawer")
        self.assertEqual(self.save_profile.call_args.args[0]["uid"], "8820083699")

        # E. 若抽屉同样读取失败，安全中止且不写入配置
        self.state["account_identity_confirmed"] = False
        self.save_profile.reset_mock()
        with patch.object(trade, "_read_uid_via_avatar_drawer", return_value=""):
            self.assertFalse(trade.ManualTwoCityBusinessAccountIdentityReadAction().run(fake_ctx, blurry_argv))
        self.assertTrue(self.state["account_identity_failed"])
        self.save_profile.assert_not_called()


if __name__ == "__main__":
    unittest.main()
