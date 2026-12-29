"""Synthetic identities only. The output copy is masked, account state remains usable."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests.test_trade_runtime_fix import trade


UID = "8901234567"
OTHER = "7509876543"
TASK = trade.MANUAL_TWO_CITY_TASK_ENTRY


class TaskLogPrivacyTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(trade, "PROJECT_ROOT", self.root))
        self.enterContext(patch.object(trade, "_MANUAL_TWO_CITY_STATE", {}))
        self.enterContext(patch.object(trade, "_PROFILE_UID", ""))
        self.enterContext(patch.dict(trade.os.environ, {"MAA_RESONANCE_DEBUG_STDOUT_JSON": "1",
                                                         "MAA_RESONANCE_LOG_STDOUT": "1"}))
        self.stdout = self.enterContext(redirect_stdout(StringIO()))

    def test_real_identity_for_config_only(self):
        self.assertTrue(trade._manual_two_city_confirm_account_identity(["UID:" + UID]))
        self.assertEqual(trade._MANUAL_TWO_CITY_STATE["uid"], UID)
        self.assertEqual(trade._account_config_path(UID).name, UID + ".json")
        data = {"account_identity_uid": UID, "config_path": trade._account_config_path(UID),
                "nested": [{"observed_uid": int(OTHER), "texts": ["UID", OTHER, "UID：" + UID]}],
                "accounts": {UID: {"total": 367196}}, "wallet": 1200000}
        original = deepcopy(data)
        trade._append_user_log(TASK, f"账号 UID 识别完成：{UID}", data=data)
        trade._json_payload("profile_city_unlock_move_to_city", data)
        self.assertEqual(data, original)
        outputs = [self.stdout.getvalue(), trade._task_log_jsonl_path(TASK).read_text("utf8"),
                   trade._task_log_text_path(TASK).read_text("utf8"),
                   (self.root / "debug/city_unlock_move_debug.jsonl").read_text("utf8")]
        for log in outputs:
            self.assertNotIn(UID, log)
            self.assertNotIn(OTHER, log)
            self.assertIn("8901****67", log)
        record = json.loads(outputs[1].splitlines()[-1])["data"]
        self.assertEqual(record["accounts"]["8901****67"]["total"], 367196)
        self.assertEqual(record["wallet"], 1200000)
        self.assertEqual(record["nested"][0]["observed_uid"], "7509****43")

    def test_short_and_formatted_uid_never_retain_all_digits(self):
        for raw, uid in (("UID:123456", "123456"), ("UID:89 0123，4567", UID)):
            with self.subTest(raw=raw):
                self.assertTrue(trade._manual_two_city_confirm_account_identity([raw]))
                self.assertEqual(trade._MANUAL_TWO_CITY_STATE["uid"], uid)
                trade._append_user_log(TASK, raw, data={"uid_texts": [raw], "uid": int(uid)})
                line = json.loads(trade._task_log_jsonl_path(TASK).read_text("utf8").splitlines()[-1])
                for value in (line["message"], line["data"]["uid"], line["data"]["uid_texts"][0]):
                    self.assertNotEqual("".join(c for c in str(value) if c.isdecimal()), uid)

    def test_failed_uid_read_does_not_leak_any_raw_candidate(self):
        self.assertFalse(trade._record_profile_uid([UID, OTHER])["ok"])
        record = trade._task_log_jsonl_path(trade.ACCOUNT_PROFILE_TASK_ENTRY).read_text("utf8")
        self.assertNotIn(UID, record)
        self.assertNotIn(OTHER, record)

    def test_numeric_amount_equal_to_account_number_keeps_its_type(self):
        trade._append_user_log(TASK, "买入复核", data={"uid": int(UID), "wallet": int(UID)})
        record = json.loads(trade._task_log_jsonl_path(TASK).read_text("utf8"))["data"]
        self.assertEqual(record["uid"], "8901****67")
        self.assertEqual(record["wallet"], int(UID))

    def test_failed_identity_and_legacy_paths_are_masked_without_known_uid(self):
        trade._append_user_log(TASK, "账号 UID 识别失败：" + UID,
                               data={"texts": ["UID", UID, "Uid:" + OTHER],
                                     "path": "config\\accounts\\" + OTHER + ".json"})
        for text in (self.stdout.getvalue(), trade._task_log_jsonl_path(TASK).read_text("utf8"),
                     trade._task_log_text_path(TASK).read_text("utf8")):
            self.assertNotIn(UID, text)
            self.assertNotIn(OTHER, text)

    def test_rotation_preserves_current_and_three_previous_runs_only_for_this_task(self):
        trade._start_user_log(trade.AUTO_TWO_CITY_TASK_ENTRY, "automatic", "单独的自动任务")
        for index in range(6):
            trade._start_user_log(TASK, f"run-{index}", f"第{index}轮")
        directory = trade._task_dir(TASK)
        self.assertEqual(len(list(directory.glob("run_log*.jsonl"))), 4)
        self.assertEqual(len(list(directory.glob("run_log*.txt"))), 4)
        for age in range(4):
            base = "run_log" if not age else f"run_log.{age}"
            row = json.loads((directory / f"{base}.jsonl").read_text("utf8"))
            self.assertEqual(row["run_id"], f"run-{5-age}")
            self.assertIn(row["message"], (directory / f"{base}.txt").read_text("utf8"))
        self.assertIn("单独的自动任务", trade._task_log_text_path(trade.AUTO_TWO_CITY_TASK_ENTRY).read_text("utf8"))

    def test_old_message_and_nested_marker_do_not_disable_redaction(self):
        directory = trade._task_dir(TASK)
        directory.mkdir(parents=True)
        old = {"message": "旧记录", "data": {"uid_masked": True, "uid": UID}}
        (directory / "run_log.jsonl").write_text(json.dumps(old) + "\n", "utf8")
        (directory / "run_log.txt").write_text(f"[UID已脱敏] UID：{UID}", "utf8")
        trade._start_user_log(TASK, "new", "新记录")
        for path in directory.glob("run_log.1.*"):
            self.assertNotIn(UID, path.read_text("utf8"))

    def test_interrupted_or_non_record_legacy_lines_do_not_prevent_start(self):
        directory = trade._task_dir(TASK)
        directory.mkdir(parents=True)
        (directory / "run_log.jsonl").write_text(f'["{UID}"]\n{{"uid": "{UID}', "utf8")
        trade._start_user_log(TASK, "new", "新记录")
        rows = (directory / "run_log.1.jsonl").read_text("utf8").splitlines()
        self.assertEqual([json.loads(line)["event"] for line in rows], ["incomplete_log_line"] * 2)
        self.assertNotIn(UID, "".join(rows))
        self.assertEqual(json.loads(trade._task_log_jsonl_path(TASK).read_text("utf8"))["run_id"], "new")

    def test_upgrade_does_not_archive_raw_old_identity(self):
        directory = trade._task_dir(TASK)
        directory.mkdir(parents=True)
        (directory / "run_log.jsonl").write_text(json.dumps({"run_id": "old", "data": {"uid": UID}}), "utf8")
        (directory / "run_log.txt").write_text(f"旧记录 UID：{UID}", "utf8")
        trade._start_user_log(TASK, "new", "新记录")
        self.assertIn("old", (directory / "run_log.1.jsonl").read_text("utf8"))
        for path in directory.glob("run_log*"):
            self.assertNotIn(UID, path.read_text("utf8"))
