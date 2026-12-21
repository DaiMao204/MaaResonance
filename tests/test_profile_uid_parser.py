from __future__ import annotations

import json
import unittest
from pathlib import Path

from maa_resonance.logic.profile_parser import parse_account_uid, should_confirm_uid_via_drawer


ROOT = Path(__file__).resolve().parents[1]


class ProfileUidParserTest(unittest.TestCase):
    def test_main_map_level_and_asset_boxes_do_not_extend_uid(self) -> None:
        texts = ["0", "9", "UID:8822020153", "079", "资产14604739", "妲己霸栾", "栾茶"]
        self.assertEqual(parse_account_uid(texts), "8822020153")
        self.assertEqual(parse_account_uid(list(reversed(texts))), "8822020153")

    def test_uid_labels_and_existing_number_lengths_are_supported(self) -> None:
        for text, expected in (
            ("UID: 1234", "1234"),
            ("uid：22222222", "22222222"),
            ("U1D:8822O2O153", "8822020153"),
            ("ID:123456789012", "123456789012"),
        ):
            with self.subTest(text=text):
                self.assertEqual(parse_account_uid([text, "079"]), expected)

    def test_separate_label_uses_one_number_box(self) -> None:
        for label in ("UID:", "uid", "U1D：", "ID", "WID:", "HID："):
            with self.subTest(label=label):
                self.assertEqual(parse_account_uid([label, "8822020153", "079"]), "8822020153")

    def test_observed_label_errors_do_not_fall_back_to_asset_amount(self) -> None:
        for texts in (
            ["UHD:8822020153"],
            ["O", "VID:8822020153", "妲己霸栾茶", "资产", "13242239"],
            ["WID:", "8822020153", "资产", "13242239"],
            ["HID：", "8822020153", "资产", "13242239"],
        ):
            with self.subTest(texts=texts):
                self.assertEqual(parse_account_uid(texts), "8822020153")

    def test_conflicting_labeled_uids_are_rejected(self) -> None:
        for texts in (
            ["UID:11111111", "UID:22222222"],
            ["UID:11111111", "UID:", "22222222"],
        ):
            with self.subTest(texts=texts):
                self.assertIsNone(parse_account_uid(texts))

    def test_garbled_uid_labels_block_other_numbers_until_drawer_confirmation(self) -> None:
        for label in ("0:", "０：", "O：", "UD:", "ud", "UD"):
            for other in ("9876543210", "UID:9876543210"):
                with self.subTest(label=label, other=other):
                    self.assertIsNone(parse_account_uid([label + "1234567890", other]))
                    self.assertIsNone(parse_account_uid([other, label, "1234567890"]))

    def test_duplicate_uid_observations_are_supported(self) -> None:
        self.assertEqual(parse_account_uid(["UID:8822020153", "UID:8822020153"]), "8822020153")
        self.assertEqual(parse_account_uid(["8822020153", "8822020153"]), "8822020153")

    def test_unlabeled_uid_must_be_one_unambiguous_number_box(self) -> None:
        self.assertEqual(parse_account_uid(["8822020153", "079", "资产14604739"]), "8822020153")
        for texts in (
            ["123", "456"],
            ["8822020153", "14604739"],
            ["资产14604739"],
            ["UID:???", "14604739"],
            [],
        ):
            with self.subTest(texts=texts):
                self.assertIsNone(parse_account_uid(texts))

    def test_uid_entries_reach_the_action_and_share_a_tight_ocr_region(self) -> None:
        profile = json.loads((ROOT / "assets/resource/base/pipeline/business/profile/account_profile_read.json").read_text(encoding="utf-8"))
        trade = json.loads((ROOT / "assets/resource/base/pipeline/business/trade/manual_two_city_business.json").read_text(encoding="utf-8"))
        self.assertEqual(profile["AccountProfileUidRead"]["recognition"], "DirectHit")
        self.assertEqual(trade["ManualTwoCityBusinessAccountIdentityRead"]["recognition"], "DirectHit")
        # Actual UID and level boxes from the feedback's main-map OCR result.
        uid_x, uid_y, uid_w, uid_h = 124, 705, 69, 10
        level_bottom = 686 + 10
        x, y, w, h = profile["AccountProfileMainMapUidOcr"]["recognition"]["param"]["roi"]
        self.assertLessEqual(x, uid_x)
        self.assertLessEqual(y, uid_y)
        self.assertGreaterEqual(x + w, uid_x + uid_w)
        self.assertGreaterEqual(y + h, uid_y + uid_h)
        self.assertGreaterEqual(y, level_bottom)

    def test_should_confirm_uid_via_drawer_policy(self) -> None:
        self.assertIsNone(parse_account_uid(["UD:8020083699"]))
        self.assertTrue(should_confirm_uid_via_drawer(None, has_local_account=True, min_digit_score=0.99))
        self.assertTrue(should_confirm_uid_via_drawer("8820083699", has_local_account=False, min_digit_score=0.99))
        self.assertTrue(should_confirm_uid_via_drawer("8020083699", has_local_account=True, min_digit_score=0.908))
        self.assertTrue(
            should_confirm_uid_via_drawer(
                "8020083699",
                has_local_account=True,
                min_digit_score=0.99,
                expected_uid="8820083699",
            )
        )
        self.assertFalse(should_confirm_uid_via_drawer("8820083699", has_local_account=True, min_digit_score=0.988))


if __name__ == "__main__":
    unittest.main()
