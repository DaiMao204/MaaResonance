from __future__ import annotations

import unittest

from maa_resonance.logic import profile_parser as parser


class RoleNameMatchingTest(unittest.TestCase):
    def test_unlisted_variants_cannot_fall_back_to_a_base_name(self):
        # 第 26 包实测首屏。传入当时的候选名，避免目录以后增加新卡时改变本测试。
        names = ("亚莉奈", "菲妮娅", "婕丝&西蒙", "爱弥儿", "多萝西", "多萝西·瑰晨")
        for base, suffix in (("亚莉奈", "危情"), ("菲妮娅", "烁梦")):
            for separator in ("·", "・", "•", ".", "．", " ", ""):
                text = base + separator + suffix
                with self.subTest(text=text):
                    self.assertIsNone(parser.match_role_name(text, names))
                    self.assertEqual(parser.role_text_match_score(text, base, names), 0)
                    self.assertEqual(parser.role_text_match_score(text, base), 0)
                    self.assertIsNone(parser.match_role_name(f"Lv.90 {text} 共振5", names))
                    self.assertEqual(parser.role_text_match_score(f"{text}共振5", base, set(names)), 0)
            self.assertEqual(parser.match_role_name(base, names), base)
            self.assertEqual(parser.match_role_name(f"{base} 共振5", names), base)

    def test_real_first_page_and_later_base_card_have_separate_votes(self):
        names = ("亚莉奈", "菲妮娅", "婕丝&西蒙", "爱弥儿", "多萝西", "多萝西·瑰晨")
        texts = (
            "小红帽", "朱月", "亚莉奈·危情", "菲妮娅·烁梦", "婕丝&西蒙", "联动2号", "联动1号",
            "爱弥儿", "伊洛娜·暮光", "多萝西·瑰晨",
        )
        expected = {"婕丝&西蒙", "爱弥儿", "多萝西·瑰晨"}
        entries = [
            {"text": text, "center_x": 160 + i % 7 * 179, "center_y": 310 + i // 7 * 302}
            for i, text in enumerate(texts)
        ]
        self.assertEqual(parser.visible_role_names_from_entries(entries, names), expected)
        self.assertEqual(set(parser.crew_warehouse_readiness(list(texts), names)["role_hits"]), expected)
        signature = parser.crew_page_signature(entries, names)
        self.assertEqual({item.split("@")[0] for item in signature}, expected)
        variant = {"text": "菲妮娅·烁梦共振5", "center_x": 695, "center_y": 310}
        base = {"text": "菲妮娅共振4", "center_x": 516, "center_y": 612}
        self.assertEqual(parser.parse_role_resonance_from_entries([variant], names), {})
        self.assertEqual(parser.parse_role_resonance_from_entries([variant, base], names), {"菲妮娅": 4})

    def test_listed_variant_keeps_its_own_identity_with_or_without_separator(self):
        for base, variant in (
            ("伊洛娜", "伊洛娜·暮光"), ("多萝西", "多萝西·瑰晨"), ("静流", "静流·逐夏"),
            ("夏洛蒂", "夏洛蒂·澄心"), ("马吉拉", "马吉拉·星仪"), ("卡塔斯", "卡塔斯·业火"),
        ):
            for spelling in (variant, variant.replace("·", "・"), variant.replace("·", "")):
                with self.subTest(spelling=spelling):
                    self.assertIsNone(parser.match_role_name(spelling, (base,)))
                    self.assertEqual(parser.role_text_match_score(spelling, base, (base,)), 0)
                    for names in ((base, variant), (variant, base)):
                        self.assertEqual(parser.match_role_name(spelling, names), variant)
                        self.assertGreater(parser.role_text_match_score(spelling, variant, names), 0)
                        self.assertEqual(parser.role_text_match_score(spelling, base, names), 0)
                        self.assertEqual(parser.match_role_name(base, names), base)

    def test_aliases_symbols_and_all_catalog_names_still_match(self):
        names = parser.load_role_names()
        expected = {
            "伊卡拉": "伊卡菈", "集": "隼", "魔": "魇", "真联": "真咲", "真唉": "真咲",
            "拉姐": "拉妲", "狮": "狮鬃", "里奈": "冯·里奈", "冯•里奈": "冯·里奈",
            "婕丝＆西蒙": "婕丝&西蒙", "婕丝 & 西蒙": "婕丝&西蒙", "婕丝西蒙": "婕丝&西蒙",
        }
        for text, role in [*expected.items(), *((name, name) for name in names)]:
            with self.subTest(text=text):
                self.assertEqual(parser.match_role_name(text, names), role)
                self.assertGreaterEqual(parser.role_text_match_score(text, role, names), 0.78)
