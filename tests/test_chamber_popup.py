"""Mileage exchange replay with the simulator's 1/4 -> 114 OCR failure."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from maa_resonance.logic.auto_shop import parse_chamber_minimum, parse_compact_number, parse_reserve_amount
from tests.offline_agent import offline_agent_import

with offline_agent_import():
    from agent import auto_shop_action as shop
    from agent.utils import mall_nav


class ChamberNavigationTest(unittest.TestCase):
    # 17:47:24 and 17:53:27 in the same city. The first frame's partial
    # label is displaced from the final landmark and must never supply a tap.
    partial = [
        {"text": "交易所", "score": .998, "box": [597, 370, 100, 32]},
        {"text": "商", "score": .863, "box": [873, 213, 21, 11]},
    ]
    complete = [
        {"text": "平交易所", "score": .805, "box": [598, 380, 98, 32]},
        {"text": "金市政厅", "score": .867, "box": [762, 63, 95, 28]},
        {"text": "商会", "score": .999, "box": [836, 247, 77, 27]},
    ]

    def navigate(self, frames, *, stop=False, delayed_menu=False, exchange_ocr=None):
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        city_reads = []

        def ocr(_ctx, frame, tag, roi, *, include_score=False):
            if roi == mall_nav.LOBBY_VISIT_CITY_ROI:
                return [{"text": "访问城市", "box": [1128, 473, 86, 25]}]
            if roi == mall_nav.CITY_LANDMARKS_ROI:
                city_reads.append(tag)
                return frames[len(city_reads) - 1]
            if exchange_ocr is not None:
                return exchange_ocr(tag, roi)
            if roi == mall_nav.CHAMBER_MENU_ROI:
                if delayed_menu:
                    if tag == "NavChamberMenu0":
                        return []
                    self.assertEqual(tag, "NavChamberMenu1")
                    return [{"text": " 里程点数兑换", "score": .848, "box": [755, 394, 167, 27]},
                            {"text": "列车家具商店", "score": .999, "box": [793, 474, 127, 27]}]
                return [{"text": "里程点数兑换", "box": [748, 394, 169, 28]}]
            if delayed_menu and tag == "NavExch0Title":
                return [{"text": "COLUMBA"}]
            if delayed_menu and tag == "NavExch0List":
                return [{"text": "列车家具商店"}, {"text": "里程点数兑换"}, {"text": "科伦巴商会"}]
            if delayed_menu:
                self.assertEqual(tag, "NavExch1Title")
                return [{"text": "里程点数兑换", "score": .981, "box": [885, 84, 143, 28]}]
            self.assertEqual(roi, mall_nav.EXCHANGE_TITLE_ROI)
            return [{"text": "里程点数兑换", "box": [886, 84, 143, 28]}]

        with (
            patch.object(mall_nav, "return_to_lobby", return_value=True) as lobby,
            patch.object(mall_nav, "safe_screencap", return_value=object()),
            patch.object(mall_nav, "ocr_roi", side_effect=ocr),
            patch.object(mall_nav, "tap_point", return_value=True) as tap,
            patch.object(mall_nav, "sleep_with_stop", side_effect=lambda *_: not (stop and city_reads)),
        ):
            result = mall_nav.enter_current_city_chamber_exchange(ctx, "Nav")
        self.assertEqual(city_reads, [f"NavCity{i}" for i in range(len(frames))])
        return result, [c.args[1:] for c in tap.call_args_list], [c.args[1] for c in lobby.call_args_list]

    def test_pc_mixed_and_traditional_exchange_labels_use_the_first_valid_frame(self):
        # PC #84, 19:39:14–16. The menu OCR kept the icon as an 8 in all three frames.
        for label, title in (("8里程点数兌换", "里程点数兑換"), ("里程點數兌換", "里程點數兌換")):
            with self.subTest(label=label):
                reads = []

                def exchange_ocr(tag, roi):
                    reads.append(tag)
                    if roi == mall_nav.CHAMBER_MENU_ROI:
                        return [{"text": label, "box": [748, 391, 168, 31], "score": .842},
                                {"text": "列车家具商店", "box": [753, 472, 164, 34], "score": .998}]
                    self.assertEqual(roi, mall_nav.EXCHANGE_TITLE_ROI)
                    return [{"text": title, "box": [885, 84, 143, 28]}]

                result, taps, lobby = self.navigate([self.complete], exchange_ocr=exchange_ocr)
                self.assertEqual(result, (True, "ok"))
                self.assertEqual(reads, ["NavChamberMenu0", "NavExch0Title"])
                self.assertEqual(taps[2:], [("NavTapMileageExchange", (832, 406))])
                self.assertEqual(lobby, ["NavToLobby"])

    def test_menu_left_on_screen_is_not_a_shelf_and_retry_uses_its_new_location(self):
        def exchange_ocr(tag, roi):
            if roi == mall_nav.CHAMBER_MENU_ROI:
                if tag == "NavChamberMenuRetry":
                    return [{"text": "里程點數兌換", "box": [755, 394, 167, 27]}]
                return [{"text": "8里程点数兌换", "box": [748, 391, 168, 31]}]
            if roi == mall_nav.EXCHANGE_TITLE_ROI:
                return [{"text": "科伦巴商会"}]
            self.assertEqual(roi, mall_nav.EXCHANGE_LIST_ROI)
            if tag == "NavExchR1_0List":
                return [{"text": "本週剩餘1次"}, {"text": "已兌換完"}]
            return [{"text": "里程點數兌換"}, {"text": "列车家具商店"}]

        result, taps, lobby = self.navigate([self.complete], exchange_ocr=exchange_ocr)
        self.assertEqual(result, (True, "ok"))
        self.assertEqual(taps[2:], [("NavTapMileageExchange", (832, 406)),
                                    ("NavTapMileageExchange1", (838, 408))])
        self.assertEqual(lobby, ["NavToLobby"])

    def test_unrelated_exchange_and_mileage_buttons_do_not_combine_into_one_target(self):
        def exchange_ocr(tag, roi):
            self.assertEqual(roi, mall_nav.CHAMBER_MENU_ROI)
            return [{"text": "里程點數", "box": [748, 391, 168, 31]},
                    {"text": "其他兌換", "box": [753, 472, 164, 34]}]

        result, taps, lobby = self.navigate([self.complete], exchange_ocr=exchange_ocr)
        self.assertEqual(result, (False, "exchange_open_failed"))
        self.assertEqual(len(taps), 2)
        self.assertEqual(lobby, ["NavToLobby", "NavNoExchangeMenuBack"])

    def test_menu_and_exchange_each_need_a_second_frame_without_an_extra_tap(self):
        # 18:50:27–31. The previous NPC menu remains visible while the shelf opens.
        city = [{"text": "交易所", "score": .998, "box": [600, 380, 97, 31]},
                {"text": "商会", "score": .996, "box": [858, 226, 46, 18]}]
        result, taps, lobby = self.navigate([city], delayed_menu=True)
        self.assertEqual(result, (True, "ok"))
        self.assertEqual(taps, [("NavTapVisitCity", (1171, 486)), ("NavTapChamberNpc", (881, 299)),
                                ("NavTapMileageExchange", (838, 408))])
        self.assertEqual(lobby, ["NavToLobby"])

    def test_waits_for_full_landmark_and_uses_only_its_fresh_position(self):
        for frames in ([self.complete], [self.partial, self.complete],
                       [self.partial, [], [{"text": "商会"}], self.complete]):
            with self.subTest(frames=frames):
                result, taps, lobby = self.navigate(frames)
                self.assertEqual(result, (True, "ok"))
                self.assertEqual(taps, [("NavTapVisitCity", (1171, 486)), ("NavTapChamberNpc", (874, 329)),
                                        ("NavTapMileageExchange", (832, 408))])
                self.assertEqual(lobby, ["NavToLobby"])

    def test_timeout_distinguishes_seen_city_from_unverified_screen(self):
        for frames, reason, back in (
            ([self.partial] * 4, "no_chamber", "NavNoChamberBack"),
            ([[{"text": "铁安局"}], [], [], []], "no_chamber", "NavNoChamberBack"),
            ([[self.partial[1]]] * 4, "city_unverified", "NavCityMissBack"),
            ([[]] * 4, "city_unverified", "NavCityMissBack"),
        ):
            with self.subTest(frames=frames):
                result, taps, lobby = self.navigate(frames)
                self.assertEqual(result, (False, reason))
                self.assertEqual(taps, [("NavTapVisitCity", (1171, 486))])
                self.assertEqual(lobby, ["NavToLobby", back])

    def test_stop_during_city_poll_does_not_tap_or_return_to_lobby(self):
        result, taps, lobby = self.navigate([self.partial], stop=True)
        self.assertEqual(result, (False, "stopped"))
        self.assertEqual(taps, [("NavTapVisitCity", (1171, 486))])
        self.assertEqual(lobby, ["NavToLobby"])


def offer(price="150", count=1, item="进货采买书", qty="114"):
    return [
        {"text": "取消", "box": [321, 519, 54, 32], "score": 0.999},
        {"text": "最少", "box": [365, 365, 42, 25], "score": 0.999},
        {"text": f"确认消耗以上素材兑换{item}×{count}吗？", "box": [451, 431, 364, 24], "score": 0.974},
        {"text": price, "box": [502, 279, 41, 27], "score": 0.991},
        {"text": qty, "box": [618, 352, 45, 24], "score": 0.857},
        {"text": "最多", "box": [871, 363, 42, 28], "score": 0.999},
        {"text": "确定", "box": [956, 519, 52, 32], "score": 0.999},
    ]


class FumingTailTest(unittest.TestCase):
    # PC #47, 00:39:34 after swipe 8. These two OCR boxes were visible
    # during exit. The "已兑换完" label at y=218 belongs to a different row.
    item = {"box": [665, 651, 96, 23], "score": .983168, "text": "勘测信标×1"}
    zero = {"box": [1143, 651, 94, 22], "score": .995923, "text": "当日剩余0次"}
    other = {"box": [686, 218, 75, 22], "score": .994435, "text": "已兑换完"}

    def scan(self, pages):
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        rule = shop.ShopBuyRule("勘测信标:日*1", "勘测信标", "daily", max_buy=1)
        # Keep the independent, exhausted top row. A bare clipped name could
        # also be a gift on the previous tab and no longer proves a shelf.
        other = dict(self.item, text="错峰出行×1", box=[665, 218, 96, 23])
        pages = [[other, self.other, *page] for page in pages]
        with (
            patch.object(shop, "safe_screencap", return_value=object()),
            patch.object(shop, "sleep_with_stop", return_value=True),
            patch.object(shop, "tap_point") as tap,
            patch.object(shop, "swipe_points", return_value=True) as swipe,
            patch.object(shop, "ocr_roi", side_effect=[pages[0], *pages]) as read,
            patch.object(shop, "_confirm_shop_receipt") as receipt,
        ):
            result = shop._run_exchange_shop(ctx, "PC", [rule], 2000, shop_kind="fuming")
        # Each scan direction also reads page zero without a swipe.
        after_swipes = [c for c in read.call_args_list if "List" in c.args[2] and not c.args[2].endswith("List0")]
        self.assertEqual(len(after_swipes), swipe.call_count)
        tap.assert_not_called()
        receipt.assert_not_called()
        return result, swipe.call_count

    def test_daily_zero_is_read_after_swipe_eight_even_with_one_missed_swipe(self):
        pages = [[dict(self.item, text=name)] for name in (
            "自观测胶卷", "一般武装改造凭证", "逮捕令", "进货采买书", "广告投放券",
            "银枝薄荷糖", "追加注资申请书", "世界团结",
        )]
        for prefix in (pages, pages[:3] + pages[2:]):
            self.assertEqual(self.scan(prefix + [[self.other, self.item, self.zero]]),
                             ((True, [], {"daily"}, False), len(prefix)))

    def test_limit_reads_last_page_and_never_claims_missing_item(self):
        pages = [[dict(self.item, text=f"其他商品{i}")] for i in range(13)]
        self.assertEqual(self.scan(pages), ((False, [], set(), False), 12))
        self.assertEqual(self.scan(pages[:-1] + [[self.item, self.zero]]),
                         ((True, [], {"daily"}, False), 12))

    def test_zero_needs_a_matching_trusted_period_and_row(self):
        for badges in ([], [dict(self.zero, score=.2)], [dict(self.zero, text="本周剩余0次")],
                       [dict(self.zero, box=[1143, 522, 94, 22])], [dict(self.zero, text="剩余0次")],
                       [self.zero, dict(self.zero, text="当日剩余1次")]):
            with self.subTest(badges=badges):
                result, _ = self.scan([[self.item, self.other, *badges]] * 6)
                self.assertEqual(result, (False, [], set(), False))

    def test_clipped_tail_can_only_prove_zero_not_authorize_payment(self):
        item = dict(self.item, box=[665, 674, 96, 23])
        badge = dict(self.zero, box=[1143, 674, 94, 22])
        self.assertEqual(self.scan([[item, badge]])[0], (True, [], {"daily"}, False))
        self.assertEqual(shop.parse_exchange_shop_rows([item, dict(badge, text="当日剩余1次")]), [])


class ChamberPopupTest(unittest.TestCase):
    # PC 23:08:32, captured at 1280x720. The rejected "." is on the pink
    # clock beside the limit. The independent top bar read 12251, not 12300.
    pc_shelf = [
        {"text": "进货采买书×1", "score": 0.983115, "box": [657, 242, 111, 23]},
        {"text": "12.3k/150", "score": 0.999305, "box": [814, 240, 81, 20]},
        {"text": "→", "score": 0.117029, "box": [921, 215, 5, 6]},
        {"text": "-", "score": 0.262866, "box": [1005, 213, 10, 10]},
        {"text": ".", "score": 0.144689, "box": [1124, 247, 9, 8]},
        {"text": "EXCHANGE", "score": 0.994742, "box": [1133, 188, 89, 25]},
        {"text": "本周剩余5次", "score": 0.999781, "box": [1140, 241, 97, 23]},
    ]

    def test_shelf_rounding_cannot_spend_the_currency_reserve(self):
        row, = shop.parse_exchange_shop_rows(self.pc_shelf)
        def affordable(reserve, label):
            return shop.affordable_exchange_quantity(
                row["costs"], reserve, shop_kind="chamber", allow_gold_medal=False,
                balance_texts={"mileage": label},
            )
        self.assertEqual(affordable(12100, "12.3k"), 1)
        self.assertEqual(affordable(12102, "12.3k"), 0)
        self.assertEqual(affordable(12150, "12,300"), 1)
        self.assertIsNone(affordable(0, "12.4k"))
        self.assertIsNone(affordable(0, None))
        self.assertEqual(parse_compact_number("1.25m", balance_floor=True), 1245000)
        self.assertEqual(parse_compact_number("1.2万", balance_floor=True), 11500)
        self.assertEqual(parse_compact_number("0.123k", balance_floor=True), 123)
        self.assertEqual(parse_reserve_amount("12.3k"), 12300)

    def test_pc_clock_dot_is_isolated_from_the_mileage_slot(self):
        row, = shop.parse_exchange_shop_rows(self.pc_shelf)
        self.assertEqual((row["name"], row["remaining"], row["period"]), ("进货采买书", 5, "weekly"))
        self.assertEqual(row["balance_texts"], {"mileage": "12.3k"})
        self.assertEqual((row["costs"][0]["medal"], row["costs"][0]["unit_cost"]), ("mileage", 150))
        self.assertTrue(row["require_chamber_quote"])
        base = self.pc_shelf
        clean, = shop.parse_exchange_shop_rows(base[:4] + base[5:])
        self.assertEqual(clean["costs"], row["costs"])
        self.assertFalse(clean["require_chamber_quote"])
        for i, changes in (
            (1, {"text": "12.3k/"}), (1, {"score": 0.2}), (1, {"box": [1015, 240, 81, 20]}),
            (4, {"text": "0"}), (4, {"text": "/"}), (4, {"text": "k"}), (4, {"score": 0.9}),
            (4, {"score": None}), (4, {"box": [895, 247, 9, 8]}), (4, {"box": [1124, 265, 9, 8]}),
            (5, {"text": ""}), (6, {"score": 0.3}), (6, {"box": [1170, 241, 97, 23]}),
        ):
            with self.subTest(index=i, changes=changes):
                entries = base[:i] + [dict(base[i], **changes)] + base[i + 1:]
                self.assertEqual(shop.parse_exchange_shop_rows(entries)[0]["costs"], [])
        for extra in (base[4], base[6], dict(base[1], box=[904, 240, 81, 20])):
            self.assertEqual(shop.parse_exchange_shop_rows(base + [extra])[0]["costs"], [])
        self.assertEqual(shop.parse_exchange_shop_rows(base, classify_medal=True)[0]["costs"], [])

    def test_pc_clock_dot_requires_a_named_matching_modal_and_verified_delivery(self):
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        rule = shop.ShopBuyRule("进货采买书:周*1", "进货采买书", "weekly", max_buy=1)
        good = offer(qty="1/5")
        for popup, delivered, submits in (
            (good, True, 1), (good, False, 1),
            (offer(price="155", qty="1/5"), True, 0), (offer(count=2, qty="1/5"), True, 0),
            (offer(item="广告投放券", qty="1/5"), True, 0), (offer(qty="15", price="160"), True, 0),
            (good[:2] + good[3:], True, 0), (good[:3] + good[4:], True, 0),
        ):
            def ocr(_ctx, _image, tag, roi):
                if roi == shop.SHOP_POPUP_ROI:
                    return popup
                if roi == shop.REWARD_POPUP_TITLE_ROI:
                    return [{"text": "获得物品", "score": .99}] if delivered else []
                if "AfterBuy" in tag:
                    # A rounded wallet change by itself is not a receipt.
                    return [dict(e, text="12.1k/150") if "/" in e["text"] else e for e in self.pc_shelf]
                return self.pc_shelf

            with (
                self.subTest(popup=popup, delivered=delivered),
                patch.object(shop, "safe_screencap", return_value=object()),
                patch.object(shop, "sleep_with_stop", return_value=True),
                patch.object(shop, "tap_point", return_value=True) as tap,
                patch.object(shop, "ocr_roi", side_effect=ocr),
                patch.object(shop, "dismiss_reward_popup_if_present", return_value=True),
            ):
                ok, bought, *_ = shop._run_exchange_shop(ctx, "PC", [rule], 1000, shop_kind="chamber")
                self.assertEqual(sum("ConfirmR" in c.args[1] for c in tap.call_args_list), submits)
                self.assertEqual(ok, bool(submits and delivered))
                self.assertEqual(bought, ["进货采买书(weekly)x1"] if ok else [])

    def test_exchange_records_displayed_balances_without_retrying_or_inventing_a_debit(self):
        before = [
            {"text": "进货采买书×1", "box": [657, 374, 109, 20], "score": 0.952},
            {"text": "23.9k/150", "box": [814, 371, 80, 20], "score": 0.999},
            {"text": "本周剩余1次", "box": [1141, 372, 95, 22], "score": 0.999},
        ]
        # Once sold out, mileage can still be read on two other shelves.
        # The two-material row cannot be used to identify a single currency.
        other = [
            {"text": "自观测胶卷×1", "box": [658, 242, 109, 22], "score": 0.972},
            {"text": "23.8k/200", "box": [814, 241, 81, 20], "score": 0.999},
            {"text": "115/200", "box": [908, 243, 64, 17], "score": 1.0},
            {"text": "广告投放券×1", "box": [659, 504, 107, 21], "score": 0.974},
            {"text": "23.8k/150", "box": [815, 503, 79, 18], "score": 1.0},
            {"text": "再交涉请求书×1", "box": [650, 634, 124, 23], "score": 0.995},
            {"text": "23.8k/100", "box": [814, 633, 81, 20], "score": 0.999},
        ]
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        argv = SimpleNamespace(node_name="AutoShop", custom_action_param=dict(
            hq_enabled=False, fuming_enabled=False, chamber_enabled=True, chamber_items="进货采买书:周*1"))
        for after, expected in ((other, "23.8k"), (before, "23.9k"), (other[:-2], None),
                                (other[:-1] + [dict(other[-1], text="23.5k/100")], None), ([], None)):
            snapshots = []

            def ocr(_ctx, _frame, tag, roi):
                if roi == shop.SHOP_POPUP_ROI:
                    return offer(qty="1/1")
                if roi == shop.REWARD_POPUP_TITLE_ROI:
                    return [{"text": "获得物品", "score": 0.99}]
                if tag.endswith("BalanceAfter"):
                    self.assertEqual(len(snapshots), 1)
                    return after
                return before

            with (
                self.subTest(after=after),
                patch.object(shop, "open_drawer", return_value=(object(), [])),
                patch.object(shop, "read_drawer_uid", return_value="123456789"),
                patch.object(shop, "enter_current_city_chamber_exchange", return_value=(True, "")),
                patch.object(shop, "return_to_lobby", return_value=True),
                patch.object(shop, "load_auto_shop_state", return_value={"accounts": {}}),
                patch.object(shop, "save_auto_shop_state", side_effect=lambda _, state: snapshots.append(deepcopy(state))),
                patch.object(shop, "safe_screencap", return_value=object()),
                patch.object(shop, "sleep_with_stop", return_value=True),
                patch.object(shop, "tap_point", return_value=True) as tap,
                patch.object(shop, "ocr_roi", side_effect=ocr),
                patch.object(shop, "dismiss_reward_popup_if_present", return_value=True),
            ):
                self.assertTrue(shop.AutoShopRunAction().run(ctx, argv).success)
                self.assertEqual(sum("ConfirmR" in call.args[1] for call in tap.call_args_list), 1)
                self.assertEqual(len(snapshots), 2)
                committed, final = [s["accounts"]["123456789"]["chamber_mileage"]["receipts"] for s in snapshots]
                self.assertEqual(len(committed), 1)
                self.assertNotIn("balance_after_text", committed[0]["quoted_costs"][0])
                receipt, = final
                self.assertEqual(receipt["quoted_costs"], [{"currency": "mileage", "total_price": 150,
                    "balance_before_text": "23.9k", "balance_after_text": expected}])

    def replay(self, *, initial=None, refreshed=None, local="1/4", adjusted=None):
        row = dict(name="进货采买书", remaining=4, period="weekly", sold_out=False,
                   costs=[dict(balance=24300, unit_cost=150, medal="mileage")], exchange_point=(1177, 260))
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        rule = shop.ShopBuyRule("进货采买书:周", "进货采买书", "weekly", max_buy=4 if adjusted else 1)
        taps = []
        def tap(context, name, point):
            taps.append((name, point))
            return True
        def ocr(context, image, label, roi):
            if roi in (shop.SHOP_QUANTITY_ROI, shop.SHOP_SHORT_QUANTITY_ROI):
                self.assertEqual(image, "after_minimum")
                return [{"text": local, "score": 0.890}]
            if roi != shop.SHOP_POPUP_ROI:
                return []
            if image == "after_adjustment":
                return adjusted
            if image == "after_minimum":
                return refreshed if refreshed is not None else offer()
            return initial if initial is not None else offer()
        with (
            patch.object(shop, "safe_screencap", side_effect=["init", "shelf", "popup", "after_minimum", "after_adjustment"]),
            patch.object(shop, "sleep_with_stop", return_value=True),
            patch.object(shop, "tap_point", side_effect=tap),
            patch.object(shop, "ocr_roi", side_effect=ocr),
            patch.object(shop, "parse_exchange_shop_rows", return_value=[row]),
            patch.object(shop, "_confirm_shop_receipt", return_value=True) as receipt,
        ):
            result = shop._run_exchange_shop(ctx, "Chamber", [rule], 1000, shop_kind="chamber")
        self.assertEqual(result[0], receipt.called)
        self.assertEqual(sum("ConfirmR" in label for label, _ in taps), receipt.call_count)
        return result[1], [pt for _, pt in taps]

    def test_local_read_needs_one_high_confidence_fraction(self):
        good = dict(text="1/4", score=0.89)
        self.assertEqual(parse_chamber_minimum([good]), 4)
        for entries in ([], [good, good], [dict(good, score=None)], [dict(good, score=0.62)],
                        [dict(good, text="114")], [dict(good, text="1/0")], [dict(good, text="2/4")]):
            self.assertIsNone(parse_chamber_minimum(entries))

    def test_minimum_is_rechecked_before_confirming_once(self):
        bought, taps = self.replay()
        self.assertEqual(bought, ["进货采买书(weekly)x1"])
        self.assertEqual(taps, [(1177, 260), (386, 378), (982, 535)])

    def test_pressed_minimum_label_can_fade_but_conflicting_quantity_still_blocks(self):
        refreshed = offer()
        refreshed[1] = {"text": "最", "box": [370, 371, 16, 14], "score": 0.998019}
        refreshed[3] = {"text": "150", "box": [504, 281, 38, 24], "score": 0.997442}
        refreshed[4]["score"] = 0.858753
        bought, taps = self.replay(refreshed=refreshed)
        self.assertEqual(bought, ["进货采买书(weekly)x1"])
        self.assertEqual(taps, [(1177, 260), (386, 378), (982, 535)])
        self.assertEqual(self.replay(initial=refreshed), ([], [(1177, 260), (348, 535)]))
        refreshed.append(dict(refreshed[4], text="2/4", score=0.32))
        self.assertEqual(self.replay(refreshed=refreshed), ([], [(1177, 260), (386, 378), (348, 535)]))

    def test_missing_button_or_wrong_initial_price_never_uses_fallback_taps(self):
        for initial in (offer(price="155"), offer(count=2), [r for r in offer() if r["text"] != "最少"]):
            self.assertEqual(self.replay(initial=initial), ([], [(1177, 260), (348, 535)]))

    def test_inconsistent_second_frame_is_canceled(self):
        for change in (dict(local="114"), dict(local="1/3"), dict(refreshed=offer(qty="2/4")),
                       dict(refreshed=offer(price="200")), dict(refreshed=offer(count=2)),
                       dict(refreshed=offer(item="再交涉请求书")), dict(refreshed=offer() + [offer()[3]])):
            with self.subTest(change=change):
                self.assertEqual(self.replay(**change), ([], [(1177, 260), (386, 378), (348, 535)]))
        self.assertEqual(self.replay(refreshed=[]), ([], [(1177, 260), (386, 378)]))

    def test_bulk_adjustment_requires_a_new_matching_quote(self):
        bought, _ = self.replay(adjusted=offer(qty="4/4", count=4, price="600"))
        self.assertEqual(bought, ["进货采买书(weekly)x4"])
        for adjusted in (offer(qty="4/4", count=4, price="650"), offer(qty="4/5", count=4, price="600")):
            bought, taps = self.replay(adjusted=adjusted)
            self.assertEqual(bought, [])
            self.assertEqual(taps[-1], (348, 535))
