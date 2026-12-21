import json
from pathlib import Path
import tempfile
import unittest

from tests.trade_evidence import inspect_round, recover_clicks, review, verify_row


def item(text, x, y):
    return dict(box=[x-10, y-6, 20, 12], text=text, score=.998)


def tap(name="胡桃木", x=780):
    return dict(target=[x, 167], reco_id=12, page=[item(name, x, 167), item("150", 596, 242)],
                post=[item("可补充", 560, 211)], cargo=["1+150/1170"])


def record(name="胡桃木", x=780):
    return dict(target=[x, 167], reco_id=12, good=name, before_used=1, after_used=151,
                cargo_delta=150, capacity=1170, result="selected")


class TradeEvidenceTest(unittest.TestCase):
    def test_near_full_allows_only_verified_priority_prefix(self):
        # Recreate candidate 119's 1166/1170 stop with one row per leg.
        def replay(used=1166, planned=None, capacity=1170, before_ok=True):
            events, taps = [], []
            for i, (name, a, b) in enumerate([("胡桃木", "维蒂林场", "曼德矿场"),
                                               ("建材", "曼德矿场", "维蒂林场")]):
                leg = dict(buy_city=a, sell_city=b)
                proof = dict(initial_used=0, added=used, cargo_load=dict(used=used, capacity=1170))
                priority = (planned or [name, "烟熏橡木"]) if i == 0 else [name]
                for kind, data in (
                    ("buy_page_ready", dict(leg=leg, active_leg_index=i)),
                    ("buy_good_click", dict(record(name, 806), **leg, mode="manual", leg=i,
                                            before_used=0, after_used=used, cargo_delta=used)),
                    ("buy_goods_page", dict(planned_goods=priority)),
                    ("confirm_buy_selection_ok", dict(proof, leg=leg, selected=[name], actual_loads={name: used},
                                                       capacity_ok=before_ok, planned_load_ok=True,
                                                       missing=priority[1:], cargo_load=dict(used=used, capacity=capacity))),
                    ("post_buy_cargo_verified", proof),
                ):
                    events.append(dict(run_id="one", event="manual_two_city_" + kind, data=data))
                observed = tap(name, 806)
                observed["page"][1]["text"] = str(used)
                observed["cargo"] = [f"0+{used}/1170"]
                taps.append(observed)
            return inspect_round(events, taps, "manual")

        result = replay()
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["legs"][0]["near_full_skipped"], ["烟熏橡木"])
        for change in (dict(used=1164), dict(planned=["烟熏橡木", "胡桃木"]),
                       dict(capacity=1180), dict(before_ok=False)):
            self.assertTrue(replay(**change)["issues"], change)

    def test_native_click_sources_and_call_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            (base / "host").mkdir()
            for method, req in [("ControllerPostClick", {"x": 780, "y": 167}),
                                ("ContextRunAction", {"box": [780, 167, 0, 0]})]:
                lines = [
                    '[msg=Node.Recognition.Starting] BusinessSelectBuyGoodsPage [details={"reco_id":12}]',
                    'OCRer::analyze] ManualTwoCityBusinessSelectBuyGoodsPage1 [all_results_='
                    + json.dumps(tap()["page"]) + ']',
                    f'_{method}ReverseRequest [req={json.dumps(req)}]',
                    'OCRer::analyze] ManualTwoCityProductLockCheck [all_results_='
                    + json.dumps(tap()["post"]) + ']',
                    'OCRer::analyze] ManualTwoCityBuySelectionCargoAfter [all_results_='
                    + json.dumps([item("1+150/1170", 1190, 390)]) + ']',
                ]
                raw = "".join(f"[2026-12-18 23:00:00.00{n}] {line}\n" for n, line in enumerate(lines))
                (base/"host/maafw.log").write_text(raw + raw.replace("23:00", "23:01"), "utf8")
                taps = recover_clicks(base, "2026-12-18 23:00:00.000", "2026-12-18 23:00:00.004")
                self.assertEqual(len(taps), 1)
                self.assertEqual(verify_row(taps[0], record(), {"胡桃木"})["problems"], [])
            self.assertTrue(review(base, {"label": "0-ManualTwoCityBusiness"})["issues"])

    def test_wallet_and_cargo_cannot_prove_short_name(self):
        row = tap("黑胡桃木座钟")
        row["page"].append(item("胡桃木", 780, 287))
        result = verify_row(row, record(), {"胡桃木", "黑胡桃木座钟"})
        self.assertEqual(result["observed"], "黑胡桃木座钟")
        self.assertIn("商品行不符或不唯一", result["problems"])
        self.assertFalse(verify_row(tap("煙熏橡木"), record("烟熏橡木"), {"烟熏橡木"})["problems"])

    def test_split_titles_and_post_click_long_name_veto_cargo_evidence(self):
        goods = {"胡桃木", "黑胡桃木座钟"}
        for scenario in ("short_fragment", "weak_edges", "contradiction", "valid"):
            x = 773 if scenario == "short_fragment" else 806
            row, rec = tap(x=x), record(x=x)
            if scenario == "weak_edges":
                row["page"].extend([dict(item("黑", 766, 166), score=.45),
                                    dict(item("座钟", 831, 166), score=.69)])
            if scenario == "contradiction":
                row["post"].append(item("胡桃木座钟", 790, 166))
            result = verify_row(row, rec, goods)
            self.assertEqual(bool(result["problems"]), scenario != "valid")

    def test_post_click_dot_and_unconfirmed_load_do_not_hide_a_mixed_row(self):
        goods = {"树脂", "树脂复合木板"}
        row, rec = tap("树脂", 813), record("树脂", 813)
        row["post"].append(item("树脂.", 819, 167))
        self.assertFalse(verify_row(row, rec, goods)["problems"])
        result = verify_row(row, dict(rec, after_used=None, cargo_delta=None), goods)
        self.assertIn("载量变化不符", result["problems"])
        for suffix in ("复合木板", "树脂复合木板.", "树脂1"):
            altered = row["post"] + [dict(item(suffix, 765, 168), score=.45)]
            self.assertIn("商品行不符或不唯一", verify_row(dict(row, post=altered), rec, goods)["problems"])

    def test_initial_stock_is_audited_before_selection_only(self):
        parts = [item("可补", 557, 240), item("充", 580, 242)]
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            (base / "host").mkdir()
            with (base / "host/maafw.log").open("w", encoding="utf8") as log:
                for i, (name, extra) in enumerate((
                    ("ManualTwoCityBusinessBuyPageReady", [item("全部取消", 1189, 102)]),
                    ("ManualTwoCityBusinessSelectBuyGoodsPage001", []),
                    ("ManualTwoCityBusinessProductScanPage002", []),
                    ("ManualTwoCityInitialStockAfterCancel", []),
                    ("ManualTwoCityLoadedStock0_1", []),
                )):
                    log.write(f"[2026-12-18 23:00:00.00{i}] OCRer::analyze] {name} "
                              + "[all_results_=" + json.dumps(parts + extra) + "]\n")
            issues = []
            recover_clicks(base, "2026-12-18 23:00:00.000", "2026-12-18 23:00:00.004", stock_issues=issues)
            self.assertEqual([s.split()[0] for s in issues], ["maafw.log#3", "maafw.log#4", "maafw.log#5"])

    def test_clipped_count_requires_independent_load(self):
        row = tap()
        row["page"][1]["text"] = "50"
        result = verify_row(row, record(), {"胡桃木"})
        self.assertTrue(result["clipped"])
        self.assertFalse(result["problems"])
        row["cargo"] = []
        self.assertTrue(verify_row(row, record(), {"胡桃木"})["problems"])
        row["post"] = []
        self.assertTrue(verify_row(row, record(), {"胡桃木"})["problems"])

    def test_shifted_card_and_negative_controls(self):
        row = tap()
        row.update(post=[item("可补充", 560, 157)], cargo=[])
        self.assertFalse(verify_row(row, record(), {"胡桃木"})["problems"])
        for change in (dict(target=[779, 167]), dict(reco_id=13), dict(cargo_delta=149)):
            self.assertTrue(verify_row(row, record() | change, {"胡桃木"})["problems"])

    def test_two_legs_each_require_a_matching_receipt(self):
        for mode in ("manual", "auto"):
            events = []
            def add(kind, **data):
                events.append(dict(run_id="one", event="manual_two_city_"+kind, data=data))
            for i, (name, a, b) in enumerate([("胡桃木", "维蒂林场", "曼德矿场"), ("建材", "曼德矿场", "维蒂林场")]):
                leg = dict(buy_city=a, sell_city=b)
                proof = dict(initial_used=1, added=150, cargo_load=dict(used=151, capacity=1170))
                index = 1-i if mode == "auto" else i
                add("buy_page_ready", leg=leg, active_leg_index=index)
                add("buy_good_click", **record(name, x=806), **leg, mode=mode, leg=index)
                add("buy_goods_page", planned_goods=[name])
                add("confirm_buy_selection_ok", leg=leg, selected=[name], actual_loads={name: 150}, **proof)
                add("post_buy_cargo_verified", **proof)
            events.append({"event": "manual_two_city_next_leg_ready"})
            taps = [tap(x=806), tap("建材", x=806)]
            self.assertFalse(inspect_round(events, taps, mode)["issues"])
            self.assertTrue(inspect_round(events, taps[:1], mode)["issues"])
            self.assertTrue(inspect_round(events, list(reversed(taps)), mode)["issues"])
            events[2]["data"]["planned_goods"].insert(0, "烟熏橡木")
            self.assertTrue(inspect_round(events, taps, mode)["issues"])
            events[2]["data"]["planned_goods"].pop(0)
            events[4]["run_id"] = "two"
            self.assertTrue(inspect_round(events, taps, mode)["issues"])
