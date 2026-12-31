"""Replay real shelf cards with the package's OCR and a memory-only controller."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/numeric_ocr"
# Name, observed title centre, planned batch, actual number on the card.
FIRST = (
    ("岚心锦服", 167.5, 9, 11),
    ("黑毛牛排", 286.5, 19, 23),
    ("金箔酒", 406.5, 52, 62),
    ("刀具", 526.5, 73, 85),
)
LAST = (
    ("折扇", 233, 99, 116),
    ("画材", 352, 113, 137),
    ("纳豆", 471, 142, 192),
    ("杯面", 591, 189, 259),
)
CASES = {
    "december": ("shelf_11.npz", 134, FIRST),
    "mumu-first": ("shelf_mumu.npz", 134, FIRST),
    "mumu-last": ("shelf_mumu.npz", 200, LAST),
}


def scan_page(trade, ctx, frame, rows):
    """Use the bundle's real first-page OCR node, without following any next nodes."""
    detail = ctx.run_recognition("ManualTwoCityBusinessProductScanPage001", frame)
    if not detail or not detail.hit:
        raise AssertionError("The bundled page OCR did not find the shelf")
    argv = SimpleNamespace(reco_detail=detail, custom_action_param={"page_index": 1})
    state = {
        "product_scan_city": "岚心城",
        "product_scan_targets": [name for name, *_ in rows],
        "product_scan_expected_buy_lots": {name: planned for name, _, planned, _ in rows},
        "product_scan_city_trade_due": True,
        "product_scan_tax_rate": 0.05,  # Outside the retained area.
    }
    with (patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
          patch.object(trade, "_manual_two_city_update_city_product_statuses", return_value={}),
          patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload")):
        ok = trade.ManualTwoCityBusinessProductScanPageAction().run(ctx, argv)
    return {
        "completed": ok,
        "entries": trade._ocr_entries_from_detail(detail, include_score=True),
        "lots": state.get("product_scan_buy_lots", {}),
        "pages": state.get("product_scan_pages", []),
        "stop_reason": state.get("product_scan_stop_reason"),
    }


def failed_scan_route(trade, resource, tasker):
    """Keep the real completion and on_error list. Stop at the first downstream sink."""
    start = "ManualTwoCityBusinessProductScanComplete"
    failed = "ManualTwoCityBusinessMarketReplanFailed"
    retry = "ManualTwoCityBusinessProductScanRetryMissingTradeFields"
    end = "RunManualTwoCityBusinessDone"
    sink = dict(recognition="DirectHit", action="DoNothing", next=[], on_error=[], post_delay=0)
    state = dict(
        product_scan_city="岚心城", product_scan_targets=["岚心锦服"],
        product_scan_statuses={"岚心锦服": "normal"}, product_scan_active_seen_goods=["岚心锦服"],
        product_scan_expected_buy_lots={"岚心锦服": 9}, product_scan_city_trade_due=True,
        product_scan_tax_rate=.05, product_scan_missing_trade_field_retry_count=2,
    )
    with (patch.object(trade, "_MANUAL_TWO_CITY_STATE", state),
          patch.object(trade, "_manual_two_city_update_city_product_statuses", return_value={}),
          patch.object(trade, "_manual_two_city_update_city_trade_observation", return_value={}) as observe,
          patch.object(trade, "_manual_two_city_known_account_context", return_value=(None, {}, "", False)),
          patch.object(trade, "_manual_two_city_recalculate_at_station", return_value=False) as recalculate,
          patch.object(trade, "_append_user_log"), patch.object(trade, "_json_payload")):
        if not (resource.register_custom_action("manual_two_city_business_product_scan_complete",
                                                trade.ManualTwoCityBusinessProductScanCompleteAction())
                and resource.register_custom_recognition("manual_two_city_business_market_replan_failed",
                                                         trade.ManualTwoCityBusinessMarketReplanFailedRecognition())):
            raise RuntimeError("Missing scan completion callbacks")
        task = tasker.post_task(start, {end: sink, retry: sink}).wait()
        trace = [node.name for node in task.get().nodes]
        reason = state.get("terminal_reason", "")
        print("Exhausted retry trace", trace)
        stopped = bool(trace == [start, failed, end] and "岚心锦服" in reason and not recalculate.called
                       and observe.called and not observe.call_args.kwargs["mark_read"]
                       and not observe.call_args.kwargs["product_buy_lots"])
        return dict(trace=trace, reason=reason, stopped=stopped)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--source", action="store_true", help="Use checkout code instead of packaged code")
    parser.add_argument("--case", choices=CASES, default="december")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    filename, first_y, rows = CASES[args.case]
    pkg, out, fixture = args.package.resolve(), args.out.resolve(), FIXTURES / filename
    code = ROOT if args.source else pkg
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(out)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ["MAAFW_BINARY_PATH"] = str(pkg / "maafw")
    os.environ["PATH"] = str(pkg / "maafw") + os.pathsep + os.environ["PATH"]
    sys.path[:0] = [str(code), str(code / "agent"), str(ROOT / "tests")]
    import numpy as np
    from maa.controller import CustomController
    from maa.custom_action import CustomAction
    from maa.resource import Resource
    from maa.tasker import Tasker
    from offline_agent import offline_agent_import

    with offline_agent_import():
        from agent import profile_prestige_action as trade
        from maa_resonance.logic import numeric_glyphs, shelf_lot

    for module in (trade, numeric_glyphs, shelf_lot):
        if not Path(module.__file__).resolve().is_relative_to(code):
            raise RuntimeError(f"Unexpected module location: {module.__file__}")
    image = np.zeros((720, 1280, 3), np.uint8)
    with np.load(fixture, allow_pickle=False) as samples:
        for index, (_, _, _, quantity) in enumerate(rows):
            top = first_y + 120 * index
            crop = samples[f"lot{quantity}"]
            if crop.shape != (120, 430, 3) or crop.dtype != np.uint8:
                raise ValueError(f"Invalid shelf crop for row {index + 1}")
            image[top:top+120, 500:930] = crop

    inputs = []
    results = {}
    page = {}

    class Memory(CustomController):
        def connect(self):
            return True

        def request_uuid(self):
            return "shelf-digits"

        def screencap(self):
            return image

        def forbidden(self, *args):
            inputs.append("unexpected input")
            return False

        start_app = stop_app = click = swipe = touch_down = touch_up = touch_move = forbidden
        click_key = input_text = key_down = key_up = scroll = relative_move = shell = forbidden

    class Observe(CustomAction):
        def run(self, ctx, argv):
            frame = ctx.tasker.controller.cached_image
            if not np.array_equal(frame, image):
                raise AssertionError("The controller changed the replay frame")
            page.update(scan_page(trade, ctx, frame, rows))
            for index, (good, y, planned, actual) in enumerate(rows, 1):
                results[f"lot{actual}"] = trade._manual_two_city_read_product_icon_lot_by_row(
                    ctx, 1, index, good, y, image=frame, expected_lot=planned, page_has_digits=True,
                )
            # Keep the first position and estimate. Only the requested title changes.
            results["wrong_title"] = trade._manual_two_city_read_product_icon_lot_by_row(
                ctx, 1, 1, rows[1][0], rows[0][1], image=frame, expected_lot=rows[0][2], page_has_digits=True,
            )
            return True

    if not Tasker.set_log_dir(out):
        raise RuntimeError("Cannot configure Maa log directory")
    controller, resource, tasker = Memory(), Resource(), Tasker()
    if not (controller.post_connection().wait().succeeded
            and resource.post_bundle(pkg / "resource/base").wait().succeeded
            and resource.register_custom_action("observe_shelf", Observe())
            and tasker.bind(resource, controller)
            and resource.override_pipeline({
                "ReadShelf": {"recognition": "DirectHit", "action": "Custom", "custom_action": "observe_shelf"},
            })):
        raise RuntimeError("Cannot initialize the shelf replay")
    completed = tasker.post_task("ReadShelf").wait().succeeded
    failure = failed_scan_route(trade, resource, tasker) if args.case == "mumu-first" else None
    expected = {f"lot{n}": n for _, _, _, n in rows}
    expected["wrong_title"] = None
    observed = {key: row["buy_lot"] for key, row in results.items()}
    files = [fixture, Path(__file__), Path(trade.__file__), Path(numeric_glyphs.__file__),
             Path(shelf_lot.__file__), pkg / "maafw/MaaFramework.dll",
             pkg / "resource/base/pipeline/business/trade/manual_two_city_business.json"]
    template = Path(shelf_lot.__file__).with_name("shelf_digits.npz")
    if template.is_file():
        files.append(template)
    files.extend(pkg / "resource/base/model/ocr" / name for name in ("det.onnx", "rec.onnx", "keys.txt"))
    report = {
        "case": args.case, "source": "checkout" if args.source else "package",
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "completed": completed, "input_count": len(inputs),
        "expected": expected, "observed": observed, "rows": results, "page": page, "missing_lot": failure,
    }
    (out / "records.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf8")
    print("Shelf digits", observed, "page", page.get("lots"), "inputs", len(inputs))
    if (not page.get("completed") or page["lots"] != {name: quantity for name, _, _, quantity in rows}
            or page["stop_reason"] != "all_targets_observed"):
        raise AssertionError(f"Incomplete or incorrect shelf scan, see {out / 'records.json'}")
    if not completed or inputs or observed != expected:
        raise AssertionError(f"Expected {expected}, see {out / 'records.json'}")
    if failure and not failure["stopped"]:
        raise AssertionError(f"Unverified lot incorrectly handled: {failure}")


if __name__ == "__main__":
    main()
