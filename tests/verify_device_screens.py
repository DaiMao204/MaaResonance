"""Use the unpacked package's native Maa OCR on redacted real device crops."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pkg, out = args.package.resolve(), args.out.resolve()
    fixtures = Path(__file__).resolve().parent / "fixtures" / "navigation"
    out.mkdir(exist_ok=True, parents=True)
    os.environ["MAAFW_BINARY_PATH"] = str(pkg / "maafw")
    os.environ["PATH"] = str(pkg / "maafw") + os.pathsep + os.environ["PATH"]
    sys.path[:0] = [str(pkg), str(pkg / "agent")]
    os.chdir(out)
    from maa.controller import CustomController
    from maa.custom_action import CustomAction
    from maa.resource import Resource
    from maa.tasker import Tasker
    from agent.utils.action_helpers import ocr_roi
    from agent.utils.recognition import _ocr_entries
    from maa_resonance.logic import daily_routine as daily
    from maa_resonance.logic import trade_cart

    for module in (daily, trade_cart, sys.modules[ocr_roi.__module__]):
        assert Path(module.__file__).resolve().is_relative_to(pkg)
    assert Tasker.set_log_dir(out)
    regions = {
        "lobby": daily.LOBBY_BOTTOM_RIGHT_ROI,
        "drawer": daily.DRAWER_GRID_ROI,
        "mall": daily.MALL_TOP_BAR_ROI,
        "other": daily.LOBBY_BOTTOM_RIGHT_ROI,
    }
    records = {}
    cart_roi = [1070, 360, 210, 72]
    cart_reads = {}
    image = np.zeros((720, 1280, 3), np.uint8)

    class Memory(CustomController):
        def connect(self):
            return True

        def request_uuid(self):
            return "screens"

        def screencap(self):
            return image

        def fail(self, *args):
            raise AssertionError("Replay must not send input")

        start_app = stop_app = click = swipe = touch_down = touch_up = touch_move = click_key = fail
        input_text = key_down = key_up = fail

    class Observe(CustomAction):
        def run(self, ctx, argv):
            if page == "cart":
                cart_reads[key] = ocr_roi(ctx, ctx.tasker.controller.cached_image, "ReadCart", cart_roi,
                                          include_score=True)
                return True
            entries = ocr_roi(ctx, ctx.tasker.controller.cached_image, "ReadScreen", regions[page], include_score=True)
            matches = {
                "lobby": daily.is_lobby_entries(entries, min_landmarks=2),
                "drawer": daily.is_drawer_entries(entries),
                "mall": daily.is_mall_top_bar_entries(entries, min_landmarks=2),
            }
            records[key] = {"entries": entries, "matches": [k for k, yes in matches.items() if yes]}
            return True

    controller, resource, tasker = Memory(), Resource(), Tasker()
    assert controller.post_connection().wait().succeeded
    assert resource.post_bundle(pkg / "resource/base").wait().succeeded
    assert resource.register_custom_action("observe", Observe())
    assert tasker.bind(resource, controller)
    assert resource.override_pipeline({
        "ScreenTest": {"recognition": "DirectHit", "action": "Custom", "custom_action": "observe"},
    })
    with np.load(fixtures / "screens.npz", allow_pickle=False) as samples:
        assert set(samples.files) == {f"{d}_{p}" for d in ("pc", "adb") for p in regions}
        for key in samples.files:
            page = key.split("_")[1]
            x, y, w, h = regions[page]
            image.fill(0)
            image[y:y+h, x:x+w] = samples[key]
            assert tasker.post_task("ScreenTest").wait().succeeded
            print(key, records[key]["matches"], [e["text"] for e in records[key]["entries"]])
    (out / "records.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), "utf8")
    for key, record in records.items():
        expected = key.split("_")[1]
        assert record["matches"] == ([] if expected == "other" else [expected]), key

    # Keep only the isolated cargo pixels. Replay the original wide-crop
    # boxes and require the packaged detector to resolve the same field.
    fields = fixtures.parent / "numeric_ocr"
    orders = json.loads((fields / "checkout_load.json").read_text("utf8"))
    page = "cart"
    x, y, w, h = cart_roi
    with np.load(fields / "checkout_load.npz", allow_pickle=False) as samples:
        assert set(samples.files) == set(orders) == {"mumu_013359", "mumu_014307"}
        for key, order in orders.items():
            image.fill(0)
            image[y:y+h, x:x+w] = samples[key]
            raw = SimpleNamespace(reco_detail=SimpleNamespace(all_results=order["checkout"]))
            row = sorted((e for e in _ocr_entries(raw, include_score=True)
                          if x <= e["center_x"] < x + w and 376 <= e["center_y"] < 420), key=lambda e: e["x"])
            candidate = trade_cart.overlapping_cart(row, image, buying=True, initial=12,
                                                    capacity=1254, selected=12 + sum(order["loads"].values()))
            assert candidate == (12, 1242, 1254), key
            assert tasker.post_task("ScreenTest").wait().succeeded
            probe = sorted(cart_reads[key], key=lambda e: e["x"])
            print(key, [e["text"] for e in row], [e["text"] for e in probe])
            assert trade_cart.confirm_cart_probe(probe, candidate, buying=True), key
            assert not trade_cart.confirm_cart_probe(probe, (12, 1241, 1254), buying=True), key
    (out / "cart.json").write_text(json.dumps(cart_reads, indent=2, ensure_ascii=False), "utf8")


if __name__ == "__main__":
    main()
