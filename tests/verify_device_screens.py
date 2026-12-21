"""Use the unpacked package's native Maa OCR on redacted real device crops."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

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
    from maa_resonance.logic import daily_routine as daily

    for module in (daily, sys.modules[ocr_roi.__module__]):
        assert Path(module.__file__).resolve().is_relative_to(pkg)
    assert Tasker.set_log_dir(out)
    regions = {
        "lobby": daily.LOBBY_BOTTOM_RIGHT_ROI,
        "drawer": daily.DRAWER_GRID_ROI,
        "mall": daily.MALL_TOP_BAR_ROI,
        "other": daily.LOBBY_BOTTOM_RIGHT_ROI,
    }
    records = {}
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


if __name__ == "__main__":
    main()
