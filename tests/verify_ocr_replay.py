"""Bounded Windows replay on the patched package only, with a virtual controller.

    $p = 'install'
    & "$p/python/python.exe" -B tests/verify_ocr_replay.py --package $p --direct-only --out tmp/lines
    & "$p/python/python.exe" -B tests/verify_ocr_replay.py --package $p --device pc --map $pc --calendar $png --out tmp/map-pc
    & "$p/python/python.exe" -B tests/verify_ocr_replay.py --package $p --device adb --map $adb --calendar $png --out tmp/map-adb

The full matrix needs external 720p BGR .npy station frames with the top
counter ending at y=41, and the check-in PNG with 已领取 near (1041, 594).
The real PC popup can be reused under both resource bundles. The synthetic
variants retain only its claim label or repeat part of the map. Logs may
contain OCR readings. Keep them outside source control. No live game input.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import ctypes as C
from ctypes import wintypes as W
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 * 1024
CHECK = "ManualTwoCityBusinessCloseDailyCheckInForRouteMapReady"
GO = "ManualTwoCityBusinessCloseDailyCheckInForTapGoDestination"
LEGACY = ["每日签到奖励", "DAILY CHECK-IN CALENDAR", "今日奖励", "本月累计签到", "已领取"]
DENSE_GAP = 25
MULTI_GAP = 48


def ocr_rows(detail):
    """Only an explicit empty result is evidence that the recognizer returned no boxes."""
    rows = detail.get("all") if isinstance(detail, dict) else None
    if not isinstance(rows, list):
        return None
    if any(not isinstance(row, dict) or not isinstance(row.get("box"), list) or len(row["box"]) != 4
           for row in rows):
        return None
    return [dict(box=row["box"], text=row.get("text", "")) for row in rows]


def tile_starts(width, gap):
    return range(10, 1270 - width, width + gap)


def expected_stress_boxes(boxes, tile_width, gap, cut):
    """Predict valid ROI intersections independently of the native recognizer."""
    expected = []
    for x, y, w, h in boxes:
        left, top = max(x, 120), max(y, cut)
        width = min(x + w, 1160) - left
        height = min(y + h, cut + 640) - top
        if height >= 6 and 4 <= width <= 32 * height:
            expected.append([left, top, width, height])
    if gap == DENSE_GAP and len(boxes) == 1:
        # The old dense pattern can merge across all tiles. Only a full-span,
        # over-wide clip qualifies as this negative case, never as a multi-row test.
        starts = tile_starts(tile_width, gap)
        x, y, w, h = boxes[0]
        assert len(starts) >= 2 and x < starts[0] + tile_width and x + w > starts[-1], boxes
        clipped_height = min(y + h, cut + 640) - max(y, cut)
        clipped_width = min(x + w, 1160) - max(x, 120)
        assert clipped_height >= 6 and clipped_width > 32 * clipped_height and not expected, boxes
        return []
    assert len(expected) >= 2, (gap, boxes, expected)
    # Require enough valid rows to exercise the native batch budget.
    assert len(expected) * max((w + h - 1) // h for _, _, w, h in expected) > 32, expected
    return expected


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), "utf8")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--direct-only", action="store_true", help="Run only direct OCR on synthetic inputs")
    parser.add_argument("--device", choices=("pc", "adb"))
    parser.add_argument("--map", type=Path)
    parser.add_argument("--calendar", type=Path)
    args = parser.parse_args()
    if not args.direct_only and not (args.device and args.map and args.calendar):
        parser.error("Provide --device, --map and --calendar for the full replay")
    for key in ("package", "out", "map", "calendar"):
        if value := getattr(args, key):
            setattr(args, key, value.resolve())
    return args


def run(args):
    if not __debug__:
        raise RuntimeError("Run without -O")
    sys.path.append(str(ROOT))
    from tools.build_memory_framework import require_marker

    out, pkg = args.out, args.package
    assert Path(sys.executable).resolve() == pkg / "python/python.exe"
    binary = pkg / "maafw"
    require_marker(binary / "MaaFramework.dll")
    framework_hash = sha(binary / "MaaFramework.dll")
    assert framework_hash == sha(pkg / "python/Lib/site-packages/maa/bin/MaaFramework.dll")
    assert not out.is_relative_to(pkg)
    out.mkdir(parents=True, exist_ok=False)
    os.chdir(out)
    os.environ["MAAFW_BINARY_PATH"] = str(binary)
    os.environ["PATH"] = str(binary) + os.pathsep + os.environ["PATH"]
    os.environ["MAA_RESONANCE_LOG_DIR"] = str(out / "agent-log")

    def deny(*_a, **_kw):
        raise AssertionError('Offline replay rejects network')

    socket.socket.connect = socket.create_connection = socket.getaddrinfo = deny
    kernel = C.WinDLL('kernel32', use_last_error=True)
    kernel.CreateJobObjectW.restype = W.HANDLE
    kernel.GetCurrentProcess.restype = W.HANDLE
    kernel.GetModuleHandleW.restype = W.HANDLE
    kernel.GetModuleHandleW.argtypes = [W.LPCWSTR]
    kernel.GetModuleFileNameW.argtypes = [W.HANDLE, W.LPWSTR, W.DWORD]
    kernel.SetInformationJobObject.argtypes = [W.HANDLE, C.c_int, C.c_void_p, W.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [W.HANDLE, W.HANDLE]
    kernel.QueryInformationJobObject.argtypes = [W.HANDLE, C.c_int, C.c_void_p, W.DWORD, C.c_void_p]
    process = W.HANDLE(kernel.GetCurrentProcess())
    job = kernel.CreateJobObjectW(None, None)
    assert job and C.sizeof(C.c_void_p) == 8

    class Limit(C.Structure):
        _fields_ = [('time_limits', C.c_longlong*2), ('flags', W.DWORD), ('min_ws', C.c_size_t),
                    ('max_ws', C.c_size_t), ('active', W.DWORD), ('affinity', C.c_size_t),
                    ('priority', W.DWORD), ('sched', W.DWORD), ('io', C.c_ulonglong*6),
                    ('process_max', C.c_size_t), ('job_max', C.c_size_t),
                    ('process_peak', C.c_size_t), ('job_peak', C.c_size_t)]

    limit = Limit()
    limit.flags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    limit.process_max = 1850 * MIB
    assert C.sizeof(limit) == 144 and Limit.process_max.offset == 112
    assert kernel.SetInformationJobObject(job, 9, C.byref(limit), C.sizeof(limit)), C.get_last_error()
    assert kernel.AssignProcessToJobObject(job, process), C.get_last_error()
    assert kernel.SetPriorityClass(process, 0x4000)

    def peak():
        assert kernel.QueryInformationJobObject(job, 9, C.byref(limit), C.sizeof(limit), None)
        return round(limit.process_peak / MIB, 2)

    def memory():
        info = C.create_string_buffer(80)
        assert C.windll.psapi.GetProcessMemoryInfo(process, info, C.sizeof(info))
        return round(C.c_size_t.from_buffer(info, 72).value / MIB, 2)

    def guard():
        data = C.create_string_buffer(104)
        assert C.windll.psapi.GetPerformanceInfo(data, C.sizeof(data))
        values = (C.c_size_t * 10).from_buffer(data, 8)
        commit_free = (values[1] - values[0]) * values[9] / MIB
        assert commit_free > 5200 and memory() < 1550, (commit_free, memory())
        return round(commit_free, 1)

    def dll_path(name):
        h = kernel.GetModuleHandleW(name)
        buf = C.create_unicode_buffer(4096)
        assert h and kernel.GetModuleFileNameW(h, buf, len(buf)), name
        result = Path(buf.value).resolve()
        assert result.is_relative_to(binary), (name, result)
        return str(result)

    guard()
    sys.path[:0] = [str(pkg), str(pkg/'agent')]
    import numpy as np
    from maa.context import ContextEventSink
    from maa.controller import CustomController
    from maa.resource import Resource
    from maa.tasker import Tasker
    from maa.library import Library
    registry = SimpleNamespace(custom_action=lambda name: lambda impl: impl,
                               custom_recognition=lambda name: lambda impl: impl)
    sys.modules['maa.agent.agent_server'] = SimpleNamespace(AgentServer=registry)
    from agent.route_map_action import RouteMapZoomReady
    from agent.guarded_click_action import GuardedClickAction
    from agent.travel_ocr import TravelRegionOCR, TravelBattleErrorOCR
    from maa.pipeline import JOCR
    from maa.define import LoggingLevelEnum
    import maa_resonance.logic.travel_pickup
    from tools.replay_travel_pickup import read_png
    del sys.modules['maa.agent.agent_server']

    metadata = dict(device=args.device, package=str(pkg), direct_only=args.direct_only,
                    python=sys.executable, sha256=framework_hash, process_cap_mib=1850,
                    initial_commit_free_mib=guard(), framework=Library.version(),
                    openblas_num_threads=os.environ.get("OPENBLAS_NUM_THREADS"),
                    sdk_modules={}, script_sha256=sha(Path(__file__)), png_reader=sha(ROOT/'tools/replay_travel_pickup.py'))
    for key, module in list(sys.modules.items()):
        if key.startswith(('agent.', 'maa_resonance.', 'maa.')) and getattr(module, '__file__', None):
            file = Path(module.__file__).resolve()
            assert file.is_relative_to(pkg), (key, file)
            metadata['sdk_modules'][key] = str(file)
    assert Tasker.set_log_dir(out/'log') and Tasker.set_save_draw(False)
    assert Tasker.set_stdout_level(LoggingLevelEnum.Fatal)
    assert dll_path('MaaFramework.dll') == str((binary/'MaaFramework.dll').resolve())
    assert C.WinDLL(str(binary / 'MaaFramework.dll')).MaaResonanceMemoryV1() == 1

    class Offline(CustomController):
        def connect(self):
            return True

        def request_uuid(self):
            return 'no-input-ocr-' + (args.device or 'direct')

        def screencap(self):
            self.frames += 1
            return self.screen.copy()

        def click(self, x, y):
            self.clicks.append([x, y])
            return self.clicks == self.allowed

        def touch_down(self, c, x, y, p):
            return self.click(x, y)

        def touch_up(self, c):
            return True

        def reject(self, *args):
            self.clicks.append(['forbidden-input'])
            return False

        scroll = relative_move = shell = reject
        start_app = stop_app = swipe = touch_move = click_key = input_text = key_down = key_up = reject

    class Sink(ContextEventSink):
        def on_raw_notification(self, context, msg, d):
            if msg in ('Node.Recognition.Succeeded', 'Node.Recognition.Failed'):
                rows = ocr_rows((d.get('reco_details') or {}).get('detail'))
                if rows is not None:
                    output[d['name']] = rows

    resource, ctl, tasker = Resource(), Offline(), Tasker()
    assert resource.post_bundle(pkg/'resource/base').wait().succeeded
    if args.device == 'pc':
        assert resource.post_bundle(pkg/'resource/pc').wait().succeeded
    for name, cls in [('route_map_zoom_ready', RouteMapZoomReady), ('travel_region_ocr', TravelRegionOCR),
                      ('travel_battle_error_ocr', TravelBattleErrorOCR)]:
        assert resource.register_custom_recognition(name, cls())
    assert resource.register_custom_action('guarded_click',GuardedClickAction())
    assert ctl.post_connection().wait().succeeded and ctl.set_screenshot_target_short_side(720)
    assert tasker.bind(resource, ctl)
    output, results = {}, []
    sink = Sink()
    tasker.add_context_sink(sink)
    graph_file = pkg/'resource/base/pipeline/business/trade/manual_two_city_business.json'
    nodes = json.loads(graph_file.read_text('utf-8-sig'))
    metadata.update(graph_file=str(graph_file), graph_sha256=sha(graph_file),
                    registered=dict(actions=resource.custom_action_list, recognitions=resource.custom_recognition_list),
                    stages={})
    for name in [CHECK, GO]:
        parsed = resource.get_node_data(name)
        assert parsed['recognition']['type'] == 'OCR' and parsed['action']['type'] == 'Click'
        assert parsed['recognition']['param']['expected'] == nodes[name]['recognition']['param']['expected']
        assert parsed['recognition']['param']['roi'] == [120, 40, 1040, 640]
        assert parsed['action']['param']['target'][:2] == [640, 705]
        metadata['stages'][name] = parsed

    def record(**row):
        row.update(after=memory(), peak=peak(), allowed=ctl.allowed, clicks=ctl.clicks)
        with (out / "replay.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        assert row["ok"] and ctl.clicks == ctl.allowed, row
        results.append(row)

    def direct_line(width, height, keep, *, only_rec=True):
        guard()
        ctl.clicks, ctl.allowed = [], []
        before = memory()
        roi = [0, 0, width, height]
        cfg = JOCR(only_rec=only_rec, roi=roi, threshold=0.0)
        task = tasker.post_recognition("OCR", cfg, raw_map).wait()
        assert task.succeeded
        node, = task.get().nodes
        boxes = [list(r.box) for r in node.recognition.all_results]
        record(scene="direct_line", only_rec=only_rec, roi=roi, boxes=boxes, before=before,
               ok=boxes == ([roi] if keep else []))

    # Supplying a bitmap to the direct API never invokes the virtual controller.
    raw_map = np.zeros((720, 1280, 3), dtype=np.uint8)
    if not args.direct_only:
        raw_map = np.load(args.map, allow_pickle=False)
        assert raw_map.shape == (720, 1280, 3) and raw_map.dtype == np.uint8
        daily = read_png(args.calendar)
        assert daily.shape == raw_map.shape and daily.dtype == np.uint8
        metadata.update(map_sha256=sha(args.map), calendar_sha256=sha(args.calendar))
    dump(out / "metadata.json", metadata)
    ctl.frames, ctl.screen = 0, raw_map

    def trial(scene, image, *, stage=CHECK, cut=40, hit=False, legacy=False, shape="full", repeat=0):
        commit_free = guard()
        ctl.screen, ctl.frames, ctl.clicks, ctl.allowed = image, 0, [], [[640, 705]] if hit else []
        output.clear()
        base = dict(action="DoNothing", pre_delay=0, post_delay=0, next=[], on_error=[])
        ocr = dict(base, recognition="OCR", expected=["MissingMemoryProbeText"])
        graph = {"ScopeMiss": dict(base, recognition="DirectHit")}
        chain = ["ScopeA"]
        if shape == "regions":
            graph["ScopeA"] = dict(ocr, roi=[0, 0, 1280, 80])
        else:
            chain.append("ScopeB")
            graph["ScopeA"] = graph["ScopeB"] = ocr
        if shape != "warm":
            effective = deepcopy(nodes[stage])
            effective.update(pre_delay=0, post_delay=0, next=[], on_error=[])
            params = effective["recognition"]["param"]
            if legacy:
                params.update(expected=LEGACY, threshold=.3)
            params["roi"][1] = cut
            graph[stage] = effective
            chain.append(stage)
        if shape == "reverse":
            chain.reverse()
        graph["ScopeStart"] = dict(base, recognition="DirectHit", next=chain + ["ScopeMiss"])
        expected = ["ScopeStart", stage if hit else "ScopeMiss"]
        before = memory()
        start = time.perf_counter()
        task = tasker.post_task("ScopeStart", graph).wait()
        elapsed = round(time.perf_counter() - start, 3)
        ids = [n.name for n in task.get().nodes] if task.succeeded else []
        boxes = [x["box"] for x in output.get(stage, [])]
        thin = [box for box in boxes if box[3] <= 3 and box[2] >= 40]
        assert set(chain).issubset(output), ("Missing OCR details", chain, output.keys())
        record(scene=scene, legacy=legacy, shape=shape, stage=stage, repeat=repeat, cut=cut,
               frame_sha256=hashlib.sha256(image.tobytes()).hexdigest(), duration=elapsed,
               frames=ctl.frames, expected=expected, trace=ids, thin=thin, before=before,
               commit_free=commit_free, ok=task.succeeded and ids == expected and not thin)
        return output.copy()

    def stress(counter, scale, gap):
        x, y, w, h = counter
        tile = np.repeat(raw_map[y-3:y+h+3, x-2:x+w+2], scale, axis=1)
        image = np.full_like(raw_map, 30)
        width = tile.shape[1]
        for i in tile_starts(width, gap):
            image[20:20+len(tile), i:i+tile.shape[1]] = tile
        boxes = [r["box"] for r in trial("pattern", image, shape="warm")["ScopeA"]]
        assert boxes, (scale, gap)
        cut = max(1, min(y + h for x, y, w, h in boxes) - max(6, width // 31 + 1))
        expected = expected_stress_boxes(boxes, width, gap, cut)
        before = peak()
        rows = trial("multi", image, cut=cut)
        # A missing detector result must not look like a rejected over-wide crop.
        for name in ("ScopeA", "ScopeB"):
            same_frame = [r["box"] for r in rows[name]]
            assert same_frame == boxes, (scale, gap, name, same_frame, boxes)
        actual = [r["box"] for r in rows[CHECK]]
        assert actual == expected, (scale, gap, actual, expected)
        delta = round(peak() - before, 2)
        assert delta <= 256, (scale, delta)
        return dict(scale=scale, gap=gap, tile_width=width, detected=boxes, cut=cut,
                    expected=expected, boxes=actual, before=before, peak=peak(), delta=delta)

    summary = dict(device=args.device, direct_only=args.direct_only, dll_sha256=framework_hash)
    if not args.direct_only:
        warm = trial("map", raw_map, shape="warm")
        baseline = peak()
        counter = next(r["box"] for r in warm["ScopeA"]
                       if r["box"][1] + r["box"][3] == 41 and r["box"][2] >= 60)
        for i in range(20):
            trial("map", raw_map, repeat=i + 1)
        for cut in (39, 40, 41):
            trial("map", raw_map, cut=cut, legacy=True)
        for shape in ("regions", "reverse"):
            trial("map", raw_map, shape=shape)
        trial("map", raw_map, stage=GO)
        for dy in (-1, 1, 2):
            trial("map_shift_" + str(dy), np.roll(raw_map, dy, axis=0))
        map_peak = peak()
        assert map_peak - baseline < 256, (baseline, map_peak)
        summary.update(warm_peak=baseline, map_peak=map_peak, map_peak_delta=round(map_peak - baseline, 2),
                       stress=[stress(counter, scale, MULTI_GAP) for scale in (2, 3)],
                       dense=[stress(counter, scale, DENSE_GAP) for scale in (2, 3)])
        claim = np.zeros_like(daily)
        claim[568:620, 1000:1084] = daily[568:620, 1000:1084]
        for stage in [CHECK, GO]:
            trial("checkin", daily, stage=stage, hit=True)
            rows = trial("isolated_claim", claim, stage=stage)
            assert any("已领取" in x["text"] for x in rows["ScopeA"])
            trial("loading", np.zeros_like(daily), stage=stage)

    for w, h, keep in [(65, 1, False), (73, 5, False), (3, 12, False), (193, 6, False),
                       (1280, 10, False), (65, 20, True), (192, 6, True)]:
        direct_line(w, h, keep)
    direct_line(65, 1, False, only_rec=False)
    assert peak() < 1850
    metadata["dlls"] = {name: dll_path(name) for name in
                        ["MaaFramework.dll", "MaaCustomControlUnit.dll", "onnxruntime_maa.dll", "fastdeploy_ppocr_maa.dll"]}
    dump(out / "metadata.json", metadata)
    summary.update(cases=len(results), direct_cases=sum(r["scene"] == "direct_line" for r in results),
                   repeated=sum(r.get("repeat", 0) > 0 for r in results), peak=peak(),
                   negative_inputs=sum(len(r["clicks"]) for r in results if not r["allowed"]),
                   positives=sum(bool(r["allowed"]) for r in results), passed=True)
    dump(out / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    # This Windows replay hosts Maa and NumPy itself, without agent/main.py.
    # Configure this process before either import and preserve caller overrides.
    if sys.platform == "win32":
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    run(parse_args())
