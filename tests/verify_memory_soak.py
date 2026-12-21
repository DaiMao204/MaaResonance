"""Run with the extracted Windows package's python/python.exe -B, in a fresh copy.

The real Agent child processes the HUD recognition over IPC. The host is this
script, not MXU. Frames come only from the two redacted navigation fixtures.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


PACKAGE = Path(sys.executable).resolve().parents[1]
FIXTURE = Path(__file__).resolve().parent / "fixtures/navigation/screens.npz"
MiB = 1024 ** 2


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def graph():
    def node(kind, targets=(), **fields):
        return dict(action="DoNothing", recognition=kind, next=list(targets),
                    on_error=[], pre_delay=0, post_delay=0, timeout=15000, **fields)

    tick, buy, cargo, hud, pause, done = [
        "MemoryProbe" + suffix for suffix in ("Tick", "Buy", "Cargo", "Hud", "Pause", "Done")
    ]
    nodes = {
        tick: node("DirectHit", [buy, cargo, hud, pause], max_hit=12),
        buy: node("OCR", [cargo, hud, pause], expected=["预计买入", "全部买入", "买入总价", "砍价幅度"]),
        cargo: node("OCR", [hud, pause], roi=[1060, 330, 220, 130], expected=[r"\d+\s*[/／]\s*\d+"]),
        hud: node("Custom", [pause], custom_recognition="travel_cruise_hud"),
        pause: node("DirectHit", [tick, done]),
        done: node("DirectHit"),
    }
    nodes[pause]["post_delay"] = 45
    assert all(n["action"] == "DoNothing" and not n["on_error"] and set(n["next"]) <= nodes.keys()
               for n in nodes.values())
    return tick, nodes, [tick, pause] * 12 + [done]


def measure(handle):
    from ctypes import wintypes as wt

    # Win64 PROCESS_MEMORY_COUNTERS_EX and GetProcessHandleCount.
    counters = ct.create_string_buffer(80)
    handles = wt.DWORD()
    proc = wt.HANDLE(handle)
    if not (ct.windll.psapi.GetProcessMemoryInfo(proc, counters, len(counters))
            and ct.windll.kernel32.GetProcessHandleCount(proc, ct.byref(handles))):
        raise ct.WinError()
    return dict(private=round(ct.c_size_t.from_buffer(counters, 72).value / MiB, 4),
                peak=round(ct.c_size_t.from_buffer(counters, 64).value / MiB, 4),
                handles=handles.value)


def sample(agent):
    if agent.poll() is not None:
        raise RuntimeError(f"Agent exited early with {agent.returncode}")
    info = ct.create_string_buffer(104)
    if not ct.windll.psapi.GetPerformanceInfo(info, len(info)):
        raise ct.WinError()
    values = (ct.c_size_t * 10).from_buffer(info, 8)
    free = round((values[1] - values[0]) * values[9] / MiB, 2)
    host, child = measure(-1), measure(int(agent._handle))
    if free < 4096 or host["peak"] + child["peak"] > 2560:
        raise RuntimeError(f"Memory protection stop {free=} {host=} {child=}")
    return dict(host=host, agent=child, free=free, private=host["private"] + child["private"])


def trends(rows):
    if len(rows) < 2:
        return None
    xs = [r["recognitions"] for r in rows]
    result = dict(first=xs[0], last=xs[-1], batches=len(rows))
    for name in ("host", "agent", "total"):
        ys = [(r if name == "total" else r[name])["private"] for r in rows]
        result[name] = dict(first=ys[0], last=ys[-1], peak=max(ys),
                            mib_per_10000=round(10000 * statistics.linear_regression(xs, ys).slope, 4))
    return result


def exercise(args, agent, resource):
    import numpy as np
    from maa.controller import CustomController
    from maa.event_sink import EventSink
    from maa.tasker import Tasker

    class Static(CustomController):
        inputs = 0
        frame = None

        def connect(self):
            return True

        def request_uuid(self):
            return "memory-fixtures"

        def screencap(self):
            return self.frame.copy()

        def forbidden(self, *args):
            self.inputs += 1
            return False

        start_app = stop_app = click = swipe = touch_down = touch_move = touch_up = forbidden
        click_key = key_down = key_up = input_text = scroll = relative_move = shell = forbidden

    class Watch(EventSink):
        count = 0

        def _on_raw_notification(self, handle, msg, details):
            if msg == "Node.Recognition.Starting":
                self.count += 1

    ctrl, sink, tasker = Static(), Watch(), Tasker()
    frames = {}
    with np.load(FIXTURE, allow_pickle=False) as crops:
        for device in ("pc", "adb"):
            frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
            frame[390:680, 100:660] = crops[device + "_drawer"]
            frames[device] = frame
    ctrl.frame = frames["adb"]
    assert ctrl.post_connection().wait().succeeded
    assert tasker.bind(resource, ctrl)
    assert tasker.add_context_sink(sink) is not None
    entry, nodes, expected = graph()
    rows = []
    start = time.monotonic()
    with (args.out / "samples.jsonl").open("x", encoding="utf8") as log:
        while not rows or rows[-1]["seconds"] < args.seconds:
            if (args.out / "STOP").exists():
                raise InterruptedError("Stop requested")
            device = "adb" if len(rows) % 2 == 0 else "pc"
            ctrl.frame = frames[device]
            job = tasker.post_task(entry, nodes).wait()
            assert job.succeeded and ctrl.inputs == 0
            # Read back after the callback, including actual nested template calls.
            current = job.get().nodes
            assert [n.name for n in current] == expected
            assert all(n.completed and n.action.success and n.recognition.hit for n in current)
            batch = len(rows) + 1
            assert sink.count == 85 * batch, (batch, sink.count)
            if batch == 1:
                first_id = job.job_id
            if batch in (128, 129):
                assert (tasker.get_task_detail(first_id) is None) == (batch == 129)
            row = dict(batch=batch, device=device, recognitions=sink.count, inputs=ctrl.inputs,
                       seconds=round(time.monotonic() - start, 3), **sample(agent))
            rows.append(row)
            print(json.dumps(row), file=log, flush=True)
    assert tasker.post_stop().wait().succeeded
    stopped = sample(agent)
    time.sleep(args.idle)
    idle = sample(agent)
    assert ctrl.inputs == 0 and sink.count == rows[-1]["recognitions"]
    assert tasker.post_task("MemoryProbeDone", nodes).wait().succeeded
    assert ctrl.inputs == 0 and sink.count == rows[-1]["recognitions"] + 1
    return dict(first=rows[0], last=rows[-1], steady=trends(rows[128:]),
                last_15_min=trends([r for r in rows if r["seconds"] >= rows[-1]["seconds"] - 900])
                if args.seconds >= 900 else None, stopped=stopped, idle=idle, resumed=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--seconds", type=int, default=3600)
    cli.add_argument("--idle", type=int, default=120)
    args = cli.parse_args()
    if (not __debug__ or not sys.flags.dont_write_bytecode or sys.platform != "win32"
            or ct.sizeof(ct.c_void_p) != 8 or args.seconds <= 0 or args.idle < 0):
        cli.error("Run with the Windows x64 package python.exe -B, no -O")
    dll = PACKAGE / "maafw/MaaFramework.dll"
    assert b"MaaResonanceMemoryV1" in dll.read_bytes()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True)
    os.chdir(args.out)
    os.environ.update(MAAFW_BINARY_PATH=str(dll.parent), MAA_RESONANCE_DEBUG="0",
                      MAA_RESONANCE_LOG_DIR=str(args.out / "agent"))
    from maa.agent_client import AgentClient
    from maa.define import LoggingLevelEnum
    from maa.library import Library
    from maa.resource import Resource
    from maa.tasker import Tasker

    assert Library.framework_libpath.resolve() == dll
    assert Tasker.set_log_dir(args.out / "host")
    assert Tasker.set_stdout_level(LoggingLevelEnum.Error)
    assert Tasker.set_reco_image_cache_limit(64)
    client, resource = AgentClient(), Resource()
    assert resource.post_bundle(PACKAGE / "resource/base").wait().succeeded
    assert client.set_timeout(15000) and client.bind(resource)
    with (args.out / "console.log").open("xb") as log, subprocess.Popen(
        [sys.executable, "-B", "-u", "agent/main.py", client.identifier],
        cwd=PACKAGE, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
        creationflags=subprocess.CREATE_NO_WINDOW,
    ) as agent:
        try:
            assert client.connect() and "travel_cruise_hud" in client.custom_recognition_list
            result = exercise(args, agent, resource)
            assert client.disconnect()
            assert agent.wait(timeout=10) == 0
        finally:
            if agent.poll() is None:
                agent.terminate()
                agent.wait(timeout=10)
    result.update(framework=digest(dll), agent=digest(PACKAGE / "agent/main.py"),
                  fixture=digest(FIXTURE), script=digest(Path(__file__)), agent_exited=True,
                  seconds=args.seconds, idle_seconds=args.idle)
    (args.out / "report.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result))
    if args.seconds >= 3600:
        for key in ("steady", "last_15_min"):
            if not result[key] or result[key]["total"]["mib_per_10000"] > 5:
                raise SystemExit(f"Review {key} growth in report.json")


if __name__ == "__main__":
    main()
