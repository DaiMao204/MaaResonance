"""Check recovery's first reverse-IPC screenshot on an in-memory controller.

Use the bundled Python with --package pointing to an unpacked Windows build.
Supply --source . to exercise working-tree agent and pipeline changes instead.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("tmp/recovery-ipc"))
    args = parser.parse_args()
    pkg = args.package.resolve()
    project = args.source.resolve() if args.source else pkg
    bundle = project / ("assets/resource/base" if args.source else "resource/base")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ.update(MAAFW_BINARY_PATH=str(pkg / "maafw"), MAA_RESONANCE_LOG_DIR=str(out / "agent-log"),
                      MAA_RESONANCE_DEBUG_STDOUT_JSON="1", PYTHONDONTWRITEBYTECODE="1")
    import numpy as np
    from maa.tasker import Tasker
    from maa.resource import Resource
    from maa.controller import CustomController
    from maa.agent_client import AgentClient

    class MemoryController(CustomController):
        count = 0

        def connect(self):
            return True

        def request_uuid(self):
            return "offline-recovery"

        def get_features(self):
            return 0

        def screencap(self):
            self.count += 1
            return np.full((720, 1280, 3), 31, dtype=np.uint8)

        def no_input(self, *args):
            raise AssertionError("No input is permitted during recovery replay")

        start_app = stop_app = click = swipe = touch_down = touch_up = touch_move = no_input
        click_key = input_text = key_down = key_up = no_input

    assert Tasker.set_log_dir(out / "host")
    controller = MemoryController()
    assert controller.post_connection().wait().succeeded
    resource = Resource()
    assert resource.post_bundle(bundle).wait().succeeded
    tasker = Tasker()
    assert tasker.bind(resource, controller)
    client = AgentClient()
    assert client.set_timeout(15000) and client.bind(resource)
    child = subprocess.Popen(
        [sys.executable, "-B", "-u", str(project / "agent/main.py"), client.identifier],
        cwd=project, stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        assert client.connect()
        assert client.register_sink(resource, controller, tasker)
        node = "StateRecoveryTapBackFixed002"
        for attempt in (1, 2):
            controller.count = 0
            job = tasker.post_task(node, {node: {"next": [], "post_delay": 0, "pre_delay": 0}}).wait()
            print(f"attempt={attempt} success={job.succeeded} captures={controller.count}", flush=True)
            # One capture for the DirectHit followed by a fresh check inside the
            # agent. Previously the first job stopped before the second capture.
            if not job.succeeded or controller.count != 2:
                return 1
        return 0
    finally:
        if client.connected:
            client.disconnect()
        try:
            child.wait(timeout=6)
        except subprocess.TimeoutExpired:
            child.terminate()
            child.wait(timeout=6)


if __name__ == "__main__":
    raise SystemExit(main())
