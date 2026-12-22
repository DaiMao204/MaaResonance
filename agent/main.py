import sys
import os
from pathlib import Path

# Maa imports NumPy transitively. On Windows the default OpenBLAS worker
# pool can commit hundreds of MiB before the first frame. Keep an explicit
# caller setting and leave the host process and OCR provider untouched.
if __name__ == "__main__" and sys.platform == "win32":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from maa.agent.agent_server import AgentServer
from maa.tasker import Tasker

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except AttributeError:
    pass

AGENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import auto_shop_action
from agent import battle_autoplay_action
from agent import clarity_recovery_action
import coop_assault_action
import daily_routine_action
import event_stage_farm_action
import event_story_daily_action
import guarded_click_action
from agent import island_plan_action
from agent import launch_update_action
import mainline_quest_action
import network_guard_action
from agent import prison_plan_action
import profile_prestige_action
import route_map_action
import security_agency_action
import story_skip_action
import team_formation_action
from agent import travel_ocr
from agent import wake_up_action
from agent.utils.error_screenshots import maintain_error_screenshots
from agent.utils.parent_guard import watch_parent
from maa_resonance.logic import profile_parser


def print_runtime_diagnostics():
    numpy_status = "available" if profile_parser.np is not None else "missing"
    print(
        f"Agent runtime: python={sys.executable}, numpy={numpy_status}",
        flush=True,
    )


def main():
    log_dir = os.environ.get("MAA_RESONANCE_LOG_DIR", "./debug")
    Tasker.set_log_dir(log_dir)

    if len(sys.argv) < 2:
        print("Usage: python main.py <socket_id>")
        print("socket_id is provided by AgentIdentifier.")
        sys.exit(1)
        
    socket_id = sys.argv[-1]

    if not AgentServer.start_up(socket_id):
        print(f"Failed to start MaaResonance Agent: {socket_id}", file=sys.stderr)
        sys.exit(2)

    print(f"Agent started: {socket_id}", flush=True)
    print_runtime_diagnostics()
    try:
        with maintain_error_screenshots(Path(log_dir)):
            AgentServer.join()
    finally:
        AgentServer.shut_down()


if __name__ == "__main__":
    with watch_parent():
        main()
