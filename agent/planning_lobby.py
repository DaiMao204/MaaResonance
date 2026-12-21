"""Read-only transition check shared by island and prison runs."""
from maa.context import Context

from agent.utils.input_guard import sleep_with_stop
from agent.utils.lobby_nav import can_tap_lobby, is_stopping


def wait_for_planning_lobby(context: Context, prefix: str) -> bool:
    """入场核对账号和任务收尾都可能遇到回厅加载，只重新截图核验，不再按返回键。"""
    for attempt in range(5):
        if is_stopping(context) or not sleep_with_stop(context, 0.65):
            return False
        if can_tap_lobby(context, f"{prefix}Wait{attempt}"):
            return True
    return False
