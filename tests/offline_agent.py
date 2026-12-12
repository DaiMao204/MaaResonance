"""Import an action under test without starting the native Maa agent server."""
import sys
from contextlib import contextmanager
from types import SimpleNamespace

_MISSING = object()


def _skip_registration(_name):
    return lambda implementation: implementation


@contextmanager
def offline_agent_import():
    # Importing maa.agent itself switches Maa's client library into server mode.
    # Replace only the registry, leaving the real action, result and resource types
    # intact. Other modules imported in this scope keep their normal identities.
    name = "maa.agent.agent_server"
    previous = sys.modules.get(name, _MISSING)
    registry = SimpleNamespace(
        custom_action=_skip_registration,
        custom_recognition=_skip_registration,
    )
    sys.modules[name] = SimpleNamespace(AgentServer=registry)
    try:
        yield
    finally:
        if previous is _MISSING:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
