# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Hooks named in the configuration land in the list of the call they are configured for."""

from contextlib import AbstractContextManager, contextmanager
from unittest import mock

import pytest

from dace import config, hooks

EVENTS: list[str] = []


@contextmanager
def marker(*args, **kwargs):
    EVENTS.append("enter")
    yield
    EVENTS.append("exit")


class Marker(AbstractContextManager):
    def __init__(self, *args):
        pass

    def __enter__(self):
        EVENTS.append("enter")

    def __exit__(self, *exc):
        EVENTS.append("exit")


def plain(*args):
    EVENTS.append("enter")


def installed(compiled: str) -> tuple[int, int]:
    """How many SDFG call hooks and compiled SDFG call hooks installing ``compiled`` from the configuration adds."""
    values = {"call_hooks": "", "compiled_sdfg_call_hooks": compiled}
    before = len(hooks._SDFG_CALL_HOOKS), len(hooks._COMPILED_SDFG_CALL_HOOKS)
    with (
        mock.patch.object(config.Config, "get", side_effect=lambda *key: values[key[-1]]),
        mock.patch.object(config.Config, "get_bool", return_value=False),
    ):
        hooks._install_hooks_from_config()
    added = len(hooks._SDFG_CALL_HOOKS) - before[0], len(hooks._COMPILED_SDFG_CALL_HOOKS) - before[1]
    del hooks._SDFG_CALL_HOOKS[before[0] :]
    del hooks._COMPILED_SDFG_CALL_HOOKS[before[1] :]
    return added


# Reproducer: compiled_sdfg_call_hooks were registered as SDFG call hooks
def test_a_configured_compiled_call_hook_is_a_compiled_call_hook():
    assert installed(f"{__name__}.marker") == (0, 1)


# Reproducer: the configured hook was called once and the context manager it returned was never entered
@pytest.mark.parametrize(
    "hook, expected",
    [("marker", ["enter", "event", "exit"]), ("Marker", ["enter", "event", "exit"]), ("plain", ["enter", "event"])],
)
def test_a_configured_hook_wraps_the_event(hook, expected):
    EVENTS.clear()
    with hooks._as_context_manager(globals()[hook])(None):
        EVENTS.append("event")
    assert EVENTS == expected


if __name__ == "__main__":
    test_a_configured_compiled_call_hook_is_a_compiled_call_hook()
    test_a_configured_hook_wraps_the_event("marker", ["enter", "event", "exit"])
    test_a_configured_hook_wraps_the_event("Marker", ["enter", "event", "exit"])
    test_a_configured_hook_wraps_the_event("plain", ["enter", "event"])
