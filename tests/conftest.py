# Copyright 2019-2022 ETH Zurich and the DaCe authors. All rights reserved.
"""
pytest configuration file.
"""

import os

import pytest

import dace


def pytest_configure(config):
    # Errors in the frontend must fail the tests, instead of running the program in the Python interpreter
    dace.Config.set("frontend", "strict_fallback", value=True)


@pytest.hookimpl()
def pytest_terminal_summary(terminalreporter, exitstatus, config):
    # If running MPI tests and a failure has been detected, terminate the process to notify MPI to stop the other ranks
    if config.option.markexpr == "mpi":
        if exitstatus in (pytest.ExitCode.TESTS_FAILED, pytest.ExitCode.INTERNAL_ERROR, pytest.ExitCode.INTERRUPTED):
            os._exit(1)


def pytest_generate_tests(metafunc):
    """
    This method sets up the parametrizations for the custom fixtures
    """
    if "use_cpp_dispatcher" in metafunc.fixturenames:
        metafunc.parametrize(
            "use_cpp_dispatcher",
            [
                pytest.param(True, id="use_cpp_dispatcher"),
                pytest.param(False, id="no_use_cpp_dispatcher"),
            ],
        )
