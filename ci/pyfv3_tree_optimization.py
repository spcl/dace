# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Pytest plugin that also runs the pyFV3 regression tests with NDSL's schedule tree optimizations.

NDSL can optimize a program with its own passes on schedule trees, which is off by default
(``NDSL_STREE_OPT``). These passes, and the trees that gt4py creates, depend on the structure of the
trees, so changes to schedule trees in DaCe can break them even if the tests of DaCe pass.

With the option ``--with_tree_optimization``, this plugin runs every test twice in the same process:
as configured, and with the optimizations for parallel execution. By default, NDSL optimizes for one
thread and converts all maps to loops, so that only the second run finds errors in parallel maps (e.g.,
threads that share a transient).

Parsing the program is slow and does not depend on the optimizations, so the second run starts from a
copy of the SDFG that the first run parsed. The runs are separate tests, whose names end with
``as_configured`` and ``tree_optimization``. They also fail if DaCe warns that a container cannot be
allocated where the tree does it, as the numerical results are often correct nevertheless.

Usage: put this directory on ``PYTHONPATH`` and pass ``-p pyfv3_tree_optimization`` to pytest.
"""

import copy
import gc
import warnings
from collections.abc import Iterator

# ndsl refuses to be imported once gt4py's configuration has been read, so it goes first
import ndsl.dsl  # noqa: F401
import pytest
from ndsl import OptimizationConfig
from ndsl.dsl.dace import orchestration
from ndsl.dsl.dace.builder import builder
from ndsl.dsl.dace.dace_executable import DACE_EXECUTABLE_CACHE
from ndsl.dsl.optimization_config import OptimizationHint, OptimizationOption

import dace

MODES = ("as_configured", "tree_optimization")

# Warnings of DaCe about containers whose allocation does not fit their uses, which the program did not ask for
ALLOCATION_WARNINGS = (
    'Container ".*" cannot have the lifetime',
    'Container ".*" is accessed outside of the dataflow scope that allocates it',
)

_original_parse = builder.parse_sdfg
_original_optimize = builder.optimize_full_program_sdfg


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--with_tree_optimization",
        action="store_true",
        help="Run every test a second time, with the schedule tree optimizations of NDSL for parallel execution",
    )


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "optimization_mode" in metafunc.fixturenames:
        modes = MODES if metafunc.config.getoption("with_tree_optimization") else MODES[:1]
        # The session scope groups the tests by mode
        metafunc.parametrize("optimization_mode", modes, indirect=True, scope="session")


@pytest.fixture(scope="session")
def parsed_sdfgs() -> dict[str, dace.SDFG]:
    """The parsed SDFG of every program by its name, before any optimization."""
    return {}


@pytest.fixture(scope="session", autouse=True)
def optimization_mode(request: pytest.FixtureRequest, parsed_sdfgs: dict[str, dace.SDFG]) -> Iterator[str]:
    """Runs the tests in the given mode. NDSL builds every program again for each mode."""
    mode = request.param
    if not request.config.getoption("with_tree_optimization"):
        yield mode
        return

    def parse_once(program, *args, **kwargs):
        if program.name in parsed_sdfgs:
            print(f"Reusing the parsed SDFG of {program.name}")
        else:
            parsed_sdfgs[program.name] = _original_parse(program, *args, **kwargs)
        return copy.deepcopy(parsed_sdfgs[program.name])

    def optimize_in_mode(sdfg, config, optimization_config, *args, **kwargs):
        if mode == "tree_optimization":
            optimization_config = copy.deepcopy(optimization_config or OptimizationConfig.get_default())
            optimization_config.stree.enabled = True
            optimization_config.hint = OptimizationHint.PARALLEL
            optimization_config.serial_cpu_vectorization.enabled = OptimizationOption.DO_NOT_APPLY
        with warnings.catch_warnings():
            for message in ALLOCATION_WARNINGS:
                warnings.filterwarnings("error", message=message)
            return _original_optimize(sdfg, config, optimization_config, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(builder, "parse_sdfg", parse_once)
        patch.setattr(builder, "optimize_full_program_sdfg", optimize_in_mode)
        yield mode

    # Forget the executables of this mode. Both modes build into the same folder, so unload the libraries as well
    DACE_EXECUTABLE_CACHE.clear()
    for program in orchestration._LazyComputepathMethod.bound_callables.values():
        program._exe = None
    gc.collect()
