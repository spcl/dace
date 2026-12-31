# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The GPU pipeline over the npbench kernels, up to the compiler: ``validate`` and ``generate_code`` need no GPU.

The whole ``auto_optimize`` pipeline runs, not the pass alone, because it picks library implementations before it
offloads. Numerical agreement with numpy stays in ``tests/npbench``, behind ``-m gpu``.
"""

import contextlib
import importlib
import pathlib
from collections.abc import Iterator

import pytest

import dace
from dace.codegen import common
from dace.transformation.auto.auto_optimize import auto_optimize

#: ``tests/npbench`` is a directory of test files, not a package: its modules are the namespace package
#: ``tests.npbench``, importable from the repository root.
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
NPBENCH_ROOT = REPO_ROOT / "tests" / "npbench"

PROGRAM_SUFFIX = "_kernel"


def npbench_programs() -> dict[str, dace.frontend.python.parser.DaceProgram]:
    """Every ``@dace.program`` under ``tests/npbench``, also the ones whose own GPU test is disabled upstream."""
    found = {}
    for path in sorted(NPBENCH_ROOT.rglob("*_test.py")):
        module = importlib.import_module(".".join(path.relative_to(REPO_ROOT).with_suffix("").parts))
        for attr in sorted(module.__dict__):
            if not attr.endswith(PROGRAM_SUFFIX):
                continue
            obj = module.__dict__[attr]
            if isinstance(obj, dace.frontend.python.parser.DaceProgram):
                found[f"{path.stem}-{attr}"] = obj
    return found


PROGRAMS = npbench_programs()


@contextlib.contextmanager
def cuda_backend() -> Iterator[None]:
    """The backend whatever this machine has: with another one, or none, some library nodes fall back to a CPU library,
    which cannot use the device memory they get. The backend is cached, so the cache is cleared on both ends."""
    with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
        common.get_gpu_backend.cache_clear()
        try:
            yield
        finally:
            common.get_gpu_backend.cache_clear()


def test_the_corpus_is_not_empty() -> None:
    """A collection bug would otherwise turn this whole file into a silent no-op."""
    assert len(PROGRAMS) > 20, f"expected the npbench corpus, found {len(PROGRAMS)} programs"


@pytest.mark.parametrize("program", PROGRAMS.values(), ids=list(PROGRAMS))
def test_the_offloaded_kernel_validates_and_emits(program: dace.frontend.python.parser.DaceProgram) -> None:
    """The GPU pipeline leaves a graph that validates and generates code."""
    with cuda_backend():
        sdfg = program.to_sdfg()
        parallel = any(
            isinstance(node, (dace.nodes.MapEntry, dace.nodes.LibraryNode)) for node, _ in sdfg.all_nodes_recursive()
        )
        sdfg = auto_optimize(sdfg, dace.dtypes.DeviceType.GPU)
        sdfg.validate()
        # A library call on the device is no kernel, so the storage tells whether anything was offloaded
        on_device = any(desc.storage == dace.StorageType.GPU_Global for _, _, desc in sdfg.arrays_recursive())
        assert on_device == parallel, f"{program.name}: parallel {parallel}, data on the device {on_device}"
        assert sdfg.generate_code(), f"{program.name} generated nothing"


if __name__ == "__main__":
    test_the_corpus_is_not_empty()
    for program in PROGRAMS.values():
        test_the_offloaded_kernel_validates_and_emits(program)
