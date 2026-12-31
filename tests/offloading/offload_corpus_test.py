# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The GPU pipeline produces valid SDFGs and code for the npbench kernels. The tests need no GPU.

They run all of ``auto_optimize``, because it chooses the library implementations before it offloads. The tests in
``tests/npbench`` compare the results with numpy.
"""

import importlib
import pathlib
import sys

import pytest
from shared_graphs import cuda_backend

import dace
from dace.transformation.auto.auto_optimize import auto_optimize

#: The modules under ``tests/npbench`` are imported as ``tests.npbench``. This needs the root of the repository on the
#: path.
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
NPBENCH_ROOT = REPO_ROOT / "tests" / "npbench"
sys.path.insert(0, str(REPO_ROOT))

PROGRAM_SUFFIX = "_kernel"


def npbench_programs() -> dict[str, dace.frontend.python.parser.DaceProgram]:
    """Every ``@dace.program`` under ``tests/npbench`` with a name that ends in ``_kernel``, even if its own GPU test is
    disabled."""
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


def test_the_corpus_is_not_empty() -> None:
    """Without programs, the other test in this file would check nothing."""
    assert len(PROGRAMS) > 20, f"expected the npbench corpus, found {len(PROGRAMS)} programs"


@pytest.mark.parametrize("program", PROGRAMS.values(), ids=list(PROGRAMS))
def test_the_offloaded_kernel_validates_and_emits(program: dace.frontend.python.parser.DaceProgram) -> None:
    """The pipeline returns a valid SDFG that generates code."""
    with cuda_backend():
        sdfg = program.to_sdfg()
        parallel = any(
            isinstance(node, (dace.nodes.MapEntry, dace.nodes.LibraryNode)) for node, _ in sdfg.all_nodes_recursive()
        )
        sdfg = auto_optimize(sdfg, dace.dtypes.DeviceType.GPU)
        sdfg.validate()
        # Library calls need no map, so the storage shows whether the pipeline offloaded anything
        on_device = any(desc.storage == dace.StorageType.GPU_Global for _, _, desc in sdfg.arrays_recursive())
        assert on_device == parallel, f"{program.name}: parallel {parallel}, data on the device {on_device}"
        assert sdfg.generate_code(), f"{program.name} generated nothing"


if __name__ == "__main__":
    test_the_corpus_is_not_empty()
    for program in PROGRAMS.values():
        test_the_offloaded_kernel_validates_and_emits(program)
