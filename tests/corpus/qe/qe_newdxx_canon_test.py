# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""QE's ``us_exx::newdxx_g`` from Fortran, canonicalized: its structure, and its values against gfortran.

dace-fortran builds the kernel from its QE checkpoint (``tests/qe/us_exx/ast_v1_newdxx.f90``). After canonicalization:

* the block ``offset`` and ``realblocksize`` and the block count ``numblock`` are substituted into the indices, and
  no interstate assignment reads the symbol it writes. ``ikb`` and ``jkb`` stay assigned: they add ``ijkb0``, a
  scalar loaded from data, which stays data when an index is computed from it;
* every loop is a map, and the block loop and the atom loop inside it collapse into one 2-D map whose ``deexx`` updates
  are a reduction across blocks;
* the CPF rendering compiles and proves every loop parallel: none is sequential or unknown;
* the canonical SDFG computes what the gfortran build of the source computes.

Needs a dace-fortran checkout in ``DACE_FORTRAN_ROOT`` with dace-fortran installed over this DaCe; the
``dace-fortran`` workflow provides both.
"""

import collections
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import dace
from dace import symbolic
from dace.codegen.cpf import render
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from tests.corpus.parallel_work import parallel_work, sized

pytestmark = [pytest.mark.long, pytest.mark.llvm22]

#: How often a parallel region is entered: may go down, never up. The size of the extents does not matter for it.
REGION_ENTRIES = 2
#: Loops the rendering's header lists as parallel.
PARALLEL_LOOPS = 11
#: Library nodes left: the complex ``DOT_PRODUCT`` stays a BLAS dot; the 3-element ``SUM`` of ``eigqts`` is a loop.
LIBRARY_NODES = {"Dot": 1}
#: Symbols the Fortran recomputes in every iteration of the block loop, from symbols alone.
INDUCTION_VARIABLES = {"offset", "realblocksize", "numblock"}

#: Runs in dace-fortran's checkout, whose ``tests`` package this one shadows: its ``flag='c'`` binding harness of
#: ``newdxx_g``, with the SDFG canonicalized between the frontend and the binding.
VALUES_SCRIPT = """
import ctypes
import sys
from pathlib import Path

import numpy as np
from dace_fortran.bindings.build_fortran_library import build_fortran_library
from dace_fortran.bindings.flatten_plan import FlattenPlan
from dace_fortran.bindings.fortran_interface import build_auto_interface
from dace_fortran.bindings.frozen_signature import refreeze

from dace.transformation.passes.canonicalize.pipeline import canonicalize
from tests._util import build_sdfg
from tests.qe.us_exx import test_newdxx_g_parse as qe

out = Path(sys.argv[1])
_, init, run = qe._compile_reference(out)
init()
vc, deexx, becphi = qe._make_random_inputs()
vc_dace, deexx_dace, becphi_dace = vc.copy(order="F"), deexx.copy(order="F"), becphi.copy(order="F")
initial = deexx.copy()
run(qe._NNR, qe._NGMS, qe._NKB, vc.ctypes.data, deexx.ctypes.data, becphi.ctypes.data)

source = out / "qe.f90"
source.write_text(qe._SRC.read_text())
driver = out / "driver.f90"
driver.write_text(qe._SDFG_DRIVER)
builder = build_sdfg(
    qe._SRC.read_text(), out / "sdfg", name="newdxx_g", entry=qe._ENTRY, character_values={"flag": "c"}
)
plan = FlattenPlan.from_dict(builder.module.get_flatten_plan())
sdfg = builder.build()
sdfg.name = "newdxx_g"
canonicalize(sdfg)
refreeze(sdfg)
library = build_fortran_library(
    sdfg, build_auto_interface(sdfg._fortran_interface_raw, sdfg.name), plan, str(out / "lib"), name="newdxx_lib",
    prelude_sources=[source], extra_sources=[qe._CALLER, driver],
).load()
kernel = library.run_newdxx_g_dace_c
kernel.restype = None
kernel.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 3
kernel(qe._NNR, qe._NGMS, qe._NKB, vc_dace.ctypes.data, deexx_dace.ctypes.data, becphi_dace.ctypes.data)

assert not np.allclose(deexx, initial), "the kernel did no work"
np.testing.assert_allclose(deexx_dace, deexx, rtol=1e-12, atol=1e-12)
"""


def newdxx_source() -> Path:
    root = Path(os.environ.get("DACE_FORTRAN_ROOT", ""))
    assert (root / "dace_fortran").is_dir(), "DACE_FORTRAN_ROOT must name a dace-fortran checkout"
    return root / "tests" / "qe" / "us_exx" / "ast_v1_newdxx.f90"


def canonical_newdxx() -> dace.SDFG:
    import dace_fortran  # Optional: only the dace-fortran workflow installs it

    # The kernel tests its character argument, whose value the frontend has to know
    sdfg = dace_fortran.build_sdfg(
        newdxx_source().read_text(), entry="us_exx::newdxx_g", name="newdxx_canon", character_values={"flag": "c"}
    )
    canonicalize(sdfg)
    return sdfg


def header_loops(code: str, kind: str) -> dict[str, str]:
    """``{loop: reason}`` for every ``sequential`` or ``unknown`` loop the rendering's summary header lists."""
    return dict(re.findall(rf"^//   {kind}: ([^,\n]+), (.*)$", code, re.MULTILINE))


def parallel_loops(code: str) -> list[str]:
    """The loops the rendering's summary header lists as parallel (the legend's ``parallel:`` line is prose)."""
    (names,) = re.findall(r"^//   parallel: ([\w#]+(?:, [\w#]+)*)$", code, re.MULTILINE)
    return names.split(", ")


def test_newdxx_canonical_form_is_collapsed_parallel_and_free_of_induction_variables():
    sdfg = canonical_newdxx()

    assignments = [
        (k, v)
        for nested in sdfg.all_sdfgs_recursive()
        for e in nested.all_interstate_edges()
        for k, v in e.data.assignments.items()
    ]
    assert not INDUCTION_VARIABLES & {name for name, value in assignments}, assignments
    recurrences = [(k, v) for k, v in assignments if k in map(str, symbolic.pystr_to_symbolic(v).free_symbols)]
    assert not recurrences
    assert not INDUCTION_VARIABLES & set(map(str, sdfg.free_symbols))

    assert not [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    work = parallel_work(sdfg, sized(sdfg, 8), every_branch=True)
    assert work.coverage == 1 and work.entries <= REGION_ENTRIES, "\n".join(work.lines())
    assert not work.sequential_loops(), "\n".join(work.lines())
    libraries = collections.Counter(
        type(n).__name__ for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode)
    )
    assert libraries == LIBRARY_NODES

    # The block loop and the atom loop are one map, which updates deexx by a reduction
    ((state, collapsed),) = [
        (s, n) for s in sdfg.states() for n in s.nodes() if isinstance(n, nodes.MapEntry) and len(n.map.params) == 2
    ]
    assert collapsed.map.range[1][1] == symbolic.pystr_to_symbolic("nat - 1")
    # The block count is C's integer division, not the fraction ngm/256 + 255/256
    assert symbolic.integral_index_expression(collapsed.map.range[0][1]), collapsed.map.range
    deexx_writes = [e for e in state.out_edges(state.exit_node(collapsed)) if e.data.data == "deexx"]
    assert [e.data.wcr is not None for e in deexx_writes] == [True]

    code = render(sdfg, language="c").code
    assert re.search(r"^// cpf: proven: all$", code, re.MULTILINE)
    assert not header_loops(code, "sequential") and not header_loops(code, "unknown")
    assert len(parallel_loops(code)) == PARALLEL_LOOPS
    assert "deexx (+)" in re.search(r"^//     reductions into (.*)$", code, re.MULTILINE).group(1)


def test_newdxx_canonical_form_computes_what_gfortran_computes(tmp_path):
    root = str(newdxx_source().parents[3])
    path = os.pathsep.join(p for p in (root, os.environ.get("PYTHONPATH", "")) if p)
    done = subprocess.run(
        [sys.executable, "-c", VALUES_SCRIPT, str(tmp_path)],
        cwd=root,
        env=os.environ | {"PYTHONPATH": path},
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, (done.stdout + done.stderr)[-5000:]


if __name__ == "__main__":
    test_newdxx_canonical_form_is_collapsed_parallel_and_free_of_induction_variables()
