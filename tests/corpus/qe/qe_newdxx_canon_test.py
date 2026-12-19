# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""QE's ``us_exx::newdxx_g`` from Fortran, canonicalized: structure only, nothing is run.

dace-fortran builds the kernel from its QE checkpoint (``tests/qe/us_exx/ast_v1_newdxx.f90``). After canonicalization:

* no induction variable is left: the frontend's per-iteration symbols (``ikb = ijkb0 + ih``, ``jkb``, the block
  ``offset`` and ``realblocksize``, the block count ``numblock``) are substituted into the indices, and no interstate
  assignment reads the symbol it writes;
* every loop is a map, and the block loop and the atom loop inside it collapse into one 2-D map whose ``deexx`` updates
  are a reduction across blocks;
* the CPF rendering compiles and proves every loop parallel: none is sequential or unknown.

Needs a dace-fortran checkout in ``DACE_FORTRAN_ROOT`` with dace-fortran installed over this DaCe; the
``dace-fortran`` workflow provides both.
"""

import collections
import os
import re
from pathlib import Path

import pytest

import dace
from dace import symbolic
from dace.codegen.cpf import render
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize

pytestmark = [pytest.mark.long, pytest.mark.llvm22]

#: Maps after canonicalization (measured 2026-12-03).
MAP_COUNT = 10
#: Loops the rendering's header lists as parallel (measured 2026-12-03).
PARALLEL_LOOPS = 11
#: Library nodes left: the complex ``DOT_PRODUCT`` stays a BLAS dot; the 3-element ``SUM`` of ``eigqts`` is a loop.
LIBRARY_NODES = {"Dot": 1}
#: Symbols the Fortran recomputes in every iteration of the block, atom and projector loops.
INDUCTION_VARIABLES = {"ikb", "jkb", "offset", "realblocksize", "numblock"}


def newdxx_source() -> Path:
    root = Path(os.environ.get("DACE_FORTRAN_ROOT", ""))
    assert (root / "dace_fortran").is_dir(), "DACE_FORTRAN_ROOT must name a dace-fortran checkout"
    return root / "tests" / "qe" / "us_exx" / "ast_v1_newdxx.f90"


def canonical_newdxx() -> dace.SDFG:
    import dace_fortran  # Optional: only the dace-fortran workflow installs it

    sdfg = dace_fortran.build_sdfg(newdxx_source().read_text(), entry="us_exx::newdxx_g", name="newdxx_canon")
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
    entries = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert len(entries) == MAP_COUNT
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


if __name__ == "__main__":
    test_newdxx_canonical_form_is_collapsed_parallel_and_free_of_induction_variables()
