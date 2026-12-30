# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""QE's ``exx_bp::vexx_bp_k_gpu`` from Fortran, canonicalized: structure only, nothing is run.

dace-fortran builds the kernel from its QE checkpoint (``tests/qe/exx_bp/ast_v1_vexx_bp_k_gpu.f90``, with the source
fixes its own parse test applies). After canonicalization:

* the eight FFTW calls stay FFT library nodes, each transforming its buffer in place; the six wave-function transforms
  (``temppsic*`` before the exchange loop, ``result*`` after it) run in no map, in program order;
* the contractions are library nodes: the Coulomb cutoff ``MATMUL`` and newdxx's ``DOT_PRODUCT``; the masked ``SUM``
  of the cutoff test is a reduction, and the band, ``deexx`` and density updates reduce;
* the CPF rendering compiles; the two spherical-harmonics recurrences (``ylmk0``, ``ylm``) are proven sequential, and
  ``UNKNOWN_BOUND`` caps the loops left unknown: a change may lower it, never raise it.

Needs a dace-fortran checkout in ``DACE_FORTRAN_ROOT`` with dace-fortran installed over this DaCe; the
``dace-fortran`` workflow provides both.
"""

import collections
import importlib.util
import os
import re
from pathlib import Path

import pytest

import dace
from dace.codegen.cpf import render
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from tests.corpus.parallel_work import parallel_work, sized

pytestmark = [pytest.mark.long, pytest.mark.llvm22]

#: The size every extent gets for the numbers below, which are of the canonical form with 116 maps (e94b88fc79).
SIZE = 8
#: The share of the work inside parallel regions: may go up, never down. Measured 2026-12-30: 46617 of 46716. The map over
#: ``lmaxq**2 x dfftt_ngm`` is parallel as before, but its size is read from data now, so its 4096 iterations no longer
#: count (50713 of 50811 before).
COVERAGE = 0.9978
#: How often a parallel region is entered: may go down, never up.
REGION_ENTRIES = 262
#: The sequential loops whose length comes from data, with the coverage and the region entries of one iteration, bound
#: like the two above. No other loop may join them: a map over such a range that turns into a loop shows only here.
OPEN_LOOPS = {
    "loop_ii_1018": (0.952, 202),
    # 18 regions with both branches of ``if noncolin`` counted, one of which runs: they were one map that also read the
    # array of the other mode, which is not allocated.
    "loop_ii_567": (0.978, 18),
    "loop_ijt_562": (0.0, 0),
    "while_1101": (0.0, 0),
    "while_390": (0.0, 0),
}
#: Loops after canonicalization (measured 2026-12-24). The exchange loop ``ijt_562`` and the band loop ``ii_567`` are loops: a buffer
#: reads columns that this iteration has not filled, and as maps they would hold the team for a few iterations.
LOOP_COUNT = 16
#: Library nodes after canonicalization: FFTW, the two contractions, the counter scans and their totals, a lifted
#: reduction, the scatter conflict checks guarding the indirect writes, the lifted fills and copies and one ``ALL``.
LIBRARY_NODES = {
    "FFT": 4,
    "IFFT": 4,
    "MatMul": 1,
    "Dot": 1,
    "Scan": 4,
    "Reduce": 4,
    "ScatterConflictCheck": 3,
    "FillLibraryNode": 12,
    "CopyLibraryNode": 9,
    "AllNode": 1,
}
#: Column sections of the result FFTs, which run outside every map; the ``temppsic`` FFTs run in the ``ii`` map.
WAVE_FFT_BUFFERS = {"result_d_section": 1, "result_nc_d_section": 1, "result_nc_d_section_0": 1}
#: Loops the rendering's header lists as parallel, rendered with the libraries of the ``dace-fortran`` workflow (no
#: FFTW): may go up, never down. Below the earlier 214 only by dead gamma-only branches, a dropped copy and two fused
#: fills.
PARALLEL_LOOPS = 207
#: ``#pragma omp parallel for`` lines of the same rendering: may go up, never down, so that no kernel loses its threads
#: unseen. Counted without FFTW as well.
THREADED_LOOPS = 87
#: Loops the rendering lists as unknown (measured 2026-12-24): may go down, never up. ``ijt_1`` and ``ii_2``, the
#: rendering's names of the two loops above, are among them.
UNKNOWN_BOUND = 7
#: Loops of the spherical harmonics proven sequential, per array: each degree reads the one before.
RECURRENCE_PROOFS = {"ylmk0": 1, "ylm": 1}
#: Containers the rendering reduces into: the band and pseudopotential updates. The cutoff test's masked sum has three
#: terms and runs sequentially.
REDUCTIONS = {"rhoc", "qgm", "deexx", "result_d", "big_result"}

FFT_INTERFACES_EMPTY = re.compile(
    r"MODULE fft_interfaces\s*\n"
    r"  IMPLICIT NONE\s*\n"
    r"  INTERFACE invfft\s*\n  END INTERFACE\s*\n"
    r"  INTERFACE fwfft\s*\n  END INTERFACE\s*\n"
    r"END MODULE fft_interfaces\s*\n"
)

#: The FFTXlib interfaces the pruned checkpoint leaves empty, as dace-fortran's ``test_vexx_bp_k_gpu_parse`` restores
#: them, after ``fft_types`` so that their ``USE`` resolves.
FFT_INTERFACES = """MODULE fft_interfaces
  USE fft_types, ONLY: fft_type_descriptor
  USE fft_param, ONLY: DP
  IMPLICIT NONE
  INTERFACE invfft
     SUBROUTINE invfft_y(fft_kind, f, dfft, howmany)
       USE fft_types, ONLY: fft_type_descriptor
       USE fft_param, ONLY: DP
       IMPLICIT NONE
       CHARACTER(LEN=*), INTENT(IN) :: fft_kind
       TYPE(fft_type_descriptor), INTENT(IN) :: dfft
       INTEGER, OPTIONAL, INTENT(IN) :: howmany
       COMPLEX(DP) :: f(:)
     END SUBROUTINE invfft_y
  END INTERFACE
  INTERFACE fwfft
     SUBROUTINE fwfft_y(fft_kind, f, dfft, howmany)
       USE fft_types, ONLY: fft_type_descriptor
       USE fft_param, ONLY: DP
       IMPLICIT NONE
       CHARACTER(LEN=*), INTENT(IN) :: fft_kind
       TYPE(fft_type_descriptor), INTENT(IN) :: dfft
       INTEGER, OPTIONAL, INTENT(IN) :: howmany
       COMPLEX(DP) :: f(:)
     END SUBROUTINE fwfft_y
  END INTERFACE
END MODULE fft_interfaces
"""


def qe_root() -> Path:
    root = Path(os.environ.get("DACE_FORTRAN_ROOT", ""))
    assert (root / "dace_fortran").is_dir(), "DACE_FORTRAN_ROOT must name a dace-fortran checkout"
    return root / "tests" / "qe"


def vexx_source() -> str:
    """The checkpoint with its FFT interfaces restored and the ``qvan2`` COMPLEX-as-REAL dummy made conforming."""
    root = qe_root()
    spec = importlib.util.spec_from_file_location("qe_conforming", root / "_conforming.py")
    conforming = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conforming)
    source, removed = FFT_INTERFACES_EMPTY.subn("", (root / "exx_bp" / "ast_v1_vexx_bp_k_gpu.f90").read_text(), count=1)
    if removed:
        source, inserted = re.subn(r"(END MODULE fft_types\s*\n)", r"\1" + FFT_INTERFACES, source, count=1)
        assert inserted == 1, "the checkpoint has no END MODULE fft_types to restore the FFT interfaces after"
    return conforming.apply_rewrites(source, conforming.QVAN2_REWRITES)


def canonical_vexx() -> dace.SDFG:
    import dace_fortran  # Optional: only the dace-fortran workflow installs it

    sdfg = dace_fortran.build_sdfg(vexx_source(), entry="exx_bp::vexx_bp_k_gpu", name="vexx_canon")
    canonicalize(sdfg)
    return sdfg


def in_a_map(node: nodes.Node, state: dace.SDFGState) -> bool:
    """Whether ``node`` runs inside a map, in its own SDFG or through the nested SDFGs around it."""
    while True:
        if state.entry_node(node) is not None:
            return True
        if state.sdfg.parent_nsdfg_node is None:
            return False
        node, state = state.sdfg.parent_nsdfg_node, state.sdfg.parent


def header_loops(code: str, kind: str) -> dict[str, str]:
    """``{loop: reason}`` for every ``sequential`` or ``unknown`` loop the rendering's summary header lists."""
    return dict(re.findall(rf"^//   {kind}: ([^,\n]+), (.*)$", code, re.MULTILINE))


def parallel_loops(code: str) -> list[str]:
    """The loops the rendering's summary header lists as parallel (the legend's ``parallel:`` line is prose)."""
    (names,) = re.findall(r"^//   parallel: ([\w#]+(?:, [\w#]+)*)$", code, re.MULTILINE)
    return names.split(", ")


def test_vexx_canonical_form_keeps_fftw_lifts_contractions_and_proves_its_loops():
    sdfg = canonical_vexx()

    work = parallel_work(sdfg, sized(sdfg, SIZE), every_branch=True)
    report = "\n".join(work.lines())
    assert work.coverage >= COVERAGE and work.entries <= REGION_ENTRIES, report
    open_loops = work.sequential_loops()
    assert open_loops.keys() <= OPEN_LOOPS.keys(), report
    for name, iteration in open_loops.items():
        coverage, entries = OPEN_LOOPS[name]
        assert iteration.coverage >= coverage and iteration.entries <= entries, f"{name}\n{report}"
    loops = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    assert len(loops) == LOOP_COUNT
    libraries = [(n, state) for n, state in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode)]
    assert collections.Counter(type(n).__name__ for n, state in libraries) == LIBRARY_NODES

    ffts = [(n, state) for n, state in libraries if type(n).__name__ in ("FFT", "IFFT")]
    for node, state in ffts:
        (source,) = {e.data.data for e in state.in_edges(node)}
        (target,) = {e.data.data for e in state.out_edges(node)}
        assert source == target, f"{node.label} is no longer in place: {source} -> {target}"
    wave = collections.Counter(
        e.data.data for node, state in ffts if not in_a_map(node, state) for e in state.out_edges(node)
    )
    assert wave == WAVE_FFT_BUFFERS

    code = render(sdfg, language="c").code
    assert len(parallel_loops(code)) >= PARALLEL_LOOPS
    threaded = len(re.findall(r"^\s*#pragma omp parallel for", code, re.MULTILINE))
    assert threaded >= THREADED_LOOPS, threaded
    sequential = header_loops(code, "sequential").values()
    proofs = {
        name: sum(reason.startswith(f"proven dependence on {name}[") for reason in sequential)
        for name in RECURRENCE_PROOFS
    }
    assert proofs == RECURRENCE_PROOFS, sequential
    unknown = header_loops(code, "unknown")
    assert len(unknown) <= UNKNOWN_BOUND, unknown
    reductions = {
        name.removesuffix(" (+)")
        for name in re.search(r"^//     reductions into (.*)$", code, re.MULTILINE)[1].split(", ")
    }
    assert REDUCTIONS <= reductions, reductions


if __name__ == "__main__":
    test_vexx_canonical_form_keeps_fftw_lifts_contractions_and_proves_its_loops()
