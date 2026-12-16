# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Shared helpers for the corpus parallelism tests: the CPU canonicalize knob set (:func:`cpu_params`), the
structural counters (:func:`count`, :func:`guarded_fallback_loops`), the corpus cases (:data:`CORPORA`: polybench,
tsvc, tsvc_2_5, each a fresh SDFG and an output check against the corpus reference) and the pipeline configurations
under comparison (:func:`apply_config`).

A loop that is only the sequential fallback of a runtime guard ``if cond: <Map> else: <seq loop>``
(``VersionUnder*Premises`` / ``ScatterToGuardedMaps``) is not counted as sequential: the kernel was parallelized,
under a predicate.
"""

import os

# Pin a deterministic, single-threaded, no-MPI-init run before DaCe/OpenMP load,
# so the value-preserving assertions never flake on thread races or MPI probes.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

from collections.abc import Callable

import dace
from dace import dtypes
from dace.libraries.standard.nodes import Reduce
from dace.libraries.standard.nodes.scan import Scan
from dace.sdfg import nodes as nd
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.auto.auto_optimize import auto_optimize

# Import canonicalize FIRST -- it is the clean entry that fully loads the
# passes.vectorization + interstate packages in the right order. Importing
# ``dace.transformation.interstate`` before canonicalize can trip a circular
# import through the vectorization pipeline's top-level interstate import.
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.canonicalize.premises.assume_symbol_constraints import is_assumption_guard_block
from dace.transformation.passes.cpu_specialization.pipeline import cpu_specialize
from dace.transformation.passes.parallelization_prep import DEFAULT_PEEL_LIMIT
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim
from tests.corpus import corpus_suite as _CS
from tests.corpus.polybench import polybench as _PB
from tests.corpus.tsvc import tsvc as _TS
from tests.corpus.tsvc_2_5 import tsvc_2_5 as _T25

#: The correct CPU canonicalize parameters (the numerical gate's ``_CPU`` set).
#: ``peel_limit`` is overridable for the peel study (default: ``DEFAULT_PEEL_LIMIT``); the rest are the CPU defaults.

# Every corpus compares through ``polybench.outputs_match``, whose tolerance is DTYPE-AWARE:
# integers and bools exactly, fp32 with an fp32-appropriate tolerance, fp64 tightly. A single
# global tolerance is wrong across a corpus that mixes precisions, and skipping integer arrays --
# which the tsvc / tsvc_2_5 checkers used to do -- drops OUTPUTS, not just gather indices: the
# argmax and early-exit kernels exist to test index capture, and their index went unchecked.


def cpu_params(peel_limit: int = DEFAULT_PEEL_LIMIT) -> dict:
    return dict(target="cpu", peel_limit=peel_limit, interchange_carry_with_map=True, scatter_to_guarded_maps=True)


# #
# Structural counters.                                                         #
# #
#: Column names of :func:`count`, in order -- the single source of truth for the
#: report width, so a new counter needs no second literal kept in sync.
COUNTERS = ("loops", "inmap", "maps", "reduce", "scan", "libnode", "states", "guards")


def in_parallel_scope(loop: LoopRegion) -> bool:
    """Whether ``loop`` is the BODY of parallel work rather than residual sequential work.

    A tiled or skewed nest keeps sequential loops on purpose: the wavefront form of
    ``aa[j, i] = aa[j, i - 1] + aa[j - 1, i]`` (TSVC s2111) is one sequential loop over the
    diagonals, a parallel Map over the tiles on a diagonal, and two loops WITHIN each tile that
    only ever run inside that Map. Charging those inner loops as residual sequential says the
    kernel got less parallel when it went from a fully serial nest to a tiled wavefront -- the same
    mistake :func:`guarded_fallback_loops` already corrects for guarded fallbacks.

    A map scope can only hold a LoopRegion through a NestedSDFG, so walk out of the nesting and ask
    whether any enclosing scope is a Map that is not ``Sequential`` (a Sequential schedule is the
    CPU specialization deciding to serialize, so it buys no parallelism here).
    """
    sd = loop.sdfg
    while sd is not None and sd.parent_nsdfg_node is not None:
        state = sd.parent
        entry = state.entry_node(sd.parent_nsdfg_node)
        while entry is not None:
            if isinstance(entry, nd.MapEntry) and entry.map.schedule != dtypes.ScheduleType.Sequential:
                return True
            entry = state.entry_node(entry)
        sd = sd.parent_sdfg
    return False


def count(sdfg) -> list[int]:
    """``[loops, maps, reduces, scans, libnodes, states, guards]`` structural counts.

    ``states`` tracks the standing invariant that an SDFG carries as few states as
    possible, so a fusion/coalesce regression is visible and not just inferred from
    the map count. Counted over nested SDFGs, matching the node counters' scope.

    ``guards`` counts the assumption-guard states canonicalization appends last. They
    are infrastructure, not payload, and every kernel gains one, so a raw ``states``
    delta reads as fusion regression when it is only the guard: ``states - guards`` is
    the number to compare against the baseline.
    """
    # Count loops at the SAME scope as the node counters below: ``all_control_flow_regions``
    # defaults to ``recursive=False``, which crosses nested REGIONS but not nested SDFGs, while
    # ``all_nodes_recursive`` does cross them. Left asymmetric, a sequential loop that ended up
    # inside a nested SDFG vanished from the metric while its Maps still counted -- polybench
    # ``deriche`` reported 0 residual sequential loops when it actually has 4.
    all_loops = [
        cfr for sd in sdfg.all_sdfgs_recursive() for cfr in sd.all_control_flow_regions() if isinstance(cfr, LoopRegion)
    ]
    loops = len(all_loops)
    inmap = sum(1 for lp in all_loops if in_parallel_scope(lp))
    maps = sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nd.MapEntry))
    reduces = sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Reduce))
    scans = sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Scan))
    # Work lifted into a LibraryNode (a MatMul, a BLAS call) is neither a loop nor a Map, so
    # without this column a fully-lifted kernel reads as "0 maps" -- i.e. as a parallelization
    # failure -- when the work simply moved somewhere the other counters do not look. polybench
    # ``trisolv`` is the case: its inner product is a MatMul libnode. Reduce/Scan are
    # LibraryNodes too and already have their own columns, so they are excluded here.
    libnodes = sum(
        1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nd.LibraryNode) and not isinstance(n, (Reduce, Scan))
    )
    all_states = [st for sd in sdfg.all_sdfgs_recursive() for st in sd.states()]
    guards = sum(1 for st in all_states if is_assumption_guard_block(st))
    return [loops, inmap, maps, reduces, scans, libnodes, len(all_states), guards]


def guarded_fallback_loop_set(sdfg) -> list[LoopRegion]:
    """The LoopRegions that are the sequential FALLBACK of a conditional-parallelization
    guard ``if cond: <Map> else: <seq loop>``.

    Such a loop means the kernel WAS parallelized under a runtime predicate, so it must
    count as a parallelized map, not a residual sequential loop. A fallback is a
    LoopRegion in a ``ConditionalBlock`` branch that holds no Map, where a sibling branch
    DOES hold a Map (the parallel form).

    Walks nested SDFGs, the SAME scope :func:`count` counts loops in. Restricted to the
    top-level SDFG this charged a guard inside a nested SDFG as a residual sequential
    loop while its Map still counted, which understates the parallelization rate.

    The objects and not just their number, so a consumer that buckets loops one by one
    (the CPF artifact's per-loop taxonomy) asks this predicate instead of restating it.
    """
    out: list[LoopRegion] = []
    for sd in sdfg.all_sdfgs_recursive():
        for cfr in sd.all_control_flow_regions():
            if not isinstance(cfr, ConditionalBlock):
                continue
            branch_has_map = [
                any(isinstance(x, nd.MapEntry) for x, _ in br.all_nodes_recursive()) for _, br in cfr.branches
            ]
            if not any(branch_has_map):
                continue
            for has_map, (_, br) in zip(branch_has_map, cfr.branches):
                if has_map:
                    continue
                out += [sub for sub in br.all_control_flow_regions(recursive=True) if isinstance(sub, LoopRegion)]
    return out


def guarded_fallback_loops(sdfg) -> int:
    """Number of guarded sequential fallbacks -- see :func:`guarded_fallback_loop_set`."""
    return len(guarded_fallback_loop_set(sdfg))


# #
# Per-corpus adapters: name -> (baseline_sdfg, check(finalized_sdfg) -> bool).  #
# The baseline is the simplified SDFG; ``check`` compiles + runs a finalized    #
# copy and compares to the corpus reference (value-preserving == True).         #
# #
def _poly_names() -> list[str]:
    return [k.name for k in _PB.collect()]


def _poly_case(name):
    k = _PB.collect(name)[0]
    arrays, psize = _PB.make_inputs(k, size_index=0, cap=None)  # preset S
    ref = _PB.reference(k, arrays, psize)
    return _PB.fresh_sdfg(k), lambda fin: bool(_PB.outputs_match(ref, _PB.run(fin, arrays, psize)))


def _tsvc_names() -> list[str]:
    return [k.name for k in _TS.collect()]


def tsvc_reference(name):
    """``(arrays, call_kwargs, ref)`` for one tsvc kernel: the inputs, and what the numpy oracle
    makes of them. Shared with the non-vacuity test, which asserts ``ref != arrays``."""
    ctx = _CS.make("tsvc", name)
    return ctx["arrays"], ctx["params"], ctx["ref"]


def _tsvc_case(name):
    k = _TS.collect(name=name)[0]
    base = _TS.to_sdfg(k, tag="measurepar", simplify=True)
    arrays, ck, ref = tsvc_reference(name)

    def check(fin):
        work = {n: a.copy() for n, a in arrays.items()}
        fin.compile()(**work, **ck)
        return bool(_PB.outputs_match(ref, work))

    return base, check


def _tsvc25_names() -> list[str]:
    return [p.name for p in _T25.collect()]


def tsvc25_reference(program):
    """``(arrays, scalars, ref)`` for one tsvc_2_5 kernel. Shared with the non-vacuity test."""
    ctx = _CS.make("tsvc25", program.name)
    return ctx["arrays"], ctx["scalars"], ctx["ref"]


def _tsvc25_case(name):
    program = [p for p in _T25.collect() if p.name == name][0]
    arrays, scalars, ref = tsvc25_reference(program)
    base = program.to_sdfg(simplify=True)

    def check(fin):
        free = {str(s) for s in fin.free_symbols}
        for s in free:
            if s not in fin.symbols:
                fin.add_symbol(s, dace.int64)
        symbols = {s: _T25.SIZES[s] for s in _T25.SIZES if s in free}
        got = {n: a.copy() for n, a in arrays.items()}
        fin.compile()(**got, **scalars, **symbols)
        return bool(_PB.outputs_match(ref, got))

    return base, check


CORPORA: dict[str, tuple[Callable, Callable]] = {
    "poly": (_poly_names, _poly_case),
    "tsvc": (_tsvc_names, _tsvc_case),
    "tsvc25": (_tsvc25_names, _tsvc25_case),
}

#: Pipeline configurations under measurement. Each maps an SDFG in place.
#:
#: * ``canon``          -- the production canonicalize recipe.
#: * ``canon+vec``      -- canonicalize, then the multi-dimensional CPU vectorizer.
#: * ``autoopt``        -- upstream ``auto_optimize`` for CPU: the baseline canonicalize is
#:                         measured AGAINST, so the two recipes are counted by one metric on
#:                         one SDFG build.
#:
#: The vectorizer runs at a fixed width with the scalar ISA so the measurement
#: is machine-independent: what is being compared is how much of each corpus
#: each recipe leaves parallel, not the throughput of a particular target.
CONFIGS = ("canon", "canon+vec", "autoopt")


def _vectorize(sdfg):
    """Apply the CPU multi-dim vectorizer in place."""
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})
    return sdfg


def apply_config(sdfg, config: str, params: dict):
    """Run one pipeline configuration over ``sdfg`` in place.

    :param sdfg: The SDFG to transform.
    :param config: One of :data:`CONFIGS`.
    :param params: Canonicalize knob set from :func:`cpu_params`.
    :returns: The transformed SDFG.
    """
    # ``cpu_specialize`` after every canonicalize leg: it is a separate stage now, and the metric
    # counts scopes whose enclosing map is not Sequential. Without it the canonical form -- which
    # takes parallel wherever the choice is open -- would be scored against ``autoopt``, which has
    # already made the CPU's fork/join decisions, and the canon legs would read higher than what
    # they actually emit.
    if config == "canon":
        canonicalize(sdfg, validate=True, validate_all=False, **params)
        cpu_specialize(sdfg)
    elif config == "canon+vec":
        canonicalize(sdfg, validate=True, validate_all=False, **params)
        cpu_specialize(sdfg)
        _vectorize(sdfg)
    elif config == "autoopt":
        # ``expand=False``: expanding library nodes to their fast vendor calls swaps the construct
        # being counted for an opaque call, which is not a parallelism difference. The comparison is
        # what each recipe leaves parallel in the SDFG, so both sides keep their library nodes.
        auto_optimize(sdfg, dace.DeviceType.CPU, validate=True, validate_all=False, expand=False)
    else:
        raise ValueError(f"unknown config {config!r}")
    return sdfg
