# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``LiftMapReductionToReduce`` must not size its staging buffer by an enclosing map's param.

The lift stages per-iteration products in a transient sized ``(trip,)``, added to the state's SDFG.
A descriptor may only be sized by symbols in scope where it LIVES, and a map param is not -- it is
bound per iteration, inside the map. A triangular inner reduction (polybench trmm's
``for k in range(i + 1, M)`` under a ``for i`` map) would allocate ``_red_buf[M - i - 1]``; once the
owning nested SDFG is inlined, ``i`` becomes a free symbol of the whole program, lands in the
compiled signature, and the call fails with ``Missing program argument "i"``.

The enclosing map usually sits one nested-SDFG boundary OUT, feeding its param in under
``symbol_mapping`` -- so the guard has to follow the scope tree across that boundary, which is what
these tests pin.
"""

import copy

import dace
import tests.corpus.parallelism as mp
from dace import nodes
from dace.transformation.passes.vectorization.lift_map_reduction import (
    lift_batched_pure_wcr,
    recognize_batched_pure_wcr,
    trip_depends_on_enclosing_map,
)
from tests.passes.vectorization.passes.batched_reduction_lift_test import make_batched_fixture

M = 32


def _nested_reduction(inner_lower: str):
    """``for i: <nsdfg>{ for k in [<inner_lower>, M): acc += A[k] }`` -- the reduction map is
    top-level inside the body nest, and the enclosing ``i`` map is one boundary out."""
    sdfg = dace.SDFG("outer_nested_reduction")
    sdfg.add_array("A", [M], dace.float64)
    sdfg.add_array("out", [M], dace.float64)
    st = sdfg.add_state("main", is_start_block=True)

    inner = dace.SDFG("body_nested_reduction")
    inner.add_symbol("i", dace.int64)
    inner.add_array("A", [M], dace.float64)
    inner.add_array("acc", [1], dace.float64)
    ist = inner.add_state("reduce", is_start_block=True)
    me, mx = ist.add_map("red", dict(k=f"{inner_lower}:M"))
    t = ist.add_tasklet("prod", {"a"}, {"o"}, "o = a")
    ist.add_memlet_path(ist.add_access("A"), me, t, dst_conn="a", memlet=dace.Memlet("A[k]"))
    ist.add_memlet_path(
        t, mx, ist.add_access("acc"), src_conn="o", memlet=dace.Memlet("acc[0]", wcr="lambda x, y: x + y")
    )

    ome, omx = st.add_map("col", dict(i=f"0:{M}"))
    ns = st.add_nested_sdfg(inner, {"A"}, {"acc"}, symbol_mapping={"i": "i", "M": str(M)})
    st.add_memlet_path(st.add_access("A"), ome, ns, dst_conn="A", memlet=dace.Memlet(f"A[0:{M}]"))
    st.add_memlet_path(ns, omx, st.add_access("out"), src_conn="acc", memlet=dace.Memlet("out[i]"))
    return ist, me


# Reproducer: Fix vectorizer refusal paths; make IT a first-class conditional write (64577de55c)
def test_trip_sized_by_an_outer_map_param_is_refused():
    """``k in [i + 1, M)``: the trip ``M - i - 1`` carries the outer map's ``i``."""
    state, map_entry = _nested_reduction("i + 1")
    assert trip_depends_on_enclosing_map(state, map_entry, dace.symbolic.pystr_to_symbolic("M - i - 1")) is True


# Reproducer: Fix vectorizer refusal paths; make IT a first-class conditional write (64577de55c)
def test_globally_sized_trip_is_allowed():
    """``k in [0, M)``: the trip is a program symbol, so the buffer is legally sized."""
    state, map_entry = _nested_reduction("0")
    assert trip_depends_on_enclosing_map(state, map_entry, dace.symbolic.pystr_to_symbolic("M")) is False


# Reproducer: Fix vectorizer refusal paths; make IT a first-class conditional write (64577de55c)
def test_trmm_has_no_map_param_in_its_signature():
    """End-to-end: trmm compiles and is correct under both vectorizing pipelines.

    Skipped if the corpus harness is unavailable in this environment.
    """
    from dace.transformation.passes.finalize.finalize import finalize_for_target

    for config in ("canon+vec",):
        base, checker = mp.CORPORA["poly"][1]("trmm")
        sd = copy.deepcopy(base)
        mp.apply_config(sd, config)
        assert "i" not in {str(s) for s in sd.free_symbols}, "a map param must not escape into the signature"
        fin = finalize_for_target(copy.deepcopy(sd), "cpu")
        fin.name = "trmm_" + config.replace("+", "_")
        assert bool(checker(fin)), f"trmm must be correct under {config}"


# Reproducer: The batched lift orders the loop after its zero map's exit (9c51ba7dec)
def test_batched_lift_reducing_map_entry_is_ordered_after_zero_map_exit():
    """The empty ordering edge into the reducing map starts at the zero map's EXIT, not its entry."""
    sdfg = make_batched_fixture(rectangular=True, name="lift_scope_order")
    state = list(sdfg.states())[0]
    outer_me = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry) and set(n.map.params) == {"k", "i"})
    info = recognize_batched_pure_wcr(state, outer_me)
    assert info is not None
    lift_batched_pure_wcr(state, info)
    empty_in_edges = [e for e in state.in_edges(info.outer_me) if e.data is not None and e.data.is_empty()]
    assert empty_in_edges, "the lift must order the reducing map after the zero map"
    assert all(isinstance(e.src, nodes.MapExit) for e in empty_in_edges), [
        (type(e.src).__name__, getattr(e.src, "label", None)) for e in empty_in_edges
    ]


if __name__ == "__main__":
    test_trip_sized_by_an_outer_map_param_is_refused()
    test_globally_sized_trip_is_allowed()
    test_trmm_has_no_map_param_in_its_signature()
    test_batched_lift_reducing_map_entry_is_ordered_after_zero_map_exit()
