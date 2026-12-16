# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Symbol dtypes serialize through the declaring scope, not the symbol instance."""

import json

import dace
from dace import symbolic
from dace.sdfg.state import SymbolResolver
from dace.symbolic_facts import Scale


def scale_of(facts, name: str) -> Scale:
    return Scale.SMALL if name in facts.small else Scale.DEFAULT


def _resave(sdfg: dace.SDFG):
    """Save -> load -> save; returns the two JSON strings (must match for a stable roundtrip)."""
    s1 = json.dumps(sdfg.to_json())
    s2 = json.dumps(dace.SDFG.from_json(json.loads(s1)).to_json())
    return s1, s2


def test_scope_authority_overrides_and_restores():
    """The declaring scope decides the dtype; entering a scope overrides it and leaving the scope restores it."""
    # An expression carries no dtype: instances of any dtype serialize by name.
    assert symbolic.serialize_symbolic(symbolic.symbol("x", dtype=dace.int64)) == "$x"
    assert symbolic.serialize_symbolic(symbolic.symbol("x", dtype=dace.int32)) == "$x"

    sdfg = dace.SDFG("scoped")
    sdfg.add_symbol("x", dace.int64)
    sdfg.add_array("A", (symbolic.symbol("x", dace.int64),), dace.float64)
    state = sdfg.add_state()
    entry = state.add_mapped_tasklet(
        "m",
        map_ranges={"i": "0:x"},
        inputs={},
        code="b = 1.0",
        outputs={"b": dace.Memlet(data="A", subset="i")},
        external_edges=True,
    )[1]
    sdfg.symbol_repo.add("i", dace.uint64, at=entry)

    s1, s2 = _resave(sdfg)
    assert s1 == s2
    for g in (sdfg, dace.SDFG.from_json(json.loads(s1))):
        st = g.start_block
        inner = next(n for n in st.nodes() if isinstance(n, dace.nodes.Tasklet))
        outer = next(n for n in st.data_nodes() if n.data == "A")
        assert st.symbols_defined_at(inner)["i"] == dace.uint64  # scope opened: its declaration
        assert "i" not in st.symbols_defined_at(outer)  # scope closed
        assert st.symbols_defined_at(inner)["x"] == st.symbols_defined_at(outer)["x"] == dace.int64


def test_scope_authority_only_overrides_named_symbols():
    """The registry decides only the names it declares; an absent shape symbol keeps its own dtype."""
    sdfg = dace.SDFG("named")
    sdfg.add_symbol("other", dace.int32)
    sdfg.add_array("A", (symbolic.symbol("y", dace.int64), symbolic.symbol("other", dace.int64)), dace.float64)
    assert sdfg.symbols["y"] == dace.int64  # absent -> instance
    assert sdfg.symbols["other"] == dace.int32  # declared -> registry


def test_registered_sdfg_symbol_roundtrips_its_dtype():
    """A symbol registered on the SDFG keeps its declared dtype through a roundtrip."""
    sdfg = dace.SDFG("registered")
    sdfg.add_symbol("N", dace.uint64)
    sdfg.add_array("A", (symbolic.symbol("N", dace.uint64),), dace.float64)

    s1, s2 = _resave(sdfg)
    assert s1 == s2
    assert json.loads(s1)["attributes"]["symbol_repo"]["params"]["types"]["N"] == "uint64"

    restored = dace.SDFG.from_json(json.loads(s1))
    assert restored.symbols["N"] == dace.uint64
    shape_sym = next(iter(restored.arrays["A"].shape[0].free_symbols))
    assert restored.symbols[shape_sym.name] == dace.uint64


def test_map_iterator_dtype_follows_scope():
    """A map iterator's dtype is inferred from its range under the scope authority and round-trips."""
    sdfg = dace.SDFG("mapscope")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", (symbolic.symbol("N", dace.int64),), dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "m",
        map_ranges={"i": "0:N"},
        inputs={},
        code="b = 1.0",
        outputs={"b": dace.Memlet(data="A", subset="i")},
        external_edges=True,
    )

    s1, s2 = _resave(sdfg)
    assert s1 == s2
    # result_type_of(int32 literal, int64 N) == int64, so the iterator is int64 in scope.
    restored = dace.SDFG.from_json(json.loads(s1))
    state = restored.start_block
    tasklet = next(n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet))
    assert state.symbols_defined_at(tasklet)["i"] == dace.int64


def test_nested_symbol_mapping_referencing_outer_map_param_roundtrips():
    """The map_fission ``test_dependent_symbol`` shape: an outer map param used in a nested SDFG's
    ``symbol_mapping`` serializes deterministically (regression for the flaky ``$i`` roundtrip)."""
    sdfg = dace.SDFG("outer")
    sdfg.add_symbol("fidx", dace.int32)
    sdfg.add_symbol("lidx", dace.int32)
    sdfg.add_array("A", (2, 10), dace.int32)
    sdfg.add_array("B", (2, 10), dace.int32)

    inner = dace.SDFG("inner")
    inner.add_symbol("first", dace.int32)
    inner.add_symbol("last", dace.int32)
    # Connectors are the containers they are connected to (see ``dace.sdfg.dealias.integrate_nested_sdfg``)
    inner.add_array("A0", (2, 10), dace.int32)
    inner.add_array("B0", (2, 10), dace.int32)
    istate = inner.add_state("s", is_start_block=True)
    istate.add_mapped_tasklet(
        "plus",
        map_ranges={"j": "first:last"},
        inputs={"__a": dace.Memlet(data="A0", subset="0, j")},
        code="__b = __a + 1",
        outputs={"__b": dace.Memlet(data="B0", subset="0, j")},
        external_edges=True,
    )

    state = sdfg.add_state("outer", is_start_block=True)
    a = state.add_access("A")
    b = state.add_access("B")
    me, mx = state.add_map("map", {"i": "0:2"})
    nsdfg = state.add_nested_sdfg(
        inner, {"A0"}, {"B0"}, symbol_mapping={"first": "max(0, i - fidx)", "last": "min(10, i + lidx)"}
    )
    state.add_memlet_path(a, me, nsdfg, memlet=dace.Memlet(data="A", subset="0, 0:10"), dst_conn="A0")
    state.add_memlet_path(nsdfg, mx, b, memlet=dace.Memlet(data="B", subset="0, 0:10"), src_conn="B0")
    sdfg.validate()

    s1, s2 = _resave(sdfg)
    assert s1 == s2


def _subset_symbols(sdfg: dace.SDFG):
    """``{(data, subset text): {symbol name: dtype}}`` of the symbols in every memlet subset, each resolved through
    the scope at the memlet."""
    result = {}
    for s in sdfg.all_sdfgs_recursive():
        for state in s.states():
            for e in state.edges():
                if e.data.subset is None:
                    continue
                defined = state.symbols_defined_at(e.dst)
                instances = {}
                for rng in e.data.subset.ndrange():
                    for bound in rng:
                        for sym in symbolic.pystr_to_symbolic(bound).free_symbols:
                            instances[sym.name] = defined[sym.name]
                if instances:
                    result[(e.data.data, str(e.data.subset))] = instances
    return result


def _iterator_dtypes(sdfg: dace.SDFG, name: str) -> list:
    """The distinct dtypes ``name`` resolves to in the memlet subsets of ``sdfg``."""
    return sorted({instances[name] for instances in _subset_symbols(sdfg).values() if name in instances}, key=str)


_N = dace.symbol("N")


@dace.program
def _plain(A: dace.float64[_N, 16], B: dace.float64[_N]):
    for i in range(_N):
        B[i] = A[i, 3] + 2 * A[i, 7]


def test_literal_bound_does_not_widen_the_iteration_symbol():
    """``range(N)`` declares the iterate like any other symbol; the ``0``/``1`` bounds do not widen it."""
    sdfg = _plain.to_sdfg()
    assert _iterator_dtypes(sdfg, "i") == [symbolic.DEFAULT_SYMBOL_TYPE]


def test_literal_too_wide_for_the_default_still_widens():
    """A bound that does not fit the default symbol type must still promote the iterate."""

    @dace.program
    def wide(A: dace.float64[2199023255552]):
        for k in range(2199023255552):
            A[k] = 1.0

    (declared,) = _iterator_dtypes(wide.to_sdfg(), "k")
    assert declared != symbolic.DEFAULT_SYMBOL_TYPE and declared.bytes == 8


def test_subset_symbols_agree_with_their_declaration():
    """A memlet subset's symbol instances must carry the dtype the symbol table declares."""
    sdfg = _plain.to_sdfg()
    assert "i" not in sdfg.symbols  # the loop scope declares the iterator, not the SDFG
    (declared,) = _iterator_dtypes(sdfg, "i")
    for key, instances in _subset_symbols(sdfg).items():
        assert instances.get("i", declared) == declared, f"{key} holds a stale {instances['i']} `i`"


def test_loading_does_not_retype_subset_symbols():
    """Serialization resolves symbols against the declaring scope, so a load must not re-type instances."""
    sdfg = _plain.to_sdfg()
    before = _subset_symbols(sdfg)
    after = _subset_symbols(dace.SDFG.from_json(json.loads(json.dumps(sdfg.to_json()))))
    assert before == after


def test_bare_serialization_is_stable_across_a_load():
    """Rendering a symbol outside SDFG serialization (no scope authority) must not change across a load."""
    sdfg = _plain.to_sdfg()
    restored = dace.SDFG.from_json(json.loads(json.dumps(sdfg.to_json())))

    def rendered(g):
        return sorted(
            symbolic.serialize_symbolic(symbolic.symbol(name, dtype))
            for instances in _subset_symbols(g).values()
            for name, dtype in instances.items()
        )

    assert rendered(sdfg) == rendered(restored)


def test_small_scale_declarations_and_nested_mapping_round_trip():
    outer = dace.SDFG("scale_roundtrip_outer")
    outer.add_symbol(symbolic.symbol("sym", dace.int64, small=True))
    outer.add_symbol("s", dace.int64, scale=Scale.SMALL)
    outer.add_symbol("d", dace.int64)
    outer_state = outer.add_state(is_start_block=True)
    inner = dace.SDFG("scale_roundtrip_inner")
    inner.add_symbol("k", dace.int64)
    inner.add_symbol("m", dace.int64)
    inner_state = inner.add_state(is_start_block=True)
    inner_tasklet = inner_state.add_tasklet("t", {}, {}, "pass")
    outer_state.add_nested_sdfg(inner, {}, {}, symbol_mapping={"k": "s", "m": "d"})

    s1, s2 = _resave(outer)
    assert s1 == s2
    loaded = dace.SDFG.from_json(json.loads(s1))
    loaded_facts = loaded.facts()
    assert scale_of(loaded_facts, "sym") is Scale.SMALL
    assert scale_of(loaded_facts, "s") is Scale.SMALL
    assert scale_of(loaded_facts, "d") is Scale.DEFAULT
    loaded_inner = loaded.start_block.nodes()[0].sdfg
    inner_facts = SymbolResolver().facts_at(loaded_inner.start_block, loaded_inner.start_block.nodes()[0])
    assert scale_of(inner_facts, "k") is Scale.SMALL
    assert scale_of(inner_facts, "m") is Scale.DEFAULT


if __name__ == "__main__":
    test_scope_authority_overrides_and_restores()
    test_scope_authority_only_overrides_named_symbols()
    test_registered_sdfg_symbol_roundtrips_its_dtype()
    test_map_iterator_dtype_follows_scope()
    test_nested_symbol_mapping_referencing_outer_map_param_roundtrips()
    test_literal_bound_does_not_widen_the_iteration_symbol()
    test_literal_too_wide_for_the_default_still_widens()
    test_subset_symbols_agree_with_their_declaration()
    test_loading_does_not_retype_subset_symbols()
    test_bare_serialization_is_stable_across_a_load()
    test_small_scale_declarations_and_nested_mapping_round_trip()
