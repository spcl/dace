# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for the MapFlattening transformation and its planner."""

import copy

import numpy as np
import pytest
import sympy

import dace
from dace import data, dtypes, subsets, symbolic
from dace.sdfg import dealias, nodes
from dace.transformation.dataflow import MapFlattening, Vectorization
from dace.transformation.passes.analysis.map_flattening_plan import plan_map_flattening

M, N, K = (dace.symbol(s) for s in "MNK")


def _elementwise_sdfg(name, map_ranges, inputs, outputs, code, schedule=dtypes.ScheduleType.Default, **tasklet_args):
    """An SDFG with one map around a tasklet. ``inputs`` and ``outputs`` map connectors to (descriptor, memlet)."""
    sdfg = dace.SDFG(name)
    state = sdfg.add_state()
    memlets = []
    for args in (inputs, outputs):
        memlets.append({})
        for connector, (desc, memlet) in args.items():
            memlets[-1][connector] = memlet if isinstance(memlet, dace.Memlet) else dace.Memlet(memlet)
            container = memlets[-1][connector].data
            if container not in sdfg.arrays:
                sdfg.add_datadesc(container, copy.deepcopy(desc))
                for symbol in desc.free_symbols:
                    if str(symbol) not in sdfg.symbols:
                        sdfg.add_symbol(str(symbol), symbolic.DEFAULT_SYMBOL_TYPE)
    state.add_mapped_tasklet(
        "compute", map_ranges, memlets[0], code, memlets[1], schedule=schedule, external_edges=True, **tasklet_args
    )
    return sdfg


def _map_entry(sdfg):
    return next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))


def _plan(sdfg):
    state = sdfg.start_state
    return plan_map_flattening(sdfg, state, _map_entry(sdfg))


def _views(sdfg):
    return {name: desc for name, desc in sdfg.arrays.items() if isinstance(desc, data.View)}


def _check(sdfg, expected_params, arguments, outputs, expected_views=None, **options):
    """Flattens the map of an SDFG, and checks its dimensions, its views, and that the results do not change."""
    reference = copy.deepcopy(sdfg)
    reference.name = f"{sdfg.name}_reference"
    assert sdfg.apply_transformations(MapFlattening, options=options) == 1
    sdfg.validate()
    assert _map_entry(sdfg).map.params == expected_params
    if expected_views is not None:
        assert len(_views(sdfg)) == expected_views
    assert sdfg.apply_transformations(MapFlattening) == 0

    results = []
    for current in (reference, sdfg):
        current_arguments = copy.deepcopy(arguments)
        current(**current_arguments)
        results.append({name: current_arguments[name] for name in outputs})
    for name in outputs:
        assert np.array_equal(results[0][name], results[1][name]), name
        assert not np.array_equal(results[0][name], arguments[name]), f"{name} was not computed"


def test_flatten_all():
    array = data.Array(dace.float64, [M, N, K])
    sdfg = _elementwise_sdfg(
        "flatten_all",
        dict(i="0:M", j="0:N", k="0:K"),
        {"a": (array, "A[i, j, k]")},
        {"b": (array, "B[i, j, k]")},
        "b = a + 1",
    )
    _check(sdfg, ["i_j_k"], dict(A=np.random.rand(4, 5, 6), B=np.zeros([4, 5, 6]), M=4, N=5, K=6), ["B"], 2)
    assert _map_entry(sdfg).map.range.size() == [M * N * K]
    assert all(v.shape == (M * N * K,) and v.strides == (1,) for v in _views(sdfg).values())


def _six_dimensional_arguments(sizes):
    return dict(zip("abcdef", (f"0:{s}" for s in sizes)))


def test_6d_padded_strides():
    """Contiguous in the first three dimensions, a separate dimension, and contiguous in the last two."""
    a, b, c, d, e, f = sizes = (2, 3, 4, 5, 6, 7)
    # Padding after every (d, e, f) block and after every (e, f) block
    ef = e * f + 3
    abc = d * ef + 5
    strides = [b * c * abc, c * abc, abc, ef, f, 1]
    array = data.Array(dace.float64, sizes, strides=strides, total_size=a * b * c * abc)
    sdfg = _elementwise_sdfg(
        "flatten_6d_padded",
        _six_dimensional_arguments(sizes),
        {"x": (array, "A[a, b, c, d, e, f]")},
        {"y": (array, "B[a, b, c, d, e, f]")},
        "y = 2 * x + 1",
    )

    def allocate(initialize):
        buffer = np.zeros(a * b * c * abc)
        if initialize:
            buffer[:] = np.random.rand(buffer.size)
        return buffer

    # Compared as entire buffers, so that writes to the padding would be found
    reference, A, B = copy.deepcopy(sdfg), allocate(True), allocate(False)
    assert sdfg.apply_transformations(MapFlattening) == 1
    assert _map_entry(sdfg).map.params == ["a_b_c", "d", "e_f"]
    for view in _views(sdfg).values():
        assert view.shape == (a * b * c, d, e * f)
        assert view.strides == (abc, ef, 1)

    def as_strided(buffer):
        return np.lib.stride_tricks.as_strided(buffer, sizes, [s * buffer.itemsize for s in strides])

    expected = B.copy()
    as_strided(expected)[:] = 2 * as_strided(A) + 1
    reference.name += "_reference"
    for current in (reference, sdfg):
        result = B.copy()
        with dace.config.set_temporary("compiler", "allow_view_arguments", value=True):
            current(A=as_strided(A), B=as_strided(result))
        assert np.array_equal(result, expected)


def test_6d_permuted_output():
    """All dimensions of the input are contiguous, but the output only agrees on two sets of them."""
    a, b, c, d, e, f = sizes = (2, 3, 4, 5, 6, 7)
    sdfg = _elementwise_sdfg(
        "flatten_6d_permuted",
        _six_dimensional_arguments(sizes),
        {"x": (data.Array(dace.float64, sizes), "A[a, b, c, d, e, f]")},
        {"y": (data.Array(dace.float64, [d, a, b, c, e, f]), "B[d, a, b, c, e, f]")},
        "y = x + 1",
    )
    _check(sdfg, ["a_b_c", "d", "e_f"], dict(A=np.random.rand(*sizes), B=np.zeros([d, a, b, c, e, f])), ["B"], 2)


def test_mixed_ranks():
    """Scalars, invariant arrays and arrays that are indexed by one merged dimension need no view."""
    sdfg = _elementwise_sdfg(
        "flatten_mixed_ranks",
        dict(i="0:M", j="0:N", k="0:K"),
        {
            "a": (data.Array(dace.float64, [M, N, K]), "A[i, j, k]"),
            "c": (data.Array(dace.float64, [K]), "C[k]"),
            "d": (data.Array(dace.float64, [M, N]), "D[i, j]"),
            "t": (data.Scalar(dace.float64), "s[0]"),
        },
        {"b": (data.Array(dace.float64, [M, N, K]), "B[i, j, k]")},
        "b = a * c + d + t",
    )
    arguments = dict(
        A=np.random.rand(4, 5, 6),
        C=np.random.rand(6),
        D=np.random.rand(4, 5),
        B=np.zeros([4, 5, 6]),
        s=2.0,
        M=4,
        N=5,
        K=6,
    )
    _check(sdfg, ["i_j", "k"], arguments, ["B"], 3)
    assert {len(v.shape) for v in _views(sdfg).values()} == {1, 2}


def test_already_linear():
    """An index that is already linearized is contiguous without a view."""
    sdfg = _elementwise_sdfg(
        "flatten_linear",
        dict(i="0:M", j="0:N"),
        {"a": (data.Array(dace.float64, [M * N]), "A[i*N + j]")},
        {"b": (data.Array(dace.float64, [M, N]), "B[i, j]")},
        "b = a + 1",
    )
    _check(sdfg, ["i_j"], dict(A=np.random.rand(20), B=np.zeros([4, 5]), M=4, N=5), ["B"], 1)


def test_broadcast_refused():
    array = data.Array(dace.float64, [M, N])
    sdfg = _elementwise_sdfg(
        "flatten_broadcast",
        dict(i="0:M", j="0:N"),
        {"a": (array, "A[i, j]"), "c": (data.Array(dace.float64, [N]), "C[j]")},
        {"b": (array, "B[i, j]")},
        "b = a + c",
    )
    plan = _plan(sdfg)
    assert not plan.groups
    assert "not contiguous" in plan.refusals[("i", "j")]
    assert sdfg.apply_transformations(MapFlattening) == 0


def test_outer_offset():
    """An offset in the outer dimension keeps the accesses contiguous; the view still begins at the first element."""
    sdfg = _elementwise_sdfg(
        "flatten_outer_offset",
        dict(i="1:M - 1", j="0:N"),
        {
            "a": (data.Array(dace.float64, [M, N]), "A[i + 1, j]"),
            "c": (data.Array(dace.float64, [M, N]), "A[i - 1, j]"),
        },
        {"b": (data.Array(dace.float64, [M, N]), "B[i, j]")},
        "b = a - c",
    )
    _check(sdfg, ["i_j"], dict(A=np.random.rand(7, 5), B=np.zeros([7, 5]), M=7, N=5), ["B"])
    state = sdfg.start_state
    for node in state.data_nodes():
        if isinstance(node.desc(sdfg), data.View):
            edge = dace.sdfg.utils.get_view_edge(state, node)
            assert [r[0] for r in edge.data.subset.ranges] == [0, 0]


def test_inner_halo_refused():
    array = data.Array(dace.float64, [M, N])
    sdfg = _elementwise_sdfg(
        "flatten_inner_halo",
        dict(i="0:M", j="1:N - 1"),
        {"a": (array, "A[i, j]")},
        {"b": (array, "B[i, j]")},
        "b = a",
    )
    assert "not contiguous" in _plan(sdfg).refusals[("i", "j")]
    assert sdfg.apply_transformations(MapFlattening) == 0


def test_partial_halo():
    """Only the dimensions inside of the halo are merged."""
    array = data.Array(dace.float64, [M, N, K])
    sdfg = _elementwise_sdfg(
        "flatten_partial_halo",
        dict(i="1:M - 1", j="1:N - 1", k="0:K"),
        {"a": (array, "A[i, j + 1, k]")},
        {"b": (array, "B[i, j, k]")},
        "b = a",
    )
    _check(sdfg, ["i", "j_k"], dict(A=np.random.rand(5, 6, 7), B=np.zeros([5, 6, 7]), M=5, N=6, K=7), ["B"], 2)


def test_fortran_order():
    """The accesses are contiguous after changing the order of the map dimensions."""
    array = data.Array(dace.float64, [M, N, K], strides=[1, M, M * N])
    sdfg = _elementwise_sdfg(
        "flatten_fortran",
        dict(i="0:M", j="0:N", k="0:K"),
        {"a": (array, "A[i, j, k]")},
        {"b": (array, "B[i, j, k]")},
        "b = a + 1",
    )
    A, B = np.asfortranarray(np.random.rand(4, 5, 6)), np.zeros([4, 5, 6], order="F")
    _check(sdfg, ["k_j_i"], dict(A=A, B=B, M=4, N=5, K=6), ["B"], 2)


@pytest.mark.parametrize("gap", ("padding", "halo"))
def test_partial_fortran_order_refused(gap):
    """Two of the dimensions are contiguous in the opposite order, but the third one would remain."""
    padding, begin = (3, 0) if gap == "padding" else (0, 1)
    array = data.Array(dace.float64, [M, N, K], strides=[1, M, M * N + padding], total_size=(M * N + padding) * K)
    sdfg = _elementwise_sdfg(
        f"flatten_partial_fortran_{gap}",
        dict(i=f"{begin}:M - {begin}", j="0:N", k="0:K"),
        {"a": (array, "A[i, j, k]")},
        {"b": (array, "B[i, j, k]")},
        "b = a + 1",
    )
    plan = _plan(sdfg)
    assert not plan.groups
    assert sdfg.apply_transformations(MapFlattening) == 0
    assert _map_entry(sdfg).map.params == ["i", "j", "k"]


def test_partial_fortran_order_keeps_other_groups():
    """The first two dimensions are only contiguous in the opposite order, whereas the last two can be merged."""
    m, n, k, l = sizes = (3, 4, 5, 6)
    block = k * l + 2
    array = data.Array(dace.float64, sizes, strides=[block, m * block, l, 1], total_size=m * n * block)
    sdfg = _elementwise_sdfg(
        "flatten_partial_fortran_groups",
        dict(i=f"0:{m}", j=f"0:{n}", k=f"0:{k}", l=f"0:{l}"),
        {"a": (array, "A[i, j, k, l]")},
        {"b": (array, "B[i, j, k, l]")},
        "b = a + 1",
    )
    # The arguments are entire buffers, including the padding
    arguments = dict(A=np.random.rand(m * n * block), B=np.zeros(m * n * block))
    _check(sdfg, ["i", "j", "k_l"], arguments, ["B"], 2)


def test_strided_runs():
    """The last dimension is fixed, so that contiguous iterations are a constant distance apart."""
    sdfg = _elementwise_sdfg(
        "flatten_strided",
        dict(i="0:M", j="0:N"),
        {"a": (data.Array(dace.float64, [M, N, K]), "A[i, j, 2]")},
        {"b": (data.Array(dace.float64, [M, N]), "B[i, j]")},
        "b = a + 1",
    )
    _check(sdfg, ["i_j"], dict(A=np.random.rand(4, 5, 6), B=np.zeros([4, 5]), M=4, N=5, K=6), ["B"], 2)


def test_map_step():
    array = data.Array(dace.float64, [M, 8])
    sdfg = _elementwise_sdfg(
        "flatten_step", dict(i="0:M", j="1:8:2"), {"a": (array, "A[i, j]")}, {"b": (array, "B[i, j]")}, "b = a + 1"
    )
    _check(sdfg, ["i_j"], dict(A=np.random.rand(4, 8), B=np.zeros([4, 8]), M=4), ["B"], 2)
    assert _map_entry(sdfg).map.range.size() == [4 * M]


def test_negative_direction():
    array = data.Array(dace.float64, [M, N])
    sdfg = _elementwise_sdfg(
        "flatten_reversed",
        dict(i="0:M", j="0:N"),
        {"a": (array, "A[M - 1 - i, N - 1 - j]")},
        {"b": (array, "B[i, j]")},
        "b = a",
    )
    _check(sdfg, ["i_j"], dict(A=np.random.rand(4, 5), B=np.zeros([4, 5]), M=4, N=5), ["B"], 2)


def test_not_neighboring_refused():
    """The first and last dimension are contiguous, but merging them would change the order of the iterations."""
    sdfg = _elementwise_sdfg(
        "flatten_not_neighboring",
        dict(i="0:M", j="0:N", k="0:K"),
        {"a": (data.Array(dace.float64, [M, K]), "A[i, k]")},
        {"b": (data.Array(dace.float64, [M, K]), dace.Memlet("B[i, k]", wcr="lambda x, y: x + y"))},
        "b = a",
    )
    assert not _plan(sdfg).groups
    assert sdfg.apply_transformations(MapFlattening) == 0


def test_transposed_refused():
    sdfg = _elementwise_sdfg(
        "flatten_transposed",
        dict(i="0:M", j="0:N"),
        {"a": (data.Array(dace.float64, [N, M]), "A[j, i]")},
        {"b": (data.Array(dace.float64, [M, N]), "B[i, j]")},
        "b = a",
    )
    assert sdfg.apply_transformations(MapFlattening) == 0


def test_triangular_refused():
    array = data.Array(dace.float64, [N, N])
    sdfg = _elementwise_sdfg(
        "flatten_triangular", dict(i="0:N", j="0:i + 1"), {"a": (array, "A[i, j]")}, {"b": (array, "B[i, j]")}, "b = a"
    )
    assert "range" in _plan(sdfg).refusals[("i",)]
    assert sdfg.apply_transformations(MapFlattening) == 0


@pytest.mark.parametrize("language", (dtypes.Language.Python, dtypes.Language.CPP))
def test_parameter_in_tasklet_refused(language):
    array = data.Array(dace.float64, [M, N])
    sdfg = _elementwise_sdfg(
        "flatten_parameter_in_tasklet",
        dict(i="0:M", j="0:N"),
        {"a": (array, "A[i, j]")},
        {"b": (array, "B[i, j]")},
        "b = a + i" if language == dtypes.Language.Python else "b = a + i;",
        language=language,
    )
    assert "uses it" in _plan(sdfg).refusals[("i",)]
    assert sdfg.apply_transformations(MapFlattening) == 0


def test_opaque_strides_refused():
    """Contiguity has to be provable."""
    array = data.Array(dace.float64, [M, N], strides=[dace.symbol("S"), 1], total_size=dace.symbol("S") * M)
    sdfg = _elementwise_sdfg(
        "flatten_opaque_strides", dict(i="0:M", j="0:N"), {"a": (array, "A[i, j]")}, {"b": (array, "B[i, j]")}, "b = a"
    )
    assert sdfg.apply_transformations(MapFlattening) == 0


def test_pointer_connector():
    """A tasklet that uses a connector as a pointer receives the same address."""
    sdfg = _elementwise_sdfg(
        "flatten_pointer",
        dict(i="0:M", j="0:N"),
        {"a": (data.Array(dace.float64, [M, N, K]), "A[i, j, 0:K]")},
        {"b": (data.Array(dace.float64, [M, N]), "B[i, j]")},
        "b = 0; for (int k = 0; k < K; ++k) b += a[k];",
        language=dtypes.Language.CPP,
    )
    A = np.random.rand(4, 5, 6)
    _check(sdfg, ["i_j"], dict(A=A, B=np.zeros([4, 5]), M=4, N=5, K=6), ["B"], 2)


def test_pointer_range_refused():
    """A memlet moves a range of a dimension that would be merged, whose stride the tasklet may rely on."""
    sdfg = _elementwise_sdfg(
        "flatten_pointer_range",
        dict(i="0:M", j="0:N"),
        {
            "a": (data.Array(dace.float64, [M, N]), "A[i, j]"),
            "c": (data.Array(dace.float64, [M, N]), "A[0:M, 0]"),
        },
        {"b": (data.Array(dace.float64, [M, N]), "B[i, j]")},
        "b = a + c[N];",
        language=dtypes.Language.CPP,
    )
    plan = _plan(sdfg)
    assert not plan.groups
    assert "range" in plan.refusals[("i", "j")]
    assert sdfg.apply_transformations(MapFlattening) == 0


def test_array_offset_refused():
    array = data.Array(dace.float64, [M, N], offset=[1, 0], total_size=(M + 1) * N)
    sdfg = _elementwise_sdfg(
        "flatten_offset", dict(i="0:M", j="0:N"), {"a": (array, "A[i, j]")}, {"b": (array, "B[i, j]")}, "b = a"
    )
    assert "offset" in _plan(sdfg).refusals[("i", "j")]
    assert sdfg.apply_transformations(MapFlattening) == 0


def test_no_benefit_refused():
    """No access depends on the dimensions, so merging them could only overflow the index."""
    sdfg = _elementwise_sdfg(
        "flatten_no_benefit",
        dict(i="0:M", j="0:N"),
        {},
        {"b": (data.Array(dace.float64, [1]), dace.Memlet("B[0]", wcr="lambda x, y: x + y"))},
        "b = 1",
    )
    assert sdfg.apply_transformations(MapFlattening) == 0


def test_wcr():
    sdfg = _elementwise_sdfg(
        "flatten_wcr",
        dict(i="0:M", j="0:N", k="0:K"),
        {"a": (data.Array(dace.int64, [M, N, K]), "A[i, j, k]")},
        {"b": (data.Array(dace.int64, [M, N]), dace.Memlet("B[i, j]", wcr="lambda x, y: x + y"))},
        "b = a",
    )
    A = np.random.randint(1, 100, [4, 5, 6])
    _check(sdfg, ["i_j", "k"], dict(A=A, B=np.zeros([4, 5], np.int64), M=4, N=5, K=6), ["B"], 2)


def test_same_container_input_and_output():
    array = data.Array(dace.float64, [M, N])
    sdfg = _elementwise_sdfg(
        "flatten_in_out", dict(i="0:M", j="0:N"), {"a": (array, "A[i, j]")}, {"b": (array, "A[i, j]")}, "b = a + 1"
    )
    _check(sdfg, ["i_j"], dict(A=np.random.rand(4, 5), M=4, N=5), ["A"], 1)


def test_view_input():
    """Views of views have the same semantics."""
    sdfg = dace.SDFG("flatten_view_input")
    state = sdfg.add_state()
    sdfg.add_array("A", [120], dace.float64)
    sdfg.add_array("B", [4, 30], dace.float64)
    sdfg.add_view("V", [4, 30], dace.float64)
    view = state.add_access("V")
    state.add_edge(state.add_read("A"), None, view, "views", dace.Memlet("A[0:120]"))
    view.add_in_connector("views")
    state.add_mapped_tasklet(
        "compute",
        dict(i="0:4", j="0:30"),
        {"a": dace.Memlet("V[i, j]")},
        "b = a + 1",
        {"b": dace.Memlet("B[i, j]")},
        input_nodes={"V": view},
        external_edges=True,
    )
    _check(sdfg, ["i_j"], dict(A=np.random.rand(120), B=np.zeros([4, 30])), ["B"], 3)


def test_copy_within_scope():
    """The memlets into the scope name the inner container, and index the outer one with their other subset."""
    sdfg = dace.SDFG("flatten_copy_within_scope")
    sdfg.add_array("A", [4, 5], dace.float64)
    sdfg.add_array("B", [4, 5], dace.float64)
    sdfg.add_transient("tmp", [1], dace.float64)
    state = sdfg.add_state()
    entry, map_exit = state.add_map("copy", dict(i="0:4", j="0:5"))
    tmp = state.add_access("tmp")
    entry.add_scope_connectors("A")
    map_exit.add_scope_connectors("B")
    state.add_edge(state.add_read("A"), None, entry, "IN_A", dace.Memlet("A[0:4, 0:5]"))
    state.add_edge(entry, "OUT_A", tmp, None, dace.Memlet(data="tmp", subset="0", other_subset="i, j"))
    state.add_edge(tmp, None, map_exit, "IN_B", dace.Memlet(data="tmp", subset="0", other_subset="i, j"))
    state.add_edge(map_exit, "OUT_B", state.add_write("B"), None, dace.Memlet("B[0:4, 0:5]"))
    _check(sdfg, ["i_j"], dict(A=np.random.rand(4, 5), B=np.zeros([4, 5])), ["B"], 2)


def test_nested_maps():
    """Both the outer and the inner map are flattened, and memlets between them remain correct."""

    @dace.program
    def flatten_nested_maps(A: dace.float64[4, 5, 6, 7], B: dace.float64[4, 5, 6, 7]):
        for i, j in dace.map[0:4, 0:5]:
            for k, l in dace.map[0:6, 0:7]:
                B[i, j, k, l] = A[i, j, k, l] + 1

    sdfg = flatten_nested_maps.to_sdfg(simplify=True)
    assert sdfg.apply_transformations_repeated(MapFlattening) == 2
    sdfg.validate()
    assert all(len(n.map.params) == 1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    A, B = np.random.rand(4, 5, 6, 7), np.zeros([4, 5, 6, 7])
    sdfg(A=A, B=B)
    assert np.array_equal(B, A + 1)


def test_return_value():
    """The names of views do not clash with those reserved for return values."""

    @dace.program
    def flatten_return_value(A: dace.float64[4, 5]):
        return A + 1, A * 2

    sdfg = flatten_return_value.to_sdfg(simplify=True)
    assert sdfg.apply_transformations_repeated(MapFlattening) > 0
    A = np.random.rand(4, 5)
    result = sdfg(A=A)
    assert np.array_equal(result[0], A + 1) and np.array_equal(result[1], A * 2)


def test_structure_member():
    """Members of structures are used through views, which can be viewed again."""
    struct = data.Structure(dict(x=dace.float64[M, N]), name="FlattenStructure")
    sdfg = dace.SDFG("flatten_structure")
    sdfg.add_datadesc("S", struct)
    sdfg.add_array("B", [M, N], dace.float64)
    sdfg.add_view("vx", [M, N], dace.float64)
    state = sdfg.add_state()
    view = state.add_access("vx")
    state.add_edge(state.add_read("S"), None, view, "views", dace.Memlet.from_array("S.x", struct.members["x"]))
    state.add_mapped_tasklet(
        "compute",
        dict(i="0:M", j="0:N"),
        {"a": dace.Memlet("vx[i, j]")},
        "b = a + 1",
        {"b": dace.Memlet("B[i, j]")},
        input_nodes={"vx": view},
        external_edges=True,
    )
    assert sdfg.apply_transformations(MapFlattening) == 1
    assert _map_entry(sdfg).map.params == ["i_j"]
    A, B = np.random.rand(4, 5), np.zeros([4, 5])
    argument = struct.dtype._typeclass.as_ctypes()(x=A.__array_interface__["data"][0])
    sdfg(S=argument, B=B, M=4, N=5)
    assert np.array_equal(B, A + 1)


def test_structure_member_in_range():
    """The number of iterations is a member of a structure, which is not known to be an integer."""
    struct = data.Structure(dict(x=dace.float64[M, N], size=data.Scalar(dace.int64)), name="FlattenRangeStructure")
    sdfg = dace.SDFG("flatten_structure_range")
    sdfg.add_datadesc("S", struct)
    sdfg.add_view("vx", [M, N], dace.float64)
    state = sdfg.add_state()
    view = state.add_access("vx")
    state.add_edge(view, "views", state.add_write("S"), None, dace.Memlet.from_array("S.x", struct.members["x"]))
    size = symbolic.pystr_to_symbolic("S.size + 0")  # An attribute, whereas "S.size" is an integer symbol of that name
    assert isinstance(size, symbolic.Attr) and not size.is_integer
    state.add_mapped_tasklet(
        "compute",
        dict(i=subsets.Range([(0, size - 1, 1)]), j="0:N"),
        {},
        "b = 1",
        {"b": dace.Memlet("vx[i, j]")},
        output_nodes={"vx": view},
        external_edges=True,
    )
    assert sdfg.apply_transformations(MapFlattening) == 1
    entry = _map_entry(sdfg)
    assert entry.map.params == ["i_j"]
    assert not entry.map.range.ranges[0][1].has(sympy.ceiling)  # Would be a floating point number in the generated code

    x = np.zeros([4, 5])
    argument = struct.dtype._typeclass.as_ctypes()(x=x.__array_interface__["data"][0], size=3)
    sdfg(S=argument, M=4, N=5)
    assert np.all(x[:3] == 1) and np.all(x[3:] == 0)


def test_container_array():
    """An array of pointers to arrays, whose own dimensions are merged."""
    sdfg = dace.SDFG("flatten_container_array")
    sdfg.add_datadesc("A", data.ContainerArray(data.Array(dace.float64, [K]), [M, N]))
    sdfg.add_array("B", [M, N, K], dace.float64)
    sdfg.add_view("va", [K], dace.float64)
    state = sdfg.add_state()
    entry, map_exit = state.add_map("containers", dict(i="0:M", j="0:N"))
    inner_entry, inner_exit = state.add_map("elements", dict(k="0:K"))
    tasklet = state.add_tasklet("compute", {"a"}, {"b"}, "b = a + 1")
    view = state.add_access("va")
    state.add_memlet_path(state.add_read("A"), entry, view, dst_conn="views", memlet=dace.Memlet("A[i, j]"))
    state.add_memlet_path(view, inner_entry, tasklet, dst_conn="a", memlet=dace.Memlet("va[k]"))
    state.add_memlet_path(
        tasklet, inner_exit, map_exit, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i, j, k]")
    )
    MapFlattening.apply_to(sdfg, map_entry=entry)
    sdfg.validate()
    assert entry.map.params == ["i_j"]
    A, B = np.random.rand(4, 5, 6), np.zeros([4, 5, 6])
    pointers = np.array([[A[i, j].ctypes.data for j in range(5)] for i in range(4)], dtype=np.uintp)
    sdfg(A=pointers, B=B, M=4, N=5, K=6)
    assert np.array_equal(B, A + 1)


def test_reference():
    sdfg = dace.SDFG("flatten_reference")
    sdfg.add_array("A", [M, N], dace.float64)
    sdfg.add_array("B", [M, N], dace.float64)
    sdfg.add_reference("ref", [M, N], dace.float64)
    first = sdfg.add_state()
    first.add_edge(first.add_read("A"), None, first.add_write("ref"), "set", dace.Memlet("A[0:M, 0:N]"))
    state = sdfg.add_state_after(first)
    state.add_mapped_tasklet(
        "compute",
        dict(i="0:M", j="0:N"),
        {"a": dace.Memlet("ref[i, j]")},
        "b = a + 1",
        {"b": dace.Memlet("B[i, j]")},
        external_edges=True,
    )
    _check(sdfg, ["i_j"], dict(A=np.random.rand(4, 5), B=np.zeros([4, 5]), M=4, N=5), ["B"], 2)


def _nested_sdfg(name, inputs, outputs, symbol_mapping, fill, containers):
    """An SDFG with a map over ``i, j`` around a nested SDFG that ``fill`` creates the contents of."""
    sdfg = dace.SDFG(name)
    state = sdfg.add_state()
    nsdfg = dace.SDFG("nested")
    for container, desc in containers.items():
        sdfg.add_datadesc(container, copy.deepcopy(desc))
        nsdfg.add_datadesc(container, copy.deepcopy(desc))
    for symbol in {"M", "N", "K"} - sdfg.symbols.keys():
        sdfg.add_symbol(symbol, dace.int32)
    for symbol in ({"M", "N", "K"} | symbol_mapping.keys()) - nsdfg.symbols.keys():
        nsdfg.add_symbol(symbol, dace.int32)
    fill(nsdfg)
    entry, map_exit = state.add_map("compute", dict(i="0:M", j="0:N"))
    mapping = {s: s for s in ("M", "N", "K")}
    node = state.add_nested_sdfg(nsdfg, set(inputs), set(outputs), {**mapping, **symbol_mapping})
    for container in inputs:
        memlet = dace.Memlet.from_array(container, containers[container])
        state.add_memlet_path(state.add_read(container), entry, node, dst_conn=container, memlet=memlet)
    for container in outputs:
        memlet = dace.Memlet.from_array(container, containers[container])
        state.add_memlet_path(node, map_exit, state.add_write(container), src_conn=container, memlet=memlet)
    # Uses the symbol names of the parent, as the ``FlattenMaps`` pass does before flattening
    dealias.integrate_nested_sdfg(nsdfg)
    for child in nsdfg.all_sdfgs_recursive():
        dealias.integrate_nested_sdfgs_within(child)
    return sdfg


def test_nested_sdfg_loop():
    """Accesses in a nested SDFG use mapped and internal symbols."""

    def fill(nsdfg):
        loop = dace.sdfg.state.LoopRegion("loop", "k < K", "k", "k = 0", "k = k + 1")
        nsdfg.add_node(loop, is_start_block=True)
        state = loop.add_state("body", is_start_block=True)
        tasklet = state.add_tasklet("compute", {"a", "c"}, {"b"}, "b = a + c")
        state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[row, j, k]"))
        state.add_edge(state.add_read("C"), None, tasklet, "c", dace.Memlet("C[k]"))
        state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[row, j, k]"))

    array = data.Array(dace.float64, [M, N, K])
    sdfg = _nested_sdfg(
        "flatten_nested_loop",
        ["A", "C"],
        ["B"],
        {"row": "i", "j": "j"},
        fill,
        {"A": array, "B": array, "C": data.Array(dace.float64, [K])},
    )
    arguments = dict(A=np.random.rand(4, 5, 6), B=np.zeros([4, 5, 6]), C=np.random.rand(6), M=4, N=5, K=6)
    _check(sdfg, ["i_j"], arguments, ["B"], 2)
    node = next(n for n in sdfg.start_state.nodes() if isinstance(n, nodes.NestedSDFG))
    assert not {"row", "i", "j"} & (node.symbol_mapping.keys() | node.sdfg.symbols.keys())


def test_nested_sdfg_symbol_assumptions():
    """Descriptors in a nested SDFG remain equivalent if their symbols have assumptions."""
    # If the symbols are not consistent, the outcome depends on their order in a set, i.e., on their names
    for suffix in range(16):
        height, width = (dace.symbol(f"{name}{suffix}", positive=True) for name in ("H", "W"))
        array = data.Array(dace.float64, [height, width])
        sdfg = dace.SDFG("flatten_nested_assumptions")
        sdfg.add_datadesc("A", copy.deepcopy(array))
        sdfg.add_datadesc("B", copy.deepcopy(array))
        state = sdfg.add_state()
        nsdfg = dace.SDFG("nested")
        nsdfg.add_datadesc("A", copy.deepcopy(array))
        nsdfg.add_datadesc("B", copy.deepcopy(array))
        nsdfg.add_symbol("i", dace.int64)
        nsdfg.add_symbol("j", dace.int64)
        body = nsdfg.add_state()
        tasklet = body.add_tasklet("compute", {"a"}, {"b"}, "b = a + 1")
        body.add_edge(body.add_read("A"), None, tasklet, "a", dace.Memlet("A[i, j]"))
        body.add_edge(tasklet, "b", body.add_write("B"), None, dace.Memlet("B[i, j]"))
        entry, exit_node = state.add_map("map", {"i": f"0:H{suffix}", "j": f"0:W{suffix}"})
        mapping = {name: name for name in ("i", "j", f"H{suffix}", f"W{suffix}")}
        node = state.add_nested_sdfg(nsdfg, {"A"}, {"B"}, mapping)
        state.add_memlet_path(state.add_read("A"), entry, node, dst_conn="A", memlet=dace.Memlet.from_array("A", array))
        state.add_memlet_path(
            node, exit_node, state.add_write("B"), src_conn="B", memlet=dace.Memlet.from_array("B", array)
        )
        sdfg.validate()

        assert sdfg.apply_transformations(MapFlattening) == 1
        sdfg.validate()
        for name in ("A", "B"):
            assert node.sdfg.arrays[name].shape == (height * width,)


def test_nested_sdfg_control_flow():
    """Containers are read in interstate edges and conditions."""

    def fill(nsdfg):
        first = nsdfg.add_state("first", is_start_block=True)
        conditional = dace.sdfg.state.ConditionalBlock("conditional")
        nsdfg.add_node(conditional)
        nsdfg.add_edge(first, conditional, dace.InterstateEdge(assignments={"mask": "I[i, j]"}))
        branch = dace.sdfg.state.ControlFlowRegion("branch")
        conditional.add_branch("mask > 0 and A[i, j, 1] > 0.25", branch)
        state = branch.add_state("body", is_start_block=True)
        tasklet = state.add_tasklet("compute", {"a"}, {"b"}, "b = a + 1")
        state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[i, j, 0]"))
        state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[i, j]"))

    sdfg = _nested_sdfg(
        "flatten_nested_control_flow",
        ["A", "I"],
        ["B"],
        {"i": "i", "j": "j"},
        fill,
        {
            "A": data.Array(dace.float64, [M, N, K]),
            "B": data.Array(dace.float64, [M, N]),
            "I": data.Array(dace.int32, [M, N]),
        },
    )
    rng = np.random.default_rng(0)
    arguments = dict(A=rng.random([4, 5, 6]), B=np.zeros([4, 5]), I=rng.integers(0, 2, [4, 5], np.int32), M=4, N=5, K=6)
    _check(sdfg, ["i_j"], arguments, ["B"], 3)


def test_two_levels_of_nested_sdfgs():
    """The accesses are two nested SDFGs away from the map."""
    array = data.Array(dace.float64, [M, N])

    def fill(nsdfg):
        innermost = dace.SDFG("innermost")
        for container in ("A", "B"):
            innermost.add_datadesc(container, copy.deepcopy(array))
        for symbol in {"M", "N", "p", "q"} - innermost.symbols.keys():
            innermost.add_symbol(symbol, dace.int32)
        inner_state = innermost.add_state()
        tasklet = inner_state.add_tasklet("compute", {"a"}, {"b"}, "b = a + 1")
        inner_state.add_edge(inner_state.add_read("A"), None, tasklet, "a", dace.Memlet("A[p, q]"))
        inner_state.add_edge(tasklet, "b", inner_state.add_write("B"), None, dace.Memlet("B[p, q]"))
        state = nsdfg.add_state()
        node = state.add_nested_sdfg(innermost, {"A"}, {"B"}, {"M": "M", "N": "N", "p": "x", "q": "y"})
        state.add_edge(state.add_read("A"), None, node, "A", dace.Memlet("A[0:M, 0:N]"))
        state.add_edge(node, "B", state.add_write("B"), None, dace.Memlet("B[0:M, 0:N]"))

    sdfg = _nested_sdfg("flatten_two_levels", ["A"], ["B"], {"x": "i", "y": "j"}, fill, {"A": array, "B": array})
    _check(sdfg, ["i_j"], dict(A=np.random.rand(4, 5), B=np.zeros([4, 5]), M=4, N=5, K=1), ["B"], 2)


@pytest.mark.parametrize("use", ("tasklet", "condition", "assignment", "indirection", "mapping"))
def test_nested_sdfg_refused(use):
    """The nested SDFG uses the map parameters for more than indexing."""
    array = data.Array(dace.float64, [M, N])

    def fill(nsdfg):
        first = nsdfg.add_state("first", is_start_block=True)
        state = nsdfg.add_state("second")
        edge = {
            "tasklet": dace.InterstateEdge(),
            "condition": dace.InterstateEdge("i > 1"),
            "assignment": dace.InterstateEdge(assignments={"other": "j + 1"}),
            "indirection": dace.InterstateEdge(assignments={"other": "A[I[i, j], j]"}),
            "mapping": dace.InterstateEdge("next_row > 1"),
        }[use]
        nsdfg.add_edge(first, state, edge)
        tasklet = state.add_tasklet("compute", {"a"}, {"b"}, "b = a + i" if use == "tasklet" else "b = a")
        state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[i, j]"))
        state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[i, j]"))

    containers = {"A": array, "B": array, "I": data.Array(dace.int32, [M, N])}
    symbol_mapping = {"i": "i", "j": "j"} | ({"next_row": "i + 1"} if use == "mapping" else {})
    sdfg = _nested_sdfg("flatten_nested_refused", ["A", "I"], ["B"], symbol_mapping, fill, containers)
    sdfg.validate()
    assert not _plan(sdfg).groups
    assert sdfg.apply_transformations(MapFlattening) == 0


@pytest.mark.parametrize("language", (dtypes.Language.Python, dtypes.Language.CPP))
def test_index_recovery(language):
    """Accesses that are not contiguous, and other uses of the parameters, recover the original indices."""
    code = "b = a + c * 2 + h + i * 100 + j"
    sdfg = _elementwise_sdfg(
        f"flatten_recovery_{language.name}",
        dict(i="0:M", j="1:N:2"),
        {
            "a": (data.Array(dace.float64, [M, 8]), "A[i, j]"),
            "c": (data.Array(dace.float64, [8]), "C[j]"),
            "h": (data.Array(dace.float64, [10, M]), "H[j + 1, i]"),
        },
        {"b": (data.Array(dace.float64, [M, 8]), "B[i, j]")},
        code if language == dtypes.Language.Python else code + ";",
        language=language,
    )
    sdfg.replace("N", 8)
    assert not _plan(sdfg).groups
    arguments = dict(A=np.random.rand(5, 8), C=np.random.rand(8), H=np.random.rand(10, 5), B=np.zeros([5, 8]), M=5)
    _check(sdfg, ["i_j"], arguments, ["B"], 2, allow_index_recovery=True)


def test_index_recovery_per_container():
    """A container with any access that is not contiguous keeps all of its accesses."""
    array = data.Array(dace.float64, [M, N])
    sdfg = _elementwise_sdfg(
        "flatten_recovery_per_container",
        dict(i="0:M", j="0:N"),
        {"a": (array, "A[i, j]"), "c": (array, "C[i, j]"), "d": (array, "C[0, j]")},
        {"b": (array, "B[i, j]")},
        "b = a + 2 * c + 3 * d",
    )
    arguments = dict(A=np.random.rand(4, 5), C=np.random.rand(4, 5), B=np.zeros([4, 5]), M=4, N=5)
    _check(sdfg, ["i_j"], arguments, ["B"], 2, allow_index_recovery=True)
    assert {name.removeprefix("__flat_") for name in _views(sdfg)} == {"A", "B"}


def test_index_recovery_nested_sdfg():
    """A nested SDFG uses the merged index and one of the original indices."""

    def fill(nsdfg):
        first = nsdfg.add_state("first", is_start_block=True)
        state = nsdfg.add_state("second")
        nsdfg.add_edge(first, state, dace.InterstateEdge(assignments={"weight": "i + 2"}))
        tasklet = state.add_tasklet("compute", {"a"}, {"b"}, "b = a * weight")
        state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[i, j]"))
        state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[i, j]"))

    array = data.Array(dace.float64, [M, N])
    sdfg = _nested_sdfg("flatten_recovery_nested", ["A"], ["B"], {"i": "i", "j": "j"}, fill, {"A": array, "B": array})
    arguments = dict(A=np.random.rand(4, 5), B=np.zeros([4, 5]), M=4, N=5, K=1)
    _check(sdfg, ["i_j"], arguments, ["B"], 2, allow_index_recovery=True)


def test_collapse():
    array = data.Array(dace.float64, [M, N])
    sdfg = _elementwise_sdfg(
        "flatten_omp_loops",
        dict(i="0:M", j="0:N"),
        {"a": (array, "A[i, j]")},
        {"b": (array, "B[i, j]")},
        "b = a + 1",
        dtypes.ScheduleType.CPU_Multicore(collapse=2),
    )
    _check(sdfg, ["i_j"], dict(A=np.random.rand(4, 5), B=np.zeros([4, 5]), M=4, N=5), ["B"])
    assert " collapse(" not in sdfg.generate_code()[0].clean_code


@pytest.mark.parametrize(
    "params, block_size, merged, expected",
    [
        ("ij", [32, 4, 1], ["ij"], [128, 1, 1]),
        ("ij", [32], ["ij"], [32, 1, 1]),
        ("ijk", [32, 4, 2], ["i", "jk"], [128, 2, 1]),
        ("ijk", [32, 4, 2], ["ij", "k"], [32, 8, 1]),
        ("abcdef", [32, 4, 2], ["abc", "d", "ef"], [128, 2, 1]),
        ("abcdef", [32, 4, 2], ["a", "b", "c", "d", "ef"], [128, 2, 1]),
    ],
)
def test_gpu_block_size(params, block_size, merged, expected):
    """The number of threads per block does not change."""
    # Every set of dimensions is contiguous in an array of its own
    inputs = {
        f"x{k}": (data.Array(dace.float64, [8] * len(group)), f"A{k}[{', '.join(group)}]")
        for k, group in enumerate(merged)
    }
    sdfg = _elementwise_sdfg(
        "flatten_block_size",
        dict.fromkeys(params, "0:8"),
        inputs,
        {"y": (data.Array(dace.float64, [1]), dace.Memlet("B[0]", wcr="lambda x, y: x + y"))},
        f"y = {' + '.join(inputs)}",
        dtypes.ScheduleType.GPU_Device(block_size=block_size),
    )
    assert sdfg.apply_transformations(MapFlattening) == 1
    assert _map_entry(sdfg).map.params == ["_".join(group) for group in merged]
    assert _map_entry(sdfg).map.schedule.block_size == tuple(expected)


def _thread_block_sdfg(block_size=None, **thread_block_attributes):
    """A kernel over ``i, j`` with a thread-block map over ``k, l``."""
    array = data.Array(dace.float64, [4, 5, 8, 4], storage=dtypes.StorageType.GPU_Global)
    sdfg = dace.SDFG("flatten_thread_block")
    sdfg.add_datadesc("A", array)
    sdfg.add_datadesc("B", copy.deepcopy(array))
    state = sdfg.add_state()
    kernel, kernel_exit = state.add_map(
        "kernel", dict(i="0:4", j="0:5"), dtypes.ScheduleType.GPU_Device(block_size=block_size)
    )
    block, block_exit = state.add_map(
        "block", dict(k="0:8", l="0:4"), dtypes.ScheduleType.GPU_ThreadBlock(**thread_block_attributes)
    )
    tasklet = state.add_tasklet("compute", {"a"}, {"b"}, "b = a + 1")
    state.add_memlet_path(
        state.add_read("A"), kernel, block, tasklet, dst_conn="a", memlet=dace.Memlet("A[i, j, k, l]")
    )
    state.add_memlet_path(
        tasklet, block_exit, kernel_exit, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i, j, k, l]")
    )
    return sdfg, state, kernel, block


def test_gpu_block_size_of_thread_block_maps():
    """The block size of a kernel with thread-block maps refers to those maps, not to the kernel's own dimensions."""
    sdfg, state, kernel, block = _thread_block_sdfg([4, 8, 1])
    with pytest.raises(ValueError):
        MapFlattening.apply_to(sdfg, map_entry=block)
    MapFlattening.apply_to(sdfg, map_entry=kernel)
    assert kernel.map.params == ["i_j"]
    assert kernel.map.schedule.block_size == (4, 8, 1)
    sdfg.validate()


def test_gpu_thread_block_map():
    sdfg, state, kernel, block = _thread_block_sdfg()
    assert sdfg.apply_transformations_repeated(MapFlattening) == 2
    assert kernel.map.params == ["i_j"] and block.map.params == ["k_l"]
    sdfg.validate()


@pytest.mark.parametrize("attribute", ("dynamic", "strided"))
def test_gpu_thread_block_map_refused(attribute):
    """The dimensions of a strided map stride by those of the thread block, and dynamic maps have only one."""
    sdfg, state, kernel, block = _thread_block_sdfg(**{attribute: True})
    assert sdfg.apply_transformations_repeated(MapFlattening) == 1
    assert kernel.map.params == ["i_j"] and block.map.params == ["k", "l"]


def _masked_sdfg(name, height, width, channels, storage=dtypes.StorageType.GPU_Global):
    """Multiplies all channels of an image with a mask."""
    image = data.Array(dace.float32, [height, width, channels], storage=storage)
    return _elementwise_sdfg(
        name,
        dict(i=f"0:{height}", j=f"0:{width}", c=f"0:{channels}"),
        {"a": (image, "A[i, j, c]"), "m": (data.Array(dace.float32, [height, width], storage=storage), "K[i, j]")},
        {"b": (image, "B[i, j, c]")},
        "b = a * m",
        dtypes.ScheduleType.GPU_Device if storage == dtypes.StorageType.GPU_Global else dtypes.ScheduleType.Default,
    )


@pytest.mark.parametrize("schedule", (dtypes.ScheduleType.GPU_Device, dtypes.ScheduleType.Default))
def test_gpu_kernel_grid_limit(schedule):
    """The second innermost dimension of a kernel cannot be larger than 65535, so it is not merged beyond that."""
    for height, width, applicable in ((255, 257, True), (256, 256, False), (M, N, False)):
        sdfg = _masked_sdfg("flatten_grid_limit", height, width, 3)
        _map_entry(sdfg).map.schedule = schedule
        assert bool(_plan(sdfg).groups) == applicable
    assert _plan(_masked_sdfg("flatten_grid_limit_cpu", M, N, 3, dtypes.StorageType.Default)).groups


def test_gpu_kernel_grid_limit_other_groups():
    """Only the dimensions that would exceed the limit remain separate."""
    storage = dtypes.StorageType.GPU_Global
    sdfg = _elementwise_sdfg(
        "flatten_grid_limit_groups",
        dict(a="0:M", b="0:N", c="0:M", d="0:N", e="0:3"),
        {"x": (data.Array(dace.float32, [M, N], storage=storage), "A[a, b]")},
        {
            "y": (
                data.Array(dace.float32, [M, N, 3], storage=storage),
                dace.Memlet("B[c, d, e]", wcr="lambda x, y: x + y"),
            )
        },
        "y = x",
        dtypes.ScheduleType.GPU_Device,
    )
    plan = _plan(sdfg)
    assert [group.params for group in plan.groups] == [["c", "d", "e"], ["a", "b"]] or [
        group.params for group in plan.groups
    ] == [["a", "b"], ["c", "d", "e"]]

    sdfg.arrays["A"].set_shape([M, N], strides=[N + 1, 1], total_size=M * (N + 1))
    assert [group.params for group in _plan(sdfg).groups] == [["c", "d", "e"]]


def _run_on_gpu(sdfg, expected_params, inputs, output, **symbols):
    """Flattens and runs a program on GPU arrays."""
    import cupy  # Only available with a GPU

    assert sdfg.apply_transformations(MapFlattening) == 1
    assert _map_entry(sdfg).map.params == expected_params
    arrays = {name: cupy.asarray(array) for name, array in inputs.items()}
    result = cupy.zeros_like(arrays["A"])
    sdfg(**arrays, B=result, **symbols)
    cupy.cuda.runtime.deviceSynchronize()
    assert np.allclose(cupy.asnumpy(result), output)


@pytest.mark.gpu
def test_gpu_six_dimensions():
    """Three sets of dimensions in a padded array, which become the three dimensions of the kernel."""
    sizes = [4, 3, 5, 6, 7, 8]
    strides = [15 * 400, 5 * 400, 400, 64, 8, 1]  # Rows of 7 * 8 and planes of 6 * 64 elements are padded
    array = data.Array(
        dace.float32, sizes, strides=strides, total_size=4 * strides[0], storage=dtypes.StorageType.GPU_Global
    )
    sdfg = _elementwise_sdfg(
        "flatten_gpu_six_dimensions",
        {param: f"0:{size}" for param, size in zip("abcdef", sizes)},
        {"x": (array, "A[a, b, c, d, e, f]")},
        {"y": (array, "B[a, b, c, d, e, f]")},
        "y = x + 1",
        dtypes.ScheduleType.GPU_Device,
    )
    A = np.zeros(4 * strides[0], np.float32)
    logical = np.lib.stride_tricks.as_strided(A, sizes, [4 * s for s in strides])
    logical[:] = np.random.rand(*sizes)
    expected = np.zeros_like(A)
    np.lib.stride_tricks.as_strided(expected, sizes, [4 * s for s in strides])[:] = logical + 1
    _run_on_gpu(sdfg, ["a_b_c", "d", "e_f"], dict(A=A), expected)


@pytest.mark.gpu
def test_gpu_grid_within_limit():
    A, K = np.random.rand(200, 300, 3).astype(np.float32), np.random.rand(200, 300).astype(np.float32)
    sdfg = _masked_sdfg("flatten_gpu_grid", 200, 300, 3)
    _run_on_gpu(sdfg, ["i_j", "c"], dict(A=A, K=K), A * K[:, :, None])


def test_vectorization():
    """The innermost dimension is shorter than the vector length until the map is flattened."""
    array = data.Array(dace.float64, [N, M, 3])
    sdfg = _elementwise_sdfg(
        "flatten_vectorize",
        dict(i="0:N", j="0:M", c="0:3"),
        {"a": (array, "A[i, j, c]")},
        {"b": (array, "B[i, j, c]")},
        "b = a * 2",
    )
    assert sdfg.apply_transformations(MapFlattening) == 1
    assert sdfg.apply_transformations(Vectorization, options={"vector_len": 8}) == 1
    assert "vec<double, 8>" in sdfg.generate_code()[0].code
    # Vector types are only accessed at aligned addresses, which NumPy does not guarantee
    buffer = np.zeros(2 * 5 * 7 * 3 + 32)
    start = -(buffer.ctypes.data // 8) % 8
    A, B = buffer[start : start + 105].reshape(5, 7, 3), buffer[start + 112 : start + 217].reshape(5, 7, 3)
    A[:] = np.random.rand(5, 7, 3)
    with dace.config.set_temporary("compiler", "allow_view_arguments", value=True):
        sdfg(A=A, B=B, N=5, M=7)
    assert np.array_equal(B, A * 2)


_SEQUENTIAL_ITERATION_CASES = (
    ([4, 2, 1], ["i_j_k"]),
    ([1, 2, 4], ["i", "j", "k"]),
    ([2, 5, 1], ["i", "j", "k"]),
)


@pytest.mark.parametrize("strides, expected_params", _SEQUENTIAL_ITERATION_CASES)
def test_sequential_iteration_order(strides, expected_params):
    """A sequential recurrence observes both reversal and merging across an intervening loop."""
    array = data.Array(dace.int32, [2, 2, 2], strides=strides)
    scalar = data.Array(dace.int32, [1])
    sdfg = _elementwise_sdfg(
        "flatten_sequential_order",
        dict(i="0:2", j="0:2", k="0:2"),
        {"a": (array, "A[i,j,k]"), "b": (scalar, "B[0]")},
        {"out": (scalar, "B[0]")},
        "out = 2*b + a",
        dtypes.ScheduleType.Sequential,
    )
    sdfg.apply_transformations(MapFlattening, validate_all=True)
    assert _map_entry(sdfg).map.params == expected_params
    buf = np.arange(int(array.total_size), dtype=np.int32)
    A = np.ndarray(array.shape, dtype=buf.dtype, buffer=buf, strides=tuple(s * buf.itemsize for s in strides))
    B = np.zeros(1, np.int32)
    with dace.config.set_temporary("compiler", "allow_view_arguments", value=True):
        sdfg(A=A, B=B)
    expected = 0
    for x in A.flat:
        expected = 2 * expected + x
    assert B[0] == expected


def test_empty_symbolic_ranges():
    """Two negative signed extents must still give an empty Cartesian product."""
    sdfg = _elementwise_sdfg(
        "flatten_empty_ranges",
        dict(i="2:N", j="2:N"),
        {},
        {"b": (data.Array(dace.int32, [16]), "B[(N-2)*(i-2) + j-2]")},
        "b = 1",
    )
    sdfg.add_symbol("N", dace.int32)
    assert sdfg.apply_transformations(MapFlattening, validate_all=True) == 1
    compiled = sdfg.compile()
    for n in (1, 2, 3, 6):
        result = np.zeros(16, np.int32)
        compiled(B=result, N=n)
        assert np.array_equal(result, np.arange(16) < max(n - 2, 0) ** 2)


def test_flat_index_does_not_shadow_tasklet_local():
    """Tasklets write their outputs in the scope of their variables, which must not hide the merged index."""
    array = data.Array(dace.int32, [2, 2])
    sdfg = _elementwise_sdfg(
        "flatten_tasklet_local",
        dict(i="0:2", j="0:2"),
        {"a": (array, "A[i,j]")},
        {"b": (array, "B[i,j]")},
        "int i_j = 0, flat_B = 0; b = a + i_j + flat_B;",
        language=dtypes.Language.CPP,
    )
    arguments = dict(A=np.array([[0, 1], [2, 3]], dtype=np.int32), B=np.zeros((2, 2), np.int32))
    _check(sdfg, ["i_j_0"], arguments, ["B"])


@pytest.mark.parametrize("nested", (False, True))
def test_gpu_cpp_tasklet_refused(nested):
    """C++ tasklets in GPU maps may use thread and block IDs, which change with the shape of the map."""
    code = "b = a + threadIdx.x;"
    array = data.Array(dace.int32, [M, N], storage=dtypes.StorageType.GPU_Global)

    def fill(nsdfg):
        state = nsdfg.add_state()
        tasklet = state.add_tasklet("compute", {"a"}, {"b"}, code, language=dtypes.Language.CPP)
        state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[i, j]"))
        state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[i, j]"))

    if nested:
        sdfg = _nested_sdfg("flatten_gpu_cpp", ["A"], ["B"], {"i": "i", "j": "j"}, fill, {"A": array, "B": array})
    else:
        sdfg = _elementwise_sdfg(
            "flatten_gpu_cpp",
            dict(i="0:M", j="0:N"),
            {"a": (array, "A[i, j]")},
            {"b": (array, "B[i, j]")},
            code,
            language=dtypes.Language.CPP,
        )
    for schedule in (dtypes.ScheduleType.GPU_Device, dtypes.ScheduleType.Default):
        _map_entry(sdfg).map.schedule = schedule
        assert "C++" in _plan(sdfg).refusals[("i", "j")]
        for recover in (False, True):
            assert sdfg.apply_transformations(MapFlattening, options=dict(allow_index_recovery=recover)) == 0


def test_nested_tasklet_identifiers():
    """The merged index that a nested SDFG receives does not have the name of a variable in one of its tasklets."""

    def fill(nsdfg):
        state = nsdfg.add_state()
        code = "int i_j = 0; b = a + i_j;"
        tasklet = state.add_tasklet("compute", {"a"}, {"b"}, code, language=dtypes.Language.CPP)
        state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[i,j]"))
        state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[i,j]"))

    array = data.Array(dace.int32, [M, N])
    sdfg = _nested_sdfg("flatten_nested_tasklet", ["A"], ["B"], {"i": "i", "j": "j"}, fill, {"A": array, "B": array})
    arguments = dict(A=np.ones((2, 3), np.int32), B=np.zeros((2, 3), np.int32), M=2, N=3, K=1)
    _check(sdfg, ["i_j_0"], arguments, ["B"], 2)


if __name__ == "__main__":
    test_flatten_all()
    test_6d_padded_strides()
    test_6d_permuted_output()
    test_mixed_ranks()
    test_already_linear()
    test_broadcast_refused()
    test_outer_offset()
    test_inner_halo_refused()
    test_partial_halo()
    test_fortran_order()
    test_partial_fortran_order_refused("padding")
    test_partial_fortran_order_refused("halo")
    test_partial_fortran_order_keeps_other_groups()
    test_strided_runs()
    test_map_step()
    test_negative_direction()
    test_not_neighboring_refused()
    test_transposed_refused()
    test_triangular_refused()
    test_parameter_in_tasklet_refused(dtypes.Language.Python)
    test_parameter_in_tasklet_refused(dtypes.Language.CPP)
    test_opaque_strides_refused()
    test_pointer_connector()
    test_pointer_range_refused()
    test_array_offset_refused()
    test_no_benefit_refused()
    test_wcr()
    test_same_container_input_and_output()
    test_view_input()
    test_copy_within_scope()
    test_nested_maps()
    test_return_value()
    test_structure_member()
    test_structure_member_in_range()
    test_container_array()
    test_reference()
    test_nested_sdfg_loop()
    test_nested_sdfg_symbol_assumptions()
    test_nested_sdfg_control_flow()
    test_two_levels_of_nested_sdfgs()
    for use in ("tasklet", "condition", "assignment", "indirection", "mapping"):
        test_nested_sdfg_refused(use)
    test_index_recovery(dtypes.Language.Python)
    test_index_recovery(dtypes.Language.CPP)
    test_index_recovery_per_container()
    test_index_recovery_nested_sdfg()
    test_collapse()
    test_gpu_block_size("ij", [32, 4, 1], ["ij"], [128, 1, 1])
    test_gpu_block_size_of_thread_block_maps()
    test_gpu_thread_block_map()
    for attribute in ("dynamic", "strided"):
        test_gpu_thread_block_map_refused(attribute)
    test_gpu_kernel_grid_limit(dtypes.ScheduleType.GPU_Device)
    test_gpu_kernel_grid_limit(dtypes.ScheduleType.Default)
    test_gpu_kernel_grid_limit_other_groups()
    test_gpu_six_dimensions()
    test_gpu_grid_within_limit()
    test_vectorization()
    for strides, expected_params in _SEQUENTIAL_ITERATION_CASES:
        test_sequential_iteration_order(strides, expected_params)
    test_empty_symbolic_ranges()
    test_flat_index_does_not_shadow_tasklet_local()
    test_gpu_cpp_tasklet_refused(False)
    test_gpu_cpp_tasklet_refused(True)
    test_nested_tasklet_identifiers()
