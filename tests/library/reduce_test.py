# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import itertools
import warnings

import numpy as np
import pytest

import dace
import dace.libraries.standard as std
from dace import SDFG, Memlet, dtypes, nodes
from dace.libraries.standard.nodes.reduce import ExpandReduceCUDADevice, ExpandReducePure, ExpandReducePureSequentialDim
from dace.transformation.auto.auto_optimize import set_fast_implementations
from dace.transformation.passes.finalize.finalize import refuse_silent_pure

C_in, C_out, H, K, N, W = (dace.symbol(s, dace.int64) for s in ("C_in", "C_out", "H", "K", "N", "W"))


def make_sdfg():
    g = SDFG("prog")
    g.add_array("A", (N, 1, 1, C_in, C_out), dace.float32, strides=(C_in * C_out, C_in * C_out, C_in * C_out, C_out, 1))
    g.add_array("C", (N, H, W, C_out), dace.float32, strides=(C_out * H * W, C_out * W, C_out, 1))

    st0 = g.add_state("st0", is_start_block=True)
    st = st0

    A = st.add_access("A")
    C = st.add_access("C")
    R = st.add_reduce("lambda x, y: x + y", [1, 2, 3], 0)
    st.add_edge(A, None, R, "_in", Memlet(expr="A[0:N, 0, 0, 0:C_in, 0:C_out]"))
    st.add_edge(R, "_out", C, None, Memlet(expr="C[0:N, 5, 5, 0:C_out]"))

    return g, R


def test_library_node_expand_reduce_pure():
    n, cin, cout = 7, 7, 7
    h, k, w = 25, 35, 45
    A = np.ones((n, 1, 1, cin, cout), np.float32)

    g, R = make_sdfg()
    R.implementation = "pure-seq"
    g.validate()
    g.compile()

    wantC = np.ones((n, h, w, cout), np.float32) * 42
    g(A=A, C=wantC, N=n, C_in=cin, C_out=cout, H=h, K=k, W=w)

    g, R = make_sdfg()
    R.implementation = "pure"
    g.validate()
    g.compile()

    gotC = np.ones((n, h, w, cout), np.float32) * 42
    g(A=A, C=gotC, N=n, C_in=cin, C_out=cout, H=h, K=k, W=w)
    assert np.allclose(wantC, gotC)


def test_pure_seq_row_sums_in_a_map():
    """A sequential reduction per map iteration: its output is one element of the destination, so the
    nested SDFG connects the outer containers and indexes them absolutely."""

    @dace.program
    def row_sums(A: dace.float64[10, 4], B: dace.float64[10]):
        for i in dace.map[0:10]:
            B[i] = np.sum(A[i, :])

    sdfg = row_sums.to_sdfg()
    rednode = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, std.Reduce))
    rednode.implementation = "pure-seq"

    A = np.random.rand(10, 4)
    B = np.zeros(10)
    sdfg(A=A, B=B)
    assert np.allclose(B, A.sum(axis=1))


_impls = ["pure", "CUDA (device)", "pure-seq", "GPUAuto"]
_case_params = [
    ([1, 64, 60, 60], (0, 2, 3), [64], np.float32),
    ([8, 512, 4096], (0, 1), [4096], np.float32),
    ([8, 512, 4096], (0, 1), [4096], np.float64),
    ([1024, 8], (0), [8], np.float32),
    ([111, 111, 111], (0, 1), [111], np.float64),
    ([111, 111, 111], (1, 2), [111], np.float64),
    ([1000000], (0), [1], np.float64),
    ([1111111], (0), [1], np.float64),
    ([123, 21, 26, 8], (1, 2), [123, 8], np.float32),
    ([2, 512, 2], (0, 2), [512], np.float32),
    ([512, 555, 257], (0, 2), [555], np.float64),
]


#: Reductions over leading or interior axes, which the explicitly requested CUB expansion refuses.
cub_refused_cases = [_case_params[i] for i in (0, 1, 2, 3, 4, 8, 9, 10)]
multidim_cases = [
    (impl, case)
    for impl, case in itertools.product(_impls, _case_params)
    if not (impl == "CUDA (device)" and case in cub_refused_cases)
]


def multidim_reduction(impl, test_case):
    """The offloaded ``b[:] = np.sum(a, axis=axes)`` with its Reduce set to ``impl``, and its arguments."""
    in_shape, axes, out_shape, dtype = test_case

    @dace.program
    def multidimred(a, b):
        b[:] = np.sum(a, axis=axes)

    a = np.random.rand(*in_shape).astype(dtype)
    b = np.random.rand(*out_shape).astype(dtype)
    sdfg = multidimred.to_sdfg(a, b)
    # One build folder per case: parallel workers compiling the same name overwrite each other's library.
    sdfg.name = f"multidimred_{_impls.index(impl)}_{_case_params.index(test_case)}"
    sdfg.apply_gpu_transformations()
    rednode = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, std.Reduce))
    rednode.implementation = impl
    return sdfg, a, b


@pytest.mark.gpu
@pytest.mark.parametrize("impl,test_case", multidim_cases)
def test_multidim_gpu(impl, test_case):
    sdfg, a, b = multidim_reduction(impl, test_case)

    sdfg(a, b)

    assert np.allclose(b, np.sum(a, axis=test_case[1]))


@pytest.mark.gpu
@pytest.mark.parametrize("test_case", cub_refused_cases)
def test_the_requested_cub_expansion_refuses_leading_or_interior_axes(test_case):
    sdfg, a, b = multidim_reduction("CUDA (device)", test_case)
    with pytest.raises(NotImplementedError, match="CUB reduces all axes or the last ones"):
        sdfg(a, b)


def test_gpu_auto_expansion_keeps_descriptor_ranks_consistent():
    """The GPU-auto expansion may FLATTEN the planner input (``(M, N, K) -> (M*N, K)``); the
    reassigned shape/strides must be accompanied by a matching-rank offset, or the descriptor is
    invalid and the host-side inline at codegen dies with 'Offset must be the same size as shape'
    (samples/optimization/matmul.py, offloaded). Codegen-only: no GPU needed."""

    @dace.program
    def flat_reduce(inp_tensor: dace.float64[16, 8, 32], out_matrix: dace.float64[16, 8]):
        out_matrix[:] = np.sum(inp_tensor, axis=2)

    sdfg = flat_reduce.to_sdfg(simplify=True)
    # The offloader reports what it placed on the device; an empty result means the graph
    # came back running on the host, which every assertion below would then be testing.
    assert sdfg.apply_gpu_transformations()
    # Library nodes as well as maps: a graph whose only work is a Reduce carries its device
    # schedule on the library node and has no map at all until the node is expanded.
    assert any(
        node.schedule in dtypes.GPU_SCHEDULES
        for nested in sdfg.all_sdfgs_recursive()
        for state in nested.states()
        for node in state.nodes()
        if isinstance(node, (nodes.EntryNode, nodes.LibraryNode))
    )
    sdfg.expand_library_nodes()
    for sub in sdfg.all_sdfgs_recursive():
        for name, desc in sub.arrays.items():
            if isinstance(desc, dace.data.Array):
                assert len(desc.offset) == len(desc.shape), (
                    f"{sub.name}::{name}: offset rank {len(desc.offset)} != shape rank {len(desc.shape)}"
                )
    sdfg.generate_code()


def device_reduce_through_connectors() -> dace.SDFG:
    """A top-level ``CUDA (device)`` sum wired through the node's own ``_in``/``_out`` connectors."""
    sdfg = dace.SDFG("device_reduce_through_connectors")
    sdfg.add_array("A", [64], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("out", [1], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    reduce = state.add_reduce("lambda a, b: a + b", None, 0)
    reduce.implementation = "CUDA (device)"
    reduce.schedule = dace.ScheduleType.GPU_Device
    reduce.add_in_connector("_in")
    reduce.add_out_connector("_out")
    state.add_edge(state.add_read("A"), None, reduce, "_in", dace.Memlet("A[0:64]"))
    state.add_edge(reduce, "_out", state.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


def test_device_reduce_expands_with_typed_connectors():
    """The expansion read the output type with ``next`` on a dict view, a TypeError once the connector exists."""
    sdfg = device_reduce_through_connectors()
    sdfg.expand_library_nodes()
    assert not any(isinstance(n, std.Reduce) for n, _ in sdfg.all_nodes_recursive())


@pytest.mark.gpu
def test_device_reduce_through_connectors_computes_the_sum():
    import cupy  # GPU-only dependency; a CPU collection of this file must not need it

    sdfg = device_reduce_through_connectors()
    A = cupy.asarray(np.random.default_rng(0).random(64))
    out = cupy.zeros(1)
    sdfg(A=A, out=out)
    assert np.allclose(out.get(), A.get().sum())


def test_pure_declares_parent_and_scope_symbols():
    sdfg = SDFG("reduce_symbol_provenance_parent")
    sdfg.add_symbol("N", dace.int64, predicates=frozenset({dace.symbolic.Predicate.NONNEGATIVE}))
    sdfg.add_array("A", ["N", "N"], dace.float64)
    sdfg.add_array("B", ["N"], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    me, mx = state.add_map("m", {"k": "0:N"})
    node = std.Reduce("r", "lambda a, b: a + b", [1], 0)
    node.implementation = "pure"
    state.add_node(node)
    state.add_memlet_path(state.add_read("A"), me, node, dst_conn="_in", memlet=Memlet("A[0:N, 0:k]"))
    state.add_memlet_path(node, mx, state.add_write("B"), src_conn="_out", memlet=Memlet("B[0:N]"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nested = ExpandReducePure.expansion(node, state, sdfg)
    assert nested.symbols["N"] == dace.int64
    assert nested.symbols["k"] == dace.int64
    assert not nested.symbol_repo.predicates.get("k", frozenset())
    assert "k" not in sdfg.symbols
    nested.validate()


def test_pure_sequential_dim_declares_parent_symbols():
    sdfg = SDFG("reduce_seqdim_provenance_parent")
    sdfg.add_symbol("N", dace.int64, predicates=frozenset({dace.symbolic.Predicate.POSITIVE}))
    sdfg.add_array("A", ["N", "N"], dace.float64)
    sdfg.add_array("B", ["N"], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    node = std.Reduce("r", "lambda a, b: a + b", [1], 0)
    node.implementation = "pure-seq"
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_in", Memlet("A[0:N, 0:N]"))
    state.add_edge(node, "_out", state.add_write("B"), None, Memlet("B[0:N]"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nested = ExpandReducePureSequentialDim.expansion(node, state, sdfg)
    assert nested.symbols["N"] == dace.int64
    nested.validate()


def struct_reduce_sdfg(implementation: str) -> SDFG:
    sdfg = SDFG(f"{implementation.lower()}_struct_reduce")
    element = dace.struct("Pair", a=dace.float64)
    sdfg.add_array("A", [8], element)
    sdfg.add_array("out", [1], element)
    state = sdfg.add_state()
    node = std.Reduce("reduce_sum", wcr="lambda a, b: a + b", axes=[0], identity=0)
    node.implementation = implementation
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_in", Memlet("A[0:8]"))
    state.add_edge(node, "_out", state.add_write("out"), None, Memlet("out[0]"))
    return sdfg


def test_the_openmp_expansion_refuses_a_struct_element():
    with pytest.raises(NotImplementedError, match="OpenMP takes scalar element types"):
        struct_reduce_sdfg("CPU").expand_library_nodes()


def test_the_pure_expansion_expands_a_struct_element():
    sdfg = struct_reduce_sdfg("pure")
    sdfg.expand_library_nodes()
    assert not any(isinstance(n, std.Reduce) for n, _ in sdfg.all_nodes_recursive())


def test_the_chooser_skips_the_openmp_expansion_for_a_struct_element():
    sdfg = struct_reduce_sdfg("CPU")
    node = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, std.Reduce))
    set_fast_implementations(sdfg, dace.DeviceType.CPU)
    assert node.implementation != "CPU" and node.implementation in ("pure", "sequential")


def accumulating_device_reduce_sdfg() -> SDFG:
    """A top-level Reduce with no identity, which folds onto the old value of its device output."""
    sdfg = SDFG("accumulating_device_reduce")
    sdfg.add_array("A", [64], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("out", [1], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = state.add_reduce("lambda a, b: a + b", [0], None, schedule=dtypes.ScheduleType.GPU_Device)
    state.add_edge(state.add_read("A"), None, node, "_in", Memlet("A[0:64]"))
    state.add_edge(node, "_out", state.add_write("out"), None, Memlet("out[0]"))
    return sdfg


# Reproducer: tsvc s171 offloaded a zero-stride accumulation onto CUB, whose expansion then raised "For device reduce
# nodes, initial value must be specified"; with CUB skipped, finalize refused the pure lowering as a silent one.
def test_an_accumulating_device_reduce_takes_the_pure_lowering():
    sdfg = accumulating_device_reduce_sdfg()
    node = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, std.Reduce))
    with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
        set_fast_implementations(sdfg, dace.DeviceType.GPU)
        refuse_silent_pure(sdfg, dace.DeviceType.GPU)
    assert node.implementation == "pure"


def test_the_requested_cub_expansion_refuses_an_accumulating_reduce():
    sdfg = accumulating_device_reduce_sdfg()
    node = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, std.Reduce))
    node.implementation = "CUDA (device)"
    with pytest.raises(NotImplementedError, match="a device reduce needs an identity to start from"):
        sdfg.expand_library_nodes()


# Reproducer (never remove): a fold over one element replaced the output's value instead of adding to it (review of
# the Reduce expansions)
def test_a_reduction_of_one_element_without_an_identity_keeps_the_output():
    sdfg = dace.SDFG("reduce_one_element")
    sdfg.add_array("a", [8], dace.float64)
    sdfg.add_array("s", [1], dace.float64)
    state = sdfg.add_state()
    node = state.add_reduce("lambda x, y: x + y", [0], None)
    node.implementation = "pure"
    state.add_edge(state.add_read("a"), None, node, "_in", dace.Memlet("a[3:4]"))
    state.add_edge(node, "_out", state.add_write("s"), None, dace.Memlet("s[0]"))
    sdfg.validate()
    s = np.full(1, 10.0)
    sdfg(a=np.arange(8.0), s=s)
    assert s[0] == 13.0


# Reproducer (never remove): CUB read a column of a matrix as consecutive elements (review of the Reduce expansions)
def test_the_cub_expansion_refuses_a_slice_with_gaps():
    sdfg = dace.SDFG("reduce_column_cub")
    sdfg.add_array("a", [8, 4], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("s", [1], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = state.add_reduce("lambda x, y: x + y", [0], 0)
    state.add_edge(state.add_read("a"), None, node, "_in", dace.Memlet("a[0:8, 1]"))
    state.add_edge(node, "_out", state.add_write("s"), None, dace.Memlet("s[0]"))
    assert ExpandReduceCUDADevice.unsupported(node, state, sdfg) is not None


if __name__ == "__main__":
    for params in multidim_cases:
        test_multidim_gpu(params[0], params[1])
    for case in cub_refused_cases:
        test_the_requested_cub_expansion_refuses_leading_or_interior_axes(case)
    test_library_node_expand_reduce_pure()
    test_pure_seq_row_sums_in_a_map()
    test_pure_declares_parent_and_scope_symbols()
    test_pure_sequential_dim_declares_parent_symbols()
    test_the_openmp_expansion_refuses_a_struct_element()
    test_the_pure_expansion_expands_a_struct_element()
    test_the_chooser_skips_the_openmp_expansion_for_a_struct_element()
    test_an_accumulating_device_reduce_takes_the_pure_lowering()
    test_the_requested_cub_expansion_refuses_an_accumulating_reduce()
    test_a_reduction_of_one_element_without_an_identity_keeps_the_output()
    test_the_cub_expansion_refuses_a_slice_with_gaps()
