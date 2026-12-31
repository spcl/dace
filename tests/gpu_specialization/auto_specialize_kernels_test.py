# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""AutoSpecializeKernels gives each thread one 16-byte word of every unit-stride array, and reports why it leaves a
kernel alone.

The reference kernel is ICON's ``z_ekinh`` edge-to-cell gather at nproma 97 and nlev 6, in both layouts: ``klev``
(levels unit stride, the gather picks whole rows) and ``klon`` (cells unit stride, the gather is along them). The
structural checks need no GPU; the numeric one runs on the device.
"""

import numpy as np
import pytest

import dace
from dace.libraries.tileops.nodes import TileITE
from dace.sdfg.state import ConditionalBlock
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.gpu_specialization.auto_specialize_kernels import AutoSpecializeKernels
from dace.transformation.passes.gpu_specialization.coarsen_kernel_threads import CoarsenKernelThreads
from dace.transformation.passes.gpu_specialization.gpu_specialization_pipeline import GPUSpecializationOptions

NPROMA, NLEV = 97, 6
NUMPY = {dace.float64: np.float64, dace.float32: np.float32, dace.float16: np.float16}
TOLERANCE = {dace.float64: 1e-12, dace.float32: 1e-5, dace.float16: 1e-2}


def zekin(layout: str, dtype: dace.typeclass):
    """``out = sum_m e_bln[m] * kin[edge_idx[m]]`` per cell and level, the level fields in ``layout``."""
    if layout == "klev":

        @dace.program
        def zekin_klev(
            e_bln: dtype[3, NPROMA], edge_idx: dace.int32[3, NPROMA], kin: dtype[NPROMA, NLEV], out: dtype[NPROMA, NLEV]
        ):
            for jc, jk in dace.map[0:NPROMA, 0:NLEV]:
                out[jc, jk] = (
                    e_bln[0, jc] * kin[edge_idx[0, jc], jk]
                    + e_bln[1, jc] * kin[edge_idx[1, jc], jk]
                    + e_bln[2, jc] * kin[edge_idx[2, jc], jk]
                )

        return zekin_klev

    @dace.program
    def zekin_klon(
        e_bln: dtype[3, NPROMA], edge_idx: dace.int32[3, NPROMA], kin: dtype[NLEV, NPROMA], out: dtype[NLEV, NPROMA]
    ):
        for jk, jc in dace.map[0:NLEV, 0:NPROMA]:
            out[jk, jc] = (
                e_bln[0, jc] * kin[jk, edge_idx[0, jc]]
                + e_bln[1, jc] * kin[jk, edge_idx[1, jc]]
                + e_bln[2, jc] * kin[jk, edge_idx[2, jc]]
            )

    return zekin_klon


@dace.program
def transpose(a: dace.float64[NLEV, NPROMA], b: dace.float64[NPROMA, NLEV]):
    # A pure permutation is a Transpose library node after canonicalization (its maps lower to loops, the loops lift
    # to the node), so the body computes something: the kernel stays a kernel that writes b against its unit stride.
    for jc, jk in dace.map[0:NPROMA, 0:NLEV]:
        b[jc, jk] = a[jk, jc] * a[jk, jc]


@dace.program
def column_sum(a: dace.float64[NPROMA, NLEV], s: dace.float64[NLEV]):
    for jc, jk in dace.map[0:NPROMA, 0:NLEV]:
        s[jk] += a[jc, jk]


@dace.program
def masked_update(a: dace.float64[NPROMA], b: dace.float64[NPROMA], c: dace.float64[NPROMA]):
    for jc in range(NPROMA):
        if c[jc] < 0.0:
            b[jc] = c[jc] * c[jc]
        else:
            a[jc] = c[jc]


NI, NJ, NK = (dace.symbol(name, dace.int64, positive=True) for name in ("NI", "NJ", "NK"))
STEPS = dace.symbol("STEPS", dace.int64)
MODE = dace.symbol("MODE", dace.int64)
NPROMA_EVEN = 96


@dace.program
def push(e: dace.float64[NPROMA_EVEN], u: dace.float64[NPROMA_EVEN]):
    """The shape of WarpX's Boris push: a loop per element with a branch on which part of the update runs."""
    for jc in dace.map[0:NPROMA_EVEN]:
        for step in range(STEPS):
            if MODE == 0:
                u[jc] = u[jc] + e[jc]
            elif MODE == 1:
                u[jc] = np.sqrt(u[jc] * u[jc] + 1.0)
            u[jc] = u[jc] * 0.5


def offloaded(program, name: str) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = name
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    return sdfg


def kernel_steps(sdfg: dace.SDFG) -> list[int]:
    """The step of the last parameter of every kernel."""
    return [
        int(node.map.range[-1][2])
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device
    ]


@pytest.mark.parametrize("dtype", [dace.float64, dace.float32, dace.float16], ids=lambda t: t.to_string())
def test_each_thread_takes_one_16_byte_word_of_the_unit_stride_axis(dtype):
    # R1: w = 16 / e along the levels of klev; nlev 6 leaves a partial word at fp32 and fp16 (R4: a masked tile)
    sdfg = offloaded(zekin("klev", dtype), f"auto_klev_{dtype.to_string()}")
    report = AutoSpecializeKernels().apply_pass(sdfg, {})
    width = 16 // dtype.bytes
    assert report and list(report.values()) == [f"vectorized, {width} elements per thread"], report
    assert kernel_steps(sdfg) == [width]
    sdfg.validate()


@pytest.mark.parametrize(
    "program, reason",
    [
        (zekin("klon", dace.float64), "reads more than one element of kin's unit-stride axis per thread"),
        (transpose, "b is not unit stride along jc"),
        (column_sum, "write-conflict-resolved output s"),
    ],
    ids=["gather", "transpose", "wcr"],
)
def test_a_kernel_out_of_scope_is_unchanged_and_reported(program, reason):
    # R5: the reason per kernel, and the kernel as the offload left it
    sdfg = offloaded(program, f"auto_out_of_scope_{program.name}")
    before = sdfg.to_json()
    report = AutoSpecializeKernels().apply_pass(sdfg, {})
    assert report and len(report) == 1 and next(iter(report.values())).startswith(reason), report
    assert sdfg.to_json() == before


ROWS, COLUMNS = dace.symbol("ROWS"), dace.symbol("COLUMNS")


@dace.program
def scaled_rows(a: dace.float16[ROWS, COLUMNS], b: dace.float16[ROWS, COLUMNS]):
    for i, j in dace.map[0:ROWS, 0:COLUMNS]:
        b[i, j] = a[i, j] * dace.float16(2.0)


# Reproducer: the vectorizer checks the row length at run time, in a state ahead of the kernel. InlineSDFG refused the
# nested kernel for that second state ("can_be_applied failed"), and the check would abort at an odd row length
def test_float16_rows_of_a_length_only_the_run_knows_stay_scalar():
    sdfg = offloaded(scaled_rows, "auto_scaled_rows")
    report = AutoSpecializeKernels().apply_pass(sdfg, {})
    assert report and [line.split(" of ")[0] for line in report.values()] == ["the row length COLUMNS"], report
    assert kernel_steps(sdfg) == [1]
    sdfg.validate()


@pytest.mark.gpu
@pytest.mark.parametrize("columns", [6, 7])
def test_float16_rows_of_any_length_compute_what_numpy_does(columns):
    import cupy as cp

    sdfg = offloaded(scaled_rows, "auto_scaled_rows_run")
    finalize_for_target(sdfg, "gpu", validate=True)
    a = np.random.default_rng(0).random((5, columns)).astype(np.float16)
    b = cp.zeros((5, columns), dtype=cp.float16)
    sdfg(a=cp.asarray(a), b=b, ROWS=5, COLUMNS=columns)
    np.testing.assert_array_equal(cp.asnumpy(b), a * np.float16(2.0))


@dace.program
def cube(a: dace.float64[NI, NJ, NK], b: dace.float64[NI, NJ, NK]):
    for i, j, k in dace.map[0:NI, 0:NJ, 0:NK]:
        b[i, j, k] = 2.0 * a[i, j, k]


@dace.program
def short_rows(a: dace.float64[NI, 64], b: dace.float64[NI, 64]):
    for i, k in dace.map[0:NI, 0:64]:
        b[i, k] = 2.0 * a[i, k]


@dace.program
def line(a: dace.float64[NI], b: dace.float64[NI]):
    for i in dace.map[0:NI]:
        b[i] = 2.0 * a[i]


@dace.program
def single_plane(a: dace.float32[NI, NJ], b: dace.float32[NI, NJ]):
    for i, j in dace.map[0:NI, 0:NJ]:
        b[i, j] = a[i, j] * dace.float32(2.0)


@pytest.mark.parametrize(
    "program, scalar, widened",
    [
        (cube, [16, 8, 4], [8, 8, 8]),
        (short_rows, [64, 1, 1], [32, 2, 1]),
        (line, [256, 1, 1], [128, 1, 1]),
        (single_plane, [16, 16, 1], [16, 16, 1]),
    ],
    ids=["cube", "literal_x_extent", "line", "four_byte_plane"],
)
def test_a_widened_block_spans_the_elements_the_unwidened_one_did(program, scalar, widened):
    # Reproducer (never remove): a widened block kept its x threads and spanned twice the elements (hdiff)
    with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
        sdfg = offloaded(program, f"auto_block_{program.name.split('_')[-1]}")
        (kernel,) = [
            node
            for node, _ in sdfg.all_nodes_recursive()
            if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device
        ]
        assert kernel.map.schedule.block_size == tuple(scalar)
        AutoSpecializeKernels().apply_pass(sdfg, {})
    assert kernel_steps(sdfg) == [16 // sdfg.arrays["a"].dtype.bytes]
    # Reproducer (never remove): 4 threads of 16 bytes walked 64 bytes of each of 64 rows (floyd_warshall)
    assert kernel.map.schedule.block_size == tuple(widened)


# Reproducer (never remove): finalize changed a gpu_block_size the caller had set, [8, 8, 1] to [4, 16, 1] on HIP (1.2.1)
@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("chosen", [[8, 8, 1], [16, 4, 1], [64, 1, 1]], ids=str)
def test_a_block_the_caller_sets_is_the_block_its_kernel_launches_with(backend: str, chosen: list[int]):
    with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
        sdfg = offloaded(short_rows, f"auto_caller_{backend}_{chosen[0]}")
        (kernel,) = [
            node
            for node, _ in sdfg.all_nodes_recursive()
            if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device
        ]
        kernel.map.schedule = kernel.map.schedule.replace(block_size=tuple(chosen))
        finalize_for_target(sdfg, target="gpu")
    assert kernel_steps(sdfg) == [2]
    assert kernel.map.schedule.block_size == tuple(chosen)


# Reproducer (never remove): HIP narrowed the block DaCe picked, which no run on an AMD GPU had timed (1.2.1)
def test_the_picked_block_of_a_widened_kernel_stays_on_hip():
    with dace.config.set_temporary("compiler", "cuda", "backend", value="hip"):
        sdfg = offloaded(short_rows, "auto_picked_hip")
        finalize_for_target(sdfg, target="gpu")
    assert kernel_steps(sdfg) == [2]
    blocks = [
        node.map.schedule.block_size
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device
    ]
    assert blocks == [(64, 1, 1)]


def test_a_coarsened_kernel_is_reported():
    # Reproducer: a kernel CoarsenKernelThreads had tiled (bounds ``Min(NPROMA - 1, c_jc + 2)``, a SymExpr) crashed
    # finalize_for_target with "'SymExpr' object has no attribute 'free_symbols'".
    sdfg = offloaded(zekin("klev", dace.float64), "auto_coarsened")
    CoarsenKernelThreads(factors={"jc": 3}).apply_pass(sdfg, {})
    report = AutoSpecializeKernels().apply_pass(sdfg, {})
    assert report and list(report.values()) == [
        "reads more than one element of e_bln's unit-stride axis per thread (gather or stencil)"
    ], report


def test_finalize_vectorizes_by_default_and_the_switch_turns_it_off():
    for enabled, step in ((True, 2), (False, 1)):
        sdfg = offloaded(zekin("klev", dace.float64), f"auto_switch_{enabled}")
        finalize_for_target(sdfg, "gpu", gpu=GPUSpecializationOptions(auto_specialize=enabled))
        strided = [
            int(node.map.range[-1][2])
            for node, parent in sdfg.all_nodes_recursive()
            if isinstance(node, dace.nodes.MapEntry)
            and node.map.schedule != dace.ScheduleType.Sequential
            and node.map.params[-1] == "jk"
        ]
        assert strided and set(strided) == {step}, (enabled, strided)


def test_a_masked_store_stays_ordered_after_the_copy_of_its_destination():
    # Reproducer: the vectorizer made a masked store of ``b = c < 0 ? c * c : b`` and dropped the read of ``b``, which
    # left the nested kernel an input with no reader and InlineSDFG refused it (tsvc s1161, f3f92e47ca).
    sdfg = masked_update.to_sdfg(simplify=True)
    sdfg.name = "auto_masked_update"
    canonicalize(sdfg, target="gpu")
    # GPUTransformSDFG copies ``b`` to the device in the kernel's state
    sdfg.apply_gpu_transformations()
    finalize_for_target(sdfg, "gpu")
    assert kernel_steps(sdfg) == [2]
    state, kernel = next(
        (state, node)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device
    )
    copies_in = [
        n for n in state.data_nodes() if n.data == "b_gpu" and any(e.data.data == "b" for e in state.in_edges(n))
    ]
    assert copies_in and all(kernel in state.bfs_nodes(n) for n in copies_in)
    sdfg.validate()


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [dace.float64, dace.float32, dace.float16], ids=lambda t: t.to_string())
def test_a_vectorized_zekin_computes_what_numpy_does(dtype):
    import cupy as cp

    sdfg = offloaded(zekin("klev", dtype), f"auto_numeric_{dtype.to_string()}")
    finalize_for_target(sdfg, "gpu")
    rng = np.random.default_rng(0)
    npt = NUMPY[dtype]
    e_bln = rng.random((3, NPROMA)).astype(npt)
    edge_idx = rng.integers(0, NPROMA, (3, NPROMA)).astype(np.int32)
    kin = rng.random((NPROMA, NLEV)).astype(npt)
    out = cp.zeros((NPROMA, NLEV), npt)
    sdfg(e_bln=cp.asarray(e_bln), edge_idx=cp.asarray(edge_idx), kin=cp.asarray(kin), out=out)
    expected = sum(e_bln[m][:, None].astype(np.float64) * kin[edge_idx[m]].astype(np.float64) for m in range(3))
    assert np.abs(cp.asnumpy(out).astype(np.float64) - expected).max() < TOLERANCE[dtype]


def body_scalar_into_nest_kernel() -> dace.SDFG:
    """``for i in GPU_Device map(0:N): d = A[i] - B[i]; C[i] += 3 * d`` with the accumulation in a nest inlining cannot
    take."""
    inner = dace.SDFG("accumulate_inner")
    inner.add_symbol("i", dace.int64)
    inner.add_scalar("s", dace.float32)
    inner.add_array("o", [NPROMA], dace.float32)
    istate = inner.add_state()
    acc = istate.add_tasklet("acc", {"a", "c"}, {"b"}, "b = c + 3 * a")
    istate.add_edge(istate.add_read("s"), None, acc, "a", dace.Memlet("s[0]"))
    istate.add_edge(istate.add_read("o"), None, acc, "c", dace.Memlet("o[i]"))
    istate.add_edge(acc, "b", istate.add_write("o"), None, dace.Memlet("o[i]"))
    sdfg = dace.SDFG("auto_body_scalar_into_nest")
    for name in "ABC":
        sdfg.add_array(name, [NPROMA], dace.float32, storage=dace.StorageType.GPU_Global)
    sdfg.add_scalar("d", dace.float32, transient=True)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": f"0:{NPROMA}"}, schedule=dace.ScheduleType.GPU_Device)
    sub = state.add_tasklet("sub", {"a", "b"}, {"c"}, "c = a - b")
    state.add_memlet_path(state.add_read("A"), entry, sub, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(state.add_read("B"), entry, sub, dst_conn="b", memlet=dace.Memlet("B[i]"))
    d = state.add_access("d")
    state.add_edge(sub, "c", d, None, dace.Memlet("d[0]"))
    nest = state.add_nested_sdfg(inner, {"s", "o"}, {"o"}, symbol_mapping={"i": "i"})
    nest.no_inline = True
    state.add_edge(d, None, nest, "s", dace.Memlet("d[0]"))
    state.add_memlet_path(state.add_read("C"), entry, nest, dst_conn="o", memlet=dace.Memlet("C[i]"))
    state.add_memlet_path(nest, exit_, state.add_write("C"), src_conn="o", memlet=dace.Memlet("C[i]"))
    sdfg.validate()
    return sdfg


# Reproducer: the scope test admitted this kernel, the vectorizer left its map scalar (a kept nest takes a body value),
# and the post-check raised "did not vectorize ... though it passed the scope test" (CloudSC single_state_body_4_map)
def test_a_kernel_the_vectorizer_leaves_scalar_stays_scalar_and_is_reported():
    sdfg = body_scalar_into_nest_kernel()
    with pytest.warns(UserWarning, match="un-tiled: nested SDFG 'accumulate_inner'"):
        report = AutoSpecializeKernels().apply_pass(sdfg, {})
    assert report and list(report.values()) == [
        "the vectorizer left its map scalar (a nested SDFG in its body could not be inlined)"
    ], report
    assert set(kernel_steps(sdfg)) == {1}
    sdfg.validate()


def border_row_copy() -> dace.SDFG:
    """``p[0, i] = p[1, i]`` as copies through an access node of ``p`` in the kernel, with no tasklet."""
    sdfg = dace.SDFG("border_row_copy")
    sdfg.add_array("p", [NLEV, NPROMA], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("border", {"i": f"0:{NPROMA}"}, schedule=dace.ScheduleType.GPU_Device)
    row = state.add_access("p")
    state.add_memlet_path(state.add_read("p"), entry, row, memlet=dace.Memlet("p[1, i] -> [0, i]"))
    state.add_memlet_path(row, exit_, state.add_write("p"), memlet=dace.Memlet("p[1, i] -> [0, i]"))
    sdfg.validate()
    return sdfg


# Reproducer: the scope test admitted a body no tile pass takes, and the post-check raised (npbench channel_flow)
def test_a_copy_inside_one_array_is_out_of_scope():
    sdfg = border_row_copy()
    report = AutoSpecializeKernels().apply_pass(sdfg, {})
    assert report and [reason.startswith("the vectorizer refuses its body") for reason in report.values()] == [True]
    assert kernel_steps(sdfg) == [1]
    sdfg.validate()


def reduction_init() -> dace.SDFG:
    """``s[i] = 0`` for ``i`` in ``0:N``, the init map of a reduction, with ``N`` declared nonnegative."""
    sdfg = dace.SDFG("reduction_init")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_premise("N", dace.PremiseKind.NONNEGATIVE)
    sdfg.add_array("s", ["N"], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("init", {"i": "0:N"}, schedule=dace.ScheduleType.GPU_Device)
    zero = state.add_tasklet("zero", {}, {"o": None}, "o = 0.0")
    state.add_edge(entry, None, zero, None, dace.Memlet())
    state.add_memlet_path(zero, exit_, state.add_write("s"), src_conn="o", memlet=dace.Memlet("s[i]"))
    sdfg.validate()
    return sdfg


# Reproducer: icon_velocity_tendencies, the check of N went into the SDFG that held the kernel alone, which then had two
# states and was not inlined back
def test_a_kernel_over_a_nonnegative_symbol_is_vectorized_and_inlined_back():
    sdfg = reduction_init()
    report = AutoSpecializeKernels().apply_pass(sdfg, {})
    assert report and list(report.values()) == ["vectorized, 2 elements per thread"], report
    assert not any(
        isinstance(node, dace.nodes.NestedSDFG) and node.label.endswith("_word") for node in sdfg.start_state
    )
    sdfg.validate()


def unread_scratch_kernel() -> dace.SDFG:
    """``b[i] = a[i] + 1`` that also stores into a scalar nothing reads."""
    sdfg = dace.SDFG("unread_scratch_kernel")
    for name in "ab":
        sdfg.add_array(name, [NPROMA], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_scalar("scratch", dace.float64, transient=True, storage=dace.StorageType.Register)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("kernel", {"i": f"0:{NPROMA}"}, schedule=dace.ScheduleType.GPU_Device)
    add = state.add_tasklet("add", {"x": None}, {"y": None, "z": None}, "y = x + 1.0\nz = x")
    state.add_memlet_path(state.add_read("a"), entry, add, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(add, exit_, state.add_write("b"), src_conn="y", memlet=dace.Memlet("b[i]"))
    state.add_edge(add, "z", state.add_access("scratch"), None, dace.Memlet("scratch[0]"))
    sdfg.validate()
    return sdfg


def test_a_kernel_no_tile_is_built_for_stays_scalar_with_a_warning():
    sdfg = unread_scratch_kernel()
    with pytest.warns(UserWarning, match="leaving kernel .* scalar: the vectorizer built no tile for its body"):
        report = AutoSpecializeKernels().apply_pass(sdfg, {})
    assert report and list(report.values()) == ["the vectorizer built no tile for its body"], report
    assert set(kernel_steps(sdfg)) == {1}
    sdfg.validate()


def two_kernels_sharing_a_scalar(first_reads: bool = False) -> dace.SDFG:
    """``out0 = (a + 1) * 2`` and ``out1 = (a + 1) * 2`` as two kernels whose per-element value has one name, as map
    fusion leaves it. With ``first_reads`` the second kernel also reads the value before it writes it."""
    sdfg = dace.SDFG(f"two_kernels_sharing_a_scalar_{int(first_reads)}")
    device = dace.StorageType.GPU_Global
    for name in ("a", "out0", "out1"):
        sdfg.add_array(name, [NPROMA], dace.float64, storage=device)
    sdfg.add_transient("value", [1], dace.float64, storage=device)
    for k in range(2):
        state = sdfg.add_state(f"kernel_{k}", is_start_block=k == 0)
        if k:
            sdfg.add_edge(previous, state, dace.InterstateEdge())
        previous = state
        entry, exit_ = state.add_map(f"kernel_{k}", {"i": f"0:{NPROMA}"}, schedule=dace.ScheduleType.GPU_Device)
        value = state.add_access("value")
        add = state.add_tasklet("add", {"x": None}, {"y": None}, "y = x + 1.0")
        scale = state.add_tasklet("scale", {"x": None}, {"y": None}, "y = x * 2.0")
        state.add_memlet_path(state.add_read("a"), entry, add, dst_conn="x", memlet=dace.Memlet("a[i]"))
        state.add_edge(add, "y", value, None, dace.Memlet("value[0]"))
        state.add_edge(value, None, scale, "x", dace.Memlet("value[0]"))
        state.add_memlet_path(scale, exit_, state.add_write(f"out{k}"), src_conn="y", memlet=dace.Memlet(f"out{k}[i]"))
        if first_reads and k:
            stale = state.add_access("value")
            state.add_edge(entry, None, stale, None, dace.Memlet())
            add.add_in_connector("z")
            add.code.as_string = "y = x + z"
            state.add_edge(stale, None, add, "z", dace.Memlet("value[0]"))
    return sdfg


# Reproducer: nesting one kernel took the shared name for data that enters and leaves it, and InlineSDFG refused the
# vectorized kernel (velocity tendencies, single_state_body_10_map)
def test_two_kernels_sharing_the_name_of_a_per_element_scalar_both_vectorize():
    sdfg = two_kernels_sharing_a_scalar()
    report = AutoSpecializeKernels().apply_pass(sdfg, {})
    assert report and all("vectorized, 2 elements" in line for line in report.values()), report
    assert not any(
        isinstance(n, dace.nodes.NestedSDFG) and n.label.endswith("_word") for n, parent in sdfg.all_nodes_recursive()
    )
    sdfg.validate()


def test_a_kernel_whose_scalar_another_kernel_reads_unwritten_stays_scalar():
    """Renaming the scalar of the first kernel would drop the value the second one reads."""
    report = AutoSpecializeKernels().apply_pass(two_kernels_sharing_a_scalar(first_reads=True), {})
    assert report and all("shares a temporary" in line for line in report.values()), report


@dace.program
def spread(data: dace.float64[NPROMA_EVEN], width: dace.float64[NPROMA_EVEN]):
    value = np.sqrt(data)
    value[value <= 0.5] = 1.0
    width[:] = 2.0 * value


# Reproducer: the kernel took a private copy of ``value`` for its root, and the guarded store kept what the array held
# before (polybench correlation, every element wrong)
@pytest.mark.gpu
def test_a_kernel_with_a_guarded_store_computes_what_numpy_does():
    import cupy  # Only present on GPU runners.

    sdfg = offloaded(spread, "auto_specialize_spread_run")
    finalize_for_target(sdfg, "gpu")
    data = np.linspace(0.0, 2.0, NPROMA_EVEN)
    root = np.sqrt(data)
    expected = 2.0 * np.where(root <= 0.5, 1.0, root)
    actual = cupy.zeros(NPROMA_EVEN)

    sdfg(data=cupy.asarray(data), width=actual)

    np.testing.assert_allclose(cupy.asnumpy(actual), expected, rtol=1e-14)


def test_a_kernel_that_reads_an_element_after_its_guarded_store_is_vectorized():
    """Reproducer (12-25): with ``spread`` fused into one kernel, the tile conversion raised out of the pass."""
    report = AutoSpecializeKernels().apply_pass(offloaded(spread, "auto_specialize_spread"), {})
    assert report and all("vectorized, 2 elements" in line for line in report.values()), report


def test_a_branch_every_lane_takes_alike_stays_a_branch():
    """Both arms of WarpX's push type were computed for every element, which took twice the time of the scalar form."""
    sdfg = offloaded(push, "auto_specialize_push")

    AutoSpecializeKernels().apply_pass(sdfg, {})

    assert kernel_steps(sdfg) == [2]
    kept = {
        condition.as_string
        for region in sdfg.all_control_flow_regions(recursive=True)
        if isinstance(region, ConditionalBlock)
        for condition, body in region.branches
        if condition is not None and "MODE" in condition.as_string
    }
    assert kept == {"(MODE == 0)", "(MODE == 1)"}
    assert not [node for node, parent in sdfg.all_nodes_recursive() if isinstance(node, TileITE)]


@pytest.mark.gpu
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_a_kernel_with_a_branch_every_lane_takes_alike_computes_what_numpy_does(mode):
    import cupy  # Only present on GPU runners.

    sdfg = offloaded(push, f"auto_specialize_push_{mode}")
    finalize_for_target(sdfg, "gpu")
    rng = np.random.default_rng(3)
    e, u = rng.random(NPROMA_EVEN), rng.random(NPROMA_EVEN)
    expected = u.copy()
    for step in range(3):
        expected = expected + e if mode == 0 else np.sqrt(expected * expected + 1.0) if mode == 1 else expected
        expected = expected * 0.5
    actual = cupy.asarray(u)

    sdfg(e=cupy.asarray(e), u=actual, STEPS=3, MODE=mode)

    np.testing.assert_allclose(cupy.asnumpy(actual), expected, rtol=1e-14)


def kernel_updating_an_array_from_inside_its_scope(name: str) -> dace.SDFG:
    """``a[i, j] = c[i, j] + 1; b[i, j] = b[i, j] * 2``, where the access nodes of ``b`` are in the scope of the map."""
    sdfg = dace.SDFG(name)
    for array in "abc":
        sdfg.add_array(array, [NPROMA_EVEN, NLEV], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_node = state.add_map(
        "update", {"i": f"0:{NPROMA_EVEN}", "j": f"0:{NLEV}"}, schedule=dace.ScheduleType.GPU_Device
    )
    add = state.add_tasklet("add", {"x"}, {"y"}, "y = x + 1.0")
    state.add_memlet_path(state.add_read("c"), entry, add, dst_conn="x", memlet=dace.Memlet("c[i, j]"))
    state.add_memlet_path(add, exit_node, state.add_write("a"), src_conn="y", memlet=dace.Memlet("a[i, j]"))
    double = state.add_tasklet("double", {"x"}, {"y"}, "y = x * 2.0")
    read, written = state.add_read("b"), state.add_write("b")
    state.add_nedge(entry, read, dace.Memlet())
    state.add_edge(read, None, double, "x", dace.Memlet("b[i, j]"))
    state.add_edge(double, "y", written, None, dace.Memlet("b[i, j]"))
    state.add_nedge(written, exit_node, dace.Memlet())
    sdfg.validate()
    return sdfg


# Reproducer (never remove): cp2k_density_matrix_trs4 without the premise that its blocks are small
def test_a_kernel_that_cannot_be_inlined_back_stays_in_its_nested_sdfg():
    """The nested SDFG of the kernel has no access node of ``b`` outside the map, which ``InlineSDFG`` refuses."""
    sdfg = kernel_updating_an_array_from_inside_its_scope("auto_specialize_not_inlined")

    report = AutoSpecializeKernels().apply_pass(sdfg, {})

    assert report and list(report.values()) == ["vectorized, 2 elements per thread"], report
    assert kernel_steps(sdfg) == [2]
    sdfg.validate()
    assert any("__global__" in o.clean_code or "DACE_KERNEL" in o.clean_code for o in sdfg.generate_code())


@pytest.mark.gpu
def test_a_kernel_that_stays_in_its_nested_sdfg_computes_what_numpy_does():
    import cupy  # Only present on GPU runners.

    sdfg = kernel_updating_an_array_from_inside_its_scope("auto_specialize_not_inlined_run")
    AutoSpecializeKernels().apply_pass(sdfg, {})
    rng = np.random.default_rng(3)
    b, c = rng.random((NPROMA_EVEN, NLEV)), rng.random((NPROMA_EVEN, NLEV))
    a_out, b_out = cupy.zeros((NPROMA_EVEN, NLEV)), cupy.asarray(b)

    sdfg(a=a_out, b=b_out, c=cupy.asarray(c))

    np.testing.assert_array_equal(cupy.asnumpy(a_out), c + 1.0)
    np.testing.assert_array_equal(cupy.asnumpy(b_out), b * 2.0)


if __name__ == "__main__":
    for t in (dace.float64, dace.float32, dace.float16):
        test_each_thread_takes_one_16_byte_word_of_the_unit_stride_axis(t)
    test_a_kernel_out_of_scope_is_unchanged_and_reported(
        zekin("klon", dace.float64), "reads more than one element of kin's unit-stride axis"
    )
    test_a_kernel_out_of_scope_is_unchanged_and_reported(transpose, "b is not unit stride along jc")
    test_a_kernel_out_of_scope_is_unchanged_and_reported(column_sum, "write-conflict-resolved output s")
    test_float16_rows_of_a_length_only_the_run_knows_stay_scalar()
    for columns in (6, 7):
        test_float16_rows_of_any_length_compute_what_numpy_does(columns)
    test_a_widened_block_spans_the_elements_the_unwidened_one_did(cube, [16, 8, 4], [8, 8, 8])
    test_a_widened_block_spans_the_elements_the_unwidened_one_did(short_rows, [64, 1, 1], [32, 2, 1])
    test_a_widened_block_spans_the_elements_the_unwidened_one_did(line, [256, 1, 1], [128, 1, 1])
    test_a_widened_block_spans_the_elements_the_unwidened_one_did(single_plane, [16, 16, 1], [16, 16, 1])
    for tested_backend in ("cuda", "hip"):
        for tested_block in ([8, 8, 1], [16, 4, 1], [64, 1, 1]):
            test_a_block_the_caller_sets_is_the_block_its_kernel_launches_with(tested_backend, tested_block)
    test_the_picked_block_of_a_widened_kernel_stays_on_hip()
    test_a_coarsened_kernel_is_reported()
    test_a_kernel_the_vectorizer_leaves_scalar_stays_scalar_and_is_reported()
    test_a_copy_inside_one_array_is_out_of_scope()
    test_a_kernel_over_a_nonnegative_symbol_is_vectorized_and_inlined_back()
    test_a_kernel_no_tile_is_built_for_stays_scalar_with_a_warning()
    test_two_kernels_sharing_the_name_of_a_per_element_scalar_both_vectorize()
    test_a_kernel_whose_scalar_another_kernel_reads_unwritten_stays_scalar()
    test_a_kernel_with_a_guarded_store_computes_what_numpy_does()
    test_finalize_vectorizes_by_default_and_the_switch_turns_it_off()
    test_a_masked_store_stays_ordered_after_the_copy_of_its_destination()
    for t in (dace.float64, dace.float32, dace.float16):
        test_a_vectorized_zekin_computes_what_numpy_does(t)
    test_a_branch_every_lane_takes_alike_stays_a_branch()
    for value in range(3):
        test_a_kernel_with_a_branch_every_lane_takes_alike_computes_what_numpy_does(value)
    test_a_kernel_that_cannot_be_inlined_back_stays_in_its_nested_sdfg()
    test_a_kernel_that_stays_in_its_nested_sdfg_computes_what_numpy_does()
