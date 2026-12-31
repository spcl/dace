# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The device scans that batch many independent scans into one call: the residue classes of a strided scan
and the rows of a segmented one.

The strided scan with FEW residue classes (``a[i] = a[i-K] + x[i]`` with a symbolic ``K`` of 1..8) used to
give each class ONE block, so ``K`` blocks walked the whole array (tsvc ``scan_strided_sym`` at 1.9e8
elements: 697 ms on an MI300 against 188 ms on 16 CPU cores). Every long scan is now cut into chunks and
scanned in three phases, and CPF spells the entry points for itself instead of refusing the unit over the
``dace::`` name. The segmented scan reuses the same phases with one scan per row.
"""

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.codegen import cpf
from dace.libraries.standard.nodes.scan import INPUT_CONNECTOR_NAME, OUTPUT_CONNECTOR_NAME, Scan, ScanOp
from dace.sdfg import validation

K = dace.symbol("K", dtype=dace.int64)
N = dace.symbol("N", dtype=dace.int64)


def strided_device_scan(name: str, length, op: ScanOp, rows=1) -> dace.SDFG:
    """One ``Scan`` with the symbolic stride ``K`` over device memory at host level, as ``LoopToScan`` leaves it;
    with ``rows`` it is instead a unit-stride scan of that many consecutive rows."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("K", dace.int64)
    if symbolic.issymbolic(length):
        sdfg.add_symbol("N", dace.int64)
    for array in ("x", "a"):
        sdfg.add_array(array, [length], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = Scan("scan", op=op, exclusive=False)
    if isinstance(rows, int) and rows == 1:
        node.stride = K
    else:
        node.segments = rows
    node.implementation = "CUDA"
    state.add_node(node)
    state.add_edge(state.add_read("x"), None, node, INPUT_CONNECTOR_NAME, dace.Memlet(f"x[0:{length}]"))
    state.add_edge(node, OUTPUT_CONNECTOR_NAME, state.add_write("a"), None, dace.Memlet(f"a[0:{length}]"))
    sdfg.validate()
    return sdfg


def residue_class_oracle(values: np.ndarray, stride: int, combine) -> np.ndarray:
    out = values.copy()
    for index in range(stride, len(out)):
        out[index] = combine(out[index - stride], values[index])
    return out


def test_cpf_renders_the_strided_device_scan_self_contained():
    """CPF defines the strided entry point the expansion calls, so the unit renders instead of raising
    "a DaCe runtime symbol ('dace::')", and the definition it carries is the chunked one."""
    rendering = cpf.render(strided_device_scan("cpf_hip_strided_scan", 1000, ScanOp.SUM), language="hip")
    code = rendering.code + rendering.device_code
    assert "dace::" not in code, "the unit still names the DaCe runtime"
    assert "strided_inclusive_sum<double>(" in code, "the wrapper must call the strided entry point"
    assert "__global__ void cpf_chunk_totals_kernel" in code, "few classes must take the chunked path"
    assert "get_scratch<ScanTag>" in code, "the chunk totals live in the unit's own scratch pool"


@pytest.mark.gpu
@pytest.mark.parametrize("stride", [1, 3, 8])
@pytest.mark.parametrize("op,combine", [(ScanOp.SUM, np.add), (ScanOp.MAX, np.maximum)], ids=["sum", "max"])
def test_a_long_strided_device_scan_matches_the_residue_class_oracle(stride: int, op: ScanOp, combine):
    """Every class spans several 4096-element chunks plus a ragged tail, so a wrong carry across a chunk
    boundary, or a class past its own end, shows up as a wrong element."""
    import cupy

    length = 3 * 4096 * stride + 5
    values = np.random.default_rng(20261006).uniform(-1.0, 1.0, size=length)
    device_out = cupy.zeros(length, dtype=np.float64)
    sdfg = strided_device_scan(f"strided_chunked_{op.value}_s{stride}", length, op)
    sdfg(x=cupy.asarray(values), a=device_out, K=stride)
    np.testing.assert_allclose(
        cupy.asnumpy(device_out), residue_class_oracle(values, stride, combine), rtol=1e-9, atol=1e-9
    )


@pytest.mark.gpu
@pytest.mark.parametrize("rows,length", [(5, 3 * 4096 + 7), (300, 100)], ids=["long_rows", "short_rows"])
def test_a_segmented_device_scan_restarts_at_every_row(rows: int, length: int):
    """Rows longer than a chunk exercise the carry across chunks of one row; short ones, one block per row.
    Either way no carry may cross from one row into the next."""
    import cupy

    values = np.random.default_rng(20261006).uniform(-1.0, 1.0, size=rows * length)
    device_out = cupy.zeros(rows * length, dtype=np.float64)
    sdfg = strided_device_scan(f"segmented_{rows}x{length}", rows * length, ScanOp.SUM, rows=rows)
    sdfg(x=cupy.asarray(values), a=device_out)
    np.testing.assert_allclose(
        cupy.asnumpy(device_out), np.cumsum(values.reshape(rows, length), axis=1).ravel(), rtol=1e-9, atol=1e-9
    )


@pytest.mark.parametrize("length,rows", [(8, 0), (8, -2), (8, 3)], ids=["zero", "negative", "tail"])
def test_a_static_segmented_scan_rejects_an_invalid_shape_early(length: int, rows: int):
    """A non-positive row count and an undivided tail are wiring errors, not empty or partial scans."""
    name = f"segmented_invalid_{length}_{rows}".replace("-", "neg")
    with pytest.raises(validation.InvalidSDFGNodeError, match="segments"):
        strided_device_scan(name, length, ScanOp.SUM, rows=rows)


@pytest.mark.gpu
def test_a_symbolic_segmented_scan_rejects_invalid_shapes_before_writing():
    """One compiled symbolic wrapper rejects bad counts before launch, while zero and divisible scans still run."""
    import cupy

    sdfg = strided_device_scan("segmented_symbolic_validation", N, ScanOp.SUM, rows=K)
    compiled = sdfg.compile()
    values = np.arange(1, 9, dtype=np.float64)
    for rows in (0, -2, 3):
        device_out = cupy.full(8, -99.0)
        with pytest.raises(RuntimeError, match="invalid argument"):
            compiled(x=cupy.asarray(values), a=device_out, N=8, K=rows)
        np.testing.assert_array_equal(cupy.asnumpy(device_out), np.full(8, -99.0))

    for length, rows in ((0, 3), (8, 1), (8, 2), (9, 3)):
        host = np.arange(1, length + 1, dtype=np.float64)
        device_out = cupy.full(length, -99.0)
        compiled(x=cupy.asarray(host), a=device_out, N=length, K=rows)
        expected = np.cumsum(host.reshape(rows, length // rows), axis=1).ravel()
        np.testing.assert_array_equal(cupy.asnumpy(device_out), expected)


# Reproducer (never remove): the device scans kept the later operand on a NaN and forgot the extreme before it
# (max of 5, NaN, 1 went on with 1; found in the NaN review for 1.2.2)
@pytest.mark.gpu
@pytest.mark.parametrize("op", [ScanOp.MIN, ScanOp.MAX])
def test_a_nan_does_not_reset_a_running_extreme(op: ScanOp):
    import cupy

    def step(held, new):
        better = new < held if op is ScanOp.MIN else held < new
        return new if better else held

    length = 3 * 4096 + 5
    values = np.random.default_rng(7).uniform(-1.0, 1.0, size=length)
    values[100::97] = np.nan
    device_out = cupy.zeros(length, dtype=np.float64)
    strided_device_scan(f"nan_scan_{op.value}", length, op)(x=cupy.asarray(values), a=device_out, K=2)
    assert np.array_equal(cupy.asnumpy(device_out), residue_class_oracle(values, 2, step))


if __name__ == "__main__":
    test_cpf_renders_the_strided_device_scan_self_contained()
    for stride in (1, 3, 8):
        test_a_long_strided_device_scan_matches_the_residue_class_oracle(stride, ScanOp.SUM, np.add)
        test_a_long_strided_device_scan_matches_the_residue_class_oracle(stride, ScanOp.MAX, np.maximum)
    test_a_segmented_device_scan_restarts_at_every_row(5, 3 * 4096 + 7)
    test_a_segmented_device_scan_restarts_at_every_row(300, 100)
    for length, rows in ((8, 0), (8, -2), (8, 3)):
        test_a_static_segmented_scan_rejects_an_invalid_shape_early(length, rows)
    test_a_symbolic_segmented_scan_rejects_invalid_shapes_before_writing()
    test_a_nan_does_not_reset_a_running_extreme(ScanOp.MIN)
    test_a_nan_does_not_reset_a_running_extreme(ScanOp.MAX)
