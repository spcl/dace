# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Local arrays of complex numbers are not zeroed unless the SDFG asks for zeros."""

import ctypes

import numpy as np
import pytest

import dace
from dace.config import set_temporary

N = dace.symbol("N")


def shift_through_scratch(storage: dace.StorageType, size) -> dace.SDFG:
    """``b = a + 1`` through a transient ``tmp`` of ``a``'s shape."""
    sdfg = dace.SDFG(f"complex_scratch_{storage.name}_{'sym' if size is N else 'fixed'}".lower())
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [size], dace.complex128)
    sdfg.add_array("b", [size], dace.complex128)
    sdfg.add_transient("tmp", [size], dace.complex128, storage=storage)
    first = sdfg.add_state()
    second = sdfg.add_state_after(first)
    first.add_mapped_tasklet(
        "fill",
        {"i": f"0:{size}"},
        {"inp": dace.Memlet("a[i]")},
        "out = inp",
        {"out": dace.Memlet("tmp[i]")},
        external_edges=True,
    )
    second.add_mapped_tasklet(
        "shift",
        {"i": f"0:{size}"},
        {"inp": dace.Memlet("tmp[i]")},
        "out = inp + 1",
        {"out": dace.Memlet("b[i]")},
        external_edges=True,
    )
    return sdfg


@pytest.mark.parametrize("implementation", ["legacy", "experimental_readable"])
@pytest.mark.parametrize(
    "storage, symbolic_size",
    [
        (dace.StorageType.Register, False),
        (dace.StorageType.Register, True),
        (dace.StorageType.CPU_Heap, False),
    ],
)
def test_a_complex_scratch_array_is_not_zeroed(implementation, storage, symbolic_size):
    size = N if symbolic_size else 8
    if symbolic_size:
        storage = dace.StorageType.Register(force=True)
    sdfg = shift_through_scratch(storage, size)
    with set_temporary("compiler", "cpu", "implementation", value=implementation):
        code = "".join(obj.clean_code for obj in sdfg.generate_code())
        a = np.arange(8) * (1 + 2j)
        b = np.zeros(8, np.complex128)
        sdfg(a=a, b=b, **({"N": 8} if symbolic_size else {}))
    assert "dace::complex128 tmp[" not in code
    assert "new dace::complex128" not in code
    np.testing.assert_array_equal(b, a + 1)


def test_a_complex_scratch_array_above_the_stack_limit_keeps_its_values():
    sdfg = shift_through_scratch(dace.StorageType.Register(force=True), N)
    sdfg.name = "complex_scratch_above_the_limit"
    a = np.arange(4096) * (1 + 2j)
    b = np.zeros(4096, np.complex128)
    with set_temporary("compiler", "max_forced_stack_array_size", value=64):
        sdfg(a=a, b=b, N=4096)
    np.testing.assert_array_equal(b, a + 1)


@pytest.mark.parametrize("implementation", ["legacy", "experimental_readable"])
@pytest.mark.parametrize("symbolic_size", [False, True])
def test_setzero_still_zeroes_a_complex_stack_array(implementation, symbolic_size):
    size = N if symbolic_size else 8
    sdfg = dace.SDFG(f"complex_setzero_{'sym' if symbolic_size else 'fixed'}")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("b", [size], dace.complex128)
    sdfg.add_transient("tmp", [size], dace.complex128, storage=dace.StorageType.Register)
    if symbolic_size:
        sdfg.arrays["tmp"].storage = dace.StorageType.Register(force=True)
    state = sdfg.add_state()
    tmp = state.add_access("tmp")
    tmp.setzero = True
    state.add_memlet_path(tmp, state.add_write("b"), memlet=dace.Memlet(f"tmp[0:{size}]"))
    b = np.full(8, 3 + 3j)
    with set_temporary("compiler", "cpu", "implementation", value=implementation):
        sdfg(b=b, **({"N": 8} if symbolic_size else {}))
    np.testing.assert_array_equal(b, 0)


def test_a_complex_heap_array_keeps_what_the_allocator_left():
    """Text cannot tell the aligned allocation apart, so glibc fills fresh memory with a pattern (``M_PERTURB``)."""
    sdfg = dace.SDFG("complex_heap_unwritten")
    sdfg.add_array("a", [4], dace.complex128)
    sdfg.add_array("b", [4096], dace.complex128)
    sdfg.add_transient("tmp", [4096], dace.complex128, storage=dace.StorageType.CPU_Heap)
    first = sdfg.add_state()
    second = sdfg.add_state_after(first)
    first.add_nedge(first.add_read("a"), first.add_write("tmp"), dace.Memlet("a[0:4] -> [0:4]"))
    second.add_nedge(second.add_read("tmp"), second.add_write("b"), dace.Memlet("tmp[0:4096]"))
    b = np.zeros(4096, np.complex128)
    libc = ctypes.CDLL(None)
    perturb = -6
    assert libc.mallopt(perturb, 0x55) == 1
    try:
        sdfg(a=np.ones(4, np.complex128), b=b)
    finally:
        libc.mallopt(perturb, 0)
    assert np.all(b[:4] == 1)
    assert np.all(b[4:] != 0)


if __name__ == "__main__":
    for implementation in ("legacy", "experimental_readable"):
        test_a_complex_scratch_array_is_not_zeroed(implementation, dace.StorageType.Register, False)
        test_a_complex_scratch_array_is_not_zeroed(implementation, dace.StorageType.Register, True)
        test_a_complex_scratch_array_is_not_zeroed(implementation, dace.StorageType.CPU_Heap, False)
        test_setzero_still_zeroes_a_complex_stack_array(implementation, False)
        test_setzero_still_zeroes_a_complex_stack_array(implementation, True)
    test_a_complex_heap_array_keeps_what_the_allocator_left()
    test_a_complex_scratch_array_above_the_stack_limit_keeps_its_values()
