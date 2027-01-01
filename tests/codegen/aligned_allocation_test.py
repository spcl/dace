# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for heap-transient allocation alignment in the generated CPU code.

An alignment attribute on the element type of a ``new`` expression never
affected the allocation and newer GCC rejects it outright for constant array
bounds, so heap arrays are allocated with C++17 aligned ``operator new`` (when
``compiler.cpp_standard`` >= 17) or with no annotation at all (below 17).
"""

import re

import numpy as np
import pytest

import dace
from dace.config import set_temporary


def _heap_transient_sdfg(name: str) -> dace.SDFG:
    """An SDFG with a constant-size CPU_Heap transient (A -> tmp -> B copy)."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [2], dace.float64)
    sdfg.add_array("B", [2], dace.float64)
    sdfg.add_transient("tmp", [2], dace.float64, storage=dace.StorageType.CPU_Heap)
    state = sdfg.add_state()
    tmp = state.add_access("tmp")
    state.add_edge(state.add_read("A"), None, tmp, None, dace.Memlet("A[0:2]"))
    state.add_edge(tmp, None, state.add_write("B"), None, dace.Memlet("tmp[0:2]"))
    return sdfg


def test_aligned_allocation_property():
    """Checks if the `.alignment` property is honored."""
    new_code = r"dace::aligned_new_array<double>\(2, {alignment}\);"
    del_code = r"dace::aligned_delete_array\(tmp, {alignment}\);"
    for alignment in [-1, 0, 64, 128]:
        name_suffix = str(alignment) if alignment >= 0 else f"m{str(abs(alignment))}"
        sdfg = _heap_transient_sdfg(f"sdfg_allocation_{name_suffix}")
        array_desc = sdfg.arrays["tmp"]
        array_desc.alignment = alignment
        code = sdfg.generate_code()[0].clean_code

        if alignment < 0:
            assert re.search(r"tmp\s+=\s*new\s+double\s*\[2\]\s*;", code)
            assert re.search(r"delete\[\]\s+tmp\s*;", code)

        elif alignment == 0:
            assert re.search(new_code.format(alignment=64), code)
            assert re.search(del_code.format(alignment=64), code)

        else:
            assert re.search(new_code.format(alignment=alignment), code)
            assert re.search(del_code.format(alignment=alignment), code)


def _address_sdfg(name: str, storage: dace.StorageType, alignment: int, start_offset: int = 0) -> dace.SDFG:
    """An SDFG that returns the address of the first element of a transient modulo 4096."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("address", [1], dace.uint64)
    desc = dace.data.Array(
        dace.float64,
        [33],
        transient=True,
        storage=storage,
        alignment=alignment,
        start_offset=start_offset,
        total_size=33 + start_offset,
    )
    sdfg.add_datadesc("tmp", desc)
    state = sdfg.add_state()
    write = state.add_tasklet("write", {}, {"o"}, "o = 1")
    tmp = state.add_access("tmp")
    state.add_edge(write, "o", tmp, None, dace.Memlet("tmp[0]"))
    read = state.add_tasklet(
        "read",
        {"p": dace.pointer(dace.float64)},
        {"o"},
        "o = reinterpret_cast<uintptr_t>(p) % 4096;",
        dace.Language.CPP,
    )
    state.add_edge(tmp, None, read, "p", dace.Memlet("tmp[0:33]"))
    state.add_edge(read, "o", state.add_write("address"), None, dace.Memlet("address[0]"))
    return sdfg


@pytest.mark.parametrize("alignment", [0, 8, 32, 128, 1024])
@pytest.mark.parametrize("storage", ["CPU_Heap", "Register", "CPU_ThreadLocal"])
def test_address_is_aligned(storage, alignment):
    sdfg = _address_sdfg(f"address_{storage}_{alignment}", dace.StorageType[storage], alignment)
    address = np.ones(1, np.uint64)
    sdfg(address=address)
    assert address[0] % (alignment or 64) == 0


@pytest.mark.parametrize("storage", ["CPU_Heap", "CPU_ThreadLocal"])
def test_allocated_address_is_aligned_before_the_start_offset(storage):
    sdfg = _address_sdfg(f"offset_address_{storage}", dace.StorageType[storage], 128, start_offset=3)
    address = np.zeros(1, np.uint64)
    sdfg(address=address)
    assert address[0] % 128 == 3 * 8


def test_stack_array_without_alignment():
    code = _address_sdfg("unaligned_stack_array", dace.StorageType.Register, -1).generate_code()[0].clean_code
    assert re.search(r"double tmp\[33\]\s*;", code)


def test_heap_allocation_aligned_new_cpp17():
    """With cpp_standard >= 17 (the default), heap arrays use aligned operator new/delete."""
    code = _heap_transient_sdfg("aligned_new_probe").generate_code()[0].clean_code
    assert "dace::aligned_new_array<double>(2, 64);" in code
    assert "dace::aligned_delete_array(tmp, 64);" in code
    assert "DACE_ALIGN(64)[" not in code  # the attribute is invalid in a new expression
    assert "delete[] tmp" not in code  # would pair the unaligned deallocation function


def test_heap_allocation_plain_new_below_cpp17():
    """Below C++17 there is no aligned operator new; emit no annotation at all."""
    with set_temporary("compiler", "cpp_standard", value="14"):
        code = _heap_transient_sdfg("plain_new_probe").generate_code()[0].clean_code
    assert re.search(r"new\s+double\s*\[2\]", code)
    assert "delete[] tmp" in code
    assert "align_val_t" not in code
    assert "DACE_ALIGN(64)[" not in code


def test_heap_transient_end_to_end():
    """A constant-size heap transient compiles and runs (hard error on GCC >= 16 before)."""

    @dace.program
    def inner(a: dace.float64[2], b: dace.float64[2]) -> dace.float64[2]:
        mid = (a + b) / 2.0
        return mid + 1.0

    @dace.program
    def aligned_alloc_e2e(p1: dace.float64[2], p2: dace.float64[2]):
        return inner(p1, p2)

    p1 = np.random.rand(2)
    p2 = np.random.rand(2)
    result = aligned_alloc_e2e(p1, p2)
    assert np.allclose(result, (p1 + p2) / 2.0 + 1.0)


def test_heap_transient_with_destructor():
    """A heap array of a type with a destructor compiles, and every element is destroyed."""
    sdfg = dace.SDFG("aligned_alloc_destructor")
    sdfg.append_global_code("""
struct counted {
    static inline int live = 0;
    counted() { ++live; }
    ~counted() { --live; }
};
DACE_EXPORTED int counted_live() { return counted::live; }
""")
    sdfg.add_transient("tmp", [8], dace.opaque("counted"), storage=dace.StorageType.CPU_Heap)
    state = sdfg.add_state()
    state.add_edge(state.add_tasklet("touch", {}, {"t"}, ""), "t", state.add_write("tmp"), None, dace.Memlet("tmp[0]"))
    assert "dace::aligned_new_array<counted>(8, 64)" in sdfg.generate_code()[0].clean_code

    csdfg = sdfg.compile()
    csdfg()
    assert csdfg._lib.get_symbol("counted_live")() == 0


def test_debug_alloc_codegen_disabled_by_default():
    """Without debug_alloc, aligned_new_array is emitted without the Debug template parameter."""
    code = _heap_transient_sdfg("debug_alloc_off").generate_code()[0].clean_code
    assert "dace::aligned_new_array<double>(2, 64);" in code
    assert "dace::aligned_new_array<double, true>" not in code


def test_debug_alloc_codegen_enabled():
    """With debug_alloc enabled, aligned_new_array is emitted with the Debug template parameter."""
    with set_temporary("compiler", "debug_alloc", value=True):
        code = _heap_transient_sdfg("debug_alloc_on").generate_code()[0].clean_code
    assert "dace::aligned_new_array<double, true>(2, 64);" in code


def test_debug_alloc_end_to_end():
    """With debug_alloc enabled, a heap transient that is only partially written
    contains NaN in the unwritten elements."""
    sdfg = dace.SDFG("debug_alloc_e2e")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    sdfg.add_transient("tmp", [4], dace.float64, storage=dace.StorageType.CPU_Heap)
    state = sdfg.add_state()
    tmp = state.add_access("tmp")
    # Only write the first two elements of tmp; the other two should stay NaN.
    state.add_edge(state.add_read("A"), None, tmp, None, dace.Memlet("A[0:2] -> tmp[0:2]"))
    state.add_edge(tmp, None, state.add_write("B"), None, dace.Memlet("tmp[0:4] -> B[0:4]"))

    with set_temporary("compiler", "debug_alloc", value=True):
        csdfg = sdfg.compile()

    A = np.array([1.0, 2.0, 3.0, 4.0])
    B = np.zeros(4)
    csdfg(A=A, B=B)

    assert np.allclose(B[0:2], A[0:2])
    assert np.all(np.isnan(B[2:4]))


if __name__ == "__main__":
    test_heap_allocation_aligned_new_cpp17()
    test_heap_allocation_plain_new_below_cpp17()
    test_heap_transient_end_to_end()
    test_heap_transient_with_destructor()
    test_debug_alloc_codegen_disabled_by_default()
    test_debug_alloc_codegen_enabled()
    test_debug_alloc_end_to_end()
