# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A masked tile operation gives the value of the unmasked one, and zero where the mask is off, in every element type.

C++ computes a sum of ``dace::float16`` as ``float`` and one of ``int8_t`` as ``int``, so the value under the mask and
the fallback have different types, which ``?:`` refuses for a class.
"""

import numpy as np
import pytest

import dace
from dace.libraries.tileops import TileBinop, TileGather, TileITE, TileUnop

W = 8
COMPARISONS = ("<", "<=", ">", ">=", "==", "!=")
ARITHMETIC = ("+", "-", "*", "/", "min", "max")
BITS = ("%", "&", "|", "^", "<<", ">>")
UNARY = ("neg", "abs")
FLOATING = ("sqrt", "floor", "sin")
#: The binary and the unary operations of each type
TYPES = {
    dace.float16: ((*ARITHMETIC, *COMPARISONS), (*UNARY, *FLOATING)),
    dace.bfloat16: ((*ARITHMETIC, *COMPARISONS), ("neg",)),
    dace.float32: ((*ARITHMETIC, *COMPARISONS), (*UNARY, *FLOATING)),
    dace.int8: ((*ARITHMETIC, *BITS, *COMPARISONS), UNARY),
    dace.uint8: ((*ARITHMETIC, *BITS, *COMPARISONS), ("neg",)),
    dace.int16: ((*ARITHMETIC, *BITS, *COMPARISONS), UNARY),
    dace.uint16: ((*ARITHMETIC, *BITS, *COMPARISONS), ("neg",)),
    dace.complex64: (("+", "-", "*", "/", "==", "!="), ("neg",)),
}
MASK = np.array([1, 0, 1, 1, 0, 1, 0, 1], np.bool_)


def operand_values(dtype: dace.typeclass) -> tuple[np.ndarray, np.ndarray]:
    return np.arange(W).astype(dtype.type), np.array([1, 2, 1, 3, 2, 1, 2, 3]).astype(dtype.type)


def add_tile(sdfg: dace.SDFG, node, reads: dict[str, str], out: str, out_type: dace.typeclass) -> None:
    """``node`` on whole tiles: ``reads`` gives the array of each connector, ``out`` the new output array."""
    state = sdfg.add_state_after(sdfg.sink_nodes()[0], out) if sdfg.number_of_nodes() else sdfg.add_state(out)
    node.implementation = "pure"
    state.add_node(node)
    for conn, name in reads.items():
        source = state.add_read(name)
        if conn == "_mask":
            # A gather takes its mask from a register tile only
            tile, desc = sdfg.add_transient(f"{out}_mask", [W], dace.bool_, dace.StorageType.Register)
            staged = state.add_access(tile)
            state.add_nedge(source, staged, dace.Memlet(f"{name}[0:{W}]"))
            source = staged
        state.add_edge(source, None, node, conn, dace.Memlet(f"{source.data}[0:{W}]"))
    sdfg.add_array(out, [W], out_type)
    (result,) = node.out_connectors
    state.add_edge(node, result, state.add_write(out), None, dace.Memlet(f"{out}[0:{W}]"))


@pytest.mark.parametrize("dtype", TYPES, ids=str)
def test_a_masked_operation_equals_the_unmasked_one_where_the_mask_is_on(dtype):
    """Each operation runs with and without the mask on the same operands."""
    sdfg = dace.SDFG(f"masked_{dtype.to_string()}")
    for name in "ab":
        sdfg.add_array(name, [W], dtype)
    sdfg.add_array("mask", [W], dace.bool_)
    binary, unary = TYPES[dtype]
    outputs = {}
    for index, op in enumerate((*binary, *unary)):
        out_type = dace.bool_ if op in COMPARISONS else dtype
        for masked in (False, True):
            if op in binary:
                node, reads = TileBinop(f"op{index}", (W,), op, has_mask=masked), {"_a": "a", "_b": "b"}
            else:
                node, reads = TileUnop(f"op{index}", (W,), op, has_mask=masked), {"_a": "a"}
            out = f"{'masked' if masked else 'plain'}{index}"
            add_tile(sdfg, node, {**reads, "_mask": "mask"} if masked else reads, out, out_type)
            outputs[out] = np.ones(W, out_type.type)
    a, b = operand_values(dtype)
    sdfg(a=a, b=b, mask=MASK, **outputs)
    for index, op in enumerate((*binary, *unary)):
        plain, masked = outputs[f"plain{index}"], outputs[f"masked{index}"]
        assert np.array_equal(masked, np.where(MASK, plain, np.zeros_like(plain))), op


@pytest.mark.parametrize("narrow", [dace.float16, dace.bfloat16, dace.int8, dace.uint8], ids=str)
def test_a_choice_between_two_types_converts_both_to_the_output(narrow):
    """A gather and an if-then-else read a narrow tile into a ``float32`` one; the other arm is ``float32``."""
    sdfg = dace.SDFG(f"chosen_{narrow.to_string()}")
    sdfg.add_array("a", [W], narrow)
    sdfg.add_array("b", [W], dace.float32)
    sdfg.add_array("at", [W], dace.int64)
    sdfg.add_array("mask", [W], dace.bool_)
    add_tile(sdfg, TileITE("choose", (W,)), {"_mask": "mask", "_t": "a", "_e": "b"}, "chosen", dace.float32)
    add_tile(
        sdfg,
        TileGather("gather", (W,), has_mask=True, gather_dims=(0,)),
        {"_src": "a", "_idx_0": "at", "_mask": "mask"},
        "gathered",
        dace.float32,
    )
    a, b = operand_values(narrow)[0], operand_values(dace.float32)[1]
    chosen, gathered = np.ones(W, np.float32), np.ones(W, np.float32)
    at = np.arange(W)[::-1].copy()
    sdfg(a=a, b=b, at=at, mask=MASK, chosen=chosen, gathered=gathered)
    assert np.array_equal(chosen, np.where(MASK, a.astype(np.float32), b))
    assert np.array_equal(gathered, np.where(MASK, a[at].astype(np.float32), 0))


@pytest.mark.parametrize("dtype", [dace.float16, dace.int8], ids=str)
def test_a_lane_invariant_result_converts_to_the_output(dtype):
    """Two scalars give one value, which is kept when some lane is active."""
    sdfg = dace.SDFG(f"invariant_{dtype.to_string()}")
    for name in "abc":
        sdfg.add_array(name, [1], dtype)
    sdfg.add_array("mask", [W], dace.bool_)
    state = sdfg.add_state()
    node = TileBinop("add", (W,), "+", has_mask=True, kind_a="Scalar", kind_b="Scalar")
    node.implementation = "pure"
    for conn, name in (("_a", "a"), ("_b", "b")):
        state.add_edge(state.add_read(name), None, node, conn, dace.Memlet(f"{name}[0]"))
    state.add_edge(state.add_read("mask"), None, node, "_mask", dace.Memlet(f"mask[0:{W}]"))
    state.add_edge(node, "_c", state.add_write("c"), None, dace.Memlet("c[0]"))
    for mask, want in ((MASK, 5), (np.zeros(W, np.bool_), 0)):
        c = np.ones(1, dtype.type)
        sdfg(a=np.array([2]).astype(dtype.type), b=np.array([3]).astype(dtype.type), mask=mask, c=c)
        assert c[0] == want


if __name__ == "__main__":
    for dtype in TYPES:
        test_a_masked_operation_equals_the_unmasked_one_where_the_mask_is_on(dtype)
    for dtype in (dace.float16, dace.bfloat16, dace.int8, dace.uint8):
        test_a_choice_between_two_types_converts_both_to_the_output(dtype)
    for dtype in (dace.float16, dace.int8):
        test_a_lane_invariant_result_converts_to_the_output(dtype)
