# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stack or heap placement of register arrays, chosen by ``StorageType.Register(force=...)``."""

import contextlib
import json
import os
import re
import sys
import tempfile
import warnings

import numpy as np
import pytest

import dace
from dace.codegen.cpf import cpf
from dace.codegen.targets.cpu import register_array_on_stack
from dace.codegen.targets.framecode import DaCeCodeGenerator
from dace.dtypes import AllocationLifetime, StorageType
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.finalize.finalize import force_loop_scoped_registers

N = dace.symbol("N", dtype=dace.int64)

#: A heap allocation of ``tmp``: plain ``new`` or, aligned, main's ``dace::aligned_new_array``.
HEAP_ALLOC = re.compile(r"tmp = (?:new\b|dace::aligned_new_array<)")


def register_scratch_sdfg(
    name: str, size, placement: StorageType, lifetime: AllocationLifetime = AllocationLifetime.Automatic
) -> dace.SDFG:
    """``b = a + 1`` through a register transient ``tmp`` that two states share."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", (size,), dace.float64)
    sdfg.add_array("b", (size,), dace.float64)
    sdfg.add_transient("tmp", (size,), dace.float64, storage=placement, lifetime=lifetime)
    rng = f"0:{size}"
    first = sdfg.add_state("first", is_start_block=True)
    first.add_mapped_tasklet(
        "fill",
        {"i": rng},
        {"inp": dace.Memlet("a[i]")},
        "o = inp + 1.0",
        {"o": dace.Memlet("tmp[i]")},
        external_edges=True,
    )
    second = sdfg.add_state_after(first, "second")
    second.add_mapped_tasklet(
        "drain", {"i": rng}, {"inp": dace.Memlet("tmp[i]")}, "o = inp", {"o": dace.Memlet("b[i]")}, external_edges=True
    )
    sdfg.validate()
    return sdfg


def run_scratch(sdfg: dace.SDFG, size: int, **symbols):
    rng = np.random.default_rng(42)
    a = rng.random(size)
    b = np.zeros(size)
    sdfg(a=a, b=b, **symbols)
    np.testing.assert_allclose(b, a + 1.0, rtol=0, atol=0)


AUTO = StorageType.Register
FORCED = StorageType.Register(force=True)
UNFORCED = StorageType.Register(force=False)

PLACEMENT_CASES = [
    (16, AUTO, True),
    (8192, AUTO, True),
    (8193, AUTO, False),
    (N, AUTO, False),
    (16, UNFORCED, True),
    (N, UNFORCED, False),
    (16, FORCED, True),
    (8193, FORCED, True),
    (N, FORCED, True),
]


@contextlib.contextmanager
def captured_stderr_fd():
    """Collects what compiled code writes to file descriptor 2 into the one-item list it yields."""
    captured = [""]
    sys.stderr.flush()
    saved_fd = os.dup(2)
    with tempfile.TemporaryFile(mode="w+") as sink:
        os.dup2(sink.fileno(), 2)
        try:
            yield captured
        finally:
            sys.stderr.flush()
            os.dup2(saved_fd, 2)
            os.close(saved_fd)
            sink.seek(0)
            captured[0] = sink.read()


def on_stack(sdfg: dace.SDFG) -> bool:
    desc = sdfg.arrays["tmp"]
    return register_array_on_stack(sdfg, desc, desc.total_size, desc.lifetime, declared=False)


@pytest.mark.parametrize("size, placement, stack", PLACEMENT_CASES)
def test_constant_sizes_follow_the_size_limit_and_only_force_puts_a_symbolic_size_on_the_stack(size, placement, stack):
    assert on_stack(register_scratch_sdfg("placement", size, placement)) is stack


def test_a_large_constant_array_respects_max_stack_array_size():
    """Lowering the byte limit moves a constant-sized array to the heap."""
    sdfg = register_scratch_sdfg("placement_bytes", 1024, AUTO)
    with dace.config.set_temporary("compiler", "max_stack_array_size", value=1024):
        assert not on_stack(sdfg)


@pytest.mark.parametrize("value, stack", [(16, True), (8193, False)])
def test_a_size_given_by_an_sdfg_constant_follows_the_size_limit(value, stack):
    """The constant's dtype differs from the symbol's, as for the Polybench sizes."""
    sdfg = register_scratch_sdfg(f"placement_constant_{value}", dace.symbol("NC", dace.int32), AUTO)
    sdfg.add_constant("NC", np.int64(value))
    assert on_stack(sdfg) is stack


def test_a_symbolic_stack_array_is_a_variable_length_array():
    sdfg = register_scratch_sdfg("vla_stack", N, FORCED)
    code = sdfg.generate_code()[0].clean_code
    assert "const size_t tmp__size = (size_t)(Max(1, N));" in code, code
    assert not HEAP_ALLOC.search(code), code
    run_scratch(sdfg, 32, N=32)


# Reproducer: max_pooling_3d put two volumes of its padded input on each thread's stack and crashed
@pytest.mark.parametrize("implementation", ["legacy", "experimental_readable"])
def test_a_forced_array_above_the_limit_is_on_the_heap_at_run_time(implementation):
    sdfg = register_scratch_sdfg(f"vla_too_large_{implementation}", N, FORCED)
    with (
        dace.config.set_temporary("compiler", "cpu", "implementation", value=implementation),
        dace.config.set_temporary("compiler", "max_forced_stack_array_size", value=64),
    ):
        code = sdfg.generate_code()[0].clean_code
        assert "tmp__large(tmp__size <= 8 ? nullptr : new double[tmp__size]);" in code, code
        for size in (8, 4096):  # on the stack, then above the limit
            run_scratch(sdfg, size, N=size)


def test_a_zero_extent_stack_array_has_a_positive_bound():
    """A zero-length VLA is undefined behaviour, and Fortran automatic arrays are often empty."""
    sdfg = register_scratch_sdfg("vla_zero", N, FORCED)
    args = dace.Config.get("compiler", "cpu", "args")
    with (
        dace.config.set_temporary("compiler", "cpu", "args", value=f"{args} -fsanitize=vla-bound"),
        dace.config.set_temporary("compiler", "cpu", "libs", value="ubsan"),
        captured_stderr_fd() as stderr,
    ):
        run_scratch(sdfg, 0, N=0)
    assert "runtime error" not in stderr[0], stderr[0]


def test_a_zeroed_symbolic_stack_array_is_cleared_by_memset():
    """A VLA cannot take a brace initializer."""
    sdfg = register_scratch_sdfg("vla_setzero", N, FORCED)
    for node in sdfg.start_block.data_nodes():
        if node.data == "tmp":
            node.setzero = True
    code = sdfg.generate_code()[0].clean_code
    assert "memset(tmp, 0, sizeof(double)*(Max(1, N)));" in code, code


def test_an_auto_symbolic_register_array_stays_on_the_heap():
    sdfg = register_scratch_sdfg("vla_auto", N, AUTO)
    with pytest.warns(UserWarning, match="Variable-length array tmp"):
        code = sdfg.generate_code()[0].clean_code
    assert HEAP_ALLOC.search(code), code
    assert "double tmp[" not in code, code


T = dace.symbol("T")


@dace.program
def steps_inside_a_map(A: dace.float64[N, T], C: dace.float64[N, T]):
    for i in dace.map[0:N]:
        for t in range(1, T):
            tmp = np.empty(T, dace.float64)
            for j in dace.map[0:T]:
                tmp[j] = A[i, j] * t
            for j in dace.map[0:T]:
                C[i, j] = C[i, j] + tmp[j]


# Reproducer: Tactics blocker 13, inference gave a thread's runtime-sized transient Register storage, which codegen
# then moved to the heap with a "Variable-length array" warning, an error under warnings as errors
def test_an_inferred_symbolic_thread_array_is_a_heap_array_without_a_warning():
    sdfg = steps_inside_a_map.to_sdfg(simplify=True)
    A, C = np.random.default_rng(3).random((4, 3)), np.zeros((4, 3))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        sdfg(A=A, C=C, N=4, T=3)
    assert np.allclose(C, A * sum(range(1, 3)))


def test_a_small_constant_register_array_stays_aligned_on_the_stack():
    sdfg = register_scratch_sdfg("stack_constant", 16, AUTO)
    code = sdfg.generate_code()[0].clean_code
    assert "double tmp[16]  DACE_ALIGN(64);" in code, code
    assert not HEAP_ALLOC.search(code), code
    run_scratch(sdfg, 16)


def test_a_large_constant_register_array_moves_to_the_heap():
    sdfg = register_scratch_sdfg("heap_constant", 8193, AUTO)
    with pytest.warns(
        UserWarning, match="Register array tmp with 8193 elements was allocated on the heap instead of the stack"
    ):
        code = sdfg.generate_code()[0].clean_code
        run_scratch(sdfg, 8193)
    assert HEAP_ALLOC.search(code), code


def test_a_global_lifetime_keeps_a_symbolic_stack_array_on_the_heap():
    """A VLA dies with its block, while a Global array is declared outside it. Persistent and External
    register arrays are rejected by validation."""
    sdfg = register_scratch_sdfg("vla_global", N, FORCED, AllocationLifetime.Global)
    with pytest.warns(UserWarning, match="Variable-length array tmp"):
        code = sdfg.generate_code()[0].clean_code
        run_scratch(sdfg, 8, N=8)
    assert "double tmp[" not in code, code


def split_declaration_sdfg(name: str, in_loop: bool, storage: StorageType) -> dace.SDFG:
    """``b = a + 1`` through ``tmp[K]``, two states apart, ``K`` assigned by an interstate edge."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("a", (N,), dace.float64)
    sdfg.add_array("b", (N,), dace.float64)
    sdfg.add_transient("tmp", (dace.symbol("K", dtype=dace.int64),), dace.float64, storage=storage)
    region = sdfg
    if in_loop:
        region = LoopRegion("repeat", "t < 2", "t", "t = 0", "t = t + 1")
        sdfg.add_node(region, is_start_block=True)
    init = region.add_state("init", is_start_block=True)
    first = region.add_state("first")
    second = region.add_state("second")
    region.add_edge(init, first, dace.InterstateEdge(assignments={"K": "N"}))
    region.add_edge(first, second, dace.InterstateEdge())
    first.add_mapped_tasklet(
        "fill",
        {"i": "0:K"},
        {"inp": dace.Memlet("a[i]")},
        "o = inp + 1.0",
        {"o": dace.Memlet("tmp[i]")},
        external_edges=True,
    )
    second.add_mapped_tasklet(
        "drain",
        {"i": "0:K"},
        {"inp": dace.Memlet("tmp[i]")},
        "o = inp",
        {"o": dace.Memlet("b[i]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def assert_no_heap(code: str):
    assert not HEAP_ALLOC.search(code), code
    assert "delete[] tmp" not in code and "aligned_delete_array(tmp" not in code, code


@pytest.mark.parametrize("in_loop", [False, True])
def test_a_split_declaration_stays_off_the_heap(in_loop):
    """A size that only an interstate edge defines is declared in one block and allocated in another. Outside a loop
    ``alloca`` bridges that split, once per function; in a loop body the VLA is declared in the body's code block ahead
    of the state that allocates it, so it dies with the iteration instead of growing the frame: never ``new``/``delete``."""
    sdfg = split_declaration_sdfg(f"vla_split_declaration_{in_loop}", in_loop, FORCED)
    code = sdfg.generate_code()[0].clean_code
    run_scratch(sdfg, 8, N=8)
    assert ("const size_t tmp__size = (size_t)(Max(1, K));" in code) == in_loop, code
    assert_no_heap(code)


def test_cpu_finalization_puts_a_loop_transient_on_the_stack():
    """The CPU target decides the placement: a transient a loop allocates per iteration is forced onto the stack,
    and the code generator makes it a VLA rather than a ``new``/``delete`` pair per iteration."""
    sdfg = split_declaration_sdfg("vla_finalized_loop_transient", True, StorageType.Default)
    assert force_loop_scoped_registers(sdfg) == 1
    assert sdfg.arrays["tmp"].storage == FORCED and sdfg.arrays["tmp"].storage.force
    code = sdfg.generate_code()[0].clean_code
    run_scratch(sdfg, 8, N=8)
    assert "const size_t tmp__size = (size_t)(Max(1, K));" in code, code
    assert_no_heap(code)


def branch_in_loop_sdfg(name: str) -> dace.SDFG:
    """``b = a + 1`` through ``tmp[K]`` inside a loop: ``K`` is assigned in the loop body, and ``tmp`` is written and
    read in two states of a branch there. Only the interstate edge defines ``K``; nothing outside the loop reads it."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("a", (N,), dace.float64)
    sdfg.add_array("b", (N,), dace.float64)
    sdfg.add_transient("tmp", (dace.symbol("K", dtype=dace.int64),), dace.float64, storage=FORCED)
    loop = LoopRegion("repeat", "t < 2", "t", "t = 0", "t = t + 1")
    sdfg.add_node(loop, is_start_block=True)
    init = loop.add_state("init", is_start_block=True)
    # A nest ahead of the assignment that maps ``K`` without reading it, as an outlined region maps every symbol: the
    # all-symbols view then counts ``K`` as read before it is assigned.
    inner = dace.SDFG(f"{name}_nest")
    inner.add_symbol("K", dace.int64)
    inner.add_array("x", (N,), dace.float64)
    inner.add_state("touch").add_mapped_tasklet(
        "touch",
        {"i": "0:N"},
        {"inp": dace.Memlet("x[i]")},
        "o = inp",
        {"o": dace.Memlet("x[i]")},
        external_edges=True,
    )
    nest = init.add_nested_sdfg(inner, {"x"}, {"x"}, symbol_mapping={"K": "K", "N": "N"})
    init.add_edge(init.add_read("a"), None, nest, "x", dace.Memlet("a[0:N]"))
    init.add_edge(nest, "x", init.add_write("a"), None, dace.Memlet("a[0:N]"))
    assign = loop.add_state("assign")
    loop.add_edge(init, assign, dace.InterstateEdge())
    branch = ConditionalBlock("when")
    loop.add_node(branch)
    loop.add_edge(assign, branch, dace.InterstateEdge(assignments={"K": "N"}))
    body = ControlFlowRegion("when_body", sdfg=sdfg)
    branch.add_branch(CodeBlock("N > 0"), body)
    first = body.add_state("first", is_start_block=True)
    second = body.add_state_after(first, "second")
    first.add_mapped_tasklet(
        "fill",
        {"i": "0:K"},
        {"inp": dace.Memlet("a[i]")},
        "o = inp + 1.0",
        {"o": dace.Memlet("tmp[i]")},
        external_edges=True,
    )
    second.add_mapped_tasklet(
        "drain",
        {"i": "0:K"},
        {"inp": dace.Memlet("tmp[i]")},
        "o = inp",
        {"o": dace.Memlet("b[i]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


# Reproducer: allocation read sdfg.free_symbols, so a size assigned in a loop became an entry parameter.
def test_a_size_assigned_in_a_loop_is_not_a_parameter_of_the_allocation():
    """``K`` is no free symbol of the program (no caller passes it), so ``tmp`` is allocated where the loop body
    assigned it, never at function entry where ``K`` has no value yet (qe_cegterg's ``nvec * nbase`` buffers)."""
    sdfg = branch_in_loop_sdfg("vla_size_assigned_in_a_loop")
    assert "K" not in sdfg.used_symbols(all_symbols=False)
    assert "K" in sdfg.free_symbols  # the over-approximation the allocation must not read
    # Allocation reads the symbols the function receives, the signature's set: ``K`` is not among them.
    assert "K" not in DaCeCodeGenerator(sdfg).symbols_and_constants(sdfg)
    run_scratch(sdfg, 8, N=8)
    code = cpf(sdfg, language="c")  # refuses text that does not compile
    entry = code[code.index("vla_size_assigned_in_a_loop(") :]
    assert entry.index("tmp") > entry.index("K = N"), entry


@pytest.mark.parametrize("placement", [FORCED, UNFORCED])
def test_stack_placement_survives_clone_and_serialization(placement):
    sdfg = register_scratch_sdfg("placement_roundtrip", N, placement)
    assert sdfg.arrays["tmp"].clone().storage is placement
    reloaded = dace.SDFG.from_json(json.loads(json.dumps(sdfg.to_json())))
    assert reloaded.arrays["tmp"].storage is placement


def test_the_bare_register_template_is_unchanged():
    """The template equals every instance, leaves the placement open and is stored by its name, as before."""
    assert AUTO == FORCED and AUTO == UNFORCED and FORCED != UNFORCED
    assert AUTO.force is False
    sdfg = register_scratch_sdfg("register_template_roundtrip", 16, AUTO)
    stored = json.loads(json.dumps(sdfg.to_json()))
    assert stored["attributes"]["_arrays"]["tmp"]["attributes"]["storage"] == "Register"
    assert dace.SDFG.from_json(stored).arrays["tmp"].storage is AUTO


if __name__ == "__main__":
    for case in PLACEMENT_CASES:
        test_constant_sizes_follow_the_size_limit_and_only_force_puts_a_symbolic_size_on_the_stack(*case)
    test_a_large_constant_array_respects_max_stack_array_size()
    test_a_size_given_by_an_sdfg_constant_follows_the_size_limit(16, True)
    test_a_size_given_by_an_sdfg_constant_follows_the_size_limit(8193, False)
    test_a_symbolic_stack_array_is_a_variable_length_array()
    test_a_zero_extent_stack_array_has_a_positive_bound()
    test_a_zeroed_symbolic_stack_array_is_cleared_by_memset()
    test_an_auto_symbolic_register_array_stays_on_the_heap()
    test_an_inferred_symbolic_thread_array_is_a_heap_array_without_a_warning()
    test_a_small_constant_register_array_stays_aligned_on_the_stack()
    test_a_large_constant_register_array_moves_to_the_heap()
    test_a_global_lifetime_keeps_a_symbolic_stack_array_on_the_heap()
    test_a_split_declaration_stays_off_the_heap(False)
    test_a_split_declaration_stays_off_the_heap(True)
    test_cpu_finalization_puts_a_loop_transient_on_the_stack()
    test_stack_placement_survives_clone_and_serialization(FORCED)
    test_stack_placement_survives_clone_and_serialization(UNFORCED)
    test_the_bare_register_template_is_unchanged()
