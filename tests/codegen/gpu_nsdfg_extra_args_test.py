# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Nested SDFGs in a GPU kernel must only receive the kernel's extra arguments they use.

Transients of nested SDFGs inside a GPU kernel that are allocated outside of their nested SDFG
(e.g. the flat references created by ``lower_loop_cursors``) are passed to the kernel as extra
arguments. They used to be passed to *every* nested SDFG call in the kernel. Combined with
``unique_functions``, identical nested SDFGs in different kernels share one function, whose
signature then depends on the kernel where it was first generated, so the other calls have a
different number of arguments and fail to compile.
"""

import re

import pytest

import dace

N = dace.symbol("N", positive=True)
_SYMBOLS = {"N": "N", "i": "i"}


def _copy_sdfg(name: str, with_reference: bool) -> dace.SDFG:
    """Nested SDFG ``out[i] = inp[i] + 1``, optionally reading ``inp`` through a reference set inside it."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_symbol("i", dace.int32)
    # Same descriptors as the outer arrays, indexed by the map parameter ``i``.
    desc = sdfg.add_array("inp", [N], dace.float64, storage=dace.StorageType.GPU_Global)[1]
    sdfg.add_array("out", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    src = "inp"
    if with_reference:
        # Like ``lower_loop_cursors``: a reference set at the entry of the nested SDFG. It cannot be moved out
        # of the nested SDFG, so it is passed to the kernel as an extra argument.
        sdfg.add_reference("ref", [N], dace.float64, storage=dace.StorageType.GPU_Global)
        init = sdfg.add_state("init", is_start_block=True)
        init.add_edge(init.add_read("inp"), None, init.add_write("ref"), "set", dace.Memlet.from_array("inp", desc))
        state = sdfg.add_state_after(init, "body")
        src = "ref"
    else:
        state = sdfg.add_state("body")
    t = state.add_tasklet("t", {"a"}, {"b"}, "b = a + 1")
    state.add_edge(state.add_read(src), None, t, "a", dace.Memlet(f"{src}[i]"))
    state.add_edge(t, "b", state.add_write("out"), None, dace.Memlet("out[i]"))
    return sdfg


def _add_kernel(state: dace.SDFGState, inp: str, out: str, with_reference: bool) -> None:
    me, mx = state.add_map(f"kernel_{out}", dict(i="0:N"), schedule=dace.ScheduleType.GPU_Device)
    r, w = state.add_read(inp), state.add_write(out)
    # The same nested SDFG in every kernel: deduplicated into a single function by ``unique_functions``.
    ident = state.add_nested_sdfg(_copy_sdfg("ident", False), {"inp"}, {"out"}, symbol_mapping=_SYMBOLS)
    state.add_memlet_path(r, me, ident, dst_conn="inp", memlet=dace.Memlet(f"{inp}[i]"))
    state.add_memlet_path(ident, mx, w, src_conn="out", memlet=dace.Memlet(f"{out}[i]"))
    if with_reference:
        # A second nested SDFG in the same kernel whose reference becomes an extra kernel argument.
        other = state.add_nested_sdfg(_copy_sdfg("with_ref", True), {"inp"}, {"out"}, symbol_mapping=_SYMBOLS)
        state.add_memlet_path(r, me, other, dst_conn="inp", memlet=dace.Memlet(f"{inp}[i]"))
        state.add_memlet_path(other, mx, state.add_write("D"), src_conn="out", memlet=dace.Memlet("D[i]"))


def _make_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG("gpu_nsdfg_extra_args")
    for name in "ABCD":
        sdfg.add_array(name, [N], dace.float64, storage=dace.StorageType.GPU_Global)
    # The kernel with extra arguments comes first, so ``ident`` is generated there.
    s1 = sdfg.add_state("s1", is_start_block=True)
    _add_kernel(s1, "A", "B", with_reference=True)
    s2 = sdfg.add_state_after(s1, "s2")
    _add_kernel(s2, "B", "C", with_reference=False)
    sdfg.validate()
    return sdfg


def _split_args(args: str) -> list[str]:
    depth, cur, out = 0, "", []
    for ch in args:
        depth += ch in "(<[" and 1 or (-1 if ch in ")>]" else 0)
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    return out + ([cur] if cur.strip() else [])


def test_gpu_nsdfg_extra_args_match_deduplicated_signature():
    sdfg = _make_sdfg()
    with dace.config.set_temporary("compiler", "unique_functions", value="hash"):
        # Code generation only: no GPU is required to hit the mismatch (nvcc would reject it).
        code = sdfg.generate_code()
    cuda_code = "\n".join(obj.clean_code for obj in code if obj.language == "cu")

    defs = re.findall(r"DACE_DFI void (ident\w*)\(([^)]*)\)\s*\{", cuda_code)
    assert len(defs) == 1, "identical nested SDFGs should be generated once"
    name, params = defs[0]
    # Calls only: a definition whose first statement ends in ``);`` would match too
    calls = re.findall(rf"(?<!void )\b{name}\(([^;{{]*)\);", cuda_code)
    assert len(calls) == 2
    for call in calls:
        assert len(_split_args(call)) == len(_split_args(params)), (params, call)


def _pushing_kernel(schedule: dace.ScheduleType) -> dace.SDFG:
    """A kernel whose body pushes to a queue of its own in a nested SDFG and pops into ``A`` afterwards."""
    sdfg, body, inner = dace.SDFG(f"push_in_nsdfg_{schedule.name}"), dace.SDFG("body"), dace.SDFG("inner")
    for owner in (sdfg, body):
        owner.add_array("A", [32], dace.int32, storage=dace.StorageType.GPU_Global)
    body.add_stream("queue", dace.int32, buffer_size=2**16, storage=dace.StorageType.GPU_Global, transient=True)
    inner.add_stream("q", dace.int32, buffer_size=2**16, storage=dace.StorageType.GPU_Global)
    push = inner.add_state()
    one = push.add_tasklet("one", {}, {"o"}, "o = 1")
    push.add_edge(one, "o", push.add_write("q"), None, dace.Memlet("q[0]", dynamic=True))
    first = body.add_state()
    call = first.add_nested_sdfg(inner, {}, {"q"})
    first.add_edge(call, "q", first.add_write("queue"), None, dace.Memlet("queue[0]", dynamic=True))
    pop = body.add_state_after(first)
    popped = dace.Memlet("queue[0]", other_subset="0:32", dynamic=True)
    pop.add_nedge(pop.add_read("queue"), pop.add_write("A"), popped)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"block": "0:4"}, schedule=schedule)
    call = state.add_nested_sdfg(body, {"A"}, {"A"})
    state.add_memlet_path(state.add_read("A"), entry, call, dst_conn="A", memlet=dace.Memlet("A[0:32]"))
    state.add_memlet_path(call, exit_node, state.add_write("A"), src_conn="A", memlet=dace.Memlet("A[0:32]"))
    return sdfg


SCHEDULES = (dace.ScheduleType.GPU_Device, dace.ScheduleType.GPU_Persistent)


# Reproducer (never remove): a queue passed to a nested SDFG of a kernel was declared ``int*`` there, which does not
# compile (spcl/dace#2259, 262b606f85)
@pytest.mark.old_gpu_codegen_only
@pytest.mark.parametrize("schedule", SCHEDULES)
def test_a_nested_sdfg_of_a_kernel_takes_a_queue_as_a_queue(schedule):
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        code = "".join(obj.clean_code for obj in _pushing_kernel(schedule).generate_code() if obj.language == "cu")
    assert re.search(r"void inner\w*\(dace::GPUQueue<int>& q\)", code), code


@pytest.mark.gpu
@pytest.mark.old_gpu_codegen_only
@pytest.mark.parametrize("schedule", SCHEDULES)
def test_a_push_in_a_nested_sdfg_of_a_kernel_arrives(schedule):
    import cupy as cp  # Only GPU tests use CuPy

    A = cp.zeros(32, cp.int32)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        _pushing_kernel(schedule)(A=A)
    assert A.get()[0] == 1


if __name__ == "__main__":
    test_gpu_nsdfg_extra_args_match_deduplicated_signature()
    for kind in SCHEDULES:
        test_a_nested_sdfg_of_a_kernel_takes_a_queue_as_a_queue(kind)
        test_a_push_in_a_nested_sdfg_of_a_kernel_arrives(kind)
