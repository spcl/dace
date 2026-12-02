# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Reproducers for loop comments a corpus audit (``loop_comment_check``) found claiming what the code does not do,
and the audit run on representative renderings."""

import dace
from dace.codegen.cpf import render
from dace.cpf_lowering import LoopClass, Reason
from dace.sdfg.state import LoopRegion
from tests.codegen.cpf import loop_comment_check
from tests.codegen.cpf.conftest import render_gpu
from tests.codegen.cpf.test_loop_comment_fixes_2 import comment_above, spmv

N = dace.symbol("N")
M = dace.symbol("M")


def helper_in_map(name: str, schedule: dace.ScheduleType) -> dace.SDFG:
    """A ``schedule`` map over ``tile8`` calling a helper that receives the counter as ``tile`` and runs a proven
    parallel map inside its own loop, as a tiled level loop renders (velocity tendencies' ``body9``)."""
    inner = dace.SDFG(f"{name}_row")
    inner.add_symbol("tile", dace.int64)
    inner.add_array("A", [N, M], dace.float64)
    loop = LoopRegion("t", "t < 3", "t", "t = 0", "t = t + 1")
    inner.add_node(loop, is_start_block=True)
    state = loop.add_state("s", is_start_block=True)
    entry, exit_node = state.add_map("j", {"j": "0:M"}, schedule=dace.ScheduleType.Sequential)
    entry.map.specialization_hint = LoopClass.PARALLEL.prefix + Reason.INDEPENDENT.value
    tasklet = state.add_tasklet("inc", {"a"}, {"b"}, "b = a + 1")
    state.add_memlet_path(state.add_read("A"), entry, tasklet, dst_conn="a", memlet=dace.Memlet("A[tile, j]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write("A"), src_conn="b", memlet=dace.Memlet("A[tile, j]"))
    outer = dace.SDFG(name)
    outer.add_array("A", [N, M], dace.float64)
    outer_state = outer.add_state("s", is_start_block=True)
    outer_entry, outer_exit = outer_state.add_map("tile8", {"tile8": "0:N"}, schedule=schedule)
    nested = outer_state.add_nested_sdfg(inner, {"A"}, {"A"}, symbol_mapping={"tile": "tile8", "M": "M", "N": "N"})
    whole = "A[0:N, 0:M]"
    outer_state.add_memlet_path(outer_state.add_read("A"), outer_entry, nested, dst_conn="A", memlet=dace.Memlet(whole))
    outer_state.add_memlet_path(nested, outer_exit, outer_state.add_write("A"), src_conn="A", memlet=dace.Memlet(whole))
    return outer


def test_a_loop_in_a_helper_names_the_counter_the_helper_receives():
    """Velocity tendencies: ``body9(..., int64_t tile)`` said ``not parallelized: inside parallel loop tile8``, the
    caller's counter, a name the helper does not have."""
    code = render(helper_in_map("cpf_audit_helper", dace.ScheduleType.CPU_Multicore), language="c++").code
    assert "int64_t tile) {" in code and "(&A[0], M, tile8);" in code, code
    (line,) = [line for line in comment_above(code, "for (int64_t j = 0") if line.startswith("// parallel")]
    assert line.endswith("inside parallel loop tile"), line
    assert loop_comment_check.check(code) == []


def test_a_loop_in_a_thread_team_says_every_thread_runs_it():
    """Velocity tendencies, CloudSC: a loop under a thread-team map said ``inside parallel loop nested_sdfg_teami``,
    the team map's counter, which renders as no loop at all; every thread of the team runs the loop."""
    code = render(helper_in_map("cpf_audit_team", dace.ScheduleType.CPU_Persistent), language="c++").code
    assert "#pragma omp parallel\n" in code, code
    (line,) = [line for line in comment_above(code, "for (int64_t j = 0") if line.startswith("// parallel")]
    assert line.endswith("inside a thread team: each thread of the team runs these iterations in order"), line
    assert "inside parallel loop" not in code, code
    assert loop_comment_check.check(code) == []


def test_a_thread_block_that_fills_its_block_claims_no_masked_threads():
    """SpMV: the block tile ``int j = threadIdx.x`` runs exactly the block's 256 lanes, so no guard masks a
    thread, yet its line said ``trailing threads masked``; a thread-block map shorter than its block keeps it."""
    device = render_gpu(spmv, "cpf_audit_spmv_lanes", "cuda").device_code
    (block,) = comment_above(device, "int j = threadIdx.x")
    assert block.endswith("thread block: one iteration per thread"), block
    assert loop_comment_check.check(device) == []
    device = render_gpu(rows, "cpf_audit_rows_lanes", "cuda").device_code
    masked = [line for line in device.splitlines() if "thread block: one iteration per thread" in line]
    assert masked and all(line.endswith(", trailing threads masked") for line in masked), device
    assert loop_comment_check.check(device) == []


@dace.program
def rows(a: dace.float64[N, M], b: dace.float64[N, M], w: dace.float64[M]):
    for i in dace.map[0:N]:
        for t in range(3):
            acc = 0.0
            for j in range(M):
                acc += a[i, j] * w[j]
            for j in range(M):
                b[i, j] = b[i, j] + acc * a[i, j]


def test_the_audit_flags_a_wrong_helper_counter_and_a_mask_that_is_not_there():
    """The checker itself: it finds the two wrong claims these fixes removed."""
    helper = (
        "static inline void body(double* A, int64_t tile) {\n"
        "    // parallel -- independent; not parallelized: inside parallel loop tile8\n"
        "    for (int64_t j = 0; j < 4; j += 1) {\n"
        "        A[j] = 0;\n"
        "    }\n"
        "}\n"
        "void f(double* A) {\n"
        "    // parallel -- independent\n"
        "    #pragma omp parallel for\n"
        "    for (int64_t tile8 = 0; tile8 < 4; tile8 += 1) {\n"
        "        body(&A[0], tile8);\n"
        "    }\n"
        "}\n"
    )
    (issue,) = loop_comment_check.check(helper)
    assert "'inside parallel loop tile8', a name body does not have" in issue, issue
    assert loop_comment_check.check(helper.replace("loop tile8\n", "loop tile\n")) == []
    kernel = (
        "__global__ void k(double* A) {\n"
        "    // parallel -- block tile: lanes; thread block: one iteration per thread, trailing threads masked\n"
        "    int j = threadIdx.x;\n"
        "    if (j >= 0) {\n"
        "        A[blockIdx.x * 256 + j] = 0;\n"
        "    }\n"
        "}\n"
    )
    assert loop_comment_check.check(kernel) == []
    (issue,) = loop_comment_check.check(kernel.replace("if (j >= 0) {", "{"))
    assert "'trailing threads masked', but no if tests a thread index" in issue, issue


if __name__ == "__main__":
    test_a_loop_in_a_helper_names_the_counter_the_helper_receives()
    test_a_loop_in_a_thread_team_says_every_thread_runs_it()
    test_a_thread_block_that_fills_its_block_claims_no_masked_threads()
    test_the_audit_flags_a_wrong_helper_counter_and_a_mask_that_is_not_there()
