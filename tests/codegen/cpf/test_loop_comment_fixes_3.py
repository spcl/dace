# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Reproducers for loop comments a corpus audit (``loop_comment_check``) found claiming what the code does not do,
and the audit run on representative renderings."""

import dace
from dace import cpf_lowering, tile_functions
from dace.codegen import cpf_summary
from dace.codegen.cpf import render
from dace.cpf_lowering import LoopClass, Reason
from dace.sdfg.state import LoopRegion
from tests.codegen.cpf import loop_comment_check
from tests.codegen.cpf.conftest import render_gpu
from tests.codegen.cpf.test_emission_hip import dfa_counts
from tests.codegen.cpf.test_loop_comment_fixes import rendered
from tests.codegen.cpf.test_loop_comment_fixes_2 import bench_c, comment_above, dot, spmv
from tests.codegen.cpf.test_workspace_reduction import cpf_ws_histogram_2d, render_histogram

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


def test_representative_renderings_pass_the_comment_audit():
    """Every loop comment of a reduction, a CSR row loop and a helper-calling row nest agrees with its code."""
    for program in (dot, spmv, rows):
        code = bench_c(program, f"cpf_audit_{program.name}")
        assert loop_comment_check.check(code, program.name) == [], code
        device = render_gpu(program, f"cpf_audit_{program.name}_gpu", "cuda").device_code
        assert loop_comment_check.check(device, program.name) == [], device


@dace.program
def lower(A: dace.float64[N, N]):
    for i in range(N):
        for j in range(i):
            A[i, j] = A[i, j] / A[j, j]


def test_a_private_buffer_the_code_folded_away_is_not_named():
    """Cholesky's row loop said ``private per iteration: A_index, A_index_0, A_slice_div_A_slice``; the last one,
    the quotient's scalar, was folded into its statement and appears nowhere in the code."""
    code = rendered(lower, "cpf_audit_lower")
    (line,) = [line for line in code.splitlines() if "private per iteration" in line and "//   " not in line]
    assert line.endswith("private per iteration: A_index, A_index_0"), line
    assert loop_comment_check.check(code) == []


def test_a_library_loop_takes_the_title_of_the_block_that_holds_it():
    """QE vloc_psi: the FFT plan's extent check ``__empty = __empty || __key[k] == 0`` was labelled ``library loop
    (scatter conflict check zero fill)``: the title of an earlier, closed block, and a comparison read as a store."""
    code = (
        "void f(int* flags, long long* key) {\n"
        "    // scatter conflict check: detect indices written more than once.\n"
        "    {\n"
        "        for (int k = 0; k < 4; ++k)\n"
        "        flags[k] = 0;\n"
        "    }\n"
        "    // discrete Fourier transform\n"
        "    {\n"
        "        bool empty = false;\n"
        "        for (int k = 0; k < 3; ++k)\n"
        "        empty = empty || key[k] == 0;\n"
        "    }\n"
        "}"
    )
    commented = cpf_summary.comment_every_loop(code)
    assert "// library loop (scatter conflict check zero fill): not a tuning target" in commented, commented
    assert "// library loop (discrete Fourier transform): not a tuning target" in commented, commented


def test_a_range_privatized_2d_map_says_it_runs_as_one_loop():
    """A 2D histogram: the range-private chunk loop ``for (__rp0_k ...)`` steps ``i`` and ``j`` itself, yet its comment
    said "the 2 nested loops over i, j are all parallel", and no nested loop follows."""
    code = render_histogram(cpf_ws_histogram_2d)[1].code
    (line,) = comment_above(code, "for (int64_t __rp0_k = __rp0_first;")[1:]
    assert line == "// the 2 parallel loops over i, j run as one loop over __rp0_k, which steps i, j", line
    assert loop_comment_check.check(code) == []


def test_the_runtime_search_helper_has_no_unanalyzed_program_loops():
    """TSVC s481 (C++): the early-exit search ``find_first_index``, a runtime helper CPF inlines, had its
    ``#pragma omp parallel for`` chunk loop and its ``omp simd`` loop commented ``unknown -- not analyzed for
    dependences``, as if a pass had skipped a program loop; so had the lane loop of every scalar tile function,
    and the tensor transpose's loops, which the header listed as open."""
    helper = cpf_lowering.INLINE_DEFINITIONS["find_first_index"]
    commented = cpf_summary.comment_every_loop(helper)
    assert "not analyzed" not in commented, commented
    assert "// parallel -- implementation loop of function find_first_index: the team's threads split" in commented
    assert loop_comment_check.check(commented) == []
    # The scalar tile functions a vectorized kernel calls on a target without vector registers, likewise
    tile = tile_functions.definition("tile_binop_f64x8_add_scalar")[0]
    commented = cpf_summary.comment_every_loop(tile)
    assert "// parallel -- implementation loop of function tile_binop_f64x8_add_scalar: vectorized" in commented
    assert loop_comment_check.check(commented) == []
    # The tensor transpose a C++ unit carries whole: its loops are no open program loops for the header to count
    transpose = cpf_lowering.INLINE_DEFINITIONS["ttranspose"]
    commented = cpf_summary.comment_every_loop(transpose)
    assert "not analyzed" not in commented, commented
    assert cpf_summary.loops_of(commented) == [], cpf_summary.loops_of(commented)
    assert loop_comment_check.check(commented) == []


def test_a_device_scan_step_names_the_private_data_its_kernel_holds():
    """The device StateScan of a DFA: the compose kernel's thread block said ``private per iteration: scan_starts``,
    the name its nested step function gives the kernel's ``scan_ends``; the kernel has no ``scan_starts``."""
    device = render_gpu(dfa_counts, "cpf_audit_dfa_scan", "hip").device_code
    lines = [line for line in device.splitlines() if "thread block: one iteration per thread" in line]
    assert lines and not any("scan_starts" in line for line in lines), device
    assert loop_comment_check.check(device) == []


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
    # An atomic in a helper called below a comment line still counts (aliased_connectors' scatter_twice)
    scatter = (
        "static inline void add(double* out, int64_t i) {\n"
        "    #pragma omp atomic update\n"
        "    out[i] = out[i] + 1.0;\n"
        "}\n"
        "void g(double* out) {\n"
        "    // parallel -- reduction: + into out\n"
        "    #pragma omp parallel for\n"
        "    for (int64_t i = 0; i < 4; i += 1) {\n"
        "        // a note\n"
        "        add(&out[0], i);\n"
        "    }\n"
        "}\n"
    )
    assert loop_comment_check.check(scatter) == []
    (issue,) = loop_comment_check.check(scatter.replace("    #pragma omp atomic update\n", ""))
    assert "a reduction into out under '#pragma omp parallel for', with no clause or atomic" in issue, issue


if __name__ == "__main__":
    test_a_loop_in_a_helper_names_the_counter_the_helper_receives()
    test_a_loop_in_a_thread_team_says_every_thread_runs_it()
    test_a_thread_block_that_fills_its_block_claims_no_masked_threads()
    test_representative_renderings_pass_the_comment_audit()
    test_a_private_buffer_the_code_folded_away_is_not_named()
    test_a_library_loop_takes_the_title_of_the_block_that_holds_it()
    test_a_range_privatized_2d_map_says_it_runs_as_one_loop()
    test_the_runtime_search_helper_has_no_unanalyzed_program_loops()
    test_a_device_scan_step_names_the_private_data_its_kernel_holds()
    test_the_audit_flags_a_wrong_helper_counter_and_a_mask_that_is_not_there()
