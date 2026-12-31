# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Loops that keep their data on the device: what runs between the kernels does not bring it back."""

import numpy as np
import pytest
from shared_graphs import copies, cuda_backend, in_a_loop

import dace

N = dace.symbol("N")


@dace.program
def copy_between_kernels(A: dace.float64[N], B: dace.float64[N], steps: dace.int64):
    tmp = np.zeros((N,), dtype=np.float64)
    for t in range(steps):
        tmp[:] = A[:]
        for k in range(3):
            tmp[1:-1] = tmp[:-2] * t + tmp[2:]
        B[:] = B + tmp


@dace.program
def boundary_between_kernels(A: dace.float64[N], B: dace.float64[N], steps: dace.int64):
    for t in range(steps):
        B[1:-1] = A[:-2] + A[2:]
        if t % 2 == 0:
            B[0] = B[1]
        A[:] = B * 0.5


PROGRAMS = (copy_between_kernels, boundary_between_kernels)


# Reproducer (never remove): a copy or one tasklet between kernels moved whole arrays in each iteration (npbench
# cavity_flow and lu, comparison of #2553 with main)
@pytest.mark.parametrize("simplify", (True, False))
@pytest.mark.parametrize("program", PROGRAMS, ids=lambda program: program.name)
def test_a_loop_of_kernels_keeps_its_arrays_on_the_device(
    program: dace.frontend.python.parser.DaceProgram, simplify: bool
):
    sdfg = program.to_sdfg(simplify=simplify)
    sdfg.apply_gpu_transformations(simplify=False)
    arrays = {name: desc for name, desc in sdfg.arrays.items() if desc.total_size != 1}
    for copy in copies(sdfg):
        if in_a_loop(copy.region) and copy.source in arrays and copy.target in arrays:
            assert arrays[copy.source].storage == arrays[copy.target].storage, copy


@pytest.mark.gpu
@pytest.mark.parametrize("program", PROGRAMS, ids=lambda program: program.name)
def test_a_loop_of_kernels_computes_the_same_on_the_gpu(program: dace.frontend.python.parser.DaceProgram):
    results = []
    for on_gpu in (False, True):
        sdfg = program.to_sdfg()
        sdfg.name = f"{sdfg.name}_{'gpu' if on_gpu else 'cpu'}"
        if on_gpu:
            sdfg.apply_gpu_transformations()
        a, b = np.linspace(0, 1, 300), np.linspace(1, 2, 300)
        sdfg(A=a, B=b, steps=3, N=300)
        results.append((a, b))
    np.testing.assert_allclose(results[0], results[1])


# Reproducer (never remove): a map range made a round trip through the device (comparison of #2553 with main)
def test_an_array_that_only_bounds_a_map_stays_on_the_host():
    sdfg = dace.SDFG("range_from_an_array")
    sdfg.add_array("bound", [1], dace.int64)
    sdfg.add_array("A", [N], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"i": "0:end"})
    entry.add_in_connector("end")
    one = state.add_tasklet("one", {}, {"o"}, "o = 1")
    state.add_edge(state.add_read("bound"), None, entry, "end", dace.Memlet("bound[0]"))
    state.add_nedge(entry, one, dace.Memlet())
    state.add_memlet_path(one, exit_node, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[i]"))
    sdfg.apply_gpu_transformations(simplify=False)
    assert "gpu_bound" not in sdfg.arrays


# Reproducer (never remove): code generation crashed on host storage inside a kernel (comparison of #2553 with main)
def test_an_element_that_moves_into_a_kernel_leaves_host_memory():
    sdfg = dace.SDFG("element_in_host_memory")
    sdfg.add_array("A", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("B", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_scalar("s", dace.float64, transient=True, storage=dace.StorageType.CPU_Heap)
    state = sdfg.add_state()
    element = state.add_access("s")
    state.add_nedge(state.add_read("A"), element, dace.Memlet("A[3]"))
    state.add_mapped_tasklet(
        "kernel",
        {"i": "0:N"},
        {"a": dace.Memlet("s[0]")},
        "o = a",
        {"o": dace.Memlet("B[i]")},
        input_nodes={"s": element},
        external_edges=True,
    )
    sdfg.apply_gpu_transformations(simplify=False)
    with cuda_backend():
        assert sdfg.generate_code()


# Reproducer (never remove): a kernel that uses only scalars did not count as a kernel (fuzzing of #2553, seed 2190)
def test_host_code_that_shares_a_scalar_with_a_kernel_of_scalars_joins_it():
    sdfg = dace.SDFG("kernel_of_scalars")
    for name in "mt":
        sdfg.add_scalar(name, dace.float64, transient=True)
    sdfg.add_array("A", [N], dace.float64)
    fill = sdfg.add_state(is_start_block=True)
    first = fill.add_tasklet("first", {}, {"o"}, "o = 1")
    fill.add_edge(first, "o", fill.add_write("m"), None, dace.Memlet("m[0]"))
    state = sdfg.add_state_after(fill)
    host = state.add_tasklet("host", {}, {"o"}, "o = 2")
    before, after = state.add_access("t"), state.add_access("t")
    state.add_edge(host, "o", before, None, dace.Memlet("t[0]"))
    entry, exit_node = state.add_map("kernel", {"i": "0:1"})
    copy = state.add_tasklet("copy", {"a"}, {"o"}, "o = a")
    state.add_memlet_path(state.add_read("m"), entry, copy, dst_conn="a", memlet=dace.Memlet("m[0]"))
    state.add_memlet_path(copy, exit_node, after, src_conn="o", memlet=dace.Memlet("t[0]"))
    state.add_nedge(before, entry, dace.Memlet())
    use = sdfg.add_state_after(state)
    use.add_mapped_tasklet(
        "use", {"i": "0:N"}, {"a": dace.Memlet("t[0]")}, "o = a", {"o": dace.Memlet("A[i]")}, external_edges=True
    )
    sdfg.apply_gpu_transformations(simplify=False)
    assert host in state.nodes() and state.entry_node(host) is not None


if __name__ == "__main__":
    for program in PROGRAMS:
        for simplify in (True, False):
            test_a_loop_of_kernels_keeps_its_arrays_on_the_device(program, simplify)
        # test_a_loop_of_kernels_computes_the_same_on_the_gpu(program)  # needs a GPU
    test_an_array_that_only_bounds_a_map_stays_on_the_host()
    test_an_element_that_moves_into_a_kernel_leaves_host_memory()
    test_host_code_that_shares_a_scalar_with_a_kernel_of_scalars_joins_it()
