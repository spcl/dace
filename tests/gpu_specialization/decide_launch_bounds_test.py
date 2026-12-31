# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""DecideLaunchBounds: a kernel that reduces rows whose length is read from data, or that loads more values together than
the registers of two resident blocks hold, asks for one block per processor."""

import pytest

import dace
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import offload_to_gpu
from dace.transformation.passes.gpu_specialization.decide_launch_bounds import DecideLaunchBounds

N, NNZ = dace.symbol("N"), dace.symbol("NNZ")


@dace.program
def csr_rows(
    ptr: dace.int64[N + 1], idx: dace.int64[NNZ], val: dace.float64[NNZ], x: dace.float64[N], y: dace.float64[N]
):
    for i in range(N):
        total = 0.0
        for k in range(ptr[i], ptr[i + 1]):
            total += val[k] * x[idx[k]]
        y[i] = total


@dace.program
def fixed_rows(a: dace.float64[N, 50], y: dace.float64[N]):
    for i in range(N):
        value = a[i, 0]
        for k in range(1, 50):
            value = 0.5 * value * value + a[i, k]
        y[i] = value


@dace.program
def ordered_rows(ptr: dace.int64[N + 1], val: dace.float64[NNZ], y: dace.float64[N]):
    for i in range(N):
        value = 0.0
        for k in range(ptr[i], ptr[i + 1]):
            value = 0.5 * value * value + val[k]
        y[i] = value


def offloaded(program) -> tuple[dace.SDFG, nodes.Map]:
    """The program on the GPU, and the map of its one kernel."""
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg)
    offload_to_gpu(sdfg)
    (kernel,) = [
        node.map
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device
    ]
    return sdfg, kernel


def test_a_csr_row_kernel_asks_for_one_block() -> None:
    sdfg = offloaded(csr_rows)[0]

    code = "".join(unit.clean_code for unit in sdfg.generate_code() if unit.language == "cu")

    assert code.count("__launch_bounds__(") == code.count(",1) ") == 1


@pytest.mark.parametrize("program", [fixed_rows, ordered_rows], ids=["fixed length", "ordered row"])
def test_a_kernel_without_an_independent_data_dependent_row_keeps_the_default(program) -> None:
    sdfg, kernel = offloaded(program)

    code = "".join(unit.clean_code for unit in sdfg.generate_code() if unit.language == "cu")

    assert "for (" in code  # In the function the kernel calls
    assert kernel.schedule.min_warps_per_eu == 0


@dace.program
def convolution(y: dace.float64[N], b: dace.float64[2 * N], c: dace.float64[N]):
    for k in range(N):
        for i in range(N):
            y[i] = y[i] + b[i + N - 1 - k] * c[k]


def test_a_block_that_folds_one_long_sum_asks_for_one_block() -> None:
    """tsvc_2_s176: 23.5 ms against 15.9 ms of 1.1.10 on an RTX 3090, with 10 instead of 32 loads under way. The version
    with a thread per sum keeps the default."""
    sdfg = convolution.to_sdfg(simplify=True)
    canonicalize(sdfg)
    offload_to_gpu(sdfg)

    code = "".join(unit.clean_code for unit in sdfg.generate_code() if unit.language == "cu")
    kernels = [part for part in code.split("__global__ void ")[1:] if part.startswith("__launch_bounds__")]

    assert sorted((part.startswith("__launch_bounds__(256,1)"), "_partials" in part) for part in kernels) == [
        (False, False),
        (True, True),
    ]


def point_kernel(reads: int, dtype=dace.float64, block=(16, 16, 1), split: bool = False, in_place: bool = False):
    """A kernel that sums ``reads`` numbers per point ``i``; with ``split`` half of them in the states of a nested SDFG
    each, with ``in_place`` numbers of an array it also writes."""
    sdfg = dace.SDFG("points")
    gpu = dace.StorageType.GPU_Global
    sdfg.add_array("a", [reads, N], dtype, gpu)
    sdfg.add_array("out", [2, N], dtype, gpu)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("points", {"i": "0:N"}, schedule=dace.ScheduleType.GPU_Device)
    entry.map.schedule = entry.map.schedule.replace(block_size=list(block))

    def total(parent, numbers, target):
        names = [f"x{n}" for n in numbers]
        return parent.add_tasklet(f"sum_{target}", set(names), {"y"}, "y = " + " + ".join(names)), names

    if split:
        inner = dace.SDFG("halves")
        inner.add_array("a", [reads, N], dtype, gpu)
        inner.add_array("out", [2, N], dtype, gpu)
        inner.add_symbol("i", dace.int64)
        previous = None
        for half in range(2):
            part = inner.add_state(f"half_{half}", is_start_block=half == 0)
            numbers = range(half * reads // 2, (half + 1) * reads // 2)
            work, names = total(part, numbers, half)
            read = part.add_read("a")
            for n, name in zip(numbers, names):
                part.add_edge(read, None, work, name, dace.Memlet(f"a[{n}, i]"))
            part.add_edge(work, "y", part.add_write("out"), None, dace.Memlet(f"out[{half}, i]"))
            if previous is not None:
                inner.add_edge(previous, part, dace.InterstateEdge())
            previous = part
        nested = state.add_nested_sdfg(inner, {"a"}, {"out"}, {"N": "N", "i": "i"})
        whole = {name: dace.Memlet.from_array(name, sdfg.arrays[name]) for name in ("a", "out")}
        state.add_memlet_path(state.add_read("a"), entry, nested, dst_conn="a", memlet=whole["a"])
        state.add_memlet_path(nested, exit_node, state.add_write("out"), src_conn="out", memlet=whole["out"])
    else:
        work, names = total(state, range(reads), 0)
        read = state.add_read("a")
        for n, name in enumerate(names):
            state.add_memlet_path(read, entry, work, dst_conn=name, memlet=dace.Memlet(f"a[{n}, i]"))
        target = "a" if in_place else "out"
        state.add_memlet_path(
            work, exit_node, state.add_write(target), src_conn="y", memlet=dace.Memlet(f"{target}[0, i]")
        )
    sdfg.validate()
    return sdfg, entry.map


@pytest.mark.parametrize(
    "kernel, one_block",
    [
        ({"reads": 65}, True),
        ({"reads": 64}, False),
        ({"reads": 65, "dtype": dace.float32}, False),
        ({"reads": 65, "block": (128, 1, 1)}, False),
        ({"reads": 65, "split": True}, False),
        ({"reads": 65, "in_place": True}, False),
    ],
    ids=["65 doubles", "64 doubles fit", "65 floats fit", "smaller block", "two states", "array written in place"],
)
def test_a_kernel_that_loads_more_than_two_blocks_can_hold_asks_for_one_block(kernel: dict, one_block: bool) -> None:
    # 256 threads, two blocks per processor: 65536 / 512 = 128 registers per thread, 64 doubles
    sdfg, scope = point_kernel(**kernel)

    decided = DecideLaunchBounds().apply_pass(sdfg, {})

    assert decided == (1 if one_block else None)
    assert scope.schedule.min_warps_per_eu == (1 if one_block else 0)


@pytest.mark.parametrize(
    "name, value",
    [("launch_bounds", "-1"), ("launch_bounds", "512, 2"), ("maxnreg", 64), ("min_warps_per_eu", 3)],
)
def test_a_value_the_user_set_is_kept(name: str, value: str | int) -> None:
    sdfg, kernel = offloaded(csr_rows)
    kernel.schedule = kernel.schedule.replace(min_warps_per_eu=0)
    kernel.schedule = kernel.schedule.replace(**{name: value})

    assert DecideLaunchBounds().apply_pass(sdfg, {}) is None

    assert kernel.schedule.attributes()[name] == value


if __name__ == "__main__":
    test_a_csr_row_kernel_asks_for_one_block()
    test_a_block_that_folds_one_long_sum_asks_for_one_block()
