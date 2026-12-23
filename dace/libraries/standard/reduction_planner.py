# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Helper function to compute GPU schedule for reduction node "GPUAuto" expansion."""

import dataclasses

import sympy
from sympy import Expr

from dace import symbolic
from dace.data import Array

#: One extent of a shape: a constant or a symbol.
Size = int | symbolic.symbol


def expr_is_contained(expr, other_expr):
    if not (isinstance(expr, Expr) and isinstance(other_expr, Expr)):
        return False
    for symbol in expr.free_symbols:
        if symbol not in other_expr.free_symbols:
            return False
    return True


def combine(shape, strides, dims):
    # combines the contiguous dimensions in dims and returns new shape and strides
    new_shape_element = 1
    for d in dims:
        new_shape_element *= shape[d]

    combined_shape = shape[0 : dims[0]]
    combined_shape.append(new_shape_element)
    combined_shape.extend(shape[dims[-1] + 1 :])

    new_stride_element = strides[dims[0]]
    for d in dims[0:]:
        if (
            (strides[d] < new_stride_element) == True
            or strides[d] == 1
            or expr_is_contained(strides[d], new_stride_element)
        ):
            new_stride_element = strides[d]

    combined_strides = strides[0 : dims[0]]
    combined_strides.append(new_stride_element)
    combined_strides.extend(strides[dims[-1] + 1 :])

    return combined_shape, combined_strides


def contiguous_runs(dims: list[int], shape: list[Size], strides: list[Size]) -> list[list[int]]:
    """Maximal runs of two or more consecutive ``dims`` in which each neighbor pair is one run of memory."""
    runs = []
    run = dims[:1]
    for outer, inner in zip(dims, dims[1:]):
        if inner == outer + 1 and symbolic.equal(strides[outer], strides[inner] * shape[inner]) is True:
            run.append(inner)
            continue
        if len(run) > 1:
            runs.append(run)
        run = [inner]
    if len(run) > 1:
        runs.append(run)
    return runs


def simplify_input(shape, strides, axes):
    # simplifies the input tensor by combining neighboring reduced axes and neighboring non-reduced axes
    # returns new shape, new strides, new axes and also output shape and output strides
    dimensions_to_combine = contiguous_runs(axes, shape, strides)

    num_axes_combined = 0
    for dims in dimensions_to_combine:
        # update current axes to combine to prevent out of bounds
        dims = [d - num_axes_combined for d in dims]
        num_axes_combined += len(dims) - 1

        # do the combine and update axes
        shape, strides = combine(shape, strides, dims)
        new_axes = [a for a in axes if a <= dims[0]]
        new_axes.extend([a - len(dims) + 1 for a in axes if a > dims[-1]])
        axes = new_axes

    # now combine the non-reduced axes
    dimensions_to_combine = contiguous_runs([i for i in range(len(shape)) if i not in axes], shape, strides)

    num_axes_combined = 0
    for dims in dimensions_to_combine:
        # update current axes to combine to prevent out of bounds
        dims = [d - num_axes_combined for d in dims]
        num_axes_combined += len(dims) - 1

        # do the combine and update axes
        shape, strides = combine(shape, strides, dims)
        new_axes = [a for a in axes if a <= dims[0]]
        new_axes.extend([a - len(dims) + 1 for a in axes if a > dims[-1]])
        axes = new_axes

    out_shape = [d for i, d in enumerate(shape) if i not in axes]

    if out_shape == []:
        out_shape = [1]

    out_strides = [os for i, os in enumerate(strides) if i not in axes]
    removed = [(i, os) for i, os in enumerate(strides) if i in axes]
    for rem in removed:
        r = rem[1]
        s = shape[rem[0]]
        for i in range(len(out_strides)):
            if (out_strides[i] > r) == True or r == 1 or expr_is_contained(r, out_strides[i]):
                out_strides[i] = symbolic.py_floor(out_strides[i], s)

    return shape, strides, axes, out_shape, out_strides


#: Lanes per wide load the CUDA reduce expansion emits (``ExpandReduceGPUAuto``'s vector accumulator).
VECTOR_WIDTHS = (2, 4)


def get_reduction_schedule(
    in_array: Array,
    axes: list[int],
    use_vectorization=True,
    use_mini_warps=True,
    warp_size=32,
    wide_load_bytes=16,
    facts: symbolic.Facts | None = None,
):
    """
    Computes a data movement minimizing GPU reduction schedule depending on the input data shape and
    the axes to reduce.

    :param in_array: DaCe array describing the input data
    :param axes: List of all the axes to reduce
    :param use_vectorization: If True the schedule uses vectorization if applicable. If False, vectorization will never be considered
    :param use_mini_warps: If True the schedule uses mini_warps if applicable. If False, mini_warps will never be considered
    :param warp_size: The number of threads in a warp (32 for Nvidia GPUs)
    :param wide_load_bytes: The number of bytes loaded in a wide load (depends on target GPU)

    :return: ReductionSchedule object that descibes the GPU schedule used to perform the reduction
    """

    @dataclasses.dataclass
    class ReductionSchedule:
        grid: list[Size]  #: dimension of the grid
        block: list[Size]  #: dimension of the thread blocks
        sequential: list[Size]  #: number of sequentially summed elements.
        # If len(sequential) == 3, then this list is of the form [start, end, stride]
        shared_mem_size: int  #: number of shared memory expansion has to allocate

        in_shape: list[Size]  #: input tensor shape
        in_strides: list[Size]  #: input tensor strides
        out_shape: list[Size]  #: output tensor shape
        out_strides: list[Size]  #: output tensor strides
        axes: list[int]  #: axes to reduce
        contiguous_dim: bool  #: whether reducing contiguous elements in memory or not

        vectorize: bool  #: whether vectorization will be used or not
        vec_len: int  #: size of vectors
        mini_warps: bool  #: whether mini_warps optimization will be used or not
        num_mini_warps: int  #: number of mini_warps
        one_d_reduction: bool  #: True, if we have a 1D reduction (i.e. sum up all input elements to one output element)

        multi_axes: bool  #: True, if the reduction reduces multiple axes
        additional_grid: list[Size]  #: For multi-axes reduction, we have additional grid dimensions
        changed_in_shape: list[Size]  #: The input shape of the single axis reduction inside a multi-axes reduction
        changed_in_strides: list[Size]  #: The input strides of the single axis reduction inside a multi-axes reduction
        changed_axes: list[int]  #: The axis to reduce of the single axis reduction inside a multi-axes reduction

        error: str  #: if not "", error contains the error reason as warning
        split_contiguous: bool = (
            False  #: True when a small-grid contiguous reduction splits its reduced axis across blocks
        )

    # initialize empty schedule
    schedule = ReductionSchedule(
        [], [], [], 0, [], [], [], [], [], False, False, 1, False, 1, False, False, [], [], [], [], ""
    )

    initial_shape = in_array.shape
    initial_strides = in_array.strides
    dtype = in_array.dtype
    bytes = dtype.bytes

    shape = []
    strides = []

    num_loaded_elements = 1
    if use_vectorization:
        num_loaded_elements = wide_load_bytes // bytes
        schedule.vec_len = num_loaded_elements

    # Remove degenerate (size 1) dimensions
    degenerate_dims_indices = [i for i, s in enumerate(initial_shape) if s == 1]
    shape = [s for i, s in enumerate(initial_shape) if i not in degenerate_dims_indices]
    strides = [s for i, s in enumerate(initial_strides) if i not in degenerate_dims_indices]

    iteration = 0
    for i in degenerate_dims_indices:
        # update the current indices i if previous axes were removed
        i -= iteration
        iteration += 1
        for j in range(len(axes)):
            if axes[j] > i:
                axes[j] -= 1

    if not axes or not shape:
        raise ValueError(
            f"Reduction planner: no non-degenerate axis to reduce in shape {initial_shape} (a copy), "
            "the caller must expand it as a pure reduction"
        )

    # simplify the input
    shape, strides, axes, out_shape, out_strides = simplify_input(shape, strides, axes)

    schedule.in_shape = shape
    schedule.in_strides = strides
    schedule.axes = axes
    schedule.out_shape = out_shape
    schedule.out_strides = out_strides

    # The contiguous dimension is the stride-1 dimension (NOT necessarily the
    # innermost). If some dimension has stride 1, use it. If none does -- a strided
    # input, e.g. a non-unit-stride View (``x[:, ::2]``) whose access ``view[i]``
    # addresses ``i * stride`` -- take the smallest-stride dimension as the innermost
    # and emit a STRIDED reduction (``strided_input`` below): CUB handles a static
    # stride and memory accesses use the folded ``in_strides``, so it is correct;
    # the contiguous-vectorized fast path (which assumes unit stride) is disabled.
    contiguous_dimension = None
    for i, s in enumerate(strides):
        if s == 1:
            contiguous_dimension = i
    strided_input = contiguous_dimension is None
    if strided_input:
        concrete = [i for i, s in enumerate(strides) if not symbolic.issymbolic(s)]
        contiguous_dimension = min(concrete, key=lambda i: strides[i]) if concrete else len(strides) - 1

    if len(axes) > 1:
        # we need to compute a multi-axes reduction
        schedule.multi_axes = True
        schedule.additional_grid = [shape[i] for i in axes[:-1]]

        # input shape and axes to reduce of the "inner" single axis reduction
        schedule.changed_in_shape = [s for i, s in enumerate(schedule.in_shape) if i not in axes[:-1]]
        schedule.changed_axes = [axes[-1] - len(axes) + 1]

        # compute strides of this input shape
        schedule.changed_in_strides = [s for i, s in enumerate(schedule.in_strides) if i not in axes[:-1]]

        axes = schedule.changed_axes
        shape = schedule.changed_in_shape
        # Recompute the contiguous dimension over the inner reduction's strides (a
        # different index space than the full input), with the same stride-1 /
        # smallest-stride-strided fallback as above.
        contiguous_dimension = None
        for i, s in enumerate(schedule.changed_in_strides):
            if s == 1:
                contiguous_dimension = i
        strided_input = contiguous_dimension is None
        if strided_input:
            concrete = [i for i, s in enumerate(schedule.changed_in_strides) if not symbolic.issymbolic(s)]
            contiguous_dimension = (
                min(concrete, key=lambda i: schedule.changed_in_strides[i])
                if concrete
                else len(schedule.changed_in_strides) - 1
            )

    # now compute the schedule depending on contiguous or strided reduction
    if contiguous_dimension in axes:
        # we are reducing the contiguous dimension
        schedule.contiguous_dim = True

        # TODO: Fix vectorization for non-exact-fitting sizes.
        # Vectorized loads assume a unit-stride contiguous dimension; a strided
        # input (no stride-1 dimension) must not vectorize -- it reduces with the
        # folded ``in_strides`` instead.
        if (
            (shape[contiguous_dimension] > 32) == True
            and (shape[contiguous_dimension] % num_loaded_elements == 0) == True
            and use_vectorization
            and num_loaded_elements in VECTOR_WIDTHS
            and not strided_input
        ):
            schedule.vectorize = True

        # all non-reduced dimensions in grid
        for i, s in enumerate(shape):
            if i != contiguous_dimension:
                schedule.grid.append(s)

        # if grid is empty, set it to 1
        if schedule.grid == []:
            schedule.grid = [1]

        # 32 threads per block unless contiguous dimension too small
        threads_per_block = (
            shape[contiguous_dimension] if (shape[contiguous_dimension] < warp_size) == True else warp_size
        )
        schedule.block = [threads_per_block]

        stride = warp_size * num_loaded_elements if schedule.vectorize else warp_size
        # 1 thread block sums up the shape[contiguous_dimension] elements with a stride
        schedule.sequential.append([0, shape[contiguous_dimension], stride])

        # check if we have 1D reduction
        if len(schedule.in_shape) == 1 and schedule.out_shape == [1]:
            schedule.one_d_reduction = True
            # increase schedule.grid to appropriate value --> each block sums up 1024 values
            schedule.grid = [symbolic.int_ceil(schedule.in_shape[0], 1024)]
        elif (
            not schedule.multi_axes
            and facts is not None
            and symbolic.is_small_extent(sympy.Mul(*(sympy.sympify(g) for g in schedule.grid)), facts)
            and not symbolic.is_small_extent(sympy.sympify(shape[contiguous_dimension]), facts)
        ):
            # Too few output elements for one warp per output to fill the device (e.g. a SMALL block
            # count reducing a wide inner slab): split the contiguous axis across blocks, like 1-D.
            schedule.split_contiguous = True
            schedule.additional_grid = [sympy.Min(2048, symbolic.int_ceil(shape[contiguous_dimension], 1024))]

    else:
        # we are reducing a non-contiguous dimension

        # Each block computes warp_size output values, with 512 // warp_size threads per output value
        schedule.grid = shape[: axes[0]]  # add all leading dimensions into the grid
        grid_dim = symbolic.int_ceil(shape[contiguous_dimension], warp_size)
        schedule.grid.append(grid_dim)

        schedule.block = [512 // warp_size, warp_size]

        schedule.shared_mem_size = warp_size  # one shared memory location per output value
        schedule.sequential = [shape[axes[0]]]  # the schedule.block[0] threads sum up the whole axis

        if use_mini_warps and (shape[contiguous_dimension] <= 16) == True:
            # we turn on mini_warps
            schedule.mini_warps = True
            schedule.num_mini_warps = symbolic.py_floor(warp_size, shape[contiguous_dimension])
            # we now use 16 * schedule.num_mini_warps threads to compute 1 output element
            schedule.block = [16, shape[contiguous_dimension]]
            schedule.shared_mem_size = shape[contiguous_dimension]

    # basic validity checks for computed schedule
    num_threads = 1
    for t in schedule.block:
        num_threads *= t
    if (num_threads > 1024) == True:
        # too many threads per block
        schedule.error = "Schedule is invalid (more than 1024 threads per block)."
    whole_grid = schedule.additional_grid + schedule.grid
    last_grid_dim = 1
    for b in whole_grid[:-2]:
        last_grid_dim *= b
    if (
        (whole_grid[-1] > 2147483647) == True
        or (len(whole_grid) > 1 and whole_grid[-2] > 65535) == True
        or (last_grid_dim > 65535) == True
    ):
        # grid dimension must not exceed 2147483647, resp . 65535
        schedule.error = "Schedule is invalid (some grid dimension too large)."

    return schedule
