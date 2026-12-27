# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The FFT / IFFT library node against numpy, through every implementation that can run here.

``pure`` is the separable DFT; ``FFTW3`` (CPU) and ``cuFFT`` / ``hipFFT`` (GPU) wrap the vendor transform in a
staging copy, the cached plan and the ``norm`` scale.
"""

import ctypes
import gc
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.codegen.common import get_gpu_backend
from dace.libraries.blas.environments import intel_mkl
from dace.libraries.fft import environments as fft_environments
from dace.libraries.fft.algorithms import dft
from dace.libraries.fft.environments import fftw3
from dace.libraries.fft.nodes import FFT, IFFT
from dace.libraries.fft.nodes.fft import FFTTransform, GPUFFTLayout, cufft_call, fftw3_call, gpu_fft_layout
from dace.transformation.auto import auto_optimize
from dace.transformation.passes.finalize.finalize import canonicalize_set_fast_implementations

N = dace.symbol("N")

CPU_IMPLEMENTATIONS = ["pure", pytest.param("FFTW3", marks=pytest.mark.fftw)]

#: Shapes with a zero extent, and their axes: a transformed extent, a batch, and a looped batch.
EMPTY_CPU_TRANSFORMS = (((0,), None), ((0, 3), [0]), ((4, 0), [0]), ((0, 3, 4), [2]))


def gpu_implementation() -> str:
    """The vendor FFT of this build's GPU backend."""
    return "hipFFT" if get_gpu_backend() == "hip" else "cuFFT"


def compile_with(program, implementation: str, gpu: bool = False) -> dace.SDFG:
    """``program`` as an SDFG whose every FFT / IFFT node takes ``implementation``."""
    sdfg = program.to_sdfg(simplify=True)
    # One build folder per implementation: parallel workers compiling one name race on it
    sdfg.name = f"{sdfg.name}_{implementation}"
    if gpu:
        sdfg.apply_gpu_transformations()
    nodes = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, (FFT, IFFT))]
    assert nodes, "the program lost its FFT library nodes"
    for node in nodes:
        node.implementation = implementation
    return sdfg


@dace.program
def poisson_round_trip(x: dace.float64[N, N, N]):
    """A real ``fftn``, a scale and a normalized ``ifftn``."""
    return np.fft.ifftn(4.0 * np.fft.fftn(x))


@dace.program
def fft_1d_round_trip(x: dace.complex128[N], y: dace.complex128[N], z: dace.complex128[N]):
    """fft_1d: the forward transform and the round trip back, which must recover ``x``."""
    y[:] = np.fft.fft(x)
    z[:] = np.fft.ifft(y)


def rng_complex(shape, dtype=np.complex128) -> np.ndarray:
    rng = np.random.default_rng(sum(shape))
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)


def check_poisson_round_trip(implementation: str, gpu: bool = False):
    x = np.random.default_rng(1).standard_normal((12, 12, 12))
    got = compile_with(poisson_round_trip, implementation, gpu)(x=x.copy(), N=12)
    np.testing.assert_allclose(got.real, np.fft.ifftn(4.0 * np.fft.fftn(x)).real, rtol=1e-12, atol=1e-12)


def check_fft_1d_round_trip(implementation: str, gpu: bool = False):
    x = rng_complex((1000,))
    y, z = np.zeros_like(x), np.zeros_like(x)
    compile_with(fft_1d_round_trip, implementation, gpu)(x=x.copy(), y=y, z=z, N=1000)
    np.testing.assert_allclose(y, np.fft.fft(x), rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(z, x, rtol=1e-12, atol=1e-12)


def forward_and_inverse(axes, norm):
    """``fftn`` and ``ifftn`` of a rank-3 array over ``axes`` under ``norm``, as one program."""

    @dace.program
    def transforms_forward_and_inverse(x: dace.complex128[6, 10, 8]):
        return np.fft.fftn(x, axes=axes, norm=norm), np.fft.ifftn(x, axes=axes, norm=norm)

    return transforms_forward_and_inverse


def check_norms_and_axes(implementation: str, axes, gpu: bool = False):
    """``fftn`` / ``ifftn`` over ``axes`` of a rank-3 array under each of numpy's three norms."""
    for norm in ("backward", "ortho", "forward"):
        x = rng_complex((6, 10, 8))
        program = forward_and_inverse(axes, norm)
        sdfg = compile_with(program, implementation, gpu)
        sdfg.name = f"{sdfg.name}_{'_'.join(map(str, axes or ()))}_{norm}"
        forward, inverse = sdfg(x=x.copy())
        np.testing.assert_allclose(forward, np.fft.fftn(x, axes=axes, norm=norm), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(inverse, np.fft.ifftn(x, axes=axes, norm=norm), rtol=1e-12, atol=1e-12)


def check_single_precision(implementation: str, gpu: bool = False):
    """complex64 stays complex64 through the transform and its normalisation."""

    @dace.program
    def transforms_check_single_precision(x: dace.complex64[N]):
        return np.fft.fft(x), np.fft.ifft(x)

    x = rng_complex((256,), np.complex64)
    forward, inverse = compile_with(transforms_check_single_precision, implementation, gpu)(x=x.copy(), N=256)
    assert forward.dtype == np.complex64 and inverse.dtype == np.complex64
    np.testing.assert_allclose(forward, np.fft.fft(x), rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(inverse, np.fft.ifft(x), rtol=1e-4, atol=1e-5)


def check_leading_axis(implementation: str, gpu: bool = False):
    """``fft(x, axis=0)`` of a matrix: each transform steps by the row length, the batch by one."""

    @dace.program
    def transform_check_leading_axis(x: dace.complex128[16, 12]):
        return np.fft.fft(x, axis=0)

    x = rng_complex((16, 12))
    got = compile_with(transform_check_leading_axis, implementation, gpu)(x=x.copy())
    np.testing.assert_allclose(got, np.fft.fft(x, axis=0), rtol=1e-12, atol=1e-12)


def check_in_place(implementation: str, gpu: bool = False):
    """``x[:] = fft(x)`` overwrites the operand it reads."""

    @dace.program
    def transform_check_in_place(x: dace.complex128[N]):
        x[:] = np.fft.fft(x)

    x = rng_complex((300,))
    want = np.fft.fft(x)
    compile_with(transform_check_in_place, implementation, gpu)(x=x, N=300)
    np.testing.assert_allclose(x, want, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("implementation", CPU_IMPLEMENTATIONS)
def test_cpu_poisson_round_trip_of_a_real_grid(implementation):
    check_poisson_round_trip(implementation)


@pytest.mark.parametrize("implementation", CPU_IMPLEMENTATIONS)
def test_cpu_1d_round_trip_over_a_symbolic_extent(implementation):
    check_fft_1d_round_trip(implementation)


@pytest.mark.parametrize("axes", [None, (1, 2), (0, 2), (2, 0)])
@pytest.mark.parametrize("implementation", CPU_IMPLEMENTATIONS)
def test_cpu_norms_over_every_axis_set(implementation, axes):
    check_norms_and_axes(implementation, axes)


@pytest.mark.parametrize("implementation", CPU_IMPLEMENTATIONS)
def test_cpu_single_precision(implementation):
    check_single_precision(implementation)


@pytest.mark.parametrize("implementation", CPU_IMPLEMENTATIONS)
def test_cpu_in_place(implementation):
    check_in_place(implementation)


@dace.program
def repeated_axis_transform(x: dace.complex128[8, 6]):
    return np.fft.fftn(x, axes=(1, 1))


@pytest.mark.fftw
def test_fftw3_refuses_a_repeated_axis():
    """numpy transforms a repeated axis twice; one FFTW plan cannot, so the expansion raises."""
    sdfg = compile_with(repeated_axis_transform, "FFTW3")
    with pytest.raises(NotImplementedError, match="FFTW3 cannot transform axes"):
        sdfg.expand_library_nodes()


def test_pure_transforms_a_repeated_axis():
    x = rng_complex((8, 6))
    sdfg = compile_with(repeated_axis_transform, "pure")
    np.testing.assert_allclose(sdfg(x=x.copy()), np.fft.fftn(x, axes=(1, 1)), rtol=1e-12, atol=1e-12)


@pytest.mark.gpu
def test_gpu_poisson_round_trip_of_a_real_grid():
    check_poisson_round_trip(gpu_implementation(), gpu=True)


@pytest.mark.gpu
def test_gpu_1d_round_trip_over_a_symbolic_extent():
    check_fft_1d_round_trip(gpu_implementation(), gpu=True)


@pytest.mark.gpu
@pytest.mark.parametrize("axes", [None, (1, 2), (0, 1), (2,)])
def test_gpu_norms_over_every_batched_axis_block(axes):
    check_norms_and_axes(gpu_implementation(), axes, gpu=True)


@pytest.mark.gpu
def test_gpu_single_precision():
    check_single_precision(gpu_implementation(), gpu=True)


@pytest.mark.gpu
def test_gpu_leading_axis():
    check_leading_axis(gpu_implementation(), gpu=True)


@pytest.mark.gpu
def test_gpu_in_place():
    check_in_place(gpu_implementation(), gpu=True)


@dace.program
def middle_axis_transform(x: dace.complex128[4, 6, 8]):
    return np.fft.fft(x, axis=1)


@pytest.mark.gpu
def test_gpu_fft_refuses_a_middle_axis():
    """A middle axis leaves two batch strides, which no ``MakePlanMany`` layout expresses."""
    sdfg = compile_with(middle_axis_transform, gpu_implementation(), gpu=True)
    with pytest.raises(NotImplementedError, match="cannot transform axes"):
        sdfg.expand_library_nodes()


def test_pure_transforms_a_middle_axis():
    x = rng_complex((4, 6, 8))
    sdfg = compile_with(middle_axis_transform, "pure")
    np.testing.assert_allclose(sdfg(x=x.copy()), np.fft.fft(x, axis=1), rtol=1e-12, atol=1e-12)


def strided_array(shape, strides, storage=dtypes.StorageType.GPU_Global) -> dace.data.Array:
    """A complex128 descriptor of ``shape`` with explicit ``strides``."""
    return dace.data.Array(dace.complex128, shape, storage=storage, strides=strides)


#: (4, 5, 6, 3) laid out column-major, and as cegterg's ``psic.reshape(n1, n2, n3, m, order='F')``
#: of a C-order ``(n1*n2*n3, m)`` array: the transformed axes column-major, the batch innermost.
FORTRAN = [1, 4, 20, 120]
BATCH_INNERMOST = [3, 12, 60, 1]
C_ORDER = [90, 18, 3, 1]


def test_a_gpu_fft_plans_each_side_s_own_dense_block():
    """One plan reads and writes every layout whose transformed axes form one dense block.

    cegterg's ``ifftn`` over axes (0, 1, 2) reads a batch-innermost view and writes a Fortran-order
    result. Both were refused, and the separable DFT that ran instead had host maps over device
    memory, which failed validation.
    """
    shape = [4, 5, 6, 3]
    fortran, innermost = strided_array(shape, FORTRAN), strided_array(shape, BATCH_INNERMOST)
    c_order = strided_array(shape, C_ORDER)

    def layout(src, out):
        return gpu_fft_layout(FFTTransform(src, out, [0, 1, 2], inverse=False, half_spectrum=False))

    assert layout(fortran, fortran) == GPUFFTLayout([6, 5, 4], [6, 5, 4], 1, 120, [6, 5, 4], 1, 120, 3)
    assert layout(innermost, fortran) == GPUFFTLayout([6, 5, 4], [6, 5, 4], 3, 1, [6, 5, 4], 1, 120, 3)
    assert layout(c_order, c_order) == GPUFFTLayout([4, 5, 6], [4, 5, 6], 3, 1, [4, 5, 6], 3, 1, 3)
    # The two sides order the transformed axes oppositely: no shared plan, so the source is staged.
    assert layout(fortran, c_order) is None


def test_a_half_spectrum_gpu_fft_embeds_each_side_s_own_extents():
    """``rfftn`` over a C-order (8, 6) grid: the plan lengths are the real extents, the complex side's embed keeps
    the halved last axis, and both sides step their batch by their own block size."""
    real = dace.data.Array(dace.float64, [2, 8, 6], storage=dtypes.StorageType.GPU_Global)
    spectrum = strided_array([2, 8, 4], [32, 4, 1])
    got = gpu_fft_layout(FFTTransform(real, spectrum, [1, 2], inverse=False, half_spectrum=True))
    assert got == GPUFFTLayout([8, 6], [8, 6], 1, 48, [8, 4], 1, 32, 2)


def test_a_gpu_fft_plans_a_stride_canonicalization_spelled_as_an_integer_power():
    """Canonicalization respells the packed stride ``N**2`` as ``ipow(N, 2)``, which SymPy never relates to the
    ``N * N`` the extents multiply out to: ls3df_scf's C-order ``(N, N, N)`` grid read as padded and fell back."""
    grid = strided_array([N, N, N], [dace.symbolic.ipow(N, 2), N, 1])
    got = gpu_fft_layout(FFTTransform(grid, grid, [0, 1, 2], inverse=False, half_spectrum=False))
    assert (got.lengths, got.in_stride, got.out_stride, got.batch) == ([N, N, N], 1, 1, 1)
    assert dace.symbolic.simplify(got.in_distance - N**3) == 0 and dace.symbolic.simplify(got.out_distance - N**3) == 0


def run_strided_fftn(name: str, src_strides, out_strides):
    """``fftn`` over axes (0, 1, 2) of a (4, 5, 6, 3) operand, each side in its own layout, on the GPU."""
    shape = (4, 5, 6, 3)
    sdfg = dace.SDFG(name)
    # Device buffers in the host arrays' own layouts, so both transfers are plain copies.
    for name, strides in (("x", src_strides), ("y", out_strides)):
        sdfg.add_datadesc(name, strided_array(shape, strides, dtypes.StorageType.Default))
        device = strided_array(shape, strides)
        device.transient = True
        sdfg.add_datadesc(f"g{name}", device)
    state = sdfg.add_state()
    node = FFT("fft", axes=[0, 1, 2])
    node.implementation = gpu_implementation()
    gx, gy = state.add_access("gx"), state.add_access("gy")
    state.add_nedge(state.add_read("x"), gx, dace.Memlet.from_array("x", sdfg.arrays["x"]))
    state.add_edge(gx, None, node, "_inp", dace.Memlet.from_array("gx", sdfg.arrays["gx"]))
    state.add_edge(node, "_out", gy, None, dace.Memlet.from_array("gy", sdfg.arrays["gy"]))
    state.add_nedge(gy, state.add_write("y"), dace.Memlet.from_array("gy", sdfg.arrays["gy"]))
    itemsize = np.dtype(np.complex128).itemsize
    buffer = rng_complex((4 * 5 * 6 * 3,))
    x = np.lib.stride_tricks.as_strided(buffer, shape, [s * itemsize for s in src_strides])
    y_buffer = np.zeros(4 * 5 * 6 * 3, dtype=np.complex128)
    y = np.lib.stride_tricks.as_strided(y_buffer, shape, [s * itemsize for s in out_strides])
    # The operands ARE strided views; that layout is the point of the case.
    with dace.config.set_temporary("compiler", "allow_view_arguments", value=True):
        sdfg(x=x, y=y)
    np.testing.assert_allclose(y, np.fft.fftn(x, axes=(0, 1, 2)), rtol=1e-12, atol=1e-10)


@pytest.mark.gpu
def test_gpu_batch_innermost_view_into_a_fortran_result_takes_one_plan():
    """cegterg's layout pair end to end: the vendor plan, no fallback, numpy's numbers."""
    run_strided_fftn("batch_innermost_into_fortran_fftn", BATCH_INNERMOST, FORTRAN)


@pytest.mark.gpu
def test_gpu_oppositely_ordered_sides_stage_the_source():
    """No shared plan: the source is copied into the output's layout on the device, then planned."""
    run_strided_fftn("fortran_into_c_order_fftn", FORTRAN, C_ORDER)


@pytest.mark.gpu
def test_gpu_fft_over_an_empty_batch_is_a_no_op():
    """A batch that is empty at run time transforms nothing, as numpy returns an empty array.

    The vendor planner raises SIGFPE on a zero batch; cegterg's canon GPU run died there once no
    unconverged vector was left (``__sym_notcnv_iter == 0``).
    """
    batch = dace.symbol("batch")
    shape = (4, 5, 6, batch)
    sdfg = dace.SDFG("empty_batch_fftn")
    for name in ("x", "y"):
        sdfg.add_array(name, shape, dace.complex128, strides=FORTRAN)
        sdfg.add_array(
            f"g{name}", shape, dace.complex128, strides=FORTRAN, storage=dtypes.StorageType.GPU_Global, transient=True
        )
    state = sdfg.add_state()
    node = FFT("fft", axes=[0, 1, 2])
    node.implementation = gpu_implementation()
    gx, gy = state.add_access("gx"), state.add_access("gy")
    state.add_nedge(state.add_read("x"), gx, dace.Memlet.from_array("x", sdfg.arrays["x"]))
    state.add_edge(gx, None, node, "_inp", dace.Memlet.from_array("gx", sdfg.arrays["gx"]))
    state.add_edge(node, "_out", gy, None, dace.Memlet.from_array("gy", sdfg.arrays["gy"]))
    state.add_nedge(gy, state.add_write("y"), dace.Memlet.from_array("gy", sdfg.arrays["gy"]))
    compiled = sdfg.compile()
    for extent in (3, 0):
        x = np.asfortranarray(rng_complex((4, 5, 6, extent)))
        y = np.zeros_like(x, order="F")
        compiled(x=x, y=y, batch=extent)
        np.testing.assert_allclose(y, np.fft.fftn(x, axes=(0, 1, 2)), rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("implementation", [*CPU_IMPLEMENTATIONS, pytest.param("MKL", marks=pytest.mark.mkl)])
@pytest.mark.parametrize("shape,axes", EMPTY_CPU_TRANSFORMS)
def test_cpu_fft_over_an_empty_transform_is_a_no_op(implementation, shape, axes):
    """An extent that is empty at run time transforms nothing, as numpy returns an empty array.

    FFTW plans no zero-length axis and MKL's interface no empty batch either, which threw through the C ABI.
    """
    extents = [dace.symbol(f"E{d}", dace.int64) for d in range(len(shape))]
    label = "x".join(str(extent) for extent in shape)
    sdfg = dace.SDFG(f"empty_cpu_fft_{label}_{implementation}")
    state = sdfg.add_state()
    sdfg.add_array("x", extents, dace.complex128)
    sdfg.add_array("y", extents, dace.complex128)
    node = FFT("fft", axes=axes)
    node.implementation = implementation
    state.add_node(node)
    state.add_edge(state.add_read("x"), None, node, "_inp", dace.Memlet.from_array("x", sdfg.arrays["x"]))
    state.add_edge(node, "_out", state.add_write("y"), None, dace.Memlet.from_array("y", sdfg.arrays["y"]))

    x = np.zeros(shape, dtype=np.complex128)
    y = np.zeros(shape, dtype=np.complex128)
    sdfg(x=x, y=y, **{f"E{d}": extent for d, extent in enumerate(shape)})

    assert y.size == 0


@pytest.mark.parametrize("implementation", ("FFTW3", "MKL"))
def test_a_gpu_program_declares_the_cpu_vendor_plans_of_its_state_struct(implementation):
    """The GPU file carries the whole state struct, so it needs the header of the plan caches a host FFT adds."""
    sdfg = dace.SDFG(f"mixed_gpu_{implementation}")
    state = sdfg.add_state()
    sdfg.add_array("x", [8], dace.complex128)
    sdfg.add_array("y", [8], dace.complex128)
    node = FFT("fft")
    node.implementation = implementation
    state.add_node(node)
    state.add_edge(state.add_read("x"), None, node, "_inp", dace.Memlet.from_array("x", sdfg.arrays["x"]))
    state.add_edge(node, "_out", state.add_write("y"), None, dace.Memlet.from_array("y", sdfg.arrays["y"]))
    gpu_state = sdfg.add_state_after(state)
    sdfg.add_array("g", [8], dace.float64, storage=dtypes.StorageType.GPU_Global, transient=True)
    gpu_state.add_mapped_tasklet(
        "fill",
        {"i": "0:8"},
        {},
        "o = i",
        {"o": dace.Memlet("g[i]")},
        schedule=dtypes.ScheduleType.GPU_Device,
        external_edges=True,
    )

    with dace.config.temporary_config():
        dace.Config.set("compiler", "cuda", "backend", value="cuda")
        files = sdfg.generate_code()
    gpu_file = next(f for f in files if f.language == "cu")
    assert "fftw3.h" in gpu_file.clean_code
    assert "PlanCache<fftw_plan>" in gpu_file.clean_code


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(32, 48), (8, 12, 16)])
def test_gpu_fftn_over_every_axis(shape):
    """One plan over every axis of a rank 2 or 3 array, the case the vendor's own ``MakePlan{2,3}d`` covers."""

    @dace.program
    def transform_gpu_fftn_over_every_axis(x: dace.complex128[shape]):
        return np.fft.fftn(x)

    x = rng_complex(shape)
    sdfg = compile_with(transform_gpu_fftn_over_every_axis, gpu_implementation(), gpu=True)
    sdfg.name = f"{sdfg.name}_{len(shape)}d"
    got = sdfg(x=x.copy())
    np.testing.assert_allclose(got, np.fft.fftn(x), rtol=1e-12, atol=1e-10)


@pytest.mark.fftw
def test_a_batch_of_two_dense_axes_goes_to_fftw3_as_one_dimension():
    """MKL's FFTW3 symbols, once an MKL program loaded them, plan one batch dimension at most."""

    @dace.program
    def transform_a_batch_of_two_dense_axes(x: dace.complex128[4, 6, 8]):
        return np.fft.fft(x, axis=-1)

    sdfg = compile_with(transform_a_batch_of_two_dense_axes, "FFTW3")
    sdfg.expand_library_nodes()
    code = "".join(n.code.as_string for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet))
    assert "fftw_iodim64 __howmany[1] = {{24, 8, 8}};" in code
    x = rng_complex((4, 6, 8))
    np.testing.assert_allclose(sdfg(x=x.copy()), np.fft.fft(x, axis=-1), rtol=1e-12, atol=1e-12)


@pytest.mark.fftw
@pytest.mark.parametrize(
    "shape,axes", [((3, 4, 5, 2), (1, 2, 3)), ((4, 5, 6), (0, 2)), ((4, 5, 6), (-1, -3)), ((3, 4, 5, 2), (0, 1, 2, 3))]
)
@pytest.mark.parametrize("dtype,dace_type", [(np.complex128, dace.complex128), (np.complex64, dace.complex64)])
def test_fftn_and_ifftn_over_any_axes_take_one_fftw3_plan(shape, axes, dtype, dace_type):
    """Any axis set is one ``fftw_plan_guru64_dft``, which steps each transformed and batch axis by the strides."""

    @dace.program
    def transforms_over_any_axes(x: dace_type[tuple(shape)]):
        return np.fft.fftn(x, axes=axes), np.fft.ifftn(x, axes=axes, norm="forward")

    sdfg = compile_with(transforms_over_any_axes, "FFTW3")
    sdfg.name = f"fftn_axes_{'_'.join(str(a % len(shape)) for a in axes)}_of_{len(shape)}d_{dtype.__name__}"
    x = rng_complex(shape, dtype)
    forward, inverse = sdfg(x=x.copy())
    tolerance = 1e-4 if dtype == np.complex64 else 1e-12
    np.testing.assert_allclose(forward, np.fft.fftn(x, axes=axes), rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(inverse, np.fft.ifftn(x, axes=axes, norm="forward"), rtol=tolerance, atol=tolerance)


def test_a_threaded_planner_is_detected_per_precision():
    """``FFTW_ROOT``'s OpenMP planner of one precision threads that precision only."""
    previous = os.environ.get("FFTW_ROOT")
    with tempfile.TemporaryDirectory() as root:
        os.mkdir(os.path.join(root, "lib"))
        for lib in ("libfftw3.so", "libfftw3_omp.so", "libfftw3f.so"):
            open(os.path.join(root, "lib", lib), "w").close()
        os.environ["FFTW_ROOT"] = root
        try:
            assert fftw3.FFTW3.is_installed()
            assert fftw3.FFTW3.cmake_includes() == [os.path.join(root, "include")]
            assert fftw3.threaded(double=True) and not fftw3.threaded(double=False)
        finally:
            if previous is None:
                del os.environ["FFTW_ROOT"]
            else:
                os.environ["FFTW_ROOT"] = previous


@pytest.mark.parametrize("threaded", [True, False])
def test_a_threaded_fftw_plans_for_the_team(threaded):
    desc = dace.data.Array(dace.complex128, [64])
    code = fftw3_call(FFTTransform(desc, desc, [0], inverse=False, half_spectrum=False), threaded).code.as_string
    assert ("fftw_plan_with_nthreads(__threads)" in code) == threaded


def test_a_cpf_unit_plans_threaded_whatever_the_install_carries(monkeypatch):
    """A CPF unit is built elsewhere and its caller links ``libfftw3_omp``: this machine's install is not asked."""
    from dace import cpf_lowering

    monkeypatch.setattr(fftw3, "threaded", lambda double: False)
    desc = dace.data.Array(dace.complex128, [64])
    with cpf_lowering.dialect_scope(cpf_lowering.Dialect.STANDALONE):
        code = fftw3_call(FFTTransform(desc, desc, [0], inverse=False, half_spectrum=False)).code.as_string
    assert "fftw_plan_with_nthreads(__threads)" in code


@pytest.mark.parametrize("batch, threads", [(1, 1), (64, 4), (4096, 128)])
# Reproducer: vexx ran 2048-point transforms on all 128 threads, slower with every thread added
def test_a_threaded_fftw_plans_one_thread_per_share_of_points(batch, threads):
    desc = dace.data.Array(dace.complex128, [batch, 1024])
    code = fftw3_call(FFTTransform(desc, desc, [1], inverse=False, half_spectrum=False), True).code.as_string
    line = next(line for line in code.splitlines() if "const int __threads =" in line)
    # The emitted count, outside a parallel region on a 128-thread team
    program = (
        "#include <stdio.h>\nstatic int omp_in_parallel(void) { return 0; }\n"
        "static int omp_get_max_threads(void) { return 128; }\n"
        f'int main(void) {{ {line} printf("%d", __threads); return 0; }}\n'
    )
    with tempfile.TemporaryDirectory() as tmp:
        source, binary = os.path.join(tmp, "threads.c"), os.path.join(tmp, "threads")
        with open(source, "w") as file:
            file.write(program)
        subprocess.run([os.environ.get("CC", "cc"), source, "-o", binary], check=True)
        assert int(subprocess.run([binary], check=True, capture_output=True, text=True).stdout) == threads


@pytest.mark.fftw
# Reproducer: planner segfault after a program unloaded libfftw3_omp, FFTW3 expansion without the pin (ault 924609)
def test_a_program_plans_after_a_threaded_one_was_unloaded():
    """Unloading a program unmapped ``libfftw3_omp`` while ``libfftw3`` stayed loaded with the threaded solvers its
    ``init_threads`` registered, and the next plan of any program segfaulted in the planner."""
    if not fftw3.threaded(True):
        pytest.skip("no threaded FFTW planner")
    core = next(lib for lib in fftw3.libraries() if os.path.basename(lib).startswith("libfftw3."))
    holder = ctypes.CDLL(core)
    for n in (30, 31):

        @dace.program
        def transform(x: dace.complex128[n]):
            return np.fft.fft(x)

        sdfg = compile_with(transform, "FFTW3")
        sdfg.name = f"fft_after_unload_{n}"
        x = rng_complex((n,))
        np.testing.assert_allclose(sdfg(x=x.copy()), np.fft.fft(x), rtol=1e-12, atol=1e-12)
        del sdfg
        gc.collect()
    del holder


@pytest.mark.fftw
# Reproducer: plans destroyed after another program's fftw_cleanup_threads segfaulted, FFTW3 expansion (CI 45716859888)
def test_a_loaded_program_keeps_planning_after_a_threaded_one_was_unloaded():
    """Unloading one threaded program leaves the planner to the others: one still loaded runs and destroys its cached
    plan, and a new program plans a new length."""
    if not fftw3.threaded(True):
        pytest.skip("no threaded FFTW planner")
    # glibc's MALLOC_PERTURB_ overwrites freed memory, so a plan FFTW already freed crashes on every run, not only
    # sometimes; FFTW plans for a team of four, as on a CI runner
    env = dict(os.environ, MALLOC_PERTURB_="165", OMP_NUM_THREADS="4")
    code = f"import runpy; runpy.run_path({__file__!r}, run_name='fft_vendor_test')['plan_after_a_threaded_program_unloaded']()"
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def plan_after_a_threaded_program_unloaded():
    """The body of ``test_a_loaded_program_keeps_planning_after_a_threaded_one_was_unloaded``, run in a fresh
    process."""
    compiled = {}
    for n in (40, 41):

        @dace.program
        def transform(x: dace.complex128[n]):
            return np.fft.fft(x)

        sdfg = compile_with(transform, "FFTW3")
        sdfg.name = f"fft_kept_loaded_{n}"
        compiled[n] = sdfg.compile()
        x = rng_complex((n,))
        np.testing.assert_allclose(compiled[n](x=x.copy()), np.fft.fft(x), rtol=1e-12, atol=1e-12)
    del compiled[40]
    gc.collect()
    x = rng_complex((41,))
    np.testing.assert_allclose(compiled[41](x=x.copy()), np.fft.fft(x), rtol=1e-12, atol=1e-12)

    @dace.program
    def other_length(x: dace.complex128[42]):
        return np.fft.fft(x)

    sdfg = compile_with(other_length, "FFTW3")
    sdfg.name = "fft_planned_after_unload_42"
    x = rng_complex((42,))
    np.testing.assert_allclose(sdfg(x=x.copy()), np.fft.fft(x), rtol=1e-12, atol=1e-12)
    # Destroying a plan after another program ran fftw_cleanup_threads segfaulted
    del compiled[41]
    gc.collect()


@pytest.mark.fftw
# Reproducer: FFTW3 planned the whole array of a subset memlet and wrote past the output, cropped ifft (ault 924717)
def test_fftw3_transforms_a_subset_of_its_input():
    """Simplify hands the node ``x[0:6, 0:5]`` of a 6 x 8 array: the plan takes the subset's length and strides."""

    @dace.program
    def cropped_inverse(x: dace.complex128[6, 8]):
        return np.fft.ifft(x, n=5)

    sdfg = compile_with(cropped_inverse, "FFTW3")
    sdfg.name = "fft_cropped_subset_FFTW3"
    x = rng_complex((6, 8))
    np.testing.assert_allclose(sdfg(x=x.copy()), np.fft.ifft(x, n=5), rtol=1e-12, atol=1e-12)


def test_an_fftw3_plan_is_cached_by_the_library():
    """The plan comes from the program state's FFTW3 plan cache, keyed by layout, aliasing, threads and alignment;
    the tasklet holds none."""
    desc = dace.data.Array(dace.complex128, [64])
    tasklet = fftw3_call(FFTTransform(desc, desc, [0], inverse=False, half_spectrum=False))
    assert not tasklet.state_fields and not tasklet.code_init.as_string and not tasklet.code_exit.as_string
    code = tasklet.code.as_string
    assert "__state->fftw_plans.Get(" in code and "fftw_destroy_plan" in code
    assert "dace::fft::PlanCache<fftw_plan> fftw_plans;" in fft_environments.FFTW3.state_fields
    assert code.count("fftw_plan_guru64_dft(") == 1


@pytest.mark.fftw
def test_fftw3_transforms_inside_a_parallel_map_match_numpy():
    """Every thread of a parallel map runs the one tasklet: the cached plan is shared, and only planning is
    serialized."""

    @dace.program
    def transforms_inside_a_parallel_map(x: dace.complex128[8, 64], y: dace.complex128[8, 64]):
        for i in dace.map[0:8]:
            y[i] = np.fft.fft(x[i])

    x = rng_complex((8, 64))
    y = np.zeros_like(x)
    sdfg = compile_with(transforms_inside_a_parallel_map, "FFTW3")
    sdfg(x=x.copy(), y=y)
    np.testing.assert_allclose(y, np.fft.fft(x, axis=-1), rtol=1e-12, atol=1e-10)


@pytest.mark.fftw
def test_fftw3_reuses_its_plan_across_calls_and_replans_for_new_extents():
    """One compiled program called three times, the third with other extents: the key mismatch replans."""

    @dace.program
    def transform_reuses_its_plan(x: dace.complex128[N]):
        return np.fft.fft(x)

    compiled = compile_with(transform_reuses_its_plan, "FFTW3").compile()
    for length in (64, 64, 48):
        x = rng_complex((length,))
        np.testing.assert_allclose(compiled(x=x.copy(), N=length), np.fft.fft(x), rtol=1e-12, atol=1e-10)


def expansion_tasklets(program, implementation: str) -> list[str]:
    """The tasklet labels of the nested SDFG each FFT / IFFT node of ``program`` expands to, in state order."""
    sdfg = compile_with(program, implementation)
    sdfg.expand_library_nodes(recursive=False)
    nested = next(node.sdfg for node, parent in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.NestedSDFG))
    return [
        node.label
        for state in nested.bfs_nodes(nested.start_block)
        for node in state.nodes()
        if isinstance(node, dace.nodes.Tasklet)
    ]


@pytest.mark.fftw
def test_the_normalization_folds_into_the_staging_copy():
    """A real input is staged into the complex type anyway; the ``1/N`` of ``ifft`` scales that copy rather than
    adding a pass over the output. A complex input has no staging copy, so it keeps the separate pass."""

    @dace.program
    def inverse_of_a_real_input(x: dace.float64[N]):
        return np.fft.ifft(x)

    @dace.program
    def inverse_of_a_complex_input(x: dace.complex128[N]):
        return np.fft.ifft(x)

    assert expansion_tasklets(inverse_of_a_real_input, "FFTW3") == ["stage", "fftw3_ifft"]
    assert expansion_tasklets(inverse_of_a_complex_input, "FFTW3") == ["fftw3_ifft", "normalize"]
    x = np.random.default_rng(3).standard_normal(40)
    got = compile_with(inverse_of_a_real_input, "FFTW3")(x=x.copy(), N=40)
    np.testing.assert_allclose(got, np.fft.ifft(x), rtol=1e-12, atol=1e-12)


def test_a_unit_factor_adds_no_normalization_pass():
    """The default ``factor`` of a node built through the API is ``1.0``: the transform's output is not scaled."""
    sdfg = dace.SDFG("fft_default_factor")
    state = sdfg.add_state()
    sdfg.add_array("x", [64], dace.complex128)
    sdfg.add_array("y", [64], dace.complex128)
    node = FFT("fft")
    node.implementation = "FFTW3"
    state.add_node(node)
    state.add_edge(state.add_read("x"), None, node, "_inp", dace.Memlet("x[0:64]"))
    state.add_edge(node, "_out", state.add_write("y"), None, dace.Memlet("y[0:64]"))
    sdfg.expand_library_nodes(recursive=False)
    nested = next(n.sdfg for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG))
    labels = [n.label for st in nested.states() for n in st.nodes() if isinstance(n, dace.nodes.Tasklet)]
    assert labels == ["fftw3_fft"]


def test_a_gpu_plan_is_cached_per_stream():
    """A plan's work area serves one transform at a time, so two streams never share a plan."""
    desc = dace.data.Array(dace.complex128, [64], storage=dtypes.StorageType.GPU_Global)
    code = cufft_call(FFTTransform(desc, desc, [0], inverse=False, half_spectrum=False)).code.as_string
    key = next(line for line in code.splitlines() if "__key[" in line and "=" in line)
    assert "__dace_current_stream" in key


def test_hipfft_is_the_cufft_code_renamed():
    """The hipFFT expansion emits hipFFT names only; the inverse direction is HIPFFT_BACKWARD."""
    sdfg = dace.SDFG("hipfft_rename")
    sdfg.add_array("x", [64], dace.complex128, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("y", [64], dace.complex128, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = IFFT("ifft")
    node.implementation = "hipFFT"
    state.add_node(node)
    state.add_edge(state.add_read("x"), None, node, "_inp", dace.Memlet("x[0:64]"))
    state.add_edge(node, "_out", state.add_write("y"), None, dace.Memlet("y[0:64]"))
    sdfg.expand_library_nodes(recursive=False)
    code = "\n".join(n.code.as_string for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet))
    assert "hipfftXtExec(" in code and "HIPFFT_BACKWARD" in code
    assert "cufft" not in code.lower()


@pytest.mark.fftw
def test_set_fast_implementations_lowers_fft_to_the_cpu_vendor():
    """The CPU vendor FFT, not the O(N^2) DFT: MKL's FFTW3 interface where MKL is installed, else FFTW3."""
    sdfg = fft_1d_round_trip.to_sdfg(simplify=True)
    auto_optimize.set_fast_implementations(sdfg, dtypes.DeviceType.CPU)
    expected = "MKL" if intel_mkl.IntelMKL.is_installed() else "FFTW3"
    nodes = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, (FFT, IFFT))]
    assert [n.implementation for n in nodes] == [expected, expected]
    sdfg.expand_library_nodes()
    code = "".join(t.code.as_string for t, parent in sdfg.all_nodes_recursive() if isinstance(t, dace.nodes.Tasklet))
    assert "fftw_execute_dft(" in code


@pytest.mark.fftw
def test_canonicalize_lowers_a_host_fft_to_fftw3():
    """The canonicalize finalize picks the vendor transform over the O(N^2) ``pure`` DFT."""
    sdfg = poisson_round_trip.to_sdfg(simplify=True)
    canonicalize_set_fast_implementations(sdfg, dtypes.DeviceType.CPU)
    picked = {n.implementation for n, parent in sdfg.all_nodes_recursive() if isinstance(n, (FFT, IFFT))}
    assert picked == {"FFTW3"}, picked


@pytest.mark.parametrize("backend, vendor", [("cuda", "cuFFT"), ("hip", "hipFFT")])
def test_canonicalize_lowers_a_host_gpu_fft_to_the_backend_vendor(monkeypatch, backend, vendor):
    """On the GPU the canonicalize finalize picks the backend's vendor transform through the shared dialect."""
    monkeypatch.setattr("dace.codegen.common.get_gpu_backend", lambda: backend)
    sdfg = poisson_round_trip.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations()
    canonicalize_set_fast_implementations(sdfg, dtypes.DeviceType.GPU)
    picked = {n.implementation for n, parent in sdfg.all_nodes_recursive() if isinstance(n, (FFT, IFFT))}
    assert picked == {vendor}, picked


@pytest.mark.fftw
# Reproducer: the FFTW3 wrapper's normalize map stayed Default, so after the CPU parallel axes were decided the
# 1/N scale of QE vexx's batched inverse FFT ran on one thread (vexx_k CPF render, z6c)
def test_fftw3_normalize_of_a_large_transform_takes_the_threads():
    sdfg = compile_with(fft_1d_round_trip, "FFTW3")
    sdfg.expand_library_nodes(recursive=True)
    scales = [
        node.map.schedule
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and "normalize" in node.map.label
    ]
    assert scales == [dtypes.ScheduleType.CPU_Multicore], scales
    check_fft_1d_round_trip("FFTW3")


def test_the_gpu_fast_library_list_names_the_vendor_fft():
    """cuFFT ships with CUDA and hipFFT with the ROCm packages that ship rocBLAS: each is listed on its backend."""
    lists = {}
    for backend in ("cuda", "hip"):
        with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
            lists[backend] = auto_optimize.find_fast_library(dtypes.DeviceType.GPU)
    assert "cuFFT" in lists["cuda"] and "hipFFT" not in lists["cuda"]
    assert "hipFFT" in lists["hip"] and "cuFFT" not in lists["hip"]


def test_factor_of_a_computed_length_keeps_the_integer_division():
    text = dace.symbolic.symstr(dft.in_floating_point("1 / py_floor(N, 2)"), cpp_mode=True)
    assert "float64(N)" not in text and "float64(" in text


def test_vendor_expansion_types_a_scalar_factor_as_declared():
    sdfg = dace.SDFG("fft_scalar_factor")
    sdfg.add_array("x", [8], dace.complex128)
    sdfg.add_array("y", [8], dace.complex128)
    sdfg.add_scalar("alpha", dace.float64, transient=True)
    state = sdfg.add_state(is_start_block=True)
    node = dace.libraries.fft.nodes.FFT("fft")
    node.factor = "alpha"
    node.implementation = "FFTW3"
    state.add_node(node)
    state.add_edge(state.add_read("x"), None, node, "_inp", dace.Memlet("x"))
    state.add_edge(node, "_out", state.add_write("y"), None, dace.Memlet("y"))

    sdfg.expand_library_nodes(recursive=False)

    (inner,) = [n.sdfg for n in state.nodes() if isinstance(n, dace.nodes.NestedSDFG)]
    assert inner.symbols["alpha"] == dace.float64


# Reproducer (never remove): cuFFT wants the real side aligned as a complex number and threw (status 4) for one that
# starts at an odd element, which aborted the program (tests/library/fft_sparse_operand_boxes_test.py on a GPU)
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("start, copied", [("0", False), ("4", False), ("1", True), ("2*K", False), ("K", True)])
@pytest.mark.parametrize("inverse", [False, True])
def test_the_real_side_of_a_gpu_transform_is_copied_unless_it_starts_even(
    inverse: bool, start: str, copied: bool, nested: bool
):
    device = dace.StorageType.GPU_Global
    outer = dace.SDFG("real_side_start")
    outer.add_symbol("K", dace.int64)
    outer.add_array("real", [40], dace.float64, storage=device)
    outer.add_array("spectrum", [40], dace.complex128, storage=device)
    names = ("spectrum", "real") if inverse else ("real", "spectrum")
    memlets = {"real": dace.Memlet(f"real[{start}:{start} + 6]"), "spectrum": dace.Memlet("spectrum[0:4]")}
    sdfg, state = outer, outer.add_state()
    if nested:
        # The nest sees the array from its first element on, wherever its parent starts it
        sdfg = dace.SDFG("nest")
        sdfg.add_array("real", [6], dace.float64, storage=device)
        sdfg.add_array("spectrum", [4], dace.complex128, storage=device)
        nest = state.add_nested_sdfg(sdfg, {names[0]: None}, {names[1]: None})
        state.add_edge(state.add_read(names[0]), None, nest, names[0], memlets[names[0]])
        state.add_edge(nest, names[1], state.add_write(names[1]), None, memlets[names[1]])
        memlets = {"real": dace.Memlet("real[0:6]"), "spectrum": dace.Memlet("spectrum[0:4]")}
        state = sdfg.add_state()
    node = (IFFT if inverse else FFT)("transform", half_spectrum=True)
    node.implementation = "cuFFT"
    state.add_edge(state.add_read(names[0]), None, node, "_inp", memlets[names[0]])
    state.add_edge(node, "_out", state.add_write(names[1]), None, memlets[names[1]])
    outer.expand_library_nodes()
    copies = {name for inner in outer.all_sdfgs_recursive() for name in inner.arrays} & {"__staged", "__result"}
    # The inverse always reads a copy: cuFFT overwrites the spectrum
    assert copies == ({"__staged"} if inverse or copied else set()) | ({"__result"} if inverse and copied else set())


if __name__ == "__main__":
    test_cpu_poisson_round_trip_of_a_real_grid("pure")
    test_cpu_poisson_round_trip_of_a_real_grid("FFTW3")
    test_cpu_1d_round_trip_over_a_symbolic_extent("pure")
    test_cpu_1d_round_trip_over_a_symbolic_extent("FFTW3")
    test_cpu_norms_over_every_axis_set("pure", None)
    test_cpu_norms_over_every_axis_set("FFTW3", None)
    test_cpu_norms_over_every_axis_set("pure", (1, 2))
    test_cpu_norms_over_every_axis_set("FFTW3", (1, 2))
    test_cpu_norms_over_every_axis_set("pure", (0, 2))
    test_cpu_norms_over_every_axis_set("FFTW3", (0, 2))
    test_cpu_norms_over_every_axis_set("pure", (2, 0))
    test_cpu_norms_over_every_axis_set("FFTW3", (2, 0))
    test_cpu_single_precision("pure")
    test_cpu_single_precision("FFTW3")
    test_cpu_in_place("pure")
    test_cpu_in_place("FFTW3")
    test_fftw3_refuses_a_repeated_axis()
    test_pure_transforms_a_repeated_axis()
    test_gpu_poisson_round_trip_of_a_real_grid()
    test_gpu_1d_round_trip_over_a_symbolic_extent()
    test_gpu_norms_over_every_batched_axis_block(None)
    test_gpu_norms_over_every_batched_axis_block((1, 2))
    test_gpu_norms_over_every_batched_axis_block((0, 1))
    test_gpu_norms_over_every_batched_axis_block((2,))
    test_gpu_single_precision()
    test_gpu_leading_axis()
    test_gpu_in_place()
    test_gpu_fft_refuses_a_middle_axis()
    test_pure_transforms_a_middle_axis()
    test_a_gpu_fft_plans_each_side_s_own_dense_block()
    test_a_half_spectrum_gpu_fft_embeds_each_side_s_own_extents()
    test_a_gpu_fft_plans_a_stride_canonicalization_spelled_as_an_integer_power()
    test_gpu_batch_innermost_view_into_a_fortran_result_takes_one_plan()
    test_gpu_oppositely_ordered_sides_stage_the_source()
    test_gpu_fft_over_an_empty_batch_is_a_no_op()
    for implementation in ("pure", "FFTW3"):
        for shape, axes in EMPTY_CPU_TRANSFORMS:
            test_cpu_fft_over_an_empty_transform_is_a_no_op(implementation, shape, axes)
    test_a_gpu_program_declares_the_cpu_vendor_plans_of_its_state_struct("FFTW3")
    test_a_gpu_program_declares_the_cpu_vendor_plans_of_its_state_struct("MKL")
    test_gpu_fftn_over_every_axis((32, 48))
    test_gpu_fftn_over_every_axis((8, 12, 16))
    test_a_batch_of_two_dense_axes_goes_to_fftw3_as_one_dimension()
    test_fftn_and_ifftn_over_any_axes_take_one_fftw3_plan((3, 4, 5, 2), (1, 2, 3), np.complex128, dace.complex128)
    test_fftn_and_ifftn_over_any_axes_take_one_fftw3_plan((3, 4, 5, 2), (1, 2, 3), np.complex64, dace.complex64)
    test_fftn_and_ifftn_over_any_axes_take_one_fftw3_plan((4, 5, 6), (0, 2), np.complex128, dace.complex128)
    test_fftn_and_ifftn_over_any_axes_take_one_fftw3_plan((4, 5, 6), (0, 2), np.complex64, dace.complex64)
    test_fftn_and_ifftn_over_any_axes_take_one_fftw3_plan((4, 5, 6), (-1, -3), np.complex128, dace.complex128)
    test_fftn_and_ifftn_over_any_axes_take_one_fftw3_plan((4, 5, 6), (-1, -3), np.complex64, dace.complex64)
    test_fftn_and_ifftn_over_any_axes_take_one_fftw3_plan((3, 4, 5, 2), (0, 1, 2, 3), np.complex128, dace.complex128)
    test_fftn_and_ifftn_over_any_axes_take_one_fftw3_plan((3, 4, 5, 2), (0, 1, 2, 3), np.complex64, dace.complex64)
    test_an_fftw3_plan_is_cached_by_the_library()
    test_fftw3_transforms_inside_a_parallel_map_match_numpy()
    test_fftw3_reuses_its_plan_across_calls_and_replans_for_new_extents()
    test_the_normalization_folds_into_the_staging_copy()
    test_a_unit_factor_adds_no_normalization_pass()
    test_a_gpu_plan_is_cached_per_stream()
    test_a_threaded_planner_is_detected_per_precision()
    test_a_threaded_fftw_plans_for_the_team(True)
    test_a_threaded_fftw_plans_for_the_team(False)
    for batch, threads in ((1, 1), (64, 4), (4096, 128)):
        test_a_threaded_fftw_plans_one_thread_per_share_of_points(batch, threads)
    test_a_program_plans_after_a_threaded_one_was_unloaded()
    test_a_loaded_program_keeps_planning_after_a_threaded_one_was_unloaded()
    test_fftw3_transforms_a_subset_of_its_input()
    test_hipfft_is_the_cufft_code_renamed()
    test_set_fast_implementations_lowers_fft_to_the_cpu_vendor()
    test_canonicalize_lowers_a_host_fft_to_fftw3()
    test_fftw3_normalize_of_a_large_transform_takes_the_threads()
    test_the_gpu_fast_library_list_names_the_vendor_fft()
    test_factor_of_a_computed_length_keeps_the_integer_division()
    test_vendor_expansion_types_a_scalar_factor_as_declared()
    for from_start, is_copied in (("0", False), ("4", False), ("1", True), ("2*K", False), ("K", True)):
        for is_inverse in (False, True):
            for is_nested in (False, True):
                test_the_real_side_of_a_gpu_transform_is_copied_unless_it_starts_even(
                    is_inverse, from_start, is_copied, is_nested
                )
