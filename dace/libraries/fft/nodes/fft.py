# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Implements Forward and Inverse Fast Fourier Transform (FFT) library nodes
"""

import functools
import itertools
import operator
import warnings
from collections.abc import Callable, Sequence
from typing import NamedTuple

from dace import SDFG, Memlet, SDFGState, cpf_lowering, data, dtypes, library, nodes, properties, subsets, symbolic
from dace import transformation as xf
from dace.frontend.python.replacements.utils import normalize_axes
from dace.libraries import hip_dialect
from dace.libraries.blas.environments.intel_mkl import IntelMKL
from dace.libraries.fft import environments as env
from dace.libraries.standard.environments.cuda import CUDA
from dace.libraries.standard.helper import call_scratch_lifetime, cpu_transfer_parallelizes, scratch_storage
from dace.sdfg import utils as sdutil


def normalize_fft_axes(ndim: int, axes: Sequence[int] | None) -> list[int]:
    """The axes an FFT over ``axes`` transforms, in order, as indices in ``0..ndim-1``; ``None`` means every axis."""
    result = list(range(ndim)) if axes is None else normalize_axes([int(axis) for axis in axes], ndim)
    if any(not 0 <= axis < ndim for axis in result):
        raise ValueError(f"FFT axes {axes} out of range for rank-{ndim} input")
    return result


@properties.make_properties
class FourierTransform(nodes.LibraryNode):
    """``_out`` is the discrete Fourier transform of ``_inp`` over ``axes``, scaled by ``factor``.

    With ``axes is None`` (default) every axis is transformed (``np.fft.fftn``). With ``axes`` set the listed axes
    are transformed in order and the others are batch dimensions, matching ``np.fft.fftn(x, axes=...)`` and
    ``np.fft.fft(x, axis=k)`` (``axes=[k]``). With ``half_spectrum`` the complex side holds only the non-negative
    frequencies of the last transformed axis (``np.fft.rfftn`` / ``np.fft.irfftn``): :class:`FFT` reads a real
    input and :class:`IFFT` writes a real output, whose extents are the transform lengths.
    """

    factor = properties.SymbolicProperty(
        category="Semantics", desc="Coefficient to multiply outputs. Used for normalization", default=1.0
    )
    axes = properties.ListProperty(
        element_type=int,
        allow_none=True,
        default=None,
        category="Semantics",
        desc="Axes transformed in order (0..rank-1); unlisted axes are batch dimensions. ``None`` means every axis.",
    )
    half_spectrum = properties.Property(
        dtype=bool,
        default=False,
        category="Semantics",
        desc="The complex side keeps only the non-negative frequencies of the last transformed axis (rfft/irfft).",
    )

    def __init__(self, name, *args, schedule=None, axes=None, half_spectrum=False, **kwargs):
        super().__init__(name, *args, schedule=schedule, inputs={"_inp"}, outputs={"_out"}, **kwargs)
        self.axes = axes
        self.half_spectrum = half_spectrum


@library.node
class FFT(FourierTransform):
    """Forward FFT. See :class:`FourierTransform`."""

    implementations = {}
    default_implementation = "pure"


@library.node
class IFFT(FourierTransform):
    """Inverse FFT, unnormalized unless ``factor`` says otherwise. See :class:`FourierTransform`."""

    implementations = {}
    default_implementation = "pure"


##################################################################################################
# Native SDFG expansions
##################################################################################################


def pure_sdfg(node: FourierTransform, parent_state: SDFGState, parent_sdfg: SDFG) -> SDFG:
    from dace.libraries.fft.algorithms import dft  # Lazy import functions

    indesc, outdesc = input_and_output(parent_state, parent_sdfg, node)
    sdfg = dft.dft_nd_sdfg(indesc, outdesc, node.factor, isinstance(node, IFFT), node.axes, node.half_spectrum)
    declare_factor_symbols(sdfg, node, parent_state, parent_sdfg)
    return sdfg


def declare_factor_symbols(sdfg: SDFG, node: FourierTransform, parent_state: SDFGState, parent_sdfg: SDFG) -> None:
    """The factor scales a C++ tasklet, whose code no symbol inference reads: declare what it names in ``sdfg``,
    typed as where the node sits -- a symbol in scope there, or the scalar container the factor reads."""
    names = sorted(str(s) for s in symbolic.pystr_to_symbolic(node.factor).free_symbols)
    if any(name not in sdfg.symbols for name in names):
        defined = parent_state.symbols_defined_at(node)
        for name in names:
            if name in sdfg.symbols:
                continue
            if name in defined:
                sdfg.add_symbol(name, defined[name])
            elif isinstance(parent_sdfg.arrays.get(name), data.Scalar):
                sdfg.add_symbol(name, parent_sdfg.arrays[name].dtype)


@library.register_expansion(FFT, "pure")
class DFTExpansion(xf.ExpandTransformation):
    environments = []

    @staticmethod
    def expansion(node: FFT, parent_state: SDFGState, parent_sdfg: SDFG) -> SDFG:
        return pure_sdfg(node, parent_state, parent_sdfg)


@library.register_expansion(IFFT, "pure")
class IDFTExpansion(xf.ExpandTransformation):
    environments = []

    @staticmethod
    def expansion(node: IFFT, parent_state: SDFGState, parent_sdfg: SDFG) -> SDFG:
        return pure_sdfg(node, parent_state, parent_sdfg)


##################################################################################################
# Vendor expansions: FFTW3 / MKL on the CPU, cuFFT / hipFFT on the GPU
##################################################################################################

#: The complex types every vendor transform computes in.
COMPLEX_TYPES = (dtypes.complex64, dtypes.complex128)

#: The most axes one cuFFT / hipFFT plan transforms.
MAX_GPU_FFT_RANK = 3

#: Points of one execute per FFTW thread: a smaller transform runs on fewer threads, a 2048-point one on one, since the
#: threads' wake-up and synchronization outweigh the work (FFTW's manual: threads pay off for large transforms only).
FFT_POINTS_PER_THREAD = 16384

#: cuFFT to hipFFT: a prefix swap, except the inverse direction.
HIP_FFT = (
    ("CUFFT_INVERSE", "HIPFFT_BACKWARD"),
    ("cufft", "hipfft"),
    ("CUFFT_", "HIPFFT_"),
    ("cuFFT", "hipFFT"),
)


class Transform(NamedTuple):
    """One vendor call: ``out`` is the transform of ``src`` over ``axes``."""

    src: data.Data
    out: data.Data
    axes: list[int]
    inverse: bool
    half_spectrum: bool

    @property
    def real_input(self) -> bool:
        return self.half_spectrum and not self.inverse

    @property
    def real_output(self) -> bool:
        return self.half_spectrum and self.inverse

    @property
    def lengths(self) -> list[symbolic.SymbolicType]:
        """The transform lengths: the extents of the transformed axes on the real (or the only) side."""
        signal = self.out if self.real_output else self.src
        return [signal.shape[a] for a in self.axes]

    @property
    def double(self) -> bool:
        return (self.src if self.real_output else self.out).dtype == dtypes.complex128


#: Builds the vendor call for a :class:`Transform`, or returns ``None`` when the library cannot address its layout.
VendorCall = Callable[[Transform], nodes.Tasklet | None]


def vendor_fft_sdfg(
    node: FourierTransform, parent_state: SDFGState, parent_sdfg: SDFG, call: VendorCall, backend: str
) -> SDFG:
    """Wrap one vendor FFT call in the numpy semantics the library node carries.

    The vendor transforms are unnormalized and read the complex type, or the real one for a half-spectrum forward
    transform. An input of another type, or one the vendor cannot address, is staged into a copy of the right type
    and layout first; a half-spectrum inverse is always staged, because the vendor overwrites its input. The
    ``factor`` scales that staging copy when there is one (the transform is linear), and the output otherwise. A
    layout the vendor cannot address even staged falls back to the ``pure`` expansion, with a warning naming the
    backend.
    """
    from dace.libraries.fft.algorithms.dft import complex_of, floating_text, is_unit, real_of  # avoid loop

    inverse = isinstance(node, IFFT)
    indesc, outdesc = input_and_output(parent_state, parent_sdfg, node)
    axes = normalize_fft_axes(len(indesc.shape), node.axes)
    transform = Transform(indesc, outdesc, axes, inverse, node.half_spectrum)
    complex_type = complex_of(outdesc.dtype)
    read_type = real_of(complex_type) if transform.real_input else complex_type
    # The staged copy takes the output's layout where the shapes agree: the relayout a source the vendor cannot
    # plan against needs (a batch-innermost view into a Fortran-order result). One copy beats the separable DFT.
    staged = data.Array(
        read_type,
        indesc.shape,
        storage=outdesc.storage,
        strides=outdesc.strides if indesc.shape == outdesc.shape else None,
    )
    tasklet = None
    stage = indesc.dtype != read_type or transform.real_output
    if complex_type in COMPLEX_TYPES:
        if not stage:
            tasklet = call(transform)
            stage = tasklet is None
        if stage:
            tasklet = call(transform._replace(src=staged))
    if tasklet is None:
        warnings.warn(
            f"{backend} cannot transform axes {axes} of {indesc.dtype}{list(indesc.shape)} "
            f"(strides {list(indesc.strides)}); falling back to the pure expansion",
            stacklevel=2,
        )
        return pure_sdfg(node, parent_state, parent_sdfg)

    sdfg = SDFG(f"{node.label}_{backend}")
    sdfg.add_array(
        "_inp", indesc.shape, indesc.dtype, storage=indesc.storage, strides=indesc.strides, offset=indesc.offset
    )
    sdfg.add_array(
        "_out", outdesc.shape, outdesc.dtype, storage=outdesc.storage, strides=outdesc.strides, offset=outdesc.offset
    )
    # Explicit on the GPU: the maps sit at host level next to a host-side library call. On the CPU the expansion runs
    # after the parallel axes were decided, so its maps decide as a CPU transfer does: their own OpenMP region unless
    # small or re-entered by a parallel map or a long loop (QE vexx's normalize after the batched inverse FFT).
    if outdesc.storage == dtypes.StorageType.GPU_Global:
        schedule = dtypes.ScheduleType.GPU_Device
    elif cpu_transfer_parallelizes(node, parent_state, outdesc.total_size):
        schedule = dtypes.ScheduleType.CPU_Multicore
    else:
        schedule = dtypes.ScheduleType.Sequential
    # Divide in floating point: ``1/N`` over an integer extent symbol is C integer division.
    scale = (
        ""
        if is_unit(node.factor)
        else f" * dace.{'float64' if complex_type == dtypes.complex128 else 'float32'}({floating_text(node.factor)})"
    )

    from dace.libraries.fft.algorithms.dft import add_elementwise_state, index_ranges  # avoid loop

    def elementwise(after, label: str, src: str, dst: str, shape, code: str) -> SDFGState:
        ranges = index_ranges(shape, "__i")
        subset = ", ".join(ranges)
        return add_elementwise_state(sdfg, after, label, src, dst, ranges, subset, subset, code, schedule=schedule)

    source, state = "_inp", None
    if stage:
        lifetime = call_scratch_lifetime(node, parent_state, parent_sdfg, *staged.shape)
        storage = scratch_storage(staged.storage, lifetime)
        sdfg.add_transient("__staged", staged.shape, staged.dtype, storage, strides=staged.strides, lifetime=lifetime)
        # The cast names the type: ``decltype(o)`` would be a reference to the target element.
        state = elementwise(
            None, "stage", "_inp", "__staged", indesc.shape, f"o = dace.{read_type.to_string()}(i){scale}"
        )
        source = "__staged"
    state = sdfg.add_state("fft", is_start_block=True) if state is None else sdfg.add_state_after(state, "fft")
    state.add_edge(state.add_read(source), None, tasklet, "__in", Memlet.from_array(source, sdfg.arrays[source]))
    state.add_edge(tasklet, "__out", state.add_write("_out"), None, Memlet.from_array("_out", sdfg.arrays["_out"]))
    if scale and not stage:
        elementwise(state, "normalize", "_out", "_out", outdesc.shape, f"o = i{scale}")
    return sdfg


def dense_block_order(
    descs: Sequence[data.Data], axes: Sequence[int]
) -> tuple[list[int], list[symbolic.SymbolicType]] | None:
    """An order of ``axes``, slowest first, in which every descriptor lays them out as ONE dense block.

    Returned with each descriptor's element stride (its fastest axis's stride): axis ``order[k]``
    steps by that stride times the extents of every later axis. The order is shared, since a plan's
    dimension list maps the same logical axis in the input and the output. Compared through
    :func:`~dace.symbolic.relax_ipow`, since canonicalization respells a packed stride ``N**2`` as ``ipow(N, 2)``.
    """
    # Every order up to rank 3 (the GPU plans' limit); past it, C and Fortran order only, not ``r!`` orders.
    orders = itertools.permutations(axes) if len(axes) <= 3 else (tuple(axes), tuple(reversed(axes)))
    for order in orders:
        steps = []
        for desc in descs:
            step = span = desc.strides[order[-1]]
            for axis in reversed(order):
                if symbolic.equal(symbolic.relax_ipow(desc.strides[axis]), symbolic.relax_ipow(span)) is not True:
                    break
                span = span * desc.shape[axis]
            else:
                steps.append(step)
                continue
            break
        if len(steps) == len(descs):
            return list(order), steps
    return None


def fftw3_call(transform: Transform, threaded: bool | None = None) -> nodes.Tasklet | None:
    """One ``fftw_plan_guru64_dft`` (``_r2c``, ``_c2r``) over the transformed axes, every other axis a ``howmany``
    batch dimension, planned once and kept in the library's plan cache.

    Both dimension lists step by the descriptors' own strides, so any rank, any axis set and any strided view is
    one plan, and one buffer on both connectors is FFTW's in-place transform. A plan is keyed by the transform
    kind, the extents and strides, whether the transform is in place, the planner's thread count and the arrays'
    alignment, the conditions under which FFTW's new-array execute may reuse a plan. ``threaded`` says whether the
    planner threads; ``None`` asks the FFTW3 install whether it links the threaded planner of this precision.
    """
    from dace.codegen.targets import cpp  # avoid import loop
    from dace.libraries.fft.environments import fftw3

    src, out, axes = transform.src, transform.out, transform.axes
    if len(set(axes)) != len(axes):
        return None
    prefix = "fftw" if transform.double else "fftwf"
    real_t = "double" if transform.double else "float"
    complex_t = f"{prefix}_complex"
    in_t = real_t if transform.real_input else complex_t
    out_t = real_t if transform.real_output else complex_t
    kind = "dft_r2c" if transform.real_input else "dft_c2r" if transform.real_output else "dft"
    batch = [d for d in range(len(src.shape)) if d not in axes]

    def iodim(
        extent: symbolic.SymbolicType, istride: symbolic.SymbolicType, ostride: symbolic.SymbolicType
    ) -> list[str]:
        return [cpp.sym2cpp(extent), cpp.sym2cpp(istride), cpp.sym2cpp(ostride)]

    dims = [iodim(n, src.strides[d], out.strides[d]) for n, d in zip(transform.lengths, axes)]
    # MKL's FFTW3 interface plans at most one batch dimension and returns no plan otherwise, so a batch that is one
    # dense block goes as one dimension, and any other batch plans its innermost dimension and loops over the rest,
    # one plan executed per slice.
    block = dense_block_order((src, out), batch) if len(batch) > 1 else None
    looped: list[int] = []
    if block is not None:
        howmany = [iodim(functools.reduce(operator.mul, (src.shape[d] for d in batch), 1), *block[1])]
    else:
        looped, planned = batch[:-1], batch[-1:]
        howmany = [iodim(src.shape[d], src.strides[d], out.strides[d]) for d in planned]

    def iodims(name: str, entries: list[list[str]]) -> str:
        values = ", ".join(f"{{{', '.join(entry)}}}" for entry in entries)
        return f"{prefix}_iodim64 {name}[{len(entries)}] = {{{values}}};" if entries else ""

    loop_open = "".join(f"for (long long __b{d} = 0; __b{d} < {cpp.sym2cpp(src.shape[d])}; ++__b{d}) " for d in looped)
    in_offset = "".join(f" + __b{d} * ({cpp.sym2cpp(src.strides[d])})" for d in looped)
    out_offset = "".join(f" + __b{d} * ({cpp.sym2cpp(out.strides[d])})" for d in looped)
    # Slices of the planned arrays have any alignment; a whole array keeps the planned one, part of the key.
    flags = "FFTW_ESTIMATE | FFTW_UNALIGNED" if looped else "FFTW_ESTIMATE"
    alignment = (
        "0, 0"
        if looped
        else "(long long)(reinterpret_cast<uintptr_t>(__in) % 64), (long long)(reinterpret_cast<uintptr_t>(__out) % 64)"
    )
    sign = f"{'FFTW_BACKWARD' if transform.inverse else 'FFTW_FORWARD'}, " if kind == "dft" else ""
    # FFTW's threads library is a companion a program may unload under the planner it registered into; MKL's
    # interface threads inside MKL
    pin = (
        f"static const int __threads_pinned = dace::fft::PinLibraryOf(reinterpret_cast<void *>(&{prefix}_init_threads));"
        " (void)__threads_pinned;\n"
        if threaded is None
        else ""
    )
    threaded = fftw3.threaded(transform.double) if threaded is None else threaded
    # A threaded FFTW plans for as much of the program's OpenMP team as its size pays for, or for one thread inside a
    # parallel region
    team = (
        f"static const int __threads_ready = {prefix}_init_threads(); (void)__threads_ready;\n"
        f"{pin}{prefix}_plan_with_nthreads(__threads);"
        if threaded
        else ""
    )
    # One execute's points: the transformed extents times the planned batch
    points = " * ".join(f"(long long)({entry[0]})" for entry in dims + howmany) or "1"
    share = f"({points}) / {FFT_POINTS_PER_THREAD}"
    threads = (
        f"omp_in_parallel() ? 1 : (int)({share} < 1 ? 1 : ({share} < omp_get_max_threads() ? {share} "
        ": omp_get_max_threads()))"
        if threaded
        else "1"
    )
    # The cache is shared by every transform of this precision, so the key names the transform kind too.
    kind_key = (
        f"{['dft', 'dft_r2c', 'dft_c2r'].index(kind)}, {int(transform.inverse)}, {int(bool(looped))}, {len(dims)}"
    )
    key = ", ".join([kind_key] + [value for entry in dims + howmany for value in entry])
    plan = (
        f"{prefix}_plan_guru64_{kind}({len(dims)}, __dims, {len(howmany)}, {'__howmany' if howmany else 'NULL'}, "
        f"({in_t} *)__in, ({out_t} *)__out, {sign}{flags})"
    )
    execute = f"{loop_open}{prefix}_execute_{kind}(__plan, ({in_t} *)__in{in_offset}, ({out_t} *)__out{out_offset});"
    if cpf_lowering.standalone_c():
        # C has no templated plan cache: plan, run and destroy per call, the planner serialized. A threaded plan runs
        # each transform and its batch on the OpenMP team, or on one thread inside a parallel region.
        threads_c = (
            f"static int __threads_ready = 0;\n"
            f"    if (!__threads_ready) __threads_ready = {prefix}_init_threads();\n"
            f"    {prefix}_plan_with_nthreads({threads});\n    "
            if threaded
            else ""
        )
        code = f"""
    {iodims("__dims", dims)}
    {iodims("__howmany", howmany)}
    {prefix}_plan __plan;
    #pragma omp critical(dace_fftw_planner)
    {{
    {threads_c}__plan = {plan};
    }}
    if (!__plan)
        throw std::runtime_error("FFTW returned no plan for this transform layout");
    {execute}
    #pragma omp critical(dace_fftw_planner)
    {prefix}_destroy_plan(__plan);
    """
        return nodes.Tasklet(
            f"fftw3_{'i' if transform.inverse else ''}fft", {"__in"}, {"__out"}, code, language=dtypes.Language.CPP
        )
    code = f"""
    {iodims("__dims", dims)}
    {iodims("__howmany", howmany)}
    const int __threads = {threads};
    {prefix}_plan __plan = dace::fft::Plans<{prefix}_plan>({prefix}_destroy_plan).Get(
        {{{key}, (long long)((const void *)__in == (const void *)__out), (long long)__threads, {alignment}}}, [&] {{
            {team}
            {prefix}_plan __made = {plan};
            if (!__made)
                throw std::runtime_error("FFTW returned no plan for this transform layout");
            return __made;
        }});
    {execute}
    """
    return nodes.Tasklet(
        f"fftw3_{'i' if transform.inverse else ''}fft", {"__in"}, {"__out"}, code, language=dtypes.Language.CPP
    )


class GpuFftLayout(NamedTuple):
    """One ``MakePlanMany`` plan: ``lengths`` in plan order, each side's embed (its own extents in that order),
    element stride and batch distance, and the batch count."""

    lengths: list[symbolic.SymbolicType]
    in_embed: list[symbolic.SymbolicType]
    in_stride: symbolic.SymbolicType
    in_distance: symbolic.SymbolicType
    out_embed: list[symbolic.SymbolicType]
    out_stride: symbolic.SymbolicType
    out_distance: symbolic.SymbolicType
    batch: symbolic.SymbolicType


def gpu_fft_layout(transform: Transform) -> GpuFftLayout | None:
    """``transform`` as ONE ``MakePlanMany`` plan, else ``None``.

    A plan reads element ``(p, q, r)`` of batch ``b`` at ``stride * (p*n1*n2 + q*n2 + r) + dist * b``, separately
    for input and output with each side's embed. So each side's transformed axes must be one dense block under a
    single element stride, and its other axes one dense block under a single batch distance, in an axis order both
    sides share. That covers the C-order trailing and leading runs, a Fortran-order batch (the C-order batch of its
    reversed axes), and a batch-innermost view of an ``order='F'`` reshape. numpy's result does not depend on the
    axis order, so the order is free to choose -- except for a half-spectrum transform, whose halved axis must stay
    the last.
    """
    src, out, axes = transform.src, transform.out, transform.axes
    if len(set(axes)) != len(axes) or len(axes) > MAX_GPU_FFT_RANK:
        return None
    if any(d.storage != dtypes.StorageType.GPU_Global for d in (src, out)):
        return None
    block = dense_block_order((src, out), axes)
    if block is None or (transform.half_spectrum and block[0][-1] != axes[-1]):
        return None
    order, (istride, ostride) = block
    lengths = dict(zip(axes, transform.lengths))
    rest = [a for a in range(len(src.shape)) if a not in axes]
    in_size = functools.reduce(operator.mul, (src.shape[a] for a in order), 1)
    out_size = functools.reduce(operator.mul, (out.shape[a] for a in order), 1)
    if not rest:
        idist, odist, batch = istride * in_size, ostride * out_size, 1
    else:
        batched = dense_block_order((src, out), rest)
        if batched is None:
            return None
        batch_order, (idist, odist) = batched
        batch = functools.reduce(operator.mul, (src.shape[a] for a in batch_order), 1)
    return GpuFftLayout(
        [lengths[a] for a in order],
        [src.shape[a] for a in order],
        istride,
        idist,
        [out.shape[a] for a in order],
        ostride,
        odist,
        batch,
    )


def cufft_call(transform: Transform) -> nodes.Tasklet | None:
    """The cuFFT call: a ``MakePlanMany64`` plan from the library's plan cache, run on the SDFG's stream, so a
    transform inside a loop plans once. One buffer on both connectors is the vendor's in-place transform.
    """
    from dace.codegen.targets import cpp  # avoid import loop

    layout = gpu_fft_layout(transform)
    if layout is None:
        return None
    rank = len(layout.lengths)
    key = [
        cpp.sym2cpp(e)
        for e in (
            *layout.lengths,
            *layout.in_embed,
            layout.in_stride,
            layout.in_distance,
            *layout.out_embed,
            layout.out_stride,
            layout.out_distance,
            layout.batch,
        )
    ]
    lengths, in_embed, out_embed = "__key", f"__key + {rank}", f"__key + {2 * rank + 2}"
    in_layout = f"{in_embed}, __key[{2 * rank}], __key[{2 * rank + 1}]"
    out_layout = f"{out_embed}, __key[{3 * rank + 2}], __key[{3 * rank + 3}]"
    batch = f"__key[{3 * rank + 4}]"
    letter = "Z" if transform.double else "C"
    real_letter = "D" if transform.double else "R"
    kind = (
        f"{real_letter}2{letter}"
        if transform.real_input
        else f"{letter}2{real_letter}"
        if transform.real_output
        else f"{letter}2{letter}"
    )
    direction = "CUFFT_INVERSE" if transform.inverse else "CUFFT_FORWARD"
    # The cache is shared by every transform, so the key ends with the transform type.
    key += [str(int(transform.real_input) + 2 * int(transform.real_output)), str(int(transform.double))]
    # A plan's work area serves one transform at a time: each stream gets its own plan
    key.append("(long long)reinterpret_cast<uintptr_t>(__dace_current_stream)")
    check = (
        "void (*__check)(const char *, cufftResult) = [](const char *what, cufftResult result) { "
        'if (result != CUFFT_SUCCESS) throw std::runtime_error(std::string("cuFFT ") + '
        'what + " failed with status " + std::to_string((int)result)); };'
    )
    code = f"""
    {check}
    long long __key[{len(key)}] = {{{", ".join(key)}}};
    // An empty transform is numpy's empty result: nothing to plan, and the vendor planner raises
    // SIGFPE on a zero extent or batch.
    bool __empty = {batch} == 0;
    for (int __k = 0; __k < {rank}; ++__k)
        __empty = __empty || __key[__k] == 0;
    if (!__empty) {{
    cufftHandle __plan = dace::fft::Plans<cufftHandle>([](cufftHandle plan) {{
        cufftDestroy(plan);
    }}).Get({{std::begin(__key), std::end(__key)}}, [&] {{
        cufftHandle __made;
        __check("cufftCreate", cufftCreate(&__made));
        size_t __work_size = 0;
        __check("cufftMakePlanMany64", cufftMakePlanMany64(__made, {rank}, {lengths},
            {in_layout}, {out_layout}, CUFFT_{kind}, {batch}, &__work_size));
        return __made;
    }});
    __check("cufftSetStream", cufftSetStream(__plan, __dace_current_stream));
    __check("cufftXtExec", cufftXtExec(__plan, (void *)__in, (void *)__out, {direction}));
    }}
    """
    return nodes.Tasklet(
        f"cufft_{'i' if transform.inverse else ''}fft",
        {"__in"},
        {"__out"},
        code,
        language=dtypes.Language.CPP,
    )


class ExpandFFTW3(xf.ExpandTransformation):
    """CPU FFTW3 backend: any rank, axes, strides, real or complex input, any ``norm``."""

    environments = [env.FFTW3, env.FFTPlans]

    @staticmethod
    def expansion(node: FourierTransform, parent_state: SDFGState, parent_sdfg: SDFG) -> SDFG:
        return vendor_fft_sdfg(node, parent_state, parent_sdfg, fftw3_call, "FFTW3")


@library.register_expansion(FFT, "FFTW3")
class FFTW3FFTExpansion(ExpandFFTW3):
    pass


@library.register_expansion(IFFT, "FFTW3")
class FFTW3IFFTExpansion(ExpandFFTW3):
    pass


class ExpandCuFFT(xf.ExpandTransformation):
    """GPU cuFFT backend; the hipFFT one is its code renamed."""

    environments = [env.cuFFT, env.FFTPlans]

    @staticmethod
    def expansion(node: FourierTransform, parent_state: SDFGState, parent_sdfg: SDFG) -> SDFG:
        return vendor_fft_sdfg(node, parent_state, parent_sdfg, cufft_call, "cuFFT")


@library.register_expansion(FFT, "cuFFT")
class cuFFTFFTExpansion(ExpandCuFFT):
    pass


@library.register_expansion(IFFT, "cuFFT")
class cuFFTIFFTExpansion(ExpandCuFFT):
    pass


for node_type, cuda_expansion in ((FFT, cuFFTFFTExpansion), (IFFT, cuFFTIFFTExpansion)):
    library.register_expansion(node_type, "hipFFT")(hip_dialect.hip_expansion(cuda_expansion, env.hipFFT, HIP_FFT))


class ExpandMKL(xf.ExpandTransformation):
    """MKL backend: the FFTW3 expansion's code against MKL's FFTW3 interface, whose planner always threads."""

    environments = [IntelMKL, env.MKLFFTW3, env.FFTPlans]

    @staticmethod
    def expansion(node: FourierTransform, parent_state: SDFGState, parent_sdfg: SDFG) -> SDFG:
        return vendor_fft_sdfg(node, parent_state, parent_sdfg, functools.partial(fftw3_call, threaded=True), "MKL")


@library.register_expansion(FFT, "MKL")
class MKLFFTExpansion(ExpandMKL):
    pass


@library.register_expansion(IFFT, "MKL")
class MKLIFFTExpansion(ExpandMKL):
    pass


##################################################################################################
# In-kernel expansion: one thread block transforms the node's lines (dace/cuda/block_fft.cuh)
##################################################################################################


def block_operands(node: FourierTransform, state: SDFGState, sdfg: SDFG) -> tuple[data.Array, data.Array]:
    """The input and output as the node's memlets see them: the subset's extents, the container's strides. Unit
    extents stay, so ``axes`` index them as they index the container."""
    from dace.libraries.blas.blas_helpers import stepped_strides  # avoid import loop

    views = []
    for edge in (sdutil.in_edge_with_name(node, state, "_inp"), sdutil.out_edge_with_name(node, state, "_out")):
        desc = sdfg.arrays[edge.data.data]
        views.append(
            data.Array(
                desc.dtype,
                edge.data.subset.size(),
                storage=desc.storage,
                strides=stepped_strides(desc, edge.data.subset),
            )
        )
    return views[0], views[1]


def block_axis(node: FourierTransform, out: data.Data) -> int | None:
    """The one axis a block transforms: the transformed axis of extent other than one, else the first."""
    axes = normalize_fft_axes(len(out.shape), node.axes)
    long_axes = [a for a in axes if symbolic.equal(out.shape[a], 1) is not True]
    if len(long_axes) > 1 or not axes:
        return None
    return long_axes[0] if long_axes else axes[0]


def operand_footprint(state: SDFGState, edge, access: nodes.Node) -> tuple[str, object] | None:
    """The container a node's operand edge reaches through views and the subset of it the operand covers, or
    ``None`` when the view chain is not one view over its container's elements."""
    desc = state.sdfg.arrays[edge.data.data]
    if not (isinstance(access, nodes.AccessNode) and isinstance(state.sdfg.arrays[access.data], data.View)):
        return edge.data.data, edge.data.subset
    view_edges = sdutil.get_all_view_edges(state, access)
    root = sdutil.get_last_view_node(state, access)
    if root is None or len(view_edges) != 1 or view_edges[0].data.data != root.data:
        return None
    # The operand must cover its whole view, so the view's footprint in the container is the operand's.
    if any(symbolic.equal(a, b) is not True for a, b in zip(edge.data.subset.size(), desc.shape)):
        return None
    return root.data, view_edges[0].data.subset


def operand_overlap(node: FourierTransform, state: SDFGState) -> str:
    """``'disjoint'`` operands, ``'same'`` elements, or ``'overlap'`` for any other (or unprovable) sharing."""
    inp = sdutil.in_edge_with_name(node, state, "_inp")
    out = sdutil.out_edge_with_name(node, state, "_out")
    a, b = operand_footprint(state, inp, inp.src), operand_footprint(state, out, out.dst)
    if a is None or b is None:
        names = {inp.data.data, out.data.data}
        roots = {sdutil.get_last_view_node(state, n) for n in (inp.src, out.dst) if isinstance(n, nodes.AccessNode)}
        return "overlap" if len(names) < 2 or None in roots or len({r.data for r in roots}) < 2 else "disjoint"
    if a[0] != b[0]:
        return "disjoint"
    if a[1] == b[1]:
        src, dst = block_operands(node, state, state.sdfg)
        same_strides = all(symbolic.equal(x, y) is True for x, y in zip(src.strides, dst.strides))
        return "same" if same_strides else "overlap"
    disjoint = subsets.intersects(a[1], b[1], state.sdfg.facts()) is symbolic.Truth.FALSE
    return "disjoint" if disjoint else "overlap"


def block_refusal(node: FourierTransform, state: SDFGState, sdfg: SDFG) -> str | None:
    """Why the in-kernel block FFT cannot take ``node``, or ``None`` if it can."""
    if node.half_spectrum:
        return "a half-spectrum transform changes the extent of its last axis"
    src, out = block_operands(node, state, sdfg)
    if out.dtype not in COMPLEX_TYPES:
        return f"the output is {out.dtype}, not complex64 or complex128"
    if len(src.shape) != len(out.shape) or any(symbolic.equal(a, b) is not True for a, b in zip(src.shape, out.shape)):
        return "the input and output extents differ"
    if operand_overlap(node, state) == "overlap":
        return "the input and output share memory other than element for element"
    if block_axis(node, out) is None:
        return "more than one axis is transformed"
    return None


def block_fft_sdfg(node: FourierTransform, parent_state: SDFGState, parent_sdfg: SDFG) -> SDFG:
    """A ``GPU_ThreadBlock`` lane map around one ``dace::block_fft::transform`` call over every line of the node."""
    from dace.codegen.common import sym2cpp  # avoid import loop
    from dace.libraries.fft.algorithms.dft import floating_text
    from dace.libraries.standard.block_reduce import BLOCK_COLLECTIVE_THREADS, add_block_lane_map

    reason = block_refusal(node, parent_state, parent_sdfg)
    if reason is not None:
        raise ValueError(f"{node.label}: no in-kernel block FFT, {reason}")
    src, out = block_operands(node, parent_state, parent_sdfg)
    axis = block_axis(node, out)
    batch = [d for d in range(len(out.shape)) if d != axis]
    in_place = operand_overlap(node, parent_state) == "same"

    def line_start(desc: data.Array) -> str:
        """``[&](l)``: the offset of line ``l``, its batch index unravelled in C order."""
        terms, rest = [], "__l"
        for d in reversed(batch):
            extent = sym2cpp(out.shape[d])
            terms.append(f"(({rest}) % ({extent})) * ({sym2cpp(desc.strides[d])})")
            rest = f"({rest}) / ({extent})"
        return f"[&](long long __l) -> long long {{ return {' + '.join(terms) or '0'}; }}"

    lines = functools.reduce(operator.mul, (out.shape[d] for d in batch), 1)
    real = "double" if out.dtype == dtypes.complex128 else "float"
    code = (
        f"dace::block_fft::transform<{out.dtype.ctype}, {'true' if in_place else 'false'}>(__in, __out, "
        f"{sym2cpp(out.shape[axis])}, {sym2cpp(lines)}, "
        f"{sym2cpp(src.strides[axis])}, {sym2cpp(out.strides[axis])}, {line_start(src)}, {line_start(out)}, "
        f"{'true' if isinstance(node, IFFT) else 'false'}, ({real})({floating_text(node.factor)}), "
        f"{BLOCK_COLLECTIVE_THREADS});"
    )
    sdfg = SDFG(f"{node.label}_block")
    sdfg.add_datadesc("_inp", src)
    sdfg.add_datadesc("_out", out)
    declare_factor_symbols(sdfg, node, parent_state, parent_sdfg)
    state = sdfg.add_state(f"{node.label}_block_state")
    tasklet = state.add_tasklet(
        f"{node.label}_block_fft",
        {"__in": dtypes.pointer(src.dtype)},
        {"__out": dtypes.pointer(out.dtype)},
        code,
        language=dtypes.Language.CPP,
    )
    entry, exit_node = add_block_lane_map(state, f"{node.label}_block_lanes")
    state.add_memlet_path(
        state.add_read("_inp"), entry, tasklet, dst_conn="__in", memlet=Memlet.from_array("_inp", src)
    )
    state.add_memlet_path(
        tasklet, exit_node, state.add_write("_out"), src_conn="__out", memlet=Memlet.from_array("_out", out)
    )
    return sdfg


class ExpandBlockFFT(xf.ExpandTransformation):
    """In-kernel FFT by ONE thread block: radix-2 for a power-of-two length, a direct DFT otherwise."""

    runs_inside_kernel = True
    environments = [CUDA, env.BlockFFT]

    @staticmethod
    def expansion(node: FourierTransform, parent_state: SDFGState, parent_sdfg: SDFG) -> SDFG:
        return block_fft_sdfg(node, parent_state, parent_sdfg)


@library.register_expansion(FFT, "CUDA (block strided)")
class BlockFFTExpansion(ExpandBlockFFT):
    pass


@library.register_expansion(IFFT, "CUDA (block strided)")
class BlockIFFTExpansion(ExpandBlockFFT):
    pass


##################################################################################################
# Helper functions
##################################################################################################


def input_and_output(state: SDFGState, sdfg: SDFG, node: nodes.LibraryNode) -> tuple[data.Data, data.Data]:
    return sdutil.in_desc_with_name(node, state, sdfg, "_inp"), sdutil.out_desc_with_name(node, state, sdfg, "_out")
