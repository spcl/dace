# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Implements Forward and Inverse Fast Fourier Transform (FFT) library nodes
"""

import copy
import functools
import itertools
import operator
from collections.abc import Callable, Sequence
from typing import NamedTuple

from dace import SDFG, Memlet, SDFGState, cpf_lowering, data, dtypes, library, nodes, properties, subsets, symbolic
from dace import transformation as xf
from dace.codegen.common import sym2cpp
from dace.frontend.python.replacements.utils import normalize_axes
from dace.libraries import hip_dialect
from dace.libraries.blas.blas_helpers import stepped_strides
from dace.libraries.fft import environments as env
from dace.libraries.standard import block_reduce
from dace.libraries.standard.block_reduce import BLOCK_COLLECTIVE_THREADS, add_block_lane_map
from dace.libraries.standard.environments.cuda import CUDA
from dace.libraries.standard.helper import (
    call_scratch_lifetime,
    cpu_transfer_parallelizes,
    free_parameters,
    scratch_storage,
)
from dace.sdfg import state as cfg_state
from dace.sdfg import utils as sdutil
from dace.sdfg.state import SymbolResolver
from dace.sdfg.symbol_scopes import declare_parent_symbols


def normalize_fft_axes(ndim: int, axes: Sequence[int] | None) -> list[int]:
    """The transformed axes as indices in ``0..ndim-1``, in order.

    :param ndim: The rank of the input.
    :param axes: The axes, possibly negative; ``None`` for all.
    :return: The normalized axes.
    """
    result = list(range(ndim)) if axes is None else normalize_axes([int(axis) for axis in axes], ndim)
    if any(not 0 <= axis < ndim for axis in result):
        raise ValueError(f"FFT axes {axes} out of range for rank-{ndim} input")
    return result


@properties.make_properties
class FourierTransform(nodes.LibraryNode):
    """``_out`` is the discrete Fourier transform of ``_inp`` over ``axes``, scaled by ``factor``.

    ``axes=None`` transforms every axis (``np.fft.fftn``); otherwise the listed axes, in order, and the rest are batch
    dimensions. ``half_spectrum`` keeps only the non-negative frequencies of the last axis (``rfftn`` / ``irfftn``).
    """

    #: Its expansions read every dimension of an operand subset: ``axes`` numbers them
    operand_subsets = "exact"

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

    input_real = properties.Property(
        dtype=bool,
        default=False,
        category="Premises",
        desc="Every input element is real, though the type is complex: a vendor runs the real-to-complex transform.",
    )
    input_hermitian = properties.Property(
        dtype=bool,
        default=False,
        category="Premises",
        desc="The input is conjugate-symmetric over the transformed axes (X[-k] = conj X[k]), so an inverse transform "
        "is real: a vendor runs the complex-to-real transform of the half spectrum.",
    )
    premise = properties.Property(
        dtype=str,
        default="",
        category="Premises",
        desc="Why input_real or input_hermitian holds, and its provenance (Proven, Declared or Guarded).",
    )
    premise_guard = properties.Property(
        dtype=str,
        default="",
        category="Premises",
        desc="A Guarded premise: the symbol the entry check sets (0 = the premise holds); the expansion runs the "
        "real transform while it is 0 and the complex one otherwise. Empty: the premise holds unconditionally.",
    )

    @property
    def free_symbols(self) -> set[str]:
        # The guarded expansion branches on the entry check's symbol: scopes that nest the node must pass it in
        return super().free_symbols | ({self.premise_guard} if self.premise_guard else set())

    def __init__(self, name, *args, schedule=None, axes=None, half_spectrum=False, **kwargs):
        super().__init__(name, *args, schedule=schedule, inputs={"_inp"}, outputs={"_out"}, **kwargs)
        self.axes = axes
        self.half_spectrum = half_spectrum

    def validate(self, sdfg: SDFG, state: SDFGState):
        in_edges = [e for e in state.in_edges_by_connector(self, "_inp") if not e.data.is_empty()]
        out_edges = [e for e in state.out_edges_by_connector(self, "_out") if not e.data.is_empty()]
        if len(in_edges) != 1 or len(out_edges) != 1:
            raise ValueError(
                f"{type(self).__name__} {self.label}: expected one '_inp' and one '_out' edge, "
                f"got {len(in_edges)} and {len(out_edges)}"
            )
        indesc, outdesc = input_and_output(state, sdfg, self)
        if len(indesc.shape) != len(outdesc.shape):
            raise ValueError(
                f"{type(self).__name__} {self.label}: input rank {len(indesc.shape)} ({list(indesc.shape)}) "
                f"and output rank {len(outdesc.shape)} ({list(outdesc.shape)}) differ"
            )
        axes = normalize_fft_axes(len(indesc.shape), self.axes)
        if not axes:
            raise ValueError(f"{type(self).__name__} {self.label}: transform over no axes is not supported")
        expected = list(indesc.shape)
        if self.half_spectrum:
            last = axes[-1]
            if isinstance(self, IFFT):
                expected[last] = outdesc.shape[last]
                if symbolic.equal(outdesc.shape[last], 0) is not True:
                    want_in = symbolic.py_floor(outdesc.shape[last], 2) + 1
                    if symbolic.equal(indesc.shape[last], want_in) is False:
                        raise ValueError(
                            f"{type(self).__name__} {self.label}: half-spectrum input extent {indesc.shape[last]} "
                            f"on axis {last} does not match output extent {outdesc.shape[last]} (expected {want_in})"
                        )
            elif symbolic.equal(indesc.shape[last], 0) is not True:
                expected[last] = symbolic.py_floor(indesc.shape[last], 2) + 1
        for dim, (want, got) in enumerate(zip(expected, outdesc.shape)):
            if symbolic.equal(want, got) is False:
                raise ValueError(
                    f"{type(self).__name__} {self.label}: input shape {list(indesc.shape)} and output shape "
                    f"{list(outdesc.shape)} disagree on axis {dim} (expected {want})"
                )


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

    node.validate(parent_sdfg, parent_state)
    indesc, outdesc = input_and_output(parent_state, parent_sdfg, node)
    sdfg = dft.dft_nd_sdfg(indesc, outdesc, node.factor, isinstance(node, IFFT), node.axes, node.half_spectrum)
    declare_parent_symbols(
        sdfg,
        parent_sdfg,
        [node.factor, indesc.shape, indesc.strides, outdesc.shape, outdesc.strides],
        parent_state,
        node,
    )
    return sdfg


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

#: Plans one FFTW call site of a C unit keeps; a call whose key finds none and no free slot plans, runs and destroys
#: its own plan.
FFTW_C_PLANS_PER_CALL = 16


class FFTTransform(NamedTuple):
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
        """The transform lengths: the transformed extents on the real (or the only) side."""
        signal = self.out if self.real_output else self.src
        return [signal.shape[a] for a in self.axes]

    @property
    def double(self) -> bool:
        return (self.src if self.real_output else self.out).dtype == dtypes.complex128


#: Builds the vendor call for a :class:`Transform`, or returns ``None`` when the library cannot address its layout.
VendorCall = Callable[[FFTTransform], nodes.Tasklet | None]


def pointer_connectors(transform: FFTTransform) -> tuple[dict, dict]:
    """A vendor call takes pointers, also where a one-element memlet would bind the value."""
    return {"__in": dtypes.pointer(transform.src.dtype)}, {"__out": dtypes.pointer(transform.out.dtype)}


def vendor_transform(node: FourierTransform, parent_state: SDFGState, parent_sdfg: SDFG):
    """The complex transform a vendor call is asked for, with the types it reads and the staged copy of its input."""
    from dace.libraries.fft.algorithms.dft import complex_of, real_of  # avoid loop

    node.validate(parent_sdfg, parent_state)
    inverse = isinstance(node, IFFT)
    indesc, outdesc = input_and_output(parent_state, parent_sdfg, node)
    axes = normalize_fft_axes(len(indesc.shape), node.axes)
    transform = FFTTransform(indesc, outdesc, axes, inverse, node.half_spectrum)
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
    return transform, complex_type, read_type, staged


def vendor_tasklet(
    transform: FFTTransform, complex_type, read_type, staged, call: VendorCall, force_stage: bool = False
):
    """The vendor tasklet of ``transform`` (``None`` if the vendor cannot address the layout) and whether it reads
    a staged copy of the input."""
    tasklet = None
    stage = force_stage or transform.src.dtype != read_type or transform.real_output
    if complex_type in COMPLEX_TYPES:
        if not stage:
            tasklet = call(transform)
            stage = tasklet is None
        if stage:
            tasklet = call(transform._replace(src=staged))
    return tasklet, stage


def gpu_real_side_unaligned(node: FourierTransform, state: SDFGState, sdfg: SDFG) -> bool:
    """Whether the real operand of a half-spectrum transform on the GPU may start at an odd element. cuFFT and hipFFT
    want it aligned as a complex number and fail otherwise. Every nest around adds the offset it passes the array at."""
    if not node.half_spectrum:
        return False
    if isinstance(node, IFFT):
        edge = sdutil.out_edge_with_name(node, state, "_out")
    else:
        edge = sdutil.in_edge_with_name(node, state, "_inp")
    name = edge.data.data
    if sdfg.arrays[name].storage != dtypes.StorageType.GPU_Global:
        return False
    while True:
        desc = sdfg.arrays[name]
        if isinstance(desc, data.View):
            return True
        start = sum(begin * stride for (begin, _, _), stride in zip(edge.data.subset.ndrange(), desc.strides))
        even = symbolic.Relation(symbolic.RelationKind.DIVIDES, 2, symbolic.simplify(start))
        if symbolic.ask(even, SymbolResolver().facts_at(state, node)) is not symbolic.Truth.TRUE:
            return True
        if desc.transient or sdfg.parent_nsdfg_node is None:
            return False
        node, state = sdfg.parent_nsdfg_node, sdfg.parent
        sides = [e for e in state.in_edges(node) if e.dst_conn == name]
        edge = (sides or [e for e in state.out_edges(node) if e.src_conn == name])[0]
        sdfg, name = sdfg.parent_sdfg, edge.data.data


def vendor_operands(node: FourierTransform, state: SDFGState, sdfg: SDFG, transform: FFTTransform):
    """The transform the vendor runs, into a dense copy of the output where the vendor cannot write the output itself,
    and whether it must read a staged copy of the input."""
    unaligned = gpu_real_side_unaligned(node, state, sdfg)
    if unaligned and transform.real_output:
        out = transform.out
        transform = transform._replace(out=data.Array(out.dtype, out.shape, storage=out.storage))
    return transform, operand_overlap(node, state) == "overlap" or (unaligned and transform.real_input)


def vendor_unsupported(
    node: FourierTransform, state: SDFGState, sdfg: SDFG, call: VendorCall, backend: str
) -> str | None:
    """Why ``backend``'s plan cannot transform ``node``, or None. The half-spectrum premise, which may still serve a
    layout this refuses, is not consulted."""
    transform, complex_type, read_type, staged = vendor_transform(node, state, sdfg)
    run, force_stage = vendor_operands(node, state, sdfg, transform)
    if vendor_tasklet(run, complex_type, read_type, staged, call, force_stage=force_stage)[0] is None:
        return (
            f"{backend} cannot transform axes {transform.axes} of {transform.src.dtype}{list(transform.src.shape)} "
            f"(strides {list(transform.src.strides)})"
        )
    return None


def vendor_fft_sdfg(
    node: FourierTransform, parent_state: SDFGState, parent_sdfg: SDFG, call: VendorCall, backend: str
) -> SDFG:
    """Wraps one vendor FFT call in the semantics of the library node.

    Vendors are unnormalized and read one type and layout: another input is staged into a copy, which ``factor``
    scales (else the output is scaled). A layout no vendor plan covers is refused.

    :param node: The FFT or IFFT node.
    :param call: Builds the vendor tasklet, ``None`` if the vendor cannot address the layout.
    :param backend: The backend name for the error.
    :return: The expanded SDFG.
    :raises NotImplementedError: If the vendor plan cannot transform the layout.
    """
    from dace.libraries.fft.algorithms.dft import in_floating_point, is_unit  # avoid loop

    transform, complex_type, read_type, staged = vendor_transform(node, parent_state, parent_sdfg)
    indesc, outdesc = transform.src, transform.out
    symmetric = symmetric_fft_sdfg(node, parent_state, parent_sdfg, call, transform)
    if symmetric is not None and node.premise_guard:
        return checked_fft_sdfg(node, parent_state, parent_sdfg, call, backend, symmetric)
    if symmetric is not None:
        return symmetric
    run, force_stage = vendor_operands(node, parent_state, parent_sdfg, transform)
    tasklet, stage = vendor_tasklet(run, complex_type, read_type, staged, call, force_stage=force_stage)
    if tasklet is None:
        raise NotImplementedError(
            f"{type(node).__name__} {node.label}: {backend} cannot transform axes {transform.axes} of "
            f'{indesc.dtype}{list(indesc.shape)} (strides {list(indesc.strides)}); set implementation="pure"'
        )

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
        else f" * dace.{'float64' if complex_type == dtypes.complex128 else 'float32'}({symbolic.symstr(in_floating_point(node.factor))})"
    )

    from dace.libraries.fft.algorithms.dft import add_elementwise_state, index_ranges  # avoid loop

    def elementwise(after, label: str, src: str, dst: str, shape, code: str) -> SDFGState:
        ranges = index_ranges(sdfg, shape, "__i", node.factor)
        subset = ", ".join(ranges)
        return add_elementwise_state(sdfg, after, label, src, dst, ranges, subset, subset, code, schedule=schedule)

    source, target, state = "_inp", "_out", None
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
    if run.out is not outdesc:
        target = "__result"
        lifetime = call_scratch_lifetime(node, parent_state, parent_sdfg, *run.out.shape)
        sdfg.add_transient(
            target, run.out.shape, run.out.dtype, scratch_storage(run.out.storage, lifetime), lifetime=lifetime
        )
    state.add_edge(tasklet, "__out", state.add_write(target), None, Memlet.from_array(target, sdfg.arrays[target]))
    scale = "" if stage else scale
    if scale or target != "_out":
        elementwise(state, "normalize", target, "_out", outdesc.shape, f"o = i{scale}")
    declare_parent_symbols(
        sdfg,
        parent_sdfg,
        [node.factor, indesc.shape, indesc.strides, outdesc.shape, outdesc.strides],
        parent_state,
        node,
    )
    return sdfg


def checked_fft_sdfg(
    node: FourierTransform, parent_state: SDFGState, parent_sdfg: SDFG, call: VendorCall, backend: str, symmetric: SDFG
) -> SDFG:
    """``symmetric`` while the entry check's ``node.premise_guard`` is 0, else the complex transform: the version
    sits at the call, so the loops around it keep their schedule."""
    flags = (node.input_real, node.input_hermitian)
    node.input_real = node.input_hermitian = False
    try:
        plain = vendor_fft_sdfg(node, parent_state, parent_sdfg, call, backend)
    finally:
        node.input_real, node.input_hermitian = flags
    sdfg = SDFG(f"{node.label}_checked")
    for name in ("_inp", "_out"):
        sdfg.add_datadesc(name, copy.deepcopy(symmetric.arrays[name]))
    sdfg.add_symbol(node.premise_guard, dtypes.int64)
    for inner in (symmetric, plain):
        for name in sorted(inner.free_symbols - sdfg.symbols.keys()):
            sdfg.add_symbol(name, inner.symbols.get(name, dtypes.int64))
    branches = cfg_state.ConditionalBlock("premise_checked")
    sdfg.add_node(branches, is_start_block=True)
    for condition, inner in ((f"{node.premise_guard} == 0", symmetric), (None, plain)):
        region = cfg_state.ControlFlowRegion(f"{inner.name}_region")
        state = region.add_state(is_start_block=True)
        nest = state.add_nested_sdfg(inner, {"_inp"}, {"_out"})
        state.add_edge(state.add_read("_inp"), None, nest, "_inp", Memlet.from_array("_inp", sdfg.arrays["_inp"]))
        state.add_edge(nest, "_out", state.add_write("_out"), None, Memlet.from_array("_out", sdfg.arrays["_out"]))
        branches.add_branch(condition, region)
    return sdfg


def symmetric_fft_sdfg(
    node: FourierTransform, parent_state: SDFGState, parent_sdfg: SDFG, call: VendorCall, transform: FFTTransform
) -> SDFG | None:
    """A complex transform whose input premise halves it: the real-to-complex transform of a real input, mirrored to
    the full spectrum, or the complex-to-real transform of a conjugate-symmetric input's half spectrum, widened back
    to complex. ``None`` when no premise applies or the vendor cannot plan the half-spectrum layout.

    :param transform: The complex transform the node asks for.
    """
    from dace.libraries.fft import hermitian  # Local: hermitian imports these nodes, a module level import cycles
    from dace.libraries.fft.algorithms.dft import in_floating_point, is_unit, real_of  # avoid loop

    # The flags may predate the lowering (canonicalize marks at ingest); otherwise read HERMITIAN here.
    hermitian.ensure_hermitian_marks(parent_sdfg)
    src, out, axes, inverse = transform.src, transform.out, transform.axes, transform.inverse
    applies = node.input_hermitian if inverse else node.input_real
    if not applies or node.half_spectrum or src.dtype not in COMPLEX_TYPES or out.dtype != src.dtype:
        return None
    shape = list(out.shape)
    if list(src.shape) != shape:
        return None
    last = axes[-1]
    half_shape = list(shape)
    half_shape[last] = symbolic.py_floor(shape[last], 2) + 1
    real_type = real_of(src.dtype)
    lifetime = call_scratch_lifetime(node, parent_state, parent_sdfg, *shape)
    storage = scratch_storage(out.storage, lifetime)
    real_desc = data.Array(real_type, shape, storage=storage, transient=True, lifetime=lifetime)
    half_desc = data.Array(src.dtype, half_shape, storage=storage, transient=True, lifetime=lifetime)
    signal, spectrum = (half_desc, real_desc) if inverse else (real_desc, half_desc)
    tasklet = call(FFTTransform(signal, spectrum, axes, inverse, True))
    if tasklet is None:
        return None

    sdfg = SDFG(f"{node.label}_{'c2r' if inverse else 'r2c'}")
    for name, desc in (("_inp", src), ("_out", out)):
        sdfg.add_array(name, desc.shape, desc.dtype, storage=desc.storage, strides=desc.strides, offset=desc.offset)
    sdfg.add_datadesc("__realpart", real_desc)
    sdfg.add_datadesc("__half", half_desc)
    if out.storage == dtypes.StorageType.GPU_Global:
        schedule = dtypes.ScheduleType.GPU_Device
    elif cpu_transfer_parallelizes(node, parent_state, out.total_size):
        schedule = dtypes.ScheduleType.CPU_Multicore
    else:
        schedule = dtypes.ScheduleType.Sequential
    float_name = f"dace.{real_type.to_string()}"
    scale = "" if is_unit(node.factor) else f" * {float_name}({symbolic.symstr(in_floating_point(node.factor))})"
    complex_name = f"dace.{src.dtype.to_string()}"

    # Both extents have the rank of ``shape``, so its parameters serve every map
    params = free_parameters([f"__i{d}" for d in range(len(shape))], [*sdfg.arrays.values(), node])
    index = ", ".join(params)

    def mapped(after: SDFGState | None, label: str, extents: list, inputs: dict, code: str, dst: str) -> SDFGState:
        state = sdfg.add_state(label, is_start_block=True) if after is None else sdfg.add_state_after(after, label)
        ranges = {p: f"0:{symbolic.symstr(e)}" for p, e in zip(params, extents)}
        state.add_mapped_tasklet(
            label, ranges, inputs, code, {"o": Memlet(f"{dst}[{index}]")}, schedule=schedule, external_edges=True
        )
        return state

    signal_name, spectrum_name = ("__half", "__realpart") if inverse else ("__realpart", "__half")
    if inverse:
        # The half spectrum is the first n // 2 + 1 points of the last transformed axis, read where they lie
        first = mapped(None, "stage_half", half_shape, {"i": Memlet(f"_inp[{index}]")}, f"o = i{scale}", "__half")
    else:
        first = mapped(None, "stage_real", shape, {"i": Memlet(f"_inp[{index}]")}, f"o = i.real{scale}", "__realpart")
    state = sdfg.add_state_after(first, "fft")
    state.add_edge(state.add_read(signal_name), None, tasklet, "__in", Memlet.from_array(signal_name, signal))
    state.add_edge(tasklet, "__out", state.add_write(spectrum_name), None, Memlet.from_array(spectrum_name, spectrum))
    if inverse:
        mapped(state, "widen", shape, {"i": Memlet(f"__realpart[{index}]")}, f"o = {complex_name}(i, 0.0)", "_out")
    else:
        # X[k] on the stored half, conj X[-k] (every transformed axis negated modulo its extent) on the rest
        mirrored = ", ".join(
            f"({symbolic.symstr(e)} - {p}) % ({symbolic.symstr(e)})" if d in axes else p
            for d, (p, e) in enumerate(zip(params, shape))
        )
        stored = f"({symbolic.symstr(shape[last])}) // 2"
        code = f"if {params[last]} <= {stored}:\n    o = h[{index}]\nelse:\n    o = conj(h[{mirrored}])"
        mapped(state, "mirror", shape, {"h": Memlet.from_array("__half", half_desc)}, code, "_out")
    declare_parent_symbols(sdfg, parent_sdfg, [node.factor], parent_state, node)
    return sdfg


def dense_block_order(
    descs: Sequence[data.Data], axes: Sequence[int]
) -> tuple[list[int], list[symbolic.SymbolicType]] | None:
    """An order of ``axes``, slowest first, in which every descriptor lays them out as one dense block.

    Compared through :func:`~dace.symbolic.relax_ipow`, since canonicalization respells a packed stride ``N**2`` as
    ``ipow(N, 2)``.

    :param descs: The descriptors, all sharing the order (a plan maps one logical axis on both sides).
    :param axes: The axes.
    :return: The order and each descriptor's element stride, or ``None``.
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


def plan_cache(plan_type: str, field: str) -> str:
    """The plan cache the code calls: the program state's ``field``, or a per-unit static cache in a CPF unit, which
    has no program state."""
    return f"dace::fft::Plans<{plan_type}>()" if cpf_lowering.standalone() else f"__state->{field}"


def fftw3_call(transform: FFTTransform, threaded: bool | None = None) -> nodes.Tasklet | None:
    """One FFTW guru64 plan over the transformed axes, the others its ``howmany`` batch, cached per program.

    Any rank, axis set and strided view is one plan; one buffer on both connectors is FFTW's in-place transform.

    :param transform: The transform.
    :param threaded: Whether the planner threads; ``None`` asks the FFTW3 install.
    :return: The tasklet, or ``None`` if FFTW cannot plan the layout.
    """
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
        return [sym2cpp(extent), sym2cpp(istride), sym2cpp(ostride)]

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

    slices = dict(zip(looped, free_parameters([f"__b{d}" for d in looped], [src, out])))
    loop_open = "".join(f"for (long long {b} = 0; {b} < {sym2cpp(src.shape[d])}; ++{b}) " for d, b in slices.items())
    in_offset = "".join(f" + {b} * ({sym2cpp(src.strides[d])})" for d, b in slices.items())
    out_offset = "".join(f" + {b} * ({sym2cpp(out.strides[d])})" for d, b in slices.items())
    # Slices of the planned arrays have any alignment; a whole array keeps the planned one, part of the key.
    flags = "FFTW_ESTIMATE | FFTW_UNALIGNED" if looped else "FFTW_ESTIMATE"
    alignment = (
        "0, 0"
        if looped
        else "(long long)(reinterpret_cast<uintptr_t>(__in) % 64), (long long)(reinterpret_cast<uintptr_t>(__out) % 64)"
    )
    sign = f"{'FFTW_BACKWARD' if transform.inverse else 'FFTW_FORWARD'}, " if kind == "dft" else ""
    # Unloading a program would unmap FFTW's threads library under the solvers it registered in libfftw3 (MKL has none)
    pin = (
        f"static const int __threads_pinned = dace::fft::PinLibraryOf(reinterpret_cast<void *>(&{prefix}_init_threads));"
        " (void)__threads_pinned;\n"
        if threaded is None
        else ""
    )
    # A CPF unit plans threaded whatever this machine's install carries: its caller links the threaded companion
    threaded = (cpf_lowering.standalone() or fftw3.threaded(transform.double)) if threaded is None else threaded
    # A threaded FFTW plans for as much of the program's OpenMP team as its size pays for, or for one thread inside a
    # parallel region. Only a new plan, under the cache's lock, initializes the threads, which FFTW allows repeatedly.
    team = f"{prefix}_init_threads();\n{pin}{prefix}_plan_with_nthreads(__threads);" if threaded else ""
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
    # An empty transform is numpy's empty result, and the planners return no plan for it
    empty = " || ".join(f"({sym2cpp(n)}) == 0" for n in (*transform.lengths, *(src.shape[d] for d in batch)))
    plan = (
        f"{prefix}_plan_guru64_{kind}({len(dims)}, __dims, {len(howmany)}, {'__howmany' if howmany else 'NULL'}, "
        f"({in_t} *)__in, ({out_t} *)__out, {sign}{flags})"
    )
    execute = f"{loop_open}{prefix}_execute_{kind}(__plan, ({in_t} *)__in{in_offset}, ({out_t} *)__out{out_offset});"
    if cpf_lowering.standalone_c():
        # C has no templated plan cache: each call site keeps a table of its plans, kind, sign, rank and flags fixed
        # by the site, the rest the key. Lookup and planning share one lock, since FFTW's planner is not thread-safe;
        # the new-array execute runs outside it. A cached plan lives until the process ends, so no thread destroys a
        # plan another executes; past the table's slots, a call destroys the plan it made.
        threads_c = (
            f"static int __threads_ready = 0;\n"
            f"        if (!__threads_ready) __threads_ready = {prefix}_init_threads();\n"
            f"        {prefix}_plan_with_nthreads(__threads);\n        "
            if threaded
            else ""
        )
        # A plan runs on new arrays of its planned alignment only, unless planned FFTW_UNALIGNED
        aligned = (
            "0, 0"
            if looped
            else f"(long long){prefix}_alignment_of(({real_t} *)__in), (long long){prefix}_alignment_of(({real_t} *)__out)"
        )
        key_c = f"{key}, (long long)((const void *)__in == (const void *)__out), (long long)__threads, {aligned}"
        code = f"""
    if (!({empty})) {{
    {iodims("__dims", dims)}
    {iodims("__howmany", howmany)}
    const int __threads = {threads};
    const long long __key[] = {{{key_c}}};
    static struct {{ long long key[sizeof __key / sizeof __key[0]]; {prefix}_plan plan; }} __plans[{FFTW_C_PLANS_PER_CALL}];
    static int __planned = 0;
    {prefix}_plan __plan = NULL;
    int __cached = 0;
    #pragma omp critical(dace_fftw_planner)
    {{
        for (int __p = 0; __p < __planned && !__cached; ++__p) {{
            if (memcmp(__plans[__p].key, __key, sizeof __key) == 0) {{
                __plan = __plans[__p].plan;
                __cached = 1;
            }}
        }}
        if (!__cached) {{
        {threads_c}__plan = {plan};
        if (__plan && __planned < {FFTW_C_PLANS_PER_CALL}) {{
            memcpy(__plans[__planned].key, __key, sizeof __key);
            __plans[__planned++].plan = __plan;
            __cached = 1;
        }}
        }}
    }}
    if (!__plan)
        throw std::runtime_error("FFTW returned no plan for this transform layout");
    {execute}
    if (!__cached) {{
        #pragma omp critical(dace_fftw_planner)
        {prefix}_destroy_plan(__plan);
    }}
    }}
    """
    else:
        code = f"""
    if (!({empty})) {{
    {iodims("__dims", dims)}
    {iodims("__howmany", howmany)}
    const int __threads = {threads};
    {prefix}_plan __plan = {plan_cache(f"{prefix}_plan", f"{prefix}_plans")}.Get(
        {{{key}, (long long)((const void *)__in == (const void *)__out), (long long)__threads, {alignment}}},
        {prefix}_destroy_plan, [&] {{
            {team}
            {prefix}_plan __made = {plan};
            if (!__made)
                throw std::runtime_error("FFTW returned no plan for this transform layout");
            return __made;
        }});
    {execute}
    }}
    """
    return nodes.Tasklet(
        f"fftw3_{'i' if transform.inverse else ''}fft",
        *pointer_connectors(transform),
        code,
        language=dtypes.Language.CPP,
    )


class GPUFFTLayout(NamedTuple):
    """One ``MakePlanMany`` plan: the lengths in plan order, each side's embed, element stride and batch
    distance, and the batch count.
    """

    lengths: list[symbolic.SymbolicType]
    in_embed: list[symbolic.SymbolicType]
    in_stride: symbolic.SymbolicType
    in_distance: symbolic.SymbolicType
    out_embed: list[symbolic.SymbolicType]
    out_stride: symbolic.SymbolicType
    out_distance: symbolic.SymbolicType
    batch: symbolic.SymbolicType


def gpu_fft_layout(transform: FFTTransform) -> GPUFFTLayout | None:
    """``transform`` as one ``MakePlanMany`` plan.

    Each side's transformed axes must be one dense block under one element stride and its other axes one block under
    one batch distance, in an axis order both sides share; a half-spectrum axis must stay last.

    :param transform: The transform.
    :return: The layout, or ``None``.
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
    return GPUFFTLayout(
        [lengths[a] for a in order],
        [src.shape[a] for a in order],
        istride,
        idist,
        [out.shape[a] for a in order],
        ostride,
        odist,
        batch,
    )


def cufft_call(transform: FFTTransform) -> nodes.Tasklet | None:
    """The cuFFT call: a ``MakePlanMany64`` plan, cached per program and run on the SDFG's stream.

    :param transform: The transform.
    :return: The tasklet, or ``None`` if one plan cannot cover the layout.
    """

    layout = gpu_fft_layout(transform)
    if layout is None:
        return None
    rank = len(layout.lengths)
    key = [
        sym2cpp(e)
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
        "auto __check = [](const char *what, cufftResult result) { "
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
    cufftHandle __plan = {plan_cache("cufftHandle", "cufft_plans")}.Get({{std::begin(__key), std::end(__key)}}, [](cufftHandle plan) {{
        cufftDestroy(plan);
    }}, [&] {{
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
        *pointer_connectors(transform),
        code,
        language=dtypes.Language.CPP,
    )


class ExpandFFTW3(xf.ExpandTransformation):
    """CPU FFTW3 backend: any rank, axes, strides, real or complex input, any ``norm``."""

    environments = [env.FFTW3]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return vendor_unsupported(node, state, sdfg, fftw3_call, "FFTW3")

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

    environments = [env.cuFFT]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return vendor_unsupported(node, state, sdfg, cufft_call, "cuFFT")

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
    library.register_expansion(node_type, "hipFFT")(
        hip_dialect.hip_expansion(f"hipFFT{node_type.__name__}Expansion", cuda_expansion, env.hipFFT, hip_dialect.FFT)
    )


class ExpandMKL(xf.ExpandTransformation):
    """MKL backend: the FFTW3 expansion's code against MKL's FFTW3 interface, whose planner always threads."""

    environments = [env.MKLFFTW3]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return vendor_unsupported(node, state, sdfg, functools.partial(fftw3_call, threaded=True), "MKL")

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
    from dace.libraries.fft.algorithms.dft import in_floating_point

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
        f"{'true' if isinstance(node, IFFT) else 'false'}, ({real})({sym2cpp(in_floating_point(node.factor))}), "
        f"{BLOCK_COLLECTIVE_THREADS});"
    )
    sdfg = SDFG(f"{node.label}_block")
    sdfg.add_datadesc("_inp", src)
    sdfg.add_datadesc("_out", out)
    declare_parent_symbols(sdfg, parent_sdfg, [node.factor], parent_state, node)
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


def connector_view(desc: data.Data, subset) -> data.Data:
    """``desc`` as a memlet on ``subset`` shows it to the node: the subset's extents, each stride times its step.

    :param desc: The array the memlet names.
    :param subset: The memlet's subset of it.
    :return: ``desc`` itself for a whole-array memlet.
    """
    if not isinstance(desc, data.Array) or subset is None:
        return desc
    if subset.size() == list(desc.shape) and all(symbolic.equal(bounds[2], 1) is True for bounds in subset.ndrange()):
        return desc
    return data.Array(desc.dtype, subset.size(), storage=desc.storage, strides=stepped_strides(desc, subset))


def input_and_output(state: SDFGState, sdfg: SDFG, node: nodes.LibraryNode) -> tuple[data.Data, data.Data]:
    """The node's input and output as its memlets show them: a subset of an array is a view of its extents."""
    inp, out = sdutil.in_edge_with_name(node, state, "_inp"), sdutil.out_edge_with_name(node, state, "_out")
    return (
        connector_view(sdfg.arrays[inp.data.data], inp.data.subset),
        connector_view(sdfg.arrays[out.data.data], out.data.subset),
    )


block_reduce.BLOCK_REFUSALS[FourierTransform] = block_refusal
