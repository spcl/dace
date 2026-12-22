# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Contains replacements for the Discrete Fourier Transform numpy package (numpy.fft)
"""

from collections.abc import Sequence

import sympy as sp

from dace import SDFG, Memlet, SDFGState, data, dtypes, nodes, symbolic
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python.common import StringLiteral
from dace.frontend.python.replacements.array_manipulation import _numpy_roll as numpy_roll
from dace.frontend.python.replacements.utils import ProgramVisitor
from dace.libraries.standard.nodes.fill import node as fill

BACKWARD = StringLiteral("backward")


def as_list(value) -> list | None:
    """``value`` as a list; ``None`` stays ``None``.

    :param value: ``None``, a sequence, or one value.
    :return: The list, or ``None``.
    """
    if value is None:
        return None
    return list(value) if isinstance(value, (list, tuple)) else [value]


def scalar_argument(value):
    """A scalar argument the frontend may pass as a one-element list (``N % 16`` evaluates to ``[Mod(N, 16)]``).

    :param value: The argument.
    :return: The scalar.
    """
    return value[0] if isinstance(value, (list, tuple)) and len(value) == 1 else value


def fft_norm_factor(norm: StringLiteral | None, size: symbolic.SymbolicType, inverse: bool) -> symbolic.SymbolicType:
    """The factor numpy scales a transform by.

    :param norm: ``"backward"`` (or ``None``), ``"ortho"`` or ``"forward"``.
    :param size: The number of transformed elements.
    :param inverse: Whether the transform is the inverse one.
    :return: The scaling factor.
    """
    if norm == "forward":
        return 1 if inverse else 1 / size
    if norm is None or norm == "backward":
        return 1 / size if inverse else 1
    if norm == "ortho":
        return sp.sqrt(1 / size)
    raise ValueError('norm argument can only be one of "forward", "backward", or "ortho".')


def crop_or_zero_pad(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, shape: list) -> nodes.AccessNode:
    """Copies ``a`` cropped or zero-padded to ``shape`` (numpy's ``n`` and ``s``).

    :param a: The input array.
    :param shape: The shape of the copy.
    :return: The access node the copy writes; the transform reads it, so dataflow orders the two.
    """
    desc = sdfg.arrays[a]
    name = pv.add_temp_transient(shape, desc.dtype, storage=desc.storage)[0]
    padded = any(symbolic.equal(sp.Min(new, old), new) is not True for new, old in zip(shape, desc.shape))
    overlap = ", ".join(f"0:{symbolic.symstr(sp.Min(new, old))}" for new, old in zip(shape, desc.shape))
    if padded:
        # The padding is zero: a fill of the whole copy in a state before the overlap is copied over it
        zero = state.parent_graph.add_state_before(state, f"{name}_zero")
        zeros = fill.FillLibraryNode("resize_zero", value=0)
        zero.add_edge(
            zeros,
            fill.FillLibraryNode.OUTPUT_CONNECTOR_NAME,
            zero.add_write(name),
            None,
            Memlet.from_array(name, sdfg.arrays[name]),
        )
    written = state.add_write(name)
    state.add_nedge(state.add_read(a), written, Memlet(data=a, subset=overlap, other_subset=overlap))
    return written


def add_fft_node(
    pv: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    a: str,
    axes: Sequence[int] | None,
    lengths: Sequence | None,
    norm: StringLiteral,
    inverse: bool,
    half_spectrum: bool,
) -> str:
    """Adds one FFT or IFFT library node: numpy's ``fft``, ``rfft``, ``fftn`` and their inverses.

    :param a: The input array.
    :param axes: The transformed axes, ``None`` for all.
    :param lengths: The transform lengths the input is cropped or zero-padded to, ``None`` for its extents.
    :param norm: numpy's ``norm`` argument.
    :param inverse: Whether to add an IFFT.
    :param half_spectrum: Keep only the non-negative frequencies of the last axis (``rfft``, ``irfft``).
    :return: The name of the output array.
    """
    from dace.libraries.fft.algorithms.dft import complex_of, real_of  # Avoid import loops
    from dace.libraries.fft.nodes import FFT, IFFT
    from dace.libraries.fft.nodes.fft import normalize_fft_axes

    if not isinstance(a, str) or a not in sdfg.arrays:
        raise ValueError("Input must be a valid array")
    desc = sdfg.arrays[a]
    rank = len(desc.shape)
    transformed = normalize_fft_axes(rank, axes)
    if not transformed:
        raise NotImplementedError("A Fourier transform over no axes (a copy) is not supported")
    if half_spectrum and not inverse and desc.dtype in (dtypes.complex64, dtypes.complex128):
        raise TypeError(f"numpy.fft.rfft takes a real input, got {desc.dtype}")
    if lengths is None:
        lengths = [desc.shape[axis] for axis in transformed]
        if half_spectrum and inverse:
            lengths[-1] = 2 * (desc.shape[transformed[-1]] - 1)
    elif len(lengths) != len(transformed):
        raise ValueError(f"{len(lengths)} transform lengths for {len(transformed)} axes")
    lengths = [symbolic.pystr_to_symbolic(n) for n in lengths]
    stored = sp.floor(lengths[-1] / 2) + 1

    in_shape, out_shape = list(desc.shape), list(desc.shape)
    for axis, length in zip(transformed, lengths):
        in_shape[axis] = out_shape[axis] = length
    if half_spectrum:
        (in_shape if inverse else out_shape)[transformed[-1]] = stored
    source = None
    if any(symbolic.equal(new, old) is not True for new, old in zip(in_shape, desc.shape)):
        source = crop_or_zero_pad(pv, sdfg, state, a, in_shape)
        a, desc = source.data, sdfg.arrays[source.data]

    complex_type = complex_of(desc.dtype)
    out_type = real_of(complex_type) if half_spectrum and inverse else complex_type
    every_axis = transformed == list(range(rank)) or (not half_spectrum and sorted(transformed) == list(range(rank)))
    node = (IFFT if inverse else FFT)(
        "ifft" if inverse else "fft", axes=None if every_axis else transformed, half_spectrum=half_spectrum
    )
    size = 1
    for length in lengths:
        size = size * length
    node.factor = fft_norm_factor(norm, size, inverse)

    # The output keeps the input's layout where the shapes agree, so a vendor plans the two alike. NOT for a
    # View: cloning its descriptor makes the output a View that views nothing.
    if out_shape == list(desc.shape) and not isinstance(desc, data.View):
        name, odesc = sdfg.add_temp_transient_like(desc, out_type, name=pv.get_target_name())
    else:
        name, odesc = sdfg.add_transient(
            pv.get_target_name(), out_shape, out_type, storage=desc.storage, find_new_name=True
        )
    state.add_edge(source or state.add_read(a), None, node, "_inp", Memlet.from_array(a, desc))
    state.add_edge(node, "_out", state.add_write(name), None, Memlet.from_array(name, odesc))
    return name


def fftn_axes(a_rank: int, s: Sequence | None, axes: Sequence[int] | None) -> list[int] | None:
    """numpy's ``fftn`` axes: ``axes``, else the last ``len(s)`` axes, else ``None`` (all).

    :param a_rank: The rank of the input.
    :param s: numpy's ``s`` argument.
    :param axes: numpy's ``axes`` argument.
    :return: The axes, or ``None``.
    """
    if axes is None and s is not None:
        return list(range(a_rank - len(s), a_rank))
    return axes


def add_fftn_node(
    pv: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    a: str,
    s,
    axes,
    norm: StringLiteral,
    inverse: bool,
    half_spectrum: bool,
) -> str:
    if not isinstance(a, str) or a not in sdfg.arrays:
        raise ValueError("Input must be a valid array")
    s, axes = as_list(s), as_list(axes)
    return add_fft_node(
        pv, sdfg, state, a, fftn_axes(len(sdfg.arrays[a].shape), s, axes), s, norm, inverse, half_spectrum
    )


def add_fft1d_node(
    pv: ProgramVisitor,
    sdfg: SDFG,
    state: SDFGState,
    a: str,
    n,
    axis: int,
    norm: StringLiteral,
    inverse: bool,
    half_spectrum: bool,
) -> str:
    return add_fft_node(
        pv, sdfg, state, a, [axis], None if n is None else [scalar_argument(n)], norm, inverse, half_spectrum
    )


@oprepo.replaces("numpy.fft.fft")
def numpy_fft(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, n=None, axis=-1, norm=BACKWARD):
    return add_fft1d_node(pv, sdfg, state, a, n, axis, norm, inverse=False, half_spectrum=False)


@oprepo.replaces("numpy.fft.ifft")
def numpy_ifft(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, n=None, axis=-1, norm=BACKWARD):
    return add_fft1d_node(pv, sdfg, state, a, n, axis, norm, inverse=True, half_spectrum=False)


@oprepo.replaces("numpy.fft.rfft")
def numpy_rfft(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, n=None, axis=-1, norm=BACKWARD):
    return add_fft1d_node(pv, sdfg, state, a, n, axis, norm, inverse=False, half_spectrum=True)


@oprepo.replaces("numpy.fft.irfft")
def numpy_irfft(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, n=None, axis=-1, norm=BACKWARD):
    return add_fft1d_node(pv, sdfg, state, a, n, axis, norm, inverse=True, half_spectrum=True)


@oprepo.replaces("numpy.fft.fftn")
def numpy_fftn(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, s=None, axes=None, norm=BACKWARD):
    return add_fftn_node(pv, sdfg, state, a, s, axes, norm, inverse=False, half_spectrum=False)


@oprepo.replaces("numpy.fft.ifftn")
def numpy_ifftn(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, s=None, axes=None, norm=BACKWARD):
    return add_fftn_node(pv, sdfg, state, a, s, axes, norm, inverse=True, half_spectrum=False)


@oprepo.replaces("numpy.fft.rfftn")
def numpy_rfftn(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, s=None, axes=None, norm=BACKWARD):
    return add_fftn_node(pv, sdfg, state, a, s, axes, norm, inverse=False, half_spectrum=True)


@oprepo.replaces("numpy.fft.irfftn")
def numpy_irfftn(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, s=None, axes=None, norm=BACKWARD):
    return add_fftn_node(pv, sdfg, state, a, s, axes, norm, inverse=True, half_spectrum=True)


@oprepo.replaces("numpy.fft.fft2")
def numpy_fft2(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, s=None, axes=(-2, -1), norm=BACKWARD):
    return add_fftn_node(pv, sdfg, state, a, s, axes, norm, inverse=False, half_spectrum=False)


@oprepo.replaces("numpy.fft.ifft2")
def numpy_ifft2(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, s=None, axes=(-2, -1), norm=BACKWARD):
    return add_fftn_node(pv, sdfg, state, a, s, axes, norm, inverse=True, half_spectrum=False)


@oprepo.replaces("numpy.fft.rfft2")
def numpy_rfft2(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, s=None, axes=(-2, -1), norm=BACKWARD):
    return add_fftn_node(pv, sdfg, state, a, s, axes, norm, inverse=False, half_spectrum=True)


@oprepo.replaces("numpy.fft.irfft2")
def numpy_irfft2(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, a: str, s=None, axes=(-2, -1), norm=BACKWARD):
    return add_fftn_node(pv, sdfg, state, a, s, axes, norm, inverse=True, half_spectrum=True)


def add_fftshift(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, x: str, axes, inverse: bool) -> str:
    """``numpy.fft.fftshift`` (``ifftshift``): rolls each axis by half its extent, rounded down (up).

    :param x: The input array.
    :param axes: The rolled axes, ``None`` for all.
    :param inverse: Whether to add ``ifftshift``.
    :return: The name of the output array.
    """
    desc = sdfg.arrays[x]
    axes = list(range(len(desc.shape))) if axes is None else as_list(axes)
    halves = [sp.floor(desc.shape[axis] / 2) for axis in axes]
    return numpy_roll(pv, sdfg, state, x, [-half if inverse else half for half in halves], axes)


@oprepo.replaces("numpy.fft.fftshift")
def numpy_fftshift(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, x: str, axes=None):
    return add_fftshift(pv, sdfg, state, x, axes, inverse=False)


@oprepo.replaces("numpy.fft.ifftshift")
def numpy_ifftshift(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, x: str, axes=None):
    return add_fftshift(pv, sdfg, state, x, axes, inverse=True)


def add_fft_frequencies(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, n, d, half_spectrum: bool) -> str:
    """``numpy.fft.fftfreq`` (``rfftfreq``): the sample frequencies of an ``n``-point transform.

    :param n: The transform length.
    :param d: The sample spacing.
    :param half_spectrum: Only the non-negative frequencies (``rfftfreq``).
    :return: The name of the output array.
    """
    if isinstance(d, str):
        raise NotImplementedError("numpy.fft.fftfreq with a spacing computed at runtime")
    n = symbolic.pystr_to_symbolic(scalar_argument(n))
    count = sp.floor(n / 2) + 1 if half_spectrum else n
    name = pv.add_temp_transient([count], dtypes.float64)[0]
    length = symbolic.symstr(n)
    # numpy's order: the non-negative frequencies, then the negative ones, each half its own map
    spacing = f"({float(d)!r} * float64({length}))"
    halves = [("0", symbolic.symstr(count), "__i")]
    if not half_spectrum:
        middle = symbolic.symstr(symbolic.int_floor(n + 1, 2))
        halves = [("0", middle, "__i"), (middle, length, f"__i - {length}")]
    for start, stop, index in halves:
        state.add_mapped_tasklet(
            "frequencies",
            {"__i": f"{start}:{stop}"},
            {},
            f"o = float64({index}) / {spacing}",
            {"o": Memlet(data=name, subset="__i")},
            external_edges=True,
        )
    return name


@oprepo.replaces("numpy.fft.fftfreq")
def numpy_fftfreq(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, n, d=1.0):
    return add_fft_frequencies(pv, sdfg, state, n, d, half_spectrum=False)


@oprepo.replaces("numpy.fft.rfftfreq")
def numpy_rfftfreq(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, n, d=1.0):
    return add_fft_frequencies(pv, sdfg, state, n, d, half_spectrum=True)


# -------------------------------------------------------------------- #
#  Descriptor inference for FFT (schedule-tree frontend)               #
# -------------------------------------------------------------------- #

from dace.frontend.common.op_repository import infers_descriptor
from dace.frontend.python.replacements.type_inference import _get_desc


def infer_fft1d_descriptor(input_descs, a, n, axis) -> data.Array | None:
    """The result of a full-spectrum, one-dimensional transform (see :func:`add_fft_node`)."""
    from dace.libraries.fft.algorithms.dft import complex_of  # Avoid import loops

    desc = _get_desc(input_descs, a)
    if not isinstance(desc, data.Array):
        return None
    shape = list(desc.shape)
    if n is not None:
        shape[axis] = scalar_argument(n)
    return data.Array(complex_of(desc.dtype), shape, transient=True)


@infers_descriptor("numpy.fft.fft")
@infers_descriptor("numpy.fft.ifft")
def _infer_fft(input_descs, a, n=None, axis=-1, norm=BACKWARD):
    return infer_fft1d_descriptor(input_descs, a, n, axis)
