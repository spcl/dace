# Copyright 2019-2025 ETH Zurich and the DaCe authors. All rights reserved.
"""
Contains replacements of Python mathematical operations.
"""

from numbers import Number

from dace import SDFG, SDFGState, dtypes, symbolic
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python.replacements.utils import ProgramVisitor, complex_to_scalar, simple_call


@oprepo.replaces("exp")
@oprepo.replaces("dace.exp")
@oprepo.replaces("numpy.exp")
@oprepo.replaces("math.exp")
def _exp(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, input: str):
    return simple_call(pv, sdfg, state, input, "exp")


@oprepo.replaces("sin")
@oprepo.replaces("dace.sin")
@oprepo.replaces("numpy.sin")
@oprepo.replaces("math.sin")
def _sin(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, input: str):
    return simple_call(pv, sdfg, state, input, "sin")


@oprepo.replaces("cos")
@oprepo.replaces("dace.cos")
@oprepo.replaces("numpy.cos")
@oprepo.replaces("math.cos")
def _cos(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, input: str):
    return simple_call(pv, sdfg, state, input, "cos")


@oprepo.replaces("tanh")
@oprepo.replaces("dace.tanh")
@oprepo.replaces("math.tanh")
def _tanh(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, input: str):
    return simple_call(pv, sdfg, state, input, "tanh")


@oprepo.replaces("sqrt")
@oprepo.replaces("dace.sqrt")
@oprepo.replaces("numpy.sqrt")
@oprepo.replaces("math.sqrt")
def _sqrt(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, input: str):
    return simple_call(pv, sdfg, state, input, "sqrt")


@oprepo.replaces("log")
@oprepo.replaces("dace.log")
@oprepo.replaces("numpy.log")
@oprepo.replaces("math.log")
def _log(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, input: str):
    return simple_call(pv, sdfg, state, input, "log")


@oprepo.replaces("log10")
@oprepo.replaces("dace.log10")
@oprepo.replaces("math.log10")
def _log10(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, input: str):
    return simple_call(pv, sdfg, state, input, "log10")


@oprepo.replaces("math.floor")
def _floor(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, input: str):
    return simple_call(pv, sdfg, state, input, "floor", restype=dtypes.typeclass(int))


@oprepo.replaces("math.ceil")
def _ceil(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, input: str):
    return simple_call(pv, sdfg, state, input, "ceil", restype=dtypes.typeclass(int))


@oprepo.replaces("conj")
@oprepo.replaces("dace.conj")
@oprepo.replaces("numpy.conj")
def _conj(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, input: str):
    return simple_call(pv, sdfg, state, input, "conj")


@oprepo.replaces("real")
@oprepo.replaces("dace.real")
@oprepo.replaces("numpy.real")
def _real(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, input: str):
    # The parts of complex numbers are attributes (member functions in C++); a real number is its own real part
    inptype = sdfg.arrays[input].dtype
    expr = "{}.real" if inptype.is_complex() else "{}"
    return simple_call(pv, sdfg, state, input, "real", complex_to_scalar(inptype), expr)


@oprepo.replaces("imag")
@oprepo.replaces("dace.imag")
@oprepo.replaces("numpy.imag")
def _imag(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, input: str):
    inptype = sdfg.arrays[input].dtype
    expr = "{}.imag" if inptype.is_complex() else f"dace.{inptype.to_string()}(0)"
    return simple_call(pv, sdfg, state, input, "imag", complex_to_scalar(inptype), expr)


@oprepo.replaces_attribute("Array", "real")
@oprepo.replaces_attribute("Scalar", "real")
@oprepo.replaces_attribute("View", "real")
def _ndarray_real(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, arr: str) -> str:
    return _real(pv, sdfg, state, arr)


@oprepo.replaces_attribute("Array", "imag")
@oprepo.replaces_attribute("Scalar", "imag")
@oprepo.replaces_attribute("View", "imag")
def _ndarray_imag(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, arr: str) -> str:
    return _imag(pv, sdfg, state, arr)


@oprepo.replaces_method("Array", "conj")
@oprepo.replaces_method("Scalar", "conj")
@oprepo.replaces_method("View", "conj")
def _ndarray_conj(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, arr: str) -> str:
    from dace.frontend.python.replacements.ufunc import implement_ufunc

    return implement_ufunc(pv, None, sdfg, state, "conj", [arr], {})[0]


@oprepo.replaces("abs")
def _abs(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, input: str | Number | symbolic.symbol):
    return simple_call(pv, sdfg, state, input, "abs")


@oprepo.replaces("round")
def _round(pv: ProgramVisitor, sdfg: SDFG, state: SDFGState, input: str | Number | symbolic.symbol):
    return simple_call(pv, sdfg, state, input, "round", dtypes.typeclass(int))


# -------------------------------------------------------------------- #
#  Descriptor inference for math attributes (schedule-tree frontend)     #
# -------------------------------------------------------------------- #

from dace.frontend.python.replacements.utils import complex_to_scalar as _complex_to_scalar

from dace import data
from dace.frontend.common.op_repository import infers_attribute_descriptor


def _infer_attr_real(self_desc):
    out_dtype = _complex_to_scalar(self_desc.dtype)
    if isinstance(self_desc, data.Scalar):
        return data.Scalar(out_dtype)
    return data.Array(out_dtype, list(self_desc.shape), transient=True)


def _infer_attr_imag(self_desc):
    out_dtype = _complex_to_scalar(self_desc.dtype)
    if isinstance(self_desc, data.Scalar):
        return data.Scalar(out_dtype)
    return data.Array(out_dtype, list(self_desc.shape), transient=True)


for _cls in ("Array", "Scalar", "View"):
    infers_attribute_descriptor(_cls, "real")(_infer_attr_real)
    infers_attribute_descriptor(_cls, "imag")(_infer_attr_imag)
