# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Lowering of functions that create arrays (``numpy.zeros``, ``numpy.full_like``, ``numpy.arange``, etc.) and streams. The
call rule has already created the container, so this module only emits its contents.
"""

import ast

from dace.frontend.python.nextgen.common import sdfg_expression
from dace.frontend.python.nextgen.lowering.access import DataAccess, resolve_access
from dace.frontend.python.nextgen.lowering.mechanisms import elementwise
from dace.frontend.python.nextgen.lowering.registry import LoweringState
from dace.memlet import Memlet
from dace.sdfg.analysis.schedule_tree import treenodes as tn

#: Functions that this module lowers, by qualified name.
CREATION_CALLS = frozenset(
    {
        "numpy.zeros",
        "numpy.ones",
        "numpy.full",
        "numpy.empty",
        "numpy.zeros_like",
        "numpy.ones_like",
        "numpy.full_like",
        "numpy.empty_like",
        "numpy.copy",
        "numpy.arange",
        "dace.define_stream",
        "dace.define_streamarray",
        "numpy.ndarray",
        "dace.ndarray",
        "dace.define_local",
        "dace.define_local_scalar",
    }
)


#: The positions and names of arguments that are sizes or counts, by qualified name
_SIZE_ARGUMENTS = {
    **{f"numpy.{name}": ({0}, {"shape"}) for name in ("zeros", "ones", "empty", "full", "ndarray")},
    "dace.ndarray": ({0}, {"shape"}),
    "numpy.eye": ({0, 1}, {"N", "M"}),
    "numpy.identity": ({0}, {"n"}),
    "numpy.reshape": ({1}, {"shape", "newshape"}),
    "numpy.repeat": ({1}, {"repeats"}),
    "numpy.tile": ({1}, {"reps"}),
}


def check_sizes(call: ast.Call, qualname: str, state: LoweringState) -> None:
    """
    Checks that the sizes in the arguments of a call are not floating-point numbers.

    :raises DaceUsageError: If one is.
    """
    positions, names = _SIZE_ARGUMENTS.get(qualname, ((), ()))
    arguments = [each for position, each in enumerate(call.args) if position in positions]
    arguments += [each.value for each in call.keywords if each.arg in names]
    purpose = "a number of repetitions" if qualname in ("numpy.repeat", "numpy.tile") else "the size of an array"
    for argument in arguments:
        state.inference.require_integer(argument, purpose)


def lower_creation(
    qualname: str, target: DataAccess, call: ast.Call, statement: ast.stmt, state: LoweringState
) -> None:
    """
    Emits the initial contents of a new container.

    :raises UnsupportedFeatureError: If the arguments are not supported.
    """
    function = qualname.split(".", 1)[1]
    if function in (
        "empty",
        "empty_like",
        "define_stream",
        "define_streamarray",
        "ndarray",
        "define_local",
        "define_local_scalar",
    ):
        return  # The contents are undefined, or an empty stream
    if function in ("zeros", "zeros_like"):
        _emit_fill(target, ast.Constant(value=0), statement, state)
        return
    if function in ("ones", "ones_like"):
        _emit_fill(target, ast.Constant(value=1), statement, state)
        return
    if function in ("full", "full_like"):
        # The value can also be a keyword argument (``numpy.full_like(A, fill_value=5)``)
        fill_value = (
            call.args[1]
            if len(call.args) >= 2
            else next((keyword.value for keyword in call.keywords if keyword.arg == "fill_value"), None)
        )
        if fill_value is None:
            raise state.context.unsupported(
                f'"{qualname}" requires an explicit fill value', statement, "array-creation"
            )
        _emit_fill(target, fill_value, statement, state)
        return
    if function == "copy":
        source = resolve_access(call.args[0], state) if call.args else None
        if source is None:
            raise state.context.unsupported(f'"{qualname}" requires a data source', statement, "array-creation")
        state.emitter.emit(
            tn.CopyNode(
                target=target.container,
                memlet=Memlet(data=source.container, subset=source.subset, other_subset=target.subset),
            )
        )
        return
    if function == "arange":
        _emit_arange(target, call, statement, state)
        return
    raise state.context.unsupported(f'Unsupported creation call "{qualname}"', statement, "array-creation")


def _emit_fill(target: DataAccess, value: ast.expr, statement: ast.stmt, state: LoweringState) -> None:
    """Fills the target with a constant, a symbolic value, or the value of a scalar."""
    ast.fix_missing_locations(ast.copy_location(value, statement))
    elementwise.emit_computation(target, value, statement, state)


def _emit_arange(target: DataAccess, call: ast.Call, statement: ast.stmt, state: LoweringState) -> None:
    """Emits ``__out = start + __i0 * step`` for each element of a one-dimensional target."""
    from dace.frontend.python.nextgen.lowering.access import nondegenerate_shape

    if len(nondegenerate_shape(target.subset)) != 1:
        raise state.context.unsupported("numpy.arange requires a one-dimensional result", statement, "array-creation")
    start: str | None = None
    step: str | None = None
    if len(call.args) == 1:
        start, step = "0", "1"
    elif len(call.args) == 2:
        start, step = _scalar_code(call.args[0], state), "1"
    elif len(call.args) >= 3:
        start = _scalar_code(call.args[0], state)
        step = _scalar_code(call.args[2], state)
    if start is None or step is None:
        raise state.context.unsupported(
            "numpy.arange bounds must be constants or symbolic expressions", statement, "array-creation"
        )
    elementwise.emit_elementwise(target, f"({start}) + __i0 * ({step})", [], statement, state)


def _scalar_code(node: ast.expr, state: LoweringState) -> str | None:
    """Returns the code of a constant or symbolic expression, or None for other expressions."""
    inferred = state.inference.infer(node)
    if inferred.kind in ("constant", "symbolic"):
        return sdfg_expression(node) if inferred.kind == "symbolic" else repr(inferred.value)
    return None
