# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Elementwise computations: Lowers a canonical flat expression, or a NumPy universal function, to a tasklet for scalar
results or to a map with a tasklet for array results. Operands are broadcast as in NumPy.
"""

import ast
import re
from collections.abc import Sequence
from typing import Any

import numpy

from dace import data, dtypes, subsets, symbolic
from dace.config import Config
from dace.frontend.python import astutils
from dace.frontend.python.common import InvalidProgram
from dace.frontend.python.iterators import BINARY_OPERATORS
from dace.frontend.python.nextgen.lowering.access import (
    DataAccess,
    indexed_subset,
    resolve_access,
    substitute_data_operands,
    translate,
)
from dace.frontend.python.nextgen.lowering.mechanisms import overlap, runtime_checks
from dace.frontend.python.nextgen.lowering.registry import LoweringState
from dace.frontend.python.nextgen.semantics.inferred import broadcast_shapes
from dace.memlet import Memlet
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def iteration_shape(
    target: DataAccess, operands: list[tuple[str, DataAccess]], statement: ast.stmt, state: LoweringState
) -> list:
    """
    Returns the iteration space of a computation, which is the shape of the target.

    The program raises an exception when it runs if the shape of an operand with symbolic sizes does not fit.

    :raises UnsupportedFeatureError: If the operands cannot be broadcast to the target, or have more dimensions, except
        for leading dimensions of size 1.
    """
    target_shape = target.numpy_shape
    operand_shape: tuple = ()
    for _, access in operands:
        if access.indirect:
            continue  # The whole array is passed to the tasklet
        operand_shape = broadcast_shapes(operand_shape, tuple(access.numpy_shape))
    excess = len(operand_shape) - len(target_shape)
    if excess > 0 and any(size != 1 for size in operand_shape[:excess]):
        # NumPy can assign a value of shape (1, 3) to a target of shape (3,)
        raise state.context.unsupported(
            f"Broadcast operand shape {operand_shape} has higher rank than the write "
            f"target shape {tuple(target_shape)}",
            statement,
            "broadcast",
        )
    check_operands(
        [access.numpy_shape for _, access in operands if not access.indirect], target_shape, statement, state
    )
    return target_shape


def check_operands(
    shapes: Sequence[Sequence[Any]], target_shape: Sequence[Any], statement: ast.stmt, state: LoweringState
) -> None:
    """
    Checks that every dimension of the operands has the size of the result or size 1. If this is only known when the
    program runs, the check is part of the program in the strict Python mode, before the operation.

    :raises UnsupportedFeatureError: If an operand never fits, so that NumPy raises the exception.
    """
    pairs = (pair for shape in shapes for pair in zip(reversed(shape), reversed(target_shape)))
    for size, target in dict.fromkeys(pairs):
        if size == target or size == 1 or symbolic.as_number(size - target) == 0:
            continue
        if not symbolic.issymbolic(size) and not symbolic.issymbolic(target):
            message = f"Cannot broadcast a dimension of size {size} to size {target}"
            raise state.context.unsupported(message, statement, "broadcast")
        runtime_checks.check_broadcast(size, target, statement, state)


def emit_computation(target: DataAccess, value: ast.expr, statement: ast.stmt, state: LoweringState) -> None:
    """
    Emits a tasklet or a map with a tasklet that computes a canonical flat expression.
    """
    for node in ast.walk(value):
        operands = [node.left, node.right] if isinstance(node, ast.BinOp) else []
        operands = [node.left, *node.comparators] if isinstance(node, ast.Compare) else operands
        if any(isinstance(each, (ast.Tuple, ast.List)) for each in operands):
            raise state.context.unsupported("Generated code does not support operators on sequences", value, "operator")
    if isinstance(value, ast.BinOp):
        if _raise_for_none(value, statement, state):
            return
        _check_operands_of_operator(value, statement, state)
    value = replace_boolean_inversion(value, state)
    code, operands = substitute_data_operands(value, state)
    code = _cast_operands(code, value, state)
    emit_elementwise(target, code, operands, statement, state)


def _raise_for_none(value: ast.BinOp, statement: ast.stmt, state: LoweringState) -> bool:
    """
    Raises the exception of Python for an operator on a number and None (``a * None``), instead of computing it. A
    program only contains such an operation in code that does not run, as in ``given = x is not None`` followed by
    ``if given: a * x``, where the condition is a value of the program.

    :return: True if the operation raises an exception.
    """
    if state.emitter.in_dataflow_scope:
        return False
    samples = []
    for operand in (state.inference.infer(value.left), state.inference.infer(value.right)):
        if operand.kind == "constant":
            samples.append(operand.value)
        elif operand.is_data and issubclass(operand.descriptor.dtype.type, numpy.number | numpy.bool_):
            samples.append(operand.descriptor.dtype.type(1).item())
        elif operand.kind == "symbolic":
            samples.append(1)
        else:
            return False
    if not any(sample is None for sample in samples):
        return False
    try:
        BINARY_OPERATORS[type(value.op)](*samples)
    except TypeError as error:
        runtime_checks.raise_error("TypeError", str(error), statement, state)
        return True
    return False


def _check_operands_of_operator(value: ast.BinOp, statement: ast.stmt, state: LoweringState) -> None:
    """
    Emits a check for operands that are an error in Python or NumPy and have an undefined result in C++: a zero divisor
    of a Python number.

    A divisor that is not a constant is only checked if ``frontend.strict_python`` is enabled, since a loop that contains
    a check is not converted to a map. There is no check if the operands are known to be valid, nor in each iteration of
    a map. The size of an array is assumed to be large enough for the program (as in ``1 / (N - 1)``).
    """
    if state.emitter.in_dataflow_scope:
        return
    inference = state.inference
    operand_values = inference.binary_operand_values(value)
    if operand_values is None:
        return
    _check_python_integers(value, operand_values, statement, state)
    divisor = value.right
    operand = inference.infer(divisor)
    names = symbolic.symlist(operand.value) if operand.kind == "symbolic" else None
    is_size = bool(names) and state.context.size_symbols.issuperset(names)
    code = f"({astutils.unparse(divisor)})"

    def is_nonnegative(expression: str) -> bool | None:
        return inference.is_nonnegative(ast.parse(expression, mode="eval").body, 1)

    if isinstance(value.op, (ast.Div, ast.FloorDiv, ast.Mod)):
        # The operators of NumPy have a result
        if is_size or not all(isinstance(each, (int, float, complex)) for each in operand_values):
            return
        if operand.kind == "constant" and operand.value != 0:
            return
        if operand.kind != "constant" and not Config.get_bool("frontend", "strict_python"):
            return
        if operand.kind == "symbolic" and (is_nonnegative(f"{code} - 1") or is_nonnegative(f"-{code} - 1")):
            return
        types = [type(each) for each in operand_values]
        try:
            BINARY_OPERATORS[type(value.op)](types[0](1), types[1](0))
        except ZeroDivisionError as error:
            runtime_checks.raise_if(f"{code} == 0", "ZeroDivisionError", str(error), statement, state)


def _check_python_integers(value: ast.BinOp, operand_values: list, statement: ast.stmt, state: LoweringState) -> None:
    """
    Emits a check for the value of a Python integer in an operation with an array of narrower integers, which NumPy
    converts to the type of the array. A value that is not a constant is only checked if ``frontend.strict_python`` is
    enabled. There is no check for scalars.
    """
    for side, array in zip((value.left, value.right), reversed(operand_values)):
        if not isinstance(array, data.Array) or not state.inference.is_python_number(side):
            continue
        dtype = numpy.dtype(array.dtype.type)
        inferred = state.inference.infer(side)
        if dtype.kind not in "iu" or dtype.itemsize == 8 or inferred.dtype != dtypes.int64:
            continue
        if inferred.kind != "constant" and not Config.get_bool("frontend", "strict_python"):
            continue
        code, limits = f"({astutils.unparse(side)})", numpy.iinfo(dtype)
        message = f"Python integer out of bounds for {dtype}"
        condition = f"{code} < {limits.min} or {code} > {limits.max}"
        runtime_checks.raise_if(condition, "OverflowError", message, statement, state)


def replace_boolean_inversion(value: ast.expr, state: LoweringState) -> ast.expr:
    """Copies an expression, with ``not x`` instead of ``~x`` for boolean values, as C++ converts them to integers."""
    return _BooleanInversion(state).visit(astutils.copy_tree(value))


class _BooleanInversion(ast.NodeTransformer):
    def __init__(self, state: LoweringState):
        self.state = state

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.UnaryOp:
        self.generic_visit(node)
        if isinstance(node.op, ast.Invert) and _is_boolean(node.operand, self.state):
            return ast.copy_location(ast.UnaryOp(ast.Not(), node.operand), node)
        return node


def _is_boolean(node: ast.expr, state: LoweringState) -> bool:
    """Whether an expression is a boolean array or NumPy scalar."""
    if state.inference.is_python_number(node):
        return False
    inferred = state.inference.infer(node)
    return inferred.is_data and inferred.descriptor.dtype in (dtypes.bool, dtypes.bool_)


def operand_casts(
    operand_values: list, operator: str | None, nonnegative_exponent: bool | None = None
) -> list[str | None] | None:
    """
    Returns the type cast that each operand needs in a tasklet, or None if there is no rule for the operator.

    C++ computes in the types of the operands: dividing two integers would result in an integer, unlike in NumPy. The
    casts differ from the result type for comparisons, which return boolean values.

    :param operand_values: Descriptors or values of the operands.
    :param operator: The name of the operator.
    :param nonnegative_exponent: Whether the exponent of a power is known to be nonnegative (see ``result_type``).
    :raises InvalidProgram: If the operator does not support the operand types (``float & float``).
    """
    from dace.frontend.python.replacements.operators import result_type

    if not operator:
        return None
    try:
        _, casting = result_type(operand_values, operator, nonnegative_exponent)
    except InvalidProgram:
        raise
    except Exception:
        return None
    if not isinstance(casting, (list, tuple)) or len(casting) != len(operand_values):
        return None
    return list(casting)


def _cast_operands(code: str, value: ast.expr, state: LoweringState) -> str:
    """
    Applies :func:`operand_casts` to the tasklet code of a binary operator or comparison.

    Literals and symbols do not need a cast if C++ converts them itself, i.e., if another operand already has the type
    of the operation. This does not hold for types that are C++ classes (see :func:`_is_class`), for powers, and for
    literals that would change the type of the operation (see :func:`_is_wider_literal`).
    """
    if isinstance(value, ast.BoolOp):
        return astutils.unparse(_select_operand(ast.parse(code, mode="eval").body, value, state))
    if not isinstance(value, (ast.BinOp, ast.Compare)):
        return code
    # ``True`` is a number in Python, but not in symbolic expressions, which passes create from the code of tasklets
    rewritten = ast.parse(code, mode="eval").body
    booleans = {
        id(node): ast.Constant(value=int(node.value))
        for node in ast.walk(rewritten)
        if isinstance(node, ast.Constant) and isinstance(node.value, bool)
    }
    rewritten = astutils.ReplaceNodes(booleans).visit(rewritten)
    code = astutils.unparse(ast.fix_missing_locations(rewritten)) if booleans else code
    if type(rewritten) is not type(value) or (isinstance(value, ast.Compare) and len(value.ops) != 1):
        return code
    operand_values = state.inference.binary_operand_values(value)
    if operand_values is None:
        return code
    if isinstance(value, ast.Compare):
        if not _comparison_needs_casts(operand_values, value, state):
            return code
        left_cast, right_cast = operand_casts(operand_values, "Add")  # To the common type of both operands
        rewritten.left = _cast(rewritten.left, left_cast)
        rewritten.comparators[0] = _cast(rewritten.comparators[0], right_cast)
        return astutils.unparse(ast.fix_missing_locations(rewritten))
    casts = operand_casts(operand_values, type(value.op).__name__, state.inference.has_nonnegative_exponent(value))
    if casts is None:
        return code
    operation_dtype = state.inference.binary_operation_dtype(value)
    if isinstance(value.op, ast.Pow) and operation_dtype in dtypes.INTEGER_TYPES:
        if state.inference.infer(value.right).kind != "constant":
            casts[1] = "dace.uint32"  # The runtime computes a power with a signed exponent in double precision
    promotes = not _is_class(operation_dtype) and any(
        _carries_dtype(operand, operation_dtype) for operand in operand_values
    )
    # Cast each side as a whole: In an indirect read (``__in0[__in1]``), casting the names would cast the index as well
    for operand, side, cast in zip(operand_values, ("left", "right"), casts):
        is_inline = not isinstance(operand, data.Data) and not state.inference.is_python_number(getattr(value, side))
        is_converted = not isinstance(value.op, ast.Pow) and not _is_wider_literal(operand, operation_dtype)
        if promotes and is_inline and is_converted:
            continue
        setattr(rewritten, side, _cast(getattr(rewritten, side), cast))
    return astutils.unparse(ast.fix_missing_locations(rewritten))


def _is_class(dtype: dtypes.typeclass | None) -> bool:
    """
    Whether a type is a C++ class, such as ``std::complex`` or ``dace::bfloat16``. The operators of these classes may not
    support other types.
    """
    return dtype is not None and dtype.ctype.startswith("dace::")


def _is_wider_literal(operand, dtype: dtypes.typeclass | None) -> bool:
    """Whether C++ would compute in double precision because of a literal (``0.7 * a``), unlike NumPy."""
    return isinstance(operand, float) and dtype == dtypes.float32


def _select_operand(code: ast.expr, value: ast.expr, state: LoweringState) -> ast.expr:
    """
    Replaces ``a or b`` by ``a if a else b`` in the code of a tasklet, unless both are boolean values. The operators
    return one of the operands, whereas those in C++ always return boolean values.
    """
    if not isinstance(value, ast.BoolOp) or not isinstance(code, ast.BoolOp):
        return code
    code.values = [_select_operand(*operand, state) for operand in zip(code.values, value.values)]
    if state.inference.dtype_of(state.inference.infer(value)) in (dtypes.bool, dtypes.bool_):
        return code
    result = code.values[-1]
    for operand in reversed(code.values[:-1]):
        body, orelse = (operand, result) if isinstance(value.op, ast.Or) else (result, operand)
        result = ast.IfExp(test=operand, body=body, orelse=orelse)
    return result


def _cast(node: ast.expr, cast: str | None) -> ast.expr:
    """Applies a cast to the code of an operand, unless there is none."""
    return node if cast is None else ast.Call(func=ast.parse(cast, mode="eval").body, args=[node], keywords=[])


def _comparison_needs_casts(operands: list, value: ast.Compare, state: LoweringState) -> bool:
    """
    Whether C++ compares operands differently than NumPy: classes may not support operands of other types, negative
    numbers become large unsigned numbers, and literals are not rounded to single precision.

    :raises UnsupportedFeatureError: If the operator orders complex numbers, which C++ does not support.
    """
    kinds = set()
    for operand in operands:
        dtype = operand.dtype if isinstance(operand, data.Data) else operand
        if isinstance(dtype, dtypes.typeclass):
            kinds.add(numpy.dtype(dtype.type).kind)
        else:  # The value of a literal
            kinds.add(
                numpy.min_scalar_type(operand).kind if isinstance(operand, int) else numpy.asarray(operand).dtype.kind
            )
    if "c" in kinds and not isinstance(value.ops[0], (ast.Eq, ast.NotEq)):
        raise state.context.unsupported("C++ cannot order complex numbers", value, "operator")
    dtypes_of_operands = [operand.dtype if isinstance(operand, data.Data) else operand for operand in operands]
    has_class = any(isinstance(dtype, dtypes.typeclass) and _is_class(dtype) for dtype in dtypes_of_operands)
    has_wider_literal = dtypes.float32 in dtypes_of_operands and any(isinstance(o, float) for o in operands)
    return has_class or has_wider_literal or "c" in kinds or {"i", "u"} <= kinds


def _carries_dtype(operand, dtype: dtypes.typeclass | None) -> bool:
    """Whether an operand has the given type in generated code. The type of a literal depends on how it is written."""
    if dtype is None:
        return False
    if isinstance(operand, data.Data):
        return operand.dtype == dtype
    return operand == dtype  # The type of a symbolic operand


def emit_ufunc(
    target: DataAccess, ufunc_name: str, arguments: list[ast.expr], statement: ast.stmt, state: LoweringState
) -> None:
    """
    Emits an elementwise computation for a NumPy universal function, using the tasklet code in
    :mod:`dace.frontend.python.replacements.ufunc`.

    :raises UnsupportedFeatureError: If the function is unknown, its code is not a single expression, or an argument is
        neither data nor a compile-time value.
    """
    from dace.frontend.python.replacements.ufunc import ufuncs  # Avoid import loop

    if ufunc_name == "invert" and arguments and _is_boolean(arguments[0], state):
        ufunc_name = "logical_not"
    specification = ufuncs.get(ufunc_name)
    if specification is None:
        raise state.context.unsupported(f'Unknown NumPy ufunc "{ufunc_name}"', statement, "ufunc")
    if len(specification["outputs"]) != 1 or len(arguments) != len(specification["inputs"]):
        raise state.context.unsupported(f'Unsupported call form for NumPy ufunc "{ufunc_name}"', statement, "ufunc")
    code = specification["code"]
    prefix = f"{specification['outputs'][0]} ="
    if "\n" in code or not code.startswith(prefix):
        raise state.context.unsupported(
            f'NumPy ufunc "{ufunc_name}" has no single-expression tasklet form', statement, "ufunc"
        )
    expression = code[len(prefix) :].strip()

    operands: list[tuple[str, DataAccess]] = []
    operand_values: list = []
    for connector, argument in zip(specification["inputs"], arguments):
        access = resolve_access(argument, state)
        if access is not None:
            operands.append((connector, access))
            is_number = state.inference.is_python_number(argument)
            operand_values.append(access.descriptor.dtype.type(1).item() if is_number else access.descriptor)
            continue
        inferred = state.inference.infer(argument)
        if inferred.kind not in ("constant", "symbolic"):
            raise state.context.unsupported(f'Unsupported ufunc argument type for "{ufunc_name}"', statement, "ufunc")
        expression = re.sub(rf"\b{connector}\b", f"({inferred.value})", expression)
        operand_values.append(inferred.value)

    # As in :func:`_cast_operands`, C++ would divide integers differently than ``numpy.divide``
    casts = operand_casts(operand_values, specification.get("operator"))
    if casts is not None:
        data_connectors = dict(operands)
        for connector, cast in zip(specification["inputs"], casts):
            if cast is not None and connector in data_connectors:
                expression = re.sub(rf"\b{connector}\b", f"{cast}({connector})", expression)
    emit_elementwise(target, expression, operands, statement, state)


def emit_cast(
    target: DataAccess, dtype: dtypes.typeclass, argument: ast.expr, statement: ast.stmt, state: LoweringState
) -> None:
    """
    Emits a type conversion (``dace.int64(x)``) as an elementwise computation, which also works in dataflow scopes.

    :raises UnsupportedFeatureError: If the argument is neither data nor a compile-time value.
    """
    name = dtype.to_string()
    function = name if dtype in (dtypes.bool, dtypes.bool_) else f"dace.{name}"
    access = resolve_access(argument, state)
    if access is not None:
        emit_elementwise(target, f"{function}(__inp)", [("__inp", access)], statement, state)
        return
    inferred = state.inference.infer(argument)
    if inferred.kind not in ("constant", "symbolic"):
        raise state.context.unsupported(f'Unsupported operand for the "{name}" conversion', statement, "type-inference")
    emit_elementwise(target, f"{function}({inferred.value})", [], statement, state)


def _staged_scalar(access: DataAccess, state: LoweringState) -> DataAccess:
    """
    Copies a single element of an array, such as ``c[0]`` in ``a + b + c[0]``, to a scalar before the map.

    The schedule of a map depends on the storage of the arrays that it reads. An array in another storage location than
    the other operands would make the schedule ambiguous, whereas scalars are ignored.
    """
    if access.indirect or not access.is_scalar_access:
        return access
    if not isinstance(access.descriptor, data.Array) or isinstance(access.descriptor, data.View):
        return access
    staged = state.context.add_container(
        f"__val_{access.container.lstrip('_')}",
        data.Scalar(access.descriptor.dtype, storage=access.descriptor.storage),
        transient=True,
    )
    state.emitter.emit(
        tn.CopyNode(
            target=staged,
            memlet=Memlet(data=access.container, subset=access.subset, other_subset=subsets.Range([(0, 0, 1)])),
        )
    )
    return DataAccess(container=staged, subset=subsets.Range([(0, 0, 1)]), descriptor=state.context.containers[staged])


def emit_copy(target: DataAccess, source: DataAccess, statement: ast.stmt | None, state: LoweringState) -> None:
    """
    Copies the elements of an access to another one of the same shape, which can have the opposite direction or another
    element type. Copy nodes support neither.
    """
    source, target = translate(source, state), translate(target, state)
    if source.reversed_axes or target.reversed_axes or _converts_elements(source.descriptor, target.descriptor):
        emit_elementwise(target, "__inp", [("__inp", source)], statement, state)
        return
    if _emit_transposition(target, source, state):
        return
    memlet = Memlet(data=source.container, subset=source.subset, other_subset=target.subset)
    state.emitter.emit(tn.CopyNode(target=target.container, memlet=memlet))


def _converts_elements(source: data.Data, target: data.Data) -> bool:
    """Whether a copy between two arrays or numbers converts their elements to another type."""
    if not isinstance(source, data.Array | data.Scalar) or not isinstance(target, data.Array | data.Scalar):
        return False
    types = {source.dtype, target.dtype}
    return len(types) == 2 and all(issubclass(each.type, numpy.number | numpy.bool_) for each in types)


def _emit_transposition(target: DataAccess, source: DataAccess, state: LoweringState) -> bool:
    """Copies an entire transposed array with the library node. Returns False if this is another kind of copy."""
    if source.container not in state.emitter.transposed_views or source.descriptor.dtype != target.descriptor.dtype:
        return False
    if list(source.descriptor.shape) != list(target.descriptor.shape):
        return False
    if any(access.subset != subsets.Range.from_array(access.descriptor) for access in (source, target)):
        return False
    original, axes = state.emitter.transposed_views[source.container]
    state.emitter.emit(
        tn.ReplacementCallNode(
            qualname="numpy.transpose",
            target=target.container,
            arguments=[original, axes],
            data_arguments={original},
            target_preexisting=True,
        )
    )
    return True


def emit_elementwise(
    target: DataAccess,
    expression: str,
    operands: list[tuple[str, DataAccess]],
    statement: ast.stmt,
    state: LoweringState,
) -> None:
    """
    Emits a tasklet for a scalar result, or a map with a tasklet for an array result.

    :param expression: The tasklet code, which can use the connectors of the operands and the map parameters ``__i0`` to
        ``__iN``.
    :param operands: Pairs of connector and access.
    """
    target = translate(target, state)
    operands = [(connector, translate(access, state)) for connector, access in operands]
    code = expression
    line = getattr(statement, "lineno", 0)
    result_shape = iteration_shape(target, operands, statement, state)

    # Dimensions of size 1 do not become map parameters, as writes that do not depend on a parameter look like write
    # conflicts. ``indexed_subset`` sets the index of dimensions that are None.
    params: list[str | None] = [f"__i{i}" if size != 1 else None for i, size in enumerate(result_shape)]
    iterating = [(param, size) for param, size in zip(params, result_shape) if param is not None]

    if not iterating:
        # Scalar result
        in_memlets = {connector: Memlet(data=access.container, subset=access.subset) for connector, access in operands}
        out_memlets = {"__out": Memlet(data=target.container, subset=target.subset)}
        state.emitter.emit_tasklet(f"assign_{line}", f"__out = {code}", in_memlets, out_memlets)
        return

    # Array result
    arrays = {access.container for _, access in operands if not access.is_scalar_access}
    operands = [
        (connector, access if access.container in arrays else _staged_scalar(access, state))
        for connector, access in operands
    ]
    operands = [(connector, overlap.read_before_write(access, target, state)) for connector, access in operands]
    ranges = {param: (0, size - 1, 1) for param, size in iterating}
    in_memlets = {}
    for connector, access in operands:
        if access.indirect or access.is_scalar_access:
            in_memlets[connector] = Memlet(data=access.container, subset=access.subset)
        else:
            in_memlets[connector] = Memlet(data=access.container, subset=indexed_subset(access, params, result_shape))
    out_memlets = {"__out": Memlet(data=target.container, subset=indexed_subset(target, params))}
    state.emitter.emit_mapped_tasklet(
        f"assign_{line}",
        ranges,
        f"__out = {code}",
        in_memlets,
        out_memlets,
        map_label=state.context.fresh_map_label(line),
    )
