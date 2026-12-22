# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Lowering rules for canonical ``return`` statements.

Return values are materialized into the conventional non-transient
``__return`` containers (``__return_<index>`` for tuples), followed by an
explicit :class:`ReturnNode` naming them.

Inside an inlined nested ``@dace.program``
(:attr:`ProgramContext.return_prefix` is non-empty), return containers are
prefixed transients instead and their names are recorded in
:attr:`ProgramContext.return_names` for the call rule to bind. The
:class:`ReturnNode` is emitted uniformly; inside a
:class:`FunctionCallScope` it means "exit the inlined callee", and the call
rule strips a trailing one (a tail return falls off the scope end).
"""

import ast
import warnings

from dace import data, dtypes, subsets, symbolic
from dace.frontend.python import astutils
from dace.frontend.python.common import DaceSyntaxError
from dace.frontend.python.nextgen.canonical.cpa import OpaqueStmt
from dace.frontend.python.nextgen.lowering import dispatch, replacement_calls
from dace.frontend.python.nextgen.lowering.access import DataAccess, resolve_access, resolve_symbol_names
from dace.frontend.python.nextgen.lowering.registry import LoweringState, rule
from dace.frontend.python.nextgen.semantics.context import ProgramContext
from dace.frontend.python.nextgen.semantics.joins import promoted_scalar_type
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.analysis.schedule_tree import treenodes as tn


@rule(ast.Return)
def lower_return(statement: ast.Return, state: LoweringState) -> None:
    prefix = state.context.return_prefix
    if statement.value is None:
        state.emitter.emit(tn.ReturnNode())
        return

    # Indexed ``__return_<i>`` containers are what tells the calling convention
    # to hand back a tuple, so the choice follows the SYNTAX of the returned
    # expression rather than how many values it has: ``return (x, )`` returns a
    # one-element tuple in Python, and naming its single value ``__return``
    # would flatten it to a bare array.
    is_tuple = isinstance(statement.value, (ast.Tuple, ast.List))
    values = statement.value.elts if is_tuple else [statement.value]
    if isinstance(statement.value, ast.Name):
        sequence = state.context.static_value_of(statement.value.id)
        if sequence is not None and state.inference.has_runtime_elements(sequence):
            is_tuple, values = True, sequence.elements
    elif isinstance(statement.value, ast.Attribute):  # For example, the shape of an array
        inferred = state.inference.infer(statement.value)
        if inferred.kind == "constant" and isinstance(inferred.value, tuple):
            is_tuple = True
            values = [ast.parse(symbolic.symstr(element), mode="eval").body for element in inferred.value]
    names: list[str] = []
    for index, value in enumerate(values):
        base_name = f"__return_{index}" if is_tuple else "__return"
        names.append(_materialize_return_value(f"{prefix}{base_name}", value, statement, state))
    state.context.return_names.extend(names)
    state.emitter.emit(tn.ReturnNode(values=names))


def _reject_deferred_size(shape, value: ast.expr, statement: ast.Return, state: LoweringState) -> None:
    """
    Refuse to return a container whose size is only known while the program
    runs -- the result of a boolean-mask gather (``B = A[mask]``), or a shape
    the program computed from data (``np.zeros((counts[0] + 1, ))``, whose size
    is read back into a symbol by ``dispatch._promote_scalar_arguments``).

    A compiled SDFG's calling convention needs every argument's memory --
    including the return value's -- to exist before the call, so a size
    computed mid-call cannot cross the boundary however it is produced. That is
    a property of the boundary, not of the producer: the same container is
    fully usable inside the program (``np.sum(A[mask])`` lowers and runs).

    Raised as a hard :class:`DaceSyntaxError` rather than an
    :class:`UnsupportedFeatureError`, deliberately: the usual degradation to a
    Python callback cannot help here either, since the callback would still
    have to write a ``__return`` of a size the caller could not allocate. What
    this replaces is a ``TypeError`` about an unevaluatable shape, raised from
    the runtime argument marshalling long after any connection to the source
    was lost. Supporting the form needs a count-then-fill two-kernel dispatch,
    which is future work.

    Both halves of the message are stated in the user's terms: the returned
    expression through :meth:`ProgramContext.describe_expression` (after
    A-normal form the node here is usually a generated ``__anf`` temporary),
    and the size through the description recorded with the deferred symbol
    (its generated name says nothing to a reader).
    """
    deferred = sorted(
        {
            symbol.name
            for size in shape
            if hasattr(size, "free_symbols")
            for symbol in size.free_symbols
            if symbol.name in state.context.deferred_symbols
        }
    )
    if not deferred:
        return
    sizes = list(dict.fromkeys(state.context.deferred_symbols[name] or name for name in deferred))
    raise DaceSyntaxError(
        None,
        statement,
        f'Cannot return "{state.context.describe_expression(value)}": data-dependent-shaped return values are not '
        f"supported. Data-dependent shape: its size ({', '.join(sizes)}) is only known while the program runs, and a "
        "compiled program's caller must allocate the return value before the call. Reduce it inside the program "
        "(``return np.sum(A[mask])``), or write into a caller-allocated output.",
    )


def _reject_disagreeing_shape(return_name: str, shape, value: ast.expr, statement: ast.Return, state: LoweringState):
    """
    Refuse a second ``return`` that hands back a different shape from the first
    (``if c: return <20 elements>`` against ``else: return <30 elements>``).

    A compiled program has ONE return container, and its caller allocates the
    memory before the call -- so a size chosen at run time has nowhere to live.
    Without this the later ``return`` simply copied its own extent into the
    container the first one sized, writing past the end of it.

    Raised as :class:`~dace.frontend.python.common.DaceSyntaxError`, the class
    the stable frontend raises for the same program and the one callers already
    catch, rather than this frontend's own hierarchy.
    """
    existing = state.context.containers.get(return_name)
    if existing is None or list(existing.shape) == list(shape):
        return
    raise DaceSyntaxError(
        None,
        statement,
        f'Return value "{state.context.describe_expression(value)}" has shape {tuple(shape)}, but an '
        f"earlier return in the same program has shape {tuple(existing.shape)}. A compiled program returns one "
        "container, whose memory its caller allocates before the call, so every return must agree on the shape.",
    )


def _add_return_container(return_name: str, descriptor: data.Data, state: LoweringState) -> str:
    """Adds the container that stores a result of the program, or of an inlined function."""
    container = state.context.add_container(return_name, descriptor, transient=bool(state.context.return_prefix))
    if state.context.return_dtype is None:
        state.context.untyped_returns.add(container)
    return container


def _set_common_type(
    return_name: str, dtype: dtypes.typeclass, value: ast.expr, statement: ast.Return, state: LoweringState
) -> None:
    """
    Changes the type of a return container so that it can store the scalar values of all ``return`` statements, such as
    an integer and a floating-point number, unless a type hint declares the type.

    :param return_name: The name of the container, which may not exist yet.
    :param dtype: The type of another value.
    :param value: The value, for error messages.
    :param statement: The statement that returns the value.
    :param state: The lowering state.
    :raises DaceSyntaxError: If the statements return arrays of different types.
    """
    descriptor = state.context.containers.get(return_name)
    if descriptor is None or return_name not in state.context.untyped_returns or descriptor.dtype == dtype:
        return
    promoted = promoted_scalar_type([descriptor, data.Scalar(dtype)], [False, False])
    if promoted is None or tuple(descriptor.shape) != (1,):
        raise DaceSyntaxError(
            None,
            statement,
            f'Return value "{state.context.describe_expression(value)}" has type {dtype}, but an earlier return in the '
            f"same program has type {descriptor.dtype}. Convert the values, for example with ``astype``.",
        )
    descriptor.dtype = promoted


def always_returns(body: list[ast.stmt]) -> bool:
    """
    Whether every path through canonical statements ends with a ``return`` statement or an exception. Loops may not
    have any iterations, unless their condition is always true.
    """
    for node in body:
        if isinstance(node, ast.Return) or (isinstance(node, OpaqueStmt) and node.always_raises):
            return True
        if isinstance(node, ast.If) and node.orelse and always_returns(node.body) and always_returns(node.orelse):
            return True
        if isinstance(node, ast.While) and isinstance(node.test, ast.Constant) and node.test.value:
            if not any(isinstance(child, ast.Break) for child in ast.walk(node)):
                return True
    return False


def warn_about_missing_results(program: ast.FunctionDef, context: ProgramContext) -> None:
    """
    Warns about results that Python and compiled programs treat differently: paths without a ``return`` statement if
    other paths return a value, and new values for the names of arguments, which do not change the arguments.

    :param program: The canonical program.
    :param context: The context of the program, before lowering.
    """
    nodes = list(ast.walk(program))
    if any(isinstance(node, ast.Return) and node.value is not None for node in nodes):
        if not always_returns(program.body):
            warnings.warn(
                f'{context.filename}:{program.lineno}: "{program.name}" does not return a value on every path. Its '
                "result is undefined on the other paths, as a compiled program cannot return None instead of a value."
            )
    names = [node for node in nodes if isinstance(node, ast.Name)]
    for statement in program.body:
        if not isinstance(statement, ast.Assign) or not isinstance(statement.targets[0], ast.Name):
            continue
        name = statement.targets[0].id
        if not isinstance(context.containers.get(name), data.Array):
            continue
        if not any(node.id == name and node.lineno > statement.lineno for node in names):
            warnings.warn(
                f'{context.filename}:{statement.lineno}: The new value of "{name}" is not used. As in Python, assigning '
                f'to the name of an argument does not change the argument. To change its elements, use "{name}[:] = ...".'
            )


def convert_return_values(root: tn.ScheduleTreeRoot, return_names: set[str]) -> None:
    """
    Replaces copies to return containers by conversions, if the type of the container was changed to store the values
    of other ``return`` statements as well.

    :param root: The complete schedule tree, which is modified in place.
    :param return_names: The return containers.
    """
    for scope in [node for node in root.preorder_traversal() if isinstance(node, tn.ScheduleTreeScope)]:
        for i, node in enumerate(scope.children):
            if not isinstance(node, tn.CopyNode) or node.target not in return_names:
                continue
            if root.containers[node.memlet.data].dtype == root.containers[node.target].dtype:
                continue
            tasklet = nodes.Tasklet("convert_return_value", {"value"}, {"result"}, "result = value")
            source = Memlet(data=node.memlet.data, subset=node.memlet.subset)
            target = Memlet(data=node.target, subset="0")
            conversion = tn.TaskletNode(tasklet, {"value": source}, {"result": target})
            conversion.parent = scope
            scope.children[i] = conversion


def _materialize_return_value(return_name: str, value: ast.expr, statement: ast.Return, state: LoweringState) -> str:
    hinted = state.context.containers.get(return_name)
    if isinstance(hinted, data.Scalar) and not hinted.transient:
        # The type hint of the program defines a scalar, but programs can only return arrays
        state.context.containers[return_name] = data.Array(hinted.dtype, [1])

    # Compile-time Python sequences materialize as constant containers first
    if isinstance(value, ast.Name):
        sequence = state.context.static_value_of(value.id)
        if sequence is not None:
            from dace.frontend.python.nextgen.lowering.mechanisms import static_values

            access = static_values.materialize(sequence, state)
            value = ast.copy_location(ast.Name(id=access.container, ctx=ast.Load()), value)

    # Top-level returns are non-transient program outputs; inlined-callee
    # returns are internal temporaries.
    transient = bool(state.context.return_prefix)

    access = None
    if isinstance(value, (ast.Name, ast.Subscript)):
        access = resolve_access(value, state)
    elif isinstance(value, ast.Attribute):
        access = resolve_access(value, state) or replacement_calls.read_attribute(value, state)
    if access is not None:
        # The returned container takes the access's NumPy result shape, so a
        # size-1 dimension the subscript asked for survives (``return A[0:1]``
        # hands back shape (1, N), as NumPy does) and a ``newaxis`` is not
        # dropped on the way out.
        shape = access.numpy_shape or [1]
        if not transient:
            _reject_deferred_size(shape, value, statement, state)
        _reject_disagreeing_shape(return_name, shape, value, statement, state)
        _set_common_type(return_name, access.descriptor.dtype, value, statement, state)
        if return_name not in state.context.containers:
            source = access.descriptor
            if transient and isinstance(source.dtype, dtypes.pyobject):
                descriptor = data.Scalar(source.dtype)  # An object, rather than an array that contains it
            elif transient and not access.numpy_shape:
                descriptor = data.Scalar(source.dtype)
            elif isinstance(source, data.Array) and list(source.shape) == list(shape):
                # A whole-array return keeps the source's LAYOUT: ``return A``
                # hands back A itself in Python, strides included, so a
                # default-layout copy would change what the caller observes.
                descriptor = data.Array(source.dtype, shape, strides=list(source.strides))
            else:
                descriptor = data.Array(access.descriptor.dtype, shape)
            return_name = _add_return_container(return_name, descriptor, state)
        descriptor = state.context.containers[return_name]
        state.emitter.emit(
            tn.CopyNode(
                target=return_name,
                memlet=Memlet(
                    data=access.container, subset=access.subset, other_subset=subsets.Range.from_array(descriptor)
                ),
            )
        )
        return return_name

    inferred = state.inference.infer(value)
    if inferred.is_data:
        # A DATA-valued expression that is not a plain access: ``return -A``,
        # since ``UnaryOp(op, atom)`` is a canonical atom and nothing hoisted
        # it out of the return. The scalar tasklet below would type the result
        # (1,) whatever the operand's shape and leave ``A`` in the code as a
        # bare name -- a raw pointer where the tasklet expects an element.
        # Compute it into the return container instead, which is exactly what
        # the equivalent ``C = -A; return C`` already does.
        source = inferred.descriptor
        shape = list(source.shape) if isinstance(source, data.Array) else [1]
        if not transient:
            _reject_deferred_size(shape, value, statement, state)
        _reject_disagreeing_shape(return_name, shape, value, statement, state)
        _set_common_type(return_name, source.dtype, value, statement, state)
        if return_name not in state.context.containers:
            dtype = state.context.return_dtype or source.dtype
            is_scalar = transient and not isinstance(source, data.Array)
            descriptor = data.Scalar(dtype) if is_scalar else data.Array(dtype, shape)
            return_name = _add_return_container(return_name, descriptor, state)
        descriptor = state.context.containers[return_name]
        dispatch.lower_computation(
            DataAccess(return_name, subsets.Range.from_array(descriptor), descriptor), value, statement, state
        )
        return return_name

    dtype = state.inference.dtype_of(inferred)
    if dtype is None:
        raise state.context.unsupported(
            f"Cannot determine return value type: {state.context.describe_expression(value)}",
            statement,
            "type-inference",
        )
    _reject_disagreeing_shape(return_name, [1], value, statement, state)
    _set_common_type(return_name, dtype, value, statement, state)
    if return_name not in state.context.containers:
        # An inlined callee's ``-> dtype`` annotation names the type it hands
        # back, over the one inferred from the returned expression: ``return 5``
        # under ``-> dace.int32`` is an int32, not the literal's own type. The
        # tasklet below performs the conversion.
        dtype = state.context.return_dtype or dtype
        descriptor = data.Scalar(dtype) if transient else data.Array(dtype, [1])
        return_name = _add_return_container(return_name, descriptor, state)
    expression = astutils.unparse(resolve_symbol_names(value, state))
    tasklet = nodes.Tasklet(f"return_{statement.lineno}", set(), {"__out"}, f"__out = {expression}")
    state.emitter.emit(
        tn.TaskletNode(
            node=tasklet,
            in_memlets={},
            out_memlets={"__out": Memlet(data=return_name, subset=subsets.Range([(0, 0, 1)]))},
        )
    )
    return return_name
