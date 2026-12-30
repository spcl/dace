# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Lowering rules for explicit dataflow: tasklets (``with dace.tasklet:`` blocks, ``@dace.tasklet`` functions, and the
bodies of ``@dace.map`` functions) and consume scopes.

Inputs are given as ``local << A[i]``, and outputs as ``local >> B[i]`` or ``local >> B(1, lambda a, b: a + b)[i]``. A
string contains code in another language (C++ by default).

An invalid structure, such as two connectors with the same name, is an error of the user. Memlets that cannot be parsed
create a callback instead, as they may refer to a container that is only available in the interpreter.
"""

import ast
import contextlib
import copy
import numbers
from collections.abc import Iterator

from dace import data, dtypes, subsets, symbolic
from dace.frontend.python import astutils
from dace.frontend.python.common import DaceUsageError
from dace.frontend.python.memlet_parser import parse_memlet
from dace.frontend.python.nextgen.canonical.cpa import ExplicitConsume, ExplicitTasklet, split_memlet
from dace.frontend.python.nextgen.common import UnsupportedFeatureError
from dace.frontend.python.nextgen.lowering.access import (
    DataAccess,
    indirect_index_reads,
    nondegenerate_shape,
    promote_index_reads,
    resolve_access,
    substitute_index_reads,
    wrap_negative_indices,
)
from dace.frontend.python.nextgen.lowering.mechanisms import elementwise
from dace.frontend.python.nextgen.lowering.mechanisms.tasklet_indices import wrap_tasklet_indices
from dace.frontend.python.nextgen.lowering.registry import LoweringState, lower_statement, rule
from dace.frontend.python.nextgen.semantics.accesses import LocationShim
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def _shim(state: LoweringState) -> LocationShim:
    return LocationShim(state.context.filename)


@rule(ExplicitTasklet)
def lower_explicit_tasklet(
    statement: ExplicitTasklet, state: LoweringState, extra_inputs: dict[str, Memlet] | None = None
) -> None:
    """
    Lowers an explicit tasklet.

    :param extra_inputs: Additional input connectors, e.g., for the element of a consume scope.
    """
    state.in_tasklet = True
    try:
        _lower_tasklet(statement, state, extra_inputs)
    finally:
        state.in_tasklet = False


def _lower_tasklet(statement: ExplicitTasklet, state: LoweringState, extra_inputs: dict[str, Memlet] | None) -> None:
    in_memlets: dict[str, Memlet] = dict(extra_inputs or {})
    out_memlets: dict[str, Memlet] = {}
    code_statements: list[ast.stmt] = []
    prelude: list[str] = []  # Indirection reads, prepended to the tasklet code
    epilogue: list[str] = []  # Indirection writes, appended to the tasklet code
    intrinsic_code: str | None = None
    defined = state.context.defined_view()

    for body_statement in statement.statements:
        binop = _memlet_binop(body_statement)
        if binop is not None:
            if isinstance(binop.op, ast.LShift):  # local << 1
                value = _value_container(binop.right, state, body_statement)
                if value is not None:
                    connector = binop.left.id if isinstance(binop.left, ast.Name) else None
                    _check_connector(connector, in_memlets, out_memlets, state, body_statement)
                    in_memlets[connector] = Memlet(data=value.container, subset=copy.deepcopy(value.subset))
                    continue
            indirect = indirect_index_reads(binop.right, state)
            source = binop.right
            if isinstance(binop.left, ast.Name) and astutils.rname(source) in defined:
                # Connectors are local names of the tasklet, even if there is a container with the same name
                defined = {name: value for name, value in defined.items() if name != binop.left.id}
            if not indirect and isinstance(source, ast.Subscript):
                # The bounds of slices must be symbols (``x[rows[i]:rows[i] + 2]``), as the memlet parser would treat a
                # data read as a function call
                source = promote_index_reads(source, state)
                if source is not binop.right:
                    defined = state.context.defined_view()  # The promotion added symbols
            if isinstance(binop.op, ast.LShift):  # local << A[...]
                if indirect:
                    _lower_indirect_memlet(
                        binop.left,
                        binop.right,
                        indirect,
                        in_memlets,
                        out_memlets,
                        prelude,
                        epilogue,
                        True,
                        state,
                        body_statement,
                    )
                    continue
                connector, memlet = _parse_tasklet_memlet(source, binop.left, defined, state, body_statement)
                _check_connector(connector, in_memlets, out_memlets, state, body_statement)
                in_memlets[connector] = _to_repository(memlet, state, body_statement)
            else:  # local >> A[...]
                _reject_symbol_memlet_target(source, state, body_statement)
                if indirect:
                    _lower_indirect_memlet(
                        binop.left,
                        binop.right,
                        indirect,
                        in_memlets,
                        out_memlets,
                        prelude,
                        epilogue,
                        False,
                        state,
                        body_statement,
                    )
                    continue
                connector, memlet = _parse_tasklet_memlet(binop.left, source, defined, state, body_statement)
                _check_connector(connector, in_memlets, out_memlets, state, body_statement)
                out_memlets[connector] = _to_repository(memlet, state, body_statement)
            continue
        if (
            isinstance(body_statement, ast.Expr)
            and isinstance(body_statement.value, ast.Constant)
            and isinstance(body_statement.value.value, str)
        ):
            # C++ code by default
            if intrinsic_code is not None:
                raise DaceUsageError(
                    None, body_statement, "Cannot provide more than one intrinsic implementation for a tasklet"
                )
            intrinsic_code = body_statement.value.value
            continue
        code_statements.append(body_statement)

    language = _language(statement, intrinsic_code, state)
    if intrinsic_code is not None:
        if prelude or epilogue:
            raise state.context.unsupported(
                "Indirect memlets are not supported with intrinsic tasklet code", statement, "indirect-memlet"
            )
        code = intrinsic_code
    else:
        code_statements = [_restore_tasklet_callbacks(s, in_memlets, out_memlets, state) for s in code_statements]
        _validate_tasklet_body(code_statements, in_memlets, out_memlets, state)
        code_statements = wrap_tasklet_indices(code_statements, {**in_memlets, **out_memlets}, state)
        code = "\n".join(prelude + [astutils.unparse(s) for s in code_statements] + epilogue)

    tasklet = nodes.Tasklet(
        statement.label,
        set(in_memlets.keys()),
        set(out_memlets.keys()),
        code,
        language=language,
        code_global=statement.code_global,
        code_init=statement.code_init,
        code_exit=statement.code_exit,
    )
    if statement.side_effects is not None:
        tasklet.side_effects = statement.side_effects
    state.context.tasklet_names |= tasklet.free_symbols
    state.emitter.emit(tn.TaskletNode(node=tasklet, in_memlets=in_memlets, out_memlets=out_memlets))
    for memlet in out_memlets.values():
        state.context.record_value(memlet.data)


def _restore_tasklet_callbacks(
    code_statement: ast.stmt, in_memlets: dict[str, Memlet], out_memlets: dict[str, Memlet], state: LoweringState
) -> ast.stmt:
    """
    Converts the calls to Python functions in tasklet code to calls to callbacks.

    Preprocessing replaces such a function by a constant with the object, which is not valid in generated code. The
    callback needs the types of all arguments and of the result, so only ``<output connector> = f(<args>)`` is
    supported, where the arguments are input connectors or literals.

    :raises UnsupportedFeatureError: If the call has another form.
    """
    calls = [
        node for node in ast.walk(code_statement) if isinstance(node, ast.Call) and _callback_name(node.func, state)
    ]
    if not calls:
        return code_statement

    if not (
        isinstance(code_statement, ast.Assign)
        and len(code_statement.targets) == 1
        and isinstance(code_statement.targets[0], ast.Name)
        and code_statement.targets[0].id in out_memlets
        and isinstance(code_statement.value, ast.Call)
        and len(calls) == 1
    ):
        raise state.context.unsupported(
            "A Python callback inside a tasklet must be the whole right-hand side of an assignment to an output "
            f'connector ("b = f(a)"), so that its argument and return types can be read off the connectors. '
            f'Cannot lower "{astutils.unparse(code_statement).strip()}".',
            code_statement,
            "callback-in-tasklet",
        )

    call = code_statement.value
    name = _callback_name(call.func, state)
    return_type = _connector_dtype(out_memlets[code_statement.targets[0].id], state)
    argument_types = []
    for argument in call.args:
        if isinstance(argument, ast.Name) and argument.id in in_memlets:
            argument_types.append(_connector_dtype(in_memlets[argument.id], state))
        elif isinstance(argument, ast.Constant) and isinstance(argument.value, (bool, int, float, complex)):
            argument_types.append(dtypes.dtype_to_typeclass(type(argument.value)))
        else:
            raise state.context.unsupported(
                f'Argument "{astutils.unparse(argument)}" of the tasklet callback "{name}" is neither an input '
                "connector nor a literal, so its type cannot be determined.",
                code_statement,
                "callback-in-tasklet",
            )
    if call.keywords:
        raise state.context.unsupported(
            f'Tasklet callback "{name}" cannot be called with keyword arguments.', code_statement, "callback-in-tasklet"
        )

    if state.context.no_callbacks is not None:
        state.emitter.reject_callback(
            state.context.no_callbacks,
            f'from function "{name}"\n'
            f'  in File "{state.context.filename}", line {getattr(code_statement, "lineno", 0)}\n'
            f"  code: {astutils.unparse(code_statement).strip()}\n"
            "  reason: call to a Python function in a tasklet",
        )
    state.context.symbols[name] = dtypes.callback(return_type, *argument_types)
    state.emitter.root.callback_mapping.setdefault(name, name)

    restored = astutils.copy_tree(code_statement)
    restored.value.func = ast.copy_location(ast.Name(id=name, ctx=ast.Load()), call.func)
    return ast.fix_missing_locations(restored)


def _callback_name(callee: ast.expr, state: LoweringState) -> str | None:
    """
    Returns the callback name of a function that preprocessing embedded as a constant, or None for other expressions.
    """
    if not isinstance(callee, ast.Constant):
        return None
    qualname = getattr(callee, "qualname", None)
    if qualname is None:
        return None
    # The qualified name can be the source code of the whole call (``f(a)``)
    try:
        expression = ast.parse(qualname, mode="eval").body
    except SyntaxError:
        return None
    if isinstance(expression, ast.Call):
        expression = expression.func
    if not isinstance(expression, ast.Name) or expression.id not in state.context.callback_callables:
        return None
    return expression.id


def _connector_dtype(memlet: Memlet, state: LoweringState) -> dtypes.typeclass:
    """The element type a tasklet connector carries."""
    return state.context.containers[memlet.data].dtype


def _lower_indirect_memlet(
    connector_expression: ast.expr,
    array_expression: ast.Subscript,
    reads: list[ast.expr],
    in_memlets: dict[str, Memlet],
    out_memlets: dict[str, Memlet],
    prelude: list[str],
    epilogue: list[str],
    is_input: bool,
    state: LoweringState,
    statement: ast.stmt,
) -> None:
    """
    Lowers a memlet whose index depends on data (``in_x << x[A_col[j]]``). The tasklet receives the whole array
    (``in_x__arr``) and an input connector ``__ind<N>`` for each value that the index reads, and accesses the element
    itself: ``in_x = in_x__arr[__ind0]`` at the start for inputs, or an assignment to the array at the end for outputs.

    :raises UnsupportedFeatureError: If the memlet has a volume or conflict resolution function, or if a container is
        unknown or a Python object.
    """
    if not isinstance(connector_expression, ast.Name):
        raise state.context.unsupported("Indirect memlets require a plain connector name", statement, "indirect-memlet")
    if not isinstance(array_expression.value, (ast.Name, ast.Attribute)):
        # For example, ``b(1, lambda x, y: x + y)[...]``, whose conflict resolution cannot be part of the tasklet code
        raise state.context.unsupported(
            "Indirect memlets do not support write-conflict or volume annotations", statement, "indirect-memlet"
        )
    array_access = resolve_access(array_expression.value, state)
    if array_access is None:
        raise state.context.unsupported(
            f'Indirect memlet references unknown container "{astutils.unparse(array_expression.value)}"',
            statement,
            "indirect-memlet",
        )
    if isinstance(array_access.descriptor.dtype, dtypes.pyobject):
        raise state.context.unsupported(
            f'Indirect memlet references interpreter-only container "{astutils.unparse(array_expression.value)}"',
            statement,
            "indirect-memlet",
        )

    connector = connector_expression.id
    _check_connector(connector + "__arr", in_memlets, out_memlets, state, statement)

    index_names: dict[str, str] = {}
    for read in reads:
        access = resolve_access(read, state)
        if isinstance(access.descriptor.dtype, dtypes.pyobject):
            raise state.context.unsupported(
                "Indirect memlet index references an interpreter-only container", statement, "indirect-memlet"
            )
        synthetic = _fresh_connector("__ind", in_memlets, out_memlets)
        _check_connector(synthetic, in_memlets, out_memlets, state, statement)
        in_memlets[synthetic] = Memlet(data=access.container, subset=access.subset)
        index_names[astutils.unparse(read)] = synthetic

    index = substitute_index_reads(array_expression.slice, index_names)
    index = wrap_negative_indices(array_expression.slice, index, array_access.descriptor.shape, state)
    index_code = astutils.unparse(index)
    if is_input:
        in_memlets[connector + "__arr"] = Memlet(data=array_access.container, subset=array_access.subset)
        prelude.append(f"{connector} = {connector}__arr[{index_code}]")
    else:
        out_memlets[connector + "__arr"] = Memlet(data=array_access.container, subset=array_access.subset)
        epilogue.append(f"{connector}__arr[{index_code}] = {connector}")


def _fresh_connector(prefix: str, in_memlets: dict[str, Memlet], out_memlets: dict[str, Memlet]) -> str:
    index = 0
    while f"{prefix}{index}" in in_memlets or f"{prefix}{index}" in out_memlets:
        index += 1
    return f"{prefix}{index}"


def _value_container(source: ast.expr, state: LoweringState, statement: ast.stmt) -> DataAccess | None:
    """
    Stores the source of a memlet in a new scalar if it is a number or a symbolic expression instead of data. For
    example, the argument of a function can be a container in one call and a constant in another.

    :return: The new container, or None if the source is not such a value.
    """
    if not isinstance(source, (ast.Constant, ast.Name, ast.UnaryOp, ast.BinOp)):
        return None
    if isinstance(source, ast.Constant) and not isinstance(source.value, (bool, numbers.Number)):
        return None
    if any(isinstance(node, ast.Name) and not _names_a_symbol(node.id, state) for node in ast.walk(source)):
        return None
    dtype = state.inference.infer(source).dtype
    if not isinstance(dtype, dtypes.typeclass):
        return None
    descriptor = data.Scalar(dtype)
    container = state.context.add_container("__value", descriptor)
    target = DataAccess.whole(container, descriptor)
    elementwise.emit_computation(target, source, statement, state)
    return target


def _parse_tasklet_memlet(
    memlet_expression: ast.expr,
    connector_expression: ast.expr,
    defined: dict,
    state: LoweringState,
    statement: ast.stmt,
):
    """
    Parses a memlet of a tasklet.

    :raises DaceUsageError: If the statement is not a valid memlet.
    :raises UnsupportedFeatureError: If parsing fails for another reason, which creates a callback. The container may only be available in the
        interpreter, and an invalid memlet raises an error there as well.
    """
    try:
        return parse_memlet(
            _shim(state), memlet_expression, connector_expression, defined, state.context.is_nonnegative
        )
    except (UnsupportedFeatureError, DaceUsageError):
        raise
    except Exception as error:
        raise state.context.unsupported(f"Cannot parse tasklet memlet: {error}", statement, "memlet-parse")


def _names_a_symbol(name: str, state: LoweringState) -> bool:
    """
    Whether a name refers to a symbol instead of a container. Symbols of the program, such as ``N`` in
    ``A: dace.int64[N]``, are not part of the name bindings.
    """
    binding = state.context.resolve(name)
    if binding is not None:
        return binding.kind == "symbol"
    return name in state.context.symbols


def _reject_symbol_memlet_target(target: ast.expr, state: LoweringState, statement: ast.stmt) -> None:
    """Raises an error for ``local >> N`` with a symbol ``N``, which cannot be written."""
    name = target
    while isinstance(name, ast.Subscript):
        name = name.value
    # Called programs contain the values of symbols that are known
    is_number = isinstance(name, ast.Constant) and isinstance(name.value, numbers.Number)
    if is_number or isinstance(name, ast.Name) and _names_a_symbol(name.id, state):
        raise DaceUsageError(None, statement, "Symbolic variables cannot be used as memlet targets")


def _stored_names(target: ast.expr) -> Iterator[ast.Name]:
    """The names that an assignment target writes, which does not include indices (``i`` in ``b[i]``)."""
    if isinstance(target, ast.Name):
        yield target
    elif isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from _stored_names(element)
    elif isinstance(target, (ast.Subscript, ast.Attribute, ast.Starred)):
        yield from _stored_names(target.value)


def _validate_tasklet_body(
    code_statements: list[ast.stmt], in_memlets: dict[str, Memlet], out_memlets: dict[str, Memlet], state: LoweringState
) -> None:
    """
    Raises an error if the code of a tasklet uses a container without a memlet, assigns to a symbol, or calls a Python
    function that returns an array. Symbols can be read.
    """
    connectors = set(in_memlets) | set(out_memlets)

    for statement in code_statements:
        for node in ast.walk(statement):
            targets: list[ast.expr] = []
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            for target in targets:
                for name in _stored_names(target):
                    if name.id in connectors:
                        continue
                    if _names_a_symbol(name.id, state):
                        raise DaceUsageError(
                            None,
                            statement,
                            f'Cannot store into symbol "{name.id}" from a tasklet: a symbol is a '
                            "compile-time value and has no storage to write to",
                        )

    for statement in code_statements:
        for node in ast.walk(statement):
            if not isinstance(node, ast.Name) or node.id in connectors:
                continue
            binding = state.context.resolve(node.id)
            if binding is not None and binding.kind == "container":
                raise DaceUsageError(
                    None,
                    statement,
                    f'"{node.id}" is a data container and cannot be accessed directly in tasklet '
                    f'code: route it through a memlet ("{node.id}_local << {node.id}[...]") and use the '
                    "connector name instead",
                )

    # Callbacks write arrays to a pointer, which a tasklet does not have
    for statement in code_statements:
        for node in ast.walk(statement):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            symbol = state.context.symbols.get(node.func.id)
            dtype = getattr(symbol, "dtype", symbol)
            if isinstance(dtype, dtypes.callback) and not dtype.is_scalar_function():
                raise DaceUsageError(
                    None,
                    statement,
                    "Python callbacks that return arrays are not supported within `dace.tasklet` "
                    f'scopes. Please use function "{node.func.id}" outside of a tasklet.',
                )


def _memlet_binop(statement: ast.stmt) -> ast.BinOp | None:
    """Return the shift binop of a memlet statement, or None."""
    if (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.BinOp)
        and isinstance(statement.value.op, (ast.LShift, ast.RShift))
    ):
        return statement.value
    return None


def _check_connector(
    connector: str | None,
    in_memlets: dict[str, Memlet],
    out_memlets: dict[str, Memlet],
    state: LoweringState,
    statement: ast.stmt,
) -> None:
    if connector is None:
        raise DaceUsageError(None, statement, "Memlet statements require a local connector name")
    if connector in in_memlets or connector in out_memlets:
        raise DaceUsageError(None, statement, f'Local variable "{connector}" is already a tasklet input or output')


def _to_repository(memlet: Memlet, state: LoweringState, statement: ast.stmt) -> Memlet:
    """Rewrite a parsed memlet to reference the repository container name."""
    binding = state.context.resolve(memlet.data)
    if binding is None or binding.kind != "container":
        raise state.context.unsupported(
            f'Tasklet memlet references unknown container "{memlet.data}"', statement, "memlet-parse"
        )
    if isinstance(state.context.containers[binding.container].dtype, dtypes.pyobject):
        # The interpreter created this container, so the tasklet has to run there as well
        raise state.context.unsupported(
            f'Tasklet memlet references interpreter-only container "{memlet.data}"', statement, "pyobject-propagation"
        )
    memlet.data = binding.container
    return memlet


@rule(ExplicitConsume)
def lower_explicit_consume(statement: ExplicitConsume, state: LoweringState) -> None:
    """
    Lowers a consume scope. The current element is read from the stream with a dynamic memlet, either by the tasklet of
    a ``@dace.consume`` function itself, or by a tasklet that writes it to a scalar in a ``@dace.consumescope``
    function. The index of the processing element becomes a symbol.
    """
    stream_access = resolve_access(statement.stream, state) if statement.stream is not None else None
    is_known = stream_access is not None and not isinstance(stream_access.descriptor.dtype, dtypes.pyobject)
    if is_known and not isinstance(stream_access.descriptor, data.Stream):
        raise DaceUsageError(
            None, statement, f'A consume scope requires a stream, but got "{astutils.unparse(statement.stream)}"'
        )
    if stream_access is None or not isinstance(stream_access.descriptor, data.Stream):
        raise state.context.unsupported(
            f'Consume scope requires a stream input (got "{astutils.unparse(statement.stream)}")',
            statement,
            "explicit-consume",
        )
    try:
        num_pes = symbolic.pystr_to_symbolic(statement.num_pes_src)
    except Exception:
        raise state.context.unsupported(
            f'Cannot parse consume processing-element count "{statement.num_pes_src}"', statement, "explicit-consume"
        )
    chunksize = state.inference.constant_int(ast.parse(statement.chunksize_src, mode="eval").body) or 1
    condition = CodeBlock(statement.condition_src) if statement.condition_src is not None else None

    # As in maps, the names of the element and the processing element have their previous meaning after the scope
    previous = state.context.snapshot()
    state.context.bind_symbol(statement.pe_index)
    consume_node = nodes.Consume(statement.label, (statement.pe_index, num_pes), condition, chunksize=chunksize)
    element_memlet = Memlet(data=stream_access.container, subset=subsets.Range([(0, 0, 1)]))
    element_memlet.dynamic = True
    element_memlet.volume = -1

    with state.emitter.scope(tn.ConsumeScope(node=nodes.ConsumeEntry(consume_node), children=[])):
        if statement.scope_body:
            element_descriptor = data.Scalar(stream_access.descriptor.dtype)
            element_container = state.context.add_container(statement.element, element_descriptor)
            state.context.bind(statement.element, element_container)
            state.emitter.emit_tasklet(
                f"{statement.label}_pop",
                "__out = __stream",
                {"__stream": copy.deepcopy(element_memlet)},
                {"__out": Memlet(data=element_container, subset="0")},
            )
            state.lower_body(statement.statements)
        else:
            tasklet = ExplicitTasklet(label=statement.label, statements=statement.statements, location=statement)
            lower_explicit_tasklet(tasklet, state, extra_inputs={statement.element: element_memlet})
    state.context.restore_names((statement.pe_index, statement.element), previous)


def lower_container_memlet(statement: ast.Expr, state: LoweringState) -> bool:
    """
    Lowers a memlet between two containers, such as ``tmp << A[i]``, ``A[i] >> stream(-1)``, or
    ``tmp >> B(1, lambda a, b: a + b)[:]``.

    :return: False if an operand is not a container, so that the statement is an operator of Python.
    :raises DaceUsageError: If the sizes differ, or if the index of a target that is not simply overwritten depends on data.
    """
    source, target = statement.value.left, statement.value.right
    if isinstance(statement.value.op, ast.LShift):
        source, target = target, source
    (source, _), (target, annotations) = split_memlet(source), split_memlet(target)
    source_descriptor, target_descriptor = _container_descriptor(source, state), _container_descriptor(target, state)
    to_stream = isinstance(target_descriptor, data.Stream)
    if target_descriptor is None or (source_descriptor is None and not to_stream):
        return False

    source_access = target_access = None
    with contextlib.suppress(UnsupportedFeatureError):  # An index that depends on data
        source_access = resolve_access(source, state)
    with contextlib.suppress(UnsupportedFeatureError):
        target_access = resolve_access(target, state)

    has_same_size = None
    if source_access is not None and target_access is not None:
        has_same_size = symbolic.equal(source_access.subset.num_elements(), target_access.subset.num_elements())
    is_array_copy = not to_stream and not isinstance(source_descriptor, data.Stream)
    if is_array_copy and has_same_size is False and (len(annotations) == 2 or not source_access.is_scalar_access):
        raise DaceUsageError(None, statement, "The two sides of a memlet have different sizes")
    is_assignment = is_array_copy and len(annotations) < 2
    if has_same_size:  # An assignment cannot change the shape
        is_assignment &= nondegenerate_shape(source_access.subset) == nondegenerate_shape(target_access.subset)
    if is_assignment:
        if not isinstance(target, ast.Subscript) and isinstance(target_descriptor, data.Array):
            target = ast.Subscript(target, ast.Slice(), ast.Store())
        assignment = ast.copy_location(ast.Assign(targets=[target], value=source), statement)
        lower_statement(ast.fix_missing_locations(assignment), state)
        return True

    if source_access is None:
        source_access = _value_container(source, state, statement)
    if source_access is None:
        name = ast.copy_location(ast.Name(state.context.fresh_name("__source"), ast.Store()), statement)
        lower_statement(ast.copy_location(ast.Assign(targets=[name], value=source), statement), state)
        source_access = resolve_access(name, state)
    if target_access is None:
        raise DaceUsageError(
            None, statement, "The index of a memlet target depends on data. Use a tasklet or an assignment instead"
        )

    volume = state.inference.constant_int(annotations[0]) if annotations else None
    wcr = annotations[1] if len(annotations) == 2 else None
    if wcr is not None and not to_stream and source_access.is_scalar_access and target_access.is_scalar_access:
        # Code generation does not support conflict resolution in copies of a single element
        in_memlet = Memlet(data=source_access.container, subset=source_access.subset)
        out_memlet = Memlet.simple(target_access.container, target_access.subset, wcr_str=wcr)
        label = f"memlet_{getattr(statement, 'lineno', 0)}"
        state.emitter.emit_tasklet(label, "__out = __inp", {"__inp": in_memlet}, {"__out": out_memlet})
    else:
        memlet = Memlet.simple(
            source_access.container,
            source_access.subset,
            wcr_str=wcr,
            other_subset_str=target_access.subset,
            num_accesses=volume,
        )
        state.emitter.emit(tn.CopyNode(target=target_access.container, memlet=memlet))
    state.context.record_value(target_access.container)
    return True


def _container_descriptor(expression: ast.expr, state: LoweringState) -> data.Data | None:
    """The descriptor of the container that a memlet accesses, or None if there is none in compiled code."""
    base = resolve_access(expression.value if isinstance(expression, ast.Subscript) else expression, state)
    return None if base is None or isinstance(base.descriptor.dtype, dtypes.pyobject) else base.descriptor


def _language(statement: ExplicitTasklet, intrinsic_code: str | None, state: LoweringState) -> dtypes.Language:
    if statement.language is not None:
        try:
            return dtypes.Language[statement.language]
        except KeyError:
            raise DaceUsageError(None, statement, f'Unknown tasklet language "{statement.language}"')
    return dtypes.Language.CPP if intrinsic_code is not None else dtypes.Language.Python
