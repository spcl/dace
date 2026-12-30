# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
The Canonical Python AST (CPA), the restricted AST subset that canonicalization produces.

Every canonical type of statement has exactly one lowering rule. Statements that cannot be reduced to this grammar
become :class:`OpaqueStmt`, which lowers to a Python callback::

    stmt := Assign(target, flat)         # single target: dataref | Subscript(dataref, idx)
          | Assign(Tuple[Name], atom)    # unpacks a value, whose type decides how
          | AnnAssign(Name, T)           # declaration without a value
          | Expr(Call)                   # call without a result
          | Expr(BinOp(memlet, << | >>, memlet))            # copy between containers
          | If(test, [stmt], [stmt])
          | While(test, [stmt])          # other tests are evaluated in the loop body
          | For(Name, range(atom, atom, atom), [stmt])
          | For(Name | Tuple[Name], <dace.map expression>, [stmt])    # e.g., dace.map[...] @ ScheduleType
          | For(target, iterable, [stmt])                    # target may contain nested tuples
          | Return(atom | Tuple[atom] | None)
          | Break | Continue | Pass
          | Delete([Name])
          | ExplicitTasklet | ExplicitConsume | NamedRegionStmt([stmt]) | OpaqueStmt

    iterable := atom | range(atom, atom, atom) | f(iterable...)    # f is enumerate, zip, reversed or iter

    flat  := test
           | List[atom] | Tuple[atom]
           | Call(atom, [argument...], keywords with argument values)

    argument := atom | Lambda
    memlet   := operand | dataref(atom, [Lambda]) | dataref(atom, [Lambda])[idx]    # with volume and conflict resolution

    atomexpr := operand
              | BinOp(operand, op, operand)
              | Compare(operand, op, operand)

    test := atomexpr | BoolOp([test...]) | UnaryOp(Not, test)

    operand := atom | Subscript(dataref, idx) | UnaryOp(op, operand)

    dataref := Name | Attribute(Name)    # container or structure member

    atom  := Name | Constant | UnaryOp(op, atom) | Attribute(atom)

    idx     := idxexpr | Slice(idxexpr?, idxexpr?, idxexpr?) | Tuple([idx...])

    idxexpr := operand | BinOp(operand, op, operand)    # subscripts inside must not contain other subscripts

Only the syntax determines whether a statement is opaque. Whether a canonical ``Call`` can be lowered is decided later.
"""

import ast
import copy
from collections.abc import Iterable
from typing import Any, NamedTuple

from dace.frontend.python import astutils
from dace.frontend.python.common import DaceUsageError
from dace.frontend.python.nextgen.common import CanonicalViolationError


class CollectedItems(NamedTuple):
    """
    The canonical form of a list comprehension: a loop that computes one item in each iteration.

    :param name: The name of the list.
    :param item: The name that the loop assigns the item to.
    :param statements: Statements, the last of which is the loop.
    """

    name: str
    item: str
    statements: list[ast.stmt]


class OpaqueStmt(ast.stmt):
    """
    Marker for one or more statements that must run in the Python interpreter.

    :param original: The first original statement.
    :param reason: Human-readable reason why the statement is opaque.
    :param inputs: Names that the statements read, except for names that they produce themselves.
    :param outputs: Names that the statements write.
    :param originals: All original statements, in order. Defaults to ``[original]``.
    :param native: Canonical statements that create the elements of a list (see :class:`CollectedItems`), which are used
        instead of the interpreter if they can be lowered.
    """

    _fields = ()

    def __init__(
        self,
        original: ast.stmt | None = None,
        reason: str = "",
        inputs: set[str] | None = None,
        outputs: set[str] | None = None,
        originals: list[ast.stmt] | None = None,
        native: "CollectedItems | None" = None,
    ):
        # ``copy.deepcopy`` creates AST nodes without arguments, so every parameter needs a default value
        super().__init__()
        self.original = original
        self.reason = reason
        self.inputs = inputs if inputs is not None else set()
        self.outputs = outputs if outputs is not None else set()
        self.originals = list(originals) if originals is not None else ([original] if original is not None else [])
        self.native = native
        if original is not None:
            ast.copy_location(self, original)

    @property
    def always_raises(self) -> bool:
        """Whether nothing can run after the statements, as the last one is a ``raise`` statement."""
        return bool(self.originals) and isinstance(self.originals[-1], ast.Raise)


class ExplicitTasklet(ast.stmt):
    """
    Marker for tasklets with explicit dataflow (``with dace.tasklet:`` blocks and ``@dace.tasklet`` functions).

    Canonicalization must not change the body, which is the code of a tasklet. Lowering parses its memlets
    (``local << A[i]``, ``local >> B[i]``).

    :param label: Tasklet label (function name or generated from the line).
    :param statements: The statements of the tasklet body.
    :param language: Optional language name (e.g. ``'Python'``, ``'CPP'``).
    :param side_effects: Whether the tasklet has side effects, or None if not given.
    :param code_global: Code in the global scope of the generated file.
    :param code_init: Initialization code.
    :param code_exit: Finalization code.
    :param location: The node from which to copy the source location.
    :param original: The original statement, which is used if the surrounding code becomes a callback. None for tasklets
        that are not a statement of their own (e.g., the body of a ``@dace.map`` function).
    """

    _fields = ()

    def __init__(
        self,
        label: str = "",
        statements: list[ast.stmt] | None = None,
        language: str | None = None,
        side_effects: bool | None = None,
        code_global: str = "",
        code_init: str = "",
        code_exit: str = "",
        location: ast.AST | None = None,
        original: ast.stmt | None = None,
    ):
        # See :class:`OpaqueStmt` for the default values
        super().__init__()
        self.label = label
        self.statements = statements if statements is not None else []
        self.language = language
        self.side_effects = side_effects
        self.code_global = code_global
        self.code_init = code_init
        self.code_exit = code_exit
        self.original = original
        if location is not None:
            ast.copy_location(self, location)


class NamedRegionStmt(ast.stmt):
    """
    Marker for a group of statements with a label (``with dace.named("phase 1"):``).

    The body is ordinary program code, which is visible to all traversals of the syntax tree.

    :param label: The label of the region.
    :param body: The statements in the region.
    :param location: The node from which to copy the source location.
    :param original: The original ``with`` statement, which is used if the surrounding code becomes a callback.
    """

    _fields = ("body",)
    _field_types = {"body": list[ast.stmt]}

    def __init__(
        self,
        label: str = "",
        body: list[ast.stmt] | None = None,
        location: ast.AST | None = None,
        original: ast.stmt | None = None,
    ):
        # See :class:`OpaqueStmt` for the default values
        super().__init__(body=body if body is not None else [])
        self.label = label
        self.original = original
        if location is not None:
            ast.copy_location(self, location)


class ExplicitConsume(ast.stmt):
    """
    Marker for consume scopes (``@dace.consume(stream, num_pes[, condition, chunksize])`` and
    ``@dace.consumescope(...)`` functions). The function has two parameters: the stream element and the index of the
    processing element.

    :param label: Scope label (the function name).
    :param stream: The stream expression.
    :param num_pes_src: Source code of the number of processing elements.
    :param condition_src: Source code of the condition to stop, or None to run until the stream is empty.
    :param chunksize_src: Source code of the chunk size.
    :param element: Name of the parameter for the stream element.
    :param pe_index: Name of the parameter for the index of the processing element.
    :param statements: The function body: canonical statements for ``consumescope``, or tasklet code for ``consume``.
    :param scope_body: Whether the function is a ``@dace.consumescope``.
    :param location: The node from which to copy the source location.
    :param original: The original function, which is used if the surrounding code becomes a callback.
    """

    _fields = ()

    def __init__(
        self,
        label: str = "",
        stream: ast.expr | None = None,
        num_pes_src: str = "1",
        condition_src: str | None = None,
        chunksize_src: str = "1",
        element: str = "",
        pe_index: str = "",
        statements: list[ast.stmt] | None = None,
        scope_body: bool = False,
        location: ast.AST | None = None,
        original: ast.stmt | None = None,
    ):
        # See :class:`OpaqueStmt` for the default values
        super().__init__()
        self.label = label
        self.stream = stream
        self.num_pes_src = num_pes_src
        self.condition_src = condition_src
        self.chunksize_src = chunksize_src
        self.element = element
        self.pe_index = pe_index
        self.statements = statements if statements is not None else []
        self.scope_body = scope_body
        self.original = original
        if location is not None:
            ast.copy_location(self, location)


#: The fields of statements that contain expressions, but not the statements of a body
EXPRESSION_FIELDS = {
    ast.Assign: ("value", "targets"),
    ast.Expr: ("value",),
    ast.If: ("test",),
    ast.For: ("iter",),
    ast.Return: ("value",),
}


def subscripts(statement: ast.stmt) -> list[ast.Subscript]:
    """Returns the subscripts in the :data:`EXPRESSION_FIELDS` of a statement."""
    fields = [getattr(statement, name) for name in EXPRESSION_FIELDS.get(type(statement), ())]
    expressions = [each for field in fields for each in (field if isinstance(field, list) else [field])]
    return [node for each in expressions if each for node in ast.walk(each) if isinstance(node, ast.Subscript)]


def copy_expressions(statement: ast.stmt) -> ast.stmt:
    """Copies a statement and its :data:`EXPRESSION_FIELDS`, but not the statements of its body."""
    result = copy.copy(statement)
    for name in EXPRESSION_FIELDS.get(type(statement), ()):
        value = getattr(statement, name)
        if isinstance(value, list):
            setattr(result, name, [astutils.copy_tree(each) for each in value])
        elif value is not None:
            setattr(result, name, astutils.copy_tree(value))
    return result


#: Canonical statement markers whose contents no canonicalization pass may touch.
CANONICAL_LEAVES = (OpaqueStmt, ExplicitTasklet, ExplicitConsume)


def walk(code: ast.AST | Iterable[ast.AST]) -> Iterable[ast.AST]:
    """
    Visits all nodes of syntax trees like ``ast.walk``, including the contents of the :data:`CANONICAL_LEAVES`.

    Passes have to use this function if they need to know where a name is used. The contents must not be changed.
    """
    remaining = [code] if isinstance(code, ast.AST) else list(code)
    while remaining:
        node = remaining.pop()
        yield node
        remaining.extend(ast.iter_child_nodes(node))
        if isinstance(node, OpaqueStmt):
            remaining.extend(node.originals)
        elif isinstance(node, (ExplicitTasklet, ExplicitConsume)):
            remaining.extend(node.statements)
            if isinstance(node, ExplicitConsume) and node.stream is not None:
                remaining.append(node.stream)


def statement_lists(statement: ast.stmt) -> list[list[ast.stmt]]:
    """
    The lists of statements directly in a compound statement, such as branches, the handlers of ``try`` and the cases of
    ``match``. The bodies of functions and classes are not included, as they do not run as a part of the statement.
    """
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return []
    result = []
    for _, value in ast.iter_fields(statement):
        if not isinstance(value, list) or not value:
            continue
        if isinstance(value[0], ast.stmt):
            result.append(value)
        elif isinstance(value[0], (ast.ExceptHandler, ast.match_case)):
            result.extend(each.body for each in value)
    return result


def loop_exit_lists(body: list[ast.stmt]) -> Iterable[list[ast.stmt]]:
    """
    All lists of statements in the body of a loop in which ``break`` and ``continue`` refer to this loop, including the
    body itself.
    """
    yield body
    for statement in list(body):
        # Statements in the ``else`` clause of a nested loop belong to the loop around it
        is_loop = isinstance(statement, (ast.For, ast.AsyncFor, ast.While))
        for each in [statement.orelse] if is_loop else statement_lists(statement):
            yield from loop_exit_lists(each)


def is_atom(node: ast.AST) -> bool:
    """Check whether an expression is a canonical atom."""
    if isinstance(node, (ast.Name, ast.Constant)):
        return True
    if isinstance(node, ast.UnaryOp):
        return is_atom(node.operand)
    if isinstance(node, ast.Attribute):
        return is_atom(node.value)
    return False


def is_dataref(node: ast.AST) -> bool:
    """
    Check whether an expression is a canonical data reference: a name, or an attribute of a name (a structure member).
    """
    if isinstance(node, ast.Name):
        return True
    return isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)


def is_operand(node: ast.AST) -> bool:
    """Check whether an expression is a canonical operator operand: an atom or a data subscript."""
    if is_atom(node):
        return True
    if isinstance(node, ast.Subscript):
        return is_dataref(node.value) and is_index(node.slice)
    if isinstance(node, ast.UnaryOp):
        return is_operand(node.operand)
    return False


def is_atomexpr(node: ast.AST) -> bool:
    """Check whether an expression is a canonical atomic expression (depth-1)."""
    if is_operand(node):
        return True
    if isinstance(node, ast.BinOp):
        return is_operand(node.left) and is_operand(node.right)
    if isinstance(node, ast.Compare):
        return len(node.ops) == 1 and is_operand(node.left) and is_operand(node.comparators[0])
    return False


def is_test(node: ast.AST) -> bool:
    """Check whether an expression is a canonical condition: a combination of atomic expressions."""
    if isinstance(node, ast.BoolOp):
        return all(is_test(value) for value in node.values)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return is_test(node.operand)
    return is_atomexpr(node)


def is_bounded_index_operand(node: ast.AST) -> bool:
    """
    Check whether an expression is valid as an operand in an index: an atom, or a data subscript whose own index only
    consists of atoms (``columns[j]`` in ``x[columns[j]]``).

    Unlike :func:`is_operand`, this limits the depth to one level of indirection. Deeper expressions (``A[x[x[i]]]``)
    are not canonical and are hoisted into temporaries.
    """
    if is_atom(node):
        return True
    if isinstance(node, ast.Subscript):
        return is_dataref(node.value) and _is_atom_index(node.slice)
    if isinstance(node, ast.UnaryOp):
        return is_bounded_index_operand(node.operand)
    return False


def _is_atom_index(node: ast.AST) -> bool:
    """
    Check whether an index only has atoms and arithmetic on two atoms, such as ``ptr[i + 1]``, but no other subscript.
    """
    if isinstance(node, ast.Slice):
        return all(part is None or _is_atom_index(part) for part in (node.lower, node.upper, node.step))
    if isinstance(node, ast.Tuple):
        return all(_is_atom_index(element) for element in node.elts)
    if isinstance(node, ast.BinOp):
        return is_atom(node.left) and is_atom(node.right)
    return is_atom(node)


def is_index_expr(node: ast.AST) -> bool:
    """Check whether an expression is a canonical index expression: an operand or a binary operation on two operands."""
    if is_bounded_index_operand(node):
        return True
    if isinstance(node, ast.BinOp):
        return is_bounded_index_operand(node.left) and is_bounded_index_operand(node.right)
    return False


def is_index(node: ast.AST) -> bool:
    """Check whether an expression is a canonical subscript index."""
    if isinstance(node, ast.Slice):
        return all(part is None or is_index_expr(part) for part in (node.lower, node.upper, node.step))
    if isinstance(node, ast.Tuple):
        return all(is_index(element) for element in node.elts)
    return is_index_expr(node)


def is_flat(node: ast.AST) -> bool:
    """Check whether an expression is a canonical assignment right-hand side."""
    if is_test(node):
        return True
    if isinstance(node, (ast.List, ast.Tuple)) and not isinstance(getattr(node, "ctx", ast.Load()), ast.Store):
        # Sequence literals of atoms are compile-time values
        return all(is_atom(element) for element in node.elts)
    if isinstance(node, ast.Call):
        callable_ok = is_atom(node.func)
        args_ok = all(is_call_argument(a) for a in node.args)
        kwargs_ok = all(kw.arg is not None and is_call_argument(kw.value) for kw in node.keywords)
        return callable_ok and args_ok and kwargs_ok
    return False


def is_call_argument(node: ast.AST) -> bool:
    """
    Check whether an expression is a canonical call argument: an atom, or a lambda.

    Lambdas are passed to replacements as source code (``dace.reduce(lambda a, b: a + b, ...)``) and cannot be hoisted,
    as no container can hold a function.
    """
    return is_atom(node) or isinstance(node, ast.Lambda)


def is_assign_target(node: ast.AST) -> bool:
    """Check whether an expression is a canonical assignment target."""
    if is_dataref(node):
        return True
    if isinstance(node, ast.Subscript):
        return is_dataref(node.value) and is_index(node.slice)
    return False


def is_dace_map_iterator(node: ast.AST, global_vars: dict[str, Any] | None = None) -> bool:
    """
    Check whether the iterator of a loop is a ``dace.map``.

    The expression is evaluated (see :mod:`~dace.frontend.python.iterators`), so aliased imports and operators on the
    map (``dace.map[...] @ ScheduleType.Sequential``) are supported.

    :param global_vars: The global variables of the program. Without them, only names in the ``dace`` module are found.
    """
    # Avoid import loop
    from dace.frontend.python import interface, iterators

    return isinstance(iterators.iteration_object(node, global_vars), interface.MapGenerator)


def is_range_iterator(node: ast.AST, global_vars: dict[str, Any] | None = None) -> bool:
    """
    Check whether the iterator of a loop is a ``range`` call with three arguments.

    :param global_vars: The global variables of the program, which can define another ``range``. Without them, only the
        built-in function is found.
    """
    from dace.frontend.python import iterators  # Avoid import loop

    return (
        iterators.iteration_callable(node, global_vars) is not None
        and len(node.args) == 3
        and all(is_atom(a) for a in node.args)
        and not node.keywords
    )


def is_shift_statement(node: ast.AST) -> bool:
    """
    Check whether a statement has the form of a memlet between two containers (``tmp << A[i]``, ``A[i] >> stream(-1)``).
    """
    if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.BinOp):
        return False
    return isinstance(node.value.op, (ast.LShift, ast.RShift))


def split_memlet(node: ast.expr) -> tuple[ast.expr, list[ast.expr]]:
    """
    Separates a memlet from its volume and conflict resolution function.

    :return: ``B[i]`` and ``[1, f]`` for ``B(1, f)[i]``.
    """
    call = node.value if isinstance(node, ast.Subscript) else node
    if not isinstance(call, ast.Call) or not is_dataref(call.func) or call.keywords or not 1 <= len(call.args) <= 2:
        return node, []
    if call is node:
        return call.func, call.args
    return ast.copy_location(ast.Subscript(call.func, node.slice, node.ctx), node), call.args


def has_annotated_memlet(node: ast.AST) -> bool:
    """Check whether a statement is a memlet between two containers with a volume (``A[i] >> stream(-1)``)."""
    return is_shift_statement(node) and any(split_memlet(each)[1] for each in (node.value.left, node.value.right))


def _is_memlet(node: ast.expr) -> bool:
    access, annotations = split_memlet(node)
    return is_operand(access) and all(is_call_argument(each) for each in annotations)


def is_iterable(node: ast.AST, global_vars: dict[str, Any] | None = None) -> bool:
    """
    Check whether an expression is a canonical iterable object: an atom, or a call to a built-in function such as
    ``enumerate`` with iterable arguments.

    :param node: The expression.
    :param global_vars: The program's global namespace.
    """
    from dace.frontend.python import iterators  # Avoid import loop

    function = iterators.iteration_function(node, global_vars)
    if function is None:
        return is_atom(node)
    if function is range:
        return is_range_iterator(node, global_vars)
    return all(is_iterable(argument, global_vars) for argument in node.args) and all(
        keyword.arg is not None and is_atom(keyword.value) for keyword in node.keywords
    )


def scope_exit_error(node: ast.stmt, construct: str = "dace.map") -> DaceUsageError:
    """
    Creates the error for a statement that leaves a map or consume scope, whose iterations are independent.

    :param node: A ``return``, ``break`` or ``continue`` statement.
    :param construct: The name of the scope in the program.
    """
    if isinstance(node, ast.Return):
        name = "A map" if construct == "dace.map" else "A consume scope"
        return DaceUsageError(None, node, f"{name} cannot be left with a return statement. Use a loop instead")
    keyword = "break" if isinstance(node, ast.Break) else "continue"
    return DaceUsageError(
        None,
        node,
        f'"{keyword}" is not allowed inside a {construct} scope: its iterations are '
        f"independent and may run in parallel, so there is no sequential order to {keyword} out of. "
        'Use a sequential "for" loop, or guard the body with an "if" instead.',
    )


def check_scope_exits(body: Iterable[ast.stmt], global_vars: dict[str, Any]) -> None:
    """
    Checks that no statement leaves a map or consume scope. This must run before statements become opaque, as Python would
    run the scope as an ordinary loop.

    :param body: The statements of a program, in which explicit dataflow was recognized.
    :param global_vars: The global variables of the program.
    :raises DaceUsageError: If there is such a statement.
    """

    def check(node: ast.AST, scope: str | None, loop_scope: str | None) -> None:
        """
        :param scope: The innermost map or consume scope around the node.
        :param loop_scope: The same scope if there is no loop between it and the node.
        """
        if scope is not None and isinstance(node, ast.Return):
            raise scope_exit_error(node, scope)
        if loop_scope is not None and isinstance(node, (ast.Break, ast.Continue)):
            raise scope_exit_error(node, loop_scope)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(node, ExplicitConsume) and node.scope_body:
            for child in node.statements:
                check(child, "dace.consume", "dace.consume")
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            is_map = isinstance(node, ast.For) and is_dace_map_iterator(node.iter, global_vars)
            for child in node.body:
                check(child, "dace.map" if is_map else scope, "dace.map" if is_map else None)
            for child in node.orelse:
                check(child, scope, loop_scope)
        else:
            for child in ast.iter_child_nodes(node):
                check(child, scope, loop_scope)

    for statement in body:
        check(statement, None, None)


def exits_loop(body: list[ast.stmt]) -> bool:
    """Check whether statements contain a ``break`` or ``continue`` of the loop around them."""
    return any(isinstance(each, (ast.Break, ast.Continue)) for block in loop_exit_lists(body) for each in block)


def is_unpacking(node: ast.stmt) -> bool:
    """Check whether a statement has the canonical form of unpacking (``a, b = value``), without starred targets."""
    if not isinstance(node, ast.Assign) or len(node.targets) != 1:
        return False
    target = node.targets[0]
    return isinstance(target, (ast.Tuple, ast.List)) and all(isinstance(each, ast.Name) for each in target.elts)


def is_return_value(node: ast.AST) -> bool:
    """
    Check whether an expression is a canonical return value: an atom or a tuple of atoms, except for strings, which only
    exist as Python objects.
    """
    if isinstance(node, ast.Tuple):
        return all(is_return_value(element) and not isinstance(element, ast.Tuple) for element in node.elts)
    return is_atom(node) and not (isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)))


def _violations_in_statement(node: ast.stmt, global_vars: dict[str, Any] | None = None) -> Iterable[str]:
    """Yield the CPA violations of a statement, without the statements inside it."""
    if isinstance(node, CANONICAL_LEAVES):
        return
    if isinstance(node, ast.Assign):
        if len(node.targets) != 1:
            yield "Assign must have exactly one target"
        elif is_unpacking(node):
            if not is_atom(node.value):
                yield f"Unsupported value to unpack: {_shorten(node.value)}"
            return
        elif not is_assign_target(node.targets[0]):
            yield f"Unsupported assignment target: {_shorten(node.targets[0])}"
        if not is_flat(node.value):
            yield f"Unsupported assignment value: {_shorten(node.value)}"
    elif isinstance(node, ast.AnnAssign):
        # Annotated assignments with a value are Assign nodes after desugaring
        if node.value is not None or not isinstance(node.target, ast.Name):
            yield f"Unsupported annotated assignment: {_shorten(node)}"
    elif isinstance(node, ast.If):
        if not is_test(node.test):
            yield f"Unsupported condition: {_shorten(node.test)}"
    elif isinstance(node, ast.While):
        if not is_test(node.test):
            yield f"Unsupported condition: {_shorten(node.test)}"
        if node.orelse:
            yield "while-else must be desugared before verification"
    elif isinstance(node, ast.For):
        if is_range_iterator(node.iter, global_vars):
            if not isinstance(node.target, ast.Name):
                yield "range-loop target must be a single name"
        elif is_dace_map_iterator(node.iter, global_vars):
            targets = node.target.elts if isinstance(node.target, ast.Tuple) else [node.target]
            if not all(isinstance(t, ast.Name) for t in targets):
                yield "dace.map loop targets must be names"
        elif is_iterable(node.iter, global_vars):
            targets = [node.target]
            while targets:
                target = targets.pop()
                if isinstance(target, (ast.Tuple, ast.List)):
                    targets.extend(target.elts)
                elif not is_assign_target(target):
                    yield f"Unsupported loop target: {_shorten(target)}"
        else:
            yield f"Unsupported loop iterator: {_shorten(node.iter)}"
        if node.orelse:
            yield "for-else must be desugared before verification"
    elif isinstance(node, ast.Delete):
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            yield "Only names can be deleted"
    elif isinstance(node, ast.Return):
        if node.value is not None and not is_return_value(node.value):
            yield f"Unsupported return value: {_shorten(node.value)}"
    elif isinstance(node, ast.Expr):
        # Of all expressions, only calls and memlets are canonical statements
        is_call = isinstance(node.value, ast.Call) and is_flat(node.value)
        is_memlet = is_shift_statement(node) and _is_memlet(node.value.left) and _is_memlet(node.value.right)
        if not is_call and not is_memlet:
            yield f"Unsupported expression statement: {_shorten(node.value)}"
    elif isinstance(node, (ast.Break, ast.Continue, ast.Pass, NamedRegionStmt)):
        return
    else:
        yield f"Unsupported statement: {_shorten(node)}"


def _shorten(node: ast.AST) -> str:
    """The first line of the source code of a node, for error messages."""
    try:
        return ast.unparse(node).splitlines()[0][:80]
    except (AttributeError, RecursionError, ValueError):  # Statements that only exist in this frontend
        return type(node).__name__


def verify_canonical(
    tree: ast.FunctionDef, filename: str | None = None, global_vars: dict[str, Any] | None = None
) -> None:
    """
    Verify that all statements in a function are canonical.

    :param tree: The function.
    :param filename: The file name for error messages.
    :param global_vars: The global variables of the program, to resolve the iterators of loops.
    :raises CanonicalViolationError: If a statement is not canonical, which is a bug in canonicalization.
    """
    violations: list[str] = []

    def _walk(body: list[ast.stmt]) -> None:
        for statement in body:
            for violation in _violations_in_statement(statement, global_vars):
                line = getattr(statement, "lineno", "?")
                violations.append(f"line {line}: {violation}")
            if isinstance(statement, CANONICAL_LEAVES):
                continue
            for field in ("body", "orelse"):
                child_body = getattr(statement, field, None)
                if child_body:
                    _walk(child_body)

    _walk(tree.body)
    if violations:
        raise CanonicalViolationError(
            "Canonicalization produced non-canonical output (frontend bug):\n" + "\n".join(violations),
            filename=filename,
        )
