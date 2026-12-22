# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
The Canonical Python AST (CPA) contract.

The canonicalization stage reduces arbitrary preprocessed Python programs to
the restricted AST subset defined in this module. The subset is designed so
that the lowering stage can be *total*: every canonical statement type has
exactly one lowering rule, and no lowering rule ever encounters an unexpected
node shape.

Canonical statement grammar::

    stmt := Assign(target, flat)         # single target: Name | Attribute(Name) | Subscript(dataref, idx)
          | AnnAssign(Name, T)           # bare declaration (no value): descriptor hint
          | Expr(Call)                   # call statement (flat call)
          | Expr(BinOp(atom, << | >>, atomexpr))            # stream access
          | If(test, [stmt], [stmt])
          | While(test, [stmt])          # other tests are evaluated in the loop body
          | For(Name, range(atom, atom, atom), [stmt])
          | For([Name...], <dace.map expression>, [stmt])    # any expression evaluating to a
                                                             # map generator, e.g.
                                                             # dace.map[...] @ ScheduleType
          | For(target, iterable, [stmt])                    # target may contain nested tuples
          | Return(atom | Tuple[atom] | None)
          | Break | Continue | Pass
          | Delete([Name])
          | ExplicitTasklet              # explicit-dataflow tasklet (opaque body)
          | ExplicitConsume              # explicit consume scope (stream pop)
          | NamedRegionStmt([stmt])      # labeled statement grouping (dace.named)
          | OpaqueStmt                   # explicit interpreter-fallback marker

    iterable := atom | range(atom, atom, atom) | f(iterable...)    # f is enumerate, zip, reversed or iter

    flat  := test
           | Call(callable-ref, [atom...], keywords with atom values)

    atomexpr := operand
              | BinOp(operand, op, operand)
              | Compare(operand, [op], [operand])

    test := atomexpr | BoolOp([test...]) | UnaryOp(Not, test)

    operand := atom | Subscript(dataref, idx) | UnaryOp(op, operand)

    dataref := Name | Attribute(Name)    # container or single-level structure member
                                          # (nested structure members reach this
                                          # form via ANF hoisting, see
                                          # ANFTransform._as_dataref)

    atom  := Name | Constant | UnaryOp(op, atom) | Attribute-chain over Name

    idx     := idxexpr | Slice(idxexpr?, idxexpr?, idxexpr?) | Tuple([idx...])

    idxexpr := operand | BinOp(operand, op, operand)

Statements that cannot be reduced to this grammar become :class:`OpaqueStmt`
markers carrying the original statement and its input/output name sets, so
that the lowering stage can emit a fully-specified Python callback. This makes
"unhandled AST node" unreachable by construction.

The distinction between syntax and semantics is intentional: canonicalization
marks statements opaque when their *syntax* cannot be reduced (e.g.
``try``/``except``). A canonical ``Call`` whose target turns out to be an
unparseable Python function is resolved by the *call lowering rule*, which
falls back to the same callback outlining path.
"""

import ast
from collections.abc import Iterable
from typing import Any, NamedTuple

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
    Explicit marker for one or more statements that must execute in the
    Python interpreter. Produced only by the canonicalization stage; adjacent
    markers are coalesced by the batching pass into a single marker carrying
    the whole statement run.

    :param original: The first original (non-canonical) statement.
    :param reason: Human-readable reason why the statement is opaque.
    :param inputs: Names read by the statement run (excluding names produced
                   earlier within the same run).
    :param outputs: Names written by the statement run.
    :param originals: All original statements of the run, in order. Defaults
                      to ``[original]``.
    :param native: Canonical statements that create the elements of a list
                   (see :class:`CollectedItems`), which are used instead of the
                   interpreter if they can be lowered.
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
        # All parameters default so ``copy.deepcopy`` can reconstruct the node
        # (``ast.AST.__reduce__`` rebuilds with no arguments, then restores
        # the instance dictionary).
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
    Canonical marker for explicit-dataflow tasklets (``with dace.tasklet:``
    blocks and ``@dace.tasklet``-decorated functions).

    The tasklet body is *tasklet code*, not program code: canonicalization
    passes must not desugar, flatten, or otherwise rewrite it. Memlet
    statements (``local << A[i]``, ``local >> B[i]``) are parsed during
    lowering, when data descriptors are available.

    :param label: Tasklet label (function name or generated from the line).
    :param statements: The raw tasklet body statements.
    :param language: Optional language name (e.g. ``'Python'``, ``'CPP'``).
    :param side_effects: Optional explicit side-effect flag.
    :param code_global: Global-scope code emitted alongside the tasklet.
    :param code_init: Initialization code emitted alongside the tasklet.
    :param code_exit: Finalization code emitted alongside the tasklet.
    :param original: The original (pre-canonicalization) statement, restored
                     when a surrounding region falls back to a callback. None
                     for synthesized tasklets with no standalone source form
                     (e.g. the body of a desugared ``@dace.map`` function).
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
        # All parameters default so ``copy.deepcopy`` can reconstruct the node
        # (``ast.AST.__reduce__`` rebuilds with no arguments).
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
    Canonical marker for a labeled statement grouping (``with dace.named("phase
    1"):``), lowered to a
    :class:`~dace.sdfg.analysis.schedule_tree.treenodes.NamedRegionScope`.

    Unlike the other ``with``-derived markers, the body is ordinary *program*
    code: the label groups statements for readability, profiling and
    transformation targeting without changing what they mean. So ``body`` is
    exposed under the name every canonicalization pass already recurses into
    (``_BodyTransformer._recurse``), and the statements inside are
    canonicalized exactly as they would be outside.

    :param label: The region label.
    :param body: The grouped statements.
    :param original: The original ``with`` statement, restored when a
                     surrounding region falls back to a callback.
    """

    _fields = ()

    def __init__(
        self,
        label: str = "",
        body: list[ast.stmt] | None = None,
        location: ast.AST | None = None,
        original: ast.stmt | None = None,
    ):
        # All parameters default so ``copy.deepcopy`` can reconstruct the node
        # (``ast.AST.__reduce__`` rebuilds with no arguments).
        super().__init__()
        self.label = label
        self.body = body if body is not None else []
        self.original = original
        if location is not None:
            ast.copy_location(self, location)


class ExplicitConsume(ast.stmt):
    """
    Canonical marker for explicit consume scopes (``@dace.consume(stream,
    num_pes[, condition, chunksize])`` and ``@dace.consumescope(...)``
    decorated functions, following the classic frontend's contract: the
    decorated function takes exactly two parameters — the popped stream
    element and the processing-element index).

    :param label: Scope label (the function name).
    :param stream: The stream expression from the decorator (an ``ast.expr``).
    :param num_pes_src: Source text of the number-of-processing-elements
                        argument.
    :param condition_src: Source text of the quiescence condition, or None
                          (run until the stream is empty).
    :param chunksize_src: Source text of the chunk size (default ``'1'``).
    :param element: Name of the popped-element parameter.
    :param pe_index: Name of the processing-element index parameter.
    :param statements: The function body. For the ``consume`` (tasklet) form
                       these are raw tasklet statements; for the
                       ``consumescope`` form they are canonicalized program
                       statements.
    :param scope_body: True for ``@dace.consumescope`` (statement body),
                       False for ``@dace.consume`` (tasklet body).
    :param original: The original decorated FunctionDef, restored when a
                     surrounding region falls back to a callback.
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
        # All parameters default so ``copy.deepcopy`` can reconstruct the node
        # (``ast.AST.__reduce__`` rebuilds with no arguments).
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


#: Canonical statement markers whose contents no canonicalization pass may touch.
CANONICAL_LEAVES = (OpaqueStmt, ExplicitTasklet, ExplicitConsume)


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
    """Check whether an expression is a canonical data reference: a name or a
    single-level attribute over a name (a structure member)."""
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
        return is_operand(node.left) and all(is_operand(c) for c in node.comparators)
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
    Check whether an expression is valid AS PART OF an index expression: an
    atom, or a data subscript (``A_col[j]``) whose OWN index is atom-only.

    This is deliberately NOT :func:`is_operand`: ``is_operand``'s own
    Subscript branch calls :func:`is_index`, which calls :func:`is_index_expr`
    -- if that in turn called ``is_operand`` again on a subscript operand, the
    two functions would mutually recurse with no depth bound, making
    ``A[x[x[i]]]`` (and any deeper nesting) canonical. This helper is the
    depth cutoff: it allows exactly the one level of subscript nesting
    genuine indirection needs (``x[A_col[j]]``'s ``A_col[j]``), and requires
    that nesting's OWN index to be a plain atom, matching every other
    depth-1 rule in this grammar (``is_atomexpr``, ``is_index_expr`` itself).
    Anything deeper is not canonical; ANF hoists it into a temporary instead.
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
    Check whether a subscript index is built from atoms (and depth-1
    arithmetic on atoms) only -- the innermost level
    :func:`is_bounded_index_operand` allows a nested subscript's own index
    to use. Deliberately admits ``ptr[i + 1]``-shaped bounds (a BinOp of two
    atoms), matching :func:`is_index_expr`'s own top-level allowance -- this
    is the measured-working dynamic-range-bound pattern
    (``A[ptr[i]:ptr[i+1]]``, the map-range half of the indirection
    machinery) and must not regress. What it does NOT admit is another
    subscript at this level (``ptr[q[i]]``): that is the actual unbounded
    case being cut off.
    """
    if isinstance(node, ast.Slice):
        return all(part is None or _is_atom_index(part) for part in (node.lower, node.upper, node.step))
    if isinstance(node, ast.Tuple):
        return all(_is_atom_index(element) for element in node.elts)
    if isinstance(node, ast.BinOp):
        return is_atom(node.left) and is_atom(node.right)
    return is_atom(node)


def is_index_expr(node: ast.AST) -> bool:
    """
    Check whether an expression is a canonical index expression (depth-1): a
    bounded index operand (see :func:`is_bounded_index_operand`), or a
    binary operation of two of them (e.g. the ``i + 1`` in ``A[i + 1]``, or
    the ``A_col[j]`` data-read operand in ``x[A_col[j]]``).
    """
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
        # Sequence literals of atoms are compile-time values in the semantic layer
        return all(is_atom(element) for element in node.elts)
    if isinstance(node, ast.Call):
        callable_ok = is_atom(node.func)
        args_ok = all(is_call_argument(a) for a in node.args)
        kwargs_ok = all(kw.arg is not None and is_call_argument(kw.value) for kw in node.keywords)
        return callable_ok and args_ok and kwargs_ok
    return False


def is_call_argument(node: ast.AST) -> bool:
    """
    Check whether an expression is a canonical call argument: an atom, or a
    lambda.

    Lambdas are arguments, never operands — they are the combiner of a
    reduction intrinsic (``dace.reduce(lambda a, b: a + b, ...)``,
    ``dace.elementwise``), which both frontends pass to the replacement
    registry as source text. They cannot be hoisted to
    a temporary the way other compound arguments are, since there is no
    container to hold a Python function.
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
    Check whether a for-loop iterator denotes a ``dace.map`` iteration.

    The check evaluates the header rather than matching its syntax (see
    :mod:`~dace.frontend.python.iterators`), so every spelling that
    produces the same generator object is one canonical form here:
    ``dace.map[...]``, an aliased import (``dc.map[...]``, ``from dace import
    map``), and any operator the generator defines
    (``dace.map[...] @ ScheduleType.Sequential``).

    :param global_vars: The program's global namespace, used to resolve the
        header's names. Without it, only headers rooted in the ``dace`` module
        itself resolve.
    """
    # Deferred to avoid an import cycle during package initialization
    from dace.frontend.python import interface, iterators

    return isinstance(iterators.iteration_object(node, global_vars), interface.MapGenerator)


def is_range_iterator(node: ast.AST, global_vars: dict[str, Any] | None = None) -> bool:
    """
    Check whether a for-loop iterator is a normalized 3-argument ``range`` call.

    Like :func:`is_dace_map_iterator`, the callee is resolved through the
    program globals rather than matched by name (see
    :mod:`~dace.frontend.python.iterators`), so a program that rebinds
    ``range`` is not read as looping over the built-in.

    :param global_vars: The program's global namespace. Without it, only the
        built-in itself resolves.
    """
    from dace.frontend.python import iterators  # Deferred to avoid an import cycle during package initialization

    return (
        iterators.iteration_callable(node, global_vars) is not None
        and len(node.args) == 3
        and all(is_atom(a) for a in node.args)
        and not node.keywords
    )


def is_stream_statement(node: ast.stmt) -> bool:
    """Check whether a statement has the form of a stream access (``stream << value``, ``stream >> array``)."""
    if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.BinOp):
        return False
    return isinstance(node.value.op, (ast.LShift, ast.RShift)) and is_flat(node.value)


def is_iterable(node: ast.AST, global_vars: dict[str, Any] | None = None) -> bool:
    """
    Check whether an expression is a canonical iterable object: an atom, or a call to a built-in function such as
    ``enumerate`` with iterable arguments.

    :param node: The expression.
    :param global_vars: The program's global namespace.
    """
    from dace.frontend.python import iterators  # Deferred to avoid an import cycle during package initialization

    function = iterators.iteration_function(node, global_vars)
    if function is None:
        return is_atom(node)
    if function is range:
        return is_range_iterator(node, global_vars)
    return all(is_iterable(argument, global_vars) for argument in node.args) and all(
        keyword.arg is not None and is_atom(keyword.value) for keyword in node.keywords
    )


def exits_loop(body: Iterable[ast.stmt]) -> bool:
    """Check whether statements contain a ``break`` or ``continue`` of the loop around them."""
    for statement in body:
        if isinstance(statement, (ast.Break, ast.Continue)):
            return True
        if isinstance(statement, (ast.For, ast.While)):
            continue
        if any(exits_loop([child]) for child in ast.iter_child_nodes(statement) if isinstance(child, ast.stmt)):
            return True
    return False


def is_return_value(node: ast.AST) -> bool:
    """
    Check whether an expression is a canonical return value: an atom or a tuple of atoms, except for strings, which only
    exist as Python objects.
    """
    if isinstance(node, ast.Tuple):
        return all(is_return_value(element) and not isinstance(element, ast.Tuple) for element in node.elts)
    return is_atom(node) and not (isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)))


def _violations_in_statement(node: ast.stmt, global_vars: dict[str, Any] | None = None) -> Iterable[str]:
    """
    Yield CPA violations for a single statement (non-recursive).

    :param global_vars: Passed through to :func:`is_range_iterator` and
        :func:`is_dace_map_iterator` so for-iterators are recognized through
        whatever names the program bound them to.
    """
    if isinstance(node, CANONICAL_LEAVES):
        return
    if isinstance(node, ast.Assign):
        if len(node.targets) != 1:
            yield "Assign must have exactly one target"
        elif not is_assign_target(node.targets[0]):
            yield f"Unsupported assignment target: {_shorten(node.targets[0])}"
        if not is_flat(node.value):
            yield f"Unsupported assignment value: {_shorten(node.value)}"
    elif isinstance(node, ast.AnnAssign):
        # Only bare declarations survive desugaring (annotated assignments
        # become Assign nodes carrying the annotation as an attribute).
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
        # Call statements are canonical (nested programs, library calls);
        # other bare expressions are not.
        is_call = isinstance(node.value, ast.Call) and is_flat(node.value)
        if not is_call and not is_stream_statement(node):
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
    Verify the CPA postcondition of the canonicalization stage.

    :param global_vars: Passed through to :func:`is_range_iterator` and
        :func:`is_dace_map_iterator` so for-iterators are recognized through
        whatever names the program bound them to.
    :raises CanonicalViolationError: If any statement violates the contract.
        This indicates a canonicalization bug — the stage is required to be
        total over arbitrary input.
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
