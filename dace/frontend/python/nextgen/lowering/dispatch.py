# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
The type-directed dispatch seam between syntax rules and lowering mechanisms.

Syntax rules (one per canonical statement form) delegate computations here;
this module inspects *operand types* and routes to the appropriate mechanism:

- any pyobject operand: the computation must run in the interpreter
  (callback mechanism),
- static Python sequences mixed with data: materialize, then elementwise,
- data/symbolic/constant operands: elementwise map or tasklet.

Semantic feature gaps (:class:`UnsupportedFeatureError`) also fall back to the
callback mechanism, preserving totality: no user program fails to lower merely
because a construct has no dedicated mechanism yet. Future registry entries
(NumPy functions, library nodes, user dunders) plug in here rather than as
separate per-library rule sets.

Callback provenance: every fallback reason carries a stable kebab-case
``[category]`` prefix (set at the raise site via
``UnsupportedFeatureError(category=...)`` or at the fallback call site), so
discrepancy checks and gap reports can aggregate interpreter fallbacks by
cause. The taxonomy in use:

- ``detected-callback`` — the callee was already wrapped as a Python callback
  by preprocessing (intended interpreter work, mirrored in the classic
  frontend's ``callback_mapping``),
- ``unknown-call:<qualname>`` — a call with no lowering (the
  missing-replacements worklist),
- ``opaque-syntax:<stmt-type>`` — statement outside the CPA subset (marked
  during canonicalization),
- ``pyobject-propagation`` — a consumed operand/callee is an opaque Python
  object produced by an earlier callback,
- ``inline-fallback:<subreason>`` — a nested ``@dace.program`` call that
  could not be inlined,
- ``memlet-parse`` / ``indirect-memlet`` — explicit-tasklet memlet gaps,
- ``data-dependent-subscript``, ``dynamic-bound``, ``broadcast``,
  ``explicit-map``, ``explicit-consume``, ``join-merge``, ``loop-stability``,
  ``type-inference``, ``undefined-name``, ``static-sequence``, ``ufunc``,
  ``array-creation``, ``reduction``, ``reference-set``, ``structure-member``,
  ``assign-target``, ``reshape`` — per-feature semantic gaps,
- ``safety-net`` — an uncategorized error reaching the totality net in
  ``registry.lower_statement`` (highest bug suspicion),
- ``uncategorized`` — a fallback site with no assigned category yet.
"""

import ast
import copy
from typing import Any

import numpy

from dace import data, dtypes, subsets, symbolic
from dace.frontend.python import astutils, preprocessing
from dace.frontend.python.common import DaceSyntaxError
from dace.frontend.python.nextgen.canonical.cpa import OpaqueStmt
from dace.frontend.python.nextgen.canonical.name_flow import name_flow
from dace.frontend.python.nextgen.common import (
    UnsupportedFeatureError,
)
from dace.frontend.python.nextgen.lowering import replacement_calls
from dace.frontend.python.nextgen.lowering.access import (
    DataAccess,
    resolve_access,
    scalar_read_expression,
)
from dace.frontend.python.nextgen.lowering.mechanisms import (
    creation,
    elementwise,
    opaque_values,
    static_values,
    streams,
)
from dace.frontend.python.nextgen.lowering.registry import LoweringState
from dace.frontend.python.nextgen.semantics.indexing import array_index_slots, index_slots, substitute_slots
from dace.frontend.python.nextgen.semantics.inference import Inferred
from dace.frontend.python.nextgen.semantics.values import value_expression
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.sdfg import InterstateEdge

#: Builtin functions over SCALAR operands that are elementwise ufuncs, mapped
#: to the ufunc implementing them, with the argument count that form takes.
_BUILTIN_ELEMENTWISE = {"min": "minimum", "max": "maximum", "abs": "absolute"}
_BUILTIN_ELEMENTWISE_ARITY = {"min": 2, "max": 2, "abs": 1}


def lower_computation(
    target: DataAccess, value: ast.expr, statement: ast.stmt, state: LoweringState, wcr: str | None = None
) -> None:
    """
    Lowers a canonical expression into a target access, or to a callback if this is not possible.

    :param wcr: Conflict-resolution lambda for the write, when the statement is an accumulation inside a dataflow scope.
    """
    try:
        value = static_values.fold_static_subscripts(value, state)
        python_object = _python_object_operand(value, state)
        if python_object is not None:
            # Subscripting an opaque object would only defer a Python ``TypeError``
            opaque_values.reject_opaque_slice(value, statement, state)
            reason = f'the type of "{state.context.describe_expression(python_object)}" is not known'
            fallback_to_callback(statement, state, reason, category="pyobject-propagation")
            return
        compute(target, value, statement, state, wcr)
    except UnsupportedFeatureError as reason:
        fallback_to_callback(statement, state, reason)


def compute(
    target: DataAccess, value: ast.expr, statement: ast.stmt, state: LoweringState, wcr: str | None = None
) -> None:
    """
    Lowers a canonical expression into a target access, dispatching on operand types. See :func:`lower_computation`.

    :raises UnsupportedFeatureError: If the expression has no native form.
    """
    # The index space of NumPy advanced indexing comes from the index arrays, so it uses its own map
    if _lower_advanced_index(target, value, statement, state):
        return
    value = _materialize_advanced_indices(value, statement, state)
    # Operators that do not apply to each element, such as ``@``
    if isinstance(value, (ast.BinOp, ast.UnaryOp)) and state.inference.resolve_replacement(value) is not None:
        inferred = state.inference.infer(value)
        if not replacement_calls.lower_replacement(target, value, inferred, statement, state):
            raise state.context.unsupported(
                f"Unsupported operator: {astutils.unparse(value)}", statement, "registry-operator"
            )
        return
    value = _materialize_attribute_reads(value, state)
    value = _fold_compile_time_boolops(value, state)
    value = static_values.materialize_operands(value, state)
    elementwise.emit_computation(target, value, statement, state, wcr=wcr)


def _fold_compile_time_boolops(value: ast.expr, state: LoweringState) -> ast.expr:
    """
    Replace every ``and``/``or`` over compile-time operands with the operand
    that decides it.

    Python's ``or`` yields a VALUE, not a truth: ``N or False`` is ``N``. The
    same text unparsed into a tasklet is C++'s ``||``, which yields 1, so a
    program returning ``N or False`` returned 1 instead of the number. Only the
    compile-time case folds; over data operands ``or`` is the elementwise
    logical operator the elementwise mechanism already emits correctly.
    """

    class _Folder(ast.NodeTransformer):
        def visit_BoolOp(self, node: ast.BoolOp) -> ast.expr:
            folded = self.generic_visit(node)
            if not isinstance(folded, ast.BoolOp):
                return folded
            decider = state.inference.boolop_decider(folded)
            return folded if decider is None else decider

    return ast.fix_missing_locations(_Folder().visit(astutils.copy_tree(value)))


def _materialize_attribute_reads(value: ast.expr, state: LoweringState) -> ast.expr:
    """Replaces attributes that contain data (``A.T``) in an expression with containers that hold their values."""
    containers: dict[str, str] = {}

    class AttributeReader(ast.NodeTransformer):
        def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
            key = ast.unparse(node)
            if key not in containers:
                access = replacement_calls.read_attribute(node, state)
                if access is None:
                    return self.generic_visit(node)
                containers[key] = access.container
            return ast.copy_location(ast.Name(id=containers[key], ctx=ast.Load()), node)

    if not any(isinstance(node, ast.Attribute) for node in ast.walk(value)):
        return value
    return AttributeReader().visit(astutils.copy_tree(value))


def _lower_advanced_index(target: DataAccess, value: ast.expr, statement: ast.stmt, state: LoweringState) -> bool:
    """
    Emit a bare advanced-indexing read (``b = A[indices]``) straight into the
    target as a gather. Returns False when the value is not such an access, so
    the caller falls through to the ordinary computation paths.

    Nested occurrences (``A[indices] + B``) are handled by
    :func:`_materialize_advanced_indices` instead, which gathers each one into a
    temporary; only the top-level form can write the target directly.
    """
    from dace.frontend.python.nextgen.lowering.mechanisms import advanced_indexing

    access = _advanced_index_access(value, state)
    if access is None:
        return False
    advanced_indexing.emit_gather(target, access, statement, state)
    return True


def _advanced_index_access(value: ast.expr, state: LoweringState):
    """The resolved advanced-indexing access an expression performs, or None if
    it is not an array-valued subscript of a container."""
    from dace.frontend.python.nextgen.lowering.mechanisms import advanced_indexing

    if not isinstance(value, ast.Subscript) or not isinstance(value.value, (ast.Name, ast.Attribute)):
        return None
    base = resolve_access(value.value, state)
    if base is None:
        return None
    value = materialize_array_indices(value, state)
    expr = state.inference.parse_access(value)
    if not expr.arrdims:
        return None
    return advanced_indexing.analyze(value, expr, base.container, base.descriptor, state.context, state.inference)


def materialize_array_indices(node: ast.Subscript, state: LoweringState) -> ast.Subscript:
    """
    Rewrite array-valued index EXPRESSIONS into containers bound to plain
    names, returning the rewritten subscript.

    The shared memlet parser recognizes an advanced (array-valued) index only
    when it is written as a bare name whose descriptor it can look up
    (``memlet_parser._fill_missing_slices``). Anything else -- ``A[ind[0]]``,
    ``A[2:4, ind[1], 3]``, ``A[ind[0] + 1]`` -- is not a name, so the parser
    took it for a symbolic expression, produced a subset referring to a
    function of runtime data, and the access fell back to the interpreter.
    That is a spelling restriction, not a feature boundary: the same access
    written through a temporary already lowered.

    Materializing here reduces every spelling to the one that works. Which
    slots need it is decided by the shared classification
    (:func:`~dace.frontend.python.nextgen.semantics.indexing.array_index_slots`),
    the same one inference uses to give those slots typing placeholders, so
    the two stages cannot disagree about what an index array is.

    :raises UnsupportedFeatureError: If an index expression is array-valued but
        of a dtype advanced indexing does not take (only integer and boolean
        arrays index; a float array is a user error the parser reports).
    """
    replacements = array_index_slots(node.slice, lambda element: _array_index_container(element, node, state))
    return substitute_slots(
        node,
        {
            position: ast.copy_location(ast.Name(id=container, ctx=ast.Load()), node)
            for position, container in replacements.items()
        },
    )


def _array_index_container(element: ast.expr, node: ast.Subscript, state: LoweringState) -> str | None:
    """
    The container holding the value of one array-valued index expression,
    materializing it on first use, or None when the expression is not an
    array-valued index (a scalar, a symbol, or an unresolvable form that the
    ordinary paths report on).
    """
    if isinstance(element, ast.Subscript):
        # ``A[ind.T[0]]``: the index is a subscript of a registry ATTRIBUTE
        # read, which is not a data name either. Materializing the attribute
        # first gives it one, after which it resolves like any other index.
        element = rewrite_attribute_subscript_base(element, state, writable=False)
    try:
        access = resolve_access(element, state)
    except UnsupportedFeatureError:
        access = None  # e.g. a nested indirection; not our case to rewrite

    if access is not None:
        shape = access.numpy_shape
        dtype = access.descriptor.dtype
    else:
        inferred = state.inference.infer(element)
        if not inferred.is_data or inferred.descriptor is None:
            return None
        shape = [size for size in inferred.descriptor.shape if size != 1]
        dtype = inferred.descriptor.dtype
    if not shape:
        return None  # A scalar index is indirection, lowered by the tasklet paths
    if not isinstance(dtype, dtypes.typeclass) or (
        dtype not in dtypes.INTEGER_TYPES and dtype not in (dtypes.bool, dtypes.bool_)
    ):
        raise state.context.unsupported(
            f'Index expression "{state.context.describe_expression(element)}" is an array of {dtype}, '
            "which cannot index (only integer and boolean arrays can)",
            node,
            "advanced-index",
        )

    # A value-numbering key, not a classification one: within a single
    # statement ANF guarantees that the same source text denotes the same
    # value, so an index written twice -- as an accumulation's read and write
    # sides always do -- is evaluated once.
    key = astutils.unparse(element)
    cached = state.index_arrays.get(key)
    if cached is not None:
        return cached

    descriptor = data.Array(dtype, shape)
    container = state.context.add_container("__idxarr", descriptor)
    # Bound to itself so the substituted name resolves as an ordinary container.
    state.context.bind(container, container)
    target = DataAccess(container, subsets.Range.from_array(descriptor), descriptor)
    if access is not None:
        state.emitter.emit(tn.CopyNode(target=container, memlet=Memlet(data=access.container, subset=access.subset)))
    else:
        # A computed index (``ind[0] + 1``): evaluate it into the container.
        elementwise.emit_computation(target, element, node, state)
    state.index_arrays[key] = container
    return container


def materialize_boolean_gathers(value: ast.expr, statement: ast.stmt, state: LoweringState) -> ast.expr:
    """
    Gather every boolean-mask read inside an expression into its own container,
    returning the expression rewritten to read those containers.

    A mask read has a data-dependent result size, which is why it cannot simply
    be typed and then lowered like any other access: inference has no correct
    answer for it before the selected element count is computed. The bare
    top-level form (``B = A[mask]``) solves that by typing and lowering
    together (``rules.assign._lower_boolean_gather_assign``); this does the
    same for every OTHER position -- nested in a computation (``A[mask] +
    1.0``), passed to a call (``np.sum(A[mask])``), written into a subset --
    by performing the gather FIRST. What the rest of the statement then sees is
    an ordinary container whose shape is the symbol the gather minted, so
    inference and lowering proceed from there with nothing special about it.

    Returns the expression unchanged when it contains no mask read, which is
    the overwhelmingly common case.
    """
    replacements: list[tuple[ast.Subscript, ast.Name]] = []
    for node in ast.walk(value):
        if not isinstance(node, ast.Subscript):
            continue
        container = _boolean_gather_container(node, statement, state)
        if container is not None:
            replacements.append((node, ast.copy_location(ast.Name(id=container, ctx=ast.Load()), node)))
    if not replacements:
        return value
    return _substitute_subscripts(value, replacements)


def _mentions_a_boolean_container(slice_node: ast.expr, state: LoweringState) -> bool:
    """
    Whether any index slot reads a boolean container -- a necessary condition
    for the subscript to be a mask read.

    Purely a cheap pre-filter, and deliberately so: it is dictionary lookups
    only, and it runs on every subscript of every assignment. Confirming an
    actual mask read costs a ``resolve_access`` plus a parse, which is far too
    much to spend on the ``A[i]`` that most subscripts are.
    """
    for element in index_slots(slice_node):
        base = element
        while isinstance(base, (ast.Subscript, ast.Attribute)):
            base = base.value
        if not isinstance(base, ast.Name):
            continue
        binding = state.context.resolve(base.id)
        if binding is None or binding.kind != "container":
            continue
        descriptor = state.context.containers.get(binding.container)
        if descriptor is not None and descriptor.dtype in (dtypes.bool, dtypes.bool_):
            return True
    return False


def _boolean_gather_container(node: ast.Subscript, statement: ast.stmt, state: LoweringState) -> str | None:
    """
    Emit the gather for one boolean-mask read and return the container holding
    its result, or None when the subscript is not a mask read at all.

    A mask this frontend cannot express (combined with an integer index array,
    more than one mask, partial coverage) is left alone rather than reported
    here: the ordinary paths reach the same refusal with the message that fits
    the position the access is used in.
    """
    from dace.frontend.python.nextgen.lowering.mechanisms import advanced_indexing

    if not isinstance(node.value, (ast.Name, ast.Attribute)):
        return None
    if not _mentions_a_boolean_container(node.slice, state):
        return None
    try:
        base = resolve_access(node.value, state)
        if base is None:
            return None
        expr = state.inference.parse_access(materialize_array_indices(node, state))
        if not expr.arrdims or not advanced_indexing.has_boolean_index(expr, state.context):
            return None
        mask_container = advanced_indexing.resolve_single_boolean_mask(
            node, expr, base.container, state.context, state.inference
        )
    except UnsupportedFeatureError:
        return None
    access = advanced_indexing.emit_boolean_gather(
        "__maskread", base.container, base.descriptor, mask_container, statement, state, base_subset=expr.subset
    )
    # Bound to itself so the substituted name resolves as an ordinary container
    # read when the enclosing expression is lowered.
    state.context.bind(access.container, access.container)
    return access.container


def _substitute_subscripts(value: ast.expr, replacements: list[tuple[ast.Subscript, ast.Name]]) -> ast.expr:
    """Replace specific subscript NODES (matched by identity, not by text) with
    the names of the containers they were gathered into."""

    class _Substituter(ast.NodeTransformer):
        def visit_Subscript(self, subscript: ast.Subscript) -> ast.AST:
            for original, replacement in replacements:
                if original is subscript:
                    return replacement
            return self.generic_visit(subscript)

    return _Substituter().visit(value)


def materialize_advanced_index_reads(value: ast.expr, statement: ast.stmt, state: LoweringState) -> ast.expr:
    """
    Gather EVERY advanced-indexing read in an expression into a temporary,
    including a top-level one, returning the expression rewritten to read the
    temporaries.

    Used where the value cannot be written straight into the target because the
    target is itself an advanced index (``A[i1] = A[i2]``, a gather and a
    scatter in one statement). Both halves already lower on their own; what
    does not work is doing them at once, because the scatter emits the value
    inside its own map, whose index space is the target's -- not the source's.
    Gathering first is exactly the ``t = A[i2]; A[i1] = t`` spelling that
    always worked, and it also gives NumPy's evaluation order for free: the
    right-hand side is fully read before any element of the target is written,
    which matters when the two overlap.
    """
    return _materialize_advanced_indices(value, statement, state, include_top_level=True)


def _materialize_advanced_indices(
    value: ast.expr, statement: ast.stmt, state: LoweringState, include_top_level: bool = False
) -> ast.expr:
    """
    Gather every advanced-indexing subscript nested inside an expression into a
    temporary container, returning the expression rewritten to read the
    temporaries.

    ANF leaves these in operand position -- a data subscript is a legal operand,
    and canonicalization has no type information with which to tell
    ``A[scalar_i]`` from ``A[index_array]`` -- so the split has to happen here,
    where the index's descriptor is known.

    :param include_top_level: Also gather the expression when it is ITSELF such
                              an access. Off by default: an ordinary assignment
                              writes a top-level access straight into its
                              target, and staging it through a temporary would
                              be a pointless copy.
    """
    from dace.frontend.python.nextgen.lowering.mechanisms import advanced_indexing

    if isinstance(value, ast.Subscript) and not include_top_level:
        return value  # A top-level access writes the real target directly

    replacements: list[tuple[ast.Subscript, ast.Name]] = []
    for node in ast.walk(value):
        if not isinstance(node, ast.Subscript):
            continue
        access = _advanced_index_access(node, state)
        if access is None:
            continue
        shape = [size for size in access.output_shape if size != 1]
        descriptor = data.Array(access.descriptor.dtype, shape) if shape else data.Scalar(access.descriptor.dtype)
        container = state.context.add_container("__advidx", descriptor)
        # Bound to itself so the substituted name resolves as an ordinary
        # container read when the enclosing expression is lowered.
        state.context.bind(container, container)
        temporary = DataAccess(container, subsets.Range.from_array(descriptor), descriptor)
        advanced_indexing.emit_gather(temporary, access, statement, state)
        replacements.append((node, ast.copy_location(ast.Name(id=container, ctx=ast.Load()), node)))

    if not replacements:
        return value
    return _substitute_subscripts(value, replacements)


def lower_call(target: ast.expr | None, call: ast.Call, statement: ast.stmt, state: LoweringState) -> None:
    """
    Lower a canonical call, routing by callee identity and operand types:
    nested ``@dace.program``/SDFG-convertible callees go to the inlining rule,
    registry-known NumPy calls to their mechanisms (elementwise ufuncs, array
    creation, WCR reductions), and everything else to the callback fallback.

    :param target: The assignment target expression, or None for a bare call.
    """
    from dace.frontend.python.nextgen.lowering.rules import calls  # Deferred: rules import this module

    qualname, callee = state.inference.resolve_callee(call.func)
    if _is_forced_callback(call, qualname, callee):
        if isinstance(target, ast.Name) and getattr(statement, "annotation", None) is None:
            # The compiled function has a known type, which the program can continue to use
            result = state.inference.infer_call(call)
            if result is not None and result.is_data:
                statement.annotation = ast.Constant(value=result.descriptor)
        reason = f'"frontend.force_callbacks" contains "{state.context.describe_expression(call.func)}"'
        fallback_to_callback(statement, state, reason, category="forced-callback")
        return
    if calls.is_sdfg_convertible(callee):
        calls.lower_nested_call(target, call, callee, statement, state)
        return
    try:
        if _lower_registry_call(target, call, qualname, callee, statement, state):
            return
    except UnsupportedFeatureError as reason:
        fallback_to_callback(statement, state, reason)
        return
    category = _call_gap_category(call, qualname, state)
    error = state.context.replacement_results.errors.get(qualname)
    if error is not None and qualname.startswith("dace."):  # There is no Python function to call instead
        message = error.message if isinstance(error, DaceSyntaxError) else str(error)
        raise DaceSyntaxError(None, statement, f'Invalid call to "{qualname}": {message}') from error
    if category == "detected-callback":
        message = f'call to Python callback "{qualname}"'
    else:
        message = f'no lowering for call "{qualname}"' + (f": {error}" if error is not None else "")
    fallback_to_callback(statement, state, message, category=category)


def _is_forced_callback(call: ast.Call, qualname: str, callee: Any | None) -> bool:
    """Checks whether the configuration selects a function that can be compiled to run in the interpreter instead."""
    from dace.frontend.python.parser import DaceProgram  # Avoid import loop

    names = [qualname, astutils.rname(call.func)]
    if isinstance(callee, DaceProgram):
        names += [callee.f.__qualname__, f"{callee.f.__module__}.{callee.f.__qualname__}"]
    elif isinstance(call.func, ast.Attribute) and callee is None:
        names.append(f"numpy.ndarray.{call.func.attr}")
    return preprocessing.is_forced_callback(names)


def rewrite_attribute_subscript_base(subscript: ast.Subscript, state: LoweringState, writable: bool) -> ast.Subscript:
    """
    Replaces the base of a subscript with a container, if it is an attribute that contains data (``A.flat[10:15]``).

    :param writable: Whether the subscript is written. The attribute must be a view of its container in this case.
    """
    if not isinstance(subscript.value, ast.Attribute):
        return subscript
    result = copy.copy(subscript)
    attribute = subscript.value.attr
    if writable and attribute in ("real", "imag"):
        access = replacement_calls.create_component_view(subscript.value.value, state)
        indices = subscript.slice.elts if isinstance(subscript.slice, ast.Tuple) else [subscript.slice]
        component = ast.Constant(0 if attribute == "real" else 1)
        result.slice = ast.Tuple([*indices, ast.Constant(Ellipsis), component], ast.Load())
        ast.fix_missing_locations(ast.copy_location(result.slice, subscript.slice))
    else:
        access = replacement_calls.read_attribute(subscript.value, state, writable)
    if access is None:
        return subscript
    result.value = ast.copy_location(ast.Name(id=access.container, ctx=ast.Load()), subscript.value)
    return result


def _call_gap_category(call: ast.Call, qualname: str, state: LoweringState) -> str:
    """
    The provenance category of a call with no lowering: calls whose callee
    preprocessing already wrapped as a Python callback are *intended*
    interpreter work (``detected-callback``, mirrored in the classic
    frontend's ``callback_mapping``); callees that are themselves opaque
    Python objects are downstream of an earlier gap
    (``pyobject-propagation``); everything else is a genuine missing-lowering
    gap, recorded with its qualified name (``unknown-call:<qualname>``).
    """
    callback_mapping = state.emitter.root.callback_mapping
    # Preprocessing rewrites detected-callable call sites to the callback
    # name and records it on the Call node's qualname (or leaves the name as
    # the callee for coroutine/decorated callables).
    detected_names = {astutils.rname(call.func), getattr(call.func, "qualname", None), getattr(call, "qualname", None)}
    if detected_names & set(callback_mapping):
        return "detected-callback"
    if isinstance(call.func, ast.Name):
        binding = state.context.resolve(call.func.id)
        if binding is not None and binding.kind == "container":
            descriptor = state.context.containers[binding.container]
            if isinstance(descriptor.dtype, dtypes.pyobject):
                return "pyobject-propagation"
    return f"unknown-call:{qualname}"


def _promote_scalar_arguments(call: ast.Call, state: LoweringState) -> Inferred | None:
    """
    Bind the integer-SCALAR temporaries a call's arguments name as SYMBOLS,
    defined from their containers by an injected interstate assignment
    (:class:`~...treenodes.AssignNode`), and re-run the call's descriptor
    inference against them.

    Shapes, bounds and axes consist of symbols (see ``doc/extensions/symbolic.rst``, "Symbolic types vs. scalars"), but
    canonicalization stores each compound argument in a container of its own, and the value of a container may only be
    known at run time (``n = counts[0]`` before ``numpy.zeros((n, ))``).

    The binding lasts for this statement only (``LoweringState.
    promoted_scalars``), which is exactly what the definition claims: the
    symbol holds the value the scalar had HERE. The symbol cache the range
    bounds use (``access._index_symbol``) is shared, so a scalar named by both
    an argument and a subset in one statement defines one symbol.

    Attempted only after the un-promoted call fails to type, and rolled back
    (bindings, symbols, and emitted nodes) when promotion does not make it
    type — so an argument the registry is happy to take as a container is
    never disturbed.

    :return: The now-successful inference result, or None if promotion did not
             apply or did not help (nothing is left emitted in that case).
    """
    if state.emitter.in_dataflow_scope:
        # An interstate assignment is not a legal node inside a dataflow scope.
        return None
    candidates = _promotable_scalar_arguments(call, state)
    if not candidates:
        return None

    mark = state.emitter.checkpoint()
    before = state.context.snapshot()
    restore_from = len(state.promoted_scalars)
    defined: list[tuple[str, str]] = []
    promoted = False
    for name, access in candidates:
        read = scalar_read_expression(access, state)
        if read is None:
            continue
        symbol_name = state.reusable_index_symbol(read)
        if symbol_name is None:
            symbol_name = state.context.fresh_name(f"__sym_{name.lstrip('_')}_")
            state.context.symbols[symbol_name] = symbolic.symbol(symbol_name, access.descriptor.dtype)
            # Its value is read out of a container while the program runs, so a
            # container sized by it cannot cross the program boundary -- see
            # ``rules.returns._reject_deferred_size``, which reports the
            # description rather than the generated symbol name.
            state.context.deferred_symbols[symbol_name] = f'the value of "{state.context.describe_expression(read)}"'
            state.emitter.emit(
                tn.AssignNode(
                    name=symbol_name, value=CodeBlock(read), edge=InterstateEdge(assignments={symbol_name: read})
                )
            )
            state.record_index_symbol(read, symbol_name, (access.container,))
            defined.append((read, symbol_name))
        state.promoted_scalars.append((name, state.context.bindings.get(name)))
        state.context.bind_symbol(name, access.descriptor.dtype, symbol_name=symbol_name)
        promoted = True

    inferred = state.inference.infer_call(call) if promoted else None
    if inferred is not None and not _undefined_result_symbols(inferred, state):
        return inferred
    state.emitter.rollback(mark)
    state.context.restore(before)
    del state.promoted_scalars[restore_from:]
    for read, symbol_name in defined:
        state.forget_index_symbol(read)
        state.context.symbols.pop(symbol_name, None)
        state.context.deferred_symbols.pop(symbol_name, None)
    return None


def _undefined_result_symbols(inferred: Inferred, state: LoweringState) -> set[str]:
    """
    The symbols a call's result descriptors are sized by that NOTHING defines.

    A registry implementation may invent a symbol for a scalar argument it
    needs as a number — ``numpy.arange(stop)`` names its result's single
    dimension after the container holding ``stop``
    (``array_creation.arange_promoted_symbol_name``). Inventing the name is
    only half of it: unless the program also assigns the symbol, the result is
    sized by a symbol the SDFG can only ask its caller for, and a shape the
    program itself computed becomes a required program argument. Treated
    exactly like a failure to type, so :func:`_promote_scalar_arguments`
    defines the symbols for real and the same inference is asked again.
    """
    descriptors: tuple[data.Data, ...] = ()
    if inferred.is_data_tuple:
        descriptors = inferred.descriptors or ()
    elif inferred.is_data and inferred.descriptor is not None:
        descriptors = (inferred.descriptor,)
    undefined: set[str] = set()
    for descriptor in descriptors:
        for size in descriptor.shape:
            undefined |= {name for name in symbolic.symlist(size) if name not in state.context.symbols}
    return undefined


def _promotable_scalar_arguments(call: ast.Call, state: LoweringState) -> list[tuple[str, DataAccess]]:
    """
    The names among a call's arguments that hold an integer scalar container,
    as (source name, access) pairs, deduplicated and in argument order.
    Static-sequence arguments are looked through, since a hoisted shape tuple is
    exactly where these appear.
    """
    found: dict[str, DataAccess] = {}

    def collect(expression: ast.expr) -> None:
        if not isinstance(expression, ast.Name):
            return
        binding = state.context.resolve(expression.id)
        if binding is None:
            return
        if binding.kind == "static":
            for element in state.context.static_values[expression.id].elements:
                collect(element)
            return
        if binding.kind != "container" or expression.id in found:
            return
        if binding.container in state.context.symbolic_scalar_values:
            # Already resolvable as a compile-time expression; inference reads
            # the value straight off the name, so there is nothing to promote.
            return
        descriptor = state.context.containers[binding.container]
        if not isinstance(descriptor, data.Scalar) and tuple(descriptor.shape) != (1,):
            return
        try:
            integral = numpy.issubdtype(descriptor.dtype.type, numpy.integer)
        except TypeError:
            return
        if not integral:
            return  # A non-integer scalar is not a symbol; the ordinary paths report it
        found[expression.id] = DataAccess(binding.container, subsets.Range.from_array(descriptor), descriptor)

    for argument in call.args:
        collect(argument)
    for keyword in call.keywords:
        collect(keyword.value)
    return list(found.items())


def _lower_registry_call(
    target: ast.expr | None, call: ast.Call, qualname: str, callee: object, statement: ast.stmt, state: LoweringState
) -> bool:
    """
    Try to lower a call through the descriptor-inference registry and the
    NumPy mechanisms. Returns False when no mechanism applies (the caller
    falls back to a callback).
    """
    inferred = state.inference.infer_call(call)
    if inferred is None or _undefined_result_symbols(inferred, state):
        # An argument the registry reads as a NUMBER but the program holds in a
        # container is a spelling problem, not a missing feature: promote it to
        # a symbol and ask again. A result sized by a symbol nothing defines
        # counts as untyped here — the promotion is what makes such a symbol
        # real, and without it the size would be unanswerable at run time.
        inferred = _promote_scalar_arguments(call, state)
    if inferred is None:
        return False
    if inferred.kind in ("constant", "symbolic"):  # The replacement only computes a value, such as ``len(A)``
        if isinstance(target, ast.Name):
            state.context.bind_constant(target.id, inferred.value)
        elif target is not None:
            access = replacement_calls.target_access(target, inferred, statement, state)
            compute(access, value_expression(inferred.value), statement, state)
        return True
    if inferred.is_none_output and target is not None:
        return False  # Assigns ``None``
    out_access = _out_keyword_access(call, state) if target is None and inferred.is_data else None

    # Python's builtin min/max/abs over scalar operands. These ARE elementwise
    # ufuncs: the classic replacements implement min/max as a pairwise chain of
    # two-scalar comparisons and abs as a single-operand call. Routing them through the elementwise mechanism rather
    # than deferred expansion is what makes them work INSIDE dataflow scopes,
    # where expansion cannot run at all (it needs state machinery).
    if target is not None and not call.keywords:
        builtin_ufunc = _BUILTIN_ELEMENTWISE.get(qualname)
        if builtin_ufunc is not None and len(call.args) == _BUILTIN_ELEMENTWISE_ARITY[qualname]:
            # A self-referential ``b = max(b, x)`` needs no special handling
            # here: it lowers as the plain read-modify-write it is, and
            # ``ResolveWriteConflicts`` turns it into a max conflict resolution
            # if the write turns out to collide.
            target_access = replacement_calls.target_access(target, inferred, statement, state)
            elementwise.emit_ufunc(target_access, builtin_ufunc, call.args, statement, state)
            return True

        # Modulo functions with explicit semantics are operators in tasklet code
        if qualname in symbolic.MODULO_FUNCTIONS and len(call.args) == 2:
            target_access = replacement_calls.target_access(target, inferred, statement, state)
            elementwise.emit_computation(target_access, call, statement, state)
            return True

        # Datatype conversions INSIDE a dataflow scope. Outside one the
        # deferred expansion runs the registry converter itself (and keeps
        # classic's exact behavior); inside, expansion is unavailable, and a
        # cast is just a single-operand tasklet.
        if len(call.args) == 1 and state.emitter.in_dataflow_scope:
            cast_dtype = _converter_dtype(qualname)
            if cast_dtype is not None:
                target_access = replacement_calls.target_access(target, inferred, statement, state)
                elementwise.emit_cast(target_access, cast_dtype, call.args[0], statement, state)
                return True

    # NumPy universal functions, direct (numpy.add(...)) or through one of
    # their reduce/accumulate/outer methods (numpy.add.reduce(...)). A plain
    # elementwise call lowers through the lightweight
    # elementwise mechanism (a single tasklet expression); everything that
    # mechanism cannot express -- reduce/accumulate/outer (which need real
    # reduction/scan/broadcast dataflow) or any keyword argument except out=
    # (where=/axis=/keepdims=/initial=, which the elementwise mechanism has no
    # way to honor) -- defers to the actual registry ufunc implementation
    # through the same deferred-expansion mechanism used for other
    # replacements below. A zero-output call (e.g. ``A.fill(0)``) is never a
    # ufunc match, so it falls through untouched to deferred replacement
    # expansion at the end of this function.
    ufunc_form = state.inference.resolve_ufunc_call(call)
    if ufunc_form is not None:
        ufunc, ufunc_method = ufunc_form
        if (
            ufunc_method is None
            and (not call.keywords or (out_access is not None and [k.arg for k in call.keywords] == ["out"]))
            and not inferred.is_data_tuple
            and (target is not None or out_access is not None)
        ):
            # Positional outputs (``numpy.add(A, B, C)``) are not operands:
            # only the ufunc's first ``nin`` arguments are inputs, and the
            # output container is already resolved in ``out_access``.
            target_access = out_access or replacement_calls.target_access(target, inferred, statement, state)
            elementwise.emit_ufunc(target_access, ufunc.__name__, call.args[: ufunc.nin], statement, state)
            return True

    # Array/stream creation. ``qualname`` is already registry-normalized by
    # ``resolve_callee`` (e.g. ``dace.define_stream``, whose real module is
    # ``dace.frontend.python.wrappers``, normalizes back to the ``dace.``
    # form CREATION_CALLS is keyed on).
    creation_name = qualname
    if target is not None and creation_name in creation.CREATION_CALLS:
        # Keywords this mechanism can honor: either they only affect the
        # descriptor (which inference derived, and the caller already
        # allocated from) or the contents this mechanism writes. Anything else
        # would be silently ignored, so it falls back instead.
        if any(
            keyword.arg not in ("dtype", "fill_value", "shape", "strides", "storage", "lifetime", "buffer_size")
            for keyword in call.keywords
        ):
            return False
        target_access = replacement_calls.target_access(target, inferred, statement, state)
        creation.lower_creation(creation_name, target_access, call, statement, state)
        return True

    # Reductions (``numpy.sum``, ``A.max()``, ...) are NOT intercepted here.
    # They go to the deferred replacement expansion below, which produces a
    # ``Reduce`` library node -- the form every reduction expansion, GPU block
    # reduction and auto-tiling heuristic is written against. A WCR map used to
    # be emitted instead, which was correct but opaque: it left nothing for
    # those consumers to recognize.
    #
    # Stream pushes inside a dataflow scope, which the deferred replacement
    # expansion below cannot reach (it adds state machinery).
    if streams.lower_stream_push(call, statement, state):
        return True

    return replacement_calls.lower_replacement(target, call, inferred, statement, state)


def _converter_dtype(qualname: str) -> dtypes.typeclass | None:
    """
    The target dtype of a datatype-conversion call (``dace.int64``,
    ``numpy.float32``, the builtin ``int``/``float``/``bool``), or None when
    the call is not one.
    """
    from dace.frontend.python.replacements.array_manipulation import _resolve_converter_dtype

    name = qualname.rsplit(".", 1)[-1]
    if name not in dtypes.TYPECLASS_STRINGS:
        return None
    try:
        return _resolve_converter_dtype(name)
    except Exception:
        return None


def _out_keyword_access(call: ast.Call, state: LoweringState) -> DataAccess | None:
    """
    The container a call's output argument writes into, or None when the call
    has none or it does not resolve to a data access.

    Covers both spellings: an explicit ``out=`` keyword, and — for a direct
    NumPy ufunc call — the positional output NumPy allows after the ufunc's
    ``nin`` inputs (``numpy.add(A, B, C)``).
    """
    for keyword in call.keywords:
        if keyword.arg == "out":
            return resolve_access(keyword.value, state)
    ufunc_form = state.inference.resolve_ufunc_call(call)
    if ufunc_form is not None:
        ufunc, ufunc_method = ufunc_form
        if ufunc_method is None and len(call.args) > ufunc.nin:
            return resolve_access(call.args[ufunc.nin], state)
    return None


def fallback_to_callback(
    statement: ast.stmt, state: LoweringState, reason: str | Exception, category: str | None = None
) -> None:
    """
    Wrap a statement in a fully specified Python callback.

    :param reason: Why the statement runs in the interpreter — either a plain
        string or the :class:`UnsupportedFeatureError` that triggered the
        fallback.
    :param category: Stable kebab-case gap category for callback provenance,
        rendered as a ``[category]`` prefix on the callback reason. A category
        carried by the ``reason`` exception (set at the raise site) takes
        precedence; without either, the reason is ``[uncategorized]``.
    """
    from dace.frontend.python.nextgen.lowering.rules.callbacks import lower_opaque

    resolved = getattr(reason, "category", None) or category or "uncategorized"
    reason_text = f"[{resolved}] {reason}"
    if isinstance(statement, ast.Return):
        _fallback_return(statement, state, reason_text)
        return
    flow = name_flow(statement)
    lower_opaque(OpaqueStmt(statement, reason_text, flow.reads, flow.writes), state)


def _fallback_return(statement: ast.Return, state: LoweringState, reason: str) -> None:
    """
    Fall back a ``return`` whose value cannot be lowered: a ``return`` cannot
    execute inside a Python callback, so the value computation runs in the
    interpreter as an assignment to the conventional return container(s),
    followed by a regular :class:`ReturnNode` naming them.
    """
    from dace.frontend.python.nextgen.lowering.rules.callbacks import lower_opaque

    if statement.value is None:
        state.emitter.emit(tn.ReturnNode())
        return

    prefix = state.context.return_prefix
    # Tuple-ness follows the returned expression's syntax, as in ``rules.returns``
    is_tuple = isinstance(statement.value, (ast.Tuple, ast.List))
    values = statement.value.elts if is_tuple else [statement.value]
    names: list[str] = []
    for index, value in enumerate(values):
        base_name = f"__return_{index}" if is_tuple else "__return"
        target_name = f"{prefix}{base_name}"
        assign = ast.copy_location(
            ast.Assign(targets=[ast.Name(id=target_name, ctx=ast.Store())], value=value), statement
        )
        ast.fix_missing_locations(assign)
        flow = name_flow(assign)
        lower_opaque(OpaqueStmt(assign, reason, flow.reads, flow.writes), state)
        names.append(state.context.resolve(target_name).container)
    state.context.return_names.extend(names)
    state.emitter.emit(tn.ReturnNode(values=names))


def _python_object_operand(value: ast.expr, state: LoweringState) -> str | None:
    """The first operand of a flat expression that is a Python object of unknown type, or None if there is none."""
    # A pyobject name that only appears as the BASE of a member read whose
    # member is real data (``holder.data[i]`` on a ``PythonClass``) is not an
    # operand: the member resolves to an ordinary container, and the object
    # itself is never read as a value. Flagging it here sent every access to
    # an analyzable Python object's fields to the interpreter.
    typed_member_bases = set()
    for node in ast.walk(value):
        if not isinstance(node, ast.Attribute) or not isinstance(node.value, ast.Name):
            continue
        try:
            access = resolve_access(node, state)
        except UnsupportedFeatureError:
            continue
        if access is not None and not isinstance(access.descriptor.dtype, dtypes.pyobject):
            typed_member_bases.add(id(node.value))

    for node in ast.walk(value):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and id(node) not in typed_member_bases:
            binding = state.context.resolve(node.id)
            if binding is not None and binding.kind == "container":
                descriptor = state.context.containers[binding.container]
                if isinstance(descriptor.dtype, dtypes.pyobject):
                    return node.id
    return None
