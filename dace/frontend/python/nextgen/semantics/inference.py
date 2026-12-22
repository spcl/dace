# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Demand-driven inference for canonical (post-ANF) expressions.

Because lowering only ever sees depth-1 ("flat") expressions, inference here
is intentionally small: it classifies an expression as a container access, a
symbolic expression, or a compile-time constant, and computes the result
descriptor for flat operator expressions. There is no separate whole-program
inference pass — rules ask on demand.

Descriptor inference for library calls (NumPy and friends) is added by the
call-lowering rules through the replacement registry; this module only covers
the operator core.
"""

import ast
import copy
import numbers
import types
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy
import sympy

from dace import data, dtypes, symbolic
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python import astutils
from dace.frontend.python.common import DaceSyntaxError, InvalidProgram
from dace.frontend.python.iterators import UNARY_OPERATORS
from dace.frontend.python.memlet_parser import MemletExpr, ParseMemlet
from dace.frontend.python.nextgen.common import (
    UnsupportedFeatureError,
    normalize_qualname,
    registry_argument_value,
    symbolic_expression,
)
from dace.frontend.python.nextgen.semantics import values
from dace.frontend.python.nextgen.semantics.context import ProgramContext
from dace.frontend.python.nextgen.semantics.indexing import array_index_slots, reverse_normalized, substitute_slots
from dace.frontend.python.nextgen.semantics.replacement_results import ResolvedCall
from dace.frontend.python.nextgen.semantics.values import StaticSequence
from dace.frontend.python.preprocessing import ModuloConverter
from dace.sdfg.analysis.schedule_tree import frontend_nodes
from dace.sdfg.analysis.schedule_tree import treenodes as tn

#: Comparison and boolean operators always produce booleans.
_BOOLEAN_OPS = (ast.Compare, ast.BoolOp)

#: Array properties readable at compile time straight off the data descriptor,
#: as the NumPy array interface spells them.
#:
#: Enumerated rather than forwarded to the descriptor object generically
#: (``getattr(descriptor, attr)``): a data descriptor is a DaCe object, not an
#: ``ndarray``, and most of its properties either mean something else under the
#: same name (``strides`` counts elements, not bytes) or are internal
#: (``transient``, ``storage``, ``lifetime``). A property is listed here when
#: reading it from the descriptor is what the program asked for; each query
#: returns None when the descriptor cannot answer it.
DESCRIPTOR_PROPERTIES: dict[str, Any] = {
    "dtype": lambda descriptor: descriptor.dtype,
    "shape": lambda descriptor: tuple(descriptor.shape) if isinstance(descriptor, data.Array) else None,
    "ndim": lambda descriptor: len(descriptor.shape) if isinstance(descriptor, data.Array) else None,
}

#: The storages a computed temporary may inherit from its operands.
#:
#: A result outlives the scope that computes it, so it needs storage that does
#: too. The per-thread and per-scope kinds (``CPU_ThreadLocal``, ``GPU_Shared``,
#: registers) do not: inheriting one put ``b + 1`` where only the producing
#: thread could see it, and the read after the map got uninitialized memory.
INHERITABLE_STORAGE = frozenset(
    {
        dtypes.StorageType.CPU_Heap,
        dtypes.StorageType.CPU_Pinned,
        dtypes.StorageType.GPU_Global,
        dtypes.StorageType.Snitch_L2,
    }
)


def _with_operand_storage(result: "Inferred", data_operands: list["Inferred"]) -> "Inferred":
    """
    Place a computed result in the storage its operands live in, unless the
    inference that produced it already chose one.

    An expression over GPU arrays produces a GPU array: this is the rule the
    classic frontend's operator replacements apply, allocating the temporary
    with ``left_arr.storage``. Left in Default storage, the result is a host
    container sitting in GPU dataflow, and schedule inference reads two
    different answers off the arrays around one map and refuses to pick a
    default schedule for it. It also blocks a replacement from adopting the
    declared target as its own result (see
    ``frontend_nodes.FrontendNodeConverter._adopt_result``, which requires the two
    descriptors to agree), leaving a copy behind.

    :param result: The inferred result of an operator.
    :param data_operands: The operator's data operands, in source order.
    :return: ``result``, with its storage filled in where it had none.
    """
    descriptor = result.descriptor
    if descriptor is None or getattr(descriptor, "storage", None) != dtypes.StorageType.Default:
        return result
    for operand in data_operands:
        storage = getattr(operand.descriptor, "storage", dtypes.StorageType.Default)
        if storage in INHERITABLE_STORAGE:
            descriptor.storage = storage
            break
    return result


#: Keyword arguments that the ufunc replacements support. NumPy has others, which would be ignored.
_UFUNC_KEYWORDS = frozenset({"out", "where", "axis", "keepdims", "initial", "dtype"})


def _own_descriptor(descriptor: data.Data) -> data.Data:
    """Returns the descriptor of a new container for the result of a replacement, which can be a view of an argument."""
    if isinstance(descriptor, data.ArrayView):
        return data.Array(descriptor.dtype, descriptor.shape, storage=descriptor.storage, transient=True)
    result = copy.deepcopy(descriptor)
    if isinstance(result, data.DistributedDescriptor):
        result.name = ""  # Declares the variable; the replacement creates the actual descriptor under that name
    else:
        result.transient = True
    return result


def is_none_literal(node: ast.expr) -> bool:
    """Whether an expression is the literal ``None``."""
    return isinstance(node, ast.Constant) and node.value is None


@dataclass
class Inferred:
    """
    Classification of a canonical expression.

    :param kind: ``'data'`` (container access), ``'symbolic'`` (symbol
                 expression), ``'constant'`` (compile-time value),
                 ``'static'`` (compile-time Python sequence, see
                 :class:`~dace.frontend.python.nextgen.semantics.values.StaticSequence`),
                 ``'data-tuple'`` (a call producing SEVERAL containers, e.g.
                 ``numpy.split``/``numpy.divmod``; the descriptors are in
                 ``descriptors``), or ``'none'`` (a supported call that returns
                 nothing, e.g. ``A.fill(0)``).
    :param descriptor: Result data descriptor for ``'data'`` expressions.
    :param value: The symbolic expression, constant, or static sequence otherwise.
    :param descriptors: Result descriptors, in result order, for
                        ``'data-tuple'`` expressions.
    """

    kind: str
    descriptor: data.Data | None = None
    value: Any = None
    descriptors: tuple[data.Data, ...] | None = None

    @property
    def is_data(self) -> bool:
        return self.kind == "data"

    @property
    def is_data_tuple(self) -> bool:
        """Whether this is a call result made of several containers. Kept
        distinct from ``is_data`` on purpose: every single-result path would be
        wrong for it, so it must opt in rather than opt out."""
        return self.kind == "data-tuple"

    @property
    def is_none_output(self) -> bool:
        return self.kind == "none"

    @property
    def is_pyobject(self) -> bool:
        return self.kind == "data" and isinstance(self.descriptor.dtype, dtypes.pyobject)

    @property
    def dtype(self) -> dtypes.typeclass | None:
        if self.descriptor is not None:
            return self.descriptor.dtype
        if self.kind == "symbolic":
            try:
                return symbolic.symtype(self.value)
            except (TypeError, AttributeError) as error:
                # Mixed or missing symbol dtypes in the expression
                raise UnsupportedFeatureError(
                    f'Cannot infer symbolic expression type of "{self.value}": {error}', category="type-inference"
                )
        if self.kind == "constant" and isinstance(self.value, tuple(dtypes.dtype_to_typeclass().keys())):
            return dtypes.dtype_to_typeclass(type(self.value))
        return None


def _symbolic_number(value: Any) -> Any | None:
    """
    The Python number a symbolic expression already is, or None while it still
    holds symbols.

    Integers are reported as integers, so an index expression that folds to a
    whole number keeps the integer type the symbol side expects; only a value
    that is genuinely fractional becomes a float.
    """
    if isinstance(value, (bool, numpy.bool_)):
        return None
    if isinstance(value, (int, float, complex)):
        return value
    if getattr(value, "free_symbols", None):
        return None
    try:
        if value.is_Integer:
            return int(value)
        if value.is_Float or value.is_Rational:
            return float(value)
    except AttributeError:
        return None
    return None


def is_fractional(value: Any) -> bool:
    """Whether a symbolic expression over integers has a floating-point type in Python (``1.0 * N``, ``N / 2``)."""
    if isinstance(value, sympy.Rational):  # Includes integers
        return not value.is_Integer
    if isinstance(value, sympy.Float):
        return True
    if isinstance(value, sympy.Pow) and value.exp.is_negative:
        return True
    # Functions, such as rounding, and comparisons have their own type
    return isinstance(value, (sympy.Add, sympy.Mul, sympy.Pow)) and any(is_fractional(each) for each in value.args)


class _LocationShim:
    """Minimal visitor stand-in for the shared memlet parser's error reports."""

    def __init__(self, filename: str):
        self.filename = filename


def is_literal_constant(value: Any) -> bool:
    """Whether a constant node's value is a plain Python literal (as opposed
    to an arbitrary object embedded by preprocessing's global resolution)."""
    if value is None or value is Ellipsis:
        return True
    if isinstance(value, (bool, int, float, complex, str, bytes)):
        return True
    if isinstance(value, (tuple, frozenset)):
        return all(is_literal_constant(element) for element in value)
    return False


def _qualified_object_name(obj: Any, fallback: str | None) -> str | None:
    """The registry-facing qualified name of a resolved Python object."""
    module_name = getattr(obj, "__module__", None)
    object_name = getattr(obj, "__name__", None)
    if module_name and object_name and module_name != "builtins":
        return f"{module_name}.{object_name}"
    if object_name:
        return object_name
    return fallback


#: Kind ranks for NEP 50 weak promotion (see
#: :meth:`InferenceService._result_dtype`): a literal only widens a typed
#: operand when its own kind ranks higher.
_WEAK_SCALAR_RANKS = {bool: 0, int: 1, float: 2, complex: 3}
_WEAK_KIND_DEFAULTS = {0: dtypes.bool_, 1: dtypes.int64, 2: dtypes.float64, 3: dtypes.complex128}
_DTYPE_KIND_RANKS = {"b": 0, "i": 1, "u": 1, "f": 2, "c": 3}

#: Function names the SYMBOLIC parser resolves on its own
#: (``dace.symbolic.pystr_to_symbolic``), which a program may therefore call
#: without ever defining them (``dace.mapscope(_[0:ceiling(N / 32)])``). Over
#: compile-time operands such a call is a symbolic expression rather than a
#: function call — see :meth:`InferenceService._symbolic_intrinsic`.
SYMBOLIC_INTRINSICS = frozenset(
    {"ceiling", "ceil", "floor", "int_ceil", "int_floor", "sqrt", "Min", "Max", "Abs", "Mod", "round"}
)

#: Python BUILTINS the symbolic parser also has a counterpart for, mapped to
#: the builtin itself, that counterpart's name, and the arity it applies at.
#: Unlike the names above these are real functions, and over runtime operands
#: they are ordinary elementwise calls (``min(A, B)``). Over operands at least
#: one of which is symbolic they are not:
#: ``dace.map[i * 32:min(N, (i + 1) * 32)]`` is a symbolic bound, and lowering
#: it as a call materializes the bound into a scalar the map then has to read
#: back as a dynamic range.
BUILTIN_SYMBOLIC_INTRINSICS = {"min": (min, "Min", 2), "max": (max, "Max", 2), "abs": (abs, "Abs", 1)}


def _weak_scalar_rank(operand: "Inferred") -> int | None:
    """
    The weak-promotion rank of an operand that is a Python scalar LITERAL, or
    None for anything typed.

    Exact types only: ``numpy.int32(1)`` is a typed value that promotes
    normally, while the ``1`` in ``i + 1`` is weak. ``bool`` is checked before
    ``int`` because it is a subclass of it.
    """
    if operand.kind != "constant":
        return None
    return _WEAK_SCALAR_RANKS.get(type(operand.value))


def _dtype_kind_rank(dtype: dtypes.typeclass) -> int:
    """The kind rank of a dace dtype, on the same scale as
    :data:`_WEAK_SCALAR_RANKS`. Unknown kinds rank highest, so a literal never
    widens them."""
    try:
        return _DTYPE_KIND_RANKS.get(numpy.dtype(dtype.type).kind, len(_WEAK_KIND_DEFAULTS))
    except TypeError:
        return len(_WEAK_KIND_DEFAULTS)


def _registered_qualname(name: str | None) -> bool:
    """Whether the replacement registry has a function with this name."""
    return name is not None and oprepo.Replacements.get(name) is not None


def broadcast_shapes(first: Sequence[Any], second: Sequence[Any]) -> tuple[Any, ...]:
    """
    NumPy-style shape broadcasting for symbolic shapes.

    :raises UnsupportedFeatureError: If the shapes cannot be broadcast.
    """
    result: list[Any] = []
    for dim_a, dim_b in zip(_padded(first, second), _padded(second, first)):
        if dim_a is None:
            result.append(dim_b)
        elif dim_b is None:
            result.append(dim_a)
        elif dim_a == dim_b or dim_b == 1:
            result.append(dim_a)
        elif dim_a == 1:
            result.append(dim_b)
        elif _definitely_unequal(dim_a, dim_b):
            # Two concrete, different extents, neither of them 1: no runtime
            # value can reconcile them, so this is a broadcast error rather than
            # an undecidable comparison. Assuming equality here silently
            # produced a result of the wrong shape that also read the shorter
            # operand out of step -- ``int64[4] * int64[3, 5]`` yielded a (3, 4)
            # result, where NumPy raises.
            #
            # DaceSyntaxError, not UnsupportedFeatureError: this is an invalid
            # program, not a gap in the frontend. An UnsupportedFeatureError is
            # caught by ``dispatch.fallback_to_callback``, which would turn the
            # error into a silent Python callback -- and did, suppressing the
            # errors the neighbouring broadcast-error tests already relied on.
            raise DaceSyntaxError(
                None, None, f"Operands could not be broadcast together with shapes {tuple(first)} {tuple(second)}"
            )
        else:
            # Symbolically unequal dimensions: assume equality (matches the
            # stable frontend, which defers mismatches to runtime).
            result.append(dim_a)
    return tuple(result)


def _definitely_unequal(dim_a: Any, dim_b: Any) -> bool:
    """Whether two extents are both known constants and differ.

    Only a concrete disagreement counts. Symbolic extents (``N`` versus ``M``)
    stay undecidable and are left to the caller's optimistic path, because they
    may well be equal once the program runs.
    """
    try:
        return int(dim_a) != int(dim_b)
    except (TypeError, ValueError):
        return False  # At least one extent is symbolic


def _padded(shape: Sequence[Any], other: Sequence[Any]) -> list[Any]:
    pad = max(len(other) - len(shape), 0)
    return [None] * pad + list(shape)


class InferenceService:
    """Classifies canonical expressions against a :class:`ProgramContext`."""

    def __init__(self, context: ProgramContext):
        self.context = context
        self._shim = _LocationShim(context.filename)

    def infer(self, node: ast.expr) -> Inferred:
        """
        Infer the classification and result descriptor of a canonical
        expression.

        :raises UnsupportedFeatureError: If the expression cannot be inferred.
        """
        if isinstance(node, ast.Constant):
            return Inferred(kind="constant", value=node.value)
        if isinstance(node, (ast.List, ast.Tuple)):
            sequence_kind = "list" if isinstance(node, ast.List) else "tuple"
            return Inferred(kind="static", value=StaticSequence(elements=list(node.elts), kind=sequence_kind))
        if isinstance(node, ast.Name):
            return self._infer_name(node)
        if isinstance(node, ast.Attribute):
            return self._infer_attribute(node)
        if isinstance(node, ast.UnaryOp):
            operand = self.infer(node.operand)
            if isinstance(node.op, ast.Not):
                return self._demote_to_bool(operand)
            if operand.kind == "constant":
                try:
                    return Inferred(kind="constant", value=UNARY_OPERATORS[type(node.op)](operand.value))
                except (KeyError, TypeError):
                    pass
            if operand.kind == "symbolic":
                return Inferred(kind="symbolic", value=self._symbolic_expression(node))
            # Data operands: sign/inversion preserves descriptor shape and dtype
            return operand
        if isinstance(node, ast.Subscript):
            return self._infer_subscript(node)
        if isinstance(node, (ast.BinOp, ast.Compare, ast.BoolOp)):
            return self._infer_operator(node)
        if isinstance(node, ast.Call):
            inferred = self.infer_call(node)
            # A zero-output ('none') call has no value to use as an
            # expression operand; only a genuine result is usable here.
            if inferred is not None and inferred.kind != "none":
                return inferred
        raise self.context.unsupported(
            f"Cannot infer type of expression: {astutils.unparse(node)}", node, "type-inference"
        )

    def _identity_with_none(self, node: ast.Compare) -> Inferred | None:
        """
        Fold ``x is None`` / ``x is not None`` when the answer is settled at
        parse time, or None when this is not that comparison.

        ``is`` asks about object identity, and identity with ``None`` is never
        a run-time question here: a name bound to a container is an array, and
        an array is not ``None``. Leaving it to the operator registry emits a
        real comparison, which reaches the C++ compiler as ``double ==
        nullptr`` and fails to build. (The other direction already worked --
        preprocessing substitutes a ``None``-valued field as the constant, and
        ``None is None`` folds.)

        Only single comparisons are folded; a chain (``a is None is b``) is
        left alone, being vanishingly rare and not worth the special case.
        """
        if len(node.ops) != 1 or len(node.comparators) != 1:
            return None
        if not isinstance(node.ops[0], (ast.Is, ast.IsNot)):
            return None

        operands = [node.left, node.comparators[0]]
        nones = [operand for operand in operands if is_none_literal(operand)]
        if not nones:
            return None
        others = [operand for operand in operands if not is_none_literal(operand)]
        if not others:
            # ``None is None``: both sides are the singleton.
            identical = True
        else:
            resolved = self._resolves_to_data(others[0])
            if resolved is None:
                self._reject_undecidable_identity(node, others[0])
                return None
            identical = not resolved
        return Inferred(kind="constant", value=identical is isinstance(node.ops[0], ast.Is))

    def _reject_undecidable_identity(self, node: ast.Compare, operand: ast.expr) -> None:
        """
        Refuse ``<nullable array> is None`` anywhere its answer is needed as a
        VALUE rather than as a branch condition.

        A branch condition survives to generated code intact, where ``is``
        becomes ``==`` and ``None`` becomes ``nullptr`` -- a real null test on
        the pointer. A value has to be computed, and the operator registry only
        knows how to compare arrays ELEMENTWISE: the comparison became a map
        over ``bias``, producing a 10-element result and, worse, dereferencing
        the very pointer the test exists to check. Refusing beats emitting a
        null dereference.
        """
        if not self.infer(operand).is_data:
            return
        expression = astutils.unparse(node).strip()
        raise DaceSyntaxError(
            None,
            node,
            f'"{expression}" cannot be computed as a value: "{astutils.unparse(operand).strip()}" may be '
            "null while the program runs, so the test has to reach generated code as a branch. Use it directly as a "
            f'condition ("if {expression}: ...") instead of binding it to a name first.',
        )

    def _resolves_to_data(self, node: ast.expr) -> bool | None:
        """
        Whether an operand is known to hold data rather than ``None``, or None
        when that cannot be decided at parse time.
        """
        try:
            inferred = self.infer(node)
        except UnsupportedFeatureError:
            return None
        if inferred.is_data:
            return self._container_cannot_be_none(node)
        if inferred.kind == "constant":
            return inferred.value is not None
        return None

    def _container_cannot_be_none(self, node: ast.expr) -> bool | None:
        """
        Whether an operand names a container the frontend knows is really
        there, or None when it may be null while the program runs.

        Being data is not enough. An OPTIONAL array argument is a nullable
        pointer -- ``linear(x, w, bias=None)`` is the whole point of the
        feature -- so ``bias is None`` must survive as a real ``bias ==
        nullptr`` test in generated code rather than folding to False here.
        The same goes for an argument that leaves ``optional`` unset, which the
        ``OptionalArrayInference`` pass decides later.

        True is returned only where the frontend can see the answer itself: a
        closure array is an object it already resolved (so ``self.field`` holds
        an array, not ``None``), a scalar crosses the ABI by value and so has no
        null to be, and a descriptor explicitly marked non-optional cannot be
        null.
        """
        if not isinstance(node, ast.Name):
            return None
        binding = self.context.resolve(node.id)
        if binding is None or binding.kind != "container":
            return None
        if binding.container in self.context.closure_containers.values():
            return True
        descriptor = self.context.containers.get(binding.container)
        if isinstance(descriptor, data.Scalar):
            # Passed by value, not as a pointer: ``a_scalar == nullptr`` is not
            # even a legal comparison in the generated C++, and an argument that
            # really was ``None`` never reaches here as a scalar -- preprocessing
            # substitutes it as the constant and the test folds.
            return True
        return True if getattr(descriptor, "optional", None) is False else None

    def resolve_callee(self, func: ast.expr) -> tuple[str, Any | None]:
        """
        Resolve a canonical callee expression (a name or attribute chain) to a
        qualified name and, when possible, the Python object it refers to.

        The qualified name is normalized to ``module.__name__``-based form
        (e.g. ``numpy.zeros`` even for ``np.zeros``), matching the keys of the
        replacement registry. It is then passed through
        :func:`~dace.frontend.python.nextgen.common.normalize_qualname`, since
        ``module.__name__`` reports a callee's REAL defining module -- e.g.
        ``dace.ndarray`` is really ``dace.frontend.python.wrappers.ndarray``,
        re-exported at the top-level ``dace`` package -- which needs
        collapsing to the registry's shorter key whenever a callee is reached
        other than through a literal, unaliased ``dace.<name>`` attribute
        chain (an aliased module import, a name bound to the function object,
        the fully-qualified path written out directly, ...). This is the
        SINGLE normalization point: every qualname this method returns,
        regardless of which branch produced it, is already registry-facing --
        callers (:meth:`infer_call`, ``lowering.dispatch``) must not re-derive
        or re-normalize it themselves.

        :return: A 2-tuple of (qualified name, resolved object or None).
        """
        # Preprocessing embeds resolved global objects (dace programs, SDFGs,
        # constants) directly into the AST as constant nodes with a qualname.
        if isinstance(func, ast.Constant) and not is_literal_constant(func.value):
            resolved = func.value
            candidates = [
                _qualified_object_name(resolved, None),
                getattr(func, "qualname", None) or astutils.rname(func),
            ]
            return self._registered_name(candidates, resolved), resolved

        parts: list[str] = []
        node = func
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return normalize_qualname(astutils.rname(func)), None
        parts.append(node.id)
        parts.reverse()

        root = self._global_value(parts[0])
        resolved = root
        for attribute in parts[1:]:
            if resolved is None:
                break
            resolved = getattr(resolved, attribute, None)

        candidates = [_qualified_object_name(resolved, None)]
        if len(parts) > 1 and isinstance(root, types.ModuleType):
            candidates.append(f"{root.__name__}.{'.'.join(parts[1:])}")  # The public name of the object
        candidates.append(".".join(parts))
        return self._registered_name(candidates, resolved), resolved

    def _registered_name(self, candidates: list[str | None], resolved: Any | None) -> str:
        """
        Selects the name of a callee that the replacement registry contains.

        :param candidates: The possible names, in order of precedence. The last one is the name in the program.
        :param resolved: The callee, if it is known.
        :return: The first name in the registry, or the first name if there is none.
        """
        names = [normalize_qualname(name) for name in candidates if name is not None]
        for name in names[:-1]:
            if _registered_qualname(name):
                return name
        # A function of the program can have the name of a built-in replacement, such as ``log``
        implementation = oprepo.Replacements.get(names[-1])
        if implementation is not None:
            defined_by_program = isinstance(resolved, types.FunctionType) and "." not in names[-1]
            if not (defined_by_program and implementation.__module__.startswith("dace.")):
                return names[-1]
        return names[0]

    #: Ufunc methods with dedicated registry entries (``get_ufunc(method)``).
    _UFUNC_METHODS = ("reduce", "accumulate", "outer")

    def resolve_ufunc_call(self, node: ast.Call) -> tuple[Any, str | None] | None:
        """
        Resolve a canonical call as a NumPy universal function invocation,
        either direct (``numpy.add(...)``) or through one of its
        ``reduce``/``accumulate``/``outer`` methods (``numpy.add.reduce(...)``
        — an ``ast.Attribute`` call whose *base* resolves to a
        ``numpy.ufunc``, not the callee itself, which resolves to a bound
        method object instead).

        Shared by inference (:meth:`infer_call`) and lowering
        (``dispatch._lower_registry_call``) so both stages agree on which
        calls are ufunc invocations and which method they use.

        :return: A 2-tuple of (ufunc object, method name, or ``None`` for a
                 direct call), or ``None`` if the call is not a ufunc
                 invocation.
        """
        _, callee = self.resolve_callee(node.func)
        if isinstance(callee, numpy.ufunc):
            return callee, None
        if isinstance(node.func, ast.Attribute) and node.func.attr in self._UFUNC_METHODS:
            _, base = self.resolve_callee(node.func.value)
            if isinstance(base, numpy.ufunc):
                return base, node.func.attr
        return None

    def infer_call(self, node: ast.Call) -> Inferred | None:
        """
        Descriptor inference for a canonical flat call through the
        descriptor-inference families of the replacement registry
        (:class:`dace.frontend.common.op_repository.Replacements`).

        Queried in order: method inference for calls on data-bound objects,
        ufunc inference for NumPy universal functions, then free-function
        inference by qualified name.

        :return: The inferred result, or None if no registry entry matched
                 (the caller decides how to fall back).
        """
        # Symbolic intrinsics (``ceiling(N / 32)`` as a map bound) are resolved by the symbolic parser: nothing in the
        # program defines them, and over symbolic arguments the call is a symbolic expression
        qualname, callee = self.resolve_callee(node.func)
        symbolic_intrinsic = self._symbolic_intrinsic(node, qualname, callee)
        if symbolic_intrinsic is not None:
            return symbolic_intrinsic
        call = self.resolve_replacement(node)
        return None if call is None else self.replacement_type(call)

    def _is_replacement_handle(self, node: ast.expr) -> bool:
        """Whether an argument names a container holding an opaque handle a
        registry replacement produced (see
        :attr:`ProgramContext.replacement_handles`), which the next replacement
        consumes by name even though it is Python-object-typed."""
        if not isinstance(node, ast.Name):
            return False
        binding = self.context.resolve(node.id)
        return binding is not None and binding.container in self.context.replacement_handles

    def constant_object(self, node: ast.expr) -> Any | None:
        """
        The compile-time Python OBJECT a name refers to (an MPI communicator
        from the closure, ``commworld`` in ``commworld.Bcast(A)``), or None
        when the expression is not a name bound to one.

        Numbers, strings and symbols are excluded: what this identifies is a
        receiver whose *class* the replacement registry may have method
        entries for (``replaces_method('Intracomm', 'Bcast')``), which the
        value domains handle themselves.
        """
        if not isinstance(node, ast.Name):
            return None
        try:
            inferred = self.infer(node)
        except UnsupportedFeatureError:
            return None
        if inferred.kind != "constant":
            return None
        value = inferred.value
        if value is None or isinstance(value, (numbers.Number, str, bytes, bool, type, tuple, list, dict, set)):
            return None
        return value

    def symbolic_intrinsic_value(self, node: ast.Call) -> Any | None:
        """
        The compile-time symbolic value of a call to a symbolic intrinsic
        (:data:`SYMBOLIC_INTRINSICS`), or None when the call is not one.

        Lowering asks this before treating a call as dataflow: such a call has
        no runtime implementation to emit — the symbolic parser is what
        resolves it — so it binds as a value instead.
        """
        qualname, callee = self.resolve_callee(node.func)
        inferred = self._symbolic_intrinsic(node, qualname, callee)
        return None if inferred is None else inferred.value

    def _symbolic_intrinsic(self, node: ast.Call, qualname: str, callee: Any | None) -> Inferred | None:
        """
        The symbolic value of a call to a symbolic intrinsic
        (:data:`SYMBOLIC_INTRINSICS`) over compile-time operands, or None when
        the call is not one.

        Restricted to an UNRESOLVABLE callee: a name the program actually
        binds (``numpy.floor``) is a real function with its own registry
        lowering, and only the names left for the symbolic parser to resolve
        belong here. The exception is a handful of BUILTINS the symbolic parser
        also knows (:data:`BUILTIN_SYMBOLIC_INTRINSICS`), which are symbolic
        only when an operand already is — over constants alone the interpreter
        answers, and over data the registry does.
        """
        if node.keywords:
            return None
        builtin = BUILTIN_SYMBOLIC_INTRINSICS.get(qualname)
        if builtin is not None and callee in (None, builtin[0]):
            _, name, arity = builtin
            if len(node.args) != arity:
                return None  # e.g. ``min(sequence)``, which is not Min at all
        elif callee is None and qualname in SYMBOLIC_INTRINSICS:
            builtin, name = None, qualname
        else:
            return None
        try:
            operands = [self.infer(argument) for argument in node.args]
        except UnsupportedFeatureError:
            return None
        if not operands or any(operand.kind not in ("constant", "symbolic") for operand in operands):
            return None
        if builtin is not None and not any(operand.kind == "symbolic" for operand in operands):
            return None
        # Built from the operands' VALUES rather than by re-parsing the source
        # text: an argument hoisted into an ANF temporary (``__anf0 = N / 32``)
        # is a name the symbolic parser would take for an integer symbol, and
        # ``ceiling`` of an integer folds away before anything substitutes the
        # value back.
        arguments = ", ".join(str(operand.value) for operand in operands)
        try:
            return Inferred(kind="symbolic", value=symbolic.pystr_to_symbolic(f"{name}({arguments})"))
        except Exception:
            return None

    def resolve_replacement(self, node: ast.expr) -> ResolvedCall | None:
        """
        Resolves a call, operator, or attribute to a function in the replacement registry.

        Containers are passed to replacements by name, and compile-time values as they are. Any other operand that
        contains data (``numpy.dot(x, y[0])``) is given a name of its own, and becomes a container when the call is
        lowered.

        :param node: A canonical call, unary or binary operator, or attribute.
        :return: The call, or None if no replacement is registered for it or an argument cannot be passed to one.
        """
        call = ResolvedCall(tn.ReplacementCallNode(), {})
        if isinstance(node, ast.Call):
            resolved = self._resolve_replacement_call(node, call)
        elif isinstance(node, ast.Attribute):
            resolved = self._resolve_replacement_attribute(node, call)
        else:
            resolved = self._resolve_replacement_operator(node, call)
        return call if resolved else None

    def _resolve_replacement_call(self, node: ast.Call, call: ResolvedCall) -> bool:
        """Resolves a function, method, or ufunc call. See :meth:`resolve_replacement`."""
        ufunc_form = self.resolve_ufunc_call(node)
        if ufunc_form is not None:
            ufunc, method = ufunc_form
            call.node.ufunc_name, call.node.ufunc_method = ufunc.__name__, method
            call.node.qualname = f"numpy.{ufunc.__name__}" + (f".{method}" if method else "")
            if {keyword.arg for keyword in node.keywords} - _UFUNC_KEYWORDS:
                return False
        elif not self._resolve_method(node, call):
            qualname, _ = self.resolve_callee(node.func)
            if not _registered_qualname(qualname):
                return False
            call.node.qualname = qualname

        try:
            call.node.arguments += [self._replacement_argument(argument, call) for argument in node.args]
            for keyword in node.keywords:
                if keyword.arg is None:
                    return False
                call.node.keyword_arguments[keyword.arg] = self._replacement_argument(keyword.value, call)
        except UnsupportedFeatureError:
            return False
        return True

    def _resolve_method(self, node: ast.Call, call: ResolvedCall) -> bool:
        """
        Resolves the receiver of a method call (``A.sum()``), which is the first argument of the replacement. This is
        a container, or an object that is known at compile time (such as an MPI communicator).
        """
        if not isinstance(node.func, ast.Attribute):
            return False
        receiver, name = node.func.value, node.func.attr
        descriptor = self.bound_descriptor_of(receiver)
        if descriptor is not None:
            if oprepo.Replacements.get_method(type(descriptor), name) is None:
                return False
            call.node.receiver = self._replacement_argument(receiver, call)
        else:
            receiver_object = self.constant_object(receiver)
            if receiver_object is None or oprepo.Replacements.get_method(type(receiver_object), name) is None:
                return False
            call.node.receiver, call.node.receiver_object = astutils.rname(receiver), receiver_object
        call.node.qualname = name
        call.node.arguments = [call.node.receiver]
        return True

    def _resolve_replacement_attribute(self, node: ast.Attribute, call: ResolvedCall) -> bool:
        """Resolves an attribute of a container (``A.T``). See :meth:`resolve_replacement`."""
        descriptor = self.bound_descriptor_of(node.value)
        if descriptor is None or oprepo.Replacements.get_attribute(type(descriptor), node.attr) is None:
            return False
        call.node.qualname = oprepo.attribute_qualname(type(descriptor).__name__, node.attr)
        call.node.arguments = [self._replacement_argument(node.value, call)]
        return True

    def _resolve_replacement_operator(self, node: ast.expr, call: ResolvedCall) -> bool:
        """
        Resolves an operator that has a meaning of its own for its operand types, such as ``@``. Operators that apply to
        each element are not replacements. See :meth:`resolve_replacement`.
        """
        if not isinstance(node, (ast.BinOp, ast.UnaryOp)):
            return False
        operator = type(node.op).__name__
        operands = [node.left, node.right] if isinstance(node, ast.BinOp) else [node.operand]
        try:
            inferred = [self.infer(operand) for operand in operands]
        except UnsupportedFeatureError:
            return False
        if any(operand.kind not in ("data", "constant", "symbolic") for operand in inferred):
            return False
        values = [operand.descriptor if operand.is_data else operand.value for operand in inferred]
        implementation = oprepo.Replacements.getop(*oprepo.operator_lookup_arguments(operator, values))
        if implementation is None or oprepo.is_elementwise_operator(implementation):
            return False
        call.node.qualname = oprepo.operator_qualname(operator)
        call.node.arguments = [self._replacement_argument(operand, call) for operand in operands]
        return True

    def _replacement_argument(self, expression: ast.expr, call: ResolvedCall) -> Any:
        """
        Converts an argument to the form that replacements expect.

        :param expression: The argument.
        :param call: The call, to which operands are added.
        :raises UnsupportedFeatureError: If the argument cannot be passed to a replacement.
        """
        if isinstance(expression, ast.Lambda):
            return astutils.LambdaSource(expression)
        inferred = self.infer(expression)
        if inferred.kind in ("constant", "symbolic"):
            return registry_argument_value(inferred.value)
        if inferred.kind == "static":
            elements = [self._replacement_argument(element, call) for element in inferred.value.elements]
            return tuple(elements) if inferred.value.kind == "tuple" else elements
        if inferred.is_data:
            binding = self.context.resolve(expression.id) if isinstance(expression, ast.Name) else None
            if binding is not None and binding.kind == "container":
                name = binding.container
            else:
                name = f"__operand{len(call.expressions)}"
                call.expressions[name] = expression
            if not inferred.is_pyobject or name in self.context.replacement_results.handles:
                call.node.data_arguments.add(name)
                call.descriptors[name] = inferred.descriptor
                return name
        raise self.context.unsupported(
            f"Unsupported argument for a library function: {astutils.unparse(expression)}", expression, "type-inference"
        )

    def replacement_type(self, call: ResolvedCall) -> Inferred | None:
        """
        Infers the result of a replacement.

        :param call: The call.
        :return: The result, or None if the replacement does not support its arguments.
        :raises InvalidProgram: If the call is not valid in Python either.
        """
        node, descriptors = call.node, call.descriptors
        infer_result = oprepo.result_inference(frontend_nodes.find_replacement(node, descriptors))
        if infer_result is not None:
            arguments, keywords = node.arguments, node.keyword_arguments
            try:
                if node.ufunc_name is not None:
                    outputs = infer_result(descriptors, node.ufunc_name, arguments, keywords)
                else:
                    outputs = infer_result(descriptors, *arguments, **keywords)
            except InvalidProgram:
                raise
            except Exception:  # Unsupported arguments are reported with any kind of exception
                return None
            if outputs is None:
                return None
            outputs = [outputs] if isinstance(outputs, data.Data) else list(outputs)
        else:
            result = self.context.replacement_results.run(node, descriptors)
            if result is None:
                return None
            if result.is_compile_time_value:
                kind = "symbolic" if symbolic.issymbolic(result.value) else "constant"
                return Inferred(kind=kind, value=result.value)
            outputs = [_own_descriptor(descriptor) for descriptor in result.descriptors]
        if not outputs:
            return Inferred(kind="none")
        if len(outputs) == 1:
            return Inferred(kind="data", descriptor=outputs[0])
        return Inferred(kind="data-tuple", descriptors=tuple(outputs))

    def _global_value(self, name: str) -> Any | None:
        """Resolve a root name against the program globals, tolerating the
        module-name rewriting done by preprocessing (aliased imports appear
        under their real module names in the AST)."""
        if name in self.context.globals:
            return self.context.globals[name]
        for value in self.context.globals.values():
            if isinstance(value, types.ModuleType) and value.__name__ == name:
                return value
        return None

    def bound_descriptor_of(self, node: ast.expr) -> data.Data | None:
        """
        The container descriptor a canonical expression is bound to, if any.

        Beyond a bare ``Name`` (``a.sum()``), one more level is admitted --
        an indexed or attribute expression that itself infers to a data
        result, e.g. ``A[0].sum()`` or a structure member access -- so a
        method call on such an expression is at least *typed* (whether it
        can subsequently be *lowered* through the method-replacement family
        is a separate, stricter question decided at dispatch time, which
        only accepts a whole-container ``Name``/member receiver).
        """
        if isinstance(node, ast.Name):
            binding = self.context.resolve(node.id)
            if binding is not None and binding.kind == "container":
                return self.context.containers[binding.container]
            return None
        if isinstance(node, (ast.Subscript, ast.Attribute)):
            try:
                inferred = self.infer(node)
            except UnsupportedFeatureError:
                return None
            if inferred.is_data:
                return inferred.descriptor
        return None

    def parse_access(self, node: ast.Name | ast.Subscript) -> MemletExpr:
        """
        Parse a canonical data access (name or subscript of a name) into a
        memlet expression with an explicit subset, using the shared memlet
        parser.

        :raises UnsupportedFeatureError: If the shared parser cannot handle
            the access form. The parser fails in assorted ways on exotic
            indexing (advanced indexing, ``.flat``, long index tuples, ...);
            every failure at this boundary is a feature gap, not a crash.
        """
        return self.parse_access_typed(node)[0]

    def parse_access_typed(self, node: ast.Name | ast.Subscript) -> tuple[MemletExpr, dict[str, data.Data]]:
        """
        :func:`parse_access`, additionally reporting the descriptors of the
        placeholder names it introduced for array-valued index EXPRESSIONS.

        Those placeholders are types without storage and belong to this parse
        alone, so they travel with its result rather than accumulating on the
        program context. Only the shape rules need them, and only until
        lowering materializes the same expressions into real containers.

        :raises UnsupportedFeatureError: As :func:`parse_access`.
        """
        try:
            defined = self.context.defined_view()
            node = self._forward_reversed_slices(node)
            node, index_types = self._name_array_index_expressions(self._restore_index_sequences(node), defined)
            node = ModuloConverter().visit(astutils.copy_tree(node))
            defined = {**defined, **symbolic.MODULO_FUNCTIONS}
            # ``partial_boolean_index``: this frontend can lower a mask over a
            # single dimension (``A[0, mask]``), so it asks the shared parser
            # to report one instead of refusing it.
            return ParseMemlet(self._shim, defined, node, partial_boolean_index=True), index_types
        except UnsupportedFeatureError:
            raise
        except InvalidProgram:
            # A deliberate refusal, not a parse that happened to fail. Turning
            # it into "unsupported" sends the access to a Python callback,
            # which computes a DIFFERENT answer -- the whole reason the access
            # was refused -- and reports nothing. Note this is narrower than
            # DaceSyntaxError: the shared memlet parser raises that for
            # spellings ("A.flat", "A.T") the caller does go on to handle.
            raise
        except Exception as error:
            raise self.context.unsupported(
                f'Unsupported access expression "{astutils.unparse(node)}": {error}', node, "memlet-parse"
            )

    def _forward_reversed_slices(self, node: ast.Name | ast.Subscript) -> ast.Name | ast.Subscript:
        """
        Rewrite a negative-step slice into the equivalent forward slice before
        parsing (see ``semantics.indexing.reverse_normalized``).

        The shared parser applies forward conventions to a negative step, so
        ``A[::-1]`` parsed as written yields a NEGATIVE extent and the shape
        derived from it fails descriptor validation. Lowering applies the same
        rewrite and additionally keeps the direction; here only the extent
        matters, since a result shape is the same either way round.
        """
        if not isinstance(node, ast.Subscript):
            return node
        shape = self._subscript_base_shape(node)
        if shape is None:
            return node
        rewritten, _ = reverse_normalized(node, shape, self.constant_int)
        return rewritten

    def _subscript_base_shape(self, node: ast.Subscript):
        """The shape of the container a subscript reads, or None when its base
        is not a plain registered container."""
        base = node.value
        if not isinstance(base, ast.Name):
            return None
        binding = self.context.resolve(base.id)
        if binding is None or binding.kind != "container":
            return None
        return self.context.containers[binding.container].shape

    def _name_array_index_expressions(
        self, node: ast.Name | ast.Subscript, defined: dict[str, Any]
    ) -> tuple[ast.Name | ast.Subscript, dict[str, data.Data]]:
        """
        Give every array-valued index EXPRESSION a name the memlet parser can
        look up, so the access types as the advanced indexing it is.

        The parser recognizes an array index only as a bare name
        (``memlet_parser._fill_missing_slices``); written any other way
        (``A[ind[0]]``, ``A[2:4, ind[1], 3]``) the index becomes an applied
        symbolic function, and the access types as a single ELEMENT. That is
        the damaging failure: the shape is wrong rather than absent, so an ANF
        temporary holding the result is allocated as a scalar and the real
        error surfaces later as a broadcast-rank complaint about an unrelated
        statement.

        Which slots need this is decided once, by
        :func:`~dace.frontend.python.nextgen.semantics.indexing.array_index_slots`,
        the same classification lowering uses to materialize the very same
        expressions (``lowering.dispatch.materialize_array_indices``) -- the
        two must agree exactly, so they no longer derive it separately. The
        substitution is positional for the same reason.

        The names introduced here are for typing only: they carry a descriptor,
        not storage, never reach the tree, and are scoped to this parse, which
        is why they are returned rather than recorded on the context. They are
        added to ``defined`` (a per-parse view) so the parser can look them up.
        """
        if not isinstance(node, ast.Subscript):
            return node, {}
        described = array_index_slots(node.slice, self._array_index_descriptor)
        if not described:
            return node, {}
        replacements: dict[int, ast.expr] = {}
        index_types: dict[str, data.Data] = {}
        for position, descriptor in described.items():
            # Named after the slot it occupies, which is unique within the
            # access and needs no counter shared across accesses.
            name = f"__idxexpr{position}"
            index_types[name] = descriptor
            defined[name] = descriptor
            replacements[position] = ast.Name(id=name, ctx=ast.Load())
        return substitute_slots(node, replacements), index_types

    def _array_index_descriptor(self, element: ast.expr) -> data.Data | None:
        """The descriptor of an index expression that is an integer or boolean
        ARRAY, or None when it is anything else (a scalar, a symbol, or an
        expression this service cannot type)."""
        try:
            inferred = self.infer(element)
        except Exception:
            return None
        if not inferred.is_data or inferred.descriptor is None:
            return None
        descriptor = inferred.descriptor
        shape = [size for size in descriptor.shape if size != 1]
        if not shape:
            return None
        dtype = descriptor.dtype
        if not isinstance(dtype, dtypes.typeclass):
            return None
        if dtype not in dtypes.INTEGER_TYPES and dtype not in (dtypes.bool, dtypes.bool_):
            return None
        return data.Array(dtype, shape)

    def _restore_index_sequences(self, node: ast.Name | ast.Subscript) -> ast.Name | ast.Subscript:
        """
        Put literal index sequences back into a subscript before parsing it.

        ``A[:, (1, 2, 3)]`` is an advanced-indexing access, but ANF hoists the
        tuple into a temporary bound to a compile-time sequence, leaving
        ``A[:, __anf0]``. The shared memlet parser recognizes an array index
        only from a literal or a registered container, so it would classify the
        temporary as a scalar symbol and silently produce a subset referring to
        a name that has no runtime value. Substituting the literal back keeps
        the two spellings equivalent, and is a no-op for every other access.

        The literal is re-encoded the way the parser expects it
        (``memlet_parser.py::_fill_missing_slices``): an ``ast.Name`` whose
        ``id`` is the Python list itself, which is what the classic frontend's
        global resolver leaves in the AST.
        """
        if not isinstance(node, ast.Subscript):
            return node
        node = self._restore_slice_objects(node)
        replacements: dict[str, ast.expr] = {}
        for name in {n.id for n in ast.walk(node.slice) if isinstance(n, ast.Name)}:
            binding = self.context.resolve(name)
            if binding is None or binding.kind != "static":
                continue
            sequence = self.context.static_values.get(name)
            if sequence is None:
                continue
            try:
                values = self.sequence_constants(sequence)
            except UnsupportedFeatureError:
                continue
            if not values or not all(isinstance(value, int) and not isinstance(value, bool) for value in values):
                continue
            replacements[name] = list(values)
        if not replacements:
            return node

        class _Substituter(ast.NodeTransformer):
            def visit_Name(self, name_node: ast.Name) -> ast.AST:
                if name_node.id not in replacements:
                    return name_node
                return ast.Name(id=list(replacements[name_node.id]), ctx=ast.Load())

        restored = astutils.copy_tree(node)
        restored.slice = _Substituter().visit(restored.slice)
        return ast.copy_location(restored, node)

    def _restore_slice_objects(self, node: ast.Subscript) -> ast.Subscript:
        """
        Expand names bound to a compile-time Python ``slice`` into real slice
        syntax before parsing a subscript.

        ``A[i, j, kslice]`` where ``kslice`` is a ``dace.compiletime`` argument
        (or the result of a ``slice(...)`` call) means exactly ``A[i, j,
        start:stop:step]``, but the shared memlet parser sees only a name and
        classifies it as a scalar index — which then looks like an
        advanced-indexing array to the frontend. Rewriting it here keeps the two
        spellings equivalent.
        """

        def as_slice_node(value: Any) -> ast.Slice | None:
            if isinstance(value, tuple) and len(value) == 1 and isinstance(value[0], slice):
                # ``A[i, j, (slice(2, None),)]``: a one-element tuple around a
                # slice indexes exactly like the slice itself (Python's own
                # ``A[(s,)]`` == ``A[s]``). Nested-call argument binding can
                # produce this wrapper.
                value = value[0]
            if not isinstance(value, slice):
                return None
            return ast.Slice(
                lower=None if value.start is None else ast.Constant(value=value.start),
                upper=None if value.stop is None else ast.Constant(value=value.stop),
                step=None if value.step is None else ast.Constant(value=value.step),
            )

        names = {n.id for n in ast.walk(node.slice) if isinstance(n, ast.Name)}
        replacements: dict[str, ast.expr] = {}
        for name in names:
            replaced = as_slice_node(self.constant_value(ast.Name(id=name, ctx=ast.Load())))
            if replaced is not None:
                replacements[name] = replaced
        has_constant_slice = any(
            isinstance(n, ast.Constant) and as_slice_node(n.value) is not None for n in ast.walk(node.slice)
        )
        if not replacements and not has_constant_slice:
            return node

        class _SliceSubstituter(ast.NodeTransformer):
            def visit_Name(self, name_node: ast.Name) -> ast.AST:
                if name_node.id not in replacements:
                    return name_node
                return astutils.copy_tree(replacements[name_node.id])

            def visit_Constant(self, constant_node: ast.Constant) -> ast.AST:
                # Preprocessing embeds a resolved compile-time argument as a
                # Constant carrying the Python object itself.
                replaced = as_slice_node(constant_node.value)
                return constant_node if replaced is None else replaced

            def visit_Tuple(self, tuple_node: ast.Tuple) -> ast.AST:
                tuple_node = self.generic_visit(tuple_node)
                if len(tuple_node.elts) == 1 and isinstance(tuple_node.elts[0], ast.Slice):
                    # A dimension slot holding a one-element tuple around a
                    # slice (``A[i, j, (kslice,)]``, which nested-call argument
                    # binding can produce) indexes as the slice itself.
                    return tuple_node.elts[0]
                return tuple_node

        restored = astutils.copy_tree(node)
        restored.slice = _SliceSubstituter().visit(restored.slice)
        return ast.fix_missing_locations(ast.copy_location(restored, node))

    def constant_int(self, node: ast.expr) -> int | None:
        """Resolve a canonical atom to a compile-time integer, or None."""
        value = self.constant_value(node)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        return None

    def constant_value(self, node: ast.expr) -> Any:
        """Resolve a canonical atom to a compile-time value, or None."""
        try:
            inferred = self.infer(node)
        except UnsupportedFeatureError:
            return None
        if inferred.kind == "constant":
            return inferred.value
        return None

    def sequence_constants(self, sequence: StaticSequence) -> list[Any]:
        """
        Resolve all elements of a static sequence to compile-time values.

        :raises UnsupportedFeatureError: If any element is not a compile-time
            constant (e.g., references runtime data).
        """
        result = []
        for element in sequence.elements:
            value = self.constant_value(element)
            if value is None:
                # A NESTED sequence (``((4, 5, 6), [1, 2, 3])``, which ANF
                # hoists element-first) is still compile-time: resolve it the
                # same way, one dimension down.
                nested = self.static_sequence(element)
                if nested is not None:
                    result.append(self.sequence_constants(nested))
                    continue
                raise self.context.unsupported(
                    f'Python sequence element "{astutils.unparse(element)}" is not a compile-time constant',
                    element,
                    "static-sequence",
                )
            result.append(value)
        return result

    def static_sequence(self, node: ast.expr) -> StaticSequence | None:
        """The compile-time Python sequence a canonical atom resolves to, or
        None when it is not one."""
        try:
            inferred = self.infer(node)
        except UnsupportedFeatureError:
            return None
        return inferred.value if inferred.kind == "static" else None

    def has_runtime_elements(self, sequence: StaticSequence) -> bool:
        """Whether a sequence contains values that are not known at compile time."""
        try:
            self.sequence_constants(sequence)
            return False
        except UnsupportedFeatureError:
            return True

    def sequence_descriptor(self, sequence: StaticSequence) -> data.Array:
        """
        The descriptor of the array that a static sequence materializes to.

        :raises UnsupportedFeatureError: If the elements do not form an array.
        """
        if self.has_runtime_elements(sequence):
            elements = [self.infer(element) for element in sequence.elements]
            shapes = [
                tuple(each.descriptor.shape) if each.is_data and isinstance(each.descriptor, data.Array) else ()
                for each in elements
            ]
            element_types = [self.dtype_of(each) for each in elements]
            if None in element_types or any(shape != shapes[0] for shape in shapes):
                raise self.context.unsupported(
                    "The elements of a sequence have different shapes or unknown types", None, "static-sequence"
                )
            return data.Array(dtypes.result_type_of(*element_types), [len(elements), *shapes[0]])
        array = numpy.array(self.sequence_constants(sequence))
        return data.Array(dtypes.dtype_to_typeclass(array.dtype.type), list(array.shape))

    # ------------------------------------------------------------------ #

    def _infer_name(self, node: ast.Name) -> Inferred:
        binding = self.context.resolve(node.id)
        if binding is not None:
            if binding.kind == "container":
                # Materialized ANF scalar temps with a known pure-symbolic
                # value stay symbolic to inference, so computed shape
                # expressions and derived temps keep compile-time values.
                symbolic_value = self.context.symbolic_scalar_values.get(binding.container)
                if symbolic_value is not None:
                    return Inferred(kind="symbolic", value=symbolic_value)
                return Inferred(kind="data", descriptor=self.context.containers[binding.container])
            if binding.kind == "symbol":
                return Inferred(kind="symbolic", value=self.context.symbol_of(node.id))
            if binding.kind == "static":
                return Inferred(kind="static", value=self.context.static_values[node.id])
            if binding.kind == "constant":
                value = self.context.constant_values[node.id]
                if symbolic.issymbolic(value):
                    # A compile-time value that is a symbolic expression (e.g.
                    # ``len(A)`` on a symbolically-shaped array) belongs to the
                    # symbolic domain: it has a dtype and composes with other
                    # symbolic expressions, which the constant domain does not.
                    return Inferred(kind="symbolic", value=value)
                return Inferred(kind="constant", value=value)
        if node.id in self.context.symbols:
            return Inferred(kind="symbolic", value=self.context.symbols[node.id])
        if node.id in self.context.constants:
            return Inferred(kind="constant", value=self.context.constants[node.id][1])
        if node.id in self.context.globals:
            value = self.context.globals[node.id]
            if isinstance(value, symbolic.symbol):
                return Inferred(kind="symbolic", value=value)
            return Inferred(kind="constant", value=value)
        raise self.context.unsupported(f'Use of undefined name "{node.id}"', node, "undefined-name")

    def _infer_attribute(self, node: ast.Attribute) -> Inferred:
        """Infer a structure member access (``tracers.data``) or an attribute
        chain resolving through the program globals to a compile-time value
        (``dace.int32``). Any other attribute read is a feature gap that
        degrades to the interpreter."""
        if isinstance(node.value, ast.Name):
            member = self.context.member_access_of(node.value.id, node.attr)
            if member is not None:
                return Inferred(kind="data", descriptor=member[1])
            binding = self.context.resolve(node.value.id)
            # Attribute on a compile-time constant value (e.g. an enum member
            # of a constant-bound enum class)
            if binding is not None and binding.kind == "constant":
                base_value = self.context.constant_values[node.value.id]
                if hasattr(base_value, node.attr):
                    return Inferred(kind="constant", value=getattr(base_value, node.attr))
            # Compile-time descriptor properties of data-bound names
            # (``A.dtype``, ``A.shape``, ``A.ndim``)
            if binding is not None and binding.kind == "container":
                descriptor = self.context.containers[binding.container]
                query = DESCRIPTOR_PROPERTIES.get(node.attr)
                if query is not None:
                    value = query(descriptor)
                    if value is not None:
                        return Inferred(kind="constant", value=value)
        call = self.resolve_replacement(node)
        if call is not None:
            inferred = self.replacement_type(call)
            if inferred is not None:
                return inferred
        _, resolved = self.resolve_callee(node)
        if resolved is not None:
            if isinstance(resolved, symbolic.symbol):
                return Inferred(kind="symbolic", value=resolved)
            return Inferred(kind="constant", value=resolved)
        raise self.context.unsupported(
            f"Cannot infer type of expression: {astutils.unparse(node)}", node, "type-inference"
        )

    def _infer_constant_element(self, sequence, node: ast.Subscript) -> Inferred:
        """
        Index a compile-time Python sequence value (``A.shape[0]``) with a
        compile-time index.

        :raises UnsupportedFeatureError: If the index is not compile-time or
            out of range -- both are things only the interpreter can settle.
        """
        index = self.constant_int(node.slice)
        if index is None or not -len(sequence) <= index < len(sequence):
            raise self.context.unsupported(
                f'Cannot index "{astutils.unparse(node.value)}" at compile time', node, "type-inference"
            )
        element = sequence[index]
        if symbolic.issymbolic(element):
            return Inferred(kind="symbolic", value=element)
        return Inferred(kind="constant", value=element)

    def _basic_result_shape(self, node: ast.Subscript, expr) -> list:
        """
        The NumPy result shape of a basic-indexing access, from the shared
        index model.

        The model keeps a slice-formed dimension at size 1 (``A[0:1, :]`` is
        ``(1, 10)``) and inserts ``newaxis`` dimensions -- both of which the
        previous ``[s for s in expr.subset.size() if s != 1]`` got wrong,
        silently, wherever a value was consumed as an operand rather than
        bound to a name.
        """
        from dace.frontend.python.nextgen.semantics.indexing import build_plan

        plan = build_plan(node.slice, len(expr.subset.ranges))
        if plan is None:
            return [size for size in expr.subset.size() if size != 1]
        return plan.result_shape(expr.subset.size())

    def _infer_subscript(self, node: ast.Subscript) -> Inferred:
        base = self.infer(node.value)
        if base.kind == "static":
            element = values.fold_subscript(base.value, node, self.constant_int)
            if isinstance(element, ast.expr):
                return self.infer(element)
            return Inferred(kind="static", value=element)
        if base.kind == "constant" and isinstance(base.value, (tuple, list)):
            # A compile-time Python sequence that is a VALUE rather than a
            # source-level literal -- ``A.shape``, most of all, whose elements
            # may be symbols. Indexing it folds here; the alternative is a
            # callback around ``A.shape[0]``, which then poisons the loop bound
            # that reads it.
            return self._infer_constant_element(base.value, node)
        if not base.is_data:
            raise self.context.unsupported("Subscript of a non-container value", node, "type-inference")
        expr, index_types = self.parse_access_typed(node)
        # Array-read indices (``x[A_col[j]]``) are NOT rejected here: the
        # shared memlet parser represents them as applied sympy functions,
        # whose ``.size()`` still computes a definite shape, and the
        # elementwise computation mechanism now lowers this pattern as
        # indirection (see ``lowering.access.indirect_index_reads``). A
        # consumer that cannot handle indirection (e.g. an assignment target,
        # or a ufunc/creation-call argument) re-resolves the same expression
        # through ``resolve_access``, which keeps rejecting it there.
        if expr.arrdims:
            # Advanced (array-valued) indexing: the result shape follows NumPy's
            # own rules, not the subset's -- index arrays broadcast together and
            # collapse the indexed dimensions into one chunk.
            from dace.frontend.python.nextgen.lowering.mechanisms import advanced_indexing

            if advanced_indexing.has_boolean_index(expr, self.context, index_types):
                # A boolean mask's result size depends on how many elements it
                # selects, which is not known until it is actually read --
                # genuinely undefined at this (pure, side-effect-free) point,
                # not merely unhandled. Only the bare top-level assignment
                # form (``B = A[mask]``) resolves this deferred dimension,
                # in ``rules.assign._lower_boolean_gather_assign``, which is
                # tried BEFORE this function ever runs for that case; this
                # answer is for every other use (nested in an expression,
                # combined with another index), which still cannot lower and
                # will fall back to a callback downstream.
                return Inferred(kind="data", descriptor=data.Array(base.descriptor.dtype, [symbolic.UndefinedSymbol()]))
            shape = advanced_indexing.output_shape(expr, self.context, self, node, index_types)
            if not shape:
                return Inferred(kind="data", descriptor=data.Scalar(base.descriptor.dtype))
            return Inferred(kind="data", descriptor=data.Array(base.descriptor.dtype, shape))
        try:
            shape = self._basic_result_shape(node, expr)
            if not shape:
                return Inferred(kind="data", descriptor=data.Scalar(base.descriptor.dtype))
            return Inferred(kind="data", descriptor=data.Array(base.descriptor.dtype, shape))
        except UnsupportedFeatureError:
            raise
        except Exception as error:
            # Exotic subsets produce non-real symbolic sizes (e.g. sympy zoo)
            # that crash descriptor validation; treat them as feature gaps.
            raise self.context.unsupported(
                f'Cannot infer subscript shape of "{astutils.unparse(node)}": {error}', node, "data-dependent-subscript"
            )

    def dtype_of(self, inferred: Inferred) -> dtypes.typeclass | None:
        """
        Context-aware dtype of an inferred value. Symbolic expressions resolve
        their symbols' dtypes by name through the context: sympy symbol
        identity ignores the dace dtype attribute, so the objects embedded in
        an expression may carry stale defaults from the process-wide cache.
        """
        if inferred.kind == "symbolic" or isinstance(inferred.value, sympy.Basic):
            return self.symbolic_dtype(inferred.value)
        return inferred.dtype

    def symbolic_dtype(self, expression: Any) -> dtypes.typeclass:
        """The result dtype of a pure symbolic expression, resolving each free
        symbol by name through the context (with NumPy promotion when the
        symbol dtypes differ)."""
        found: list[dtypes.typeclass] = []
        for free_symbol in getattr(expression, "free_symbols", ()):
            name = str(free_symbol)
            registered = self.context.symbols.get(name)
            if registered is None:
                global_value = self.context.globals.get(name)
                if isinstance(global_value, symbolic.symbol):
                    registered = global_value
            candidate = registered if registered is not None else free_symbol
            found.append(getattr(candidate, "dtype", symbolic.DEFAULT_SYMBOL_TYPE))
        if found and is_fractional(expression) and not any(_dtype_kind_rank(dtype) > 1 for dtype in found):
            return dtypes.float64
        if not found:
            # No symbols left: the expression IS a number, and the type to give
            # it is that number's. ``DEFAULT_SYMBOL_TYPE`` answers for the symbol
            # side, where everything is an integer -- returning it here typed the
            # temporary holding ``1.0 - momentum`` as an int scalar, and 0.5
            # truncated to 0 on the way in.
            number = _symbolic_number(expression)
            if number is not None:
                return dtypes.dtype_to_typeclass(type(number))
            return symbolic.DEFAULT_SYMBOL_TYPE
        return dtypes.result_type_of(found[0], *found[1:]) if len(found) > 1 else found[0]

    def compile_time_expression(self, node: ast.expr) -> ast.expr | None:
        """
        Finds the value of a name, attribute or subscript that is known at compile time, such as ``n`` after
        ``n = len(A)``, or ``A.shape[0]``. Generated code cannot refer to such names.

        :param node: The expression.
        :return: An expression for the value that only uses repository names, or None if the value is not known or
                 generated code cannot represent it.
        """
        if isinstance(node, ast.Name):
            binding = self.context.resolve(node.id)
            if binding is None or binding.kind not in ("constant", "symbol"):
                return None
        try:
            inferred = self.infer(node)
        except (UnsupportedFeatureError, DaceSyntaxError):
            return None
        if inferred.kind not in ("constant", "symbolic"):
            return None
        result = values.value_expression(inferred.value)
        return None if result is None else ast.fix_missing_locations(ast.copy_location(result, node))

    def _symbolic_expression(self, node: ast.expr) -> Any:
        """
        Build the symbolic value of a purely symbolic/constant expression.

        Parsing the source text mints fresh default-typed symbols for every
        name, so free symbols are substituted with their known context values:
        the recorded symbolic values of materialized ANF scalar temps, the
        compile-time values of names bound to one, and the registered
        (correctly typed) symbol objects for program symbols.
        """
        node = astutils.copy_tree(node)
        subscripts = {
            id(child): self.compile_time_expression(child)
            for child in ast.walk(node)
            if isinstance(child, (ast.Subscript, ast.Attribute))
        }
        node = astutils.ReplaceNodes(subscripts).visit(node)
        expr = symbolic_expression(node)
        if not hasattr(expr, "free_symbols"):
            return expr
        replacements = {}
        for free_symbol in expr.free_symbols:
            name = str(free_symbol)
            binding = self.context.resolve(name)
            if binding is not None and binding.kind == "container":
                value = self.context.symbolic_scalar_values.get(binding.container)
                if value is not None:
                    replacements[free_symbol] = value
                    continue
            if binding is not None and binding.kind == "constant":
                # A name bound to a compile-time value IS that value. An ANF
                # temporary is the common case: canonicalization splits a map
                # bound into ``__anf0 = i + 1; __anf1 = __anf0 * 32``, and
                # taking the second from its text alone keeps ``__anf0``, a
                # name nothing declares. It survived into the finished SDFG,
                # where SDFG.arglist raised ``KeyError: '__anf0'``.
                value = self.context.constant_values[name]
                if symbolic.issymbolic(value) or isinstance(value, numbers.Number):
                    replacements[free_symbol] = value
                continue
            registered = self.context.symbols.get(name)
            if registered is None:
                # Symbols of inlined callees resolve through their globals
                global_value = self.context.globals.get(name)
                if isinstance(global_value, symbolic.symbol):
                    registered = global_value
            if registered is not None and registered is not free_symbol:
                replacements[free_symbol] = registered
        return expr.subs(replacements) if replacements else expr

    def _infer_operator(self, node: ast.expr) -> Inferred:
        if isinstance(node, ast.Compare):
            identity = self._identity_with_none(node)
            if identity is not None:
                return identity
        if isinstance(node, ast.BinOp):
            operands = [self.infer(node.left), self.infer(node.right)]
        elif isinstance(node, ast.Compare):
            operands = [self.infer(node.left)] + [self.infer(c) for c in node.comparators]
        else:  # BoolOp
            operands = [self.infer(v) for v in node.values]

        # Operators over Python sequences follow Python semantics at compile
        # time; sequences mixed with data operands materialize as constant
        # arrays and participate in broadcasting instead.
        if isinstance(node, ast.BinOp) and any(op.kind == "static" for op in operands):
            if not any(op.is_data for op in operands):
                left_sequence = operands[0].value if operands[0].kind == "static" else None
                right_sequence = operands[1].value if operands[1].kind == "static" else None
                return Inferred(
                    kind="static", value=values.fold_binop(node, left_sequence, right_sequence, self.constant_int)
                )
            operands = [
                Inferred(kind="data", descriptor=self.sequence_descriptor(op.value)) if op.kind == "static" else op
                for op in operands
            ]

        # Opaque Python objects poison the expression: consuming them requires
        # the interpreter, which the dispatch seam turns into a callback.
        if any(op.is_pyobject for op in operands):
            return Inferred(kind="data", descriptor=data.Scalar(dtypes.pyobject()))

        boolean_result = isinstance(node, _BOOLEAN_OPS)
        data_operands = [op for op in operands if op.is_data]
        if not data_operands:
            if isinstance(node, ast.BoolOp):
                index = self._boolop_decider_index(node, operands)
                if index is not None:
                    return operands[index]
            # Purely symbolic/constant expression
            return Inferred(kind="symbolic", value=self._symbolic_expression(node))

        # Operators with their own registry inference (``@``, whose result is a
        # contraction rather than a broadcast) answer for themselves. Without
        # this, ``(24, 12) @ (12, 48)`` broadcasts to (24, 12) and lowers as an
        # elementwise multiply -- the wrong answer, silently.
        replacement = self.resolve_replacement(node)
        if replacement is not None:
            result = self.replacement_type(replacement)
            if result is None or not result.is_data:
                raise self.context.unsupported(
                    f"Cannot determine the result of {astutils.unparse(node)}", node, "type-inference"
                )
            return _with_operand_storage(result, data_operands)

        result_dtype = None
        if isinstance(node, ast.BinOp) and not boolean_result:
            result_dtype = self.binary_operation_dtype(node)
        if result_dtype is None:
            result_dtype = self._result_dtype(operands, boolean_result)
        shape: tuple[Any, ...] = ()
        for operand in data_operands:
            operand_shape = tuple(operand.descriptor.shape) if isinstance(operand.descriptor, data.Array) else ()
            shape = broadcast_shapes(shape, operand_shape)
        if not shape:
            # No array operand contributed a dimension: a genuine scalar
            # expression (``A[0] + 1``). A size-1 array operand is NOT one --
            # NumPy keeps the dimension (``numpy.zeros(1) + 3`` has shape
            # (1,)), and collapsing it here made ``total += x[i]`` on a
            # ``float64[1]`` parameter incompatible with its own container, so
            # the name was rebound to a fresh scalar and the parameter was
            # never written.
            return _with_operand_storage(Inferred(kind="data", descriptor=data.Scalar(result_dtype)), data_operands)
        return _with_operand_storage(
            Inferred(kind="data", descriptor=data.Array(result_dtype, list(shape))), data_operands
        )

    def boolop_decider(self, node: ast.BoolOp) -> ast.expr | None:
        """
        The OPERAND expression an ``and``/``or`` over compile-time operands
        yields, or None when this is not decidable here.

        Lowering asks this to rewrite the expression before it is unparsed into
        a tasklet: see :meth:`_boolop_decider_index` for why the source text
        does not survive the trip.
        """
        try:
            operands = [self.infer(value) for value in node.values]
        except UnsupportedFeatureError:
            return None
        if any(operand.is_data or operand.kind not in ("constant", "symbolic") for operand in operands):
            return None
        index = self._boolop_decider_index(node, operands)
        return None if index is None else node.values[index]

    def _boolop_decider_index(self, node: ast.BoolOp, operands: list["Inferred"]) -> int | None:
        """
        Which operand of an ``and``/``or`` over compile-time operands decides
        it, following Python's own semantics, or None when an operand's
        truthiness is not decidable here.

        ``and``/``or`` are not boolean-valued in Python: they yield the OPERAND
        that decided the result. ``N or False`` is ``N``, and a program
        returning it expects the number, not a 1. Parsing the expression
        symbolically instead answers with a sympy boolean -- ``Or(N, False)``
        reduces to "N is nonzero" -- and unparsing the source text into a
        tasklet means C++'s ``||``, which yields 1. The classic frontend lands
        on Python's operator too: ``sympy.Or`` refuses a non-boolean operand,
        and its fallback is ``eval('l or r')``.

        :param node: The boolean operation.
        :param operands: Its already-inferred operands, in source order.
        :return: The deciding operand's index, or None.
        """
        decides = isinstance(node.op, ast.Or)
        for index, operand in enumerate(operands[:-1]):
            try:
                truthy = bool(operand.value)
            except TypeError:
                # A sympy relational has no truth value until it is solved.
                return None
            if truthy is decides:
                return index
        return len(operands) - 1

    def binary_operation_dtype(self, node: ast.BinOp) -> dtypes.typeclass | None:
        """
        The dtype a binary operator's arithmetic is performed in, as
        ``replacements.operators.result_type`` defines it -- the authority the
        classic frontend and the ufunc replacements share -- or None when it
        cannot answer for these operands.

        Only that function knows the rules an operator imposes on top of plain
        promotion: true division of two integers is ``float64`` (C's ``/``
        would truncate), and a bitwise operator rejects floats outright.
        Neither is the promotion itself C's: ``complex64 + float64`` is
        ``complex128``, where picking the wider of two 8-byte types drops the
        imaginary part.

        Shared by inference (which types the result container) and lowering
        (which casts the tasklet's operands into this type), so the two cannot
        disagree about what the tasklet computes.

        :raises InvalidProgram: If the operand types are invalid for the operator
                                (``float & float``).
        """
        from dace.frontend.python.replacements.operators import result_type

        arguments = self.binary_operand_values(node)
        if arguments is None:
            return None
        try:
            restype, _ = result_type(arguments, type(node.op).__name__)
        except InvalidProgram:
            raise
        except Exception:
            return None
        return restype if isinstance(restype, dtypes.typeclass) else None

    def is_python_number(self, expression: ast.expr) -> bool:
        """Whether an expression is the name of a Python number, which adopts the type of other operands."""
        return isinstance(expression, ast.Name) and expression.id in self.context.python_number_names

    def binary_operand_values(self, node: ast.BinOp) -> list[Any] | None:
        """
        A binary operator's operands in the form
        ``replacements.operators.result_type`` takes them -- the descriptor of
        a data operand, the value itself of a compile-time one -- or None if
        any operand is neither.

        A compile-time operand passes as its VALUE, which is what makes a
        literal weak under NEP 50: ``int32_array + 1`` stays int32 rather than
        widening, and a widened result would rebind the name of every
        ``i += 1`` counter to a differently-typed container.
        """
        values: list[Any] = []
        for expression, operand in ((node.left, self.infer(node.left)), (node.right, self.infer(node.right))):
            if operand.is_data and self.is_python_number(expression):
                values.append(operand.descriptor.dtype.type(1).item())
            elif operand.is_data:
                values.append(operand.descriptor)
            elif operand.kind == "constant" and isinstance(operand.value, (numbers.Number, numpy.bool_)):
                values.append(operand.value)
            elif operand.kind == "symbolic":
                values.append(operand.value)
            else:
                return None
        return values

    def _result_dtype(self, operands: list[Inferred], boolean_result: bool) -> dtypes.typeclass:
        """
        The dtype of an operator's result, with WEAK promotion for Python
        scalar literals (NumPy's NEP 50, the rule NumPy 2 implements): a plain
        ``1`` or ``1.5`` written in the source takes the dtype of the typed
        operands instead of widening it, so ``i + 1`` on an ``int32`` stays
        ``int32``. A literal of a HIGHER kind still promotes, to the default
        dtype of its own kind (``int32_array + 1.5`` is float64).

        Widening here is not merely imprecise: it made every ``i += 1`` counter
        rebind its name to a differently-typed container, which inside a loop
        is a loop-carried rebinding and forced the whole loop into a callback.

        The fallback for operators :meth:`binary_operation_dtype` cannot answer
        for (comparisons, and operands the registry's own rule does not type).
        """
        if boolean_result:
            return dtypes.bool_
        strong: list[dtypes.typeclass] = []
        weak_rank: int | None = None
        for operand in operands:
            rank = _weak_scalar_rank(operand)
            if rank is not None:
                weak_rank = rank if weak_rank is None else max(weak_rank, rank)
                continue
            dtype = self.dtype_of(operand)
            if dtype is not None:
                strong.append(dtype)
        if not strong:
            if weak_rank is None:
                raise UnsupportedFeatureError(
                    "Cannot determine operator result type", self.context.filename, category="type-inference"
                )
            return _WEAK_KIND_DEFAULTS[weak_rank]
        result = dtypes.result_type_of(strong[0], *strong[1:]) if len(strong) > 1 else strong[0]
        if weak_rank is not None and weak_rank > _dtype_kind_rank(result):
            result = dtypes.result_type_of(result, _WEAK_KIND_DEFAULTS[weak_rank])
        return result

    def _demote_to_bool(self, operand: Inferred) -> Inferred:
        if operand.is_data:
            descriptor = operand.descriptor
            if isinstance(descriptor, data.Array):
                return Inferred(kind="data", descriptor=data.Array(dtypes.bool_, list(descriptor.shape)))
            return Inferred(kind="data", descriptor=data.Scalar(dtypes.bool_))
        return operand
