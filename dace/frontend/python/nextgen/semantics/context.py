# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
State of a program during lowering: its containers, symbols and constants, and what each name refers to.

The containers, symbols and constants become part of the resulting schedule tree, without copies of the descriptors.
"""

import ast
import itertools
import numbers
from collections.abc import Collection, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache, partial
from typing import Any

import numpy
import sympy

from dace import data, dtypes, symbolic
from dace.frontend.python.common import SDFGClosure
from dace.frontend.python.nextgen import provenance
from dace.frontend.python.nextgen.canonical.name_flow import DefinitionSummary, summarize_definitions
from dace.frontend.python.nextgen.common import FrontendError, UnsupportedFeatureError
from dace.frontend.python.nextgen.lowering.parse_cache import CalleeParseCache
from dace.frontend.python.nextgen.semantics import structures as structure_support
from dace.frontend.python.nextgen.semantics.callback_graphs import parse_function_argument
from dace.frontend.python.nextgen.semantics.replacement_results import ReplacementResults
from dace.frontend.python.nextgen.semantics.revisions import ObservedDict, ObservedNestedDict, Revision
from dace.frontend.python.nextgen.semantics.values import StaticSequence
from dace.sdfg.analysis.intervals import Bounds, Ranges, SignFacts, proven_nonnegative
from dace.sdfg.sdfg import NestedDict


@dataclass
class BindingSnapshot:
    """
    The meaning of all names at one point of the program, which can be restored. Containers are not included, so those
    that were created on a discarded path stay in the repository, which is harmless.
    """

    bindings: dict[str, "Binding"]
    static_values: dict[str, StaticSequence]
    constant_values: dict[str, Any]

    def same_meaning(self, name: str, other: "BindingSnapshot") -> bool:
        """Whether a name that is bound in both snapshots refers to the same container, symbol or value."""
        first, second = self.bindings[name], other.bindings[name]
        if (first.kind, first.container, first.symbol) != (second.kind, second.container, second.symbol):
            return False
        if first.kind == "static":
            return self.static_values.get(name) is other.static_values.get(name)
        if first.kind == "constant":
            return _same_constant(self.constant_values.get(name), other.constant_values.get(name))
        return True


def _same_constant(first: Any, second: Any) -> bool:
    """
    Whether two compile-time values are the same for a program. Values of different types are not, as the type of a value
    determines the type of results (``1 == 1.0 == True``).
    """
    if first is second:
        return True
    if type(first) is not type(second) and not (isinstance(first, sympy.Basic) and isinstance(second, sympy.Basic)):
        return False
    if isinstance(first, tuple):
        return len(first) == len(second) and all(map(_same_constant, first, second))
    if not isinstance(first, (numbers.Number, str, bytes, numpy.generic, sympy.Basic)):
        return False  # Changes of a mutable object do not affect an equal one
    return bool(first == second) and str(first) == str(second)  # As opposed to 0.0 and -0.0


@dataclass
class Binding:
    """
    The current meaning of a name in the program.

    :param kind: One of ``'container'``, ``'symbol'``, ``'constant'`` (compile-time value), or ``'static'``
        (compile-time sequence).
    :param container: For containers, the name in the repository, which may differ from the name in the program.
    :param symbol: For symbols, the name in the repository, which may differ from the name in the program.
    :param version: Counts how often the name was bound.
    :param declared: Whether an annotation with a type of DaCe (``b: dace.float64``) declares the type. Later assignments convert their
        values to this type instead of changing it.
    :param literal: Whether the container only holds the value of a Python literal, whose type adapts to other values of
        the name (``x = 0 if test else a[i]`` has the type of ``a``).
    :param loop_carried: Whether the container was created to hold the values of the name in all iterations of a loop
        (see :mod:`~dace.frontend.python.nextgen.lowering.mechanisms.loop_carried`).
    """

    kind: str
    container: str | None = None
    symbol: str | None = None
    version: int = 0
    declared: bool = False
    literal: bool = False
    loop_carried: bool = False


def _settle_optional(descriptor: data.Data) -> None:
    """
    Marks transient containers as not optional. Descriptors only do so if they are created as transient, whereas the
    frontend sets ``transient`` later. ``OptionalArrayInference`` would treat such a container as possibly null.

    :param descriptor: The descriptor whose ``transient`` was set.
    """
    if descriptor.transient and getattr(descriptor, "optional", False) is None:
        descriptor.optional = False


def _size_symbols(descriptor: data.Data) -> set[str]:
    """Symbols that cannot be negative, because the size of a dimension is a positive multiple of them."""
    factors = [size.as_coeff_Mul() for size in descriptor.shape if isinstance(size, sympy.Expr)]
    return {factor.name for multiple, factor in factors if factor.is_Symbol and multiple > 0}


@dataclass(frozen=True)
class NameFacts:
    """
    Facts about the names of a function that hold at every point of it, whatever path it takes.

    A name that the function assigns where the frontend cannot see the value (in statements that the interpreter runs, or
    in explicit tasklets) never belongs to :attr:`foldable` or :attr:`python_numbers`.

    :param assigned: Names that the function may write, including the outputs of explicit tasklets. An argument that is
        not among them has the same value in the whole program.
    :param data_sourced: Names that are assigned from a subscript (``N = d[0]``). Indices with such a name need a symbol
        with its value. Results of computations (``l = i + k``) are not included, as simplification can replace them in
        the subset itself.
    :param python_numbers: Names that only refer to Python numbers, i.e., literals and results of operations on them. In
        NumPy, such a number adopts the type of the other operand of an operator, as opposed to a NumPy scalar:
        ``factor = 0.5; array * factor`` has the type of ``array``.
    :param reassigned: Names that several statements assign, or one whose value the frontend cannot see.
    :param annotations: The annotations of names (``x: float = 0``). A name with several annotations has the first one.
    :param reads: The blocks in which the function reads each name that it assigns.
    :param foldable: Names whose compile-time value may be used in place of their scalar container (see
        :func:`_foldable_names`).
    """

    assigned: frozenset[str] = frozenset()
    data_sourced: frozenset[str] = frozenset()
    python_numbers: frozenset[str] = frozenset()
    reassigned: frozenset[str] = frozenset()
    foldable: frozenset[str] = frozenset()
    annotations: Mapping[str, ast.expr] = field(default_factory=dict)
    reads: Mapping[str, list[tuple[int, ...]]] = field(default_factory=dict)

    def is_read_outside(self, name: str, statement: ast.stmt) -> bool:
        """
        Whether a name is read anywhere but in a statement. This is also True if it is not known, for example for names
        that lowering created.
        """
        return name not in self.reads or any(id(statement) not in block for block in self.reads[name])


def name_facts(body: list[ast.stmt] | None) -> NameFacts:
    """
    Computes the facts about the names of a function from a summary of all of their definitions.

    :param body: The canonical statements, or None if the function has no statements that define names.
    """
    if body is None:
        return NameFacts()
    summary = summarize_definitions(body)
    data_sourced = {
        name
        for name, definitions in summary.definitions.items()
        if any(isinstance(definition.value, ast.Subscript) for definition in definitions)
    }
    return NameFacts(
        frozenset(summary.definitions),
        frozenset(data_sourced),
        frozenset(_python_number_names(summary)),
        frozenset(
            name for name, each in summary.definitions.items() if len(each) > 1 or each[0].value is None
        ),
        frozenset(_foldable_names(summary)),
        {name: annotations[0] for name, annotations in summary.annotations.items()},
        {name: summary.reads.get(name, []) for name in summary.definitions},
    )


def _python_number_names(summary: DefinitionSummary) -> set[str]:
    """The names whose assigned values are all Python numbers (see :class:`NameFacts`)."""
    values = {
        name: [each.value for each in definitions if not each.is_none]
        for name, definitions in summary.definitions.items()
    }
    result = {name for name, assigned in values.items() if assigned and None not in assigned}

    def is_number(value: ast.expr) -> bool:
        if isinstance(value, ast.Constant):
            return type(value.value) in (int, float, complex)
        if isinstance(value, ast.Name):
            return value.id in result
        if isinstance(value, ast.UnaryOp):
            return not isinstance(value.op, ast.Not) and is_number(value.operand)
        return isinstance(value, ast.BinOp) and is_number(value.left) and is_number(value.right)

    while others := {name for name in result if not all(map(is_number, values[name]))}:
        result -= others
    return result


def _foldable_names(summary: DefinitionSummary) -> set[str]:
    """
    Finds the names whose compile-time value may be used in place of their scalar container.

    The value must be the same wherever the name is read, so each of these names

    - is assigned once, by a statement that shows the value. In a loop with ``x = x + 1``, the value of ``x = 0`` before
      the loop would be wrong.
    - is only read in the block that contains the assignment. The value can depend on the parameter of a loop
      (``for i in ...: y = i * 2``), which does not exist after the loop.
    - is not read earlier in the same loop, where it has the value of the previous iteration.

    A name can also be ``None`` before it has a value (``if n is None: n = len(x)``). ``None`` never shares a container
    with a number: a test for it is evaluated at compile time, and otherwise the branches become a callback. The branch
    that contains the assignment does not matter in this case, but the loops around it do.
    """
    result = set()
    for name, every_definition in summary.definitions.items():
        definitions = [each for each in every_definition if not each.is_none]
        if len(definitions) != 1 or definitions[0].value is None or name in summary.read_first_in_loop:
            continue
        block, reads = definitions[0].block, summary.reads.get(name, ())
        if len(definitions) < len(every_definition):
            block, *reads = (tuple(each for each in block if each in summary.loops) for block in (block, *reads))
        if all(read[: len(block)] == block for read in reads):
            result.add(name)
    return result


@lru_cache(maxsize=16384)
def _names_in(expression: symbolic.SymbolicType) -> frozenset[str]:
    return frozenset(symbolic.symlist(expression))


@lru_cache(maxsize=16384)
def index_sign(
    index: sympy.Expr, ranges: tuple[tuple[str, Bounds], ...], known: tuple[sympy.Expr, ...], facts: SignFacts
) -> bool | None:
    """
    Finds out the sign of an index. Programs read the same elements in many statements, so the results are cached.

    :param index: The index.
    :param ranges: The ranges of the loops and maps around the access, from the outermost to the innermost.
    :param known: Expressions that are never negative at the access.
    :param facts: What is known about the signs of symbols.
    :return: True if the index is never negative, False if it is always negative, or None if this is not known.
    """
    # An expression is not negative if it is at least the sum of others that are not
    sums = [sympy.Integer(0), *known, *(first + second for first, second in itertools.combinations(known, 2))]
    for expression, result in ((index, True), (-index - 1, False)):
        if any(proven_nonnegative(expression - each, dict(ranges), facts) for each in sums):
            return result
    return None


class ProgramContext:
    """
    State that all lowering rules share. The schedule tree receives the containers, symbols and constants of this
    object.
    """

    def __init__(
        self,
        name: str,
        filename: str,
        argtypes: dict[str, data.Data],
        global_vars: dict[str, Any],
        constants: dict[str, tuple[data.Data, Any]],
        symbolic_arguments: Collection[str] = (),
    ):
        #: Increases when an attribute is set or one of the dictionaries changes. Results of analyses are valid until then
        self.revision = Revision()
        self.name = name
        self.filename = filename
        self.globals = global_vars

        #: Data descriptors by name. In a NestedDict, dotted paths (``structure.member``) refer to the members of
        #: structures, as in ``SDFG.arrays``.
        self.containers: dict[str, data.Data] = NestedDict()
        self.symbols: dict[str, Any] = {}
        #: Symbols whose value is only known while the program runs, with a description of the value for error messages
        #: ("the number of elements ``A > 15`` selects"). The caller cannot allocate return values with such a size.
        self.deferred_symbols: dict[str, str] = {}
        #: Symbols of the loops and maps around the current statement, including those that call the current function.
        #: Other loops must not use the same symbols. The values are the lowest and highest values that they can have.
        self.active_symbols: Ranges = {}
        #: Expressions that are never negative at the current point of the program, because of the branches around it
        #: (``i - 1`` in ``if i > 0``)
        self.nonnegative_expressions: list[sympy.Expr] = [
            size for each in argtypes.values() for size in each.shape if isinstance(size, sympy.Expr) and size.args
        ]
        #: Sizes of the arrays that the caller passes, which are never negative.
        self.size_symbols: set[str] = {name for each in argtypes.values() for name in _size_symbols(each)}
        #: Names that loops only assign before a ``break``, and whose value is used after the loop.
        self.loop_results: set[str] = set()
        #: Compile-time constants as (descriptor, value) tuples, shared with the tree root.
        self.constants: dict[str, tuple[data.Data, Any]] = dict(constants)

        #: Constants that inference replaces by their value, such as ``dace.compiletime`` arguments. Callbacks may still
        #: use them, but the SDFG does not need to define them.
        self.folded_constants: set[str] = set(constants)

        #: Python functions that preprocessing found, by the name that replaces them in the program (``LOG.append``
        #: becomes ``LOG_append``). Callbacks need them to run statements that contain these names.
        self.callback_callables: dict[str, Any] = {}

        #: Containers with the result of a call whose type is unknown. The user can declare the type, so some uses raise
        #: an error instead of creating a callback (see
        #: :mod:`~dace.frontend.python.nextgen.lowering.mechanisms.opaque_values`).
        self.untyped_call_results: set[str] = set()

        #: The types of containers with Python objects, as far as they are known: a class, or a type hint.
        self.object_types: dict[str, Any] = {}

        #: The meaning of each name in the program.
        self.bindings: dict[str, Binding] = {}

        #: Values of names with a 'static' binding.
        self.static_values: dict[str, StaticSequence] = {}

        #: Values of names with a 'constant' binding, which can be any Python object (e.g., an enumeration class).
        self.constant_values: dict[str, Any] = {}

        #: The expression that each temporary of the current function replaces (see
        #: :mod:`dace.frontend.python.nextgen.provenance`). Use :meth:`describe_expression` to read it.
        self.expression_sources: dict[str, ast.AST] = {}

        #: Names of generated return containers, in return-value order.
        self.return_names: list[str] = []
        #: Return containers whose type is not declared, so that another ``return`` can change it
        self.untyped_returns: set[str] = set()

        #: Containers of closure arrays by qualified name, for references without a known array object (see
        #: :meth:`register_closure_array`).
        self.closure_containers: dict[str, str] = {}

        #: Containers of closure arrays by ``id`` of the array object. Names are not unique, e.g., ``self.q`` in two
        #: objects.
        self.closure_identities: dict[int, str] = {}
        #: Keeps the objects in :attr:`closure_identities` that this frontend looked up alive, as their ``id`` could be
        #: reused otherwise.
        self.closure_objects: list[Any] = []

        #: Prefix of the names of return containers, which is empty except in inlined functions.
        self.return_prefix: str = ""

        #: Element type from the return type annotation of the current inlined function, if any. The annotation of the
        #: program itself is part of ``argtypes``.
        self.return_dtype: dtypes.typeclass | None = None

        #: Stack of function objects currently being inlined (recursion detection).
        self.inline_stack: list[Any] = []
        #: The name of the program that does not allow callbacks (``no_callbacks=True``) in the current function, if any
        self.no_callbacks: str | None = None
        #: The containers that the arguments of the current inlined function refer to
        self.caller_containers: frozenset[str] = frozenset()

        #: Descriptors of structure members by dotted path, so that all accesses to a member share one object.
        self._member_descriptors: dict[str, data.Data] = {}

        #: Compile-time symbolic values of scalars, by container name. They replace the scalar in shapes and subsets.
        #: This includes temporaries of canonicalization and the names in :attr:`foldable_scalar_names`. Use
        #: :meth:`record_value` to change an entry when a container is written.
        self.symbolic_scalar_values: dict[str, Any] = {}
        #: Facts about the names of the current function that hold on all of its paths.
        self.name_facts = NameFacts()

        #: Names in explicit tasklets, which may refer to constants that are added to the SDFG later on
        self.tasklet_names: set[str] = set()

        #: Results of library functions
        self.replacement_results = ReplacementResults(self.containers, partial(parse_function_argument, self))

        #: The closure of the outermost program
        self.closure = SDFGClosure()

        #: Preprocessed and canonicalized callees, which all calls share.
        self.parse_cache = CalleeParseCache()

        #: The callbacks of the program and its callees by name. The function is None for those of the program itself.
        self.callback_functions: dict[str, Any] = {}

        #: The arrays that callbacks can access without receiving them as an argument (see
        #: :func:`~dace.frontend.python.nextgen.lowering.mechanisms.reachable_arrays.connect_accessed_arrays`)
        self.callback_accesses: list[tuple[Any, list[tuple[Any, ...] | None]]] = []

        self._name_counter = 0
        self._map_label_counters: dict[str, int] = {}

        for argument_name, descriptor in argtypes.items():
            if argument_name in symbolic_arguments:
                self.bind_symbol(argument_name, descriptor.dtype)
                continue
            self.containers[argument_name] = descriptor
            self.bindings[argument_name] = Binding(kind="container", container=argument_name)
            for free_symbol in descriptor.free_symbols:
                self.symbols.setdefault(free_symbol.name, free_symbol)
        for value in global_vars.values():
            if isinstance(value, symbolic.symbol):
                self.symbols.setdefault(value.name, value)

    # Facts about the names of the current function (see :class:`NameFacts`)

    @property
    def assigned_source_names(self) -> frozenset[str]:
        return self.name_facts.assigned

    @property
    def data_sourced_scalar_names(self) -> frozenset[str]:
        return self.name_facts.data_sourced

    @property
    def python_number_names(self) -> frozenset[str]:
        return self.name_facts.python_numbers

    @property
    def foldable_scalar_names(self) -> frozenset[str]:
        return self.name_facts.foldable

    # Names and descriptors

    def constant_integer_arguments(self) -> frozenset[str]:
        """Returns the names of integer arguments that are containers, although the program never assigns them."""
        return frozenset(
            name
            for name, descriptor in self.containers.items()
            if isinstance(descriptor, data.Scalar)
            and not descriptor.transient
            and descriptor.dtype in dtypes.INTEGER_TYPES
            and descriptor.dtype not in (dtypes.bool, dtypes.bool_)
            and self.bindings.get(name) == Binding(kind="container", container=name)
            and name not in self.assigned_source_names
        )

    def fresh_name(self, prefix: str = "__tmp") -> str:
        """Allocate a repository-unique container or symbol name."""
        while True:
            candidate = f"{prefix}{self._name_counter}"
            self._name_counter += 1
            if candidate not in self.containers and candidate not in self.symbols:
                return candidate

    def fresh_callback_name(self, function: Any = None) -> str:
        """
        Creates the name of a callback. It contains the name of the program, so that the callbacks of most callees can
        keep their names.

        :param function: The Python function, if it exists already.
        """
        while True:
            candidate = self.fresh_name(f"__nextgen_callback_{self.name}_")
            if candidate not in self.callback_functions:
                self.callback_functions[candidate] = function
                return candidate

    def fresh_map_label(self, line: int) -> str:
        """
        Creates a label for a map from a source line: ``map_<line>`` for the first map of a line, and
        ``map_<line>_<index>`` for others, as one statement can create several maps.

        :param line: The line of the statement.
        """
        base = f"map_{line}"
        index = self._map_label_counters.get(base)
        if index is None:
            self._map_label_counters[base] = 0
            return base
        self._map_label_counters[base] = index + 1
        return f"{base}_{index}"

    def describe_expression(self, value: ast.AST | str) -> str:
        """
        Returns the source code of an expression or container as written by the user, i.e., without generated
        temporaries. Error messages should use this method.

        :param value: An expression, or the name of a container.
        """
        return provenance.describe_expression(value, self.expression_sources)

    def add_container(self, name: str, descriptor: data.Data, transient: bool = True) -> str:
        """
        Adds a descriptor to the repository, without copying it. The name changes if it already exists.

        :return: The name in the repository.
        """
        descriptor.transient = transient
        _settle_optional(descriptor)
        actual_name = name
        if actual_name in self.containers or actual_name in self.symbols:
            actual_name = self.fresh_name(f"{name}_")
        self.containers[actual_name] = descriptor
        for free_symbol in descriptor.free_symbols:
            self.symbols.setdefault(free_symbol.name, free_symbol)
        return actual_name

    def retype_container(self, name: str, descriptor: data.Data) -> None:
        """
        Replaces the descriptor of a container that changes its type (``x.requires_grad_()`` turns ``x`` into a
        :class:`~dace.data.ml.ParameterArray`). The name, its bindings, and the ``transient`` property do not change, so
        an argument is still an argument.
        """
        existing = self.containers[name]
        descriptor.transient = existing.transient
        _settle_optional(descriptor)
        self.containers[name] = descriptor
        for free_symbol in descriptor.free_symbols:
            self.symbols.setdefault(free_symbol.name, free_symbol)

    def bind(self, source_name: str, container_name: str, declared: bool = False) -> None:
        """
        Makes a name refer to a container.

        :param declared: Whether an annotation declares the type of the container (see :class:`Binding`).
        """
        existing = self.bindings.get(source_name)
        version = existing.version + 1 if existing is not None else 0
        self.bindings[source_name] = Binding(
            kind="container", container=container_name, version=version, declared=declared
        )

    def bind_symbol(
        self, source_name: str, dtype: dtypes.typeclass = dtypes.int64, symbol_name: str | None = None
    ) -> symbolic.symbol:
        """
        Makes a name refer to a new symbol (e.g., for a loop index).

        :param source_name: The name in the program.
        :param dtype: The type of the symbol.
        :param symbol_name: The name of the symbol, if it differs. An SDFG cannot contain a symbol and a container with
            the same name.
        """
        symbol_value = symbolic.symbol(symbol_name or source_name, dtype)
        self.symbols[symbol_value.name] = symbol_value
        self.bindings[source_name] = Binding(kind="symbol", symbol=symbol_value.name)
        return symbol_value

    def symbol_of(self, source_name: str) -> Any:
        """The symbol object a symbol-bound source name refers to."""
        return self.symbols[self.bindings[source_name].symbol]

    def bind_static(self, source_name: str, value: StaticSequence) -> None:
        """
        Bind a source-level name to a compile-time Python sequence value.

        :raises UnsupportedFeatureError: If the sequence would contain itself, because an element refers to the previous
            value of the name.
        """
        if self._refers_to(value, source_name):
            raise self.unsupported(
                f'The new value of "{source_name}" contains its previous value', None, "static-sequence"
            )
        existing = self.bindings.get(source_name)
        version = existing.version + 1 if existing is not None else 0
        self.bindings[source_name] = Binding(kind="static", version=version)
        self.static_values[source_name] = value

    def _refers_to(self, sequence: StaticSequence, name: str) -> bool:
        """Whether an element of a sequence reads a name, directly or through the elements of other sequences."""
        pending, visited = list(sequence.elements), set()
        while pending:
            for node in ast.walk(pending.pop()):
                if not isinstance(node, ast.Name) or node.id in visited:
                    continue
                if node.id == name:
                    return True
                visited.add(node.id)
                nested = self.static_value_of(node.id)
                if nested is not None:
                    pending.extend(nested.elements)
        return False

    def bind_constant(self, source_name: str, value: Any) -> None:
        """Makes a name refer to a compile-time Python value, without a container."""
        existing = self.bindings.get(source_name)
        version = existing.version + 1 if existing is not None else 0
        self.bindings[source_name] = Binding(kind="constant", version=version)
        self.constant_values[source_name] = value

    def is_visible_to_caller(self, source_name: str) -> bool:
        """Whether a name refers to an array that the caller of the program or of an inlined function can access."""
        container = self.bindings[source_name].container
        return not self.containers[container].transient or container in self.caller_containers

    def is_shared_array(self, source_name: str) -> bool:
        """
        Whether a name refers to an array that is visible outside of the program, or that has another name as well, so
        that assigning a new value to the name must not overwrite the array.
        """
        container = self.bindings[source_name].container
        descriptor = self.containers[container]
        if isinstance(descriptor, data.Scalar):
            return False
        if not descriptor.transient:
            return True
        return any(name != source_name and binding.container == container for name, binding in self.bindings.items())

    def static_value_of(self, source_name: str) -> StaticSequence | None:
        """Return the static value a name is bound to, if any."""
        binding = self.bindings.get(source_name)
        if binding is None or binding.kind != "static":
            return None
        return self.static_values.get(source_name)

    def register_closure_array(
        self, name: str, qualified_name: str, descriptor: data.Data, identity: int | None = None
    ) -> str:
        """
        Adds an external array that a program or inlined function uses. All references to the same array share a
        container.

        Arrays are identified by the array object, because names are not reliable: ``self.q`` can refer to different
        arrays in two objects, and nested functions can use different names for the same array. References without a
        known object use the qualified name instead.

        The container is not transient, unless ``__descriptor__`` of the object returns a transient descriptor for an
        array that only the program uses.

        :param name: The name in the preprocessed AST.
        :param qualified_name: The Python expression of the array, e.g. ``self.q``.
        :param descriptor: The data descriptor of the array.
        :param identity: The ``id()`` of the array object, if it is known.
        :return: The name of the container.
        """
        transient = bool(getattr(descriptor, "transient", False))

        if identity is not None and identity in self.closure_identities:
            return self.closure_identities[identity]
        if identity is None and qualified_name in self.closure_containers:
            return self.closure_containers[qualified_name]

        if self.containers.get(name) is descriptor:
            actual_name = name
        elif identity is None and name in self.closure_containers.values():
            # Without a known object, the name in the AST identifies the array, as qualified names can differ
            actual_name = name
        else:
            actual_name = self.add_container(name, descriptor, transient=transient)

        self.closure_containers.setdefault(qualified_name, actual_name)
        if identity is not None:
            self.closure_identities[identity] = actual_name
        return actual_name

    def add_constant_container(self, name: str, descriptor: data.Data, value: Any) -> str:
        """
        Adds a compile-time constant and its container.

        :return: The name in the repository.
        """
        actual_name = self.add_container(name, descriptor, transient=True)
        self.constants[actual_name] = (descriptor, value)
        return actual_name

    def record_value(self, container: str, value: Any | None = None) -> None:
        """
        Records what is known at compile time about the new value of a container. Everything that writes a scalar has to
        call this method, so that no access uses its previous value.

        :param value: The value, or None if it is only known at run time.
        """
        if value is not None:
            self.symbolic_scalar_values[container] = value
        elif container in self.symbolic_scalar_values:
            del self.symbolic_scalar_values[container]

    # Meaning of names in branches

    def snapshot(self) -> BindingSnapshot:
        """Capture the current binding state (shallow copies)."""
        return BindingSnapshot(
            bindings=dict(self.bindings),
            static_values=dict(self.static_values),
            constant_values=dict(self.constant_values),
        )

    def restore(self, saved: BindingSnapshot) -> None:
        """Restores a snapshot, which can be used several times."""
        self.bindings = dict(saved.bindings)
        self.static_values = dict(saved.static_values)
        self.constant_values = dict(saved.constant_values)

    def restore_names(self, names: Iterable[str], saved: BindingSnapshot) -> None:
        """Restores the meaning of single names from a snapshot, for example of map parameters after the map."""
        for current, previous in (
            (self.bindings, saved.bindings),
            (self.static_values, saved.static_values),
            (self.constant_values, saved.constant_values),
        ):
            for name in names:
                if name in previous:
                    current[name] = previous[name]
                else:
                    current.pop(name, None)

    # Inlined functions

    @contextmanager
    def inline_scope(
        self,
        function: Any,
        parameter_bindings: dict[str, str],
        callee_globals: dict[str, Any],
        return_prefix: str,
        return_dtype: dtypes.typeclass | None = None,
        body: list[ast.stmt] | None = None,
        no_callbacks: str | None = None,
    ) -> Iterator[list[str]]:
        """
        Replaces the names and other state of the caller by those of an inlined function, until the context manager
        exits.

        :param function: The Python function, for the detection of recursion.
        :param parameter_bindings: The container of each parameter.
        :param callee_globals: The global variables of the function.
        :param return_prefix: The prefix for the names of return containers.
        :param return_dtype: The element type in the return type annotation, if any.
        :param body: The canonical body of the function.
        :param no_callbacks: The name of the function if it does not allow callbacks. The setting of the caller applies
            to the function as well.
        :yield: The names of the return containers. The list is filled while the body is lowered.
        """
        saved = (
            self.bindings,
            self.static_values,
            self.constant_values,
            self.globals,
            self.return_prefix,
            self.return_names,
            self.expression_sources,
            self.return_dtype,
            self.name_facts,
            self.caller_containers,
            self.no_callbacks,
        )
        self.inline_stack.append(function)
        self.no_callbacks = self.no_callbacks or no_callbacks
        self.caller_containers = frozenset(parameter_bindings.values())
        # The names of temporaries are only unique within a function
        self.expression_sources = {}
        self.bindings = {
            name: Binding(kind="container", container=container) for name, container in parameter_bindings.items()
        }
        self.static_values = {}
        self.constant_values = {}
        self.globals = callee_globals
        self.return_prefix = return_prefix
        self.return_names = []
        self.return_dtype = return_dtype
        self.name_facts = name_facts(body)
        try:
            yield self.return_names
        finally:
            self.inline_stack.pop()
            (
                self.bindings,
                self.static_values,
                self.constant_values,
                self.globals,
                self.return_prefix,
                self.return_names,
                self.expression_sources,
                self.return_dtype,
                self.name_facts,
                self.caller_containers,
                self.no_callbacks,
            ) = saved

    def unsupported(
        self, message: str, node: ast.AST | None = None, category: str | None = None
    ) -> UnsupportedFeatureError:
        """
        Creates an error for a feature that the frontend cannot lower, at a location in the current file.

        :param message: The error message.
        :param node: The AST node that caused the error.
        :param category: See :class:`~dace.frontend.python.nextgen.common.UnsupportedFeatureError`.
        :return: The error to raise.
        """
        return UnsupportedFeatureError(message, self.filename, node, category)

    def resolve(self, source_name: str) -> Binding | None:
        """Look up the current binding of a source-level name."""
        return self.bindings.get(source_name)

    def member_access_of(self, source_name: str, member: str) -> tuple[str, data.Data] | None:
        """
        Resolves the member of a structure (``source_name.member``).

        :return: A tuple of the dotted path and the descriptor of the member, or None if it does not exist. The
            descriptor is the same object for every access.
        """
        binding = self.bindings.get(source_name)
        if binding is None or binding.kind != "container":
            return None
        # The container can be a dotted path, which ``NestedDict.get`` does not support
        if binding.container not in self.containers:
            return None
        base_descriptor = self.containers[binding.container]
        path = structure_support.structure_member_path(binding.container, member)
        cached = self._member_descriptors.get(path)
        if cached is not None:
            return path, cached
        resolved = structure_support.resolve_member_access(binding.container, base_descriptor, member)
        if resolved is None:
            return None
        self._member_descriptors[path] = resolved.descriptor
        return resolved.data_name, resolved.descriptor

    def container_of(self, source_name: str, node: ast.AST | None = None) -> str:
        """
        Returns the name of the container that a name refers to.

        :raises FrontendError: If the name does not refer to a container.
        """
        binding = self.bindings.get(source_name)
        if binding is None or binding.kind != "container" or binding.container not in self.containers:
            raise FrontendError(f'Name "{source_name}" is not bound to a data container', self.filename, node)
        return binding.container

    def __setattr__(self, name: str, value: Any) -> None:
        if name != "revision":
            self.revision.number += 1
            if type(value) is dict and name != "globals":  # Functions share their globals
                value = ObservedDict(self.revision, value)
            elif type(value) is NestedDict:
                value = ObservedNestedDict(self.revision, value)
        super().__setattr__(name, value)

    def is_nonnegative(self, index: symbolic.SymbolicType, extent: symbolic.SymbolicType) -> bool | None:
        """
        Finds out the sign of an index into a dimension of an array at the current point of the program, from the ranges
        of the loops and maps around it and the sizes of arrays.

        :param index: The index.
        :param extent: The size of the dimension. Only the elements of an array that is not empty can be accessed.
        :return: True if the index is never negative, False if it is always negative, or None if this is not known.
        """
        index = symbolic.pystr_to_symbolic(index)
        extent = symbolic.pystr_to_symbolic(extent)
        values = {}
        for name in symbolic.symlist(index):
            binding = self.resolve(name)
            if binding is None or (binding.kind == "symbol" and binding.symbol == name):
                continue
            # A variable of the program, which can have the same name as the symbol of a loop that it is defined in
            if binding.kind != "container":
                return None
            value = self.symbolic_scalar_values.get(binding.container)
            if value is None:
                # Conditions and assertions around this point may contain the sign of a scalar
                if not any(binding.container in symbolic.symlist(known) for known in self.nonnegative_expressions):
                    return None
                value = symbolic.pystr_to_symbolic(binding.container)
            values[name] = value
        index = symbolic.replace_symbols(index, symbolic.symbol_replacements(values))
        symbols = {name: self.symbols.get(name) for name in symbolic.symlist(index)}
        unsigned = {
            name
            for name, symbol in symbols.items()
            if isinstance(symbol, symbolic.symbol) and numpy.issubdtype(symbol.dtype.type, numpy.unsignedinteger)
        }
        facts = SignFacts(
            positive=frozenset([extent.name] if extent.is_Symbol else []),
            nonnegative=frozenset(self.size_symbols | unsigned),
        )
        # The loops around the access and the dimension have at least one element, e.g., N >= 3 in range(1, N - 1)
        nonempty = [high - low for low, high in self.active_symbols.values() if low is not None and high is not None]
        # TODO: Use the assumptions of the symbol repository once it exists (``N > 7`` means that ``N - 8`` is known to be
        # nonnegative). Symbols in expressions are not a reliable source, since SymPy caches ``N + 1`` across programs.
        # The index also depends on the names in the ranges of its iterators, which refer to the iterators around them
        names = set(_names_in(index))
        for name, bounds in reversed(self.active_symbols.items()):
            if name in names:
                names.update(*(_names_in(bound) for bound in bounds if bound is not None))
        # Nested conditions can contain the same expression
        known = dict.fromkeys(
            each for each in (extent - 1, *nonempty, *self.nonnegative_expressions) if names & _names_in(each)
        )
        return index_sign(index, tuple(self.active_symbols.items()), tuple(known), facts)

    def defined_view(self, names: Collection[str] | None = None) -> dict[str, Any]:
        """
        Returns the meaning of names for the memlet parser: descriptors, symbols, and symbolic values. Members of
        structures have dotted names (``structure.member``).

        :param names: The names that the parsed expression contains, or None for all names of the program.
        """

        def selected(definitions: dict[str, Any]) -> Iterable[tuple[str, Any]]:
            if names is None:
                return definitions.items()
            return [(name, definitions[name]) for name in names if name in definitions]

        result: dict[str, Any] = {}
        for source_name, binding in selected(self.bindings):
            if binding.kind == "container" and binding.container in self.containers:
                descriptor = self.containers[binding.container]
                result[source_name] = descriptor
                members = structure_support.descriptor_members(descriptor)
                if members:
                    for member_name in members:
                        member = self.member_access_of(source_name, member_name)
                        if member is not None:
                            result[f"{source_name}.{member_name}"] = member[1]
        # Names with a compile-time symbolic value (see ``rules.assign._bind_index_symbol``) become the expression
        # itself
        result.update(
            {
                source_name: value
                for source_name, value in selected(self.constant_values)
                if (source_name not in self.bindings or self.bindings[source_name].kind == "constant")
                and (symbolic.issymbolic(value) or isinstance(value, numbers.Integral))
            }
        )
        result.update({name: value for name, value in selected(self.symbols) if name not in self.bindings})
        result.update({name: self.symbol_of(name) for name, each in selected(self.bindings) if each.kind == "symbol"})
        return result
