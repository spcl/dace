# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
State of a program during lowering: its containers, symbols and constants, and what each name refers to.

The containers, symbols and constants become part of the resulting schedule tree, without copies of the descriptors.
"""

import ast
import builtins
import itertools
import numbers
from collections.abc import Collection, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from typing import Any

import numpy
import sympy

from dace import data, dtypes, symbolic
from dace.frontend.python import astutils
from dace.frontend.python.common import CPP_KEYWORDS, SDFGClosure, containers_of_keywords
from dace.frontend.python.nextgen import provenance
from dace.frontend.python.nextgen.canonical.name_flow import DefinitionSummary, name_flow, summarize_definitions
from dace.frontend.python.nextgen.common import UnsupportedFeatureError
from dace.frontend.python.nextgen.lowering.parse_cache import CalleeParseCache
from dace.frontend.python.nextgen.semantics import structures as structure_support
from dace.frontend.python.nextgen.semantics.aliases import AliasRegistry, Reuse
from dace.frontend.python.nextgen.semantics.callback_graphs import parse_function_argument
from dace.frontend.python.nextgen.semantics.list_ownership import OwnershipAnalysis, SequenceAnalysis
from dace.frontend.python.nextgen.semantics.liveness import LiveNames, annotate_liveness
from dace.frontend.python.nextgen.semantics.replacement_results import ReplacementResults
from dace.frontend.python.nextgen.semantics.return_form import ReturnForm
from dace.frontend.python.nextgen.semantics.revisions import Observed, ObservedDict, Revision
from dace.frontend.python.nextgen.semantics.values import StaticSequence
from dace.sdfg.analysis.intervals import Bounds, Ranges, SignFacts, proven_nonnegative
from dace.sdfg.sdfg import NestedDict


@dataclass
class BindingSnapshot:
    """
    The meaning of all names at one point of the program, which can be restored for another path that starts there. To
    discard what was lowered, use a :class:`~dace.frontend.python.nextgen.lowering.registry.Transaction` instead.
    Relations between containers are not included, as those of one path still hold after the paths merge (see
    :mod:`~dace.frontend.python.nextgen.semantics.aliases`).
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
    :param declared: Whether an annotation with a type of DaCe (``b: dace.float64``) declares the type. Later assignments
        convert their values to this type instead of changing it.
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


def name_facts(body: list[ast.stmt] | None, parameters: Mapping[str, bool] | None = None) -> NameFacts:
    """
    Computes the facts about the names of a function from a summary of all of their definitions.

    :param body: The canonical statements, or None if the function has no statements that define names.
    :param parameters: Whether each parameter of the function is a Python number when the function is called.
    """
    parameters = parameters or {}
    if body is None:
        return NameFacts(python_numbers=frozenset(name for name, is_number in parameters.items() if is_number))
    summary = summarize_definitions(body)
    data_sourced = {
        name
        for name, definitions in summary.definitions.items()
        if any(isinstance(definition.value, ast.Subscript) for definition in definitions)
    }
    return NameFacts(
        frozenset(summary.definitions),
        frozenset(data_sourced),
        frozenset(_python_number_names(summary, parameters)),
        frozenset(name for name, each in summary.definitions.items() if len(each) > 1 or each[0].value is None),
        frozenset(_foldable_names(summary)),
        {name: annotations[0] for name, annotations in summary.annotations.items()},
        {name: summary.reads.get(name, []) for name in summary.definitions},
    )


#: Functions that always return a Python number
_NUMBER_FUNCTIONS = frozenset({"int", "float", "bool", "complex", "len"})


def _python_number_names(summary: DefinitionSummary, parameters: Mapping[str, bool]) -> set[str]:
    """
    The names whose values are all Python numbers (see :class:`NameFacts`).

    :param parameters: Whether each parameter is a Python number when the function is called.
    """
    values = {
        name: [ast.Constant(0) if each.is_counter else each.value for each in definitions if not each.is_none]
        for name, definitions in summary.definitions.items()
    }
    result = {name for name, assigned in values.items() if assigned and None not in assigned}
    for name, is_number_argument in parameters.items():
        if not is_number_argument:
            result.discard(name)
        elif name not in values:
            result.add(name)

    def is_number(value: ast.expr) -> bool:
        if isinstance(value, ast.Constant):
            return type(value.value) in (bool, int, float, complex)
        if isinstance(value, ast.Name):
            return value.id in result
        if isinstance(value, ast.UnaryOp):
            return isinstance(value.op, ast.Not) or is_number(value.operand)
        if isinstance(value, ast.Compare):
            return is_number(value.left) and all(map(is_number, value.comparators))
        if isinstance(value, ast.BoolOp):
            return all(map(is_number, value.values))
        if isinstance(value, ast.Call):
            return isinstance(value.func, ast.Name) and value.func.id in _NUMBER_FUNCTIONS
        if isinstance(value, ast.Subscript):
            return isinstance(value.value, ast.Attribute) and value.value.attr == "shape"
        return isinstance(value, ast.BinOp) and is_number(value.left) and is_number(value.right)

    while others := {name for name in result if not all(map(is_number, values.get(name, ())))}:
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
        if any(_is_proven(expression - each, dict(ranges), facts) for each in sums):
            return result
    return None


def _is_proven(expression: sympy.Expr, ranges: Ranges, facts: SignFacts) -> bool:
    """Whether an expression is never negative. ``N - Min(i, N)`` is not negative because ``N - N`` is not."""
    if proven_nonnegative(expression, ranges, facts):
        return True
    extremum = next(iter(expression.atoms(sympy.Min, sympy.Max)), None)
    factor = expression.expand().coeff(extremum) if extremum is not None else None
    if factor is None or not factor.is_number or factor == 0:
        return False
    results = (_is_proven(expression.expand().subs(extremum, argument), ranges, facts) for argument in extremum.args)
    # The expression is at least the smallest or the largest result
    return all(results) if isinstance(extremum, sympy.Min) == (factor > 0) else any(results)


def _reads_name(sequence: StaticSequence, name: str) -> bool:
    """Whether an element of a compile-time sequence refers to a name."""
    return any(isinstance(element, ast.AST) and name in name_flow(element).reads for element in sequence.elements)


class ProgramContext(Observed):
    """
    State that all lowering rules share. The schedule tree receives the containers, symbols and constants of this
    object.
    """

    #: Generated names stay unique if the code that uses them is discarded, as caches can contain them
    _unrecorded = frozenset({"parse_cache", "_name_counter", "_signs", "_signs_revision"})
    _shared = frozenset({"globals"})  # Functions share their globals

    def __init__(
        self,
        name: str,
        filename: str,
        argtypes: dict[str, data.Data],
        global_vars: dict[str, Any],
        constants: dict[str, tuple[data.Data, Any]],
        symbolic_arguments: Collection[str] = (),
    ):
        #: Records when an attribute is set or a container in one changes. Results of analyses are valid until then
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
        #: Powers in the sizes of the arrays that the caller passes, which are integers
        self.size_powers = {power for size in self.nonnegative_expressions for power in size.atoms(sympy.Pow)}
        self.nonnegative_expressions += [each.exp for each in self.size_powers if not each.exp.is_number]
        #: Powers that are floating-point numbers because a symbol has no assumptions, as the source code and the symbol
        self.powers_without_assumptions: dict[tuple[str, int, str], str] = {}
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

        #: The types of containers with Python objects, as far as they are known: a class, or a type hint.
        self.object_types: dict[str, Any] = {}

        #: Arrays with the contents of Python lists, whose elements are Python numbers.
        self.number_lists: set[str] = set()

        #: Whether all values that the program assigned to a scalar so far are NumPy scalars in Python (see
        #: :mod:`~dace.frontend.python.nextgen.lowering.mechanisms.numpy_scalars`).
        self.numpy_scalars: dict[str, bool] = {}

        #: The meaning of each name in the program.
        self.bindings: dict[str, Binding] = {}

        #: The containers that can refer to the same memory
        self.aliases = AliasRegistry(self.revision)

        #: The names whose value the current function can still use
        self.live_names = LiveNames(revision=self.revision)

        #: Values of names with a 'static' binding.
        self.static_values: dict[str, StaticSequence] = {}

        #: Finds out which lists must exist in the interpreter, and when sequences must copy their elements. See
        #: :meth:`analyze_sequences`
        self.sequences = SequenceAnalysis([], global_vars.get, (), (), OwnershipAnalysis())
        #: The effects of called functions on lists
        self.ownership_analysis = OwnershipAnalysis()

        #: Values of names with a 'constant' binding, which can be any Python object (e.g., an enumeration class).
        self.constant_values: dict[str, Any] = {}

        #: The expression that each temporary of the current function replaces (see
        #: :mod:`dace.frontend.python.nextgen.provenance`). Use :meth:`describe_expression` to read it.
        self.expression_sources: dict[str, ast.AST] = {}

        #: Names of generated return containers, in return-value order.
        self.return_names: list[str] = []
        #: What all ``return`` statements of the current function have in common
        self.return_form = ReturnForm(self.revision)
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
        #: The return type hint of the current function (:class:`~dace.frontend.python.return_hints.ReturnHint`), if any
        self.return_hint: Any | None = None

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
        self.replacement_results.handles = ObservedDict(self.revision)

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
        #: The results of :meth:`_sign` since the last change of this context, which is ``_signs_revision``
        self._signs: dict[tuple[sympy.Expr, sympy.Expr], bool | None] = {}
        self._signs_revision = -1
        self._map_label_counters: dict[str, int] = {}

        #: The containers of the arguments that have another name (see :func:`containers_of_keywords`)
        self.argument_containers = containers_of_keywords(argtypes)

        for argument_name, descriptor in argtypes.items():
            if argument_name in symbolic_arguments:
                self.bind_symbol(argument_name, descriptor.dtype, self.argument_containers.get(argument_name))
                continue
            container = self.argument_containers.get(argument_name, argument_name)
            self.containers[container] = descriptor
            self.bindings[argument_name] = Binding(kind="container", container=container)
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
        names = {container: name for name, container in self.argument_containers.items()}
        return frozenset(
            names.get(container, container)
            for container, descriptor in self.containers.items()
            if isinstance(descriptor, data.Scalar)
            and not descriptor.transient
            and descriptor.dtype in dtypes.INTEGER_TYPES
            and descriptor.dtype not in (dtypes.bool, dtypes.bool_)
            and self.bindings.get(names.get(container, container)) == Binding(kind="container", container=container)
            and names.get(container, container) not in self.assigned_source_names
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
        is_reserved = transient and actual_name in CPP_KEYWORDS  # See ``containers_of_keywords`` for arguments
        if actual_name in self.containers or actual_name in self.symbols or is_reserved:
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
        existing = self.bindings.get(source_name)
        if existing is not None and _reads_name(value, source_name):
            # The elements refer to the previous value of the name (``x = [x, x]``)
            previous = self.fresh_name(f"__previous_{source_name}")
            self.bindings[previous] = existing
            for values in (self.static_values, self.constant_values):
                if source_name in values:
                    values[previous] = values[source_name]
            rename = astutils.ASTFindReplace({source_name: ast.Name(previous, ast.Load())})
            elements = [
                rename.visit(astutils.copy_tree(each)) if isinstance(each, ast.AST) else each for each in value.elements
            ]
            value = StaticSequence(elements, value.kind)
        if self._refers_to(value, source_name):  # Through the elements of another sequence
            raise self.unsupported(
                f'The new value of "{source_name}" contains its previous value', None, "static-sequence"
            )
        version = existing.version + 1 if existing is not None else 0
        self.bindings[source_name] = Binding(kind="static", version=version)
        self.static_values[source_name] = value

    def _refers_to(self, sequence: StaticSequence, name: str) -> bool:
        """Whether an element of a sequence reads a name, directly or through the elements of other sequences."""
        pending, visited = [each for each in sequence.elements if isinstance(each, ast.AST)], set()
        while pending:
            for node in ast.walk(pending.pop()):
                if not isinstance(node, ast.Name) or node.id in visited:
                    continue
                if node.id == name:
                    return True
                visited.add(node.id)
                nested = self.static_value_of(node.id)
                if nested is not None:
                    pending.extend(each for each in nested.elements if isinstance(each, ast.AST))
        return False

    def bind_constant(self, source_name: str, value: Any) -> None:
        """Makes a name refer to a compile-time Python value, without a container."""
        existing = self.bindings.get(source_name)
        version = existing.version + 1 if existing is not None else 0
        self.bindings[source_name] = Binding(kind="constant", version=version)
        self.constant_values[source_name] = value

    def analyze_sequences(self, body: list[ast.stmt]) -> None:
        """
        Prepares :attr:`sequences` for the current function. The bindings must be those at its start.

        :param body: The canonical body of the function.
        """
        objects = {
            name
            for name, binding in self.bindings.items()
            if binding.kind == "container" and isinstance(self.containers[binding.container].dtype, dtypes.pyobject)
        }
        scopes = (self.callback_callables, self.globals, vars(builtins))

        def value_outside(name: str) -> Any:
            return next((scope[name] for scope in scopes if name in scope), None)

        self.sequences = SequenceAnalysis(
            body, value_outside, self.bindings.keys() - objects, objects, self.ownership_analysis
        )

    def is_visible_to_caller(self, source_name: str) -> bool:
        """Whether a name refers to an array that the caller of the program or of an inlined function can access."""
        container = self.bindings[source_name].container
        return not self.containers[container].transient or container in self.caller_containers

    def is_shared_array(self, source_name: str) -> bool:
        """
        Whether a name refers to an array that is visible outside of the program, or that another name refers to as a
        whole, so that a change of the shape of the array would have to affect them as well. See :meth:`is_captured` for
        changes of the contents.
        """
        container = self.bindings[source_name].container
        descriptor = self.containers[container]
        if isinstance(descriptor, data.Scalar):
            return False
        if not descriptor.transient:
            return True
        return any(name != source_name and binding.container == container for name, binding in self.bindings.items())

    def is_captured(self, source_name: str, used: Collection[str] = (), ignore_received: bool = False) -> bool:
        """
        Whether anything other than a name can reach the memory of its array: the caller, a name that is used later (also
        through a view, a reference, or a sequence), or an object in Python. Assigning a new value to the name must not
        overwrite such an array.

        :param source_name: The name.
        :param used: Names that the current statement uses after or while it assigns the name.
        :param ignore_received: Whether to assume that no function in Python keeps the array that it received.
        """
        container = self.bindings[source_name].container
        if isinstance(self.containers[container], data.Scalar):
            return False
        if not self.owns_private_memory(container) or container in self.aliases.pinned:
            return True
        if container in self.aliases.received and not ignore_received:
            return True
        # The name of the same container has always counted as a use, even if nothing reads it
        if any(name != source_name and binding.container == container for name, binding in self.bindings.items()):
            return True
        live = self.live_names.current()
        return self.is_reachable(
            container, source_name, self.current_names(), live.union(used) if live is not None else None
        )

    def receivers_capturing(self, source_name: str, used: Collection[str] = ()) -> tuple[Any, ...]:
        """
        The calls that may keep the array of a name, if they are the only reason why :meth:`is_captured` returns True.
        """
        container = self.bindings[source_name].container
        if container not in self.aliases.received:
            return ()
        if self.is_captured(source_name, used, ignore_received=True):
            return ()
        return self.aliases.receivers.get(container, ())

    def can_be_set(self, container: str) -> bool:
        """
        Whether a container is a reference that later statements can set, so that it refers to another array. The other
        references are values: they refer to the array of one of several branches.
        """
        if not isinstance(self.containers[container], data.Reference):
            return False
        if not self.containers[container].transient or container in self.caller_containers:
            return True
        bindings = [binding for binding in self.bindings.values() if binding.container == container]
        return not bindings or any(binding.declared or binding.loop_carried for binding in bindings)

    def record_reuse(self, source_name: str, container: str, live: frozenset[str] | None) -> None:
        """
        Records that an assignment to a name overwrites the array of its previous value.

        :param live: The names that are live after the assignment, or None if they are not known.
        """
        self.aliases.reuses.append(Reuse(source_name, container, len(self.inline_stack), live))

    def owns_private_memory(self, container: str) -> bool:
        """Whether a container is an array of the current function, as opposed to a part of another array."""
        descriptor = self.containers[container]
        if not descriptor.transient or isinstance(descriptor, (data.View, data.Reference)):
            return False
        if not self.aliases.owns_memory(container) or container in self.aliases.escaped:
            return False
        return not any(container in self.aliases.roots(each) for each in self.caller_containers)

    def current_names(self) -> BindingSnapshot:
        """The current meaning of names, which changes with the context as opposed to :meth:`snapshot`."""
        return BindingSnapshot(self.bindings, self.static_values, self.constant_values)

    def is_reachable(
        self, container: str, source_name: str, names: BindingSnapshot, live: frozenset[str] | None
    ) -> bool:
        """
        Whether a live name can reach the memory of a container.

        :param container: The container.
        :param source_name: A name that does not count.
        :param names: The meaning of the names.
        :param live: The names that are live, or None if all of them are.
        """
        for name in names.bindings:
            if name == source_name or not self.live_names.contains(name, live):
                continue
            if any(self.aliases.may_alias(each, container) for each in self._containers_of(name, names)):
                return True
        return False

    def containers_of(self, name: str) -> set[str]:
        """The containers that a name refers to at this point, including those of the elements of a sequence."""
        return self._containers_of(name, self.current_names())

    def _containers_of(self, name: str, names: BindingSnapshot) -> set[str]:
        """The containers that a name refers to, including those of the elements of a sequence."""
        result: set[str] = set()
        visited: set[str] = set()
        remaining = [name]
        while remaining:
            current = remaining.pop()
            binding = names.bindings.get(current)
            if binding is None or current in visited:
                continue
            visited.add(current)
            if binding.kind == "container":
                result.add(binding.container)
            elif binding.kind == "static" and current in names.static_values:
                for element in names.static_values[current].elements:
                    if not isinstance(element, ast.Constant):
                        remaining += [node.id for node in ast.walk(element) if isinstance(node, ast.Name)]
        return result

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

    def record_python_number(self, name: str) -> None:
        """Records that a name that lowering created refers to a Python number (see :class:`NameFacts`)."""
        facts = self.name_facts
        self.name_facts = replace(facts, python_numbers=facts.python_numbers | {name})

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
        return_hint: Any | None = None,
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
        :param return_hint: The return type annotation, whose shapes refer to symbols of the caller.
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
            self.return_form,
            self.expression_sources,
            self.return_dtype,
            self.return_hint,
            self.name_facts,
            self.sequences,
            self.caller_containers,
            self.no_callbacks,
            self.live_names,
        )
        self.inline_stack.append(function)
        numbers = {
            binding.container for name, binding in self.bindings.items() if name in self.name_facts.python_numbers
        }
        parameters = {name: container in numbers for name, container in parameter_bindings.items()}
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
        self.return_form = ReturnForm(self.revision)
        self.return_dtype = return_dtype
        self.return_hint = return_hint
        self.name_facts = name_facts(body, parameters)
        self.live_names = LiveNames(annotate_liveness(body) if body is not None else None, self.revision)
        self.analyze_sequences(body or [])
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
                self.return_form,
                self.expression_sources,
                self.return_dtype,
                self.return_hint,
                self.name_facts,
                self.sequences,
                self.caller_containers,
                self.no_callbacks,
                self.live_names,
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

        :raises UnsupportedFeatureError: If the name does not refer to a container.
        """
        binding = self.bindings.get(source_name)
        if binding is None or binding.kind != "container" or binding.container not in self.containers:
            raise self.unsupported(f'Name "{source_name}" is not bound to a data container', node, "undefined-name")
        return binding.container

    def is_nonnegative(self, index: symbolic.SymbolicType, extent: symbolic.SymbolicType) -> bool | None:
        """
        Finds out the sign of an index into a dimension of an array at the current point of the program, from the ranges
        of the loops and maps around it and the sizes of arrays.

        :param index: The index.
        :param extent: The size of the dimension. Only the elements of an array that is not empty can be accessed.
        :return: True if the index is never negative, False if it is always negative, or None if this is not known.
        """
        position = self._position(index)
        return None if position is None else self._sign(position, symbolic.pystr_to_symbolic(extent))

    def is_in_range(
        self, bound: symbolic.SymbolicType, extent: symbolic.SymbolicType
    ) -> tuple[bool | None, bool | None]:
        """
        Finds out whether the bound of a slice is in a dimension, whose size is a valid bound.

        :param bound: The bound, which does not count from the end anymore.
        :param extent: The size of the dimension.
        :return: Whether the bound is not before the start, and not after the end (see :meth:`is_nonnegative`).
        """
        position, extent = self._position(bound), symbolic.pystr_to_symbolic(extent)
        if position is None:
            return None, None
        return self._sign(position, extent), self._sign(extent - position, extent)

    def assume_in_range(self, bound: symbolic.SymbolicType, extent: symbolic.SymbolicType) -> None:
        """Adds that a bound is in a dimension, as the program checks this before the following statements."""
        position = self._position(bound)
        if position is not None:
            difference = symbolic.pystr_to_symbolic(extent) - position
            self.nonnegative_expressions = [*self.nonnegative_expressions, position, difference]

    def _position(self, index: symbolic.SymbolicType) -> sympy.Expr | None:
        """Replaces the names of the program in an index by symbols, or returns None if nothing is known about one."""
        index = symbolic.pystr_to_symbolic(index)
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
        return symbolic.replace_symbols(index, symbolic.symbol_replacements(values))

    def _sign(self, index: sympy.Expr, extent: sympy.Expr) -> bool | None:
        """
        Finds out the sign of an expression of symbols. See :meth:`is_nonnegative`. Lowering a statement asks for the
        signs of the same indices and bounds several times, so that the results are kept until this context changes.
        """
        if isinstance(index, sympy.Integer):
            return bool(index >= 0)  # Nothing that is known about symbols changes the sign of a number
        revision = self.revision.number
        if revision != self._signs_revision:
            self._signs.clear()
            self._signs_revision = revision
        key = index, extent
        if key not in self._signs:
            self._signs[key] = self._sign_of_expression(index, extent)
        return self._signs[key]

    def _sign_of_expression(self, index: sympy.Expr, extent: sympy.Expr) -> bool | None:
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

    def integer_powers(self, expression: Any) -> Any:
        """
        Marks the powers of integers in a symbolic expression that are known to be integers (:class:`symbolic.ipow`).
        """
        if not isinstance(expression, sympy.Basic) or not expression.has(sympy.Pow):
            return expression

        def convert(base: sympy.Expr, exponent: sympy.Expr) -> sympy.Expr:
            power = base**exponent
            is_known = power.is_integer or power in self.size_powers or not (base.is_integer and exponent.is_integer)
            if is_known or exponent.is_number or self._sign(exponent, sympy.Integer(1)) is not True:
                return power
            return symbolic.ipow(base, exponent)

        return expression.replace(sympy.Pow, convert)

    def has_floating_power(self, expression: Any) -> bool:
        """Whether a result of :meth:`integer_powers` is a floating-point number because of a power."""
        if isinstance(expression, sympy.Pow) and not expression.exp.is_number:
            if not expression.is_integer and expression not in self.size_powers:
                return True
        # Functions, such as conversions, have their own type
        is_operation = isinstance(expression, (sympy.Add, sympy.Mul, sympy.Pow))
        return is_operation and any(self.has_floating_power(each) for each in expression.args)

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
