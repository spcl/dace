# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import ast
import collections.abc
import contextvars
import copy
import itertools
import operator
import symtable
import sys
import time
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from numbers import Number
from os import path
from typing import Any, Literal, NamedTuple

import numpy
import sympy
from ordered_set import OrderedSet

import dace
from dace import data, dtypes, subsets, symbolic, utils
from dace import sdfg as sd
from dace.config import Config
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python import astutils, nested_call, preprocessing, replacements
from dace.frontend.python.astutils import ExtNodeTransformer, ExtNodeVisitor, rname
from dace.frontend.python.common import (
    SDFGClosure,
    SDFGConvertible,
    StringLiteral,
    inverse_dict_lookup,
)
from dace.frontend.python.memlet_parser import MemletExpr, ParseMemlet, inner_eval_ast, parse_memlet
from dace.memlet import Memlet
from dace.properties import CodeBlock, LambdaProperty
from dace.sdfg import SDFG, SDFGState, dealias, nodes
from dace.sdfg.propagation import (
    align_memlet,
    propagate_memlet,
    propagate_memlets_map_scope,
    propagate_memlets_nested_sdfg,
    propagate_states,
    propagate_subset,
)
from dace.sdfg.replace import replace_datadesc_names
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    FunctionCallRegion,
    LoopRegion,
    NamedRegion,
    SymbolResolver,
)
from dace.sdfg.symbol_repo import is_narrower
from dace.sdfg.symbol_scopes import interstate_bound_names, scope_bound_names
from dace.sdfg.type_inference import infer_iteration_symbol_type
from dace.symbolic import inequal_extents, inequal_symbols, pystr_to_symbolic
from dace.utils import until

numpy_version = numpy.lib.NumpyVersion(numpy.__version__)

# The following line registers replacements in oprepo
import dace.frontend.python.replacements
from dace.frontend.python.memlet_parser import DaceSyntaxError
from dace.frontend.python.replacements.utils import broadcast_to, broadcast_together, extents_need_facts, sym_type

# Type hints
Size = int | dace.symbolic.symbol
ShapeTuple = tuple[Size]
ShapeList = list[Size]
Shape = ShapeTuple | ShapeList


def names_a_symbol(name: str) -> bool:
    """Whether a symbol may be called ``name``: in an expression the parser reads ``exp`` or ``len`` as a function, and
    tasklet code calls ``dace.<dtype>``."""
    if name == "dace":
        return False
    try:
        symbolic.pystr_to_symbolic(f"{name} + 1")
    except TypeError:  # arithmetic on a function or a class
        return False
    return True


class DependencyType(NamedTuple):
    """
    Represents a dependency in the SDFG, including the control flow block,
    the memlet or tasklet involved, and the inner dimension indices, if differ from the outer indices on the memlet.
    """

    block: ControlFlowBlock
    memlet: Memlet | nodes.Tasklet
    inner_indices: tuple[int, ...]


_simple_ast_nodes = (ast.Constant, ast.Name)

Index = type(None)
ExtSlice = type(None)

if sys.version_info < (3, 12):
    TypeAlias = type(None)
else:
    TypeAlias = ast.TypeAlias

#: How many nested ``@dace.program`` calls enclose the program being parsed (0 for a top-level parse).
NESTED_PROGRAM_CALLS: contextvars.ContextVar[int] = contextvars.ContextVar("dace_nested_program_calls", default=0)


def deferrable_extents(target: Any, source: Any) -> bool:
    """Whether an assignment may assume two extents equal until a call site binds their symbols."""
    return all(isinstance(e, sympy.Basic) and bool(e.free_symbols) for e in (target, source))


def defer_extent_equalities(sdfg: SDFG, pairs: list[tuple[Any, Any]]) -> None:
    """Records ``(target, source)`` extents an assignment took as equal without proof."""
    sdfg.deferred_extent_equalities = [*getattr(sdfg, "deferred_extent_equalities", []), *pairs]


def pop_extent_equalities(sdfg: SDFG) -> list[tuple[tuple[Any, Any], SDFG]]:
    """Removes and returns every deferred extent equality of ``sdfg`` and the SDFGs nested in it, each
    with the SDFG that deferred it."""
    return [
        (pair, sd) for sd in sdfg.all_sdfgs_recursive() for pair in sd.__dict__.pop("deferred_extent_equalities", [])
    ]


def spell_extent_as_source(sdfg: SDFG, target: Any, source: Any, mapping: dict[str, Any]) -> None:
    """Spells the bare extent symbol ``target`` as the ``source`` extent it was taken equal to, inside the
    SDFG that deferred the equality.

    A caller takes the equality up (proves it, or defers it further), so from here on it holds; without
    the re-spelling the callee's own copy still reads ``source -> target`` volumes it cannot relate, and
    validating the callee on its own -- a nested SDFG that simplification does not inline -- refuses
    it. The symbol leaves the callee's mapping (``mapping`` for the callee itself, the enclosing
    NestedSDFG node's for an SDFG nested in it), since the callee no longer reads it.
    """
    name = str(target)
    if not isinstance(target, sympy.Symbol) or name not in sdfg.symbols or name in sdfg.arrays:
        return
    # ``replace_dict`` looks the key up by name; a typed ``target`` hashes apart from that lookup.
    sdfg.replace_dict({name: str(source)}, symrepl={pystr_to_symbolic(name): source})
    if name in sdfg.symbols:  # replacing a declared name with an expression may already have dropped it
        sdfg.symbol_repo.remove(name)
    parent = sdfg.parent_nsdfg_node
    owner = parent.symbol_mapping if parent is not None else mapping
    owner.pop(name, None)


def storing_subscript(target: ast.Subscript) -> ast.Subscript:
    """The subscript of a store target whose ``value`` is the container the store writes.

    A chain of plain indices (``a[i][j] = v``) writes ``a`` itself: the innermost subscript. A sliced inner subscript
    (``a[:, :n][k] = v``) is a view of ``a``, and the store writes THROUGH it: the subscript right outside it, whose
    value is that view. Taking the innermost one there dropped the slice and wrote ``a[k]`` whole."""
    subscript = target
    while isinstance(subscript.value, ast.Subscript):
        if any(isinstance(n, ast.Slice) for n in ast.walk(subscript.value.slice)):
            return subscript
        subscript = subscript.value
    return subscript


def bound_names(target: ast.AST) -> set[str]:
    """The names an assignment target writes: ``a[i:n] = ...`` writes ``a``, never the ``i`` or ``n`` it is indexed by."""
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        return set().union(*(bound_names(element) for element in target.elts))
    if isinstance(target, (ast.Starred, ast.Subscript, ast.Attribute)):
        return bound_names(target.value)
    return set()


def extent_mismatch(pairs: list[tuple[Any, Any]]) -> str:
    targets, sources = (", ".join(str(p[i]) for p in pairs) for i in (0, 1))
    return f"could not broadcast input array from extents [{sources}] into extents [{targets}]"


def asserted_relations(test: ast.expr) -> list[symbolic.Relation] | None:
    """The symbol relations an ``assert`` states: comparisons joined by ``and``, ``a % b == 0`` read as ``b`` divides
    ``a``; ``None`` for any other test."""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        parts = [asserted_relations(value) for value in test.values]
        return None if any(part is None for part in parts) else [r for part in parts for r in part]
    try:
        condition = pystr_to_symbolic(astutils.unparse(test))
    except (TypeError, SyntaxError, sympy.SympifyError):
        return None
    found = []
    # Any modulo is zero exactly when the divisor divides: C's (a bare ``%`` parses to ``CMod``) and the floored one
    modulo = (sympy.Mod, symbolic.CMod, symbolic.py_mod)
    for part in condition.args if isinstance(condition, sympy.And) else (condition,):
        if isinstance(part, sympy.Eq) and isinstance(part.lhs, modulo) and part.rhs == 0:
            relation = symbolic.Relation(symbolic.RelationKind.DIVIDES, part.lhs.args[1], part.lhs.args[0])
        else:
            relation = symbolic.comparison_relation(part)
        if relation is None and isinstance(part, (sympy.Eq, sympy.Ne)):
            kind = symbolic.RelationKind.EQ if isinstance(part, sympy.Eq) else symbolic.RelationKind.NE
            relation = symbolic.Relation(kind, part.lhs, part.rhs)
        if relation is None:
            return None
        found.append(relation)
    return found


def lift_premises(pv: "ProgramVisitor", sdfg: SDFG, mapping: dict[str, Any]) -> None:
    """The premises of the callee ``sdfg``, over the caller's symbols through ``mapping``, become the caller's: the call
    is valid only where they hold (a reshape of ``C`` into ``(2, C // 2)`` needs 2 | C, an array of extent ``H - K + 1``
    needs K <= H), and Python checks them when it calls the program. Only for a call the caller always makes, over
    symbols it never reassigns. Validation refuses the others unless the caller proves them."""
    # shortcut: a call under a branch or in a loop body may never run, so its relations stay the callee's own
    region = pv.cfg_target
    while region is not pv.sdfg:
        if isinstance(region, (LoopRegion, ConditionalBlock)):
            return
        region = region.parent_graph
    stable = pv.sdfg.symbols.keys() - interstate_bound_names(pv.sdfg)
    values = {name: symbolic.provable_expression(value) for name, value in mapping.items()}
    for relation in sdfg.symbol_repo.declared_relations():
        if any(name in values and values[name] is None for name in symbolic.relation_names(relation)):
            continue
        lifted = relation.replaced(values)
        names = symbolic.relation_names(lifted)
        if names and names <= stable and not symbolic.holds(lifted, pv.sdfg.facts()):
            pv.sdfg.add_symbol_relation(lifted)


def check_extent_equalities(pv: "ProgramVisitor", node: ast.Call, sdfg: SDFG, mapping: dict[str, Any]) -> None:
    """Proves the extent equalities the callee ``sdfg`` deferred, under this call's symbol ``mapping``.
    What the caller still cannot prove is deferred to its own caller, or refused at the top level."""
    unproven = []
    for pair, origin in pop_extent_equalities(sdfg):
        bound = [
            e.subs({s: pystr_to_symbolic(str(mapping[s.name])) for s in e.free_symbols if s.name in mapping})
            for e in pair
        ]
        if inequal_symbols(*bound, pv.facts()):
            unproven.append(tuple(bound))
        # Unproven here means proven by an enclosing caller or refused below; either way it is taken.
        spell_extent_as_source(origin, *pair, mapping if origin is sdfg else {})
    if not unproven:
        return
    if NESTED_PROGRAM_CALLS.get() > 0 and all(deferrable_extents(*pair) for pair in unproven):
        defer_extent_equalities(pv.sdfg, unproven)
        return
    raise DaceSyntaxError(pv, node, extent_mismatch(unproven))


class SkipCall(Exception):
    """Exception used to skip calls to functions that cannot be parsed."""

    pass


# Array names that sympy and other python dependencies cannot accept
#: Names no container may take: sympy's clashing names, and every function DaCe's symbolic expressions and
#: tasklets call by bare name -- a container ``max`` shadows the ``max(...)`` the generated code calls.
FORBIDDEN_ARRAY_NAMES = (
    set(symbolic._sympy_clash.keys())
    | {name for name, value in vars(symbolic).items() if isinstance(value, type) and issubclass(value, sympy.Function)}
    | {
        "Abs",
        "Max",
        "Min",
        "Mod",
        "abs",
        "ceil",
        "cos",
        "exp",
        "floor",
        "log",
        "max",
        "min",
        "pow",
        "round",
        "sign",
        "sin",
        "sqrt",
        "tan",
    }
)

augassign_ops = {
    "Add": "+",
    "Sub": "-",
    "Mult": "*",
    "Div": "/",
    "FloorDiv": "//",
    "Mod": "%",
    "Pow": "**",
    "LShift": "<<",
    "RShift": ">>",
    "BitOr": "|",
    "BitXor": "^",
    "BitAnd": "&",
}


def binop_expr(left: str, op: str, right: str) -> str:
    """``left <op> right`` as tasklet code; Python's ``%`` is ``PyMod``, since a bare ``%`` in an SDFG is C's."""
    return f"PyMod({left}, {right})" if op == "%" else f"{left} {op} {right}"


# Augmented bitwise operators, by their emitted symbol. The augassign path builds its tasklet code
# directly instead of going through the operator replacements, so it has to ask for the result type
# itself to reject the operand combinations numpy rejects.
bitwise_augassign_ops = {"<<": "LShift", ">>": "RShift", "|": "BitOr", "^": "BitXor", "&": "BitAnd"}

#: Calls whose first positional argument (or ``shape=``) is an array SHAPE rather than data, so the
#: arithmetic in it stays symbolic instead of being evaluated into a scalar transient. The
#: ``*_like`` and ``*_scalar`` variants are absent on purpose: they take an array or no shape at all.
SHAPE_ARGUMENT_FUNCTIONS = frozenset(
    {
        "numpy.empty",
        "numpy.zeros",
        "numpy.ones",
        "numpy.full",
        "numpy.ndarray",
        "dace.define_local",
        "dace.ndarray",
    }
)

# Mappings for determining variable name based on operator
_UNOP_TO_NAME = {ast.UAdd: "pos", ast.USub: "neg", ast.Not: "not", ast.Invert: "inv"}
_BINOP_TO_NAME = {
    ast.Add: "plus",
    ast.Sub: "minus",
    ast.Mult: "times",
    ast.Div: "div",
    ast.FloorDiv: "floordiv",
    ast.Mod: "mod",
    ast.Pow: "pow",
    ast.LShift: "lshift",
    ast.RShift: "rshift",
    ast.BitOr: "bitor",
    ast.BitXor: "bitxor",
    ast.BitAnd: "bitand",
    ast.MatMult: "matmul",
}


class AddTransientMethods:
    """A management singleton for methods that add transient data to SDFGs."""

    _methods = {}

    @staticmethod
    def get(datatype):
        """Returns a method."""
        if datatype not in AddTransientMethods._methods:
            return None
        return AddTransientMethods._methods[datatype]


@dtypes.paramdec
def specifies_datatype(func: Callable[[Any, data.Data, Any], tuple[str, data.Data]], datatype=None):
    AddTransientMethods._methods[datatype] = func
    return func


@specifies_datatype(datatype=data.Scalar)
def _method(pv: "ProgramVisitor", sdfg: SDFG, sample_data: data.Scalar, dtype: dtypes.typeclass, default_name=None):
    name = pv.get_target_name(default=default_name)
    name, new_data = sdfg.add_scalar(name, dtype, transient=True, find_new_name=True)
    return name, new_data


@specifies_datatype(datatype=data.Array)
def _method(pv: "ProgramVisitor", sdfg: SDFG, sample_data: data.Array, dtype, default_name=None):
    name, new_data = sdfg.add_temp_transient_like(
        sample_data, dtype=dtype, name=pv.get_target_name(default=default_name)
    )
    return name, new_data


@specifies_datatype(datatype=data.View)
def _method(pv: "ProgramVisitor", sdfg: SDFG, sample_data: data.View, dtype, default_name=None):
    name, new_data = sdfg.add_transient(
        pv.get_target_name(default=default_name), sample_data.shape, dtype, find_new_name=True
    )
    return name, new_data


@specifies_datatype(datatype=data.Stream)
def _method(pv: "ProgramVisitor", sdfg: SDFG, sample_data: data.Stream, dtype, default_name=None):
    name = pv.get_target_name(default=default_name)
    name, new_data = sdfg.add_stream(
        name, dtype, buffer_size=sample_data.buffer_size, shape=sample_data.shape, transient=True, find_new_name=True
    )
    return name, new_data


def _add_transient_data(
    pv: "ProgramVisitor", sdfg: SDFG, sample_data: data.Data, dtype: dtypes.typeclass = None, default_name: str = None
):
    """Adds to the sdfg transient data of the same dtype, shape and other
    parameters as sample_data.

    :param default_name: Name to fall back on when the target-name heuristic finds none. Without
        it the descriptor gets an anonymous ``__tmp{N}``, which a nested scope's own counter
        mints again and then shadows.
    """
    func = AddTransientMethods.get(type(sample_data))
    if func is None:
        raise NotImplementedError
    if dtype is None:
        return func(pv, sdfg, sample_data, sample_data.dtype, default_name)
    else:
        return func(pv, sdfg, sample_data, dtype, default_name)


def _is_equivalent(first: data.Data, second: data.Data):
    if not first.is_equivalent(second):
        if any(
            not isinstance(d, data.Scalar) and not (isinstance(d, data.Array) and d.shape == (1,))
            for d in (first, second)
        ):
            return False
    return True


class _LambdaSource(str):
    """Lambda source for existing replacements, with the preprocessed AST for graph consumers."""

    def __new__(cls, node: ast.Lambda):
        obj = super().__new__(cls, astutils.unparse(node))
        obj.node = node
        return obj

    def __reduce__(self):
        return type(self), (self.node,)


def parse_dace_program(
    name: str,
    preprocessed_ast: ast.AST,
    argtypes: dict[str, data.Data],
    constants: dict[str, Any],
    closure: SDFGClosure,
    simplify: bool | None = None,
    save: bool = True,
    progress: bool | None = None,
) -> SDFG:
    """
    Parses a ``@dace.program`` function into an SDFG.

    :param src_ast: The AST of the Python program to parse.
    :param visitor: A ProgramVisitor object returned from
                    ``preprocess_dace_program``.
    :param closure: An object that contains the @dace.program closure.
    :param simplify: If True, simplification pass will be performed.
    :param save: If True, saves source mapping data for this SDFG.
    :param progress: If True, prints a progress bar of the parsing process.
                        If None (default), prints after 5 seconds of parsing.
                        If False, never prints progress.
    :return: A 2-tuple of SDFG and its reduced (used) closure.
    """
    # Progress bar handling (pre-parse)
    teardown_progress = False
    if progress is None and not Config.get_bool("progress"):
        progress = False
    if progress is None or progress is True:
        try:
            from tqdm import tqdm
        except (ImportError, ModuleNotFoundError):
            progress = False

        if progress is not False and ProgramVisitor.progress_bar is None:
            ctl = closure.call_tree_length()
            teardown_progress = True  # First parser should teardown progress bar
            ProgramVisitor.start_time = time.time()
            if progress is True:
                ProgramVisitor.progress_bar = tqdm(total=ctl, desc="Parsing Python program")
            else:
                ProgramVisitor.progress_bar = (0, ctl)  # Make a counter instead (tqdm cannot be enabled mid-progress)
    if (
        progress is None
        and isinstance(ProgramVisitor.progress_bar, tuple)
        and (time.time() - ProgramVisitor.start_time) >= 5
    ):
        initial, total = ProgramVisitor.progress_bar
        ProgramVisitor.progress_bar = tqdm(total=total, initial=initial, desc="Parsing Python program")
    # End of progress bar

    visitor = ProgramVisitor(
        name=name,
        filename=preprocessed_ast.filename,
        line_offset=preprocessed_ast.src_line,
        col_offset=0,
        global_vars=preprocessed_ast.program_globals,
        constants=constants,
        scope_arrays=argtypes,
        scope_vars={},
        closure=closure,
        simplify=simplify,
    )

    try:
        sdfg, _, _, _ = visitor.parse_program(preprocessed_ast.preprocessed_ast.body[0])
        sdfg.set_sourcecode(preprocessed_ast.src, "python")

        # Combine nested closures with the current one
        nested_closure_replacements: dict[str, str] = {}
        for name, (arr, _) in visitor.nested_closure_arrays.items():
            # Check if the same array is already passed as part of a nested closure
            if id(arr) in closure.array_mapping:
                existing_name = closure.array_mapping[id(arr)]
                if name != existing_name:
                    if existing_name not in closure.callbacks:
                        nested_closure_replacements[name] = existing_name
                    else:  # Callbacks should be mapped
                        sdfg.callback_mapping[name] = existing_name

        # Make safe replacements
        def repl_callback(repldict):
            for state in sdfg.states():
                for name, new_name in repldict.items():
                    state.replace(name, new_name)
            for name, new_name in repldict.items():
                sdfg.arrays[new_name] = sdfg.arrays[name]
                del sdfg.arrays[name]
                if name in sdfg.constants_prop:
                    sdfg.constants_prop[new_name] = sdfg.constants_prop[name]
                    del sdfg.constants_prop[name]

        symbolic.safe_replace(nested_closure_replacements, repl_callback, value_as_string=True)

        sdfg.debuginfo = dtypes.DebugInfo(
            visitor.src_line + 1,
            end_line=visitor.src_line + len(preprocessed_ast.src.split("\n")) - 1,
            filename=path.abspath(preprocessed_ast.filename),
        )

        # Progress bar handling (post-parse)
        if (
            progress is None
            and isinstance(ProgramVisitor.progress_bar, tuple)
            and (time.time() - ProgramVisitor.start_time) >= 5
        ):
            initial, total = ProgramVisitor.progress_bar
            ProgramVisitor.progress_bar = tqdm(total=total, initial=initial, desc="Parsing Python program")
        ProgramVisitor.increment_progress()
    except SkipCall:
        raise
    except Exception as e:
        # Print the offending line causing the exception
        li = visitor.current_lineinfo
        print(f'Exception {e} raised while parsing DaCe program:\n  in File "{li.filename}", line {li.start_line}')
        lines = preprocessed_ast.src.split("\n")
        lineid = li.start_line - preprocessed_ast.src_line - 1
        if lineid >= 0 and lineid < len(lines):
            print(f"    {lines[lineid].strip()}")
        raise
    finally:
        if teardown_progress:
            if not isinstance(ProgramVisitor.progress_bar, tuple):
                ProgramVisitor.progress_bar.close()
                print("Parsing complete.")
            ProgramVisitor.progress_bar = None
            ProgramVisitor.start_time = 0

    return sdfg


# AST node types that are disallowed in DaCe programs
DISALLOWED_STMTS = [
    "Delete",
    "Import",
    "ImportFrom",
    "Exec",
    "Yield",
    "YieldFrom",
    "ClassDef",
    "Await",
    "Try",
    "TryExcept",
    "TryFinally",
    "ExceptHandler",
]
# Extra AST node types that are disallowed after preprocessing
_DISALLOWED_STMTS = DISALLOWED_STMTS + [
    "Global",
    "Print",
    "Nonlocal",
    "Raise",
    "Starred",
    "AsyncFor",
    "ListComp",
    "GeneratorExp",
    "SetComp",
    "DictComp",
    "comprehension",
    "TypeAlias",
    "TypeVar",
    "ParamSpec",
    "TypeVarTuple",
]

TaskletType = ast.FunctionDef | ast.With | ast.For


def _disallow_stmt(visitor, node):
    raise DaceSyntaxError(visitor, node, f'Keyword "{type(node).__name__}" disallowed')


def _connected_container(dependency: Memlet | nodes.Tasklet, connector: str) -> str:
    """
    Returns the name of the container a dependency of a call refers to.

    A call's dependencies are keyed by connector, which is the name the callee knows the container
    by. The scope around the call knows it by the name of its own container, which is the one its
    parent connects, and that is the name the memlet carries.

    :param dependency: The memlet passed to the connector, or the tasklet that feeds it.
    :param connector: The name of the connector, used when there is no container behind it.
    :return: The name of the container, or the connector's name if the dependency is not a memlet.
    """
    if isinstance(dependency, Memlet) and dependency.data is not None:
        return dependency.data
    return connector


###############################################################
# Parsing functions
###############################################################


def is_affine_in(expr, sym) -> bool:
    """Returns True if ``expr`` is at most linear in the symbol named like ``sym``."""
    expr = expr.expr if isinstance(expr, symbolic.SymExpr) else sympy.sympify(expr)
    matches = [f for f in expr.free_symbols if str(f) == str(sym)]
    return not matches or (expr.is_polynomial(matches[0]) and sympy.degree(expr, matches[0]) <= 1)


def _rescale_by_outer_steps(irng: subsets.Range, orng: subsets.Range):
    for n, ostep in enumerate(orng.strides()):
        if ostep == 1:
            continue
        rb, re, rs = irng.ranges[n]
        irng.ranges[n] = (symbolic.py_floor(rb, ostep), symbolic.py_floor(re, ostep), symbolic.py_floor(rs, ostep))


def _subset_has_indirection(subset, pvisitor: "ProgramVisitor" = None):
    for dim in subset:
        if not isinstance(dim, tuple):
            dim = [dim]
        for r in dim:
            if not symbolic.issymbolic(r):
                continue
            if symbolic.contains_sympy_functions(r):
                return True
            if pvisitor:
                for s in r.free_symbols:
                    try:
                        name = pvisitor._visitname(str(s), None)
                        if isinstance(name, str) and name in pvisitor.sdfg.arrays:
                            return True
                    except DaceSyntaxError:
                        continue
    return False


def _subset_is_local_symbol_dependent(subset: subsets.Subset, pvisitor: "ProgramVisitor") -> bool:
    if subset is None:
        return False
    if any(s not in pvisitor.map_symbols and s not in pvisitor.globals for s in subset.free_symbols):
        return True
    return False


def add_indirection_subgraph(
    sdfg: SDFG,
    graph: SDFGState,
    src: nodes.Node,
    dst: nodes.Node,
    memlet: Memlet,
    local_name: str,
    pvisitor: "ProgramVisitor",
    output: bool = False,
    with_wcr: bool = False,
):
    """Replaces the specified edge in the specified graph with a subgraph that
    implements indirection without nested memlet subsets."""

    array = sdfg.arrays[memlet.data]
    indirect_inputs = set()
    indirect_outputs = set()

    # Scheme for multi-array indirection:
    # 1. look for all arrays and accesses, create set of arrays+indices
    #    from which the index memlets will be constructed from
    # 2. each separate array creates a memlet, of which num_accesses = len(set)
    # 3. one indirection tasklet receives them all + original array and
    #    produces the right output index/range memlet
    #########################
    # Step 1
    accesses = OrderedDict()
    newsubset = copy.deepcopy(memlet.subset)
    for dimidx, dim in enumerate(memlet.subset):
        # Range/Index disambiguation
        direct_assignment = False
        if not isinstance(dim, tuple):
            dim = [dim]
            direct_assignment = True
        elif dim[0] == dim[1]:
            dim = [dim[0]]
            direct_assignment = True

        for i, r in enumerate(dim):
            for expr in symbolic.swalk(r, enter_functions=True):
                fname = None
                if symbolic.is_sympy_userfunction(expr):
                    fname = expr.func.__name__
                else:
                    try:
                        rname = pvisitor._visitname(str(expr), None)
                    except DaceSyntaxError:
                        continue
                    if isinstance(rname, str) and rname in pvisitor.sdfg.arrays:
                        fname = rname
                if fname:
                    if fname not in accesses:
                        accesses[fname] = []

                    # Replace function with symbol (memlet local name to-be)
                    if expr.args in accesses[fname]:
                        aindex = accesses[fname].index(expr.args)
                        toreplace = "index_" + fname + "_" + str(aindex)
                    else:
                        if expr.args:
                            accesses[fname].append(expr.args)
                        else:
                            # Scalar access
                            accesses[fname].append(0)
                        toreplace = "index_" + fname + "_" + str(len(accesses[fname]) - 1)

                    if direct_assignment:
                        # A point range keeps its (begin, end, step) shape. Writing the substituted
                        # bound back on its own left a bare expression where the subset holds
                        # tuples -- the malformed state the tuple check above exists to survive.
                        r = r.subs(expr, toreplace)
                        newsubset[dimidx] = (r, r, newsubset[dimidx][2])
                    else:
                        rng = list(newsubset[dimidx])
                        rng[i] = rng[i].subs(expr, toreplace)
                        newsubset[dimidx] = tuple(rng)
                        # newsubset[dimidx][i] = r.subs(expr, toreplace)
    #########################
    # Step 2
    if output:
        ind_inputs = {"lookup": None}
        ind_outputs = {("__ind_" + local_name): None}
    else:
        ind_inputs = {("__ind_" + local_name): None}
        ind_outputs = {"lookup": None}
    # Add accesses to inputs
    for arrname, arr_accesses in accesses.items():
        for i in range(len(arr_accesses)):
            ind_inputs["index_%s_%d" % (arrname, i)] = None

    tasklet = nodes.Tasklet("Indirection", ind_inputs, ind_outputs)

    # Create map if indirected subset is a range
    ind_entry = None
    ind_exit = None
    inp_base_path = [tasklet]
    out_base_path = [tasklet]
    if isinstance(memlet.subset, subsets.Range) and memlet.subset.num_elements() != 1:
        rng = copy.deepcopy(memlet.subset)
        nonsqz_dims = rng.squeeze()
        mapped_rng = []
        for i, r in enumerate(memlet.subset):
            if i in nonsqz_dims:
                mapped_rng.append(r)
        ind_entry, ind_exit = graph.add_map(
            "indirection",
            {"__i%d" % i: f"{s}:{e}+1:{t}" for i, (s, e, t) in enumerate(mapped_rng)},
            debuginfo=pvisitor.current_lineinfo,
        )
        inp_base_path.insert(0, ind_entry)
        out_base_path.append(ind_exit)

    input_index_memlets = []
    for arrname, arr_accesses in accesses.items():
        arr_name = arrname
        for i, access in enumerate(arr_accesses):
            if isinstance(access, sympy.Tuple):
                access = list(access)
            if not isinstance(access, (list, tuple)):
                access = [access]
            subset = subsets.Range.from_indices(access)
            # Memlet to load the indirection index
            indexMemlet = Memlet.simple(arrname, subset)
            input_index_memlets.append(indexMemlet)
            read_node = graph.add_read(arrname, debuginfo=pvisitor.current_lineinfo)
            if not isinstance(src, nodes.EntryNode):
                path = [read_node] + inp_base_path
            else:
                if output:
                    # TODO: This only works for Maps. Perhaps it should be
                    # generalized for other pairs of entry/exit nodes.
                    entry = None
                    if isinstance(dst, nodes.MapExit):
                        for node in graph.nodes():
                            if isinstance(node, nodes.MapEntry) and node.map is dst.map:
                                entry = node
                                break
                    else:
                        raise NotImplementedError
                else:
                    entry = src
                path = [read_node, entry] + inp_base_path
            graph.add_memlet_path(*path, dst_conn="index_%s_%d" % (arr_name, i), memlet=indexMemlet)

    #########################
    # Step 3
    # Create new tasklet that will perform the indirection
    if output:
        code = "{arr}[{index}] = lookup"
    else:
        code = "lookup = {arr}[{index}]"

    newsubset = [r[0] if isinstance(r, tuple) else r for r in newsubset]
    if ind_entry:  # Amend newsubset when a range is indirected
        for i, idx in enumerate(nonsqz_dims):
            newsubset[idx] = "__i%d" % i

    # Squeeze size-1 dimensions out of expression
    newsubset = [s for shp, s in zip(array.shape, newsubset) if shp != 1]

    tasklet.code = CodeBlock(
        code.format(arr="__ind_" + local_name, index=", ".join([symbolic.symstr(s) for s in newsubset]))
    )

    # Create transient variable to trigger the indirect load
    tmp_name = "__" + local_name + "_value"
    start_src = None
    end_dst = None
    if memlet.num_accesses == 1 and dst is not None:
        _, storage = sdfg.add_scalar(tmp_name, array.dtype, transient=True)
    else:
        rng = copy.deepcopy(memlet.subset)
        if isinstance(rng, subsets.Range):
            rng.squeeze()
        _, storage = sdfg.add_array(
            tmp_name, rng.bounding_box_size(), array.dtype, storage=dtypes.StorageType.Default, transient=True
        )

    # Range indirection, and any value exchanged with a code node, moves through the transient's AccessNode
    is_range = isinstance(storage, data.Array)
    if output:
        if src and (is_range or isinstance(src, nodes.CodeNode)):
            start_src = src
            src = None
    else:
        if dst and (is_range or isinstance(dst, nodes.CodeNode)):
            end_dst = dst
            dst = None

    # Create transients when implementing indirection
    # through slicing or when indirecting a range.
    if src is None:
        if start_src:
            src = graph.add_access(tmp_name, debuginfo=pvisitor.current_lineinfo)
        else:
            src = graph.add_read(tmp_name, debuginfo=pvisitor.current_lineinfo)
    elif dst is None:
        if end_dst:
            dst = graph.add_access(tmp_name, debuginfo=pvisitor.current_lineinfo)
        else:
            dst = graph.add_write(tmp_name, debuginfo=pvisitor.current_lineinfo)

    tmp_shape = storage.shape
    indirectRange = subsets.Range([(0, s - 1, 1) for s in tmp_shape])
    if ind_entry:  # Amend indirected range
        indirectRange = ",".join([f"{ind} - {r[0]}" for ind, r in zip(ind_entry.map.params, mapped_rng)])

    # Create memlet that depends on the full array that we look up in
    fullRange = subsets.Range([(0, s - 1, 1) for s in array.shape])
    fullMemlet = Memlet.simple(memlet.data, fullRange, num_accesses=memlet.num_accesses)
    fullMemlet.dynamic = memlet.dynamic

    if output:
        if isinstance(dst, nodes.ExitNode):
            full_write_node = graph.add_write(memlet.data, debuginfo=pvisitor.current_lineinfo)
            path = out_base_path + [dst, full_write_node]
        elif isinstance(dst, nodes.AccessNode):
            path = out_base_path + [dst]
        else:
            raise Exception("Src node type for indirection is invalid.")
        if with_wcr:
            fullMemlet.wcr = memlet.wcr
        graph.add_memlet_path(*path, src_conn="__ind_" + local_name, memlet=fullMemlet)
    else:
        if isinstance(src, nodes.EntryNode):
            full_read_node = graph.add_read(memlet.data, debuginfo=pvisitor.current_lineinfo)
            path = [full_read_node, src] + inp_base_path
        elif isinstance(src, nodes.AccessNode):
            path = [src] + inp_base_path
        else:
            raise Exception("Src node type for indirection is invalid.")
        graph.add_memlet_path(*path, dst_conn="__ind_" + local_name, memlet=fullMemlet)

    # Memlet to store the final value into the transient, and to load it into
    # the tasklet that needs it
    # indirectMemlet = Memlet.simple('__' + local_name + '_value',
    #                         indirectRange, num_accesses=memlet.num_accesses)
    # graph.add_edge(tasklet, 'lookup', dataNode, None, indirectMemlet)

    valueMemlet = Memlet.simple(tmp_name, indirectRange, num_accesses=1)
    if output:
        path = [src] + inp_base_path
        if isinstance(src, nodes.AccessNode):
            src_conn = None
        else:
            src_conn = local_name
        graph.add_memlet_path(*path, src_conn=src_conn, dst_conn="lookup", memlet=valueMemlet)
        # Connect original source to the indirected-range-transient
        if start_src:
            if isinstance(start_src, nodes.AccessNode):
                src_conn = None
            else:
                src_conn = local_name
            graph.add_edge(start_src, src_conn, src, None, Memlet.from_array(tmp_name, storage))
    else:
        path = out_base_path + [dst]
        if isinstance(dst, nodes.AccessNode):
            dst_conn = None
        else:
            dst_conn = local_name
        graph.add_memlet_path(*path, src_conn="lookup", dst_conn=dst_conn, memlet=valueMemlet)
        # Connect original destination to the indirected-range-transient
        if end_dst:
            if isinstance(end_dst, nodes.AccessNode):
                dst_conn = None
            else:
                dst_conn = local_name
            graph.add_edge(dst, None, end_dst, dst_conn, Memlet.from_array(tmp_name, storage))

    return tmp_name


def declare_program_symbol(sdfg: SDFG, declared: symbolic.symbol) -> None:
    """Declares a symbol of the program itself (one of its globals) with what it was declared with, unless the SDFG
    declares it already or a loop or map scope binds it."""
    if declared.name not in sdfg.symbols and declared.name not in scope_bound_names(sdfg):
        sdfg.add_symbol(declared)


def defined_type(defined: Any) -> dtypes.typeclass:
    """The type of a defined name. Supports symbol objects, data descriptors and typeclasses."""
    if isinstance(defined, symbolic.symbol):
        return defined.declared_type
    if isinstance(defined, data.Data):
        return defined.dtype
    if isinstance(defined, dtypes.typeclass):
        return defined
    raise TypeError(f"{defined} is not a typed program name")


def types_in_scope(state: SDFGState, scope_symbols: dict[str, symbolic.symbol]) -> dict[str, dtypes.typeclass]:
    """The types of the names a scope in ``state`` reads: data containers, symbols and the names that the scope binds."""
    containers = {name: desc.dtype for name, desc in state.sdfg.arrays.items()}
    return {
        **containers,
        **state.defined_symbols(),
        **{name: symbol.declared_type for name, symbol in scope_symbols.items()},
    }


def declare_read_symbol(sdfg: SDFG, name: str, defined: Any) -> None:
    """Declares a read symbol on the SDFG with the type and predicates of what defines it. Skips declared, scope-bound
    and edge-assigned names."""
    if not sdfg.is_name_used(name):
        predicates = defined.declaration.predicates if isinstance(defined, symbolic.symbol) else frozenset()
        sdfg.add_symbol(name, defined_type(defined), predicates=predicates)


class TaskletTransformer(ExtNodeTransformer):
    """A visitor that traverses a data-centric tasklet, removes memlet
    annotations and returns input and output memlets.
    """

    def __init__(
        self,
        visitor: "ProgramVisitor",
        defined,
        sdfg: SDFG,
        state: SDFGState,
        filename: str,
        lang=None,
        location: dict = {},
        scope_vars: dict[str, str] = dict(),
        variables: dict[str, str] = dict(),
        accesses: dict[tuple[str, dace.subsets.Subset, str], str] = dict(),
    ):
        """Creates an AST parser for tasklets.

        :param sdfg: The SDFG to add the tasklet in (used for defined arrays and symbols).
        :param state: The SDFG state to add the tasklet to.
        """
        self.visitor = visitor
        self.sdfg = sdfg
        self.state = state
        self.defined = defined

        # For syntax errors
        self.filename = filename

        # Connectors generated from memlets
        self.inputs: dict[str, Memlet] = {}
        self.outputs: dict[str, Memlet] = {}

        self.extcode = None
        self.lang = lang
        self.globalcode = ""
        self.initcode = ""
        self.exitcode = ""
        self.location = location

        self.scope_vars = scope_vars
        self.variables = variables
        self.accesses = accesses

        # Disallow keywords; a tasklet has no symbols to assert relations of
        for stmt in (*_DISALLOWED_STMTS, "Assert"):
            setattr(self, "visit_" + stmt, lambda n: _disallow_stmt(self, n))

    def facts(self) -> symbolic.Facts:
        """Facts at the tasklet being parsed."""
        return self.visitor.facts()

    def parse_tasklet(self, tasklet_ast: TaskletType, name: str | None = None):
        """
        Parses the AST of a tasklet and returns the tasklet node, as well as input and output memlets.

        :param tasklet_ast: The Tasklet's Python AST to parse.
        :param name: Optional name to use as prefix for tasklet.
        :return: 3-tuple of (Tasklet node, input memlets, output memlets).
        """
        # Should return a tasklet object (with connectors)
        self.visit(tasklet_ast)

        # Location identifier
        locinfo = dtypes.DebugInfo(
            tasklet_ast.lineno,
            tasklet_ast.col_offset,
            tasklet_ast.body[-1].lineno,
            tasklet_ast.body[-1].col_offset,
            self.filename,
        )

        # Determine tasklet name (either declared as a function or use line #)
        if name is not None:
            name += "_" + str(tasklet_ast.lineno)
        else:
            name = tasklet_ast.name if isinstance(tasklet_ast, ast.FunctionDef) else "tasklet_%d" % tasklet_ast.lineno

        if self.lang is None:
            self.lang = dtypes.Language.Python

        t = self.state.add_tasklet(
            name,
            self.inputs.keys(),
            self.outputs.keys(),
            self.extcode or tasklet_ast.body,
            language=self.lang,
            code_global=self.globalcode,
            code_init=self.initcode,
            code_exit=self.exitcode,
            location=self.location,
            debuginfo=locinfo,
        )

        return t, self.inputs, self.outputs, self.accesses

    def _update_names(self, node: ast.Name | ast.Subscript | ast.Call, name: str):
        if isinstance(node, ast.Name):
            node.id = name
        elif isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Call):
                node.value.func.id = name
            else:
                node.value.id = name
        elif isinstance(node, ast.Call):
            node.func.id = name
        else:
            raise NotImplementedError

        return node

    def visit_TopLevelExpr(self, node):
        if isinstance(node.value, ast.BinOp):
            if isinstance(node.value.op, (ast.LShift, ast.RShift)):
                variables = {**self.variables, **self.scope_vars}
                target = node.value.right
                name = rname(target)
                if isinstance(node.value.right, ast.Name) and node.value.right.id in self.defined:
                    if isinstance(self.defined[node.value.right.id], symbolic.symbol):
                        raise DaceSyntaxError(self, node, "Symbolic variables cannot be used as memlet targets")
                if isinstance(node.value.op, ast.LShift):
                    if name in variables:
                        name = variables[name]
                    node.value.right = self._update_names(node.value.right, name)
                    connector, memlet = parse_memlet(self, node.value.right, node.value.left, self.sdfg.arrays)
                    if connector in self.inputs or connector in self.outputs:
                        raise DaceSyntaxError(self, node, "Local variable is already a tasklet input or output")
                    self.inputs[connector] = memlet
                    return None  # Remove from final tasklet code
                elif isinstance(node.value.op, ast.RShift):
                    if name in variables:
                        name = variables[name]
                    node.value.right = self._update_names(node.value.right, name)
                    connector, memlet = parse_memlet(self, node.value.left, node.value.right, self.sdfg.arrays)
                    if connector in self.inputs or connector in self.outputs:
                        raise DaceSyntaxError(self, node, "Local variable is already a tasklet input or output")
                    self.outputs[connector] = memlet
                    return None  # Remove from final tasklet code
        elif isinstance(node.value, ast.Constant):
            return self.visit_TopLevelStr(node.value)

        return self.generic_visit(node)

    # Detect external tasklet code
    def visit_TopLevelStr(self, node: ast.Constant):
        if self.extcode != None:
            raise DaceSyntaxError(self, node, "Cannot provide more than one intrinsic implementation " + "for tasklet")
        self.extcode = node.value

        # TODO: Should get detected by _parse_Tasklet()
        if self.lang is None:
            self.lang = dtypes.Language.CPP

        return node

    def visit_FunctionDef(self, node: ast.FunctionDef):
        # Parse function definition as a tasklet
        # Skip visiting arguments, only visit body statements
        new_body: list[ast.AST] = []
        for stmt in node.body:
            result = self.visit_TopLevel(stmt)
            if result is not None:
                if isinstance(result, list):
                    new_body.extend(result)
                else:
                    new_body.append(result)

        node.body = new_body

        return node

    def visit_Name(self, node: ast.Name):
        # If accessing a symbol, add it to the SDFG symbol list
        if (
            isinstance(node.ctx, ast.Load)
            and node.id in self.defined
            and isinstance(self.defined[node.id], symbolic.symbol)
        ):
            declare_read_symbol(self.sdfg, node.id, self.defined[node.id])
            return self.generic_visit(node)
        # Storing into a symbol is not allowed
        if (
            isinstance(node.ctx, ast.Store)
            and node.id in self.defined
            and isinstance(self.defined[node.id], symbolic.symbol)
        ):
            raise DaceSyntaxError(self, node, f'Symbol "{node.id}" cannot be assigned to within a tasklet scope.')
        # Arrays and scalars are not allowed to be accessed from tasklets without a memlet
        if node.id in self.defined and isinstance(self.defined[node.id], data.Data):
            raise DaceSyntaxError(
                self,
                node,
                f'{type(self.defined[node.id]).__name__} "{node.id}" cannot be accessed from within a '
                "tasklet scope without a memlet.",
            )
        return self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> Any:
        # Parsed objects are not allowed to be called from tasklets
        if hasattr(node.func, "n") and isinstance(node.func.n, SDFGConvertible):
            node.func = node.func.oldnode.func

        fname = rname(node.func)
        if fname in self.defined:
            ftype = defined_type(self.defined[fname])
            if isinstance(ftype, dtypes.callback):
                if not ftype.is_scalar_function():
                    raise DaceSyntaxError(
                        self,
                        node,
                        "Python callbacks that return arrays are not supported"
                        " within `dace.tasklet` scopes. Please use function "
                        f'"{fname}" outside of a tasklet.',
                    )
        if fname in self.visitor.closure.callbacks:
            # TODO(later): When type/shape inference dives into tasklets
            raise DaceSyntaxError(
                self,
                node,
                "Automatic Python callbacks are not yet "
                "supported within tasklets. Please define function "
                f'"{fname}" as a `dace.callback` explicitly and input it '
                "as a keyword argument to the function. Example:\n"
                '  addfunc = dace.symbol("addfunc", dace.callback(dace.float32, dace.float32, dace.float32))\n'
                "  @dace.program\n"
                "  def myprogram(...):\n"
                "    with dace.tasklet:\n"
                "      # ...\n"
                "      c = addfunc(a, b)\n"
                "  myprogram(..., addfunc=add)",
            )
        return self.generic_visit(node)


#: What ``DefinedNames.lookup`` returns for a name that is not defined.
MISSING = object()


class DefinedNames(collections.abc.Mapping):
    """The names a :class:`ProgramVisitor` can resolve, as a view over its tables.

    A lookup walks the sources in reverse merge order and stops at the first hit, so it never
    builds the merged dict; :meth:`materialize` builds it for the sites that spread every name.
    """

    __slots__ = ("pv",)

    def __init__(self, pv: "ProgramVisitor") -> None:
        self.pv = pv

    def lookup(self, name: str) -> Any:
        pv = self.pv
        arrays = pv.sdfg.arrays
        value = pv.globals.get(name)
        if value is not None and preprocessing.mpi4py_is_usable():
            from mpi4py import MPI  # Avoid a hard mpi4py dependency at import time

            if isinstance(value, MPI.Comm):
                return value
        # `get`, not `in`: the NestedDict's `in` also resolves struct members, which the merge does not copy.
        desc = arrays.get(name)
        if desc is not None:
            return desc
        sdfg_name = pv.variables.get(name)
        if sdfg_name in pv.sdfg.symbols:
            return pv.sdfg.symbols[sdfg_name]
        if isinstance(name, str) and "." in name and name in arrays and name in pv.variables.values():
            return arrays[name]
        if sdfg_name in arrays:
            return arrays[sdfg_name]
        scope_name = pv.scope_vars.get(name)
        if scope_name in pv.scope_arrays:
            return pv.scope_arrays[scope_name]
        if scope_name in arrays:
            return arrays[scope_name]
        bound = pv.edge_bound_symbols().get(name)
        if bound is not None:
            return bound
        return value if isinstance(value, symbolic.symbol) else MISSING

    def __getitem__(self, name: str) -> Any:
        value = self.lookup(name)
        if value is MISSING:
            raise KeyError(name)
        return value

    def __contains__(self, name: str) -> bool:
        return self.lookup(name) is not MISSING

    def __iter__(self) -> Iterator[str]:
        return iter(self.materialize())

    def __len__(self) -> int:
        return len(self.materialize())

    def materialize(self) -> dict[str, Any]:
        return self.pv.defined_dict()


def transient_python_renames(
    arrays: dict[str, data.Data], variables: dict[str, str], bound: AbstractSet[str] = frozenset()
) -> list[dict[str, str]]:
    """The transient renames ``ProgramVisitor.parse_program`` makes, in order, one replacement dict each. A name a
    loop or map scope binds (``bound``) is never a rename target.

    Replays the per-variable checks against a copy of ``arrays``, moving each renamed key the way
    ``SDFG.replace_dict`` does, so a later variable sees the names earlier renames left behind.
    """
    current = dict(arrays)
    renames: list[dict[str, str]] = []
    for pyname, arrname in variables.items():
        if arrname not in current or pyname in FORBIDDEN_ARRAY_NAMES:
            continue
        desc = current[arrname]
        if not desc.transient or not pyname or not dtypes.validate_name(pyname) or pyname in current or pyname in bound:
            continue
        repl = {f"{arrname}.{k}": f"{pyname}.{k}" for k in desc.keys()} if isinstance(desc, data.Structure) else {}
        repl[arrname] = pyname
        renames.append(repl)
        current[pyname] = current.pop(arrname)
    return renames


def subscript_texts(node: ast.expr) -> set[str]:
    """The source text of every subscript in ``node``."""
    return {ast.unparse(n) for n in ast.walk(node) if isinstance(n, ast.Subscript)}


class ProgramVisitor(ExtNodeVisitor):
    """A visitor that traverses a data-centric Python program AST and
    constructs an SDFG.
    """

    progress_bar = None
    start_time: float = 0

    sdfg: SDFG
    last_block: ControlFlowBlock
    cfg_target: ControlFlowRegion
    last_cfg_target: ControlFlowRegion
    current_state: SDFGState

    def __init__(
        self,
        name: str,
        filename: str,
        line_offset: int,
        col_offset: int,
        global_vars: dict[str, Any],
        constants: dict[str, Any],
        scope_arrays: dict[str, data.Data],
        scope_vars: dict[str, str],
        map_symbols: set[str | symbolic.symbol] = None,
        annotated_types: dict[str, data.Data] = None,
        closure: SDFGClosure = None,
        simplify: bool | None = None,
    ):
        """ProgramVisitor init method

        Arguments:
            name {str} -- Name of DaCe program
            filename {str} -- Name of file containing DaCe program
            line_offset {int} -- Line where DaCe program is called
            col_offset {int} -- Column where DaCe program is called
            global_vars {Dict[str, Any]} -- Global variables
            constants {Dict[str, Any]} -- Constant values
            scope_arrays {Dict[str, data.Data]} -- Scope arrays
            scope_vars {Dict[str, str]} -- Scope variables
            closure {SDFGClosure} -- The closure of this program
            simplify {bool} -- Whether to apply simplification pass after parsing nested dace programs
        """

        self.filename = filename
        self.src_line = line_offset
        self.src_col = col_offset
        self.orig_name = name
        self.name = name

        self.globals = global_vars
        self.closure = closure
        self.simplify = simplify

        # Keeps track of scope arrays, numbers, variables and accesses
        self.scope_arrays = OrderedDict()
        self.scope_arrays.update(scope_arrays)
        self.scope_vars = {k: k for k in scope_arrays.keys()}
        self.scope_vars.update(scope_vars)
        self.numbers = dict()  # Dict[str, str]
        self.variables = dict()  # Dict[str, str]
        self.accesses = dict()
        self.views: dict[str, tuple[str, Memlet]] = {}  # Keeps track of views
        #: ``{copy name: source name}`` for a reshape whose layout was not PROVABLY viewable
        #: and so had to materialize. A read of one is fine; a write through it cannot reach
        #: the source, and dropping that write silently is the quieter of the two miscompiles.
        self.detached_reshapes: dict[str, str] = {}
        self.size_symbols: list[str] = []  # Symbols read from a size-1 descriptor on an interstate edge
        self.nested_closure_arrays: dict[str, tuple[Any, data.Data]] = {}
        self.annotated_types: dict[str, data.Data] = annotated_types or {}

        # Keep track of map symbols from upper scopes
        map_symbols = map_symbols or set()
        self.map_symbols = set()
        self.map_symbols.update(map_symbols)
        #: The inclusive ``(begin, end)`` of each enclosing map parameter, to prove a subscript in bounds.
        self.index_ranges: dict[str, tuple[Any, Any]] = {}

        # Entry point to the program
        # self.program = None
        self.sdfg = SDFG(self.name)
        # Global symbols keep their declarations
        for name in sorted({str(sym) for desc in scope_arrays.values() for sym in desc.free_symbols}):
            declared = self.globals.get(name)
            if isinstance(declared, symbolic.symbol) and not isinstance(declared, symbolic.UndefinedSymbol):
                self.sdfg.add_symbol(declared)
        for k, v in scope_arrays.items():
            self.sdfg.add_datadesc(k, copy.deepcopy(v))
        self.cfg_target = self.sdfg
        self.current_state = self.sdfg.add_state("init", is_start_block=True)
        self.last_block = self.current_state
        self.last_cfg_target = self.sdfg

        self.inputs: dict[str, DependencyType] = {}
        self.outputs: dict[str, DependencyType] = {}
        self.current_lineinfo = dtypes.DebugInfo(line_offset, col_offset, line_offset, col_offset, filename)
        self.current_ast_stack: list[ast.AST] = []
        self.default_output_index: int = 0

        self.modules = {k: v.__name__ for k, v in self.globals.items() if dtypes.ismodule(v)}

        # Add constants
        for cstname, cstval in constants.items():
            self.sdfg.add_constant(cstname, cstval)

        # Add symbols
        for arr in scope_arrays.values():
            self.scope_vars.update({str(k): self.globals[str(k)] for k in arr.free_symbols})

        # Disallow keywords
        for stmt in _DISALLOWED_STMTS:
            setattr(self, "visit_" + stmt, lambda n: _disallow_stmt(self, n))

        # Tmp fix for missing state symbol propagation
        self.symbols = dict()
        # The iterators of ended loops that keep their last value
        self.ended_iterators: dict[str, symbolic.symbol] = {}

        self.resolver = SymbolResolver()

        # Indirections
        self.indirections = dict()
        #: The shape symbol each scalar's current version was promoted to, with the region its assignment ran in.
        #: A write to the scalar drops it, so every shape sized from one value shares one symbol.
        self.shape_promotions: dict[str, tuple[symbolic.symbol, ControlFlowRegion]] = dict()
        #: Scalars holding a Python value -- a Python number, a symbolic expression, or arithmetic over such values
        #: (``scale = 1.0 / math.sqrt(D)``) -- since a Python value created them. NumPy holds a Python float there,
        #: which is weak under NEP 50, so a dtype these meet takes the other operand's (:meth:`holds_python_value`).
        self.weak_scalars: set[str] = set()
        #: Integer scalars whose last assignment was a symbolic value, with the region it ran in.
        self.symbolic_scalar_values: dict[str, tuple[symbolic.SymbolicType, ControlFlowRegion]] = dict()
        #: Promoted symbols every read so far provably set to a symbolic value, with the region it holds in.
        self.promoted_symbol_values: dict[symbolic.symbol, tuple[symbolic.SymbolicType, ControlFlowRegion]] = dict()
        #: Promoted symbols some read may have set to another value.
        self.unproven_symbols: set[str] = set()
        #: Integer scalars a tasklet assigned integer arithmetic over other integer scalars, as that expression of the
        #: scalars' NAMES, with the scalar leaves and the region it ran in (:meth:`record_scalar_arithmetic`).
        self.scalar_arithmetic: dict[str, tuple[symbolic.SymbolicType, frozenset[str], ControlFlowRegion]] = dict()

        #: The one symbol a computed index (``A[i + 1]``) of each scalar is promoted to, re-assigned at every
        #: promotion (No-View nested SDFGs); a bare scalar and a shape use their version above instead.
        self.promoted_scalars: dict[str, symbolic.symbol] = dict()

    @classmethod
    def progress_count(cls) -> int:
        """Returns the number of parsed SDFGs so far within this run."""
        if cls.progress_bar is None:
            return 0
        if isinstance(cls.progress_bar, tuple):
            return cls.progress_bar[0]
        else:
            return cls.progress_bar.n

    @classmethod
    def increment_progress(cls, number=1):
        """Adds a number of parsed SDFGs to the progress bar (whether visible or not)."""
        if cls.progress_bar is not None:
            if isinstance(cls.progress_bar, tuple):
                i, t = cls.progress_bar
                cls.progress_bar = (i + number, t)
            else:
                cls.progress_bar.update(number)

    def visit(self, node: ast.AST):
        """Visit a node."""
        if hasattr(node, "lineno"):
            self.current_lineinfo = dtypes.DebugInfo(
                node.lineno, node.col_offset, node.lineno, node.col_offset, self.filename
            )
        self.current_ast_stack.append(node)
        # Facts are reused within one statement
        if isinstance(node, ast.stmt):
            self.resolver = SymbolResolver()
        result = super().visit(node)
        if isinstance(node, ast.stmt):
            self.resolver = SymbolResolver()
        self.current_ast_stack.pop()
        return result

    def parse_program(self, program: ast.FunctionDef, is_tasklet: bool = False):
        """Parses a DaCe program or tasklet

        Arguments:
            program {ast.FunctionDef} -- DaCe program or tasklet

        Keyword Arguments:
            is_tasklet {bool} -- True, if program is tasklet (default: {False})

        Returns:
            Tuple[SDFG, Dict, Dict] -- Parsed SDFG, its inputs and outputs
        """

        # Set parents for nodes to access assignments from Calls
        program = astutils.AnnotateTopLevel().visit(program)
        self.program_ast = program

        if is_tasklet:
            program.decorator_list = []
            self.visit_FunctionDef(program)
        else:
            for stmt in program.body:
                self.visit_TopLevel(stmt)
        if len(self.sdfg.nodes()) == 0:
            self.sdfg.add_state("EmptyState")

        # Handle return values
        # Assignments to return values become __return* arrays
        for vname, arrname in self.variables.items():
            if vname.startswith("__return"):
                if isinstance(self.sdfg.arrays[arrname], data.View):
                    # In case of a view, make a copy
                    # NOTE: If we are at the top level SDFG (not always clear),
                    # and it is a View of an input array, can we return a NumPy
                    # View directly?
                    desc = self.sdfg.arrays[arrname]
                    return_state = self._add_state()
                    r = return_state.add_read(arrname)
                    w = return_state.add_write(vname)
                    if vname not in self.sdfg.arrays:
                        self.sdfg.add_array(
                            vname,
                            desc.shape,
                            desc.dtype,
                            storage=desc.storage,
                            transient=False,
                            # NOTE: It seems that NumPy doesn't support creating
                            # non-contiguous arrays directly.
                            # strides=desc.strides,
                            # offset=desc.offset,
                            debuginfo=desc.debuginfo,
                            # total_size=desc.total_size,
                            allow_conflicts=desc.allow_conflicts,
                        )
                    return_state.add_nedge(r, w, Memlet(vname))
                else:
                    # Other cases can be replaced with return value directly
                    replace_datadesc_names(self.sdfg, {arrname: vname})
                    for k, (v, m) in self.views.items():
                        if v == arrname:
                            m.data = vname
                            self.views[k] = (vname, m)

        ####

        for arrname, arr in self.sdfg.arrays.items():
            # Return values become non-transient (accessible by the outside)
            if arrname.startswith("__return"):
                # The caller sizes a return value before the interstate edge assigning the symbol runs
                if any(str(s) in self.size_symbols for s in arr.free_symbols):
                    raise DaceSyntaxError(self, self.program_ast, f"Data-dependent shape {arr.shape} is not allowed.")
                arr.transient = False
                self.outputs[arrname] = (None, Memlet.from_array(arrname, arr), [])

        def _views_to_data(state: SDFGState, nodes: list[dace.nodes.AccessNode]) -> list[dace.nodes.AccessNode]:
            new_nodes = []
            for vnode in nodes:
                if vnode.data in self.views:
                    if state.in_degree(vnode) == 0:
                        aname, m = self.views[vnode.data]
                        arr = self.sdfg.arrays[aname]
                        r = state.add_read(aname)
                        state.add_edge(r, None, vnode, "views", copy.deepcopy(m))
                        new_nodes.append(r)
                    elif state.out_degree(vnode) == 0:
                        aname, m = self.views[vnode.data]
                        arr = self.sdfg.arrays[aname]
                        w = state.add_write(aname)
                        state.add_edge(vnode, "views", w, None, copy.deepcopy(m))
                        new_nodes.append(w)
                    else:
                        raise ValueError(f'View "{vnode.data}" already has both incoming and outgoing edges')
            return new_nodes

        # Map view access nodes to their respective data
        for state in self.sdfg.states():
            # NOTE: We need to support views of views
            nodes = list(state.data_nodes())
            while nodes:
                nodes = _views_to_data(state, nodes)

        # Try to replace transients with their python-assigned names, unless a loop or map scope binds the name
        renames = transient_python_renames(self.sdfg.arrays, self.variables, scope_bound_names(self.sdfg))
        sources = {old for repl in renames for old in repl}
        if renames and all(new not in sources for repl in renames for new in repl.values()):
            # One walk of the SDFG for every name: a walk per name was 40% of sw4_rhs4sg's parse.
            self.sdfg.replace_dict({old: new for repl in renames for old, new in repl.items()})
        else:
            # A name that is both a rename source and a target only means what it did when applied in order.
            for repl in renames:
                self.sdfg.replace_dict(repl)

        propagate_states(self.sdfg)
        for state, memlet, _inner_indices in itertools.chain(self.inputs.values(), self.outputs.values()):
            if state is not None and state.dynamic_executions:
                memlet.dynamic = True

        return self.sdfg, self.inputs, self.outputs, self.symbols

    @property
    def defined(self) -> DefinedNames:
        return DefinedNames(self)

    def symbol_types(self) -> dict[str, dtypes.typeclass]:
        """Types of the readable symbols: SDFG symbols, then undeclared program symbol objects."""
        named = {
            k for k, v in self.globals.items() if isinstance(v, symbolic.symbol)
        } | self.edge_bound_symbols().keys()
        resolved = {name: self.defined.get(name) for name in named}
        types = {name: v.declared_type for name, v in resolved.items() if isinstance(v, symbolic.symbol)}
        types.update(self.sdfg.symbols)
        return types

    def edge_bound_symbols(self) -> dict[str, symbolic.symbol]:
        """Typed symbols assigned on interstate edges, including post-loop iterator values."""
        return {s.name: s for s in [*self.ended_iterators.values(), *self.promoted_scalars.values()]}

    def defined_dict(self) -> dict[str, Any]:
        """The names ``defined`` resolves, merged into one dict: a later source overwrites an earlier one."""
        # Check parent SDFG arrays first
        result = {}
        result.update({k: v for k, v in self.globals.items() if isinstance(v, symbolic.symbol)})
        result.update(self.edge_bound_symbols())
        result.update({k: self.sdfg.arrays[v] for k, v in self.scope_vars.items() if v in self.sdfg.arrays})
        result.update({k: self.scope_arrays[v] for k, v in self.scope_vars.items() if v in self.scope_arrays})
        result.update({k: self.sdfg.arrays[v] for k, v in self.variables.items() if v in self.sdfg.arrays})
        result.update({v: self.sdfg.arrays[v] for _, v in self.variables.items() if v in self.sdfg.arrays})
        # TODO: Is there a case of a variable-symbol?
        result.update({k: self.sdfg.symbols[v] for k, v in self.variables.items() if v in self.sdfg.symbols})

        # Add SDFG arrays, in case a replacement added a new output
        result.update(self.sdfg.arrays)

        # Installed is not usable: an mpi4py with no libmpi to dlopen raises RuntimeError, not
        # ImportError, so the availability question belongs in one place (see the helper's docstring).
        if preprocessing.mpi4py_is_usable():
            from mpi4py import MPI

            result.update({k: v for k, v in self.globals.items() if isinstance(v, MPI.Comm)})

        return result

    def get_target_name(
        self, output_index: int | None = None, default: str | None = None, node: ast.AST | None = None
    ) -> str:
        """:meth:`target_name_candidate`, unless that is a name no container may take (``max`` for ``a.max()``):
        then that name with ``_value`` appended."""
        name = self.target_name_candidate(output_index, default, node=node)
        return f"{name}_value" if name in FORBIDDEN_ARRAY_NAMES else name

    def target_name_candidate(
        self, output_index: int | None = None, default: str | None = None, node: ast.AST | None = None
    ) -> str:
        """
        A heuristic that returns a human-readable name of the current assignment target or expression,
        in a way that is closest to the original Python code.
        For example, calling this method in the replacement of ``np.zeros`` would return
        ``res`` for ``res = np.zeros((10, 10))``, or ``sqrt_a_plus_b`` for ``output = np.sqrt(a + b) + c``
        and the replacement of ``sqrt``.

        THIS METHOD IS ONLY VALID WHEN CALLED DURING PARSING.

        :param output_index: The index of the output in the arguments to find a name for (if the result is a tuple).
        :param default: A default name to return if no target can be determined. If not given, uses ``temp_data_name``.
        :return: A string representing the target name.
        """
        if node is None:
            node = self.current_ast_stack[-1] if self.current_ast_stack else None

        if node is None:
            return default or self.sdfg.temp_data_name()

        output_index = output_index if output_index is not None else self.default_output_index

        current_ast_node = node

        # Assignment-target detection only when the parse stack is available.
        ast_stack = self.current_ast_stack

        # If the current AST node is a direct descendant of an assignment,
        # return the name of the left-hand side of the assignment.
        if len(ast_stack) > 1 and isinstance(ast_stack[-2], ast.Assign):
            target = ast_stack[-2].targets[0]
            if isinstance(target, ast.Tuple) and len(target.elts) > output_index:
                candidate = self._get_name_from_node(target.elts[output_index])
            elif isinstance(target, (ast.Name, ast.Subscript, ast.Attribute)):
                candidate = self._get_name_from_node(target)

            # If candidate appears in right-hand side (use ast.walk), skip
            if candidate and not any(candidate == self._get_name_from_node(n) for n in ast.walk(current_ast_node)):
                return candidate

        # If the current AST node is a variable name, return the name of the variable.
        if isinstance(current_ast_node, ast.Name):
            return current_ast_node.id

        # If the current AST node is an expression (e.g., a binary operation),
        # return the operands concatenated with the operator, e.g., "not_a", "a_times_b"
        if isinstance(current_ast_node, ast.UnaryOp):
            op_name = _UNOP_TO_NAME.get(type(current_ast_node.op), "unop")
            operand_name = self._get_name_from_node(current_ast_node.operand)
            result = f"{op_name}_{operand_name}"
            if dtypes.validate_name(result):
                return result

        if isinstance(current_ast_node, ast.BinOp):
            op_name = _BINOP_TO_NAME.get(type(current_ast_node.op), "binop")
            left_name = self._get_name_from_node(current_ast_node.left)
            right_name = self._get_name_from_node(current_ast_node.right)
            result = f"{left_name}_{op_name}_{right_name}"
            if dtypes.validate_name(result):
                return result

        # Otherwise, if the current AST node is a function call,
        # return the name of the function followed by its arguments concatenated with underscores.
        if isinstance(current_ast_node, ast.Call):
            func_name = self._get_name_from_node(current_ast_node.func)
            # Handle method calls
            if isinstance(current_ast_node.func, ast.Attribute):
                func_name = current_ast_node.func.attr

            # Get argument names
            # Limit to first 3 args to avoid overly long names
            arg_names = [self._get_name_from_node(arg) for arg in current_ast_node.args[:3]]

            if arg_names:
                result = f"{func_name}_{'_'.join(arg_names)}"
            else:
                result = func_name

            if dtypes.validate_name(result):
                return result

        # If all else fails, try to see if unparsing yields a valid name.
        unparsed_node = astutils.unparse(current_ast_node)
        if dtypes.validate_name(unparsed_node):
            return unparsed_node

        # If the name is invalid, use temp_data_name (__tmp*)
        return default or self.sdfg.temp_data_name()

    def _get_name_from_node(self, node: ast.AST) -> str:
        """Helper method to extract a simple name from an AST node."""
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Constant):
            # For constants, return a descriptive name
            val = node.value
            if isinstance(val, (int, float)):
                return str(val).replace(".", "_").replace("-", "neg")
            elif isinstance(val, str):
                # Sanitize string constants
                return "".join(c if c.isalnum() else "_" for c in val[:10])
            else:
                return "const"
        elif isinstance(node, ast.Attribute):
            return node.attr
        elif isinstance(node, ast.Subscript):
            base = self._get_name_from_node(node.value)
            return f"{base}_slice"
        elif isinstance(node, ast.BinOp):
            # Recursively handle nested operations
            left = self._get_name_from_node(node.left)
            right = self._get_name_from_node(node.right)
            return f"{left}_{right}"
        else:
            # For complex nodes, try to unparse if short enough
            try:
                unparsed = ast.unparse(node)
                if len(unparsed) <= 10 and unparsed.isidentifier():
                    return unparsed
            except:
                pass
            return "expr"

    def add_temp_transient(self, *args, output_index=None, **kwargs) -> tuple[str, data.Data]:
        """
        Helper shorthand method to add a transient array to the SDFG with a heuristically-generated name.
        Takes the same arguments as ``SDFG.add_temp_transient()``.

        :param args: Positional arguments for the transient array.
        :param output_index: The index of the output in the arguments to find a name for (if the result is a tuple).
        :param kwargs: Keyword arguments for the transient array.
        :return: A tuple of the name and the data descriptor of the transient array.
        """
        kwargs["find_new_name"] = True
        name = self.get_target_name(output_index)
        return self.sdfg.add_transient(name, *args, **kwargs)

    def _on_block_added(self, block: ControlFlowBlock):
        if self.last_block is not None and self.last_cfg_target == self.cfg_target:
            self.cfg_target.add_edge(self.last_block, block, dace.InterstateEdge())
        self.last_block = block

        self.last_cfg_target = self.cfg_target
        if not isinstance(block, SDFGState):
            self.current_state = None
        else:
            self.current_state = block

    def _add_state(self, label=None, is_start=False) -> SDFGState:
        state = self.cfg_target.add_state(label, is_start_block=is_start)
        self._on_block_added(state)
        return state

    def facts(self) -> symbolic.Facts:
        """Facts at the current control-flow target."""
        return self.resolver.facts_at(self.cfg_target)

    def is_read_outside_loops(self, name: str) -> bool:
        """Whether the program reads ``name`` outside the ``for`` loops that iterate over it, and outside the functions
        and comprehensions that have a ``name`` of their own."""
        pending: list[ast.AST] = list(ast.iter_child_nodes(self.program_ast))
        while pending:
            node = pending.pop()
            if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load):
                return True
            if isinstance(node, ast.For) and name in bound_names(node.target):
                pending += [node.iter, *node.orelse]
            elif isinstance(node, (ast.FunctionDef, ast.Lambda)) and name in {
                a.arg for a in ast.walk(node.args) if isinstance(a, ast.arg)
            }:
                # The ranges of a map function are the annotations of its arguments
                pending += [node.args, *(node.decorator_list if isinstance(node, ast.FunctionDef) else [])]
            elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) and any(
                name in bound_names(generator.target) for generator in node.generators
            ):
                pending += [generator.iter for generator in node.generators]
            else:
                pending += ast.iter_child_nodes(node)
        return False

    def keep_last_iterate(
        self, variable: str, loop: LoopRegion, body: ControlFlowBlock, iterator: symbolic.symbol, start: str
    ) -> SDFGState:
        """Gives the iterator its last value in the loop after the loop ends, as in Python.

        :param variable: The name of the iterator in the program. The loop may use another name.
        :param loop: The loop.
        :param body: The first block of its body.
        :param iterator: The iterator.
        :param start: The value of the iterator if no loop over it runs.
        :return: The state after the loop.
        """
        # TODO: Keep the value of the previous outer iteration if this loop does not run in the last one
        name = loop.loop_variable
        last = self.sdfg.find_new_symbol(f"{name}_last")
        dtype = iterator.declaration.dtype.to_string()
        if start.lstrip("-").isdigit():  # A bare literal would have 64 bits
            start = f"dace.{dtype}({start})"
        if variable not in self.ended_iterators and self.cfg_target is not self.sdfg:
            # The loop may not run, and a later loop over the same name reads the iterator
            self.sdfg.add_state_before(
                self.sdfg.start_block, f"init_{name}", is_start_block=True, assignments={name: f"dace.{dtype}(0)"}
            )
        before = self.cfg_target.add_state_before(loop, f"before_{loop.label}")
        [entry] = self.cfg_target.out_edges(before)
        entry.data.assignments = {last: name if variable in self.ended_iterators else start}
        loop.add_state_before(body, f"keep_{name}", is_start_block=True, assignments={last: name})
        self.ended_iterators[variable] = iterator
        return self.cfg_target.add_state_after(loop, f"after_{loop.label}", assignments={name: last})

    def _add_loop_region(
        self,
        condition_expr: str,
        label: str = "loop",
        loop_var: str | None = None,
        init_expr: str | None = None,
        update_expr: str | None = None,
        inverted: bool = False,
    ) -> LoopRegion:
        loop_region = LoopRegion(label, condition_expr, loop_var, init_expr, update_expr, inverted)
        # A compile-time-unrolled Python loop replays its body, minting the same ``for_<lineno>`` once per copy
        self.cfg_target.add_node(loop_region, ensure_unique_name=True)
        self._on_block_added(loop_region)
        return loop_region

    def _parse_arg(self, arg: Any, as_list=True):
        """Parse possible values to slices or objects that can be used in
        the SDFG API."""
        if isinstance(arg, ast.Subscript) and rname(arg) == "_":
            # TODO: Refactor to return proper symbols and not strings.
            rng = dace.subsets.Range(astutils.subscript_to_slice(arg, self.sdfg.arrays)[1])
            repldict = dict()
            for sname in rng.free_symbols:
                if sname in self.defined:
                    repldict[sname] = self.defined[sname]
            if repldict:
                rng.replace(repldict)
            result = rng.string_list()
            if as_list is False and len(result) == 1:
                return result[0]
            return result

        return arg

    def _decorator_or_annotation_params(self, node: ast.FunctionDef) -> list[tuple[str, Any]]:
        """Returns a list of parameters, either from the function parameters
        and decorator arguments or parameters and their annotations (type
        hints).

        :param node: The given function definition node.
        :return: A list of 2-tuples (name, value).
        """
        # If the arguments are defined in the decorator
        dec = node.decorator_list[0]
        if "args" in dir(dec) and len(dec.args) > 0:
            # If it's one argument of the form of ND range, e.g., "_[0:M, 0:N]"
            parg0 = self._parse_arg(dec.args[0])
            if isinstance(parg0, list):
                args = parg0
            else:
                args = [self._parse_arg(arg) for arg in dec.args]
        else:  # Otherwise, use annotations
            args = [self._parse_arg(arg.annotation, as_list=False) for arg in node.args.args]

        result = [(rname(arg), argval) for arg, argval in zip(node.args.args, args)]

        # Ensure all arguments are annotated
        if len(result) != len(node.args.args):
            raise DaceSyntaxError(self, node, f"All arguments in primitive {node.name} must be annotated")
        return result

    def _parse_subprogram(
        self, name, node, is_tasklet=False, extra_symbols=None, extra_map_symbols=None, extra_ranges=None
    ):
        extra_symbols = extra_symbols or {}
        extra_map_symbols = extra_map_symbols or set()
        map_symbols = self.map_symbols.union(extra_map_symbols)
        # A reassigned iterator is a variable
        local_vars = {k: v for k, v in self.edge_bound_symbols().items() if k not in self.variables}
        local_vars.update(self.globals)
        local_vars.update(extra_symbols)
        pv = ProgramVisitor(
            name=name,
            filename=self.filename,
            line_offset=node.lineno,
            col_offset=node.col_offset,
            global_vars=local_vars,
            constants=self.sdfg.constants,
            scope_arrays={**self.scope_arrays, **self.sdfg.arrays},
            scope_vars={
                **self.scope_vars,
                **self.variables,
            },
            map_symbols=map_symbols,
            annotated_types=self.annotated_types,
            closure=self.closure,
        )
        pv.index_ranges = {**self.index_ranges, **(extra_ranges or {})}
        # A container reaching a subprogram is the caller's, so it is not the subprogram's to allocate.
        # A view has nothing to view in there, so it stands for the container it addresses.
        for aname, desc in pv.sdfg.arrays.items():
            if isinstance(desc, data.View):
                desc = desc.as_structure() if isinstance(desc, data.StructureView) else desc.as_array()
                pv.sdfg.arrays[aname] = desc
            desc.transient = False

        try:
            nested_sdfg, nested_inputs, nested_outputs, nested_symbols = pv.parse_program(node, is_tasklet)
            # Add inputs and outputs to nested inputs/outputs
            cached_defined = self.defined

            def _container_root(name: str) -> str | None:
                # The structure itself, not the member, is the container of the enclosing scope
                if name in cached_defined:
                    return name
                root = name.split(".")[0]
                return root if root in cached_defined else None

            for s in nested_sdfg.states():
                for n in s.data_nodes():
                    root = _container_root(n.data)
                    if root is None:
                        continue
                    if s.in_degree(n) > 0 and root not in nested_outputs:
                        nested_outputs[root] = (s, Memlet.from_array(root, nested_sdfg.arrays[root]), [])
                    if s.out_degree(n) > 0 and root not in nested_inputs:
                        nested_inputs[root] = (s, Memlet.from_array(root, nested_sdfg.arrays[root]), [])
            for e in nested_sdfg.all_interstate_edges():
                for memlet in e.data.get_read_memlets(nested_sdfg.arrays):
                    root = memlet.data.split(".")[0]
                    if root not in nested_inputs:
                        nested_inputs[root] = (e.dst, Memlet.from_array(root, nested_sdfg.arrays[root]), [])

            # Remove unused non-transients from nested SDFG
            used = set(nested_inputs.keys()).union(set(nested_outputs.keys()))
            to_remove = [aname for aname, arr in nested_sdfg.arrays.items() if not arr.transient and aname not in used]
            for aname in to_remove:
                nested_sdfg.remove_data(aname, validate=False)

            return nested_sdfg, nested_inputs, nested_outputs, nested_symbols
        except SkipCall:
            raise
        except Exception:
            # Propagate line information upwards (for reporting) in case of exception
            self.current_lineinfo = pv.current_lineinfo
            raise

    def _symbols_from_params(
        self, params: list[tuple[str, str | dtypes.typeclass]], memlet_inputs: dict[str, Memlet]
    ) -> dict[str, symbolic.symbol]:
        """
        Returns a mapping between symbol names to their type, as a symbol
        object to maintain compatibility with global symbols. Used to maintain
        typed symbols in SDFG scopes (e.g., map, consume).
        """
        result = {}

        # Add map inputs first
        dyn_inputs = {}
        for name, val in memlet_inputs.items():
            if val.data in self.sdfg.arrays:
                datatype = self.sdfg.arrays[val.data].dtype
            else:
                datatype = self.scope_arrays[val.data].dtype
            dyn_inputs[name] = symbolic.symbol(name, datatype)
        result.update(dyn_inputs)

        for name, val in params:
            if isinstance(val, dtypes.typeclass):
                result[name] = symbolic.symbol(name, dtype=val)
            else:
                values = str(val).split(":")
                if len(values) in (1, 2, 3):
                    # The start and stop of the range; the step does not change the type of the iterate
                    bounds = values[:2]
                else:
                    raise DaceSyntaxError(
                        self,
                        None,
                        "Invalid number of arguments in a range iterator. "
                        "You may use up to 3 arguments (start:stop:step).",
                    )
                result[name] = symbolic.symbol(
                    name, infer_iteration_symbol_type(*bounds, symbols={**self.defined, **dyn_inputs})
                )

        return result

    def visit_FunctionDef(self, node: ast.FunctionDef):
        # Supported decorated function types: map, mapscope, consume,
        # consumescope, tasklet, program

        if len(node.decorator_list) > 1:
            raise DaceSyntaxError(self, node, "Exactly one DaCe decorator is allowed on a function")
        if len(node.decorator_list) == 0:
            dec = "dace.tasklet"
        else:
            dec_ast = node.decorator_list[0]
            dec_ast = preprocessing.ModuleResolver(self.modules, True).visit(dec_ast)
            dec = rname(dec_ast)

        # Create a new state for the statement
        state = self._add_state(f"s{node.lineno}_{node.col_offset}")

        # Define internal node for reconnection
        internal_node = None

        # Select primitive according to function type
        if dec == "dace.tasklet":  # Tasklet
            internal_node, inputs, outputs = self._parse_tasklet(state, node)

            # Add memlets
            inputs = {k: (state, v, set()) for k, v in inputs.items()}
            outputs = {k: (state, v, set()) for k, v in outputs.items()}

            self._add_dependencies(state, internal_node, None, None, inputs, outputs)

        elif dec in ("dace.map", "dace.mapscope", "dace.consume", "dace.consumescope"):
            is_tasklet = dec in ("dace.map", "dace.consume")
            is_consume = dec in ("dace.consume", "dace.consumescope")
            if not is_consume:
                params = self._decorator_or_annotation_params(node)
                params, map_inputs = self._parse_map_inputs(node.name, params, node)
                map_symbols = self._symbols_from_params(params, map_inputs)
                entry, exit = state.add_map(node.name, ndrange=params, debuginfo=self.current_lineinfo)
            else:
                (stream_name, stream_elem, PE_tuple, condition, chunksize) = self._parse_consume_inputs(node)
                params = [PE_tuple, (stream_elem, self.sdfg.arrays[stream_name].dtype)]
                map_inputs = {}
                # Processing elements run at once: an augmented assignment is a write-conflict resolution unless it
                # addresses what only its processing element writes
                map_symbols = {PE_tuple[0]}
                entry, exit = state.add_consume(
                    node.name, PE_tuple, condition, chunksize=chunksize, debuginfo=self.current_lineinfo
                )

            scope_symbols = self._symbols_from_params(params, map_inputs)
            sdfg, inputs, outputs, _ = self._parse_subprogram(
                f"{entry.label}_body" if is_tasklet else node.name,
                node,
                is_tasklet=is_tasklet,
                extra_symbols=scope_symbols,
                extra_map_symbols=map_symbols,
            )

            internal_node = state.add_nested_sdfg(
                sdfg,
                inputs.keys(),
                outputs.keys(),
                debuginfo=self.current_lineinfo,
                defined_symbols=types_in_scope(state, scope_symbols),
            )
            self._add_nested_symbols(internal_node)

            # If consume scope, inject stream inputs to the internal SDFG
            if is_consume:
                free_symbols_before = copy.copy(sdfg.free_symbols)
                self._inject_consume_memlets(
                    is_tasklet, entry, inputs, internal_node, sdfg, state, stream_elem, stream_name
                )
                # Remove symbols defined after injection
                syms_to_remove = free_symbols_before - sdfg.free_symbols
                syms_to_remove.add(stream_elem)
                for sym in syms_to_remove:
                    del internal_node.symbol_mapping[sym]
                    if sym != stream_elem or is_tasklet:  # A scope body keeps the element symbol
                        sdfg.remove_symbol(sym)

            # Connect internal node with scope/access nodes
            self._add_dependencies(state, internal_node, entry, exit, inputs, outputs, map_inputs)

        elif dec == "dace.program":  # Nested SDFG
            raise DaceSyntaxError(self, node, "Nested programs must be defined outside existing programs")
        else:
            raise DaceSyntaxError(self, node, "Unsupported function decorator")

    def _inject_consume_memlets(
        self, is_tasklet, entry, inputs, internal_node, sdfg: SDFG, state, stream_elem, stream_name
    ):
        """Inject stream inputs to subgraph when creating a consume scope."""

        # Inject element to internal SDFG arrays
        ntrans = f"consume_{stream_name}"
        ntrans, _ = sdfg.add_array(ntrans, [1], self.sdfg.arrays[stream_name].dtype, find_new_name=True)
        internal_memlet = dace.Memlet.simple(ntrans, subsets.Range.from_indices([0]))
        external_memlet = dace.Memlet.simple(stream_name, subsets.Range.from_indices([0]), num_accesses=-1)

        # A scope body uses the element as a symbol: define it from the element on entry
        if not is_tasklet:
            sdfg.add_state_before(
                sdfg.start_block, f"read_{stream_elem}", is_start_block=True, assignments={stream_elem: f"{ntrans}[0]"}
            )
        else:  # Inject to internal tasklet
            injected_node_count = 0
            for s in sdfg.states():
                for n in s.nodes():
                    if isinstance(n, nodes.Tasklet):
                        n.add_in_connector(stream_elem)
                        rnode = s.add_read(ntrans, debuginfo=self.current_lineinfo)
                        s.add_edge(rnode, None, n, stream_elem, internal_memlet)
                        injected_node_count += 1
            assert injected_node_count == 1

        # Inject to nested SDFG node
        internal_node.add_in_connector(ntrans)
        stream_node = state.add_read(stream_name, debuginfo=self.current_lineinfo)
        state.add_edge_pair(
            entry, internal_node, stream_node, external_memlet, scope_connector="stream", internal_connector=ntrans
        )

        # Mark as input so that no extra edges are added
        inputs[ntrans] = (state, None, set())

    def _parse_for_indices(self, node: ast.Expr):
        """Parses the indices of a for-loop statement

        Arguments:
            node {ast.Expr} -- Target of ast.For node

        Raises:
            DaceSyntaxError: If target is not ast.Tuple
            DaceSyntaxError: If index is not ast.Name
            DaceSyntaxError: If index ID is duplicate

        Returns:
            List[str] -- List of index IDs
        """

        if not isinstance(node, (ast.Name, ast.Tuple)):
            raise DaceSyntaxError(self, node, "Target of ast.For must be a name or a tuple")

        if isinstance(node, ast.Name):
            elts = (node,)
        else:
            elts = node.elts

        indices = []
        for n in elts:
            if not isinstance(n, ast.Name):
                raise DaceSyntaxError(self, n, "For-loop iterator must be ast.Name")
            idx_id = n.id
            if idx_id in indices:
                raise DaceSyntaxError(self, n, f"Duplicate index id ({idx_id}) in for-loop")
            indices.append(idx_id)

        return indices

    def _parse_value(self, node: ast.Name | ast.Constant):
        """Parses a value

        Arguments:
            node {Union[ast.Name, ast.Num, ast.Constant]} -- Value node

        Raises:
            DaceSyntaxError: If node is not ast.Name or ast.Num/Constant

        Returns:
            str -- Value id or number as string
        """

        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Constant):
            return str(node.value)

        result = self.visit(node)
        # A call (``PyFloor(N, 4)`` for ``N // 4``, ``PyMod``) visits to the list of its results; a bound has one
        if isinstance(node, ast.Call) and isinstance(result, list) and len(result) == 1:
            result = result[0]
        return str(result)

    def _parse_slice(self, node: ast.Slice):
        """Parses a range

        Arguments:
            node {ast.Slice} -- Slice node

        Returns:
            Tuple[str] -- Range in (from, to, step) format
        """

        return (
            self._parse_value(node.lower),
            self._parse_value(node.upper),
            self._parse_value(node.step) if node.step is not None else "1",
        )

    def _parse_map_bound(self, node: ast.AST) -> str:
        """
        Parses a bound of a map range. Array elements read by the bound are kept as subscripts, so that the map reads
        them directly as dynamic inputs (see ``_parse_map_inputs``) instead of through a copy in the enclosing scope.

        :param node: The AST of the bound.
        :return: The bound as a string.
        """

        def is_element_read(subscript: ast.Subscript) -> bool:
            # Indirect accesses (subscripts or calls within a subscript) are parsed as any other value
            return (
                isinstance(subscript.value, ast.Name)
                and isinstance(self.defined.get(subscript.value.id), data.Array)
                and not any(isinstance(n, (ast.Subscript, ast.Call)) for n in ast.walk(subscript.slice))
            )

        subscripts = [n for n in ast.walk(node) if isinstance(n, ast.Subscript)]
        if subscripts and all(is_element_read(n) for n in subscripts):
            return astutils.unparse(node)
        return self._parse_value(node)

    def _parse_map_slice(self, node: ast.Slice) -> tuple[str, str, str]:
        """
        Parses a range of a map (see ``_parse_map_bound``).

        :param node: Slice node.
        :return: Range in (from, to, step) format.
        """
        return (
            self._parse_map_bound(node.lower),
            self._parse_map_bound(node.upper),
            self._parse_map_bound(node.step) if node.step is not None else "1",
        )

    def _parse_index_as_range(self, node: Index | ast.Tuple):
        """
        Parses an index as range

        :param node: Index node
        :return: Range in (from, to, step) format
        """
        if isinstance(node, ast.Tuple):
            val = self._parse_value(node.elts)
        else:
            val = self._parse_value(node)
        return (val, val, "1")

    def _parse_for_iterator(self, node: ast.Expr):
        """Parses the iterator of a for-loop statement

        Arguments:
            node {ast.Expr} -- Iterator (iter) of ast.For node

        Raises:
            DaceSyntaxError: If iterator is not ast.Subscript
            DaceSyntaxError: If iterator type is not supported
            NotImplementedError: If iterator type is not implemented

        Returns:
            Tuple[str, List[str], List[ast.AST], Optional[ScheduleType]] --
                                                    Iterator type, iteration
                                                    ranges, and AST versions of
                                                    the ranges. If present, the
                                                    schedule type is returned.
        """

        if isinstance(node, (ast.BinOp)):
            # special case:
            # We allow iterating over binops like:
            # dace.map[0:N] @ ScheduleType
            if not isinstance(node.op, ast.MatMult):
                raise DaceSyntaxError(
                    self,
                    node,
                    "Binop in for-loop iterator is not supported, "
                    "except when using the @ operator to specify "
                    "Schedule types",
                )

            # parse schedule type
            schedule_name = preprocessing.ModuleResolver(self.modules, True).visit(node.right)
            schedule_name = rname(schedule_name)

            if schedule_name.startswith("ScheduleType."):
                # support ScheduleType.<...>
                schedule_type = schedule_name[len("ScheduleType.") :]
                schedule = getattr(dtypes.ScheduleType, schedule_type)
            else:
                # check if it's a module (e.g. dace.ScheduleType or dtypes.ScheduleType)
                modname = until(schedule_name, ".")
                if (
                    "." in schedule_name
                    and modname
                    and modname in self.globals
                    and dtypes.ismodule(self.globals[modname])
                ):
                    schedule = operator.attrgetter(schedule_name[len(modname) + 1 :])(self.globals[modname])
                elif schedule_name in self.globals:
                    schedule = self.globals[schedule_name]
                else:
                    schedule = None

                if not isinstance(schedule, dtypes.ScheduleType):
                    raise DaceSyntaxError(self, node, "RHS of dace.map @ operand must be a ScheduleType")

            node = node.left

        else:
            schedule = None

        if not isinstance(node, (ast.Call, ast.Subscript)):
            raise DaceSyntaxError(self, node, "Iterator of ast.For must be a function or a subscript")

        iter_name = preprocessing.ModuleResolver(self.modules, True).visit(node)
        iterator = rname(iter_name)

        ast_ranges = []

        if iterator not in {"range", "prange", "parrange", "dace.map"}:
            raise DaceSyntaxError(self, node, f"Iterator {iterator} is unsupported")
        if schedule is not None and iterator == "range":
            raise DaceSyntaxError(self, node, "Cannot specify schedule on range loops")
        elif iterator in ["range", "prange", "parrange"]:
            # AST nodes for common expressions
            zero = ast.parse("0").body[0]
            one = ast.parse("1").body[0]

            def visit_ast_or_value(arg):
                ast_res = self._visit_ast_or_value(arg)
                val_res = self._parse_value(ast_res)
                return val_res, ast_res

            if len(node.args) == 1:  # (par)range(stop)
                valr, astr = visit_ast_or_value(node.args[0])
                ranges = [("0", valr, "1")]
                ast_ranges = [(zero, astr, one)]
            elif len(node.args) == 2:  # (par)range(start, stop)
                valr0, astr0 = visit_ast_or_value(node.args[0])
                valr1, astr1 = visit_ast_or_value(node.args[1])
                ranges = [(valr0, valr1, "1")]
                ast_ranges = [(astr0, astr1, one)]
            elif len(node.args) == 3:  # (par)range(start, stop, step)
                valr0, astr0 = visit_ast_or_value(node.args[0])
                valr1, astr1 = visit_ast_or_value(node.args[1])
                valr2, astr2 = visit_ast_or_value(node.args[2])
                ranges = [(valr0, valr1, valr2)]
                ast_ranges = [(astr0, astr1, astr2)]
            else:
                raise DaceSyntaxError(self, node, f'Invalid number of arguments for "{iterator}"')
            if iterator in ("prange", "parrange"):
                iterator = "dace.map"
        else:
            ranges = []
            if isinstance(node.slice, (ast.Tuple, ExtSlice)):
                for s in node.slice.dims:
                    ranges.append(self._parse_map_slice(s))
            elif isinstance(node.slice, ast.Slice):
                ranges.append(self._parse_map_slice(node.slice))
            else:  # isinstance(node.slice, ast.Index) is True
                ranges.append(self._parse_index_as_range(node.slice))

        return (iterator, ranges, ast_ranges, schedule)

    def _parse_map_inputs(
        self, name: str, params: list[tuple[str, str]], node: ast.AST
    ) -> tuple[dict[str, str], dict[str, Memlet]]:
        """Parse map parameters for data-dependent inputs, modifying the
        parameter dictionary and returning relevant memlets.

        :return: A 2-tuple of (parameter dictionary, mapping from connector
                 name to memlet).
        """
        new_params = []
        map_inputs = {}
        ctr = 0
        for k, v in params:
            vsp = list(v.split(":"))
            for i, (val, vid) in enumerate(zip(vsp, "best")):
                # Walk through expression, find functions and replace with
                # variables
                repldict = {}
                symval = pystr_to_symbolic(val)
                # Arrays read through a subscript are handled below
                subscripted = {str(e.args[0]) for e in symbolic.swalk(symval) if isinstance(e, symbolic.Subscript)}

                for atom in symval.free_symbols:
                    if str(atom) in subscripted:
                        continue
                    if symbolic.issymbolic(atom, self.sdfg.constants):
                        # Check for undefined variables
                        atomstr = str(atom)
                        if atomstr not in self.defined and atomstr not in self.sdfg.arrays:
                            raise DaceSyntaxError(self, node, f'Undefined variable "{atom}"')
                        # Add to global SDFG symbols

                        # If scalar, should add dynamic map connector
                        candidate = atomstr
                        if candidate in self.variables and self.variables[candidate] in self.sdfg.arrays:
                            candidate = self.variables[candidate]
                        elif candidate in self.scope_vars and self.scope_vars[candidate] in self.sdfg.arrays:
                            candidate = self.scope_vars[candidate]

                        if candidate in self.sdfg.arrays and (
                            isinstance(self.sdfg.arrays[candidate], data.Scalar)
                            or (
                                isinstance(self.sdfg.arrays[candidate], data.Array)
                                and self.sdfg.arrays[candidate].shape == (1,)
                            )
                        ):
                            newvar = "__%s_%s%d" % (name, vid, ctr)
                            repldict[atom] = newvar
                            map_inputs[newvar] = Memlet.from_array(candidate, self.sdfg.arrays[candidate])
                            ctr += 1
                        elif candidate not in self.sdfg.symbols:
                            declare_read_symbol(self.sdfg, atomstr, self.defined[candidate])

                for expr in symbolic.swalk(symval):
                    # An array access in a bound (legacy ``arr(i)`` or ``Subscript(arr, i)``)
                    # is hoisted to a dynamic-map-input symbol reading the array.
                    if symbolic.is_sympy_userfunction(expr):
                        arr, indices = expr.func.__name__, expr.args
                    elif isinstance(expr, symbolic.Subscript):
                        arr, indices = str(expr.args[0]), expr.args[1:]
                    else:
                        continue
                    if any(symbolic.contains_sympy_functions(a) for a in indices):
                        raise DaceSyntaxError(self, node, "Indirect accesses not supported in map ranges")
                    newvar = "__%s_%s%d" % (name, vid, ctr)
                    repldict[expr] = newvar
                    # Create memlet
                    args = ",".join([str(a) for a in indices])
                    if arr in self.variables:
                        arr = self.variables[arr]
                    if not isinstance(arr, str) or arr not in self.sdfg.arrays:
                        rng = subsets.Range.from_string(args)
                        args = str(rng)
                    map_inputs[newvar] = Memlet.simple(arr, args)
                    ctr += 1
                # Replace scalars and array accesses with new variables
                if repldict:
                    val = str(symval.xreplace({k: symbolic.symbol(v) for k, v in repldict.items()}))
                vsp[i] = val

            new_params.append((k, ":".join(vsp)))

        return new_params, map_inputs

    def _parse_consume_inputs(self, node: ast.FunctionDef) -> tuple[str, str, tuple[str, str], str, str]:
        """Parse consume parameters from AST.

        :return: A 5-tuple of Stream name, internal stream name,
                 (PE index, number of PEs), condition, chunk size.
        """

        # Consume scopes in Python are defined as functions with the following
        # syntax:
        # @dace.consume(<stream name>, <number of PEs>[, <quiescence condition>,
        #               <chunk size>)
        # def func(<internal stream element name>, <internal PE index name>):

        # Parse decorator
        dec = node.decorator_list[0]
        if hasattr(dec, "args") and len(dec.args) >= 2:
            stream_name = self.visit(dec.args[0])
            num_PEs = pystr_to_symbolic(self.visit(dec.args[1]))
            if len(dec.args) >= 3:
                # TODO: Does not work if the condition uses arrays
                condition = astutils.unparse(dec.args[2])
            else:
                condition = None  # Run until stream is empty
            if len(dec.args) >= 4:
                chunksize = pystr_to_symbolic(self.visit(dec.args[3]))
            else:
                chunksize = 1
        else:
            raise DaceSyntaxError(self, node, "Consume scope decorator must contain at least two arguments")

        # Parse function
        if len(node.args.args) != 2:
            raise DaceSyntaxError(self, node, "Consume scope function must contain two arguments")

        stream_elem, PE_index = tuple(a.arg for a in node.args.args)

        return (stream_name, stream_elem, (PE_index, num_PEs), condition, chunksize)

    def _find_access(self, name: str, rng: subsets.Range, mode: str):
        for n, r, m in self.accesses:
            if n == name and m == mode:
                if r == rng:
                    return True
                facts = self.facts()
                if r.covers(rng, facts):
                    print(f"WARNING: New access {name}[{rng}] already covered by {name}[{r}]")
                elif rng.covers(r, facts):
                    print(f"WARNING: New access {name}[{rng}] covers previous access {name}[{r}]")
                return False

    def _get_array_or_closure(self, name: str) -> data.Data:
        if name in self.sdfg.arrays:
            return self.sdfg.arrays[name]
        elif name in self.scope_arrays:
            return self.scope_arrays[name]
        elif name in self.closure.closure_arrays:
            return self.closure.closure_arrays[name][1]

        raise NameError(f'Array "{name}" not found in outer scope or closure')

    def _add_dependencies(
        self,
        state: SDFGState,
        internal_node: nodes.CodeNode,
        entry_node: nodes.EntryNode,
        exit_node: nodes.ExitNode,
        inputs: DependencyType,
        outputs: DependencyType,
        map_inputs: dict[str, Memlet] = None,
        symbols: dict[str, "dace.symbol"] = dict(),
    ):
        resolver = SymbolResolver()

        # Parse map inputs (for memory-based ranges)
        if map_inputs:
            for conn, memlet in map_inputs.items():
                read_node = state.add_read(memlet.data, debuginfo=self.current_lineinfo)
                entry_node.add_in_connector(conn)
                state.add_edge(read_node, None, entry_node, conn, memlet)

        # Parse internal node inputs and indirect memory accesses
        if inputs:
            for conn, v in inputs.items():
                inner_state, memlet_or_node, inner_indices = v
                if memlet_or_node is None:  # Input already handled outside
                    continue

                if isinstance(memlet_or_node, nodes.Tasklet):
                    tasklet: nodes.Tasklet = memlet_or_node
                    # Route the tasklet's output to the internal node through a transient scalar
                    new_scalar = tasklet.label
                    if isinstance(internal_node, nodes.NestedSDFG):
                        dtype = internal_node.sdfg.arrays[conn].dtype
                    else:
                        raise SyntaxError("Cannot determine connector type for tasklet input dependency")
                    if conn in tasklet.out_connectors:
                        tasklet_conn = conn
                    else:
                        assert len(tasklet.out_connectors) == 1, (
                            "Input tasklet to nested SDFG must have exactly one output connector"
                        )
                        tasklet_conn = next(iter(tasklet.out_connectors.keys()))
                    new_scalar, _ = self.sdfg.add_scalar(new_scalar, dtype, transient=True, find_new_name=True)
                    accessnode = state.add_access(new_scalar)
                    state.add_edge(tasklet, tasklet_conn, accessnode, None, dace.Memlet.simple(new_scalar, "0"))
                    state.add_edge(accessnode, None, internal_node, conn, dace.Memlet.simple(new_scalar, "0"))
                    if entry_node is not None:
                        state.add_edge(entry_node, None, tasklet, None, dace.Memlet())
                    continue

                memlet: Memlet = copy.deepcopy(memlet_or_node)

                arr = self._get_array_or_closure(memlet.data)

                for s, r in symbols.items():
                    memlet = propagate_subset(
                        [memlet],
                        arr,
                        [s],
                        r,
                        resolver.facts_at(self.cfg_target),
                        use_dst=False,
                        defined_variables=set(),
                    )
                if _subset_has_indirection(memlet.subset, self):
                    read_node = entry_node
                    if entry_node is None:
                        read_node = state.add_read(memlet.data, debuginfo=self.current_lineinfo)
                    add_indirection_subgraph(self.sdfg, state, read_node, internal_node, memlet, conn, self)
                    continue
                if memlet.data not in self.sdfg.arrays:
                    if entry_node:
                        scope_memlet = propagate_memlet(state, memlet, entry_node, True, arr, symbols=resolver)
                    else:
                        scope_memlet = copy.deepcopy(memlet)
                    irng = memlet.subset
                    orng = copy.deepcopy(scope_memlet.subset)
                    outer_indices = []
                    for n, (i, o) in enumerate(zip(irng, orng)):
                        if i == o and n not in inner_indices:
                            outer_indices.append(n)
                        elif n not in inner_indices:
                            inner_indices.add(n)
                    # Avoid the case where all indices are outer,
                    # i.e., the whole array is carried through the nested SDFG levels.
                    if len(outer_indices) < len(irng) or irng.num_elements() == 1:
                        irng.pop(outer_indices)
                        orng.pop(outer_indices)
                        irng.offset(orng, True)
                        _rescale_by_outer_steps(irng, orng)
                    if (memlet.data, scope_memlet.subset, "w") in self.accesses:
                        vname = self.accesses[(memlet.data, scope_memlet.subset, "w")][0]
                        memlet = Memlet.simple(vname, str(irng))
                    elif (memlet.data, scope_memlet.subset, "r") in self.accesses:
                        vname = self.accesses[(memlet.data, scope_memlet.subset, "r")][0]
                        memlet = Memlet.simple(vname, str(irng))
                    elif memlet.data in self.closure.closure_arrays:
                        self.sdfg.add_datadesc(memlet.data, copy.deepcopy(arr))
                        vname = memlet.data
                        self.inputs[vname] = (state, memlet, [])
                    else:
                        name = memlet.data
                        orig_shape = orng.size()
                        shape = [d for i, d in enumerate(orig_shape) if d != 1 or i in inner_indices]
                        strides = [i for j, i in enumerate(arr.strides) if j not in outer_indices]
                        strides = [s * st for s, st in zip(strides, orng.strides())]
                        strides = [
                            s for i, (d, s) in enumerate(zip(orig_shape, strides)) if d != 1 or i in inner_indices
                        ]
                        if not shape:
                            shape = [1]
                            strides = [1]
                        # TODO: Formulate this better
                        if not strides:
                            strides = [arr.strides[-1]]
                        dtype = arr.dtype
                        if isinstance(arr, data.Stream):
                            vname, _ = self.sdfg.add_stream(f"{conn}_in_from_{name}", dtype, find_new_name=True)
                        else:
                            vname, _ = self.sdfg.add_array(
                                f"{conn}_in_from_{name}", shape, dtype, strides=strides, find_new_name=True
                            )
                        self.accesses[(name, scope_memlet.subset, "r")] = (vname, orng)
                        self.inputs[vname] = (state, scope_memlet, inner_indices)
                        memlet.data = vname
                else:
                    vname = memlet.data

                read_node = state.add_read(vname, debuginfo=self.current_lineinfo)

                if entry_node is not None:
                    state.add_memlet_path(
                        read_node, entry_node, internal_node, memlet=memlet, src_conn=None, dst_conn=conn
                    )
                else:
                    state.add_edge(read_node, None, internal_node, conn, memlet)
        elif entry_node is not None:
            state.add_nedge(entry_node, internal_node, dace.Memlet())

        # Parse internal node outputs
        if outputs:
            for conn, v in outputs.items():
                inner_state, memlet, inner_indices = v
                if memlet is None:  # Output already handled outside
                    continue

                arr = self._get_array_or_closure(memlet.data)

                for s, r in symbols.items():
                    memlet = propagate_subset(
                        [memlet], arr, [s], r, resolver.facts_at(self.cfg_target), use_dst=True, defined_variables=set()
                    )
                if _subset_has_indirection(memlet.subset, self):
                    write_node = exit_node
                    if exit_node is None:
                        write_node = state.add_write(memlet.data, debuginfo=self.current_lineinfo)
                    # A conflict-resolved output (``x >> a(1, op)[idx[i]]``) keeps its WCR on the indirected write
                    add_indirection_subgraph(
                        self.sdfg,
                        state,
                        internal_node,
                        write_node,
                        memlet,
                        conn,
                        self,
                        True,
                        with_wcr=memlet.wcr is not None,
                    )
                    continue
                inner_memlet = memlet
                if memlet.data not in self.sdfg.arrays:
                    if entry_node:
                        scope_memlet = propagate_memlet(state, memlet, entry_node, True, arr, symbols=resolver)
                    else:
                        scope_memlet = copy.deepcopy(memlet)
                    irng = memlet.subset
                    orng = copy.deepcopy(scope_memlet.subset)
                    outer_indices = []
                    for n, (i, o) in enumerate(zip(irng, orng)):
                        if i == o and n not in inner_indices:
                            outer_indices.append(n)
                        elif n not in inner_indices:
                            inner_indices.add(n)
                    # Avoid the case where all indices are outer,
                    # i.e., the whole array is carried through the nested SDFG levels.
                    if len(outer_indices) < len(irng) or irng.num_elements() == 1:
                        irng.pop(outer_indices)
                        orng.pop(outer_indices)
                        irng.offset(orng, True)
                        _rescale_by_outer_steps(irng, orng)
                    if self._find_access(memlet.data, scope_memlet.subset, "w"):
                        vname = self.accesses[(memlet.data, scope_memlet.subset, "w")][0]
                        inner_memlet = Memlet.simple(vname, str(irng))
                        inner_memlet.num_accesses = memlet.num_accesses
                        inner_memlet.dynamic = memlet.dynamic
                    elif memlet.data in self.closure.closure_arrays:
                        self.sdfg.add_datadesc(memlet.data, copy.deepcopy(arr))
                        vname = memlet.data
                        self.outputs[vname] = (state, memlet, [])
                    else:
                        name = memlet.data
                        orig_shape = orng.size()
                        shape = [d for d in orig_shape if d != 1]
                        shape = [d for i, d in enumerate(orig_shape) if d != 1 or i in inner_indices]
                        strides = [i for j, i in enumerate(arr.strides) if j not in outer_indices]
                        strides = [s * st for s, st in zip(strides, orng.strides())]
                        strides = [
                            s for i, (d, s) in enumerate(zip(orig_shape, strides)) if d != 1 or i in inner_indices
                        ]
                        if not shape:
                            shape = [1]
                            strides = [1]
                        # TODO: Formulate this better
                        if not strides:
                            strides = [arr.strides[-1]]
                        dtype = arr.dtype
                        if isinstance(arr, data.Stream):
                            vname, _ = self.sdfg.add_stream(f"{conn}_in_from_{name}", dtype, find_new_name=True)
                        else:
                            vname, _ = self.sdfg.add_array(
                                f"{conn}_in_from_{name}", shape, dtype, strides=strides, find_new_name=True
                            )
                        self.accesses[(name, scope_memlet.subset, "w")] = (vname, orng)
                        self.outputs[vname] = (state, scope_memlet, inner_indices)
                        inner_memlet.data = vname
                else:
                    vname = memlet.data
                write_node = state.add_write(vname, debuginfo=self.current_lineinfo)
                if exit_node is not None:
                    state.add_memlet_path(
                        internal_node, exit_node, write_node, memlet=inner_memlet, src_conn=conn, dst_conn=None
                    )
                else:
                    state.add_edge(internal_node, conn, write_node, None, inner_memlet)
        elif exit_node is not None:
            state.add_nedge(internal_node, exit_node, dace.Memlet())

        # After parsing and connecting the nested SDFG, ensure the data descriptors match the outer SDFG
        if isinstance(internal_node, nodes.NestedSDFG):
            dealias.integrate_nested_sdfg(internal_node.sdfg)

            # Re-propagate: connectors span whole containers
            if isinstance(entry_node, nodes.MapEntry):
                propagate_memlets_map_scope(self.sdfg, state, entry_node)
            else:
                propagate_memlets_nested_sdfg(self.sdfg, state, internal_node)

    def _add_nested_symbols(self, nsdfg_node: nodes.NestedSDFG):
        """
        Adds symbols from nested SDFG mapping values (if appear as globals)
        to current SDFG.
        """
        for mv in nsdfg_node.symbol_mapping.values():
            for sym in mv.free_symbols:
                if sym.name not in self.sdfg.symbols:
                    if sym.name in self.globals and isinstance(self.globals[sym.name], symbolic.symbol):
                        declare_program_symbol(self.sdfg, self.globals[sym.name])
                    elif sym.name in self.closure.callbacks:
                        declare_read_symbol(self.sdfg, sym.name, nsdfg_node.sdfg.symbols[sym.name])

    def _recursive_visit(
        self,
        body: list[ast.AST],
        name: str,
        lineno: int,
        parent: ControlFlowRegion,
        unconnected_last_block=True,
        extra_symbols=None,
    ) -> tuple[SDFGState, SDFGState, SDFGState, bool]:
        """Visits a subtree of the AST, creating special states before and after the visit. Returns the previous state,
        and the first and last internal states of the recursive visit. Also returns a boolean value indicating
        whether a return statement was met or not. This value can be used by other visitor methods, e.g., visit_If,
        to generate correct control flow."""
        previous_last_cfg_target = self.last_cfg_target
        previous_last_block = self.last_block
        previous_target = self.cfg_target

        self.last_block = None
        self.cfg_target = parent

        first_inner_block = self._add_state("%s_%d" % (name, lineno))

        # Add iteration variables to recursive visit
        if extra_symbols:
            old_globals = self.globals
            self.globals = copy.copy(self.globals)
            self.globals.update(extra_symbols)

        # Recursive loop processing
        return_stmt = False
        for stmt in body:
            self.visit_TopLevel(stmt)
            if isinstance(stmt, ast.Return) or isinstance(stmt, ast.Break) or isinstance(stmt, ast.Continue):
                return_stmt = True

        # Create the next state
        last_inner_block = self.last_block
        if unconnected_last_block:
            self.last_block = None
            self._add_state("end%s_%d" % (name, lineno))

        # Revert new symbols
        if extra_symbols:
            self.globals = old_globals

        # Restore previous target
        self.cfg_target = previous_target
        self.last_cfg_target = previous_last_cfg_target
        if not unconnected_last_block:
            self.last_block = previous_last_block

        return previous_last_block, first_inner_block, last_inner_block, return_stmt

    def _replace_with_global_symbols(self, expr: sympy.Expr) -> sympy.Expr:
        repldict = dict()
        for s in expr.free_symbols:
            if s.name in self.defined:
                repl = self.defined[s.name]
                # Convert strings to SymPy symbols (for SymPy 1.12)
                if isinstance(repl, str):
                    repl = sympy.Symbol(repl)
                # Filter out callables and iterables (for SymPy 1.12)
                elif repl is None or isinstance(repl, (Callable, Iterable)):
                    continue
                repldict[s] = repl
        return expr.subs(repldict)

    def visit_For(self, node: ast.For):
        # We allow three types of for loops:
        # 1. `for i in range(...)`: Creates a looping state
        # 2. `for i in parrange(...)`: Creates a 1D map
        # 3. `for i,j,k in dace.map[0:M, 0:N, 0:K]`: Creates an ND map
        # print(ast.dump(node))
        indices = self._parse_for_indices(node.target)
        iterator, ranges, ast_ranges, schedule = self._parse_for_iterator(node.iter)

        if len(indices) != len(ranges):
            raise DaceSyntaxError(self, node, "Number of indices and ranges of for-loop do not match")

        if iterator == "dace.map":
            if node.orelse:
                raise DaceSyntaxError(self, node, '"else" clause not supported on DaCe maps')
            if schedule is None:
                schedule = dtypes.ScheduleType.Default

            state = self._add_state("MapState")
            params = [(k, ":".join([str(t) for t in v])) for k, v in zip(indices, ranges)]
            params, map_inputs = self._parse_map_inputs("map_%d" % node.lineno, params, node)
            me, mx = state.add_map(
                name="%s_%d" % (self.name, node.lineno),
                ndrange=params,
                debuginfo=self.current_lineinfo,
                schedule=schedule,
            )
            # body = SDFG('MapBody')
            map_symbols = self._symbols_from_params(params, map_inputs)
            body, inputs, outputs, symbols = self._parse_subprogram(
                self.name,
                node,
                extra_symbols=map_symbols,
                extra_map_symbols=map_symbols,
                extra_ranges={
                    name: subsets.Range.from_string(rng)[0][:2] for name, rng in params if isinstance(rng, str)
                },
            )
            nsdfg_node = state.add_nested_sdfg(
                body,
                inputs.keys(),
                outputs.keys(),
                debuginfo=self.current_lineinfo,
                defined_symbols=types_in_scope(state, map_symbols),
            )
            self._add_nested_symbols(nsdfg_node)
            self._add_dependencies(state, nsdfg_node, me, mx, inputs, outputs, map_inputs, symbols)
        elif iterator == "range":
            # Create an extra typed symbol for the loop iterate
            sym_name = indices[0]
            # An existing Python variable used as iterator is written each iteration
            shadowed = self.variables.pop(sym_name) if self.variables.get(sym_name) in self.sdfg.arrays else None
            variable = shadowed
            hides_symbol = shadowed is None and sym_name in self.sdfg.symbols
            if variable is None and sym_name in self.ended_iterators:
                loop_var = self.ended_iterators[sym_name].name
            elif not names_a_symbol(sym_name):
                loop_var = self.sdfg.find_new_symbol(f"{sym_name}_0")
            else:
                loop_var = self.sdfg.find_new_symbol(sym_name) if shadowed or hides_symbol else sym_name
            start = self._replace_with_global_symbols(symbolic.pystr_to_symbolic(ranges[0][0]))
            stop = self._replace_with_global_symbols(symbolic.pystr_to_symbolic(ranges[0][1]))
            step = self._replace_with_global_symbols(symbolic.pystr_to_symbolic(ranges[0][2]))
            eoff = -1
            if (step < 0) == True:
                eoff = 1

            data_dtypes = {
                k: defined_type(v)
                for k, v in self.defined_dict().items()
                if isinstance(v, (data.Data, symbolic.symbol))
            }
            data_dtypes.update(self.sdfg.symbols)
            sym_obj = symbolic.symbol(
                loop_var,
                infer_iteration_symbol_type(ranges[0][0], ranges[0][1], ranges[0][2], symbols=data_dtypes),
            )

            extra_syms = {sym_name: sym_obj, loop_var: sym_obj}
            bound_names = {str(s) for rng in ranges[0] for s in pystr_to_symbolic(rng).free_symbols}
            iterator_type = sym_obj.declaration.dtype
            if (hides_symbol and self.is_read_outside_loops(sym_name)) or (
                variable is not None
                and (
                    variable in bound_names
                    or not isinstance(self.sdfg.arrays[variable], data.Scalar)
                    or not self.sdfg.arrays[variable].transient
                )
            ):
                if self.cfg_target is not self.sdfg and self.is_read_outside_loops(sym_name):
                    raise DaceSyntaxError(
                        self,
                        node,
                        f'The loop iterator "{sym_name}" replaces a variable or symbol of the same name inside a branch '
                        "or loop, which may not run. Rename the iterator.",
                    )
                variable, _ = self.sdfg.add_scalar(
                    f"{sym_name}_value", iterator_type, transient=True, find_new_name=True
                )
            elif variable is not None and self.is_read_outside_loops(sym_name):
                variable_type = self.sdfg.arrays[variable].dtype
                if variable_type == dtypes.bool_ or is_narrower(variable_type, iterator_type):
                    raise DaceSyntaxError(
                        self,
                        node,
                        f'The variable "{sym_name}" has type {variable_type}, which cannot hold the {iterator_type} '
                        "values of the loop iterator with the same name. Rename the iterator.",
                    )

            self.symbols[sym_obj] = subsets.Range([(start, stop + eoff, step)])

            # Add range symbols as necessary
            for rng in ranges[0]:
                symrng = pystr_to_symbolic(rng)
                for atom in symrng.free_symbols:
                    if symbolic.issymbolic(atom, self.sdfg.constants):
                        astr = str(atom)
                        # Check for undefined variables. Scalar-to-symbol promotion declares ``__sym_<scalar>`` on the
                        # SDFG without touching the visitor's scope, so a declared symbol counts as defined.
                        if (
                            astr not in self.defined
                            and astr not in self.sdfg.symbols
                            and not ("." in astr and astr in self.sdfg.arrays)
                        ):
                            raise DaceSyntaxError(self, node, 'Undefined variable "%s"' % atom)
                        # Add to global SDFG symbols if not a scalar
                        if isinstance(atom, symbolic.symbol) and not (
                            astr in self.variables or astr in self.sdfg.arrays or astr in self.sdfg.symbols
                        ):
                            declare_read_symbol(self.sdfg, astr, self.defined[astr])

            # Add loop to SDFG
            loop_cond = ">" if ((pystr_to_symbolic(ranges[0][2]) < 0) == True) else "<"
            loop_cond_expr = f"{loop_var} {loop_cond} {astutils.unparse(ast_ranges[0][1])}"
            incr = {loop_var: f"{loop_var} = {loop_var} + {astutils.unparse(ast_ranges[0][2])}"}
            self.drop_shape_versions_written_in(node)
            loop_region = self._add_loop_region(
                loop_cond_expr,
                label=f"for_{node.lineno}",
                loop_var=loop_var,
                init_expr=f"{loop_var} = {astutils.unparse(ast_ranges[0][0])}",
                update_expr=incr[loop_var],
                inverted=False,
            )

            # Add used symbols as loop inputs
            used_symbols_set = set(loop_region.used_symbols(all_symbols=True))
            used_data_descs = {
                k: v
                for k, v in self.defined_dict().items()
                if k in used_symbols_set and isinstance(v, data.Data) and not v.transient
            }
            self.inputs.update({k: (self.cfg_target, Memlet.from_array(k, v), []) for k, v in used_data_descs.items()})

            # The counter's inclusive range proves a subscript by it in bounds (see :meth:`in_bounds`), as a map
            #  parameter's does
            enclosing_range = self.index_ranges.get(sym_name)
            if variable is None and (step > 0) == True:
                self.index_ranges[sym_name] = (start, stop - 1)
            elif variable is None and (step < 0) == True:
                self.index_ranges[sym_name] = (stop + 1, start)
            try:
                body_first, first_subblock, body_last, body_returns = self._recursive_visit(
                    node.body,
                    loop_region.label,
                    node.lineno,
                    extra_symbols=extra_syms,
                    parent=loop_region,
                    unconnected_last_block=False,
                )
            finally:
                if enclosing_range is None:
                    self.index_ranges.pop(sym_name, None)
                else:
                    self.index_ranges[sym_name] = enclosing_range
            loop_region.start_block = loop_region.node_id(first_subblock)
            self._connect_break_blocks(loop_region)
            loop_end: ControlFlowBlock = loop_region
            if variable is None:
                if self.is_read_outside_loops(sym_name):
                    loop_end = self.keep_last_iterate(
                        sym_name, loop_region, first_subblock, sym_obj, astutils.unparse(ast_ranges[0][0])
                    )
            else:
                # Writes the last value back; keeps the old value if the loop never runs
                self.variables.setdefault(sym_name, variable)
                write_back = loop_region.add_state(f"{sym_name}_write_back")
                kept = self.cfg_target.add_state_before(loop_region, f"{sym_name}_keep")
                for target in OrderedSet([variable, self.variables[sym_name]]):
                    if not isinstance(self.sdfg.arrays[target], data.Scalar):
                        continue
                    tasklet = write_back.add_tasklet("write_back", {}, {"out"}, f"out = {loop_var}")
                    write_back.add_edge(
                        tasklet, "out", write_back.add_write(target), None, Memlet(data=target, subset="0")
                    )
                    if shadowed not in (None, target) and isinstance(self.sdfg.arrays[shadowed], data.Scalar):
                        kept.add_nedge(
                            kept.add_read(shadowed), kept.add_write(target), Memlet(data=shadowed, subset="0")
                        )
                loop_region.add_edge(write_back, first_subblock, dace.InterstateEdge())
                loop_region.start_block = loop_region.node_id(write_back)
            # Handle else clause
            if node.orelse:
                # A "break" also keeps the last value of the iterator
                kept_iterator = {}
                if loop_end is not loop_region:
                    [exit_edge] = self.cfg_target.out_edges(loop_region)
                    kept_iterator = dict(exit_edge.data.assignments)
                self.last_block = loop_end
                # Continue visiting body
                for stmt in node.orelse:
                    self.visit(stmt)

                # The state that all "break" edges go to
                state = self.cfg_target.add_state(f"postloop_{node.lineno}")
                if self.last_block is not None:
                    self.cfg_target.add_edge(self.last_block, state, dace.InterstateEdge())
                self.last_block = state

                self._generate_orelse(loop_region, state, kept_iterator)

                return state

            self.last_block = loop_end
        else:
            raise DaceSyntaxError(self, node, f'Unsupported for-loop iterator "{iterator}"')

    def _is_test_simple(self, node: ast.AST):
        # Fix for scalar promotion tests
        # TODO: Maybe those tests should use the SDFG API instead of the
        # Python frontend which can change how it handles conditions.
        is_test_simple = isinstance(node, _simple_ast_nodes)
        if not is_test_simple:
            if isinstance(node, ast.Compare):
                is_left_simple = isinstance(node.left, _simple_ast_nodes)
                is_right_simple = len(node.comparators) == 1 and isinstance(node.comparators[0], _simple_ast_nodes)
                if is_left_simple and is_right_simple:
                    return True
            elif isinstance(node, ast.BoolOp):
                return all(self._is_test_simple(value) for value in node.values)
        return is_test_simple

    def _visit_complex_test(self, node: ast.Expr):
        test_region = ControlFlowRegion("{}_{}".format("cond_prep", node.lineno), self.sdfg)
        inner_start = test_region.add_state("{}_start_{}".format("cond_prep", node.lineno))
        # Attached before its body is parsed: a program called in the test propagates over the whole SDFG tree
        self.cfg_target.add_node(test_region)

        p_last_cfg_target, p_last_block, p_target = self.last_cfg_target, self.last_block, self.cfg_target
        self.cfg_target, self.last_block, self.last_cfg_target = test_region, inner_start, test_region

        parsed_node = self.visit(node)
        if isinstance(parsed_node, (list, tuple)) and len(parsed_node) == 1:
            parsed_node = parsed_node[0]
        if isinstance(parsed_node, str) and parsed_node in self.sdfg.arrays:
            datadesc = self.sdfg.arrays[parsed_node]
            if isinstance(datadesc, data.Array):
                parsed_node += "[0]"

        self.last_cfg_target, self.last_block, self.cfg_target = p_last_cfg_target, p_last_block, p_target

        return parsed_node, test_region

    def _visit_test(self, node: ast.Expr) -> tuple[str, str, ControlFlowRegion | None]:
        is_test_simple = self._is_test_simple(node)

        # Visit test-condition
        if not is_test_simple:
            parsed_node, test_region = self._visit_complex_test(node)
            self._on_block_added(test_region)
        else:
            parsed_node = astutils.unparse(node)
            test_region = None

        # Generate conditions
        cond = astutils.unparse(parsed_node)
        cond_else = astutils.unparse(astutils.negate_expr(parsed_node))

        # Register any free symbols used in the condition (e.g., ``dace.symbol`` objects that appear nowhere else in
        # the program) so that they become part of the SDFG's symbols and thus of its argument list.
        self._add_symbols_from_condition(node, cond)

        return cond, cond_else, test_region

    def _add_symbols_from_condition(self, node: ast.AST, cond: str) -> None:
        """
        Adds the free symbols of a (loop or branch) condition string to the SDFG symbols, if they are not already
        defined as symbols, variables, or data containers.

        :param node: The AST node of the condition (used for error reporting).
        :param cond: The condition as a Python expression string.
        """
        try:
            symcond = pystr_to_symbolic(cond)
        except Exception:
            # Conditions that cannot be represented symbolically (e.g., involving callbacks or attributes)
            # do not introduce new symbols.
            return
        if not symbolic.issymbolic(symcond):
            return
        for atom in symcond.free_symbols:
            if not symbolic.issymbolic(atom, self.sdfg.constants):
                continue
            astr = str(atom)
            # ``None`` is represented by a placeholder symbol in symbolic expressions (e.g., ``B is None``)
            if astr == "NoneSymbol":
                continue
            # Check for undefined variables. A declared SDFG symbol counts as defined: scalar-to-symbol promotion
            # declares ``__sym_<scalar>`` without touching the visitor's scope.
            if (
                astr not in self.defined
                and astr not in self.sdfg.symbols
                and not ("." in astr and astr in self.sdfg.arrays)
            ):
                raise DaceSyntaxError(self, node, f'Undefined variable "{atom}"')
            # Add to global SDFG symbols if not a scalar
            if astr not in self.sdfg.symbols and astr not in self.variables and astr not in self.sdfg.arrays:
                declare_read_symbol(self.sdfg, astr, self.defined[astr])

    def visit_While(self, node: ast.While):
        self.drop_shape_versions_written_in(node)
        # Get loop condition expression and create the necessary states for it.
        loop_cond, _, test_region = self._visit_test(node.test)
        loop_region = self._add_loop_region(loop_cond, label=f"while_{node.lineno}", inverted=False)

        # Parse body
        self._recursive_visit(
            node.body, loop_region.label, node.lineno, parent=loop_region, unconnected_last_block=False
        )

        if test_region is not None:
            iter_end_blocks = set()
            for n in loop_region.nodes():
                if isinstance(n, ContinueBlock):
                    # If it needs to be connected back to the test region, it does no longer need to be handled
                    # specially and thus is no longer a special continue state. Add an empty state and redirect the
                    # edges leading into the continue into it.
                    replacer_state = loop_region.add_state()
                    iter_end_blocks.add(replacer_state)
                    for ie in loop_region.in_edges(n):
                        loop_region.add_edge(ie.src, replacer_state, ie.data)
                        loop_region.remove_edge(ie)
                    loop_region.remove_node(n)
            for inner_node in loop_region.nodes():
                if loop_region.out_degree(inner_node) == 0:
                    iter_end_blocks.add(inner_node)

            test_region_copy = copy.deepcopy(test_region)
            loop_region.add_node(test_region_copy)

            # Make sure the entire sub-graph of the test_region copy has proper sdfg references and that each block has
            # a unique name in the SDFG.
            loop_region.sdfg._labels = {s.label for s in loop_region.sdfg.all_control_flow_blocks()}
            for block in test_region_copy.all_control_flow_blocks():
                block.sdfg = loop_region.sdfg
                block.label = utils.find_new_name(block.label, loop_region.sdfg._labels)

            for block in iter_end_blocks:
                loop_region.add_edge(block, test_region_copy, dace.InterstateEdge())

        # Handle else clause
        if node.orelse:
            # Continue visiting body
            for stmt in node.orelse:
                self.visit(stmt)

            # The state that all "break" edges go to
            self._add_state(f"postwhile_{node.lineno}")

            postloop_block = self.last_block
            self._generate_orelse(loop_region, postloop_block, {})

        self.last_block = loop_region
        self._connect_break_blocks(loop_region)

    def _connect_break_blocks(self, loop_region: LoopRegion):
        for node, parent in loop_region.all_nodes_recursive(lambda n, _: not isinstance(n, (LoopRegion, SDFGState))):
            if isinstance(node, BreakBlock):
                for in_edge in parent.in_edges(node):
                    in_edge.data.assignments["__dace_did_break_" + loop_region.label] = "1"

    def _generate_orelse(
        self, loop_region: LoopRegion, postloop_block: ControlFlowBlock, break_assignments: dict[str, str]
    ):
        did_break_symbol = "__dace_did_break_" + loop_region.label
        for iedge in self.cfg_target.in_edges(loop_region):
            iedge.data.assignments[did_break_symbol] = "0"
        oedges = self.cfg_target.out_edges(loop_region)
        if len(oedges) > 1:
            raise DaceSyntaxError("Multiple exits to a loop with for-else syntax")

        intermediate = self.cfg_target.add_state(f"{loop_region.label}_normal_exit")
        self.cfg_target.add_edge(
            loop_region, intermediate, dace.InterstateEdge(condition=f"(not {did_break_symbol} == 1)")
        )
        oedge = oedges[0]
        self.cfg_target.add_edge(intermediate, oedge.dst, copy.deepcopy(oedge.data))
        self.cfg_target.remove_edge(oedge)
        self.cfg_target.add_edge(
            loop_region,
            postloop_block,
            dace.InterstateEdge(condition=f"{did_break_symbol} == 1", assignments=break_assignments),
        )

    def _has_loop_ancestor(self, node: ControlFlowBlock) -> bool:
        while node is not None and node is not self.sdfg:
            if isinstance(node, LoopRegion):
                return True
            node = node.parent_graph
        return False

    def visit_Assert(self, node: ast.Assert):
        """A runtime ``assert`` over the program's symbols (``h % 16 == 0``, ``k <= n``) is a symbol relation: the
        proofs use it, and the call checks it. Any other runtime assertion is skipped, as before."""
        # Every operand a symbol; a call's function (preprocessing spells ``%`` as ``PyMod``) is no operand
        functions = {id(call.func) for call in ast.walk(node.test) if isinstance(call, ast.Call)}
        names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name) and id(n) not in functions}
        relations = (
            asserted_relations(node.test) if names <= self.sdfg.symbols.keys() - self.sdfg.arrays.keys() else None
        )
        if relations is None:
            warnings.warn(
                f"Runtime assertion at line {node.lineno} could not be checked in DaCe program, skipping check."
            )
            return
        for relation in relations:
            self.sdfg.add_symbol_relation(relation)

    def visit_Break(self, node: ast.Break):
        if not self._has_loop_ancestor(self.cfg_target):
            raise DaceSyntaxError(self, node, "Break block outside loop region")
        break_block = BreakBlock(f"break_{node.lineno}")
        self.cfg_target.add_node(break_block, ensure_unique_name=True)
        self._on_block_added(break_block)

    def visit_Continue(self, node: ast.Continue):
        if not self._has_loop_ancestor(self.cfg_target):
            raise DaceSyntaxError(self, node, "Continue block outside loop region")
        continue_block = ContinueBlock(f"continue_{node.lineno}")
        self.cfg_target.add_node(continue_block, ensure_unique_name=True)
        self._on_block_added(continue_block)

    def visit_If(self, node: ast.If):
        # Generate conditions
        cond, _, _ = self._visit_test(node.test)

        # Add conditional region
        cond_block = ConditionalBlock(f"if_{node.lineno}")
        self.cfg_target.add_node(cond_block, ensure_unique_name=True)
        self._on_block_added(cond_block)

        if_body = ControlFlowRegion(cond_block.label + "_body", sdfg=self.sdfg)
        cond_block.add_branch(CodeBlock(cond), if_body)

        # Visit recursively
        self._recursive_visit(node.body, "if", node.lineno, if_body, False)

        # Process 'else'/'elif' statements
        if len(node.orelse) > 0:
            else_body = ControlFlowRegion(f"{cond_block.label}_else_{node.orelse[0].lineno}", sdfg=self.sdfg)
            cond_block.add_branch(None, else_body)
            # Visit recursively
            self._recursive_visit(node.orelse, "else", node.lineno, else_body, False)

    def _parse_tasklet(self, state: SDFGState, node: TaskletType, name=None):

        # Looking for the first argument in a tasklet annotation: @dace.tasklet(STRING HERE)
        langInf = None
        side_effects = None
        if (
            isinstance(node, ast.FunctionDef)
            and len(node.decorator_list) > 0
            and hasattr(node.decorator_list[0], "args")
            and isinstance(node.decorator_list[0].args, list)
            and len(node.decorator_list[0].args) > 0
            and hasattr(node.decorator_list[0].args[0], "value")
        ):
            langArg = node.decorator_list[0].args[0].value
            langInf = dtypes.Language[langArg]

        # Extract arguments from with statement
        if isinstance(node, ast.With):
            expr = node.items[0].context_expr
            if isinstance(expr, ast.Call):
                args = astutils.parse_function_arguments(expr, ["language", "side_effects"])
                langArg = args.get("language", None)
                side_effects = args.get("side_effects", None)
                langInf = astutils.evalnode(langArg, {**self.globals, **self.defined})
                if isinstance(langInf, str):
                    langInf = dtypes.Language[langInf]

                side_effects = astutils.evalnode(side_effects, {**self.globals, **self.defined})

        ttrans = TaskletTransformer(
            self,
            self.defined,
            self.sdfg,
            state,
            self.filename,
            lang=langInf,
            scope_vars=self.scope_vars,
            variables=self.variables,
            accesses=self.accesses,
        )
        node, inputs, outputs, self.accesses = ttrans.parse_tasklet(node, name)

        if side_effects is not None:
            node.side_effects = side_effects

        # Convert memlets to their actual data nodes
        for i in inputs.values():
            if not isinstance(i, tuple) and i.data in self.scope_vars.keys():
                i.data = self.scope_vars[i.data]
        for o in outputs.values():
            if not isinstance(o, tuple) and o.data in self.scope_vars.keys():
                o.data = self.scope_vars[o.data]
        return node, inputs, outputs

    def indirect_index_group(
        self, node: ast.AST, aname: str, indirect_indices: dict[int, str]
    ) -> tuple[str, tuple, dict[int, str]]:
        """
        Computes the shared iteration of the index arrays of a store. numpy broadcasts them against
        ONE iteration space, so all indexed dimensions take a single map parameter; a parameter each
        scatters the cartesian product, once per combination instead of once per index tuple.

        :param node: The assignment node, for error reporting.
        :param aname: The name of the array being written, for error reporting.
        :param indirect_indices: Mapping from an indexed dimension to the name of its index array.
        :return: A tuple of (shared map parameter, its range, per-dimension index expression).
        """
        extent = 1
        for indarr in indirect_indices.values():
            length = self.sdfg.arrays[indarr].shape[0]
            if length == 1:
                continue
            if extent != 1 and inequal_symbols(extent, length):
                raise IndexError(
                    f'Index arrays used to write "{aname}" could not be broadcast together: '
                    f"lengths {extent} and {length}"
                )
            extent = length
        param = f"__i{min(indirect_indices)}"
        reads = {dim: ("0" if self.sdfg.arrays[a].shape[0] == 1 else param) for dim, a in indirect_indices.items()}
        return param, (0, extent - 1, 1), reads

    def indirect_index_footprint(self, aname: str, subset: subsets.Range, dim: int) -> tuple:
        """
        Computes the memlet range of an indexed dimension of a store. The write can land anywhere in
        that dimension, so the memlet covers all of it. An index array's length is the extent of the
        indexing RESULT, not of the destination: it cut the connector short of the elements the
        indices reach, and ran off the end of a destination smaller than the index array.

        :param aname: The name of the array being written.
        :param subset: The subset the store was parsed into.
        :param dim: The indexed dimension.
        :return: The range covering that dimension.
        """
        desc = self.sdfg.arrays[aname]
        if len(desc.shape) != len(subset):
            return subset[dim]
        return (0, desc.shape[dim] - 1, 1)

    def _add_assignment(
        self,
        node: ast.Assign | ast.AugAssign,
        target: str | tuple[str, subsets.Range],
        operand: str | tuple[str, subsets.Range],
        op: str | None = None,
        boolarr: str | None = None,
        indirect_indices: dict[int, subsets.Range] | None = None,
    ):
        # TODO: Refactor these if/else blocks. Maybe
        # the subset should never be None?
        if isinstance(target, tuple):
            target_name, target_subset = target
            if target_subset is None:
                target_array = self.sdfg.arrays[target_name]
                target_subset = subsets.Range.from_array(target_array)
        else:
            target_name = target
            target_array = self.sdfg.arrays[target_name]
            target_subset = subsets.Range.from_array(target_array)
        # The write ends the value the scalar was known to hold, and the version its shape symbol was read from.
        self.symbolic_scalar_values.pop(target_name, None)
        self.shape_promotions.pop(target_name, None)
        self.forget_scalar_arithmetic(target_name)
        # A scalar a Python value created stays weak while it is assigned Python values; a declared one
        # (``dace.define_local_scalar(dace.int32)``) keeps its dtype, as a NumPy scalar would.
        was_weak = target_name in self.weak_scalars
        self.weak_scalars.discard(target_name)
        if (
            was_weak
            and op is None
            and boolarr is None
            and not indirect_indices
            and not isinstance(operand, tuple)
            and self.holds_python_value(operand)
        ):
            self.weak_scalars.add(target_name)
        if isinstance(operand, tuple):
            op_name, op_subset = operand
            if op_subset is None:
                op_array = self.sdfg.arrays[op_name]
                op_subset = subsets.Range.from_array(op_array)
        elif isinstance(operand, str) and operand in self.sdfg.arrays:
            op_name = operand
            op_array = self.sdfg.arrays[op_name]
            op_subset = subsets.Range.from_array(op_array)
        else:
            op_name = None
            op_array = None
            op_subset = subsets.Range([(0, 0, 1)])
            if symbolic.issymbolic(operand):
                for sym in operand.free_symbols:
                    # A promoted scalar's symbol is declared on the SDFG, not among the program's names
                    if str(sym) not in self.sdfg.symbols:
                        declare_read_symbol(self.sdfg, str(sym), self.defined[str(sym)])
                target_desc = self.sdfg.arrays.get(target_name)
                if (
                    op is None
                    and boolarr is None
                    and not indirect_indices
                    and isinstance(target_desc, data.Scalar)
                    and target_desc.dtype in dtypes.INTEGER_TYPES
                ):
                    self.symbolic_scalar_values[target_name] = (operand, self.cfg_target)
                operand = symbolic.symstr(operand)
        proven = self.proven_symbol_values()
        if proven:
            target_subset, op_subset = copy.deepcopy(target_subset), copy.deepcopy(op_subset)
            target_subset.replace(proven)
            op_subset.replace(proven)

        indirect_indices = indirect_indices or {}
        tasklet_code = ""
        input_memlets = {}
        output_suffix = ""
        if target_subset.num_elements() != 1:
            target_index = ",".join(["__i%d" % i for i in range(len(target_subset))])
        else:
            target_index = "0"

        # Handle boolean array access
        if boolarr is not None:
            if isinstance(boolarr, str) and boolarr in self.sdfg.arrays:  # Array
                input_memlets["__in_cond"] = Memlet(f"{boolarr}[{target_index}]")
                tasklet_code += "if __in_cond:\n    "
            else:  # Constant
                tasklet_code += f"if {boolarr}[{target_index}]:\n    "

        # Append indirect indices to input memlets as necessary
        adv_param, adv_range = None, None
        if indirect_indices:
            adv_param, adv_range, adv_reads = self.indirect_index_group(node, target_name, indirect_indices)
            outind = []
            for i in sorted(indirect_indices):
                indarr = indirect_indices[i]
                assert len(self.sdfg.arrays[indarr].shape) == 1
                input_memlets[f"__ind_{i}"] = Memlet(f"{indarr}[{adv_reads[i]}]")
                outind.append(f"__ind_{i}")
            output_suffix = f"[{', '.join(outind)}]"

        state = self._add_state(f"assign_{node.lineno}_{node.col_offset}")

        if target_subset.num_elements() != 1:
            if op_subset.num_elements() != 1:
                if len(indirect_indices) > 1:
                    raise DaceSyntaxError(
                        self,
                        node,
                        f'Writing an array into "{target_name}" through more than one index array is '
                        "not supported: the index arrays broadcast into a single axis of the indexing result, "
                        "which the per-dimension subsets of a store cannot express. Assign a scalar, or scatter "
                        "one dimension at a time",
                    )
                squeezed = copy.deepcopy(target_subset)
                squeezed.squeeze(offset=False)
                squeezed_op = copy.deepcopy(op_subset)
                squeezed_op.squeeze(offset=False)

                ssize = squeezed.size()
                osize = squeezed_op.size()

                # A whole-array copy between extents only the caller can relate (an output argument's
                # own extent symbol against one derived from the inputs) is taken as equal here; the call
                # site proves it once it binds both (``check_extent_equalities``).
                unproven = self.unproven_extents(ssize, osize, proven)
                if (
                    unproven
                    and not (indirect_indices or boolarr or op)
                    and len(ssize) == len(osize)
                    and all(deferrable_extents(s, o) for s, o in unproven)
                ):
                    defer_extent_equalities(self.sdfg, unproven)
                    unproven = []

                # A copy cannot convert: a tasklet casts each element, as numpy does
                converts = self.sdfg.arrays[target_name].dtype != self.sdfg.arrays[op_name].dtype
                if indirect_indices or boolarr or len(ssize) != len(osize) or unproven or op or converts:
                    # The target is squeezed, so size-1 axes of the stored value beyond its rank are dropped, leading
                    # ones first (``(1, 1, n)``, or ``(n, 1)`` into an ``(n, 1)`` target), and read at their start
                    op_size = op_subset.size()
                    unit = [i for i, size in enumerate(op_size) if size == 1]
                    dropped = set(unit[: max(0, len(op_size) - len(squeezed))])
                    kept = [i for i in range(len(op_size)) if i not in dropped]
                    _, all_idx_tuples, _, _, inp_idx = broadcast_to(
                        squeezed.size(), [op_size[i] for i in kept], self.sdfg.facts()
                    )

                    idx = iter(i for i, _ in all_idx_tuples)
                    target_index = ",".join(
                        next(idx) if size != 1 else str(target_subset.ranges[i][0])
                        for i, size in enumerate(target_subset.size())
                    )

                    inp_idx = inp_idx.split(",")
                    # create a fake subset that would be the input subset broadcasted to the correct size
                    missing_dimensions = squeezed.ranges[: len(all_idx_tuples) - len(inp_idx)]
                    op_dimensions = [op_subset.ranges[i] for i in kept]

                    fake_subset = dace.subsets.Range(missing_dimensions + op_dimensions)

                    # Use this fake subset to calculate the offset. Constant indices are ignored, as they do not depend
                    # on the broadcasting operation.
                    offset_indices_to_ignore = set()
                    for i, idx in enumerate(inp_idx):
                        if not symbolic.issymbolic(pystr_to_symbolic(idx)):
                            offset_indices_to_ignore.add(i)
                    fake_subset_offs_indices = [i for i in range(len(fake_subset)) if i not in offset_indices_to_ignore]
                    fake_subset.offset(squeezed, True, indices=fake_subset_offs_indices)

                    # we access the inp subset using the computed offset
                    # since the inp_subset may be missing leading dimensions, we reverse-zip-reverse
                    idx_and_subset = reversed(list(zip(reversed(inp_idx), reversed(fake_subset))))

                    walked = iter([f"{idx} + {s}" for idx, (s, _, _) in idx_and_subset])
                    reads = [str(rng[0]) if i in dropped else next(walked) for i, rng in enumerate(op_subset.ranges)]
                    inp_memlet = Memlet(f"{op_name}[{','.join(reads)}]")
                    out_memlet = Memlet(f"{target_name}[{target_index}]")
                    map_range = {
                        "__i%d" % i: f"{start}:{end}+1:{step}" for i, (start, end, step) in enumerate(squeezed)
                    }

                    if indirect_indices:
                        for i in indirect_indices:
                            out_memlet.subset[i] = self.indirect_index_footprint(target_name, target_subset, i)
                        map_range[adv_param] = adv_range

                    if op:
                        out_memlet.wcr = LambdaProperty.from_string(f"lambda x, y: {binop_expr('x', op, 'y')}")

                    if boolarr is not None:
                        inp_memlet.dynamic = True
                        out_memlet.dynamic = True

                    tasklet_code += f"__out{output_suffix} = __inp"
                    state.add_mapped_tasklet(
                        state.label,
                        map_range,
                        {"__inp": inp_memlet, **input_memlets},
                        tasklet_code,
                        {"__out": out_memlet},
                        external_edges=True,
                        debuginfo=self.current_lineinfo,
                    )

                else:
                    op1 = state.add_read(op_name, debuginfo=self.current_lineinfo)
                    op2 = state.add_write(target_name, debuginfo=self.current_lineinfo)
                    memlet = Memlet(data=target_name, subset=target_subset)
                    memlet.other_subset = op_subset
                    if op:
                        memlet.wcr = LambdaProperty.from_string(f"lambda x, y: {binop_expr('x', op, 'y')}")
                    if isinstance(self.sdfg.arrays[target_name], data.Reference):
                        e = state.add_edge(op1, None, op2, "set", memlet)
                        # Align memlet to referenced array
                        e.data = align_memlet(state, e, dst=False)
                    else:
                        state.add_nedge(op1, op2, memlet)
            else:
                memlet = Memlet(
                    "{a}[{s}]".format(a=target_name, s=",".join(["__i%d" % i for i in range(len(target_subset))]))
                )
                map_range = {
                    "__i%d" % i: f"{start}:{end}+1:{step}" for i, (start, end, step) in enumerate(target_subset)
                }

                if indirect_indices:
                    for i in indirect_indices:
                        memlet.subset[i] = self.indirect_index_footprint(target_name, target_subset, i)
                        if f"__i{i}" != adv_param:
                            map_range.pop(f"__i{i}", None)
                    map_range[adv_param] = adv_range

                if op:
                    memlet.wcr = LambdaProperty.from_string(f"lambda x, y: {binop_expr('x', op, 'y')}")
                if op_name:
                    inp_memlet = {"__inp": Memlet(f"{op_name}[{op_subset}]")}
                    tasklet_code += f"__out{output_suffix} = __inp"
                else:
                    inp_memlet = dict()
                    tasklet_code += f"__out{output_suffix} = {operand}"

                if boolarr is not None:
                    for m in inp_memlet.values():
                        m.dynamic = True
                    memlet.dynamic = True

                inp_memlet.update(input_memlets)
                state.add_mapped_tasklet(
                    state.label,
                    map_range,
                    inp_memlet,
                    tasklet_code,
                    {"__out": memlet},
                    external_edges=True,
                    debuginfo=self.current_lineinfo,
                )
        else:
            if op_subset.num_elements() != 1:
                raise DaceSyntaxError(self, node, f"Incompatible subsets {target_subset} and {op_subset}")
            if op_name:
                op1 = state.add_read(op_name, debuginfo=self.current_lineinfo)
                inp_conn = dict.fromkeys(["__inp", *input_memlets.keys()])
                tasklet_code += f"__out{output_suffix} = __inp"
            else:
                inp_conn = dict.fromkeys(input_memlets.keys())
                tasklet_code += f"__out{output_suffix} = {operand}"
            op2 = state.add_write(target_name, debuginfo=self.current_lineinfo)
            tasklet = state.add_tasklet(
                name=state.label,
                inputs=inp_conn,
                outputs={"__out": None},
                code=tasklet_code,
                debuginfo=self.current_lineinfo,
            )
            if op_name:
                inp_memlet = Memlet.simple(op_name, f"{op_subset}")
                if boolarr is not None:
                    inp_memlet.dynamic = True
                state.add_edge(op1, None, tasklet, "__inp", inp_memlet)

            out_memlet = Memlet.simple(target_name, f"{target_subset}")
            if boolarr is not None:
                out_memlet.dynamic = True
            for i in indirect_indices:
                out_memlet.subset[i] = self.indirect_index_footprint(target_name, target_subset, i)
            for cname, memlet in input_memlets.items():
                r = state.add_read(memlet.data)
                state.add_edge(r, None, tasklet, cname, memlet)

            if op:
                out_memlet.wcr = LambdaProperty.from_string(f"lambda x, y: {binop_expr('x', op, 'y')}")

            state.add_edge(tasklet, "__out", op2, None, out_memlet)

    def _add_aug_assignment(
        self,
        node: ast.Assign | ast.AugAssign,
        rtarget: str | tuple[str, subsets.Range],
        wtarget: str | tuple[str, subsets.Range],
        operand: str | tuple[str, subsets.Range],
        op: str,
        boolarr: str | None = None,
        indirect_indices: dict[int, subsets.Range] | None = None,
    ):

        # TODO: Refactor these if/else blocks. Maybe
        # the subset should never be None?
        if isinstance(rtarget, tuple):
            rtarget_name, rtarget_subset = rtarget
            if rtarget_subset is None:
                rtarget_array = self.sdfg.arrays[rtarget_name]
                rtarget_subset = subsets.Range.from_array(rtarget_array)
        else:
            rtarget_name = rtarget
            rtarget_array = self.sdfg.arrays[rtarget_name]
            rtarget_subset = subsets.Range.from_array(rtarget_array)
        if isinstance(wtarget, tuple):
            wtarget_name, wtarget_subset = wtarget
            if wtarget_subset is None:
                wtarget_array = self.sdfg.arrays[wtarget_name]
                wtarget_subset = subsets.Range.from_array(wtarget_array)
        else:
            wtarget_name = wtarget
            wtarget_array = self.sdfg.arrays[wtarget_name]
            wtarget_subset = subsets.Range.from_array(wtarget_array)
        # An update is a write too: it ends the value the scalar was known to hold, and its shape symbol's version.
        self.weak_scalars.discard(wtarget_name)
        self.symbolic_scalar_values.pop(wtarget_name, None)
        self.shape_promotions.pop(wtarget_name, None)
        self.forget_scalar_arithmetic(wtarget_name)
        if isinstance(operand, tuple):
            op_name, op_subset = operand
            if op_subset is None:
                op_array = self.sdfg.arrays[op_name]
                op_subset = subsets.Range.from_array(op_array)
        elif isinstance(operand, str) and operand in self.sdfg.arrays:
            op_name = operand
            op_array = self.sdfg.arrays[op_name]
            op_subset = subsets.Range.from_array(op_array)
        else:
            op_name = None
            op_array = None
            op_subset = subsets.Range([(0, 0, 1)])
            if symbolic.issymbolic(operand):
                for sym in operand.free_symbols:
                    # A promoted scalar's symbol is declared on the SDFG, not among the program's names
                    if str(sym) not in self.sdfg.symbols:
                        declare_read_symbol(self.sdfg, str(sym), self.defined[str(sym)])
                operand = symbolic.symstr(operand)
        proven = self.proven_symbol_values()
        if proven:
            rtarget_subset, wtarget_subset, op_subset = (
                copy.deepcopy(s) for s in (rtarget_subset, wtarget_subset, op_subset)
            )
            for subset in (rtarget_subset, wtarget_subset, op_subset):
                subset.replace(proven)

        if op in bitwise_augassign_ops:
            bitwise_args = [self.sdfg.arrays[wtarget_name]]
            if op_name is not None:
                bitwise_args.append(self.sdfg.arrays[op_name])
            elif isinstance(operand, (Number, numpy.bool_)):
                bitwise_args.append(operand)
            replacements.operators.result_type(bitwise_args, bitwise_augassign_ops[op], symbols=self.symbol_types())

        indirect_indices = indirect_indices or {}
        tasklet_code = ""
        output_suffix = ""
        input_memlets = {}
        if wtarget_subset.num_elements() != 1:
            wtarget_index = ",".join(["__i%d" % i for i in range(len(wtarget_subset))])
        else:
            wtarget_index = "0"

        # Handle boolean array access
        if boolarr is not None:
            if isinstance(boolarr, str) and boolarr in self.sdfg.arrays:  # Array
                input_memlets["__in_cond"] = Memlet(f"{boolarr}[{wtarget_index}]")
                tasklet_code += "if __in_cond:\n    "
            else:  # Constant
                tasklet_code += f"if {boolarr}[{wtarget_index}]:\n    "

        # Append indirect indices to input memlets as necessary
        adv_param, adv_range = None, None
        if indirect_indices:
            adv_param, adv_range, adv_reads = self.indirect_index_group(node, wtarget_name, indirect_indices)
            outind = []
            for i in sorted(indirect_indices):
                indarr = indirect_indices[i]
                assert len(self.sdfg.arrays[indarr].shape) == 1
                input_memlets[f"__ind_{i}"] = Memlet(f"{indarr}[{adv_reads[i]}]")
                outind.append(f"__ind_{i}")
            output_suffix = f"[{', '.join(outind)}]"

        state = self._add_state(f"augassign_{node.lineno}_{node.col_offset}")

        if wtarget_subset.num_elements() != 1:
            if op_subset.num_elements() != 1:
                if len(indirect_indices) > 1:
                    raise DaceSyntaxError(
                        self,
                        node,
                        f'Updating "{wtarget_name}" with an array through more than one index array is '
                        "not supported: the index arrays broadcast into a single axis of the indexing result, "
                        "which the per-dimension subsets of a store cannot express. Update with a scalar, or "
                        "scatter one dimension at a time",
                    )
                # We first squeeze both sides, then try to broadcast the remaining shapes together
                # This mimics numpy's behavior, where first the indices are taken (C[:i, j] -> (i,))
                # and then the operation is performed.
                sqz_wsub = copy.deepcopy(wtarget_subset)
                wsqz = sqz_wsub.squeeze()
                sqz_rsub = copy.deepcopy(rtarget_subset)
                rsqz = sqz_rsub.squeeze()
                # A size-1 dimension the operand declares is not an index artifact: numpy broadcasts against it
                # (``y += np.reshape(bias, (1, C, 1, 1))``). The operand may only lose the axes the target lost,
                # matched right-aligned the way numpy aligns operands. A sliced operand arrives as an already
                # materialized transient, so its provenance is unavailable here.
                wdropped = [i for i in range(len(wtarget_subset)) if i not in wsqz]
                # numpy aligns an operand with the result of the indexing, where an integer index already removed
                # its axis (``pf[:, corners, 0]`` is rank 2): an operand already carrying that rank drops nothing.
                if len(op_subset) == len(sqz_wsub) < len(wtarget_subset):
                    op_drop: set[int] = set()
                else:
                    shift = len(wtarget_subset) - len(op_subset)
                    op_drop = {i - shift for i in wdropped if 0 <= i - shift < len(op_subset)}
                sqz_osub = copy.deepcopy(op_subset)
                osqz = sqz_osub.squeeze([i for i in range(len(op_subset)) if i not in op_drop])
                _, all_idx_tuples, _, out_idx, inp_idx = broadcast_to(
                    sqz_wsub.size(), sqz_osub.size(), self.sdfg.facts()
                )
                # Re-add squeezed dimensions from original subset so that memlets match original arrays
                osqueezed = [i for i in range(len(op_subset)) if i not in osqz]
                wsqueezed = [i for i in range(len(wtarget_subset)) if i not in wsqz]
                rsqueezed = [i for i in range(len(rtarget_subset)) if i not in rsqz]

                # ``broadcast_to`` proved the operand broadcasts into the target and ``inp_idx`` reads each
                # broadcast axis at 0, which the mapped tasklet expresses; the copy path below cannot. The read
                # and write targets must still agree: they are the same buffer.
                if boolarr or indirect_indices or sqz_wsub.size() == sqz_rsub.size():
                    map_range = dict(all_idx_tuples)
                    in1_memlet = Memlet.simple(rtarget_name, out_idx)
                    in1_memlet.subset.unsqueeze(rsqueezed)
                    in1_memlet.subset.offset(rtarget_subset, False)
                    in2_memlet = Memlet.simple(op_name, inp_idx)
                    in2_memlet.subset.unsqueeze(osqueezed)
                    in2_memlet.subset.offset(op_subset, False)
                    out_memlet = Memlet.simple(wtarget_name, out_idx)
                    out_memlet.subset.unsqueeze(wsqueezed)
                    out_memlet.subset.offset(wtarget_subset, False)
                    if boolarr is not None:
                        in1_memlet.dynamic = True
                        out_memlet.dynamic = True

                    # Handle indirect indices
                    in1_suffix = []
                    for i in sorted(indirect_indices):
                        in1_memlet.subset[i] = self.indirect_index_footprint(rtarget_name, rtarget_subset, i)
                        in1_suffix.append(f"__ind_{i}")
                        out_memlet.subset[i] = self.indirect_index_footprint(wtarget_name, wtarget_subset, i)
                    if indirect_indices:
                        map_range[adv_param] = adv_range
                        in1_suffix = "[" + ", ".join(in1_suffix) + "]"
                    else:
                        in1_suffix = ""

                    tasklet_code += f"__out{output_suffix} = {binop_expr(f'__in1{in1_suffix}', op, '__in2')}"
                    state.add_mapped_tasklet(
                        state.label,
                        map_range,
                        {
                            "__in1": in1_memlet,
                            "__in2": in2_memlet,
                            **input_memlets,
                        },
                        tasklet_code,
                        {"__out": out_memlet},
                        external_edges=True,
                        debuginfo=self.current_lineinfo,
                    )
                else:
                    op1 = state.add_read(op_name, debuginfo=self.current_lineinfo)
                    op2 = state.add_write(wtarget_name, debuginfo=self.current_lineinfo)
                    memlet = Memlet.simple(wtarget_name, wtarget_subset)
                    memlet.other_subset = op_subset
                    if op is not None:
                        memlet.wcr = LambdaProperty.from_string(f"lambda x, y: {binop_expr('x', op, 'y')}")
                        memlet.wcr_nonatomic = True
                    state.add_nedge(op1, op2, memlet)
            else:
                in1_subset = copy.deepcopy(rtarget_subset)
                in1_subset.offset(wtarget_subset, True)
                in1_memlet = Memlet.simple(
                    rtarget_name, ",".join(["__i%d + %s" % (i, s) for i, (s, _, _) in enumerate(in1_subset)])
                )
                if op_name:
                    in2_memlet = Memlet.simple(op_name, f"{op_subset}")
                out_memlet = Memlet.simple(wtarget_name, ",".join(["__i%d" % i for i in range(len(wtarget_subset))]))
                map_range = {
                    "__i%d" % i: f"{start}:{end}+1:{step}" for i, (start, end, step) in enumerate(wtarget_subset)
                }
                if boolarr is not None:
                    in1_memlet.dynamic = True
                    out_memlet.dynamic = True

                # Handle indirect indices
                if indirect_indices:
                    for i in indirect_indices:
                        in1_memlet.subset[i] = self.indirect_index_footprint(rtarget_name, rtarget_subset, i)
                        out_memlet.subset[i] = self.indirect_index_footprint(wtarget_name, wtarget_subset, i)
                        if f"__i{i}" != adv_param:
                            map_range.pop(f"__i{i}", None)
                    map_range[adv_param] = adv_range

                if op_name:
                    inp_memlets = {"__in1": in1_memlet, "__in2": in2_memlet}
                    tasklet_code += f"__out{output_suffix} = {binop_expr(f'__in1{output_suffix}', op, '__in2')}"
                else:
                    inp_memlets = {"__in1": in1_memlet}
                    tasklet_code += f"__out{output_suffix} = {binop_expr(f'__in1{output_suffix}', op, operand)}"

                inp_memlets.update(input_memlets)

                state.add_mapped_tasklet(
                    state.label,
                    map_range,
                    inp_memlets,
                    tasklet_code,
                    {"__out": out_memlet},
                    external_edges=True,
                    debuginfo=self.current_lineinfo,
                )
        elif op_subset.num_elements() != 1:
            raise DaceSyntaxError(
                self, node, f"Incompatible subsets {rtarget_subset}, {op_subset} and {wtarget_subset}"
            )
        else:
            op1 = state.add_read(rtarget_name, debuginfo=self.current_lineinfo)
            if op_name:
                op2 = state.add_read(op_name, debuginfo=self.current_lineinfo)
                inp_conns = {"__in1": None, "__in2": None}
                tasklet_code += f"__out = {binop_expr('__in1', op, '__in2')}"
            else:
                inp_conns = {"__in1"}
                tasklet_code += f"__out = __in1 {op} {operand}"
            inp_conns |= set(input_memlets.keys())
            op3 = state.add_write(wtarget_name, debuginfo=self.current_lineinfo)
            tasklet = state.add_tasklet(
                name=state.label,
                inputs=inp_conns,
                outputs={"__out": None},
                code=tasklet_code,
                debuginfo=self.current_lineinfo,
            )
            in1_memlet = Memlet.simple(rtarget_name, f"{rtarget_subset}")
            if op_name:
                in2_memlet = Memlet.simple(op_name, f"{op_subset}")
                state.add_edge(op2, None, tasklet, "__in2", in2_memlet)
            for cname, memlet in input_memlets.items():
                r = state.add_read(memlet.data)
                state.add_edge(r, None, tasklet, cname, memlet)

            out_memlet = Memlet.simple(wtarget_name, f"{wtarget_subset}")
            if boolarr is not None:
                in1_memlet.dynamic = True
                out_memlet.dynamic = True
            state.add_edge(op1, None, tasklet, "__in1", in1_memlet)
            state.add_edge(tasklet, "__out", op3, None, out_memlet)

    def detached_reshape_source(self, name: str) -> str | None:
        """The array a materialized reshape along ``name``'s view chain was taken from, or None.

        The mark never sits on the name an assignment resolves to: binding the reshape's result to a
        caller local adds one more view on top of it, so the chain has to be walked.
        """
        seen = set()
        while name not in seen:
            if name in self.detached_reshapes:
                return self.detached_reshapes[name]
            if name not in self.views:
                return None
            seen.add(name)
            name = self.views[name][0]
        return None

    def _add_access(
        self,
        name: str,
        rng: subsets.Range,
        access_type: Literal["r", "w"],
        target: ast.Name | ast.Subscript,
        new_name: str = None,
        arr_type: data.Data = None,
    ) -> str:
        if access_type not in ("r", "w"):
            raise ValueError(f"Access type {access_type} is invalid")
        if new_name:
            var_name = new_name
        elif target:
            var_name = f"__tmp_{target.lineno}_{target.col_offset}_{access_type}"
        else:
            var_name = self.get_target_name()

        parent_name = self.scope_vars[until(name, ".")]
        if "." in name:
            struct_field = name[name.index(".") :]
            parent_name += struct_field
            scope_ndict = dace.sdfg.NestedDict(self.scope_arrays)
            parent_array = scope_ndict[parent_name]
        else:
            parent_array = self.scope_arrays[parent_name]

        has_indirection = _subset_has_indirection(rng, self) or _subset_is_local_symbol_dependent(rng, self)
        strides = list(parent_array.strides)
        if has_indirection:
            # squeezed_rng = list(range(len(rng)))
            shape = parent_array.shape
            # # TODO: Why is squeezed_rng an index in the first place?
            # squeezed_rng = subsets.Range([(i, i, 1) for i in squeezed_rng])
            nested_rng = subsets.Range.from_array(parent_array)
            non_squeezed = list(range(len(rng)))
        else:
            non_squeezed = list(range(len(rng)))
            # TODO: Need custom shape computation here
            shape = rng.size()
            nested_rng = subsets.Range([(0, s - 1, 1) for s in shape])
            for i, r in enumerate(rng.ranges):
                _, _, step = r
                if (step < 0) == True:
                    step = -step
                strides[i] *= step
        dtype = parent_array.dtype

        if arr_type is None:
            arr_type = type(parent_array)
            # Size (1,) slice of NumPy array returns scalar value
            if arr_type not in (data.Stream, data.Structure) and (shape == [1] or shape == (1,)):
                arr_type = data.Scalar
        if arr_type == data.Scalar:
            var_name, _ = self.sdfg.add_scalar(var_name, dtype, find_new_name=True)
        elif issubclass(arr_type, data.Array):
            if non_squeezed:
                strides = [strides[d] for d in non_squeezed]
            else:
                strides = [1]
            var_name, _ = self.sdfg.add_array(var_name, shape, dtype, strides=strides, find_new_name=True)
        elif arr_type == data.Stream:
            var_name, _ = self.sdfg.add_stream(var_name, dtype, find_new_name=True)
        elif arr_type == data.Structure:
            var_name = self.sdfg.add_datadesc(var_name, copy.deepcopy(parent_array), find_new_name=True)
        else:
            raise NotImplementedError(f"Data type {arr_type} is not implemented")

        self.accesses[(name, rng, access_type)] = (var_name, nested_rng)

        inner_indices = set(non_squeezed)

        state = self.current_state

        new_memlet = None
        if has_indirection:
            new_memlet = dace.Memlet.from_array(parent_name, parent_array)
            volume = rng.num_elements()
            new_memlet.volume = volume if not symbolic.issymbolic(volume) else -1
        else:
            new_memlet = dace.Memlet.simple(parent_name, rng)

        if access_type == "r":
            if has_indirection:
                self.inputs[var_name] = (state, new_memlet, inner_indices)
            else:
                self.inputs[var_name] = (state, new_memlet, inner_indices)
        elif has_indirection:
            self.outputs[var_name] = (state, new_memlet, inner_indices)
        else:
            self.outputs[var_name] = (state, new_memlet, inner_indices)

        self.variables[var_name] = var_name
        return (var_name, nested_rng)

    def _add_read_access(
        self,
        name: str,
        rng: subsets.Range,
        target: ast.Name | ast.Subscript,
        new_name: str = None,
        arr_type: data.Data = None,
    ):
        if name in self.sdfg.arrays:
            return (name, None)
        elif name in self.variables:
            return (self.variables[name], None)

        if (name, rng, "w") in self.accesses:
            new_name, new_rng = self.accesses[(name, rng, "w")]
        elif (name, rng, "r") in self.accesses:
            new_name, new_rng = self.accesses[(name, rng, "r")]
        elif name in self.scope_vars:
            new_name, new_rng = self._add_access(name, rng, "r", target, new_name, arr_type)
        else:
            raise NotImplementedError

        full_rng = subsets.Range.from_array(self.sdfg.arrays[new_name])
        if _subset_has_indirection(rng, self) or _subset_is_local_symbol_dependent(rng, self):
            new_name, new_rng = self.make_slice(new_name, rng)
        elif full_rng != new_rng:
            new_name, new_rng = self.make_slice(new_name, new_rng)
        return (new_name, new_rng)

    def _add_write_access(
        self,
        name: str,
        rng: subsets.Range,
        target: ast.Name | ast.Subscript,
        new_name: str = None,
        arr_type: data.Data = None,
    ):

        if name in self.sdfg.arrays:
            return (name, rng)
        if (name, rng, "w") in self.accesses:
            return self.accesses[(name, rng, "w")]
        elif name in self.variables:
            return (self.variables[name], rng)
        elif (name, rng, "r") in self.accesses or until(name, ".") in self.scope_vars:
            return self._add_access(name, rng, "w", target, new_name, arr_type)
        else:
            raise NotImplementedError

    def visit_NamedExpr(self, node):  # node : ast.NamedExpr
        self._visit_assign(node, node.target, None)

    def visit_Assign(self, node: ast.Assign):
        # Compute first target
        self._visit_assign(node, node.targets[0], None)
        self.record_scalar_arithmetic(node.targets[0], node.value)

        # Then, for other targets make copies
        for target in node.targets[1:]:
            assign_from_first = ast.copy_location(ast.Assign(targets=[target], value=node.targets[0]), node)
            self._visit_assign(assign_from_first, target, None)

    def visit_AnnAssign(self, node: ast.AnnAssign):
        try:
            dtype = astutils.evalnode(node.annotation, {**self.globals, **self.defined})
            if isinstance(dtype, data.Data):
                simple_type = dtype.dtype
                storage = dtype.storage
            else:
                simple_type = dtype
                storage = dtypes.StorageType.Default
            if not isinstance(simple_type, dtypes.typeclass):
                if simple_type in (int, float, complex, bool):
                    simple_type = dtypes.typeclass(simple_type)
                elif simple_type is str:
                    simple_type = dtypes.string
                else:
                    raise TypeError
        except:
            dtype = None
            storage = dtypes.StorageType.Default
            type_name = rname(node.annotation)
            warnings.warn(f"typeclass {type_name} is not supported")
        if dtype is not None:
            self.annotated_types[rname(node.target)] = dtype
            if node.value is None:  # Annotating type without assignment
                return
        results = self._visit_assign(node, node.target, None, dtype=dtype)
        if storage != dtypes.StorageType.Default:
            self.sdfg.arrays[results[0][0]].storage = storage

    def same_view(self, first: str, second: str) -> bool:
        """
        Whether two data containers see the same elements in the same shape: they are one container, or views of
        the same slice of the same data. Each subscript builds its own anonymous view, so equal slices differ by
        name only.
        """
        if first == second:
            return True
        if first not in self.views or second not in self.views:
            return False
        (first_data, first_memlet), (second_data, second_memlet) = self.views[first], self.views[second]
        arrays = self.sdfg.arrays
        return (
            arrays[first].is_equivalent(arrays[second])
            and first_memlet.subset == second_memlet.subset
            and first_memlet.other_subset == second_memlet.other_subset
            and self.same_view(first_data, second_data)
        )

    def view_already_sees(self, name: str, result: Any) -> bool:
        """Whether rebinding the view ``name`` to ``result`` is a no-op: ``name`` sees all of a container that sees
        what ``result`` does."""
        viewed, memlet = self.views[name]
        if viewed not in self.sdfg.arrays or memlet != Memlet.from_array(viewed, self.sdfg.arrays[viewed]):
            return False
        return isinstance(result, str) and result in self.sdfg.arrays and self.same_view(viewed, result)

    def _visit_assign(self, node, node_target, op, dtype=None, is_return=False):
        if isinstance(node.value, ast.Lambda):
            raise DaceSyntaxError(
                self, node, "A local lambda must have a single static binding used as a call argument"
            )
        # Get targets (elts) and results
        elts = None
        results = None
        if isinstance(node_target, (ast.Tuple, ast.List)):
            elts = list(node_target.elts)
        else:
            elts = [node_target]

        # Unpack remaining tuples in left-hand side
        tuple_found = True
        while tuple_found:
            tuple_found = False
            for i, target in enumerate(elts):
                if isinstance(target, (ast.Tuple, ast.List)):
                    # Extend elts with the elements of the tuple/list
                    elts = elts[:i] + target.elts + elts[i + 1 :]
                    tuple_found = True
                    break

        results = []
        if isinstance(node.value, (ast.Tuple, ast.List)):
            for i, n in enumerate(node.value.elts):
                self.default_output_index = i
                results.extend(self._gettype(n))
            self.default_output_index = 0
        else:
            rval = self._gettype(node.value)
            if (
                len(elts) > 1
                and len(rval) == 1
                and rval[0][1] == data.Array
                and rval[0][0] in self.sdfg.arrays
                and self.sdfg.arrays[rval[0][0]].shape[0] == len(elts)
            ):
                # In the case where the rhs is an array (not being accessed with a slice) of exactly the same length as
                # the number of elements in the lhs, the array can be expanded with a series of slice/subscript accesses
                # to constant indexes (according to the number of elements in the lhs). These expansions can then be
                # used to perform an unpacking assignment, similar to what Python does natively.
                for i in range(len(elts)):
                    const_node = ast.Constant(i)
                    ast.copy_location(const_node, node)
                    slice_node = ast.Subscript(rval[0][0], const_node, ast.Load)
                    ast.copy_location(slice_node, node)
                    results.extend(self._gettype(slice_node))
            else:
                results.extend(rval)

        if len(results) != len(elts):
            raise DaceSyntaxError(self, node, "Function returns %d values but %d provided" % (len(results), len(elts)))

        defined_vars = {**self.variables, **self.scope_vars}
        defined_arrays = dace.sdfg.NestedDict({**self.sdfg.arrays, **self.scope_arrays})

        for target, (result, _) in zip(elts, results):
            name = rname(target)
            tokens = name.split(".")
            name = tokens[0]
            tokens.pop(0)
            true_name = None
            true_array = None

            if name in defined_vars:
                # Handle complex object assignment (e.g., A.flat[:])
                if isinstance(target, ast.Subscript):  # In case of nested subscripts, find the stored container
                    last_subscript = storing_subscript(target)
                if isinstance(target, ast.Subscript) and not isinstance(last_subscript.value, ast.Name):
                    store_target = astutils.copy_tree(last_subscript.value)
                    # An attribute becomes a store; a sliced subscript is read as the view it aliases
                    if not isinstance(store_target, ast.Subscript):
                        for n in ast.walk(store_target):  # Recursively make attributes into stores
                            if hasattr(n, "ctx"):
                                n.ctx = ast.Store()
                    true_name = self.visit(store_target)
                    # Refresh defined variables and arrays
                    defined_vars = {**self.variables, **self.scope_vars}
                    defined_arrays = dace.sdfg.NestedDict({**self.sdfg.arrays, **self.scope_arrays})
                else:
                    true_name = defined_vars[name]
                    while len(tokens):
                        true_name = true_name + "." + tokens.pop(0)
                        if true_name not in defined_arrays:
                            break
                    if tokens:  # The non-struct remainder will be considered an attribute
                        attribute_name = ".".join(tokens)
                        raise DaceSyntaxError(
                            self, target, f'Cannot assign to attribute "{attribute_name}" of variable "{true_name}"'
                        )

                true_array = defined_arrays[true_name]

            if op is not None or isinstance(target, ast.Subscript):
                reshaped_from = self.detached_reshape_source(true_name)
                if reshaped_from is not None:
                    raise DaceSyntaxError(
                        self,
                        target,
                        f'Cannot write through "{name}": its reshape of "{reshaped_from}" is not '
                        "provably expressible as a view of that array's layout, so it was materialized and "
                        "the write would not reach the source. Reshape a contiguous copy explicitly, or write "
                        "to the source directly.",
                    )

            # If type was already annotated
            if dtype is None and name in self.annotated_types:
                dtype = self.annotated_types[name]

            if isinstance(target, ast.Attribute) and until(name, ".") in self.globals:
                raise DaceSyntaxError(
                    self,
                    target,
                    f'Cannot assign value to global attribute or field "{name}". '
                    "Please define it prior to calling the function/method.",
                )

            # Special case: Assignment is not necessary as the target name is used in the internal expression
            if true_name == result and op is None:
                continue

            if (
                not is_return
                and isinstance(target, ast.Name)
                and true_name
                and not op
                and not isinstance(true_array, data.Scalar)
                and not (true_array.shape == (1,))
            ):
                if true_name in self.views:
                    if self.view_already_sees(true_name, result):
                        continue
                    raise DaceSyntaxError(self, target, f'Cannot reassign View "{name}"')
                if (
                    isinstance(result, str)
                    and result in self.sdfg.arrays
                    and self.sdfg.arrays[result].is_equivalent(true_array)
                ):
                    # Skip error if the arrays are defined exactly in the same way.
                    # Change target to a full-range subscript.
                    target = ast.parse(f"{name}[:]").body[0].value
                    target = ast.copy_location(target, node_target)
                    assert isinstance(target, ast.Subscript)
                elif (
                    isinstance(result, str)
                    and result in self.sdfg.arrays
                    and self.sdfg.arrays[result].transient
                    and self.rebinds_like_python(true_name, true_array)
                ):
                    # Python rebinds the name: ``U = U * sign`` with a float64 ``sign`` makes ``U`` float64
                    self.variables[name] = result
                    defined_vars[name] = result
                    continue
                else:
                    raise DaceSyntaxError(self, target, f'Cannot reassign value to variable "{name}"')

                # If the target is a view, we can't assign two different arrays to it
                if isinstance(result, str) and true_name in self.views and self.views[true_name][0] != result:
                    raise DaceSyntaxError(
                        self,
                        target,
                        f'Cannot assign array "{result}" to view "{name}" because it is already assigned to array "{self.views[true_name][0]}".',
                    )

            if is_return and true_name:
                if (
                    isinstance(result, str)
                    and result in self.sdfg.arrays
                    and not _is_equivalent(self.sdfg.arrays[result], true_array)
                ):
                    raise DaceSyntaxError(
                        self,
                        target,
                        "Return values of a data-centric function must always have the same type and shape",
                    )

            if not true_name and (op or isinstance(target, ast.Subscript)):
                raise DaceSyntaxError(self, target, f'Variable "{name}" used before definition')

            if (
                not true_name
                and isinstance(target, ast.Name)
                and op is None
                and oprepo.Replacements.has_methods(type(result))
            ):
                # A local alias of an object with replacement methods (``comm = MPI.COMM_WORLD``) acts as a global
                self.globals[name] = result
                continue

            new_data, rng = None, None
            dtype_keys = tuple(dtypes.dtype_to_typeclass().keys())
            if not (
                result in self.sdfg.symbols
                or symbolic.issymbolic(result)
                or isinstance(result, dtype_keys)
                or (isinstance(result, str) and result in self.sdfg.arrays)
            ):
                raise DaceSyntaxError(
                    self, node, "In assignments, the rhs may only be data, numerical/boolean constants and symbols"
                )
            if not true_name:
                if result in self.sdfg.symbols or symbolic.issymbolic(result) or isinstance(result, dtype_keys):
                    if result in self.sdfg.symbols:
                        rtype = self.sdfg.symbols[result]
                    elif symbolic.issymbolic(result):
                        rtype = sym_type(result, self.symbol_types())
                    else:
                        rtype = type(result)
                    if name.startswith("__return"):
                        true_name, new_data = self.add_temp_transient([1], rtype)
                    else:
                        true_name = name
                        if dtype:
                            ttype = dtype
                        else:
                            ttype = rtype
                        true_name, new_data = self.sdfg.add_scalar(true_name, ttype, transient=True, find_new_name=True)
                        if not dtype:
                            # Bound to a Python value with no declared dtype: a Python variable
                            self.weak_scalars.add(true_name)
                    self.variables[name] = true_name
                    defined_vars[name] = true_name
                if (
                    isinstance(result, str)
                    and result in self.sdfg.arrays
                    and isinstance(self.sdfg.arrays[result], data.DistributedDescriptor)
                ):
                    self.variables[name] = result
                    defined_vars[name] = result
                    continue
                elif isinstance(result, str) and result in self.sdfg.arrays:
                    result_data = self.sdfg.arrays[result]
                    if name.startswith("__return") and isinstance(result_data, data.Scalar):
                        true_name, new_data = self.add_temp_transient([1], result_data.dtype)
                        self.variables[name] = true_name
                        defined_vars[name] = true_name
                    elif name in self.annotated_types and isinstance(self.annotated_types[name], data.Reference):
                        desc = copy.deepcopy(self.annotated_types[name])
                        desc.transient = True
                        true_name = self.sdfg.add_datadesc(name, desc, find_new_name=True)
                        self.variables[name] = true_name
                        defined_vars[name] = true_name
                    elif not name.startswith("__return") and (
                        isinstance(result_data, data.View)
                        or (not result_data.transient and isinstance(result_data, data.Array))
                    ):
                        new_data = data.View.view(result_data)
                        true_name = self.sdfg.add_datadesc(result, new_data, find_new_name=True)
                        self.views[true_name] = (result, Memlet.from_array(result, result_data))
                        self.variables[name] = true_name
                        defined_vars[name] = true_name
                        continue
                    elif (
                        not result_data.transient
                        or result in self.sdfg.constants_prop
                        or (isinstance(result_data, data.Scalar) and result in defined_vars.values())
                    ):
                        # Scalars rebind in Python instead of being mutated in place, so ``b = a`` must copy the
                        # value. Arrays keep aliasing, which is what NumPy does. The copy binds to a descriptor
                        # named after the variable: an anonymous ``__tmp{N}`` collides with the temporaries a
                        # nested scope mints from its own counter, and the nested one shadows it.
                        # Only a container that some name already holds needs the copy: an unbound intermediate
                        # (``b = abs(a[i])``) has no second handle to corrupt, and copying it buries the
                        # expression behind a state boundary where scalar-to-symbol promotion cannot fold it.
                        true_name, new_data = _add_transient_data(
                            self, self.sdfg, result_data, dtype, default_name=name
                        )
                        self.variables[name] = true_name
                        defined_vars[name] = true_name
                    else:
                        self.variables[name] = result
                        defined_vars[name] = result
                        continue

            boolarr = None
            indirect_indices = None
            if new_data:
                rng = rng or dace.subsets.Range.from_array(new_data)
            else:
                true_target = astutils.copy_tree(target)
                nslice = None
                if isinstance(target, ast.Name):
                    true_target.id = true_name
                elif isinstance(target, ast.Subscript):
                    # In case of nested subscripts, find the stored container and modify it to the new name
                    last_subscript = storing_subscript(true_target)
                    last_subscript.value = ast.copy_location(
                        ast.Name(id=true_name, ctx=ast.Store()), last_subscript.value
                    )

                    # Visit slice contents
                    nslice = self._parse_subscript_slice(true_target.slice)

                defined_arrays = dace.sdfg.NestedDict({**self.sdfg.arrays, **self.scope_arrays, **self.defined})
                expr: MemletExpr = ParseMemlet(self, defined_arrays, true_target, nslice)

                # TODO: Use _create_output_shape_from_advanced_indexing
                rng = expr.subset

                # Figure out whether the target subcript is an array-index
                # indirection or a boolean array
                if expr.arrdims:
                    indirect_indices = {}
                    for i, arr in expr.arrdims.items():
                        if isinstance(arr, str):
                            if arr in self.sdfg.arrays:
                                desc = self.sdfg.arrays[arr]
                                if desc.dtype == dtypes.bool:
                                    boolarr = arr
                            elif arr in self.sdfg.constants:
                                desc = self.sdfg.constants[arr]
                                if desc.dtype == numpy.bool_:
                                    boolarr = arr
                            else:
                                raise IndexError(f'Array index "{arr}" undefined')
                            if boolarr is None:
                                if len(desc.shape) > 1:
                                    raise NotImplementedError("Multi-dimensional index arrays not yet supported")
                                indirect_indices[i] = arr
                        elif isinstance(arr, (list, tuple)):
                            carr = numpy.array(arr, dtype=dtypes.typeclass(int).type)
                            cname = self.sdfg.find_new_constant(f"__ind{i}_{true_name}")
                            self.sdfg.add_constant(cname, carr)
                            # Add constant to descriptor repository
                            self.sdfg.add_array(
                                cname, carr.shape, dtypes.dtype_to_typeclass(carr.dtype.type), transient=True
                            )
                            if numpy.array(arr).dtype == numpy.bool_:
                                boolarr = cname
                            else:
                                indirect_indices[i] = cname

                if boolarr is not None and indirect_indices:
                    raise IndexError("Boolean array indexing cannot be combined with indirect access")

                # An integer index drops an axis, but the indirection below numbers dims against the
                # full-rank array. Only a dropped axis BEFORE an index array shifts that numbering,
                # so the write lands on the wrong axis; a trailing one leaves it alone. An index
                # array and a slice both keep their axis, which is why neither is at issue here.
                if indirect_indices:
                    kept = set(expr.slice_dims or []) | set(indirect_indices)
                    last_indirect = max(indirect_indices)
                    if any(dim not in kept for dim in range(last_indirect)):
                        raise DaceSyntaxError(
                            self,
                            node,
                            "An index array preceded by an integer index is not supported when assigning; "
                            "give the earlier axis a slice instead",
                        )

            new_name, new_rng = true_name, rng

            # Change the range in case indirect indices are used. The index arrays broadcast into
            # ONE axis of the indexing result, so only the first indexed dimension carries that
            # extent; the rest keep the array's own, which is what the write can reach.
            if indirect_indices:
                adv_rng = self.indirect_index_group(node, new_name, indirect_indices)[1]
                new_rng[min(indirect_indices)] = adv_rng

            # Self-copy check
            if result in self.views and new_name == self.views[result][1].data:
                read_rng = self.views[result][1].subset
                needs_copy = new_rng.intersects(read_rng, self.facts()) is not symbolic.Truth.FALSE
                if needs_copy:
                    view = self.sdfg.arrays[result]
                    cname, carr = self.sdfg.add_transient(result, view.shape, view.dtype, find_new_name=True)
                    self._add_state(f"copy_from_view_{node.lineno}")
                    rnode = self.current_state.add_read(result, debuginfo=self.current_lineinfo)
                    wnode = self.current_state.add_read(cname, debuginfo=self.current_lineinfo)
                    self.current_state.add_nedge(rnode, wnode, Memlet.from_array(cname, carr))
                    result = cname

            # Strict independent access check for augmented assignments
            if op:
                independent = False
                if not _subset_is_local_symbol_dependent(new_rng, self):
                    independent = True
                    if self.map_symbols:
                        if not Config.get_bool("frontend", "avoid_wcr"):
                            independent = False
                        else:
                            for s in self.map_symbols:
                                if s not in new_rng.free_symbols:
                                    independent = False
                                    break

            # Handle output indirection
            output_indirection = None
            if _subset_has_indirection(rng, self):
                output_indirection = self.cfg_target.add_state("wslice_%s_%d" % (new_name, node.lineno))
                wnode = output_indirection.add_write(new_name, debuginfo=self.current_lineinfo)
                memlet = Memlet(data=new_name, subset=str(rng))
                # Dependent augmented assignments need WCR in the
                # indirection edge.
                with_wcr = False
                if op and not independent:
                    memlet.wcr = LambdaProperty.from_string(f"lambda x, y: {binop_expr('x', op, 'y')}")
                    with_wcr = True
                    # WCR not needed in the assignment edge any longer.
                    op = None
                tmp = self.sdfg._find_new_name(self.get_target_name())
                ind_name = add_indirection_subgraph(
                    self.sdfg, output_indirection, None, wnode, memlet, tmp, self, True, with_wcr=with_wcr
                )
                wtarget = ind_name
            else:
                wtarget = (new_name, new_rng)

            # Handle augassign input indirection
            # (only needed for independent augmented assignments)
            if op and independent:
                if _subset_has_indirection(rng, self):
                    self._add_state("rslice_%s_%d" % (new_name, node.lineno))
                    rnode = self.current_state.add_read(new_name, debuginfo=self.current_lineinfo)
                    memlet = Memlet(data=new_name, subset=str(rng))
                    tmp = self.sdfg._find_new_name(self.get_target_name())
                    ind_name = add_indirection_subgraph(self.sdfg, self.current_state, rnode, None, memlet, tmp, self)
                    rtarget = ind_name
                else:
                    rtarget = (new_name, new_rng)

            # Generate subgraph for assignment
            if op and independent:
                self._add_aug_assignment(node, rtarget, wtarget, result, op, boolarr, indirect_indices)
            else:
                self._add_assignment(node, wtarget, result, op, boolarr, indirect_indices)

            # Connect states properly when there is output indirection
            if output_indirection:
                self.cfg_target.add_edge(self.last_block, output_indirection, dace.sdfg.InterstateEdge())
                self.last_block = output_indirection

        return results

    def visit_AugAssign(self, node: ast.AugAssign):
        self._visit_assign(node, node.target, augassign_ops[type(node.op).__name__])

    def _get_keyword_value(self, keywords: list[ast.keyword], arg: str):
        """Finds a keyword in list and returns its value

        Arguments:
            keywords {List[ast.keyword]} -- Keyword list
            arg {str} -- Keyword ID

        Raises:
            DaceSyntaxError: If keyword is not found

        Returns:
            Any -- Keyword value
        """

        for kword in keywords:
            if kword.arg == arg:
                return kword.value

        raise DaceSyntaxError(self, keywords, f"Keyword {arg} not found")

    def _parse_shape(self, node: ast.List | ast.Tuple | ast.Attribute):
        """Parses the shape of an array

        Arguments:
            node {Union[ast.List, ast.Tuple, ast.Attribute]} -- Shape node

        Raises:
            DaceSyntaxError: If shape node is ast.Attribute, but the attribute is not a shape
            DaceSyntaxError: If shape node is neither a list/tuple nor an attribute

        Returns:
            List[Union[str, int, dace.symbol]] -- Shape
        """

        if isinstance(node, (ast.List, ast.Tuple)):
            shape = [self._parse_value(length) for length in node.elts]
        elif isinstance(node, ast.Attribute):
            if node.attr != "shape":
                raise DaceSyntaxError(self, node, f"Attribute {rname(node)} is not shape")
            shape = self.scope_arrays[node.value.id].shape
        else:
            raise DaceSyntaxError(
                self,
                node,
                "Array shape must either be a list of dimension lengths or  the shape attribute of another array.",
            )

        return shape

    def _parse_dtype(self, node: ast.Attribute):
        """Parses the dtype of an array

        Arguments:
            node {ast.Attribute} -- Dtype node

        Raises:
            DaceSyntaxError: If dtype node is an ast.Attribute, but the attribute is not a dtype
            DaceSyntaxError: If dtype node is not ast.Attribute

        Returns:
            Any -- Dtype
        """

        if isinstance(node, ast.Attribute):
            if node.value.id in {"dace", "numpy"}:
                dtype = getattr(self.globals[node.value.id], node.attr)
            elif node.attr != "dtype":
                raise DaceSyntaxError(self, node, f"Attribute {rname(node)} is not dtype")
            else:
                dtype = self.scope_arrays[node.value.id].dtype
        else:
            raise DaceSyntaxError(
                self, node, "Array dtype must either be a dace/numpy type or  the dtype attribute of another array."
            )

        return dtype

    def _parse_ndarray(self, node: ast.Call):
        """Parses a call to numpy.ndarray

        Arguments:
            node {ast.Call} -- Call node

        Returns:
            Tuple[shape, dtype] -- Shape and dtype of the array
        """

        num_args = len(node.args)
        # num_kwargs = len(node.keywords)

        if num_args == 0:
            shape_node = self._get_keyword_value(node.keywords, "shape")
            shape = self._parse_shape(shape_node)
            dtype_node = self._get_keyword_value(node.keywords, "dtype")
            dtype = self._parse_dtype(dtype_node)
        elif num_args == 1:
            shape_node = node.args[0]
            shape = self._parse_shape(shape_node)
            dtype_node = self._get_keyword_value(node.keywords, "dtype")
            dtype = self._parse_dtype(dtype_node)
        elif num_args >= 2:
            shape_node = node.args[0]
            shape = self._parse_shape(shape_node)
            dtype_node = node.args[1]
            dtype = self._parse_dtype(dtype_node)

        return (shape, dtype)

    def _parse_function_arg(self, arg: ast.AST, as_shape: bool = False):
        """One call argument. ``as_shape`` marks the argument that is an array shape.

        A shape is symbolic, not data: visited as an ordinary expression, ``np.empty(lp + 1)`` becomes one opaque
        symbol ``__sym_lp_plus_1`` while a slice bound over the same scalar keeps ``__sym_lp + 1``, and a copy between
        the two is refused. Promoting the leaves gives both spellings one form.
        """
        if as_shape:
            if isinstance(arg, (ast.Tuple, ast.List)):
                return [self._parse_function_arg(element, as_shape=True) for element in arg.elts]
            folded = self.slice_bound_over_promoted_leaves(arg)
            if folded is not None:
                return folded
        elif isinstance(arg, (ast.Tuple, ast.List)) and any(isinstance(element, ast.Call) for element in arg.elts):
            # A call inside the literal (``np.concatenate((np.zeros_like(x), y))``) is its result, not a list of it
            elements = [
                self._parse_function_arg(element) if isinstance(element, ast.Call) else self.visit(element)
                for element in arg.elts
            ]
            return tuple(elements) if isinstance(arg, ast.Tuple) else elements
        # Obtain a string representation
        result = self.visit(arg)
        if isinstance(result, (list, tuple)) and len(result) == 1:
            # The value of an expression (e.g., a constant that ``i % 1`` folds to), not a list or tuple argument
            if isinstance(result[0], (str, slice)) or not isinstance(arg, (ast.List, ast.Tuple)):
                return result[0]
        return result

    def parse_call_argument(self, arg: ast.AST, as_shape: bool, element_copies: list[tuple[ast.Subscript, str]]):
        """One call argument, parsed as by ``_parse_function_arg``. An array element (``A[i]``) becomes a scalar
        holding a copy of its value; the pair of its subscript and that scalar is appended to ``element_copies``."""
        if not isinstance(arg, ast.Subscript):
            return self._parse_function_arg(arg, as_shape=as_shape)
        target, known = copy.deepcopy(arg), len(self.sdfg.arrays)
        result = self._parse_function_arg(arg, as_shape=as_shape)
        # Only a scalar this argument created is a copy (a subscripted tuple may name an existing scalar)
        if isinstance(result, str) and result in itertools.islice(self.sdfg.arrays, known, None):
            desc = self.sdfg.arrays[result]
            if isinstance(desc, data.Scalar) and not isinstance(desc, data.View):
                element_copies.append((target, result))
        return result

    def written_after_copy(self, name: str) -> bool:
        """Whether the scalar ``name``, which holds a copy of an array element, is written again after that copy."""
        writes = 0
        for state in self.sdfg.states():
            writes += sum(1 for n in state.data_nodes() if n.data == name and state.in_degree(n) > 0)
        return writes > 1

    def parse_window_argument(self, arg: ast.AST, written: bool):
        """One argument of a call to a replacement that takes windows.

        An array, or a slice of one, becomes the pair ``(container, subset)``: the container in the SDFG being built that
        holds the data, which is a connector of it when the array lives outside this scope, and the range of the
        container the argument names. Any other argument is parsed as usual.

        :param arg: The argument of the call.
        :param written: Whether the replacement writes the argument.
        """
        subscripted = isinstance(arg, ast.Subscript) and isinstance(arg.value, ast.Name)
        if not subscripted and not isinstance(arg, ast.Name):
            return self._parse_function_arg(arg)
        name = rname(arg)
        true_name = {**self.variables, **self.scope_vars}.get(name, name)
        defined_arrays = {**self.sdfg.arrays, **self.scope_arrays, **self.defined.materialize()}
        if not isinstance(defined_arrays.get(true_name), data.Array):
            return self._parse_function_arg(arg)
        true_node = copy.deepcopy(arg)
        (true_node.value if subscripted else true_node).id = true_name
        expr: MemletExpr = ParseMemlet(
            self, defined_arrays, true_node, self._parse_subscript_slice(arg.slice) if subscripted else None
        )
        subset = expr.subset
        if expr.arrdims:
            raise DaceSyntaxError(self, arg, "A window passed to a call cannot be indexed by an array")
        access = self._add_write_access if written else self._add_read_access
        container, local_subset = access(name, subset, arg)
        return container, subset if local_subset is None else local_subset

    def _is_inputnode(self, sdfg: SDFG, name: str):
        visited_data = set()
        for state in sdfg.states():
            visited_state_data = set()
            for node in state.nodes():
                if isinstance(node, nodes.AccessNode):
                    if node.data == name or ("." in node.data and node.data.split(".")[0] == name):
                        visited_state_data.add(node.data)
                        if node.data not in visited_data and state.in_degree(node) == 0:
                            return True
            visited_data = visited_data.union(visited_state_data)

    def _is_outputnode(self, sdfg: SDFG, name: str):
        for state in sdfg.states():
            for node in state.nodes():
                if isinstance(node, nodes.AccessNode):
                    if node.data == name or ("." in node.data and node.data.split(".")[0] == name):
                        if state.in_degree(node) > 0:
                            return True

    def _get_sdfg(self, value: Any, args: tuple[Any], kwargs: dict[str, Any]) -> SDFG:
        if isinstance(value, SDFG):  # Already an SDFG
            return value
        if hasattr(value, "__sdfg__"):  # Object that can be converted to SDFG
            return value.__sdfg__(*args, **kwargs)
        return None

    def _has_sdfg(self, value: Any) -> bool:
        return isinstance(value, SDFG) or hasattr(value, "__sdfg__")

    def _eval_arg(self, arg: str | Any, constant: bool = False) -> Any:
        if not isinstance(arg, str):
            if not constant and symbolic.issymbolic(arg) and not isinstance(arg, symbolic.symbol):
                # Passes an expression as a scalar typed by this program's symbols
                return data.Scalar(symbolic.symtype(arg, self.symbol_types()))
            return arg
        if arg in self.defined:
            return self.defined[arg]
        if arg in self.sdfg.arrays:
            return self.sdfg.arrays[arg]
        if arg in self.sdfg.symbols:
            return self.sdfg.symbols[arg]
        return arg

    def _assert_arg_constant(self, node: ast.Call, aname: str, aval: ast.AST | Any, parsed: tuple[str, Any]):
        """
        Checks if given argument is constant. If not, raises a DaceSyntaxError exception.

        :param node: AST node of the call (used for exception).
        :param aname: Argument name.
        :param aval: AST (or visited) value of the argument.
        :param parsed: A 2-tuple of the parsed argument.
        :raises: DaceSyntaxError if argument is not constant.
        """
        # If constant in AST
        if isinstance(aval, ast.Constant):
            return
        # If a constant value (non-AST) is given during parsing
        if not isinstance(parsed[1], str) or parsed[0] != parsed[1]:
            return

        raise DaceSyntaxError(
            self, node, f'Argument "{aname}" was defined as dace.compiletime but was not given a constant'
        )

    def parse_sdfg_callback(self, callback, *args, **kwargs) -> tuple[SDFG, dict[str, str]]:
        """Specialize a function argument to an owned graph and its connector-to-caller bindings.

        The replacement supplies data descriptors for the callback's explicit parameters.
        Captured caller data are implicit parameters of the resulting graph.
        For example, ``lambda x: x + bias[0]`` with a caller array ``bias`` produces
        a graph with inputs ``x`` and ``bias`` and the capture mapping ``{"bias": "bias"}``.
        """
        from dace.frontend.python.parser import DaceProgram  # parser imports newast

        if isinstance(callback, _LambdaSource):
            callback = astutils.lambda_to_function(callback.node, "lambda_callback")
        captures = {}
        if isinstance(callback, ast.FunctionDef):
            # Only lexical names matter here. The preprocessed AST may contain an
            # SDFG or another Python object whose repr is not a source expression.
            syntax = astutils.copy_tree(callback)
            for node in ast.walk(syntax):
                if isinstance(node, ast.Constant) and not isinstance(node.value, str):
                    node.value = None
            scopes = symtable.symtable(ast.unparse(syntax), self.filename, "exec").get_children()
            scope = next(s for s in scopes if s.get_name() == callback.name)
            defined = self.defined
            for name in scope.get_globals():
                if isinstance(defined.get(name), data.Data):
                    captures[name] = self._parse_function_arg(
                        ast.copy_location(ast.Name(id=name, ctx=ast.Load()), callback)
                    )

            params = callback.args
            positional = [a.arg for a in (*params.posonlyargs, *params.args)]
            names = positional + [a.arg for a in params.kwonlyargs]
            if params.vararg or params.kwarg or len(args) > len(positional):
                raise DaceSyntaxError(
                    self, callback, "Expected a fixed callback signature and matching argument descriptors"
                )
            types = dict(zip(positional, args))
            if (
                types.keys() & kwargs.keys()
                or kwargs.keys() & {a.arg for a in params.posonlyargs}
                or types.keys() | kwargs.keys() != set(names)
            ):
                raise DaceSyntaxError(self, callback, "Expected one descriptor per callback parameter")
            types.update(kwargs)
            types.update({name: self._eval_arg(outer) for name, outer in captures.items()})
            types = {name: copy.deepcopy(data.create_datadescriptor(desc)) for name, desc in types.items()}
            for desc in types.values():
                desc.transient = False
            body = ast.Module(body=[astutils.copy_tree(callback)], type_ignores=[])
            past = preprocessing.PreprocessedAST(
                self.filename,
                callback.lineno - 1,
                astutils.unparse(callback),
                body,
                {k: v for k, v in self.globals.items() if k not in types},
            )
            graph = parse_dace_program(callback.name, past, types, {}, self.closure, progress=False)
            # A nested call in the callback body can itself bring in closure data.
            nested_captures = (graph.arglist().keys() & self.closure.closure_arrays.keys()) - types.keys()
            captures.update({name: name for name in nested_captures})
        else:
            program = DaceProgram._as_callback(callback)
            if not self._has_sdfg(program):
                raise DaceSyntaxError(self, None, "expected a Python function, lambda, SDFG or SDFGConvertible")
            if isinstance(program, DaceProgram):
                graph = program.to_sdfg(*args, **kwargs, simplify=False)
            else:
                graph = copy.deepcopy(self._get_sdfg(program, args, kwargs))
            if not isinstance(program, SDFG):
                for name, array in program.__sdfg_closure__().items():
                    if name in graph.arrays:
                        captures[name] = self.closure.array_mapping[id(array)]

        for name, outer in captures.items():
            if outer not in self.sdfg.arrays:
                desc = copy.deepcopy(graph.arrays[name])
                self.sdfg.add_datadesc(outer, desc)
                self.inputs[outer] = (self.last_block, Memlet.from_array(outer, desc), [])

        for nested in graph.all_sdfgs_recursive():
            if any(isinstance(t, dtypes.callback) for t in nested.symbols.values()) or any(
                isinstance(desc.dtype, dtypes.callback) for desc in nested.arrays.values()
            ):
                raise DaceSyntaxError(self, None, "SDFG callback requires a call to the Python interpreter")
        return graph, captures

    def _parse_sdfg_call(self, funcname: str, func: SDFG | SDFGConvertible, node: ast.Call):
        # Avoid import loops
        from dace.frontend.python.common import SDFGConvertible
        from dace.frontend.python.parser import DaceProgram

        if func is None:
            raise TypeError("Tried to parse a None function")
        if isinstance(func, SDFG):
            sdfg = copy.deepcopy(func)
            funcname = sdfg.name
            posargs = [(aname, self._parse_function_arg(arg)) for aname, arg in zip(sdfg.arg_names, node.args)]
            kwargs = [(arg.arg, self._parse_function_arg(arg.value)) for arg in node.keywords]
            args = posargs + kwargs
            required_args = [a for a in sdfg.arglist().keys() if a not in sdfg.symbols and not a.startswith("__return")]
            all_args = required_args
            closure_arrays = {}
            self.increment_progress()
        elif isinstance(func, SDFGConvertible) or self._has_sdfg(func):
            argnames, constant_args = func.__sdfg_signature__()
            posargs = [(aname, self._parse_function_arg(arg)) for aname, arg in zip(argnames, node.args)]
            kwargs = [(arg.arg, self._parse_function_arg(arg.value)) for arg in node.keywords]
            required_args = argnames
            args = posargs + kwargs

            # Check for proper constant arguments
            for aname, arg, parsed in zip(argnames, node.args, posargs):
                if aname in constant_args:
                    self._assert_arg_constant(node, aname, arg, parsed)
            for arg, parsed in zip(node.keywords, kwargs):
                if arg.arg in constant_args:
                    self._assert_arg_constant(node, arg.arg, arg.value, parsed)

            # fcopy = copy.copy(func)
            fcopy = func
            own_globals = func.global_vars if isinstance(fcopy, DaceProgram) else None
            if own_globals is not None:
                fcopy.global_vars = {**self.globals, **own_globals}

            cnt = self.progress_count()
            depth = NESTED_PROGRAM_CALLS.set(NESTED_PROGRAM_CALLS.get() + 1)
            try:
                # Keeps compile-time arguments as expressions
                fargs = tuple(self._eval_arg(arg, k in constant_args) for k, arg in posargs)
                fkwargs = {k: self._eval_arg(arg, k in constant_args) for k, arg in kwargs}

                if isinstance(fcopy, DaceProgram):
                    fcopy.signature = copy.deepcopy(func.signature)
                    sdfg = fcopy.to_sdfg(*fargs, **fkwargs, simplify=self.simplify, save=False)
                else:
                    sdfg = fcopy.__sdfg__(*fargs, **fkwargs)

                    # Filter out parsed/omitted arguments
                    posargs = [(k, v) for k, v in posargs if k in required_args]
                    kwargs = [(k, v) for k, v in kwargs if k in required_args]
                    args = posargs + kwargs

                # Handle parsing progress bar for non-dace-program SDFG convertibles
                if cnt == self.progress_count():
                    self.increment_progress()

            except Exception as ex:  # Parsing failure
                # If error should propagate outwards, do not try to parse as callback
                if getattr(ex, "__noskipcall__", False):
                    raise

                # If parsing fails in an auto-parsed context, exit silently
                if hasattr(node.func, "oldnode"):
                    raise SkipCall
                else:
                    # Propagate error outwards
                    if Config.get_bool("frontend", "raise_nested_parsing_errors"):
                        ex.__noskipcall__ = True
                    raise ex
            finally:
                NESTED_PROGRAM_CALLS.reset(depth)
                # Restores the callee's globals
                if own_globals is not None:
                    fcopy.global_vars = own_globals

            funcname = sdfg.name
            all_args = required_args
            # Try to promote args of kind `sym = scalar`
            args = [
                (a, self._parse_subscript_slice(v)) if a in sdfg.symbols and str(v) not in self.sdfg.symbols else (a, v)
                for a, v in args
            ]
            required_args = [k for k, _ in args if k in sdfg.arg_names]
            # Filter out constant and None-constant arguments
            req = sdfg.arglist().keys()
            args = [(k, v) for k, v in args if k not in constant_args and (v is not None or k in req)]

            closure_arrays = getattr(fcopy, "__sdfg_closure__", lambda *args: {})()
            closure_arrays.update({k: closure_arrays[v] for k, v in sdfg.callback_mapping.items()})
            for aname, arr in closure_arrays.items():
                if aname in sdfg.symbols:
                    outer_name = self.sdfg.find_new_symbol(aname)
                    self.sdfg.add_symbol(
                        outer_name, sdfg.symbols[aname], predicates=sdfg.symbol_repo.predicates.get(aname, frozenset())
                    )
                    args.append((aname, outer_name))
                    required_args.append(aname)
                    self.nested_closure_arrays[outer_name] = (arr, sdfg.symbols[aname])
                    continue

                desc = data.create_datadescriptor(arr)
                if isinstance(desc, data.Scalar) and isinstance(desc.dtype, dtypes.callback):
                    # If the symbol is a callback, but is not used in the nested SDFG, skip it
                    continue

                # NOTE: Is it possible that an array in the SDFG's closure is not in the SDFG?
                # NOTE: Perhaps its use was simplified/optimized away?
                if aname not in sdfg.arrays:
                    continue

                # First, we do an inverse lookup on the already added closure arrays for `arr`.
                # The closure's mapping is shared across visitors, so consult it before minting a second name
                is_new_arr = True
                known_outer = None
                for k, v in self.nested_closure_arrays.items():
                    if arr is v[0]:
                        is_new_arr = False
                        break
                if is_new_arr and self.closure is not None and id(arr) in self.closure.array_mapping:
                    known = self.closure.array_mapping[id(arr)]
                    if known in self.sdfg.arrays:
                        is_new_arr = False
                        known_outer = known
                # `arr` has not been added yet: add it with a (possibly) new name.
                if is_new_arr:
                    outer_name = self.sdfg.add_datadesc(aname, desc, find_new_name=True)
                # The connector keeps the name the callee knows the array by; only the outer name follows
                elif known_outer is not None:
                    outer_name = known_outer
                # `arr` has already been added, but is not in the SDFG: add it with the same name.
                # NOTE: This may occur when `arr` has already been added in a nested scope.
                elif aname not in self.sdfg.arrays:
                    outer_name = self.sdfg.add_datadesc(aname, desc, find_new_name=False)
                # `arr` has already been added, and is in the SDFG: use the same name but don't add it again.
                else:
                    outer_name = aname
                if not desc.transient:
                    self.nested_closure_arrays[outer_name] = (arr, desc)
                    # Add closure arrays as function arguments
                    args.append((aname, outer_name))
                    required_args.append(aname)
        else:
            raise DaceSyntaxError(self, node, f'Unrecognized SDFG type "{type(func).__name__}" in call to "{funcname}"')
        # Avoid import loops
        from dace.frontend.python.parser import infer_symbols_from_datadescriptor

        # Map internal SDFG symbols by adding keyword arguments
        symbols = sdfg.used_symbols(all_symbols=False)
        try:
            mapping = infer_symbols_from_datadescriptor(
                sdfg,
                {k: self.sdfg.arrays[v] for k, v in args if v in self.sdfg.arrays},
                {sym.arg for sym in node.keywords if sym.arg in symbols},
            )
        except ValueError as ex:
            raise DaceSyntaxError(self, node, str(ex))
        check_extent_equalities(self, node, sdfg, mapping)
        lift_premises(self, sdfg, {**{k: v for k, v in args if k in sdfg.symbols}, **mapping})
        # The check may have spelled an extent symbol out of the callee.
        symbols = sdfg.used_symbols(all_symbols=False)
        if len(mapping) == 0:  # Default to same-symbol mapping
            mapping = None

        # Add undefined symbols to required arguments
        if mapping:
            required_args.extend([sym for sym in symbols if sym not in mapping])
        else:
            required_args.extend(symbols)
        required_args = dtypes.deduplicate(required_args)
        gargs = {a[0] for a in args}
        readable = self.symbol_types()
        for rarg in required_args:
            if rarg in gargs:
                continue
            if rarg not in readable and rarg in symbols and rarg in sdfg.symbols:
                # A free symbol of the callee only (e.g., a global symbol): one of the caller too
                self.sdfg.add_symbol(
                    rarg, sdfg.symbols[rarg], predicates=sdfg.symbol_repo.predicates.get(rarg, frozenset())
                )
                readable[rarg] = sdfg.symbols[rarg]
            if rarg in readable:
                args.append((rarg, rarg))

        # Argument checks
        for aname, arg in kwargs:
            # Skip explicit return values
            if aname.startswith("__return"):
                required_args.append(aname)
                continue
            if aname not in required_args and aname not in all_args:
                raise DaceSyntaxError(self, node, f'Invalid keyword argument "{aname}" in call to "{funcname}"')
        if len(args) != len(required_args):
            gargs = {a[0] for a in args}
            if len(args) > len(required_args):
                extra = set(gargs) - set(required_args)
                raise DaceSyntaxError(
                    self,
                    node,
                    "Argument number mismatch in"
                    ' call to "%s" (expected %d,'
                    " got %d). Extra arguments provided: %s" % (funcname, len(required_args), len(args), extra),
                )
            else:
                missing = set(required_args) - set(gargs)
                raise DaceSyntaxError(
                    self,
                    node,
                    "Argument number mismatch in"
                    ' call to "%s" (expected %d,'
                    " got %d). Missing arguments: %s" % (funcname, len(required_args), len(args), missing),
                )

        # A typed parameter bound to an array of another element type would be reinterpreted in place (the caller's
        # float32 buffer read and written as float64), never converted: refuse it.
        for aname, arg in args:
            if not isinstance(arg, str) or arg not in self.sdfg.arrays or aname not in sdfg.arrays:
                continue
            outer, inner = self.sdfg.arrays[arg], sdfg.arrays[aname]
            if isinstance(outer, data.Scalar) or isinstance(inner, data.Scalar):
                continue
            outer_type = getattr(outer.dtype, "base_type", outer.dtype)
            inner_type = getattr(inner.dtype, "base_type", inner.dtype)
            if outer_type != inner_type:
                raise DaceSyntaxError(
                    self,
                    node,
                    f'Argument "{aname}" of "{funcname}" is declared {inner_type.to_string()} but "{arg}" holds '
                    f"{outer_type.to_string()}; convert it before the call (e.g. {arg}.astype(...))",
                )

        # Remove newly-defined symbols from arguments
        if mapping is not None:
            symbols -= set(mapping.keys())
        # if len(symbols) > 0:
        #     mapping = mapping or {}
        # TODO: Why above the None fix was applied when there were symbols?
        mapping = mapping or {}
        args_to_remove = []
        for i, (aname, arg) in enumerate(args):
            if aname in symbols:
                args_to_remove.append(args[i])
                mapping[aname] = arg
        for arg in args_to_remove:
            args.remove(arg)

        # Change connector names
        updated_args = []
        names_to_replace: dict[str, str] = {}
        for i, (conn, arg) in enumerate(args):
            updated_args.append((conn, arg))
        args = updated_args

        # TODO: This workaround needs to be formalized (pass-by-assignment)
        slice_state = None
        output_slices = set()
        for arg in itertools.chain(node.args, [kw.value for kw in node.keywords]):
            if isinstance(arg, ast.Subscript):
                slice_state = self.current_state
                break

        # Make sure that any scope vars in the arguments are substituted
        # by an access.
        for i, (aname, arg) in enumerate(args):
            if not isinstance(arg, str) or arg not in self.sdfg.arrays:
                if isinstance(arg, str) and arg in self.scope_arrays:
                    # TODO: Do we need to do something with the sqz range?
                    newarg, _ = self._add_read_access(arg, subsets.Range.from_array(self.scope_arrays[arg]), node)
                else:
                    newarg = arg
                args[i] = (aname, newarg)

        state = self._add_state("call_%s_%d" % (funcname, node.lineno))
        argdict = {conn: Memlet.from_array(arg, self.sdfg.arrays[arg]) for conn, arg in args if arg in self.sdfg.arrays}
        # Handle scalar inputs to nested SDFG calls
        for conn, arg in args:
            if (not isinstance(arg, str) or arg not in self.sdfg.arrays) and conn not in mapping.keys() | symbols:
                argdict[conn] = state.add_tasklet(
                    "scalar", {}, {"__out"}, f"__out = {arg}", debuginfo=self.current_lineinfo
                )

        # Handle scalar inputs that become symbols in the nested SDFG
        for sym, local in mapping.items():
            if isinstance(local, str) and local in self.sdfg.arrays:
                # Add assignment state and inter-state edge
                symassign_state = self.cfg_target.add_state_before(state)
                isedge = self.cfg_target.edges_between(symassign_state, state)[0]
                newsym = self.sdfg.find_new_symbol(f"sym_{local}")
                desc = self.sdfg.arrays[local]
                if isinstance(desc, data.Array):
                    isedge.data.assignments[newsym] = f"{local}[0]"
                else:
                    isedge.data.assignments[newsym] = local

                # Replace mapping with symbol
                mapping[sym] = newsym

        inputs = {k: v for k, v in argdict.items() if self._is_inputnode(sdfg, k)}
        outputs = {
            k: copy.deepcopy(v) if k in inputs else v for k, v in argdict.items() if self._is_outputnode(sdfg, k)
        }

        # If an argument does not register as input nor as output, put it in the inputs.
        # This may happen with input arguments that are used to set a promoted scalar.
        for k, v in argdict.items():
            if k not in inputs.keys() and k not in outputs.keys():
                inputs[k] = v

        # Add closure to global inputs/outputs (e.g., if processed as part of a map)
        for arrname in closure_arrays.keys():
            if not (arrname in inputs or arrname in outputs) and arrname not in names_to_replace:
                continue
            if arrname in names_to_replace:
                narrname = names_to_replace[arrname]
            else:
                narrname = arrname

            # Pass on the container the memlet names under this scope's name for it, not the connector
            if narrname in inputs:
                self.inputs[_connected_container(inputs[narrname], arrname)] = (state, inputs[narrname], [])
            if narrname in outputs:
                self.outputs[_connected_container(outputs[narrname], arrname)] = (state, outputs[narrname], [])

        # Unset parent inputs/read accesses that
        # turn out to be outputs/write accesses.
        for memlet in outputs.values():
            aname = memlet.data
            rng = memlet.subset
            access_value = (aname, rng)
            access_key = inverse_dict_lookup(self.accesses, access_value)
            # NOTE: `memlet in inputs.values()` doesn't work because
            # it only looks at the subset and not the data
            # isinput = memlet in inputs.values()
            isinput = False
            for other in inputs.values():
                if not isinstance(other, dace.Memlet):
                    continue
                if memlet == other and memlet.data == other.data:
                    isinput = True
                    break
            if access_key:
                # Delete read access and create write access and output
                vname = aname[:-1] + "w"
                name, rng, atype = access_key
                if atype == "r":
                    if not isinput:
                        del self.accesses[access_key]
                    access_value = self._add_write_access(name, rng, node, new_name=vname)
                    memlet.data = vname
                # Delete the old read descriptor
                if not isinput:
                    conn_used = False
                    for s in self.sdfg.states():
                        for n in s.data_nodes():
                            if n.data == aname:
                                conn_used = True
                                break
                        if conn_used:
                            break
                    if not conn_used:
                        del self.sdfg.arrays[aname]
            if not isinput and aname in self.inputs:
                # Delete input
                del self.inputs[aname]
            # Delete potential input slicing
            if not isinput and slice_state:
                for n in slice_state.nodes():
                    if isinstance(n, nodes.AccessNode) and n.data == aname:
                        for e in slice_state.in_edges(n):
                            sub = None
                            for s in itertools.chain(node.args, [kw.value for kw in node.keywords]):
                                if isinstance(s, ast.Subscript):
                                    if s.value.id == e.src.data:
                                        sub = s
                                        break
                            if not sub:
                                raise KeyError("Did not find output subscript")
                            output_slices.add((sub, ast.Name(id=aname)))
                            slice_state.remove_edge(e)
                            slice_state.remove_node(e.src)
                        slice_state.remove_node(n)
                        break

        # Add return values as additional outputs
        rets = []
        given_args = {a for a, _ in args}
        for arrname, arr in sdfg.arrays.items():
            if arrname.startswith("__return") and not arr.transient and arrname not in given_args:
                # Add a transient to the current SDFG
                new_arrname = "%s_ret_%d" % (sdfg.name, len(rets))
                newarr = copy.deepcopy(arr)
                newarr.transient = True

                # Substitute symbol mapping to get actual shape/strides
                if mapping is not None:
                    # Two-step replacement (N -> __dacesym_N --> mapping[N])
                    # to avoid clashes
                    symbolic.safe_replace(mapping, lambda m: sd.replace_properties_dict(newarr, m))

                new_arrname = self.sdfg.add_datadesc(new_arrname, newarr, find_new_name=True)

                # Create an output entry for the connectors
                outputs[arrname] = dace.Memlet.from_array(new_arrname, newarr)
                rets.append(new_arrname)

        # A callee cannot be given fewer elements than it declares (differently-shaped arguments are allowed)
        size_mapping = {
            symbolic.pystr_to_symbolic(k): symbolic.pystr_to_symbolic(v)
            for k, v in (mapping or {}).items()
            if isinstance(v, (str, int, sympy.Basic))
        }
        for a, m in itertools.chain(inputs.items(), outputs.items()):
            if not isinstance(m, Memlet) or a not in sdfg.arrays or a.startswith("__return"):
                continue
            inner_desc = sdfg.arrays[a]
            if not isinstance(inner_desc, data.Array) or inner_desc.transient:
                continue
            inner_size = sympy.Integer(1)
            for s in inner_desc.shape:
                inner_size *= symbolic.pystr_to_symbolic(s)
            if size_mapping:
                inner_size = inner_size.subs(size_mapping, simultaneous=True)
            outer_size = symbolic.pystr_to_symbolic(m.subset.num_elements())
            if (inner_size > outer_size) == True:
                raise DaceSyntaxError(
                    self,
                    node,
                    f'Argument "{a}" in call to "{funcname}" is declared with {inner_size} elements '
                    f"(shape {tuple(inner_desc.shape)}), but the given argument only has {outer_size} elements "
                    f"(shape {tuple(self.sdfg.arrays[m.data].shape)})",
                )

        # Update strides
        inv_mapping = {v: k for k, v in mapping.items() if symbolic.issymbolic(v) or isinstance(v, str)}
        for a, m in itertools.chain(inputs.items(), outputs.items()):
            # NOTE: This is more complicated than it should because we allow passing
            # arguments to a nested SDFG with incompatible shapes. For an example,
            # see 'tests/tranformations/redundant_reshape_views_test::test_inline_reshape_views_work'
            if not isinstance(m, Memlet):
                continue
            outer_data = self.sdfg.arrays[m.data]
            if outer_data.shape == (1,):
                continue
            strides = tuple(outer_data.strides[i] for i, sz in enumerate(m.subset.size()) if sz != 1)
            if len(strides) == len(sdfg.arrays[a].shape):
                # The nested SDFGs below describe this container as it was written, so they follow it
                old_desc = copy.deepcopy(sdfg.arrays[a])
                sdfg.arrays[a]._strides = strides
                if inv_mapping:
                    symbolic.safe_replace(inv_mapping, lambda m: sd.replace_properties_dict(sdfg.arrays[a], m))
                dealias.rebase_descendants(sdfg, a, old_desc, sdfg.arrays[a])
            elif strides and (strides[-1] != 1 or sdfg.arrays[a].strides[-1] != 1):
                warnings.warn(f"Incompatible strides: inner {sdfg.arrays[a].strides} - outer {strides}")

        nsdfg = state.add_nested_sdfg(sdfg, inputs.keys(), outputs.keys(), mapping, debuginfo=self.current_lineinfo)
        self._add_nested_symbols(nsdfg)
        inputs = {k: (state, v, set()) for k, v in inputs.items()}
        outputs = {k: (state, v, set()) for k, v in outputs.items()}
        self._add_dependencies(state, nsdfg, None, None, inputs, outputs)

        # If __pystate is detected within nested SDFG, map to local Python state
        if "__pystate" in sdfg.arrays:
            sdfg.arrays["__pystate"].transient = False
            self._connect_pystate(nsdfg, state)

        if output_slices:
            if len(rets) > 0:
                raise DaceSyntaxError(self, node, "Both return values and output slices unsupported")

            assign_node = ast.Assign()
            targets = []
            value = []
            for t, v in output_slices:
                targets.append(t)
                value.append(v)
            assign_node = ast.Assign(
                targets=ast.Tuple(elts=targets),
                value=ast.Tuple(elts=value),
                lineno=node.lineno,
                col_offset=node.col_offset,
            )
            assign_node = ast.fix_missing_locations(assign_node)
            # The caller unpacks (results, arguments): the output-slice call has no results.
            self._visit_assign(assign_node, assign_node.targets, None)

        # Return SDFG return values, if exist
        if len(rets) == 1:
            return rets[0], args
        return rets, args

    def create_callback(self, node: ast.Call, create_graph=True):
        funcname = astutils.rname(node)
        if funcname not in self.closure.callbacks:
            raise DaceSyntaxError(f"Cannot find appropriate Python callback for {funcname}")
        func: Callable[..., Any]
        _, func, _ = self.closure.callbacks[funcname]

        skip_args = node.skip_args
        skip_kwargs = node.skip_keywords

        # Infer the type of the function arguments and return value
        argtypes = []
        args = []
        outargs = []
        allargs = []
        nodeargs = [a for i, a in enumerate(node.args) if i not in skip_args]
        kwargs = [kw.value for i, kw in enumerate(node.keywords) if i not in skip_kwargs]
        for arg in itertools.chain(nodeargs, kwargs):
            parsed_args = self._parse_function_arg(arg)

            # Flatten literal arguments in call (will be unflattened in callback,
            # see ``flatten_callback`` in preprocessing)
            if isinstance(parsed_args, (list, tuple)):
                pass  # If already list or tuple, keep as-is
            elif isinstance(parsed_args, dict):
                # Keep dictionary entries in order of call
                parsed_args = list(parsed_args.values())
            else:  # If a standard argument
                parsed_args = [parsed_args]

            for parsed_arg in parsed_args:
                if parsed_arg in self.defined:
                    atype = self.defined[parsed_arg]
                    args.append(parsed_arg)
                    if isinstance(atype, data.Array):
                        outargs.append(parsed_arg)
                        allargs.append(f"__out_{parsed_arg}")
                    elif isinstance(atype, data.Scalar):
                        allargs.append(f"__in_{parsed_arg}")
                    else:
                        allargs.append(parsed_arg)
                else:
                    if isinstance(parsed_arg, StringLiteral):
                        # Special case for strings
                        parsed_arg = f'"{astutils.escape_string(parsed_arg.value)}"'
                        atype = data.Scalar(dtypes.string)
                    elif isinstance(parsed_arg, (Number, numpy.number, type(None))):
                        atype = data.create_datadescriptor(type(parsed_arg))
                    elif symbolic.issymbolic(parsed_arg):
                        atype = data.Scalar(symbolic.symtype(parsed_arg, self.symbol_types()))
                    else:
                        atype = data.create_datadescriptor(parsed_arg)

                    allargs.append(parsed_arg)

                argtypes.append(atype)

        # Return type inference
        return_type = None

        # Get the parent node of this AST node
        parent_is_toplevel = True
        parent: ast.AST = None
        for anode in ast.walk(self.program_ast):
            if parent is not None:
                break
            for child in ast.iter_child_nodes(anode):
                if child is node:
                    parent = anode
                    parent_is_toplevel = anode.toplevel
                    break
                if hasattr(child, "func") and hasattr(child.func, "oldnode"):
                    # Check if the AST node is part of a failed parse
                    if child.func.oldnode is node:
                        parent = anode
                        parent_is_toplevel = anode.toplevel
                        break
                if hasattr(child, "elts"):  # Tuples, e.g., in multiple return values
                    for subchild in child.elts:
                        if subchild is node:
                            parent = anode
                            parent_is_toplevel = anode.toplevel
                            break
                    if parent is not None:
                        break
        if parent is None:
            raise DaceSyntaxError(self, node, f'Cannot obtain parent AST node for callback "{funcname}"')

        # If the parent is a top level expression, the return value is unused
        if isinstance(parent, ast.Expr) and parent_is_toplevel:
            return_type = dtypes.typeclass(None)
        elif isinstance(parent, ast.AnnAssign):
            return_names = []
            # NOTE: Python doesn't currently allow multiple return values in
            # annotated assignments
            try:
                return_type = eval(astutils.unparse(parent.annotation), self.globals, self.defined)
            except:
                # TODO: Use a meaningful exception
                pass
            return_type = data.create_datadescriptor(return_type)
            aname, _ = self.sdfg.add_temp_transient_like(return_type, name=self._get_name_from_node(parent.target))
            return_names = [aname]
            outargs.extend(return_names)
            allargs.extend([f"__out_{n}" for n in return_names])

        elif isinstance(parent, (ast.Assign, ast.AugAssign, ast.Return)):
            if isinstance(parent, (ast.Assign, ast.AugAssign)):
                targets = parent.targets
            elif isinstance(parent, ast.Return):
                if isinstance(parent.value, (ast.Tuple, ast.List)):
                    # If part of a return tuple, find proper index
                    index = next(i for i, n in enumerate(parent.value.elts) if n is node)
                    targets = [f"__return_{index}"]
                else:
                    # One return value
                    targets = ["__return"]
            else:
                targets = []

            defined_vars = {**self.variables, **self.scope_vars}
            defined_arrays = {**self.sdfg.arrays, **self.scope_arrays}

            return_names = []
            return_type = []

            def parse_target(t: ast.Name | ast.Subscript):
                name = rname(t)
                if name in defined_vars:
                    tname = defined_vars[name]
                    tarr = defined_arrays[tname]
                    if isinstance(t, ast.Subscript):
                        dtype, shape = self.visit_Subscript(copy.deepcopy(t), True)
                        n = name + "_slice"
                        n, arr = self.sdfg.add_transient(n, shape, dtype, find_new_name=True)
                    elif isinstance(tarr, data.Scalar):
                        n, arr = self.sdfg.add_scalar(name, tarr.dtype, transient=True, find_new_name=True)
                    else:
                        n, arr = self.sdfg.add_temp_transient_like(tarr, name=name)
                elif name in self.annotated_types:
                    dtype = self.annotated_types[name]
                    if isinstance(dtype, data.Data):
                        n, arr = self.sdfg.add_temp_transient_like(dtype, name=name)
                    elif isinstance(dtype, dtypes.typeclass):
                        n, arr = self.sdfg.add_transient(name, (1,), dtype, find_new_name=True)
                    else:
                        n, arr = self.sdfg.add_scalar(name, dtypes.pyobject(), transient=True, find_new_name=True)
                else:
                    n, arr = self.sdfg.add_scalar(name, dtypes.pyobject(), transient=True, find_new_name=True)
                return n, arr

            for target in targets:
                if isinstance(target, ast.Tuple):
                    for actual_target in target.elts:
                        n, arr = parse_target(actual_target)
                        return_names.append(n)
                        return_type.append(arr)
                else:
                    n, arr = parse_target(target)
                    return_names.append(n)
                    return_type.append(arr)

            outargs.extend(return_names)
            allargs.extend([f"__out_{n}" for n in return_names])

        # TODO(later): A proper type/shape inference pass can uncover
        #              return values if in e.g., nested calls: f(g(a))

        # If not annotated, nor the array didn't exist,
        # raise a syntax error with an example of how to do it
        if isinstance(return_type, list) and any(isinstance(r.dtype, dtypes.pyobject) for r in return_type):
            error_text = (
                f'Cannot infer return type of function call "{funcname}":\n'
                f'  in File "{self.filename}", line {node.lineno}\n'
                "To ensure that the return types can be inferred, try to "
                "extract the call to a separate statement and annotate the "
                "return values. For example: a: dace.int32 = call(b, c).\n"
                "To enforce only callbacks with explicit return types, set "
                "the `frontend.typed_callbacks_only` configuration entry to True."
            )
            if Config.get_bool("frontend", "typed_callbacks_only"):
                raise DaceSyntaxError(self, node, error_text)
            else:
                warnings.warn(error_text)

        # Create a matching callback symbol from function type
        if not isinstance(return_type, (list, tuple)) and return_type == dtypes.typeclass(None):
            return_type = None
        callback_type = dace.callback(return_type, *argtypes)

        if funcname not in self.sdfg.symbols:
            self.sdfg.add_symbol(funcname, callback_type)
        else:
            # If callback signature mismatches
            symtype = self.sdfg.symbols[funcname]
            if symtype != callback_type:
                new_funcname = self.sdfg.find_new_symbol(funcname)
                self.sdfg.add_symbol(new_funcname, callback_type)
                self.sdfg.callback_mapping[new_funcname] = funcname
                funcname = new_funcname

        # Create the graph that calls the callback
        if not create_graph:
            return []

        # Create a state with a tasklet and the right arguments
        self._add_state("callback_%d" % node.lineno)
        self.last_block.set_default_lineinfo(self.current_lineinfo)

        if callback_type.is_scalar_function() and len(callback_type.return_types) > 0:
            call_args = ", ".join(str(s) for s in allargs[:-1])
            tasklet = self.last_block.add_tasklet(
                f"callback_{node.lineno}",
                [*(f"__in_{name}" for name in args), "__istate"],
                [*(f"__out_{name}" for name in outargs), "__ostate"],
                f"__out_{return_names[0]} = {funcname}({call_args})",
                side_effects=True,
            )
        else:
            call_args = ", ".join(str(s) for s in allargs)
            tasklet = self.last_block.add_tasklet(
                f"callback_{node.lineno}",
                [*(f"__in_{name}" for name in args), "__istate"],
                [*(f"__out_{name}" for name in outargs), "__ostate"],
                f"{funcname}({call_args})",
                side_effects=True,
            )

        # Avoid cast of output pointers to scalars in code generation
        for cname in outargs:
            if cname in self.sdfg.arrays and tuple(self.sdfg.arrays[cname].shape) == (1,):
                tasklet._out_connectors[f"__out_{cname}"] = dtypes.pointer(self.sdfg.arrays[cname].dtype)

        # Setup arguments in graph
        for arg in dtypes.deduplicate(args):
            r = self.current_state.add_read(arg)
            self.current_state.add_edge(r, None, tasklet, f"__in_{arg}", Memlet(arg))

        for arg in dtypes.deduplicate(outargs):
            w = self.current_state.add_write(arg)
            self.current_state.add_edge(tasklet, f"__out_{arg}", w, None, Memlet(arg))

        # Connect Python state
        self._connect_pystate(tasklet, self.current_state, "__istate", "__ostate")

        if return_type is None:  # Unknown but potentially used return value
            return [dtypes.pyobject()]
        else:
            return return_names

    def _connect_pystate(
        self,
        tasklet: nodes.CodeNode,
        state: SDFGState,
        inp_conn: str = "__pystate",
        out_conn: str = "__pystate",
        arr_name: str = "__pystate",
    ):
        """
        Create and connect a __pystate variable that blocks reordering
        optimizations to a given tasklet.
        """
        if arr_name not in self.sdfg.arrays:
            self.sdfg.add_scalar(arr_name, dace.int32, transient=True)
        rs = state.add_read(arr_name)
        ws = state.add_write(arr_name)
        tasklet.add_in_connector(inp_conn, dace.int32, force=True)
        state.add_edge(rs, None, tasklet, inp_conn, Memlet(arr_name))
        tasklet.add_out_connector(out_conn, dace.int32, force=True)
        state.add_edge(tasklet, out_conn, ws, None, Memlet(arr_name))

    def visit_Call(self, node: ast.Call, create_callbacks=False):
        func = None
        funcname = None
        # If the call directly refers to an SDFG or dace-compatible program
        if isinstance(node.func, ast.Constant):
            if self._has_sdfg(node.func.value):
                func = node.func.value

        if func is None:
            func_result = self.visit(node.func)
            if isinstance(func_result, str):
                if isinstance(node.func, ast.Attribute):
                    funcname = f"{func_result}.{node.func.attr}"
                else:
                    funcname = func_result
            elif isinstance(func_result, dtypes.typeclass):
                # A bare-name dtype cast (e.g. ``dc_float(0)`` where
                # ``dc_float = dace.float32``) constant-folds the callee to a
                # typeclass; route it through the same cast converter the attribute
                # form (``dace.float32(0)``) uses, via its registered name.
                funcname = func_result.to_string()
            else:
                funcname = rname(node)
            # Check if the function exists as an SDFG in a different module
            modname = until(funcname, ".")
            if (
                "." in funcname
                and len(modname) > 0
                and modname in self.globals
                and dtypes.ismodule(self.globals[modname])
            ):
                try:
                    func = getattr(self.globals[modname], funcname[len(modname) + 1 :])
                except AttributeError:
                    func = None

                # Not an SDFG, ignore (might be a recognized function, see below)
                if not self._has_sdfg(func):
                    func = None
                else:
                    # An SDFG, replace dots in name with underscores
                    funcname = funcname.replace(".", "_")

            # If the function is a callable object
            elif funcname in self.globals and callable(self.globals[funcname]):
                fobj = self.globals[funcname]
                fcall = getattr(fobj, "__call__", False)
                if self._has_sdfg(fcall):
                    func = fcall
                    funcname = fcall.name
                elif isinstance(fobj, numpy.ufunc):
                    modname = "numpy"
                    funcname = f"numpy.{fobj.__name__}"
                # Try to evaluate function directly
                elif callable(fobj) and hasattr(fobj, "__module__") and hasattr(fobj, "__name__"):
                    module = fobj.__module__
                    if module is None or module == str.__class__.__module__ or module == "__main__":
                        candidate = fobj.__name__
                    else:
                        candidate = fobj.__module__ + "." + fobj.__name__

                    if oprepo.Replacements.get(candidate) is not None:
                        funcname = candidate

        # If the function exists as a global SDFG or @dace.program, use it
        if func is not None:
            try:
                if hasattr(func, "name"):
                    name = func.name
                else:
                    name = type(func).__name__
                call_region = FunctionCallRegion(label=f"{name}_{node.lineno}", arguments=[])
                self.cfg_target.add_node(call_region, ensure_unique_name=True)
                self._on_block_added(call_region)
                previous_last_cfg_target = self.last_cfg_target
                previous_target = self.cfg_target
                prev_last_block = self.last_block
                self.cfg_target = call_region
                self.last_block = self._add_state("init", is_start=True)
                result, args = self._parse_sdfg_call(funcname, func, node)
                call_region.arguments = args
                self.last_cfg_target = previous_last_cfg_target
                self.cfg_target = previous_target
                self.last_block = prev_last_block
                return result
            except SkipCall as ex:
                # Re-parse call with non-parsed information, trying
                # to create callbacks instead
                try:
                    return self.visit_Call(node.func.oldnode, create_callbacks=True)
                except Exception:  # Anything could happen here
                    # Raise original exception instead
                    raise ex.__context__

        # Set arguments
        args = []
        shape_call = funcname in SHAPE_ARGUMENT_FUNCTIONS

        # NumPy ufunc support
        found_ufunc = False
        if modname == "numpy" and len(funcname) > 6:
            name = funcname[len(modname) + 1 :]
            npfuncname = until(name, ".")
            func = getattr(self.globals[modname], npfuncname)
            if isinstance(func, numpy.ufunc):
                ufunc_name = npfuncname
                if len(funcname) > len(modname) + len(npfuncname) + 1:
                    method_name = funcname[len(modname) + len(npfuncname) + 2 :]
                else:
                    method_name = None
                func = oprepo.Replacements.get_ufunc(method_name)
                if ufunc_name in replacements.ufuncs.keys() and func:
                    found_ufunc = True

        # Check if this is a method called on an object
        if "." in funcname and len(modname) > 0 and modname in self.defined:
            methodname = funcname[len(modname) + 1 :]
            cls = type(self.defined[modname])
            classname = cls.__name__
            func = oprepo.Replacements.get_method(cls, methodname)
            if func is None:
                nm = rname(node)
                if create_callbacks and nm in self.closure.callbacks:
                    warnings.warn(
                        "Performance warning: Automatically creating "
                        f'callback to Python interpreter from method "{funcname}" '
                        f'in class "{classname}". If you would like to know why '
                        "parsing failed, please place a @dace.method decorator on the method. "
                        "If a DaCe method cannot be provided (for example, due to "
                        "recursion), register a replacement through "
                        '"dace.frontend.common.op_repository".'
                    )
                    return self.create_callback(node)
                raise DaceSyntaxError(
                    self, node, f'Method "{methodname}" is not registered for object type "{classname}"'
                )
            # Add object as first argument
            if modname in self.variables.keys():
                arg = self.variables[modname]
            elif modname in self.scope_vars.keys():
                arg = self.scope_vars[modname]
            else:
                # Fallback to (name, object)
                arg = modname
            args.append(arg)
        # Otherwise, try to find a default implementation for the SDFG
        elif not found_ufunc:
            func = oprepo.Replacements.get(funcname)
            if func is None:
                nm = rname(node)
                if nm in self.closure.callbacks:
                    warnings.warn(
                        "Performance warning: Automatically creating "
                        f'callback to Python interpreter from method "{funcname}". '
                        f"If you would like to know why parsing failed, please "
                        "place a @dace.program decorator on the function. "
                        "If a DaCe function cannot be provided (for example, due to "
                        "recursion), register a replacement through "
                        '"dace.frontend.common.op_repository".'
                    )
                    return self.create_callback(node)
                raise DaceSyntaxError(
                    self, node, f'Function "{funcname}" is not registered with an SDFG implementation'
                )

        element_copies: list[tuple[ast.Subscript, str]] = []
        # Parsing the arguments with `_parse_function_arg` will generate
        # slices even for the output arguments. A replacement that wires the
        # slices itself (see `oprepo.replaces_windows`) gets the containers and
        # the ranges accessed instead, and writes the output arguments.
        window_outputs = oprepo.Replacements.window_outputs(funcname)
        if window_outputs is not None:
            args.extend(
                self.parse_window_argument(arg, written=index in window_outputs) for index, arg in enumerate(node.args)
            )
        # NOTE: Temporary fix for MPI library-node replacements
        # We make a special exception for MPI calls (`dace.comm` namespace)
        # and we pass instead the array names and the ranges accessed.
        # The replacement functions are responsible for generating the correct
        # subgraph/memlets.
        elif funcname.startswith("dace.comm"):
            mpi_args = []
            for arg in node.args:
                # We are only looking for subscripts on arrays of the current SDFG.
                # If it is not a subscript, then we just pass the array pointer directly.
                # If it is not an array of the current SDFG, then the normal
                # argument parsing will create a connector, i.e. a pointer.
                if isinstance(arg, ast.Subscript) and (
                    rname(arg) in self.sdfg.arrays.keys()
                    or (rname(arg) in self.variables.keys() and self.variables[rname(arg)] in self.sdfg.arrays.keys())
                ):
                    arg.slice = self.visit(arg.slice)
                    expr: MemletExpr = ParseMemlet(self, {**self.sdfg.arrays, **self.defined}, arg)
                    name = rname(arg)
                    if name in self.variables.keys():
                        name = self.variables[name]
                    mpi_args.append((name, expr.subset))
                else:
                    mpi_args.append(self._parse_function_arg(arg))
            args.extend(mpi_args)
        else:
            args.extend(
                [
                    self.parse_call_argument(arg, shape_call and index == 0, element_copies)
                    for index, arg in enumerate(node.args)
                ]
            )
        keywords = {
            arg.arg: self.parse_call_argument(arg.value, shape_call and arg.arg == "shape", element_copies)
            for arg in node.keywords
        }

        self._add_state("call_%d" % node.lineno)
        self.last_block.set_default_lineinfo(self.current_lineinfo)

        try:
            if found_ufunc:
                result = func(self, node, self.sdfg, self.last_block, ufunc_name, args, keywords)
            else:
                result = func(self, self.sdfg, self.last_block, *args, **keywords)
        except DaceSyntaxError as ex:
            # Attach source information to exception
            if ex.node is None:
                ex.node = node
            raise

        self.last_block.set_default_lineinfo(None)

        if isinstance(result, tuple) and type(result[0]) is nested_call.NestedCall:
            nc: nested_call.NestedCall = result[0]
            self.last_block = nc.last_state
            result = result[1]

        # An element passed as an output reaches the callee as a copy of its value: write the copy back
        for target, element in element_copies:
            if self.written_after_copy(element):
                target.ctx = ast.Store()
                write_back = ast.copy_location(
                    ast.Assign(targets=[target], value=ast.Name(id=element, ctx=ast.Load())), node
                )
                self._visit_assign(write_back, target, None)

        if not isinstance(result, (tuple, list)):
            result = [result]

        # Register input/output data containers
        for res in result:
            try:
                if res in self.inputs and res not in self.outputs:
                    # Mark the container as an output of the SDFG
                    self.outputs[res] = (self.last_block, *self.inputs[res][1:])
            except TypeError:
                # This error may occur if `res` is not hashable, for example a slice in Python 3.9.
                # Such results are not containers and nothing needs to be done about them, so we can ignore the error.
                pass

        return result

    # Used for memlet expressions outside of tasklets, otherwise ignored
    def visit_TopLevelExpr(self, node: ast.Expr):
        if isinstance(node.value, ast.BinOp):
            # Add two access nodes and a memlet (the arrays must already exist)
            if isinstance(node.value.op, ast.LShift):
                src = node.value.right
                dst = node.value.left
            elif isinstance(node.value.op, ast.RShift):
                src = node.value.left
                dst = node.value.right
            else:
                # Top-level binary operator that is not a memlet, does nothing
                self.generic_visit(node)
                return

            # Create an edge between the two data descriptors
            state = self._add_state("globalmemlet_%d" % node.lineno)
            src_expr = ParseMemlet(self, self.defined, src)
            dst_expr = ParseMemlet(self, self.defined, dst)
            if src_expr.arrdims or dst_expr.arrdims:
                raise NotImplementedError(
                    'Copying with array indices only allowed through assignment expressions ("A[...] = B[...]")'
                )
            src_name = src_expr.name
            src_rng = None
            if src_name not in self.sdfg.arrays:
                src_name, src_rng = self._add_read_access(src_name, src_expr.subset, None)
            else:
                # The expression's subset already addresses this scope's own container
                src_rng = src_expr.subset
            dst_name = dst_expr.name
            dst_rng = None
            if dst_name not in self.sdfg.arrays:
                dst_name, dst_rng = self._add_write_access(dst_name, dst_expr.subset, None)
            else:
                dst_rng = dst_expr.subset

            rnode = state.add_read(src_name, debuginfo=self.current_lineinfo)
            wnode = state.add_write(dst_name, debuginfo=self.current_lineinfo)
            src_rng = src_rng or subsets.Range.from_array(self.sdfg.arrays[src_name])
            dst_rng = dst_rng or subsets.Range.from_array(self.sdfg.arrays[dst_name])
            if isinstance(self.sdfg.arrays[dst_name], data.Stream):
                mem = Memlet.simple(dst_name, dst_rng, num_accesses=dst_expr.accesses, wcr_str=dst_expr.wcr)
                mem.other_subset = src_rng
            else:
                mem = Memlet.simple(src_name, src_rng, num_accesses=src_expr.accesses, wcr_str=dst_expr.wcr)
                mem.other_subset = dst_rng
            state.add_nedge(rnode, wnode, mem)
            return

        # Calling reduction or other SDFGs / functions
        elif isinstance(node.value, ast.Call):
            # Handles reduction and calling other SDFGs / DaCe programs
            # self._add_state('call_%d' % node.lineno)
            # Route through visit() so current_ast_stack holds the Call while
            # the replacement asks get_target_name() for a hint.
            self.visit(node.value)
            return

        elif isinstance(node.value, ast.NamedExpr):
            self.visit_NamedExpr(node.value)
            return

        self.generic_visit(node)

    def visit_Return(self, node: ast.Return):
        if node.value is None:
            # If there's no value on the return node or it is None, insert just a return block.
            self._on_block_added(self.cfg_target.add_return(f"return_{self.cfg_target.label}_{node.lineno}"))
        else:
            # Modify node value to become an expression
            new_node = ast.copy_location(ast.Expr(value=node.value), node)

            # Return values can either be tuples or a single object
            if isinstance(node.value, (ast.Tuple, ast.List)):
                ast_tuple = ast.copy_location(
                    ast.parse("({},)".format(",".join("__return_%d" % i for i in range(len(node.value.elts)))))
                    .body[0]
                    .value,
                    node,
                )
                self._visit_assign(new_node, ast_tuple, None, is_return=True)
            else:
                ast_name = ast.copy_location(ast.Name(id="__return"), node)
                self._visit_assign(new_node, ast_name, None, is_return=True)

            if not isinstance(self.cfg_target, SDFG):
                # In a nested control flow region, a return needs to be explicitly marked with a return block.
                self._on_block_added(self.cfg_target.add_return(f"return_{self.cfg_target.label}_{node.lineno}"))

    def visit_With(self, node: ast.With, is_async=False):
        # "with dace.tasklet" syntax
        if len(node.items) == 1:
            dec = node.items[0].context_expr
            funcname = rname(dec)
            if funcname == "dace.tasklet":
                # Parse as tasklet
                state = self._add_state("with_%d" % node.lineno)

                # Parse tasklet name
                namelist = self.name.split("_")
                if len(namelist) > 2:  # Remove trailing line and column number
                    name = "_".join(namelist[:-2])
                else:
                    name = self.name

                tasklet, inputs, outputs = self._parse_tasklet(state, node, name)

                # Add memlets
                inputs = {k: (state, v, set()) for k, v in inputs.items()}
                outputs = {k: (state, v, set()) for k, v in outputs.items()}
                self._add_dependencies(state, tasklet, None, None, inputs, outputs)
                return
            elif funcname == "dace.named":
                evald = astutils.evalnode(node.items[0].context_expr, self.globals)
                if hasattr(evald, "name"):
                    named_region_name: str = evald.name
                else:
                    named_region_name = f"Named Region {node.lineno}"
                named_region = NamedRegion(named_region_name, debuginfo=self.current_lineinfo)
                self.cfg_target.add_node(named_region, ensure_unique_name=True)
                self._on_block_added(named_region)
                self._recursive_visit(node.body, "init_named", node.lineno, named_region, unconnected_last_block=False)
                return

        raise DaceSyntaxError(self, node, 'General "with" statements disallowed in DaCe programs')

    def visit_AsyncWith(self, node):
        return self.visit_With(node, is_async=True)

    def _visitname(self, name: str, node: ast.AST):
        if isinstance(name, (sympy.Symbol, symbolic.symbol)):
            name = str(name)
        elif symbolic.issymbolic(name, self.sdfg.constants):
            raise TypeError("Symbolic expression found instead of variable name")

        if not isinstance(name, str):
            return name

        # First, if it is defined in the parser, use the definition
        if name in self.variables:
            return self.variables[name]

        # TODO: Why if the following code-block is moved after the code-block
        # looking for `name` in `self.sdfg.symbols`, a lot of tests break?
        # If an allowed global, use directly
        if name in self.globals:
            result = inner_eval_ast(self.globals, node)
            # If a symbol, add to symbols
            if isinstance(result, symbolic.symbol):
                declare_program_symbol(self.sdfg, result)
            return result

        if name in self.closure.callbacks:
            return name

        if name in self.sdfg.arrays:
            return name

        if name in self.sdfg.symbols:
            return name

        if name in self.ended_iterators:
            return self.ended_iterators[name]

        if name in __builtins__ or name in replacements.operators.MODULO_CALLS:
            return name

        if name not in self.scope_vars:
            raise DaceSyntaxError(self, node, f'Use of undefined variable "{name}"')
        rname = self.scope_vars[name]
        if rname in self.scope_arrays:
            rng = subsets.Range.from_array(self.scope_arrays[rname])
            if isinstance(node.ctx, ast.Store):
                rname, _ = self._add_write_access(rname, rng, node)
            else:
                rname, _ = self._add_read_access(rname, rng, node)
        return rname

    def visit_Constant(self, node: ast.Constant):
        if isinstance(node.value, bool) and numpy_version < "2.0.0":
            return dace.bool_(node.value)
        if isinstance(node.value, (int, float, complex)) and numpy_version < "2.0.0":
            return dtypes.dtype_to_typeclass(type(node.value))(node.value)
        if isinstance(node.value, (str, bytes)):
            return StringLiteral(node.value)
        return node.value

    def visit_Name(self, node: ast.Name):
        # If visiting a name, check if it is a defined variable or a global
        return self._visitname(node.id, node)

    def visit_Attribute(self, node: ast.Attribute):
        result = self.visit(node.value)
        if isinstance(result, (tuple, list, dict)):
            if len(result) > 1:
                raise DaceSyntaxError(
                    self,
                    node.value,
                    f"{type(result)} object cannot use attributes. Try storing the "
                    "object to a different variable first (e.g., ``a = result; a.attribute``",
                )
            else:
                result = result[0]

        tmpname = f"{result}.{astutils.unparse(node.attr)}"
        if tmpname in self.sdfg.arrays:
            return tmpname

        if isinstance(result, str) and result in self.sdfg.arrays:
            arr = self.sdfg.arrays[result]
        elif isinstance(result, str) and result in self.scope_arrays:
            arr = self.scope_arrays[result]
        else:
            arr = None

        # Try to find sub-SDFG attribute
        if arr is not None:
            func = oprepo.Replacements.get_attribute(type(arr), node.attr)
            if func is not None:
                # A new state is likely needed here, e.g., for transposition (ndarray.T)
                self._add_state("%s_%d" % (type(node).__name__, node.lineno))
                self.last_block.set_default_lineinfo(self.current_lineinfo)
                result = func(self, self.sdfg, self.last_block, result)
                self.last_block.set_default_lineinfo(None)
                return result

        # Otherwise, try to find compile-time attribute (such as shape)
        try:
            if arr is not None:
                return getattr(arr, node.attr)
            return getattr(result, node.attr)
        except (AttributeError, KeyError):
            return result

    def visit_List(self, node: ast.List):
        # Recursively loop over elements
        return [self.visit(a) for a in node.elts]

    def visit_Tuple(self, node: ast.Tuple):
        # Recursively loop over elements
        return tuple(self.visit(a) for a in node.elts)

    def visit_Set(self, node: ast.Set):
        # Recursively loop over elements
        return {self.visit(a) for a in node.elts}

    def visit_Dict(self, node: ast.Dict):
        # Recursively loop over elements and return an ordered dictionary (for callback consistency)
        return OrderedDict([(self.visit(k), self.visit(v)) for k, v in zip(node.keys, node.values)])

    def visit_Lambda(self, node: ast.Lambda):
        # Return a string representation of the function
        return _LambdaSource(node)

    def visit_TypeAlias(self, node: TypeAlias):
        raise NotImplementedError("Type aliases are not supported in DaCe")

    ############################################################

    def _gettype(self, opnode: ast.AST) -> list[tuple[str, str]]:
        """Returns an operand and its type as a 2-tuple of strings."""
        if isinstance(opnode, ast.AST):
            operands = self.visit(opnode)
        else:
            operands = opnode

        if isinstance(operands, (list, tuple)):
            if len(operands) == 0:
                raise DaceSyntaxError(self, opnode, "Operand has no return value")
        else:
            operands = [operands]

        result = []
        for operand in operands:
            if isinstance(operand, str) and isinstance(self.sdfg.arrays.get(operand), data.ProcessGrid):
                result.append((operand, type(self.sdfg.arrays[operand]).__name__))
            elif isinstance(operand, str) and operand in self.sdfg.arrays:
                result.append((operand, type(self.sdfg.arrays[operand])))
            elif isinstance(operand, str) and operand in self.scope_arrays:
                result.append((operand, type(self.scope_arrays[operand])))
            elif isinstance(operand, tuple(dtypes.dtype_to_typeclass().keys())):
                if isinstance(operand, (bool, numpy.bool_)):
                    result.append((operand, "BoolConstant"))
                else:
                    result.append((operand, "NumConstant"))
            elif isinstance(operand, sympy.Basic):
                result.append((operand, "symbol"))
            else:
                result.append((operand, type(operand)))

        return result

    def _visit_op(self, node: ast.UnaryOp | ast.BinOp | ast.BoolOp, op1: ast.AST, op2: ast.AST):
        opname = None
        try:
            opname = type(node.op).__name__
        except:
            pass

        # Parse operands
        op1_parsed = self._gettype(op1)
        if len(op1_parsed) > 1:
            raise DaceSyntaxError(self, op1, "Operand cannot be a tuple")
        operand1, op1type = op1_parsed[0]
        if op2 is not None:
            op2_parsed = self._gettype(op2)
            if len(op2_parsed) > 1:
                raise DaceSyntaxError(self, op2, "Operand cannot be a tuple")
            operand2, op2type = op2_parsed[0]
        else:
            operand2, op2type = None, None

        # Type-check operands in order to provide a clear error message
        if isinstance(operand1, dtypes.pyobject) or (
            isinstance(operand1, str)
            and operand1 in self.defined
            and isinstance(defined_type(self.defined[operand1]), dtypes.pyobject)
        ):
            raise DaceSyntaxError(
                self,
                op1,
                "Trying to operate on a callback return value with an undefined type. "
                f'Please add a type hint to "{operand1}" to enable using it within the program.',
            )
        if isinstance(operand2, dtypes.pyobject) or (
            isinstance(operand2, str)
            and operand2 in self.defined
            and isinstance(defined_type(self.defined[operand2]), dtypes.pyobject)
        ):
            raise DaceSyntaxError(
                self,
                op2,
                "Trying to operate on a callback return value with an undefined type. "
                f'Please add a type hint to "{operand2}" to enable using it within the program.',
            )

        func = oprepo.Replacements.getop(op1type, opname, otherclass=op2type)
        if func is None:
            # Check for SDFG as fallback
            func = oprepo.Replacements.getop(op1type, opname, otherclass=op2type)
            if func is None:
                op1name = op1type.__name__ if isinstance(op1type, type) else op1type
                op2name = op2type.__name__ if isinstance(op2type, type) else op2type
                raise DaceSyntaxError(self, node, f"Operator {opname} is not defined for types {op1name} and {op2name}")

        self._add_state("%s_%d" % (type(node).__name__, node.lineno))
        self.last_block.set_default_lineinfo(self.current_lineinfo)
        try:
            result = func(self, self.sdfg, self.last_block, operand1, operand2)
        except SyntaxError as ex:
            raise DaceSyntaxError(self, node, str(ex))
        if not isinstance(result, (list, tuple)):
            results = [result]
        else:
            results = result
        for r in results:
            if isinstance(r, str) and r in self.sdfg.arrays:
                if r in self.variables.keys():
                    raise DaceSyntaxError(self, node, f"Variable {r} has been already defined")
                self.variables[r] = r

        self.last_block.set_default_lineinfo(None)

        return result

    def visit_IfExp(self, node: ast.IfExp):
        """``a if cond else b`` as a symbolic :class:`~dace.symbolic.ITE`.

        Preprocessing folds the conditional away when the condition is known at parse time; what
        reaches here is the runtime case. ``ITE`` is symbolic, so the ordinary assignment path takes it.

        The three operands are read unconditionally, like the links of a chained comparison: an
        operand is a value in a dataflow graph, so evaluating the branch not taken costs a read and
        never a side effect.
        """
        condition = self.evaluated_operand(node.test)
        when_true = self.evaluated_operand(node.body)
        when_false = self.evaluated_operand(node.orelse)
        # ITE is a SYMBOLIC blend, so it can only carry symbols and constants. With a DATA operand
        # the choice is a dataflow one and belongs in a tasklet -- which is exactly what ``where``
        # builds, including the mixed data/constant cases, so it is reused rather than repeated.
        # ``b[i] = a[i] if cond else b[i]`` (an if-then that keeps the old value) is this case.
        if any(
            isinstance(operand, str) and operand in self.sdfg.arrays for operand in (condition, when_true, when_false)
        ):
            from dace.frontend.python.replacements.filtering import _array_array_where

            self._add_state("IfExp_%d" % node.lineno)
            self.last_block.set_default_lineinfo(self.current_lineinfo)
            result = _array_array_where(self, self.sdfg, self.last_block, condition, when_true, when_false)
            self.last_block.set_default_lineinfo(None)
            return result
        return symbolic.ITE(condition, when_true, when_false)

    def visit_UnaryOp(self, node: ast.UnaryOp):
        return self._visit_op(node, node.operand, None)

    def visit_BinOp(self, node: ast.BinOp):
        return self._visit_op(node, node.left, node.right)

    def visit_BoolOp(self, node: ast.BoolOp):
        # A subscript an earlier operand already read faults there first, so only new subscripts can need the guard
        read = subscript_texts(node.values[0])
        for value in node.values[1:]:
            if self.may_fault(value, read):
                return self.short_circuit(node)
            read |= subscript_texts(value)
        last = node.values[0]
        # Syntax of BoolOp is a list of values, we parse left to right
        for i in range(1, len(node.values)):
            last = self._visit_op(node, last, node.values[i])
        return last

    def may_fault(self, node: ast.expr, read: set[str]) -> bool:
        """Whether evaluating ``node`` may read out of bounds: it subscripts an array at an index not provably inside
        the array, and no earlier operand read (``read``, as source text) the same element. Only such an operand
        needs the guard of :meth:`short_circuit`."""
        return any(
            isinstance(n, ast.Subscript) and ast.unparse(n) not in read and not self.in_bounds(n)
            for n in ast.walk(node)
        )

    def in_bounds(self, node: ast.Subscript) -> bool:
        """Whether every index of ``node`` is a constant or an enclosing map parameter inside its array's extent."""
        if not isinstance(node.value, ast.Name):
            return False
        name = {**self.scope_vars, **self.variables}.get(node.value.id, node.value.id)
        desc = {**self.scope_arrays, **self.sdfg.arrays}.get(name)
        indices = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if desc is None or len(indices) != len(desc.shape):
            return False
        for index, extent in zip(indices, desc.shape):
            if isinstance(index, ast.Constant) and isinstance(index.value, int):
                begin = end = index.value
            elif isinstance(index, ast.Name) and index.id in self.index_ranges:
                begin, end = self.index_ranges[index.id]
            else:
                return False
            facts = symbolic.Facts.none()
            begin, end, extent = (sympy.sympify(value) for value in (begin, end, extent))
            if not (
                symbolic.provably_le(sympy.Integer(0), begin, facts) and symbolic.provably_le(end, extent - 1, facts)
            ):
                return False
        return True

    def short_circuit(self, node: ast.BoolOp) -> str:
        """``a and b`` as ``t = a; if t: t = b`` (``or``: ``if not t``): an operand that reads data, such as
        ``a[i]`` in ``i < n and a[i] != 0``, is read only when the operands before it leave the result open."""
        flag, flag_descriptor = self.sdfg.add_scalar(
            f"__bool_{node.lineno}", dtypes.bool_, transient=True, find_new_name=True
        )
        self.variables[flag] = flag
        statements: list[ast.stmt] = [ast.Assign(targets=[ast.Name(id=flag, ctx=ast.Store())], value=node.values[0])]
        for value in node.values[1:]:
            test = ast.Name(id=flag, ctx=ast.Load())
            if isinstance(node.op, ast.Or):
                test = ast.UnaryOp(op=ast.Not(), operand=test)
            assign = ast.Assign(targets=[ast.Name(id=flag, ctx=ast.Store())], value=value)
            statements.append(ast.If(test=test, body=[assign], orelse=[]))
        for statement in statements:
            self.visit(ast.fix_missing_locations(ast.copy_location(statement, node)))
        return flag

    def evaluated_operand(self, node: ast.AST):
        """The single value ``node`` evaluates to, raising on a tuple as the operand paths do."""
        parsed = self._gettype(node)
        if len(parsed) > 1:
            raise DaceSyntaxError(self, node, "Operand cannot be a tuple")
        return parsed[0][0]

    def visit_Compare(self, node: ast.Compare):
        """A comparison, chained or not. ``0 <= i < n`` is the commonest bounds test there is.

        Python defines a chain as the conjunction of its links with every operand evaluated ONCE:
        ``a < b <= c`` is ``(a < b) and (b <= c)`` where ``b`` is read a single time. Rebuilding the
        chain out of AST nodes would visit each middle operand twice -- a second read of a
        subscript, a second call of whatever produced it -- so the operands are evaluated here and
        the VALUES are handed to :meth:`_visit_op`, which takes either (``visit_BoolOp`` already
        does this with its accumulator).

        The links are not short-circuited (``and``/``or`` are, see :meth:`short_circuit`): an operand is a value
        in a dataflow graph, so evaluating one the chain would have skipped costs a read, never a
        side effect.
        """
        if len(node.ops) == 1:
            binop_node = ast.BinOp(
                node.left, node.ops[0], node.comparators[0], lineno=node.lineno, col_offset=node.col_offset
            )
            return self.visit_BinOp(binop_node)
        operands = [self.evaluated_operand(operand) for operand in (node.left, *node.comparators)]
        conjunction = ast.BoolOp(op=ast.And(), values=[], lineno=node.lineno, col_offset=node.col_offset)
        result = None
        for index, op in enumerate(node.ops):
            link = ast.BinOp(
                left=node.left, op=op, right=node.comparators[index], lineno=node.lineno, col_offset=node.col_offset
            )
            value = self._visit_op(link, operands[index], operands[index + 1])
            result = value if result is None else self._visit_op(conjunction, result, value)
        return result

    def _add_read_slice(self, array: str, node: ast.Subscript, expr: MemletExpr):

        arrobj = self.sdfg.arrays[array]

        # Consider array dims (rhs expression)
        has_array_indirection = False
        for arrname in expr.arrdims.values():
            # Boolean arrays only allowed as lhs
            if isinstance(arrname, str) and self.sdfg.arrays[arrname].dtype == dtypes.bool:
                raise IndexError(
                    'Boolean array indexing is only supported for assignment targets (e.g., "A[A > 5] += 1")'
                )
            has_array_indirection = True

        # Add slicing state
        self._add_state("slice_%s_%d" % (array.replace(".", "_"), node.lineno))
        if has_array_indirection:
            # Make copy slicing state
            rnode = self.current_state.add_read(array, debuginfo=self.current_lineinfo)
            return self._array_indirection_subgraph(rnode, expr)

        def range_is_index(range: subsets.Range) -> bool:
            """
            Check if the given subset range is an index.

            Conditions for an index are as follows:
            - tile_size of each range has to be 1
            - the range increment has to be 1
            - start/stop element of the range have to be equal
            """
            for r, t in zip(range.ranges, range.tile_sizes):
                if t != 1 or r[2] != 1 or r[0] != r[1]:
                    return False
            return True

        # We also check the type of the slice attribute of the node
        # in order to distinguish between A[0] and A[0:1], which are semantically different in numpy
        # (the former is an index, the latter is a slice).
        # A[1:2, 1:2] has index-shaped ranges but non-empty slice_dims forces the slice path (stays 2-D).
        is_index = range_is_index(expr.subset) and not isinstance(node.slice, ast.Slice) and not expr.slice_dims
        other_subset = copy.deepcopy(expr.subset)
        strides = list(arrobj.strides)

        # Make new axes and squeeze for scalar subsets (as per numpy behavior)
        # For example: A[0, np.newaxis, 5:7] results in a 1x2 ndarray
        new_axes = []
        if expr.new_axes:
            new_axes = other_subset.unsqueeze(expr.new_axes)
            for i in new_axes:
                strides.insert(i, 1)
        length = len(other_subset)
        # Squeeze only scalar-index dims; a length-1 slice keeps its axis. slice_dims count the axes before new_axes.
        subset_axes = [i for i in range(length) if i not in new_axes]
        nsqz = other_subset.squeeze(ignore_indices=new_axes + [subset_axes[dim] for dim in expr.slice_dims])
        sqz = [i for i in range(length) if i not in nsqz]
        for i in reversed(sqz):
            strides.pop(i)
        if not strides:
            strides = None

        if is_index:
            tmp = self.get_target_name(default=f"{array}_index")
            # The temporary holds a value, not a piece of the array, so let its scope decide the storage
            tmp, tmparr = self.sdfg.add_scalar(tmp, arrobj.dtype, transient=True, find_new_name=True)
        else:
            for i in range(len(other_subset.ranges)):
                rb, re, rs = other_subset.ranges[i]
                if (rs < 0) == True:
                    raise DaceSyntaxError(
                        self,
                        node,
                        "Negative strides are not supported in subscripts. "
                        "Please use a Map scope to express this operation.",
                    )
                re = re - rb
                rb = 0
                if rs != 1:
                    # NOTE: We use the identity floor(A/B) = ceiling((A + 1) / B) - 1
                    # because Range.size() uses the ceiling method and that way we avoid
                    # false negatives when testing the equality of data shapes.
                    # re = re // rs
                    re = symbolic.ceil_div(re + 1, rs) - 1
                    strides[i] *= rs
                    rs = 1
                other_subset.ranges[i] = (rb, re, rs)

            tmp, tmparr = self.sdfg.add_view(
                array, other_subset.size(), arrobj.dtype, storage=arrobj.storage, strides=strides, find_new_name=True
            )
            self.views[tmp] = (
                array,
                Memlet(
                    data=array,
                    subset=str(expr.subset),
                    other_subset=str(other_subset),
                    volume=expr.accesses,
                    wcr=expr.wcr,
                ),
            )
        self.variables[tmp] = tmp
        if not isinstance(tmparr, data.View):
            rnode = self.current_state.add_read(array, debuginfo=self.current_lineinfo)
            wnode = self.current_state.add_write(tmp, debuginfo=self.current_lineinfo)
            # NOTE: We convert the subsets to string because keeping the original symbolic information causes
            # equality check failures, e.g., in LoopToMap.
            self.current_state.add_nedge(
                rnode,
                wnode,
                Memlet(
                    data=array,
                    subset=str(expr.subset),
                    other_subset=str(other_subset),
                    volume=expr.accesses,
                    wcr=expr.wcr,
                ),
            )
        return tmp

    def dominated_by_region(self, defining_region: ControlFlowRegion) -> bool:
        """Whether an assignment made in ``defining_region`` still reaches the current region: it is that region or a
        branch nested in it, with no loop in between (a later iteration may have rebound it)."""
        region = self.cfg_target
        while region is not defining_region:
            if region is None or isinstance(region, (LoopRegion, SDFG)):
                return False
            region = region.parent_graph
        return True

    def drop_shape_versions_written_in(self, loop: ast.For | ast.While):
        """A loop that assigns a scalar re-enters its body with a new value, which a version read before the loop
        does not see: a shape in the body ahead of the write must read the scalar again."""
        # By assignment target, not by ``ctx``: a name the preprocessing builds may carry none (Python 3.12 then has
        # no ``ctx`` attribute at all)
        written = set()
        for node in ast.walk(loop):
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.For)):
                targets = [node.target]
            else:
                continue
            for target in targets:
                written |= bound_names(target)
        for name in written:
            self.shape_promotions.pop(self.variables.get(name, name), None)
            self.forget_scalar_arithmetic(self.variables.get(name, name))

    def nested_in_region(self, defining_region: ControlFlowRegion) -> bool:
        """Whether the current region is ``defining_region`` or nested in it within the same SDFG. Loops in between do
        not matter for a shape symbol: a write to its scalar drops it, and so does entering a loop that writes it."""
        region = self.cfg_target
        while region is not defining_region:
            if region is None or isinstance(region, SDFG):
                return False
            region = region.parent_graph
        return True

    def value_holds_here(
        self, value: symbolic.SymbolicType, defining_region: ControlFlowRegion, versions: frozenset[str] = frozenset()
    ) -> bool:
        """Whether ``value``, bound in ``defining_region``, provably still holds at the current region.

        It holds in that region or in a branch nested in it, with no loop in between (a later
        iteration may have rebound it), while none of its symbols is assigned on an interstate edge
        or as a loop variable. The leaf ``versions`` it was proven from are the exception: each is
        assigned once, ahead of the proof (:meth:`proven_symbol_values`). Such a value also holds
        across a loop nested in its region: every edge it reads ran before the loop, which assigns
        none of them.
        """
        if not (self.nested_in_region(defining_region) if versions else self.dominated_by_region(defining_region)):
            return False
        assigned = {name for edge in self.sdfg.all_interstate_edges(recursive=True) for name in edge.data.assignments}
        assigned.update(
            loop.loop_variable
            for loop in self.sdfg.all_control_flow_regions(recursive=True)
            if isinstance(loop, LoopRegion)
        )
        return not any(str(sym) in assigned - versions for sym in value.free_symbols)

    def proven_symbol_values(self, stand_ins: bool = False) -> dict[symbolic.symbol, symbolic.SymbolicType]:
        """Promoted symbols that provably equal a symbolic value at the current region.

        ``n = N; hc[:n, :n] = c`` bounds the store by ``n``'s promoted symbol while ``c`` is sized by
        ``N``. The symbol stays the extent everywhere, so every read of one assignment names the
        same shape; only a store compares its extents through these values.

        A scalar assigned arithmetic over other scalars (:meth:`record_scalar_arithmetic`) is proven
        here once it is promoted, over its leaves' promoted symbols. With ``stand_ins``, a leaf not
        promoted stands for itself (:meth:`arithmetic_over_versions`): its name is no symbol of the SDFG,
        so such values only compare extents and never enter a memlet.
        """
        proven = {
            sym: value
            for sym, (value, region) in self.promoted_symbol_values.items()
            if self.value_holds_here(value, region)
        }
        for scalar in self.scalar_arithmetic:
            promoted = self.shape_promotions.get(scalar)
            if promoted is None or promoted[0] in proven or not self.nested_in_region(promoted[1]):
                continue
            arithmetic = self.arithmetic_over_versions(scalar, stand_ins)
            if arithmetic is not None and self.value_holds_here(arithmetic[0], promoted[1], arithmetic[1]):
                proven[promoted[0]] = arithmetic[0]
        if stand_ins:
            # A value may name another proven symbol. Resolved as far as they go, two equal extents read the same
            for unused in range(len(proven)):
                resolved = {
                    symbol: symbolic.pystr_to_symbolic(value).xreplace(proven) for symbol, value in proven.items()
                }
                if resolved == proven:
                    break
                proven = resolved
        return proven

    def rebinds_like_python(self, container: str, desc: data.Data) -> bool:
        """Whether a name holding the transient ``container`` can rebind to another container, as Python rebinds it:
        every access to ``container`` so far lies inside the region the assignment is in, so no earlier loop
        iteration or enclosing region still reads the old binding."""
        if not desc.transient or container in self.views:
            return False
        for state in self.sdfg.states():
            if not any(isinstance(node, nodes.AccessNode) and node.data == container for node in state.nodes()):
                continue
            region = state.parent_graph
            while region is not self.cfg_target and region is not self.sdfg:
                region = region.parent_graph
            if region is not self.cfg_target:
                return False
        return True

    def holds_python_value(self, operand) -> bool:
        """Whether ``operand`` is a Python value under NEP 50: a Python number (not a NumPy scalar), a symbolic
        expression, or a scalar that holds one (:attr:`weak_scalars`). Such an operand is weak: it takes the dtype
        of the operand it meets."""
        if isinstance(operand, str):
            return operand in self.weak_scalars
        return symbolic.issymbolic(operand) or (isinstance(operand, Number) and not isinstance(operand, numpy.generic))

    def unproven_extents(
        self, sizes: Sequence[symbolic.SymbolicType], others: Sequence[symbolic.SymbolicType], proven: Mapping
    ) -> list[tuple[symbolic.SymbolicType, symbolic.SymbolicType]]:
        """The pairs of ``sizes`` and ``others`` not provably equal, after ``proven`` already replaced what a memlet
        may name and :meth:`proven_symbol_values` with stand-ins the rest."""
        stand_in = {sym: value for sym, value in self.proven_symbol_values(stand_ins=True).items() if sym not in proven}

        def proved(size: symbolic.SymbolicType) -> symbolic.SymbolicType:
            return size.xreplace(stand_in) if stand_in and symbolic.issymbolic(size) else size

        pairs = [(proved(s), proved(o)) for s, o in zip(sizes, others)]
        # Deriving facts walks the SDFG built so far, once per assignment
        facts = self.proof_facts() if any(extents_need_facts([s], [o], self.sdfg) for s, o in pairs) else None
        return [(s, o) for (s, o), pair in zip(zip(sizes, others), pairs) if inequal_extents(*pair, facts)]

    def proof_facts(self) -> symbolic.Facts:
        """:meth:`facts` for comparing extents through :meth:`proven_symbol_values`: the integer scalars recorded
        arithmetic reads are integers, since a leaf not promoted stands for its own value there."""
        facts = self.facts()
        leaves = frozenset(leaf for _, names, _ in self.scalar_arithmetic.values() for leaf in names)
        if leaves <= facts.integers:
            return facts
        return symbolic.Facts(facts.relations, facts.integers | leaves, check=False)

    def forget_scalar_arithmetic(self, scalar: str) -> None:
        """A write to ``scalar`` ends the arithmetic it was assigned and every arithmetic that reads it."""
        self.scalar_arithmetic.pop(scalar, None)
        for name in [name for name, (_, leaves, _) in self.scalar_arithmetic.items() if scalar in leaves]:
            del self.scalar_arithmetic[name]

    def record_scalar_arithmetic(self, target: ast.AST, value: ast.AST) -> None:
        """Remember ``n = a + (b - c) * s`` over integer scalars ``a``, ``b``, ``c`` as that expression of their names,
        and a length ``n = max(0, b - c)``.

        The assignment runs as a tasklet, so the scalar's promoted symbol is opaque: a strided slice
        ``out[a:n:s]`` sized ``ceiling((n - a)/s)`` cannot be matched against an operand sized
        ``b - c`` (a transposed convolution's tap). Once it is promoted,
        :meth:`proven_symbol_values` proves the scalar's symbol from its leaves. Only
        integer arithmetic over this SDFG's integer scalars, symbols and integer constants is kept,
        and an assignment that reads its own target is not.
        """
        if not isinstance(target, ast.Name):
            return
        name = self.variables.get(target.id)
        desc = self.sdfg.arrays.get(name) if isinstance(name, str) else None
        if not isinstance(desc, data.Scalar) or desc.dtype not in dtypes.INTEGER_TYPES:
            return
        arithmetic = self.integer_arithmetic(value, lengths=True)
        if arithmetic is None or not arithmetic[1] or name in arithmetic[1].values():
            return
        expr, scalars, constants = arithmetic
        repl = {leaf: symbolic.symbol(scalar) for leaf, scalar in scalars.items()}
        self.scalar_arithmetic[name] = (
            expr.xreplace({**repl, **constants}),
            frozenset(scalars.values()),
            self.cfg_target,
        )

    def arithmetic_over_versions(
        self, scalar: str, stand_ins: bool
    ) -> tuple[symbolic.SymbolicType, frozenset[str]] | None:
        """The arithmetic ``scalar`` was assigned, over its leaves' current version symbols, or ``None``.

        A promoted leaf reads as its version symbol, so the proof adds no state. A leaf not promoted
        here gives ``None``, or with ``stand_ins`` stays the symbol of its own name: every write to a scalar forgets each arithmetic that
        reads it, so all recorded arithmetic names the same value of that leaf and two of them
        compare exactly through it (a transposed convolution's ``iy0 = iy_lo`` against ``oy_hi =
        oy_lo + (iy_hi - iy_lo) * s`` when only ``iy0``, ``iy1`` and ``oy_lo`` are ever promoted). The
        arithmetic itself must still reach the current region. A loop in between does not stop it:
        one that writes the scalar or a leaf forgets the arithmetic on entry
        (:meth:`drop_shape_versions_written_in`)."""
        recorded = self.scalar_arithmetic.get(scalar)
        if recorded is None or not self.nested_in_region(recorded[2]):
            return None
        expr, leaves, _ = recorded
        repl, versions = {}, set()
        for leaf in leaves:
            promoted = self.shape_promotions.get(leaf)
            if promoted is not None and self.nested_in_region(promoted[1]):
                repl[symbolic.symbol(leaf)] = promoted[0]
                versions.add(str(promoted[0]))
            elif not stand_ins:
                return None
            elif (nested := self.arithmetic_over_versions(leaf, stand_ins)) is not None:
                # ``count = max(0, hi - lo)`` read by ``n = count + 0``: the leaf's own arithmetic still holds
                repl[symbolic.symbol(leaf)] = nested[0]
                versions |= nested[1]
        return expr.xreplace(repl), frozenset(versions)

    def promote_scalar_to_symbol(self, scalar: str, key: str | None = None) -> symbolic.symbol:
        """
        Reads a scalar into a symbol on an interstate edge, leaving its descriptor in place.

        :param scalar: Name of the scalar data descriptor to read.
        :param key: Cache key: promotions of the same subscript expression reuse one symbol. Without a key it is a
                    shape promotion: one symbol per VERSION of the scalar, shared by every shape sized from it until
                    the scalar is written again, so two shapes sized from the same reassigned scalar keep their own
                    values.
        :return: The symbol carrying the scalar's value.
        """
        desc = self.sdfg.arrays[scalar]
        # The scalar itself (a shape, or a subscript naming it) maps to one symbol per version, so a slice
        # ``pol[:n]`` and a later ``np.ones(n)`` agree; a computed index keeps its expression's symbol.
        version = key in (None, scalar) or self.variables.get(key) == scalar
        if version and scalar in self.shape_promotions:
            version_sym, region = self.shape_promotions[scalar]
            if self.nested_in_region(region):
                if key is None:
                    self.globals[str(version_sym)] = version_sym
                return version_sym
        # A scalar of an enclosing scope (an input) gets a name of this SDFG: the enclosing scope may promote the same
        # scalar on other paths, and memlets that leave this SDFG must not mistake one for the other.
        base = f"__sym_{scalar}" if desc.transient else f"__sym_{scalar}_{self.sdfg.label}"
        # A computed index follows No-View nested SDFGs: one symbol per scalar, re-assigned at every promotion.
        sym = None if version else (self.indirections.get(key) or self.promoted_scalars.get(scalar))
        if sym is None:
            # A shape symbol never takes the bare name a computed index reuses; neither shadows an existing symbol.
            name = base
            if version or not self.sdfg.is_name_free(base):
                name = next(f"{base}_{i}" for i in itertools.count() if self.sdfg.is_name_free(f"{base}_{i}"))
            # Declared, so the visitor's later reads (a loop range, a shape) find the promoted symbol and its type
            sym = dace.symbol(name, dtype=dtypes.symbol_type_of_scalar(desc.dtype))
            self.sdfg.add_symbol(sym)
            if not version:
                self.promoted_scalars[scalar] = sym
                self.indirections[key] = sym
            elif key is None:
                # Shape symbols must resolve inside nested scopes, which look up free symbols in ``globals``.
                # Subscript promotions stay out: they shadow names there.
                self.globals[name] = sym
        state = self._add_state(f"promote_{scalar}_to_{sym}")
        if version:
            # A call region runs once, in sequence, so its symbol holds for the rest of the caller's region.
            region = self.cfg_target
            while isinstance(region, FunctionCallRegion):
                region = region.parent_graph
            self.shape_promotions[scalar] = (sym, region)
        if version and key is None:
            self.size_symbols.append(str(sym))
        edge = state.parent_graph.in_edges(state)[0]
        # A Scalar reads by name; a size-1 array needs the subscript, or the assignment takes its pointer. Only an
        # access node binds a view, so an edge reads the array behind it.
        rhs = scalar
        if not isinstance(desc, data.Scalar):
            subset = subsets.Range([(0, 0, 1)] * len(desc.shape))
            source = scalar
            while source in self.views:
                source, memlet = self.views[source]
                subset = memlet.subset.compose(subset)
            rhs = f"{source}[{', '.join(map(str, subset.min_element()))}]"
        edge.data.assignments = {str(sym): rhs}
        # One read that may see another value (a loop iteration after a rebind) spoils the symbol for good.
        known = self.symbolic_scalar_values.get(scalar)
        if known is not None and str(sym) not in self.unproven_symbols and self.value_holds_here(*known):
            self.promoted_symbol_values[sym] = known
        else:
            self.promoted_symbol_values.pop(sym, None)
            self.unproven_symbols.add(str(sym))
        return sym

    #: AST nodes a slice bound, a shape or a scalar assignment may be built from and still be read as plain integer
    #: arithmetic. ``//`` arrives as ``PyFloor(a, b)``, which reads as ``py_floor``, Python's floor division on integers.
    INTEGER_ARITHMETIC_NODES = (
        ast.Expression,
        ast.Name,
        ast.Load,
        ast.Constant,
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.FloorDiv,
        ast.USub,
        ast.UAdd,
        ast.Call,
    )

    def integer_arithmetic(self, node: ast.AST, lengths: bool = False) -> tuple[sympy.Expr, dict, dict] | None:
        """``node`` as integer arithmetic over this SDFG's integer scalars, symbols and integer constants: the
        expression, its scalar leaves (leaf -> the SDFG scalar's name) and its constant leaves (leaf -> value), or
        ``None`` when anything else appears -- a call, a subscript, a float, an array, a name only ``visit`` maps.
        With ``lengths``, ``max(0, n)`` is arithmetic too.
        """

        def is_length(sub: ast.AST) -> bool:
            """Whether ``sub`` is ``max(0, n)``."""
            return (
                lengths
                and isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id == "max"
                and len(sub.args) == 2
                and isinstance(sub.args[0], ast.Constant)
                and sub.args[0].value == 0
                and not sub.keywords
            )

        if not isinstance(node, (ast.BinOp, ast.UnaryOp)) and not is_length(node):
            return None  # a bare name or constant already promotes exactly; leave that path alone
        for sub in ast.walk(node):
            if not isinstance(sub, self.INTEGER_ARITHMETIC_NODES):
                return None
            # The only other call is Python's ``//``, which preprocessing spelled ``PyFloor(a, b)``
            if (
                isinstance(sub, ast.Call)
                and not is_length(sub)
                and not (isinstance(sub.func, ast.Name) and sub.func.id == "PyFloor" and not sub.keywords)
            ):
                return None
            if isinstance(sub, ast.Constant) and not isinstance(sub.value, (int, numpy.integer)):
                return None
        try:
            expr = symbolic.pystr_to_symbolic(astutils.unparse(node))
        except Exception:  # noqa: BLE001 - an unparseable expression is simply not arithmetic
            return None

        defined_vars = {**self.variables, **self.scope_vars}
        scalars, constants = {}, {}
        for leaf in sorted(expr.free_symbols, key=str):
            name = str(leaf)
            # ``variables`` maps symbols onto themselves as well as data onto their descriptors, so
            # membership there says nothing; what the name RESOLVES to is the question. The value
            # is not always a string (a symbol maps to its own symbol object), hence ``str``.
            resolved = str(defined_vars.get(name, name))
            # Only THIS SDFG's data can be promoted: the promotion reads the descriptor from
            # ``self.sdfg.arrays`` and writes the assignment on an interstate edge of this SDFG.
            # A scalar that lives in an enclosing scope (a program argument used inside a map body,
            # say) is not there, so it goes back to the materializing path that handled it before.
            if resolved not in self.sdfg.arrays and resolved in self.scope_arrays:
                return None
            desc = self.sdfg.arrays.get(resolved)
            if isinstance(desc, data.Scalar):
                if desc.dtype not in dtypes.INTEGER_TYPES:
                    return None
                scalars[leaf] = resolved
            elif desc is not None:
                return None  # an array is no integer
            elif isinstance(self.sdfg.constants.get(resolved), (int, numpy.integer)):
                constants[leaf] = int(self.sdfg.constants[resolved])
            elif resolved != name:
                return None  # the source name is not the SDFG name; only ``visit`` knows the mapping
            elif not (name in self.sdfg.symbols or isinstance(self.globals.get(name), symbolic.symbol)):
                return None
        return expr, scalars, constants

    def slice_bound_over_promoted_leaves(self, node: ast.AST):
        """A COMPOUND slice bound such as ``pad + N`` as one symbolic expression whose scalar
        leaves are promoted individually, or ``None`` to fall back to materializing it.

        Visiting the expression instead evaluates it into a scalar transient and promotes THAT to
        a single opaque symbol, which loses the arithmetic: ``buf[pad : pad + N] = x`` then sizes
        its target ``__sym_buf_slice - __sym_pad``. That is ``N``, but no consumer can see it, so
        the frontend rejects the copy as a shape mismatch even though the extents are identical.
        Promoting ``pad`` alone and keeping ``+ N`` symbolic makes the extent literally ``N``.

        Refuses anything that is not integer arithmetic over names already in scope -- a call, a
        subscript, a float, a name that is an array rather than a scalar -- so the fallback still
        handles every shape it handled before.
        """
        arithmetic = self.integer_arithmetic(node)
        # Nothing to promote means the bound is pure symbol arithmetic, which the fallback already
        # handles correctly -- and handles in the scope's own symbol instances rather than in ones
        # minted from the source text. Only the scalar case is this method's business.
        if arithmetic is None or not arithmetic[1]:
            return None
        expr, scalars, constants = arithmetic
        repl = {leaf: self.promote_scalar_to_symbol(scalar) for leaf, scalar in scalars.items()}
        return expr.subs({**repl, **constants})

    def _parse_subscript_slice(self, s: ast.AST, multidim: bool = False) -> Any | tuple[Any | str | symbolic.symbol]:
        """Parses the slice attribute of an ast.Subscript node.
        Scalar data are promoted to symbols.
        """

        def _symbolic_operands(node: ast.AST) -> bool:
            """Whether ``node`` is integer arithmetic on scalars, symbols and constants."""
            if isinstance(node, ast.BinOp):
                return (
                    isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod))
                    and _symbolic_operands(node.left)
                    and _symbolic_operands(node.right)
                )
            if isinstance(node, ast.UnaryOp):
                return isinstance(node.op, (ast.USub, ast.UAdd)) and _symbolic_operands(node.operand)
            if isinstance(node, ast.Constant):
                return isinstance(node.value, int) and not isinstance(node.value, bool)
            if isinstance(node, ast.Name):
                if node.id in self.sdfg.arrays:
                    desc = self.sdfg.arrays[node.id]
                    return isinstance(desc, data.Scalar) and desc.dtype in dtypes.INTEGER_TYPES
                return True  # A symbol, or a map or loop parameter
            return False

        def _symbolic(node: ast.AST) -> sympy.Basic | int:
            """The symbolic value of an expression that ``_symbolic_operands`` accepts, promoting its scalars."""
            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, ast.Name):
                if node.id in self.sdfg.arrays:
                    return _promote(node)
                value = self.visit(node)
                if isinstance(value, str):
                    dtype = self.sdfg.symbols.get(value, dtypes.int64)
                    value = symbolic.symbol(value, dtype=dtype)
                return value
            if isinstance(node, ast.UnaryOp):
                operand = _symbolic(node.operand)
                return -operand if isinstance(node.op, ast.USub) else operand
            left, right = _symbolic(node.left), _symbolic(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.FloorDiv):
                return symbolic.py_floor(left, right)
            return sympy.Mod(left, right)

        def _promote(node: ast.AST, slice_bound: bool = False) -> Any | str | symbolic.symbol:
            # Arithmetic on scalars stays symbolic in each scalar, so that related bounds (e.g., ``r0`` and
            # ``r0 + 16``) share their symbols and the size of the slice is known
            if (
                isinstance(node, (ast.BinOp, ast.UnaryOp))
                and _symbolic_operands(node)
                and any(isinstance(n, ast.Name) and n.id in self.sdfg.arrays for n in ast.walk(node))
            ):
                return _symbolic(node)

            node_str = astutils.unparse(node)
            if isinstance(node, str):
                scalar = node_str
            else:
                # Only a slice bound needs its leaves promoted separately: its extent is a difference of two
                # bounds, and one opaque symbol per bound hides that arithmetic. A bare index promotes whole.
                folded = self.slice_bound_over_promoted_leaves(node) if slice_bound else None
                if folded is not None:
                    return folded
                scalar = self.visit(node)
                # A replacement returns its results as a list; only a list/tuple display is a literal index list,
                # a one-element list from anything else is a computed index.
                if (
                    isinstance(scalar, (list, tuple))
                    and len(scalar) == 1
                    and not isinstance(node, (ast.List, ast.Tuple))
                ):
                    scalar = scalar[0]
            if isinstance(scalar, str) and scalar in self.sdfg.arrays:
                if isinstance(self.sdfg.arrays[scalar], data.Scalar):
                    return self.promote_scalar_to_symbol(scalar, key=node_str)
            return scalar

        if isinstance(s, (Number, bool, numpy.bool_, sympy.Basic)):
            res = s
        elif isinstance(s, ast.Constant):  # 1D index (since Python 3.9)
            # Special case for Python slice objects
            if isinstance(s.value, slice):
                res = self.visit(s)
            else:
                res = self._visit_ast_or_value(s)
                if isinstance(res, ast.Constant):
                    res = res.value
        elif isinstance(s, ast.Slice):
            lower = s.lower
            if isinstance(lower, ast.AST):
                lower = _promote(lower, slice_bound=True)
            upper = s.upper
            if isinstance(upper, ast.AST):
                upper = _promote(upper, slice_bound=True)
            step = s.step
            if isinstance(step, ast.AST):
                step = _promote(step, slice_bound=True)
            if multidim:
                res = (lower, upper, step)
            else:
                res = ((lower, upper, step),)
        elif isinstance(s, ast.Tuple):
            if multidim:  # Tuple inside the multi-dimensional index (i.e., "A[(1,2,3),]")
                res = [self._parse_subscript_slice(d, multidim=True) for d in s.elts]
            else:
                res = tuple(self._parse_subscript_slice(d, multidim=True) for d in s.elts)
        else:
            res = _promote(s)
        # Unpack tuple of a single Python slice object
        if isinstance(res, (list, tuple)) and len(res) == 1 and isinstance(res[0], slice):
            res = res[0]
        return res

    ### Subscript (slicing) handling
    def visit_Subscript(self, node: ast.Subscript, inference: bool = False):

        is_read: bool = not isinstance(node.ctx, ast.Store)

        # Obtain array/tuple
        node_parsed = self._gettype(node.value)

        if len(node_parsed) > 1 or (
            len(node_parsed) == 1
            and isinstance(node_parsed[0], tuple)
            and node_parsed[0][1] in ("symbol", "NumConstant")
        ):
            # If the value is a tuple of constants (e.g., array.shape) and the
            # slice is constant, return the value itself
            nslice = self.visit(node.slice)
            if isinstance(nslice, (Index, Number)):
                v = nslice
                try:
                    value, valtype = node_parsed[int(v)]
                    return value
                except (TypeError, ValueError):
                    pass  # Passthrough to exception

            raise DaceSyntaxError(
                self,
                node.value,
                f"Subscript {[t[1] for t in node_parsed]} unsupported. "
                "DaCe supports sequence of dace.data or an attribute of a dace.data. "
                "Try `dace.unroll` for more complex types.",
            )
        array, arrtype = node_parsed[0]
        if arrtype == "str" or arrtype in dtypes._CTYPES:
            raise DaceSyntaxError(self, node, f'Type "{arrtype}" cannot be sliced')
        if arrtype == "NumConstant":
            return array

        # Visit slice contents
        # TODO: Maybe we actually want to do scalar promotion even in inference
        # mode
        nslice = self._parse_subscript_slice(node.slice)

        # Try to construct memlet from subscript
        node.value = ast.Name(id=array)
        defined = dace.sdfg.NestedDict({**self.sdfg.arrays, **self.defined})

        if arrtype is data.Scalar and array in defined and isinstance(defined[array].dtype, dtypes.pyobject):
            raise DaceSyntaxError(
                self,
                node,
                f'Object "{array}" is defined as a callback return value and cannot be sliced. '
                "Consider adding a type hint to the variable.",
            )

        expr: MemletExpr = ParseMemlet(self, defined, node, nslice)

        if inference:
            rng = expr.subset
            rng.offset(rng, True)
            return self.sdfg.arrays[array].dtype, rng.size()

        if is_read:
            return self._add_read_slice(array, node, expr)
        else:
            raise NotImplementedError("Write slicing not implemented")

    def _visit_ast_or_value(self, node: ast.AST) -> Any:
        result = self.visit(node)
        newnode = None
        if result is None:
            return node
        if isinstance(result, (list, tuple)):
            res_num = len(result)
        else:
            res_num = 1
            result = [result]
        out = []
        for i, r in enumerate(result):
            if isinstance(r, ast.AST):
                newnode = r
            elif isinstance(r, (Number, numpy.bool_)):
                newnode = ast.Constant(value=r, kind="")
            else:
                newnode = ast.Name(id=r)
            ast.copy_location(newnode, node)
            out.append(newnode)
        if res_num == 1:
            out = out[0]
        return out

    def visit_Index(self, node: Index) -> Any:
        if isinstance(node.value, ast.Tuple):
            for i, elt in enumerate(node.value.elts):
                node.value.elts[i] = self._visit_ast_or_value(elt)
            return node
        node.value = self._visit_ast_or_value(node.value)
        return node

    def visit_ExtSlice(self, node: ExtSlice) -> Any:
        for i, dim in enumerate(node.dims):
            node.dims[i] = self._visit_ast_or_value(dim)

        return node

    def make_slice(self, arrname: str, rng: subsets.Range):

        array = arrname
        arrobj = self.sdfg.arrays[arrname]

        # Add slicing state
        # TODO: naming issue, we don't have the linenumber here
        self._add_state(f"slice_{array}")
        rnode = self.current_state.add_read(array, debuginfo=self.current_lineinfo)
        other_subset = copy.deepcopy(rng)
        other_subset.squeeze()
        if _subset_has_indirection(rng, self):
            memlet = Memlet.simple(array, rng)
            tmp = self.sdfg._find_new_name(f"{arrname}_indirect_slice")
            tmp = add_indirection_subgraph(self.sdfg, self.current_state, rnode, None, memlet, tmp, self)
        else:
            tmp = self.sdfg._find_new_name(f"{arrname}_slice")
            tmp, tmparr = self.sdfg.add_transient(
                tmp, other_subset.size(), arrobj.dtype, arrobj.storage, find_new_name=True
            )
            wnode = self.current_state.add_write(tmp, debuginfo=self.current_lineinfo)
            # ``Memlet.simple`` keeps the subset by reference, but ``rng`` may be a
            # cached Range shared by sibling slice reads, so give this edge its own copy.
            self.current_state.add_nedge(
                rnode,
                wnode,
                Memlet.simple(
                    array, copy.deepcopy(rng), num_accesses=rng.num_elements(), other_subset_str=other_subset
                ),
            )
        return tmp, other_subset

    def _index_literal_to_constant(self, aname: str, indices: list[Any] | tuple[Any, ...]) -> numpy.ndarray:
        """
        Converts a list or tuple literal used as an advanced index (e.g., ``A[[0, 2, 4]]``) to a constant
        integer array.

        :param aname: The name of the array being indexed, used for error reporting.
        :param indices: The elements of the literal, as returned by the subscript slice parser.
        :return: A NumPy array with the contents of the literal.
        :raise DaceSyntaxError: If an element is not an integer known at parse time.
        """
        values = []
        for elem in indices:
            if isinstance(elem, Number):
                values.append(elem)
                continue
            # Elements are already parsed at this point, so only AST leftovers go back through the visitor.
            value = symbolic.pystr_to_symbolic(self._parse_value(elem) if isinstance(elem, ast.AST) else str(elem))
            if not value.is_Integer:
                node = self.current_ast_stack[-1] if self.current_ast_stack else None
                raise DaceSyntaxError(
                    self,
                    node,
                    f'Element "{value}" of the index list used to index "{aname}" is not an integer '
                    "known at parse time. Store the indices in an integer array and index with that array instead.",
                )
            values.append(int(value))

        return numpy.array(values, dtype=dtypes.typeclass(int).type)

    def _compute_output_shape_from_advanced_indexing(self, aname: str, expr: MemletExpr) -> list[symbolic.SymbolicType]:
        """
        Computes the output shape of a slicing operation with advanced indexing.

        :param aname: The name of the array being sliced.
        :param expr: The MemletExpr object representing the slicing operation.
        :return: A list of symbolic dimensions representing the output shape.
        """
        # The output shape is the shape of all contiguous advanced indexing arrays, after broadcasting with each other
        # Start with all basic indexing dimensions, setting advanced indexing dimensions to None
        output_shape = [s if i not in expr.arrdims else None for i, s in enumerate(expr.subset.size())]
        # If any advanced indexing is found, mark any scalar dimension as advanced indices too
        if expr.arrdims:
            output_shape = [None if rng[0] == rng[1] else s for s, rng in zip(output_shape, expr.subset.ndrange())]

        # Mark every dimension that starts with None as an advanced indexing "chunk"
        advanced_dims = [
            i for i, s in enumerate(output_shape) if s is None and (i == 0 or output_shape[i - 1] is not None)
        ]
        # If there is more than one contiguous advanced indexing chunk, move all advanced indices to the beginning
        prefix_dims = len(advanced_dims) > 1
        if prefix_dims:
            output_shape = [None] + [s for s in output_shape if s is not None]
            dim_position = 0
        else:
            dim_position = advanced_dims[0]

        # Add new axes
        for new_axis in expr.new_axes:
            if prefix_dims:
                output_shape.insert(new_axis + 1, 1)
            else:
                output_shape.insert(new_axis, 1)
                if new_axis <= dim_position:
                    dim_position += 1

        # Contract contiguous None dimensions that appear multiple times in a row
        output_shape = [
            s for i, s in enumerate(output_shape) if s is not None or i == 0 or output_shape[i - 1] is not None
        ]

        # Broadcast all advanced indexing expressions together
        chunk_shape = None
        # Get the advanced indexing expressions
        for arrname in expr.arrdims.values():
            if isinstance(arrname, str):  # Array or constant
                if arrname in self.sdfg.arrays:
                    desc = self.sdfg.arrays[arrname]
                elif arrname in self.sdfg.constants:
                    desc = self.sdfg.constants[arrname]
                else:
                    raise NameError(f'Array "{arrname}" used in indexing "{aname}" not found')
                shape = desc.shape
            else:  # Literal list or tuple, add as constant and use shape
                shape = self._index_literal_to_constant(aname, arrname).shape

            if chunk_shape is not None:
                chunk_shape, *_ = broadcast_together(shape, chunk_shape, facts=self.sdfg.facts())
            else:
                chunk_shape = tuple(shape)

        # Replace the advanced indexing dimensions with the broadcasted shape
        output_shape = output_shape[:dim_position] + list(chunk_shape) + output_shape[dim_position + 1 :]

        return output_shape

    def _create_memlets_from_advanced_indexing(
        self, aname: str, expr: MemletExpr
    ) -> tuple[dict[str, subsets.Range], Memlet, Memlet, list[Memlet]]:
        """
        Creates the input memlets and index expression of a slicing operation with advanced indexing.
        Returns four elements: a dictionary mapping an index name (e.g., ``__i0``) to the range to access, a memlet
        representing the array access for reading, a memlet representing the array access for writing, and a list of
        memlets representing any other input index arrays.

        This method also creates new constant arrays for indexing arrays used in advanced indexing expressions.

        :param aname: The name of the array being sliced.
        :param expr: The MemletExpr object representing the slicing operation.
        :return: A tuple of (index mapping, input array memlet, output array memlet, input index memlets).
        """
        # Compute input subset and index mapping for the basic indexing expressions (ranges and scalars)
        ndrange = expr.subset.ndrange()
        output_ndrange = [
            (dace.symbol(f"__i{i}"), dace.symbol(f"__i{i}"), 1) if rng[0] != rng[1] else (0, 0, 1)
            for i, rng in enumerate(ndrange)
        ]
        # Create the input index subset by offsetting the output index subset
        input_subset = subsets.Range(
            [(rb + ind * rs, rb + ind * rs, 1) for (rb, _, rs), (ind, _, _) in zip(ndrange, output_ndrange)]
        )
        index_mapping = {
            f"__i{i}": (0, s - 1, 1) for i, (s, rng) in enumerate(zip(expr.subset.size(), ndrange)) if rng[0] != rng[1]
        }
        index_memlets: list[Memlet] = []

        # Fast path: no advanced indexing
        if not expr.arrdims:
            for new_axis in reversed(expr.new_axes):
                output_ndrange.insert(new_axis, (0, 0, 1))
            return (
                index_mapping,
                Memlet(data=aname, subset=input_subset),
                Memlet(data=aname, subset=subsets.Range(output_ndrange)),
                index_memlets,
            )

        # The output shape is the shape of all contiguous advanced indexing arrays, after broadcasting with each other

        # Start with all basic indexing dimensions, setting advanced indexing dimensions to None
        output_shape = [s if i not in expr.arrdims else None for i, s in enumerate(expr.subset.size())]

        # If any advanced indexing is found, mark any scalar dimension as advanced indices too
        output_shape = [None if rng[0] == rng[1] else s for s, rng in zip(output_shape, expr.subset.ndrange())]

        # Create output subset based on the shape
        output_ndrange = [None if output_shape[i] is None else rng for i, rng in enumerate(output_ndrange)]

        # Mark every dimension that starts with None as an advanced indexing "chunk"
        advanced_dims = [
            i for i, s in enumerate(output_shape) if s is None and (i == 0 or output_shape[i - 1] is not None)
        ]
        # If there is more than one contiguous advanced indexing chunk, move all advanced indices to the beginning
        prefix_dims = len(advanced_dims) > 1
        if prefix_dims:
            output_shape = [None] + [s for s in output_shape if s is not None]
            output_ndrange = [None] + [rng for rng in output_ndrange if rng is not None]
            dim_position = 0
        else:
            dim_position = advanced_dims[0]

        # Add new axes
        for new_axis in reversed(expr.new_axes):
            if prefix_dims:
                output_shape.insert(new_axis + 1, 1)
                output_ndrange.insert(new_axis + 1, (0, 0, 1))
            else:
                output_shape.insert(new_axis, 1)
                output_ndrange.insert(new_axis, (0, 0, 1))
                if new_axis <= dim_position:
                    dim_position += 1

        # Contract contiguous None dimensions that appear multiple times in a row
        output_shape = [
            s for i, s in enumerate(output_shape) if s is not None or i == 0 or output_shape[i - 1] is not None
        ]
        output_ndrange = [
            rng
            for i, rng in enumerate(output_ndrange)
            if rng is not None or i == 0 or output_ndrange[i - 1] is not None
        ]

        # Broadcast all advanced indexing expressions together
        advidx_shape = None
        out_idx = None
        advidx_arrays = {}
        # Get the advanced indexing expressions
        for i, idxarrname in expr.arrdims.items():
            if isinstance(idxarrname, str):  # Array or constant
                if idxarrname in self.sdfg.arrays:
                    desc = self.sdfg.arrays[idxarrname]
                elif idxarrname in self.sdfg.constants:
                    desc = self.sdfg.constants[idxarrname]
                else:
                    raise NameError(f'Array "{idxarrname}" used in indexing "{aname}" not found')
                shape = desc.shape
            else:  # Literal list or tuple, add as constant and use shape
                carr = self._index_literal_to_constant(aname, idxarrname)
                cname = self.sdfg.find_new_constant(f"__ind{i}_{aname}")
                self.sdfg.add_constant(cname, carr)
                self.sdfg.arrays[cname] = self.sdfg.constants_prop[cname][0]
                self.sdfg.arrays[cname].transient = True
                idxarrname = cname
                shape = carr.shape

            # Set the actual name of the advanced indexing array
            advidx_arrays[i] = (idxarrname, shape)

            # Loop once to get the broadcasted shape
            if advidx_shape is not None:
                advidx_shape, _, out_idx, *_ = broadcast_together(shape, advidx_shape, facts=self.sdfg.facts())
            else:
                advidx_shape = tuple(shape)
                out_idx = ",".join([f"__i{i}" for i in range(len(shape))])

        # Rename indices to avoid conflicts
        out_idx = out_idx.replace("__i", "__ind")
        advidx_index = []
        # Set the index mapping for the broadcasted array
        for idx, s in zip(out_idx.split(","), advidx_shape):
            index_mapping[idx.strip()] = (0, s - 1, 1)
            symidx = symbolic.pystr_to_symbolic(idx.strip())
            advidx_index.append((symidx, symidx, 1))

        # Loop over the advanced indexing expressions again to create the input memlets
        for i, (idxarrname, shape) in advidx_arrays.items():
            # Set the subset of the input/output array to be the entire array
            input_subset[i] = ndrange[i]

            # A dimension of extent 1 has a single in-bounds element, so gathering from it is a
            # broadcast: the memlet pins that element, the connector squeezes the dimension away
            # (see ConnectorDimensionalityValidator), and the tasklet indexes one dimension fewer.
            if ndrange[i][0] == ndrange[i][1]:
                continue

            # Remove the original index dimension from index mapping
            del index_mapping[f"__i{i}"]

            # NOTE: The indices can be multi-dimensional
            _, _, out_idx, arr_idx, _ = broadcast_together(shape, advidx_shape, facts=self.sdfg.facts())

            # Create the input memlet for this advanced indexing array based on broadcasting rules
            arr_idx = arr_idx.replace("__i", "__ind").split(",")
            # broadcast_together emits a literal 0 for a size-1 dimension, and a compound
            # expression where it offsets one; symbol() accepts neither
            arr_subset = subsets.Range(
                [
                    (symbolic.pystr_to_symbolic(idx.strip()), symbolic.pystr_to_symbolic(idx.strip()), 1)
                    for idx in arr_idx
                ]
            )
            index_memlets.append(Memlet(data=idxarrname, subset=arr_subset))

        # Replace the advanced indexing dimensions with the broadcasted shape
        output_shape = output_shape[:dim_position] + list(advidx_shape) + output_shape[dim_position + 1 :]
        output_ndrange = output_ndrange[:dim_position] + advidx_index + output_ndrange[dim_position + 1 :]

        # Map parameters in output order: ``x[idx]`` of ``x[nnz, b, b]`` writes ``[idx..., b, b]`` contiguously along
        # its last parameter, and the outermost one is the one a parallel schedule shares out.
        order = [str(begin) for begin, _, _ in output_ndrange if str(begin) in index_mapping]
        index_mapping = {p: index_mapping[p] for p in order + [p for p in index_mapping if p not in order]}

        return (
            index_mapping,
            Memlet(data=aname, subset=input_subset, volume=1),
            Memlet(data=aname, subset=subsets.Range(output_ndrange), volume=1),
            index_memlets,
        )

    def _array_indirection_subgraph(self, rnode: nodes.AccessNode, expr: MemletExpr) -> str:
        aname = rnode.data
        idesc = self.sdfg.arrays[aname]

        # Create output shape dimensions based on the sizes of the arrays
        output_shape = self._compute_output_shape_from_advanced_indexing(aname, expr)
        index_mapping, input_memlet, output_memlet, index_memlets = self._create_memlets_from_advanced_indexing(
            aname, expr
        )

        # Create an output array with the right shape
        outname, _ = self.add_temp_transient(output_shape, idesc.dtype)
        output_memlet.data = outname

        # Make slice subgraph - a mapped tasklet with the proper dimensions

        # Compute index expression string. Only the advanced dimensions that survive the connector's
        # squeeze are indexed, so this counts the index memlets rather than the indexed dimensions.
        access_expr = [f"__inp{i}" for i in range(len(index_memlets))]
        access_str = ", ".join(access_expr)
        code = f"__out = __arr[{access_str}]" if access_expr else "__out = __arr"

        # Make mapped tasklet with the proper dimensions
        self.current_state.add_mapped_tasklet(
            "indirection",
            index_mapping,
            inputs={"__arr": input_memlet, **{f"__inp{i}": m for i, m in enumerate(index_memlets)}},
            outputs={"__out": output_memlet},
            code=code,
            external_edges=True,
            debuginfo=self.current_lineinfo,
            input_nodes={rnode.data: rnode},
        )

        return outname

    ##################################
