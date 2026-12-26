# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import ast
import collections
import contextlib
import copy
import ctypes
import functools
import gzip
import importlib.metadata
import json
import os
import pathlib
import random
import re
import shutil
import sys
import time
import types
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from hashlib import md5, sha256
from numbers import Integral
from typing import TYPE_CHECKING, Any, AnyStr, BinaryIO, Optional, Union

import sympy

import dace
import dace.serialize
from dace import data as dt
from dace import dtypes, hooks, symbolic, utils
from dace import memlet as mm
from dace import subsets as sbs
from dace.config import Config, debug_graph_path
from dace.data.distributed import ProcessGrid, RedistrArray, SubArray
from dace.dtypes import validate_name
from dace.frontend.python import astutils
from dace.premises import PremiseKind, PremiseUse, as_use
from dace.properties import (
    CodeBlock,
    CodeProperty,
    DebugInfoProperty,
    DictProperty,
    EnumProperty,
    ListProperty,
    OptionalSDFGReferenceProperty,
    Property,
    TransformationHistProperty,
    make_properties,
)
from dace.sdfg import nodes as nd
from dace.sdfg.graph import (
    SubgraphView,
    copy_edge_index,
    copy_graph_field,
    copy_node_index,
    generate_element_id,
)
from dace.sdfg.premise_repo import PremiseRepo
from dace.sdfg.replace import replace_properties_dict, symbolic_replacements
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.sdfg.symbol_repo import (
    SymbolRepo,
    integer_names,
    interstate_bound_names,
    mapped_scales,
    scope_bound_names,
    scope_from_json,
)
from dace.sdfg.type_inference import infer_expr_type
from dace.sdfg.validation import InvalidSDFGError, validate_sdfg

# NOTE: In shapes, we try to convert strings to integers. In ranks, a string should be interpreted as data (scalar).
ShapeType = Sequence[Integral | str | symbolic.symbol | symbolic.SymExpr | symbolic.sympy.Basic]
RankType = Integral | str | symbolic.symbol | symbolic.SymExpr | symbolic.sympy.Basic


def normalize_shape_entry(entry: Integral | str | symbolic.SymbolicType) -> int | symbolic.SymbolicType:
    """One shape entry as an ``int`` or a symbolic expression, never truncated: ``int(4.7)`` floors, so only
    integers and integer strings go through ``int`` and the descriptor's integral check sees everything else."""
    if isinstance(entry, Integral):
        return int(entry)
    if isinstance(entry, str):
        try:
            return int(entry)
        except ValueError:
            pass
    return dace.symbolic.pystr_to_symbolic(entry)


#: How an MPI launcher tells a rank its rank, most specific first. Read instead of importing
#: mpi4py, which is optional and initializes MPI. All are job-unique; node-local counters are not.
#: Only these mean "this process is a rank of an MPI job" -- a Slurm task is not.
MPI_RANK_VARS = (
    "OMPI_COMM_WORLD_RANK",  # Open MPI and the vendor MPIs built on it
    "MV2_COMM_WORLD_RANK",  # MVAPICH2
    "PMIX_RANK",  # Open MPI 4+, Slurm pmix
    "PMI_RANK",  # MPICH, Intel MPI, Cray MPICH
    "PMI_ID",  # older MPICH
    "FLUX_TASK_RANK",  # Flux
    "PALS_RANKID",  # HPE/Cray PALS
    "ALPS_APP_PE",  # Cray ALPS
)

#: How any launcher tells a task its rank. Adds the Slurm task id, which srun sets whether or not
#: the step runs MPI at all -- enough to name a build folder, not enough to call MPI_Init on.
LAUNCHER_RANK_VARS = MPI_RANK_VARS + ("SLURM_PROCID",)  # srun with no MPI

if TYPE_CHECKING:
    from dace.codegen.compiled_sdfg import CompiledSDFG
    from dace.codegen.instrumentation.data.data_report import InstrumentedDataReport
    from dace.codegen.instrumentation.report import InstrumentationReport
    from dace.sdfg.analysis.schedule_tree.treenodes import ScheduleTreeRoot


def build_folder_root() -> str:
    """The build cache root, one per rank if ``cache_distaware`` is on and a launcher set a rank.

    Ranks that each compile otherwise share a folder and can load each other's half-written library.
    """
    base = Config.get("default_build_folder")
    if not Config.get_bool("cache_distaware"):
        return base
    for var in LAUNCHER_RANK_VARS:
        rank = os.environ.get(var)
        if rank:
            return f"{base}_rank{rank}"
    return base


class NestedDict(dict):
    def __init__(self, mapping=None):
        mapping = mapping or {}
        super().__init__(mapping)

    def __getitem__(self, key):
        # Fast path: an unqualified name has no members to walk, and this is on every sdfg.arrays[...]
        if type(key) is str and "." not in key:
            return super().__getitem__(key)
        tokens = key.split(".") if isinstance(key, str) else [key]
        token = tokens.pop(0)
        result = super().__getitem__(token)
        while tokens:
            token = tokens.pop(0)
            result = result.members[token]
        return result

    def __setitem__(self, key, val):
        if isinstance(key, str) and "." in key:
            raise KeyError("NestedDict does not support setting nested keys")
        super().__setitem__(key, val)

    def __contains__(self, key):
        if type(key) is str and "." not in key:  # fast path, as in __getitem__
            return super().__contains__(key)
        tokens = key.split(".") if isinstance(key, str) else [key]
        token = tokens.pop(0)
        result = super().__contains__(token)
        desc = None
        while tokens and result:
            if desc is None:
                desc = super().__getitem__(token)
            else:
                desc = desc.members[token]
            token = tokens.pop(0)
            result = isinstance(desc, dt.Structure) and token in desc.members
        return result

    def keys(self):
        result = super().keys()
        for k, v in self.items():
            if isinstance(v, dt.Structure):
                result |= {k + "." + x for x in v.keys()}
        return result


def _arrays_to_json(arrays):
    if arrays is None:
        return None
    return {k: dace.serialize.to_json(v) for k, v in arrays.items()}


def _arrays_from_json(obj, context=None):
    if obj is None:
        return {}
    return {k: dace.serialize.from_json(v, context) for k, v in obj.items()}


def _nested_arrays_from_json(obj, context=None):
    if obj is None:
        return NestedDict({})
    return NestedDict({k: dace.serialize.from_json(v, context) for k, v in obj.items()})


class NameCollisionError(NameError):
    """Raised when a new symbol or data descriptor takes a name the SDFG already uses for the other kind."""


def is_scope_bound_name(sdfg: "SDFG", name: str) -> bool:
    """Whether ``name in scope_bound_names(sdfg)``, walking only up to the first scope that binds it."""
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion) and region.loop_variable == name and region.init_statement is not None:
            return True
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nd.MapEntry):
                if name in node.map.params:
                    return True
            elif isinstance(node, nd.ConsumeEntry) and node.consume.pe_index == name:
                return True
            if isinstance(node, nd.EntryNode) and name in node.in_connectors and not name.startswith("IN_"):
                return True
    return False


def root_sdfg(anchor: Any) -> "SDFG":
    """The outermost SDFG holding ``anchor``, an SDFG or a block of one."""
    sdfg = anchor if isinstance(anchor, SDFG) else anchor.sdfg
    while sdfg.parent_sdfg is not None:
        sdfg = sdfg.parent_sdfg
    return sdfg


@contextlib.contextmanager
def memoize_facts(anchor: Any, active: bool = True, fixed_scopes: bool = False) -> Iterator[None]:
    """Compute ``SDFG.facts()`` once per SDFG of ``anchor``'s SDFG tree inside the block, or, with ``active=False``,
    suspend an enclosing memo. The memo lives on the root SDFG.

    ``facts()`` walks every interstate edge and data descriptor of the SDFG, so a span probing one graph many times
    pays it once per SDFG. The caller owns invalidation: it drops every SDFG it changes with :func:`forget_facts`,
    and suspends the memo while a change is under way.

    :param fixed_scopes: the block adds, removes and renames no scope, so the names the scopes of an SDFG bind are
                         walked once for all the SDFGs nested in it.
    """
    root = root_sdfg(anchor)
    enclosing = root._facts_memo, root._scope_names_memo
    root._facts_memo = {} if active else None
    root._scope_names_memo = {} if active and fixed_scopes else None
    try:
        yield
    finally:
        root._facts_memo, root._scope_names_memo = enclosing


def memoized_scope_bound_names(sdfg: "SDFG") -> AbstractSet[str]:
    """``scope_bound_names(sdfg)``, walked once inside ``memoize_facts(fixed_scopes=True)``."""
    memo = root_sdfg(sdfg)._scope_names_memo
    if memo is None:
        return scope_bound_names(sdfg)
    names = memo.get(sdfg)
    if names is None:
        names = memo[sdfg] = scope_bound_names(sdfg)
    return names


def forget_facts(sdfg: "SDFG") -> None:
    """Drop the memoized facts of ``sdfg``, after a change to its symbols, data descriptors or interstate edges."""
    memo = root_sdfg(sdfg)._facts_memo
    if memo is not None:
        memo.pop(sdfg, None)


def forget_all_facts(anchor: Any) -> None:
    """Drop every memoized fact of ``anchor``'s SDFG tree, after a change whose reach over the tree the caller does
    not track."""
    memo = root_sdfg(anchor)._facts_memo
    if memo is not None:
        memo.clear()


def _replace_dict_keys(d, renames: Mapping) -> None:
    """Renames the keys of ``d`` simultaneously. Supports swaps (``a -> b``, ``b -> a``) and symbolic replacements."""
    renames = {str(old): str(new) for old, new in renames.items() if str(old) != str(new) and str(old) in d}
    values = {old: d.pop(old) for old in renames}
    for old, new in renames.items():
        if new in d:
            warnings.warn(f'"{new}" already exists in SDFG')
        d[new] = values[old]


def _remove_dict_keys(d, old):
    if old in d:
        del d[old]


def _replace_dict_values(d, renames: Mapping[str, str]) -> None:
    for k, v in d.items():
        if v in renames:
            d[k] = renames[v]


def _sdfg_build_folder_getter(sdfg: "SDFG") -> str:
    """Returns the path to the build cache folder for ``sdfg``.

    If the build folder was explicitly set it is returned. If not set, then the function
    will derive the root through ``build_folder_root()``, i.e. from the configuration keys
    ``default_build_folder`` and ``cache_distaware``, and name the folder inside it according
    to the configuration key ``cache``.
    It is also important that retrieving the folder through this function does not set
    the build folder in the SDFG.

    :note: This function is used as getter for the ``SDFG.build_folder`` property, do not use directly.
    :note: It is unspecific if the path is absolute or not.
    """
    if getattr(sdfg, "_build_folder", None) is not None:
        return sdfg._build_folder
    cache_config = Config.get("cache")
    base_folder = build_folder_root()
    if cache_config == "single":
        # Always use the same directory, overwriting any other program,
        # preventing parallelism and caching of multiple programs, but
        # saving space and potentially build time
        return os.path.join(base_folder, "single_cache")
    elif cache_config == "hash":
        # Any change to the SDFG will result in a new cache folder. `hash_sdfg()`, not raw
        # `to_json()`: every SDFG/state/node/edge gets a fresh `uuid4` `guid` at construction
        # (`generate_element_id`), so `str(sdfg.to_json())` differs on every build of the SAME
        # program and the folder name -- thus the cache -- would never hit. `hash_sdfg()` strips
        # `guid` along with the other derived/non-identity keys (name, transformation history,
        # instrumentation) before hashing, so it is stable across identical builds while still
        # covering everything that can change the generated code (dataflow, symbols, constants). The compiler
        # configuration picks the backend and its dialect, so the same SDFG built under another one is another program.
        compiler_config = json.dumps(Config.get("compiler"), sort_keys=True, default=str)
        key = sha256((sdfg.hash_sdfg() + compiler_config).encode("utf-8")).hexdigest()
        return os.path.join(base_folder, f"{sdfg.name}_{key}")
    elif cache_config == "unique":
        # Base name on location in memory, so no caching is possible between
        # processes or subsequent invocations
        md5_hash = md5(str(os.getpid()).encode("utf-8")).hexdigest()
        return os.path.join(base_folder, f"{sdfg.name}_{md5_hash}")
    elif cache_config == "name":
        # Overwrites previous invocations, and can clash with other programs
        # if executed in parallel in the same working directory
        return os.path.join(base_folder, sdfg.name)
    else:
        raise ValueError(f"Unknown cache configuration: {cache_config}")


def _sdfg_build_folder_setter(sdfg: "SDFG", new_build_folder: str | None | pathlib.Path) -> None:
    if new_build_folder is None:
        sdfg._build_folder = None
    elif isinstance(new_build_folder, (str, pathlib.Path)):
        sdfg._build_folder = str(new_build_folder)
        if len(sdfg._build_folder) == 0:
            raise ValueError(
                f'Passed the empty string as new build folder to SDFG "{sdfg.name}", to clear it use `None`.'
            )
    else:
        raise TypeError(
            f'Can not assign "{new_build_folder}" ({type(new_build_folder).__name__}) as new build folder to SDFG "{sdfg.name}".'
        )


def memlets_in_ast(node: ast.AST, arrays: dict[str, dt.Data], *, include_scalars: bool = False) -> list[mm.Memlet]:
    """
    Generates a list of memlets from each of the subscripts that appear in the Python AST.
    Assumes the subscript slice can be coerced to a symbolic expression (e.g., no indirect access).
    Can also parse a None check of the form `array is [not] None`.

    :param node: The AST node to find memlets in.
    :param arrays: A dictionary mapping array names to their data descriptors (a-la ``sdfg.arrays``)
    :param include_scalars: If True, include Memlets for scalar accesses. Defaults to False to be backwards compatible.
    :return: A list of Memlet objects in the order they appear in the AST.
    """
    result: list[mm.Memlet] = []

    for subnode in ast.walk(node):
        if isinstance(subnode, ast.Subscript):
            data, slc = astutils.subscript_to_slice(subnode, arrays)
            subset = sbs.Range(slc)
            result.append(mm.Memlet(data=data, subset=subset))
        elif (
            isinstance(subnode, ast.Compare)
            and len(subnode.ops) == 1
            and isinstance(subnode.ops[0], (ast.Is, ast.IsNot))
            and len(subnode.comparators) == 1
            and isinstance(subnode.comparators[0], ast.Constant)
            and subnode.comparators[0].value is None
        ):
            # Parsing `array is [not] None`
            data = astutils.rname(subnode.left)
            if data in arrays:
                result.append(mm.Memlet.from_array(data, arrays[data]))
        elif include_scalars and isinstance(subnode, ast.Name):
            data = astutils.rname(subnode)
            if data in arrays and isinstance(arrays[data], dace.data.Scalar):
                result.append(mm.Memlet.from_array(data, arrays[data]))

    return result


@make_properties
class LogicalGroup:
    """Logical element groupings on a per-SDFG level."""

    nodes = ListProperty(
        element_type=tuple, category="General", desc="Nodes in this group given by [State, Node] id tuples"
    )
    states = ListProperty(element_type=int, category="General", desc="States in this group given by their ids")
    name = Property(dtype=str, category="General", desc="Logical group name")
    color = Property(dtype=str, category="General", desc="Color for the group, given as a hexadecimal string")

    def __init__(self, name, color, nodes=[], states=[]):
        self.nodes = nodes
        self.states = states
        self.color = color
        self.name = name

    def to_json(self):
        retdict = dace.serialize.all_properties_to_json(self)
        retdict["type"] = type(self).__name__
        return retdict

    @staticmethod
    def from_json(json_obj, context=None):
        ret = LogicalGroup("", "")
        dace.serialize.set_properties_from_json(ret, json_obj, context=context, ignore_properties={"type"})
        return ret


def serialized_assignment(rhs: str) -> str:
    """``rhs`` respelled through SymPy, unless it divides with ``/``: the generated C divides integers by truncation,
    SymPy by true division, which it distributes (``(n + 255) / 256`` read back as ``int_floor(n, 256) + 0.99609375``).
    """
    if any(isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) for node in ast.walk(ast.parse(rhs))):
        return rhs
    return symbolic.symstr(symbolic.pystr_to_symbolic(rhs))


@functools.lru_cache(maxsize=16384, typed=True)
def assignment_rhs_symbol_names(rhs: str) -> frozenset[str]:
    """The names an interstate-edge assignment reads: a function of its text alone, which every symbol walk asks for."""
    return frozenset(map(str, dace.symbolic.symbols_in_ast(ast.parse(rhs))))


@make_properties
class InterstateEdge:
    """An SDFG state machine edge. These edges can contain a condition
    (which may include data accesses for data-dependent decisions) and
    zero or more assignments of values to inter-state variables (e.g.,
    loop iterates).
    """

    assignments = DictProperty(
        key_type=str,
        value_type=str,
        category="Semantics",
        desc="Assignments to perform upon transition (e.g., 'x=x+1; y = 0')",
        # NOTE: We serialize assignments as symbolic expressions but store them as strings of CodeBlocks (mostly with
        #       language=Python). In a future version, we will modify the value type to sympy.Basic and store the
        #       assignments as symbolic expressions without specialized to/from_json functions.
        to_json=lambda d: {k: serialized_assignment(v) for k, v in d.items()},
        from_json=lambda d, *args, context=None, **kwargs: {k: serialized_assignment(v) for k, v in d.items()},
    )
    condition = CodeProperty(category="Semantics", desc="Transition condition", default=CodeBlock("1"))
    guid = Property(dtype=str, allow_none=False, category="(Debug)")

    def __init__(
        self,
        condition: CodeBlock | str | ast.AST | list | None = None,
        assignments: dict[str, str | ast.AST] | None = None,
    ):
        if condition is None:
            condition = CodeBlock("1")

        if assignments is None:
            assignments = {}

        if isinstance(condition, str):
            self.condition = CodeBlock(condition)
        elif isinstance(condition, ast.AST):
            self.condition = CodeBlock([condition])
        elif isinstance(condition, list):
            self.condition = CodeBlock(condition)
        else:
            self.condition = condition
        self.assignments = {k: InterstateEdge._convert_assignment(v) for k, v in assignments.items()}
        self._cond_sympy = None
        self._uncond = None

        self.guid = generate_element_id(self)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "condition" or name == "_condition":
            super().__setattr__("_cond_sympy", None)
            super().__setattr__("_uncond", None)
        return super().__setattr__(name, value)

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            if k == "guid":  # Skip ID
                continue
            setattr(result, k, copy.deepcopy(v, memo))
        return result

    @staticmethod
    def _convert_assignment(assignment) -> str:
        if isinstance(assignment, ast.AST):
            return CodeBlock(assignment).as_string
        return str(assignment)

    def is_unconditional(self):
        """Returns True if the state transition is unconditional."""
        if self._uncond is not None:
            return self._uncond
        self._uncond = (
            self.condition is None
            or InterstateEdge.condition.to_string(self.condition).strip() == "1"
            or self.condition.as_string == ""
        )
        return self._uncond

    def condition_sympy(self):
        if self._cond_sympy is not None:
            return self._cond_sympy
        self._cond_sympy = symbolic.pystr_to_symbolic(self.condition.as_string)
        return self._cond_sympy

    def read_symbols(self) -> set[str]:
        """
        Returns a set of symbols read in this edge (including symbols in the condition and assignment values).
        """
        # Symbols in conditions and assignments
        result = set(map(str, dace.symbolic.symbols_in_ast(self.condition.code[0])))
        for assign in self.assignments.values():
            result |= symbolic.free_symbols_and_functions(assign) | symbolic.arrays(assign)

        return result

    def used_symbols(self, all_symbols: bool = False, union_lhs_symbols: bool = False) -> set[str]:
        """Returns a set of symbols used in this edge's properties."""
        # NOTE: The former algorithm for computing an edge's free symbols was:
        #       `self.read_symbols() - set(self.assignments.keys())`
        #       The issue with the above algorithm is that any symbols that are first read and then assigned will not
        #       be considered free symbols. For example, the former algorithm will fail for the following edges:
        #       - assignments = {'i': 'i + 1'}
        #       - condition = 'i < 10', assignments = {'i': '3'}
        #       - assignments = {'j': 'i + 1', 'i': '3'}
        #       The new algorithm below addresses the issue by iterating over the edge's condition and assignments and
        #       excluding keys from being considered "defined" if they have been already read.

        # Symbols in conditions are always free, because the condition is executed before the assignments
        cond_code = self.condition.code[0]
        if isinstance(cond_code, ast.Expr) and isinstance(cond_code.value, ast.Constant):
            cond_symbols = set()  # An unconditional edge carries no names to walk for.
        else:
            cond_symbols = set(map(str, dace.symbolic.symbols_in_ast(cond_code)))
        # Symbols in assignment keys are candidate defined symbols
        lhs_symbols = set()
        # Symbols in assignment values are candidate free symbols
        rhs_symbols = set()
        for lhs, rhs in self.assignments.items():
            # Always add LHS symbols to the set of candidate free symbols
            rhs_symbols |= assignment_rhs_symbol_names(rhs)
            # Add the RHS to the set of candidate defined symbols ONLY if it has not been read yet
            # This also solves the ordering issue that may arise in cases like the 3rd example above
            if lhs not in cond_symbols and lhs not in rhs_symbols:
                lhs_symbols.add(lhs)
        # Return the set of candidate free symbols minus the set of candidate defined symbols
        if union_lhs_symbols:
            return cond_symbols | rhs_symbols | lhs_symbols
        else:
            return (cond_symbols | rhs_symbols) - lhs_symbols

    def used_sdfg_symbols(self, arrays: dict[str, dt.Data], union_lhs_symbols: bool = False) -> set[str]:
        """
        Returns a set of symbols used in this edge's properties (i.e., condition and assignments) that are not
        registered as data descriptors to the SDFG.
        :param arrays: A dictionary mapping names to their corresponding data descriptors (`sdfg.arrays`)
        :param union_lhs_symbols: If True, returns all symbols used in the edge, including those on the LHS.
        :return: A set of symbols names.
        """
        # all_symbols does not matter but need to provide something
        symbol_names = self.used_symbols(all_symbols=True, union_lhs_symbols=union_lhs_symbols)
        assert all(isinstance(s, str) for s in symbol_names)
        real_symbol_names = {s for s in symbol_names if s not in arrays}
        assert all(isinstance(s, str) for s in real_symbol_names)
        return real_symbol_names

    def used_arrays(self, arrays: dict[str, dt.Data], union_lhs_symbols: bool = False) -> set[str]:
        """
        Returns a set of arrays used in this edge's properties (i.e., condition and assignments).
        :param arrays: A dictionary mapping names to their corresponding data descriptors (`sdfg.arrays`)
        :param union_lhs_symbols: If True, returns all symbols used in the edge, including those on the LHS.
        :return: A set of array names.
        """
        # all_symbols does not matter but need to provide something
        symbol_names = self.used_symbols(all_symbols=True, union_lhs_symbols=union_lhs_symbols)
        assert all(isinstance(s, str) for s in symbol_names)
        used_array_names = {s for s in symbol_names if s in arrays}
        assert all(isinstance(s, str) for s in used_array_names)
        return used_array_names

    @property
    def free_symbols(self) -> set[str]:
        """Returns a set of symbols used in this edge's properties."""
        return self.used_symbols(all_symbols=True)

    def replace_dict(self, repl: dict[str, str], replace_keys=True) -> None:
        """
        Replaces all given keys with their corresponding values.

        :param repl: Replacement dictionary.
        :param replace_keys: If False, skips replacing assignment keys.
        """
        if not repl:
            return

        if replace_keys:
            # As for the SDFG's own keys, an expression replaces uses only and never becomes an assignment target
            _replace_dict_keys(self.assignments, {k: v for k, v in repl.items() if validate_name(str(v))})

        # Rewrite only what names a key: re-spelling the rest would drop the parsed condition and its caches.
        for k, v in self.assignments.items():
            replacer = astutils.ASTFindReplace(repl)
            vast = replacer.visit(ast.parse(v))
            if replacer.replace_count > 0:
                self.assignments[k] = astutils.unparse(vast)
        replacer = astutils.ASTFindReplace(repl)
        condition = replacer.visit(ast.parse(self.condition.as_string))
        if replacer.replace_count > 0:
            self.condition.as_string = astutils.unparse(condition)
            self._uncond = None
            self._cond_sympy = None

    def replace(self, name: str, new_name: str, replace_keys=True) -> None:
        """
        Replaces all occurrences of ``name`` with ``new_name``.

        :param name: The source name.
        :param new_name: The replacement name.
        :param replace_keys: If False, skips replacing assignment keys.
        """
        self.replace_dict({name: new_name}, replace_keys)

    def new_symbols(self, sdfg, symbols) -> dict[str, dtypes.typeclass]:
        """
        Returns a mapping between symbols defined by this edge (i.e.,
        assignments) to their type.
        """

        if not self.assignments:
            return {}

        if sdfg is not None:
            arrays = sdfg.arrays
            if all(isinstance(v, str) for v in self.assignments.values()):
                # Type inference only looks up the identifiers of an expression, so only the data containers named
                # in the assignments are needed (layered over the symbols, without copying either)
                names = set(re.findall(r"[A-Za-z_]\w*", " ".join(self.assignments.values())))
                alltypes = collections.ChainMap({k: arrays[k].dtype for k in names if k in arrays}, symbols)
            else:
                alltypes = copy.copy(symbols)
                alltypes.update({k: v.dtype for k, v in arrays.items()})
        else:
            alltypes = symbols

        inferred_lhs_symbols = {k: infer_expr_type(v, alltypes) for k, v in self.assignments.items()}
        if sdfg is not None:
            # An expression inference cannot type (``sqrt`` of an untyped name) keeps the declared type
            declared = sdfg.symbols
            inferred_lhs_symbols = {k: declared.get(k) if v is None else v for k, v in inferred_lhs_symbols.items()}
        lhs_symbols = self.new_symbol_names()
        return {k: v for k, v in inferred_lhs_symbols.items() if k in lhs_symbols}

    def new_symbol_names(self) -> dict[str, None]:
        """
        The symbols this edge defines -- the keys of :meth:`new_symbols` -- without inferring their types.
        """
        # Symbols in assignment keys are candidate newly defined symbols
        lhs_symbols = {}
        # Symbols already defined
        rhs_symbols = set()
        for lhs, rhs in self.assignments.items():
            # A right-hand side whose text holds no assigned name reads none, which spares its parse
            if any(name in str(rhs) for name in self.assignments):
                rhs_symbols |= symbolic.free_symbols_and_functions(rhs)
            # Only add LHS to the set of candidate newly defined symbols if it has not been defined yet
            if lhs not in rhs_symbols:
                lhs_symbols[lhs] = None
        return lhs_symbols

    def get_read_memlets(self, arrays: dict[str, dt.Data], include_scalars: bool = False) -> list[mm.Memlet]:
        """
        Returns a list of memlets (with data descriptors and subsets) used in this edge. This includes
        both reads in the condition and in every assignment.

        :param arrays: A dictionary mapping names to their corresponding data descriptors (a-la ``sdfg.arrays``)
        :param include_scalars: If True, include Memlets for scalar accesses. Defaults to False to be backwards compatible.
        :return: A list of Memlet objects for each read.
        """
        result: list[mm.Memlet] = []
        result.extend(memlets_in_ast(self.condition.code[0], arrays, include_scalars=include_scalars))
        for assign in self.assignments.values():
            vast = ast.parse(assign)
            result.extend(memlets_in_ast(vast, arrays, include_scalars=include_scalars))

        return result

    def to_json(self, parent=None):
        return {
            "type": type(self).__name__,
            "attributes": dace.serialize.all_properties_to_json(self),
        }

    @staticmethod
    def from_json(json_obj, context=None):
        # Create dummy object
        ret = InterstateEdge()
        dace.serialize.set_properties_from_json(ret, json_obj, context=context)

        return ret


class _UsedNames:
    """Membership view over the names an SDFG already uses.

    :func:`dace.utils.find_new_name` only ever asks whether a candidate is taken, so this
    answers ``in`` from :meth:`SDFG.is_name_used` rather than materializing the union of
    arrays, constants and symbols on every mint. Not a container in any other sense --
    it is deliberately not iterable, because there is no cheap order to iterate in. The names
    scopes and interstate edges bind come from :meth:`SDFG.bound_names`.
    """

    __slots__ = ("sdfg",)

    def __init__(self, sdfg: "SDFG") -> None:
        self.sdfg = sdfg

    def __contains__(self, name: str) -> bool:
        if self.sdfg.is_name_declared(name):
            return True
        scoped, assigned = self.sdfg.bound_names()
        return name in scoped or name in assigned


@make_properties
class SDFG(ControlFlowRegion):
    """The main intermediate representation of code in DaCe.

    A Stateful DataFlow multiGraph (SDFG) is a directed graph of directed
    acyclic multigraphs (i.e., where two nodes can be connected by more
    than one edge). The top-level directed graph represents a state
    machine, where edges can contain state transition conditions and
    assignments (see the `InterstateEdge` class documentation). The nested
    acyclic multigraphs represent dataflow, where nodes may represent data
    regions in memory, tasklets, or parametric graph scopes (see
    `dace.sdfg.nodes` for a full list of available node types); edges in
    the multigraph represent data movement using memlets, as described in
    the `Memlet` class documentation.
    """

    name = Property(dtype=str, category="General", desc="Name of the SDFG")
    arg_names = ListProperty(
        element_type=str, category="Frontend", desc="Ordered argument names (used for calling conventions)."
    )
    constants_prop: dict[str, tuple[dt.Data, Any]] = Property(
        dtype=dict,
        default={},
        category="General",
        desc="Compile-time constants. The dictionary maps between a constant name to "
        "a tuple of its type and the actual constant data.",
    )
    _arrays = Property(
        dtype=NestedDict,
        category="General",
        desc="Data descriptors for this SDFG",
        to_json=_arrays_to_json,
        from_json=_nested_arrays_from_json,
    )

    instrument = EnumProperty(
        dtype=dtypes.InstrumentationType,
        category="Instrumentation",
        desc="Measure execution statistics with given method",
        default=dtypes.InstrumentationType.No_Instrumentation,
    )

    global_code = DictProperty(
        str, CodeBlock, category="Code Generation", desc="Code generated in a global scope on the output files."
    )
    init_code = DictProperty(
        str, CodeBlock, category="Code Generation", desc="Code generated in the `__dace_init` function."
    )
    exit_code = DictProperty(
        str, CodeBlock, category="Code Generation", desc="Code generated in the `__dace_exit` function."
    )

    orig_sdfg = OptionalSDFGReferenceProperty(allow_none=True, category="(Debug)")
    transformation_hist = TransformationHistProperty(category="(Debug)")

    logical_groups = ListProperty(
        element_type=LogicalGroup, category="General", desc="Logical groupings of nodes and edges"
    )

    openmp_sections = Property(
        dtype=bool,
        default=Config.get_bool("compiler", "cpu", "openmp_sections"),
        category="Scheduling",
        desc="Whether to generate OpenMP sections in code",
    )

    debuginfo = DebugInfoProperty(allow_none=True, category="Frontend")

    callback_mapping = DictProperty(
        str,
        str,
        category="Frontend",
        desc="Mapping between callback name and its original callback "
        "(for when the same callback is used with a different signature)",
    )

    using_explicit_control_flow = Property(
        dtype=bool, default=False, category="(Debug)", desc="Whether the SDFG contains explicit control flow constructs"
    )

    build_folder = Property(
        dtype=str,
        default=None,
        allow_none=True,
        category="Code Generation",
        desc="Returns the path to the build cache folder for SDFG. For a in dept "
        "description see ``_sdfg_build_folder_getter()``.",
        serialize_if=lambda sdfg: sdfg._build_folder is not None,
        getter=_sdfg_build_folder_getter,
        setter=_sdfg_build_folder_setter,
    )

    @property
    def build_folder_is_default(self) -> bool:
        """Whether the build folder follows the ``cache`` policy rather than being assigned.

        An assigned folder belongs to whoever assigned it, so nothing may reclaim it.
        """
        return self._build_folder is None

    def __init__(
        self, name: str, constants: dict[str, tuple[dt.Data, Any]] = None, propagate: bool = True, parent=None
    ):
        """Constructs a new SDFG.

        :param name: Name for the SDFG (also used as the filename for
                     the compiled shared library).
        :param constants: Additional dictionary of compile-time constants
                          {name (str): tuple(type (dace.data.Data), value (Any))}.
        :param propagate: If False, disables automatic propagation of
                          memlet subsets from scopes outwards. Saves
                          processing time but disallows certain
                          transformations.
        :param parent: The parent SDFG or SDFG state (for nested SDFGs).
        """
        super().__init__()
        self.name = name
        if name is not None and not validate_name(name):
            raise InvalidSDFGError(f'Invalid SDFG name "{name}"', self, None)

        self.constants_prop = {}
        if constants is not None:
            for cstname, (cst_dtype, cstval) in constants.items():
                self.add_constant(cstname, cstval, cst_dtype)

        self._propagate = propagate
        self._parent = parent
        self._symbol_repo = SymbolRepo()
        self._premise_repo = PremiseRepo()
        self._bound_names: tuple[frozenset[str], frozenset[str]] | None = None
        #: Per-state ``(len(symbols), defined_symbols())`` of one ``expand_library_nodes`` sweep; ``None`` outside it
        self._expansion_symbols: dict[SDFGState, tuple[int, dict[str, dt.Data]]] | None = None
        #: The ``CanonStats`` recording a ``canonicalize(stats=...)`` run of this root SDFG; ``None`` otherwise
        self._canon_stats = None
        #: SDFG of this tree -> its ``facts()``, while :func:`memoize_facts` is active on this root; ``None`` otherwise
        self._facts_memo: dict[SDFG, symbolic.Facts] | None = None
        #: SDFG of this tree -> ``scope_bound_names``, while the memo's block keeps every scope; ``None`` otherwise
        self._scope_names_memo: dict[SDFG, set[str]] | None = None
        self._parent_sdfg = None
        self._parent_nsdfg_node = None
        self._arrays = NestedDict()  # type: Dict[str, dt.Array]
        self.arg_names = []
        self._labels: set[str] = set()
        self.global_code = {"frame": CodeBlock("", dtypes.Language.CPP)}
        self.init_code = {"frame": CodeBlock("", dtypes.Language.CPP)}
        self.exit_code = {"frame": CodeBlock("", dtypes.Language.CPP)}
        self.orig_sdfg = None
        self.transformation_hist = []
        self.callback_mapping = {}
        # Counter to make it easy to create temp transients
        self._temp_transients = 0

        # Helper fields to avoid code generation and compilation
        self._regenerate_code = True
        self._recompile = True

        # Counter to resolve name conflicts
        self._orig_name = name
        self._num = 0

        self._sdfg = self

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            # Skip derivative attributes and GUID
            if k in (
                "_start_block",
                "_cached_start_block",
                "_edges",
                "_nodes",
                "_parent",
                "_parent_sdfg",
                "_parent_nsdfg_node",
                "_cfg_list",
                "_transformation_hist",
                "guid",
                "_symbol_repo",
                "_premise_repo",
            ):
                continue
            if k in ("_expansion_symbols", "_canon_stats", "_facts_memo", "_scope_names_memo"):
                setattr(result, k, None)
                continue
            setattr(result, k, copy_graph_field(self, k, v, memo))
        # Copy edges and nodes
        result._edges = copy_edge_index(self._edges, memo)
        result._nodes = copy_node_index(self._nodes, memo)
        # Both name a block, so they are copied with the nodes to land on the copies rather than the originals.
        result._start_block = copy.deepcopy(self._start_block, memo)
        # After the graph, so that the repository is keyed by the copied scope owners, each copied in its own graph
        result._symbol_repo = copy.deepcopy(self._symbol_repo, memo)
        result._premise_repo = copy.deepcopy(self._premise_repo, memo)
        result._cached_start_block = copy.deepcopy(self._cached_start_block, memo)
        # Copy parent attributes
        result._parent = memo.get(id(self._parent))
        result._parent_sdfg = memo.get(id(self._parent_sdfg))
        result._parent_nsdfg_node = memo.get(id(self._parent_nsdfg_node))
        result._cfg_list = []
        if self._parent_sdfg is None:
            # Avoid import loops
            from dace.transformation.passes.fusion_inline import FixNestedSDFGReferences

            result._cfg_list = result.reset_cfg_list()
            fixed = FixNestedSDFGReferences().apply_pass(result, {})
            if fixed:
                warnings.warn(f"Fixed {fixed} nested SDFG parent references during deep copy.")
        # An entry holds no graph object (``append_transformation``), so it needs nothing of what was copied above
        result._transformation_hist = copy.deepcopy(self._transformation_hist)

        return result

    @property
    def sdfg_id(self):
        """
        Returns the unique index of the current CFG within the current tree of CFGs (Top-level CFG/SDFG is 0, nested
        CFGs/SDFGs are greater).
        :note: ``sdfg_id`` is deprecated, please use ``cfg_id`` instead.
        """
        return self.cfg_id

    def compute_debuginfo_files(self) -> list[str]:
        """
        Computes the set of files that are referenced in the SDFG's debug information, and adds them to the SDFG's
        debug information properties.

        :return: A list of files that are referenced in the SDFG's debug information, in the order they were indexed.
        """
        files: list[str] = []

        def _replace_file_with_index(element: Any):
            if getattr(element, "debuginfo", False):
                debuginfo: dtypes.DebugInfo = element.debuginfo
                if debuginfo.filename:
                    # Replace filename with number
                    try:
                        fileindex = files.index(debuginfo.filename)
                    except ValueError:
                        files.append(debuginfo.filename)
                        fileindex = len(files) - 1
                    debuginfo.file_index = fileindex

        _replace_file_with_index(self)
        for _, _, arr in self.arrays_recursive():
            _replace_file_with_index(arr)
        for node, _ in self.all_nodes_recursive():
            _replace_file_with_index(node)
        for edge, _ in self.all_edges_recursive():
            _replace_file_with_index(edge)

        return files

    def rematerialize_debuginfo_files(self, files: list[str]) -> None:
        """
        Replaces file indices in the SDFG's debug information with the actual file names, using the provided list of
        files.

        :param files: A list of files that are referenced in the SDFG's debug information, in the order they were indexed.
        """

        def _replace_index_with_file(element: Any):
            if getattr(element, "debuginfo", False):
                debuginfo: dtypes.DebugInfo = element.debuginfo
                if debuginfo.file_index is not None:
                    debuginfo.filename = files[debuginfo.file_index]
                    debuginfo.file_index = None

        _replace_index_with_file(self)
        for _, _, arr in self.arrays_recursive():
            _replace_index_with_file(arr)
        for node, _ in self.all_nodes_recursive():
            _replace_index_with_file(node)
        for edge, _ in self.all_edges_recursive():
            _replace_index_with_file(edge)

    def to_json(self, hash=False, include_transformation_history=False):
        """Serializes this object to JSON format.

        :return: A string representing the JSON-serialized SDFG.
        """
        # Location in the SDFG list (only for root SDFG)
        is_root = self.parent_sdfg is None
        if is_root:
            self.reset_cfg_list()
            source_files = self.compute_debuginfo_files()

        # Serialize the control-flow graph (states and interstate edges) under this
        # SDFG's declared symbols, so symbolic expressions outside any dataflow scope
        # (e.g. interstate-edge conditions/assignments) emit a deterministic dtype.
        # Each nested SDFG re-pushes its own symbols, and the previous authority is
        # restored on exit.
        with symbolic.serialization_symbol_dtypes(self.symbols):
            tmp = super().to_json()
        repo_json = self._symbol_repo.to_json(self)
        # Readers of SDFG files, such as the viewer, find the types under ``symbols``
        tmp["attributes"]["symbols"] = repo_json["params"].pop("types")
        tmp["attributes"]["symbol_repo"] = repo_json
        tmp["attributes"]["premise_repo"] = self._premise_repo.to_json(self)
        if is_root:
            tmp["source_files"] = source_files

        # Ensure properties are serialized correctly
        if "constants_prop" in tmp["attributes"]:
            tmp["attributes"]["constants_prop"] = json.loads(dace.serialize.dumps(tmp["attributes"]["constants_prop"]))

        if is_root and not include_transformation_history:
            # Strip transformation history from JSON recursively
            def _strip_transformation_history(json_obj: Any):
                if isinstance(json_obj, dict):
                    if "type" in json_obj and json_obj["type"] == "SDFG" and "attributes" in json_obj:
                        if "transformation_hist" in json_obj["attributes"]:
                            del json_obj["attributes"]["transformation_hist"]
                        if "orig_sdfg" in json_obj["attributes"]:
                            del json_obj["attributes"]["orig_sdfg"]

                    for v in json_obj.values():
                        _strip_transformation_history(v)
                elif isinstance(json_obj, (list, tuple)):
                    for v in json_obj:
                        _strip_transformation_history(v)

            _strip_transformation_history(tmp)

        tmp["attributes"]["name"] = self.name
        if hash:
            tmp["attributes"]["hash"] = self.hash_sdfg(tmp)

        if is_root:
            tmp["dace_version"] = dace.__version__

        return tmp

    @classmethod
    def from_json(cls, json_obj, context=None):
        context = context or {"sdfg": None}
        context["version"] = json_obj.get("dace_version", context.get("version"))
        _type = json_obj["type"]
        if _type != cls.__name__:
            raise TypeError("Class type mismatch")

        attrs = dict(json_obj["attributes"])
        # A file may hold the types under ``symbols``, inside the repository, or have no repository
        repo_json = attrs.pop("symbol_repo", None) or {"params": {}}
        repo_json = {**repo_json, "params": {"types": attrs.pop("symbols", {}), **repo_json["params"]}}
        premise_json = attrs.pop("premise_repo", None) or {}
        json_obj = dict(json_obj)
        json_obj["attributes"] = attrs
        nodes = json_obj["nodes"]
        edges = json_obj["edges"]

        if "constants_prop" in attrs:
            constants_prop = dace.serialize.loads(dace.serialize.dumps(attrs["constants_prop"]), context=context)
        else:
            constants_prop = None

        ret = SDFG(name=attrs["name"], constants=constants_prop, parent=context["sdfg"])

        dace.serialize.set_properties_from_json(
            ret, json_obj, context=context, ignore_properties={"constants_prop", "name", "hash"}
        )

        nodelist = []
        with symbolic.serialization_symbol_dtypes(scope_from_json(repo_json["params"], context).types):
            for n in nodes:
                nci = copy.copy(context)
                nci["sdfg"] = ret

                block = dace.serialize.from_json(n, context=nci)
                ret.add_node(block)
                nodelist.append(block)

            for e in edges:
                e = dace.serialize.from_json(e, context=context)
                ret.add_edge(nodelist[int(e.src)], nodelist[int(e.dst)], e.data)

        if json_obj.get("start_block") is not None:
            # An INDEX into the node list, which is what ``to_json`` wrote and what the getter
            # resolves through ``self.node()``. Storing the block here instead makes every read of
            # a pinned entry raise on a deserialized SDFG.
            ret._start_block = int(json_obj["start_block"])

        ret._symbol_repo = SymbolRepo.from_json(repo_json, ret, context)
        ret._premise_repo = PremiseRepo.from_json(premise_json, ret)
        ret.reset_cfg_list()

        if "source_files" in json_obj:  # This will only happen on the root SDFG, once deserialization is complete
            ret.rematerialize_debuginfo_files(json_obj["source_files"])

        if ret.parent_sdfg is None:
            # `to_json` rebuilds the CFG list before writing, but it is derived state that the JSON
            # does not carry: on the way back in it is only whatever the nested `add_node` calls
            # happened to accumulate. Left stale, `cfg_id` no longer round-trips, so every
            # `PatternNode` lookup resolves against the wrong region and `can_be_applied` raises
            # `NodeNotFoundError` -- which the matcher swallows, silently declining every match.
            ret.reset_cfg_list()

        return ret

    def hash_sdfg(self, jsondict: dict[str, Any] | None = None) -> str:
        """
        Returns a hash of the current SDFG, without considering IDs and attribute names.

        :param jsondict: If not None, uses given JSON dictionary as input.
        :return: The hash (in SHA-256 format).
        """

        def keyword_remover(json_obj: Any, last_keyword=""):
            # Makes non-unique in SDFG hierarchy v2
            # Recursively remove attributes from the SDFG which are not used in
            # uniquely representing the SDFG. This, among other things, includes
            # the hash, name, transformation history, and meta attributes.
            if isinstance(json_obj, dict):
                if "cfg_list_id" in json_obj:
                    del json_obj["cfg_list_id"]

                keys_to_delete = []
                kv_to_recurse = []
                for key, value in json_obj.items():
                    if isinstance(key, str) and (
                        key.startswith("_meta_")
                        or key in ["name", "hash", "orig_sdfg", "transformation_hist", "instrument", "guid"]
                    ):
                        keys_to_delete.append(key)
                    else:
                        kv_to_recurse.append((key, value))

                for key in keys_to_delete:
                    del json_obj[key]

                for key, value in kv_to_recurse:
                    keyword_remover(value, last_keyword=key)
            elif isinstance(json_obj, (list, tuple)):
                for value in json_obj:
                    keyword_remover(value)

        # Clean SDFG of nonstandard objects
        jsondict = json.loads(json.dumps(jsondict)) if jsondict is not None else self.to_json()

        keyword_remover(jsondict)  # Make non-unique in SDFG hierarchy

        string_representation = json.dumps(jsondict)  # dict->str
        hsh = sha256(string_representation.encode("utf-8"))
        return hsh.hexdigest()

    @property
    def arrays(self) -> dict[str, dt.Data]:
        """Returns a dictionary of data descriptors (`Data` objects) used
        in this SDFG, with an extra `None` entry for empty memlets.
        """
        return self._arrays

    @property
    def process_grids(self):
        """Returns a dictionary of process-grid descriptors (`ProcessGrid` objects) used in this SDFG."""
        return {name: desc for name, desc in self._arrays.items() if isinstance(desc, ProcessGrid)}

    @property
    def subarrays(self):
        """Returns a dictionary of sub-array descriptors (`SubArray` objects) used in this SDFG."""
        return {name: desc for name, desc in self._arrays.items() if isinstance(desc, SubArray)}

    @property
    def rdistrarrays(self):
        """Returns a dictionary of sub-array redistribution descriptors (`RedistrArray` objects) used in this SDFG."""
        return {name: desc for name, desc in self._arrays.items() if isinstance(desc, RedistrArray)}

    def data(self, dataname: str):
        """Looks up a data descriptor from its name, which can be an array, stream, or scalar symbol."""
        if dataname in self._arrays:
            return self._arrays[dataname]
        if str(dataname) in self.symbols:
            return self.symbols[str(dataname)]
        if dataname in self.constants_prop:
            return self.constants_prop[dataname][0]
        raise KeyError(f'Data descriptor with name "{dataname}" not found in SDFG')

    def replace(self, name: str, new_name: str):
        """Finds and replaces all occurrences of a symbol or array name in SDFG.

        :param name: Name to find.
        :param new_name: Name to replace.
        :raise FileExistsError: If name and new_name already exist as data descriptors or symbols.
        """
        if name == new_name:
            return
        self.replace_dict({name: new_name})

    def replace_dict(
        self,
        repldict: dict[str, str],
        symrepl: dict[symbolic.SymbolicType, symbolic.SymbolicType] | None = None,
        replace_in_graph: bool = True,
        replace_keys: bool = True,
    ) -> None:
        """
        Replaces all occurrences of keys in the given dictionary with the mapped
        values.

        :param repldict: The replacement dictionary.
        :param replace_keys: If False, skips replacing assignment keys.
        :param symrepl: A symbolic expression replacement dictionary (for performance reasons).
        :param replace_in_graph: Whether to replace in SDFG nodes / edges.
        :param replace_keys: If True, replaces in SDFG property names (e.g., array, symbol, and constant names).
        """

        repldict = {k: v for k, v in repldict.items() if k != v}
        # Renames map parameters and interstate assignments in place
        self.forget_bound_names()
        if symrepl is None:
            symrepl = {
                symbolic.pystr_to_symbolic(k): symbolic.pystr_to_symbolic(v) if isinstance(k, str) else v
                for k, v in repldict.items()
            }
        else:
            symrepl = {k: v for k, v in symrepl.items() if str(k) != str(v)}

        symrepl = symrepl or symbolic_replacements(repldict, self.symbols)

        # Replace in arrays and symbols (if a variable name)
        if replace_keys:
            # Filter out nested data names, as we cannot and do not want to replace names in nested data descriptors
            repldict_filtered = {k: v for k, v in repldict.items() if "." not in k}
            # An expression declares its free names, except data and scope-bound names
            renames = {name: new_name for name, new_name in repldict_filtered.items() if validate_name(new_name)}
            scoped = scope_bound_names(self) | interstate_bound_names(self)
            reserved = (
                self.arrays.keys() | {renames.get(name, name) for name in scoped}
                if not all(validate_name(new_name) for new_name in repldict_filtered.values())
                else set()
            )
            self._symbol_repo.replace(
                repldict_filtered,
                {name: symrepl[symbolic.pystr_to_symbolic(name)] for name in repldict_filtered},
                reserved,
            )
            self._premise_repo.replace(
                {name: symrepl[symbolic.pystr_to_symbolic(name)] for name in repldict_filtered},
                renames,
                in_scopes=not replace_in_graph,
            )
            renames = {name: new_name for name, new_name in repldict_filtered.items() if validate_name(str(new_name))}
            for d in (self._arrays, self.constants_prop, self.callback_mapping):
                _replace_dict_keys(d, renames)
            _replace_dict_values(self.callback_mapping, renames)
            for name in repldict_filtered.keys() - renames.keys():
                _remove_dict_keys(self._arrays, name)
                _remove_dict_keys(self.constants_prop, name)
                _remove_dict_keys(self.callback_mapping, name)

        token = symbolic.substituted_integers.set(integer_names(self._symbol_repo.params.types))
        try:
            # Replace inside data descriptors
            for array in self.arrays.values():
                replace_properties_dict(array, repldict, symrepl)

            super().replace_dict(repldict, symrepl, replace_in_graph, replace_keys)
        finally:
            symbolic.substituted_integers.reset(token)

    def add_symbol(
        self,
        name,
        stype=None,
        find_new_name: bool = False,
        predicates: frozenset[symbolic.Predicate] = frozenset(),
        scale: symbolic.Scale | None = None,
        scope_bound: Iterable[str] | None = None,
    ):
        """Adds a symbol to the SDFG. Adding a symbol again with the same type, predicates and scale does nothing.

        :param name: Symbol name, or a symbol object whose declaration is used.
        :param stype: Symbol type.
        :param find_new_name: Find a new name.
        :param predicates: Sign predicates assumed for the symbol.
        :param scale: ``Scale.SMALL`` makes the symbol much smaller than every default one; see ``set_symbol_scale``.
                      None keeps the scale of an existing symbol, and is ``Scale.DEFAULT`` for a new one.
        :param scope_bound: ``scope_bound_names(self)``, when the caller keeps it up to date; walked otherwise.
        :raise NameCollisionError: If the name is used by a data descriptor, or a loop or map scope binds it.
        :raise InconsistentPremisesError: If the symbol exists with another type, other predicates or another
                                             scale, or the predicates contradict the SDFG's facts.
        :raise ValueError: If ``name`` is a symbol object and ``stype``, ``predicates`` or ``scale`` contradict its
                           declaration.
        """
        if isinstance(name, symbolic.symbol):
            declared_as = name.declaration
            if stype is not None and declared_as.dtype != (
                stype if isinstance(stype, dtypes.typeclass) else dtypes.dtype_to_typeclass(stype)
            ):
                raise ValueError(f'Symbol "{name}" is declared {declared_as.dtype}, not {stype}')
            if predicates and predicates != declared_as.predicates:
                raise ValueError(
                    f'Symbol "{name}" is declared with {set(declared_as.predicates)}, not {set(predicates)}'
                )
            if scale not in (None, declared_as.scale):
                raise ValueError(f'Symbol "{name}" is declared {declared_as.scale}, not added with scale {scale}')
            # A symbol object not declared SMALL states no scale: one made SMALL by ``set_symbol_scale`` stays so
            name, stype, predicates, scale = (
                name.name,
                declared_as.dtype,
                declared_as.predicates,
                declared_as.scale if declared_as.scale is symbolic.Scale.SMALL else None,
            )
        dtype = stype if isinstance(stype, dtypes.typeclass) else dtypes.dtype_to_typeclass(stype)
        if not isinstance(dtype, dtypes.typeclass):
            raise TypeError(f'Invalid type {stype} for symbol "{name}"')
        if find_new_name:
            name = self._find_new_name(name)
        elif name in self.arrays:
            # Data constants are not checked, as they are linked to the data descriptors.
            raise NameCollisionError(f'Cannot create symbol "{name}", the name is used by a data descriptor.')
        elif name not in self.symbols and (
            is_scope_bound_name(self, name) if scope_bound is None else name in scope_bound
        ):
            raise NameCollisionError(
                f'Cannot create symbol "{name}", a loop or map scope binds it; its facts come from the scope.'
            )
        existing = name in self._symbol_repo.params.types
        self._symbol_repo.add(name, dtype, predicates)
        if scale is None:
            return name
        declared = symbolic.Scale.SMALL if name in self._symbol_repo.small else symbolic.Scale.DEFAULT
        if existing and scale is not declared:
            raise symbolic.InconsistentPremisesError(name, [f"declared {declared}", f"re-added as {scale}"])
        self._symbol_repo.set_scale(name, scale)
        return name

    def set_symbol_type(self, name: str, dtype: dtypes.typeclass) -> None:
        """Changes the type of a declared symbol and keeps its predicates.

        :raise KeyError: If the symbol is not declared.
        """
        self._symbol_repo.set_type(name, dtype)

    def set_symbol_scale(self, name: str, scale: symbolic.Scale) -> None:
        """Sets the scale of a declared symbol. Proofs may take every ``SMALL`` symbol to be much smaller than every
        default one (``<<``, which implies ``<``); each order proven so is checked when the program is called.

        :raise KeyError: If the symbol is not declared.
        """
        self._symbol_repo.set_scale(name, scale)

    def set_symbol_predicates(self, name: str, predicates: frozenset[symbolic.Predicate]) -> None:
        """Replaces the sign predicates assumed for a declared symbol.

        :raise KeyError: If the symbol is not declared.
        :raise InconsistentPremisesError: If the predicates contradict the SDFG's facts.
        """
        self._symbol_repo.set_predicates(name, predicates)

    def add_symbol_relation(self, relation: symbolic.Relation | sympy.Basic | str) -> None:
        """Assumes a relation between declared symbols; adding a known relation again does nothing.

        For example, ``sdfg.add_symbol_relation(A > B)``, ``sdfg.add_symbol_relation(A > 2)`` or
        ``sdfg.add_symbol_relation("A == B")``. The compiled program checks it on entry.

        :param relation: A comparison of two symbolic expressions, its text, or a ``Relation``.
        :raise ValueError: If ``relation`` is not a comparison.
        :raise KeyError: If the relation names an undeclared symbol.
        :raise InconsistentPremisesError: If the relation contradicts the SDFG's facts.
        """
        self._symbol_repo.add_relation(symbolic.as_relation(relation))

    def add_premise(self, name: str, premise: PremiseKind | PremiseUse) -> None:
        """States an input contract of the program. The name decides what it is about: a premise of a symbol is a
        fact of the symbol repository, checked on every call, and one of a data container is a fact of the premise
        repository, trusted without a check, so a wrong one gives wrong results. Stating a premise again does nothing.

        :param name: A symbol, or a non-transient data container.
        :param premise: The kind, called with its arguments if it takes any: ``PremiseKind.BOUNDED(low=0, high='N')``.
        :raise KeyError: If the SDFG has no such symbol or container.
        :raise TypeError: If ``premise`` is no premise kind.
        :raise ValueError: If the kind is not one a symbol, or a container, can have.
        :raise InconsistentPremisesError: If the premise contradicts what is known of the symbol, or cannot hold
                                             for the container (see :meth:`check_premise`).
        """
        use = as_use(name, premise)
        if name not in self.symbols:
            for container, fact in self.container_facts(name, use):
                self._premise_repo.add(container, fact)
            return
        record = use.kind.spec.symbol
        if record is None:
            raise ValueError(f'{use.kind} is a premise of a data container, "{name}" is a symbol of "{self.name}"')
        record(self, name, use.args)

    def set_premises(self, name: str, premises: Iterable[PremiseKind | PremiseUse]) -> None:
        """Replaces the facts assumed of data container ``name`` when the program is called by those ``premises``
        state (see :meth:`add_premise`)."""
        facts = [fact for premise in premises for fact in self.container_facts(name, as_use(name, premise))]
        self._premise_repo.set(name, [])
        for container, fact in facts:
            self._premise_repo.add(container, fact)

    def container_facts(self, name: str, use: PremiseUse) -> list[tuple[str, symbolic.Premise]]:
        """The checked facts ``use`` states of data container ``name``, with the container each is about."""
        if name not in self._arrays:
            raise KeyError(f'Premise {use.kind.name}: "{name}" is no symbol or data container of SDFG "{self.name}"')
        if use.kind.spec.container is None:
            raise ValueError(
                f'{use.kind} is a premise of a symbol, "{name}" is a data container of "{self.name}": declare it as a '
                "dace.symbol"
            )
        facts = use.kind.spec.container(self, name, use.args)
        if not facts:
            warnings.warn(f'{use.kind} on "{name}" of SDFG "{self.name}" has no effect: no analysis records it yet')
        for container, fact in facts:
            self.check_premise(container, fact)
        return facts

    def check_premise(self, name: str, fact: symbolic.Premise) -> None:
        """Raises if ``fact`` cannot hold for container ``name``: a fact not stated for any rank (see
        :meth:`~dace.symbolic_facts.Premise.any_rank`) on a container that is not one-dimensional
        (``SYMMETRIC_ADJACENCY``: not at least two-dimensional, or a block table of another shape), a ``COLUMN``
        ``DISTINCT`` on one that is not two-dimensional, a named container that does not exist, a ``COLOR``
        ``DISTINCT`` without a color container of the same shape, a ``HERMITIAN`` without partners and grid, a
        ``SYMMETRIC_LAST_TWO_AXES`` on one whose last two extents are provably unequal, or a sentinel-free ``ALL``
        ``DISTINCT`` whose value range is provably smaller than the container's extent.

        :raise KeyError: If the container does not exist.
        :raise InconsistentPremisesError: If the fact cannot hold.
        """
        desc = self._arrays.get(name)
        if desc is None:
            raise KeyError(f'Container "{name}" does not exist')
        problems = []
        if fact.kind is symbolic.FactKind.SYMMETRIC_ADJACENCY:
            blocks = self._arrays.get(fact.segments) if fact.segments is not None else desc
            if len(desc.shape) < 2 or (blocks is not None and list(blocks.shape) != list(desc.shape)):
                problems.append(
                    f"a neighbour table needs shape (degree, *entities) shared by its blocks, not {desc.shape}"
                )
        elif fact.kind is symbolic.FactKind.SYMMETRIC_LAST_TWO_AXES:
            if len(desc.shape) < 2 or symbolic.holds(
                symbolic.Relation(symbolic.RelationKind.NE, desc.shape[-2], desc.shape[-1]), self.facts()
            ):
                problems.append(f"{fact.kind.name} needs two equal last axes, not shape {desc.shape}")
        elif not fact.any_rank() and len(desc.shape) != 1:
            problems.append(f"{fact.kind.name} needs a one-dimensional container, not shape {desc.shape}")
        distinct = fact.kind is symbolic.FactKind.DISTINCT
        if distinct and fact.group is symbolic.DistinctGroup.COLUMN and len(desc.shape) != 2:
            problems.append(f"a COLUMN DISTINCT needs a two-dimensional container, not shape {desc.shape}")
        problems += [f'"{other}" is not a container' for other in fact.containers() if other not in self._arrays]
        coloring = self._arrays.get(fact.segments) if distinct and fact.group is symbolic.DistinctGroup.COLOR else desc
        if coloring is None or (coloring is not desc and list(coloring.shape) != list(desc.shape)):
            problems.append(f"a coloring needs a color container of shape {desc.shape}")
        if fact.kind is symbolic.FactKind.HERMITIAN and (fact.partners is None or not fact.grid):
            problems.append("HERMITIAN needs its partner index arrays and the grid shape")
        if (
            distinct
            and fact.group is symbolic.DistinctGroup.ALL
            and fact.sentinel is None
            and fact.lo is not None
            and len(desc.shape) == 1
            and symbolic.holds(
                symbolic.Relation(symbolic.RelationKind.LT, fact.hi - fact.lo + 1, desc.shape[0]), self.facts()
            )
        ):
            problems.append(f"{desc.shape[0]} distinct entries cannot lie in [{fact.lo}, {fact.hi}]")
        if problems:
            raise symbolic.InconsistentPremisesError(name, [fact.text(name), *problems])

    def premises(self, name: str) -> tuple[symbolic.Premise, ...]:
        """The facts assumed of the contents of container ``name`` when the program is called."""
        return self._premise_repo.get(name)

    def facts(self, assigned: AbstractSet[str] | None = None) -> symbolic.Facts:
        """The facts assumed about this SDFG's symbols, and that a symbol a data descriptor's dimension is a positive
        multiple of (``N``, ``2 * N``) is nonnegative, for explicit use in proofs. What is assumed of a symbol holds
        for its value on entry only, so nothing is assumed of one an interstate edge assigns.

        :param assigned: ``interstate_bound_names(self)``, when the caller keeps it up to date; walked otherwise.
        """
        memo = root_sdfg(self)._facts_memo
        if memo is None:
            return self.derive_facts(assigned)
        facts = memo.get(self)
        if facts is None:
            facts = memo[self] = self.derive_facts(assigned)
        return facts

    def derive_facts(self, assigned: AbstractSet[str] | None = None) -> symbolic.Facts:
        """``facts()``, computed from the graph regardless of an active :func:`memoize_facts`."""
        own = self._symbol_repo.facts()
        if assigned is None:
            assigned = interstate_bound_names(self)
        small, parameters = own.small, own.parameters
        node = self.parent_nsdfg_node
        if node is not None and self.parent is not None:
            # A nested SDFG's symbols have the scales of the values they are mapped to, whatever it declares. A name some
            # scope of the parent binds may be shadowed at the node, so no value naming it has a scale
            outer = self.parent_sdfg.facts()
            shadowed = memoized_scope_bound_names(self.parent_sdfg)
            scales = mapped_scales(node, outer.small - shadowed, outer.parameters - shadowed)
            small = frozenset(name for name, scale in scales.items() if scale is symbolic.Scale.SMALL)
            parameters = frozenset(scales)
        if assigned or (small, parameters) != (own.small, own.parameters):
            own = symbolic.Facts(
                [relation for relation in own.relations if not symbolic.relation_names(relation) & assigned],
                own.integers,
                small - assigned,
                parameters - assigned,
                own.assumed,
            )
        declared = self._symbol_repo.params.types
        extents = sorted(
            {
                name
                for desc in self._arrays.values()
                if isinstance(desc, dt.Data)
                for name in desc.scaled_symbols()
                if name in declared and name not in assigned
            }
        )
        if not extents:
            return own
        nonnegative = [symbolic.predicate_relation(symbolic.Predicate.NONNEGATIVE, symbolic.symbol(n)) for n in extents]
        return own.with_relations(nonnegative)

    def bound_names(self) -> tuple[frozenset[str], frozenset[str]]:
        """The names this SDFG's scopes bind (see ``scope_bound_names``) and those its interstate edges assign, for
        picking names that clash with neither. Cached: an added scope entry or assigning interstate edge extends the
        cache, an added region or state holding a scope entry, or any removal, drops it. A name bound by editing an
        existing map or edge in place is seen after the next drop. Facts and validation walk the graph instead, as a
        stale name there would be unsound."""
        if self._bound_names is None:
            self._bound_names = (frozenset(scope_bound_names(self)), frozenset(interstate_bound_names(self)))
        return self._bound_names

    @property
    def symbol_repo(self) -> SymbolRepo:
        """The dtypes and facts of this SDFG's symbols and of the names its scopes open."""
        return self._symbol_repo

    @property
    def premise_repo(self) -> PremiseRepo:
        """The premises about the contents of this SDFG's containers, on entry and inside region scopes."""
        return self._premise_repo

    @property
    def symbols(self) -> Mapping[str, dtypes.typeclass]:
        """Read-only view of the symbol types. Change symbols with ``add_symbol``, ``remove_symbol``,
        ``set_symbol_type``, ``set_symbol_predicates`` and ``add_symbol_relation``."""
        return types.MappingProxyType(self._symbol_repo.params.types)

    def remove_symbol(self, name):
        """Removes a symbol from the SDFG.

        :param name: Symbol name.
        :raise ValueError: If an assumed relation still names the symbol.
        """
        self._symbol_repo.remove(name)
        # Clean up from symbol mapping if this SDFG is nested
        nsdfg = self.parent_nsdfg_node
        if nsdfg is not None and name in nsdfg.symbol_mapping:
            del nsdfg.symbol_mapping[name]

    def release_scope_bound_symbols(self, names: Iterable[str]) -> None:
        """Removes the shape-declared symbols in ``names``. Keeps explicitly declared symbols."""
        for name in sorted(self._symbol_repo.shape_declared.intersection(names)):
            self.remove_symbol(name)

    @property
    def start_state(self):
        return self.start_block

    @start_state.setter
    def start_state(self, state_id):
        self.start_block = state_id

    @property
    def regenerate_code(self):
        return self._regenerate_code

    @regenerate_code.setter
    def regenerate_code(self, value):
        self._regenerate_code = value

    def set_global_code(self, cpp_code: str, location: str = "frame"):
        """
        Sets C++ code that will be generated in a global scope on
        one of the generated code files.

        :param cpp_code: The code to set.
        :param location: The file/backend in which to generate the code.
                         Options are None (all files), "frame", "openmp",
                         "cuda", or any code generator
                         name.
        """
        self.global_code[location] = CodeBlock(cpp_code, dace.dtypes.Language.CPP)

    def set_init_code(self, cpp_code: str, location: str = "frame"):
        """
        Sets C++ code that will be generated in the __dace_init_* functions on
        one of the generated code files.

        :param cpp_code: The code to set.
        :param location: The file/backend in which to generate the code.
                         Options are None (all files), "frame", "openmp",
                         "cuda", or any code generator
                         name.
        """
        self.init_code[location] = CodeBlock(cpp_code, dtypes.Language.CPP)

    def set_exit_code(self, cpp_code: str, location: str = "frame"):
        """
        Sets C++ code that will be generated in the __dace_exit_* functions on
        one of the generated code files.

        :param cpp_code: The code to set.
        :param location: The file/backend in which to generate the code.
                         Options are None (all files), "frame", "openmp",
                         "cuda", or any code generator
                         name.
        """
        self.exit_code[location] = CodeBlock(cpp_code, dtypes.Language.CPP)

    def append_global_code(self, cpp_code: str, location: str = "frame"):
        """
        Appends C++ code that will be generated in a global scope on
        one of the generated code files.

        :param cpp_code: The code to set.
        :param location: The file/backend in which to generate the code.
                         Options are None (all files), "frame", "openmp",
                         "cuda", or any code generator
                         name.
        """
        if location not in self.global_code:
            self.global_code[location] = CodeBlock("", dtypes.Language.CPP)
        self.global_code[location].code += cpp_code

    def append_init_code(self, cpp_code: str, location: str = "frame"):
        """
        Appends C++ code that will be generated in the __dace_init_* functions on
        one of the generated code files.

        :param cpp_code: The code to append.
        :param location: The file/backend in which to generate the code.
                         Options are None (all files), "frame", "openmp",
                         "cuda", or any code generator
                         name.
        """
        if location not in self.init_code:
            self.init_code[location] = CodeBlock("", dtypes.Language.CPP)
        self.init_code[location].code += cpp_code

    def append_exit_code(self, cpp_code: str, location: str = "frame"):
        """
        Appends C++ code that will be generated in the __dace_exit_* functions on
        one of the generated code files.

        :param cpp_code: The code to append.
        :param location: The file/backend in which to generate the code.
                         Options are None (all files), "frame", "openmp",
                         "cuda", or any code generator
                         name.
        """
        if location not in self.exit_code:
            self.exit_code[location] = CodeBlock("", dtypes.Language.CPP)
        self.exit_code[location].code += cpp_code

    def prepend_exit_code(self, cpp_code: str, location: str = "frame"):
        """
        Prepends C++ code that will be generated in the __dace_exit_* functions on
        one of the generated code files.

        :param cpp_code: The code to prepend.
        :param location: The file/backend in which to generate the code.
                         Options are None (all files), "frame", "openmp",
                         "cuda", or any code generator
                         name.
        """
        if location not in self.exit_code:
            self.exit_code[location] = CodeBlock("", dtypes.Language.CPP)
        self.exit_code[location].code = cpp_code + self.exit_code[location].code

    def append_transformation(self, transformation):
        """
        Appends a record of a transformation to the transformation history of this SDFG.
        If this is the first transformation being applied, it also saves the
        initial state of the SDFG to return to and play back the history.

        :param transformation: The transformation to append.
        :return: The history entry (``TransformationBase.record``), or None if no history is kept.
        """
        if Config.get_bool("store_history") is False:
            return None
        # Make sure the transformation is appended to the root SDFG.
        if self.cfg_id != 0:
            return self.cfg_list[0].append_transformation(transformation)

        if not self.orig_sdfg:
            clone = copy.deepcopy(self)
            clone.transformation_hist = []
            clone.orig_sdfg = None
            self.orig_sdfg = clone
        entry = type(transformation).__new__(type(transformation))
        entry.record(transformation)
        self.transformation_hist.append(entry)
        return entry

    ##########################################
    # Instrumentation-related methods

    def is_instrumented(self) -> bool:
        """Returns True if the SDFG has performance instrumentation enabled on
        it or any of its elements."""
        if self.instrument != dtypes.InstrumentationType.No_Instrumentation:
            return True
        try:
            # There are two different `instrument` attributes one in `SDFGState`, with type
            #  `InstrumentationType` and one in `AccessNode`, with type `DataInstrumentationType`.
            #  The check bellow works for both cases.
            next(
                n
                for n, _ in self.all_nodes_recursive()
                if hasattr(n, "instrument") and n.instrument != type(n.instrument).No_Instrumentation
            )
            return True
        except StopIteration:
            return False

    def get_instrumentation_reports(self) -> list["InstrumentationReport"]:
        """
        Returns a list of instrumentation reports from previous runs of
        this SDFG.

        :return: A List of timestamped InstrumentationReport objects.
        """
        # Avoid import loops
        from dace.codegen.instrumentation import InstrumentationReport

        path = os.path.join(self.build_folder, "perf")
        return [
            InstrumentationReport(os.path.join(path, fname))
            for fname in os.listdir(path)
            if fname.startswith("report-")
        ]

    def clear_instrumentation_reports(self):
        """
        Clears the instrumentation report folder of this SDFG.
        """
        path = os.path.join(self.build_folder, "perf")
        try:
            files = os.listdir(path)
        except FileNotFoundError:
            return
        for fname in files:
            if not fname.startswith("report-"):
                continue
            os.unlink(os.path.join(path, fname))

    def get_latest_report_path(self) -> str | None:
        """
        Returns an instrumentation report file path from the latest run of this SDFG, or
        None if the file does not exist.

        :return: A path to the latest instrumentation report, or None if one does not exist.
        """
        path = os.path.join(self.build_folder, "perf")
        try:
            files = [f for f in os.listdir(path) if f.startswith("report-")]
        except FileNotFoundError:
            return None

        if not files:
            return None

        return os.path.join(path, max(files))

    def get_latest_report(self) -> Optional["InstrumentationReport"]:
        """
        Returns an instrumentation report from the latest run of this SDFG, or
        None if the file does not exist.

        :return: A timestamped InstrumentationReport object, or None if does not exist.
        """
        # Avoid import loops
        from dace.codegen.instrumentation import InstrumentationReport

        path = self.get_latest_report_path()
        if path is None:
            return None

        return InstrumentationReport(path)

    def get_instrumented_data(self, timestamp: int | None = None) -> Optional["InstrumentedDataReport"]:
        """
        Returns an instrumented data report from the latest run of this SDFG, with a given timestamp, or
        None if no reports exist.

        :param timestamp: An optional timestamp to use for the report.
        :return: An InstrumentedDataReport object, or None if one does not exist.
        """
        # Avoid import loops
        from dace.codegen.instrumentation.data.data_report import InstrumentedDataReport

        if timestamp is None:
            reports = self.available_data_reports()
            if not reports:
                return None
            timestamp = max(reports)

        folder = os.path.join(self.build_folder, "data", str(timestamp))
        if not os.path.exists(folder):
            return None

        return InstrumentedDataReport(self, folder)

    def available_data_reports(self) -> list[str]:
        """
        Returns a list of available instrumented data reports for this SDFG.
        """
        path = os.path.join(self.build_folder, "data")
        if os.path.exists(path):
            return os.listdir(path)
        else:
            return []

    def clear_data_reports(self):
        """
        Clears the instrumented data report folders of this SDFG.
        """
        reports = self.available_data_reports()
        path = os.path.join(self.build_folder, "data")
        for report in reports:
            shutil.rmtree(os.path.join(path, report))

    def call_with_instrumented_data(self, dreport: "InstrumentedDataReport", *args, **kwargs):
        """
        Invokes an SDFG with an instrumented data report, generating and compiling code if necessary.
        Arguments given as ``args`` and ``kwargs`` will be overridden by the data containers defined in the report.

        :param dreport: The instrumented data report to use upon calling.
        :param args: Arguments to call SDFG with.
        :param kwargs: Keyword arguments to call SDFG with.
        :return: The return value(s) of this SDFG.
        """
        from dace.codegen.compiled_sdfg import CompiledSDFG  # Avoid import loop

        binaryobj: CompiledSDFG = self.compile()
        set_report = binaryobj.get_exported_function("__dace_set_instrumented_data_report")
        if set_report is None:
            raise ValueError(
                "Data instrumentation report function not found. This is likely because the SDFG is not instrumented "
                "with `dace.DataInstrumentationType.Restore`"
            )

        # Initialize the compiled SDFG to get the handle, then set the report folder
        handle = binaryobj.initialize(*args, **kwargs)
        set_report(handle, ctypes.c_char_p(os.path.abspath(dreport.folder).encode("utf-8")))

        # Verify passed arguments (if enabled)
        if Config.get_bool("frontend", "check_args"):
            self.argument_typecheck(args, kwargs)
        return binaryobj(*args, **kwargs)

    ##########################################

    def as_schedule_tree(self, in_place: bool = False) -> "ScheduleTreeRoot":
        """
        Creates a schedule tree from this SDFG and all nested SDFGs. The schedule tree is a tree of nodes that represent
        the execution order of the SDFG.
        Each node in the tree can either represent a single statement (symbol assignment, tasklet, copy, library node,
        etc.) or a ``ScheduleTreeScope`` block (map, for-loop, etc.) that contains other nodes.

        It can be used to generate code from an SDFG, or to perform schedule transformations on the SDFG. For example,
        erasing an empty if branch, or merging two consecutive for-loops. The SDFG can then be reconstructed via the
        ``as_sdfg`` method or the ``from_schedule_tree`` function in ``dace.sdfg.analysis.schedule_tree.tree_to_sdfg``.

        :param in_place: If True, the SDFG is modified in-place. Otherwise, a copy is made. Note that the SDFG might
                         not be usable after the conversion if ``in_place`` is True!
        :return: A schedule tree representing the given SDFG.
        """
        # Avoid import loop
        from dace.sdfg.analysis.schedule_tree import sdfg_to_tree as s2t

        return s2t.as_schedule_tree(self, in_place=in_place)

    def remove_data(self, name, validate=True):
        """Removes a data descriptor from the SDFG.

        :param name: The name of the data descriptor to remove.
        :param validate: If True, verifies that there are no access
                         nodes that are using this data descriptor
                         prior to removing it.
        """

        # Verify that the data descriptor exists
        if name not in self._arrays:
            return

        # Verify that there are no access nodes that use this data
        if validate:
            for state in self.states():
                for node in state.nodes():
                    if isinstance(node, nd.AccessNode) and node.data == name:
                        raise ValueError(
                            f"Cannot remove data descriptor {name}: it is accessed by node {node} in state {state}."
                        )

        del self._arrays[name]
        self._premise_repo.remove(name)

    def reset_sdfg_list(self):
        """
        Reset the CFG list when changes have been made to the SDFG's CFG tree.
        This collects all control flow graphs recursively and propagates the collection to all CFGs as the new CFG list.
        :note: ``reset_sdfg_list`` is deprecated, please use ``reset_cfg_list`` instead.

        :return: The newly updated CFG list.
        """
        warnings.warn("reset_sdfg_list is deprecated, use reset_cfg_list instead", DeprecationWarning)
        return self.reset_cfg_list()

    def update_sdfg_list(self, sdfg_list):
        """
        Given a collection of CFGs, add them all to the current SDFG's CFG list.
        Any CFGs already in the list are skipped, and the newly updated list is propagated across all CFGs in the CFG
        tree.
        :note: ``update_sdfg_list`` is deprecated, please use ``update_cfg_list`` instead.

        :param sdfg_list: The collection of CFGs to add to the CFG list.
        """
        warnings.warn("update_sdfg_list is deprecated, use update_cfg_list instead", DeprecationWarning)
        self.update_cfg_list(sdfg_list)

    @property
    def sdfg_list(self) -> list["ControlFlowRegion"]:
        warnings.warn("sdfg_list is deprecated, use cfg_list instead", DeprecationWarning)
        return self.cfg_list

    def set_sourcecode(self, code: str, lang=None):
        """Set the source code of this SDFG (for IDE purposes).

        :param code: A string of source code.
        :param lang: A string representing the language of the source code,
                     for syntax highlighting and completion.
        """
        self.sourcecode = {"code": code, "language": lang}

    @property
    def label(self):
        """The name of this SDFG."""
        return self.name

    @property
    def constants(self):
        """A dictionary of compile-time constants defined in this SDFG."""
        result = {}
        # Merge with parent's constants
        if self._parent_sdfg is not None:
            result.update(self._parent_sdfg.constants)

        def cast(dtype: dt.Data, value: Any):
            """Cast a value to the given data type."""
            if isinstance(dtype, dt.Array):
                return value
            elif isinstance(dtype, dt.Scalar):
                return dtype.dtype.type(value)
            raise TypeError(f"Unsupported data type {dtype}")

        result.update({k: cast(*v) for k, v in self.constants_prop.items()})
        return result

    def add_constant(self, name: str, value: Any, dtype: dt.Data = None):
        """
        Adds/updates a new compile-time constant to this SDFG.

        A constant may either be a scalar or a numpy ndarray thereof. It is not an
        error if there is already a symbol or an array with the same name inside
        the SDFG. However, the data descriptors must refer to the same type.

        :param name: The name of the constant.
        :param value: The constant value.
        :param dtype: Optional data type of the symbol, or None to deduce automatically.
        """
        self.constants_prop[name] = (dtype or dt.create_datadescriptor(value), value)

    @property
    def propagate(self):
        return self._propagate

    @propagate.setter
    def propagate(self, propagate: bool):
        self._propagate = propagate

    @property
    def parent(self) -> SDFGState:
        """Returns the parent SDFG state of this SDFG, if exists."""
        return self._parent

    @property
    def parent_sdfg(self) -> "SDFG":
        """Returns the parent SDFG of this SDFG, if exists."""
        return self._parent_sdfg

    @property
    def parent_nsdfg_node(self) -> nd.NestedSDFG:
        """Returns the parent NestedSDFG node of this SDFG, if exists."""
        return self._parent_nsdfg_node

    @parent.setter
    def parent(self, value):
        self._parent = value

    @parent_sdfg.setter
    def parent_sdfg(self, value):
        self._parent_sdfg = value

    @parent_nsdfg_node.setter
    def parent_nsdfg_node(self, value):
        self._parent_nsdfg_node = value

    def arrays_recursive(self, include_nested_data: bool = False):
        """Iterate over all arrays in this SDFG, including arrays within
        nested SDFGs. Yields 3-tuples of (sdfg, array name, array).

        :param include_nested_data: If True, also yields nested data.
        :return: A generator of (sdfg, array name, array) tuples.
        """

        def _yield_nested_data(name, arr):
            for nname, narr in arr.members.items():
                if isinstance(narr, dt.Structure):
                    yield from _yield_nested_data(name + "." + nname, narr)
                yield self, name + "." + nname, narr

        for aname, arr in self.arrays.items():
            if isinstance(arr, dt.Structure) and include_nested_data:
                yield from _yield_nested_data(aname, arr)
            yield self, aname, arr
        for state in self.states():
            for node in state.nodes():
                if isinstance(node, nd.NestedSDFG):
                    yield from node.sdfg.arrays_recursive(include_nested_data=include_nested_data)

    def _used_symbols_internal(
        self,
        all_symbols: bool,
        defined_syms: set | None = None,
        free_syms: set | None = None,
        used_before_assignment: set | None = None,
        keep_defined_in_mapping: bool = False,
        with_contents: bool = True,
        partially_defined: set | None = None,
    ) -> tuple[set[str], set[str], set[str]]:
        defined_syms = set() if defined_syms is None else defined_syms
        free_syms = set() if free_syms is None else free_syms
        used_before_assignment = set() if used_before_assignment is None else used_before_assignment

        # Exclude data descriptor names and constants
        for name in self.arrays.keys():
            defined_syms.add(name)

        defined_syms |= set(self.constants_prop.keys())

        # The program checks the orders it was optimized under, so it takes their symbols
        for relation in self._symbol_repo.runtime_premises:
            free_syms |= symbolic.relation_names(relation)

        # Add used symbols from init and exit code
        declared = set(self.symbols)
        for code in self.init_code.values():
            free_syms |= symbolic.symbols_in_code(code.as_string, declared)
        for code in self.exit_code.values():
            free_syms |= symbolic.symbols_in_code(code.as_string, declared)
        # Snapshot the set so super() can filter array names out of
        # ``free_syms``; we re-extract them from internal references below.
        result = super()._used_symbols_internal(
            all_symbols=all_symbols,
            keep_defined_in_mapping=keep_defined_in_mapping,
            defined_syms=defined_syms,
            free_syms=free_syms,
            used_before_assignment=used_before_assignment,
            with_contents=with_contents,
            partially_defined=partially_defined,
        )
        # A used array needs its stride/shape/offset symbols in the free set; a merely-declared one
        # must not leak its shape symbol into the signature (issue #2382). ``read_and_write_sets``
        # counts an array referenced only by a code-block guard as used.
        res_free, res_defined, res_before = result
        if with_contents:
            # Gate: the used arrays' extents are a subset of every array's, so when none of the
            # latter is missing from ``res_free`` the read/write walk cannot add anything.
            # ``symbol.name`` is what ``str`` prints, without the sympy printer.
            array_names = self.arrays.keys()  # Hoisted: NestedDict.keys() rescans every entry.
            per_array_extents = {}
            all_extents = set()
            for name in array_names:
                desc = self.arrays[name]
                # A Structure / Tensor member can be a SYMBOL rather than a descriptor -- a Tensor
                # carries its ``value_count`` that way -- and a symbol has no extents of its own.
                if not isinstance(desc, dt.Data):
                    continue
                syms = {s.name if isinstance(s, sympy.Symbol) else str(s) for s in desc.used_symbols(all_symbols)}
                per_array_extents[name] = syms
                all_extents |= syms
            extents = set()
            if all_extents - res_free:
                read_set, write_set = self.read_and_write_sets()
                for name in (read_set | write_set) & array_names:
                    extents |= per_array_extents.get(name, set())
                extents -= res_free
            if extents:
                # A transient sized by its enclosing map parameter (``t[_loop_it_0]`` under ``map
                # _loop_it_0``) is allocated where that parameter is defined, so its extent is no
                # argument; the block analysis already dropped it and this must not put it back.
                scope_syms = set()
                for state in self.states():
                    for node in state.nodes():
                        if isinstance(node, nd.EntryNode):
                            scope_syms |= node.new_symbol_names(self, state)
                res_free |= extents - scope_syms
            # Drop symbols defined inside (e.g. loop variables) and those a scope binds (e.g. map parameters)
            res_free -= res_defined | scope_bound_names(self)
        return res_free, res_defined, res_before

    def get_all_toplevel_symbols(self) -> set[str]:
        """
        Returns a set of all symbol names that are used by the SDFG's state machine.
        This includes all symbols in the descriptor repository and interstate edges,
        whether free or defined. Used to identify duplicates when, e.g., inlining or
        dealiasing a set of nested SDFGs.
        """
        # Exclude constants and data descriptor names
        exclude = set(self.arrays.keys()) | set(self.constants_prop.keys())

        syms = set()

        # Start with the set of SDFG free symbols
        syms |= set(self.symbols.keys())

        # Add inter-state symbols
        for e in self.edges():
            syms |= set(e.data.assignments.keys())
            syms |= e.data.free_symbols

        # Subtract exluded symbols
        return syms - exclude

    def read_and_write_sets(self) -> tuple[set[AnyStr], set[AnyStr]]:
        """
        Determines what data containers are read and written in this SDFG.

        Includes all reads including reads to subsets of containers that have
        previously been written.

        :return: A two-tuple of sets of things denoting
                 ({data read}, {data written}).
        """
        read_set = set()
        write_set = set()
        for state in self.states():
            # Name-level: only the keys were used, and the subset dicts cost a Range per edge.
            rs, ws = state.read_and_write_sets()
            read_set |= rs
            write_set |= ws

        array_names = self.arrays.keys()
        for edge in self.all_interstate_edges():
            read_set |= edge.data.free_symbols & array_names

        # By definition, data that is referenced by symbolic condition expressions
        # (branching condition, loop condition, ...) is also part of the read set.
        for cfr in self.all_control_flow_regions():
            read_set |= cfr.used_symbols(all_symbols=True, with_contents=False) & array_names

        return read_set, write_set

    def interface_symbols(self) -> set[str]:
        """Symbols the SDFG's own signature is described in: those in the shape, strides or offset
        of a non-transient descriptor, and registered in :attr:`symbols`.

        These belong to the ABI rather than to the body, so they must not come and go as passes
        rewrite the code that happens to mention them.

        Only a top-level SDFG has an ABI. A nested one is called through its symbol mapping, which
        the parent resolves from its own defined symbols, so a name that only its shapes mention is
        nothing a caller could pass. A compile-time constant and the undefined placeholder are no
        arguments either: the first is baked into the code, the second has no value to pass. Nor is a
        symbol an interstate edge of this SDFG assigns: the body computes it, and a read of it before
        that assignment already puts it in :meth:`used_symbols`.
        """
        if self.parent_sdfg is not None:
            return set()
        found: set[str] = set()
        for desc in self.arrays.values():
            if desc.transient:
                continue
            found |= {str(s) for s in desc.free_symbols}
        assigned = {name for edge in self.all_interstate_edges() for name in edge.data.assignments}
        return {
            name
            for name in found
            if name in self.symbols
            and name not in assigned
            and name not in self.constants_prop
            and name != symbolic.UNDEFINED_NAME
            and not name.startswith("__dace")
        }

    def arglist(self, scalars_only=False, free_symbols=None) -> dict[str, dt.Data]:
        """
        Returns an ordered dictionary of arguments (names and types) required
        to invoke this SDFG.

        The arguments follow the following order:
        <sorted data arguments>, <sorted scalar arguments>.
        Data arguments are all the non-transient data containers in the
        SDFG; and scalar arguments are all the non-transient scalar data
        containers and free symbols (see ``SDFG.free_symbols``). This structure
        will create a sorted list of pointers followed by a sorted list of PoDs
        and structs.

        :return: An ordered dictionary of (name, data descriptor type) of all
                 the arguments, sorted as defined here.
        """
        # Start with data descriptors
        if scalars_only:
            data_args = {}
        else:
            data_args = {k: v for k, v in self.arrays.items() if not v.transient and not isinstance(v, dt.Scalar)}

        scalar_args = {
            k: v
            for k, v in self.arrays.items()
            if not v.transient and isinstance(v, dt.Scalar) and not k.startswith("__dace")
        }

        # Add global free symbols used in the generated code to scalar arguments
        free_symbols = free_symbols if free_symbols is not None else self.used_symbols(all_symbols=False)
        scalar_args.update({k: dt.Scalar(self.symbols[k]) for k in free_symbols if not k.startswith("__dace")})

        # A symbol in a NON-TRANSIENT descriptor's shape is part of the interface, so it stays in the
        # signature whether or not the generated code still mentions it. Deriving the signature from
        # the code alone made it depend on which passes ran: canonicalize removed the last use of an
        # extent symbol and dropped it, then offloading reintroduced a use (the host-to-device copy
        # needs the length) and brought it back, so one program had two signatures at two points in
        # the same pipeline and a caller holding the earlier one could not call the later graph.
        # An argument the code ignores costs nothing; a signature that moves under optimization does.
        scalar_args.update(
            {
                name: dt.Scalar(self.symbols[name])
                for name in self.interface_symbols()
                if name not in scalar_args and name not in data_args
            }
        )

        # Fill up ordered dictionary
        result = collections.OrderedDict()
        result.update(sorted(data_args.items()))
        result.update(sorted(scalar_args.items()))

        return result

    def init_signature(self, for_call=False, free_symbols=None) -> str:
        """Returns a C/C++ signature of this SDFG, used when generating the initalization code.
        It only contains symbols.

        :param for_call: If True, returns arguments that can be used when calling the SDFG.
        """
        # Get global free symbols scalar arguments
        free_symbols = free_symbols if free_symbols is not None else self.used_symbols(all_symbols=False)
        return ", ".join(
            dt.Scalar(self.symbols[k]).as_arg(name=k, with_types=not for_call, for_call=for_call)
            for k in sorted(free_symbols)
            if not k.startswith("__dace")
        )

    def signature_arglist(self, with_types=True, for_call=False, with_arrays=True, arglist=None) -> list[str]:
        """Returns a list of arguments necessary to call this SDFG,
        formatted as a list of C definitions.

        :param with_types: If True, includes argument types in the result.
        :param for_call: If True, returns arguments that can be used when
                         calling the SDFG.
        :param with_arrays: If True, includes arrays, otherwise,
                            only symbols and scalars are included.
        :param arglist: An optional cached argument list.
        :return: A list of strings. For example: `['float *A', 'int b']`.
        """
        arglist = arglist or self.arglist(scalars_only=not with_arrays)
        return [v.as_arg(name=k, with_types=with_types, for_call=for_call) for k, v in arglist.items()]

    def python_signature_arglist(self, with_types=True, for_call=False, with_arrays=True, arglist=None) -> list[str]:
        """Returns a list of arguments necessary to call this SDFG,
        formatted as a list of Data-Centric Python definitions.

        :param with_types: If True, includes argument types in the result.
        :param for_call: If True, returns arguments that can be used when
                         calling the SDFG.
        :param with_arrays: If True, includes arrays, otherwise,
                            only symbols and scalars are included.
        :param arglist: An optional cached argument list.
        :return: A list of strings. For example: `['A: dace.float32[M]', 'b: dace.int32']`.
        """
        arglist = arglist or self.arglist(scalars_only=not with_arrays, free_symbols=[])
        return [v.as_python_arg(name=k, with_types=with_types, for_call=for_call) for k, v in arglist.items()]

    def signature(self, with_types=True, for_call=False, with_arrays=True, arglist=None) -> str:
        """Returns a C/C++ signature of this SDFG, used when generating code.

        :param with_types: If True, includes argument types (can be used
                           for a function prototype). If False, only
                           include argument names (can be used for function
                           calls).
        :param for_call: If True, returns arguments that can be used when
                         calling the SDFG.
        :param with_arrays: If True, includes arrays, otherwise,
                            only symbols and scalars are included.
        :param arglist: An optional cached argument list.
        """
        return ", ".join(self.signature_arglist(with_types, for_call, with_arrays, arglist))

    def python_signature(self, with_types=True, for_call=False, with_arrays=True, arglist=None) -> str:
        """Returns a Data-Centric Python signature of this SDFG, used when generating code.

        :param with_types: If True, includes argument types (can be used
                           for a function prototype). If False, only
                           include argument names (can be used for function
                           calls).
        :param for_call: If True, returns arguments that can be used when
                         calling the SDFG.
        :param with_arrays: If True, includes arrays, otherwise,
                            only symbols and scalars are included.
        :param arglist: An optional cached argument list.
        """
        return ", ".join(self.python_signature_arglist(with_types, for_call, with_arrays, arglist))

    def _repr_html_(self):
        """HTML representation of the SDFG, used mainly for Jupyter
        notebooks."""
        from dace.jupyter import isnotebook, preamble

        result = ""
        if not isnotebook():
            result = preamble()

        # Create renderer canvas and load SDFG
        result += """
<div class="sdfv">
<div id="contents_{uid}" style="position: relative; resize: vertical; overflow: auto"></div>
</div>
<script>
    var sdfg_{uid} = {sdfg};
</script>
<script>
    new SDFGRenderer(
        checkCompatLoad(parse_sdfg(sdfg_{uid})),
        document.getElementById("contents_{uid}"),
        undefined, null, null, false, null, null
    );
</script>""".format(
            # Dumping to a string so that Jupyter Javascript can parse it
            # recursively
            sdfg=dace.serialize.dumps(dace.serialize.dumps(self.to_json())),
            uid=random.randint(0, sys.maxsize - 1),
        )

        return result

    def transients(self):
        """Returns a dictionary mapping transient data descriptors to their
        parent scope entry node, or None if top-level (i.e., exists in
        multiple scopes)."""

        result = {}
        tstate = {}

        for i, state in enumerate(self.states()):
            scope_dict = state.scope_dict()
            for node in state.nodes():
                if isinstance(node, nd.AccessNode) and node.desc(self).transient:
                    arrname = node.data
                    # If transient is accessed in more than one state, it is a
                    # top-level transient
                    if arrname in tstate and tstate[arrname] != i:
                        tstate[arrname] = None
                        result[arrname] = None
                    else:
                        tstate[arrname] = i
                        result[arrname] = scope_dict[node]

        return result

    def shared_transients(self, check_toplevel: bool = True, include_nested_data: bool = False) -> list[str]:
        """Returns a list of transient data that appears in more than one state.

        :param check_toplevel: If True, consider the descriptors' toplevel attribute.
        :param include_nested_data: If True, also include nested data.
        :return: A list of transient data names.
        """
        seen = {}
        shared = []

        # If a transient is present in an inter-state edge, it is shared
        for interstate_edge in self.all_interstate_edges():
            for sym in interstate_edge.data.free_symbols:
                if sym in self.arrays and self.arrays[sym].transient:
                    seen[sym] = interstate_edge
                    shared.append(sym)

        # The same goes for the conditions of conditional blocks.
        for block in self.all_control_flow_blocks():
            if isinstance(block, ConditionalBlock):
                for cond, _ in block.branches:
                    if cond is not None:
                        cond_symbols = set(map(str, dace.symbolic.symbols_in_ast(cond.code[0])))
                        for sym in cond_symbols:
                            if sym in self.arrays and self.arrays[sym].transient:
                                seen[sym] = block
                                shared.append(sym)

        # If transient is accessed in more than one state, it is shared
        for state in self.states():
            for node in state.data_nodes():
                tokens = node.data.split(".")
                # NOTE: The following three lines ensure that nested data share transient and toplevel attributes.
                desc = self.arrays[tokens[0]]
                is_transient = desc.transient
                is_toplevel = desc.toplevel
                if include_nested_data:
                    datanames = {".".join(tokens[: i + 1]) for i in range(len(tokens))}
                else:
                    datanames = {tokens[0]}
                for dataname in datanames:
                    desc = self.arrays[dataname]
                    if is_transient:
                        if (check_toplevel and is_toplevel) or (dataname in seen and seen[dataname] != state):
                            shared.append(dataname)
                        seen[dataname] = state

        return dtypes.deduplicate(shared)

    def save(
        self,
        filename: str,
        use_pickle=False,
        hash=None,
        exception=None,
        compress=False,
        readable=False,
        include_transformation_history=False,
    ) -> str | None:
        """Save this SDFG to a file.

        :param filename: File name to save to.
        :param use_pickle: Use Python pickle as the SDFG format (default:
                           JSON).
        :param hash: By default, saves the hash if SDFG is JSON-serialized.
                     Otherwise, if True, saves the hash along with the SDFG.
        :param exception: If not None, stores error information along with
                          SDFG.
        :param compress: If True, uses gzip to compress the file upon saving.
        :param readable: If True, saves the JSON in a human-readable format.
        :param include_transformation_history: If True, includes the transformation history in the saved SDFG.
        :return: The hash of the SDFG, or None if not requested.
        """
        filename = os.path.expanduser(filename)

        if compress:
            fileopen = lambda file, mode: gzip.open(file, mode + "t")
        else:
            fileopen = open

        try:
            os.makedirs(os.path.dirname(filename), exist_ok=True)
        except (FileNotFoundError, FileExistsError):
            pass

        if use_pickle:
            with fileopen(filename, "wb") as fp:
                symbolic.SympyAwarePickler(fp).dump(self)
            if hash is True:
                return self.hash_sdfg()
        else:
            hash = True if hash is None else hash
            with fileopen(filename, "w") as fp:
                json_output = self.to_json(hash=hash, include_transformation_history=include_transformation_history)
                if exception:
                    json_output["error"] = exception.to_json()
                dace.serialize.dump(json_output, fp, readable=readable)
            if hash and "hash" in json_output["attributes"]:
                return json_output["attributes"]["hash"]

        return None

    def view(self, filename=None, verbose=False):
        """
        View this sdfg in the system's HTML viewer

        :param filename: the filename to write the HTML to. If `None`, a temporary file will be created.
        :param verbose: Be verbose, `False` by default.
        """
        from dace.cli.sdfv import view

        view(self, filename=filename, verbose=verbose)

    @staticmethod
    def _from_file(fp: BinaryIO) -> "SDFG":
        firstbyte = fp.read(1)
        fp.seek(0)
        if firstbyte == b"{":  # JSON file
            sdfg_json = json.load(fp)
            sdfg = SDFG.from_json(sdfg_json)
        else:  # Pickle
            sdfg = symbolic.SympyAwareUnpickler(fp).load()

        if not isinstance(sdfg, SDFG):
            raise TypeError(f"Loaded file is not an SDFG (loaded type: {type(sdfg).__name__})")
        return sdfg

    @staticmethod
    def from_file(filename: str) -> "SDFG":
        """Constructs an SDFG from a file.

        :param filename: File name to load SDFG from.
        :return: An SDFG.
        """
        filename = os.path.expanduser(filename)
        # Try compressed first. If fails, try uncompressed
        try:
            with gzip.open(filename, "rb") as fp:
                return SDFG._from_file(fp)
        except OSError:
            pass
        with open(filename, "rb") as fp:
            return SDFG._from_file(fp)

    # Dynamic SDFG creation API
    ##############################

    def _find_new_name(self, name: str):
        """Tries to find a new name by adding an underscore and a number."""

        # ``find_new_name`` only ever tests membership, so the union set never has to be built:
        # a view answering ``in`` from :meth:`is_name_used` costs three dict lookups per probe
        # instead of one set the size of every name in the SDFG per call.
        return utils.find_new_name(name, _UsedNames(self))

    def is_name_declared(self, name: str) -> bool:
        """Checks if `name` is a data descriptor, symbol or constant of the SDFG."""
        return name in self._arrays or name in self.symbols or name in self.constants_prop

    def is_name_used(self, name: str) -> bool:
        """Checks if `name` is already used inside the SDFG."""
        # Includes names bound by scopes and interstate edges
        return name in _UsedNames(self)

    def is_name_free(self, name: str) -> bool:
        """Test if `name` is free, i.e. is not used by anything else."""
        return not self.is_name_used(name)

    def find_new_constant(self, name: str):
        """
        Tries to find a new name for a constant.
        """
        if self.is_name_free(name):
            return name
        return self._find_new_name(name)

    def find_new_symbol(self, name: str):
        """
        Tries to find a new symbol name by adding an underscore and a number.
        """
        if self.is_name_free(name):
            return name
        return self._find_new_name(name)

    def add_array(
        self,
        name: str,
        shape,
        dtype,
        storage=dtypes.StorageType.Default,
        location=None,
        transient=False,
        strides=None,
        offset=None,
        lifetime=dace.dtypes.AllocationLifetime.Automatic,
        debuginfo=None,
        allow_conflicts=False,
        total_size=None,
        find_new_name=False,
        alignment=0,
        may_alias=False,
        premises: Iterable[PremiseKind | PremiseUse] = (),
    ) -> tuple[str, dt.Array]:
        """Adds an array to the SDFG data descriptor store; ``premises`` are stated of its contents (:meth:`add_premise`)."""

        shape = [normalize_shape_entry(s) for s in shape]
        strides = strides or None

        if isinstance(dtype, type) and dtype in dtypes._CONSTANT_TYPES[:-1]:
            dtype = dtypes.typeclass(dtype)

        # The shape is validated against the types this SDFG declares: a symbol is its name, so an object found in a
        # shape may be one another SDFG declared at another dtype (SymPy and the parse caches hand it back).
        scope = (
            symbolic.serialization_symbol_dtypes(self.symbols, inherit=True)
            if any(symbolic.issymbolic(entry) for entry in shape)
            else contextlib.nullcontext()
        )
        with scope:
            desc = dt.Array(
                dtype,
                shape,
                storage=storage,
                location=location,
                allow_conflicts=allow_conflicts,
                transient=transient,
                strides=strides,
                offset=offset,
                lifetime=lifetime,
                alignment=alignment,
                debuginfo=debuginfo,
                total_size=total_size,
                may_alias=may_alias,
            )

        name = self.add_datadesc(name, desc, find_new_name=find_new_name)
        for premise in premises:
            self.add_premise(name, premise)
        return name, desc

    def add_view(
        self,
        name: str,
        shape,
        dtype,
        storage=dtypes.StorageType.Default,
        strides=None,
        offset=None,
        debuginfo=None,
        allow_conflicts=False,
        total_size=None,
        find_new_name=False,
        alignment=0,
        may_alias=False,
    ) -> tuple[str, dt.ArrayView]:
        """Adds a view to the SDFG data descriptor store."""

        shape = [normalize_shape_entry(s) for s in shape]

        if isinstance(dtype, type) and dtype in dtypes._CONSTANT_TYPES[:-1]:
            dtype = dtypes.typeclass(dtype)

        desc = dt.ArrayView(
            dtype,
            shape,
            storage=storage,
            allow_conflicts=allow_conflicts,
            transient=True,
            strides=strides,
            offset=offset,
            lifetime=dtypes.AllocationLifetime.Automatic,
            alignment=alignment,
            debuginfo=debuginfo,
            total_size=total_size,
            may_alias=may_alias,
        )

        return self.add_datadesc(name, desc, find_new_name=find_new_name), desc

    def add_reference(
        self,
        name: str,
        shape,
        dtype,
        storage=dtypes.StorageType.Default,
        strides=None,
        offset=None,
        debuginfo=None,
        allow_conflicts=False,
        total_size=None,
        find_new_name=False,
        alignment=0,
        may_alias=False,
    ) -> tuple[str, dt.Reference]:
        """Adds a reference to the SDFG data descriptor store."""

        shape = [normalize_shape_entry(s) for s in shape]

        if isinstance(dtype, type) and dtype in dtypes._CONSTANT_TYPES[:-1]:
            dtype = dtypes.typeclass(dtype)

        desc = dt.ArrayReference(
            dtype,
            shape,
            storage=storage,
            allow_conflicts=allow_conflicts,
            transient=True,
            strides=strides,
            offset=offset,
            lifetime=dtypes.AllocationLifetime.Automatic,
            alignment=alignment,
            debuginfo=debuginfo,
            total_size=total_size,
            may_alias=may_alias,
        )

        return self.add_datadesc(name, desc, find_new_name=find_new_name), desc

    def add_stream(
        self,
        name: str,
        dtype,
        buffer_size=1,
        shape=(1,),
        storage=dtypes.StorageType.Default,
        transient=False,
        offset=None,
        lifetime=dace.dtypes.AllocationLifetime.Automatic,
        debuginfo=None,
        find_new_name=False,
    ) -> tuple[str, dt.Stream]:
        """Adds a stream to the SDFG data descriptor store."""

        # Convert to int if possible, otherwise to symbolic
        _shape = []
        for s in shape:
            try:
                _shape.append(int(s))
            except:
                _shape.append(dace.symbolic.pystr_to_symbolic(s))
        shape = _shape

        if isinstance(dtype, type) and dtype in dtypes._CONSTANT_TYPES[:-1]:
            dtype = dtypes.typeclass(dtype)

        desc = dt.Stream(
            dtype=dtype,
            buffer_size=buffer_size,
            shape=shape,
            storage=storage,
            transient=transient,
            offset=offset,
            lifetime=lifetime,
            debuginfo=debuginfo,
        )

        return self.add_datadesc(name, desc, find_new_name=find_new_name), desc

    def add_scalar(
        self,
        name: str,
        dtype,
        storage=dtypes.StorageType.Default,
        transient=False,
        lifetime=dace.dtypes.AllocationLifetime.Automatic,
        debuginfo=None,
        find_new_name=False,
    ) -> tuple[str, dt.Scalar]:
        """Adds a scalar to the SDFG data descriptor store."""

        if isinstance(dtype, type) and dtype in dtypes._CONSTANT_TYPES[:-1]:
            dtype = dtypes.typeclass(dtype)

        desc = dt.Scalar(
            dtype,
            storage=storage,
            transient=transient,
            lifetime=lifetime,
            debuginfo=debuginfo,
        )

        return self.add_datadesc(name, desc, find_new_name=find_new_name), desc

    def add_transient(
        self,
        name,
        shape,
        dtype,
        storage=dtypes.StorageType.Default,
        location=None,
        strides=None,
        offset=None,
        lifetime=dace.dtypes.AllocationLifetime.Automatic,
        debuginfo=None,
        allow_conflicts=False,
        total_size=None,
        find_new_name=False,
        alignment=0,
        may_alias=False,
    ) -> tuple[str, dt.Array]:
        """Convenience function to add a transient array to the data
        descriptor store."""
        return self.add_array(
            name,
            shape,
            dtype,
            storage=storage,
            location=location,
            transient=True,
            strides=strides,
            offset=offset,
            lifetime=lifetime,
            debuginfo=debuginfo,
            allow_conflicts=allow_conflicts,
            total_size=total_size,
            alignment=alignment,
            may_alias=may_alias,
            find_new_name=find_new_name,
        )

    def temp_data_name(self):
        """Returns a temporary data descriptor name that can be used in this SDFG."""
        name = "__tmp%d" % self._temp_transients

        # NOTE: Consider switching to `_find_new_name`
        #  The frontend seems to access this variable directly.
        while self.is_name_used(name):
            self._temp_transients += 1
            name = "__tmp%d" % self._temp_transients
        self._temp_transients += 1
        return name

    def refresh_temp_transients(self):
        """
        Updates the temporary transient counter of this SDFG by querying the maximum number among the
        ``__tmp###`` data descriptors.
        """
        temp_transients = [k[5:] for k in self.arrays.keys() if k.startswith("__tmp")]
        max_temp_transient = 0
        for arr_suffix in temp_transients:
            try:
                max_temp_transient = max(max_temp_transient, int(arr_suffix))
            except ValueError:  # Not of the form __tmp###
                continue
        self._temp_transients = max_temp_transient + 1

    def add_temp_transient(
        self,
        shape,
        dtype,
        storage=dtypes.StorageType.Default,
        location=None,
        strides=None,
        offset=None,
        lifetime=dace.dtypes.AllocationLifetime.Automatic,
        debuginfo=None,
        allow_conflicts=False,
        total_size=None,
        alignment=0,
        may_alias=False,
    ):
        """Convenience function to add a transient array with a temporary name to the data
        descriptor store."""
        return self.add_array(
            self.temp_data_name(),
            shape,
            dtype,
            storage=storage,
            location=location,
            transient=True,
            strides=strides,
            offset=offset,
            lifetime=lifetime,
            alignment=alignment,
            debuginfo=debuginfo,
            allow_conflicts=allow_conflicts,
            total_size=total_size,
            may_alias=may_alias,
        )

    def add_temp_transient_like(self, desc: dt.Array | dt.Scalar, dtype=None, debuginfo=None, name=None):
        """Convenience function to add a transient array with a temporary name to the data
        descriptor store."""
        debuginfo = debuginfo or desc.debuginfo
        dtype = dtype or desc.dtype
        if isinstance(desc, dt.ArrayView):
            # A new container views nothing: it is a contiguous array of the view's shape.
            return self.add_transient(
                name or self.temp_data_name(),
                desc.shape,
                dtype,
                storage=desc.storage,
                debuginfo=debuginfo,
                find_new_name=True,
            )
        newdesc = desc.clone()
        newdesc.dtype = dtype
        newdesc.transient = True
        newdesc.debuginfo = debuginfo
        if name is not None:
            return self.add_datadesc(name, newdesc, find_new_name=True), newdesc
        return self.add_datadesc(self.temp_data_name(), newdesc), newdesc

    def add_datadesc(
        self, name: str, datadesc: dt.Data, find_new_name=False, bound_names: AbstractSet[str] = frozenset()
    ) -> str:
        """Adds an existing data descriptor to the SDFG array store.

        :param name: Name to use.
        :param datadesc: Data descriptor to add.
        :param find_new_name: If True and data descriptor with this name
                              exists, finds a new name to add.
        :return: Name of the new data descriptor
        """
        if not isinstance(name, str):
            raise TypeError(f"Data descriptor name must be a string. Got {type(name).__name__}")

        if find_new_name:
            # These characters might be introduced through the creation of views to members
            #  of structures.
            # NOTES: If `find_new_name` is `True` and the name (understood as a sequence of
            #   any characters) is not used, i.e. `assert self.is_name_free(name)`, then it
            #   is still "cleaned", i.e. dots are replaced with underscores. However, if
            #   `find_new_name` is `False` then this cleaning is not applied and it is possible
            #   to create names that are formally invalid. The above code reproduces the exact
            #   same behavior and is maintained for compatibility. This behavior is
            #   triggered by tests/python_frontend/structures/structure_python_test.py::test_rgf`.
            used = _UsedNames(self)
            name = utils.find_new_name(name, used).replace(".", "_")
            if name in used:
                name = utils.find_new_name(name, used)
        else:
            # We do not check for data constant, because there is a link between the constants and
            #  the data descriptors.
            if name in self.arrays:
                raise FileExistsError(f'Data descriptor "{name}" already exists in SDFG')
            if name in self.symbols:
                raise NameCollisionError(f'Can not create data descriptor "{name}", the name is used by a symbol.')

        def _add_symbols(sdfg: SDFG, desc: dt.Data):
            if isinstance(desc, dt.Structure):
                for v in desc.members.values():
                    if isinstance(v, dt.Data):
                        _add_symbols(sdfg, v)
            new = [
                sym
                for sym in sorted(desc.free_symbols, key=str)
                if isinstance(sym, symbolic.symbol) and sym.name not in sdfg.symbols and sym.name not in sdfg.arg_names
            ]
            if not new:
                return
            # Scope-bound and edge-assigned names are not SDFG symbols
            scoped = scope_bound_names(sdfg) | interstate_bound_names(sdfg) | bound_names
            # Undeclared shape symbols get the default type
            for sym in new:
                if sym.name in scoped:
                    continue
                if sym.name in sdfg.arrays:
                    # The bare "name is used by a data descriptor" from ``add_symbol`` says nothing
                    # about WHY a symbol was wanted. Here the reason is known -- an extent of the
                    # descriptor being added -- and naming both sides turns the raise into the fix.
                    raise FileExistsError(
                        f'Cannot create symbol "{sym.name}" for shape {tuple(desc.shape)} of data '
                        f'descriptor "{name}": "{sym.name}" is already a data descriptor '
                        f"({sdfg.arrays[sym.name]}). An extent must be symbolic at parse time, so "
                        f'declare "{sym.name}" as a dace.symbol instead of passing it as a scalar '
                        f"argument."
                    )
                # A library expansion builds its SDFG where the node's symbols are declared (the active authority)
                dtype = symbolic.declared_symbol_dtype(sym.name)
                if dtype is None:
                    warnings.warn(
                        f'Symbol "{sym.name}" of data descriptor "{name}" is not declared, so it gets the default '
                        f"type {symbolic.DEFAULT_SYMBOL_TYPE}; declare it with add_symbol first."
                    )
                    dtype = symbolic.DEFAULT_SYMBOL_TYPE
                sdfg.add_symbol(sym.name, dtype)
                sdfg.symbol_repo.shape_declared.add(sym.name)

        # Add the data descriptor to the SDFG and all symbols that are not yet known.
        self._arrays[name] = datadesc
        _add_symbols(self, datadesc)

        return name

    def add_datadesc_view(self, name: str, datadesc: dt.Data, find_new_name=False) -> str:
        """Adds a view of a given data descriptor to the SDFG array store.

        :param name: Name to use.
        :param datadesc: Data descriptor to view.
        :param find_new_name: If True and data descriptor with this name
                              exists, finds a new name to add.
        :return: Name of the new data descriptor
        """
        vdesc = dt.View.view(datadesc)
        return self.add_datadesc(name, vdesc, find_new_name)

    def add_datadesc_reference(self, name: str, datadesc: dt.Data, find_new_name=False) -> str:
        """Adds a reference of a given data descriptor to the SDFG array store.

        :param name: Name to use.
        :param datadesc: Data descriptor to view.
        :param find_new_name: If True and data descriptor with this name
                              exists, finds a new name to add.
        :return: Name of the new data descriptor
        """
        vdesc = dt.Reference.view(datadesc)
        return self.add_datadesc(name, vdesc, find_new_name)

    def add_pgrid(
        self,
        shape: ShapeType = None,
        parent_grid: str = None,
        color: Sequence[Integral | bool] = None,
        exact_grid: RankType = None,
        root: RankType = 0,
        name: str | None = None,
    ) -> str:
        """Adds a process-grid to the process-grid descriptor store.
        For more details on process-grids, please read the documentation of the ProcessGrid class.

        :param shape: Shape of the process-grid (see `dims` parameter of [MPI_Cart_create](https://www.mpich.org/static/docs/latest/www3/MPI_Cart_create.html)), e.g., [2, 3, 3].
        :param parent_grid: Parent process-grid (similar to the `comm` parameter of [MPI_Cart_sub](https://www.mpich.org/static/docs/v3.2/www3/MPI_Cart_sub.html)).
        :param color: The i-th entry specifies whether the i-th dimension is kept in the sub-grid or is dropped (see `remain_dims` input of [MPI_Cart_sub](https://www.mpich.org/static/docs/v3.2/www3/MPI_Cart_sub.html)).
        :param exact_grid: If set then, out of all the sub-grids created, only the one that contains the rank with id `exact_grid` will be utilized for collective communication.
        :param root: Root rank (used for collective communication).
        :param name: Name hint of the new process-grid descriptor. If None, a name will be automatically generated.
        :return: Name of the new process-grid descriptor.
        """

        if not (shape or parent_grid):
            raise ValueError("Process-grid must either have its shape defined or be linked to a parent-grid.")

        # convert strings to int if possible
        shape = shape or []
        newshape = []
        for s in shape:
            try:
                newshape.append(int(s))
            except:
                newshape.append(dace.symbolic.pystr_to_symbolic(s))
        shape = newshape

        grid_name = self._find_new_name(name or "__pgrid")
        is_subgrid = parent_grid is not None
        if parent_grid and isinstance(parent_grid, str):
            parent_grid = self.process_grids[parent_grid]

        pgrid = ProcessGrid(grid_name, is_subgrid, shape, parent_grid, color, exact_grid, root)
        self.add_datadesc(grid_name, pgrid)

        self.append_init_code(pgrid.init_code())
        self.append_exit_code(pgrid.exit_code())

        return grid_name

    def add_subarray(
        self,
        dtype: dtypes.typeclass,
        shape: ShapeType,
        subshape: ShapeType,
        pgrid: str = None,
        correspondence: Sequence[Integral] = None,
        name: str | None = None,
    ):
        """Adds a sub-array to the sub-array descriptor store.
        For more details on sub-arrays, please read the documentation of the SubArray class.

        :param dtype: Datatype of the array (see `oldtype` parameter of [MPI_Type_create_subarray](https://www.mpich.org/static/docs/v3.2/www3/MPI_Type_create_subarray.html)).
        :param shape: Shape of the sub-array (see `array_of_sizes` parameter of [MPI_Type_create_subarray](https://www.mpich.org/static/docs/v3.2/www3/MPI_Type_create_subarray.html)).
        :param subshape: Sub-shape of the sub-array (see `array_of_subsizes` parameter of [MPI_Type_create_subarray](https://www.mpich.org/static/docs/v3.2/www3/MPI_Type_create_subarray.html)).
        :param pgrid: Process-grid used for collective scatter/gather operations.
        :param correspondence: Matching among array dimensions and process-grid dimensions.
        :param name: Name hint of the new sub-array descriptor. If None, a name will be automatically generated.
        :return: Name of the new sub-array descriptor.
        """

        # convert strings to int if possible
        shape = shape or []
        newshape = []
        for s in shape:
            try:
                newshape.append(int(s))
            except:
                newshape.append(dace.symbolic.pystr_to_symbolic(s))
        shape = newshape
        subshape = subshape or []
        newshape = []
        for s in subshape:
            try:
                newshape.append(int(s))
            except:
                newshape.append(dace.symbolic.pystr_to_symbolic(s))
        subshape = newshape

        # No need to ensure unique test.
        subarray_name = self._find_new_name(name or "__subarray")

        subarray = SubArray(subarray_name, dtype, shape, subshape, pgrid, correspondence)
        self.add_datadesc(subarray_name, subarray)
        self.append_init_code(subarray.init_code())
        self.append_exit_code(subarray.exit_code())

        return subarray_name

    def add_rdistrarray(self, array_a: str, array_b: str, name: str | None = None) -> str:
        """Adds a sub-array redistribution to the sub-array redistribution descriptor store.
        For more details on redistributions, please read the documentation of the RedistrArray class.

        :param array_a: Input sub-array descriptor.
        :param array_b: Output sub-array descriptor.
        :param name: Name hint of the new redistribution descriptor. If None, a name will be automatically generated.
        :return: Name of the new redistribution descriptor.
        """
        # No need to ensure unique test.
        name = self._find_new_name(name or "__rdistrarray")

        rdistrarray = RedistrArray(name, array_a, array_b)
        self.add_datadesc(name, rdistrarray)
        self.append_init_code(rdistrarray.init_code(self))
        self.append_exit_code(rdistrarray.exit_code(self))
        return name

    def add_loop(
        self,
        before_block: ControlFlowBlock,
        loop_start_block: ControlFlowBlock,
        after_block: ControlFlowBlock,
        loop_var: str,
        initialize_expr: str,
        condition_expr: str,
        increment_expr: str,
        loop_end_block: ControlFlowBlock | None = None,
        label: str | None = None,
    ) -> LoopRegion:
        """
        Helper function that adds a looping control flow block around a
        given block/state (or sequence of blocks, if ``loop_end_block`` is provided).

        :param before_block: The block after which the loop should
                             begin, or None if the loop is the first
                             block (creates an empty block).
        :param loop_start_block: The block that begins the loop. See also
                                 ``loop_end_block`` if the loop is multi-block.
        :param after_block: The block that should be invoked after
                            the loop ends, or None if the program
                            should terminate (creates an empty block).
        :param loop_var: A name of a symbol to use for the loop variable.
        :param initialize_expr: A string expression that is assigned
                                to ``loop_var`` before the loop begins.
                                If None, does not define an expression.
        :param condition_expr: A string condition that occurs every
                               loop iteration. If None, loops forever.
        :param increment_expr: A string expression that is assigned to
                               ``loop_var`` after every loop iteration.
        :param loop_end_block: If the loop wraps multiple blocks, the block
                               where the loop iteration ends. If None, sets
                               the end block to ``loop_start_block`` as well.
        :param label: An optional label for the loop region.
        :return: The generated LoopRegion block.
        """
        label = self._ensure_unique_block_name(label or "loop")
        loop_region = LoopRegion(
            label,
            condition_expr,
            loop_var,
            f"{loop_var} = {initialize_expr}" if initialize_expr else None,
            f"{loop_var} = {increment_expr}" if increment_expr else None,
        )

        # Capture subgraphview of loop body
        if loop_start_block in self.nodes() or loop_start_block in self.states():
            # Find all reachable blocks in loop body
            if loop_end_block is None:
                blocks = {loop_start_block}
            else:
                blocks = set(self.all_nodes_between(loop_start_block, loop_end_block))
                blocks.add(loop_start_block)
                blocks.add(loop_end_block)

            subgraph = SubgraphView(self, blocks)
            remove_subgraph = True
        else:
            subgraph = SubgraphView(self, [loop_start_block, loop_end_block] if loop_end_block else [loop_start_block])
            remove_subgraph = False

        # Readd subgraph to main SDFG with loop_region as parent
        loop_region.add_node(loop_start_block, is_start_block=True)
        loop_region.add_nodes_from(set(subgraph.nodes()) - {loop_start_block})
        for e in subgraph.edges():
            loop_region.add_edge(e.src, e.dst, e.data)

        # Remove subgraph from main SDFG, if necessary
        if remove_subgraph:
            self.remove_nodes_from(blocks)

        # Connect to graph
        self.add_node(loop_region, is_start_block=(before_block is None))
        if before_block is not None:
            self.add_edge(before_block, loop_region, InterstateEdge())
        if after_block is not None:
            self.add_edge(loop_region, after_block, InterstateEdge())

        return loop_region

    def add_loop_state_machine(
        self,
        before_state: SDFGState,
        loop_state: SDFGState,
        after_state: SDFGState,
        loop_var: str,
        initialize_expr: str,
        condition_expr: str,
        increment_expr: str,
        loop_end_state: SDFGState | None = None,
    ):
        """
        Helper function that adds a looping state machine around a
        given state (or sequence of states). It is recommended to use
        ``add_loop`` instead of this function, unless creating a loop
        state machine is explicitly requested.

        :param before_state: The state after which the loop should
                             begin, or None if the loop is the first
                             state (creates an empty state).
        :param loop_state: The state that begins the loop. See also
                           ``loop_end_state`` if the loop is multi-state.
        :param after_state: The state that should be invoked after
                            the loop ends, or None if the program
                            should terminate (creates an empty state).
        :param loop_var: A name of an inter-state variable to use
                         for the loop. If None, ``initialize_expr``
                         and ``increment_expr`` must be None.
        :param initialize_expr: A string expression that is assigned
                                to ``loop_var`` before the loop begins.
                                If None, does not define an expression.
        :param condition_expr: A string condition that occurs every
                               loop iteration. If None, loops forever
                               (undefined behavior).
        :param increment_expr: A string expression that is assigned to
                               ``loop_var`` after every loop iteration.
                               If None, does not define an expression.
        :param loop_end_state: If the loop wraps multiple states, the
                               state where the loop iteration ends.
                               If None, sets the end state to
                               ``loop_state`` as well.
        :return: A 3-tuple of (``before_state``, generated loop guard state,
                 ``after_state``).
        """
        from dace.frontend.python.astutils import negate_expr  # Avoid import loops

        # Argument checks
        if loop_var is None and (initialize_expr or increment_expr):
            raise ValueError("Cannot initalize or increment an empty loop variable")

        # Handling empty states
        if loop_end_state is None:
            loop_end_state = loop_state
        if before_state is None:
            before_state = self.add_state()
        if after_state is None:
            after_state = self.add_state()

        # Create guard state
        guard = self.add_state("guard")

        # Loop initialization
        init = None if initialize_expr is None else {loop_var: initialize_expr}
        self.add_edge(before_state, guard, InterstateEdge(assignments=init))

        # Loop condition
        if condition_expr:
            cond_ast = CodeBlock(condition_expr).code
        else:
            cond_ast = CodeBlock("True").code
        self.add_edge(guard, loop_state, InterstateEdge(cond_ast))
        self.add_edge(guard, after_state, InterstateEdge(negate_expr(cond_ast)))

        # Loop incrementation
        incr = None if increment_expr is None else {loop_var: increment_expr}
        self.add_edge(loop_end_state, guard, InterstateEdge(assignments=incr))

        return before_state, guard, after_state

    # SDFG queries
    ##############################

    def find_state(self, state_id_or_label):
        """Finds a state according to its ID (if integer is provided) or
        label (if string is provided).

        :param state_id_or_label: State ID (if int) or label (if str).
        :return: An SDFGState object.
        """

        if isinstance(state_id_or_label, str):
            for s in self.nodes():
                if s.label == state_id_or_label:
                    return s
            raise LookupError(f"State {state_id_or_label} not found")
        elif isinstance(state_id_or_label, int):
            return self.nodes()[state_id_or_label]
        else:
            raise TypeError(f"state_id_or_label is not an int nor string: {state_id_or_label}")

    def specialize(self, symbols: dict[str, Any]):
        """Sets symbolic values in this SDFG to constants.

        :param symbols: Values to specialize.
        """
        # Update constants
        for k, v in symbols.items():
            self.add_constant(str(k), v)

    def is_loaded(self, folder_mode: str | None = None) -> bool:
        """
        Returns True if the SDFG binary is already loaded in the current process.
        Returns `False` if the file does not exist.
        """
        # Avoid import loops
        from dace.codegen import compiled_sdfg as cs
        from dace.codegen import compiler

        build_folder = self.build_folder
        if folder_mode is None:
            folder_mode = compiler.get_folder_mode(build_folder, probe=True)
        if folder_mode is None:
            folder_mode = Config.get("compiler", "build_folder_mode")

        # Note here is kind of a "leak". The issue is that while the library is not
        #  loaded the stub library is loaded. However, it is never unloaded, because
        #  the `unload()` function is not called. This is technically not an issue
        #  as `ctypes` will do that at some later point.
        binary_filename = compiler.get_binary_name(self.build_folder, self.name, folder_mode=folder_mode)
        dll = cs.ReloadableDLL(binary_filename)
        return dll.is_loaded()

    def compile(
        self, output_file=None, validate=True, return_program_handle=True, stats: dict | None = None
    ) -> "CompiledSDFG":
        """Compiles a runnable binary from this SDFG.

        :param output_file: If not None, copies the output library file to
                            the specified path.
        :param validate: If True, validates the SDFG prior to generating
                         code.
        :param return_program_handle: If False, does not load the generated library.
        :param stats: If given, filled with the wall-clock seconds of each step: ``codegen_seconds`` (copying the
                      SDFG, generating and writing the code), ``compile_seconds`` (configuring and building the
                      library) and ``load_seconds``; ``cached`` is True when a previously built library was loaded
                      and nothing was generated or built.
        :return: A callable CompiledSDFG object, or None if ``return_program_handle=False``.
        """
        stats = {} if stats is None else stats
        stats.update(codegen_seconds=0.0, compile_seconds=0.0, load_seconds=0.0, cached=False)

        plugin = Config.get("compiler", "build_plugin")
        if plugin:
            # An installed package builds the program its own way (config ``compiler.build_plugin``)
            entries = importlib.metadata.entry_points(group="dace.build_plugins", name=plugin)
            if not entries:
                raise ValueError(
                    f"compiler.build_plugin = {plugin!r}: no installed package registers it under "
                    "the dace.build_plugins entry point group"
                )
            build = next(iter(entries)).load()
            return build(self, output_file=output_file, validate=validate, return_program_handle=return_program_handle)

        # Importing these outside creates an import loop
        from dace.codegen import codegen, compiler

        # Compute build folder path before running codegen
        build_folder = self.build_folder
        compiler.register_disposable_folder(self)

        # Get the folder mode, but if the folder already exists, then use the `FOLDER_MODE` file.
        folder_mode = compiler.get_folder_mode(build_folder, probe=True)
        if folder_mode is None:
            folder_mode = Config.get("compiler", "build_folder_mode")

        if not self._recompile or Config.get_bool("compiler", "use_cache"):
            # Try to see if a cached version of the binary exists
            lib_path = compiler.get_binary_name(
                object_folder=build_folder, sdfg_name=self.name, folder_mode=folder_mode
            )
            if lib_path.is_file():
                stats["cached"] = True
                if return_program_handle:
                    # NOTE: We should not pass `self` as `sdfg` argument, but instead deepcopy it.
                    #   The reason is that if code is generated the `CompiledSDFG.sdfg` attribute
                    #   of the returned handle is deepcopied. This means that changes to `self`
                    #   will not affect the attribute. But currently this is the case.
                    return compiler.load_precompiled_sdfg(folder=build_folder, sdfg=self)
                return

        ############################
        # DaCe Compilation Process #

        start = time.perf_counter()
        if self.regenerate_code or not os.path.isdir(build_folder):
            # Clone SDFG as the other modules may modify its contents
            sdfg = copy.deepcopy(self)
            # Fix the build folder name on the copied SDFG to avoid it changing
            # if the codegen modifies the SDFG (thereby changing its hash)
            sdfg.build_folder = build_folder

            # Ensure external nested SDFGs are loaded.
            for _ in sdfg.all_sdfgs_recursive(load_ext=True):
                pass

            # Rename SDFG to avoid runtime issues with clashing names
            index = 0
            while sdfg.is_loaded(folder_mode=folder_mode):
                sdfg.name = f"{self.name}_{index}"
                index += 1
            if self.name != sdfg.name and Config.get_bool("debugprint"):
                print(
                    f"SDFG '{self.name}' is already loaded by another object, recompiling under a different "
                    f"name '{sdfg.name}'."
                )

            try:
                # Fill in scope entry/exit connectors
                sdfg.fill_scope_connectors()

                # Generate code for the program by traversing the SDFG state by state
                #  It is not yet written to disc.
                program_objects = codegen.generate_code(sdfg, validate=validate)
            except Exception:
                fpath = debug_graph_path("failing.sdfgz")
                self.save(fpath, compress=True)
                print(f"Failing SDFG saved for inspection in {os.path.abspath(fpath)}")
                raise

            # Generate the program folder and write the source files
            program_folder = compiler.generate_program_folder(
                sdfg, program_objects, build_folder, folder_mode=folder_mode
            )
        else:
            # The code was already generated, just load the program folder
            program_folder = build_folder
            # NOTE: See the note above about deepcopying.
            sdfg = self

        stats["codegen_seconds"] = time.perf_counter() - start

        # Compile the code and get the shared library path
        start = time.perf_counter()
        shared_library = compiler.configure_and_compile(program_folder, sdfg.name, folder_mode=folder_mode)
        stats["compile_seconds"] = time.perf_counter() - start

        # If provided, save output to path or filename
        if output_file is not None:
            if os.path.isdir(output_file):
                output_file = os.path.join(output_file, os.path.basename(shared_library))
            shutil.copyfile(shared_library, output_file)

        # Get the function handle
        if return_program_handle:
            start = time.perf_counter()
            handle = compiler.load_precompiled_sdfg(folder=build_folder, sdfg=sdfg)
            stats["load_seconds"] = time.perf_counter() - start
            return handle

    def argument_typecheck(self, args, kwargs, types_only=False):
        """Checks if arguments and keyword arguments match the SDFG
        types. Raises RuntimeError otherwise.

        :raise RuntimeError: Argument count mismatch.
        :raise TypeError: Argument type mismatch.
        :raise NotImplementedError: Unsupported argument type.
        """
        expected_args = self.arglist()

        # Omit return values from arguments
        expected_args = collections.OrderedDict(
            [(k, v) for k, v in expected_args.items() if not k.startswith("__return")]
        )
        kwargs = {k: v for k, v in kwargs.items() if not k.startswith("__return")}

        num_args_passed = len(args) + len(kwargs)
        num_args_expected = len(expected_args)
        if num_args_passed < num_args_expected:
            expected_kwargs = list(expected_args.keys())[len(args) :]
            missing_args = [k for k in expected_kwargs if k not in kwargs]
            raise RuntimeError("Missing arguments to SDFG: '{}'".format(", ".join(missing_args)))
        elif num_args_passed > num_args_expected:
            unnecessary_args = []
            extra_args = len(args) - len(expected_args)
            if extra_args > 0:
                unnecessary_args.extend("Argument #%d" % (i + len(expected_args) + 1) for i in range(extra_args))
                unnecessary_args.extend(kwargs.keys())
            else:
                unnecessary_args = [k for k in kwargs.keys() if k not in expected_args]
            raise RuntimeError(
                "Too many arguments to SDFG. Unnecessary arguments: {}".format(", ".join(unnecessary_args))
            )
        positional_args = list(args)
        for i, arg in enumerate(expected_args):
            expected = expected_args[arg]
            if i < len(positional_args):
                passed = positional_args[i]
            else:
                if arg not in kwargs:
                    raise RuntimeError(f"Missing argument to DaCe program: {arg}")
                passed = kwargs[arg]
            if types_only:
                desc = dt.create_datadescriptor(passed)
                if not expected.is_equivalent(desc):
                    raise TypeError(f"Type mismatch for argument: expected {expected}, got {desc}")
                else:
                    continue
            if isinstance(expected, dace.data.Array):
                if not dtypes.is_array(passed):
                    raise TypeError(f"Type mismatch for argument {arg}: expected array type, got {type(passed)}")
            elif isinstance(expected, dace.data.Scalar) or isinstance(expected, dace.dtypes.typeclass):
                if not dtypes.isconstant(passed) and not isinstance(passed, dace.symbolic.symbol):
                    raise TypeError(f"Type mismatch for argument {arg}: expected scalar type, got {type(passed)}")
            elif isinstance(expected, dace.data.Stream):
                if not isinstance(passed, dace.dtypes.stream):
                    raise TypeError(f"Type mismatch for argument {arg}: expected stream type, got {type(passed)}")
            else:
                raise NotImplementedError(
                    f"Type checking not implemented for type {type(expected).__name__} (argument {arg})"
                )

    def __call__(self, *args, **kwargs):
        """Invokes an SDFG, generating and compiling code if necessary."""
        with hooks.invoke_sdfg_call_hooks(self) as sdfg:
            binaryobj = sdfg.compile()

            # Verify passed arguments (if enabled)
            if Config.get_bool("frontend", "check_args"):
                sdfg.argument_typecheck(args, kwargs)

            return binaryobj(*args, **kwargs)

    def safe_call(self, *args, **kwargs):
        """
        Invokes an SDFG in a separate process to avoid crashes in the main process,generating and compiling code if necessary.
        Raises an exception if the SDFG execution fails.
        """
        with hooks.invoke_sdfg_call_hooks(self) as sdfg:
            binaryobj = sdfg.compile()

            # Verify passed arguments (if enabled)
            if Config.get_bool("frontend", "check_args"):
                sdfg.argument_typecheck(args, kwargs)

            return binaryobj.safe_call(*args, **kwargs)

    def fill_scope_connectors(self):
        """Fills missing scope connectors (i.e., "IN_#"/"OUT_#" on entry/exit
        nodes) according to data on the memlets."""
        for state in self.states():
            state.fill_scope_connectors()

    def predecessor_state_transitions(self, state):
        """Yields paths (lists of edges) that the SDFG can pass through
        before computing the given state."""
        return self.edge_bfs(state, reverse=True)

    def predecessor_states(self, state):
        """Returns a list of unique states that the SDFG can pass through
        before computing the given state."""
        return (e.src for e in self.edge_bfs(state, reverse=True))

    def validate(self, references: set[int] | None = None, **context: bool) -> None:
        validate_sdfg(self, references, **context)

    def is_valid(self) -> bool:
        """Returns True if the SDFG is verified correctly (using `validate`)."""
        try:
            self.validate()
        except InvalidSDFGError:
            return False
        return True

    def apply_strict_transformations(self, validate=True, validate_all=False):
        """
        This method is DEPRECATED in favor of ``simplify``.
        Applies safe transformations (that will surely increase the
        performance) on the SDFG. For example, this fuses redundant states
        (safely) and removes redundant arrays.

        B{Note:} This is an in-place operation on the SDFG.
        """
        warnings.warn("SDFG.apply_strict_transformations is deprecated, use SDFG.simplify instead.", DeprecationWarning)
        return self.simplify(validate, validate_all)

    def simplify(self, validate=True, validate_all=False, verbose=False, skip: set[str] | None = None, options=None):
        """Applies safe transformations (that will surely increase the
        performance) on the SDFG. For example, this fuses redundant states
        (safely) and removes redundant arrays.

        :note: This is an in-place operation on the SDFG.
        """
        from dace.transformation.passes.simplify import SimplifyPass

        return SimplifyPass(
            validate=validate, validate_all=validate_all, verbose=verbose, skip=skip, pass_options=options
        ).apply_pass(self, {})

    def auto_optimize(
        self,
        device: dtypes.DeviceType,
        validate: bool = True,
        validate_all: bool = False,
        symbols: dict[str, int] = None,
        use_gpu_storage: bool = False,
    ):
        """
        Runs a basic sequence of transformations to optimize a given SDFG to decent
        performance. In particular, performs the following:

            * Simplify
            * Auto-parallelization (loop-to-map)
            * Greedy application of SubgraphFusion
            * Tiled write-conflict resolution (MapTiling -> AccumulateTransient)
            * Tiled stream accumulation (MapTiling -> AccumulateTransient)
            * Collapse all maps to parallelize across all dimensions
            * Set all library nodes to expand to ``fast`` expansion, which calls
              the fastest library on the target device

        :param device: the device to optimize for.
        :param validate: If True, validates the SDFG after all transformations
                         have been applied.
        :param validate_all: If True, validates the SDFG after every step.
        :param symbols: Optional dict that maps symbols (str/symbolic) to int/float
        :param use_gpu_storage: If True, changes the storage of non-transient data to GPU global memory.
        :note: Operates in-place on this SDFG.
        :note: This function is still experimental and may harm correctness in
               certain cases. Please report an issue if it does.
        """
        from dace.transformation.auto.auto_optimize import auto_optimize

        auto_optimize(self, device, validate, validate_all, symbols, use_gpu_storage)

    def _initialize_transformations_from_type(
        self,
        xforms: Union[type, list[type], "dace.transformation.PatternTransformation"],
        options: dict[str, Any] | list[dict[str, Any]] | None = None,
    ) -> list["dace.transformation.PatternTransformation"]:
        """
        Initializes given pattern-matching transformations with the options given.
        This method receives different formats and makes one kind of output.

        :param xforms: One or more PatternTransformation objects or classes.
        :param options: Zero or more transformation initialization option dictionaries.
        :return: List of PatternTransformation objects inititalized with their properties.
        :raises ValueError: If an option names no property of its transformation.
        """
        from dace.transformation import PatternTransformation  # Avoid import loops

        if isinstance(xforms, (PatternTransformation, type)):
            xforms = [xforms]
        if isinstance(options, dict):
            options = [options]
        options = options or [dict() for _ in xforms]

        if len(options) != len(xforms):
            raise ValueError("Length of options and transformations mismatch")

        result: list[PatternTransformation] = []
        for xftype, opts in zip(xforms, options):
            if isinstance(xftype, PatternTransformation):
                # Object was given, use as-is
                result.append(xftype)
            else:
                # Class was given, initialize
                opts = opts or {}
                try:
                    result.append(xftype(**opts))
                except TypeError:
                    # Backwards compatibility, transformation does not support ctor arguments
                    t = xftype()
                    # Set manually
                    for oname, oval in opts.items():
                        if oname not in xftype.__properties__:
                            raise ValueError(f'Property "{oname}" not found in transformation {xftype.__name__}')
                        setattr(t, oname, oval)
                    result.append(t)

        return result

    def apply_transformations(
        self,
        xforms: type | list[type],
        options: dict[str, Any] | list[dict[str, Any]] | None = None,
        validate: bool = True,
        validate_all: bool = False,
        permissive: bool = False,
        states: list[Any] | None = None,
        print_report: bool | None = None,
    ) -> int:
        """This function applies a transformation or a sequence thereof
        consecutively. Operates in-place.

        :param xforms: A PatternTransformation class or a sequence.
        :param options: An optional dictionary (or sequence of dictionaries)
                        to modify transformation parameters.
        :param validate: If True, validates after all transformations.
        :param validate_all: If True, validates after every transformation.
        :param permissive: If True, operates in permissive mode.
        :param states: If not None, specifies a subset of states to
                       apply transformations on.
        :param print_report: Whether to show debug prints or not (None if
                             the DaCe config option 'debugprint' should
                             apply)
        :return: Number of transformations applied.

        Examples::

                  # Applies MapTiling, then MapFusionVertical, followed by
                  # GPUTransformSDFG, specifying parameters only for the
                  # first transformation.
                  sdfg.apply_transformations(
                    [MapTiling, MapFusionVertical, GPUTransformSDFG],
                    options=[{'tile_size': 16}, {}, {}])
        """
        from dace.transformation.passes.pattern_matching import PatternMatchAndApply  # Avoid import loops

        xforms = self._initialize_transformations_from_type(xforms, options)

        pazz = PatternMatchAndApply(
            xforms,
            permissive=permissive,
            validate=validate,
            validate_all=validate_all,
            states=states,
            print_report=print_report,
        )
        results = pazz.apply_pass(self, {})

        # Return number of transformations applied
        if results is None:
            return 0
        return sum(len(v) for v in results.values())

    def apply_transformations_repeated(
        self,
        xforms: type | list[type],
        options: dict[str, Any] | list[dict[str, Any]] | None = None,
        validate: bool = True,
        validate_all: bool = False,
        permissive: bool = False,
        states: list[Any] | None = None,
        print_report: bool | None = None,
        order_by_transformation: bool = False,
        progress: bool | None = None,
    ) -> int:
        """This function repeatedly applies a transformation or a set of
        (unique) transformations until none can be found. Operates in-place.

        :param xforms: A PatternTransformation class or a set thereof.
        :param options: An optional dictionary (or sequence of dictionaries)
                        to modify transformation parameters.
        :param validate: If True, validates after all transformations.
        :param validate_all: If True, validates after every transformation.
        :param permissive: If True, operates in permissive mode.
        :param states: If not None, specifies a subset of states to
                       apply transformations on.
        :param print_report: Whether to show debug prints or not (None if
                             the DaCe config option 'debugprint' should
                             apply).
        :param order_by_transformation: Try to apply transformations ordered
                                        by class rather than SDFG.
        :param progress: If True, prints every intermediate transformation
                         applied. If False, never prints anything. If None
                         (default), prints only after 5 seconds of
                         transformations.
        :return: Number of transformations applied.

        Examples::

                # Applies InlineSDFG until no more subgraphs can be inlined
                sdfg.apply_transformations_repeated(InlineSDFG)
        """
        from dace.transformation.passes.pattern_matching import PatternMatchAndApplyRepeated

        xforms = self._initialize_transformations_from_type(xforms, options)

        pazz = PatternMatchAndApplyRepeated(
            xforms, permissive, validate, validate_all, states, print_report, progress, order_by_transformation
        )
        results = pazz.apply_pass(self, {})

        # Return number of transformations applied
        if results is None:
            return 0
        return sum(len(v) for v in results.values())

    def apply_transformations_once_everywhere(
        self,
        xforms: type | list[type],
        options: dict[str, Any] | list[dict[str, Any]] | None = None,
        validate: bool = True,
        validate_all: bool = False,
        permissive: bool = False,
        states: list[Any] | None = None,
        print_report: bool | None = None,
        order_by_transformation: bool = False,
        progress: bool | None = None,
    ) -> int:
        """
        This function applies a transformation or a set of (unique) transformations
        until throughout the entire SDFG once. Operates in-place.

        :param xforms: A PatternTransformation class or a set thereof.
        :param options: An optional dictionary (or sequence of dictionaries)
                        to modify transformation parameters.
        :param validate: If True, validates after all transformations.
        :param validate_all: If True, validates after every transformation.
        :param permissive: If True, operates in permissive mode.
        :param states: If not None, specifies a subset of states to
                        apply transformations on.
        :param print_report: Whether to show debug prints or not (None if
                                the DaCe config option 'debugprint' should
                                apply).
        :param order_by_transformation: Try to apply transformations ordered
                                        by class rather than SDFG.
        :param progress: If True, prints every intermediate transformation
                            applied. If False, never prints anything. If None
                            (default), prints only after 5 seconds of
                            transformations.
        :return: Number of transformations applied.

        Examples::

                # Tiles all maps once
                sdfg.apply_transformations_once_everywhere(MapTiling, options=dict(tile_size=16))
        """
        from dace.transformation.passes.pattern_matching import PatternApplyOnceEverywhere

        xforms = self._initialize_transformations_from_type(xforms, options)

        pazz = PatternApplyOnceEverywhere(
            xforms, permissive, validate, validate_all, states, print_report, progress, order_by_transformation
        )
        results = pazz.apply_pass(self, {})

        # Return number of transformations applied
        if results is None:
            return 0
        return sum(len(v) for v in results.values())

    def apply_gpu_transformations(self, states=None, validate=True, validate_all=False, simplify=True, host_maps=None):
        """Folds constant tables with ``fold_constant_tables``, then offloads the SDFG to the accelerator with
        ``OffloadToAccelerator``, inserting the copies that decision implies.

        :param states: unused; kept so a caller passing it keeps working.
        :param validate: validate the SDFG afterwards.
        :param validate_all: as ``validate``.
        :param simplify: simplify afterwards, folding the copy states the offloading inserted.
        :param host_maps: labels or ``MapEntry`` nodes of maps that keep a host schedule, so the maps under them
                          become the kernels. ``None`` names none. A map holding a callback stays on the host
                          whatever this says.
        :return: the containers the offloading left on the device, or None if it placed none.
        :note: This is an in-place operation on the SDFG.
        """
        # Avoiding import loops
        from dace.transformation import pass_pipeline as ppl
        from dace.transformation.passes.offloading.offload_to_accelerator import (
            OffloadToAccelerator,
            fold_constant_tables,
        )
        from dace.transformation.passes.undefined_stores import DropUndefinedStores

        DropUndefinedStores().apply_pass(self, {})  # it would become a kernel of its own
        fold_constant_tables(self, host_maps)
        # The pipeline runs ControlFlowRaising first, which the offloading depends on.
        results = ppl.Pipeline([OffloadToAccelerator(host_maps=host_maps)]).apply_pass(self, {}) or {}
        placed = results.get(OffloadToAccelerator.__name__)
        # ``simplify`` is this method's contract: the offloading leaves the copy states it inserted
        # unfused, so a caller that asked for a simplified graph has to get one.
        if simplify:
            self.simplify()
        if validate or validate_all:
            self.validate()
        return placed

    def expand_library_nodes(self, recursive=True, predicate=None):
        """
        Recursively expand all unexpanded library nodes in the SDFG,
        resulting in a "pure" SDFG that the code generator can handle.

        :param recursive: If True, expands all library nodes recursively,
                          including library nodes that expand to library nodes.
        :param predicate: Optional ``node -> bool``. When given, only library nodes for
                          which it returns True are expanded; the rest are left in place
                          (e.g. an opaque node whose expansion is deferred to a later
                          stage). Nested SDFGs are still descended into either way.
        """

        outermost = self._expansion_symbols is None
        if outermost:
            self._expansion_symbols = {}
        try:
            self._expand_library_nodes(recursive, predicate)
        finally:
            if outermost:
                self._expansion_symbols = None

    def _expand_library_nodes(self, recursive: bool, predicate: Callable[[nd.LibraryNode], bool] | None) -> None:
        states = list(self.states())
        while len(states) > 0:
            state = states.pop()
            expanded_something = False
            # Expand ``expand_before_peers`` nodes first: their expansion inspects neighbouring
            # library nodes and must see them un-expanded (``BackwardPass`` differentiates a
            # ``Reduce`` via its registered backward rule, but only while it is still a library
            # node -- once expanded it is an opaque C++ tasklet that autodiff cannot reverse).
            # ``state.nodes()`` is otherwise in arbitrary graph order, so this was a coin flip.
            for node in sorted(
                state.nodes(),  # sorted() also gives us the required copy
                key=lambda n: not (isinstance(n, nd.LibraryNode) and n.expand_before_peers),
            ):
                if isinstance(node, nd.NestedSDFG):
                    node.sdfg.expand_library_nodes(recursive=recursive, predicate=predicate)  # Call recursively
                elif isinstance(node, nd.LibraryNode):
                    if predicate is not None and not predicate(node):
                        continue
                    impl_name = node.expand(state)
                    if Config.get_bool("debugprint"):
                        print(f'Automatically expanded library node "{str(node)}" with implementation "{impl_name}".')
                    # We made a copy of the original list of nodes, so we keep
                    # iterating even though this list has now changed
                    if recursive:
                        expanded_something = True
            if expanded_something:
                states.append(state)  # Nodes have changed. Check state again

    def generate_code(self):
        """Generates code from this SDFG and returns it.

        :return: A list of `CodeObject` objects containing the generated
                  code of different files and languages.
        """

        # Import loop "fix"
        from dace.codegen import codegen

        ################################
        # DaCe Code Generation Process #
        sdfg = copy.deepcopy(self)

        # Fill in scope entry/exit connectors
        sdfg.fill_scope_connectors()

        # Generate code for the program by traversing the SDFG state by state
        program_code = codegen.generate_code(sdfg)

        return program_code

    def make_array_memlet(self, array: str):
        """Convenience method to generate a Memlet that transfers a full array.

        :param array: the name of the array
        :return: a Memlet that fully transfers array
        """
        return dace.Memlet.from_array(array, self.data(array))

    def recheck_using_explicit_control_flow(self) -> bool:
        found_explicit_cf_block = False
        for node, graph in self.root_sdfg.all_nodes_recursive():
            if isinstance(graph, ControlFlowRegion) and not isinstance(graph, SDFG):
                found_explicit_cf_block = True
                break
            if isinstance(node, ControlFlowBlock) and not isinstance(node, SDFGState):
                found_explicit_cf_block = True
                break
        self.root_sdfg.using_explicit_control_flow = found_explicit_cf_block
        return found_explicit_cf_block
