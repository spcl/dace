# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contains classes implementing the different types of nodes of the stateful
dataflow multigraph representation."""

import ast
import collections.abc
import contextlib
import contextvars
import dataclasses
import itertools
import pydoc
import warnings
from collections.abc import Iterable, KeysView, Mapping
from copy import deepcopy as dcpy
from typing import TYPE_CHECKING, Any, Optional, Union

import sympy as sp

import dace
import dace.serialize
from dace import dtypes
from dace import subsets as sbs
from dace.config import Config
from dace.frontend.python.astutils import rname
from dace.properties import (
    CodeBlock,
    CodeProperty,
    DataProperty,
    DebugInfoProperty,
    DictProperty,
    EnumProperty,
    LibraryImplementationProperty,
    ListProperty,
    Property,
    RangeProperty,
    SDFGReferenceProperty,
    SetProperty,
    SymbolicProperty,
    indirect_properties,
    make_properties,
)
from dace.sdfg import graph
from dace.sdfg import tasklet_validation as tval
from dace.sdfg.symbol_repo import holds_integer, is_integer_type, is_narrower
from dace.sdfg.type_inference import infer_expr_type, infer_iteration_symbol_type, infer_types
from dace.symbolic import issymbolic, pystr_to_symbolic

#: Reserved implementation of every library node, including ones defined outside DaCe: a tasklet
#: written by a language model (see :mod:`dace.libraries.ai`). Not stored in ``implementations``.
AI_IMPLEMENTATION_NAME = "ai"

# -----------------------------------------------------------------------------


def _constant_types(sdfg) -> dict[str, dtypes.typeclass]:
    """
    Returns the types of the scalar compile-time constants visible in an SDFG, e.g., specialized symbols. A range
    bound that names one then takes its declared type, rather than the type its symbol instance carries (which is the
    default type for an expression rebuilt from a string, e.g., after deserialization). They take precedence over
    the symbols defined at a node, which also report such instances, e.g., from the shapes of data descriptors.

    :param sdfg: The SDFG, or None.
    :return: A dictionary mapping constant names to their types; the innermost SDFG's constants take precedence.
    """
    result = {}
    while sdfg is not None:
        for name, (desc, _) in sdfg.constants_prop.items():
            if isinstance(desc, dace.data.Scalar) and name not in result:
                result[name] = desc.dtype
        sdfg = sdfg.parent_sdfg
    return result


_nested_used_symbols_memo: contextvars.ContextVar[dict["dace.SDFG", set[str]] | None] = contextvars.ContextVar(
    "nested_used_symbols_memo", default=None
)


@contextlib.contextmanager
def memoize_nested_used_symbols():
    """
    Within this context, ``NestedSDFG.used_symbols(all_symbols=False)`` computes the used symbols of each nested SDFG
    at most once, rather than on every query of an enclosing SDFG.

    :return: A context manager yielding the memo, which maps nested SDFGs to their used symbols (and may be seeded).
    :note: Only valid if no nested SDFG is modified after its used symbols are first queried in the context.
    """
    memo = _nested_used_symbols_memo.get()
    if memo is not None:
        yield memo
        return
    memo = {}
    token = _nested_used_symbols_memo.set(memo)
    try:
        yield memo
    finally:
        _nested_used_symbols_memo.reset(token)


@make_properties
class Node:
    """Base node class."""

    in_connectors = DictProperty(
        key_type=str, value_type=dtypes.typeclass, category="General", desc="A set of input connectors for this node."
    )
    out_connectors = DictProperty(
        key_type=str, value_type=dtypes.typeclass, category="General", desc="A set of output connectors for this node."
    )
    guid = Property(dtype=str, allow_none=False, category="(Debug)")
    gpu_stream_id = Property(
        dtype=int,
        default=None,
        allow_none=True,
        category="Scheduling",
        desc="GPU stream this node is scheduled on: a kernel entry, copy, library node or runtime-call tasklet, "
        "and under the per-component strategy every node of a GPU component. None when on no stream.",
        serialize_if=lambda node: node.gpu_stream_id is not None,
    )
    specialization_hint = Property(
        dtype=str,
        default=None,
        allow_none=True,
        category="Analysis",
        desc="A note about how this node got its shape, recorded where "
        "it applies. Two kinds: a device specialization a canonicalizing "
        "pass considered and did not take (canonicalization picks the "
        "most parallel form; the hint says what a target-specific pass "
        "could trade it for and on which device the trade pays), and the "
        "kind of loop a scope is -- parallel, sequential with a proven "
        "carried dependence, or neither proven (AnnotateLoopKinds). "
        "Rendered as a comment by the standalone (CPF) rendering and "
        "ignored everywhere else. Never a directive: nothing in the "
        "pipeline dispatches on it. None when nothing was recorded.",
    )

    if TYPE_CHECKING:
        # Type-only: every concrete node class defines a ``label``; the base does not.
        @property
        def label(self) -> str: ...

    def __init__(self, in_connectors=None, out_connectors=None):
        # Convert connectors to typed connectors with autodetect type. A plain set is sorted: its iteration order
        # follows PYTHONHASHSEED, and the connector order reaches the generated code.
        if isinstance(in_connectors, (set, frozenset)):
            in_connectors = sorted(in_connectors)
        if isinstance(out_connectors, (set, frozenset)):
            out_connectors = sorted(out_connectors)
        if isinstance(in_connectors, (collections.abc.Set, list, KeysView)):
            in_connectors = dict.fromkeys(in_connectors)
        if isinstance(out_connectors, (collections.abc.Set, list, KeysView)):
            out_connectors = dict.fromkeys(out_connectors)

        self.in_connectors = in_connectors or {}
        self.out_connectors = out_connectors or {}

        self.guid = graph.generate_element_id(self)

    def __str__(self):
        if hasattr(self, "label"):
            return self.label
        else:
            return type(self).__name__

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            if k == "guid":  # Skip ID
                continue
            setattr(result, k, dcpy(v, memo))
        return result

    def validate(self, sdfg, state):
        pass

    def to_json(self, parent):
        labelstr = str(self)
        typestr = getattr(self, "__jsontype__", str(type(self).__name__))

        try:
            scope_entry_node = parent.entry_node(self)
        except (RuntimeError, ValueError, StopIteration):
            scope_entry_node = None

        if scope_entry_node is not None:
            try:
                ens = parent.exit_node(parent.entry_node(self))
                scope_exit_node = str(parent.node_id(ens))
                scope_entry_node = str(parent.node_id(scope_entry_node))
            except (RuntimeError, ValueError, StopIteration):
                scope_entry_node = scope_exit_node = None
        else:
            scope_entry_node = None
            scope_exit_node = None

        # The scope exit of an entry node is the matching exit node
        if isinstance(self, EntryNode):
            try:
                scope_exit_node = str(parent.node_id(parent.exit_node(self)))
            except (RuntimeError, ValueError, StopIteration):
                scope_exit_node = None

        retdict = {
            "type": typestr,
            "label": labelstr,
            "attributes": dace.serialize.all_properties_to_json(self),
            "id": parent.node_id(self),
            "scope_entry": scope_entry_node,
            "scope_exit": scope_exit_node,
        }
        return retdict

    def __repr__(self):
        return type(self).__name__ + " (" + self.__str__() + ")"

    def add_in_connector(self, connector_name: str, dtype: Any = None, force: bool = False):
        """Adds a new input connector to the node. The operation will fail if
        a connector (either input or output) with the same name already
        exists in the node.

        :param connector_name: The name of the new connector.
        :param dtype: The type of the connector, or None for auto-detect.
        :param force: Add connector even if input or output connector of that name already exists.
        :return: True if the operation is successful, otherwise False.
        """

        if not force and (connector_name in self.in_connectors or connector_name in self.out_connectors):
            return False
        if not isinstance(dtype, dace.typeclass):
            dtype = dace.typeclass(dtype)
        self.in_connectors[connector_name] = dtype
        return True

    def add_out_connector(
        self,
        connector_name: str,
        dtype: Any = None,
        force: bool = False,
    ) -> bool:
        """Adds a new output connector to the node. The operation will fail if
        a connector (either input or output) with the same name already
        exists in the node.

        :param connector_name: The name of the new connector.
        :param dtype: The type of the connector, or None for auto-detect.
        :param force: Add connector even if input or output connector of that name already exists.
        :return: True if the operation is successful, otherwise False.
        """

        if not force and (connector_name in self.in_connectors or connector_name in self.out_connectors):
            return False
        if not isinstance(dtype, dace.typeclass):
            dtype = dace.typeclass(dtype)
        self.out_connectors[connector_name] = dtype
        return True

    def _add_scope_connectors(
        self,
        connector_name: str,
        dtype: dtypes.typeclass | None = None,
        force: bool = False,
    ) -> None:
        """Adds input and output connector names to `self` in one step.

        The function will add an input connector with name `'IN_' + connector_name`
        and an output connector with name `'OUT_' + connector_name`.
        The function is a shorthand for calling `add_in_connector()` and `add_out_connector()`.

        :param connector_name: The base name of the new connectors.
        :param dtype: The type of the connectors, or `None` for auto-detect.
        :param force: Add connector even if input or output connector of that name already exists.
        :return: True if the operation is successful, otherwise False.
        """
        in_connector_name = "IN_" + connector_name
        out_connector_name = "OUT_" + connector_name
        if not force:
            if in_connector_name in self.in_connectors or in_connector_name in self.out_connectors:
                return False
            if out_connector_name in self.in_connectors or out_connector_name in self.out_connectors:
                return False
        # We force unconditionally because we have performed the tests above.
        self.add_in_connector(
            connector_name=in_connector_name,
            dtype=dtype,
            force=True,
        )
        self.add_out_connector(
            connector_name=out_connector_name,
            dtype=dtype,
            force=True,
        )
        return True

    def remove_in_connector(self, connector_name: str):
        """Removes an input connector from the node.

        :param connector_name: The name of the connector to remove.
        :return: True if the operation was successful.
        """
        if not connector_name:
            warnings.warn(
                f"Tried to remove `{connector_name}` from the in-connectors of node {str(self)}", stacklevel=1
            )
            return False

        if connector_name not in self.in_connectors:
            return False

        connectors = self.in_connectors
        del connectors[connector_name]
        self.in_connectors = connectors
        return True

    def remove_out_connector(self, connector_name: str):
        """Removes an output connector from the node.

        :param connector_name: The name of the connector to remove.
        :return: True if the operation was successful.
        """
        if not connector_name:
            warnings.warn(
                f"Tried to remove `{connector_name}` from the out-connectors of node {str(self)}", stacklevel=1
            )
            return False

        if connector_name not in self.out_connectors:
            return False

        connectors = self.out_connectors
        del connectors[connector_name]
        self.out_connectors = connectors
        return True

    def _next_connector_int(self) -> int:
        """Returns the next unused connector ID (as an integer). Used for
        filling connectors when adding edges to scopes."""
        next_number = 1
        for conn in itertools.chain(self.in_connectors, self.out_connectors):
            if conn.startswith("IN_"):
                cconn = conn[3:]
            elif conn.startswith("OUT_"):
                cconn = conn[4:]
            else:
                continue
            try:
                curconn = int(cconn)
                if curconn >= next_number:
                    next_number = curconn + 1
            except (TypeError, ValueError):  # not integral
                continue
        return next_number

    def next_connector(self, try_name: str = None) -> str:
        """
        Returns the next unused connector ID (as a string). Used for
        filling connectors when adding edges to scopes.

        :param try_name: First try the connector with this name. If already
                         exists, use the next integer connector.
        """
        if try_name and "IN_" + try_name not in self.in_connectors and "OUT_" + try_name not in self.out_connectors:
            return try_name

        return str(self._next_connector_int())

    def last_connector(self) -> str:
        """Returns the last used connector ID (as a string). Used for
        filling connectors when adding edges to scopes."""
        return str(self._next_connector_int() - 1)

    @property
    def free_symbols(self) -> set[str]:
        """Returns a set of symbols used in this node's properties."""
        return set()

    def new_symbols(self, sdfg, state, symbols) -> dict[str, dtypes.typeclass]:
        """Returns a mapping between symbols defined by this node (e.g., for
        scope entries) to their type."""
        return {}

    def new_symbol_names(self, sdfg, state) -> set[str]:
        """Returns the names of the symbols defined by this node, i.e., the keys of ``new_symbols``,
        without inferring their types."""
        return set(self.new_symbols(sdfg, state, {}).keys())

    def infer_connector_types(self, sdfg, state):
        """
        Infers and fills remaining connectors (i.e., set to None) with their
        types.
        """
        pass


# ------------------------------------------------------------------------------


@make_properties
class AccessNode(Node):
    """A node that accesses data in the SDFG. Denoted by a circular shape."""

    setzero = Property(dtype=bool, category="Memory", desc="Initialize to zero", default=False)
    debuginfo = DebugInfoProperty(allow_none=True, category="Frontend")
    data = DataProperty(category="General", desc="Data (array, stream, scalar) to access")

    instrument = EnumProperty(
        dtype=dtypes.DataInstrumentationType,
        category="Instrumentation",
        desc="Instrument data contents at this access",
        default=dtypes.DataInstrumentationType.No_Instrumentation,
    )
    instrument_condition = CodeProperty(
        category="Instrumentation",
        desc="Condition under which to trigger the instrumentation",
        default=CodeBlock("1", language=dtypes.Language.CPP),
    )

    def __init__(self, data, debuginfo=None):
        super().__init__()

        # Properties
        self.debuginfo = debuginfo
        if not isinstance(data, str):
            raise TypeError("Data for AccessNode must be a string")
        self.data = data

    @staticmethod
    def from_json(json_obj, context=None):
        ret = AccessNode("Nodata")
        dace.serialize.set_properties_from_json(ret, json_obj, context=context)
        return ret

    def __deepcopy__(self, memo):
        node = object.__new__(AccessNode)
        node._data = self._data
        node._setzero = self._setzero
        node._instrument = self._instrument
        node._instrument_condition = dcpy(self._instrument_condition, memo=memo)
        node._in_connectors = dcpy(self._in_connectors, memo=memo)
        node._out_connectors = dcpy(self._out_connectors, memo=memo)
        node._debuginfo = dcpy(self._debuginfo, memo=memo)
        node._gpu_stream_id = self._gpu_stream_id

        node._guid = graph.generate_element_id(node)

        # The assignments above are a hot-path shortcut over the base class's copy of __dict__, and
        # a shortcut that lists fields by hand goes stale: a Property added to Node later is not
        # copied, and reading it on the copy raises AttributeError instead of returning its default
        # -- which is how ``specialization_hint`` disappeared from every deepcopied AccessNode.
        # Backfill whatever the enumeration missed so the next Property cannot repeat it.
        copied = vars(node)
        for name in type(self).__properties__:
            field = f"_{name}"
            if field not in copied:
                copied[field] = dcpy(vars(self).get(field), memo=memo)

        return node

    @property
    def label(self):
        return self.data

    @property
    def root_data(self):
        return self.data.split(".")[0]

    def __label__(self, sdfg, state):
        return self.data

    def desc(self, sdfg: Union["dace.sdfg.SDFG", "dace.sdfg.SDFGState", "dace.sdfg.ScopeSubgraphView"]):
        if isinstance(sdfg, (dace.sdfg.SDFGState, dace.sdfg.ScopeSubgraphView)):
            sdfg = sdfg.parent
        return sdfg.arrays[self.data]

    def root_desc(self, sdfg):
        from dace.sdfg import ScopeSubgraphView, SDFGState

        if isinstance(sdfg, (SDFGState, ScopeSubgraphView)):
            sdfg = sdfg.parent
        return sdfg.arrays[self.data.split(".")[0]]

    def validate(self, sdfg, state):
        if self.data not in sdfg.arrays:
            raise KeyError(f'Array "{self.data}" not found in SDFG')

    def has_writes(self, state):
        for e in state.in_edges(self):
            if not e.data.is_empty():
                return True
        return False

    def has_reads(self, state):
        for e in state.out_edges(self):
            if not e.data.is_empty():
                return True
        return False


# ------------------------------------------------------------------------------


@make_properties
class CodeNode(Node):
    """A node that contains runnable code with acyclic external data
    dependencies. May either be a tasklet or a nested SDFG, and
    denoted by an octagonal shape."""

    label = Property(dtype=str, category="General", desc="Name of the CodeNode")
    location = DictProperty(
        key_type=str,
        value_type=str,
        category="Scheduling",
        desc="Full storage location identifier (e.g., rank, GPU ID). Values are always stored and "
        'serialized as strings, which may encode a constant (e.g., "0"), a symbolic expression '
        '(e.g., "N - 1"), or a range in subset notation (e.g., "0:N"); consumers parse them.',
    )
    environments = SetProperty(
        str,
        category="Code Generation",
        desc="Environments required by CMake to build and run this code node.",
        default=set(),
    )

    def __init__(self, label="", location=None, inputs=None, outputs=None):
        super().__init__(inputs or set(), outputs or set())
        # Properties
        self.label = label
        self.location = location if location is not None else {}

    @property
    def free_symbols(self) -> set[str]:
        return set().union(*[v.free_symbols for v in self.location.values()])

    def has_side_effects(self, sdfg) -> bool:
        """True if running this node may do more than write its outputs."""
        return False


@make_properties
class Tasklet(CodeNode):
    """A node that contains a tasklet: a functional computation procedure
    that can only access external data specified using connectors.

    Tasklets may be implemented in Python, C++, or any supported
    language by the code generator.
    """

    code = CodeProperty(category="Semantics", desc="Tasklet code", default=CodeBlock(""))
    state_fields = ListProperty(
        element_type=str, category="Code Generation", desc="Fields that are added to the global state"
    )
    code_global = CodeProperty(
        category="Code Generation",
        desc="Global scope code needed for tasklet execution",
        default=CodeBlock("", dtypes.Language.CPP),
    )
    code_init = CodeProperty(
        category="Code Generation",
        desc="Extra code that is called on DaCe runtime initialization",
        default=CodeBlock("", dtypes.Language.CPP),
    )
    code_exit = CodeProperty(
        category="Code Generation",
        desc="Extra code that is called on DaCe runtime cleanup",
        default=CodeBlock("", dtypes.Language.CPP),
    )
    debuginfo = DebugInfoProperty(allow_none=True, category="Frontend")

    instrument = EnumProperty(
        dtype=dtypes.InstrumentationType,
        category="Instrumentation",
        desc="Measure execution statistics with given method",
        default=dtypes.InstrumentationType.No_Instrumentation,
    )
    side_effects = Property(
        dtype=bool,
        allow_none=True,
        default=None,
        category="Semantics",
        desc="If True, this tasklet calls a function that may have "
        "additional side effects on the system state (e.g., callback). "
        "Defaults to None, which lets the framework make assumptions based on "
        "the tasklet contents",
    )
    ignored_symbols = SetProperty(
        element_type=str,
        category="Semantics",
        desc="A set of symbols to ignore when computing "
        "the symbols used by this tasklet. Used to skip certain symbols in non-Python "
        "tasklets, where only string analysis is possible; and to skip globals in Python "
        "tasklets that should not be given as parameters to the SDFG.",
    )

    def __init__(
        self,
        label,
        inputs=None,
        outputs=None,
        code="",
        language=dtypes.Language.Python,
        state_fields=None,
        code_global="",
        code_init="",
        code_exit="",
        location=None,
        side_effects=None,
        ignored_symbols=None,
        debuginfo=None,
    ):
        super().__init__(label, location, inputs, outputs)

        self.code = CodeBlock(code, language)

        self.state_fields = state_fields or []
        self.code_global = CodeBlock(code_global, dtypes.Language.CPP)
        self.code_init = CodeBlock(code_init, dtypes.Language.CPP)
        self.code_exit = CodeBlock(code_exit, dtypes.Language.CPP)
        self.side_effects = side_effects
        self.ignored_symbols = ignored_symbols or set()
        self.debuginfo = debuginfo

    @property
    def language(self):
        return self.code.language

    @staticmethod
    def from_json(json_obj, context=None):
        ret = Tasklet("dummylabel")
        dace.serialize.set_properties_from_json(ret, json_obj, context=context)
        return ret

    @property
    def name(self):
        return self._label

    def validate(self, sdfg: "dace.sdfg.SDFG", state: "dace.sdfg.SDFGState"):
        if not dtypes.validate_name(self.label):
            raise NameError(f'Invalid tasklet name "{self.label}"')
        for in_conn in self.in_connectors:
            if not dtypes.validate_name(in_conn):
                raise NameError(f'Invalid input connector "{in_conn}"')
        for out_conn in self.out_connectors:
            if not dtypes.validate_name(out_conn):
                raise NameError(f'Invalid output connector "{out_conn}"')
        if self.language == dtypes.Language.Python and self.code.code:
            validator = tval.ConnectorDimensionalityValidator(
                {e.dst_conn: e.data for e in state.in_edges(self)},
                {e.src_conn: e.data for e in state.out_edges(self)},
                sdfg,
            )
            for stmt in self.code.code:
                validator.visit(stmt)

    @property
    def free_symbols(self) -> set[str]:
        symbols_to_ignore = self.in_connectors.keys() | self.out_connectors.keys()
        symbols_to_ignore |= self.ignored_symbols

        return self.code.get_free_symbols(symbols_to_ignore)

    def as_assignment(self) -> tuple[str, ast.expr] | None:
        """
        Returns the target name and the value of a Python tasklet that consists of a single assignment to a name (e.g.,
        an output connector), such as ``out = a + b``.

        :return: ``(name, value)``, where ``value`` is the expression in the code of this tasklet (not a copy), or
                 ``None`` if the tasklet contains anything else.
        """
        if self.code.language != dtypes.Language.Python or len(self.code.code) != 1:
            return None
        statement = self.code.code[0]
        if (
            not isinstance(statement, ast.Assign)
            or len(statement.targets) != 1
            or not isinstance(statement.targets[0], ast.Name)
        ):
            return None
        return statement.targets[0].id, statement.value

    def has_side_effects(self, sdfg) -> bool:
        """
        Returns True if this tasklet may have other side effects (e.g., calling stateful libraries, communicating).
        """
        # If side effects property is set, takes precedence over node analysis
        if self.side_effects is not None:
            return self.side_effects

        # If side effect property is not defined, find calls within tasklet
        if self.code.language == dace.dtypes.Language.Python and self.code.code:
            for stmt in self.code.code:
                for n in ast.walk(stmt):
                    if isinstance(n, ast.Call):
                        # A method of a computed value (``(a * b).real()``, QE h_psi) names no callback
                        root = n.func
                        while isinstance(root, ast.Attribute):
                            root = root.value
                        if not isinstance(root, ast.Name):
                            continue
                        cname = rname(n.func)
                        # If the function name is a symbol or a Scalar data descriptor, it may be a dace.callback,
                        # which means side effects are possible unless otherwise mentioned
                        if cname in sdfg.symbols or cname in sdfg.arrays:
                            return True
        return False

    def infer_connector_types(self, sdfg, state):
        # If a MLIR tasklet, simply read out the types (it's explicit)
        if self.code.language == dtypes.Language.MLIR:
            # Inline import because mlir.utils depends on pyMLIR which may not be installed
            # Doesn't cause crashes due to missing pyMLIR if a MLIR tasklet is not present
            from dace.codegen.targets.mlir import utils

            mlir_ast = utils.get_ast(self.code.code)
            mlir_is_generic = utils.is_generic(mlir_ast)
            mlir_entry_func = utils.get_entry_func(mlir_ast, mlir_is_generic)

            mlir_result_type = utils.get_entry_result_type(mlir_entry_func, mlir_is_generic)
            mlir_out_name = next(iter(self.out_connectors.keys()))

            if self.out_connectors[mlir_out_name] is None or self.out_connectors[mlir_out_name].ctype == "void":
                self.out_connectors[mlir_out_name] = utils.get_dace_type(mlir_result_type)
            elif self.out_connectors[mlir_out_name] != utils.get_dace_type(mlir_result_type):
                warnings.warn("Type mismatch between MLIR tasklet out connector and MLIR code")

            for mlir_arg in utils.get_entry_args(mlir_entry_func, mlir_is_generic):
                if self.in_connectors[mlir_arg[0]] is None or self.in_connectors[mlir_arg[0]].ctype == "void":
                    self.in_connectors[mlir_arg[0]] = utils.get_dace_type(mlir_arg[1])
                elif self.in_connectors[mlir_arg[0]] != utils.get_dace_type(mlir_arg[1]):
                    warnings.warn("Type mismatch between MLIR tasklet in connector and MLIR code")

            return

        # If a Python tasklet, use type inference to figure out all None output
        # connectors
        if all(cval.type is not None for cval in self.out_connectors.values()):
            return
        if self.code.language != dtypes.Language.Python:
            return

        if any(cval.type is None for cval in self.in_connectors.values()):
            raise TypeError(
                f'Cannot infer output connectors of tasklet "{str(self)}", not all input connectors have types'
            )

        # Get symbols defined at beginning of node, and infer all types in
        # tasklet
        syms = state.symbols_defined_at(self)
        syms.update(self.in_connectors)
        new_syms = infer_types(self.code.code, syms)
        for cname, oconn in self.out_connectors.items():
            if oconn.type is None:
                if cname not in new_syms:
                    raise TypeError(
                        f'Cannot infer type of tasklet {self.label} output "{cname}", please specify manually.'
                    )
                self.out_connectors[cname] = new_syms[cname]

    def __str__(self):
        if not self.label:
            return "--Empty--"
        else:
            return self.label


# ------------------------------------------------------------------------------


@make_properties
class NestedSDFG(CodeNode):
    """An SDFG state node that contains an SDFG of its own, runnable using
    the data dependencies specified using its connectors.

    It is encouraged to use nested SDFGs instead of coarse-grained tasklets
    since they are analyzable with respect to transformations.

    :note: A nested SDFG cannot create recursion (one of its parent SDFGs).
    """

    # NOTE: We cannot use SDFG as the type because of an import loop
    sdfg = SDFGReferenceProperty(category="General", desc="The SDFG", allow_none=True)
    ext_sdfg_path = Property(
        dtype=str,
        default=None,
        allow_none=True,
        category="General",
        desc="Path to a file containing the SDFG for this nested SDFG",
    )
    symbol_mapping = DictProperty(
        key_type=str,
        value_type=sp.Basic,
        category="General",
        desc="Mapping between internal symbols and their values, expressed as symbolic expressions",
    )
    debuginfo = DebugInfoProperty(allow_none=True, category="Frontend")
    is_collapsed = Property(
        dtype=bool, category="General", desc="Show this node/scope/state as collapsed", default=False
    )

    instrument = EnumProperty(
        dtype=dtypes.InstrumentationType,
        category="Instrumentation",
        desc="Measure execution statistics with given method",
        default=dtypes.InstrumentationType.No_Instrumentation,
    )

    no_inline = Property(
        dtype=bool,
        category="General",
        desc="If True, this nested SDFG will not be inlined during simplification",
        default=False,
    )

    unique_name = Property(dtype=str, category="Code Generation", desc="Unique name of the SDFG", default="")

    def __init__(
        self,
        label,
        sdfg: Optional["dace.SDFG"],
        inputs: set[str],
        outputs: set[str],
        symbol_mapping: dict[str, Any] = None,
        location=None,
        debuginfo=None,
        path: str | None = None,
    ):
        super().__init__(label, location, inputs, outputs)

        # Properties
        self.sdfg: dace.SDFG = sdfg
        self.ext_sdfg_path = path
        self.symbol_mapping = symbol_mapping or {}
        self.debuginfo = debuginfo

    def load_external(self, context: Optional["dace.SDFGState"]) -> None:
        if self.sdfg is None and self.ext_sdfg_path is not None:
            self.sdfg = dace.SDFG.from_file(self.ext_sdfg_path)
            self.sdfg.parent_nsdfg_node = self
            self.sdfg.parent = context
            self.sdfg.parent_sdfg = context.sdfg if context else None

            # Integrate nested SDFG into its parent SDFG
            self.integrate_into_parent()
            # Its regions join the parent's list: with ids of their own they name other regions of the parent
            if context is not None and context.parent_graph is not None:
                context.parent_graph.reset_cfg_list()

    def integrate_into_parent(self):
        """
        Integrates a nested SDFG into its parent SDFG, ensuring that all data descriptors that are connected to
        the nested SDFG are shared with the parent SDFG.

        For more information, see ``dace.sdfg.dealias.integrate_nested_sdfg()``.
        """
        if self.sdfg is not None:
            from dace.sdfg import dealias  # Avoid import loop

            dealias.integrate_nested_sdfg(self.sdfg)

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            # Skip GUID.
            if k == "guid":
                continue
            setattr(result, k, dcpy(v, memo))
        if result._sdfg is not None:
            result._sdfg.parent_nsdfg_node = result
        return result

    @staticmethod
    def from_json(json_obj, context=None):
        from dace import SDFG  # Avoid import loop

        # We have to load the SDFG first.
        ret = NestedSDFG("nolabel", SDFG("nosdfg"), {}, {})

        dace.serialize.set_properties_from_json(ret, json_obj, context)

        if ret.sdfg is not None:
            if context and "sdfg_state" in context:
                ret.sdfg.parent = context["sdfg_state"]
            if context and "sdfg" in context:
                ret.sdfg.parent_sdfg = context["sdfg"]
            ret.sdfg.parent_nsdfg_node = ret

            ret.sdfg.update_cfg_list([])

        return ret

    def has_side_effects(self, sdfg) -> bool:
        """True if any nested node has side effects. ``sdfg`` unused: inner ones apply."""
        return any(
            isinstance(node, CodeNode) and not isinstance(node, NestedSDFG) and node.has_side_effects(parent.sdfg)
            for node, parent in self.sdfg.all_nodes_recursive()
        )

    def used_symbols(self, all_symbols: bool) -> set[str]:
        free_syms = set().union(*(map(str, pystr_to_symbolic(v).free_symbols) for v in self.location.values()))

        keys_to_use = set(self.symbol_mapping.keys())

        # Filter out unused internal symbols from symbol mapping
        if not all_symbols:
            memo = _nested_used_symbols_memo.get()
            if memo is None:
                internally_used_symbols = self.sdfg.used_symbols(all_symbols=False)
            else:
                if self.sdfg not in memo:
                    memo[self.sdfg] = self.sdfg.used_symbols(all_symbols=False)
                internally_used_symbols = memo[self.sdfg]
            keys_to_use &= internally_used_symbols

        # Translate the internal symbols back to their external counterparts.
        free_syms |= set().union(
            *(map(str, pystr_to_symbolic(v).free_symbols) for k, v in self.symbol_mapping.items() if k in keys_to_use)
        )

        return free_syms

    @property
    def free_symbols(self) -> set[str]:
        return self.used_symbols(all_symbols=True)

    def symbols_to_map(self) -> set[str]:
        """The symbols of the nested SDFG that need a value from the symbol mapping. More than the arguments of the
        generated code (``used_symbols(all_symbols=False)``): a library node reads the shape of a view and the end of a
        memlet when it expands, and a connector's descriptor is compared in the caller's symbols."""
        named = set().union(*(state.used_symbols(all_symbols=True) for state in self.sdfg.states()))
        symbols = self.sdfg.used_symbols(all_symbols=False) | (named & self.sdfg.free_symbols)
        for conn in self.in_connectors.keys() | self.out_connectors.keys():
            if conn in self.sdfg.arrays:
                symbols |= {str(sym) for sym in self.sdfg.arrays[conn].free_symbols}
        # A declared symbol a constant pins (``specialize``) is still the parent's symbol (``add_nested_sdfg``)
        symbols |= self.sdfg.symbols.keys() & self.sdfg.constants_prop.keys()
        return symbols - self.sdfg.arrays.keys()

    def infer_connector_types(self, sdfg, state):
        # Avoid import loop
        from dace.sdfg.infer_types import infer_aliasing, infer_connector_types

        # Propagate aliasing information into SDFG
        infer_aliasing(self, sdfg, state)

        # Infer internal connector types
        infer_connector_types(self.sdfg)

    def __str__(self):
        if not self.label:
            return "SDFG"
        else:
            return self.label

    def validate(self, sdfg: "dace.SDFG", state: "dace.SDFGState", references: set[int] | None = None, **context: bool):
        if not dtypes.validate_name(self.label):
            raise NameError(f'Invalid nested SDFG name "{self.label}"')
        for in_conn in self.in_connectors:
            if not dtypes.validate_name(in_conn):
                raise NameError(f'Invalid input connector "{in_conn}"')
        for out_conn in self.out_connectors:
            if not dtypes.validate_name(out_conn):
                raise NameError(f'Invalid output connector "{out_conn}"')
        if self.sdfg:
            if self.sdfg.parent_nsdfg_node is not self:
                raise ValueError("Parent nested SDFG node not properly set")
            if self.sdfg.parent is not state:
                raise ValueError("Parent state not properly set for nested SDFG node")
            if self.sdfg.parent_sdfg is not sdfg:
                raise ValueError("Parent SDFG not properly set for nested SDFG node")

            connectors = self.in_connectors.keys() | self.out_connectors.keys()
            # Connector descriptors are compared as if written in the parent's symbols (see ``Data.is_equivalent``)
            replacements = dace.symbolic.symbol_replacements(self.symbol_mapping)
            for conn in sorted(connectors):
                if conn in self.sdfg.symbols:
                    raise ValueError(
                        f'Connector "{conn}" was given, but it refers to a symbol, which is not allowed. '
                        'To pass symbols use "symbol_mapping".'
                    )
                if conn not in self.sdfg.arrays:
                    raise NameError(
                        f'Connector "{conn}" was given but is not a registered data descriptor in the nested SDFG. '
                        "Example: parameter passed to a function without a matching array within it."
                    )

                # The internal data descriptor is written in the nested SDFG's symbols. Without a symbol of the
                # nested SDFG for every name it uses, it cannot be compared with the external one.
                inner_desc = self.sdfg.arrays[conn]
                desc_symbols = {str(s) for s in inner_desc.free_symbols}
                undeclared = sorted(desc_symbols - self.sdfg.symbols.keys())
                if undeclared:
                    raise ValueError(
                        f'Connector "{conn}" has a data descriptor ({inner_desc}) that uses symbols '
                        f"{undeclared}, which are not symbols of the nested SDFG. Add them to the nested "
                        "SDFG and to the symbol mapping."
                    )
                unmapped = sorted(desc_symbols - self.symbol_mapping.keys())
                if unmapped:
                    raise ValueError(
                        f'Connector "{conn}" has a data descriptor ({inner_desc}) that uses symbols '
                        f"{unmapped}, which are not in the symbol mapping of the nested SDFG node."
                    )

                # Verify that the internal data descriptor, restated in the symbols of the parent SDFG, is equivalent
                # to the external data descriptor connected to the connector.
                edge = next(iter(state.edges_by_connector(self, conn)))
                if not inner_desc.is_equivalent(sdfg.arrays[edge.data.data], symbol_mapping=replacements):
                    from dace.transformation.passes.cast_nested_sdfg_arguments import (
                        dtype_only_mismatch,  # Avoid import loop
                    )

                    hint = "If a reinterpretation or a subset is needed, use a view."
                    if dtype_only_mismatch(inner_desc, sdfg.arrays[edge.data.data], self.symbol_mapping):
                        hint = (
                            "CastNestedSDFGArguments runs automatically when the call is integrated and before "
                            "codegen; it could not rewrite this edge (e.g., a WCR memlet or an unsupported "
                            "descriptor)."
                        )
                    raise ValueError(
                        f'Connector "{conn}" was given but the internal data descriptor ({self.sdfg.arrays[conn]}) '
                        f'is not equivalent to the data descriptor connected to it ("{edge.data.data}", '
                        f"{sdfg.arrays[edge.data.data]}). {hint}"
                    )

            for dname, desc in self.sdfg.arrays.items():
                if not desc.transient and dname not in connectors:
                    raise NameError(f'Data descriptor "{dname}" not found in nested SDFG connectors')
                if dname in connectors and desc.transient:
                    raise NameError(f'"{dname}" is a connector but its corresponding array is transient')

        # Validate inout connectors
        from dace.sdfg import utils  # Avoids circular import

        inout_connectors = self.in_connectors.keys() & self.out_connectors.keys()
        for conn in inout_connectors:
            inputs = set()
            outputs = set()
            for edge in state.in_edges_by_connector(self, conn):
                src = utils.get_global_memlet_path_src(sdfg, state, edge)
                if isinstance(src, AccessNode):
                    inputs.add(src.data)
            for edge in state.out_edges_by_connector(self, conn):
                dst = utils.get_global_memlet_path_dst(sdfg, state, edge)
                if isinstance(dst, AccessNode):
                    outputs.add(dst.data)
            if len(inputs - outputs) > 0:
                raise ValueError(
                    f"Inout connector {conn} is connected to different input ({inputs}) and output ({outputs}) arrays"
                )

        # Validate undefined symbols
        if self.sdfg:
            symbols = {k for k in self.sdfg.used_symbols(False) if k not in connectors}
            missing_symbols = [s for s in symbols if s not in self.symbol_mapping]
            if missing_symbols:
                raise ValueError(f"Missing symbols on nested SDFG: {missing_symbols}")
            # A mapped symbol is given its value by the node, but its type by the nested SDFG
            undeclared_symbols = sorted(s for s in symbols if s not in self.sdfg.symbols)
            if undeclared_symbols:
                raise ValueError(f"Symbols {undeclared_symbols} are mapped into the nested SDFG but not declared in it")
            from dace.sdfg.state import SymbolResolver  # Avoid import loop

            resolver = context.get("symbol_resolver") or SymbolResolver()
            self.validate_mapped_types(state, resolver)
            self.validate_premises(state, resolver)

            extra_symbols = self.symbol_mapping.keys() - symbols
            if extra_symbols:
                extra_symbols -= self.symbols_to_map()
            if len(extra_symbols) > 0:
                # TODO: Elevate to an error?
                warnings.warn(f"{self.label} maps to unused symbol(s): {extra_symbols}")

            # Recursively validate nested SDFG
            self.sdfg.validate(references, **context)

    def declare_mapped_symbols(self, outer_types: Mapping[str, dtypes.typeclass]) -> None:
        """Declares the mapped symbols that the nested SDFG does not declare, with the types of their values.

        :param outer_types: The types of the names visible at this node.
        """
        parent = self.sdfg.parent_sdfg
        outer_types = {
            dace.symbolic.NUM_THREADS_SYMBOL: dace.symbolic.NUM_THREADS_TYPE,
            # A symbol may take its value from a scalar
            **({} if parent is None else {name: desc.dtype for name, desc in parent.arrays.items()}),
            **outer_types,
            **({} if parent is None else _constant_types(parent)),
        }
        for name, value in self.symbol_mapping.items():
            if name not in self.sdfg.symbols:
                self.sdfg.add_symbol(name, infer_expr_type(value, outer_types) or dace.symbolic.DEFAULT_SYMBOL_TYPE)

    def validate_mapped_types(self, state: "dace.sdfg.SDFGState", symbols: "dace.sdfg.state.SymbolResolver") -> None:
        """Raises ``ValueError`` if the nested SDFG declares a symbol with a type that does not hold its value."""
        containers = {name: desc.dtype for name, desc in state.sdfg.arrays.items()}
        outer_types = {**containers, **symbols.defined_at(state, self), **_constant_types(state.sdfg)}
        for name, value in self.symbol_mapping.items():
            declared, number = self.sdfg.symbols.get(name), pystr_to_symbolic(value)
            if number.has(dace.symbolic.int_floor, dace.symbolic.CMod):
                floating = sorted(str(s) for s in number.free_symbols if outer_types.get(str(s)) in dtypes.FLOAT_TYPES)
                if floating:
                    raise ValueError(
                        f'The value "{value}" of "{name}" in {self.label} divides the floating-point symbols {floating} '
                        f"as integers. Compute it in a tasklet, or use integer symbols."
                    )
            if number.is_number and (not number.is_Integer or holds_integer(declared, int(number))):
                continue
            needed = infer_iteration_symbol_type(value, symbols=outer_types)
            # An integer type of the same size may not hold a number either: ``-1`` in an unsigned type
            if is_narrower(declared, needed) or (number.is_Integer and is_integer_type(declared)):
                raise ValueError(
                    f'Symbol "{name}" of {self.label} has the type {declared}, but its value "{value}" needs {needed}. '
                    f"Declare it as {needed} in the nested SDFG."
                )

    def provable_value(self, name: str, value: Any) -> sp.Expr | None:
        """The value of a mapped symbol as an expression to reason about, or None if the program may compute another
        number."""
        number = pystr_to_symbolic(value)
        if number.is_Float and self.sdfg.symbols.get(name) in dtypes.FLOAT_TYPES:
            return number
        return dace.symbolic.provable_expression(value)

    def unproven_premises(
        self, state: "dace.sdfg.SDFGState", symbols: "dace.sdfg.state.SymbolResolver"
    ) -> list[tuple["dace.symbolic.Relation", "dace.symbolic.Relation", dace.symbolic.Truth]]:
        """The premises of the nested SDFG that are not provable here: as declared, over the symbols of ``state``, and
        whether they are known to be false. Accepts any premise where no execution reaches the node.

        :raises ValueError: The value of a symbol in a premise is no integer arithmetic.
        """
        premises = self.sdfg.symbol_repo.declared_relations()
        checked = [r for r in premises if dace.symbolic.relation_names(r) <= self.symbol_mapping.keys()]
        if not checked:
            return []
        facts = symbols.facts_at(state, self)
        if not facts.reachable:
            return []
        unproven = []
        for relation in checked:
            values = {name: self.symbol_mapping[name] for name in sorted(dace.symbolic.relation_names(relation))}
            mapped = {name: self.provable_value(name, value) for name, value in values.items()}
            for name, value in values.items():
                if mapped[name] is None:
                    raise ValueError(
                        f'{self.label} needs {dace.symbolic.relation_text(relation)}, but the value "{value}" of '
                        f'"{name}" proves nothing: only integer arithmetic without "/" does. Write an integer division '
                        f'as "//", or assign the value to a symbol and declare the premise on that symbol.'
                    )
            outer = relation.replaced(mapped)
            truth = dace.symbolic.ask(outer, facts)
            if truth is not dace.symbolic.Truth.TRUE:
                unproven.append((relation, outer, truth))
        return unproven

    def validate_premises(self, state: "dace.sdfg.SDFGState", symbols: "dace.sdfg.state.SymbolResolver") -> None:
        """Raises ``ValueError`` if a premise of the nested SDFG is not provable here."""
        for _, outer, _ in self.unproven_premises(state, symbols):
            text = dace.symbolic.relation_text(outer)
            examples = [
                f'dace.symbol("{name}", {predicate.name.lower()}=True)'
                for name in dace.symbolic.relation_names(outer)
                for predicate in dace.symbolic.Predicate
                if dace.symbolic.predicate_relation(predicate, dace.symbolic.symbol(name)) == outer
            ]
            examples.append(f'sdfg.add_symbol_relation("{text}")')
            raise ValueError(
                f"{self.label} needs {text}. Declare it on the caller, for example {' or '.join(examples)}."
            )

    def drop_unproven_premises(self, state: "dace.sdfg.SDFGState", symbols: "dace.sdfg.state.SymbolResolver") -> None:
        """Removes the premises of the nested SDFG that are not provable here, so that nothing relies on them. For an SDFG
        that belongs to this call alone.

        :raises ValueError: A premise is false here.
        """
        for relation, outer, truth in self.unproven_premises(state, symbols):
            if truth is dace.symbolic.Truth.FALSE:
                raise ValueError(
                    f"{self.label} needs {dace.symbolic.relation_text(relation)}, but the caller passes values for which "
                    f"{dace.symbolic.relation_text(outer)} is false."
                )
            warnings.warn(
                f"{self.label} assumes {dace.symbolic.relation_text(relation)}, which its caller cannot prove. This call is "
                "compiled without the assumption"
            )
            self.sdfg.symbol_repo.drop(relation)


# ------------------------------------------------------------------------------


# Scope entry class
class EntryNode(Node):
    """A type of node that opens a scope (e.g., Map or Consume)."""

    def validate(self, sdfg, state):
        self.map.validate(sdfg, state, self)

    def bound_names(self) -> set[str]:
        """The iterators and dynamic inputs of this scope."""
        return {*self.map.params, *(connector for connector in self.in_connectors if not connector.startswith("IN_"))}

    add_scope_connectors = Node._add_scope_connectors


# ------------------------------------------------------------------------------


# Scope exit class
class ExitNode(Node):
    """A type of node that closes a scope (e.g., Map or Consume)."""

    def validate(self, sdfg, state):
        self.map.validate(sdfg, state, self)

    add_scope_connectors = Node._add_scope_connectors


# ------------------------------------------------------------------------------


def dynamic_input_type(
    entry: "EntryNode", sdfg: "dace.sdfg.SDFG", edge: "graph.MultiConnectorEdge"
) -> dtypes.typeclass:
    """The connector or source-data type of a dynamic scope input."""
    connector = entry.in_connectors[edge.dst_conn]
    return connector if connector is not None and connector.type is not None else sdfg.arrays[edge.data.data].dtype


@dace.serialize.serializable
class MapEntry(EntryNode):
    """Node that opens a Map scope.

    :see: Map
    """

    def __init__(self, map: "Map", dynamic_inputs=None):
        super().__init__(dynamic_inputs or set())
        if map is None:
            raise ValueError("Map for MapEntry can not be None.")
        self._map = map

    @staticmethod
    def map_type():
        return Map

    @classmethod
    def from_json(cls, json_obj, context=None):
        m = cls.map_type()("", [], [])
        ret = cls(map=m)

        try:
            # Connection of the scope nodes
            try:
                nid = int(json_obj["scope_exit"])
            except KeyError:
                # Backwards compatibility
                nid = int(json_obj["scope_exits"][0])
            except TypeError:
                nid = None

            if nid is not None:
                exit_node = context["sdfg_state"].node(nid)
                exit_node.map = m
        except graph.NodeNotFoundError:  # Exit node has a higher node ID
            # Connection of the scope nodes handled in MapExit
            pass

        dace.serialize.set_properties_from_json(ret, json_obj, context=context)
        return ret

    @property
    def map(self):
        return self._map

    @map.setter
    def map(self, val: "Map"):
        self._map = val

    def __str__(self):
        return str(self.map)

    @property
    def free_symbols(self) -> set[str]:
        dyn_inputs = {c for c in self.in_connectors if not c.startswith("IN_")}
        return {k for k in self._map.range.free_symbols if k not in dyn_inputs}

    def new_symbols(self, sdfg, state, symbols) -> dict[str, dtypes.typeclass]:
        result = {}
        # Types the dynamic inputs first: the map bounds may read them
        dyn_inputs = {c for c in self.in_connectors if not c.startswith("IN_")}
        for e in state.in_edges(self):
            if e.dst_conn in dyn_inputs:
                result[e.dst_conn] = dynamic_input_type(self, sdfg, e)

        # Add map params
        known = {**symbols, **_constant_types(sdfg), **result}
        for p, rng in zip(self._map.params, self._map.range):
            known[p] = result[p] = infer_iteration_symbol_type(rng[0], rng[1], symbols=known)

        return result

    def new_symbol_names(self, sdfg, state) -> set[str]:
        dyn_inputs = {c for c in self.in_connectors if not c.startswith("IN_")}
        return set(self._map.params) | {e.dst_conn for e in state.in_edges(self) if e.dst_conn in dyn_inputs}

    def used_symbols_within_scope(self, parent_state: "dace.SDFGState", all_symbols: bool = False) -> set[str]:
        """
        Returns a set of symbol names that are used within the Map scope created by this MapEntry

        :param all_symbols: If False, only returns symbols that are needed as arguments (only used in generated code).
        """
        parent_sdfg: dace.SDFG = parent_state.sdfg

        new_symbols = set()
        free_symbols = set()

        # Free symbols from nodes
        for n in parent_state.all_nodes_between(self, parent_state.exit_node(self)):
            if isinstance(n, EntryNode):
                new_symbols |= n.new_symbol_names(parent_sdfg, parent_state)
            elif isinstance(n, AccessNode):
                # Add data descriptor symbols
                free_symbols |= set(map(str, n.desc(parent_sdfg).used_symbols(all_symbols)))
            elif isinstance(n, Tasklet):
                if n.language == dtypes.Language.Python:
                    # Consider callbacks defined as symbols as free
                    for stmt in n.code.code:
                        for astnode in ast.walk(stmt):
                            if (
                                isinstance(astnode, ast.Call)
                                and isinstance(astnode.func, ast.Name)
                                and astnode.func.id in parent_sdfg.symbols
                            ):
                                free_symbols.add(astnode.func.id)
                else:
                    # Find all string tokens and filter them to sdfg.symbols, while ignoring connectors
                    code_symbols = dace.symbolic.symbols_in_code(
                        n.code.as_string,
                        potential_symbols=parent_sdfg.symbols.keys(),
                        symbols_to_ignore=(n.in_connectors.keys() | n.out_connectors.keys() | n.ignored_symbols),
                    )
                    free_symbols |= code_symbols
                    continue
            elif isinstance(n, NestedSDFG):
                free_symbols |= n.used_symbols(all_symbols)

            free_symbols |= n.free_symbols

        # Free symbols from memlets
        for e in parent_state.all_edges(*parent_state.all_nodes_between(self, parent_state.exit_node(self))):
            # If used for code generation, only consider memlet tree leaves
            if not all_symbols and not parent_state.is_leaf_memlet(e):
                continue

            free_symbols |= e.data.used_symbols(all_symbols, e)

        # Do not consider SDFG constants as symbols
        new_symbols.update(set(parent_sdfg.constants.keys()))
        return free_symbols - new_symbols


@dace.serialize.serializable
class MapExit(ExitNode):
    """Node that closes a Map scope.

    :see: Map
    """

    def __init__(self, map: "Map"):
        super().__init__()
        if map is None:
            raise ValueError("Map for MapExit can not be None.")
        self._map = map

    @staticmethod
    def map_type():
        return Map

    @classmethod
    def from_json(cls, json_obj, context=None):
        try:
            # Set map reference to map entry
            entry_node = context["sdfg_state"].node(int(json_obj["scope_entry"]))

            ret = cls(map=entry_node.map)
        except (IndexError, TypeError, graph.NodeNotFoundError):
            # Entry node has a higher ID than exit node
            # Connection of the scope nodes handled in MapEntry
            ret = cls(cls.map_type()("_", [], []))

        dace.serialize.set_properties_from_json(ret, json_obj, context=context)

        return ret

    @property
    def map(self):
        return self._map

    @map.setter
    def map(self, val):
        self._map = val

    @property
    def schedule(self):
        return self._map.schedule

    @schedule.setter
    def schedule(self, val):
        self._map.schedule = val

    @property
    def label(self):
        return self._map.label

    def __str__(self):
        return str(self.map)


@dataclasses.dataclass(frozen=True)
class _DeprecatedScheduleAttribute:
    """A former map property that is now an attribute of some schedules."""

    #: The attribute name, by the name of each schedule that has it.
    attributes: dict[str, str]
    #: The value the former property read as on any other schedule.
    default: Any


#: The former map properties, by name, that are now schedule attributes. They remain on maps (and their entry and exit
#: nodes) as deprecated aliases (see ``_deprecated_schedule_alias``).
_DEPRECATED_SCHEDULE_ATTRIBUTES: dict[str, _DeprecatedScheduleAttribute] = {
    "omp_num_threads": _DeprecatedScheduleAttribute(
        {"CPU_Multicore": "num_threads", "CPU_Persistent": "num_threads"}, 0
    ),
    "omp_schedule": _DeprecatedScheduleAttribute({"CPU_Multicore": "schedule"}, dtypes.OMPScheduleType.Default),
    "omp_chunk_size": _DeprecatedScheduleAttribute({"CPU_Multicore": "chunk_size"}, 0),
    "collapse": _DeprecatedScheduleAttribute({"CPU_Multicore": "collapse"}, 1),
    "gpu_block_size": _DeprecatedScheduleAttribute({"GPU_Device": "block_size", "GPU_Persistent": "block_size"}, None),
    "gpu_launch_bounds": _DeprecatedScheduleAttribute(
        {"GPU_Device": "launch_bounds", "GPU_Persistent": "launch_bounds"}, "0"
    ),
    "gpu_min_warps_per_eu": _DeprecatedScheduleAttribute(
        {"GPU_Device": "min_warps_per_eu", "GPU_Persistent": "min_warps_per_eu"}, 0
    ),
    "gpu_maxnreg": _DeprecatedScheduleAttribute({"GPU_Device": "maxnreg", "GPU_Persistent": "maxnreg"}, 0),
    "gpu_grid_strided": _DeprecatedScheduleAttribute(
        {"GPU_Device": "grid_strided", "GPU_ThreadBlock": "strided"}, False
    ),
    "allow_chiplet_threadblock_distribution": _DeprecatedScheduleAttribute(
        {"GPU_Device": "chiplet_distribution"}, True
    ),
    "gpu_force_syncthreads": _DeprecatedScheduleAttribute({"GPU_ThreadBlock": "force_syncthreads"}, False),
}


def _deprecated_schedule_alias(name: str, attribute: _DeprecatedScheduleAttribute) -> property:
    """A deprecated alias for the former map property ``name``, which reads and replaces the attribute of the schedule.
    Setting it on a schedule without that attribute raises, since a later change of the schedule would lose it."""
    spelling = " or ".join(f"``ScheduleType.{kind}({field}=...)``" for kind, field in attribute.attributes.items())

    def getter(self):
        warnings.warn(
            f"``{name}`` is deprecated; read the attribute of the schedule instead ({spelling})",
            DeprecationWarning,
            stacklevel=2,
        )
        field = attribute.attributes.get(self.schedule.name)
        if field is None:
            return attribute.default
        return self.schedule.attributes()[field]

    def setter(self, value):
        warnings.warn(
            f"``{name}`` is deprecated; set the schedule with the attribute instead ({spelling})",
            DeprecationWarning,
            stacklevel=2,
        )
        field = attribute.attributes.get(self.schedule.name)
        if field is None:
            raise ValueError(
                f'Cannot set ``{name}`` on map "{self.label}", whose schedule {self.schedule.name} has no such '
                f"attribute. Set the schedule with the attribute instead: {spelling}."
            )
        self.schedule = self.schedule.replace(**{field: value})

    return property(getter, setter, doc=f"Deprecated: {spelling}.")


def _set_map_schedule(map: "Map", schedule: dtypes.ScheduleType) -> None:
    """Sets the schedule of ``map``. A bare template of the kind the map already has keeps the attributes set on it
    (as when they were map properties): ``map.schedule = ScheduleType.GPU_Device`` keeps the block size of a kernel.
    Any other value, including an instance with default attributes, replaces the schedule."""
    if not isinstance(schedule, dtypes.ScheduleType):
        raise TypeError(f'Invalid type "{type(schedule).__name__}" for property schedule: expected ScheduleType')
    map._schedule = schedule.assigned_over(map.__dict__.get("_schedule"))


@make_properties
class Map:
    """A Map is a two-node representation of parametric graphs, containing
    an integer set by which the contents (nodes dominated by an entry
    node and post-dominated by an exit node) are replicated.

    Maps contain a `schedule` property, which specifies how the scope
    should be scheduled (execution order). Code generators can use the
    schedule property to generate appropriate code, e.g., GPU kernels.
    The attributes of a schedule (e.g., the OpenMP schedule of ``CPU_Multicore`` or the block size of
    ``GPU_Device``) configure that hardware mapping and do not change the semantics of the map.
    """

    # List of (editable) properties
    label = Property(dtype=str, category="General", desc="Label of the map")
    params = ListProperty(element_type=str, category="Semantics", desc="Mapped parameters")
    range = RangeProperty(category="Semantics", desc="Ranges of map parameters", default=sbs.Range([]))
    schedule = EnumProperty(
        dtype=dtypes.ScheduleType,
        category="Scheduling",
        desc="Map schedule, along with the attributes of its hardware mapping",
        default=dtypes.ScheduleType.Default,
        setter=_set_map_schedule,
    )
    unroll = Property(dtype=bool, category="Scheduling", desc="Map unrolling")
    unroll_factor = Property(
        dtype=int,
        allow_none=True,
        default=0,
        category="Scheduling",
        desc="How much iterations should be unrolled. To prevent unrolling, set this value to 1.",
    )
    debuginfo = DebugInfoProperty(allow_none=True, category="Frontend")
    is_collapsed = Property(
        dtype=bool, category="General", desc="Show this node/scope/state as collapsed", default=False
    )

    instrument = EnumProperty(
        dtype=dtypes.InstrumentationType,
        category="Instrumentation",
        desc="Measure execution statistics with given method",
        default=dtypes.InstrumentationType.No_Instrumentation,
    )

    omp_team_work = SymbolicProperty(
        default=0,
        category="Scheduling",
        desc="Iterations one execution of the loop under a CPU_Persistent map shares out among its team (set by "
        "HoistParallelRegion); the team takes at most one thread per "
        "PARALLEL_MIN_WORK_PER_THREAD of them. 0 emits no clause",
        serialize_if=lambda m: m.schedule == dtypes.ScheduleType.CPU_Persistent,
    )
    omp_parallel_if = SymbolicProperty(
        default=None,
        allow_none=True,
        category="Scheduling",
        desc="Runtime condition for entering an OpenMP team instead of executing its map serially (set by "
        "DecideCpuParallelAxes when a region's symbolic work cannot be costed statically)",
        serialize_if=lambda m: m.omp_parallel_if is not None,
    )
    omp_simd = Property(
        dtype=bool,
        default=False,
        category="Scheduling",
        desc="Vectorize the innermost loop with an OpenMP simd clause",
        serialize_if=lambda m: m.omp_simd,
    )

    def __init__(
        self,
        label,
        params,
        ndrange,
        schedule=dtypes.ScheduleType.Default,
        unroll=False,
        collapse=1,
        fence_instrumentation=False,
        debuginfo=None,
    ):
        super().__init__()

        # Assign properties
        self.label = label
        self.schedule = schedule
        self.unroll = unroll
        if collapse != 1:
            self.collapse = collapse  # Deprecated: an attribute of ``ScheduleType.CPU_Multicore``
        self.params = params
        self.range = ndrange
        self.debuginfo = debuginfo
        self._fence_instrumentation = fence_instrumentation

    def __str__(self):
        return (
            self.label
            + "["
            + ", ".join([f"{i}={r}" for i, r in zip(self._params, [sbs.Range.dim_to_string(d) for d in self._range])])
            + "]"
        )

    def __repr__(self):
        return type(self).__name__ + " (" + self.__str__() + ")"

    def validate(self, sdfg, state, node):
        if not dtypes.validate_name(self.label):
            raise NameError(f'Invalid map name "{self.label}"')
        if self.get_param_num() == 0:
            raise ValueError("There must be at least one parameter in a map.")
        if self.get_param_num() != self.range.dims():
            raise ValueError(
                f"There are {self.get_param_num()} parameters but the range has {self.range.dims()} dimensions."
            )

        # The only thing that makes sense, at least on GPU and CPU is a positive
        #  increment and a positive range of iteration. We could handle sequential
        #  Maps a bit more liberal, but we should probably not.
        if any((ss <= 0) == True for ss in self.range.size()):
            # The CPU and GPU backend tolerate such maps.
            warnings.warn(
                f"The iteration range of Map {self.label} is {self.range}, which contains a zero"
                " or negative sized range, which is allowed but not recommended."
                " The Map will be turned into a no-ops."
            )
        # A Map is an unordered, ascending iteration domain; the backends
        # emit an ascending loop, so a negative step has no valid lowering.
        # An empty positive-step range iterates zero times and is left to
        # the size warning above. A symbolic step is checked at runtime by
        # an assertion in the generated (debug) code.
        for _, _, inc in self.range:
            if (inc < 0) == True:
                raise ValueError(
                    f"Map {self.label} has a negative step ({inc}) in range "
                    f"{self.range}. Maps must use a positive step; rewrite the "
                    "iteration ascending (canonicalization normalizes loops to a "
                    "positive unit step)."
                )

    def get_param_num(self):
        """Returns the number of map dimension parameters/symbols."""
        return len(self.params)


# Indirect Map properties to MapEntry and MapExit
MapEntry = indirect_properties(Map, lambda obj: obj.map)(MapEntry)

for _name, _attribute in _DEPRECATED_SCHEDULE_ATTRIBUTES.items():
    _alias = _deprecated_schedule_alias(_name, _attribute)
    for _cls in (Map, MapEntry, MapExit):
        setattr(_cls, _name, _alias)
del _name, _attribute, _alias, _cls

# ------------------------------------------------------------------------------


@dace.serialize.serializable
class ConsumeEntry(EntryNode):
    """Node that opens a Consume scope.

    :see: Consume
    """

    def __init__(self, consume: "Consume", dynamic_inputs=None):
        super().__init__(dynamic_inputs or set())
        if consume is None:
            raise ValueError("Consume for ConsumeEntry can not be None.")
        self._consume = consume
        self.add_in_connector("IN_stream")
        self.add_out_connector("OUT_stream")

    @staticmethod
    def from_json(json_obj, context=None):
        c = Consume("", ["i", 1], None)
        ret = ConsumeEntry(consume=c)

        try:
            # Set map reference to map exit
            try:
                nid = int(json_obj["scope_exit"])
            except KeyError:
                # Backwards compatibility
                nid = int(json_obj["scope_exits"][0])
            except TypeError:
                nid = None

            if nid is not None:
                exit_node = context["sdfg_state"].node(nid)
                exit_node.consume = c
        except graph.NodeNotFoundError:  # Exit node has a higher node ID
            # Connection of the scope nodes handled in ConsumeExit
            pass

        dace.serialize.set_properties_from_json(ret, json_obj, context=context)
        return ret

    @property
    def map(self):
        return self._consume.as_map()

    @property
    def consume(self):
        return self._consume

    @consume.setter
    def consume(self, val):
        self._consume = val

    def __str__(self):
        return str(self.consume)

    @property
    def free_symbols(self) -> set[str]:
        dyn_inputs = {c for c in self.in_connectors if not c.startswith("IN_")}
        result = set(map(str, self._consume.num_pes.free_symbols))
        if self._consume.condition is not None:
            result |= set(self._consume.condition.get_free_symbols())
        return result - dyn_inputs

    def new_symbols(self, sdfg, state, symbols) -> dict[str, dtypes.typeclass]:
        result = {}
        # Add PE index
        result[self._consume.pe_index] = infer_iteration_symbol_type(
            self._consume.num_pes, symbols={**symbols, **_constant_types(sdfg)}
        )

        # Add dynamic inputs
        dyn_inputs = {c for c in self.in_connectors if not c.startswith("IN_")}

        # Try to get connector type from connector
        for e in state.in_edges(self):
            if e.dst_conn in dyn_inputs:
                result[e.dst_conn] = dynamic_input_type(self, sdfg, e)

        return result

    def new_symbol_names(self, sdfg, state) -> set[str]:
        dyn_inputs = {c for c in self.in_connectors if not c.startswith("IN_")}
        return {self._consume.pe_index} | {e.dst_conn for e in state.in_edges(self) if e.dst_conn in dyn_inputs}


@dace.serialize.serializable
class ConsumeExit(ExitNode):
    """Node that closes a Consume scope.

    :see: Consume
    """

    def __init__(self, consume: "Consume"):
        super().__init__()
        if consume is None:
            raise ValueError("Consume for ConsumeExit can not be None.")
        self._consume = consume

    @staticmethod
    def from_json(json_obj, context=None):
        try:
            # Set consume reference to entry node
            entry_node = context["sdfg_state"].node(int(json_obj["scope_entry"]))
            ret = ConsumeExit(consume=entry_node.consume)
        except (IndexError, TypeError, graph.NodeNotFoundError):
            # Entry node has a higher ID than exit node
            # Connection of the scope nodes handled in ConsumeEntry
            ret = ConsumeExit(Consume("", ["i", 1], None))

        dace.serialize.set_properties_from_json(ret, json_obj, context=context)
        return ret

    @property
    def map(self):
        return self._consume.as_map()

    @property
    def consume(self):
        return self._consume

    @consume.setter
    def consume(self, val):
        self._consume = val

    @property
    def schedule(self):
        return self._consume.schedule

    @schedule.setter
    def schedule(self, val):
        self._consume.schedule = val

    @property
    def label(self):
        return self._consume.label

    def __str__(self):
        return str(self.consume)


@make_properties
class Consume:
    """Consume is a scope, like `Map`, that is a part of the parametric
    graph extension of the SDFG. It creates a producer-consumer
    relationship between the input stream and the scope subgraph. The
    subgraph is scheduled to a given number of processing elements
    for processing, and they will try to pop elements from the input
    stream until a given quiescence condition is reached.

    Its meaning is that of a map over the processing elements, each of which
    loops popping chunks of up to ``chunksize`` elements from the stream (one
    global FIFO) and running the scope on each chunk. Tasks of one processing
    element run in sequence; tasks of different ones race like map iterations.
    Pushes into the consumed stream from within the scope are enqueued at once
    and may be popped by any processing element. Code generation lowers the
    scope to that form (see ``LowerConsumeScopes``)."""

    # Properties
    label = Property(dtype=str, category="General", desc="Name of the consume node")
    pe_index = Property(dtype=str, category="Semantics", desc="Processing element identifier")
    num_pes = SymbolicProperty(category="Scheduling", desc="Number of processing elements", default=1)
    condition = CodeProperty(
        category="Semantics",
        desc="Quiescence (stop) condition: a PE stops consuming as soon as it holds. If None, consumption stops "
        "once nothing is queued and no task is running. Data the condition reads may be written by other PEs at "
        "the same time; that read is relaxed and only decides when a PE stops.",
        allow_none=True,
        default=None,
    )
    schedule = EnumProperty(
        dtype=dtypes.ScheduleType, category="Scheduling", desc="Consume schedule", default=dtypes.ScheduleType.Default
    )
    chunksize = Property(
        dtype=int, category="Scheduling", desc="Maximal size of elements to consume at a time", default=1
    )
    debuginfo = DebugInfoProperty(allow_none=True, category="Frontend")
    is_collapsed = Property(
        dtype=bool, category="General", desc="Show this node/scope/state as collapsed", default=False
    )

    instrument = EnumProperty(
        dtype=dtypes.InstrumentationType,
        category="Instrumentation",
        desc="Measure execution statistics with given method",
        default=dtypes.InstrumentationType.No_Instrumentation,
    )

    def as_map(self):
        """Compatibility function that allows to view the consume as a map,
        mainly in memlet propagation."""
        return Map(self.label, [self.pe_index], sbs.Range([(0, self.num_pes - 1, 1)]), self.schedule)

    def __init__(self, label, pe_tuple, condition, schedule=dtypes.ScheduleType.Default, chunksize=1, debuginfo=None):
        super().__init__()

        # Properties
        self.label = label
        self.pe_index, self.num_pes = pe_tuple
        self.condition = condition
        self.schedule = schedule
        self.chunksize = chunksize
        self.debuginfo = debuginfo

    def __str__(self):
        if self.condition is not None:
            return (
                f"{self._label} [{self.pe_index}=0:{self.num_pes}], Condition: {CodeProperty.to_string(self.condition)}"
            )
        else:
            return f"{self._label} [{self.pe_index}=0:{self.num_pes}]"

    def validate(self, sdfg, state, node):
        if not dtypes.validate_name(self.label):
            raise NameError(f'Invalid consume name "{self.label}"')

    def get_param_num(self):
        """Returns the number of consume dimension parameters/symbols."""
        return 1


# Redirect Consume properties to ConsumeEntry and ConsumeExit
ConsumeEntry = indirect_properties(Consume, lambda obj: obj.consume)(ConsumeEntry)

# ------------------------------------------------------------------------------


# Based on https://stackoverflow.com/a/2020083/6489142
def full_class_path(cls_or_obj: type | object):
    if isinstance(cls_or_obj, type):
        cls = cls_or_obj
    else:
        cls = type(cls_or_obj)
    module = cls.__module__
    if module is None or module == str.__class__.__module__:
        return cls.__name__  # Avoid reporting __builtin__
    else:
        return module + "." + cls.__name__


@make_properties
class LibraryNode(CodeNode):
    #: How the node reads an operand memlet over a slice of a larger array: ``None`` -- not at all, a View gives the
    #: operand its own descriptor; ``"exact"`` -- as every dimension of the subset, which it numbers in its properties;
    #: ``"squeeze"`` -- as the subset's dimensions of extent other than 1 and as many of its unit dimensions as the
    #: operand has dimensions more (a matrix connector keeps its 2-D subset whole and fills none). Its expansions find offset, leading dimension and step in the memlet.
    operand_subsets: str | None = None
    #: The connectors an expansion reads as matrices: a 2-D subset keeps both its dimensions, whatever their extent.
    matrix_connectors: tuple[str, ...] = ()

    def operand_dims(self, connector: str, subset: sbs.Subset, array, operand, state=None) -> list[int] | None:
        """The dimensions of ``subset`` of ``array`` that are the operand on ``connector`` of descriptor ``operand`` (a
        View of that slice), read under :attr:`operand_subsets`: every dimension of extent other than 1 and, of the
        unit dimensions, the first ones that leave the operand's rank. ``None`` where the node cannot read the subset
        in its place. The frontend and ``RemoveViews`` both decide by it."""
        if self.operand_subsets is None or not isinstance(subset, sbs.Range):
            return None
        size = subset.size()
        rank = len(operand.shape)
        if self.operand_subsets == "exact" or (connector in self.matrix_connectors and len(size) == 2):
            candidates = [list(range(len(size)))]
        else:
            units = [i for i, n in enumerate(size) if dace.symbolic.equal(n, 1) is True]
            moving = [i for i in range(len(size)) if i not in units]
            if len(moving) > rank or (connector in self.matrix_connectors and len(moving) != rank):
                return None
            candidates = [sorted(moving + list(kept)) for kept in itertools.combinations(units, rank - len(moving))]
        for dims in candidates:
            if len(dims) != rank:
                continue
            if any(dace.symbolic.equal(size[i], n) is not True for i, n in zip(dims, operand.shape)):
                continue
            # The stride of a unit dimension reaches no element: the expansion takes the array's
            if all(
                dace.symbolic.equal(size[i], 1) is True
                or dace.symbolic.equal(array.strides[i] * subset.ranges[i][2], t) is True
                for i, t in zip(dims, operand.strides)
            ):
                return dims
        return None

    def rebind_operand(self, connector: str, dims: list[int]) -> None:
        """Called once ``connector`` reads a subset whose dimensions ``dims`` (:meth:`operand_dims`) were the operand's
        own: a property numbering the operand's dimensions moves with them."""

    def folds_onto_output(self) -> bool:
        """Whether the node folds its result onto the output's PRIOR value in place (``C = alpha*A@B + beta*C`` with a
        nonzero ``beta``, a reduction without an identity), so its write is a read-modify-write with no read edge to
        show it. ``False`` unless the library node says otherwise."""
        return False

    def rename_symbols(self, repl: dict[str, str]) -> None:
        """Called before ``repl`` reaches this node's properties; a node that holds a body of its own, closed over
        names of the caller, renames them there."""

    name = Property(dtype=str, category="General", desc="Name of node")
    implementation = LibraryImplementationProperty(
        dtype=str,
        allow_none=True,
        category="Code Generation",
        desc=(
            "Which implementation this library node will expand into."
            "Must match a key in the list of possible implementations."
        ),
    )
    schedule = EnumProperty(
        dtype=dtypes.ScheduleType,
        category="Scheduling",
        desc="If set, determines the default device mapping of the node upon expansion, if expanded to a nested SDFG.",
        default=dtypes.ScheduleType.Default,
    )
    debuginfo = DebugInfoProperty(allow_none=True, category="Frontend")
    # Codegen dispatches ``on_node_begin``/``on_node_end`` for a library node like any other code
    # node, and expansion carries this onto whatever the node expands into.
    instrument = EnumProperty(
        dtype=dtypes.InstrumentationType,
        category="Instrumentation",
        desc="Measure execution statistics with given method",
        default=dtypes.InstrumentationType.No_Instrumentation,
    )

    #: Whether this node must be expanded before other library nodes in the same state.
    #: Set on nodes whose expansion *reads* neighbouring library nodes and therefore needs
    #: to see them un-expanded -- e.g. ``BackwardPass``, which differentiates the forward
    #: subgraph and has per-library-node backward rules (a ``Reduce`` it can differentiate
    #: directly becomes an opaque C++ tasklet once expanded). ``SDFG.expand_library_nodes``
    #: honours this ordering. Class-level attribute rather than a Property: it describes the
    #: node type, is not part of the serialised SDFG, and lets the core stay unaware of the
    #: libraries that set it.
    expand_before_peers: bool = False

    #: Connector names whose descriptor must stay in HOST memory whatever the node's schedule is.
    #: A node whose expansion is a device kernel can still keep part of its interface on the host:
    #: ``ScatterConflictCheck`` tags on the device out of the CUB scratch pool but reads its flag,
    #: and sizes its buffer from a scratch array, on the host. An offloader that moves every array a
    #: node touches onto the device therefore has to be told. Class-level attribute for the same
    #: reason as ``expand_before_peers``: it describes the node type, not a serialised value.
    host_connectors: frozenset = frozenset()

    #: Connector names whose single-element operand the device expansions read from EITHER memory
    #: space, so an offloader may leave it on the host; every :attr:`coefficient_properties` connector is one.
    #: A vendor BLAS call takes ``alpha``/``beta`` through a host or a device pointer (the pointer mode follows
    #: the storage), and a kernel takes a host scalar by value. An expansion that is a device map over the
    #: operand, like ``MergeLibraryNode``'s, dereferences it inside the kernel, where a host pointer faults
    #: (QE vexx_k's ``np.where(nonsing, fac, -exxdiv)``). Unlike :attr:`host_connectors` this is a permission,
    #: not a pin. Same class-level-attribute rationale.
    host_or_device_connectors: frozenset = frozenset()

    #: Coefficient connector -> the property it supplies at run time (a BLAS ``alpha``). A coefficient is data, not
    #: structure: a symbol only a coefficient property reads is demoted to a scalar wired to the connector.
    coefficient_properties: dict[str, str] = {}

    #: The :attr:`coefficient_properties` connectors whose scalar multiplies the property; for the others a wired
    #: scalar replaces it.
    composed_coefficients: frozenset = frozenset()

    #: Whether device auto-selection (``auto_optimize.set_fast_implementations``) may overwrite
    #: :attr:`implementation`. False for nodes whose lowering is chosen DELIBERATELY by a
    #: transformation rather than by the target device -- the tile ops, whose backend is picked from
    #: the vectorizer's ``target_isa``. Auto-selection would silently reset those to the generic
    #: fallback and the ISA-native path would vanish with no error. Same class-level-attribute
    #: rationale as :attr:`expand_before_peers`: it describes the node type, is not serialised, and
    #: keeps the core unaware of the libraries that set it.
    auto_select_implementation: bool = True

    #: Whether the expansions store their result without combining it with what the output holds, so that a
    #: write-conflict resolution on an output edge would be lost. ``ExpandTransformation.apply`` then lets the node
    #: write a scratch container and folds that into the output.
    expansions_overwrite_outputs: bool = False

    #: The input connector of the value ``beta`` scales (``_c`` of ``C = alpha * A @ B + beta * C``), named as the output
    #: that takes the sum. An edge there gives that value, whatever memory it comes from; without one it is the value
    #: the output holds. ``ExpandTransformation.apply`` copies it into the output where it is elsewhere, so that an
    #: expansion may update the output in place.
    prior_operand: str | None = None

    #: The input connectors of the matrices and vectors a vendor routine reads in one element type, that of the output.
    #: ``ExpandTransformation.apply`` converts an operand of another type before the call of such an expansion.
    promoted_operands: tuple[str, ...] = ()

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.host_or_device_connectors = cls.host_or_device_connectors | frozenset(cls.coefficient_properties)

    #: Whether the node legitimately connects containers in different storage types (e.g., a copy between
    #: host and device, or a communication call with host control values and device buffers). Its default
    #: schedule is then the GPU one if any container is in GPU memory, instead of a schedule conflict.
    bridges_storage: bool = False

    def __init__(self, name, *args, schedule=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = name
        self.label = name
        self.schedule = schedule or dtypes.ScheduleType.Default

    # Overrides subclasses to return LibraryNode as their JSON type
    @property
    def __jsontype__(self):
        return "LibraryNode"

    def has_side_effects(self, sdfg) -> bool:
        """
        Returns True if this library node has other side effects (e.g., calling stateful libraries, communicating)
        when expanded. ``sdfg`` is unused; taken to match :class:`CodeNode`.
        """
        return False

    def to_json(self, parent):
        jsonobj = super().to_json(parent)
        jsonobj["classpath"] = full_class_path(self)
        return jsonobj

    @classmethod
    def from_json(cls, json_obj, context=None):
        if cls == LibraryNode:
            clazz = pydoc.locate(json_obj["classpath"])
            if clazz is None:
                warnings.warn(
                    f'Could not find class "{json_obj["classpath"]}" while deserializing. Falling back '
                    "to UnregisteredLibraryNode."
                )
                return UnregisteredLibraryNode.from_json(json_obj, context)
            return clazz.from_json(json_obj, context)
        else:  # Subclasses are actual library nodes
            # Initialize library node without calling constructor
            ret = cls.__new__(cls)
            dace.serialize.set_properties_from_json(ret, json_obj, context=context)
            return ret

    def expand(self, state_or_sdfg, state_or_impl=None, **kwargs) -> str:
        """Create and perform the expansion transformation for this library
        node.

        This method supports two interfaces:

            1. New interface: ``expand(state, implementation=None, **kwargs)``
            2. Old interface: ``expand(sdfg, state, **kwargs)`` [for backward compatibility]

        :param state_or_sdfg: Either a ControlFlowBlock (new interface) or SDFG (old interface)
        :param state_or_impl: Either implementation name (new interface) or SDFGState (old interface)
        :param kwargs: Additional expansion arguments
        :return: the name of the expanded implementation

        Examples::

            # New interface (recommended):
            result = node.expand(state, 'pure')

            # Old interface (still supported):
            result = node.expand(sdfg, state)
        """
        import warnings

        # Handle both old and new signatures for backward compatibility
        from dace.sdfg.state import SDFGState
        from dace.transformation.transformation import ExpandTransformation  # Avoid import loop

        if isinstance(state_or_sdfg, SDFGState):
            # New interface: expand(state, implementation=None, **kwargs)
            actual_state = state_or_sdfg
            sdfg = actual_state.parent
            implementation = state_or_impl
            expansion_kwargs = kwargs
        else:
            # Old interface: expand(sdfg, state, **kwargs)
            warnings.warn(
                "The expand(sdfg, state) interface is deprecated. Use expand(state, implementation) instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            sdfg = state_or_sdfg
            actual_state = state_or_impl
            expansion_kwargs = kwargs
            implementation = None
            # In old interface, implementation might be passed as keyword arg
            if "implementation" in kwargs:
                implementation = kwargs.pop("implementation")

        # Use provided implementation or fall back to current node implementation
        if implementation is not None:
            target_implementation = implementation
        else:
            target_implementation = self.implementation
        library_name = getattr(type(self), "_dace_library_name", "")
        try:
            if library_name:
                config_implementation = Config.get("library", library_name, "default_implementation")
            else:
                config_implementation = None
        except KeyError:
            # Non-standard libraries are not defined in the config schema, and
            # thus might not exist in the config.
            config_implementation = None
        if config_implementation is not None:
            try:
                config_override = Config.get("library", library_name, "override")
                if config_override and target_implementation in self.implementations:
                    if target_implementation is not None:
                        warnings.warn(
                            f"Overriding explicitly specified implementation {target_implementation} for {self.label} with {config_implementation}."
                        )
                    target_implementation = config_implementation
            except KeyError:
                config_override = False
        # If not explicitly set, try the node default
        if target_implementation is None:
            target_implementation = type(self).default_implementation
            # If no node default, try library default
            if target_implementation is None:
                import dace.library  # Avoid cyclic dependency

                lib = dace.library._DACE_REGISTERED_LIBRARIES[type(self)._dace_library_name]
                target_implementation = lib.default_implementation
                # Try the default specified in the config
                if target_implementation is None:
                    target_implementation = config_implementation
                    # Otherwise we don't know how to expand
                    if target_implementation is None:
                        raise ValueError("No implementation or default implementation specified.")
        if target_implementation == AI_IMPLEMENTATION_NAME:
            from dace.libraries.ai.expansion import ExpandAI  # Avoid a cyclic import

            transformation_type = ExpandAI.for_node_class(type(self))
        elif target_implementation not in self.implementations.keys():
            raise KeyError(
                "Unknown implementation for node {}: {}. Available implementations: {}".format(
                    type(self).__name__, target_implementation, ", ".join(sorted(self.available_implementations()))
                )
            )
        else:
            transformation_type = type(self).implementations[target_implementation]
        cfg_id = actual_state.parent_graph.cfg_id
        state_id = actual_state.block_id
        subgraph = {transformation_type._match_node: actual_state.node_id(self)}
        transformation: ExpandTransformation = transformation_type()
        transformation.setup_match(sdfg, cfg_id, state_id, subgraph, 0)
        if not transformation.can_be_applied(actual_state, 0, sdfg):
            raise RuntimeError("Library node expansion applicability check failed.")
        entry = sdfg.append_transformation(transformation)
        transformation.apply(actual_state, sdfg, **expansion_kwargs)
        if entry is not None:
            entry.record(transformation)
        return target_implementation

    @classmethod
    def register_implementation(cls, name, transformation_type):
        """
        Register an implementation to belong to this library node type.

        :param name: Name of the implementation, other than the reserved ``'ai'``.
        :param transformation_type: The ``ExpandTransformation`` subclass implementing it.
        :raises ValueError: If ``name`` is the reserved AI implementation name.
        """
        if name == AI_IMPLEMENTATION_NAME:
            raise ValueError(
                f'"{AI_IMPLEMENTATION_NAME}" is a reserved implementation name. Register '
                f"{transformation_type.__name__} for {cls.__name__} under a different name."
            )
        cls.implementations[name] = transformation_type
        transformation_type._match_node = cls

    @classmethod
    def available_implementations(cls) -> set[str]:
        """
        :return: The registered implementations and the reserved ``'ai'`` implementation.
        """
        return set(cls.implementations.keys()) | {AI_IMPLEMENTATION_NAME}

    def generate_prompt(self, state: "dace.sdfg.state.SDFGState") -> str:
        """
        Returns the prompt of the ``'ai'`` implementation for this node, to be answered with any
        model and passed to :meth:`read_prompt_response` (see also :func:`dace.libraries.ai.generate_prompts`).

        :param state: The state containing this node.
        :return: The prompt, including the response format.
        """
        from dace.libraries.ai import exchange  # Avoid a cyclic import

        return exchange.generate_prompt(self, state)

    def read_prompt_response(self, state: "dace.sdfg.state.SDFGState", response: str) -> "Tasklet":
        """
        Expands this node with a reply to :meth:`generate_prompt`. The code is compile-checked, and
        a failure raises an error.

        :param state: The state containing this node.
        :param response: The model's reply, a single JSON object.
        :return: The tasklet that replaced this node.
        :raises AIExpansionError: If the reply cannot be interpreted or does not compile.
        """
        from dace.libraries.ai import exchange  # Avoid a cyclic import

        return exchange.read_prompt_response(self, state, response)

    def property_symbols(self, excluded: Iterable[str] = ()) -> set[str]:
        """The symbols of the node's symbolic properties, but the ``excluded`` ones."""
        fsyms = super().free_symbols
        for p, v in self.properties():
            if p.attr_name not in excluded and isinstance(p, SymbolicProperty) and issymbolic(v):
                fsyms.update(str(s) for s in v.free_symbols)
        return fsyms

    @property
    def free_symbols(self) -> set[str]:
        return self.property_symbols()

    @property
    def structural_free_symbols(self) -> set[str]:
        """:attr:`free_symbols` without the coefficients: those are data a scalar connector can carry."""
        return self.property_symbols(self.coefficient_properties.values())

    def add_coefficient_connector(self, connector: str) -> None:
        """Declares ``connector`` of :attr:`coefficient_properties`, to be wired to a scalar."""
        self.add_in_connector(connector)


class UnregisteredLibraryNode(LibraryNode):
    original_json = {}

    def __init__(self, json_obj={}, label=None):
        self.original_json = json_obj
        super().__init__(label)

    def to_json(self, parent):
        jsonobj = dcpy(self.original_json)
        curjson = super().to_json(parent)

        # Start with original json, then update the modified parts
        for pname, prop in curjson.items():
            if isinstance(prop, dict):  # Dictionary property update (e.g., attributes)
                jsonobj[pname].update(prop)
            else:  # Direct property update
                jsonobj[pname] = prop

        return jsonobj

    @classmethod
    def from_json(cls, json_obj, context=None):
        ret = cls(json_obj=json_obj, label=json_obj["attributes"]["name"])
        dace.serialize.set_properties_from_json(ret, json_obj, context=context)
        return ret

    def expand(self, sdfg, state, *args, **kwargs):
        raise TypeError(f'Cannot expand unregistered library node "{self.name}"')
