# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Contains the DaCe code generator target dispatcher, which is responsible for
flexible code generation with multiple backends by dispatching certain
functionality to registered code generators based on user-defined predicates.
"""

import contextlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import auto

from dace import attr_enum, config, dtypes, nodes
from dace import data as dt
from dace.codegen import exceptions as cgx
from dace.codegen import prettycode, target
from dace.codegen.prettycode import CodeIOStream
from dace.memlet import Memlet
from dace.sdfg import SDFG, ScopeSubgraphView, SDFGState
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ControlFlowRegion, StateSubgraphView


class DefinedType(attr_enum.ExtensibleAttributeEnum):
    """Data types for `DefinedMemlets`.

    :see: DefinedMemlets
    """

    Pointer = auto()  # Pointer
    Scalar = auto()  # A copyable scalar moved by value (e.g., POD)
    Object = auto()  # An object moved by reference
    Stream = auto()  # A stream object moved by reference and accessed via a push/pop API
    StreamArray = auto()  # An array of Streams


@dataclass(frozen=True)
class VariableType:
    """
    The type with which a variable is declared in the generated code: a data type and how the variable accesses it.

    Whether data may be written is a property of each variable, not of the data type: the same array is writable in one
    function and read-only in another. Type objects are also shared throughout an SDFG, so they never carry qualifiers.
    """

    dtype: dtypes.typeclass  #: The data type, without the reference
    read_only: bool = False  #: The data cannot be written through this variable
    reference: bool = False  #: The variable is a C++ reference
    restrict: bool = False  #: No other pointer accesses the data that is written through this pointer

    @staticmethod
    def of_argument(desc: dt.Data) -> "VariableType":
        """Returns the type of a function argument with which a data container is passed."""
        if isinstance(desc, dt.Stream):
            return VariableType(dtypes.opaque(desc.as_arg(name="").strip()))
        # Data in global GPU memory is always passed as a pointer
        if isinstance(desc, dt.Array) or desc.storage == dtypes.StorageType.GPU_Global:
            may_alias = isinstance(desc, dt.Array) and desc.may_alias
            return VariableType(dtypes.pointer(desc.dtype), restrict=not may_alias)
        return VariableType(desc.dtype)

    @property
    def is_pointer(self) -> bool:
        """Whether the variable itself is a pointer (rather than a value or a reference to one)."""
        return isinstance(self.dtype, dtypes.pointer) and not self.reference

    def __str__(self) -> str:
        return self.declare("")

    def declare(self, name: str) -> str:
        """
        Returns the C++ declaration of a variable of this type, without an initial value.

        The name is not always at the end of a declaration: a function pointer is declared as ``double (*name)(int)``.
        Use this method rather than writing the type in front of a name.

        :param name: The name of the variable. An empty string returns the C++ type.
        """
        # Operators are added from the name outwards, and the data type then decides where to place the result
        declarator = name
        if self.restrict:
            declarator = dtypes.prepend_to_declarator("__restrict__", declarator)
        if self.reference:
            declarator = dtypes.prepend_to_declarator("&", declarator)
        if self.is_pointer:
            declarator = dtypes.prepend_to_declarator("*", declarator)

        # The data that is read-only is what the variable refers to: the elements behind a pointer, the referenced
        # object, or the value itself.
        accessed = self.dtype.base_type if self.is_pointer else self.dtype
        if not self.read_only:
            return accessed.as_arg(declarator)
        if isinstance(accessed, (dtypes.pointer, dtypes.callback)):
            # The pointer is constant and not what it points to: ``T* const*`` and not ``const T**``, to which C++ does
            # not convert a ``T**``. Similarly, ``const`` before a function pointer would refer to its return type.
            return accessed.as_arg(dtypes.prepend_to_declarator(" const", declarator))
        return "const " + accessed.as_arg(declarator)


@dataclass(frozen=True)
class _Definition:
    """An entry in ``DefinedMemlets``."""

    defined_type: DefinedType
    dtype: dtypes.typeclass
    read_only: bool

    def __str__(self) -> str:
        return f"{VariableType(self.dtype, self.read_only)} ({self.defined_type.name})"


class DefinedMemlets:
    """Keeps track of the type of defined memlets to ensure that they are
    referenced correctly in nested scopes and SDFGs.
    The ones defined in the first (top) scope, refer to global variables.
    """

    def __init__(self):
        self._scopes: list[tuple[object, dict[str, _Definition], bool]] = [(None, {}, True), (None, {}, True)]

    def enter_scope(self, parent, can_access_parent=True):
        self._scopes.append((parent, {}, can_access_parent))

    def exit_scope(self, parent):
        expected, _, _ = self._scopes.pop()
        if expected != parent:
            raise ValueError(f"Exited scope {parent.name} mismatched current scope {expected.name}")

    def has(self, name, ancestor: int = 0):
        try:
            self.get(name, ancestor)
            return True
        except KeyError:
            return False

    def get(self, name: str, ancestor: int = 0, is_global: bool = False) -> tuple[DefinedType, dtypes.typeclass]:
        """
        Returns how a variable is defined and its data type.

        :param name: The name of the variable.
        :param ancestor: The number of inner scopes to skip.
        :param is_global: Search all outer scopes.
        :raises KeyError: If the variable is not defined.
        """
        definition = self._find(name, ancestor, is_global)
        return definition.defined_type, definition.dtype

    def is_read_only(self, name: str, ancestor: int = 0, is_global: bool = False) -> bool:
        """
        Returns whether the data of a variable cannot be written through that variable.

        :see: get
        """
        return self._find(name, ancestor, is_global).read_only

    def _find(self, name: str, ancestor: int, is_global: bool) -> _Definition:
        for parent, scope, can_access_parent in reversed(self._scopes):
            last_parent = parent
            if ancestor > 0:
                ancestor -= 1
                continue
            if name in scope:
                return scope[name]
            if not can_access_parent:
                break

        # Search among globally defined variables (top scope), if not already visited
        # The following change makes it so we look in all top scopes, not
        # just the very top-level one. However, if we are in a nested SDFG,
        # then we must limit the search to that SDFG only. There is one
        # exception, when the data has Global or Persistent allocation lifetime.
        # Then, we expect it to be only in the very top-level scope.
        if is_global:
            last_parent = None
        if last_parent:
            if isinstance(last_parent, SDFGState):
                last_parent = last_parent.parent
        for i, (parent, scope, _) in enumerate(self._scopes):
            if i == 0 or not last_parent or parent == last_parent:
                if name in scope:
                    return scope[name]

        raise KeyError(f"Variable {name} has not been defined")

    @staticmethod
    def _define(name: str, defined_type: DefinedType, dtype: dtypes.typeclass, read_only: bool) -> _Definition:
        if not isinstance(name, str):
            raise TypeError(f"Variable name type cannot be {type(name).__name__}")
        if not isinstance(dtype, dtypes.typeclass):
            raise TypeError(
                f"The type of variable {name} must be a data type, not {type(dtype).__name__} ({dtype}). Use "
                "``dtypes.opaque`` for C++ types that are not data types in DaCe."
            )
        return _Definition(defined_type, dtype, read_only)

    def add(
        self,
        name: str,
        defined_type: DefinedType,
        dtype: dtypes.typeclass,
        ancestor: int = 0,
        allow_shadowing: bool = False,
        read_only: bool = False,
    ) -> None:
        """
        Defines a variable in the current scope.

        :param name: The name of the variable.
        :param defined_type: How the variable is defined.
        :param dtype: The data type of the variable (e.g., a pointer type for an array).
        :param ancestor: The number of inner scopes to skip.
        :param allow_shadowing: Allow another definition with the same name in outer scopes.
        :param read_only: The data of the variable cannot be written through this variable.
        """
        definition = self._define(name, defined_type, dtype, read_only)
        if name.startswith("__state->"):
            return self.add_global(name, defined_type, dtype, read_only)

        for _, scope, can_access_parent in reversed(self._scopes):
            if name in scope:
                err_str = f"Shadowing variable {name} from type {scope[name]} to {definition}"
                if allow_shadowing or config.Config.get_bool("compiler", "allow_shadowing"):
                    if not allow_shadowing:
                        print("WARNING: " + err_str)
                else:
                    raise cgx.CodegenError(err_str)
            if not can_access_parent:
                break
        self._scopes[-1 - ancestor][1][name] = definition

    def add_global(
        self, name: str, defined_type: DefinedType, dtype: dtypes.typeclass, read_only: bool = False
    ) -> None:
        """
        Adds a global variable (top scope)
        """
        self._scopes[0][1][name] = self._define(name, defined_type, dtype, read_only)

    def remove(self, name: str, ancestor: int = 0, is_global: bool = False) -> None:
        for parent, scope, can_access_parent in reversed(self._scopes):
            last_parent = parent
            if ancestor > 0:
                ancestor -= 1
                continue
            if name in scope:
                del scope[name]
                return
            if not can_access_parent:
                break

        if is_global:
            last_parent = None
        if last_parent:
            if isinstance(last_parent, SDFGState):
                last_parent = last_parent.parent
        for parent, scope, _ in self._scopes:
            if not last_parent or parent == last_parent:
                if name in scope:
                    del scope[name]
                    return

        raise KeyError(f"Variable {name} has not been defined")

    @contextlib.contextmanager
    def preserved(self) -> Iterator[None]:
        """
        Undoes all changes to the variables on exit. Use this for code that leaves the current scope early, as the
        code generated after it still uses the variables.
        """
        saved = [scope.copy() for _, scope, _ in self._scopes]
        yield
        for (_, scope, _), saved_scope in zip(self._scopes, saved, strict=True):
            scope.clear()
            scope.update(saved_scope)


#############################################################################


class TargetDispatcher:
    """Dispatches sub-SDFG generation (according to scope),
    storage<->storage copies, and storage<->tasklet copies to targets."""

    _array_dispatchers: dict[dtypes.StorageType, target.TargetCodeGenerator]
    _map_dispatchers: dict[dtypes.ScheduleType, target.TargetCodeGenerator]

    _copy_dispatchers: dict[
        tuple[dtypes.StorageType, dtypes.StorageType, dtypes.ScheduleType],
        list[tuple[Callable, target.TargetCodeGenerator]],
    ]
    _generic_copy_dispatcher: dict[
        tuple[dtypes.StorageType, dtypes.StorageType, dtypes.ScheduleType], target.TargetCodeGenerator
    ]

    _node_dispatchers: list[tuple[Callable, target.TargetCodeGenerator]]
    _generic_node_dispatcher: target.TargetCodeGenerator | None

    _state_dispatchers: list[tuple[Callable, target.TargetCodeGenerator]]
    _generic_state_dispatcher: target.TargetCodeGenerator | None

    _declared_arrays: DefinedMemlets
    _defined_vars: DefinedMemlets

    def __init__(self, framecode):
        # Avoid import loop
        from dace.codegen import instrumentation
        from dace.codegen.targets import framecode as fc

        self.frame: fc.DaCeCodeGenerator = framecode
        self._used_targets: set[target.TargetCodeGenerator] = set()
        self._used_environments = set()

        self.instrumentation: dict[
            dtypes.InstrumentationType | dtypes.DataInstrumentationType, instrumentation.InstrumentationProvider
        ] = {}

        self._array_dispatchers = {}
        self._map_dispatchers = {}
        self._copy_dispatchers = {}
        self._generic_copy_dispatchers = {}
        self._node_dispatchers = []
        self._generic_node_dispatcher = None
        self._state_dispatchers = []
        self._generic_state_dispatcher = None

        self._declared_arrays = DefinedMemlets()
        self._defined_vars = DefinedMemlets()

    @property
    def declared_arrays(self) -> DefinedMemlets:
        """Returns a list of declared variables.

        This is used for variables that must have their declaration and
        allocation separate. It includes all such variables that have been
        declared by the dispatcher.
        """
        return self._declared_arrays

    @property
    def defined_vars(self) -> DefinedMemlets:
        """Returns a list of defined variables.

        This includes all variables defined by the dispatcher.
        """
        return self._defined_vars

    @property
    def used_targets(self):
        """Returns a list of targets (code generators) that were triggered
        during generation."""
        return self._used_targets

    @property
    def used_environments(self):
        """Returns a list of environments required to build and run the code."""
        return self._used_environments

    def register_state_dispatcher(self, dispatcher, predicate=None):
        """Registers a code generator that processes a single state, calling
        ``generate_state``.

        :param dispatcher: The code generator to use.
        :param predicate: A lambda function that accepts the SDFG and
                          state, and triggers the code generator when True
                          is returned. If None, registers `dispatcher`
                          as the default state dispatcher.
        :see: TargetCodeGenerator
        """

        if not hasattr(dispatcher, "generate_state"):
            raise TypeError(f'State dispatcher "{dispatcher}" does not implement "generate_state"')
        if predicate is None:
            self._generic_state_dispatcher = dispatcher
        else:
            self._state_dispatchers.append((predicate, dispatcher))

    def get_generic_state_dispatcher(self):
        """Returns the default state dispatcher."""
        return self._generic_state_dispatcher

    def get_predicated_state_dispatchers(self):
        """Returns a list of state dispatchers with predicates."""
        return list(self._state_dispatchers)

    def register_node_dispatcher(
        self, dispatcher: target.TargetCodeGenerator, predicate: Callable | None = None
    ) -> None:
        """Registers a code generator that processes a single node, calling
        ``generate_node``.

        :param dispatcher: The code generator to use.
        :param predicate: A lambda function that accepts the SDFG, state,
                          and node, and triggers the code generator when
                          True is returned. If None, registers `dispatcher`
                          as the default node dispatcher.
        :see: TargetCodeGenerator
        """
        if not hasattr(dispatcher, "generate_node"):
            raise TypeError('Node dispatcher must implement "generate_node"')
        if predicate is None:
            self._generic_node_dispatcher = dispatcher
        else:
            self._node_dispatchers.append((predicate, dispatcher))

    def get_generic_node_dispatcher(self):
        """Returns the default node dispatcher."""
        return self._generic_node_dispatcher

    def get_predicated_node_dispatchers(self):
        """Returns a list of node dispatchers with predicates."""
        return list(self._node_dispatchers)

    def register_map_dispatcher(
        self, schedule_type: list[dtypes.ScheduleType] | dtypes.ScheduleType, func: target.TargetCodeGenerator
    ) -> None:
        """Registers a function that processes a scope, used when calling
        ``dispatch_subgraph`` and ``dispatch_scope``.

        :param schedule_type: The scope schedule that triggers `func`.
        :param func: A TargetCodeGenerator object that contains an
                     implementation of `generate_scope`.
        :see: TargetCodeGenerator
        """
        if isinstance(schedule_type, list):
            for stype in schedule_type:
                self.register_map_dispatcher(stype, func)
            return

        if not isinstance(schedule_type, dtypes.ScheduleType):
            raise TypeError
        if not isinstance(func, target.TargetCodeGenerator):
            raise TypeError
        if schedule_type in self._map_dispatchers:
            raise ValueError("Schedule already mapped to " + str(self._map_dispatchers[schedule_type]))
        self._map_dispatchers[schedule_type] = func

    def register_array_dispatcher(self, storage_type: dtypes.StorageType, func: target.TargetCodeGenerator) -> None:
        """Registers a function that processes data allocation,
        initialization, and deinitialization. Used when calling
        ``dispatch_allocate/deallocate/initialize``.

        :param storage_type: The data storage type that triggers `func`.
        :param func: A TargetCodeGenerator object that contains an
                     implementation of data memory management functions.
        :see: TargetCodeGenerator
        """
        if isinstance(storage_type, list):
            for stype in storage_type:
                self.register_array_dispatcher(stype, func)
            return

        if not isinstance(storage_type, dtypes.StorageType):
            raise TypeError
        if not isinstance(func, target.TargetCodeGenerator):
            raise TypeError
        self._array_dispatchers[storage_type] = func

    def register_copy_dispatcher(
        self,
        src_storage: dtypes.StorageType,
        dst_storage: dtypes.StorageType,
        dst_schedule: dtypes.ScheduleType,
        func: target.TargetCodeGenerator,
        predicate: Callable | None = None,
    ) -> None:
        """Registers code generation of data-to-data (or data from/to
        tasklet, if src/dst storage is StorageType.Register) copy
        functions. Can also be target-schedule specific, or
        dst_schedule=None if the function will be invoked on any schedule.

        :param src_storage: The source data storage type that triggers
                            ``func``.
        :param dst_storage: The destination data storage type that
                            triggers ``func``.
        :param dst_schedule: An optional destination scope schedule type
                             that triggers ``func``.
        :param func: A TargetCodeGenerator object that contains an
                     implementation of ``copy_memory``.
        :param predicate: A lambda function that accepts the SDFG, state,
                          and source and destination nodes, and triggers
                          the code generator when True is returned. If
                          None, always dispatches with this dispatcher.
        :see: TargetCodeGenerator
        """

        if not isinstance(src_storage, dtypes.StorageType):
            raise TypeError
        if not isinstance(dst_storage, dtypes.StorageType):
            raise TypeError
        if dst_schedule is not None and not isinstance(dst_schedule, dtypes.ScheduleType):
            raise TypeError
        if not isinstance(func, target.TargetCodeGenerator):
            raise TypeError

        dispatcher = (src_storage, dst_storage, dst_schedule)
        if predicate is None:
            self._generic_copy_dispatchers[dispatcher] = func
            return

        if dispatcher not in self._copy_dispatchers:
            self._copy_dispatchers[dispatcher] = []

        self._copy_dispatchers[dispatcher].append((predicate, func))

    def get_state_dispatcher(self, sdfg: SDFG, state: SDFGState) -> target.TargetCodeGenerator:
        # Check if the state satisfies any predicates that delegate to a
        # specific code generator
        satisfied_dispatchers = [
            dispatcher for pred, dispatcher in self._state_dispatchers if pred(sdfg, state) is True
        ]
        num_satisfied = len(satisfied_dispatchers)
        if num_satisfied > 1:
            raise RuntimeError(
                "Multiple predicates satisfied for {}: {}".format(
                    state, ", ".join([type(x).__name__ for x in satisfied_dispatchers])
                )
            )
        elif num_satisfied == 1:
            return satisfied_dispatchers[0]

        return self._generic_state_dispatcher

    def dispatch_state(self, state: SDFGState, function_stream: CodeIOStream, callsite_stream: CodeIOStream) -> None:
        """Dispatches a code generator for an SDFG state."""

        self.defined_vars.enter_scope(state)
        disp = self.get_state_dispatcher(state.sdfg, state)
        disp.generate_state(state.sdfg, state.parent_graph, state, function_stream, callsite_stream)
        self.defined_vars.exit_scope(state)

    def dispatch_subgraph(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
        skip_entry_node: bool = False,
        skip_exit_node: bool = False,
    ):
        """Dispatches a code generator for a scope subgraph of an
        `SDFGState`."""

        start_nodes = [v for v in dfg.nodes() if len(list(dfg.predecessors(v))) == 0]

        # Mark nodes to skip in order to be able to skip
        nodes_to_skip = set()

        if skip_entry_node:
            assert len(start_nodes) == 1
            nodes_to_skip.add(start_nodes[0])

        if skip_exit_node:
            exit_node = dfg.exit_node(start_nodes[0])
            nodes_to_skip.add(exit_node)

        for v in sdutil.dfs_topological_sort(dfg, start_nodes):
            if v in nodes_to_skip:
                continue

            if isinstance(v, nodes.MapEntry):
                state = cfg.state(state_id)
                scope_subgraph = state.scope_subgraph(v)

                self.dispatch_scope(
                    v.map.schedule, sdfg, cfg, scope_subgraph, state_id, function_stream, callsite_stream
                )

                # Skip scope subgraph nodes
                nodes_to_skip.update(scope_subgraph.nodes())
            else:
                self.dispatch_node(sdfg, cfg, dfg, state_id, v, function_stream, callsite_stream)

    def get_node_dispatcher(self, sdfg: SDFG, state: SDFGState, node: nodes.Node):
        satisfied_dispatchers = [dispatcher for pred, dispatcher in self._node_dispatchers if pred(sdfg, state, node)]
        num_satisfied = len(satisfied_dispatchers)
        if num_satisfied > 1:
            raise RuntimeError(
                "Multiple predicates satisfied for {}: {}".format(
                    node, ", ".join([type(x).__name__ for x in satisfied_dispatchers])
                )
            )
        elif num_satisfied == 1:
            return satisfied_dispatchers[0]
        else:  # num_satisfied == 0
            # Otherwise use the generic code generator
            return self._generic_node_dispatcher

    def dispatch_node(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.Node,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):
        """Dispatches a code generator for a single node."""

        # If this node depends on any environments, register this for
        # generating header code later
        if isinstance(node, nodes.CodeNode):
            self._used_environments |= node.environments

        # Check if the node satisfies any predicates that delegate to a
        # specific code generator
        state = cfg.state(state_id)
        disp = self.get_node_dispatcher(sdfg, state, node)
        self._used_targets.add(disp)
        disp.generate_node(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream)

    def get_scope_dispatcher(self, schedule: dtypes.ScheduleType) -> target.TargetCodeGenerator:
        return self._map_dispatchers[schedule]

    def dispatch_scope(
        self,
        map_schedule: dtypes.ScheduleType,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        sub_dfg: StateSubgraphView,
        state_id: int,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        """Dispatches a code generator function for a scope in an SDFG
        state."""

        entry_node = sub_dfg.source_nodes()[0]
        self.defined_vars.enter_scope(entry_node)
        self._used_targets.add(self._map_dispatchers[map_schedule])
        self._map_dispatchers[map_schedule].generate_scope(
            sdfg, cfg, sub_dfg, state_id, function_stream, callsite_stream
        )
        self.defined_vars.exit_scope(entry_node)

    def get_array_dispatcher(self, storage: dtypes.StorageType) -> target.TargetCodeGenerator:
        return self._array_dispatchers[storage]

    def dispatch_allocate(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: ScopeSubgraphView,
        state_id: int,
        node: nodes.AccessNode,
        datadesc: dt.Data,
        function_stream: prettycode.CodeIOStream,
        callsite_stream: prettycode.CodeIOStream,
        declare: bool = True,
        allocate: bool = True,
    ) -> None:
        """Dispatches a code generator for data allocation."""
        self._used_targets.add(self._array_dispatchers[datadesc.storage])

        if datadesc.lifetime == dtypes.AllocationLifetime.Persistent:
            declaration_stream = CodeIOStream()
            callsite_stream = self.frame._initcode
        elif datadesc.lifetime == dtypes.AllocationLifetime.External:
            declaration_stream = CodeIOStream()
            callsite_stream = CodeIOStream()
        else:
            declaration_stream = callsite_stream

        if declare and not allocate:
            self._array_dispatchers[datadesc.storage].declare_array(
                sdfg, cfg, dfg, state_id, node, datadesc, function_stream, declaration_stream
            )
        elif allocate:
            self._array_dispatchers[datadesc.storage].allocate_array(
                sdfg, cfg, dfg, state_id, node, datadesc, function_stream, declaration_stream, callsite_stream
            )

    def dispatch_deallocate(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: ScopeSubgraphView,
        state_id: int,
        node: nodes.AccessNode,
        datadesc: dt.Data,
        function_stream: prettycode.CodeIOStream,
        callsite_stream: prettycode.CodeIOStream,
    ) -> None:
        """Dispatches a code generator for a data deallocation."""
        self._used_targets.add(self._array_dispatchers[datadesc.storage])

        if datadesc.lifetime == dtypes.AllocationLifetime.Persistent:
            callsite_stream = self.frame._exitcode
        elif datadesc.lifetime == dtypes.AllocationLifetime.External:
            return

        self._array_dispatchers[datadesc.storage].deallocate_array(
            sdfg, cfg, dfg, state_id, node, datadesc, function_stream, callsite_stream
        )

    # Dispatches copy code for a memlet
    def get_copy_dispatcher(
        self,
        src_node: nodes.CodeNode | nodes.AccessNode,
        dst_node: nodes.CodeNode | nodes.AccessNode | nodes.EntryNode,
        edge: MultiConnectorEdge[Memlet],
        sdfg: SDFG,
        state: SDFGState,
    ) -> target.TargetCodeGenerator | None:
        """
        (Internal) Returns a code generator that should be dispatched for a
        memory copy operation.
        """
        src_is_data, dst_is_data = False, False

        if isinstance(src_node, nodes.CodeNode):
            src_storage = dtypes.StorageType.Register
        else:
            src_storage = src_node.desc(sdfg).storage
            src_is_data = True

        if isinstance(dst_node, (nodes.CodeNode, nodes.EntryNode)):
            dst_storage = dtypes.StorageType.Register
        else:
            dst_storage = dst_node.desc(sdfg).storage
            dst_is_data = True

        # Skip copies to/from views where edge matches
        if src_is_data and isinstance(src_node.desc(sdfg), dt.View):
            e = sdutil.get_view_edge(state, src_node)
            if e is edge:
                return None
        if dst_is_data and isinstance(dst_node.desc(sdfg), dt.View):
            e = sdutil.get_view_edge(state, dst_node)
            if e is edge:
                return None

        if isinstance(src_node, nodes.Tasklet):
            # Special case: Copying from a tasklet to an array, schedule of
            # the copy is in the copying tasklet
            dst_schedule_node = state.entry_node(src_node)
        else:
            dst_schedule_node = state.entry_node(dst_node)

        if dst_schedule_node is not None:
            dst_schedule = dst_schedule_node.map.schedule
        else:
            dst_schedule = None

        if (src_storage, dst_storage, dst_schedule) in self._copy_dispatchers:
            disp = (src_storage, dst_storage, dst_schedule)
        elif (src_storage, dst_storage, None) in self._copy_dispatchers:
            disp = (src_storage, dst_storage, None)
        else:
            disp = None

        if disp is not None:
            # Check if the state satisfies any predicates that delegate to a
            # specific code generator
            satisfied_dispatchers = [
                dispatcher
                for pred, dispatcher in self._copy_dispatchers[disp]
                if pred(sdfg, state, src_node, dst_node) is True
            ]
        else:
            satisfied_dispatchers = []
        num_satisfied = len(satisfied_dispatchers)
        if num_satisfied > 1:
            raise RuntimeError(
                "Multiple predicates satisfied for copy: {}".format(
                    ", ".join([type(x).__name__ for x in satisfied_dispatchers])
                )
            )
        elif num_satisfied == 1:
            target = satisfied_dispatchers[0]
        # Otherwise use the generic copy dispatchers
        elif (src_storage, dst_storage, dst_schedule) in self._generic_copy_dispatchers:
            target = self._generic_copy_dispatchers[(src_storage, dst_storage, dst_schedule)]
        elif (src_storage, dst_storage, None) in self._generic_copy_dispatchers:
            target = self._generic_copy_dispatchers[(src_storage, dst_storage, None)]
        else:
            raise RuntimeError(
                f"Copy dispatcher for {str(src_storage)}->{str(dst_storage)} with schedule {str(dst_schedule)}"
                " not found"
            )

        return target

    def dispatch_copy(
        self,
        src_node: nodes.Node,
        dst_node: nodes.Node,
        edge: MultiConnectorEdge[Memlet],
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        function_stream: CodeIOStream,
        output_stream: CodeIOStream,
    ) -> None:
        """Dispatches a code generator for a memory copy operation."""
        if edge.data.is_empty():
            return
        if isinstance(src_node, nodes.AccessNode) and isinstance(dst_node, nodes.AccessNode):
            if sdutil.copies_to_itself(src_node.data, dst_node.data, edge.data):
                return
        state = cfg.state(state_id)
        target = self.get_copy_dispatcher(src_node, dst_node, edge, sdfg, state)
        if target is None:
            return

        # Dispatch copy
        self._used_targets.add(target)
        target.copy_memory(sdfg, cfg, dfg, state_id, src_node, dst_node, edge, function_stream, output_stream)

    # Dispatches definition code for a memlet that is outgoing from a tasklet
    def dispatch_output_definition(
        self,
        src_node: nodes.Node,
        dst_node: nodes.Node,
        edge,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        function_stream: CodeIOStream,
        output_stream: CodeIOStream,
    ) -> None:
        """
        Dispatches a code generator for an output memlet definition in a tasklet.
        """
        state = cfg.state(state_id)
        target = self.get_copy_dispatcher(src_node, dst_node, edge, sdfg, state)
        if target is None:
            raise ValueError(
                f"Could not dispatch copy code generator for {src_node} -> {dst_node} in state {state.label}"
            )

        # Dispatch
        self._used_targets.add(target)
        target.define_out_memlet(sdfg, cfg, dfg, state_id, src_node, dst_node, edge, function_stream, output_stream)
