# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import ast
import builtins
import ctypes
import functools
import hashlib
import linecache
import types
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Optional

import numpy as np
import sympy

from dace import data, dtypes, nodes, subsets, symbolic
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg.memlet_utils import MemletSet
from dace.sdfg.propagation import propagate_subset
from dace.sdfg.sdfg import SDFG, InterstateEdge, memlets_in_ast
from dace.sdfg.state import ControlFlowBlock, LoopRegion, SDFGState

if TYPE_CHECKING:
    from dace import SDFG
    from dace.sdfg.analysis.schedule_tree.tree_to_sdfg import StateBoundaryBehavior

INDENTATION = "  "


class UnsupportedScopeException(Exception):
    pass


@dataclass(frozen=True)
class FrontendFunctionCall:
    """
    Lightweight function-call metadata used by frontend-produced schedule trees
    to represent a call to another ``@dace.program``.
    """

    callee_name: str
    arguments: dict[str, str] = field(default_factory=dict)  # callee_param -> caller_expression


@dataclass
class ScheduleTreeNode:
    """Base class for nodes in the schedule tree."""

    parent: Optional["ScheduleTreeScope"] = field(default=None, init=False, repr=False)

    def as_string(self, indent: int = 0) -> str:
        return indent * INDENTATION + "UNSUPPORTED"

    def preorder_traversal(self) -> Iterator["ScheduleTreeNode"]:
        """
        Traverse tree nodes in a pre-order manner.
        """
        yield self

    @property
    def underlying_node(self) -> nodes.Node | None:
        """The SDFG node that this tree node represents (e.g., a tasklet or a map entry), if any."""
        return None

    @property
    def own_input_memlets(self) -> list[Memlet]:
        """The memlets that this node itself (not its children) reads. These are the memlet objects of the node, in
        contrast to :func:`input_memlets`, which returns a set of (potentially propagated) memlets."""
        return []

    @property
    def own_output_memlets(self) -> list[Memlet]:
        """The memlets that this node itself (not its children) writes. These are the memlet objects of the node. The
        targets of copies, views and references are not among them (see :func:`assigned_name`)."""
        return []

    @property
    def own_code_blocks(self) -> list[CodeBlock]:
        """The code that this node itself (not its children) evaluates outside of SDFG nodes: conditions, assigned
        values and loop headers."""
        return []

    @property
    def assigned_name(self) -> str | None:
        """The symbol or container that this node assigns by name, i.e., other than through a memlet."""
        return None

    def rename_container(self, old: str, new: str) -> None:
        """
        Replaces the name of a container in this node itself (not its children). Code that uses the name, as in
        conditions and subsets, does not change.

        :param old: The name to replace.
        :param new: The new name.
        """
        for memlet in self.own_input_memlets + self.own_output_memlets:
            if memlet.data == old:
                memlet.data = new

    def has_side_effects(self, root: Optional["ScheduleTreeRoot"] = None) -> bool:
        """
        Returns whether running this node (or any of its children) may do more than write its outputs. Such nodes may
        not be removed, run where they would not have run, run more than once, or be reordered with each other.
        Examples are callbacks, stateful libraries, code without outputs, and accesses to streams, where reading an
        element also removes it.

        :param root: An optional argument specifying the schedule tree's root. If not given,
                     the value is computed from the current tree node.
        """
        return False

    def get_root(self) -> "ScheduleTreeRoot":
        if self.parent is None:
            raise ValueError("Non-root schedule tree node has no parent.")
        return self.parent.get_root()

    def input_memlets(self, root: Optional["ScheduleTreeRoot"] = None, **kwargs: dict[str, Any]) -> MemletSet:
        """
        Returns a set of inputs for this node. For scopes, returns the union of its contents.

        :param root: An optional argument specifying the schedule tree's root. If not given,
                     the value is computed from the current tree node.
        :return: A set of memlets representing the inputs of this node.
        """
        raise NotImplementedError

    def output_memlets(self, root: Optional["ScheduleTreeRoot"] = None, **kwargs: dict[str, Any]) -> MemletSet:
        """
        Returns a set of outputs for this node. For scopes, returns the union of its contents.

        :param root: An optional argument specifying the schedule tree's root. If not given,
                     the value is computed from the current tree node.
        :return: A set of memlets representing the inputs of this node.
        """
        raise NotImplementedError

    def definite_output_memlets(self, root: Optional["ScheduleTreeRoot"] = None) -> list[Memlet]:
        """
        Returns the outputs that this node writes in every execution, as opposed to :func:`output_memlets`, which returns
        everything that it may write. A later read of these elements does not depend on nodes before this one.

        :param root: An optional argument specifying the schedule tree's root. If not given,
                     the value is computed from the current tree node.
        :return: A list of memlets, whose subsets may be smaller than, but not exceed, what is written.
        """
        root = root if root is not None else self.get_root()
        return [
            memlet
            for memlet in self.output_memlets(root)
            if not memlet.dynamic
            and memlet.wcr is None
            and memlet.subset is not None
            and not isinstance(root.containers.get(memlet.data), (data.Stream, data.Reference))
        ]


def _defined_symbols(node: ScheduleTreeNode) -> set[str]:
    """The symbols that a node or its children assign, including the variables of loops."""
    result = set()
    for inner in node.preorder_traversal():
        if isinstance(inner, AssignNode):
            result.add(inner.name)
        elif isinstance(inner, DynScopeCopyNode):
            result.add(inner.target)
        elif isinstance(inner, LoopScope) and inner.loop.loop_variable:
            result.add(inner.loop.loop_variable)
    return result


def resolve_views(memlet: Memlet, views: Mapping[str, Memlet]) -> Memlet:
    """
    Replaces a memlet on a view with a memlet on the container that is viewed.

    :param memlet: The memlet to resolve.
    :param views: A mapping from view names to a memlet on the viewed container, covering the entire view.
    :return: The resolved memlet, or the given one if it is not on a view.
    """
    visited = set()
    while memlet.data in views and memlet.data not in visited:
        visited.add(memlet.data)
        memlet = views[memlet.data]
    return memlet


def whole_container(memlet: Memlet, root: "ScheduleTreeRoot") -> Memlet:
    """A memlet that may access any element of the container that the given memlet accesses."""
    result = Memlet.from_array(memlet.data, root.containers[memlet.data], memlet.wcr)
    result.dynamic = True
    return result


class _DefiniteWrites:
    """Collects what the children of a scope write in every execution, when adding one child after the other."""

    def __init__(self, root: "ScheduleTreeRoot") -> None:
        self.root = root
        self.memlets: list[Memlet] = []
        """Written in every execution that continues after the last child."""
        self.at_end: list[Memlet] = []
        """Written in every execution of the scope, including those that leave it early."""
        self._may_leave = False
        self._branches: list[list[Memlet]] = []

    def add_child(self, child: ScheduleTreeNode) -> None:
        if isinstance(child, StateLabel):
            self.memlets, self.at_end = [], []  # Other nodes may jump here

        # Memlets from before an assignment refer to the previous value of the symbol
        defined = _defined_symbols(child)
        if defined:
            self.memlets = [memlet for memlet in self.memlets if not memlet.free_symbols & defined]
            self.at_end = [memlet for memlet in self.at_end if not memlet.free_symbols & defined]

        if isinstance(child, ViewNode):  # The name now refers to other memory
            self.memlets = [memlet for memlet in self.memlets if memlet.data != child.target]
            self.at_end = [memlet for memlet in self.at_end if memlet.data != child.target]
            return

        # A conditional writes what all of its branches write, if one of them always runs
        if isinstance(child, (IfScope, ElifScope, ElseScope)):
            if isinstance(child, IfScope):
                self._branches = []
            self._branches.append(child._definite_writes_of_children(self.root))
            new = []
            if isinstance(child, ElseScope):
                new = [
                    memlet
                    for branch in self._branches
                    for memlet in branch
                    if all(_covers(other, memlet) for other in self._branches)
                ]
        else:
            new = child.definite_output_memlets(self.root)

        self.memlets = self.memlets + new
        self._may_leave = self._may_leave or any(
            isinstance(node, (GotoNode, BreakNode, ContinueNode, ReturnNode)) for node in child.preorder_traversal()
        )
        if not self._may_leave:
            self.at_end = self.at_end + new

    def covers(self, memlet: Memlet) -> bool:
        """Whether the children write all elements of a memlet."""
        return _covers(self.memlets, memlet)


def _covers(written: list[Memlet], memlet: Memlet) -> bool:
    """Whether one of the ``written`` memlets contains all elements of a memlet."""
    if memlet.subset is None:
        return False
    for other in written:
        if other.data != memlet.data:
            continue
        if other.subset == memlet.subset:
            return True
        if not isinstance(other.subset, subsets.Range) or not isinstance(memlet.subset, subsets.Range):
            continue
        if other.subset.dims() == memlet.subset.dims() and other.subset.covers_precise(memlet.subset) is True:
            return True
    return False


def _definite_writes_in_range(
    memlets: list[Memlet], ranges: dict[str, tuple[symbolic.SymbolicType, symbolic.SymbolicType, symbolic.SymbolicType]]
) -> list[Memlet]:
    """
    Computes what the iterations of a map or loop write together.

    :param memlets: The memlets that every iteration writes.
    :param ranges: The range (start, inclusive end, step) of each parameter.
    :return: The memlets for which this is known exactly: each index has at most one parameter, plus an offset.
    """
    result = []
    for memlet in memlets:
        if not isinstance(memlet.subset, subsets.Range):
            continue
        unused = dict(ranges)
        dimensions = []
        for (begin, end, step), tile in zip(memlet.subset.ranges, memlet.subset.tile_sizes):
            names = {str(symbol) for symbol in symbolic.pystr_to_symbolic(begin).free_symbols} & ranges.keys()
            all_names = names | {
                str(symbol)
                for value in (end, step, tile)
                for symbol in symbolic.pystr_to_symbolic(value).free_symbols
                if str(symbol) in ranges
            }
            if not all_names:
                dimensions.append((begin, end, step, tile))
                continue
            if len(all_names) != 1 or begin != end or tile != 1:
                break
            (name,) = all_names
            if name not in unused:
                break  # For example, a diagonal
            offset = begin - next(symbol for symbol in begin.free_symbols if str(symbol) == name)
            if name in {str(symbol) for symbol in symbolic.pystr_to_symbolic(offset).free_symbols}:
                break
            first, last, stride = unused.pop(name)
            if (stride < 0) == True:
                if stride != -1:
                    break  # The last element depends on the number of iterations
                first, last, stride = last, first, 1
            dimensions.append((first + offset, last + offset, stride, 1))
        else:
            # If an index does not use a parameter, there may be no iteration that writes it
            if all(
                ((last - first if stride > 0 else first - last) >= 0) == True for first, last, stride in unused.values()
            ):
                result.append(Memlet(data=memlet.data, subset=subsets.Range(dimensions)))
    return result


def _renamed(values: Iterable[Any], old: str, new: str) -> list[Any]:
    """Replaces every value that is equal to a name, also in nested sequences."""
    return [
        type(value)(_renamed(value, old, new))
        if type(value) in (list, tuple)
        else new
        if isinstance(value, str) and value == old
        else value
        for value in values
    ]


@dataclass
class ContainerAccessNode(ScheduleTreeNode):
    """
    A node that reads and writes whole containers, which it refers to by name.
    """

    @property
    def read_containers(self) -> list[str]:
        """The names of the containers that this node reads."""
        raise NotImplementedError

    @property
    def written_containers(self) -> list[str]:
        """The names of the containers that this node writes."""
        return []

    def _memlets(self, names: list[str], root: Optional["ScheduleTreeRoot"]) -> list[Memlet]:
        root = root if root is not None else self.get_root()
        return [root.container_memlet(name) for name in dict.fromkeys(names) if name in root.containers]

    @property
    def own_input_memlets(self) -> list[Memlet]:
        return self._memlets(self.read_containers, None)

    @property
    def own_output_memlets(self) -> list[Memlet]:
        return self._memlets(self.written_containers, None)

    def input_memlets(self, root: Optional["ScheduleTreeRoot"] = None, **kwargs) -> MemletSet:
        return MemletSet(self._memlets(self.read_containers, root))

    def output_memlets(self, root: Optional["ScheduleTreeRoot"] = None, **kwargs) -> MemletSet:
        return MemletSet(self._memlets(self.written_containers, root))


@dataclass
class ScheduleTreeScope(ScheduleTreeNode):
    """
    A `ScheduleTreeScope` is the base class for grouping `ScheduleTreeNode`s hierarchically.

    Each scope holds a list of children and a reference to the parent.
    """

    children: list[ScheduleTreeNode]

    def __init__(self, *, children: list[ScheduleTreeNode], parent: Optional["ScheduleTreeScope"] = None) -> None:
        for child in children:
            child.parent = self

        self.children = children
        self.parent = parent

    def add_children(self, children: Iterable[ScheduleTreeNode]) -> None:
        for child in children:
            child.parent = self
            self.children.append(child)

    def add_child(self, child: ScheduleTreeNode) -> None:
        self.add_children([child])

    def as_string(self, indent: int = 0):
        if not self.children:
            return (indent + 1) * INDENTATION + "pass"
        return "\n".join([child.as_string(indent + 1) for child in self.children])

    def preorder_traversal(self) -> Iterator["ScheduleTreeNode"]:
        """
        Traverse tree nodes in a pre-order manner.
        """
        yield from super().preorder_traversal()
        for child in self.children:
            yield from child.preorder_traversal()

    def has_side_effects(self, root: Optional["ScheduleTreeRoot"] = None) -> bool:
        root = root if root is not None else self.get_root()
        return any(child.has_side_effects(root) for child in self.children)

    def _gather_memlets_in_scope(
        self,
        inputs: bool,
        root: Optional["ScheduleTreeRoot"],
        keep_locals: bool,
        propagate: dict[str, subsets.Range],
        disallow_propagation: set[str],
        hide_possibly_written: bool = False,
        **kwargs,
    ) -> MemletSet:
        root = root if root is not None else self.get_root()
        if inputs:
            kwargs["hide_possibly_written"] = hide_possibly_written

        propagate_keys = list(propagate.keys())
        propagate_values = subsets.Range(list(propagate.values())) if propagate else None

        # Any new symbol defined within this scope (e.g., symbol assignment, dynamic map range) is a new local. In loops,
        # this includes the nodes before the definition, which use its value in the next iteration.
        current_locals = set(disallow_propagation)
        if isinstance(self, (LoopScope, GBlock)):
            current_locals |= _defined_symbols(self) - propagate.keys()

        result = MemletSet()
        possibly_written = MemletSet()
        written = _DefiniteWrites(root)
        views: dict[str, Memlet] = {}

        for c in self.children:
            if isinstance(c, ViewNode):
                # Defining a view does not move data. Accesses to the view are accesses to the container it views.
                source = c.source if c.source in root.containers else c.memlet.data
                views[c.target] = resolve_views(Memlet(data=source, subset=c.memlet.subset), views)
                written.add_child(c)
                continue
            current_locals |= _defined_symbols(c)
            for memlet in c.input_memlets(root, **kwargs) if inputs else c.output_memlets(root, **kwargs):
                # Make sure read-after-write doesn't show up in inputs
                if inputs and written.covers(memlet):
                    continue
                memlet = resolve_views(memlet, views)
                if inputs and (written.covers(memlet) or (hide_possibly_written and memlet in possibly_written)):
                    continue
                if memlet.subset is None:
                    result.add(whole_container(memlet, root))
                elif keep_locals:
                    result.add(memlet)
                elif propagate:
                    result.add(
                        propagate_subset(
                            [memlet],
                            root.containers[memlet.data],
                            propagate_keys,
                            propagate_values,
                            undefined_variables=current_locals,
                            use_dst=not inputs,
                        )
                    )
                elif memlet.free_symbols & current_locals:
                    # The symbols have other values (or none) outside of this scope
                    result.add(whole_container(memlet, root))
                else:
                    result.add(memlet)

            if inputs:
                written.add_child(c)
                if hide_possibly_written:
                    possibly_written.update(resolve_views(memlet, views) for memlet in c.output_memlets(root))

        return result

    def definite_output_memlets(self, root: Optional["ScheduleTreeRoot"] = None) -> list[Memlet]:
        return self._definite_writes_of_children(root if root is not None else self.get_root())

    def _definite_writes_of_children(self, root: "ScheduleTreeRoot") -> list[Memlet]:
        """The memlets that running all children once writes, with the symbols that are defined after the children."""
        writes = _DefiniteWrites(root)
        for child in self.children:
            writes.add_child(child)
        return writes.at_end

    def input_memlets(
        self,
        root: Optional["ScheduleTreeRoot"] = None,
        keep_locals: bool = False,
        propagate: dict[str, subsets.Range] | None = None,
        disallow_propagation: set[str] | None = None,
        **kwargs,
    ) -> MemletSet:
        """
        Returns a union of the set of inputs for this scope. Propagates the memlets used in the scope if ``keep_locals``
        is set to False.

        :param root: An optional argument specifying the schedule tree's root. If not given,
                     the value is computed from the current tree node.
        :param keep_locals: If True, keeps the local symbols defined within the scope as part of the resulting memlets.
                            Otherwise, performs memlet propagation (see ``propagate`` and ``disallow_propagation``) or
                            assumes the entire container is used.
        :param propagate: An optional dictionary mapping symbols to their corresponding ranges outside of this scope.
                          For example, the range of values a for-loop may take.
                          If ``keep_locals`` is False, this dictionary will be used to create projection memlets over
                          the ranges. See :ref:`memprop` in the documentation for more information.
        :param disallow_propagation: If ``keep_locals`` is False, this optional set of strings will be considered
                                     as additional locals.
        :param hide_possibly_written: A read is not an input of the scope if a previous node in the scope writes the same
                                      elements in every execution. If True, a write that may not run, or that may
                                      write other elements, is sufficient. This gives the inputs that are certain to
                                      be read from outside of the scope.
        :return: A set of memlets representing the inputs of this scope.
        """
        return self._gather_memlets_in_scope(
            True, root, keep_locals, propagate or {}, disallow_propagation or set(), **kwargs
        )

    def output_memlets(
        self,
        root: Optional["ScheduleTreeRoot"] = None,
        keep_locals: bool = False,
        propagate: dict[str, subsets.Range] | None = None,
        disallow_propagation: set[str] | None = None,
        **kwargs,
    ) -> MemletSet:
        """
        Returns a union of the set of outputs for this scope. Propagates the memlets used in the scope if
        ``keep_locals`` is set to False.

        :param root: An optional argument specifying the schedule tree's root. If not given,
                     the value is computed from the current tree node.
        :param keep_locals: If True, keeps the local symbols defined within the scope as part of the resulting memlets.
                            Otherwise, performs memlet propagation (see ``propagate`` and ``disallow_propagation``) or
                            assumes the entire container is used.
        :param propagate: An optional dictionary mapping symbols to their corresponding ranges outside of this scope.
                          For example, the range of values a for-loop may take.
                          If ``keep_locals`` is False, this dictionary will be used to create projection memlets over
                          the ranges. See :ref:`memprop` in the documentation for more information.
        :param disallow_propagation: If ``keep_locals`` is False, this optional set of strings will be considered
                                     as additional locals.
        :return: A set of memlets representing the inputs of this scope.
        """
        return self._gather_memlets_in_scope(
            False, root, keep_locals, propagate or {}, disallow_propagation or set(), **kwargs
        )


#: The name that the code of callbacks uses for :func:`own_arrays`
OWN_ARRAYS = "dace_own_arrays"
#: The name that the code of callbacks uses for ``numpy``, which cannot refer to a variable of the program
NUMPY = "dace_numpy"


def own_arrays(value: Any) -> Any:
    """
    Copies NumPy arrays that refer to memory of a compiled program, so that Python can use them after the program freed
    it. Arrays that keep their memory alive do not change: those with memory of their own, such as arguments of the program,
    and views of the arrays that callbacks received (see :class:`dace.dtypes.ArrayHandle`).

    :param value: An array, or any other object. Arrays in lists, tuples and dictionaries are copied as well, but not
                  those in attributes of objects.
    :return: The object, or a copy if it has to change. Lists and dictionaries are modified in place.
    """
    return _own_arrays(value, {})


def _own_arrays(value: Any, visited: dict[int, Any]) -> Any:
    if id(value) in visited:
        return visited[id(value)]
    result = value
    if isinstance(value, np.ndarray):
        owner = value
        while isinstance(owner, np.ndarray) and owner.base is not None:
            owner = owner.base
        if isinstance(owner, memoryview):
            owner = owner.obj
        is_foreign = isinstance(owner, (ctypes.Array, ctypes._SimpleCData, ctypes._Pointer))
        if is_foreign and getattr(owner, "owner", None) is None:
            result = value.copy()
    elif type(value) in (list, dict):
        visited[id(value)] = value  # Can contain itself
        for key, element in list(enumerate(value) if isinstance(value, list) else value.items()):
            owned = _own_arrays(element, visited)
            if owned is not element:
                value[key] = owned
    elif type(value) is tuple:
        elements = tuple(_own_arrays(element, visited) for element in value)
        if any(new is not old for new, old in zip(elements, value)):
            result = elements
    visited[id(value)] = result
    return result


def synthesized_callback_definition(source: str, name: str) -> ast.Module | None:
    """
    Parse the source of a synthesized callback, and accept it only if it is
    shaped the way a frontend emits one: a module whose entire body is a single
    plain function definition of the expected name.

    Anything else -- an import, a second statement, a class or an ``async
    def``, a decorator or a default argument -- is not something a frontend
    synthesized, so it is rejected before any code object is produced. The
    decorator and default cases are refused for a second reason: the callable
    is built from the function's own code object (see
    :func:`build_synthesized_callback`), which would apply neither, quietly
    yielding a different function.

    :param source: The recorded source of the callback.
    :param name: The callback name the source is expected to define.
    :return: The parsed module, or ``None`` if the source is not a synthesized
             callback definition.
    """
    try:
        module = ast.parse(source)
    except SyntaxError:
        return None
    if len(module.body) != 1:
        return None
    definition = module.body[0]
    if not isinstance(definition, ast.FunctionDef) or definition.name != name:
        return None
    if definition.decorator_list or definition.args.defaults or any(definition.args.kw_defaults):
        return None
    return module


def build_synthesized_callback(source: str, name: str, namespace: dict[str, Any]) -> Callable[..., Any] | None:
    """
    Build the callable of a synthesized callback from its recorded source,
    without ever running that source.

    The module is first checked to be a lone function definition (see
    :func:`synthesized_callback_definition`), so no top-level statement of any
    other kind can even reach ``compile``. The compiled module's single nested
    code object -- the function's own body -- is then bound to ``namespace``
    with :class:`types.FunctionType`. Calling the result runs the callback
    body, and nothing else, at the point the program actually calls it.

    :param source: The recorded source of the callback.
    :param name: The callback name the source is expected to define.
    :param namespace: The globals mapping to bind the rebuilt function to. It
                      is given a ``__builtins__`` entry if it has none.
    :return: The callable, or ``None`` if the source is not a synthesized
             callback definition. Callers decide what an unbuildable callback
             means for them.
    """
    module = synthesized_callback_definition(source, name)
    if module is None:
        return None
    # Python finds the source by file name, for tracebacks and "with dace.tasklet". Different callbacks can have one name
    filename = f"<dace callback: {name}, {hashlib.sha256(source.encode()).hexdigest()[:8]}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    module_code = compile(module, filename, "exec")
    # A valid single-definition module has exactly one nested code object: the
    # function's own. Anything it defines in turn lives inside that one.
    function_code = [const for const in module_code.co_consts if isinstance(const, types.CodeType)]
    if len(function_code) != 1:
        return None
    # ``exec`` fills this in for the namespace it is handed; binding a function
    # directly does not, and a body that names any builtin would then fail to
    # resolve it -- inside the callback ABI, where nothing could report why.
    namespace.setdefault("__builtins__", builtins)
    namespace.setdefault(OWN_ARRAYS, own_arrays)
    namespace.setdefault(NUMPY, np)
    return types.FunctionType(function_code[0], namespace, name)


@dataclass
class ScheduleTreeRoot(ScheduleTreeScope):
    """
    The root of a schedule tree. This is a ``ScheduleTreeScope`` with additional information on
    the available descriptors, symbol types, and constants of the tree, aka the descriptor repository.

    Each schedule tree has only one ``ScheduleTreeRoot``. The ``ScheduleTreeRoot`` is the only ``ScheduleTreeScope``
    without a parent (because it is the root node of the tree).
    """

    name: str
    containers: dict[str, data.Data]
    symbols: Mapping[str, dtypes.typeclass | symbolic.symbol]
    constants: dict[str, tuple[data.Data, Any]]
    callback_mapping: dict[str, str]
    arg_names: list[str]
    zero_initialized: set[str]  #: Containers whose memory is zeroed when allocated
    global_code: dict[str, CodeBlock]  #: Code generated in a global scope, per target
    init_code: dict[str, CodeBlock]  #: Code generated in the initialization function, per target
    exit_code: dict[str, CodeBlock]  #: Code generated in the finalization function, per target
    #: Live Python objects implementing the tree's callbacks, keyed by callback
    #: symbol name. Populated by :meth:`materialize_callbacks` for callbacks the
    #: tree carries the source of, or by a frontend for callbacks whose callable
    #: comes from the program's closure. Not serializable: these are runtime
    #: objects, and a tree read back from disk has to materialize them again.
    callback_objects: dict[str, Any]
    #: Source code of callbacks that are not nodes of the tree, because the tree was created from an SDFG
    callback_sources: dict[str, str]

    def __init__(
        self,
        *,
        name: str,
        children: list[ScheduleTreeNode],
        containers: dict[str, data.Data] | None = None,
        symbols: Mapping[str, dtypes.typeclass | symbolic.symbol] | None = None,
        constants: dict[str, tuple[data.Data, Any]] | None = None,
        callback_mapping: dict[str, str] | None = None,
        arg_names: list[str] | None = None,
        zero_initialized: set[str] | None = None,
        global_code: dict[str, CodeBlock] | None = None,
        init_code: dict[str, CodeBlock] | None = None,
        exit_code: dict[str, CodeBlock] | None = None,
        callback_objects: dict[str, Any] | None = None,
        callback_sources: dict[str, str] | None = None,
        folded_constants: set[str] | None = None,
        resolve_write_conflicts: bool = False,
    ) -> None:
        super().__init__(children=children, parent=None)

        self.name = name
        self.containers = containers if containers is not None else dict()
        self._container_memlets: dict[str, tuple[data.Data, Any, Memlet]] = {}  #: See :meth:`container_memlet`
        self.symbols = symbols if symbols is not None else dict()
        self.constants = constants if constants is not None else dict()
        self.callback_mapping = callback_mapping if callback_mapping is not None else dict()
        self.arg_names = arg_names if arg_names is not None else list()
        self.zero_initialized = zero_initialized if zero_initialized is not None else set()
        self.global_code = global_code if global_code is not None else dict()
        self.init_code = init_code if init_code is not None else dict()
        self.exit_code = exit_code if exit_code is not None else dict()
        self.callback_objects = callback_objects if callback_objects is not None else dict()
        self.callback_sources = callback_sources if callback_sources is not None else dict()
        #: Names in :attr:`constants` a frontend already substituted at every
        #: use. They stay here because a callback's namespace is built from all
        #: constants, but they are not carried into an SDFG's constant
        #: repository, where they would be dead declarations. Empty for a tree
        #: derived from an existing SDFG, whose scalar constants are genuine.
        self.folded_constants = folded_constants if folded_constants is not None else set()
        #: Whether the conversion to an SDFG makes concurrent writes to the same element safe (see
        #: ``ResolveWriteConflicts``). A frontend sets this for programs in which maps have the meaning of loops. A tree
        #: that was created from an SDFG keeps its dataflow and schedules as they are.
        self.resolve_write_conflicts = resolve_write_conflicts

    @property
    def arrays(self) -> dict[str, data.Data]:
        """The data containers of the tree, under the name they have in an SDFG. This allows node methods that look up
        descriptors and symbols in an SDFG (e.g., ``has_side_effects``) to be called with a schedule tree root."""
        return self.containers

    def as_sdfg(
        self,
        validate: bool = True,
        simplify: bool = True,
        validate_all: bool = False,
        skip: set[str] | None = None,
        verbose: bool = False,
        state_boundary_behavior: Optional["StateBoundaryBehavior"] = None,
        in_place: bool = True,
    ) -> SDFG:
        """
        Convert this schedule tree representation (back) into an SDFG.

        :param validate: If true, validate generated SDFG.
        :param simplify: If true, simplify generated SDFG. The conversion might insert things like extra
                         empty states that can be cleaned up automatically. The value of `validate` is
                         passed on to `simplify()`.
        :param validate_all: When simplifying, validate all intermediate SDFGs. Unused if simplify is False.
        :param skip: Set of names of simplify passes to skip. Unused if simplify is False.
        :param verbose: Turn on verbose logging of simplify. Unused if simplify is False.
        :param state_boundary_behavior: How state boundaries (e.g., due to write-after-write) are converted, see
                                        ``tree_to_sdfg.StateBoundaryBehavior``. Defaults to state transitions.
        :param in_place: If True, this schedule tree is modified in-place during the conversion. Otherwise, a copy
                         is converted and this tree is left unchanged.

        :return: SDFG version of this schedule tree.
        """
        from dace.sdfg.analysis.schedule_tree import tree_to_sdfg as t2s  # Avoid import loop

        if state_boundary_behavior is None:
            state_boundary_behavior = t2s.StateBoundaryBehavior.STATE_TRANSITION
        sdfg = t2s.from_schedule_tree(self, state_boundary_behavior, in_place=in_place)

        if validate:
            sdfg.validate()

        if simplify:
            skip = set() if skip is None else skip
            sdfg.simplify(validate=validate, validate_all=validate_all, verbose=verbose, skip=skip)

        return sdfg

    def materialize_callbacks(self, force: bool = False) -> dict[str, Any]:
        """
        Build the Python callables of this tree's :class:`PythonCodeNode`\\ s
        from their outlined scaffolding and record them in
        :attr:`callback_objects`, ready to be passed as call arguments of the
        converted SDFG (``SDFG.callback_objects`` does exactly that).

        A callback node carries its own source; the namespace it executes in is
        the tree's constant repository, which holds every free global the
        callback code references. Callbacks that already have an object are
        left alone unless ``force`` is given, so a callable supplied by a
        frontend (the original function it detected, rather than a synthesized
        wrapper) always wins.

        :param force: If True, re-materialize callbacks that already have an
                      object.
        :return: The tree's callback objects, keyed by callback symbol name.
        """
        namespace = {name: value for name, (_, value) in self.constants.items()}
        for node in self.preorder_traversal():
            if not isinstance(node, PythonCodeNode):
                continue
            name = node.outlined_function_name
            if name is None:
                continue
            if name in self.callback_objects and not force:
                continue
            # Each callback gets its own globals mapping: the outlined runs are
            # independent, and they chain through their I/O containers, not
            # through a shared namespace.
            environment = dict(namespace)
            callback = build_synthesized_callback(node.outlined_function_code, name, environment)
            if callback is None:
                raise ValueError(
                    f'Callback "{name}" cannot be materialized: its recorded code is not a definition '
                    f'of "{name}", which is the only shape a synthesized callback takes. Its code is:\n'
                    f"{node.outlined_function_code}"
                )
            self.callback_objects[name] = callback
        return self.callback_objects

    def get_root(self) -> "ScheduleTreeRoot":
        return self

    def container_memlet(self, name: str) -> Memlet:
        """
        A memlet of an entire container.

        All nodes that access the container share the memlet, so it must not be modified. A new one is created if the
        container changes.
        """
        descriptor = self.containers[name]
        existing = self._container_memlets.get(name)
        if existing is None or existing[0] is not descriptor or existing[1] is not descriptor.shape:
            existing = descriptor, descriptor.shape, Memlet.from_array(name, descriptor)
            self._container_memlets[name] = existing
        return existing[2]


@dataclass
class ControlFlowScope(ScheduleTreeScope):
    def __init__(self, *, children: list[ScheduleTreeNode], parent: ScheduleTreeScope | None = None) -> None:
        super().__init__(children=children, parent=parent)


@dataclass
class FunctionCallScope(ControlFlowScope):
    """
    Represents a call to another ``@dace.program`` whose schedule tree body
    is inlined as children of this scope.

    A :class:`ReturnNode` inside this scope exits the scope (the inlined
    callee), not the surrounding program.
    """

    call: FrontendFunctionCall = field(default_factory=lambda: FrontendFunctionCall(""))

    def as_string(self, indent: int = 0):
        args = ", ".join(f"{k}={v}" for k, v in self.call.arguments.items())
        result = indent * INDENTATION + f"call {self.call.callee_name}({args}):\n"
        return result + super().as_string(indent)


@dataclass
class NamedRegionScope(ControlFlowScope):
    """
    A labeled grouping of statements, corresponding to a :class:`~dace.sdfg.state.NamedRegion` in the SDFG.

    The label carries no semantics -- the region groups its children for readability, profiling, and transformation
    targeting -- so the scope is transparent to everything except the code that reproduces it.
    """

    label: str = ""

    def __init__(
        self, *, label: str = "", children: list[ScheduleTreeNode], parent: ScheduleTreeScope | None = None
    ) -> None:
        super().__init__(children=children, parent=parent)
        self.label = label

    def as_string(self, indent: int = 0):
        result = indent * INDENTATION + f'named region "{self.label}":\n'
        return result + super().as_string(indent)


@dataclass
class SDFGCallNode(ContainerAccessNode):
    """
    Represents a call to an SDFG-valued callee that remains explicit in the
    schedule tree instead of being inlined structurally.
    """

    sdfg: "SDFG"
    call: FrontendFunctionCall = field(default_factory=lambda: FrontendFunctionCall(""))
    return_targets: list[str] = field(default_factory=list)
    #: Whether only this node uses the SDFG. An in-place conversion of the tree then uses it without copying it.
    owns_sdfg: bool = False

    def as_string(self, indent: int = 0):
        args = ", ".join(f"{k}={v}" for k, v in self.call.arguments.items())
        call = f"sdfg_call {self.call.callee_name}({args})"
        if not self.return_targets:
            return indent * INDENTATION + call
        targets = ", ".join(self.return_targets)
        return indent * INDENTATION + f"{targets} = {call}"

    @functools.cached_property
    def _callee_accesses(self) -> tuple[set[str], set[str], list[str]]:
        """The containers that the callee reads and writes, and its global arrays, which have the same name here."""
        reads, writes = self.sdfg.read_and_write_sets()
        global_arrays = [
            name
            for name, descriptor in self.sdfg.arrays.items()
            if not descriptor.transient and not name.startswith("__return") and name not in self.call.arguments
        ]
        return reads, writes, global_arrays

    @property
    def read_containers(self) -> list[str]:
        # A container that is only written must not appear here. Otherwise, the conversion to an SDFG would assume that
        # the call is ordered after previous writes of the container by the dataflow
        reads, writes, global_arrays = self._callee_accesses
        arguments = [value for name, value in self.call.arguments.items() if name in reads or name not in writes]
        return arguments + [name for name in global_arrays if name in reads]

    @property
    def written_containers(self) -> list[str]:
        _, writes, global_arrays = self._callee_accesses
        arguments = [value for name, value in self.call.arguments.items() if name in writes]
        return arguments + [name for name in global_arrays if name in writes] + self.return_targets

    @property
    def own_code_blocks(self) -> list[CodeBlock]:
        containers = self.get_root().containers
        return [CodeBlock(value) for value in self.call.arguments.values() if value not in containers]

    def rename_container(self, old: str, new: str) -> None:
        arguments = {name: new if value == old else value for name, value in self.call.arguments.items()}
        self.call = FrontendFunctionCall(self.call.callee_name, arguments)
        self.return_targets = _renamed(self.return_targets, old, new)

    def definite_output_memlets(self, root: ScheduleTreeRoot | None = None) -> list[Memlet]:
        return self._memlets(self.return_targets, root)  # The callee may write its arguments in part

    def has_side_effects(self, root: ScheduleTreeRoot | None = None) -> bool:
        return any(
            isinstance(node, nodes.CodeNode) and node.has_side_effects(parent.sdfg)
            for node, parent in self.sdfg.all_nodes_recursive()
        )


@dataclass
class DataflowScope(ScheduleTreeScope):
    node: nodes.EntryNode
    state: SDFGState | None = None

    def __init__(
        self,
        *,
        node: nodes.EntryNode,
        children: list[ScheduleTreeNode],
        parent: ScheduleTreeScope | None = None,
        state: SDFGState | None = None,
    ) -> None:
        super().__init__(children=children, parent=parent)

        self.node = node
        self.state = state

    @property
    def underlying_node(self) -> nodes.EntryNode:
        return self.node


@dataclass
class GBlock(ControlFlowScope):
    """
    General control flow block. Contains a list of states
    that can run in arbitrary order based on edges (gotos).
    Normally contains irreducible control flow.
    """

    def __init__(self, *, children: list[ScheduleTreeNode], parent: ScheduleTreeScope | None = None) -> None:
        super().__init__(children=children, parent=parent)

    def definite_output_memlets(self, root: ScheduleTreeRoot | None = None) -> list[Memlet]:
        return []  # Any of the blocks may not run

    def as_string(self, indent: int = 0):
        result = indent * INDENTATION + "gblock:\n"
        return result + super().as_string(indent)


@dataclass
class StateLabel(ScheduleTreeNode):
    """
    A label that can be the target of a ``GotoNode``.
    """

    state: ControlFlowBlock | str  #: The labeled control flow block, or the name of a label without a block

    @property
    def name(self) -> str:
        """The name of the label, which is used as the target of gotos."""
        return self.state if isinstance(self.state, str) else self.state.label

    def as_string(self, indent: int = 0):
        return indent * INDENTATION + f"label {self.name}:"

    def input_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet()

    def output_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet()


@dataclass
class GotoNode(ScheduleTreeNode):
    target: str | None = None  #: If None, equivalent to "goto exit" or "return"

    def as_string(self, indent: int = 0):
        name = self.target or "exit"
        return indent * INDENTATION + f"goto {name}"

    def input_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet()

    def output_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet()


@dataclass
class AssignNode(ScheduleTreeNode):
    """
    Represents a symbol assignment that is not part of a structured control flow block.
    """

    name: str
    value: CodeBlock
    edge: InterstateEdge | None = None

    def as_string(self, indent: int = 0):
        return indent * INDENTATION + f"assign {self.name} = {self.value.as_string}"

    @property
    def own_code_blocks(self) -> list[CodeBlock]:
        return [self.value]

    @property
    def assigned_name(self) -> str:
        return self.name

    def input_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        root = root if root is not None else self.get_root()
        return MemletSet(self.edge.get_read_memlets(root.containers, include_scalars=True))

    def output_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet()


@dataclass
class PythonCodeNode(ContainerAccessNode):
    """
    Statements that run in Python.

    The code is the body of a function. The names it uses are its parameters and results, so that they do not depend on
    the names of the containers.
    """

    code: CodeBlock
    reason: str
    #: The container or symbol that each name in ``inputs``, ``outputs`` and ``symbols`` refers to.
    names: dict[str, str] = field(default_factory=dict)
    inputs: list[str] = field(default_factory=list)  #: Names of containers that the code reads
    outputs: list[str] = field(default_factory=list)  #: Names of containers that the code assigns
    symbols: list[str] = field(default_factory=list)  #: Names of symbols that the code reads
    #: The types of inputs that are NumPy scalars, instead of Python numbers with the same C type (``"float64"``)
    numpy_scalars: dict[str, str] = field(default_factory=dict)
    #: The function and the type hint that define the type of a name in ``outputs``, for errors if a value has another type
    result_hints: dict[str, tuple[str, str]] = field(default_factory=dict)
    modifies_arrays: bool = True  #: Whether the code may modify the contents of its input arrays
    #: Containers that the code may access without receiving them as an argument (see ``frontend.conservative_callbacks``)
    reachable_arrays: list[str] = field(default_factory=list)
    outlined_function_name: str | None = None

    @property
    def input_names(self) -> list[str]:
        """The containers that are passed to the callback."""
        return [self.names[name] for name in self.inputs]

    @property
    def output_names(self) -> list[str]:
        """The containers that the results of the callback are written to."""
        return [self.names[name] for name in self.outputs]

    @property
    def symbol_names(self) -> list[str]:
        """The symbols that are passed to the callback."""
        return [self.names[name] for name in self.symbols]

    @property
    def outlined_function_code(self) -> str:
        """The definition of the function that runs the code."""
        parameters = ", ".join(self.inputs + self.symbols)
        result = f"return {', '.join(self.outputs)}" if self.outputs else "pass"
        definition = ast.parse(f"def {self.outlined_function_name}({parameters}): {result}")
        conversions = [f"{name} = {NUMPY}.{dtype}({name})" for name, dtype in self.numpy_scalars.items()]
        definition.body[0].body[:0] = ast.parse("\n".join(conversions)).body + self.code.code
        if self.result_hints:  # As the documentation, which is a part of the source code and of the function
            hints = [self.result_hints.get(name) for name in self.outputs]
            definition.body[0].body.insert(0, ast.Expr(ast.Constant(f"{dtypes.callback.RESULT_HINTS}{hints!r}")))
        # In contrast to ``astutils.unparse``, this supports all of Python, such as f-strings and ``match``
        return ast.unparse(definition)

    @property
    def modified_arrays(self) -> list[str]:
        """The arrays that the callback may modify in place."""
        if not self.modifies_arrays:
            return []
        containers = self.get_root().containers
        return [name for name in self.read_containers if isinstance(containers[name], data.Array)]

    @property
    def read_containers(self) -> list[str]:
        return list(dict.fromkeys(self.input_names + self.reachable_arrays))

    @property
    def written_containers(self) -> list[str]:
        return self.output_names + self.modified_arrays

    @property
    def own_code_blocks(self) -> list[CodeBlock]:
        return [CodeBlock(name) for name in self.symbol_names]  # The code itself uses names of its own

    def rename_container(self, old: str, new: str) -> None:
        self.names = {name: new if container == old else container for name, container in self.names.items()}
        self.reachable_arrays = _renamed(self.reachable_arrays, old, new)

    def definite_output_memlets(self, root: ScheduleTreeRoot | None = None) -> list[Memlet]:
        return self._memlets(self.output_names, root)  # Arrays may be modified in part

    def has_side_effects(self, root: ScheduleTreeRoot | None = None) -> bool:
        return True


@dataclass
class PythonCallbackNode(PythonCodeNode):
    """
    Python code that cannot be represented in the dataflow model and must be
    executed via native Python callback at runtime.
    """

    def as_string(self, indent: int = 0):
        return (
            indent * INDENTATION
            + f'python_callback "{self.reason}" {{\n'
            + "\n".join((indent + 1) * INDENTATION + line for line in self.code.as_string.splitlines())
            + f"\n{indent * INDENTATION}}}"
        )


@dataclass
class RaiseNode(PythonCodeNode):
    """
    Raises an exception without a callback. The program only stores the values of the inputs, which are scalars and
    symbols, and the Python code that creates the exception runs after the program returned.

    The generated code leaves the program, or the iteration of a map, after this node. The :class:`ReturnNode` that follows
    it outside of maps shows this to analyses.
    """

    description: str = ""  #: The original statement and its location, for programs that Python does not call

    @property
    def outlined_function_code(self) -> str:
        definition = ast.parse(super().outlined_function_code)
        definition.body[0].body.insert(0, ast.Expr(ast.Constant(self.description)))
        return ast.unparse(definition)

    def as_string(self, indent: int = 0):
        return "\n".join(indent * INDENTATION + line for line in self.code.as_string.splitlines())


@dataclass
class ReturnNode(ContainerAccessNode):
    """
    Explicit return node used by source frontends before lowering returns to a
    backend-specific representation.
    """

    values: list[str] = field(default_factory=list)
    """
    If non-empty, represents the return value(s) of this return statement as a list of data descriptor names.
    """

    def as_string(self, indent: int = 0):
        if not self.values:
            return indent * INDENTATION + "return"
        joined = ", ".join(self.values)
        return indent * INDENTATION + f"return {joined}"

    @property
    def read_containers(self) -> list[str]:
        return self.values

    def rename_container(self, old: str, new: str) -> None:
        self.values = _renamed(self.values, old, new)


@dataclass
class LoopScope(ControlFlowScope):
    """
    General loop scope (representing a loop region).
    """

    loop: LoopRegion

    def __init__(
        self, *, loop: LoopRegion, children: list[ScheduleTreeNode], parent: ScheduleTreeScope | None = None
    ) -> None:
        super().__init__(children=children, parent=parent)

        self.loop = loop

    @property
    def own_code_blocks(self) -> list[CodeBlock]:
        return self.loop.get_meta_codeblocks()

    def definite_output_memlets(self, root: ScheduleTreeRoot | None = None) -> list[Memlet]:
        return []  # The loop may have no iterations

    def as_string(self, indent: int = 0):
        loop = self.loop
        variant = loop_variant(loop)
        if variant == "do-for-uncond-increment":
            pre_header = indent * INDENTATION + f"{loop.init_statement.as_string}\n"
            header = indent * INDENTATION + "do:\n"
            pre_footer = (indent + 1) * INDENTATION + f"{loop.update_statement.as_string}\n"
            footer = indent * INDENTATION + f"while {loop.loop_condition.as_string}"
            return pre_header + header + super().as_string(indent) + "\n" + pre_footer + footer

        if variant == "do-for":
            pre_header = indent * INDENTATION + f"{loop.init_statement.as_string}\n"
            header = indent * INDENTATION + "while True:\n"
            pre_footer = (indent + 1) * INDENTATION + f"if (not {loop.loop_condition.as_string}):\n"
            pre_footer += (indent + 2) * INDENTATION + "break\n"
            footer = (indent + 1) * INDENTATION + f"{loop.update_statement.as_string}\n"
            return pre_header + header + super().as_string(indent) + "\n" + pre_footer + footer

        if variant in ["for", "while", "do-while"]:
            return super().as_string(indent)

        raise NotImplementedError(f"Unknown LoopRegion variant '{variant}.")


@dataclass
class ForScope(LoopScope):
    """Specialized LoopScope for for-loops."""

    def __init__(
        self, *, loop: LoopRegion, children: list[ScheduleTreeNode], parent: ScheduleTreeScope | None = None
    ) -> None:
        super().__init__(loop=loop, children=children, parent=parent)

    def as_string(self, indent: int = 0) -> str:
        init_statement = self.loop.init_statement.as_string
        condition = self.loop.loop_condition.as_string
        update_statement = self.loop.update_statement.as_string
        result = indent * INDENTATION + f"for {init_statement}; {condition}; {update_statement}:\n"
        return result + super().as_string(indent)

    def input_memlets(
        self,
        root: ScheduleTreeRoot | None = None,
        keep_locals: bool = False,
        propagate: dict[str, subsets.Range] | None = None,
        disallow_propagation: set[str] | None = None,
        **kwargs,
    ) -> MemletSet:
        root = root if root is not None else self.get_root()

        result = MemletSet()
        result.update(self.loop.get_meta_read_memlets(arrays=root.containers))

        # If loop range is well-formed, use it in propagation
        range = _loop_range(self.loop)
        if range is not None:
            propagate = {self.loop.loop_variable: range}
        else:
            propagate = None

        result.update(super().input_memlets(root, propagate=propagate, **kwargs))
        return result

    def output_memlets(
        self,
        root: ScheduleTreeRoot | None = None,
        keep_locals: bool = False,
        propagate: dict[str, subsets.Range] | None = None,
        disallow_propagation: set[str] | None = None,
        **kwargs,
    ) -> MemletSet:

        # If loop range is well-formed, use it in propagation
        range = _loop_range(self.loop)
        if range is not None:
            propagate = {self.loop.loop_variable: range}
        else:
            propagate = None

        return super().output_memlets(root, propagate=propagate, **kwargs)

    def definite_output_memlets(self, root: ScheduleTreeRoot | None = None) -> list[Memlet]:
        range = _loop_range(self.loop)
        if range is None or any(
            isinstance(node, (BreakNode, GotoNode, ReturnNode)) for node in self.preorder_traversal()
        ):
            return []
        return _definite_writes_in_range(
            self._definite_writes_of_children(root if root is not None else self.get_root()),
            {self.loop.loop_variable: range},
        )


@dataclass
class WhileScope(LoopScope):
    """Specialized LoopScope for while-loops."""

    def __init__(
        self, *, loop: LoopRegion, children: list[ScheduleTreeNode], parent: ScheduleTreeScope | None = None
    ) -> None:
        super().__init__(loop=loop, children=children, parent=parent)

    def as_string(self, indent: int = 0) -> str:
        condition = self.loop.loop_condition.as_string
        result = indent * INDENTATION + f"while {condition}:\n"
        return result + super().as_string(indent)

    def input_memlets(
        self,
        root: ScheduleTreeRoot | None = None,
        keep_locals: bool = False,
        propagate: dict[str, subsets.Range] | None = None,
        disallow_propagation: set[str] | None = None,
        **kwargs,
    ) -> MemletSet:
        root = root if root is not None else self.get_root()

        result = MemletSet()
        result.update(self.loop.get_meta_read_memlets(arrays=root.containers))
        result.update(super().input_memlets(root, **kwargs))
        return result


@dataclass
class DoWhileScope(LoopScope):
    """Specialized LoopScope for do-while-loops"""

    def __init__(
        self, *, loop: LoopRegion, children: list[ScheduleTreeNode], parent: ScheduleTreeScope | None = None
    ) -> None:
        super().__init__(loop=loop, children=children, parent=parent)

    def as_string(self, indent: int = 0) -> str:
        header = indent * INDENTATION + "do:\n"
        footer = indent * INDENTATION + f"while {self.loop.loop_condition.as_string}"
        return header + super().as_string(indent) + "\n" + footer

    def definite_output_memlets(self, root: ScheduleTreeRoot | None = None) -> list[Memlet]:
        # The body runs at least once
        return self._definite_writes_of_children(root if root is not None else self.get_root())

    def input_memlets(
        self,
        root: ScheduleTreeRoot | None = None,
        keep_locals: bool = False,
        propagate: dict[str, subsets.Range] | None = None,
        disallow_propagation: set[str] | None = None,
        **kwargs,
    ) -> MemletSet:
        root = root if root is not None else self.get_root()

        result = MemletSet()
        result.update(self.loop.get_meta_read_memlets(arrays=root.containers))
        result.update(super().input_memlets(root, **kwargs))
        return result


@dataclass
class IfScope(ControlFlowScope):
    """
    If branch scope.
    """

    condition: CodeBlock

    def __init__(
        self, *, condition: CodeBlock, children: list[ScheduleTreeNode], parent: ScheduleTreeScope | None = None
    ) -> None:
        super().__init__(children=children, parent=parent)

        self.condition = condition

    @property
    def own_code_blocks(self) -> list[CodeBlock]:
        return [self.condition]

    def definite_output_memlets(self, root: ScheduleTreeRoot | None = None) -> list[Memlet]:
        return []  # See ``_DefiniteWrites`` for conditionals with an else branch

    def as_string(self, indent: int = 0):
        result = indent * INDENTATION + f"if {self.condition.as_string}:\n"
        return result + super().as_string(indent)

    def input_memlets(
        self,
        root: ScheduleTreeRoot | None = None,
        keep_locals: bool = False,
        propagate: dict[str, subsets.Range] | None = None,
        disallow_propagation: set[str] | None = None,
        **kwargs,
    ) -> MemletSet:
        root = root if root is not None else self.get_root()
        result = MemletSet()
        result.update(memlets_in_ast(self.condition.code[0], root.containers, include_scalars=True))
        result.update(super().input_memlets(root, **kwargs))
        return result


@dataclass
class StateIfScope(IfScope):
    """
    A special class of an if scope in general blocks for if statements that are part of a state transition.
    """

    def __init__(
        self, *, condition: CodeBlock, children: list[ScheduleTreeNode], parent: ScheduleTreeScope | None = None
    ) -> None:
        super().__init__(condition=condition, children=children, parent=parent)

    def as_string(self, indent: int = 0):
        result = indent * INDENTATION + f"stateif {self.condition.as_string}:\n"
        return result + super(IfScope, self).as_string(indent)


@dataclass
class BreakNode(ScheduleTreeNode):
    """
    Represents a break statement.
    """

    def as_string(self, indent: int = 0):
        return indent * INDENTATION + "break"

    def input_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet()

    def output_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet()


@dataclass
class ContinueNode(ScheduleTreeNode):
    """
    Represents a continue statement.
    """

    def as_string(self, indent: int = 0):
        return indent * INDENTATION + "continue"

    def input_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet()

    def output_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet()


@dataclass
class ElifScope(ControlFlowScope):
    """
    Else-if branch scope.
    """

    condition: CodeBlock

    def __init__(
        self, *, condition: CodeBlock, children: list[ScheduleTreeNode], parent: ScheduleTreeScope | None = None
    ) -> None:
        super().__init__(children=children, parent=parent)

        self.condition = condition

    @property
    def own_code_blocks(self) -> list[CodeBlock]:
        return [self.condition]

    def definite_output_memlets(self, root: ScheduleTreeRoot | None = None) -> list[Memlet]:
        return []  # See ``_DefiniteWrites``

    def as_string(self, indent: int = 0):
        result = indent * INDENTATION + f"elif {self.condition.as_string}:\n"
        return result + super().as_string(indent)

    def input_memlets(
        self,
        root: ScheduleTreeRoot | None = None,
        keep_locals: bool = False,
        propagate: dict[str, subsets.Range] | None = None,
        disallow_propagation: set[str] | None = None,
        **kwargs,
    ) -> MemletSet:
        root = root if root is not None else self.get_root()
        result = MemletSet()
        result.update(memlets_in_ast(self.condition.code[0], root.containers, include_scalars=True))
        result.update(super().input_memlets(root, **kwargs))
        return result


@dataclass
class ElseScope(ControlFlowScope):
    """
    Else branch scope.
    """

    def __init__(self, *, children: list[ScheduleTreeNode], parent: ScheduleTreeScope | None = None) -> None:
        super().__init__(children=children, parent=parent)

    def definite_output_memlets(self, root: ScheduleTreeRoot | None = None) -> list[Memlet]:
        return []  # See ``_DefiniteWrites``

    def as_string(self, indent: int = 0):
        result = indent * INDENTATION + "else:\n"
        return result + super().as_string(indent)


@dataclass
class MapScope(DataflowScope):
    """
    Map scope.
    """

    node: nodes.MapEntry

    def __init__(
        self,
        *,
        node: nodes.MapEntry,
        children: list[ScheduleTreeNode],
        parent: ScheduleTreeScope | None = None,
        state: SDFGState | None = None,
    ) -> None:
        super().__init__(node=node, state=state, children=children, parent=parent)

    def as_string(self, indent: int = 0):
        rangestr = ", ".join(subsets.Range.dim_to_string(d) for d in self.node.map.range)
        result = indent * INDENTATION + f"map {', '.join(self.node.map.params)} in [{rangestr}]:\n"
        return result + super().as_string(indent)

    def input_memlets(
        self,
        root: ScheduleTreeRoot | None = None,
        keep_locals: bool = False,
        propagate: dict[str, subsets.Range] | None = None,
        disallow_propagation: set[str] | None = None,
        **kwargs,
    ) -> MemletSet:
        return super().input_memlets(root, propagate=dict(zip(self.node.map.params, self.node.map.range)), **kwargs)

    def output_memlets(
        self,
        root: ScheduleTreeRoot | None = None,
        keep_locals: bool = False,
        propagate: dict[str, subsets.Range] | None = None,
        disallow_propagation: set[str] | None = None,
        **kwargs,
    ) -> MemletSet:
        return super().output_memlets(root, propagate=dict(zip(self.node.map.params, self.node.map.range)), **kwargs)

    def definite_output_memlets(self, root: ScheduleTreeRoot | None = None) -> list[Memlet]:
        ranges = dict(zip(self.node.map.params, self.node.map.range))
        return _definite_writes_in_range(super().definite_output_memlets(root), ranges)


@dataclass
class ConsumeScope(DataflowScope):
    """
    Consume scope.
    """

    node: nodes.ConsumeEntry

    def __init__(
        self,
        *,
        node: nodes.ConsumeEntry,
        children: list[ScheduleTreeNode],
        parent: ScheduleTreeScope | None = None,
        state: SDFGState | None = None,
    ) -> None:
        super().__init__(node=node, state=state, children=children, parent=parent)

    def definite_output_memlets(self, root: ScheduleTreeRoot | None = None) -> list[Memlet]:
        return []  # The stream may be empty

    def as_string(self, indent: int = 0):
        consume = self.node.consume
        # The condition is a stop condition; without one, consumption ends at quiescence
        cond = "quiescence" if consume.condition is None else consume.condition.as_string
        result = indent * INDENTATION + f"consume (PE {consume.pe_index} out of {consume.num_pes}) until {cond}:\n"
        return result + super().as_string(indent)

    def has_side_effects(self, root: ScheduleTreeRoot | None = None) -> bool:
        return True  # Removes elements from a stream


def _accesses_stream(memlets: Iterable[Memlet], root: ScheduleTreeRoot) -> bool:
    """Returns whether any of the memlets reads or writes a stream."""
    return any(isinstance(root.containers.get(memlet.data), data.Stream) for memlet in memlets)


@dataclass
class TaskletNode(ScheduleTreeNode):
    node: nodes.Tasklet
    in_memlets: dict[str, Memlet]
    out_memlets: dict[str, Memlet]

    @property
    def underlying_node(self) -> nodes.Tasklet:
        return self.node

    @property
    def own_input_memlets(self) -> list[Memlet]:
        return list(self.in_memlets.values())

    @property
    def own_output_memlets(self) -> list[Memlet]:
        return list(self.out_memlets.values())

    def has_side_effects(self, root: ScheduleTreeRoot | None = None) -> bool:
        root = root if root is not None else self.get_root()
        return (
            not self.out_memlets
            or self.node.has_side_effects(root)
            or _accesses_stream(self.own_input_memlets + self.own_output_memlets, root)
        )

    def as_string(self, indent: int = 0):
        in_memlets = ", ".join(f"{v}" for v in self.in_memlets.values())
        out_memlets = ", ".join(f"{v}" for v in self.out_memlets.values())
        if not out_memlets:
            return indent * INDENTATION + f"tasklet({in_memlets})"
        return indent * INDENTATION + f"{out_memlets} = tasklet({in_memlets})"

    def input_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet(self.in_memlets.values())

    def output_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet(self.out_memlets.values())


@dataclass
class LibraryCall(ScheduleTreeNode):
    node: nodes.LibraryNode
    in_memlets: dict[str, Memlet] | set[Memlet]
    out_memlets: dict[str, Memlet] | set[Memlet]

    @property
    def underlying_node(self) -> nodes.LibraryNode:
        return self.node

    @property
    def own_input_memlets(self) -> list[Memlet]:
        return list(self.in_memlets) if isinstance(self.in_memlets, set) else list(self.in_memlets.values())

    @property
    def own_output_memlets(self) -> list[Memlet]:
        return list(self.out_memlets) if isinstance(self.out_memlets, set) else list(self.out_memlets.values())

    def has_side_effects(self, root: ScheduleTreeRoot | None = None) -> bool:
        root = root if root is not None else self.get_root()
        return (
            not self.out_memlets
            or self.node.has_side_effects(root)
            or _accesses_stream(self.own_input_memlets + self.own_output_memlets, root)
        )

    def as_string(self, indent: int = 0):
        if isinstance(self.in_memlets, set):
            in_memlets = ", ".join(f"{v}" for v in self.in_memlets)
        else:
            in_memlets = ", ".join(f"{v}" for v in self.in_memlets.values())
        if isinstance(self.out_memlets, set):
            out_memlets = ", ".join(f"{v}" for v in self.out_memlets)
        else:
            out_memlets = ", ".join(f"{v}" for v in self.out_memlets.values())
        libname = type(self.node).__name__
        own_properties = ", ".join(
            f"{k}={getattr(self.node, k)}"
            for k, v in self.node.__properties__.items()
            if v.owner not in {nodes.Node, nodes.CodeNode, nodes.LibraryNode}
        )
        call = f"library {libname}[{own_properties}]({in_memlets})"
        if not out_memlets:
            return indent * INDENTATION + call
        return indent * INDENTATION + f"{out_memlets} = {call}"

    def input_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        if isinstance(self.in_memlets, set):
            return MemletSet(self.in_memlets)
        return MemletSet(self.in_memlets.values())

    def output_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        if isinstance(self.out_memlets, set):
            return MemletSet(self.out_memlets)
        return MemletSet(self.out_memlets.values())


@dataclass
class CopyNode(ScheduleTreeNode):
    target: str
    memlet: Memlet

    @property
    def own_input_memlets(self) -> list[Memlet]:
        return [self.memlet]

    @property
    def assigned_name(self) -> str:
        return self.target

    def rename_container(self, old: str, new: str) -> None:
        super().rename_container(old, new)
        if self.target == old:
            self.target = new

    def has_side_effects(self, root: ScheduleTreeRoot | None = None) -> bool:
        root = root if root is not None else self.get_root()
        return _accesses_stream([self.memlet], root) or isinstance(root.containers.get(self.target), data.Stream)

    def as_string(self, indent: int = 0):
        if self.memlet.other_subset is not None and any(s != 0 for s in self.memlet.other_subset.min_element()):
            offset = f"[{self.memlet.other_subset}]"
        else:
            offset = ""
        if self.memlet.wcr is not None:
            wcr = f" with {self.memlet.wcr}"
        else:
            wcr = ""

        return indent * INDENTATION + f"{self.target}{offset} = copy {self.memlet.data}[{self.memlet.subset}]{wcr}"

    def input_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet({self.memlet})

    def output_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        root = root if root is not None else self.get_root()
        if self.memlet.other_subset is not None:
            return MemletSet({Memlet(data=self.target, subset=self.memlet.other_subset, wcr=self.memlet.wcr)})

        return MemletSet({Memlet.from_array(self.target, root.containers[self.target], self.memlet.wcr)})


@dataclass
class DynScopeCopyNode(ScheduleTreeNode):
    """
    A special case of a copy node that is used in dynamic scope inputs (e.g., dynamic map ranges).
    """

    target: str
    memlet: Memlet

    @property
    def own_input_memlets(self) -> list[Memlet]:
        return [self.memlet]

    @property
    def assigned_name(self) -> str:
        return self.target

    def rename_container(self, old: str, new: str) -> None:
        super().rename_container(old, new)
        if self.target == old:
            self.target = new

    def has_side_effects(self, root: ScheduleTreeRoot | None = None) -> bool:
        root = root if root is not None else self.get_root()
        return _accesses_stream([self.memlet], root) or isinstance(root.containers.get(self.target), data.Stream)

    def as_string(self, indent: int = 0):
        return indent * INDENTATION + f"{self.target} = dscopy {self.memlet.data}[{self.memlet.subset}]"

    def input_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet({self.memlet})

    def output_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet()


@dataclass
class ViewNode(ScheduleTreeNode):
    target: str  #: View name
    source: str  #: Viewed container name
    memlet: Memlet
    src_desc: data.Data
    view_desc: data.Data

    @property
    def own_input_memlets(self) -> list[Memlet]:
        return [self.memlet]

    @property
    def assigned_name(self) -> str:
        return self.target

    def rename_container(self, old: str, new: str) -> None:
        super().rename_container(old, new)
        if self.target == old:
            self.target = new
        if self.source == old:
            self.source = new

    def as_string(self, indent: int = 0):
        return indent * INDENTATION + f"{self.target} = view {self.memlet} as {self.view_desc.shape}"

    def input_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet({self.memlet})

    def output_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet({Memlet.from_array(self.target, self.view_desc)})


@dataclass
class RefSetNode(ScheduleTreeNode):
    """
    Reference set node. Sets a reference to a data container.
    """

    target: str
    memlet: Memlet | None
    src_desc: data.Data | nodes.CodeNode
    ref_desc: data.Data
    source_expr: str | None = None

    @property
    def own_input_memlets(self) -> list[Memlet]:
        return [self.memlet] if self.memlet is not None else []

    @property
    def assigned_name(self) -> str:
        return self.target

    def rename_container(self, old: str, new: str) -> None:
        super().rename_container(old, new)
        if self.target == old:
            self.target = new

    def as_string(self, indent: int = 0):
        if isinstance(self.src_desc, nodes.CodeNode):
            return indent * INDENTATION + f"{self.target} = refset from {type(self.src_desc).__name__.lower()}"
        if self.source_expr is not None:
            return indent * INDENTATION + f"{self.target} = refset to {self.source_expr}"
        return indent * INDENTATION + f"{self.target} = refset to {self.memlet}"

    def input_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet({self.memlet})

    def output_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet({Memlet.from_array(self.target, self.ref_desc)})


@dataclass
class ReplacementCallNode(ContainerAccessNode):
    """
    A deferred call to a function-replacement from the frontend replacement
    registry (:class:`dace.frontend.common.op_repository.Replacements`).

    The frontend records the registry-qualified name and the resolved
    arguments; lowering to an SDFG invokes the registered replacement on the
    target state and copies its result into ``target``. This lets schedule-tree
    frontends reuse the classic replacement implementations without
    reimplementing each call as tree emission.

    :param qualname: Replacement registry key (e.g. ``numpy.sum``). For a
                     bound-method call (``receiver`` set), this is the bare
                     method name (e.g. ``copy``), looked up through
                     ``Replacements.get_method`` against the receiver's
                     descriptor type rather than through ``Replacements.get``.
                     For a ufunc call (``ufunc_name`` set), this is a display
                     name only -- the registry lookup goes through
                     ``ufunc_name``/``ufunc_method`` instead.
    :param target: Repository container the call result is written to. For a
                   multi-output replacement (``numpy.split``,
                   ``numpy.divmod``), this is the FIRST result container and
                   ``extra_targets`` holds the rest, in result order.
    :param arguments: Positional arguments; entries listed in
                      ``data_arguments`` are repository container names, all
                      other entries are compile-time Python values. For a
                      bound-method call, the receiver is already included as
                      the first entry (matching the classic frontend's
                      convention of prepending ``self`` to the replacement's
                      argument list).
    :param keyword_arguments: Keyword arguments, same convention.
    :param data_arguments: The container-name argument values (includes the
                           receiver, when set).
    :param receiver: For a bound-method call (``obj.method(...)``), the name
                     the replacement receives as its first argument: the
                     repository container ``obj`` resolves to, or — when
                     ``receiver_object`` is set — the closure name under which
                     the replacement looks the object up. ``None`` for a
                     free-function or ufunc replacement.
    :param receiver_object: The compile-time Python object a method call's
                            receiver is, when it is NOT a repository container
                            (an ``mpi4py`` communicator from the program's
                            closure). The registry entry is then looked up
                            against this object's class, and the object is
                            published to the expansion under ``receiver`` so
                            the replacement can resolve it (the classic
                            frontend's ``pv.globals[comm]`` convention).
    :param ufunc_name: When set, this is a NumPy universal function call
                       (``numpy.<ufunc_name>(...)`` or one of its
                       ``reduce``/``accumulate``/``outer`` methods) instead of
                       an ordinary qualname-keyed replacement: the registry
                       entry is looked up through
                       :meth:`~dace.frontend.common.op_repository.Replacements.get_ufunc`
                       (keyed on ``ufunc_method``) rather than
                       :meth:`~dace.frontend.common.op_repository.Replacements.get`,
                       and invoked with the ufunc calling convention
                       (``function(visitor, ast_node, sdfg, state, ufunc_name,
                       arguments, keyword_arguments)``) rather than the
                       generic ``function(visitor, sdfg, state, *arguments,
                       **keyword_arguments)`` convention. ``None`` for an
                       ordinary (non-ufunc) replacement call.
    :param ufunc_method: ``'reduce'``, ``'accumulate'``, or ``'outer'`` for a
                         ufunc method call; ``None`` for a direct ufunc call
                         or a non-ufunc replacement.
    :param extra_targets: Result containers after the first, in result order,
                          for a replacement that produces several
                          (``numpy.split``, ``numpy.divmod``). Empty for the
                          ordinary single-result call.
    :param target_preexisting: Whether ``target`` is a container the program
                               already had and this call writes into
                               (``out[:] = stream.pop()``), rather than one
                               introduced to hold the call's result (``r =
                               stream.pop()``). A replacement that can produce
                               its result directly in its destination reads
                               this through the expansion visitor's
                               ``get_assignment_destination``, which is the
                               same distinction the classic frontend draws
                               from the assignment's own syntax.
    :param target_is_standin: Whether ``target`` names no destination at all.
                              A bare call statement declares no target, but the
                              tree still requires a registered container
                              reference, so the frontend records one of the
                              call's own data operands as a stand-in. The
                              call's result must NOT be copied into it: a
                              replacement that writes a caller-provided output
                              and returns it (``dace.elementwise(f, A, B)``
                              returns ``B``) would otherwise be followed by a
                              spurious ``B -> A`` copy, which is also
                              ill-typed whenever the two differ in dtype.
    :param callback_graphs: The SDFGs of functions among the arguments, in the order in which the replacement asks for
                            them. Each comes with the containers that it reads in addition to its arguments, as a
                            mapping from names in the SDFG to repository containers.
    """

    qualname: str = ""
    target: str = ""
    arguments: list[Any] = field(default_factory=list)
    keyword_arguments: dict[str, Any] = field(default_factory=dict)
    data_arguments: set[str] = field(default_factory=set)
    receiver: str | None = None
    receiver_object: Any | None = None
    ufunc_name: str | None = None
    ufunc_method: str | None = None
    extra_targets: list[str] = field(default_factory=list)
    target_preexisting: bool = False
    target_is_standin: bool = False
    callback_graphs: list[tuple[SDFG, dict[str, str]]] = field(default_factory=list)

    @property
    def targets(self) -> list[str]:
        """Every result container, in result order."""
        return [self.target, *self.extra_targets]

    def as_string(self, indent: int = 0):
        rendered = [str(argument) for argument in self.arguments]
        rendered += [f"{name}={value}" for name, value in self.keyword_arguments.items()]
        return indent * INDENTATION + f"{', '.join(self.targets)} = replacement {self.qualname}({', '.join(rendered)})"

    @property
    def read_containers(self) -> list[str]:
        return sorted(self.data_arguments)

    @property
    def written_containers(self) -> list[str]:
        return self.targets

    def rename_container(self, old: str, new: str) -> None:
        self.target, *self.extra_targets = _renamed(self.targets, old, new)
        if self.receiver == old:
            self.receiver = new
        if old in self.data_arguments:
            self.data_arguments = set(_renamed(self.data_arguments, old, new))
            self.arguments = _renamed(self.arguments, old, new)
            self.keyword_arguments = {
                name: _renamed([value], old, new)[0] for name, value in self.keyword_arguments.items()
            }
        self.callback_graphs = [
            (sdfg, {name: new if container == old else container for name, container in captured.items()})
            for sdfg, captured in self.callback_graphs
        ]

    def has_side_effects(self, root: ScheduleTreeRoot | None = None) -> bool:
        # The replacement is only known after the conversion to an SDFG. NumPy functions have no side effects, except
        # for the state of the random number generator.
        return not self.qualname.startswith("numpy.") or self.qualname.startswith("numpy.random.")


@dataclass
class StateBoundaryNode(ScheduleTreeNode):
    """
    A node that represents a state boundary (e.g., when a write-after-write is encountered). This node
    is used only during conversion from a schedule tree to an SDFG.
    """

    due_to_control_flow: bool = False

    def as_string(self, indent: int = 0):
        return indent * INDENTATION + "state boundary"

    def input_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet()

    def output_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet()


@dataclass
class AllocNode(ScheduleTreeNode):
    """
    Creates a transient data container with undefined contents.

    The container belongs to the innermost dataflow scope around this node: every iteration of the scope has its own
    instance, which exists until the iteration ends. If the node runs again (e.g., in the next iteration of a loop), the
    previous contents are lost. If a control flow scope (e.g., a loop or a branch) contains this node and, after it, all
    uses of the container, the memory is freed at the end of every execution of that scope. In an SDFG, this is the
    ``Region`` allocation lifetime. Thus, moving this node chooses where the container is allocated.

    Transients without such a node are created once, when the program starts, and are shared by all iterations of the
    dataflow scopes that use them. If that is a race condition by construction, the conversion to an SDFG adds the node:
    concurrent iterations of a scope each have their own instance of a transient with one element and an ``Automatic``
    lifetime that is only used in the scope. Everything else needs the node, since the uses of a container do not tell
    whether, e.g., a loop around a map carries its contents.
    """

    target: str  #: Name of the created container

    @property
    def assigned_name(self) -> str:
        return self.target

    def as_string(self, indent: int = 0):
        try:
            descriptor = self.get_root().containers.get(self.target)
        except ValueError:  # Not part of a full tree
            descriptor = None
        if descriptor is None:
            return indent * INDENTATION + f"{self.target} = alloc"
        shape = ", ".join(str(size) for size in descriptor.shape)
        return indent * INDENTATION + f"{self.target} = alloc {descriptor.dtype.to_string()}[{shape}]"

    def input_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet()

    def output_memlets(self, root: ScheduleTreeRoot | None = None, **kwargs) -> MemletSet:
        return MemletSet()


# Classes based on Python's AST NodeVisitor/NodeTransformer for schedule tree nodes
class ScheduleNodeVisitor:
    def visit(self, node: ScheduleTreeNode | list[ScheduleTreeNode], **kwargs: Any):
        """Visit a node."""
        if isinstance(node, list):
            return [self.visit(snode, **kwargs) for snode in node]

        if isinstance(node, ScheduleTreeScope) and hasattr(self, "visit_scope"):
            return self.visit_scope(node, **kwargs)  # type: ignore

        method = "visit_" + node.__class__.__name__
        visitor = getattr(self, method, self.generic_visit)
        return visitor(node, **kwargs)

    def generic_visit(self, node: ScheduleTreeNode, **kwargs: Any):
        if isinstance(node, ScheduleTreeScope):
            for child in node.children:
                self.visit(child, **kwargs)


class ScheduleNodeTransformer(ScheduleNodeVisitor):
    def visit(self, node: ScheduleTreeNode | list[ScheduleTreeNode], **kwargs: Any):
        if isinstance(node, list):
            result = []
            for snode in node:
                new_node = self.visit(snode, **kwargs)
                if new_node is not None:
                    result.append(new_node)
            return result

        return super().visit(node, **kwargs)

    def generic_visit(self, node: ScheduleTreeNode, **kwargs: Any):
        new_values = []
        if isinstance(node, ScheduleTreeScope):
            for value in node.children:
                if isinstance(value, ScheduleTreeNode):
                    value = self.visit(value, **kwargs)
                    if value is None:
                        continue
                    elif not isinstance(value, ScheduleTreeNode):
                        new_values.extend(value)
                        continue
                new_values.append(value)
            for val in new_values:
                val.parent = node
            node.children[:] = new_values
        return node


def validate_has_no_other_node_types(stree: ScheduleTreeScope) -> None:
    """
    Validates that the schedule tree contains only nodes of type ScheduleTreeNode or its subclasses.
    Raises an exception if any other node type is found.
    """
    for child in stree.children:
        if not isinstance(child, ScheduleTreeNode):
            raise RuntimeError(f"Unsupported node type: {type(child).__name__}")
        if isinstance(child, ScheduleTreeScope):
            validate_has_no_other_node_types(child)


def validate_children_and_parents_align(stree: ScheduleTreeScope, *, root: bool = False) -> None:
    """
    Validates the child/parent information of schedule tree scopes are consistent.

    Walks through all children of a scope and raises if the children's parent isn't
    the scope. If `root` is true, we additionally check that the top-most scope is
    of type `ScheduleTreeRoot`.

    :param stree: Schedule tree scope to be analyzed
    :param root: If true, we raise if the top-most scope isn't of type `ScheduleTreeRoot`.
    """
    if root and not isinstance(stree, ScheduleTreeRoot):
        raise RuntimeError("Expected schedule tree root.")

    for child in stree.children:
        if child.parent is not stree:
            raise RuntimeError(f"Inconsistent parent/child relationship. child: {child}, parent: {stree}")
        if isinstance(child, ScheduleTreeScope):
            validate_children_and_parents_align(child)


def loop_variant(
    loop: LoopRegion,
) -> Literal["for", "while", "do-while", "do-for-uncond-increment", "do-for"]:
    if loop.update_statement and loop.init_statement and loop.loop_variable:
        if loop.inverted:
            if loop.update_before_condition:
                return "do-for-uncond-increment"
            return "do-for"
        return "for"

    if loop.inverted:
        return "do-while"
    return "while"


def _loop_range(loop: LoopRegion) -> tuple[symbolic.SymbolicType, symbolic.SymbolicType, symbolic.SymbolicType] | None:
    """
    Derive loop range for well-formed `for`-loops.

    :param: loop The loop to be analyzed.
    :return: If well formed, `(start, end, step)` where `end` is inclusive, otherwise `None`.
    """

    if loop_variant(loop) != "for" or loop.loop_variable is None:
        # Loop range is only defined in for-loops
        # and we need to know the loop variable.
        return None

    # Avoid cyclic import
    from dace.transformation.passes.analysis import loop_analysis

    # If loop information cannot be determined, we cannot derive loop range
    start = loop_analysis.get_init_assignment(loop)
    step = loop_analysis.get_loop_stride(loop)
    end = _match_loop_condition(loop)
    if start is None or step is None or end is None:
        return None

    return (start, end, step)


def _match_loop_condition(loop: LoopRegion) -> symbolic.SymbolicType | None:
    """
    Try to find the end of a for-loop by symbolically matching the loop condition.

    :return: loop end (inclusive) or `None` if matching failed.
    """

    condition = symbolic.pystr_to_symbolic(loop.loop_condition.as_string)
    loop_symbol = symbolic.pystr_to_symbolic(loop.loop_variable)
    a = sympy.Wild("a")

    match = condition.match(loop_symbol < a)
    if match is not None:
        return match[a] - 1

    match = condition.match(loop_symbol <= a)
    if match is not None:
        return match[a]

    match = condition.match(loop_symbol >= a)
    if match is not None:
        return match[a]

    match = condition.match(loop_symbol > a)
    if match is not None:
        return match[a] + 1

    # Matching failed - we can't derive end of loop
    return None
