# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Data access planner for flattening maps: finds the sets of map dimensions that traverse memory contiguously.

Let ``p_k = begin_k + step_k * t_k`` be the parameters of a map, ``t_k`` in ``[0, n_k)``. The physical element offset of
an access in the map scope is ``sum_k(c_k * t_k) + rest``, where ``c_k`` follows from the memlet and the strides of the
container. An outer dimension ``x`` can be merged onto an inner dimension ``y`` if for every access in the scope, either

* ``c_x == c_y == 0`` (the access is invariant to both), or
* ``c_x == n_y * c_y`` (a full traversal of ``y`` ends where the next iteration of ``x`` begins).

With ``t = n_y * t_x + t_y``, the offset is then ``c_y * t + rest`` and no index has to be recovered with divisions.
Chains of such pairs form the *groups* of the plan. Since the test is on physical offsets, it covers symbolic sizes,
padded and Fortran-ordered arrays, runs with a stride, and offsets in outer dimensions, and rejects accesses that leave
gaps (e.g., a map over the interior of an array).

At least one access has to depend on a merged pair. Apart from being the reason to flatten, this means that the merged
index spans no more values than the offsets that the original program computed, so it needs no wider integer type.

Nested SDFGs in the scope address the same containers, so their accesses (in memlets, interstate edges and conditions)
take part in the analysis, restated in the symbols of the SDFG that contains the map (see :class:`SymbolFrame`).

Dimensions are merged against their order in the map (e.g., for Fortran-ordered arrays) only if the entire map becomes
one dimension. Sequential maps only merge adjacent dimensions in their original order.

On the GPU, dimensions are not merged if that may increase the grid of a kernel beyond the limits of the hardware.

Optionally, dimensions are also merged if only some of the accesses traverse them contiguously. The original indices are
then *recovered* from the merged one for everything else, with an integer division and remainder.
"""

import ast
import copy
import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import sympy

from dace import data, dtypes, subsets, symbolic
from dace.frontend.python import astutils
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import LoopRegion
from dace.utils import find_new_name

#: The largest extent of the second and third dimensions of a GPU kernel's grid.
MAX_KERNEL_GRID_SIZE = 65535

# Changing the shape of a GPU map changes thread and block IDs and the participants in collectives.
_GPU_GEOMETRY = re.compile(
    r"\b(?:threadIdx|blockIdx|blockDim|gridDim|hip(?:ThreadIdx|BlockIdx|BlockDim|GridDim)_[xyz]"
    r"|__syncthreads\w*|__syncwarp|cooperative_groups|__builtin_amdgcn_wave_barrier"
    r"|__activemask|__(?:shfl\w*|ballot|any|all)(?:_sync)?)\b"
)


class SymbolFrame:
    """
    Restates expressions between the symbols of the SDFG that contains a map and those of an SDFG nested in its scope.

    Symbols that are defined within a nested SDFG (e.g., loop variables) have no meaning outside of it. They become
    placeholders in outer expressions, which turn back into the original symbols on the way in.
    """

    _PLACEHOLDER = "__nested"

    def __init__(self, node: nodes.NestedSDFG | None = None, parent: "SymbolFrame | None" = None):
        """
        :param node: The nested SDFG node, or ``None`` for the SDFG that contains the map.
        :param parent: The frame of the SDFG that contains the node.
        """
        self.node = node
        self.parent = parent
        self.depth: int = 0 if parent is None else parent.depth + 1
        self.local: set[str] = set()  #: Names that the nested SDFG defines or changes itself.
        self.tasklet_names: set[str] = set()  #: Identifiers that could shadow new symbols in generated tasklet code.
        self._placeholders: dict[str, sympy.Symbol] = {}
        if node is None:
            return
        for edge in node.sdfg.all_interstate_edges():
            self.local |= edge.data.assignments.keys()
        for region in node.sdfg.all_control_flow_regions():
            if isinstance(region, LoopRegion) and region.loop_variable:
                self.local.add(region.loop_variable)
        for state in node.sdfg.states():
            for scope_node in state.nodes():
                if isinstance(scope_node, nodes.EntryNode):
                    self.local |= scope_node.new_symbol_names(node.sdfg, state)

    def outer_names(self, name: str) -> set[str]:
        """The symbols of the outermost SDFG that define the value of a symbol that this frame receives."""
        if self.node is None:
            return {name}
        if name not in self.node.symbol_mapping:
            return set()
        value = symbolic.pystr_to_symbolic(self.node.symbol_mapping[name])
        return {outer for n in _names(value) for outer in self.parent.outer_names(n)}

    def to_outer(self, expr: symbolic.SymbolicType) -> symbolic.SymbolicType:
        """Restates an expression of this frame in the symbols of the outermost SDFG."""
        if self.node is None:
            return expr
        replacements = {}
        for s in expr.free_symbols:
            name = str(s)
            if name.startswith(self._PLACEHOLDER):
                continue
            if name in self.node.symbol_mapping and name not in self.local:
                replacements[s] = symbolic.pystr_to_symbolic(self.node.symbol_mapping[name])
            else:
                placeholder = f"{self._PLACEHOLDER}{self.depth}_{name}"
                self._placeholders[placeholder] = s
                replacements[s] = symbolic.symbol(placeholder)
        return self.parent.to_outer(expr.xreplace(replacements))

    def to_inner(self, expr: symbolic.SymbolicType) -> symbolic.SymbolicType:
        """Restates an expression of the outermost SDFG in the symbols of this frame, passing in missing symbols."""
        if self.node is None:
            return expr
        expr = self.parent.to_inner(expr)
        replacements = {}
        for s in expr.free_symbols:
            if str(s) in self._placeholders:
                replacements[s] = self._placeholders[str(s)]
            elif not str(s).startswith(self._PLACEHOLDER):
                replacements[s] = self._receive(s)
        return expr.xreplace(replacements)

    def _receive(self, outer: sympy.Symbol) -> sympy.Symbol:
        """The symbol of this frame that has the value of a symbol of the parent, added if there is none."""
        sdfg, mapping = self.node.sdfg, self.node.symbol_mapping
        for name, value in mapping.items():
            if name in sdfg.symbols and name not in self.local:
                value = symbolic.pystr_to_symbolic(value)
                if value.is_Symbol and str(value) == str(outer):
                    return symbolic.symbol(name, sdfg.symbols[name])
        name = find_new_name(
            str(outer),
            sdfg.arrays.keys()
            | sdfg.symbols.keys()
            | sdfg.constants_prop.keys()
            | mapping.keys()
            | self.local
            | self.tasklet_names,
        )
        dtype = outer.dtype if isinstance(outer, symbolic.symbol) else symbolic.DEFAULT_SYMBOL_TYPE
        sdfg.add_symbol(name, dtype)
        mapping[name] = outer
        return symbolic.symbol(name, dtype)

    def remove_symbols(self, removed: set[str], recovered: set[str]):
        """
        Stops passing in the symbols that depend on removed parameters of the outermost SDFG.

        :param recovered: Removed parameters whose values are still needed.
        """
        dependent = {name: self.outer_names(name) for name in self.node.symbol_mapping}
        for name in [n for n, outer in dependent.items() if outer & removed and not outer & recovered]:
            if name in self.node.sdfg.symbols:
                self.node.sdfg.remove_symbol(name)
            else:
                del self.node.symbol_mapping[name]


class ContainerAccess:
    """One use of a data container in a map scope."""

    def __init__(self, frame: SymbolFrame, is_leaf: bool):
        """
        :param frame: The frame of the SDFG that the access is in.
        :param is_leaf: Whether the access produces an address, rather than leading to an inner scope or nested SDFG.
        """
        self.frame = frame
        self.is_leaf = is_leaf

    @property
    def subset(self) -> subsets.Subset | None:
        """The accessed part of the container, in the symbols of the SDFG that the access is in."""
        raise NotImplementedError

    def set_subset(self, subset: subsets.Range, container: str):
        """Changes the accessed part, and the container if the access is in the same SDFG as the map."""
        raise NotImplementedError

    def outer_ranges(self) -> list[tuple[symbolic.SymbolicType, ...]] | None:
        """The accessed ranges in the symbols of the SDFG that contains the map (``None`` if over-approximated)."""
        ranges = [tuple(r) for r in self.subset.ndrange()]
        if any(isinstance(b, symbolic.SymExpr) for r in ranges for b in r):
            return None
        return [tuple(self.frame.to_outer(symbolic.pystr_to_symbolic(b)) for b in r) for r in ranges]

    def __str__(self) -> str:
        return str(self.subset)


class MemletAccess(ContainerAccess):
    """An access by a memlet."""

    def __init__(
        self, edge: MultiConnectorEdge[Memlet], uses_other_subset: bool, frame: SymbolFrame, is_leaf: bool = True
    ):
        """
        :param uses_other_subset: Whether ``other_subset`` indexes the container, rather than ``subset``.
        """
        super().__init__(frame, is_leaf)
        self.edge = edge
        self.uses_other_subset = uses_other_subset

    @property
    def subset(self) -> subsets.Subset | None:
        return self.edge.data.other_subset if self.uses_other_subset else self.edge.data.subset

    def set_subset(self, subset: subsets.Range, container: str):
        memlet = self.edge.data
        removed = _names(self.subset) - _names(subset)
        if self.uses_other_subset:
            memlet.other_subset = subset
        else:
            memlet.subset = subset
            if self.frame.node is None:
                memlet.data = container
        if _names(symbolic.pystr_to_symbolic(memlet.volume)) & removed:
            memlet.volume = subset.num_elements()


class CodeAccess(ContainerAccess):
    """A read in the code of an interstate edge or control flow region, e.g., in a condition."""

    def __init__(self, subscript: ast.Subscript, sdfg: SDFG, commit: Callable[[], None], frame: SymbolFrame):
        """
        :param commit: Stores the code that contains the subscript after changing it in place.
        """
        super().__init__(frame, is_leaf=True)
        self.subscript = subscript
        self.commit = commit
        name, ranges = astutils.subscript_to_slice(subscript, sdfg.arrays)
        self.name = name
        self._subset = subsets.Range(ranges)

    @property
    def subset(self) -> subsets.Subset | None:
        return self._subset

    def set_subset(self, subset: subsets.Range, container: str):
        self._subset = subset
        self.subscript.slice = astutils.slice_to_subscript(self.name, subset).slice
        self.commit()


@dataclass(eq=False)
class DimensionGroup:
    """A set of map dimensions to merge into one, outermost first."""

    params: list[str]
    begins: list[symbolic.SymbolicType]
    steps: list[symbolic.SymbolicType]
    sizes: list[symbolic.SymbolicType]
    shape_extents: set[symbolic.SymbolicType] = field(default_factory=set, repr=False)

    @property
    def size(self) -> symbolic.SymbolicType:
        """The Cartesian product is empty if any signed extent is negative. Container shapes are already nonnegative."""
        return math.prod(n if n in self.shape_extents else sympy.Max(0, n) for n in self.sizes)

    def multipliers(self) -> list[symbolic.SymbolicType]:
        """For each parameter, the distance in the merged dimension between two of its consecutive iterations."""
        return [sympy.Mul(*self.sizes[k + 1 :]) for k in range(len(self.sizes))]


@dataclass
class MergedDimensions:
    """Dimensions of a data container that a view merges into one."""

    #: Merged dimension -> the factor of its index in the index of the merged dimension.
    factors: dict[int, symbolic.SymbolicType]
    base: int  #: The dimension with the smallest stride, which the merged dimension replaces.
    group: DimensionGroup  #: A group of map dimensions that requires it.


@dataclass
class ContainerPlan:
    """How the accesses to one container change."""

    accesses: list[ContainerAccess] = field(default_factory=list)
    merged: list[MergedDimensions] = field(default_factory=list)
    #: Frames of the nested SDFGs that receive the container, and the name it has there.
    connectors: list[tuple[SymbolFrame, str]] = field(default_factory=list)
    #: Groups whose merged index cannot address the container, so that its accesses recover the original indices.
    recovering: list[DimensionGroup] = field(default_factory=list)

    @property
    def needs_view(self) -> bool:
        return len(self.merged) > 0


@dataclass
class MapFlatteningPlan:
    """The result of :func:`plan_map_flattening`."""

    groups: list[DimensionGroup] = field(default_factory=list)  #: Sets of at least two dimensions to merge.
    containers: dict[str, ContainerPlan] = field(default_factory=dict)  #: Plans of the containers in the scope.
    refusals: dict[tuple[str, ...], str] = field(default_factory=dict)  #: Map parameters -> why they stay separate.
    frames: list[SymbolFrame] = field(default_factory=list)  #: Nested SDFGs in the scope, outermost first.
    recovered: set[str] = field(default_factory=set)  #: Merged parameters whose values are still needed in the scope.
    tasklet_names: set[str] = field(default_factory=set)  #: Identifiers reserved in the map's tasklets.

    @property
    def applicable(self) -> bool:
        return len(self.groups) > 0


# ---------------------------------------------------------------------------------------------------------------------
# Symbolic helpers
# ---------------------------------------------------------------------------------------------------------------------
def _names(expr) -> set[str]:
    """Names of the symbols in an expression, subset or over-approximated expression."""
    if isinstance(expr, symbolic.SymExpr):
        return _names(expr.expr) | _names(expr.approx)
    if isinstance(expr, (sympy.Basic, subsets.Subset)):
        return {str(s) for s in expr.free_symbols}
    return set()  # A number


def _unified(expr) -> sympy.Basic | None:
    """The expression with one plain integer symbol per name, so that symbols whose assumptions differ still cancel.
    ``None`` for over-approximated expressions."""
    if isinstance(expr, symbolic.SymExpr):
        return None
    expr = symbolic.pystr_to_symbolic(expr)
    return expr.xreplace({s: sympy.Symbol(str(s), integer=True, positive=True) for s in expr.free_symbols})


def _is_equal(a, b) -> bool:
    """Whether two expressions are provably equal."""
    a, b = _unified(a), _unified(b)
    if a is None or b is None:
        return False
    difference = sympy.expand(a - b)
    return difference == 0 or (bool(difference.has(sympy.Function, sympy.Pow)) and symbolic.is_zero(difference))


def _integer_ratio(numerator, denominator) -> symbolic.SymbolicType | None:
    """``numerator / denominator`` if it is a polynomial with integer coefficients, otherwise ``None``."""
    if _is_equal(numerator, denominator):
        return sympy.Integer(1)
    ratio = sympy.cancel(symbolic.equalize_symbol(sympy.sympify(numerator) / sympy.sympify(denominator)))
    return sympy.expand(ratio) if sympy.fraction(ratio)[1] == 1 else None


def _coefficient(expr: sympy.Basic, name: str, params: set[str]) -> sympy.Basic | None:
    """The factor of a map parameter in an expression, or ``None`` if the expression is not linear in it."""
    symbols = [s for s in expr.free_symbols if str(s) == name]
    if not symbols:
        return sympy.Integer(0)
    expr = sympy.expand(expr)
    result = sympy.Integer(0)
    for term in sympy.Add.make_args(expr):
        if name not in _names(term):
            continue
        for s in symbols:
            factor = term / s
            if name not in _names(factor):
                break
        else:
            return None
        if _names(factor) & params:
            return None
        result += factor
    return result


# ---------------------------------------------------------------------------------------------------------------------
# Accesses and other uses of map parameters
# ---------------------------------------------------------------------------------------------------------------------
def _is_dynamic_input(edge: MultiConnectorEdge[Memlet]) -> bool:
    """Whether an edge defines a dynamic map range."""
    return isinstance(edge.dst, nodes.EntryNode) and bool(edge.dst_conn) and not edge.dst_conn.startswith("IN_")


def _reads_into_scope(edge: MultiConnectorEdge[Memlet], name: str) -> bool:
    """Whether the outermost edge of a memlet tree reads the container, rather than writing to it."""
    if isinstance(edge.src, nodes.AccessNode):
        return edge.src.data == name
    return isinstance(edge.src, nodes.EntryNode)


def _scope_tree(
    state: SDFGState, edge: MultiConnectorEdge[Memlet], is_read: bool
) -> list[tuple[MultiConnectorEdge[Memlet], bool]]:
    """The edges that carry the data of ``edge`` further into inner scopes, and whether each of them is a leaf."""
    result, pending = [], [edge]
    while pending:
        e = pending.pop()
        children = []
        if is_read and isinstance(e.dst, nodes.EntryNode) and e.dst_conn and e.dst_conn.startswith("IN_"):
            children = list(state.out_edges_by_connector(e.dst, "OUT_" + e.dst_conn[3:]))
        elif not is_read and isinstance(e.src, nodes.ExitNode) and e.src_conn:
            children = list(state.in_edges_by_connector(e.src, "IN_" + e.src_conn[4:]))
        result.append((e, not children))
        pending.extend(children)
    return result


def outer_container(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> str | None:
    """The container at the outer end of an edge in the scope of a map entry or exit (``None`` if there is none)."""
    path = state.memlet_path(edge)
    end = path[0].src if isinstance(edge.src, nodes.EntryNode) else path[-1].dst
    return end.data if isinstance(end, nodes.AccessNode) else None


class _ScopeAnalysis:
    """Collects the accesses in a map scope and the parameters that are used for anything but indexing."""

    def __init__(self, sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry):
        self.params = set(map_entry.map.params)
        self.may_run_on_gpu = (
            map_entry.schedule == dtypes.ScheduleType.Default or map_entry.schedule in dtypes.GPU_SCHEDULES
        )
        self.outer_frame = SymbolFrame()
        self.containers: dict[str, ContainerPlan] = {}
        self.required: dict[str, str] = {}  #: Map parameter -> why it cannot be merged at all.
        self.pinned: dict[str, str] = {}  #: Map parameter -> what else needs its value.
        self.fixed: dict[str, str] = {}  #: Container -> why a view cannot replace it.
        self.frames: list[SymbolFrame] = []

        for bounds in map_entry.map.range.ranges:
            for bound in bounds:
                for param in _names(bound) & self.params:
                    self.required.setdefault(param, "it defines the range of another dimension")

        trees = []
        boundary = [e for e in state.out_edges(map_entry) if e.src_conn]
        boundary += [e for e in state.in_edges(state.exit_node(map_entry)) if e.dst_conn]
        for edge in boundary:
            name = None if edge.data.is_empty() else outer_container(state, edge)
            if name is not None and isinstance(sdfg.arrays[name], data.Array):
                trees.append((edge, name, name))
        scope = state.scope_subgraph(map_entry)
        inner_nodes = [n for n in scope.nodes() if n is not map_entry and n is not state.exit_node(map_entry)]
        self._collect_graph(sdfg, state, inner_nodes, scope.edges(), trees, self.outer_frame)

    def _pin(self, names: Iterable[str], frame: SymbolFrame, reason: str):
        """Marks the map parameters that define the given symbols of a frame."""
        for name in names:
            for param in frame.outer_names(name) & self.params:
                self.pinned.setdefault(param, reason)

    def _collect_graph(
        self,
        sdfg: SDFG,
        state: SDFGState,
        graph_nodes: list[nodes.Node],
        edges: list[MultiConnectorEdge[Memlet]],
        trees: list[tuple[MultiConnectorEdge[Memlet], str, str]],
        frame: SymbolFrame,
    ):
        """
        Collects accesses and uses in a scope or in a state of a nested SDFG.

        :param trees: Outermost edges of memlet trees that carry a container, with its name in this SDFG and in the SDFG
                      that contains the map.
        """
        tracked: set[tuple[int, bool]] = set()
        connectors: dict[nodes.NestedSDFG, dict[str, str]] = {}
        for boundary_edge, name, outer_name in trees:
            plan = self.containers.setdefault(outer_name, ContainerPlan())
            is_read = _reads_into_scope(boundary_edge, name)
            for edge, is_leaf in _scope_tree(state, boundary_edge, is_read):
                access = MemletAccess(edge, edge.data.data != name, frame, is_leaf)
                if access.subset is None:
                    self.fixed.setdefault(outer_name, "a memlet does not specify which part of the container it moves")
                    continue
                node, connector = (edge.dst, edge.dst_conn) if is_read else (edge.src, edge.src_conn)
                if isinstance(node, nodes.AccessNode) and node.data == name:
                    self.fixed.setdefault(outer_name, "the scope copies the container to itself")
                elif isinstance(node, (nodes.EntryNode, nodes.ExitNode)) and is_leaf and not _is_dynamic_input(edge):
                    self.fixed.setdefault(outer_name, "the scope accesses the container from within a map")
                elif isinstance(node, nodes.NestedSDFG):
                    inner = node.sdfg.arrays[connector]
                    if inner.is_equivalent(sdfg.arrays[name], symbol_mapping=node.symbol_mapping):
                        access.is_leaf = False
                        connectors.setdefault(node, {})[connector] = outer_name
                    else:
                        self.fixed.setdefault(outer_name, "a nested SDFG uses another descriptor for the container")
                tracked.add((id(edge), access.uses_other_subset))
                plan.accesses.append(access)

        for node in graph_nodes:
            if isinstance(node, nodes.NestedSDFG):
                self._collect_nested(node, SymbolFrame(node, frame), connectors.get(node, {}))
            else:
                self._collect_node(sdfg, node, frame)
        for edge in edges:
            memlet = edge.data
            for subset, is_other in ((memlet.subset, False), (memlet.other_subset, True)):
                if (id(edge), is_other) not in tracked:
                    self._pin(_names(subset), frame, f'it indexes "{memlet.data}" within the scope')

    def _collect_node(self, sdfg: SDFG, node: nodes.Node, frame: SymbolFrame):
        if isinstance(node, nodes.AccessNode):
            symbols = {str(s) for s in node.desc(sdfg).used_symbols(all_symbols=True)}
            self._pin(symbols, frame, f'the size of "{node.data}" depends on it')
            if frame.node is None:
                for param in symbols & self.params:
                    self.required.setdefault(param, f'the size of "{node.data}" depends on it')
        elif isinstance(node, nodes.Tasklet):
            code = node.code.as_string or ""
            names = symbolic.symbols_in_code(code)
            frame.tasklet_names.update(names, node.in_connectors, node.out_connectors)
            if self.may_run_on_gpu and node.language == dtypes.Language.CPP and _GPU_GEOMETRY.search(code):
                for param in self.params:
                    self.required.setdefault(param, f'tasklet "{node.label}" depends on the GPU launch geometry')
            if node.language == dtypes.Language.Python:
                symbols = set(node.free_symbols)
            else:  # Free symbols are only available for Python code
                symbols = names - node.in_connectors.keys() - node.out_connectors.keys()
            self._pin(symbols, frame, f'tasklet "{node.label}" uses it')
        else:
            self._pin({str(s) for s in node.free_symbols}, frame, f'node "{node.label}" uses it')

    def _collect_nested(self, node: nodes.NestedSDFG, frame: SymbolFrame, connectors: dict[str, str]):
        """
        :param connectors: The containers that the nested SDFG receives, and their names in the SDFG with the map.
        """
        self.frames.append(frame)
        nsdfg = node.sdfg
        self._pin(frame.local & node.symbol_mapping.keys(), frame, f'nested SDFG "{node.label}" changes it')
        for connector, outer_name in connectors.items():
            self.containers[outer_name].connectors.append((frame, connector))
        for name, desc in nsdfg.arrays.items():
            if desc.transient:
                symbols = {str(s) for s in desc.used_symbols(all_symbols=True)}
                self._pin(symbols, frame, f'the size of "{name}" depends on it')

        for block in nsdfg.all_control_flow_blocks():
            for code in block.get_meta_codeblocks():
                self._collect_codeblock(code, nsdfg, frame, connectors)
        for edge in nsdfg.all_interstate_edges():
            self._collect_interstate_edge(edge.data, nsdfg, frame, connectors)

        for state in nsdfg.states():
            trees = []
            for access_node in state.data_nodes():
                if access_node.data in connectors:
                    outer_name = connectors[access_node.data]
                    trees += [
                        (e, access_node.data, outer_name) for e in state.all_edges(access_node) if not e.data.is_empty()
                    ]
            self._collect_graph(nsdfg, state, state.nodes(), state.edges(), trees, frame)

    def _collect_codeblock(self, code: CodeBlock, sdfg: SDFG, frame: SymbolFrame, connectors: dict[str, str]):
        if code.language != dtypes.Language.Python:
            self._pin(set(re.findall(r"\b[A-Za-z_]\w*\b", code.as_string or "")), frame, "control flow depends on it")
            return

        def commit():
            code.code = statements

        statements = code.code if isinstance(code.code, list) else [code.code]
        self._collect_code(statements, sdfg, frame, connectors, commit)

    def _collect_interstate_edge(self, edge, sdfg: SDFG, frame: SymbolFrame, connectors: dict[str, str]):
        def commit_condition():
            edge.condition = CodeBlock(condition)

        condition = list(edge.condition.code)
        self._collect_code(condition, sdfg, frame, connectors, commit_condition)
        for symbol, value in edge.assignments.items():
            tree = ast.parse(value).body

            def commit_assignment(symbol=symbol, tree=tree):
                edge.assignments = {**edge.assignments, symbol: astutils.unparse(tree[0]).strip()}

            self._collect_code(tree, sdfg, frame, connectors, commit_assignment)

    def _collect_code(
        self,
        statements: list[ast.AST],
        sdfg: SDFG,
        frame: SymbolFrame,
        connectors: dict[str, str],
        commit: Callable[[], None],
    ):
        """Collects the accesses and uses in the Python code of an interstate edge or control flow region."""
        indexed: set[int] = set()  # Names that only occur in accesses
        for statement in statements:
            for node in ast.walk(statement):
                if not isinstance(node, ast.Subscript) or not isinstance(node.value, ast.Name):
                    continue
                if node.value.id not in connectors:
                    continue
                if any(isinstance(n, (ast.Subscript, ast.Call)) for n in ast.walk(node.slice)):
                    continue  # Indirect accesses are left as other uses of the container and the symbols
                access = CodeAccess(node, sdfg, commit, frame)
                self.containers[connectors[node.value.id]].accesses.append(access)
                indexed |= {id(n) for n in ast.walk(node)}
        for statement in statements:
            for node in ast.walk(statement):
                if isinstance(node, ast.Name) and id(node) not in indexed:
                    self._pin({node.id}, frame, "control flow depends on it")
                    if node.id in connectors:
                        self.fixed.setdefault(connectors[node.id], "control flow uses the container indirectly")


# ---------------------------------------------------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------------------------------------------------
def _merge_dimensions(
    desc: data.Array, plan: ContainerPlan, groups: list[DimensionGroup]
) -> tuple[list[MergedDimensions], tuple[DimensionGroup, str] | None]:
    """
    Finds which dimensions of a container a view has to merge for the given groups of map dimensions.

    :return: The merged dimensions, and the group that does not work out and why (or ``None``).
    """
    # The dimensions that the parameters of a group index become one (transitively, if groups share dimensions)
    components: list[tuple[set[int], DimensionGroup]] = []
    for access in plan.accesses:
        if not access.is_leaf:
            continue
        for group in groups:
            touched = {d for d, bounds in enumerate(access.outer_ranges()) if _names(bounds[0]) & set(group.params)}
            if len(touched) < 2:
                continue
            for other in [c for c in components if c[0] & touched]:
                touched |= other[0]
                components.remove(other)
            components.append((touched, group))

    result = []
    for dims, group in components:
        if any(not symbolic.is_zero(o) for o in desc.offset):
            return [], (group, "the container has a nonzero offset")
        for base in sorted(dims, reverse=True):
            factors = {d: _integer_ratio(desc.strides[d], desc.strides[base]) for d in sorted(dims)}
            if all(f is not None for f in factors.values()):
                break
        else:
            return [], (group, "strides are not multiples of each other")
        for access in plan.accesses:
            if access.is_leaf and any(not _is_equal(access.subset.size()[d], 1) for d in dims):
                return [], (group, "a memlet moves a range of a dimension that would be merged")
        result.append(MergedDimensions(factors, base, group))
    return result, None


def _is_kernel_map(sdfg: SDFG, map_entry: nodes.MapEntry, containers: dict[str, ContainerPlan]) -> bool:
    """Whether the dimensions of a map define (or will define, for default schedules) the grid of a GPU kernel."""
    if map_entry.map.schedule == dtypes.ScheduleType.Default:
        return any(sdfg.arrays[name].storage == dtypes.StorageType.GPU_Global for name in containers)
    return map_entry.map.schedule in dtypes.GPU_KERNEL_SCHEDULES


def _exceeds_kernel_grid(params: list[str], groups: list[DimensionGroup]) -> tuple[DimensionGroup, str] | None:
    """
    Finds a group that may make a GPU kernel too large to launch.

    The innermost dimension of a map becomes the first dimension of the grid, which is practically unlimited. The second
    innermost becomes the second one, and all others are linearized into the third. Those two are limited in size.
    Merging can only increase the second one: the third consists of a subset of the dimensions it had before.

    :param params: The original map parameters.
    :param groups: The groups to merge.
    :return: The group and the reason not to merge it, or None if the kernel can be launched.
    """
    group = next((g for g in groups if params[-2] in g.params), None)
    if group is None or params[-1] in group.params:
        return None
    size = _unified(group.size)
    if size.is_Integer and size <= MAX_KERNEL_GRID_SIZE:
        return None
    return group, "the size of the GPU kernel grid may exceed the hardware limit"


def plan_map_flattening(
    sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry, allow_index_recovery: bool = False
) -> MapFlatteningPlan:
    """
    Finds the sets of dimensions of a map that can be merged because all accesses in its scope traverse them
    contiguously. Does not modify the SDFG. See the module documentation for the conditions.

    :param sdfg: The SDFG that contains the map.
    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :param allow_index_recovery: Whether to merge dimensions that only some of the accesses traverse contiguously.
    :return: The plan, which has no groups if there is nothing to flatten.
    """
    plan = MapFlatteningPlan()
    params = list(map_entry.map.params)
    if len(params) < 2:
        return plan
    map_range = map_entry.map.range
    if any(tile != 1 for tile in map_range.tile_sizes):
        plan.refusals[tuple(params)] = "the map has tiled dimensions"
        return plan

    scope = _ScopeAnalysis(sdfg, state, map_entry)
    plan.containers = scope.containers
    plan.frames = scope.frames
    plan.tasklet_names = scope.outer_frame.tasklet_names
    separate = dict(scope.required) if allow_index_recovery else {**scope.pinned, **scope.required}
    for param, reason in separate.items():
        plan.refusals[(param,)] = reason
    candidates = [p for p in params if p not in separate]
    bounds = dict(zip(params, map_range.ranges))
    # ``Range.size`` rounds up, which remains in the expression if a bound is not known to be an integer (e.g., a member
    # of a structure) and is then computed in floating point. There is nothing to round if the step is one.
    sizes = {
        param: end - begin + 1 if step == 1 else size
        for (param, (begin, end, step)), size in zip(bounds.items(), map_range.size())
    }
    for param in list(candidates):
        if any(isinstance(b, symbolic.SymExpr) for b in (*bounds[param], sizes[param])):
            plan.refusals[(param,)] = "its range is over-approximated"
            candidates.remove(param)
        elif sympy.sympify(sizes[param]).is_nonpositive:
            plan.refusals[(param,)] = "its range is empty"
            candidates.remove(param)
    if len(candidates) < 2:
        return plan

    shape_extents = {s for name in scope.containers for s in sdfg.arrays[name].shape}

    # How far one iteration of each dimension moves each access
    all_params = set(params)
    movements: list[tuple[str, dict[str, sympy.Basic | None]]] = []
    for name, container in scope.containers.items():
        strides = sdfg.arrays[name].strides
        for access in container.accesses:
            if not access.is_leaf:
                continue
            ranges = access.outer_ranges()
            used = {p for n in _names(access.subset) for p in access.frame.outer_names(n)} & all_params
            if ranges is None:
                movement = dict.fromkeys(used)
            else:
                offset = sum((_unified(r[0]) * _unified(s) for r, s in zip(ranges, strides)), sympy.Integer(0))
                movement = {p: _coefficient(offset, p, all_params) for p in used}
                # The parameters may only move the memlet, not change its size
                varying = {n for r in ranges for bound in (r[1] - r[0], r[2]) for n in _names(sympy.expand(bound))}
                movement.update(dict.fromkeys(varying & used))
            for param in used:
                if movement[param] is None:
                    if allow_index_recovery:
                        continue
                    reason = f'"{name}[{access}]" is not linear in it'
                    plan.refusals.setdefault((param,), reason)
                    if param in candidates:
                        candidates.remove(param)
                else:
                    movement[param] = movement[param] * _unified(bounds[param][2])
            movements.append((name, movement))

    def discontiguity(name: str, movement: dict[str, sympy.Basic | None], outer: str, inner: str) -> str | None:
        """Why an access does not traverse two dimensions contiguously (``None`` if it does or is invariant to them)."""
        outer_step, inner_step = movement.get(outer, 0), movement.get(inner, 0)
        if outer_step is not None and inner_step is not None:
            if outer_step == 0 and inner_step == 0:
                return None
            if outer_step == 0 or inner_step == 0:
                return f'"{name}" is indexed by only one of them'
            if _is_equal(outer_step, _unified(sizes[inner]) * inner_step):
                return None
        return f'accesses to "{name}" are not contiguous'

    def refusal(outer: str, inner: str) -> str | None:
        """Why the outer dimension cannot be merged onto the inner one."""
        if map_entry.schedule == dtypes.ScheduleType.Sequential and params.index(outer) + 1 != params.index(inner):
            return "merging them changes sequential iteration order"
        dependent = [(name, m) for name, m in movements if m.get(outer, 0) != 0 or m.get(inner, 0) != 0]
        if not dependent:
            return "no access depends on them"
        reasons = [discontiguity(name, m, outer, inner) for name, m in dependent]
        if allow_index_recovery and None in reasons:
            return None
        return next((reason for reason in reasons if reason is not None), None)

    def chains(forbidden: set[frozenset[str]], reorder: bool) -> list[list[str]]:
        """
        Maximal chains of dimensions that merge onto each other, outermost first.

        :param forbidden: Sets of dimensions that must not be merged.
        :param reorder: Whether to also merge dimensions onto ones that are outside of them in the map.
        """
        result = [[p] for p in candidates]
        for inner in reversed(candidates):
            # Prefer the closest dimension outside of the inner one, then dimensions that need reordering
            position = params.index(inner)
            before = [p for p in reversed(candidates) if params.index(p) < position]
            after = [p for p in candidates if params.index(p) > position] if reorder else []
            for outer in before + after:
                inner_chain = next(c for c in result if inner in c)
                outer_chain = next(c for c in result if outer in c)
                if inner_chain is outer_chain or inner_chain[0] != inner or outer_chain[-1] != outer:
                    continue
                reason = refusal(outer, inner)
                if reason is not None:
                    if outer in before:
                        plan.refusals.setdefault((outer, inner), reason)
                    continue
                if frozenset(outer_chain + inner_chain) in forbidden:
                    continue
                result.remove(inner_chain)
                outer_chain.extend(inner_chain)
                break
        return [c for c in result if len(c) > 1]

    is_kernel = _is_kernel_map(sdfg, map_entry, scope.containers)
    forbidden: set[frozenset[str]] = set()
    while True:
        merged_chains = chains(forbidden, reorder=True)
        reordered = [c for c in merged_chains if c != sorted(c, key=params.index)]
        if reordered and len(merged_chains[0]) < len(params):
            # Merging dimensions against their order in the map makes the accesses within a group contiguous, but if
            # other dimensions remain, they and the groups are still in the wrong order: a padded Fortran-ordered array
            # yields ``[b_a, c, f_e_d]``, whose outermost dimension has the smallest stride. This can be several times
            # slower than the original map, so only merge such dimensions if none remain.
            # TODO(later): Order map dimensions by stride in a separate pass before flattening to not need this
            for chain in reordered:
                plan.refusals[tuple(chain)] = "merging them reorders the map, but other dimensions remain"
            merged_chains = chains(forbidden, reorder=False)
        plan.groups = [
            DimensionGroup(
                chain,
                [bounds[p][0] for p in chain],
                [bounds[p][2] for p in chain],
                [sizes[p] for p in chain],
                shape_extents,
            )
            for chain in merged_chains
        ]
        if is_kernel and (too_large := _exceeds_kernel_grid(params, plan.groups)) is not None:
            plan.refusals[tuple(too_large[0].params)] = too_large[1]
            forbidden.add(frozenset(too_large[0].params))
            continue
        failure = None
        for name, container in scope.containers.items():
            container.recovering = [
                group
                for group in plan.groups
                if any(
                    discontiguity(name, movement, outer, inner)
                    for other, movement in movements
                    if other == name
                    for outer, inner in zip(group.params, group.params[1:])
                )
            ]
            while True:
                active = [g for g in plan.groups if g not in container.recovering]
                container.merged, failure = _merge_dimensions(sdfg.arrays[name], container, active)
                if failure is None and container.merged and name in scope.fixed:
                    failure = container.merged[0].group, scope.fixed[name]
                if failure is None or not allow_index_recovery:
                    break
                container.recovering.append(failure[0])
            if failure is not None:
                break
        if failure is None:
            break
        group, reason = failure
        plan.refusals[tuple(group.params)] = f'{reason} ("{name}")'
        forbidden.add(frozenset(group.params))

    merged = {p for group in plan.groups for p in group.params}
    plan.recovered = scope.pinned.keys() & merged
    for container in scope.containers.values():
        plan.recovered |= {p for group in container.recovering for p in group.params}
    return plan


# ---------------------------------------------------------------------------------------------------------------------
# Restating accesses
# ---------------------------------------------------------------------------------------------------------------------
def flattened_subset(
    access: ContainerAccess,
    merged: list[MergedDimensions],
    groups: list[DimensionGroup],
    flat_params: list[symbolic.symbol],
    shape: list[symbolic.SymbolicType],
) -> subsets.Range:
    """
    Restates the subset of an access in the parameters and the container dimensions of a flattened map.

    :param access: The access to the original container in the original map.
    :param merged: The dimensions that the view of the container merges.
    :param groups: The groups of map dimensions.
    :param flat_params: The parameter that replaces each group.
    :param shape: The shape of the view, or of the container if there are no merged dimensions.
    :return: The subset in the view (or in the container), in the symbols of the SDFG that the access is in.
    """
    outer_ranges = access.outer_ranges()
    if outer_ranges is None:  # Only possible for memlets that lead to an inner scope
        return subsets.Range([(0, size - 1, 1) for size in shape])
    ranges = dict(enumerate(outer_ranges))
    for m in merged:
        begin = sum((factor * ranges[d][0] for d, factor in m.factors.items()), sympy.Integer(0))
        end = sum((factor * ranges[d][1] for d, factor in m.factors.items()), sympy.Integer(0))
        for d in m.factors:
            del ranges[d]
        ranges[m.base] = (begin, end, 1)
    result = []
    for d, size in zip(sorted(ranges), shape):
        begin, end, step = ranges[d]
        flat_begin = _flattened_index(begin, groups, flat_params)
        flat_end = flat_begin if begin is end else _flattened_index(end, groups, flat_params)
        if flat_begin is None or flat_end is None:
            if access.is_leaf:
                raise ValueError(f"Cannot restate {access.subset} in the parameters of the flattened map")
            # A memlet that leads to an inner scope only has to contain what the scope accesses
            flat_begin, flat_end, step = 0, size - 1, 1
        result.append(tuple(access.frame.to_inner(symbolic.pystr_to_symbolic(b)) for b in (flat_begin, flat_end, step)))
    return subsets.Range(result)


def _flattened_index(
    expr: symbolic.SymbolicType | symbolic.SymExpr | int,
    groups: list[DimensionGroup],
    flat_params: list[symbolic.symbol],
) -> symbolic.SymbolicType | symbolic.SymExpr | int | None:
    """Restates an index in the parameters of the flattened map, or returns ``None`` if it is not linear in them."""
    for group, flat_param in zip(groups, flat_params):
        if not _names(expr) & set(group.params):
            continue
        if isinstance(expr, symbolic.SymExpr):
            return None
        expr = symbolic.equalize_symbol(expr)
        factors = [_coefficient(expr, p, set(group.params)) for p in group.params]
        if any(f is None for f in factors):
            return None
        factors = [f * step for f, step in zip(factors, group.steps)]
        # The innermost dimension moves the index by as much as the flat dimension does
        if any(not _is_equal(f, m * factors[-1]) for f, m in zip(factors, group.multipliers())):
            return None
        first = symbolic.pystr_to_symbolic(expr).subs(
            {s: b for p, b in zip(group.params, group.begins) for s in expr.free_symbols if str(s) == p}
        )
        expr = sympy.expand(factors[-1] * flat_param + first)
    return expr


def flattened_descriptor(
    desc: data.Array, merged: list[MergedDimensions], frame: SymbolFrame | None = None
) -> data.Array:
    """
    Creates the descriptor of a container with merged dimensions. It covers the entire container and begins at its first
    element.

    :param desc: The descriptor of the container.
    :param merged: The dimensions to merge.
    :param frame: The frame of the SDFG that contains the descriptor, if it is nested in the scope of the map.
    :return: The descriptor, of the same type as the original.
    """
    frame = frame or SymbolFrame()
    shape = dict(enumerate(desc.shape))
    # The factors may use symbols of the same name but with other assumptions. Descriptors on both sides of a nested SDFG
    # only remain equivalent if each uses the symbols of the descriptor it is created from.
    own_symbols = symbolic.symlist((*desc.shape, *desc.strides))
    for m in merged:
        extent = sum((frame.to_inner(factor) * (shape[d] - 1) for d, factor in m.factors.items()), sympy.Integer(1))
        for d in m.factors:
            del shape[d]
        shape[m.base] = sympy.expand(symbolic.replace_symbols(sympy.sympify(extent), own_symbols))
    kept = sorted(shape)
    result = copy.deepcopy(desc)
    result.set_shape(
        [shape[d] for d in kept],
        strides=[desc.strides[d] for d in kept],
        total_size=desc.total_size,
        offset=[desc.offset[d] for d in kept],
    )
    return result
