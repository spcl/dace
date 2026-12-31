# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Finds the dimensions of a map that :class:`~dace.transformation.dataflow.map_flattening.MapFlattening` can merge.

For example, consider this program:

.. code-block:: python

    @dace.program
    def scale(A: dace.float64[M, N, K], B: dace.float64[M, N, K], c: dace.float64[K]):
        for i, j, k in dace.map[0:M, 0:N, 0:K]:
            B[i, j, k] = A[i, j, k] * c[k]

One iteration of ``i`` moves the accesses to ``A`` and ``B`` by ``N * K`` elements, and one of ``j`` by ``K`` elements.
Hence, the next iteration of ``i`` begins where the ``N`` iterations of ``j`` end, and neither of them moves ``c[k]``.
The two dimensions can become one:

.. code-block:: python

    @dace.program
    def scale(A: dace.float64[M, N, K], B: dace.float64[M, N, K], c: dace.float64[K]):
        flat_A = A.reshape(M * N, K)  # Views of the same memory
        flat_B = B.reshape(M * N, K)
        for i_j, k in dace.map[0:M * N, 0:K]:
            flat_B[i_j, k] = flat_A[i_j, k] * c[k]

``j`` and ``k`` remain separate: they are contiguous in ``A`` and ``B`` as well, but each iteration of ``j`` begins at the
first element of ``c`` again.

In general, two neighboring dimensions are merged if every access in the map either moves by ``size(inner)`` times as many
elements for the outer dimension as for the inner one, or does not depend on both, and if nothing but memory accesses
uses them. The number of elements considers the strides of a container, so arrays may be padded.

With index recovery, dimensions are also merged if this only holds for some of the containers. All other containers and
uses then compute the original indices, e.g., ``d[j]`` becomes ``d[i_j % N]``.
"""

import ast
import copy
import math
from collections import defaultdict
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field

import sympy

from dace import data, dtypes, subsets, symbolic
from dace.frontend.python import astutils
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import SDFG, SDFGState, dealias, nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.memlet_utils import MemletReplacer

#: The largest extent of the second and third dimensions of a GPU kernel's grid.
MAX_KERNEL_GRID_SIZE = 65535


@dataclass
class DimensionGroup:
    """Neighboring map dimensions to merge into one, outermost first."""

    params: list[str]
    begins: list[symbolic.SymbolicType]
    steps: list[symbolic.SymbolicType]
    sizes: list[symbolic.SymbolicType]
    size: symbolic.SymbolicType  #: The number of iterations of the merged dimension.

    def multipliers(self) -> list[symbolic.SymbolicType]:
        """For each parameter, the distance in the merged dimension between two of its consecutive iterations."""
        return [math.prod(self.sizes[k + 1 :]) for k in range(len(self.sizes))]

    def is_contiguous(self, index: symbolic.SymbolicType) -> bool:
        """Whether an index or offset moves by the same distance in each iteration of the merged dimension."""
        movements = []
        for param, step in zip(self.params, self.steps):
            affine = symbolic.affine_coefficients(index, symbolic.symbol(param))
            if affine is None:
                return False
            movements.append(affine[0] * step)
        return all(_is_equal(m, multiplier * movements[-1]) for m, multiplier in zip(movements, self.multipliers()))

    def restate(self, index: symbolic.SymbolicType, flat_param: symbolic.symbol) -> symbolic.SymbolicType:
        """Restates an index that is contiguous in this group with the parameter of the merged dimension."""
        # The innermost dimension moves the index by as much as the merged one, which continues beyond its size
        values = dict(zip(self.params, self.begins))
        values[self.params[-1]] = self.begins[-1] + self.steps[-1] * flat_param
        return sympy.expand(symbolic.replace_symbols(index, values))

    def recovered_indices(self, flat_param: symbolic.symbol) -> dict[str, symbolic.SymbolicType]:
        """The values of the original parameters."""
        values = {}
        for k, multiplier in enumerate(self.multipliers()):
            index = flat_param if multiplier == 1 else symbolic.int_floor(flat_param, multiplier)
            if k > 0:
                index = sympy.Mod(index, self.sizes[k])
            values[self.params[k]] = self.begins[k] + self.steps[k] * index
        return values


@dataclass
class ContainerPlan:
    """How a map accesses a container, and how that changes."""

    desc: data.Array
    accesses: list[subsets.Range] = field(default_factory=list)  #: What the tasklets etc. in the scope access.
    opaque: str | None = None  #: Why the accesses cannot be restated, if so.
    recovers_indices: bool = False  #: Whether the container is still accessed with the original indices.
    merged: list[set[int]] = field(default_factory=list)  #: Sets of dimensions that a view has to merge.

    def depends_on(self, params: Collection[str]) -> bool:
        """Whether the accesses depend on any of the given map parameters."""
        return self.opaque is not None or any(names_in(access) & set(params) for access in self.accesses)

    def indexed_dimensions(self, group: DimensionGroup) -> set[int]:
        """The dimensions of the container that a group of map dimensions indexes."""
        return {d for a in self.accesses for d, r in enumerate(a.ndrange()) if names_in(r[0]) & set(group.params)}

    def find_mismatch(self, group: DimensionGroup) -> str | None:
        """Finds out why the accesses cannot use the merged index of a group (``None`` if they can)."""
        if self.opaque is not None:
            return self.opaque
        dims = self.indexed_dimensions(group)
        for access in self.accesses:
            if not names_in(access) & set(group.params):
                continue
            if any(_changes_size(r, group.params) for r in access.ndrange()):
                return f"the size of [{access}] depends on them"
            if not group.is_contiguous(access.at([0] * len(self.desc.shape), self.desc.strides)):
                return f"[{access}] is not contiguous"
        if len(dims) > 1:
            try:
                self.desc.flat_dimensions([dims])
            except ValueError as ex:
                return str(ex)
            # A tasklet may rely on the stride of a range
            if any(not _is_equal(*access.ndrange()[d][:2]) for access in self.accesses for d in dims):
                return "a memlet moves a range of a dimension that would be merged"
        return None


@dataclass
class MapFlatteningPlan:
    """The result of :func:`plan_map_flattening`."""

    groups: list[DimensionGroup] = field(default_factory=list)  #: Sets of at least two dimensions to merge.
    containers: dict[str, ContainerPlan] = field(default_factory=dict)  #: The containers that the scope accesses.
    refusals: dict[tuple[str, ...], str] = field(default_factory=dict)  #: Map parameters -> why they stay separate.
    nested: list[nodes.NestedSDFG] = field(default_factory=list)  #: Nested SDFGs in the scope, outermost first.
    recovered: set[str] = field(default_factory=set)  #: Merged parameters whose values are still needed in the scope.


def names_in(expr) -> set[str]:
    """The names of the symbols in an expression or subset."""
    if isinstance(expr, symbolic.SymExpr):
        return names_in(expr.expr) | names_in(expr.approx)
    if isinstance(expr, (sympy.Basic, subsets.Subset)):
        return {str(s) for s in expr.free_symbols}
    return set()  # A number, or no subset


def _is_equal(a: symbolic.SymbolicType, b: symbolic.SymbolicType) -> bool:
    """Whether two expressions are provably equal. Symbols are compared by name, as their assumptions may differ."""
    if isinstance(a, symbolic.SymExpr) or isinstance(b, symbolic.SymExpr):
        return False
    difference = sympy.expand(symbolic.equalize_symbol(sympy.sympify(a) - sympy.sympify(b)))
    return difference == 0 or (bool(difference.has(sympy.Function, sympy.Pow)) and symbolic.is_zero(difference))


def _changes_size(bounds: tuple[symbolic.SymbolicType, ...], params: Collection[str]) -> bool:
    """Whether map parameters do more to a range than to move it (or might, if it is over-approximated)."""
    begin, end, step = bounds
    if any(isinstance(b, symbolic.SymExpr) for b in bounds):
        return True
    return bool((names_in(sympy.expand(end - begin)) | names_in(step)) & set(params))


class _ScopeUses:
    """Collects how a map scope, including the nested SDFGs in it, uses containers and the map parameters."""

    def __init__(self, sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry):
        self.sdfg = sdfg
        self.params = set(map_entry.map.params)
        self.containers: dict[str, ContainerPlan] = {}
        self.unmergeable: dict[str, str] = {}  #: Map parameter -> why it cannot be merged at all.
        self.pinned: dict[str, str] = {}  #: Map parameter -> what else than an access needs its value.
        self.nested: list[nodes.NestedSDFG] = []
        self.has_cpp_tasklets = False

        #: The symbols that restated accesses may use
        self.symbols = {name for bounds in map_entry.map.range.ranges for bound in bounds for name in names_in(bound)}
        for param in self.symbols & self.params:
            self.unmergeable[param] = "it defines the range of another dimension"

        scope = state.scope_subgraph(map_entry)
        accesses = []
        for edge in [*state.out_edges(map_entry), *state.in_edges(state.exit_node(map_entry))]:
            if edge.data.is_empty():
                continue
            is_read = edge.src is map_entry
            path = state.memlet_path(edge)
            node = path[0].src if is_read else path[-1].dst
            if isinstance(node, nodes.AccessNode) and isinstance(node.desc(sdfg), data.Array):
                self.containers.setdefault(node.data, ContainerPlan(node.desc(sdfg)))
                self.symbols |= {str(s) for s in node.desc(sdfg).used_symbols(all_symbols=True)}
                accesses.append((edge, node.data, is_read))
        self._collect_graph(
            sdfg,
            state,
            [n for n in scope.nodes() if n not in (map_entry, state.exit_node(map_entry))],
            scope.edges(),
            accesses,
            {name: name for name in self.containers},
        )

    def _pin(self, names: Iterable[str], reason: str):
        for param in self.params.intersection(names):
            self.pinned.setdefault(param, reason)

    def _collect_graph(
        self,
        sdfg: SDFG,
        state: SDFGState,
        graph_nodes: Collection[nodes.Node],
        edges: Collection[MultiConnectorEdge[Memlet]],
        accesses: list[tuple[MultiConnectorEdge[Memlet], str, bool]],
        containers: dict[str, str],
    ):
        """
        Collects the uses in the scope or in a state of a nested SDFG.

        :param accesses: The outermost edges of the memlet trees that access containers, the names of the containers,
                         and whether they are read.
        :param containers: The names of the containers in this SDFG -> their names in the SDFG that contains the map.
        """
        collected: set[tuple[int, bool]] = set()  # Memlets, and whether their subset or other subset
        received: dict[nodes.NestedSDFG, dict[str, str]] = defaultdict(dict)
        for outermost, name, is_read in accesses:
            container = self.containers[containers[name]]
            for tree in state.memlet_tree(outermost).traverse_children(include_self=True):
                edge = tree.edge
                is_subset = edge.data.data == name
                subset = edge.data.subset if is_subset else edge.data.other_subset
                collected.add((id(edge), is_subset))
                node, connector = (edge.dst, edge.dst_conn) if is_read else (edge.src, edge.src_conn)
                if not isinstance(subset, subsets.Range) or any(tile != 1 for tile in subset.tile_sizes):
                    container.opaque = "a memlet does not specify which part of the container it moves"
                elif tree.children:
                    continue
                elif isinstance(node, nodes.AccessNode) and node.data == name:
                    container.opaque = "the scope copies the container to itself"
                elif isinstance(node, (nodes.EntryNode, nodes.ExitNode)) and (connector or "IN_").startswith(
                    ("IN_", "OUT_")
                ):
                    container.opaque = "the scope passes the container through a map"
                elif isinstance(node, nodes.NestedSDFG):
                    inner = node.sdfg.arrays.get(connector) if node.sdfg is not None else None
                    if inner is None or not dealias.same_container(
                        sdfg.arrays[name], inner, set(node.sdfg.symbols), node
                    ):
                        container.opaque = "a nested SDFG uses another descriptor for the container"
                    else:
                        received[node][connector] = containers[name]
                else:
                    container.accesses.append(subset)

        for node in graph_nodes:
            for param in self.params & node.new_symbol_names(sdfg, state):
                self.unmergeable[param] = f'node "{node.label}" uses the same name'
            if isinstance(node, nodes.NestedSDFG):
                self._collect_nested(node, received[node], containers)
            elif isinstance(node, nodes.AccessNode):
                symbols = {str(s) for s in node.desc(sdfg).used_symbols(all_symbols=True)}
                self._pin(symbols, f'the size of "{node.data}" depends on it')
                if sdfg is self.sdfg:
                    for param in symbols & self.params:
                        self.unmergeable[param] = f'the size of "{node.data}" depends on it'
                    if node.data in containers:
                        self.containers[node.data].opaque = "the scope accesses the container from within the map"
            elif isinstance(node, nodes.Tasklet) and node.language != dtypes.Language.Python:
                self.has_cpp_tasklets = True
                names = symbolic.symbols_in_code(node.code.as_string)
                self._pin(
                    names - node.in_connectors.keys() - node.out_connectors.keys(), f'node "{node.label}" uses it'
                )
            else:
                self._pin(map(str, node.free_symbols), f'node "{node.label}" uses it')

        for edge in edges:
            memlet = edge.data
            for subset, is_subset in ((memlet.subset, True), (memlet.other_subset, False)):
                if (id(edge), is_subset) not in collected:
                    self._pin(names_in(subset), f'it indexes "{memlet.data}" within the scope')
            if (id(edge), True) not in collected:
                self._pin(names_in(memlet.volume), f'the volume of "{memlet.data}" depends on it')

    def _collect_nested(self, node: nodes.NestedSDFG, received: dict[str, str], containers: dict[str, str]):
        """
        Collects the uses in a nested SDFG.

        :param received: The containers that the nested SDFG receives.
        :param containers: The containers in the SDFG that contains the node.
        """
        # The name of a symbol has to have the same meaning in a nested SDFG (see ``integrate_nested_sdfg``)
        for name, value in node.symbol_mapping.items():
            if str(value) != name:
                self._collect_opaque_code(str(value), containers)
        if node.sdfg is None:  # Not loaded
            self._pin(node.symbol_mapping.keys(), f'node "{node.label}" uses it')
            return
        self.nested.append(node)
        nsdfg = node.sdfg
        redefined = dealias.defined_symbols(nsdfg) | {n for n, v in node.symbol_mapping.items() if str(v) != n}
        for name in (self.params | self.symbols) & redefined:
            for param in {name} if name in self.params else self.params:
                self.unmergeable[param] = f'nested SDFG "{node.label}" redefines "{name}"'

        for name, desc in nsdfg.arrays.items():
            if desc.transient:
                self._pin(map(str, desc.used_symbols(all_symbols=True)), f'the size of "{name}" depends on it')
        for edge in nsdfg.all_interstate_edges():
            for code in (edge.data.condition, *map(CodeBlock, edge.data.assignments.values())):
                self._collect_code(code, nsdfg, received)
        for block in nsdfg.all_control_flow_blocks():
            for code in block.get_meta_codeblocks():
                self._collect_code(code, nsdfg, received)
        for state in nsdfg.states():
            accesses = [
                (edge, access.data, edge.src is access)
                for access in state.data_nodes()
                if access.data in received
                for edge in state.all_edges(access)
                if not edge.data.is_empty()
            ]
            self._collect_graph(nsdfg, state, state.nodes(), state.edges(), accesses, received)

    def _collect_code(self, code: CodeBlock, sdfg: SDFG, containers: dict[str, str]):
        """Collects the uses in the code of an interstate edge or control flow region."""
        if code.language != dtypes.Language.Python or not containers:
            self._collect_opaque_code(code.as_string, containers)
            return

        def collect(memlet: Memlet) -> Memlet:
            self.containers[containers[memlet.data]].accesses.append(memlet.subset)
            return Memlet(data=memlet.data, subset="0")

        # What remains in a copy of the code without the accesses are other uses
        replacer = MemletReplacer(sdfg.arrays, collect, set(containers))
        for statement in code.code:
            indices = [n.slice for n in ast.walk(statement) if isinstance(n, ast.Subscript)]
            if any(isinstance(n, (ast.Subscript, ast.Call)) for index in indices for n in ast.walk(index)):
                self._collect_opaque_code(astutils.unparse(statement), containers)  # An indirect access
                continue
            remaining = replacer.visit(copy.deepcopy(statement))
            self._pin({n.id for n in ast.walk(remaining) if isinstance(n, ast.Name)}, "control flow depends on it")

    def _collect_opaque_code(self, code: str, containers: dict[str, str]):
        """Collects the uses in code that is not analyzed any further."""
        names = symbolic.symbols_in_code(code)
        self._pin(names, "a nested SDFG uses it")
        for name in names & containers.keys():
            self.containers[containers[name]].opaque = "a nested SDFG uses it in its control flow or symbols"


def runs_on_gpu(map_entry: nodes.MapEntry, descriptors: Iterable[data.Data]) -> bool:
    """Whether a map is scheduled on the GPU, or will be because of the containers it accesses."""
    if map_entry.map.schedule == dtypes.ScheduleType.Default:
        return any(desc.storage == dtypes.StorageType.GPU_Global for desc in descriptors)
    return map_entry.map.schedule in dtypes.GPU_SCHEDULES


def plan_map_flattening(
    sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry, allow_index_recovery: bool = False
) -> MapFlatteningPlan:
    """
    Finds the neighboring dimensions of a map that can be merged. See the module documentation for the conditions. Does
    not modify the SDFG.

    :param sdfg: The SDFG that contains the map.
    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :param allow_index_recovery: Whether to merge dimensions that only some of the containers are contiguous in.
    :return: The plan, which has no groups if there is nothing to flatten.
    """
    params = list(map_entry.map.params)
    map_range = map_entry.map.range
    uses = _ScopeUses(sdfg, state, map_entry)
    plan = MapFlatteningPlan(containers=uses.containers, nested=uses.nested)
    on_gpu = runs_on_gpu(map_entry, [c.desc for c in uses.containers.values()])
    if any(tile != 1 for tile in map_range.tile_sizes):
        plan.refusals[tuple(params)] = "the map has tiled dimensions"
        return plan
    if on_gpu and uses.has_cpp_tasklets:
        plan.refusals[tuple(params)] = "C++ tasklets may depend on the thread and block IDs"
        return plan

    # ``Range.size`` rounds up, which remains in the expression if a bound is not known to be an integer (e.g., a member
    # of a structure) and is then computed in floating point. There is nothing to round if the step is one.
    sizes = {
        param: end - begin + 1 if step == 1 else size
        for param, (begin, end, step), size in zip(params, map_range.ranges, map_range.size())
    }
    bounds = dict(zip(params, map_range.ranges))
    separate = dict(uses.unmergeable) if allow_index_recovery else uses.pinned | uses.unmergeable
    for param in params:
        if any(isinstance(b, symbolic.SymExpr) for b in (*bounds[param], sizes[param])):
            separate[param] = "its range is over-approximated"
        elif sympy.sympify(sizes[param]).is_nonpositive:
            separate[param] = "its range is empty"
    plan.refusals.update({(param,): reason for param, reason in separate.items()})

    # The product of two negative sizes is positive, but both ranges are empty. Sizes of containers are never negative.
    known_nonnegative = {str(size) for c in uses.containers.values() for size in c.desc.shape}

    def make_group(group: list[str]) -> DimensionGroup:
        return DimensionGroup(
            group,
            [bounds[p][0] for p in group],
            [bounds[p][2] for p in group],
            [sizes[p] for p in group],
            math.prod(sizes[p] if str(sizes[p]) in known_nonnegative else sympy.Max(0, sizes[p]) for p in group),
        )

    def find_refusal(outer: str, inner: str, merged: list[str]) -> str | None:
        """Finds out why a dimension cannot be merged with the next one and those ``merged`` with it already."""
        if outer in separate or inner in separate:
            return separate.get(outer) or separate.get(inner)
        pair = make_group([outer, inner])
        dependent = {name: c.find_mismatch(pair) for name, c in plan.containers.items() if c.depends_on(pair.params)}
        if not dependent:
            return "no access depends on them"
        mismatches = [f'"{name}": {reason}' for name, reason in dependent.items() if reason is not None]
        if mismatches and not (allow_index_recovery and len(mismatches) < len(dependent)):
            return mismatches[0]
        # The last dimension of a map becomes the first one of a kernel grid, which is practically unlimited. The third
        # one consists of all remaining dimensions, so that merging can only increase the second one.
        if on_gpu and map_entry.map.schedule != dtypes.ScheduleType.GPU_ThreadBlock:
            if merged[-1] == params[-2] and params[-1] not in (outer, *merged):
                size = sympy.sympify(make_group([outer, *merged]).size)
                if not size.is_Integer or size > MAX_KERNEL_GRID_SIZE:
                    return "the size of the GPU kernel grid may exceed the hardware limit"
        return None

    def merge_neighbors(order: list[str]) -> list[list[str]]:
        result = [[order[-1]]]
        for outer, inner in zip(order[-2::-1], order[:0:-1]):
            refusal = find_refusal(outer, inner, result[0])
            if refusal is None:
                result[0].insert(0, outer)
            else:
                plan.refusals.setdefault((outer, inner), refusal)
                result.insert(0, [outer])
        return result

    merged = merge_neighbors(params)
    if len(merged) == len(params) and map_entry.map.schedule != dtypes.ScheduleType.Sequential:
        # In Fortran-ordered arrays, dimensions are contiguous in the opposite order. If only some of them merge, the
        # others remain in the wrong order, which can be much slower than the original map.
        # TODO(later): Order map dimensions by stride in a separate pass before flattening to not need this
        reversed_merged = merge_neighbors(params[::-1])
        if len(reversed_merged) == 1:
            merged = reversed_merged
    groups = [make_group(group) for group in merged if len(group) > 1]

    for name, container in plan.containers.items():
        used = [group for group in groups if container.depends_on(group.params)]
        for group in used:
            # Dimensions that several groups index become one as well
            dims = container.indexed_dimensions(group)
            overlapping = [other for other in container.merged if other & dims]
            container.merged = [other for other in container.merged if not other & dims]
            container.merged.append(dims.union(*overlapping))
        container.merged = [dims for dims in container.merged if len(dims) > 1]
        try:
            container.desc.flat_dimensions(container.merged)
            mismatch = next((m for group in used if (m := container.find_mismatch(group))), None)
        except ValueError as ex:
            mismatch = str(ex)
        if mismatch is not None:
            if not allow_index_recovery:
                plan.refusals[tuple(params)] = f'"{name}": {mismatch}'
                return plan
            container.recovers_indices = True
            container.merged = []
            plan.recovered |= {p for group in used for p in group.params}
    if groups and all(c.recovers_indices for c in plan.containers.values() if c.depends_on(params)):
        plan.refusals[tuple(params)] = "every container needs the original indices"
        return plan

    plan.groups = groups
    plan.recovered |= uses.pinned.keys() & {p for group in groups for p in group.params}
    return plan


def flattened_subset(
    subset: subsets.Range,
    desc: data.Array,
    flat_desc: data.Array,
    merged: list[set[int]],
    groups: list[DimensionGroup],
    flat_params: list[symbolic.symbol],
) -> subsets.Range:
    """
    Restates a subset of a container for its view and the parameters of the flattened map.

    :param subset: The subset of the container in the original map.
    :param desc: The descriptor of the container.
    :param flat_desc: The descriptor of the view, or of the container if it needs none.
    :param merged: The dimensions of the container that the view merges.
    :param groups: The groups of map dimensions.
    :param flat_params: The parameter that replaces each group.
    :return: The subset of the view. If a memlet leads to an inner scope and is not contiguous, this is a superset.
    """
    ranges = subset.ndrange()
    result = []
    for factors, size in zip(desc.flat_dimensions(merged), flat_desc.shape):
        dims = [ranges[d] for d in factors]
        if len(dims) == 1:
            begin, end, step = dims[0]
        elif any(isinstance(b, symbolic.SymExpr) for r in dims for b in r):
            begin, end, step = 0, size - 1, 1
        else:
            begin, end = (sum(f * r[bound] for f, r in zip(factors.values(), dims)) for bound in (0, 1))
            step = 1
        for group, flat_param in zip(groups, flat_params):
            if not (names_in(begin) | names_in(end) | names_in(step)) & set(group.params):
                continue
            if (
                not any(isinstance(b, symbolic.SymExpr) for b in (begin, end, step))
                and not names_in(step) & set(group.params)
                and group.is_contiguous(begin)
                and group.is_contiguous(end)
            ):
                begin, end = group.restate(begin, flat_param), group.restate(end, flat_param)
            else:
                begin, end, step = 0, size - 1, 1
        result.append((begin, end, step))
    return subsets.Range(result)
