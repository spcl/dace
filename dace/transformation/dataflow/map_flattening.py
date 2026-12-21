"""Linearize rectangular maps, using zero-copy views for contiguous accesses."""

import re
from collections import Counter
from copy import deepcopy
from itertools import accumulate
from operator import mul

import sympy as sp

from dace import Memlet, data, dtypes, subsets, symbolic
from dace.properties import Property, make_properties
from dace.sdfg import nodes, scope, utils
from dace.transformation import transformation
from dace.utils import find_new_name


@make_properties
class MapFlattening(transformation.SingleStateTransformation):
    """Replace a rectangular map with a one-dimensional map in the same iteration order.

    Point accesses that advance one physical element per iteration use a 1-D view
    of the original subset. Other accesses, tasklet expressions and nested sequential
    maps use mixed-radix coordinates reconstructed from the linear index. The map
    must be outermost, with provably nonempty ranges and positive steps.
    """

    map_entry = transformation.PatternNode(nodes.MapEntry)
    gpu_only = Property(dtype=bool, default=False, desc="Only flatten GPU kernel maps.")

    @classmethod
    def expressions(cls):
        return [utils.node_path_graph(cls.map_entry)]

    @staticmethod
    def annotates_memlets():
        return True

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        entry = self.map_entry
        if len(entry.map.params) < 2 or graph.entry_node(entry) is not None or utils.dynamic_map_inputs(graph, entry):
            return False
        if entry.schedule not in (
            dtypes.ScheduleType.Default,
            dtypes.ScheduleType.Sequential,
            dtypes.ScheduleType.CPU_Multicore,
            dtypes.ScheduleType.GPU_Device,
        ):
            return False
        if self.gpu_only and entry.schedule != dtypes.ScheduleType.GPU_Device:
            return False
        if entry.schedule == dtypes.ScheduleType.GPU_Device:
            if entry.map.gpu_block_size is not None or scope.is_devicelevel_gpu(sdfg, graph, entry):
                return False
        if any(tile != 1 for tile in entry.map.range.tile_sizes):
            return False
        params = set(entry.map.params)
        if params & (entry.map.range.free_symbols | sdfg.arrays.keys()):
            return False
        for begin, end, step in entry.map.range:
            if any(isinstance(bound, symbolic.SymExpr) for bound in (begin, end, step)):
                return False
            if sp.sympify(step).is_positive is not True or sp.sympify(end - begin).is_nonnegative is not True:
                return False

        for node in graph.scope_subgraph(entry, False, False).nodes():
            if isinstance(node, nodes.MapEntry):
                if node.schedule != dtypes.ScheduleType.Sequential or params.intersection(node.map.params):
                    return False
            elif isinstance(node, nodes.Tasklet):
                if node.language not in (dtypes.Language.Python, dtypes.Language.CPP):
                    return False
                if entry.schedule == dtypes.ScheduleType.GPU_Device and node.language == dtypes.Language.CPP:
                    if re.search(
                        r"\b(threadIdx|blockIdx|blockDim|gridDim|__syncthreads\w*|__syncwarp)\b", node.code.as_string
                    ):
                        return False
            elif isinstance(node, nodes.AccessNode):
                if params & set(map(str, node.desc(sdfg).free_symbols)):
                    return False
            elif not isinstance(node, nodes.MapExit):
                return False
        return True

    @staticmethod
    def _view_origin(memlet, desc, starts, point, linear_index):
        """Return the base coordinates if the point's physical offset is linear in the flat index."""
        if memlet.other_subset is not None or memlet.subset is None or memlet.subset.num_elements() != 1:
            return None
        coords = memlet.subset.min_element()
        if any(isinstance(coord, symbolic.SymExpr) for coord in coords):
            return None
        offset = sp.expand(sum(coord * stride for coord, stride in zip(coords, desc.strides)))
        if sp.expand(offset.subs(point) - offset.subs(starts) - linear_index) != 0:
            return None
        return [coord.subs(starts) for coord in coords]

    @staticmethod
    def _rebase_memlet(memlet, name, subset):
        result = deepcopy(memlet)
        result.data = name
        result.subset = deepcopy(subset)
        return result

    def _add_views(self, graph, sdfg, starts, point, linear_index, flat, size, used):
        entry = self.map_entry
        exit_node = graph.exit_node(entry)
        inputs, outputs = graph.in_edges(entry), graph.out_edges(exit_node)
        writes = Counter(edge.data.data for edge in outputs)
        aliased = {edge.data.data for edge in inputs if edge.data.data in writes}
        aliased.update(name for name, count in writes.items() if count > 1)
        full_view = subsets.Range([(0, size - 1, 1)])
        element = subsets.Range([(flat, flat, 1)])
        for reading, outer_edges in ((True, inputs), (False, outputs)):
            for outer in outer_edges:
                base = outer.src if reading else outer.dst
                base_conn = outer.src_conn if reading else outer.dst_conn
                memlet = outer.data
                if (
                    not isinstance(base, nodes.AccessNode)
                    or base_conn is not None
                    or base.data != memlet.data
                    or base.data in aliased
                    or memlet.other_subset is not None
                    or memlet.subset is None
                    or memlet.subset.num_elements() != size
                ):
                    continue
                desc = base.desc(sdfg)
                if type(desc) is not data.Array:
                    continue
                connector = outer.dst_conn if reading else outer.src_conn
                if connector is None or not connector.startswith("IN_" if reading else "OUT_"):
                    continue
                tree = graph.memlet_tree(outer)
                if not tree.children:
                    continue
                origin = memlet.subset.min_element()
                branches = list(tree.traverse_children(include_self=False))
                for branch in branches:
                    edge = branch.edge
                    if (
                        edge.data.data != base.data
                        or self._view_origin(edge.data, desc, starts, point, linear_index) != origin
                    ):
                        break
                    if not branch.children:
                        tasklet = edge.dst if reading else edge.src
                        conn = edge.dst_conn if reading else edge.src_conn
                        if not isinstance(tasklet, nodes.Tasklet) or edge.data.dynamic:
                            break
                        connectors = tasklet.in_connectors if reading else tasklet.out_connectors
                        if isinstance(connectors[conn], dtypes.pointer):
                            break
                else:
                    view_name = find_new_name(base.data + "_flat", used)
                    used.add(view_name)
                    sdfg.add_view(
                        view_name,
                        [size],
                        desc.dtype,
                        storage=desc.storage,
                        may_alias=desc.may_alias,
                    )
                    view = graph.add_access(view_name)
                    binding = Memlet(data=base.data, subset=deepcopy(memlet.subset), other_subset=deepcopy(full_view))
                    view_memlet = self._rebase_memlet(memlet, view_name, full_view)
                    graph.remove_edge(outer)
                    if reading:
                        view.add_in_connector("views")
                        graph.add_edge(base, None, view, "views", binding)
                        graph.add_edge(view, None, entry, connector, view_memlet)
                    else:
                        view.add_out_connector("views")
                        graph.add_edge(view, "views", base, None, binding)
                        graph.add_edge(exit_node, connector, view, None, view_memlet)
                    for branch in branches:
                        branch.edge.data = self._rebase_memlet(branch.edge.data, view_name, element)

    def apply(self, graph, sdfg):
        entry = self.map_entry
        subgraph = graph.scope_subgraph(entry, True, True)
        used = subgraph.used_symbols(all_symbols=True) | set(entry.map.params)
        for node in subgraph.nodes():
            if isinstance(node, nodes.Tasklet):
                used.update(re.findall(r"\b\w+\b", node.code.as_string))
                used.update(node.in_connectors)
                used.update(node.out_connectors)
            elif isinstance(node, nodes.MapEntry):
                used.update(node.map.params)
        used.update(sdfg.arrays, sdfg.symbols, sdfg.constants_prop)
        name = find_new_name("__flat_idx", used)
        used.add(name)
        flat = symbolic.symbol(name)
        params = [symbolic.symbol(param) for param in entry.map.params]
        starts = dict(zip(params, (begin for begin, _, _ in entry.map.range)))
        steps = [step for _, _, step in entry.map.range]
        sizes = entry.map.range.size(for_codegen=True)
        products = list(accumulate(reversed(sizes), mul, initial=sp.Integer(1)))
        size, suffixes = products[-1], products[-2::-1]
        point = {param: starts[param] for param, extent in zip(params, sizes) if extent == 1}
        linear_index = sum(
            (param - starts[param]) * suffix / step
            for param, step, suffix in zip(params, steps, suffixes)
            if param not in point
        )

        self._add_views(graph, sdfg, starts, point, linear_index, flat, size, used)

        replacements = {}
        for param, extent, suffix, step in zip(params, sizes, suffixes, steps):
            if extent == 1:
                replacements[param] = starts[param]
            else:
                digit = symbolic.int_floor(flat, suffix)
                if suffix * extent != size:
                    digit = symbolic.CMod(digit, extent)
                replacements[param] = starts[param] + step * digit
        graph.scope_subgraph(entry, True, True).replace_dict(
            {str(param): symbolic.symstr(expr) for param, expr in replacements.items()}, replacements
        )
        entry.map.params = [name]
        entry.map.range = subsets.Range([(0, size - 1, 1)])
        entry.map.collapse = 1
