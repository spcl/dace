# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Contains classes that distribute Map computations"""

from copy import deepcopy
from functools import reduce
from numbers import Number

import sympy

import dace
from dace import data, subsets, symbolic
from dace.sdfg import dealias, nodes
from dace.sdfg import utils as sdutil
from dace.transformation import transformation as pm
from dace.transformation.refusal import Refusal
from dace.transformation.subgraph.helpers import subgraph_from_maps


class ElementWiseArrayOperation(pm.SingleStateTransformation):
    """Distributes element-wise array operations."""

    map_entry = pm.PatternNode(nodes.MapEntry)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.map_entry)]

    def can_be_applied(self, graph: dace.SDFGState, expr_index: int, sdfg: dace.SDFG, permissive: bool = False):

        map_entry = self.map_entry
        map_exit = graph.exit_node(map_entry)
        params = [dace.symbol(p) for p in map_entry.map.params]

        if "commsize" in map_entry.map.range.free_symbols:
            return Refusal(
                "The map range depends on the number of MPI processes, so the map is already distributed",
                map_entry.map.range,
            )
        if "Px" in map_entry.map.range.free_symbols:
            return Refusal(
                "The map range depends on the number of rows of the process grid, so the map is already distributed",
                map_entry.map.range,
            )
        if "Py" in map_entry.map.range.free_symbols:
            return Refusal(
                "The map range depends on the number of columns of the process grid, so the map is already distributed",
                map_entry.map.range,
            )

        # If the map iterators are used in the code of a Tasklet,
        # then we cannot flatten them (currently).
        # See, for example, samples/simple/mandelbrot.py
        for node in subgraph_from_maps(sdfg, graph, [map_entry]):
            if isinstance(node, dace.nodes.CodeNode):
                for p in params:
                    if str(p) in node.free_symbols:
                        return Refusal("A map parameter is used in the code of a node in the map", p, node)

        inputs = dict()
        for _, _, _, _, m in graph.out_edges(map_entry):
            if not m.data:
                continue
            desc = sdfg.arrays[m.data]
            if desc not in inputs.keys():
                inputs[desc] = []
            inputs[desc].append(m.subset)

        for desc, accesses in inputs.items():
            if isinstance(desc, dace.data.Scalar):
                continue
            elif isinstance(desc, (dace.data.Array, dace.data.View)):
                if list(desc.shape) == [1]:
                    continue
                for a in accesses:
                    if a.num_elements() != 1:
                        return Refusal(
                            "A memlet in the map reads more or less than one element of a container", a, desc
                        )
                    indices = a.min_element()
                    unmatched_indices = set(params)
                    unmatched_indices.difference_update(indices)
                    if len(unmatched_indices) > 0:
                        return Refusal(
                            "A memlet that reads a container in the map is not indexed by every map parameter",
                            a,
                            desc,
                            unmatched_indices,
                        )
            else:
                return Refusal("The map reads a container that is neither a scalar nor an array", desc)

        outputs = dict()
        for _, _, _, _, m in graph.in_edges(map_exit):
            if m.wcr:
                return Refusal("An output of the map uses write-conflict resolution", m)
            desc = sdfg.arrays[m.data]
            if desc not in outputs.keys():
                outputs[desc] = []
            outputs[desc].append(m.subset)

        for desc, accesses in outputs.items():
            if isinstance(desc, (dace.data.Array, dace.data.View)):
                for a in accesses:
                    if a.num_elements() != 1:
                        return Refusal(
                            "A memlet in the map writes more or less than one element of a container", a, desc
                        )
                    indices = a.min_element()
                    unmatched_indices = set(params)
                    for idx in indices:
                        if idx in unmatched_indices:
                            unmatched_indices.remove(idx)
                    if len(unmatched_indices) > 0:
                        return Refusal(
                            "A memlet that writes a container in the map is not indexed by every map parameter",
                            a,
                            desc,
                            unmatched_indices,
                        )
            else:
                return Refusal("The map writes a container that is not an array", desc)

        return True

    def apply(self, graph: dace.SDFGState, sdfg: dace.SDFG):
        map_entry = self.map_entry
        map_exit = graph.exit_node(map_entry)

        sz = dace.symbol("commsize", dtype=dace.int32)

        def _prod(sequence):
            return reduce(lambda a, b: a * b, sequence, 1)

        # NOTE: Maps with step in their ranges are currently not supported
        if len(map_entry.map.params) == 1:
            params = map_entry.map.params
            ranges = [(0, (e - b + 1) / sz - 1, 1) for b, e, _ in map_entry.map.range]
            strides = [1]
        else:
            params = ["__iflat"]
            sizes = map_entry.map.range.size_exact()
            total_size = _prod(sizes)
            ranges = [(0, (total_size) / sz - 1, 1)]
            strides = [_prod(sizes[i + 1 :]) for i in range(len(sizes))]

        root_name = sdfg.temp_data_name()
        sdfg.add_scalar(root_name, dace.int32, transient=True)
        root_node = graph.add_access(root_name)
        root_tasklet = graph.add_tasklet("_set_root_", {}, {"__out"}, "__out = 0")
        graph.add_edge(root_tasklet, "__out", root_node, None, dace.Memlet.simple(root_name, "0"))

        from dace.libraries.comm import Bcast, Gather, Scatter

        inputs = set()
        for src, _, _, _, m in graph.in_edges(map_entry):
            if not isinstance(src, nodes.AccessNode):
                raise NotImplementedError
            desc = src.desc(sdfg)
            if not isinstance(desc, (data.Scalar, data.Array)):
                raise NotImplementedError
            if list(desc.shape) != m.src_subset.size_exact():
                # Second attempt
                # TODO: We need a solution for symbols not matching
                if str(list(desc.shape)) != str(m.src_subset.size_exact()):
                    raise NotImplementedError
            inputs.add(src)

        for inp in inputs:
            desc = inp.desc(sdfg)

            if isinstance(desc, data.Scalar):
                local_access = graph.add_access(inp.data)
                bcast_node = Bcast("_Bcast_")
                graph.add_edge(inp, None, bcast_node, "_inbuffer", dace.Memlet.from_array(inp.data, desc))
                graph.add_edge(root_node, None, bcast_node, "_root", dace.Memlet.simple(root_name, "0"))
                graph.add_edge(bcast_node, "_outbuffer", local_access, None, dace.Memlet.from_array(inp.data, desc))
                for e in graph.edges_between(inp, map_entry):
                    graph.add_edge(local_access, None, map_entry, e.dst_conn, dace.Memlet.from_array(inp.data, desc))
                    graph.remove_edge(e)

            elif isinstance(desc, data.Array):
                local_name, local_arr = sdfg.add_temp_transient(
                    [sympy.floor(desc.total_size / sz)], dtype=desc.dtype, storage=desc.storage
                )
                local_access = graph.add_access(local_name)
                scatter_node = Scatter("_Scatter_")
                graph.add_edge(inp, None, scatter_node, "_inbuffer", dace.Memlet.from_array(inp.data, desc))
                graph.add_edge(root_node, None, scatter_node, "_root", dace.Memlet.simple(root_name, "0"))
                graph.add_edge(
                    scatter_node, "_outbuffer", local_access, None, dace.Memlet.from_array(local_name, local_arr)
                )
                for e in graph.edges_between(inp, map_entry):
                    graph.add_edge(
                        local_access, None, map_entry, e.dst_conn, dace.Memlet.from_array(local_name, local_arr)
                    )
                    graph.remove_edge(e)
                for e in graph.out_edges(map_entry):
                    if e.data.data == inp.data:
                        e.data = dace.Memlet.simple(local_name, params[0])

            else:
                raise NotImplementedError

        outputs = set()
        for _, _, dst, _, m in graph.out_edges(map_exit):
            if not isinstance(dst, nodes.AccessNode):
                raise NotImplementedError
            desc = dst.desc(sdfg)
            if not isinstance(desc, data.Array):
                raise NotImplementedError
            try:
                if list(desc.shape) != m.dst_subset.size_exact():
                    # Second attempt
                    # TODO: We need a solution for symbols not matching
                    if str(list(desc.shape)) != str(m.dst_subset.size_exact()):
                        raise NotImplementedError
            except AttributeError:
                if list(desc.shape) != m.subset.size_exact():
                    # Second attempt
                    # TODO: We need a solution for symbols not matching
                    if str(list(desc.shape)) != str(m.subset.size_exact()):
                        raise NotImplementedError
            outputs.add(dst)

        for out in outputs:
            desc = out.desc(sdfg)
            if isinstance(desc, data.Scalar):
                raise NotImplementedError
            elif isinstance(desc, data.Array):
                local_name, local_arr = sdfg.add_temp_transient(
                    [sympy.floor(desc.total_size / sz)], dtype=desc.dtype, storage=desc.storage
                )
                local_access = graph.add_access(local_name)
                scatter_node = Gather("_Gather_")
                graph.add_edge(
                    local_access, None, scatter_node, "_inbuffer", dace.Memlet.from_array(local_name, local_arr)
                )
                graph.add_edge(root_node, None, scatter_node, "_root", dace.Memlet.simple(root_name, "0"))
                graph.add_edge(scatter_node, "_outbuffer", out, None, dace.Memlet.from_array(out.data, desc))
                for e in graph.edges_between(map_exit, out):
                    graph.add_edge(
                        map_exit, e.src_conn, local_access, None, dace.Memlet.from_array(local_name, local_arr)
                    )
                    graph.remove_edge(e)
                for e in graph.in_edges(map_exit):
                    if e.data.data == out.data:
                        e.data = dace.Memlet.simple(local_name, params[0])
            else:
                raise NotImplementedError

        map_entry.map.params = params
        map_entry.map.range = subsets.Range(ranges)


class ElementWiseArrayOperation2D(pm.SingleStateTransformation):
    """Distributes element-wise array operations."""

    map_entry = pm.PatternNode(nodes.MapEntry)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.map_entry)]

    def can_be_applied(self, graph: dace.SDFGState, expr_index: int, sdfg: dace.SDFG, permissive: bool = False):

        map_entry = self.map_entry
        map_exit = graph.exit_node(map_entry)
        params = [dace.symbol(p) for p in map_entry.map.params]
        if len(params) != 2:
            return Refusal("The map does not have exactly two dimensions", map_entry)

        if "commsize" in map_entry.map.range.free_symbols:
            return Refusal(
                "The map range depends on the number of MPI processes, so the map is already distributed",
                map_entry.map.range,
            )
        if "Px" in map_entry.map.range.free_symbols:
            return Refusal(
                "The map range depends on the number of rows of the process grid, so the map is already distributed",
                map_entry.map.range,
            )
        if "Py" in map_entry.map.range.free_symbols:
            return Refusal(
                "The map range depends on the number of columns of the process grid, so the map is already distributed",
                map_entry.map.range,
            )

        inputs = dict()
        for _, _, _, _, m in graph.out_edges(map_entry):
            if not m.data:
                continue
            desc = sdfg.arrays[m.data]
            if desc not in inputs.keys():
                inputs[desc] = []
            inputs[desc].append(m.subset)

        for desc, accesses in inputs.items():
            if isinstance(desc, dace.data.Scalar):
                continue
            elif isinstance(desc, (dace.data.Array, dace.data.View)):
                if list(desc.shape) == [1]:
                    continue
                if len(desc.shape) != 2:
                    return Refusal("The map reads an array that does not have exactly two dimensions", desc)
                for a in accesses:
                    if a.num_elements() != 1:
                        return Refusal(
                            "A memlet in the map reads more or less than one element of a container", a, desc
                        )
                    indices = a.min_element()
                    unmatched_indices = set(params)
                    unmatched_indices.difference_update(indices)
                    if len(unmatched_indices) > 0:
                        return Refusal(
                            "A memlet that reads a container in the map is not indexed by every map parameter",
                            a,
                            desc,
                            unmatched_indices,
                        )
            else:
                return Refusal("The map reads a container that is neither a scalar nor an array", desc)

        outputs = dict()
        for _, _, _, _, m in graph.in_edges(map_exit):
            if m.wcr:
                return Refusal("An output of the map uses write-conflict resolution", m)
            desc = sdfg.arrays[m.data]
            if desc not in outputs.keys():
                outputs[desc] = []
            outputs[desc].append(m.subset)

        for desc, accesses in outputs.items():
            if isinstance(desc, (dace.data.Array, dace.data.View)):
                if len(desc.shape) != 2:
                    return Refusal("The map writes an array that does not have exactly two dimensions", desc)
                for a in accesses:
                    if a.num_elements() != 1:
                        return Refusal(
                            "A memlet in the map writes more or less than one element of a container", a, desc
                        )
                    indices = a.min_element()
                    unmatched_indices = set(params)
                    for idx in indices:
                        if idx in unmatched_indices:
                            unmatched_indices.remove(idx)
                    if len(unmatched_indices) > 0:
                        return Refusal(
                            "A memlet that writes a container in the map is not indexed by every map parameter",
                            a,
                            desc,
                            unmatched_indices,
                        )
            else:
                return Refusal("The map writes a container that is not an array", desc)

        return True

    def apply(self, graph: dace.SDFGState, sdfg: dace.SDFG):
        map_entry = self.map_entry
        map_exit = graph.exit_node(map_entry)

        sz = dace.symbol("commsize", dtype=dace.int32, integer=True, positive=True)
        Px = dace.symbol("Px", dtype=dace.int32, integer=True, positive=True)
        Py = dace.symbol("Py", dtype=dace.int32, integer=True, positive=True)

        from dace.utils import prod as _prod

        # NOTE: Maps with step in their ranges are currently not supported
        if len(map_entry.map.params) == 2:
            params = map_entry.map.params
            ranges = [None] * 2
            b, e, _ = map_entry.map.range[0]
            ranges[0] = (0, (e - b + 1) / Px - 1, 1)
            b, e, _ = map_entry.map.range[1]
            ranges[1] = (0, (e - b + 1) / Py - 1, 1)
            strides = [1]
        else:
            params = ["__iflat"]
            sizes = map_entry.map.range.size_exact()
            total_size = _prod(sizes)
            ranges = [(0, (total_size) / sz - 1, 1)]
            strides = [_prod(sizes[i + 1 :]) for i in range(len(sizes))]

        root_name = sdfg.temp_data_name()
        sdfg.add_scalar(root_name, dace.int32, transient=True)
        root_node = graph.add_access(root_name)
        root_tasklet = graph.add_tasklet("_set_root_", {}, {"__out"}, "__out = 0")
        graph.add_edge(root_tasklet, "__out", root_node, None, dace.Memlet.simple(root_name, "0"))

        from dace.libraries.comm import Bcast
        from dace.libraries.pblas import BlockCyclicGather, BlockCyclicScatter

        inputs = set()
        for src, _, _, _, m in graph.in_edges(map_entry):
            if not isinstance(src, nodes.AccessNode):
                raise NotImplementedError
            desc = src.desc(sdfg)
            if not isinstance(desc, (data.Scalar, data.Array)):
                raise NotImplementedError
            if list(desc.shape) != m.src_subset.size_exact():
                # Second attempt
                # TODO: We need a solution for symbols not matching
                if str(list(desc.shape)) != str(m.src_subset.size_exact()):
                    raise NotImplementedError
            inputs.add(src)

        for inp in inputs:
            desc = inp.desc(sdfg)

            if isinstance(desc, data.Scalar):
                local_access = graph.add_access(inp.data)
                bcast_node = Bcast("_Bcast_")
                graph.add_edge(inp, None, bcast_node, "_inbuffer", dace.Memlet.from_array(inp.data, desc))
                graph.add_edge(root_node, None, bcast_node, "_root", dace.Memlet.simple(root_name, "0"))
                graph.add_edge(bcast_node, "_outbuffer", local_access, None, dace.Memlet.from_array(inp.data, desc))
                for e in graph.edges_between(inp, map_entry):
                    graph.add_edge(local_access, None, map_entry, e.dst_conn, dace.Memlet.from_array(inp.data, desc))
                    graph.remove_edge(e)

            elif isinstance(desc, data.Array):
                local_name, local_arr = sdfg.add_temp_transient(
                    [symbolic.int_floor(desc.shape[0], Px), symbolic.int_floor(desc.shape[1], Py)],
                    dtype=desc.dtype,
                    storage=desc.storage,
                )
                local_access = graph.add_access(local_name)
                bsizes_name, bsizes_arr = sdfg.add_temp_transient((2,), dtype=dace.int32)
                bsizes_access = graph.add_access(bsizes_name)
                bsizes_tasklet = nodes.Tasklet(
                    "_set_bsizes_",
                    {},
                    {"__out"},
                    f"__out[0] = {(desc.shape[0]) // Px}; __out[1] = {(desc.shape[1]) // Py}",
                )
                graph.add_edge(
                    bsizes_tasklet, "__out", bsizes_access, None, dace.Memlet.from_array(bsizes_name, bsizes_arr)
                )
                gdesc_name, gdesc_arr = sdfg.add_temp_transient((9,), dtype=dace.int32)
                gdesc_access = graph.add_access(gdesc_name)
                ldesc_name, ldesc_arr = sdfg.add_temp_transient((9,), dtype=dace.int32)
                ldesc_access = graph.add_access(ldesc_name)
                scatter_node = BlockCyclicScatter("_Scatter_")
                graph.add_edge(inp, None, scatter_node, "_inbuffer", dace.Memlet.from_array(inp.data, desc))
                graph.add_edge(
                    bsizes_access, None, scatter_node, "_block_sizes", dace.Memlet.from_array(bsizes_name, bsizes_arr)
                )
                graph.add_edge(
                    scatter_node, "_outbuffer", local_access, None, dace.Memlet.from_array(local_name, local_arr)
                )
                graph.add_edge(
                    scatter_node, "_gdescriptor", gdesc_access, None, dace.Memlet.from_array(gdesc_name, gdesc_arr)
                )
                graph.add_edge(
                    scatter_node, "_ldescriptor", ldesc_access, None, dace.Memlet.from_array(ldesc_name, ldesc_arr)
                )
                for e in graph.edges_between(inp, map_entry):
                    graph.add_edge(
                        local_access, None, map_entry, e.dst_conn, dace.Memlet.from_array(local_name, local_arr)
                    )
                    graph.remove_edge(e)
                for e in graph.out_edges(map_entry):
                    if e.data.data == inp.data:
                        e.data.data = local_name
                        # Connectors reading the array now describe this rank's block
                        dealias.rebase_reconnected_edges([e])

            else:
                raise NotImplementedError

        outputs = set()
        for _, _, dst, _, m in graph.out_edges(map_exit):
            if not isinstance(dst, nodes.AccessNode):
                raise NotImplementedError
            desc = dst.desc(sdfg)
            if not isinstance(desc, data.Array):
                raise NotImplementedError
            try:
                if list(desc.shape) != m.dst_subset.size_exact():
                    # Second attempt
                    # TODO: We need a solution for symbols not matching
                    if str(list(desc.shape)) != str(m.dst_subset.size_exact()):
                        raise NotImplementedError
            except AttributeError:
                if list(desc.shape) != m.subset.size_exact():
                    # Second attempt
                    # TODO: We need a solution for symbols not matching
                    if str(list(desc.shape)) != str(m.subset.size_exact()):
                        raise NotImplementedError
            outputs.add(dst)

        for out in outputs:
            desc = out.desc(sdfg)
            if isinstance(desc, data.Scalar):
                raise NotImplementedError
            elif isinstance(desc, data.Array):
                local_name, local_arr = sdfg.add_temp_transient(
                    [symbolic.int_floor(desc.shape[0], Px), symbolic.int_floor(desc.shape[1], Py)],
                    dtype=desc.dtype,
                    storage=desc.storage,
                )
                local_access = graph.add_access(local_name)
                bsizes_name, bsizes_arr = sdfg.add_temp_transient((2,), dtype=dace.int32)
                bsizes_access = graph.add_access(bsizes_name)
                bsizes_tasklet = nodes.Tasklet(
                    "_set_bsizes_",
                    {},
                    {"__out"},
                    f"__out[0] = {(desc.shape[0]) // Px}; __out[1] = {(desc.shape[1]) // Py}",
                )
                graph.add_edge(
                    bsizes_tasklet, "__out", bsizes_access, None, dace.Memlet.from_array(bsizes_name, bsizes_arr)
                )
                scatter_node = BlockCyclicGather("_Gather_")
                graph.add_edge(
                    local_access, None, scatter_node, "_inbuffer", dace.Memlet.from_array(local_name, local_arr)
                )
                graph.add_edge(
                    bsizes_access, None, scatter_node, "_block_sizes", dace.Memlet.from_array(bsizes_name, bsizes_arr)
                )
                graph.add_edge(scatter_node, "_outbuffer", out, None, dace.Memlet.from_array(out.data, desc))

                for e in graph.edges_between(map_exit, out):
                    graph.add_edge(
                        map_exit, e.src_conn, local_access, None, dace.Memlet.from_array(local_name, local_arr)
                    )
                    graph.remove_edge(e)
                for e in graph.in_edges(map_exit):
                    if e.data.data == out.data:
                        e.data.data = local_name
                        # Connectors writing the array describe the block too
                        dealias.rebase_reconnected_edges([e])
            else:
                raise NotImplementedError

        map_entry.map.params = params
        map_entry.map.range = subsets.Range(ranges)


class RedundantComm2D(pm.SingleStateTransformation):
    """Implements the redundant communication removal transformation,
    applied when data are scattered and immediately gathered,
    but never used anywhere else."""

    in_array = pm.PatternNode(nodes.AccessNode)
    gather = pm.PatternNode(nodes.Tasklet)
    mid_array = pm.PatternNode(nodes.AccessNode)
    scatter = pm.PatternNode(nodes.Tasklet)
    out_array = pm.PatternNode(nodes.AccessNode)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.in_array, cls.gather, cls.mid_array, cls.scatter, cls.out_array)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        gather = self.gather
        if "_block_sizes" not in gather.in_connectors:
            return Refusal("The first tasklet is not a gather operation with block sizes", gather)
        scatter = self.scatter
        if "_gdescriptor" not in scatter.out_connectors:
            return Refusal("The second tasklet is not a scatter operation with a global descriptor", scatter)
        in_array = self.in_array
        out_array = self.out_array
        in_desc = in_array.desc(sdfg)
        out_desc = out_array.desc(sdfg)
        if len(in_desc.shape) != 2:
            return Refusal("The gathered array does not have exactly two dimensions", in_array, in_desc.shape)
        if in_desc.shape == out_desc.shape:
            return True
        return Refusal("The gathered and the scattered array have different shapes", in_desc.shape, out_desc.shape)

    def apply(self, graph, sdfg):
        in_array = self.in_array
        gather = self.gather
        mid_array = self.mid_array
        scatter = self.scatter
        out_array = self.out_array

        in_desc = sdfg.arrays[in_array.data]
        out_desc = sdfg.arrays[out_array.data]

        for e in graph.in_edges(gather):
            if e.src != in_array:
                if graph.in_degree(e.src) == 0 and graph.out_degree(e.src) == 1:
                    graph.remove_edge(e)
                    graph.remove_node(e.src)
        for e in graph.out_edges(scatter):
            if e.dst != out_array:
                if graph.in_degree(e.dst) == 1 and graph.out_degree(e.dst) == 0:
                    graph.remove_edge(e)
                    graph.remove_node(e.dst)

        for e in graph.out_edges(out_array):
            path = graph.memlet_tree(e)
            for e2 in path:
                if e2.data.data == out_array.data:
                    e2.data.data = in_array.data
            graph.remove_edge(e)
            graph.add_edge(in_array, None, e.dst, e.dst_conn, dace.Memlet.from_array(in_array, in_desc))

        graph.remove_node(gather)
        graph.remove_node(mid_array)
        graph.remove_node(scatter)
        graph.remove_node(out_array)


class StencilOperation(pm.SingleStateTransformation):
    """Detects stencil operations."""

    map_entry = pm.PatternNode(nodes.MapEntry)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.map_entry)]

    def can_be_applied(self, graph: dace.SDFGState, expr_index: int, sdfg: dace.SDFG, permissive: bool = False):

        map_entry = self.map_entry
        map_exit = graph.exit_node(map_entry)
        params = [dace.symbol(p) for p in map_entry.map.params]

        inputs = dict()
        for _, _, _, _, m in graph.out_edges(map_entry):
            if not m.data:
                continue
            desc = sdfg.arrays[m.data]
            if desc not in inputs.keys():
                inputs[desc] = []
            inputs[desc].append(m.subset)

        stencil_found = False
        for desc, accesses in inputs.items():
            if isinstance(desc, dace.data.Scalar):
                continue
            elif isinstance(desc, (dace.data.Array, dace.data.View)):
                if list(desc.shape) == [1]:
                    continue
                first_access = None
                for a in accesses:
                    if a.num_elements() != 1:
                        return Refusal(
                            "A memlet in the map reads more or less than one element of a container", a, desc
                        )
                    if first_access:
                        new_access = deepcopy(a)
                        new_access.offset(first_access, True)
                        for idx in new_access.min_element():
                            if not isinstance(idx, Number):
                                return Refusal(
                                    "The distance between two reads of the same container is not a number", idx, desc
                                )
                            if idx != 0:
                                stencil_found = True
                    else:
                        first_access = a
                    indices = a.min_element()
                    unmatched_indices = set(params)
                    for idx in indices:
                        if isinstance(idx, sympy.Symbol):
                            bidx = idx
                        elif isinstance(idx, sympy.Add):
                            if len(idx.free_symbols) != 1:
                                return Refusal("An index of a read does not depend on exactly one symbol", idx, a, desc)
                            bidx = list(idx.free_symbols)[0]
                        else:
                            return Refusal(
                                "An index of a read is neither a symbol nor a symbol with an offset", idx, a, desc
                            )
                        unmatched_indices.discard(bidx)
                    if len(unmatched_indices) > 0:
                        return Refusal(
                            "A memlet that reads a container in the map is not indexed by every map parameter",
                            a,
                            desc,
                            unmatched_indices,
                        )
            else:
                return Refusal("The map reads a container that is neither a scalar nor an array", desc)

        outputs = dict()
        for _, _, _, _, m in graph.in_edges(map_exit):
            if m.wcr:
                return Refusal("An output of the map uses write-conflict resolution", m)
            desc = sdfg.arrays[m.data]
            if desc not in outputs.keys():
                outputs[desc] = []
            outputs[desc].append(m.subset)

        for desc, accesses in outputs.items():
            if isinstance(desc, (dace.data.Array, dace.data.View)):
                for a in accesses:
                    if a.num_elements() > 1:
                        return Refusal("A memlet in the map writes more than one element of a container", a, desc)
                    indices = a.min_element()
                    unmatched_indices = set(params)
                    for idx in indices:
                        if isinstance(idx, sympy.Symbol):
                            bidx = idx
                        elif isinstance(idx, sympy.Add):
                            if len(idx.free_symbols) != 1:
                                return Refusal(
                                    "An index of a write does not depend on exactly one symbol", idx, a, desc
                                )
                            bidx = list(idx.free_symbols)[0]
                        else:
                            return Refusal(
                                "An index of a write is neither a symbol nor a symbol with an offset", idx, a, desc
                            )
                        if bidx in unmatched_indices:
                            unmatched_indices.remove(bidx)
                    if len(unmatched_indices) > 0:
                        return Refusal(
                            "A memlet that writes a container in the map is not indexed by every map parameter",
                            a,
                            desc,
                            unmatched_indices,
                        )
            else:
                return Refusal("The map writes a container that is not an array", desc)

        if not stencil_found:
            return Refusal("The map does not read any array at more than one offset", map_entry)
        return True

    def apply(self, graph: dace.SDFGState, sdfg: dace.SDFG):
        pass


class OuterProductOperation(pm.SingleStateTransformation):
    """Detects outer-product operations."""

    map_entry = pm.PatternNode(nodes.MapEntry)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.map_entry)]

    def can_be_applied(self, graph: dace.SDFGState, expr_index: int, sdfg: dace.SDFG, permissive: bool = False):

        map_entry = self.map_entry
        map_exit = graph.exit_node(map_entry)
        params = [dace.symbol(p) for p in map_entry.map.params]

        inputs = dict()
        for _, _, _, _, m in graph.out_edges(map_entry):
            if not m.data:
                continue
            desc = sdfg.arrays[m.data]
            if desc not in inputs.keys():
                inputs[desc] = []
            inputs[desc].append(m.subset)

        outer_product_found = False
        for desc, accesses in inputs.items():
            if isinstance(desc, dace.data.Scalar):
                continue
            elif isinstance(desc, (dace.data.Array, dace.data.View)):
                if list(desc.shape) == [1]:
                    continue
                for a in accesses:
                    indices = a.min_element()
                    unmatched_indices = set(params)
                    for idx in indices:
                        if not isinstance(idx, sympy.Symbol):
                            return Refusal("An index of a read is not a symbol", idx, a, desc)
                        unmatched_indices.discard(idx)
                    if len(unmatched_indices) == 0:
                        return Refusal(
                            "A memlet that reads a container in the map is indexed by every map parameter", a, desc
                        )
                    outer_product_found = True
            else:
                return Refusal("The map reads a container that is neither a scalar nor an array", desc)

        outputs = dict()
        for _, _, _, _, m in graph.in_edges(map_exit):
            if m.wcr:
                return Refusal("An output of the map uses write-conflict resolution", m)
            desc = sdfg.arrays[m.data]
            if desc not in outputs.keys():
                outputs[desc] = []
            outputs[desc].append(m.subset)

        for desc, accesses in outputs.items():
            if isinstance(desc, (dace.data.Array, dace.data.View)):
                for a in accesses:
                    if a.num_elements() != 1:
                        return Refusal(
                            "A memlet in the map writes more or less than one element of a container", a, desc
                        )
                    indices = a.min_element()
                    unmatched_indices = set(params)
                    for idx in indices:
                        if idx in unmatched_indices:
                            unmatched_indices.remove(idx)
                    if len(unmatched_indices) > 0:
                        return Refusal(
                            "A memlet that writes a container in the map is not indexed by every map parameter",
                            a,
                            desc,
                            unmatched_indices,
                        )
            else:
                return Refusal("The map writes a container that is not an array", desc)

        if not outer_product_found:
            return Refusal("The map does not read any array with more than one element", map_entry)
        return True

    def apply(self, graph: dace.SDFGState, sdfg: dace.SDFG):
        pass


class Reduction1Operation(pm.SingleStateTransformation):
    """Detects reduction1 operations."""

    map_entry = pm.PatternNode(nodes.MapEntry)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.map_entry)]

    def can_be_applied(self, graph: dace.SDFGState, expr_index: int, sdfg: dace.SDFG, permissive: bool = False):

        map_entry = self.map_entry
        map_exit = graph.exit_node(map_entry)
        params = [dace.symbol(p) for p in map_entry.map.params]

        outputs = dict()
        for _, _, _, _, m in graph.out_edges(map_exit):
            if not m.wcr:
                return Refusal("An output of the map does not use write-conflict resolution", m)
            desc = sdfg.arrays[m.data]
            if desc not in outputs.keys():
                outputs[desc] = []
            outputs[desc].append(m.subset)

        for desc, accesses in outputs.items():
            if isinstance(desc, dace.data.Scalar):
                continue
            elif isinstance(desc, (dace.data.Array, dace.data.View)):
                for a in accesses:
                    if a.num_elements() != 1:
                        return Refusal("The map writes more or less than one element of a container", a, desc)
            else:
                return Refusal("The map writes a container that is neither a scalar nor an array", desc)

        return True

    def apply(self, graph: dace.SDFGState, sdfg: dace.SDFG):
        pass


class ReductionNOperation(pm.SingleStateTransformation):
    """Detects reductionN operations."""

    map_entry = pm.PatternNode(nodes.MapEntry)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.map_entry)]

    def can_be_applied(self, graph: dace.SDFGState, expr_index: int, sdfg: dace.SDFG, permissive: bool = False):

        map_entry = self.map_entry
        map_exit = graph.exit_node(map_entry)
        params = [dace.symbol(p) for p in map_entry.map.params]

        inputs = dict()
        for _, _, _, _, m in graph.out_edges(map_entry):
            if not m.data:
                continue
            desc = sdfg.arrays[m.data]
            if desc not in inputs.keys():
                inputs[desc] = []
            inputs[desc].append(m.subset)

        outputs = dict()
        for _, _, _, _, m in graph.in_edges(map_exit):
            if m.is_empty():
                continue
            desc = sdfg.arrays[m.data]
            if not m.wcr:
                if desc not in inputs.keys():
                    return Refusal(
                        "The map writes a container without write-conflict resolution and does not read it", m.data
                    )
                access_found = False
                for a in inputs[desc]:
                    if a == m.subset:
                        access_found = True
                        break
                if not access_found:
                    return Refusal(
                        "The map writes a subset of a container without write-conflict resolution and does not read the same subset",
                        m.subset,
                        m.data,
                    )
            if desc not in outputs.keys():
                outputs[desc] = []
            outputs[desc].append(m.subset)

        for desc, accesses in outputs.items():
            if isinstance(desc, (dace.data.Array, dace.data.View)):
                for a in accesses:
                    if a.num_elements() != 1:
                        return Refusal(
                            "A memlet in the map writes more or less than one element of a container", a, desc
                        )
                    indices = a.min_element()
                    unmatched_indices = set(params)
                    unmatched_indices.difference_update(indices)
                    if len(unmatched_indices) == len(params):
                        return Refusal(
                            "A memlet that writes a container in the map is not indexed by any map parameter",
                            a,
                            desc,
                            params,
                        )
            else:
                return Refusal("The map writes a container that is not an array", desc)

        return True

    def apply(self, graph: dace.SDFGState, sdfg: dace.SDFG):
        pass
