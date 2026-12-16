# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import ast
import copy

import numpy
import sympy
from ordered_set import OrderedSet
from sympy import Function

import dace
import dace.sdfg.construction_utils as cutil
import dace.sdfg.tasklet_utils as tutil
import dace.sdfg.utils as sdutil
from dace import InterstateEdge, properties, subsets, symbolic, transformation
from dace.dtypes import typeclass
from dace.properties import CodeBlock
from dace.sdfg.sdfg import SDFG
from dace.sdfg.state import (
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    enclosing_region_symbols,
)
from dace.subsets import as_range
from dace.symbolic import free_symbol_names, pystr_to_symbolic
from dace.transformation.helpers import get_parent_map_and_loop_scopes
from dace.transformation.passes import FuseStates
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.empty_state_elimination import EmptyStateElimination
from dace.transformation.passes.canonicalize.normalization.demote_non_structural_symbols import demote_symbol_to_scalar
from dace.transformation.passes.prune_symbols import RemoveUnusedSymbols


def remove_symbol_assignments(graph: ControlFlowRegion, sym_name: str):
    for e in graph.all_interstate_edges():
        new_assignments = {k: v for k, v in e.data.assignments.items() if k != sym_name}
        e.data.assignments = new_assignments


class DivEps(ast.NodeTransformer):
    def __init__(self, eps_node, tasklet_code_str, mode="add"):
        """Configure epsilon injection: ``add`` uses ``x + eps``; ``max`` uses ``max(x, eps)`` for logs."""
        self.eps_node = eps_node
        self.mode = mode
        self.tasklet_code_str = tasklet_code_str

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Div):
            # Both modes: max-clamping a divisor would lose its sign.
            print(
                f"Changing {self.tasklet_code_str} to have +{ast.unparse(self.eps_node)} "
                f"to avoid NaN/inf floating-point exception in division!"
            )
            node.right = ast.BinOp(left=node.right, op=ast.Add(), right=self.eps_node)
        return node

    def visit_Call(self, node):
        self.generic_visit(node)

        func_name = None
        if isinstance(node.func, ast.Attribute):
            func_name = node.func.attr
        elif isinstance(node.func, ast.Name):
            func_name = node.func.id

        if func_name in ("log", "log10", "log2"):
            if node.args:
                if self.mode == "add":
                    print(
                        f"Changing {self.tasklet_code_str} to have ({ast.unparse(node.args[0])}) + {ast.unparse(self.eps_node)} "
                        f"inside {func_name}() to avoid log(0) NaN!"
                    )
                    node.args[0] = ast.BinOp(
                        left=node.args[0],
                        op=ast.Add(),
                        right=self.eps_node,
                    )
                elif self.mode == "max":
                    print(
                        f"Changing {self.tasklet_code_str} to have max(({ast.unparse(node.args[0])}), {ast.unparse(self.eps_node)}) "
                        f"inside {func_name}() to avoid log(0) NaN!"
                    )
                    node.args[0] = ast.Call(
                        func=ast.Name(id="max", ctx=ast.Load()),
                        args=[node.args[0], self.eps_node],
                        keywords=[],
                    )

                # Use a bare function name (no np.log).
                if isinstance(node.func, ast.Attribute):
                    node.func = ast.Name(id=node.func.attr, ctx=ast.Load())

        return node


def differs_in_symbolic_dimension(first: subsets.Subset, second: subsets.Subset) -> bool:
    """Whether two subsets of one container differ in a dimension whose bounds hold a symbol."""
    if not isinstance(first, subsets.Range) or not isinstance(second, subsets.Range) or first.dims() != second.dims():
        return first != second
    return any(
        mine != other and any(symbolic.issymbolic(bound) for bound in (*mine, *other))
        for mine, other in zip(first.ranges, second.ranges)
    )


@properties.make_properties
@dace.transformation.explicit_cf_compatible
class BranchElimination(transformation.MultiStateTransformation):
    """Eliminate SIMT branches by predicating writes for SIMD execution.

    When both branches write the same locations, blend computations with a float condition:
    ``comp1 * fcond + comp2 * (1 - fcond)``. Single-branch writes blend with the old value.
    Disjoint outputs are split into sequential single-branch guards. Branch computations are
    duplicated, but control flow is removed so the body can vectorize.
    """

    conditional = transformation.PatternNode(ConditionalBlock)
    parent_nsdfg_state = properties.Property(dtype=SDFGState, allow_none=True, default=None)
    eps_operator_type_for_log_and_div = properties.Property(
        dtype=str, allow_none=False, default="add", choices=["max", "add"]
    )
    try_demote_and_fuse = properties.Property(dtype=bool, default=False, allow_none=False)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.conditional)]

    def _check_reuse(self, sdfg: dace.SDFG, body: ControlFlowRegion, state: dace.SDFGState, diff_set: set[str]):
        """Whether a write made only by this arm is read outside the arm; fusion would make it unconditional."""
        if any(not sdfg.arrays[k].transient for k in diff_set):
            return True
        if any(n.data in diff_set and state.in_degree(n) == 0 for n in state.data_nodes()):
            return True
        return loop_analysis.read_outside(sdfg, body, set(), diff_set)

    def _symbol_appears_as_read(self, cfg: ControlFlowRegion, symbol_name: str) -> bool:
        # Check assignments, conditions, memlets, loops, shapes, maps and tasklets.
        for e in cfg.all_interstate_edges():
            for v in e.data.assignments.values():
                if symbol_name in dace.symbolic.symbols_in_code(v):
                    return True

        # Conditions.
        for cb in cfg.all_control_flow_blocks():
            if isinstance(cb, ConditionalBlock):
                for cond, _ in cb.branches:
                    if cond is None:
                        continue
                    if symbol_name in dace.symbolic.symbols_in_code(cond.as_string):
                        return True

        # Memlets.
        for state in cfg.states():
            for edge in state.edges():
                if edge.data.data is not None:
                    for b, e, s in as_range(edge.data.subset):
                        if symbol_name in free_symbol_names(b):
                            return True
                        if symbol_name in free_symbol_names(e):
                            return True
                        if symbol_name in free_symbol_names(s):
                            return True
        # Loops.
        for lr in cfg.all_control_flow_regions():
            if isinstance(lr, LoopRegion):
                # While-style loops have no init/update statement.
                for statement in (lr.init_statement, lr.update_statement, lr.loop_condition):
                    if statement is not None and symbol_name in dace.symbolic.symbols_in_code(statement.as_string):
                        return True

        # Descriptor shapes and strides.
        for arr in cfg.sdfg.arrays.values():
            for dim, stride in zip(arr.shape, arr.strides):
                if symbol_name in free_symbol_names(dim):
                    return True
                if symbol_name in free_symbol_names(stride):
                    return True

        # Map ranges.
        for state in cfg.states():
            for node in state.nodes():
                if isinstance(node, dace.nodes.MapEntry):
                    for b, e, s in node.map.range:
                        if symbol_name in free_symbol_names(b):
                            return True
                        if symbol_name in free_symbol_names(e):
                            return True
                        if symbol_name in free_symbol_names(s):
                            return True

        # Tasklets.
        for state in cfg.states():
            for node in state.nodes():
                if isinstance(node, dace.nodes.Tasklet):
                    if symbol_name in dace.symbolic.symbols_in_code(node.code.as_string):
                        return True

        return False

    def _symbols_required_as_symbols(self, sdfg: dace.SDFG, symbol_names) -> set:
        """Names in ``symbol_names`` needed as compile-time symbols by generated code.

        One early-stopping walk covers state edges, map ranges, descriptors and loop statements.
        """
        wanted = set(symbol_names)
        found: set[str] = set()
        if not wanted:
            return found

        def _add(*exprs) -> bool:
            for x in exprs:
                found.update(wanted.intersection(free_symbol_names(x)))
            return found == wanted

        for state in sdfg.states():
            for edge in state.edges():
                if edge.data.data is not None:
                    for b, e, s in as_range(edge.data.subset):
                        if _add(b, e, s):
                            return found
            for node in state.nodes():
                if isinstance(node, dace.nodes.MapEntry):
                    for b, e, s in node.map.range:
                        if _add(b, e, s):
                            return found
        for arr in sdfg.arrays.values():
            for dim, stride in zip(arr.shape, arr.strides):
                if _add(dim, stride):
                    return found
        for lr in sdfg.all_control_flow_regions():
            if isinstance(lr, LoopRegion):
                for code in (lr.init_statement, lr.update_statement, lr.loop_condition):
                    if code is not None:
                        found.update(wanted.intersection(dace.symbolic.symbols_in_code(code.as_string)))
                        if found == wanted:
                            return found
        return found

    def _move_interstate_assignment_to_state(
        self,
        state: dace.SDFGState,
        rhs: str,
        lhs: str,
        parent_nsdfg_state: dace.SDFGState,
        parent_nsdfg_node: dace.nodes.NestedSDFG,
    ):
        # Array accesses are Subscripts; collect symbols/functions and drop native boolean words.
        free_vars = (dace.symbolic.free_symbols_and_functions(rhs) | dace.symbolic.arrays(rhs)) - {
            "AND",
            "OR",
            "NOT",
            "and",
            "or",
            "not",
            "And",
            "Or",
            "Not",
        }

        # Inputs used by the assignment.
        arr_inputs = sorted(var for var in free_vars if var in state.sdfg.arrays)
        sym_inputs = {var for var in free_vars if var not in state.sdfg.arrays}
        # Scoped iterators must not become SDFG symbols.
        scoped = enclosing_region_symbols(state, dict(state.sdfg.symbols))
        for sym_name in sym_inputs:
            if sym_name not in scoped:
                # Infer dtype from an edge assigning one array read; int32 fallback would
                # mistype float-backed symbols and corrupt multi-arm branches.
                inferred_dtype = dace.int32
                for cfg in state.sdfg.all_control_flow_regions():
                    for ie in cfg.edges():
                        ie_assigns = ie.data.assignments
                        if sym_name in ie_assigns:
                            rhs_expr = ie_assigns[sym_name]
                            try:
                                rhs_arr_atoms = dace.symbolic.arrays(rhs_expr) & set(state.sdfg.arrays.keys())
                            except Exception:
                                rhs_arr_atoms = set()
                            if len(rhs_arr_atoms) == 1:
                                inferred_dtype = state.sdfg.arrays[next(iter(rhs_arr_atoms))].dtype
                                break
                    if inferred_dtype is not dace.int32:
                        break
                state.sdfg.add_symbol(sym_name, inferred_dtype, False)
            assert sym_name in scoped or sym_name in state.sdfg.symbols, (
                f"{sym_name} not in {state.sdfg.symbols}: assignment is {rhs}"
            )

        # Materialize the float condition scalar.
        float_lhs_name, float_lhs = state.sdfg.add_scalar(
            name="float_" + lhs,
            dtype=dace.dtypes.float64,
            storage=dace.dtypes.StorageType.Register,
            transient=True,
            find_new_name=True,
        )

        # Replace array accesses structurally with scalar connectors and capture their
        # subsets, avoiding regex/token ambiguity around overlapping identifiers.
        symbol_inputs = sym_inputs
        arr_to_conn = {arr_input: f"_in_{arr_input}_{i}" for i, arr_input in enumerate(arr_inputs)}
        cleaned, extracted_subsets = dace.symbolic.replace_array_accesses_with_connectors(
            rhs, arr_to_conn, arrays=set(state.sdfg.arrays.keys())
        )

        assert set(arr_inputs) | symbol_inputs == free_vars

        # Ensure the condition is a 0/1 value; comparisons and booleans already are.
        top = ast.parse(cleaned.strip(), mode="eval").body
        if not isinstance(top, (ast.Compare, ast.BoolOp)) and not isinstance(getattr(top, "op", None), ast.Not):
            cleaned = f"({cleaned}) != 0"

        tasklet = state.add_tasklet(
            name=f"condition_symbol_to_scalar_{lhs}_to_{float_lhs_name}_scalar",
            inputs=OrderedSet(f"_in_{arr_input}_{i}" for i, arr_input in enumerate(arr_inputs)),
            outputs={f"_out_{float_lhs_name}"},
            code=f"_out_{float_lhs_name} = ({cleaned})",
        )

        for i, arr_name in enumerate(arr_inputs):
            an_of_arr_name = {n for n in state.nodes() if isinstance(n, dace.nodes.AccessNode) and n.data == arr_name}
            last_access = None
            if len(an_of_arr_name) == 0:
                last_access = state.add_access(arr_name)
            elif len(an_of_arr_name) == 1:
                last_access = an_of_arr_name.pop()
            else:
                # Reuse the last sink access node when there are multiple accesses; separate
                # components would make ordering codegen-dependent.
                source_nodes = {n for n in state.nodes() if state.in_degree(n) == 0}
                ordered_an_of_arr_names = dict()

                last_accessess = dict()
                for src_node in source_nodes:
                    ordered_an_of_arr_names[src_node] = list(state.bfs_nodes(src_node))
                    access_to_arr_name = [
                        n
                        for n in ordered_an_of_arr_names[src_node]
                        if isinstance(n, dace.nodes.AccessNode) and n.data == arr_name
                    ]
                    if len(access_to_arr_name) > 0:
                        last_accessess[src_node] = access_to_arr_name[-1]

                assert len(last_accessess) == 1
                last_access = next(iter(last_accessess.values()))

            # Use the extracted subset, or element 0 for whole-array accesses.
            new_subset = extracted_subsets.get(arr_name, None)
            if new_subset is None:
                new_subset = "[" + ",".join(["0" for _ in state.sdfg.arrays[arr_name].shape]) + "]"
            state.add_edge(
                last_access, None, tasklet, "_in_" + arr_name + f"_{i}", dace.memlet.Memlet(f"{arr_name}{new_subset}")
            )

        fan = state.add_access(float_lhs_name)
        fan.setzero = True
        state.add_edge(tasklet, f"_out_{float_lhs_name}", fan, None, dace.memlet.Memlet(float_lhs_name))

        return float_lhs_name

    def _condition_reads(self, data: set[str]) -> bool:
        cond = next(c for c, _ in self.conditional.branches if c is not None).as_string
        return not data.isdisjoint(dace.symbolic.free_symbols_and_functions(cond) | dace.symbolic.arrays(cond))

    def _is_disjoint_subset(self, state0: SDFGState, state1: SDFGState) -> bool:
        state0_writes: set[str] = set()
        state1_writes: set[str] = set()
        state0_write_subsets: dict[str, set[dace.subsets.Range]] = {}
        state1_write_subsets: dict[str, set[dace.subsets.Range]] = {}
        read_sets0, write_sets0 = state0.read_and_write_sets()
        read_sets1, write_sets1 = state1.read_and_write_sets()
        joint_writes = write_sets0.intersection(write_sets1)

        # Joint writes exclude ignored writes.
        ignores_writes = self.collect_ignored_writes(state0).union(self.collect_ignored_writes(state1))
        joint_writes = joint_writes.difference(ignores_writes)

        for write in joint_writes:
            state0_accesses = {n for n in state0.nodes() if isinstance(n, dace.nodes.AccessNode) and n.data == write}
            state1_accesses = {n for n in state1.nodes() if isinstance(n, dace.nodes.AccessNode) and n.data == write}

            for state_writes, state_accesses, state, state_write_subsets in [
                (state0_writes, state0_accesses, state0, state0_write_subsets),
                (state1_writes, state1_accesses, state1, state1_write_subsets),
            ]:
                state_write_edges = set()
                for an in state_accesses:
                    state_write_edges |= {e for e in state.in_edges(an) if e.data.data is not None}
                # Multiple write edges require subset disjointness.
                state_writes |= {e.data.data for e in state_write_edges}
                for e in state_write_edges:
                    if e.data.data is None:
                        continue
                    write_range = as_range(e.data.subset)
                    if write_range.num_elements_exact() != 1:
                        return False
                    if e.data.data not in state_write_subsets:
                        state_write_subsets[e.data.data] = set()
                    state_write_subsets[e.data.data].add(write_range)

            # Check pairwise subset intersection.
            try:
                all_keys = set(state0_write_subsets) | set(state1_write_subsets)
                intersects = dict.fromkeys(all_keys, False)
                for name, subsets0 in state0_write_subsets.items():
                    if name in state1_write_subsets:
                        subsets1 = state1_write_subsets[name]
                    else:
                        subsets1 = set()
                    for other_subset in subsets1:
                        for subset0 in subsets0:
                            if subset0.intersects(other_subset, state0.sdfg.facts()) is not dace.symbolic.Truth.FALSE:
                                intersects[name] = True
                for name, subsets1 in state1_write_subsets.items():
                    if name in state0_write_subsets:
                        subsets0 = state0_write_subsets[name]
                    else:
                        subsets0 = set()
                    for other_subset in subsets0:
                        for subset1 in subsets1:
                            if subset1.intersects(other_subset, state0.sdfg.facts()) is not dace.symbolic.Truth.FALSE:
                                intersects[name] = True

                if not all(v is False for k, v in intersects.items()):
                    return False
            except Exception as e:
                print(f"Intersects call resulted in an exception: {e}")
                return False

        return True

    def collect_accesses(self, state: dace.SDFGState, name: str):
        """Return all AccessNodes in the state that access a given data name."""
        return {n for n in state.nodes() if isinstance(n, dace.nodes.AccessNode) and n.data == name}

    def collect_write_accesses(self, state: dace.SDFGState, name: str):
        """AccessNodes writing ``name``: incoming data on a sink, array, or non-transient node."""
        accesses = self.collect_accesses(state, name)
        result = set()
        for a in accesses:
            has_incoming_data = any(e.data.data is not None for e in state.in_edges(a))
            array = state.sdfg.arrays[a.data]
            if (
                state.in_degree(a) > 0
                and has_incoming_data
                and (state.out_degree(a) == 0 or isinstance(array, dace.data.Array) or array.transient is False)
            ):
                result.add(a)
        return result

    def collect_ignored_write_accesses(self, state: dace.SDFGState):
        """AccessNodes with incoming data excluded from considered writes (transient non-array with outgoing edges)."""
        all_write_accesses = {
            a
            for a in state.nodes()
            if isinstance(a, dace.nodes.AccessNode)
            and state.in_degree(a) > 0
            and any(e.data.data is not None for e in state.in_edges(a))
        }

        considered_write_accesses = {
            a
            for a in all_write_accesses
            if (
                state.out_degree(a) == 0
                or isinstance(state.sdfg.arrays[a.data], dace.data.Array)
                or not state.sdfg.arrays[a.data].transient
            )
        }

        return all_write_accesses - considered_write_accesses

    def collect_ignored_writes(self, state: dace.SDFGState):
        ignored_write_access_nodes = self.collect_ignored_write_accesses(state)
        return {an.data for an in ignored_write_access_nodes}

    def ignored_accesses_are_reused(self, states: set[dace.SDFGState]):
        """Whether ignored writes are read or written outside ``states``; returns ``(reused, names)``."""
        ignored_data = set().union(*(self.collect_ignored_writes(state) for state in states))
        if not ignored_data:
            return False, ignored_data

        sdfg = next(iter(states)).sdfg
        reused = set()
        for state in sdfg.states():
            if state not in states:
                for node in state.data_nodes():
                    if node.data in ignored_data and any(not e.data.is_empty() for e in state.all_edges(node)):
                        reused.add(node.data)
        for edge in sdfg.all_interstate_edges():
            reused |= edge.data.free_symbols & ignored_data
        for cfr in sdfg.all_control_flow_regions():
            reused |= cfr.used_symbols(all_symbols=True, with_contents=False) & ignored_data

        return bool(reused), reused

    def symbol_reused_outside_conditional(self, sym_name: str):
        copy_sdfg = copy.deepcopy(self.conditional.sdfg)
        sdutil.set_nested_sdfg_parent_references(copy_sdfg)

        conditional_label_tuple = (
            self.conditional.label,
            self.conditional.parent_graph.label if self.conditional.parent_graph is not None else "",
            self.conditional.sdfg.label,
        )
        for st in copy_sdfg.all_control_flow_regions():
            label_tuple = (st.label, st.parent_graph.label if st.parent_graph is not None else "", st.sdfg.label)
            if label_tuple == conditional_label_tuple:
                ies = st.parent_graph.in_edges(st)
                oes = st.parent_graph.out_edges(st)
                empty_state = st.parent_graph.add_state(label=f"empty_replacement_{st.label}", is_start_block=False)
                st.parent_graph.remove_node(st)
                for ie in ies:
                    st.parent_graph.add_edge(ie.src, empty_state, copy.deepcopy(ie.data))
                for oe in oes:
                    st.parent_graph.add_edge(empty_state, oe.dst, copy.deepcopy(oe.data))
                break

        return self._symbol_appears_as_read(copy_sdfg, sym_name)

    def only_top_level_tasklets(self, graph: ControlFlowRegion):
        checked_at_least_one_tasklet = False

        # Only plain states are allowed.
        if set(graph.states()) != set(graph.nodes()):
            return False

        for state in graph.states():
            # Reject maps/libraries before the more expensive scope lookup.
            for node in state.nodes():
                if isinstance(node, (dace.nodes.MapEntry, dace.nodes.LibraryNode)):
                    return False
            for node in state.nodes():
                if isinstance(node, dace.nodes.Tasklet):
                    parent_maps = cutil.get_parent_map_and_loop_scopes_cfg(
                        root_cfg=graph, node=node, parent_state=state
                    )
                    checked_at_least_one_tasklet = True
                    if len(parent_maps) > 0:
                        return False

        # Require at least one tasklet.
        return checked_at_least_one_tasklet

    def add_conditional_write_combination(
        self,
        new_state: dace.SDFGState,
        state0_in_new_state_write_access: dace.nodes.AccessNode,
        state1_in_new_state_write_access: dace.nodes.AccessNode,
        cond_var_as_float_name: str,
        write_name: str,
        index: int,
    ):
        """Merge two branch writes through temporary scalars and ``factor * tmp1 + (1 - factor) * tmp2``.

        Returns ``(combine_tasklet, tmp1_access, tmp2_access, float_cond_access, added_scalar_names)``.
        """

        # Both branches must write the same single element.
        ies0 = new_state.in_edges(state0_in_new_state_write_access)
        ies1 = new_state.in_edges(state1_in_new_state_write_access)

        ie0, ie1 = ies0[0], ies1[0]
        assert (
            ie0.data.subset == ie1.data.subset
            or ie0.data.subset == ie1.data.other_subset
            or ie0.data.other_subset == ie1.data.subset
        ), f"{ie0.data.subset} =? {ie1.data.subset} ; {ie0.data.other_subset} =? {ie1.data.other_subset}"
        write_subset = as_range(ie0.data.subset)
        assert write_subset.num_elements_exact() == 1

        # Generate unique names for temporary scalars
        tmp1_name = f"if_body_tmp_{self._index}"
        self._index += 1
        tmp2_name = f"else_body_tmp_{self._index}"
        self._index += 1

        # Match the written array dtype.
        arr = new_state.sdfg.arrays[state0_in_new_state_write_access.data]

        # Temporary scalars hold each branch's write value.
        tmp1_name, tmp1_scalar = new_state.sdfg.add_scalar(
            name=tmp1_name,
            dtype=arr.dtype,
            storage=dace.dtypes.StorageType.Default,
            transient=True,
            find_new_name=True,
        )

        tmp2_name, tmp2_scalar = new_state.sdfg.add_scalar(
            name=tmp2_name,
            dtype=arr.dtype,
            storage=dace.dtypes.StorageType.Default,
            transient=True,
            find_new_name=True,
        )
        added_scalar_names = {tmp1_name, tmp2_name}

        # Blend as factor * tmp1 + (1 - factor) * tmp2.
        combine_tasklet = new_state.add_tasklet(
            name=f"combine_branch_values_for_{write_name}_{index}",
            inputs=OrderedSet(("_in_left", "_in_right", "_in_factor")),
            outputs={"_out"},
            code="_out = (_in_factor * _in_left) + ((1.0 - _in_factor) * _in_right)",
        )

        ies = new_state.in_edges(state0_in_new_state_write_access)
        for ie in ies:
            tmp1_access = new_state.add_access(tmp1_name)
            tmp1_access.setzero = True
            new_state.add_edge(ie.src, ie.src_conn, tmp1_access, None, dace.memlet.Memlet(f"{tmp1_name}"))
            new_state.remove_edge(ie)

        ies = new_state.in_edges(state1_in_new_state_write_access)
        for ie in ies:
            tmp2_access = new_state.add_access(tmp2_name)
            tmp2_access.setzero = True
            new_state.add_edge(ie.src, ie.src_conn, tmp2_access, None, dace.memlet.Memlet(f"{tmp2_name}"))

        new_state.remove_edge(ie)

        float_cond_access = new_state.add_access(cond_var_as_float_name)
        float_cond_access.setzero = True

        for tmp_access, connector in [
            (tmp1_access, "_in_left"),
            (tmp2_access, "_in_right"),
            (float_cond_access, "_in_factor"),
        ]:
            new_state.add_edge(tmp_access, None, combine_tasklet, connector, dace.memlet.Memlet(tmp_access.data))

        if ie.data.data != state0_in_new_state_write_access.data:
            raise Exception("?")

        # Name the destination side explicitly.
        if ie.data.data == state0_in_new_state_write_access.data:
            subset_to_use = ie.data.subset
        else:
            assert ie.data.other_subset is not None
            subset_to_use = ie.data.other_subset
        new_state.add_edge(
            combine_tasklet,
            "_out",
            state0_in_new_state_write_access,
            None,
            dace.memlet.Memlet(data=state0_in_new_state_write_access.data, subset=copy.deepcopy(subset_to_use)),
        )

        return combine_tasklet, tmp1_access, tmp2_access, float_cond_access, added_scalar_names

    def has_wcr_edges(self, state: dace.SDFGState):
        for e in state.edges():
            if e.data.wcr is not None or e.data.wcr_nonatomic:
                return True
        return False

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        # Supports if/else or single-if branches; matcher already bound self.conditional.

        if sdfg.parent_nsdfg_node is not None:
            if self.parent_nsdfg_state is None:
                print("[can_be_applied] Nested SDFGs need to provide the parent state of the parent nsdfg node")
                return False

        if len(self.conditional.branches) > 2:
            print("[can_be_applied] More than two branches – only supports if/else or single if.")
            return False

        if len(self.conditional.branches) == 2:
            tup0 = self.conditional.branches[0]
            tup1 = self.conditional.branches[1]
            (cond0, body0) = tup0[0], tup0[1]
            (cond1, body1) = tup1[0], tup1[1]
            if cond0 is not None and cond1 is not None:
                print("[can_be_applied] Both branches have conditions – not a simple if/else.")
                return False
            assert not (cond0 is None and cond1 is None)

            # Each branch body must be one state.
            for i, body in enumerate([body0, body1]):
                if len(body.nodes()) != 1 or not isinstance(body.nodes()[0], SDFGState):
                    print(f"[can_be_applied] Branch {i} does not have exactly one SDFGState node.")
                    return False

            # Compare branch write sets.
            state0 = body0.nodes()[0]
            assert isinstance(state0, SDFGState)
            state1 = body1.nodes()[0]
            assert isinstance(state1, SDFGState)

            # Branch tasklets must be top-level.
            all_top_level0 = self.only_top_level_tasklets(body0)
            if not all_top_level0:
                print(f"[can_be_applied] All tasklets need to be top level. Not the case for body {body0}.")
                return False
            all_top_level1 = self.only_top_level_tasklets(body1)
            if not all_top_level1:
                print(f"[can_be_applied] All tasklets need to be top level. Not the case for body {body1}.")
                return False

            if self.has_wcr_edges(state0) or self.has_wcr_edges(state1):
                print("[can_be_applied] Has WCR edges.")
                return False

            read_sets0, write_sets0 = state0.read_and_write_sets()
            read_sets1, write_sets1 = state1.read_and_write_sets()

            joint_writes = write_sets0.intersection(write_sets1)
            diff_state0 = write_sets0.difference(write_sets1)
            diff_state1 = write_sets1.difference(write_sets0)

            # Joint writes must have matching subsets unless disjoint.

            for write in joint_writes:
                state0_accesses = self.collect_accesses(state0, write)
                state1_accesses = self.collect_accesses(state1, write)

                state0_write_accesses = self.collect_write_accesses(state0, write)
                state1_write_accesses = self.collect_write_accesses(state1, write)

                for state, accesses in [(state0, state0_accesses), (state1, state1_accesses)]:
                    for access in accesses:
                        arr = state.sdfg.arrays[access.data]
                        if arr.dtype not in dace.dtypes.FLOAT_TYPES and arr.dtype not in dace.dtypes.INT_TYPES:
                            # write is a container name, not an AccessNode.
                            print(
                                f"[can_be_applied] Storage of '{write}' is not a floating/int point type has type: {arr.dtype}"
                            )
                            return False

                state0_writes = set()
                state1_writes = set()
                state0_write_subsets = dict()
                state1_write_subsets = dict()
                subsets_disjoint = True
                for state_writes, state_accesses, state, state_write_subsets in [
                    (state0_writes, state0_accesses, state0, state0_write_subsets),
                    (state1_writes, state1_accesses, state1, state1_write_subsets),
                ]:
                    state_write_edges = set()
                    for an in state_accesses:
                        state_write_edges |= {e for e in state.in_edges(an) if e.data.data is not None}
                    state_writes |= {e.data.data for e in state_write_edges}
                    for e in state_write_edges:
                        if e.data.data is None:
                            continue
                        if (
                            e.data.subset.num_elements_exact() != 1
                            or sum(not ie.data.is_empty() for ie in state.in_edges(e.dst)) != 1
                        ):
                            return False
                        if e.data.data not in state_write_subsets:
                            state_write_subsets[e.data.data] = set()
                        state_write_subsets[e.data.data].add(e.data.subset)

                subsets_disjoint = self._is_disjoint_subset(state0, state1)
                if len(state0_write_subsets.items()) == 1 and len(state1_write_subsets.items()) == 1:
                    if not subsets_disjoint:
                        # Different single write subsets cannot fuse unless disjoint.
                        k1, v1 = next(iter(state0_write_subsets.items()))
                        k2, v2 = next(iter(state1_write_subsets.items()))
                        if k1 != k2 or v1 != v2:
                            return False

                # Multiple writes need disjoint subsets.
                if any(len(v) > 1 for k, v in state0_write_subsets.items()) or any(
                    len(v) > 1 for k, v in state1_write_subsets.items()
                ):
                    if not subsets_disjoint:
                        print(
                            f"[can_be_applied] Multiple write edges for '{write}' in one branch and subsets not disjoint."
                        )
                        return False

                # Different branch subsets need disjointness.
                if state0_writes != state1_writes:
                    if not subsets_disjoint:
                        print(
                            f"[can_be_applied] Write subsets differ (and not disjoint) for '{write}' between branches."
                        )
                        return False

                if len(state0_write_accesses) > 1 or len(state1_write_accesses) > 1:
                    if not subsets_disjoint:
                        print(
                            f"[can_be_applied] Multiple write accesses AccessNodes found for '{write}' in one of the branches."
                        )
                        return False

            # A split reevaluates the condition after the first arm.
            if self._is_disjoint_subset(state0, state1) and self._condition_reads(write_sets0 | write_sets1):
                return False

            # Branch-private writes are safe only when transient and reused within the arm.
            if diff_state0 or diff_state1:
                if self._check_reuse(sdfg, body0, state0, diff_state0):
                    print(f"[can_be_applied] Branch 0 writes to non-reusable data: {diff_state0}")
                    return False
                if self._check_reuse(sdfg, body1, state1, diff_state1):
                    print(f"[can_be_applied] Branch 1 writes to non-reusable data: {diff_state1}")
                    return False

            if not permissive:
                has_reuse_on_ignored, ignored_but_reused_data = self.ignored_accesses_are_reused({state0, state1})
                if has_reuse_on_ignored:
                    print(
                        f"[can_be_applied] Ignored data ({write}) is used elsewhere (read): {ignored_but_reused_data}"
                    )
                    return False

        elif len(self.conditional.branches) == 1:
            tup0: tuple[properties.CodeBlock | None, ControlFlowRegion] = self.conditional.branches[0]
            cond0, body0 = tup0[0], tup0[1]

            # Works if the branch body has a single state
            if len(body0.nodes()) != 1 or not isinstance(body0.nodes()[0], SDFGState):
                print("[can_be_applied] Single branch does not have exactly one SDFGState node.")
                return False

            # Check write sets are equivalent
            state0 = body0.nodes()[0]
            assert isinstance(state0, SDFGState)

            read_sets0, write_sets0 = state0.read_and_write_sets()

            # Need to consist of top level tasklets
            all_top_level0 = self.only_top_level_tasklets(body0)
            if not all_top_level0:
                print(f"[can_be_applied] All tasklets need to be top level. Not the case for body {body0}.")
                return False

            if self.has_wcr_edges(state0):
                print("[can_be_applied] Has WCR edges.")
                return False

            for write in write_sets0:
                state0_accesses = self.collect_accesses(state0, write)
                state0_write_accesses = self.collect_write_accesses(state0, write)

                for state, accesses in [
                    (state0, state0_accesses),
                ]:
                    for access in accesses:
                        arr = state.sdfg.arrays[access.data]
                        if arr.dtype not in dace.dtypes.FLOAT_TYPES and arr.dtype not in dace.dtypes.INT_TYPES:
                            # write is a container name, not an AccessNode.
                            print(
                                f"[can_be_applied] Storage of '{write}' is not a floating/int point type has type: {arr.dtype}"
                            )
                            return False

                state0_writes = set()
                for state_writes, state_accesses, state in [(state0_writes, state0_accesses, state0)]:
                    state_write_edges = set()
                    for an in state_accesses:
                        state_write_edges |= {e for e in state.in_edges(an) if e.data.data is not None}

                    state_writes |= {e.data.data for e in state_write_edges}
                    for e in state_write_edges:
                        if e.data.data is None:
                            continue
                        # Each write node must write exactly one element.
                        writes_of_node = sum(not ie.data.is_empty() for ie in state.in_edges(e.dst))
                        if e.data.subset.num_elements_exact() != 1 or writes_of_node != 1:
                            print(
                                f"[can_be_applied] All write edges need to have exactly one-element write '{write}' (edge {e} problematic)."
                            )
                            return False

        racing = self.writes_racing_across_iterations()
        if racing:
            print(f"[can_be_applied] {sorted(racing)} written by only some branches and elsewhere in the body.")
            return False

        if permissive is False:
            if self.condition_has_map_param():
                print(
                    "[can_be_applied] Map parameter is used conditional. This will likely result in out-of-bounds accesses. Enable permissive if you want to risk it"
                )
                return False

        print(f"[can_be_applied] to {self.conditional} is True")
        return True

    def _scalar_is_assigned_symbolic_value(
        self, state: SDFGState, node: dace.nodes.AccessNode
    ) -> None | tuple[str, dace.nodes.Tasklet]:
        # A scalar fed by an input-free tasklet can be substituted symbolically.
        if state.in_degree(node) != 1:
            return None
        ies = state.in_edges(node)
        if len(ies) != 1:
            return None
        ie = ies[0]
        if not isinstance(ie.src, dace.nodes.Tasklet):
            return None
        t = ie.src
        if state.in_degree(t) > 0:
            return None
        if len(t.in_connectors) > 0:
            return None
        rhs = t.code.as_string.split("=", 1)[1].strip()
        # Relational truth values cannot fold to a number.
        return None if isinstance(ast.parse(rhs, mode="eval").body, (ast.Compare, ast.BoolOp)) else (rhs, t)

    def try_simplify_combine_tasklet(self, state: SDFGState, node: dace.nodes.Tasklet) -> set[str]:
        if node.language != dace.dtypes.Language.Python:
            return set()

        removed_names: set[str] = set()
        for ie in state.in_edges(node):
            if isinstance(ie.src, dace.nodes.AccessNode):
                rettup = self._scalar_is_assigned_symbolic_value(state, ie.src)
                if rettup is not None:
                    rhs_str: str = rettup[0]
                    tasklet: dace.nodes.Tasklet = rettup[1]
                    state.remove_node(tasklet)
                    node.remove_in_connector(ie.dst_conn)
                    lhs, rhs = node.code.as_string.split("=")
                    lhs = lhs.strip()
                    rhs = rhs.strip()
                    rhs_expr = pystr_to_symbolic(rhs)
                    code = sympy.nsimplify(rhs_expr)
                    # Keep rational arithmetic until the final evalf to avoid accumulating error.
                    code = sympy.nsimplify(code.subs(sympy.Symbol(ie.dst_conn), sympy.sympify(rhs_str))).evalf()
                    new_code_str = lhs + " = " + dace.symbolic.symstr(code, cpp_mode=False)
                    node.code = CodeBlock(new_code_str)

                    state.remove_edge(ie)
                    if state.degree(ie.src) == 0:
                        if isinstance(ie.src, dace.nodes.AccessNode):
                            removed_names.add(ie.src.data)
                        state.remove_node(ie.src)

        return removed_names

    def _try_fuse(
        self, graph: ControlFlowRegion, new_state: SDFGState, cond_prep_state: SDFGState
    ) -> tuple[set[str], set[str]]:
        added_scalars = set()
        removed_scalars = set()
        if (
            len(
                {
                    t
                    for t in cond_prep_state.nodes()
                    if isinstance(t, dace.nodes.Tasklet) or isinstance(t, dace.nodes.NestedSDFG)
                }
            )
            == 1
        ):
            assign_tasklets = {
                t
                for t in cond_prep_state.nodes()
                if isinstance(t, dace.nodes.Tasklet) and t.label.startswith("condition_symbol_to_scalar")
            }

            assert cond_prep_state.out_degree(next(iter(assign_tasklets))) == 1
            assign_tasklet = assign_tasklets.pop()
            oe = cond_prep_state.out_edges(assign_tasklet)[0]

            dst_data = oe.dst.data

            source_nodes = [
                n
                for n in new_state.nodes()
                if isinstance(n, dace.nodes.AccessNode) and n.data == dst_data and new_state.in_degree(n) == 0
            ]

            ies = cond_prep_state.in_edges(assign_tasklet)

            cp_tasklet = copy.deepcopy(assign_tasklet)
            new_state.add_node(cp_tasklet)
            tmp_name, tmp_arr = new_state.sdfg.add_scalar(
                name=f"tmp_condition_symbol_to_scalar_{self._index}",
                dtype=new_state.sdfg.arrays[dst_data].dtype,
                transient=True,
                find_new_name=True,
            )
            self._index += 1
            added_scalars.add(tmp_name)
            tmp_an = new_state.add_access(tmp_name)
            tmp_an.setzero = True
            new_state.add_edge(
                cp_tasklet, next(iter(cp_tasklet.out_connectors)), tmp_an, None, dace.memlet.Memlet(tmp_an.data)
            )
            for src_node in source_nodes:
                at = new_state.add_tasklet(name="assign", inputs={"_in"}, outputs={"_out"}, code="_out = _in")
                new_state.add_edge(tmp_an, None, at, "_in", dace.memlet.Memlet(tmp_an.data))
                new_state.add_edge(at, "_out", src_node, None, dace.memlet.Memlet(src_node.data))

            for ie in ies:
                assert isinstance(ie.src, dace.nodes.AccessNode)
                assert cp_tasklet in new_state.nodes()
                new_ie_src = new_state.add_access(ie.src.data)
                new_state.add_edge(new_ie_src, ie.src_conn, cp_tasklet, ie.dst_conn, copy.deepcopy(ie.data))
                cond_prep_state.remove_edge(ie)
                if cond_prep_state.degree(ie.src) == 0:
                    cond_prep_state.remove_node(ie.src)
                    removed_scalars.add(ie.src.data)
                if isinstance(oe.dst, dace.nodes.AccessNode):
                    removed_scalars.add(oe.dst.data)
            cond_prep_state.remove_edge(oe)
            cond_prep_state.remove_node(oe.dst)
            cond_prep_state.remove_node(assign_tasklet)

            # Remove an emptied prep state whose only edge into the fused state is assignment-free.
            if len(cond_prep_state.nodes()) == 0:
                if graph.out_degree(cond_prep_state) == 1 and {new_state} == {
                    e.dst for e in graph.out_edges(cond_prep_state)
                }:
                    oes = graph.out_edges(cond_prep_state)
                    cfg_ies = graph.in_edges(cond_prep_state)
                    all_assignments = [oe.data.assignments for oe in oes]
                    if all(d == dict() for d in all_assignments):
                        was_start_block = cond_prep_state == graph.start_block
                        graph.remove_node(cond_prep_state)
                        for cfg_ie in cfg_ies:
                            graph.add_edge(cfg_ie.src, new_state, copy.deepcopy(cfg_ie.data))
                        if was_start_block:
                            oes2 = graph.out_edges(new_state)
                            graph.remove_node(new_state)
                            graph.add_node(new_state, is_start_block=True)
                            for oe2 in oes2:
                                graph.add_edge(new_state, oe2.dst, copy.deepcopy(oe2.data))
        return added_scalars, removed_scalars

    def extract_condition_var_and_assignment(self, graph: ControlFlowRegion) -> tuple[str, str]:
        non_none_conds = [cond for cond, _ in self.conditional.branches if cond is not None]
        assert len(non_none_conds) == 1
        cond = non_none_conds.pop()
        cond_code_str = cond.as_string
        cond_code_symexpr = pystr_to_symbolic(cond_code_str, simplify=False)
        free_syms = {str(s).strip() for s in cond_code_symexpr.free_symbols if str(s) in graph.sdfg.symbols}
        sym_val_map = dict()

        # Walk back the single path; a value is usable only while symbols it reads are unchanged.
        changed: set[str] = set()
        node: ControlFlowBlock = self.conditional
        while graph.in_degree(node) == 1:
            ie = graph.in_edges(node)[0]
            for k, v in reversed(ie.data.assignments.items()):
                if k in free_syms and k not in sym_val_map:
                    if changed.isdisjoint(dace.symbolic.free_symbols_and_functions(v)):
                        sym_val_map[k] = v
                changed.add(k)
            node = ie.src
            if not isinstance(node, SDFGState):
                break
            changed |= node.read_and_write_sets()[1]

        # Pick the single condition symbol, or the rightmost token of the condition.
        if len(cond_code_symexpr.free_symbols) == 1:
            cond_var = str(next(iter(cond_code_symexpr.free_symbols)))
        else:
            cond_var = tutil.token_split_variable_names(cond_code_str).pop()

        # Drop substitutions containing functions or array accesses.
        new_sym_val_map = dict()
        for k, v in sym_val_map.items():
            vv = pystr_to_symbolic(v)
            funcs = list(vv.atoms(Function))
            if len(funcs) == 0:
                new_sym_val_map[str(k)] = str(v)
        sym_val_map = new_sym_val_map

        # Substitute symbols through the conditional's replace helper.
        self.conditional.replace_dict(sym_val_map)

        new_conds = {c.as_string for c, b in self.conditional.branches if c is not None}
        new_cond = new_conds.pop()

        return cond_var, new_cond

    def _generate_identity_write(self, state: SDFGState, arr_name: str, subset: dace.subsets.Range):
        an1 = state.add_access(arr_name)
        an2 = state.add_access(arr_name)

        node_labels = {n.label for n in state.nodes()}
        candidate = "identity_assign_0"
        i = 0
        while candidate in node_labels:
            i += 1
            candidate = f"identity_assign_{i}"

        assign_t = state.add_tasklet(name=candidate, inputs={"_in"}, outputs={"_out"}, code="_out = _in")

        subset_str = ",".join([f"{b}:{e + 1}:{s}" for (b, e, s) in subset])

        state.add_edge(an1, None, assign_t, "_in", dace.memlet.Memlet(f"{arr_name}[{subset_str}]"))
        state.add_edge(assign_t, "_out", an2, None, dace.memlet.Memlet(f"{arr_name}[{subset_str}]"))

        return [an1, assign_t, an2]

    ni = 0

    def _split_branches(self, parent_graph: ControlFlowRegion, if_block: ConditionalBlock):
        # Split into first guard and negated second guard.
        tup0 = if_block.branches[0]
        tup1 = if_block.branches[1]
        (cond0, body0) = tup0[0], tup0[1]
        (cond1, body1) = tup1[0], tup1[1]

        cond = cond0 if cond0 is not None else cond1
        body = body0 if cond0 is None else body1

        if_block.remove_branch(body)
        assert cond is not None and cond.language == dace.dtypes.Language.Python

        if_out_edges = parent_graph.out_edges(if_block)

        new_if_block = ConditionalBlock(label=f"{if_block.label}_negated", sdfg=parent_graph.sdfg, parent=parent_graph)

        # Reuse the condition assignment and negate it as ``== 0``.
        cond_var, cond_assignment = self.extract_condition_var_and_assignment(parent_graph)

        new_if_block.add_branch(condition=CodeBlock(f"({cond_assignment}) == 0"), branch=body)

        parent_graph.add_node(new_if_block, ensure_unique_name=True)

        for oe in if_out_edges:
            parent_graph.remove_edge(oe)
            parent_graph.add_edge(new_if_block, oe.dst, copy.deepcopy(oe.data))

        # Use an equality-to-zero branch condition instead of a negated assignment for SymPy.
        parent_graph.add_edge(if_block, new_if_block, dace.sdfg.InterstateEdge())

        parent_graph.reset_cfg_list()

        return if_block, new_if_block

    def move_interstate_assignments_from_empty_start_states_to_front_of_conditional(
        self, graph: ControlFlowRegion, conditional: ConditionalBlock
    ):
        # Move assignments from an empty start state ahead of the conditional.
        applied = False

        if len(self.conditional.branches) == 1:
            cond, body = self.conditional.branches[0]

            first_start_block = body.start_block
            start_block = body.start_block
            # While empty state with assignments.
            while (
                len(start_block.nodes()) == 0
                and isinstance(start_block, dace.SDFGState)
                and body.out_degree(start_block) == 1
            ):
                assert body.in_degree(start_block) == 0
                # Detach the state and forward its assignments.
                oe = body.out_edges(start_block)[0]
                assignments = oe.data.assignments
                body.remove_node(start_block)
                start_block = oe.dst

                graph.add_state_before(
                    self.conditional,
                    label=start_block.label + "_p",
                    assignments=copy.deepcopy(assignments),
                    is_start_block=graph.start_block == self.conditional,
                )
                applied = True

            if start_block != first_start_block:
                # Re-home the first state as the branch start block.
                oes = body.out_edges(start_block)
                cpnode = copy.deepcopy(start_block)
                body.remove_node(start_block)
                body.add_node(cpnode, is_start_block=True)

                for oe in oes:
                    body.add_edge(cpnode, oe.dst, copy.deepcopy(oe.data))

            graph.sdfg.reset_cfg_list()
            sdutil.set_nested_sdfg_parent_references(graph.sdfg)
            graph.sdfg.validate()

        return applied

    def duplicate_condition_across_all_top_level_nodes_if_line_graph_and_empty_interstate_edges(
        self, graph: ControlFlowRegion
    ):
        # For a line graph of states, give each top-level node the same guard.
        applied = False
        if len(self.conditional.branches) == 1:
            cond, body = self.conditional.branches[0]

            nodes = list(body.bfs_nodes())
            if len(nodes) <= 1:
                return False

            in_degree_leq_one = all(body.in_degree(n) <= 1 for n in nodes)
            out_degree_leq_one = all(body.out_degree(n) <= 1 for n in nodes)
            edges = body.edges()
            all_edges_empty = all(e.data.assignments == dict() for e in edges)

            if in_degree_leq_one and out_degree_leq_one:
                # Wrap each remaining node in its own guard.
                node_to_add_after: ControlFlowBlock = self.conditional
                copy_conditional: ControlFlowBlock
                # First node stays; wrap subsequent nodes.
                for ci, node in enumerate(nodes[1:]):
                    if not all_edges_empty:
                        cfg_in_edges = body.in_edges(node)
                        assert len(cfg_in_edges) <= 1, f"{cfg_in_edges}"
                        cfg_in_edge = cfg_in_edges[0] if len(cfg_in_edges) == 1 else None
                        cfg_out_edges = body.out_edges(node)
                        assert len(cfg_out_edges) <= 1, f"{cfg_out_edges}"
                        cfg_out_edge = cfg_out_edges[0] if len(cfg_out_edges) == 1 else None

                    body.remove_node(node)

                    parent_graph = self.conditional.parent_graph

                    is_empty_state = isinstance(node, dace.SDFGState) and len(node.nodes()) == 0
                    # Empty states need no wrapper conditional.
                    if not is_empty_state:
                        wrapper = ConditionalBlock(
                            label=self.conditional.label + f"_v_{ci}", sdfg=self.conditional.sdfg, parent=parent_graph
                        )

                        cfg = ControlFlowRegion(
                            label=self.conditional.label + f"_v_{ci}_body", sdfg=self.conditional.sdfg, parent=wrapper
                        )
                        cfg.add_node(copy.deepcopy(node), ensure_unique_name=True)
                        wrapper.add_branch(condition=copy.deepcopy(cond), branch=cfg)
                        copy_conditional = wrapper
                    else:
                        copy_conditional = copy.deepcopy(node)

                    parent_graph.add_node(copy_conditional, False, True)

                    for oe in parent_graph.out_edges(node_to_add_after):
                        parent_graph.remove_edge(oe)
                        parent_graph.add_edge(copy_conditional, oe.dst, copy.deepcopy(oe.data))

                    parent_graph.add_edge(node_to_add_after, copy_conditional, InterstateEdge())

                    if not all_edges_empty:
                        if cfg_in_edge is not None:
                            parent_graph.add_state_before(
                                state=copy_conditional,
                                label=f"pre_assign_{copy_conditional.label}",
                                is_start_block=parent_graph.start_block == copy_conditional,
                                assignments=cfg_in_edge.data.assignments,
                            )
                        if cfg_out_edge is not None:
                            post_assign = parent_graph.add_state_after(
                                state=copy_conditional,
                                label=f"post_assign_{copy_conditional.label}",
                                is_start_block=False,
                                assignments=cfg_out_edge.data.assignments,
                            )
                            node_to_add_after = post_assign
                        else:
                            node_to_add_after = copy_conditional
                    else:
                        node_to_add_after = copy_conditional
                applied = True

                graph.sdfg.reset_cfg_list()
                sdutil.set_nested_sdfg_parent_references(graph.sdfg)

        # Remove empty wrapper conditionals created above.
        nodes_to_rm: OrderedSet[ConditionalBlock] = OrderedSet()
        for node in graph.nodes():
            if isinstance(node, ConditionalBlock):
                # One branch, one empty state.
                if (
                    len(node.branches) == 1
                    and len(node.branches[0][1].nodes()) == 1
                    and len(node.branches[0][1].nodes()[0].nodes()) == 0
                ):
                    nodes_to_rm.add(node)

        for node in nodes_to_rm:
            in_edges = graph.in_edges(node)
            out_edges = graph.out_edges(node)
            graph.remove_node(node)

            assert len(in_edges) <= 1
            assert len(out_edges) <= 1
            new_src_node: ControlFlowBlock
            new_assignments: dict[str, str | ast.AST] = {}
            if len(in_edges) == 0:
                if len(out_edges) == 1:
                    new_src_node = graph.add_state("empty_start_state", is_start_block=True)
            else:
                new_src_node = in_edges[0].src
                new_assignments.update(in_edges[0].data.assignments)

            if len(out_edges) == 1:
                new_assignments.update(out_edges[0].data.assignments)
                graph.add_edge(new_src_node, out_edges[0].dst, InterstateEdge(assignments=new_assignments))

        return applied

    def sequentialize_if_else_branch_if_disjoint_subsets(self, graph: ControlFlowRegion):
        # Disjoint outputs need no blend tasklet: split an if/else into two sequential
        # single-branch guards and apply the single-branch path to each.
        if self.can_be_applied(graph=graph, expr_index=0, sdfg=graph.sdfg, permissive=False):
            if len(self.conditional.branches) == 2:
                tup0 = self.conditional.branches[0]
                tup1 = self.conditional.branches[1]
                body0 = tup0[1]
                body1 = tup1[1]
                state0 = body0.nodes()[0]
                assert isinstance(state0, SDFGState)
                state1 = body1.nodes()[0]
                assert isinstance(state1, SDFGState)
                if self._is_disjoint_subset(state0, state1):
                    first_if, second_if = self._split_branches(parent_graph=graph, if_block=self.conditional)
                    return first_if, second_if
        return None, None

    def sequentialize_if_else_branch_for_all_subsets(self, graph: ControlFlowRegion):
        # For arbitrary if/else, sequentialize into a guard and its negated guard.
        if self.can_be_applied(graph, 0, self.conditional.sdfg, True):
            return None, None

        if len(self.conditional.branches) == 2:
            writes = {
                w for _, body in self.conditional.branches for st in body.states() for w in st.read_and_write_sets()[1]
            }
            if self._condition_reads(writes):
                return None, None
            return self._split_branches(parent_graph=graph, if_block=self.conditional)

        return None, None

    def demote_branch_only_symbols_appearing_only_a_single_branch_to_scalars_and_try_fuse(
        self, graph: ControlFlowRegion, sdfg: dace.SDFG
    ):
        applied = False
        for branch, body in self.conditional.branches:
            # Two states: empty assignment state followed by the body.
            if (
                len(body.nodes()) == 2
                and all(isinstance(n, dace.SDFGState) for n in body.nodes())
                and len(body.start_block.nodes()) == 0
                and len(body.edges()) == 1
            ):
                edge = body.edges()[0]
                # Only demote symbols unused outside the conditional.
                symbols_reused = False
                symbols_defined = set()
                for k, v in edge.data.assignments.items():
                    symbols_reused |= self.symbol_reused_outside_conditional(k)
                    symbols_defined.add(k)
                    if symbols_reused:
                        break

                if len(symbols_defined) > 1:
                    print(
                        f"Not well tested: More than one symbol in the clean-up is not well tested skipping, {symbols_defined}"
                    )
                    continue

                applied = True

                if not symbols_reused:
                    # Demote branch-local symbols to scalars.
                    if len(symbols_defined) == 0:
                        start_block, other_state = list(body.bfs_nodes())[0:2]
                        assert body.start_block == start_block
                        body.remove_node(body.start_block)
                        body.remove_node(other_state)
                        body.add_node(other_state, is_start_block=True)
                        applied = True
                        continue
                    assert len(symbols_defined) == 1
                    for i, symbol_str in enumerate(symbols_defined):
                        demote_symbol_to_scalar(sdfg, symbol_str, dace.float64)
                        edges = list(body.all_edges(*(list(body.bfs_nodes()))[0:2]))
                        if len(edges) == 2:
                            edge0, edge1 = edges
                            for k, v in edge1.data.assignments.items():
                                assert k not in edge0.data.assignments
                                edge0.data.assignments[k] = v
                        else:
                            pass

                        # Copy the body state and reconnect its sinks to the following state.
                        body.reset_cfg_list()
                        assignment_state, other_state = list(body.bfs_nodes())[1:3]
                        assert isinstance(assignment_state, SDFGState) and isinstance(other_state, SDFGState)
                        node_map = cutil.copy_state_contents(assignment_state, other_state)

                        sink_nodes = {n for n in assignment_state.nodes() if assignment_state.out_degree(n) == 0}

                        for sink_node in sink_nodes:
                            assert isinstance(sink_node, dace.nodes.AccessNode)
                            sink_data = sink_node.data
                            sink_node_in_other_state = node_map[sink_node]

                            source_nodes = {
                                n
                                for n in other_state.nodes()
                                if isinstance(n, dace.nodes.AccessNode)
                                and n.data == sink_data
                                and n not in node_map.values()
                            }

                            for source_node in source_nodes:
                                out_edges = other_state.out_edges(source_node)
                                for out_edge in out_edges:
                                    other_state.remove_edge(out_edge)
                                    other_state.add_edge(
                                        sink_node_in_other_state,
                                        out_edge.src_conn,
                                        out_edge.dst,
                                        out_edge.dst_conn,
                                        copy.deepcopy(out_edge.data),
                                    )
                                other_state.remove_node(source_node)

                        # Drop intermediate states and make the body state the start block.
                        if i != len(symbols_defined) - 1:
                            oes = body.out_edges(body.start_block)
                            assert len(oes) == 1
                            body.remove_node(assignment_state)
                            body.add_edge(body.start_block, other_state, copy.deepcopy(oes.pop().data))
                        else:
                            body.remove_node(body.start_block)
                            body.remove_node(other_state)
                            body.remove_node(assignment_state)
                            body.add_node(other_state, is_start_block=True)
                    applied = True
        return applied

    def demote_branch_only_symbols_appering_on_both_branches_to_scalars_and_try_fuse(
        self, graph: ControlFlowRegion, sdfg: dace.SDFG
    ):
        applied = False
        if len(self.conditional.branches) != 2:
            return False
        (cond0, body0), (cond1, body1) = self.conditional.branches
        # 2 states, first state empty and only thing is interstate assignments
        if (
            len(body0.nodes()) == 2
            and all(isinstance(n, dace.SDFGState) for n in body0.nodes())
            and len(body0.start_block.nodes()) == 0
            and len(body0.edges()) == 1
            and len(body1.nodes()) == 2
            and all(isinstance(n, dace.SDFGState) for n in body1.nodes())
            and len(body1.start_block.nodes()) == 0
            and len(body1.edges()) == 1
        ):
            edge0 = body0.edges()[0]
            edge1 = body1.edges()[0]

            symbols_defined0 = set()
            symbols_defined1 = set()
            for k in edge0.data.assignments.keys():
                symbols_defined0.add(k)
            for k in edge1.data.assignments.keys():
                symbols_defined1.add(k)

            if symbols_defined1 != symbols_defined0:
                return False

            symbols_defined = symbols_defined0

            # Demote branch-only symbols.
            for symbol_str in symbols_defined:
                demote_symbol_to_scalar(sdfg, symbol_str, dace.float64)

            edge0_0, edge0_1 = list(body0.all_edges(*(list(body0.bfs_nodes()))[0:2]))
            edge1_0, edge1_1 = list(body1.all_edges(*(list(body1.bfs_nodes()))[0:2]))
            assert edge0_0.data.assignments == dict()
            assert edge1_1.data.assignments == dict()
            assert edge0_1.data.assignments == dict()
            assert edge1_0.data.assignments == dict()

            # Copy each body and reconnect sinks before fusing.
            body0.reset_cfg_list()
            body1.reset_cfg_list()

            for body in [body0, body1]:
                assignment_state, other_state = list(body.bfs_nodes())[1:3]
                assert isinstance(assignment_state, SDFGState) and isinstance(other_state, SDFGState)
                node_map = cutil.copy_state_contents(assignment_state, other_state)

                sink_nodes = {n for n in assignment_state.nodes() if assignment_state.out_degree(n) == 0}

                for sink_node in sink_nodes:
                    assert isinstance(sink_node, dace.nodes.AccessNode)
                    sink_data = sink_node.data
                    sink_node_in_other_state = node_map[sink_node]

                    source_nodes = {
                        n
                        for n in other_state.nodes()
                        if isinstance(n, dace.nodes.AccessNode) and n.data == sink_data and n not in node_map.values()
                    }

                    for source_node in source_nodes:
                        if source_node == sink_node_in_other_state:
                            continue
                        out_edges = other_state.out_edges(source_node)
                        for out_edge in out_edges:
                            other_state.remove_edge(out_edge)
                            other_state.add_edge(
                                sink_node_in_other_state,
                                out_edge.src_conn,
                                out_edge.dst,
                                out_edge.dst_conn,
                                copy.deepcopy(out_edge.data),
                            )

                        other_state.remove_node(source_node)

                # Drop the empty assignment states and re-home the body as start block.
                body.remove_node(body.start_block)
                body.remove_node(other_state)
                body.remove_node(assignment_state)
                body.add_node(other_state, is_start_block=True)

            FuseStates().apply_pass(self.conditional.sdfg, {})
            applied = True
        return applied

    def try_clean(self, graph: ControlFlowRegion, sdfg: SDFG, lift_multi_state: bool = False):
        assert graph == self.conditional.parent_graph
        assert sdfg == self.conditional.parent_graph.sdfg

        applied = False
        applied |= self.move_interstate_assignments_from_empty_start_states_to_front_of_conditional(
            graph, self.conditional
        )
        sdfg.validate()

        # Cleanup patterns require top-level tasklets only.
        if not all(self.only_top_level_tasklets(body) for cond, body in self.conditional.branches):
            return False

        applied |= self.demote_branch_only_symbols_appering_on_both_branches_to_scalars_and_try_fuse(graph, sdfg)
        sdfg.validate()

        applied |= self.demote_branch_only_symbols_appearing_only_a_single_branch_to_scalars_and_try_fuse(graph, sdfg)
        sdfg.validate()

        if lift_multi_state:
            applied |= self.duplicate_condition_across_all_top_level_nodes_if_line_graph_and_empty_interstate_edges(
                graph
            )
            sdfg.validate()

        return applied

    processed_tasklets: set[dace.nodes.Tasklet] = set()

    def make_division_tasklets_safe_for_unconditional_execution(
        self,
        state: dace.SDFGState,
        precision: typeclass,
    ):

        tasklets = {n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet) and n not in self.processed_tasklets}
        self.processed_tasklets = self.processed_tasklets.union(tasklets)

        def _add_eps(expr_str: str, eps: str):
            eps_node = ast.Name(id=eps, ctx=ast.Load())

            tree = ast.parse(expr_str, mode="exec")
            tree = DivEps(
                eps_node=eps_node, tasklet_code_str=expr_str, mode=self.eps_operator_type_for_log_and_div
            ).visit(tree)
            return ast.unparse(tree).strip()

        # Smallest positive normal for the target precision guards division/NaN/inf
        # while staying close enough to zero not to perturb quotients like machine epsilon.
        if precision == dace.float32:
            eps = numpy.finfo(numpy.float32).tiny
        else:
            # fp64 default for all non-float32 precisions.
            eps = numpy.finfo(numpy.float64).tiny
        # repr gives an IEEE roundtrip-exact Python literal.
        eps_literal = repr(float(eps))

        has_division = False
        for tasklet in tasklets:
            tasklet_code_str = tasklet.code.as_string
            if tasklet.code.language != dace.dtypes.Language.Python:
                continue
            e = eps_literal
            new_code = _add_eps(tasklet_code_str, e)
            if new_code != tasklet.code.as_string:
                tasklet_code_str = CodeBlock(new_code)
                tasklet.code = tasklet_code_str
                has_division = True

        return has_division

    def get_free_syms_outside_calls(self, expr, sdfg_symbols):
        all_syms = expr.free_symbols

        # Exclude symbols used only as Subscript array-access indices.
        index_syms = set()
        for node in sympy.preorder_traversal(expr):
            if isinstance(node, dace.symbolic.Subscript):
                for arg in node.args[1:]:
                    index_syms |= arg.free_symbols

        outside_syms = all_syms - index_syms
        return {str(s).strip() for s in outside_syms if str(s) in sdfg_symbols}

    def writes_racing_across_iterations(self) -> OrderedSet[str]:
        """Containers written by only some branches and elsewhere in the body at overlapping symbolic subsets.

        Subsets are compared after substituting invariant interstate assignments; constant-only
        differences and scalar writes stay private to an iteration.
        """
        body_graph = self.conditional.parent_graph
        values: dict[str, list[str]] = {}
        for edge in body_graph.edges():
            for name, value in edge.data.assignments.items():
                values.setdefault(name, []).append(value)
        # Symbols assigned conflicting values remain symbolic so subsets compare unequal.
        assigned = {name: pystr_to_symbolic(found[0]) for name, found in values.items() if len(set(found)) == 1}

        def written(state: SDFGState) -> list[tuple[str, subsets.Subset]]:
            result = []
            for name, found in state._read_and_write_sets()[1].items():
                for subset in found:
                    subset = copy.deepcopy(subset)
                    subset.replace(assigned)
                    result.append((name, subset))
            return result

        branch_writes: list[dict[str, list[subsets.Subset]]] = []
        for _, body in self.conditional.branches:
            writes: dict[str, list[subsets.Subset]] = {}
            for state in body.states():
                for name, subset in written(state):
                    writes.setdefault(name, []).append(subset)
            branch_writes.append(writes)
        everywhere = (
            OrderedSet(name for name in branch_writes[0] if all(name in writes for writes in branch_writes[1:]))
            if len(branch_writes) > 1
            else OrderedSet()
        )
        arrays = self.conditional.sdfg.arrays
        partial = {
            name: found
            for writes in branch_writes
            for name, found in writes.items()
            if name not in everywhere and not isinstance(arrays[name], dace.data.Scalar)
        }
        if not partial:
            return OrderedSet()
        inside = OrderedSet(state for _, body in self.conditional.branches for state in body.states())
        return OrderedSet(
            name
            for state in body_graph.states()
            if state not in inside
            for name, subset in written(state)
            if name in partial and any(differs_in_symbolic_dimension(subset, mine) for mine in partial[name])
        )

    def condition_has_map_param(self):
        root_sdfg = self.conditional.sdfg if self.parent_nsdfg_state is None else self.parent_nsdfg_state.sdfg

        all_parent_maps_and_loops = get_parent_map_and_loop_scopes(
            root_sdfg=root_sdfg, node=self.conditional, parent_state=None
        )

        all_params = set()
        for map_or_loop in all_parent_maps_and_loops:
            if isinstance(map_or_loop, dace.nodes.MapEntry):
                all_params = all_params.union(map_or_loop.map.params)
            else:
                assert isinstance(map_or_loop, LoopRegion)
                all_params.add(map_or_loop.loop_variable)

        graph = self.conditional.parent_graph

        non_none_conds = [cond for cond, _ in self.conditional.branches if cond is not None]
        assert len(non_none_conds) == 1
        cond = non_none_conds.pop()
        cond_code_str = cond.as_string
        cond_code_symexpr = pystr_to_symbolic(cond_code_str, simplify=False)
        # Ignore symbols appearing only as array indices or calls; include scoped iterators.
        known_symbols = OrderedSet(self.conditional.sdfg.symbols) | all_params
        free_syms = self.get_free_syms_outside_calls(cond_code_symexpr, known_symbols)

        nodes_to_check = {self.conditional}
        while nodes_to_check:
            node_to_check = nodes_to_check.pop()
            ies = set(graph.in_edges(node_to_check))
            for ie in ies:
                for k, v in ie.data.assignments.items():
                    if k in free_syms:
                        # Relational assignment values stay symbolic.
                        expr = pystr_to_symbolic(v, simplify=False)
                        free_syms = free_syms.union(self.get_free_syms_outside_calls(expr, known_symbols))
            nodes_to_check = nodes_to_check.union({ie.src for ie in ies})

        # A guard over a symbol indexing an arm protects that access per iteration.
        indices = {
            str(sym)
            for _, body in self.conditional.branches
            for state in body.states()
            for e in state.edges()
            if e.data.subset is not None
            for sym in e.data.subset.free_symbols
        }
        return not free_syms.isdisjoint(all_params | indices)

    _index = 0

    def apply(self, graph: ControlFlowRegion, sdfg: SDFG) -> set[str]:
        # Supports one or two branches; copy state contents into one fused state,
        # combining joint writes with the condition.
        assert graph == self.conditional.parent_graph
        cond_var, cond_assignment = self.extract_condition_var_and_assignment(graph)
        orig_cond_var = cond_var
        added_scalar_names: set[str] = set()

        if len(self.conditional.branches) == 2:
            tup0 = self.conditional.branches[0]
            tup1 = self.conditional.branches[1]
            body0 = tup0[1]
            body1 = tup1[1]

            state0 = body0.nodes()[0]
            assert isinstance(state0, SDFGState)
            state1 = body1.nodes()[0]
            assert isinstance(state1, SDFGState)

            # Disjoint branches split into sequential single-branch guards.
            first_if, second_if = self.sequentialize_if_else_branch_if_disjoint_subsets(graph)

            if first_if is not None and second_if is not None:
                t1 = BranchElimination()
                t1.conditional = first_if
                if sdfg.parent_nsdfg_node is not None:
                    t1.parent_nsdfg_state = self.parent_nsdfg_state
                t1.try_demote_and_fuse = self.try_demote_and_fuse
                # Disjoint split branches may reuse data; apply permissively.
                assert t1.can_be_applied(graph=graph, expr_index=0, sdfg=sdfg, permissive=True)
                added_scalar_names = added_scalar_names.union(t1.apply(graph=graph, sdfg=sdfg))

                t2 = BranchElimination()
                t2.conditional = second_if
                if sdfg.parent_nsdfg_node is not None:
                    t2.parent_nsdfg_state = self.parent_nsdfg_state
                t2.try_demote_and_fuse = self.try_demote_and_fuse
                # Disjoint split branches may reuse data; apply permissively.
                assert t2.can_be_applied(graph=graph, expr_index=0, sdfg=sdfg, permissive=True)
                added_scalar_names = added_scalar_names.union(t2.apply(graph=graph, sdfg=sdfg))
                return added_scalar_names

        cond_prep_state = graph.add_state_before(
            self.conditional,
            f"cond_prep_for_fused_{self.conditional}",
            is_start_block=graph.in_degree(self.conditional) == 0,
        )
        cond_var_as_float_name = self._move_interstate_assignment_to_state(
            cond_prep_state, cond_assignment, cond_var, self.parent_nsdfg_state, cond_prep_state.sdfg.parent_nsdfg_node
        )
        added_scalar_names.add(cond_var_as_float_name)

        if len(self.conditional.branches) == 2:
            tup0 = self.conditional.branches[0]
            tup1 = self.conditional.branches[1]
            body0 = tup0[1]
            body1 = tup1[1]

            state0 = body0.nodes()[0]
            assert isinstance(state0, SDFGState)
            state1 = body1.nodes()[0]
            assert isinstance(state1, SDFGState)

            if self._is_disjoint_subset(state0, state1):
                raise Exception("The case shoudl have been handled by branch split")

            new_state = dace.SDFGState(f"fused_{state0.label}_and_{state1.label}")
            state0_to_new_state_node_map = cutil.copy_state_contents(state0, new_state)
            state1_to_new_state_node_map = cutil.copy_state_contents(state1, new_state)

            # Joint write container names to combine.
            read_sets0, write_sets0 = state0.read_and_write_sets()
            read_sets0, write_sets1 = state1.read_and_write_sets()

            joint_writes = write_sets0.intersection(write_sets1)

            # Ignored writes are not combined.
            ignored_writes0 = self.collect_ignored_writes(state0)
            ignored_writes1 = self.collect_ignored_writes(state1)
            ignored_writes = ignored_writes0.union(ignored_writes1)
            joint_writes = joint_writes.difference(ignored_writes)

            graph.add_node(new_state)
            for ie in graph.in_edges(self.conditional):
                graph.add_edge(ie.src, new_state, copy.deepcopy(ie.data))
            for oe in graph.out_edges(self.conditional):
                graph.add_edge(new_state, oe.dst, copy.deepcopy(oe.data))

            for write in joint_writes:
                state0_write_accesses = self.collect_write_accesses(state0, write)
                state1_write_accesses = self.collect_write_accesses(state1, write)

                state0_write_accesses_in_new_state = {state0_to_new_state_node_map[n] for n in state0_write_accesses}
                state1_write_accesses_in_new_state = {state1_to_new_state_node_map[n] for n in state1_write_accesses}

                # Two-branch fusion requires one write AccessNode per side; multi-write
                # branches would need sequentialization.
                assert len(state0_write_accesses_in_new_state) == 1, f"len({state0_write_accesses_in_new_state}) != 1"
                assert len(state1_write_accesses_in_new_state) == 1, f"len({state1_write_accesses_in_new_state}) != 1"
                assert len(state0_write_accesses) == 1

                state0_write_access = state0_write_accesses.pop()
                state0_in_new_state_write_access = state0_write_accesses_in_new_state.pop()
                assert isinstance(state0_in_new_state_write_access, dace.nodes.AccessNode)
                state1_in_new_state_write_access = state1_write_accesses_in_new_state.pop()
                assert isinstance(state1_in_new_state_write_access, dace.nodes.AccessNode)

                combine_tasklet, tmp1_access, tmp2_access, float_cond_access, new_scalar_names = (
                    self.add_conditional_write_combination(
                        new_state=new_state,
                        state0_in_new_state_write_access=state0_in_new_state_write_access,
                        state1_in_new_state_write_access=state1_in_new_state_write_access,
                        cond_var_as_float_name=cond_var_as_float_name,
                        write_name=write,
                        index=0,
                    )
                )
                added_scalar_names = added_scalar_names.union(new_scalar_names)

                new_state.remove_node(state1_in_new_state_write_access)
                float_type = new_state.sdfg.arrays[float_cond_access.data].dtype

                self.make_division_tasklets_safe_for_unconditional_execution(new_state, float_type)

                removed_scalar_names = self.try_simplify_combine_tasklet(new_state, combine_tasklet)
                added_scalar_names = added_scalar_names.difference(removed_scalar_names)
        else:
            assert len(self.conditional.branches) == 1
            tup0 = self.conditional.branches[0]
            body0 = tup0[1]

            state0 = body0.nodes()[0]
            assert isinstance(state0, SDFGState)
            state1 = SDFGState("tmp_branch", sdfg=state0.sdfg)

            new_state = dace.SDFGState(f"fused_{state0.label}_and_{state1.label}")
            state0_to_new_state_node_map = cutil.copy_state_contents(state0, new_state)

            read_sets0, write_sets0 = state0.read_and_write_sets()
            joint_writes = write_sets0.difference(self.collect_ignored_writes(state0))

            # Include ignored writes that are reused across the branch.
            _, reused_but_ignored = self.ignored_accesses_are_reused({state0})
            joint_writes = joint_writes.union(reused_but_ignored)

            new_joint_writes = copy.deepcopy(joint_writes)
            new_reads = dict()
            for write in joint_writes:
                state0_write_accesses = self.collect_write_accesses(state0, write)
                state0_write_accesses_in_new_state = {state0_to_new_state_node_map[n] for n in state0_write_accesses}

                for state0_write_access in state0_write_accesses:
                    ies = state0.in_edges(state0_write_access)
                    assert len(ies) >= 1
                    ie = ies[0]
                    if ie.data.data is not None:
                        # Resolve the written side subset.
                        if ie.data.data == write:
                            subset_to_use = as_range(ie.data.subset)
                        else:
                            assert ie.data.other_subset is not None
                            subset_to_use = as_range(ie.data.other_subset)
                        an1, tasklet, an2 = self._generate_identity_write(state1, write, subset_to_use)
                        an1.setzero = True
                        an2.setzero = True

                        new_reads[state0_write_access] = (write, ie.data, (an1, tasklet, an2))

            # Copy the identity writes into the fused state.
            state1_to_new_state_node_map = cutil.copy_state_contents(state1, new_state)
            read_sets0, write_sets1 = state1.read_and_write_sets()
            joint_writes = new_joint_writes

            # Non-transient joint writes need an input connector on the parent.
            if new_reads:
                if graph.sdfg.parent_nsdfg_node is not None:
                    parent_nsdfg_node = graph.sdfg.parent_nsdfg_node
                    parent_nsdfg_state = self.parent_nsdfg_state
                    for i, (new_read_name, new_read_memlet, nodes) in enumerate(new_reads.values()):
                        assert new_read_name in graph.sdfg.arrays
                        new_read_is_transient = graph.sdfg.arrays[new_read_name].transient
                        if new_read_is_transient:
                            continue
                        if new_read_name not in parent_nsdfg_node.in_connectors:
                            write_edges = set(
                                parent_nsdfg_state.out_edges_by_connector(parent_nsdfg_node, new_read_name)
                            )
                            assert len(write_edges) == 1, f"{write_edges} of new_read: {new_read_name}"
                            write_edge = write_edges.pop()
                            assert write_edge.data.data is not None
                            write_subset = as_range(write_edge.data.subset)
                            use_exact_subset = write_subset.num_elements_exact() == 1
                            cutil.insert_non_transient_data_through_parent_scopes(
                                non_transient_data={write_edge.data.data},
                                nsdfg_node=parent_nsdfg_node,
                                parent_graph=parent_nsdfg_state,
                                parent_sdfg=parent_nsdfg_state.sdfg,
                                add_to_output_too=False,
                                add_with_exact_subset=use_exact_subset,
                                exact_subset=copy.deepcopy(write_subset),
                                nsdfg_connector_name=new_read_name,
                            )

            graph.add_node(new_state)
            for ie in graph.in_edges(self.conditional):
                graph.add_edge(ie.src, new_state, copy.deepcopy(ie.data))
            for oe in graph.out_edges(self.conditional):
                graph.add_edge(new_state, oe.dst, copy.deepcopy(oe.data))
            for write in joint_writes:
                state0_write_accesses = self.collect_write_accesses(state0, write)

                # Combine each branch write with its copied identity write.
                for i, (state0_write_access) in enumerate(state0_write_accesses):
                    new_read_name, new_read_memlet, nodes = new_reads[state0_write_access]
                    state1_in_new_state_write_access = state1_to_new_state_node_map[nodes[-1]]
                    assert isinstance(state1_in_new_state_write_access, dace.nodes.AccessNode)
                    state0_in_new_state_write_access = state0_to_new_state_node_map[state0_write_access]
                    assert isinstance(state0_in_new_state_write_access, dace.nodes.AccessNode)
                    assert state0_in_new_state_write_access in new_state.nodes()
                    assert state1_in_new_state_write_access in new_state.nodes()

                    # Setzero avoids writing uninitialized values.
                    state1_in_new_state_write_access.setzero = True

                    combine_tasklet, tmp1_access, tmp2_access, float_cond_access, new_access_names = (
                        self.add_conditional_write_combination(
                            new_state=new_state,
                            state0_in_new_state_write_access=state0_in_new_state_write_access,
                            state1_in_new_state_write_access=state1_in_new_state_write_access,
                            cond_var_as_float_name=cond_var_as_float_name,
                            write_name=write,
                            index=i,
                        )
                    )
                    added_scalar_names = added_scalar_names.union(new_access_names)

                    # Chain from any previous write of the same element.
                    self._connect_rhs_identity_assignment_to_previous_read(
                        new_state=new_state,
                        rhs_access=tmp2_access,
                        data=state0_in_new_state_write_access.data,
                        combine_tasklet=combine_tasklet,
                        skip_set={tmp2_access},
                    )

                    new_state.remove_node(state1_in_new_state_write_access)
                    float_type = new_state.sdfg.arrays[float_cond_access.data].dtype

                    self.make_division_tasklets_safe_for_unconditional_execution(new_state, float_type)

                    removed_scalar_names = self.try_simplify_combine_tasklet(new_state, combine_tasklet)
                    added_scalar_names = added_scalar_names.difference(removed_scalar_names)

        # Drop unused conditional symbols.
        conditional_strs = {cond.as_string for cond, _ in self.conditional.branches if cond is not None}
        conditional_symbols: set[str] = set()
        graph.remove_node(self.conditional)

        for cond_str in conditional_strs:
            conditional_symbols = conditional_symbols.union({str(s) for s in pystr_to_symbolic(cond_str).free_symbols})
        conditional_symbols.add(orig_cond_var)

        if self.parent_nsdfg_state is not None:
            self.parent_nsdfg_state.sdfg.validate()
        else:
            self.conditional.sdfg.validate()
        # Conditional symbols may also name arrays.
        for sym_name in conditional_symbols:
            if not self._symbol_appears_as_read(graph.sdfg, sym_name):
                remove_symbol_assignments(graph.sdfg, sym_name)
                if sym_name in graph.sdfg.symbols:
                    graph.sdfg.remove_symbol(sym_name)
                    if graph.sdfg.parent_nsdfg_node is not None:
                        if sym_name in graph.sdfg.parent_nsdfg_node.symbol_mapping:
                            del graph.sdfg.parent_nsdfg_node.symbol_mapping[sym_name]

        if self.parent_nsdfg_state is not None:
            self.parent_nsdfg_state.sdfg.validate()
        else:
            self.conditional.sdfg.validate()

        added_scalars, removed_scalars = self._try_fuse(graph, new_state, cond_prep_state)
        added_scalar_names = added_scalar_names.union(added_scalars)
        added_scalar_names = added_scalar_names.difference(removed_scalars)

        graph.sdfg.reset_cfg_list()
        sdutil.set_nested_sdfg_parent_references(graph.sdfg)

        if self.parent_nsdfg_state is not None:
            self.parent_nsdfg_state.sdfg.validate()
        else:
            self.conditional.sdfg.validate()

        # Optionally demote the condition symbol to a scalar and force-fuse the
        # assignment state with the fused state.
        if self.try_demote_and_fuse is True:
            if graph.start_block != new_state:
                src_nodes = {e.src for e in graph.in_edges(new_state)}
                if len(src_nodes) > 0:
                    src_edges = set(graph.in_edges(new_state))
                    assert len(src_nodes) == 1
                    assert len(src_edges) == 1
                    src_edge = src_edges.pop()
                    # Demote only symbols unused in codegen-time sites (subsets, ranges,
                    # shapes, loop bounds); demoting those would leave dangling indices.
                    required = self._symbols_required_as_symbols(graph.sdfg, src_edge.data.assignments.keys())
                    demotable = {k for k in src_edge.data.assignments if k not in required}
                    for k in demotable:
                        demote_symbol_to_scalar(graph.sdfg, k)
                    for k in demotable:
                        # demote_symbol_to_scalar may already have removed the assignment.
                        src_edge.data.assignments.pop(k, None)
                        assert k not in graph.sdfg.symbols
                    RemoveUnusedSymbols().apply_pass(graph.sdfg, {})

                    EmptyStateElimination().apply_pass(graph.sdfg, {})
                    src_nodes = {e.src for e in graph.in_edges(new_state)}
                    src_edges = set(graph.in_edges(new_state))
                    graph.sdfg.validate()
                    if len(src_nodes) > 0:
                        assert len(src_edges) == 1
                        assert len(src_nodes) == 1
                        src_node = src_nodes.pop()
                        src_edge = src_edges.pop()
                        if src_edge.data.assignments == dict():
                            if not isinstance(src_node, ConditionalBlock):
                                self._force_fuse(src_node, new_state)

                                EmptyStateElimination().apply_pass(graph.sdfg, {})

                    graph.sdfg.validate()
                    # Keep the demoted scalar from being promoted back to a symbol.
                    graph.sdfg.simplify(skip={"ScalarToSymbolPromotion"})

        return added_scalar_names

    def _force_fuse(self, state1: dace.SDFGState, state2: dace.SDFGState):
        state1_sink_nodes = {n for n in state1.data_nodes() if state1.out_degree(n) == 0}
        state1_sink_data = {n.data for n in state1.data_nodes() if state1.out_degree(n) == 0}
        state2_src_nodes = {n for n in state2.data_nodes() if state2.in_degree(n) == 0}

        g = state1.parent_graph
        assert g == state2.parent_graph

        assert len({e for e in g.out_edges(state1) if e.dst == state2}) == 1
        assert {e for e in g.out_edges(state1) if e.dst == state2}.pop().data.assignments == dict()

        node_map: dict[dace.nodes.Node, dace.nodes.Node] = {}
        # Share one deepcopy memo so scope entry/exit keep one Map object.
        memo: dict[int, object] = {}
        for n in state2.nodes():
            if n in state2_src_nodes:
                src_access = n
                assert isinstance(src_access, dace.nodes.AccessNode)
                if src_access.data in state1_sink_data:
                    sink_nodes = {n2 for n2 in state1_sink_nodes if n2.data == src_access.data}
                    assert len(sink_nodes) == 1
                    node_map[n] = sink_nodes.pop()
                else:
                    src_copy = copy.deepcopy(n, memo)
                    state1.add_node(src_copy)
                    node_map[n] = src_copy
            else:
                cpnode = copy.deepcopy(n, memo)
                state1.add_node(cpnode)
                node_map[n] = cpnode

        for e in state2.edges():
            nsrc = node_map[e.src]
            ndst = node_map[e.dst]
            state1.add_edge(nsrc, e.src_conn, ndst, e.dst_conn, copy.deepcopy(e.data))
            if e.src_conn is not None and e.src_conn not in nsrc.out_connectors:
                nsrc.add_out_connector(e.src_conn)
            if e.dst_conn is not None and e.dst_conn not in ndst.in_connectors:
                ndst.add_in_connector(e.dst_conn)

        oes = g.out_edges(state2)
        g.remove_node(state2)
        for oe in oes:
            g.add_edge(state1, oe.dst, copy.deepcopy(oe.data))

        if g.start_block == state1:
            oes = g.out_edges(state1)
            g.remove_node(state1)
            g.add_node(state1, is_start_block=True)
            for oe in oes:
                g.add_edge(state1, oe.dst, copy.deepcopy(oe.data))

    def find_previous_write(
        self, state: dace.SDFGState, sink: dace.nodes.Node, data: str, skip_set: set[dace.nodes.Node]
    ):
        nodes_to_check = {ie.src for ie in state.in_edges(sink) if ie.src not in skip_set}
        while nodes_to_check:
            node_to_check = nodes_to_check.pop()
            if isinstance(node_to_check, dace.nodes.AccessNode) and node_to_check.data == data:
                return node_to_check
            nodes_to_check = nodes_to_check.union(
                {ie.src for ie in state.in_edges(node_to_check) if ie.src not in skip_set}
            )
        return None

    def _connect_rhs_identity_assignment_to_previous_read(
        self,
        new_state: dace.SDFGState,
        rhs_access: dace.nodes.AccessNode,
        data: str,
        combine_tasklet: dace.nodes.Tasklet,
        skip_set: set[dace.nodes.Node],
    ):
        identity_rhs_access = self.find_previous_write(new_state, rhs_access, data, set())
        assert identity_rhs_access is not None
        previous_write = self.find_previous_write(
            new_state, combine_tasklet, data, skip_set.union({identity_rhs_access, rhs_access})
        )

        if previous_write is not None:
            assert identity_rhs_access != previous_write

            # Rewire the consumer directly from the previous write.
            assert len(new_state.out_edges(identity_rhs_access)) == 1
            oe = new_state.out_edges(identity_rhs_access)[0]
            new_state.remove_edge(oe)
            assert oe.src_conn is None
            new_state.add_edge(previous_write, oe.src_conn, oe.dst, oe.dst_conn, copy.deepcopy(oe.data))
            if new_state.degree(oe.src) == 0:
                new_state.remove_node(oe.src)
