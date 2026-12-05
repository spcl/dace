# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A reduction combined with the element it updates by its own operator folds onto that element.

``r = Reduce(op, A); X[s] = op(X[s], r)`` becomes ``Reduce(op, A)`` into ``X[s]`` without an identity, which starts
the fold from the value ``X[s]`` holds (:meth:`Reduce.folds_onto_output`): ICON velocity's
``max_vcfl_dyn = MAX(max_vcfl_dyn, MAXVAL(vcflmax))``. No scalar and no one-element combine stay behind.

The rewrite keeps every value: the Reduce's identity is its operator's, ``r`` is a transient scalar only the combine
reads, and the state touches ``X`` only through the combine's read and write.
"""

import ast
import copy
from typing import Any

from dace import SDFG, dtypes
from dace.frontend.operations import detect_reduction_type
from dace.libraries.standard.nodes.reduce import Reduce
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.canonicalize.forward_map_sum_to_element import tasklet_assignment
from dace.transformation.transformation import explicit_cf_compatible

#: The tasklet spelling of each operator a combine may use.
CALLS = {dtypes.ReductionType.Max: "max", dtypes.ReductionType.Min: "min"}
OPERATORS = {dtypes.ReductionType.Sum: ast.Add, dtypes.ReductionType.Product: ast.Mult}


def combines(tasklet: nodes.Tasklet, operator: dtypes.ReductionType) -> bool:
    """Whether ``tasklet`` is ``out = op(a, b)`` over its two input connectors."""
    value = tasklet_assignment(tasklet)
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == CALLS.get(operator):
        operands = value.args
    elif isinstance(value, ast.BinOp) and OPERATORS.get(operator) is type(value.op):
        operands = [value.left, value.right]
    else:
        return False
    names = {o.id for o in operands if isinstance(o, ast.Name)}
    return len(operands) == 2 and len(names) == 2 and names == set(tasklet.in_connectors)


def fold(sdfg: SDFG, state: SDFGState, reduce: Reduce) -> bool:
    """Fold the combine after ``reduce`` into it; whether it did."""
    outs = state.out_edges(reduce)
    if len(outs) != 1 or not isinstance(outs[0].dst, nodes.AccessNode) or outs[0].data.wcr is not None:
        return False
    result = outs[0].dst
    desc = sdfg.arrays[result.data]
    operator = detect_reduction_type(reduce.wcr)
    if not desc.transient or desc.total_size != 1 or state.in_degree(result) != 1 or state.out_degree(result) != 1:
        return False
    identity = dtypes.reduction_identity(desc.dtype, operator)
    if identity is None or reduce.identity is None or float(reduce.identity) != float(identity):
        return False
    combine = state.out_edges(result)[0].dst
    if not isinstance(combine, nodes.Tasklet) or not combines(combine, operator) or state.out_degree(combine) != 1:
        return False
    read = next(e for e in state.in_edges(combine) if e.src is not result)
    write = state.out_edges(combine)[0]
    if not isinstance(read.src, nodes.AccessNode) or not isinstance(write.dst, nodes.AccessNode):
        return False
    target = write.dst.data
    element = write.data.get_dst_subset(write, state)
    if read.src.data != target or sdfg.arrays[target].dtype != desc.dtype or element.num_elements() != 1:
        return False
    if str(read.data.get_src_subset(read, state)) != str(element) or state.in_degree(write.dst) != 1:
        return False
    if any(n.data == target and n not in (read.src, write.dst) for n in state.data_nodes()):
        return False
    if any(s is not state and n.data == result.data for s in sdfg.states() for n in s.data_nodes()):
        return False

    state.add_edge(reduce, outs[0].src_conn, write.dst, None, Memlet(data=target, subset=copy.deepcopy(element)))
    state.remove_nodes_from([result, combine])
    if state.degree(read.src) == 0:
        state.remove_node(read.src)
    else:  # whatever the state did to the element before, the fold starts from
        state.add_nedge(read.src, reduce, Memlet())
    reduce.identity = None
    sdfg.remove_data(result.data, validate=False)
    return True


class FoldCombineIntoReduce(ppl.Pass):
    """Fold ``X[s] = op(X[s], Reduce(op, A))`` into a Reduce onto ``X[s]`` (module docstring)."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.Nodes

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        folded = 0
        for sd in sdfg.all_sdfgs_recursive():
            for state in sd.states():
                for reduce in [n for n in state.nodes() if isinstance(n, Reduce)]:
                    folded += fold(sd, state, reduce)
        return folded or None


explicit_cf_compatible(FoldCombineIntoReduce)
