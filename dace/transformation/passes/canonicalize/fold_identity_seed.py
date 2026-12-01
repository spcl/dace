# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Fold a reduction's seed into the ``Reduce`` when the seed is the operator's identity.

``s = 0; for j: s += a[i, j]`` lifts to ``s = 0`` followed by ``Reduce(Sum, identity=None)`` of ``a[i, :]`` into ``s``:
the reduction folds the value ``s`` holds. When that value is the identity of the operator (0 for a sum, 1 for a
product), ``Reduce(Sum, identity=0)`` computes the same and needs no seed. The seed write goes, and with it the
ordering edge state fusion adds from the seed to the reduction's input, which keeps a map body that holds it from
inlining.
"""

import ast
from typing import Any

from dace import SDFG, dtypes, properties
from dace.frontend.operations import detect_reduction_type
from dace.libraries.standard.nodes.reduce import Reduce
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation


def constant_store(tasklet: nodes.Tasklet) -> float | None:
    """The number a ``o = <constant>`` Python tasklet stores, or ``None``."""
    if tasklet.language != dtypes.Language.Python:
        return None
    try:
        body = ast.parse(tasklet.code.as_string.strip()).body
    except SyntaxError:
        return None
    if len(body) != 1 or not isinstance(body[0], ast.Assign):
        return None
    try:
        value = ast.literal_eval(body[0].value)
    except ValueError:
        return None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def fold_seed(sdfg: SDFG, state: SDFGState, reduce: Reduce) -> bool:
    """Drop the identity seed of ``reduce`` and give the reduction that identity; whether it did."""
    outs = state.out_edges(reduce)
    if len(outs) != 1 or not isinstance(outs[0].dst, nodes.AccessNode) or outs[0].data.wcr is not None:
        return False
    target = outs[0].dst
    identity = dtypes.reduction_identity(sdfg.arrays[target.data].dtype, detect_reduction_type(reduce.wcr))
    if identity is None:
        return False
    written = outs[0].data.get_dst_subset(outs[0], state)
    scope = state.scope_dict()
    for seed in state.data_nodes():
        if seed is target or seed.data != target.data or state.in_degree(seed) != 1:
            continue
        edge = state.in_edges(seed)[0]
        tasklet = edge.src
        if not isinstance(tasklet, nodes.Tasklet) or state.in_degree(tasklet) != 0 or state.out_degree(tasklet) != 1:
            continue
        if scope[tasklet] is not scope[reduce] or str(edge.data.get_dst_subset(edge, state)) != str(written):
            continue
        value = constant_store(tasklet)
        if value is None or value != float(identity):
            continue
        # The seed only orders the reduction: no data edge reads it
        if any(not e.data.is_empty() for e in state.out_edges(seed)):
            continue
        reduce.identity = identity
        state.remove_node(seed)
        state.remove_node(tasklet)
        return True
    return False


@properties.make_properties
@transformation.explicit_cf_compatible
class FoldIdentitySeedIntoReduce(ppl.Pass):
    """Give a ``Reduce`` seeded with its operator's identity that identity and drop the seed (module docstring)."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Nodes | ppl.Modifies.States))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many seeds folded, or ``None`` when none did."""
        folded = 0
        for sd in sdfg.all_sdfgs_recursive():
            for state in sd.states():
                for reduce in [n for n in state.nodes() if isinstance(n, Reduce) and n.identity is None]:
                    folded += fold_seed(sd, state, reduce)
        return folded or None
