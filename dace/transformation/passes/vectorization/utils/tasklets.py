# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tasklet creation and classification helpers."""

import dace
from dace import dtypes, symbolic
from dace.codegen.common import sym2cpp
from dace.libraries import tileops
from dace.memlet import Memlet

#: Label prefix minted by materialise_lane_id_index_tile; tile-candidate gates stay transparent to it.
LANE_ID_MATERIALISER_PREFIX = "lane_id_mat_"


def is_python_tasklet(node: "dace.nodes.Tasklet") -> bool:
    """True if the tasklet body is a Python expression."""
    return node.language == dace.dtypes.Language.Python


def stripped_tasklet_body(node: "dace.nodes.Tasklet") -> str:
    """Tasklet code stripped of whitespace and trailing semicolons."""
    return node.code.as_string.strip().rstrip(";").strip()


def is_vectorizable_tasklet(state: "dace.SDFGState", node: "dace.nodes.Tasklet") -> bool:
    """True if the vectorizer may rewrite the tasklet into lanes (Python + in a map scope)."""
    if state.entry_node(node) is None:
        return False
    return is_python_tasklet(node)


def materialise_lane_id_index_tile(
    inner_state: "dace.SDFGState",
    expr: str,
    iter_vars: tuple[str, ...],
    widths: tuple[int, ...],
    name_hint: str = "_sym_tile",
    dtype: "dace.typeclass" = dace.int64,
) -> "dace.nodes.AccessNode":
    """Mint a per-lane index tile evaluating ``expr`` at ``(iter_var + lane)`` per dim."""
    sdfg = inner_state.sdfg
    widths = tuple(int(w) for w in widths)
    # Substitute each tile iter-var ``v -> (v + __l<k>)`` INSIDE the (possibly non-affine)
    # expression, then render to C++ via ``sym2cpp`` so ``**`` becomes multiplication, ``py_mod``
    # stays ``py_mod`` etc. -- a raw string keeps Python ``**`` which is invalid C++.
    parsed = symbolic.pystr_to_symbolic(expr)
    subs = {symbolic.symbol(v): symbolic.symbol(v) + symbolic.symbol(f"__l{k}") for k, v in enumerate(iter_vars)}
    body_expr = sym2cpp(parsed.subs(subs))
    # int64 by default (the never-narrow index rule): a gather that consumes the tile must not see a narrowed offset.
    arr_name = sdfg.add_array(
        name_hint,
        shape=widths,
        dtype=dtype,
        transient=True,
        storage=dtypes.StorageType.Register,
        find_new_name=True,
    )[0]
    producer = tileops.TileIota(name=f"{LANE_ID_MATERIALISER_PREFIX}{arr_name}", widths=widths, expr=body_expr)
    inner_state.add_node(producer)
    out_an = inner_state.add_access(arr_name)
    out_subset = ", ".join(f"0:{w}" for w in widths)
    inner_state.add_edge(producer, "_dst", out_an, None, Memlet(f"{arr_name}[{out_subset}]"))
    return out_an
