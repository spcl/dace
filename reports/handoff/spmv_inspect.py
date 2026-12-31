import warnings

import numpy as np

import dace
from dace.sdfg.state import ConditionalBlock, LoopRegion

M, N, nnz = dace.symbol("M"), dace.symbol("N"), dace.symbol("nnz")


def spmv(A_row: dace.uint32[M + 1], A_col: dace.uint32[nnz], A_val: dace.float64[nnz], x: dace.float64[N]):
    y = np.empty(A_row.size - 1, A_val.dtype)
    for i in range(A_row.size - 1):
        cols = A_col[A_row[i] : A_row[i + 1]]
        vals = A_val[A_row[i] : A_row[i + 1]]
        y[i] = vals @ x[cols]
    return y


for checks in (False, True):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with dace.config.set_temporary("frontend", "runtime_slice_checks", value=checks):
            sdfg = dace.program(spmv).to_sdfg(simplify=True)
    loop = [n for n in sdfg.all_control_flow_regions() if isinstance(n, LoopRegion)][0]
    print(
        "checks",
        checks,
        "| loop body blocks:",
        [type(b).__name__ for b in loop.nodes()],
        "| conditionals:",
        sum(1 for b in loop.all_control_flow_blocks() if isinstance(b, ConditionalBlock)),
    )
    for st in [b for b in loop.all_control_flow_blocks() if isinstance(b, dace.SDFGState)]:
        for n in st.nodes():
            if isinstance(n, dace.nodes.Tasklet) and n.has_side_effects(sdfg):
                print(
                    "   side-effect tasklet",
                    n.label[:40],
                    "| in:",
                    sorted(n.in_connectors)[:6],
                    "| code:",
                    n.code.as_string.replace("\n", " ; ")[:260],
                )
