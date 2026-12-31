"""The run-time slice checks and LoopToMap for SpMV. Run with PYTHONPATH=<repo>.
Since ruling 32: without the checks, which is the default, the outer loop becomes a map. With frontend.runtime_slice_checks,
a mode to find errors, the loop contains a check and stays a loop."""

import warnings

import numpy as np

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate import LoopToMap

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
            loops_before = sum(1 for n in sdfg.all_control_flow_regions() if isinstance(n, LoopRegion))
            applied = sdfg.apply_transformations_repeated(LoopToMap)
            loops_after = sum(1 for n in sdfg.all_control_flow_regions() if isinstance(n, LoopRegion))
    print(
        "runtime_slice_checks=%s: loops before %d, LoopToMap applied %d times, loops after %d"
        % (checks, loops_before, applied, loops_after)
    )
