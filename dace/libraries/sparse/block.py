# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""In-kernel CSR products by ONE thread block (CSR-scalar): output elements strided over the lanes, each a row's dot
product with the dense operand, so no lane waits on another until the closing barrier."""

from typing import Any

from dace import SDFG, SDFGState, dtypes, nodes
from dace.codegen.common import sym2cpp
from dace.libraries.blas.blas_helpers import connector_sdfg
from dace.libraries.standard.block_reduce import BLOCK_COLLECTIVE_THREADS, add_lane_tasklet
from dace.libraries.standard.helper import free_parameters


def scalar_text(value: Any, dtype: dtypes.typeclass) -> str:
    """``value`` (``alpha`` or ``beta``) as a C++ value of ``dtype``."""
    if isinstance(value, complex):
        return f"{dtype.ctype}({value.real}, {value.imag})"
    return f"{dtype.ctype}({sym2cpp(value)})"


def csr_block_code(node: nodes.LibraryNode, sdfg: SDFG, transposed: bool | None) -> str:
    """``_c = alpha * A @ _b + beta * C`` over the connector arrays of ``sdfg``; ``transposed`` is ``None`` for a
    vector ``_b`` (CSRMV), else whether ``_b`` is read transposed (CSRMM)."""
    rows, cols, vals, b, c = (sdfg.arrays[n] for n in ("_a_rows", "_a_cols", "_a_vals", "_b", "_c"))
    r, j, k, t = free_parameters(["__r", "__j", "__k", "__t"], [*sdfg.arrays.values(), node])
    width = "1" if transposed is None else sym2cpp(c.shape[1])

    def at(desc, *indices: str) -> str:
        return " + ".join(f"({index}) * ({sym2cpp(stride)})" for index, stride in zip(indices, desc.strides))

    column = f"(long long)__a_cols[{j} * {sym2cpp(cols.strides[0])}]"
    if transposed is None:
        dense = at(b, column)
    else:
        dense = at(b, k, column) if transposed else at(b, column, k)
    out = at(c, r) if transposed is None else at(c, r, k)
    ctype = c.dtype.ctype
    beta = ""
    if "_cin" in node.in_connectors:
        cin = sdfg.arrays["_cin"]
        initial = at(cin, r) if transposed is None else at(cin, r, k)
        beta = f" + {scalar_text(node.beta, c.dtype)} * __cin[{initial}]"
    elif node.beta != 0:
        beta = f" + {scalar_text(node.beta, c.dtype)} * __c[{out}]"
    row = sym2cpp(rows.strides[0])
    return f"""
const long long __csr_m = {sym2cpp(rows.shape[0] - 1)}, __csr_n = {width};
for (long long {t} = threadIdx.x; {t} < __csr_m * __csr_n; {t} += {BLOCK_COLLECTIVE_THREADS}) {{
    const long long {r} = {t} / __csr_n, {k} = {t} % __csr_n;
    (void){k};
    {ctype} __acc = {ctype}(0);
    for (long long {j} = __a_rows[{r} * {row}]; {j} < __a_rows[({r} + 1) * {row}]; ++{j})
        __acc += __a_vals[{j} * {sym2cpp(vals.strides[0])}] * __b[{dense}];
    __c[{out}] = {scalar_text(node.alpha, c.dtype)} * __acc{beta};
}}
__syncthreads();
"""


def csr_block_sdfg(node: nodes.LibraryNode, state: SDFGState, sdfg: SDFG, transposed: bool | None) -> SDFG:
    """A ``GPU_ThreadBlock`` lane map around the CSR product of :func:`csr_block_code`."""
    nsdfg = connector_sdfg(node, state, sdfg)
    code = csr_block_code(node, nsdfg, transposed)
    add_lane_tasklet(nsdfg, node.label, code, {f"_{name}": name for name in node.in_connectors}, {"__c": "_c"})
    return nsdfg
