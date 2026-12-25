# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only query helpers used by the vectorization pipeline."""

import dace
from dace.transformation.passes.vectorization.utils.subsets import an_side_subset


def collect_element_write_subsets(state: dace.SDFGState) -> dict[str, dace.subsets.Range] | None:
    """Return ``{arr_name: subset}`` for every element-wise write in ``state``.

    Reads the written region on the AccessNode's own side; ``None`` if any
    in-edge to an AccessNode is not element-wise.

    :param state: State to inspect.
    :returns: Mapping of array name to its element-wise write subset, or ``None``.
    """
    out: dict[str, dace.subsets.Range] = {}
    for n in state.nodes():
        if not isinstance(n, dace.nodes.AccessNode):
            continue
        for e in state.in_edges(n):
            if e.data.data is None:
                continue
            try:
                written = an_side_subset(e, n, state.sdfg, state)
                if written.num_elements_exact() != 1:
                    return None
            except Exception:
                return None
            out[n.data] = written
    return out
