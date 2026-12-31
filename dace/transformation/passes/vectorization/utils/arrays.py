# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Array-descriptor mutation helpers (add or rebuild ``dace.data.Array`` descriptors on an SDFG)."""

import dace


def demote_connector_views(nsdfg_node: dace.nodes.NestedSDFG) -> int:
    """Demote ``View`` connector descriptors to plain arrays in place.

    A connector fed by a resolved parent memlet needs no viewing edge inside
    the body; a copied ``View`` without one fails validation.

    :param nsdfg_node: the NestedSDFG whose connectors are normalised in place.
    :returns: number of connector descriptors demoted.
    """
    body = nsdfg_node.sdfg
    demoted = 0
    for name in set(nsdfg_node.in_connectors) | set(nsdfg_node.out_connectors):
        desc = body.arrays.get(name)
        if isinstance(desc, (dace.data.ArrayView, dace.data.ContainerView)):
            body.arrays[name] = desc.as_array()
            demoted += 1
    return demoted
