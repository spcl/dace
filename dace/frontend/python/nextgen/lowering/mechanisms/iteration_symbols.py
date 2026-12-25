# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Symbols of loop variables and map parameters in finished schedule trees.
"""

from dace import subsets, symbolic
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def unify_iteration_symbols(root: tn.ScheduleTreeRoot) -> None:
    """
    Makes all memlets and map ranges refer to loop variables and map parameters by symbols of the default type.

    The type of a symbol is part of its identity. Transformations create the symbol of a loop variable from its name,
    and would not find the typed symbols that the frontend infers types with, e.g., to detect that ``A[i]`` depends on
    the loop. The type of the variable itself is defined by ``root.symbols``.

    :param root: The schedule tree, which is modified in place.
    """
    nodes = list(root.preorder_traversal())
    names: set[str] = set()
    for node in nodes:
        if isinstance(node, tn.ForScope):
            names.add(node.loop.loop_variable)
        elif isinstance(node, tn.MapScope):
            names.update(node.node.map.params)
    symbols = {name: symbolic.symbol(name) for name in names}
    if not symbols:
        return

    for node in nodes:
        memlets = [*node.own_input_memlets, *node.own_output_memlets]
        used = [subset for memlet in memlets for subset in (memlet.subset, memlet.other_subset)]
        if isinstance(node, tn.MapScope):
            used.append(node.node.map.range)
        for memlet in memlets:
            memlet.volume = symbolic.replace_symbols(memlet.volume, symbols)
        for subset in used:
            if isinstance(subset, subsets.Range):
                subset.ranges = [
                    tuple(symbolic.replace_symbols(value, symbols) for value in dimension)
                    for dimension in subset.ranges
                ]
