# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Verification of schedule trees that the frontend creates.
"""

from collections.abc import Iterator
from collections.abc import Set as AbstractSet

from dace import symbolic
from dace.frontend.python.nextgen.common import TreeVerificationError
from dace.frontend.python.nextgen.lowering.emitter import FRONTEND_LEGAL_NODES
from dace.memlet import Memlet
from dace.sdfg.analysis.schedule_tree import treenodes as tn

#: Names that generated code defines in every program
BUILTIN_NAMES = frozenset({"True", "False", "None", "NULL", "nullptr", "math", "dace", "numpy", "np", "__state"})


def verify_tree(root: tn.ScheduleTreeRoot, external_names: AbstractSet[str] = frozenset()) -> None:
    """
    Checks that a schedule tree follows the output contract of the frontend:

    - all nodes have a type that the frontend may emit, and the right parent;
    - memlets, copies, calls and callbacks refer to containers of the tree;
    - every name in a condition, loop, map range, memlet subset or tasklet is defined;
    - memlet subsets and map ranges only name symbols, and no containers;
    - callbacks have a reason.

    :param root: The tree to check.
    :param external_names: Other names that code in the tree may use.
    :raises TreeVerificationError: If the tree does not follow the contract. This is a bug in the frontend, rather than
                                   an error in the program.
    """
    problems: list[str] = []
    names = BUILTIN_NAMES | external_names | root.symbols.keys() | root.constants.keys() | root.callback_mapping.keys()
    tree_nodes = list(root.preorder_traversal())
    for node in tree_nodes:
        names |= _defined_names(node)

    for node in tree_nodes:
        where = type(node).__name__
        if node is not root and type(node) not in FRONTEND_LEGAL_NODES:
            problems.append(f"{where}: the frontend may not emit nodes of this type")
        if isinstance(node, tn.ScheduleTreeScope):
            problems.extend(
                f"{type(child).__name__}: inconsistent parent" for child in node.children if child.parent is not node
            )
        if isinstance(node, tn.PythonCodeNode) and not node.reason:
            problems.append(f"{where}: no reason for the callback")
        problems.extend(
            f'{where}: "{name}" is not a container'
            for name in _accessed_containers(node)
            if name not in root.containers
        )
        problems.extend(
            f'{where}: the position "{position}" names the container "{name}", which is not a symbol'
            for position, used in _positions(node)
            for name in sorted(used & root.containers.keys() - names)
        )
        problems.extend(
            f'{where}: "{name}" is not defined'
            for name in sorted(_used_names(node) - names)
            if name not in root.containers
        )

    if problems:
        raise TreeVerificationError(
            "The Python frontend created an invalid schedule tree. This is a bug, please report it:\n"
            + "\n".join(problems)
        )


def _memlets(node: tn.ScheduleTreeNode) -> Iterator[Memlet]:
    for memlet in (*node.own_input_memlets, *node.own_output_memlets):
        if memlet is not None and not memlet.is_empty():
            yield memlet


def _positions(node: tn.ScheduleTreeNode) -> Iterator[tuple[str, set[str]]]:
    """
    The subsets of the memlets and the range of the map of a node, with the names that they use. An element that is read
    in an index (``A[col[j]]``) is a function in the symbolic expression, so that functions count as well.
    """
    subsets = [subset for memlet in _memlets(node) for subset in (memlet.subset, memlet.other_subset)]
    if isinstance(node, tn.MapScope):
        subsets.append(node.node.map.range)
    for subset in subsets:
        if subset is not None:
            dimensions = subset.ndrange()
            used = set().union(*(symbolic.free_symbols_and_functions(bound) for dim in dimensions for bound in dim))
            yield str(subset), used


def _accessed_containers(node: tn.ScheduleTreeNode) -> list[str]:
    """The names of the containers that a node (without its children) reads and writes."""
    if isinstance(node, tn.SDFGCallNode):  # Arguments can also be expressions
        return node.return_targets
    if isinstance(node, tn.AllocNode):
        return [node.target]
    if isinstance(node, tn.ContainerAccessNode):
        return node.read_containers + node.written_containers
    result = [memlet.data for memlet in _memlets(node)]
    if isinstance(node, (tn.CopyNode, tn.ViewNode, tn.RefSetNode)):
        result.append(node.target)
    return result


def _defined_names(node: tn.ScheduleTreeNode) -> set[str]:
    """The names of the symbols that a node defines."""
    if isinstance(node, (tn.AssignNode, tn.DynScopeCopyNode)):
        return {node.assigned_name}
    if isinstance(node, tn.LoopScope) and node.loop.loop_variable:
        return {node.loop.loop_variable}
    if isinstance(node, tn.MapScope):
        return set(node.node.map.params)
    if isinstance(node, tn.ConsumeScope):
        return {node.node.consume.pe_index}
    return set()


def _used_names(node: tn.ScheduleTreeNode) -> set[str]:
    """The names that the expressions of a node (without its children) use."""
    result: set[str] = set()
    for code in node.own_code_blocks:
        result |= code.get_free_symbols()
    for memlet in _memlets(node):
        result |= memlet.free_symbols
    if isinstance(node, tn.TaskletNode):
        result |= node.node.free_symbols - node.in_memlets.keys() - node.out_memlets.keys()
    elif isinstance(node, tn.MapScope):
        result |= {str(symbol) for symbol in node.node.map.range.free_symbols}
    return result
