# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Reports indices whose sign is only known at run time.

Negative indices count from the end of a dimension. The sign analysis (see
:meth:`~dace.frontend.python.nextgen.semantics.context.ProgramContext.is_nonnegative`) decides most indices during
parsing, and the others are converted by a conditional expression: ``pyindex`` in memlets, or ``i + N if i < 0 else i``
in generated code.
"""

import ast
import re
from collections.abc import Iterator

from dace import symbolic
from dace.frontend.python import astutils
from dace.frontend.python.nextgen.lowering.emitter import TreeEmitter
from dace.frontend.python.nextgen.lowering.registry import LoweringState
from dace.frontend.python.nextgen.semantics.indexing import index_slots
from dace.sdfg.analysis.schedule_tree import treenodes as tn

#: The number of indices that the warning names
_NAMED_INDICES = 5


def warn_about_runtime_indices(root: tn.ScheduleTreeRoot, filename: str, emitter: TreeEmitter) -> None:
    """
    Emits one performance warning for all indices of a program that are checked at run time.

    :param root: The complete tree of the program.
    :param filename: The file that defines the program.
    :param emitter: Receives the warning.
    """
    tree_nodes = list(root.preorder_traversal())
    indices = dict.fromkeys(index for node in tree_nodes for index in _runtime_indices(node))
    if not indices:
        return
    # Symbols that the frontend defines for scalars and array elements
    sources = {node.name: node.value.as_string for node in tree_nodes if isinstance(node, tn.AssignNode)}
    sources = {name: source for name, source in sources.items() if name.startswith("__")}
    examples = list(dict.fromkeys(_replace_names(index, sources) for _, index in indices))
    named = ", ".join(examples[:_NAMED_INDICES]) + (", ..." if len(examples) > _NAMED_INDICES else "")
    subject = "1 array index" if len(indices) == 1 else f"{len(indices)} array indices"
    emitter.warn(
        f'Performance warning: {subject} in program "{root.name}" checked for negative values at run time\n'
        f'  in File "{filename}"\n'
        f"  indices: {named}\n"
        "To avoid this, state that an index is not negative (assert i >= 0), use an unsigned type, or set the "
        "`frontend.runtime_negative_indices` configuration entry to False if the program has no negative indices."
    )


def warn_about_powers(state: LoweringState) -> None:
    """Emits a warning for each power that is not an integer because the program does not declare the sign of a symbol."""
    for (filename, line, code), name in state.context.powers_without_assumptions.items():
        state.emitter.warn(
            f'{filename}:{line}: The result of "{code}" is a floating-point number, because the symbol "{name}" has no '
            f'assumptions and may be negative. If it is not, declare it with dace.symbol("{name}", positive=True) or '
            "nonnegative=True to compute an integer."
        )


def _runtime_indices(node: tn.ScheduleTreeNode) -> Iterator[tuple[str, str]]:
    """
    Finds the checked indices of a node without its children.

    :return: Tuples of the accessed container with the dimension, and the index as a string.
    """
    for memlet in (*node.own_input_memlets, *node.own_output_memlets):
        for subset in (memlet.subset, memlet.other_subset) if memlet is not None else ():
            for dimension, components in enumerate(subset.ndrange() if subset is not None else ()):
                for component in components:
                    for index in symbolic.pystr_to_symbolic(component).atoms(symbolic.pyindex):
                        yield f"{memlet.data}.{dimension}", str(index.args[0])

    blocks, connectors = node.own_code_blocks, {}
    if isinstance(node, tn.TaskletNode):
        blocks = [node.node.code]
        connectors = {name: f"{memlet.data}[{memlet.subset}]" for name, memlet in node.in_memlets.items()}
    for block in blocks:
        for statement in block.code if isinstance(block.code, list) else ():
            for access in ast.walk(statement):
                if not isinstance(access, ast.Subscript):
                    continue
                container = connectors.get(astutils.rname(access.value), astutils.rname(access.value))
                for dimension, expression in enumerate(index_slots(access.slice)):
                    index = _checked_index(expression)
                    if index is not None:
                        yield f"{container}.{dimension}", _replace_names(astutils.unparse(index), connectors)


def _replace_names(expression: str, replacements: dict[str, str]) -> str:
    return re.sub(r"\w+", lambda name: replacements.get(name.group(), name.group()), expression)


def _checked_index(expression: ast.AST) -> ast.expr | None:
    """Returns ``i`` if an expression is ``i + N if i < 0 else i``."""
    if not isinstance(expression, ast.IfExp) or not isinstance(expression.test, ast.Compare):
        return None
    if not isinstance(expression.test.ops[0], ast.Lt) or not astutils.is_constant(expression.test.comparators[0]):
        return None
    index = ast.dump(expression.orelse)
    if ast.dump(expression.test.left) != index or not isinstance(expression.body, ast.BinOp):
        return None
    return expression.orelse if ast.dump(expression.body.left) == index else None
