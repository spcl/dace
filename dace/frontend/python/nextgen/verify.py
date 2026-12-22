# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Structural verification of frontend-produced schedule trees.

Runs after lowering and checks the frontend-legal output contract:

- every node type belongs to the closed frontend-legal set (in particular, no
  ``StatementNode`` survives),
- every memlet references a registered container,
- parent links are consistent,
- callback nodes reference registered containers and carry a reason.
"""

from dace.frontend.python.nextgen.common import TreeVerificationError
from dace.frontend.python.nextgen.lowering.emitter import FRONTEND_LEGAL_NODES
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def verify_tree(root: tn.ScheduleTreeRoot) -> None:
    """
    Verify the frontend output contract of a schedule tree.

    :raises TreeVerificationError: On any violation. Violations indicate
        frontend bugs, not user errors.
    """
    problems: list[str] = []

    def _known_container(name: str) -> bool:
        # The repository is a NestedDict: dotted structure-member paths
        # (``tracers.data``) resolve through the registered base Structure.
        return name in root.containers

    def _check_memlet(memlet, where: str) -> None:
        if memlet is None:
            return
        if not _known_container(memlet.data):
            problems.append(f'{where}: memlet references unknown container "{memlet.data}"')

    def _walk(scope: tn.ScheduleTreeScope) -> None:
        for child in scope.children:
            if child.parent is not scope:
                problems.append(f"{type(child).__name__}: inconsistent parent link")
            if type(child) not in FRONTEND_LEGAL_NODES:
                problems.append(f"Illegal node type in frontend output: {type(child).__name__}")
            where = type(child).__name__
            if isinstance(child, tn.TaskletNode):
                for memlet in list(child.in_memlets.values()) + list(child.out_memlets.values()):
                    _check_memlet(memlet, where)
            elif isinstance(child, tn.CopyNode):
                _check_memlet(child.memlet, where)
                if not _known_container(child.target):
                    problems.append(f'{where}: copy target "{child.target}" is not a registered container')
            elif isinstance(child, (tn.ViewNode, tn.RefSetNode)):
                _check_memlet(child.memlet, where)
                if not _known_container(child.target):
                    problems.append(f'{where}: target "{child.target}" is not a registered container')
            elif isinstance(child, tn.DynScopeCopyNode):
                # The target of a dynamic map-range copy is a symbol (fed
                # into a map's range), not a data container.
                _check_memlet(child.memlet, where)
                if child.target not in root.symbols:
                    problems.append(f'{where}: target "{child.target}" is not a registered symbol')
            elif isinstance(child, tn.PythonCallbackNode):
                if not child.reason:
                    problems.append(f"{where}: callback node without a reason")
                problems.extend(
                    f'{where}: callback references unknown name "{name}"'
                    for name in (*child.input_names, *child.output_names)
                    if name not in root.containers and name not in root.symbols
                )
            elif isinstance(child, tn.ReplacementCallNode):
                if not child.qualname:
                    problems.append(f"{where}: replacement call without a qualified name")
                problems.extend(
                    f'{where}: target "{name}" is not a registered container'
                    for name in child.targets
                    if not _known_container(name)
                )
                problems.extend(
                    f'{where}: replacement call references unknown container "{name}"'
                    for name in child.data_arguments
                    if not _known_container(name)
                )
                if (
                    child.receiver is not None
                    and child.receiver_object is None
                    and child.receiver not in child.data_arguments
                ):
                    # An OBJECT receiver names a closure object rather than a
                    # container, so it is deliberately absent from the data
                    # arguments (see ``ReplacementCallNode.receiver_object``).
                    problems.append(
                        f'{where}: replacement receiver "{child.receiver}" is not a registered data argument'
                    )
            elif isinstance(child, tn.ReturnNode):
                problems.extend(
                    f'{where}: return references unknown container "{name}"'
                    for name in child.values
                    if name not in root.containers
                )
            if isinstance(child, tn.ScheduleTreeScope):
                _walk(child)

    _walk(root)
    if problems:
        raise TreeVerificationError("Schedule tree verification failed (frontend bug):\n" + "\n".join(problems))
