# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``RenameReservedNames``: gives a container, symbol or iterator that is a C++ keyword another name."""

import ast

from dace import SDFG, dtypes
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.sdfg.validation import InvalidSDFGError
from dace.transformation import pass_pipeline as ppl
from dace.transformation.interstate.multistate_inline import scope_bindings
from dace.transformation.passes.readable_names import function_namespace
from dace.transformation.passes.unique_names import (
    fresh_name,
    rename_connector,
    rename_scope_params,
    rename_strings,
    rename_tasklet,
    sdfg_names,
)
from dace.transformation.transformation import explicit_cf_compatible


def binds_reserved(node: nodes.Node) -> bool:
    """Whether a scope parameter, a tasklet connector or a name a Python tasklet assigns is reserved."""
    reserved = dtypes.CXX_RESERVED_NAMES
    if isinstance(node, nodes.EntryNode):
        return not reserved.isdisjoint(scope_bindings(node))
    if not isinstance(node, nodes.Tasklet):
        return False
    if not (reserved.isdisjoint(node.in_connectors) and reserved.isdisjoint(node.out_connectors)):
        return True
    return node.language is dtypes.Language.Python and any(
        isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store) and name.id in reserved
        for statement in node.code.code
        for name in ast.walk(statement)
    )


def rename_body(sdfg: SDFG) -> int:
    """Rename the reserved names that the states of ``sdfg`` bind. A state without one stays as it is."""
    renamed = 0
    for state in sdfg.states():
        if any(binds_reserved(node) for node in state.nodes()):
            taken = set(function_namespace(sdfg)) | dtypes.CXX_RESERVED_NAMES
            renamed += rename_scope_params(state, taken)
            scope = state.scope_dict()
            for tasklet in [node for node in state.nodes() if isinstance(node, nodes.Tasklet) and binds_reserved(node)]:
                renamed += rename_tasklet(state, scope, tasklet, taken)
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                renamed += rename_nested(state, node)
    return renamed


def rename_nested(state: SDFGState, node: nodes.NestedSDFG) -> int:
    """Rename the reserved names of a nested SDFG, with the connectors and symbol mapping that bind them."""
    repl = reserved_names(node.sdfg)
    rename_containers(node.sdfg, repl)
    for old, new in repl.items():
        rename_connector(state, node, old, new)
        if old in node.symbol_mapping:
            node.symbol_mapping[new] = node.symbol_mapping.pop(old)
    return len(repl) + rename_body(node.sdfg)


def rename_containers(sdfg: SDFG, repl: dict[str, str]) -> None:
    if repl:
        sdfg.replace_dict(repl)
        rename_strings(sdfg, repl, nested=False)


def reserved_names(sdfg: SDFG) -> dict[str, str]:
    """A new name for each reserved name that ``sdfg`` binds for its whole body, which nothing in ``sdfg`` uses."""
    reserved = sorted(sdfg_names(sdfg) & dtypes.CXX_RESERVED_NAMES)
    if not reserved:
        return {}
    taken = set(function_namespace(sdfg)) | dtypes.CXX_RESERVED_NAMES
    return {name: fresh_name(name, taken) for name in reserved}


@explicit_cf_compatible
class RenameReservedNames(ppl.Pass):
    """Rename what the generated C++ code could not declare, such as an array named ``new``. An SDFG without such a name
    stays as it is. Program arguments, free symbols included, are never renamed, since callers pass them by name: one
    with such a name is an error."""

    CATEGORY: str = "Cleanup"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Symbols | ppl.Modifies.Descriptors | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _) -> int | None:
        """:returns: The number of renamed names, or ``None`` if there is none."""
        repl = reserved_names(sdfg)
        arguments = sorted(repl.keys() & sdfg.arglist().keys()) if repl else []
        if arguments:
            raise InvalidSDFGError(
                f"The program arguments {arguments} have the names of C++ keywords. Rename them", sdfg, None
            )
        rename_containers(sdfg, repl)
        return len(repl) + rename_body(sdfg) or None
