# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Turns the ``__return`` containers into ordinary output buffers before code generation."""

from typing import Any

from dace import SDFG, properties
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.unique_names import rename_connector

#: The prefix of a return container: ``__return`` for one value, ``__return_<i>`` for a tuple (``parser.py``).
RETURN_PREFIX = "__return"


def is_return_name(name: str) -> bool:
    return name == RETURN_PREFIX or name.startswith(RETURN_PREFIX + "_")


def buffer_name(sdfg: SDFG, name: str) -> str:
    """``result`` for ``__return``, ``result_<i>`` for ``__return_<i>``, made unique in ``sdfg``."""
    return sdutil.find_new_name_avoiding_connectors(sdfg, "result" + name[len(RETURN_PREFIX) :])


@properties.make_properties
class ReturnsToOutputBuffers(ppl.Pass):
    """Renames every return container to a plain output buffer the caller passes in, as a C out-pointer.

    A nested SDFG's return container is only its out-connector, so it is always renamed. The outermost SDFG's are
    renamed when ``entry`` is set: ``CompiledSDFG`` reads the return values by their ``__return`` names from the
    generated SDFG, so only a standalone unit, whose caller binds parameters by position, drops them.
    """

    CATEGORY: str = "Helper"

    entry = properties.Property(
        dtype=bool,
        default=False,
        desc="Also rename the outermost SDFG's return containers, which then leave the entry signature's names.",
    )

    def __init__(self, entry: bool = False) -> None:
        super().__init__()
        self.entry = entry

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.AccessNodes | ppl.Modifies.Memlets | ppl.Modifies.NestedSDFGs

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: The number of return containers renamed, or ``None`` if none was."""
        renamed = 0
        # The entry first: the nested connectors it would otherwise dodge are still ``__return`` here
        if self.entry:
            returns = [name for name in sdfg.arrays if is_return_name(name)]
            sdfg.replace_dict({old: buffer_name(sdfg, old) for old in returns})
            renamed += len(returns)
        nested_sdfgs = [
            (node, state) for node, state in sdfg.all_nodes_recursive() if isinstance(node, nodes.NestedSDFG)
        ]
        for node, state in nested_sdfgs:
            for old in [name for name in node.sdfg.arrays if is_return_name(name)]:
                new = buffer_name(node.sdfg, old)
                node.sdfg.replace_dict({old: new})
                rename_connector(state, node, old, new)
                renamed += 1
        return renamed or None
