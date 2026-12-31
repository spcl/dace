# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Normalize a masked-write bare-if tasklet to the ``IT`` function form.

The frontend lowers ``A[mask] = value`` to a bare ``if __in_cond: __out = value``,
which no op detector matches. Rewrite to ``__out = IT(__in_cond, value)``: a
write-only ternary lowered to a masked ``TileScatter``. ``IT`` is first-class
(``cppunparse`` renders it as a guarded statement), so scalar tails lower too.

An element the body reads after the guarded write has no store to mask. Its write becomes the blend
``__out = ITE(__in_cond, value, <old value>)`` instead, which writes every lane.
"""

import ast
import copy
from typing import Any

import dace
from dace import graphlib as nx
from dace.codegen.cppunparse import CONDITIONAL_WRITE_FUNC
from dace.optionals import required
from dace.sdfg import SDFG, SDFGState
from dace.sdfg import nodes as nd
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.nodes import CodeBlock

# The name is owned by the unparser that gives it meaning, so the producer here and the C++
# lowering can never drift apart.
from dace.sdfg.tasklet_utils import single_assignment
from dace.transformation import pass_pipeline as ppl
from dace.utils import find_new_name


def guarded_assignment(tasklet: nd.Tasklet) -> ast.If | None:
    """The body of ``tasklet`` if it is one bare ``if`` of plain assignments that writes an output, else None."""
    if tasklet.code.language != dace.dtypes.Language.Python:
        return None
    try:
        body = ast.parse(tasklet.code.as_string).body
    except (SyntaxError, ValueError):
        return None
    if len(body) != 1 or not isinstance(body[0], ast.If) or body[0].orelse:
        return None
    targets = [s.targets[0] for s in body[0].body if isinstance(s, ast.Assign) and len(s.targets) == 1]
    names = [target.id for target in targets if isinstance(target, ast.Name)]
    if len(names) != len(body[0].body) or not set(names) & set(tasklet.out_connectors):
        return None
    return body[0]


def unguarded_code(tasklet: nd.Tasklet, guarded: ast.If, olds: dict[str, str]) -> CodeBlock:
    """``guarded`` without its ``if``: an output becomes ``out = IT(cond, value)``, or ``out = ITE(cond, value, old)``
    if ``olds`` names the connector with its old value."""
    condition = ast.unparse(guarded.test)
    lines: list[str] = []
    for statement in guarded.body:
        target, value = statement.targets[0].id, ast.unparse(statement.value)
        if target in olds:
            value = f"ITE({condition}, {value}, {olds[target]})"
        elif target in tasklet.out_connectors:
            # ``cond`` (e.g. ``__in_cond``) stays a live input via the call
            value = f"{CONDITIONAL_WRITE_FUNC}({condition}, {value})"
        # An intermediate local is computed unconditionally, defined for every lane
        lines.append(f"{target} = {value}")
    return CodeBlock("\n".join(lines), language=dace.dtypes.Language.Python)


def read_later(state: SDFGState, write: MultiConnectorEdge) -> bool:
    """Whether the scope of ``write`` reads the access node it writes."""
    return isinstance(write.dst, nd.AccessNode) and any(
        not edge.data.is_empty() for edge in state.out_edges(write.dst) if not isinstance(edge.dst, nd.MapExit)
    )


def old_value(state: SDFGState, write: MultiConnectorEdge) -> MultiConnectorEdge | None:
    """An edge that carries the value the element of ``write`` has before it, None if the scope has no such edge.

    It is a write of the same element into the last access node before ``write``, or without an earlier write in the
    scope, a read of the element out of the scope's entry."""
    scope = state.scope_dict()
    entry = scope[write.src]
    element = str(write.data.get_dst_subset(write, state))
    before = nx.ancestors(state.nx, write.src)
    written = [
        node
        for node in state.nodes()
        if isinstance(node, nd.AccessNode)
        and node.data == write.dst.data
        and node is not write.dst
        and scope[node] is entry
        and any(not edge.data.is_empty() for edge in state.in_edges(node))
    ]
    earlier = [node for node in written if node in before]
    if any(node not in before and not nx.has_path(state.nx, write.dst, node) for node in written):
        return None  # A write without an order to this one
    leaving = state.in_edges(state.exit_node(entry)) if entry is not None else []
    if any(
        not isinstance(edge.src, nd.AccessNode)
        and not edge.data.is_empty()
        and edge.data.data == write.dst.data
        and not nx.has_path(state.nx, write.dst, edge.src)
        for edge in leaving
    ):
        return None  # A write straight to the exit has no access node: no edge carries its value
    if earlier:
        last = [node for node in earlier if not any(nx.has_path(state.nx, node, o) for o in earlier if o is not node)]
        stores = [edge for edge in state.in_edges(last[0]) if not edge.data.is_empty()]
        if len(last) != 1 or len(stores) != 1 or stores[0].data.wcr is not None:
            return None
        if str(stores[0].data.get_dst_subset(stores[0], state)) != element:
            return None
        # A guarded write carries the value on every lane once it is a blend itself
        blends = isinstance(stores[0].src, nd.Tasklet) and guarded_assignment(stores[0].src) is not None
        if stores[0].data.dynamic and not (blends and old_value(state, stores[0]) is not None):
            return None
        return stores[0]
    if entry is None:
        return None
    reads = [e for e in state.out_edges(entry) if e.data.data == write.dst.data and str(e.data.subset) == element]
    return reads[0] if reads else None


def unblendable_write(state: SDFGState, tasklet: nd.Tasklet) -> str | None:
    """The container of a guarded write of ``tasklet`` that is read later while no edge carries its old value."""
    if guarded_assignment(tasklet) is None:
        return None
    for write in state.out_edges(tasklet):
        if not write.data.is_empty() and read_later(state, write) and old_value(state, write) is None:
            return write.dst.data
    return None


class NormalizeMaskedWriteTasklets(ppl.Pass):
    """Rewrite masked-write bare-if tasklets to ``out = IT(cond, value)``."""

    CATEGORY: str = "Vectorization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Tasklets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        count = 0
        for state in sdfg.states():
            # The last write first: its blend reads the write before it, which then has to be a blend as well
            for tasklet in reversed(list(nx.topological_sort(state.nx))):
                if not isinstance(tasklet, nd.Tasklet):
                    continue
                if tasklet.code.language != dace.dtypes.Language.Python:
                    continue
                if self._normalize(state, tasklet) or self._demote_self_blend(state, tasklet):
                    self._mark_conditional_writes_dynamic(state, tasklet)
                    count += 1
        for nested in sdfg.all_sdfgs_recursive():
            if nested is not sdfg:
                count += self._demote_cursor_indexed_self_blends(nested)
        return count or None

    def _demote_cursor_indexed_self_blends(self, sdfg: SDFG) -> int:
        """Demote the self-blends of a body nested before vectorization whose write lands on a slot a symbol assigned
        on an interstate edge names (the stream-compaction scatter).

        An iteration of such a body owns its slot only when its guard holds, so the blend's write-back of the old
        value, through a lane that did not take the guard, overwrites a slot another thread of the parallel map owns.
        """
        assigned = {name for edge in sdfg.all_interstate_edges() for name in edge.data.assignments}
        count = 0
        for state in sdfg.states():
            for tasklet in list(state.nodes()):
                if not isinstance(tasklet, nd.Tasklet) or tasklet.code.language != dace.dtypes.Language.Python:
                    continue
                parsed = self._parse_self_blend(tasklet)
                if parsed is None:
                    continue
                writes = [e.data for e in state.out_edges(tasklet) if e.src_conn == parsed[0]]
                if len(writes) != 1 or not assigned & set(required(writes[0].subset).free_symbols):
                    continue
                if self._demote_self_blend(state, tasklet):
                    self._mark_conditional_writes_dynamic(state, tasklet)
                    count += 1
        return count

    def _mark_conditional_writes_dynamic(self, state: SDFGState, tasklet: nd.Tasklet) -> None:
        # Mark every out-edge whose connector is written through ``IT`` as a DYNAMIC memlet.
        guarded = {
            node.targets[0].id
            for node in ast.walk(ast.parse(tasklet.code.as_string))
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == CONDITIONAL_WRITE_FUNC
        }
        for edge in state.out_edges(tasklet):
            if edge.src_conn in guarded and edge.data is not None:
                edge.data.dynamic = True

    def _demote_self_blend(self, state: SDFGState, tasklet: nd.Tasklet) -> bool:
        # Rewrite a SELF-BLEND ``out = ITE(cond, value, out)`` into the masked write ``out = IT(cond, value)``, dropping
        # the now-dead read of the destination.
        parsed = self._parse_self_blend(tasklet)
        if parsed is None:
            return False
        out_conn, else_conn, cond_src, value_src = parsed

        in_edges = [e for e in state.in_edges(tasklet) if e.dst_conn == else_conn]
        out_edges = [e for e in state.out_edges(tasklet) if e.src_conn == out_conn]
        if len(in_edges) != 1 or len(out_edges) != 1:
            return False
        read, write = in_edges[0].data, out_edges[0].data
        # Same element, or the demotion would drop a genuine read of OTHER data.
        if read.data != write.data or str(read.subset) != str(write.subset):
            return False
        # The else arm must read the value the body starts from. When an earlier write in this state
        # already updated the element, the blend is what carries that update: a masked store leaves
        # the unwritten lanes at the value in memory, which a tiled body has not stored yet.
        source = state.memlet_path(in_edges[0])[0].src
        if isinstance(source, nd.AccessNode) and any(not e.data.is_empty() for e in state.in_edges(source)):
            return False
        # A reader of the written element needs the old value on the lanes ``cond`` leaves unwritten.
        written = out_edges[0].dst
        if isinstance(written, nd.AccessNode) and any(
            not e.data.is_empty() for e in state.out_edges(written) if not isinstance(e.dst, nd.MapExit)
        ):
            return False

        tasklet.code = CodeBlock(
            f"{out_conn} = {CONDITIONAL_WRITE_FUNC}({cond_src}, {value_src})", language=dace.dtypes.Language.Python
        )
        # Drop the WHOLE read path, not just the tasklet's edge: the read enters through the
        # enclosing map's ``IN_``/``OUT_`` connector pair, and removing only the inner edge would
        # strand them (a dangling out-connector the validator rejects). It also drops the tasklet's
        # own ``else_conn`` in-connector, so no separate removal is needed.
        state.remove_memlet_path(in_edges[0], remove_orphans=True)
        # An inlined body reads through an access node inside the map; left without readers, its path is dead too
        # (and a dead end in the body hides the map from the tile-candidate gate).
        if isinstance(source, nd.AccessNode) and source in state.nodes() and state.out_degree(source) == 0:
            for edge in list(state.in_edges(source)):
                state.remove_memlet_path(edge, remove_orphans=True)
        return True

    def _parse_self_blend(self, tasklet: nd.Tasklet) -> tuple[str, str, str, str] | None:
        # Match a lone ``<out> = ITE(<cond>, <value>, <in_conn>)`` body.
        assign = single_assignment(tasklet.code.as_string)
        if assign is None:
            return None
        if len(assign.targets) != 1 or not isinstance(assign.targets[0], ast.Name):
            return None
        out_conn = assign.targets[0].id
        if out_conn not in tasklet.out_connectors:
            return None
        call = assign.value
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "ITE"):
            return None
        if len(call.args) != 3:
            return None
        cond, value, else_arm = call.args
        if not (isinstance(else_arm, ast.Name) and else_arm.id in tasklet.in_connectors):
            return None
        # A bare symbol condition stays a blend: ``TileITE`` inlines it as a predicate, while the
        # masked store ``IT`` lowers to needs a connector to gate on (CloudSC ``llfall_index_2_0``).
        if isinstance(cond, ast.Name) and cond.id not in tasklet.in_connectors:
            return None
        # The else connector must feed ONLY this arm; otherwise dropping it changes the other use.
        others = [
            n.id
            for n in ast.walk(ast.Module(body=[ast.Expr(cond), ast.Expr(value)], type_ignores=[]))
            if isinstance(n, ast.Name)
        ]
        if else_arm.id in others:
            return None
        return out_conn, else_arm.id, ast.unparse(cond), ast.unparse(value)

    def _normalize(self, state: SDFGState, tasklet: nd.Tasklet) -> bool:
        # Rewrite one masked-write bare-if tasklet's body in place.
        guarded = guarded_assignment(tasklet)
        # An accumulation keeps its ``if``: its code is generated as ``acc = acc <op> value``, where ``IT`` has no form
        if guarded is None or any(write.data.wcr is not None for write in state.out_edges(tasklet)):
            return False
        olds: dict[str, str] = {}
        for write in state.out_edges(tasklet):
            if write.data.is_empty() or not read_later(state, write):
                continue
            old = old_value(state, write)
            if old is None:
                continue
            connector = find_new_name(
                f"{write.src_conn}_old", tasklet.in_connectors.keys() | tasklet.out_connectors.keys()
            )
            tasklet.add_in_connector(connector)
            memlet = dace.Memlet(data=write.dst.data, subset=copy.deepcopy(write.data.get_dst_subset(write, state)))
            if isinstance(old.src, nd.EntryNode):
                state.add_edge(old.src, old.src_conn, tasklet, connector, memlet)
            else:
                state.add_edge(old.dst, None, tasklet, connector, memlet)
            olds[write.src_conn] = connector
            write.data.dynamic = False
        tasklet.code = unguarded_code(tasklet, guarded, olds)
        return True
