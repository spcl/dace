# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Normalize a masked-write bare-if tasklet to the ``IT`` function form.

The frontend lowers ``A[mask] = value`` to a bare ``if __in_cond: __out = value``,
which no op detector matches. Rewrite to ``__out = IT(__in_cond, value)``: a
write-only ternary lowered to a masked ``TileScatter``. ``IT`` is first-class
(``cppunparse`` renders it as a guarded statement), so scalar tails lower too.
"""

import ast
from typing import Any

import dace
from dace.codegen.cppunparse import CONDITIONAL_WRITE_FUNC
from dace.optionals import required
from dace.sdfg import SDFG, SDFGState
from dace.sdfg import nodes as nd
from dace.sdfg.nodes import CodeBlock

# The name is owned by the unparser that gives it meaning, so the producer here and the C++
# lowering can never drift apart.
from dace.sdfg.tasklet_utils import single_assignment, tasklet_assignment
from dace.transformation import pass_pipeline as ppl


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
            for tasklet in list(state.nodes()):
                if not isinstance(tasklet, nd.Tasklet):
                    continue
                if tasklet.code.language != dace.dtypes.Language.Python:
                    continue
                if self._normalize(tasklet) or self._demote_self_blend(state, tasklet):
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

    def _normalize(self, tasklet: nd.Tasklet) -> bool:
        # Rewrite one masked-write bare-if tasklet's body in place.
        try:
            body = ast.parse(tasklet.code.as_string).body
        except (SyntaxError, ValueError):
            return False
        # Exactly one bare ``if`` with no else, whose body is straight-line assignments.
        if len(body) != 1 or not isinstance(body[0], ast.If) or body[0].orelse:
            return False
        ifnode = body[0]
        if not all(
            isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)
            for s in ifnode.body
        ):
            return False
        out_conns = set(tasklet.out_connectors)
        if not any(s.targets[0].id in out_conns for s in ifnode.body):
            return False

        cond_src = ast.unparse(ifnode.test)
        new_lines: list[str] = []
        for s in ifnode.body:
            lhs = s.targets[0].id
            rhs = ast.unparse(s.value)
            if lhs in out_conns:
                # First-class conditional write ``out = IT(cond, value)`` (see module docstring).
                # ``cond`` (e.g. ``__in_cond``) stays a live input via the call.
                new_lines.append("%s = %s(%s, %s)" % (lhs, CONDITIONAL_WRITE_FUNC, cond_src, rhs))
            else:  # intermediate local: compute unconditionally (defined for every lane)
                new_lines.append("%s = %s" % (lhs, rhs))
        tasklet.code = CodeBlock("\n".join(new_lines), language=dace.dtypes.Language.Python)
        return True


class IfExpToITE(ast.NodeTransformer):
    """Rewrite every ``ast.IfExp`` (``t if cond else e``) to an ``ITE(cond, t, e)`` call,
    innermost first, so a nested ternary composes into a nested ``ITE`` call."""

    def visit_IfExp(self, node: ast.IfExp) -> ast.Call:
        self.generic_visit(node)  # nested IfExp arms first -- ITE(c, ITE(...), ...) composes
        return ast.Call(func=ast.Name(id="ITE", ctx=ast.Load()), args=[node.test, node.body, node.orelse], keywords=[])


class NormalizeTernaryTasklets(ppl.Pass):
    """Rewrite a tasklet-body ternary to ``out = ITE(cond, t, e)``."""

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
            for tasklet in list(state.nodes()):
                if not isinstance(tasklet, nd.Tasklet):
                    continue
                if tasklet.code.language != dace.dtypes.Language.Python:
                    continue
                if self._normalize_ternary(tasklet):
                    count += 1
        return count or None

    def _normalize_ternary(self, tasklet: nd.Tasklet) -> bool:
        # Rewrite one tasklet's sole assignment in place if its RHS is a ternary.
        assign = tasklet_assignment(tasklet)
        if assign is None or not isinstance(assign.targets[0], ast.Name):
            return False
        if assign.targets[0].id not in tasklet.out_connectors:
            return False
        if not isinstance(assign.value, ast.IfExp):
            return False
        assign.value = IfExpToITE().visit(assign.value)
        tasklet.code = CodeBlock(ast.unparse(assign), language=dace.dtypes.Language.Python)
        return True
