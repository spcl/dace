# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Resolve mixed-dtype binary tasklets by inserting explicit cast tasklets.

The tile pipeline locks one dtype per lib node. Promote operands to the NumPy
common dtype and cast the result back when the destination differs, so
``ConvertTaskletsToTileOps`` never sees a mixed-dtype op. Same treatment for
``ITE`` blends and ``IT`` masked writes.
"""

import ast
from collections.abc import Callable
from typing import Any

from ordered_set import OrderedSet

import dace
from dace import dtypes
from dace.memlet import Memlet
from dace.optionals import required
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import SDFGState
from dace.sdfg.tasklet_utils import single_assignment
from dace.transformation import pass_pipeline as ppl
from dace.transformation.helpers import CodeBlock

#: The two-operand calls that lower to a ``TileBinop``, so their operands share one dtype as an infix operator's do
CALL_BINOPS = ("min", "max", "py_mod", "c_mod", "fmod")
#: Comparison ops produce ``bool`` regardless of operand dtype -- unify the operands but
#: never cast the output (mirrors ``convert_tasklets_to_tile_ops._COMPARISON_BINOPS``).
_COMPARISON_AST: tuple[type[ast.cmpop], ...] = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)


def _cast_name(dtype: dtypes.typeclass) -> str:
    # Registered dtype-cast call name (``float64`` / ``int64`` / ...) for ``dtype``.
    return dtypes.TYPECLASS_TO_STRING[dtype].split("::")[-1]


def casts_to(expr: ast.expr, dtype: dtypes.typeclass) -> bool:
    """Whether ``expr`` is already a cast call to ``dtype``, spelled ``float16(..)`` or ``dace.float16(..)``."""
    if not (isinstance(expr, ast.Call) and len(expr.args) == 1 and not expr.keywords):
        return False
    func = expr.func
    name = func.id if isinstance(func, ast.Name) else None
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "dace":
        name = func.attr
    return name == _cast_name(dtype)


def ite_operands(tasklet: nodes.Tasklet) -> tuple[str, list[str], str | None] | None:
    """If ``tasklet`` is a ternary blend -- the Python ``_o = _t if _c else _e`` form or the
    ``_o = ITE(_c, _t, _e)`` call form ``SplitTasklets`` emits for a same-write-set if/else --
    return ``(out_conn, arm_conns, cond_conn)`` where ``arm_conns`` lists the arms that are
    in-connectors (a Symbol/literal arm has no edge, so nothing to cast) and ``cond_conn`` is the
    condition when it, too, is an in-connector. Else ``None``.
    """
    if len(tasklet.out_connectors) != 1:
        return None
    assign = single_assignment(tasklet.code.as_string)
    if assign is None:
        return None
    if len(assign.targets) != 1 or not isinstance(assign.targets[0], ast.Name):
        return None
    out_conn = assign.targets[0].id
    rhs = assign.value
    if isinstance(rhs, ast.IfExp):
        arms, cond = [rhs.body, rhs.orelse], rhs.test
    elif isinstance(rhs, ast.Call) and isinstance(rhs.func, ast.Name) and rhs.func.id == "ITE" and len(rhs.args) == 3:
        arms, cond = [rhs.args[1], rhs.args[2]], rhs.args[0]
    else:
        return None
    in_conns = OrderedSet(tasklet.in_connectors)
    arm_conns = [a.id for a in arms if isinstance(a, ast.Name) and a.id in in_conns]
    cond_conn = cond.id if isinstance(cond, ast.Name) and cond.id in in_conns else None
    return out_conn, arm_conns, cond_conn


def is_logical(tasklet: nodes.Tasklet) -> bool:
    # True when ``tasklet``'s body is ``_o = _a and _b`` / ``_o = _a or _b``.
    assign = single_assignment(tasklet.code.as_string)
    return assign is not None and isinstance(assign.value, ast.BoolOp)


def _ite_arm_slots(rhs: ast.expr) -> list[tuple[ast.expr, Callable[[ast.expr], None]]] | None:
    # The two ``(node, setter)`` pairs addressing an ITE ``rhs``'s then/else arm slots -- ``IfExp.body`` /
    # ``IfExp.orelse``, or ``Call.args[1]`` / ``Call.args[2]`` for the ``ITE(cond, t, e)`` form -- so a caller can read
    # the current arm node and, for a literal/Symbol one, replace it in place with a cast.
    if isinstance(rhs, ast.IfExp):

        def _set_body(n: ast.expr) -> None:
            rhs.body = n

        def _set_orelse(n: ast.expr) -> None:
            rhs.orelse = n

        return [(rhs.body, _set_body), (rhs.orelse, _set_orelse)]
    if isinstance(rhs, ast.Call) and isinstance(rhs.func, ast.Name) and rhs.func.id == "ITE" and len(rhs.args) == 3:

        def _set_t(n: ast.expr) -> None:
            rhs.args[1] = n

        def _set_e(n: ast.expr) -> None:
            rhs.args[2] = n

        return [(rhs.args[1], _set_t), (rhs.args[2], _set_e)]
    return None


def masked_write_operand(tasklet: nodes.Tasklet) -> tuple[str, str] | None:
    """If ``tasklet`` is the masked write ``_o = IT(_cond, _val)`` (the first-class conditional
    write ``NormalizeMaskedWriteTasklets`` emits), return ``(out_conn, val_conn)`` when ``_val``
    is an in-connector; else ``None`` (a constant value arm has no edge to cast).
    """
    if len(tasklet.out_connectors) != 1:
        return None
    assign = single_assignment(tasklet.code.as_string)
    if assign is None:
        return None
    if len(assign.targets) != 1 or not isinstance(assign.targets[0], ast.Name):
        return None
    out_conn = assign.targets[0].id
    rhs = assign.value
    if not (
        isinstance(rhs, ast.Call) and isinstance(rhs.func, ast.Name) and rhs.func.id == "IT" and len(rhs.args) == 2
    ):
        return None
    val = rhs.args[1]
    if not (isinstance(val, ast.Name) and val.id in tasklet.in_connectors):
        return None
    return out_conn, val.id


def binop_operands(tasklet: nodes.Tasklet) -> tuple[str, str, str, bool] | None:
    # If ``tasklet`` is a single ``_o = _a <op> _b`` (arithmetic, comparison or logical) whose two operands are input
    # connectors, return ``(out_conn, a_conn, b_conn, is_comparison)``; else ``None``.
    if len(tasklet.out_connectors) != 1 or len(tasklet.in_connectors) != 2:
        return None
    assign = single_assignment(tasklet.code.as_string)
    if assign is None:
        return None
    if len(assign.targets) != 1 or not isinstance(assign.targets[0], ast.Name):
        return None
    out_conn = assign.targets[0].id
    rhs = assign.value
    if isinstance(rhs, ast.BinOp):
        left, right, is_cmp = rhs.left, rhs.right, False
    elif isinstance(rhs, ast.Compare) and len(rhs.ops) == 1 and isinstance(rhs.ops[0], _COMPARISON_AST):
        left, right, is_cmp = rhs.left, rhs.comparators[0], True
    elif isinstance(rhs, ast.BoolOp) and len(rhs.values) == 2:
        # ``a and b`` / ``a or b``: a LOGICAL binop, whose operands AND output are bool by contract
        # (``ConvertTaskletsToTileOps`` asserts it of the ``&&`` / ``||`` TileBinop). Reported as an
        # arithmetic binop, not a comparison, so a destination that is not bool still gets its
        # store cast; what differs is that the common dtype is fixed at bool rather than promoted.
        left, right, is_cmp = rhs.values[0], rhs.values[1], False
    elif (
        isinstance(rhs, ast.Call)
        and isinstance(rhs.func, ast.Name)
        and rhs.func.id in CALL_BINOPS
        and len(rhs.args) == 2
    ):
        left, right, is_cmp = rhs.args[0], rhs.args[1], False
    else:
        return None
    if not (isinstance(left, ast.Name) and isinstance(right, ast.Name)):
        return None
    a_conn, b_conn = left.id, right.id
    in_conns = OrderedSet(tasklet.in_connectors)
    if a_conn not in in_conns or b_conn not in in_conns or a_conn == b_conn:
        return None
    return out_conn, a_conn, b_conn, is_cmp


class ResolveMixedDtypeBinops(ppl.Pass):
    """Insert cast tasklets so no ``TileBinop`` sees mixed-dtype operands (design 6.2)."""

    CATEGORY: str = "Vectorization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: dace.SDFG, _: dict[str, Any]) -> int | None:
        count = 0
        # Recurse into nested SDFGs: a map body is often a NestedSDFG (frontend ``loop_body`` /
        # ``NestInnermostMapBodyIntoNSDFG``), so the split arithmetic + comparison tasklets that
        # need dtype unifying live inside it -- the sibling ``SplitTasklets`` and
        # ``ConvertTaskletsToTileOps`` both recurse, so a top-level-only sweep here leaves a mixed
        # binop (``int32`` ``mid`` vs ``int64`` map-param compare) to trip the conversion guard.
        for nested in sdfg.all_sdfgs_recursive():
            for state in nested.states():
                for tasklet in list(state.nodes()):
                    if not isinstance(tasklet, nodes.Tasklet):
                        continue
                    if tasklet.code.language != dtypes.Language.Python:
                        continue
                    if self._resolve(state, tasklet):
                        count += 1
        return count or None

    def _resolve(self, state: SDFGState, tasklet: nodes.Tasklet) -> bool:
        detected = binop_operands(tasklet)
        if detected is not None:
            out_conn, a_conn, b_conn, is_cmp = detected
            sdfg = state.sdfg
            in_edges = {e.dst_conn: e for e in state.in_edges(tasklet) if e.data and e.data.data}
            out_edges = [e for e in state.out_edges(tasklet) if e.data and e.data.data]
            if a_conn not in in_edges or b_conn not in in_edges or len(out_edges) != 1:
                return False
            a_edge, b_edge, out_edge = in_edges[a_conn], in_edges[b_conn], out_edges[0]
            a_dt = required(sdfg.arrays[required(a_edge.data.data)]).dtype
            b_dt = required(sdfg.arrays[required(b_edge.data.data)]).dtype
            out_dt = required(sdfg.arrays[required(out_edge.data.data)]).dtype
            # A logical ``and`` / ``or`` is bool in and bool out, whatever its operands are: numpy
            # promotion answers ``int`` for CloudSC's ``ldcum and <cmp>`` -- a Fortran LOGICAL
            # arrives as an int array -- and the ``&&`` TileBinop rejects an int operand outright.
            promoted = dtypes.bool_ if is_logical(tasklet) else dtypes.result_type_of(a_dt, b_dt)

            need_a = a_dt != promoted
            need_b = b_dt != promoted
            # Comparison output is bool by definition; an arithmetic output needs a cast
            # whenever the destination dtype differs from the promoted compute type -- a
            # downcast (dest narrower) or a widening store (dest wider), both bit-exact with
            # the frontend's implicit assignment cast.
            need_out = (not is_cmp) and (out_dt != promoted)
            if not (need_a or need_b or need_out):
                return False

            if need_a:
                self.insert_cast_edge(state, tasklet, a_edge, a_conn, promoted, promoted, is_output=False)
            if need_b:
                self.insert_cast_edge(state, tasklet, b_edge, b_conn, promoted, promoted, is_output=False)
            if need_out:
                self.insert_cast_edge(state, tasklet, out_edge, out_conn, promoted, out_dt, is_output=True)
            return True
        if self.resolve_logical_operands(state, tasklet):
            return True
        if self.resolve_complex_scalar_binop(state, tasklet):
            return True
        if self.resolve_ite(state, tasklet):
            return True
        if self.resolve_masked_write(state, tasklet):
            return True
        return self._resolve_assign(state, tasklet)

    def resolve_complex_scalar_binop(self, state: SDFGState, tasklet: nodes.Tasklet) -> bool:
        """Cast the real operand of a complex operation with a literal or symbol (``1j * b``): the tile node
        computes in its output type, and no real operand reaches a complex one without a cast."""
        assign = single_assignment(tasklet.code.as_string)
        if assign is None or not isinstance(assign.value, ast.BinOp) or len(tasklet.in_connectors) != 1:
            return False
        sdfg = state.sdfg
        in_edges = [e for e in state.in_edges(tasklet) if e.data and e.data.data]
        out_edges = [e for e in state.out_edges(tasklet) if e.data and e.data.data]
        if len(in_edges) != 1 or len(out_edges) != 1:
            return False
        out_dt = required(sdfg.arrays[required(out_edges[0].data.data)]).dtype
        in_dt = required(sdfg.arrays[required(in_edges[0].data.data)]).dtype
        complex_types = (dtypes.complex64, dtypes.complex128)
        if out_dt not in complex_types or in_dt in complex_types:
            return False
        self.insert_cast_edge(state, tasklet, in_edges[0], in_edges[0].dst_conn, out_dt, out_dt, is_output=False)
        return True

    def resolve_logical_operands(self, state: SDFGState, tasklet: nodes.Tasklet) -> bool:
        """Cast every ``and``/``or`` operand to bool (bool in/bool out is the contract)."""
        if not is_logical(tasklet):
            return False
        sdfg = state.sdfg
        changed = False
        for edge in list(state.in_edges(tasklet)):
            if edge.dst_conn is None or edge.data is None or edge.data.data is None:
                continue
            if sdfg.arrays[edge.data.data].dtype != dtypes.bool_:
                self.insert_cast_edge(state, tasklet, edge, edge.dst_conn, dtypes.bool_, dtypes.bool_, is_output=False)
                changed = True
        # The result is bool by the same contract; a destination of another dtype takes the store
        # cast, which keeps the lib node's ``_c`` bool without changing what lands in memory.
        for edge in list(state.out_edges(tasklet)):
            if edge.src_conn is None or edge.data is None or edge.data.data is None:
                continue
            out_dt = sdfg.arrays[edge.data.data].dtype
            if out_dt != dtypes.bool_:
                self.insert_cast_edge(state, tasklet, edge, edge.src_conn, dtypes.bool_, out_dt, is_output=True)
                changed = True
        return changed

    def resolve_ite(self, state: SDFGState, tasklet: nodes.Tasklet) -> bool:
        """A same-write-set-if/else blend ``_o = ITE(_c, _t, _e)`` / ``_o = _t if _c else _e``
        lowers to a ``TileITE`` whose ``_t`` / ``_e`` / ``_o`` connectors must share ONE dtype
        (design 6.2, see ``dace.libraries.tileops.nodes.tile_ite``): the pure/ISA expansions
        cast a Symbol or broadcast-Scalar arm to the output dtype, but read a per-lane Tile arm
        RAW, with no cast. An arm whose source differs from the destination dtype must be cast
        here, before ``ConvertTaskletsToTileOps`` wires it straight into the lib node.

        A literal/Symbol arm is NOT touched
        here -- it is left for the pure/ISA expansion to cast inline, exactly as today. A
        tasklet that never reaches that conversion (the untiled remainder of a branched split
        stays a scalar ``ITE(...)`` tasklet forever) needs the SAME casting for its literal arm,
        but doing it at this stage would corrupt a would-be ``TileITE`` Symbol arm instead
        (its ``expr_t`` / ``expr_e`` reaches two different renderers -- the pure expansion's
        ``pyexpr2cpp`` and the ISA expansion's raw C++ embed -- that disagree on whether the
        text is Python or already-C++); see ``CastScalarIteLiteralArms`` below, which runs
        AFTER tile conversion has claimed every arm it will ever claim, so anything it still
        finds is provably staying scalar.
        """
        detected = ite_operands(tasklet)
        if detected is None:
            return False
        out_conn, arm_conns, cond_conn = detected
        sdfg = state.sdfg
        in_edges = {e.dst_conn: e for e in state.in_edges(tasklet) if e.data and e.data.data}
        out_edges = [e for e in state.out_edges(tasklet) if e.data and e.data.data]
        if len(out_edges) != 1:
            return False
        out_dt = required(sdfg.arrays[required(out_edges[0].data.data)]).dtype
        changed = False
        for conn in arm_conns:
            edge = in_edges.get(conn)
            if edge is None:
                continue
            if required(sdfg.arrays[required(edge.data.data)]).dtype != out_dt:
                self.insert_cast_edge(state, tasklet, edge, conn, out_dt, out_dt, is_output=False)
                changed = True
        # The condition is NOT an arm and does not follow the output dtype: ``TileITE``'s ``_mask``
        # connector is bool by contract, and the converter asserts it. A condition lifted from a
        # bare value keeps that value's dtype -- CloudSC's Fortran ``LOGICAL`` reaches DaCe as an
        # int array, so ``if ldcum[jl]`` lifts to an int ``_cond_ldcum_index_0`` -- and wiring that
        # into ``_mask`` failed the invariant, aborting the vectorization of the whole SDFG. Cast
        # it, which is the ``x != 0`` the LOGICAL already means.
        if cond_conn is not None:
            cond_edge = in_edges.get(cond_conn)
            if cond_edge is not None and required(sdfg.arrays[required(cond_edge.data.data)]).dtype != dtypes.bool_:
                self.insert_cast_edge(state, tasklet, cond_edge, cond_conn, dtypes.bool_, dtypes.bool_, is_output=False)
                changed = True
        return changed

    def resolve_masked_write(self, state: SDFGState, tasklet: nodes.Tasklet) -> bool:
        """A masked write ``_o = IT(_cond, _val)`` lowers to a masked ``TileScatter`` that copies
        ``_val`` straight into the destination (``ConvertTaskletsToTileOps._convert_conditional_write``
        strips the wrapper and re-dispatches the bare ``_o = _val`` through the plain-assign
        path, an AN -> AN edge with no cast). Cast ``_val`` to the destination dtype here when
        it differs, so the store never mixes dtypes."""
        detected = masked_write_operand(tasklet)
        if detected is None:
            return False
        out_conn, val_conn = detected
        sdfg = state.sdfg
        in_edges = {e.dst_conn: e for e in state.in_edges(tasklet) if e.data and e.data.data}
        out_edges = [e for e in state.out_edges(tasklet) if e.data and e.data.data]
        if val_conn not in in_edges or len(out_edges) != 1:
            return False
        val_edge = in_edges[val_conn]
        out_dt = required(sdfg.arrays[required(out_edges[0].data.data)]).dtype
        if required(sdfg.arrays[required(val_edge.data.data)]).dtype == out_dt:
            return False
        self.insert_cast_edge(state, tasklet, val_edge, val_conn, out_dt, out_dt, is_output=False)
        return True

    def _resolve_assign(self, state: SDFGState, tasklet: nodes.Tasklet) -> bool:
        # A bare copy ``_o = _i`` whose destination dtype differs from the source is an implicit assignment cast (e.g.
        if len(tasklet.out_connectors) != 1 or len(tasklet.in_connectors) != 1:
            return False
        assign = single_assignment(tasklet.code.as_string)
        if assign is None:
            return False
        if (
            len(assign.targets) != 1
            or not isinstance(assign.targets[0], ast.Name)
            or not isinstance(assign.value, ast.Name)
        ):
            return False
        out_conn, in_conn = assign.targets[0].id, assign.value.id
        if in_conn not in tasklet.in_connectors or out_conn not in tasklet.out_connectors:
            return False
        sdfg = state.sdfg
        in_edges = [e for e in state.in_edges(tasklet) if e.dst_conn == in_conn and e.data and e.data.data]
        out_edges = [e for e in state.out_edges(tasklet) if e.src_conn == out_conn and e.data and e.data.data]
        if len(in_edges) != 1 or len(out_edges) != 1:
            return False
        in_dt = required(sdfg.arrays[required(in_edges[0].data.data)]).dtype
        out_dt = required(sdfg.arrays[required(out_edges[0].data.data)]).dtype
        # An array of pointers takes the address of its source: no value is converted
        if in_dt == out_dt or isinstance(out_dt, dtypes.pointer):
            return False
        tasklet.code = CodeBlock(f"{out_conn} = dace.{_cast_name(out_dt)}({in_conn})", language=dace.Language.Python)
        return True

    def _new_scalar(self, sdfg: dace.SDFG, dtype: dtypes.typeclass) -> str:
        name, _ = sdfg.add_scalar(
            "__mixcast", dtype, storage=dtypes.StorageType.Register, transient=True, find_new_name=True
        )
        return name

    def insert_cast_edge(
        self,
        state: SDFGState,
        tasklet: nodes.Tasklet,
        edge: MultiConnectorEdge[Memlet],
        conn: str,
        tmp_dtype: dtypes.typeclass,
        cast_dtype: dtypes.typeclass,
        is_output: bool,
    ) -> None:
        """Splice a scalar cast tasklet onto ``edge`` (before ``tasklet`` on inputs, after on outputs)."""
        tmp = self._new_scalar(state.sdfg, tmp_dtype)
        cast = state.add_tasklet(
            f"{tasklet.label}_cast_{conn}", {"_ci"}, {"_co"}, f"_co = dace.{_cast_name(cast_dtype)}(_ci)"
        )
        tmp_an = state.add_access(tmp)
        if is_output:
            state.add_edge(tasklet, conn, tmp_an, None, dace.Memlet(tmp))
            state.add_edge(tmp_an, None, cast, "_ci", dace.Memlet(tmp))
            state.add_edge(cast, "_co", edge.dst, edge.dst_conn, dace.Memlet.from_memlet(edge.data))
        else:
            state.add_edge(edge.src, edge.src_conn, cast, "_ci", dace.Memlet.from_memlet(edge.data))
            state.add_edge(cast, "_co", tmp_an, None, dace.Memlet(tmp))
            state.add_edge(tmp_an, None, tasklet, conn, dace.Memlet(tmp))
        state.remove_edge(edge)


class CastScalarIteLiteralArms(ppl.Pass):
    """Cast a literal/Symbol arm of an ``ITE(...)`` tasklet that STAYS scalar (never becomes a
    ``TileITE``) to the output dtype, by rewriting the tasklet's own Python source.

    Must run AFTER ``ConvertTaskletsToTileOps``: at that point every ``ITE(...)`` tasklet inside
    a tiled body has already been converted to a ``TileITE`` lib node, whose pure/ISA expansion
    casts a Symbol arm to the output dtype on its own (see ``ResolveMixedDtypeBinops.resolve_ite``
    and ``dace.libraries.tileops.nodes.tile_ite``). Any ``ITE(...)`` tasklet still standing is
    therefore provably staying scalar -- the untiled remainder of a branched split, most commonly
    -- and reaches codegen's generic Python-tasklet-to-C++ translation, which has no casting logic
    of its own: ``ITE(cond, 0.0, x)`` with ``x`` a ``dace::float16`` is emitted as
    ``ITE(bool, double, dace::float16)`` and fails to deduce ``std::common_type<double,
    dace::float16>`` (``dace/runtime/include/dace/ITE.h``).

    Running this earlier (inside ``ResolveMixedDtypeBinops.resolve_ite``, before tile conversion)
    would be unsafe: a literal arm destined to become a ``TileITE`` Symbol arm has its raw Python
    text read by TWO different renderers that disagree on its language -- the pure expansion's
    ``pyexpr2cpp`` (Python source) and the CUDA/ISA expansion's ``TileITE.isa_tasklet``
    (embeds the text as-is, already-C++) -- so casting it here would double-cast one of the two
    and corrupt the other.
    """

    CATEGORY: str = "Vectorization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: dace.SDFG, _: dict[str, Any]) -> int | None:
        count = 0
        for nested in sdfg.all_sdfgs_recursive():
            for state in nested.states():
                for tasklet in list(state.nodes()):
                    if not isinstance(tasklet, nodes.Tasklet):
                        continue
                    if tasklet.code.language != dtypes.Language.Python:
                        continue
                    if self._cast_literal_arms(state, tasklet):
                        count += 1
        return count or None

    def _cast_literal_arms(self, state: SDFGState, tasklet: nodes.Tasklet) -> bool:
        detected = ite_operands(tasklet)
        if detected is None:
            return False
        out_conn, _arm_conns, _cond_conn = detected
        sdfg = state.sdfg
        out_edges = [e for e in state.out_edges(tasklet) if e.data and e.data.data]
        if len(out_edges) != 1:
            return False
        out_dt = required(sdfg.arrays[required(out_edges[0].data.data)]).dtype
        assign = single_assignment(tasklet.code.as_string)
        if assign is None:
            return False
        slots = _ite_arm_slots(assign.value)
        if slots is None:
            return False
        in_conns = OrderedSet(tasklet.in_connectors)
        changed = False
        for arm, set_arm in slots:
            if (isinstance(arm, ast.Name) and arm.id in in_conns) or casts_to(arm, out_dt):
                continue
            # Bare (undotted) spelling -- ``float16(0.0)``, not ``dace.float16(0.0)`` -- the one
            # form ``cppunparse``'s tasklet-body translator special-cases to ``dace::<type>(...)``
            # (``_typecast_func_to_cpp``) with no preprocessing step required first.
            cast_call = ast.parse(f"{_cast_name(out_dt)}({ast.unparse(arm)})", mode="eval").body
            set_arm(cast_call)
            changed = True
        if changed:
            tasklet.code = CodeBlock(ast.unparse(assign), language=dace.dtypes.Language.Python)
        return changed
