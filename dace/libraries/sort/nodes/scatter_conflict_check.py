# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``ScatterConflictCheck`` libnode: flag duplicate values in a 1-D integer array.

Runtime proof that a scatter index ``ip`` is a permutation -- no duplicates means no
write-write races, so ``a[ip[i]] = ...`` may run as a parallel Map. Opaque: the tile
vectorizer never looks through a library node, so the scatter guard never perturbs
tiling (the compute Map it guards vectorizes normally).

``_count_out`` is a length-1 ``int64`` **host** scalar in every backend, including CUDA,
so the downstream ``trap_sym`` interstate binding and the trap read stay on the host
regardless of where ``ip`` lives. It is 0 iff the index is a permutation and 1 otherwise:
the verify pass OR-reduces, so the value is a flag, not a duplicate count.

The tag array the check indexes by index-*value* is an optional ``_owner_out`` connector: an
``int64`` host Array the caller sizes by the scattered array's domain (see
:func:`~dace.transformation.passes.scatter_conflict_guard.insert_scatter_guard`) and owns as a
regular SDFG transient, so DaCe allocates it -- persistently, outside the timed program body.
Left unconnected, the node falls back to sizing a heap buffer from a runtime ``max(idx)``
sweep, which costs one extra full pass over ``idx`` per call; the buffer itself is kept per
thread by the runtime and grown only when ``max(idx)`` grows.

Implementations (the ``_owner_out`` tag array is host memory in every backend; the CUDA
expansion therefore uses a device scratch buffer of its own and reads ``_owner_out`` only for
its size):

- ``Auto`` -- ``CPU``, ``CUDA`` or ``pure`` by the node's schedule (the default).
- ``pure`` -- the serial check as SDFG components (loop regions and Python tasklets), the single-core lowering.
- ``CPU``  -- tagged-write + verify, OpenMP-parallel; serial when the node is re-entered.
- ``CUDA`` -- the same tagged-write + verify run ON the device (``gpucub::BlockReduce`` fold, one
  atomic per block), with only the resulting flag copied back.
"""

import dace
from dace import dtypes, library, nodes, properties, symbolic
from dace.codegen.common import global_code_id, sym2cpp
from dace.libraries.blas.blas_helpers import collapsible, stepped_strides
from dace.libraries.standard.block_reduce import schedule_dispatch
from dace.libraries.standard.environments.cub import DetectScratch
from dace.libraries.standard.helper import free_parameters, single_core_expansion
from dace.libraries.standard.pure_components import chain, counted_loop, element, operand_array, tasklet_state
from dace.memlet import Memlet
from dace.optionals import required
from dace.sdfg.scope import is_devicelevel_gpu
from dace.transformation.passes.canonicalize.libnode_parallelism import libnode_is_sequential
from dace.transformation.transformation import ExpandTransformation

from . import helpers

INPUT_CONNECTOR_NAME = "_idx_in"
OUTPUT_CONNECTOR_NAME = "_count_out"
SCRATCH_CONNECTOR_NAME = "_owner_out"

#: Storage the tag array may use: every expansion runs the check in host code.
HOST_STORAGE = (
    dtypes.StorageType.Default,
    dtypes.StorageType.Register,
    dtypes.StorageType.CPU_Heap,
    dtypes.StorageType.CPU_ThreadLocal,
    dtypes.StorageType.CPU_Pinned,
)


def _validate(node: "ScatterConflictCheck", state: dace.SDFGState, sdfg: dace.SDFG):
    """Resolve + check the edges; return ``(in_desc, in_name, out_name, owner_desc)``.

    ``owner_desc`` is the tag-array descriptor when the optional ``_owner_out`` connector is
    wired, else ``None``.
    """
    in_edges = [e for e in state.in_edges(node) if e.dst_conn == INPUT_CONNECTOR_NAME]
    out_edges = [e for e in state.out_edges(node) if e.src_conn == OUTPUT_CONNECTOR_NAME]
    if len(in_edges) != 1 or len(out_edges) != 1:
        raise ValueError(
            f"ScatterConflictCheck {node.label}: one '{INPUT_CONNECTOR_NAME}' in-edge + "
            f"one '{OUTPUT_CONNECTOR_NAME}' out-edge required."
        )
    in_desc = sdfg.arrays[required(in_edges[0].data.data)]
    out_desc = sdfg.arrays[required(out_edges[0].data.data)]
    if not isinstance(in_desc, dace.data.Array) or not helpers.is_integer_dtype(in_desc.dtype):
        raise ValueError(f"ScatterConflictCheck input must be an integer Array; got {in_desc}.")
    if out_desc.dtype != dtypes.int64:
        raise ValueError(f"ScatterConflictCheck output must be int64; got {out_desc.dtype}.")

    owner_edges = [e for e in state.out_edges(node) if e.src_conn == SCRATCH_CONNECTOR_NAME]
    if len(owner_edges) > 1:
        raise ValueError(f"ScatterConflictCheck {node.label}: at most one '{SCRATCH_CONNECTOR_NAME}' out-edge.")
    owner_desc = None
    if owner_edges:
        owner_desc = sdfg.arrays[required(owner_edges[0].data.data)]
        if not isinstance(owner_desc, dace.data.Array) or owner_desc.dtype != dtypes.int64:
            raise ValueError(
                f"ScatterConflictCheck '{SCRATCH_CONNECTOR_NAME}' must be an int64 Array; got {owner_desc}."
            )
        # The check is host code in every expansion, so a device-resident tag array would be
        # dereferenced from the host. Refuse loudly rather than corrupt memory.
        if owner_desc.storage not in HOST_STORAGE:
            raise ValueError(
                f"ScatterConflictCheck '{SCRATCH_CONNECTOR_NAME}' must live in host memory; "
                f"got storage {owner_desc.storage}."
            )
    return in_desc, in_edges[0].data.data, out_edges[0].data.data, owner_desc


def _length(node: "ScatterConflictCheck", state: dace.SDFGState) -> str:
    """C++ expression for the input length from the in-edge memlet."""
    in_edges = [e for e in state.in_edges(node) if e.dst_conn == INPUT_CONNECTOR_NAME]
    return sym2cpp(required(in_edges[0].data.subset).num_elements())


def _outputs(owner_desc: dace.data.Array | None) -> dict[str, None]:
    """Output connectors of the expanded tasklet (the tag array only when it is wired). A dict, not
    a set: connector iteration order is observable in the emitted code."""
    if owner_desc is None:
        return {OUTPUT_CONNECTOR_NAME: None}
    return {OUTPUT_CONNECTOR_NAME: None, SCRATCH_CONNECTOR_NAME: None}


def _owner(
    node: "ScatterConflictCheck", state: dace.SDFGState, owner_desc: dace.data.Array | None
) -> tuple[str, str] | None:
    """``(connector, capacity)`` for the wired tag array, or ``None``. Capacity comes from the
    edge's own subset, so it tracks whatever the caller actually sized the descriptor by."""
    if owner_desc is None:
        return None
    edge = next(e for e in state.out_edges(node) if e.src_conn == SCRATCH_CONNECTOR_NAME)
    return SCRATCH_CONNECTOR_NAME, sym2cpp(required(edge.data.subset).num_elements())


def tagcount_call(
    n: str, src: str, omp: bool, owner: tuple[str, str] | None, rows: str = "1", lowest: str = "0", reach: str = "0"
) -> str:
    """C++ calling :cpp:func:`dace::detect_collision` (``dace/runtime/include/dace/detect.h``).

    The tagged-write + verify algorithm, why two passes are the floor and why out-of-range values
    are skipped are all documented at the runtime function; keeping the loops there rather than in
    generated text means one implementation to tune and one place where the pragmas are reviewed.

    ``owner`` is ``(connector, capacity)`` for the caller-provided tag array, which must span the
    scattered array's domain. Without one the runtime sizes its own buffer from ``max(idx)``, which
    costs an extra reduction pass per call (the buffer is kept per thread, grown only with
    ``max(idx)``). ``omp`` toggles the parallel form. ``lowest`` and ``reach`` are the node's, passed where they are
    not 0 (``reach`` only to the self-sizing check).
    """
    par = "true" if omp else "false"
    if rows != "1":
        tag, cap = required(owner)
        return f"{OUTPUT_CONNECTOR_NAME} = dace::detect_collision({src}, ({n}), ({rows}), {tag}, ({cap}), {par});\n"
    from_value = "" if lowest == "0" else f", ({lowest})"
    if owner is None:
        if (lowest, reach) != ("0", "0"):
            from_value = f", ({lowest}), ({reach})"
        call = f"dace::detect_collision({src}, ({n}), {par}{from_value})"
    else:
        tag, cap = owner
        call = f"dace::detect_collision({src}, ({n}), {tag}, ({cap}), {par}{from_value})"
    return f"{OUTPUT_CONNECTOR_NAME} = {call};\n"


#: Loop variables and runtime tag-array size of the ``pure`` check, symbols of its own nested SDFG.
CHECK_INDEX = "conflict_i"
EARLIER_INDEX = "conflict_j"
CAPACITY = "conflict_capacity"
LOWEST_SEEN = "conflict_lowest"
#: The tag array the ``pure`` check allocates itself when no ``_owner_out`` is wired.
OWN_TAGS = "tags"


def loop_indices(nsdfg: dace.SDFG, node: "ScatterConflictCheck") -> list[str]:
    """The names of the two loop variables of the check, free in the operands and the node."""
    return free_parameters([CHECK_INDEX, EARLIER_INDEX], [*nsdfg.arrays.values(), node])


def index_loop(
    label: str, i: str, n: str, code: str, reads: dict[str, Memlet], writes: dict[str, Memlet], nsdfg: dace.SDFG
) -> dace.sdfg.state.LoopRegion:
    """One pass of ``i`` over the index array: ``x`` is element ``i`` of ``_idx_in``."""
    loop = counted_loop(label, i, "0", n)
    body = tasklet_state(
        nsdfg, f"{label}_body", code, {"x": Memlet(element(nsdfg, INPUT_CONNECTOR_NAME, i)), **reads}, writes
    )
    chain(loop, [body])
    return loop


def sized_tags(nsdfg: dace.SDFG, i: str, n: str, lowest: str = "0", bounded: bool = False) -> list:
    """Blocks that size a tag array from ``max(idx)`` as the runtime does, ending on the edge that binds it. With a
    ``lowest`` other than 0, or ``bounded``, they also find the smallest value counted, into ``bottom``."""
    nsdfg.add_scalar("top", dtypes.int64, transient=True)
    nsdfg.add_symbol(CAPACITY, dtypes.int64)
    nsdfg.add_array(OWN_TAGS, [CAPACITY], dtypes.int64, transient=True)
    # Bounded, the span is that of the values counted alone: the largest starts at ``lowest``, the smallest at it
    start = tasklet_state(nsdfg, "top_start", f"m = {lowest if bounded else 0}", {}, {"m": Memlet("top[0]")})
    sweep = index_loop(
        "top_sweep", i, n, "v = x\nm = v if v > t else t", {"t": Memlet("top[0]")}, {"m": Memlet("top[0]")}, nsdfg
    )
    if lowest == "0" and not bounded:
        return [start, sweep]
    nsdfg.add_scalar("bottom", dtypes.int64, transient=True)
    nsdfg.add_symbol(LOWEST_SEEN, dtypes.int64)
    reads = {"t": Memlet("top[0]")} if bounded else {}
    low_start = tasklet_state(nsdfg, "bottom_start", "m = t" if bounded else "m = 0", reads, {"m": Memlet("bottom[0]")})
    low = index_loop(
        "bottom_sweep",
        i,
        n,
        f"v = x\nm = v if v < b and v >= {lowest} else b",
        {"b": Memlet("bottom[0]")},
        {"m": Memlet("bottom[0]")},
        nsdfg,
    )
    return [start, sweep, low_start, low]


def pairs_loop(nsdfg: dace.SDFG, i: str, j: str, n: str) -> dace.sdfg.state.LoopRegion:
    """Flag a position whose value an earlier position holds: no tag array, so a GPU thread allocates nothing."""
    loop = counted_loop("pairs", i, "0", n)
    earlier = counted_loop("pairs_earlier", j, "0", i)
    reads = {
        "x": Memlet(element(nsdfg, INPUT_CONNECTOR_NAME, i)),
        "y": Memlet(element(nsdfg, INPUT_CONNECTOR_NAME, j)),
        "f": Memlet("flag[0]"),
    }
    body = tasklet_state(nsdfg, "pairs_body", "nf = 1 if x == y else f", reads, {"nf": Memlet("flag[0]")})
    chain(earlier, [body])
    chain(loop, [earlier])
    return loop


@library.expansion
class ExpandPure(ExpandTransformation):
    """The serial tagged-write + verify as SDFG components: tag every in-range slot with the last position that
    names it, then flag a position whose slot carries another position's tag. Inside a GPU kernel without a wired
    tag array it compares every pair instead: a tag array sized by ``max(idx)`` would be a device-heap allocation,
    which HIP does not have, and an in-kernel check runs on one thread's small window."""

    environments: list[type] = []

    @staticmethod
    def expansion(node: "ScatterConflictCheck", state: dace.SDFGState, sdfg: dace.SDFG) -> dace.SDFG:
        _validate(node, state, sdfg)
        edges = {e.dst_conn: e for e in state.in_edges(node)}
        edges.update({e.src_conn: e for e in state.out_edges(node)})
        nsdfg = dace.SDFG(f"{node.label}_pure")
        for conn, edge in edges.items():
            operand_array(nsdfg, conn, edge, sdfg)
        n = symbolic.symstr(required(edges[INPUT_CONNECTOR_NAME].data.subset).num_elements())
        i, j = loop_indices(nsdfg, node)
        nsdfg.add_scalar("flag", dtypes.int64, transient=True)
        clear = tasklet_state(nsdfg, "clear", "f = 0", {}, {"f": Memlet("flag[0]")})
        done = tasklet_state(
            nsdfg, "write_back", "c = f", {"f": Memlet("flag[0]")}, {"c": Memlet(f"{OUTPUT_CONNECTOR_NAME}[0]")}
        )
        if SCRATCH_CONNECTOR_NAME not in edges and is_devicelevel_gpu(sdfg, state, node):
            chain(nsdfg, [clear, pairs_loop(nsdfg, i, j, n), done])
            return nsdfg
        lowest = symbolic.symstr(node.lowest)
        reach = symbolic.symstr(node.reach)
        bounded = reach != "0" and SCRATCH_CONNECTOR_NAME not in edges and node.rows == 1
        blocks = [] if SCRATCH_CONNECTOR_NAME in edges else sized_tags(nsdfg, i, n, lowest, bounded)
        # The value tag 0 stands for, and the assignments that size a tag array of the check's own
        first = lowest
        sizes = {CAPACITY: "top + 1"}
        if blocks and (lowest != "0" or bounded):
            first = LOWEST_SEEN
            sizes = {CAPACITY: "top - bottom + 1", LOWEST_SEEN: "bottom"}
        if bounded:
            # Too wide a span: flag it at once and tag within the bound alone
            most = f"2 * (({n}) + ({reach}))"
            sizes[CAPACITY] = f"Max(1, Min(top - bottom + 1, {most}))"
            clear = tasklet_state(
                nsdfg,
                "clear_bounded",
                f"f = 1 if t - b + 1 > {most} else 0",
                {"t": Memlet("top[0]"), "b": Memlet("bottom[0]")},
                {"f": Memlet("flag[0]")},
            )
        value = "v = x" if first == "0" else f"v = x - ({first})"
        tags = SCRATCH_CONNECTOR_NAME if SCRATCH_CONNECTOR_NAME in edges else OWN_TAGS
        capacity = symbolic.symstr(nsdfg.arrays[tags].total_size)
        whole = Memlet(f"{tags}[0:{capacity}]", dynamic=True)
        in_range = f"v >= 0 and v < {capacity}"
        if node.rows != 1:
            # Stamp each slot with its row: a slot already stamped by the same row is a duplicate.
            row = f"({i} // (({n}) // ({symbolic.symstr(node.rows)})))"
            fill = counted_loop("fill", i, "0", capacity)
            chain(fill, [tasklet_state(nsdfg, "fill_body", f"t[{i}] = -1", {}, {"t": whole})])
            stamp = index_loop(
                "stamp",
                i,
                n,
                f"{value}\nnf = f\nif {in_range}:\n    if t[v] == {row}:\n        nf = 1\n    tw[v] = {row}",
                {"t": whole, "f": Memlet("flag[0]")},
                {"tw": whole, "nf": Memlet("flag[0]")},
                nsdfg,
            )
            chain(nsdfg, [*blocks, fill, clear, stamp, done])
            if blocks:
                nsdfg.edges_between(blocks[-1], fill)[0].data.assignments.update(sizes)
            return nsdfg
        tag = index_loop("tag", i, n, f"{value}\nif {in_range}:\n    t[v] = {i}", {}, {"t": whole}, nsdfg)
        verify = index_loop(
            "verify",
            i,
            n,
            f"{value}\nnf = f\nif {in_range}:\n    if t[v] != {i}:\n        nf = 1",
            {"t": whole, "f": Memlet("flag[0]")},
            {"nf": Memlet("flag[0]")},
            nsdfg,
        )
        chain(nsdfg, [*blocks, tag, clear, verify, done])
        if blocks:
            nsdfg.edges_between(blocks[-1], tag)[0].data.assignments.update(sizes)
        return nsdfg


def require_contiguous_operands(node: "ScatterConflictCheck", state: dace.SDFGState, sdfg: dace.SDFG, backend: str):
    """Refuse non-contiguous index or tag slices for flat-pointer backends (``CPU`` / ``CUDA``)."""
    edges = [e for e in state.in_edges(node) if e.dst_conn == INPUT_CONNECTOR_NAME]
    edges += [e for e in state.out_edges(node) if e.src_conn == SCRATCH_CONNECTOR_NAME]
    for edge in edges:
        desc = sdfg.arrays[required(edge.data.data)]
        subset = required(edge.data.subset)
        steps = stepped_strides(desc, subset)
        kept = [dim for dim, rng in enumerate(subset.ranges) if rng[0] != rng[1]]
        if not kept:
            continue
        shape = [subset.size()[dim] for dim in kept]
        strides = [steps[dim] for dim in kept]
        if symbolic.equal(strides[-1], 1) is not True or not collapsible(shape, strides, 0, len(shape)):
            conn = edge.dst_conn or edge.src_conn
            raise ValueError(
                f"ScatterConflictCheck {node.label}: {backend} requires a contiguous '{conn}' slice, "
                f"got shape {shape} and strides {strides}; use implementation='pure'."
            )


@library.expansion
class ExpandCPU(ExpandTransformation):
    """Tagged-write + verify, OpenMP-parallel (2 passes ~= 2x the scatter's own cost). A ``Sequential``
    node, or one re-entered by an enclosing parallel scope or loop, runs both passes on one thread."""

    environments: list[type] = []

    @staticmethod
    def expansion(node: "ScatterConflictCheck", state: dace.SDFGState, sdfg: dace.SDFG) -> nodes.Tasklet:
        in_desc, _in, _out, owner_desc = _validate(node, state, sdfg)
        require_contiguous_operands(node, state, sdfg, "CPU")
        n = _length(node, state)
        owner = _owner(node, state, owner_desc)
        # The parallel form reports a collision without looking when the team has one thread
        omp = (
            not node.exact
            and node.schedule != dace.ScheduleType.Sequential
            and not libnode_is_sequential(node, state, sdfg)
        )
        body = tagcount_call(
            n,
            INPUT_CONNECTOR_NAME,
            omp=omp,
            owner=owner,
            rows=sym2cpp(node.rows),
            lowest=sym2cpp(node.lowest),
            reach=sym2cpp(node.reach),
        )
        return nodes.Tasklet(
            node.name,
            {INPUT_CONNECTOR_NAME: None},
            _outputs(owner_desc),
            "{\n" + body + "}",
            language=dace.Language.CPP,
        )


@library.expansion
class ExpandCUDA(ExpandTransformation):
    """Tagged-write + verify ON THE DEVICE: :cpp:func:`dace::detect_collision_device`.

    The index never leaves the GPU. Both passes are grid-stride kernels and the verify pass folds
    its per-lane flag through ``gpucub::BlockReduce`` into one atomic per block, the shape DaCe's own
    GPU WCR lowering emits; only the resulting flag crosses back, so the cost is two device passes
    plus one 8-byte copy instead of the whole index array.

    The tag buffer is DEVICE memory from the per-stream CUB scratch pool, not the ``_owner_out``
    array -- that one is host memory by :func:`_validate` and a device kernel cannot touch it. When
    it is wired its SUBSET is still what sizes the device buffer, so the caller keeps control of the
    domain; without it the runtime pays an extra device max-reduction and a round trip to size the
    buffer itself.

    The kernel launch lives in a ``DACE_EXPORTED`` wrapper appended to the device global code, the
    way the CUB libnodes do it, so the tasklet itself stays host code in the ``.cpp``.
    """

    # Filled in on first expansion to dodge the sort<->standard import cycle.
    environments: list[type] = []

    @staticmethod
    def expansion(node: "ScatterConflictCheck", state: dace.SDFGState, sdfg: dace.SDFG) -> nodes.Tasklet:
        if not ExpandCUDA.environments:
            ExpandCUDA.environments = [DetectScratch]
        in_desc, _in, _out, owner_desc = _validate(node, state, sdfg)
        require_contiguous_operands(node, state, sdfg, "CUDA")
        n, ct = _length(node, state), in_desc.dtype.ctype
        owner = _owner(node, state, owner_desc)
        rows = node.rows != 1
        if rows and owner is None:
            raise NotImplementedError(f"{node.label}: the per-row check needs the tag array that sizes its rows")

        idstr = global_code_id(sdfg, state, node)
        # The per-row check passes the row count before the capacity (a hash table keyed by row and value)
        cap_param = "" if owner is None else ", long long __sc_capacity"
        cap_arg = "" if owner is None else ", __sc_capacity"
        # ``lowest`` rides behind the stream, on the host, where its symbols are
        low = "" if node.lowest == 0 else f", ({sym2cpp(node.lowest)})"
        low_param = "" if node.lowest == 0 else ", long long __sc_lowest"
        low_arg = "" if node.lowest == 0 else ", __sc_lowest"
        if rows:
            cap_param = ", long long __sc_rows" + cap_param
            cap_arg = ", __sc_rows" + cap_arg
        prototype = (
            f"DACE_EXPORTED gpuError_t __dace_scatter_conflict_{idstr}(const {ct} *__sc_idx, "
            f"long long __sc_n{cap_param}, int64_t *__sc_out, gpuStream_t __sc_stream{low_param});"
        )
        sdfg.append_global_code(prototype + "\n")
        sdfg.append_global_code(
            f"{prototype}\n"
            f"gpuError_t __dace_scatter_conflict_{idstr}(const {ct} *__sc_idx, long long __sc_n{cap_param}, "
            f"int64_t *__sc_out, gpuStream_t __sc_stream{low_param}) {{\n"
            f"    return ::dace::detect_collision_device(__sc_idx, __sc_n{cap_arg}, __sc_out, __sc_stream{low_arg});\n"
            f"}}\n",
            "cuda",
        )

        cap_call = "" if owner is None else f", ({owner[1]})"
        if rows:
            cap_call = f", ({sym2cpp(node.rows)})" + cap_call
        code = (
            "{\n"
            "int64_t __sc_result;\n"
            f"DACE_GPU_CHECK(__dace_scatter_conflict_{idstr}({INPUT_CONNECTOR_NAME}, ({n}){cap_call}, "
            f"&__sc_result, __dace_current_stream{low}));\n"
            f"{OUTPUT_CONNECTOR_NAME} = __sc_result;\n"
            "}"
        )
        return nodes.Tasklet(
            node.name, {INPUT_CONNECTOR_NAME: None}, _outputs(owner_desc), code, language=dace.Language.CPP
        )


@library.expansion
class ExpandAuto(ExpandTransformation):
    """Picks ``CPU``, ``CUDA`` or ``pure`` from the node's schedule (:func:`schedule_dispatch`)."""

    environments: list[type] = []

    @staticmethod
    def expansion(node: "ScatterConflictCheck", state: dace.SDFGState, sdfg: dace.SDFG):
        return schedule_dispatch(node, state)


@library.node
class ScatterConflictCheck(nodes.LibraryNode):
    """Flag duplicate values in a 1-D integer index array (scatter no-conflict proof).

    - ``_idx_in``: input 1-D integer index array of length ``N``.
    - ``_count_out``: output length-1 ``int64`` **host** scalar, ``0`` iff ``_idx_in`` is a
      permutation and ``1`` otherwise. The verify pass OR-reduces, so this is a FLAG, not a
      duplicate count -- an OR carries per lane where a sum needs a widening accumulator, and
      the only consumer is the trap's ``> 0``. Host in every backend so the guard's
      ``trap_sym`` binding + trap execute on the host.
    - ``_owner_out`` (optional): scratch tag array, an ``int64`` **host** Array spanning
      every value ``_idx_in`` can hold. Wiring it lets DaCe own the allocation (so it can
      be persistent, outside the program body) and drops the ``max(idx)`` sizing pass.
      Contents are never read before being written, so it needs no initialization and may
      carry stale values from a previous call.
    """

    INPUT_CONNECTOR_NAME = INPUT_CONNECTOR_NAME
    OUTPUT_CONNECTOR_NAME = OUTPUT_CONNECTOR_NAME
    SCRATCH_CONNECTOR_NAME = SCRATCH_CONNECTOR_NAME

    #: Both stay on the host in EVERY expansion, the CUDA one included -- see ``_validate`` and
    #: :class:`ExpandCUDA`. Declared so an offloader does not move them with the rest of the state.
    host_connectors = frozenset({OUTPUT_CONNECTOR_NAME, SCRATCH_CONNECTOR_NAME})

    implementations = {
        "Auto": ExpandAuto,
        "CPU": ExpandCPU,
        "CUDA": ExpandCUDA,
        "pure": ExpandPure,
        "sequential": single_core_expansion(ExpandPure),
    }
    default_implementation = "Auto"

    rows = properties.SymbolicProperty(
        default=1,
        desc="Consecutive rows ``_idx_in`` splits into, each checked alone: a value may repeat across rows. Over 1, "
        "``_owner_out`` must be wired (it sizes the per-thread markers) and there is no device expansion.",
    )

    lowest = properties.SymbolicProperty(
        default=0,
        desc="The smallest value of ``_idx_in`` that is ever a slot: the check counts ``lowest`` on, over the tag "
        "array's length when one is wired. Not with ``rows``.",
    )

    reach = properties.SymbolicProperty(
        default=0,
        desc="The extent the scatter's slots lie in, 0 if unknown. Without a wired tag array the host check reports a "
        "conflict, allocating nothing, where the counted values span more than ``2 * (n + reach)``.",
    )

    exact = properties.Property(
        dtype=bool,
        default=False,
        desc="The flag must say whether a duplicate exists, as a guard that aborts needs. Otherwise a one-thread run may "
        "report a duplicate unchecked, since the sequential loop it then selects is right for any index.",
    )

    def __init__(
        self,
        name: str = "ScatterConflictCheck",
        *args,
        rows: symbolic.SymbolicType = 1,
        exact: bool = False,
        lowest: symbolic.SymbolicType = 0,
        reach: symbolic.SymbolicType = 0,
        **kwargs,
    ):
        super().__init__(name, *args, inputs={INPUT_CONNECTOR_NAME}, outputs={OUTPUT_CONNECTOR_NAME}, **kwargs)
        self.rows = rows
        self.lowest = lowest
        self.reach = reach
        self.exact = exact

    def validate(self, sdfg: dace.SDFG, state: dace.SDFGState):
        _validate(self, state, sdfg)
