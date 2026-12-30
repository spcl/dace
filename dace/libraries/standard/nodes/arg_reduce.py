# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``ArgReduce``: argmax / argmin over a 1-D input slice -> (value, index).

A dedicated reduction library node (separate from :class:`Reduce`, which is a
single-output *value* fold) for the argmax / argmin pattern that
:class:`~dace.transformation.passes.canonicalize.idiom_recognition.carried.LiftReductions` lifts.
It has **two scalar outputs** -- ``_out_val`` (the extreme value; the input's
dtype) and ``_out_idx`` (its position; ``int64`` by default) -- and reduces over
the full input slice presented on ``_in``.

Why a new node rather than extending :class:`Reduce`: ``Reduce`` hard-asserts a
single input / single output and all three of its expansions index
``out_edges[0]``; threading a second (index) output through it would touch a
node every existing reduction depends on. A standalone node emits CUB (GPU) or
plain CPU code directly and leaves ``Reduce`` alone.

The node reads its own operand: the ``_in`` memlet may carry a STRIDE, and
:attr:`ArgReduce.transform` names a unary function applied per element as it is
read. Both exist so a caller never has to materialise the sequence it wants
arg-reduced. TSVC ``s318`` asks for ``argmax |a[k]|`` with ``k = inc*i``; spelled
as a strided ``_in`` plus ``transform='abs'`` that is one streaming pass over
``a``, where staging ``buf[j] = |a[inc*j]|`` first would write and re-read a
whole extra copy of the array.

Expansions:

* ``Auto`` (default): ``CPU``, ``CUDA`` or ``pure`` by the node's schedule.
* ``pure``: a sequential scan built from SDFG components (a loop region and Python tasklets),
  the single-core lowering.
* ``CPU``: the same scan split across threads under a ``declare reduction``
  over the (value, index) pair (see :class:`ExpandArgReduceCPU`).
* ``CUDA`` (GPU): ``gpucub::DeviceReduce::ArgMax`` / ``ArgMin`` through
  ``dace::cub::arg_reduce``, which answers both scalar outputs. A contiguous
  untransformed operand goes in as a raw pointer, which is what lets CUB use
  vectorised loads; a strided and/or transformed one goes in as a
  ``dace::cub::gather_iterator``, so the same one streaming pass serves it
  without staging a copy.

Tie-breaking matches the sequential source ``best = a[0]; if a[i] OP best: best = a[i];
idx = i``. :attr:`ArgReduce.tie` names the guard: ``'first'`` a STRICT ``>`` / ``<`` (a tie never
updates, the FIRST extreme wins), ``'last'`` a non-strict ``>=`` / ``<=`` (the LAST one wins). Every
parallel combine breaks ties the same way, toward the lower or the higher index, which is what makes
the answer independent of how the range was split. NaN follows the loop too: a comparison with NaN is
false, so a NaN element is never taken and a NaN at position 0 (the seed) is never replaced. The
``_in`` index is slice-local (``0 .. N-1``); the lift adds the slice base to recover the original-array
position.
"""

import copy
from collections.abc import Callable

from ordered_set import OrderedSet

import dace
from dace import cpf_lowering, library, properties, symbolic
from dace.codegen.common import global_code_id, sym2cpp
from dace.libraries.standard.block_reduce import BLOCK_COLLECTIVE_THREADS as BLOCK_LANES
from dace.libraries.standard.block_reduce import add_block_lane_map, block_allreduce_code, schedule_dispatch
from dace.libraries.standard.environments.cub import BlockCollectives, DetectScratch
from dace.libraries.standard.helper import free_parameters, single_core_expansion
from dace.libraries.standard.pure_components import (
    chain,
    counted_loop,
    element,
    operand_array,
    operand_view,
    tasklet_state,
)
from dace.memlet import Memlet
from dace.optionals import required
from dace.sdfg import nodes
from dace.symbolic import as_expr
from dace.transformation.transformation import ExpandTransformation

_OP_CPP = {"max": ">", "min": "<"}
#: The ``dace/cub_compat.cuh`` tag that picks the CUB routine, and with it the spelling that
#: is not deprecated on the toolkit in front of us, by (op, tie).
_OP_TAG = {
    ("max", "first"): "ArgMaxOp",
    ("min", "first"): "ArgMinOp",
    ("max", "last"): "ArgPairOp<true, true>",
    ("min", "last"): "ArgPairOp<false, true>",
}
#: Unary element transforms, spelled for C++. A closed map rather than a passthrough: the name
#: reaches the generated source verbatim, so an unknown one must be refused, not pasted.
#: ``std::abs``, not ``dace::math::abs``: the latter namespace holds only the ``typeless_nan``
#: overload, so a real operand does not match it.
_TRANSFORM_CPP = {"": None, "abs": "std::abs"}
#: The same transforms in the C dialect, as the runtime name ``cpf_lowering`` types a maths call by.
#: ``std::abs`` is C++ only, and C spells the absolute value as a different function per element
#: type, so the function is picked here, where the expansion knows the element type.
_TRANSFORM_C = {"": None, "abs": "abs"}


def _transform_spelling(transform: str, dtype: "dace.dtypes.typeclass") -> str | None:
    """The element transform's spelling in whichever dialect is being rendered.

    Asked at EXPANSION time because the tasklet's text is fixed once it is built; outside a
    standalone-C rendering this is the C++ table, which is the behaviour every other caller has.

    :param transform: the node's transform name.
    :param dtype: the element type the transform is applied to, which picks the C function.
    """
    if not cpf_lowering.standalone_c():
        return _TRANSFORM_CPP[transform]
    runtime = _TRANSFORM_C[transform]
    return None if runtime is None else cpf_lowering.c_math_function(runtime, (dtype.to_string(),))


#: The same transforms as ``dace/cub_compat.cuh`` functors, for the CUDA expansion's input iterator.
#: Identity is a real functor rather than a skipped wrap so a strided untransformed read has the
#: same iterator shape as a transformed one.
_TRANSFORM_CUB = {"": "IdentityXf", "abs": "AbsXf"}

# The (value, index) pair below spells its fields ``__ar_v`` / ``__ar_i`` rather than ``v`` / ``i``
# because a CPP tasklet's free symbols come from an identifier scan of its code: the member access
# ``pair.i`` reads as a reference to a SYMBOL named ``i``, which then joins the SDFG's signature --
# and ``i`` is what a lifted loop calls its iteration variable.


def _count(in_edge) -> symbolic.SymbolicType:
    """How many elements the scan visits.

    The memlet's VOLUME, not its subset's element count: a subset states its count as
    ``ceiling((hi - lo + 1) / step)``, which a SYMBOLIC step leaves as ``n - 1 + ceiling(1/step)``
    -- neither the count nor anything codegen can spell. ``volume`` is defined as the exact number
    of elements the edge moves and defaults to the subset's count, so a plain slice is unaffected
    and a strided gather whose stride is a runtime symbol still names its own length.
    """
    return in_edge.data.volume


def scan_stride(in_edge, sdfg: dace.SDFG) -> symbolic.SymbolicType:
    """The distance between consecutive elements of the operand: that of the one dimension the slice keeps, whether the
    subset steps or the array strides there (a column of a matrix). A slice that keeps several has to be packed."""
    shape, strides = operand_view(in_edge, sdfg)
    if len(shape) == 1:
        return strides[0]
    packed = 1
    for extent, stride in zip(reversed(shape), reversed(strides)):
        if symbolic.equal(stride, packed) is not True:
            raise NotImplementedError(f"ArgReduce reads one dimension or a packed slice, not {in_edge.data}")
        packed *= extent
    return 1


def _scan_context(
    node: "ArgReduce", parent_state: dace.SDFGState, parent_sdfg: dace.SDFG
) -> tuple[dace.dtypes.typeclass, str, str, Callable[[str], str], bool]:
    """The operand facts both CPU expansions read off the wired edges.

    :returns: ``(value_dtype, index_ctype, element_count, read, has_val)``, where ``read(expr)``
        is the C++ that yields element ``expr`` of the input slice with the transform applied.
    """

    node.validate(parent_sdfg, parent_state)
    in_edge = next(e for e in parent_state.in_edges(node) if e.dst_conn == "_in")
    val_edge = next((e for e in parent_state.out_edges(node) if e.src_conn == "_out_val"), None)
    idx_edge = next(e for e in parent_state.out_edges(node) if e.src_conn == "_out_idx")

    in_dtype = required(parent_sdfg.arrays[required(in_edge.data.data)]).dtype
    idx_dtype = required(parent_sdfg.arrays[required(idx_edge.data.data)]).dtype
    # Stride of the (1-D) input slice. ``_in`` points at the slice base, so a strided slice
    # ``a[lo:hi:s]`` reads element ``j`` at ``_in[j*s]``. A unit-stride slice gets the bare
    # subscript rather than a multiply by one, so the common case reads as what it is; a
    # compile-time-constant stride folds away, a symbolic one stays a runtime multiply.
    step = scan_stride(in_edge, parent_sdfg)
    try:
        unit_stride = int(as_expr(symbolic.simplify(step))) == 1
    except (TypeError, ValueError):
        unit_stride = False
    step_str = sym2cpp(step)
    fn = _transform_spelling(node.transform, in_dtype)

    def read(expr: str) -> str:
        raw = f"_in[{expr}]" if unit_stride else f"_in[({expr}) * ({step_str})]"
        return raw if fn is None else f"{fn}({raw})"

    return in_dtype, idx_dtype.ctype, sym2cpp(_count(in_edge)), read, val_edge is not None


def _writeback(has_val: bool) -> str:
    """Copy the scan's answer out through whichever result connectors are wired."""
    return ("_out_val = __ar_best.__ar_v;\n" if has_val else "") + "_out_idx = __ar_best.__ar_i;"


def tie_suffix(node: "ArgReduce") -> str:
    """``'_last'`` for a non-strict scan, which names the ``dace/arg_reduction.h`` step, combine and reduction."""
    return "_last" if node.tie == "last" else ""


def _connectors(has_val: bool):
    return dict.fromkeys(("_out_val", "_out_idx") if has_val else ("_out_idx",))


#: Unary element transforms as a Python expression over the element.
TRANSFORM_PY = {"": "{}", "abs": "abs({})"}
#: The loop variable of the ``pure`` scan, unless the operands name it.
SCAN_INDEX = "argreduce_k"


@library.expansion
class ExpandArgReducePure(ExpandTransformation):
    """The sequential scan as SDFG components: seed from element 0, a loop keeping the first extreme, and a
    write-back of whichever results are wired."""

    environments: list[type] = []

    @staticmethod
    def expansion(node: "ArgReduce", parent_state: dace.SDFGState, parent_sdfg: dace.SDFG) -> dace.SDFG:
        node.validate(parent_sdfg, parent_state)
        edges = {e.dst_conn: e for e in parent_state.in_edges(node)}
        edges.update({e.src_conn: e for e in parent_state.out_edges(node)})
        nsdfg = dace.SDFG(f"{node.label}_pure")
        for conn, edge in edges.items():
            operand_array(nsdfg, conn, edge, parent_sdfg)
        if "_out_val" not in edges:  # an unwired connector would become a nested SDFG output with no edge
            node.remove_out_connector("_out_val")
        nsdfg.add_scalar("best_val", nsdfg.arrays["_in"].dtype, transient=True)
        nsdfg.add_scalar("best_idx", nsdfg.arrays["_out_idx"].dtype, transient=True)
        (k,) = free_parameters([SCAN_INDEX], [*nsdfg.arrays.values(), symbolic.pystr_to_symbolic(_count(edges["_in"]))])
        read = TRANSFORM_PY[node.transform]
        best = {"v": Memlet("best_val[0]"), "i": Memlet("best_idx[0]")}
        seed = tasklet_state(
            nsdfg, "seed", f"v = {read.format('x')}\ni = 0", {"x": Memlet(element(nsdfg, "_in", "0"))}, best
        )
        # The guard of the sequential source: strict keeps the FIRST extreme element, non-strict the LAST.
        compare = _OP_CPP[node.op] + ("=" if node.tie == "last" else "")
        step_code = (
            f"c = {read.format('x')}\nif c {compare} v:\n    nv = c\n    ni = {k}\nelse:\n    nv = v\n    ni = i"
        )
        step = tasklet_state(
            nsdfg,
            "step",
            step_code,
            {"x": Memlet(element(nsdfg, "_in", k)), **best},
            {"nv": Memlet("best_val[0]"), "ni": Memlet("best_idx[0]")},
        )
        loop = counted_loop("scan", k, "1", symbolic.symstr(_count(edges["_in"])))
        chain(loop, [step])
        results = {"oi": Memlet("_out_idx[0]")}
        if "_out_val" in edges:
            results["ov"] = Memlet("_out_val[0]")
        done = tasklet_state(nsdfg, "write_back", "oi = i\nov = v" if "_out_val" in edges else "oi = i", best, results)
        chain(nsdfg, [seed, loop, done])
        return nsdfg


@library.expansion
class ExpandArgReduceCPU(ExpandTransformation):
    """Parallel CPU lowering: per-thread (value, index) pairs merged by the ``arg_<op>_combine`` combiners.

    argmax is associative on the PAIR, not on the value alone -- combining two partial results has
    to carry the index that produced the winning value, and break ties toward the LOWER index (the
    HIGHER one under ``tie='last'``) so the result matches the sequential scan element-for-element.
    Threads start from the neutral pair, never from an element, so the only NaN pair is the seed
    ``a[0]``, which the combiner keeps as the loop does. A plain ``reduction(max:val)``
    cannot express that. The pair, its per-thread step and the combiners are declared once, in
    ``dace/arg_reduction.h`` (and as CPF definitions); a complex value orders lexicographically.

    The per-thread scan stays a plain branchy loop. Restructuring it into several independent
    accumulators would let a compiler vectorise the comparison, and that was measured on the four
    argmax kernels of the corpus at their largest rung: 1.12x geomean, contended and uncontended
    alike. The scan is bound by how fast its thread can pull the operand from memory, not by the
    compare, so the unroll factor and block size such a form needs buy a tuning constant rather
    than a different order of work -- which is not what this lowering is for.
    """

    environments: list[type] = []

    @staticmethod
    def expansion(node: "ArgReduce", parent_state: dace.SDFGState, parent_sdfg: dace.SDFG) -> nodes.Tasklet:
        in_dtype, it, n_str, read, has_val = _scan_context(node, parent_state, parent_sdfg)
        types = f"<{in_dtype.ctype}, {it}>"
        kind = node.op + tie_suffix(node)
        # Seeded from element 0, the input slice is never empty. Each thread scans its share from element 0 too (the
        # combiner is idempotent on one index) and merges under a critical section: no ``declare reduction``, which
        # NVC's OpenMP refuses. Ties break by index, so the merge order never changes the result.
        code = (
            f"dace::arg_pair{types} __ar_best = dace::arg_pair_of{types}({read('0')}, 0);\n"
            "#pragma omp parallel\n"
            "{\n"
            f"    dace::arg_pair{types} __ar_mine = dace::arg_pair_of{types}({read('0')}, 0);\n"
            "    #pragma omp for nowait\n"
            f"    for ({it} __ar_at = 1; __ar_at < ({n_str}); ++__ar_at) {{\n"
            f"        __ar_mine = dace::arg_{kind}_step{types}(__ar_mine, {read('__ar_at')}, __ar_at);\n"
            "    }\n"
            "    #pragma omp critical\n"
            f"    __ar_best = dace::arg_{kind}_combine{types}(__ar_best, __ar_mine);\n"
            f"}}\n" + _writeback(has_val)
        )
        return nodes.Tasklet(
            label=f"{node.label}_openmp",
            inputs={"_in": dace.pointer(in_dtype)},
            outputs=_connectors(has_val),
            code=code,
            language=dace.dtypes.Language.CPP,
        )


@library.expansion
class ExpandArgReduceCUDA(ExpandTransformation):
    """Device lowering: ``gpucub::DeviceReduce::ArgMax`` / ``ArgMin``, split into the two outputs.

    The wrapper emitted here is one call to ``dace::cub::arg_reduce``
    (:file:`dace/runtime/include/dace/cub_compat.cuh`), which owns the scratch block, the device
    result buffer, and the copy back to the two host scalars. That is also where the toolkit split
    lives: CCCL 2.8 / hipCUB 4.0 deprecated CUB's ``KeyValuePair`` output in favour of two separate
    output iterators, and warnings are errors. ``ArgMax`` breaks ties toward the LOWER index, which
    is the first-occurrence rule the sequential source has. ``tie='last'`` has no CUB routine, so it
    folds (value, index) pairs with ``DeviceReduce::Reduce`` and the ``dace/arg_reduction.h``
    combiner instead (``dace::cub::ArgPairOp``).
    """

    # Filled in on first expansion to dodge the sort<->standard import cycle.
    environments: list[type] = []

    @staticmethod
    def expansion(node: "ArgReduce", parent_state: dace.SDFGState, parent_sdfg: dace.SDFG) -> nodes.Tasklet:

        if not ExpandArgReduceCUDA.environments:
            ExpandArgReduceCUDA.environments = [DetectScratch]
        node.validate(parent_sdfg, parent_state)

        in_edge = next(e for e in parent_state.in_edges(node) if e.dst_conn == "_in")
        val_edge = next((e for e in parent_state.out_edges(node) if e.src_conn == "_out_val"), None)
        in_dtype = required(parent_sdfg.arrays[required(in_edge.data.data)]).dtype

        # A raw pointer only when the read is PROVABLY contiguous and untransformed -- that is the
        # shape CUB can issue vectorised loads for. ``symbolic.equal`` is tri-valued, and a stride it
        # cannot decide (s318's ``inc``) has to take the iterator, which is correct either way.
        step = scan_stride(in_edge, parent_sdfg)
        gathers = symbolic.equal(step, 1) is not True or bool(node.transform)

        idstr = global_code_id(parent_sdfg, parent_state, node)
        vt = in_dtype.ctype
        # The stride reaches the wrapper as an ARGUMENT, not baked into it: the wrapper is a free
        # function in the CUDA unit, where the symbol the stride is written in is not in scope. The
        # host tasklet is where it is, so the tasklet evaluates it and passes the number down.
        stride_param = ", long long __ar_stride" if gathers else ""
        prototype = (
            f"DACE_EXPORTED gpuError_t __dace_argreduce_{idstr}(const {vt} *__ar_in{stride_param}, "
            f"{vt} *__ar_val, int64_t *__ar_idx, long long __ar_items, gpuStream_t __ar_stream);"
        )
        operand = (
            (f"::dace::cub::gather_iterator<::dace::cub::{_TRANSFORM_CUB[node.transform]}>(__ar_in, __ar_stride)")
            if gathers
            else "__ar_in"
        )

        parent_sdfg.append_global_code(prototype + "\n")
        parent_sdfg.append_global_code(
            f"{prototype}\n"
            f"gpuError_t __dace_argreduce_{idstr}(const {vt} *__ar_in{stride_param}, {vt} *__ar_val, "
            f"int64_t *__ar_idx, long long __ar_items, gpuStream_t __ar_stream) {{\n"
            # No ``DACE_GPU_CHECK`` in this body: the macro reports through ``__state``, which a
            # free function in the CUDA unit does not have. The status is returned to the host
            # tasklet instead, and the ``DACE_GPU_CHECK`` around the call there reports it.
            f"    return ::dace::cub::arg_reduce<::dace::cub::{_OP_TAG[node.op, node.tie]}>("
            f"{operand}, __ar_val, __ar_idx, __ar_items, __ar_stream);\n"
            f"}}\n",
            "cuda",
        )

        items = sym2cpp(_count(in_edge))
        stride_arg = f", {sym2cpp(step)}" if gathers else ""
        val_out = "&__ar_val" if val_edge is not None else "nullptr"
        code = (
            (f"{vt} __ar_val;\n" if val_edge is not None else "") + f"int64_t __ar_idx;\n"
            f"DACE_GPU_CHECK(__dace_argreduce_{idstr}(_in{stride_arg}, {val_out}, &__ar_idx, "
            f"{items}, __dace_current_stream));\n"
            + ("_out_val = __ar_val;\n" if val_edge is not None else "")
            + "_out_idx = __ar_idx;"
        )
        return nodes.Tasklet(
            label=f"{node.label}_cuda",
            inputs={"_in": dace.pointer(in_dtype)},
            outputs=dict.fromkeys(("_out_val", "_out_idx") if val_edge is not None else ("_out_idx",)),
            code=code,
            language=dace.dtypes.Language.CPP,
        )


def takes_over(op: str, last: bool, dtype: dace.dtypes.typeclass, value: str, held: str) -> str:
    """Whether ``value`` replaces the extreme ``held``, as Python: the guard of the sequential source. Complex values
    order by their real part, then by their imaginary part, as in ``dace/arg_reduction.h``."""
    if not dtype.is_complex():
        return f"{value} {_OP_CPP[op]}{'=' if last else ''} {held}"
    real, imag = (f"{value}.{part}() {_OP_CPP[op]} {held}.{part}()" for part in ("real", "imag"))
    strict = f"({real} or ({value}.real() == {held}.real() and {imag}))"
    return f"({strict} or {value} == {held})" if last else strict


def add_block_extreme(
    state: dace.SDFGState,
    label: str,
    idstr: str,
    op: str,
    last: bool,
    count: symbolic.SymbolicType,
    reads: Callable[[str], dict[str, Memlet]],
    value: str,
    seeds: Callable[[str], str],
    results: dict[str, str],
    selected: str | None = None,
) -> tuple[nodes.MapExit, dict[str, nodes.AccessNode]]:
    """Add the search for the extreme of ``value(i) for i in range(count)`` and its position by one thread block to
    ``state``. Each lane keeps the first (``last``: the last) extreme of every ``BLOCK_LANES``-th element, and
    ``gpucub::BlockReduce`` folds the lanes' (value, position) pairs with the same tie rule. A lane that took nothing
    holds position ``-1`` and loses every fold.

    :param reads: The connectors of ``value`` and ``selected`` and their memlets, given the name of the index ``i``.
    :param value: The element as Python over these connectors.
    :param seeds: Whether element ``__x`` may be a lane's first, as Python, given the name of ``i``.
    :param results: The container of the extreme (``__ar_v``) and of its position (``__ar_i``): an array of one
                    element, or a register scalar of the lane map. The position is required.
    :param selected: Whether the search considers the element at all, as Python.
    :return: The exit of the lane map, and the access node of each result.
    """
    sdfg = state.sdfg
    count = symbolic.pystr_to_symbolic(count)
    entry, exit_node = add_block_lane_map(state, f"{label}_block_lanes", BLOCK_LANES, used=[count])
    (lane,) = entry.map.params
    (index,) = free_parameters(["__element"], [*sdfg.arrays.values(), count])
    memlets = reads(index)
    operands = list(dict.fromkeys(required(memlet.data) for memlet in memlets.values()))
    position_type = sdfg.arrays[results["__ar_i"]].dtype
    value_type = sdfg.arrays[operands[0]].dtype

    # What one lane does: a loop that carries the extreme so far, which no reduction of one value expresses
    share = dace.SDFG(f"{label}_lane_share")
    for name in operands:
        desc = copy.deepcopy(sdfg.arrays[name])
        desc.transient = False
        share.add_datadesc(name, desc)
    held = {}
    for name, dtype in (("_lane_value", value_type), ("_lane_position", position_type)):
        sdfg.add_scalar(name, dtype, dace.dtypes.StorageType.Register, transient=True)
        share.add_scalar(name, dtype, dace.dtypes.StorageType.Register)
        held[name] = Memlet(f"{name}[0]")
    best = {"__v": held["_lane_value"], "__i": held["_lane_position"]}
    better = takes_over(op, last, value_type, "__x", "__v")
    take = f"({better}) if __i >= 0 else ({seeds(index)})"
    code = (
        f"__x = {value}\n"
        f"__take = {take if selected is None else f'({selected}) and ({take})'}\n"
        f"__nv = __x if __take else __v\n"
        f"__ni = {index} if __take else __i"
    )
    step = tasklet_state(share, "step", code, {**memlets, **best}, dict(zip(("__nv", "__ni"), best.values())))
    loop = counted_loop("share", index, lane, symbolic.symstr(count), str(BLOCK_LANES))
    chain(loop, [step])
    chain(share, [tasklet_state(share, "nothing_taken", "__v = 0\n__i = -1", {}, best), loop])

    nested = state.add_nested_sdfg(share, operands, list(held))
    for name in operands:
        whole = Memlet.from_array(name, sdfg.arrays[name])
        state.add_memlet_path(state.add_read(name), entry, nested, dst_conn=name, memlet=whole)

    pair = f"dace::arg_pair<{value_type.ctype}, {position_type.ctype}>"
    combine = f"dace::arg_{op}{'_last' if last else ''}_combine"
    fold = (
        f"[] (const {pair} &__arl, const {pair} &__arr) {{ return __arl.__ar_i < 0 ? __arr : "
        f"(__arr.__ar_i < 0 ? __arl : {combine}(__arl, __arr)); }}"
    )
    scalar = {field: isinstance(sdfg.arrays[name], dace.data.Scalar) for field, name in results.items()}
    dtypes = {field: sdfg.arrays[name].dtype for field, name in results.items()}
    collective = state.add_tasklet(
        f"{label}_block_argreduce",
        {"__lane_v", "__lane_i"},
        {f"__block{field}": dtypes[field] if scalar[field] else dace.pointer(dtypes[field]) for field in results},
        f"{pair} __ar_best = {{__lane_v, __lane_i}};\n"
        + block_allreduce_code(idstr, pair, BLOCK_LANES, "__ar_best", fold, "__ar_best")
        + "".join(f"\n__block{field}{'' if scalar[field] else '[0]'} = __ar_best.{field};" for field in results),
        language=dace.dtypes.Language.CPP,
    )
    for conn, name in (("__lane_v", "_lane_value"), ("__lane_i", "_lane_position")):
        register = state.add_access(name)
        state.add_edge(nested, name, register, None, copy.deepcopy(held[name]))
        state.add_edge(register, None, collective, conn, copy.deepcopy(held[name]))
    written = {}
    for field, name in results.items():
        written[field] = state.add_write(name)
        scopes = [] if scalar[field] else [exit_node]
        memlet = Memlet(f"{name}[0]")
        state.add_memlet_path(collective, *scopes, written[field], src_conn=f"__block{field}", memlet=memlet)
    return exit_node, written


@library.expansion
class ExpandArgReduceCUDABlock(ExpandTransformation):
    """In-kernel lowering: one thread block scans the slice, then ``gpucub::BlockReduce`` folds the pairs.

    Each lane keeps the first (``tie='last'``: the last) extreme of its block-strided elements; the pair fold
    breaks ties the same way (``dace::arg_max_combine``), so the answer is the sequential one. A lane past the end
    holds index ``-1`` and loses every fold. A NaN past position 0 does not start a lane, as the loop never takes
    one. Every lane receives both answers.
    """

    runs_inside_kernel = True
    environments: list[type] = []

    @staticmethod
    def expansion(node: "ArgReduce", parent_state: dace.SDFGState, parent_sdfg: dace.SDFG) -> dace.SDFG:
        if not ExpandArgReduceCUDABlock.environments:
            ExpandArgReduceCUDABlock.environments = [BlockCollectives]
        node.validate(parent_sdfg, parent_state)
        edges = {e.dst_conn: e for e in parent_state.in_edges(node)}
        edges.update({e.src_conn: e for e in parent_state.out_edges(node)})
        nsdfg = dace.SDFG(f"{node.label}_block")
        for conn, edge in edges.items():
            operand_array(nsdfg, conn, edge, parent_sdfg)
        if "_out_val" not in edges:
            node.remove_out_connector("_out_val")
        in_desc = nsdfg.arrays["_in"]
        if len(in_desc.shape) != 1:
            raise NotImplementedError(f"ArgReduce(CUDA (block)): {node.label} reads a {len(in_desc.shape)}-D slice")
        results = {"__ar_v": "_out_val", "__ar_i": "_out_idx"}
        add_block_extreme(
            nsdfg.add_state(f"{node.label}_block_state"),
            node.label,
            global_code_id(parent_sdfg, parent_state, node),
            node.op,
            node.tie == "last",
            _count(edges["_in"]),
            lambda index: {"__e": Memlet(f"_in[{index}]")},
            TRANSFORM_PY[node.transform].format("__e"),
            # A NaN at position 0 is the seed of the sequential source, any other is never taken
            lambda index: f"{index} == 0 or __x == __x",
            {field: name for field, name in results.items() if name in edges},
        )
        return nsdfg


@library.expansion
class ExpandArgReduceAuto(ExpandTransformation):
    """Picks ``CPU``, ``CUDA`` or ``pure`` from the node's schedule (:func:`schedule_dispatch`)."""

    environments: list[type] = []

    @staticmethod
    def expansion(node: "ArgReduce", parent_state: dace.SDFGState, parent_sdfg: dace.SDFG):
        return schedule_dispatch(node, parent_state)


@library.node
class ArgReduce(nodes.LibraryNode):
    """Argmax / argmin over ``_in`` -> ``_out_val`` (value) + ``_out_idx`` (index).

    :cvar implementations: ``"Auto"`` (picks by schedule), ``"pure"`` (sequential scan as SDFG
        components), ``"CPU"`` (OpenMP pair reduction) and ``"CUDA"`` (CUB ArgMax/ArgMin).
        ``default_implementation = "Auto"``.
    """

    #: Its expansions read the operand from the memlet subset with its unit dimensions dropped
    operand_subsets = "squeeze"

    implementations = {
        "Auto": ExpandArgReduceAuto,
        "pure": ExpandArgReducePure,
        "sequential": single_core_expansion(ExpandArgReducePure),
        "CPU": ExpandArgReduceCPU,
        "CUDA": ExpandArgReduceCUDA,
        "CUDA (block)": ExpandArgReduceCUDABlock,
    }
    default_implementation = "Auto"

    #: Both answers are HOST scalars in every expansion, the CUDA one included: CUB leaves its
    #: result in device scratch and the wrapper copies it back before writing them.
    host_connectors = frozenset({"_out_val", "_out_idx"})

    op = properties.Property(
        dtype=str, default="max", choices={"max", "min"}, desc="Reduction kind: 'max' (argmax) or 'min' (argmin)."
    )

    transform = properties.Property(
        dtype=str,
        default="",
        choices=set(_TRANSFORM_CPP),
        desc="Unary function applied to each element as it is read ('' = none). Lets a caller "
        "arg-reduce over f(a[...]) without materialising f(a[...]) first.",
    )

    tie = properties.Property(
        dtype=str,
        default="first",
        choices={"first", "last"},
        desc="Which of equal extremes wins: 'first' (a strict `>` / `<` loop guard) or 'last' (a non-strict "
        "`>=` / `<=` one).",
    )

    def __init__(
        self, name: str, op: str = "max", transform: str = "", location: str | None = None, tie: str = "first"
    ):
        if op not in _OP_CPP:
            raise ValueError(f"ArgReduce: op must be 'max' or 'min', got {op!r}")
        if transform not in _TRANSFORM_CPP:
            raise ValueError(f"ArgReduce: transform must be one of {sorted(_TRANSFORM_CPP)}, got {transform!r}")
        if tie not in ("first", "last"):
            raise ValueError(f"ArgReduce: tie must be 'first' or 'last', got {tie!r}")
        super().__init__(name, location=location, inputs={"_in"}, outputs=OrderedSet(("_out_val", "_out_idx")))
        self.op = op
        self.transform = transform
        self.tie = tie

    def validate(self, sdfg: dace.SDFG, state: dace.SDFGState) -> None:
        """Require ``_in`` and ``_out_idx``; ``_out_val`` is optional.

        An arg-reduce is asked for its INDEX -- ``np.argmax`` returns only that, and a lifted
        ``if a[i] > best`` loop whose value carrier is dead afterwards produces only ``_out_idx``.
        Demanding both would force such a caller to materialize a value nothing reads.
        """
        in_conns = {e.dst_conn for e in state.in_edges(self) if e.dst_conn is not None}
        out_conns = {e.src_conn for e in state.out_edges(self) if e.src_conn is not None}
        if in_conns != {"_in"}:
            raise ValueError(f"{self.label}: ArgReduce requires exactly one input '_in', got {sorted(in_conns)}")
        if "_out_idx" not in out_conns or not out_conns <= {"_out_val", "_out_idx"}:
            raise ValueError(
                f"{self.label}: ArgReduce requires output '_out_idx' and allows '_out_val', got {sorted(out_conns)}"
            )
        # The scan's trip count is the input memlet's volume, and a dynamic memlet's volume is an
        # upper bound (0 when unknown) rather than a count -- reject it here instead of silently
        # scanning the wrong number of elements.
        in_edge = next(e for e in state.in_edges(self) if e.dst_conn == "_in")
        if in_edge.data.dynamic:
            raise ValueError(f"{self.label}: ArgReduce reduces a fixed slice, so '_in' cannot be a dynamic memlet")
