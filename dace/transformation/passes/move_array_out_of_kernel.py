# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Move kernel-local arrays that a GPU kernel cannot allocate out of the kernel.

A GPU kernel can neither allocate device-global memory nor hold a symbolically sized or large array in registers;
the CUDA code generator refuses both ("Dynamic allocation of registers not allowed"). Running this pass before GPU
code generation keeps such SDFGs compilable: each such array becomes one ``GPU_Global`` buffer allocated outside the
kernel, with one disjoint slice per GPU thread, and an array small enough for registers is demoted to them instead.
"""

import ast
import copy
import itertools
import logging
import numbers
import re
import warnings
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import sympy
from ordered_set import OrderedSet

from dace import SDFG, SDFGState, dtypes, properties, subsets, symbolic, utils
from dace import data as dt
from dace.codegen.python.kernel import KERNEL_STORAGES, holds_tile_ops, indexed_at_run_time
from dace.codegen.tile_kernels import is_tile_kernel
from dace.config import Config
from dace.libraries.linalg.nodes.tensordot import TensorDot
from dace.libraries.linalg.nodes.ttranspose import TensorTranspose
from dace.libraries.standard.block_reduce import has_literal_capacity
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES, host_storages
from dace.libraries.standard.nodes.reduce import Reduce
from dace.memlet import Memlet
from dace.sdfg import dealias, is_devicelevel_gpu, nodes, propagation
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge, SubgraphView
from dace.sdfg.replace import replace_properties_dict
from dace.sdfg.scope import allocating_scope_level, common_parent_scope
from dace.sdfg.state import LoopRegion
from dace.transformation import helpers
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.length_one_array_scalar_conversion import rewrite_code_slots

logger = logging.getLogger(__name__)

# Maps whose iterations each own a slice. Dynamic thread-block maps share threads between iterations.
SLICE_SCHEDULES = (*dtypes.GPU_KERNEL_SCHEDULES, dtypes.ScheduleType.GPU_ThreadBlock)

Scope = tuple[nodes.MapEntry, SDFGState]
Dim = tuple[symbolic.SymbolicType, symbolic.SymbolicType, symbolic.SymbolicType]
Prefix = list[Dim]
ScopeDict = dict[nodes.Node, nodes.EntryNode | None]


class LiftedLayout(NamedTuple):
    shape: list[symbolic.SymbolicType]
    strides: list[symbolic.SymbolicType]
    total_size: symbolic.SymbolicType
    offset: list[int]


class Level(NamedTuple):
    entry: nodes.MapEntry
    params: list[symbolic.symbol]


class Hop(NamedTuple):
    """One nested-SDFG boundary the array is passed out through."""

    node: nodes.NestedSDFG
    state: SDFGState
    levels: list[Level]
    exits: list[nodes.ExitNode]
    desc: dt.Array


def tile_extent(max_elem: symbolic.SymbolicType, min_elem: symbolic.SymbolicType) -> symbolic.SymbolicType:
    """Per-iteration extent of an inner-map range; a ``Min``-bounded tile yields its static width."""
    if isinstance(max_elem, sympy.Min):
        for arg in max_elem.args:
            diff = symbolic.simplify(arg - min_elem)
            if diff.is_Integer and diff >= 0:
                return diff + 1
    return max_elem + 1 - min_elem


def fits_registers(desc: dt.Data, register_limit: int) -> bool:
    """A constant size of at most ``register_limit`` elements; persistent and external arrays outlive a thread."""
    if desc.lifetime.outlives_call:
        return False
    total = desc.total_size
    return isinstance(total, numbers.Integral) and total <= register_limit


def array_limit(sdfg: SDFG, register_limit: int) -> int:
    """``register_limit``, or for an SDFG whose arrays hold a literal capacity, one a thread owns, its stack budget."""
    owned = any(has_literal_capacity(desc) for desc in sdfg.arrays.values())
    return max(register_limit, THREAD_CAPACITY) if owned else register_limit


def is_move_candidate(desc: dt.Data, register_limit: int) -> bool:
    """A transient array a kernel cannot declare as is: ``GPU_Global``, or a ``Register`` array of symbolic size or
    larger than ``register_limit``."""
    # A view or reference names other memory, set by its connector, rather than owning any
    if not isinstance(desc, dt.Array) or isinstance(desc, (dt.View, dt.Reference)) or not desc.transient:
        return False
    if desc.storage == dtypes.StorageType.GPU_Global:
        return True
    return desc.storage == dtypes.StorageType.Register and not fits_registers(desc, register_limit)


def enclosing_entries(
    sdict: ScopeDict, scope: nodes.EntryNode | None, stop: nodes.EntryNode | None
) -> list[nodes.EntryNode]:
    """``scope`` and the scopes around it in its state, innermost first, ending at ``stop`` if given."""
    entries = []
    while scope is not None:
        entries.append(scope)
        if scope is stop:
            break
        scope = sdict[scope]
    return entries


def slicing(entries: list[nodes.EntryNode]) -> list[nodes.MapEntry]:
    """The maps of ``entries`` that give each iteration a slice, outermost first."""
    return [
        e
        for e in reversed(entries)
        if isinstance(e, nodes.MapEntry)
        and e.map.schedule in SLICE_SCHEDULES
        and not dtypes.is_dynamic_thread_block(e.map.schedule)
    ]


def make_levels(sdfg: SDFG, state: SDFGState, entries: list[nodes.MapEntry]) -> list[Level]:
    levels = []
    for entry in entries:
        types = entry.new_symbols(sdfg, state, {})
        levels.append(Level(entry, [symbolic.symbol(p, types[p]) for p in entry.map.params]))
    return levels


def slope_of(extent: symbolic.SymbolicType, param: sympy.Symbol) -> symbolic.SymbolicType:
    """``d extent / d param``, each ``Heaviside`` (what differentiating ``Max(0, p + 1)`` leaves) a fresh non-negative
    symbol, so the slope of a clamped extent still has a sign."""
    return sympy.diff(extent, param).replace(sympy.Heaviside, lambda *args: sympy.Dummy(nonnegative=True))


def bound_by_levels(desc: dt.Array, levels: list[Level]) -> None:
    """Size every extent of ``desc`` that grows (shrinks) with a parameter of ``levels`` by that parameter's last
    (first) value, so one slice per iteration holds what any iteration needs (``tmp[i + 1]`` under ``map[0:N]``
    takes ``N``). An extent that neither grows nor shrinks keeps the parameter, and the lift then refuses it."""
    shape = [symbolic.pystr_to_symbolic(extent) for extent in desc.shape]
    # Innermost first: an inner range that names an outer parameter is bounded in turn by the outer level
    for level in reversed(levels):
        rng = level.entry.map.range
        for param, first, last in zip(level.entry.map.params, rng.min_element(), rng.max_element(), strict=True):
            for k, extent in enumerate(shape):
                found = next((s for s in extent.free_symbols if str(s) == param), None)
                slope = slope_of(extent, found) if found is not None else None
                if slope is not None and slope.is_nonnegative:
                    shape[k] = extent.subs(found, last)
                elif slope is not None and slope.is_nonpositive:
                    shape[k] = extent.subs(found, first)
    desc.set_shape(shape)


def bound_by_loops(desc: dt.Array, states: list[SDFGState]) -> dict[sympy.Symbol, symbolic.SymbolicType]:
    """Size the extents of ``desc`` that name the variable of a loop around all of ``states``, in one SDFG inside the
    kernel, for the loop's largest one: its iterations reuse one slice, as those of a sequential map do
    (:func:`bound_by_levels`).

    :returns: The value each bounded loop variable took.
    """
    facts = states[0].sdfg.facts()
    others = [loop_analysis.enclosing_loops(state) for state in states[1:]]
    shape = [symbolic.pystr_to_symbolic(extent) for extent in desc.shape]
    bound: dict[sympy.Symbol, symbolic.SymbolicType] = {}
    # Innermost first: an inner range that names an outer variable is bounded in turn by the outer loop
    for loop in loop_analysis.enclosing_loops(states[0]):
        variable = next((s for extent in shape for s in extent.free_symbols if str(s) == loop.loop_variable), None)
        rng = loop_analysis.loop_range(loop)
        if variable is None or rng is None or any(loop not in loops for loops in others):
            continue
        signs = {slope_sign(extent, variable, facts) for extent in shape} - {0}
        start, end, step = rng
        if len(signs) != 1 or None in signs or not (step.is_positive or step.is_negative):
            continue
        value = end if (signs.pop() > 0) == bool(step.is_positive) else start
        shape = [extent.subs(variable, value) for extent in shape]
        bound = {name: before.subs(variable, value) for name, before in bound.items()} | {variable: value}
    desc.set_shape(shape)
    return bound


def level_prefix(levels: list[Level], chain: list[nodes.MapEntry]) -> Prefix:
    """Leading subset of an access inside ``chain``: its own iteration of a level it is in, the whole level otherwise."""
    prefix: Prefix = []
    for level in levels:
        rng = level.entry.map.range
        inside = level.entry in chain
        for param, (start, end, step), origin in zip(level.params, rng, rng.min_element(), strict=True):
            if inside:
                index = slot(param - origin, step)
                prefix.append((index, index, sympy.S.One))
            elif step == 1:
                prefix.append((start - origin, end - origin, step))
            else:
                prefix.append((slot(start - origin, step), slot(end - origin, step), sympy.S.One))
    return prefix


def exact_form(expr: symbolic.SymbolicType) -> symbolic.SymbolicType:
    """The exact form of a ``SymExpr``. ``int_floor`` is a sympy function and cannot take the pair."""
    return expr.expr if isinstance(expr, symbolic.SymExpr) else expr


def approximate_form(expr: symbolic.SymbolicType) -> symbolic.SymbolicType:
    return expr.approx if isinstance(expr, symbolic.SymExpr) else expr


def slot(offset: symbolic.SymbolicType, step: symbolic.SymbolicType) -> symbolic.SymbolicType:
    """The slot of the iteration ``offset`` past a level's first one: one slot per iteration, also for a strided level
    (a tile grid), whose slots would otherwise leave ``step - 1`` unused between two."""
    # A tiled bound is a ``SymExpr`` (exact end, over-approximation). sympy cannot construct ``int_floor`` from it.
    if isinstance(offset, symbolic.SymExpr) or isinstance(step, symbolic.SymExpr):
        return symbolic.SymExpr(
            slot(exact_form(offset), exact_form(step)), slot(approximate_form(offset), approximate_form(step))
        )
    return offset if step == 1 else symbolic.py_floor(offset, step)


def single_point(prefix: Prefix, label: str, name: str) -> list[str]:
    """The one slice index ``prefix`` names.

    :raises NotImplementedError: ``prefix`` spans several slices, so ``label`` has no single index into ``name``.
    """
    if any(begin != end for begin, end, step in prefix):
        raise NotImplementedError(f"{label} reads '{name}' outside the kernel levels it is lifted by")
    return [symbolic.symstr(begin) for begin, end, step in prefix]


class SubscriptPrefixer(ast.NodeTransformer):
    """Prepend fixed leading index expressions to every subscript of one array name."""

    __slots__ = ("array_name", "changed", "prefix")

    def __init__(self, array_name: str, prefix: list[str]):
        self.array_name = array_name
        self.prefix = [ast.parse(expr, mode="eval").body for expr in prefix]
        self.changed = False

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.value, ast.Name) and node.value.id == self.array_name:
            existing = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
            node.slice = ast.Tuple(elts=copy.deepcopy(self.prefix) + existing, ctx=ast.Load())
            self.changed = True
        return node


def prepend_subscript_indices(code: str, array_name: str, prefix: list[str]) -> str:
    """``code`` with ``prefix`` prepended to each ``array_name`` subscript; code that is not Python stays."""
    if array_name not in code:
        return code
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    prefixer = SubscriptPrefixer(array_name, prefix)
    tree = prefixer.visit(tree)
    # Unparsing reformats, so untouched code is returned as it came.
    return ast.unparse(ast.fix_missing_locations(tree)) if prefixer.changed else code


def needs_prefix(tasklet: nodes.Tasklet, name: str) -> bool:
    """Whether ``tasklet``'s Python body subscripts the array ``name`` directly.

    :raises NotImplementedError: A non-Python body subscripts ``name``; only Python bodies can be rewritten.
    """
    if name in tasklet.in_connectors or name in tasklet.out_connectors:
        return False
    if not re.search(rf"\b{re.escape(name)}\s*\[", tasklet.code.as_string):
        return False
    if tasklet.language is not dtypes.Language.Python:
        raise NotImplementedError(f"Tasklet {tasklet.label} subscripts '{name}' in {tasklet.language.name}")
    return True


def start_of(subset: subsets.Range, other: dt.Data) -> subsets.Range | None:
    """The elements of ``subset``'s size from the start of ``other``, in ``other``'s rank (a row of a matrix reaches
    a vector without its unit dimension); ``None`` where dropping the unit dimensions does not reach that rank."""
    window = subsets.Range([(0, size - 1, 1) for size in subset.size()])
    if len(window) != len(other.shape):
        window.squeeze(offset=False)
    return window if len(window) == len(other.shape) else None


def unnamed_window(memlet: Memlet, desc: dt.Array) -> subsets.Range:
    """The elements of ``desc`` that a copy reads or writes when its ``memlet`` names only the other side: the whole
    array if the copy has its size, else the start of it.

    :raises NotImplementedError: The copy has another rank than ``desc``, and not its size.
    """
    whole = subsets.Range.from_array(desc)
    if memlet.subset.num_elements() == whole.num_elements():
        return whole
    window = start_of(memlet.subset, desc)
    if window is None:
        raise NotImplementedError(f"The copy {memlet} does not say which elements of an array {desc.shape} it moves")
    return window


def prefix_memlet(state: SDFGState, edge: MultiConnectorEdge, name: str, prefix: Prefix) -> None:
    memlet = edge.data
    # The axes a reduction folds count the dimensions of what it reads, which now start with the kernel's
    if memlet.data == name and isinstance(edge.dst, Reduce) and edge.dst.axes is not None:
        edge.dst.axes = [axis + len(prefix) for axis in edge.dst.axes]
    if memlet.data == name:
        # A copy naming one side only reaches the start of the other; stated now, the other side's lift (a later
        # call) must not size it from this subset once it has gained the prefix
        if (
            memlet.other_subset is None
            and isinstance(edge.src, nodes.AccessNode)
            and isinstance(edge.dst, nodes.AccessNode)
        ):
            other = edge.src if edge.dst.data == name else edge.dst
            memlet.other_subset = start_of(memlet.subset, state.sdfg.arrays[other.data])
        memlet.subset = subsets.Range(prefix + memlet.subset.ndrange())
    elif isinstance(edge.dst, nodes.AccessNode) and edge.dst.data == name:
        written = memlet.dst_subset or unnamed_window(memlet, state.sdfg.arrays[name])
        memlet.dst_subset = subsets.Range(prefix + written.ndrange())
    elif isinstance(edge.src, nodes.AccessNode) and edge.src.data == name:
        read = memlet.src_subset or unnamed_window(memlet, state.sdfg.arrays[name])
        memlet.src_subset = subsets.Range(prefix + read.ndrange())


def innermost_edges(state: SDFGState, name: str) -> list[MultiConnectorEdge]:
    """Edges of ``name`` that start a memlet path; propagation derives the rest of each path from them."""

    def names(edge: MultiConnectorEdge) -> bool:
        ends = (edge.src, edge.dst)
        return edge.data.data == name or any(isinstance(n, nodes.AccessNode) and n.data == name for n in ends)

    return [
        edge
        for edge in state.edges()
        if not edge.data.is_empty()
        and not isinstance(edge.src, nodes.ExitNode)
        and not isinstance(edge.dst, nodes.EntryNode)
        and names(edge)
    ]


def refuse_control_flow_reads(sdfg: SDFG, name: str) -> None:
    """:raises NotImplementedError: Control flow of ``sdfg`` subscripts ``name``, which varies per GPU thread."""
    pattern = re.compile(rf"\b{re.escape(name)}\s*\[")

    def check(code: str) -> str:
        if pattern.search(code):
            raise NotImplementedError(f"Control flow of {sdfg.name} reads '{name}', which varies per GPU thread")
        return code

    rewrite_code_slots(sdfg, check)


def prepend_levels(desc: dt.Array, levels: list[nodes.MapEntry]) -> tuple[list[symbolic.SymbolicType], list[int]]:
    """Shape and offset of ``desc`` with one leading dimension per parameter of ``levels`` (innermost first)."""
    shape, offset = list(desc.shape), list(desc.offset)
    for level in levels:
        rng = level.map.range
        shape = [
            tile_extent(mx, mn) if step == 1 else symbolic.int_ceil(tile_extent(mx, mn), step)
            for mx, mn, (_, _, step) in zip(rng.max_element(), rng.min_element(), rng, strict=True)
        ] + shape
        offset = [0] * len(level.map.params) + offset
    return shape, offset


def lifted_strides(
    shape: list[symbolic.SymbolicType], own: dt.Array, coalesced: bool
) -> tuple[list[symbolic.SymbolicType], symbolic.SymbolicType]:
    """Packed strides and size of ``shape``, ``own``'s shape with leading map dimensions. Coalesced, the map
    dimensions vary fastest, the last (``threadIdx.x``) innermost; contiguous, slowest, so one iteration's slice is
    consecutive. The own axes keep their C or Fortran order.

    :raises NotImplementedError: ``own`` is neither packed-C nor packed-Fortran.
    """
    if own.is_packed_c_strides():
        own_order = list(reversed(range(len(own.shape))))
    elif own.is_packed_fortran_strides():
        own_order = list(range(len(own.shape)))
    else:
        raise NotImplementedError(f"Cannot lift {own}: only packed C or Fortran strides are supported.")
    prepended = len(shape) - len(own.shape)
    # ``strides_from_layout`` takes dimensions innermost-first
    own_dims, mapped = [d + prepended for d in own_order], list(reversed(range(prepended)))
    full = own.clone()
    full.set_shape(shape)
    strides, total_size = full.strides_from_layout(*(mapped + own_dims if coalesced else own_dims + mapped))
    return list(strides), total_size


def lifted_layout(desc: dt.Array, levels: list[nodes.MapEntry], coalesced: bool = False) -> LiftedLayout:
    """``desc`` with one leading dimension per GPU map parameter: ``gpu_A[64]`` under ``map[0:128, 0:32]`` becomes
    ``[128, 32, 64]`` indexed ``gpu_A[x, y, :]``, strides ``[32, 1, 4096]`` coalesced or ``[2048, 64, 1]`` contiguous.

    :param levels: GPU map entries between the array and the kernel exit, innermost first.
    """
    shape, offset = prepend_levels(desc, levels)
    strides, total_size = lifted_strides(shape, desc, coalesced)
    return LiftedLayout(shape, strides, total_size, offset)


def apply_layout(desc: dt.Array, layout: LiftedLayout) -> None:
    desc.set_shape(layout.shape, strides=layout.strides, total_size=layout.total_size, offset=layout.offset)


def deepest_chain(name: str, chains: list[list[nodes.MapEntry]]) -> int:
    """Index of the deepest of ``chains``, which every other chain must prefix."""
    deepest = max(range(len(chains)), key=lambda k: len(chains[k]))
    for chain in chains:
        if chain != chains[deepest][: len(chain)]:
            raise NotImplementedError(f"Cannot lift '{name}': it is accessed under sibling GPU maps")
    return deepest


@dataclass(slots=True)
class LiftPlan:
    """What lifting one transient rewrites, computed before anything changes."""

    name: str
    owner: SDFG
    desc: dt.Array
    kernel: Scope
    levels: list[Level]
    layout: LiftedLayout
    edits: list[tuple[SDFGState, MultiConnectorEdge, Prefix, nodes.EntryNode | None]]
    tasklets: list[tuple[nodes.Tasklet, list[str]]]
    hops: list[Hop]
    bounds: list["ExtentBound"] = field(default_factory=list)
    #: The value of each loop variable of the owner that sizes the array for all iterations.
    loops: dict[sympy.Symbol, symbolic.SymbolicType] = field(default_factory=dict)


def plan_owner_edits(plan: LiftPlan, sdicts: dict[SDFGState, ScopeDict], stop: nodes.MapEntry | None) -> None:
    """Index every innermost access of the owner by its slice. A nest below takes a one-slice memlet, which
    ``dealias.convert_legacy_nested_sdfgs`` then widens to the whole lifted array."""
    name = plan.name
    for state, sdict in sdicts.items():
        for edge in innermost_edges(state, name):
            scope = edge.src if isinstance(edge.src, nodes.EntryNode) else sdict[edge.src]
            prefix = level_prefix(plan.levels, slicing(enclosing_entries(sdict, scope, stop)))
            for nest in (n for n in (edge.src, edge.dst) if isinstance(n, nodes.NestedSDFG)):
                single_point(prefix, f"Nest {nest.label}", name)
            # An access that neither enters nor leaves a scope names one slice; above a slicing level it would span all
            if not (
                edge.data.is_empty() or isinstance(edge.dst, nodes.EntryNode) or isinstance(edge.src, nodes.ExitNode)
            ):
                single_point(prefix, f"Memlet {edge.data} in {state.label}", name)
            plan.edits.append((state, edge, prefix, scope))
        for node in state.nodes():
            if isinstance(node, nodes.Tasklet) and needs_prefix(node, name):
                chain = slicing(enclosing_entries(sdict, sdict[node], stop))
                plan.tasklets.append((node, single_point(level_prefix(plan.levels, chain), node.label, name)))


def assigns_symbol(sdfg: SDFG, name: str) -> bool:
    """Whether ``sdfg`` gives ``name`` its own value rather than reading one from its caller."""
    if any(isinstance(cfr, LoopRegion) and cfr.loop_variable == name for cfr in sdfg.all_control_flow_regions()):
        return True
    return any(name in edge.data.assignments for edge in sdfg.all_interstate_edges())


@dataclass(slots=True)
class ExtentBound:
    """A host symbol bounding an extent symbol assigned inside the kernel: ``max(0, container[index])`` over the
    kernel's iterations (the minimum, when ``lower``), ``container`` and ``index`` in the kernel SDFG's names. ``index`` reads the containers in
    ``reads`` (``row_bin[rows[b]]``) through their connectors, :func:`read_connector`."""

    symbol: str
    bound: str
    container: str
    index: list[str]
    dtype: dtypes.typeclass
    on_device: bool
    reads: list[str]
    folded: bool = False
    #: The bound is the minimum, for an extent that shrinks as the symbol grows.
    lower: bool = False


def read_connector(container: str) -> str:
    return f"__read_{container}"


def sdfg_chain(inner: SDFG, outer: SDFG) -> list[SDFG]:
    """``inner`` and its ancestors up to and including ``outer``, innermost first."""
    chain = [inner]
    while chain[-1] is not outer:
        chain.append(chain[-1].parent_sdfg)
    return chain


def kernel_assigned_read(hierarchy: list[SDFG], name: str) -> tuple[SDFG, str, str] | None:
    """The one element read ``name`` is assigned inside the kernel, as ``(sdfg, container, index)``; ``None`` if a
    nest assigns it anything else, or several values."""
    found: set[tuple[int, str]] = set()
    for depth, sdfg in enumerate(hierarchy[:-1]):
        if any(isinstance(cfr, LoopRegion) and cfr.loop_variable == name for cfr in sdfg.all_control_flow_regions()):
            return None
        found |= {
            (depth, edge.data.assignments[name])
            for edge in sdfg.all_interstate_edges()
            if name in edge.data.assignments
        }
    if len(found) != 1:
        return None
    depth, value = next(iter(found))
    expr = ast.parse(value.strip(), mode="eval").body
    if not isinstance(expr, ast.Subscript) or not isinstance(expr.value, ast.Name):
        return None
    return hierarchy[depth], expr.value.id, ast.unparse(expr.slice)


def bounded_in(hierarchy: list[SDFG], name: str) -> bool:
    """Whether the symbol ``name`` of ``hierarchy[0]`` takes its bound there: a nest of the kernel gives it its value
    and every nest in between hands it down under that name. Any other symbol is bounded where the array passes out of
    the nest that renames it or that a loop over it encloses, in the names used there (:func:`plan_hops`)."""
    for sdfg, outer in itertools.pairwise(hierarchy):
        if assigns_symbol(sdfg, name):
            return True
        node, state = sdfg.parent_nsdfg_node, sdfg.parent
        if str(node.symbol_mapping.get(name)) != name:
            return False
        if outer is not hierarchy[-1] and any(
            loop.loop_variable == name for loop in loop_analysis.enclosing_loops(state)
        ):
            return False
    return False


def spans_whole(node: nodes.NestedSDFG, inner: dt.Data, outer: dt.Data) -> bool:
    """Whether the nest ``node`` describes ``outer`` whole by its connector ``inner``: it then addresses the container
    as the parent does, whatever window its edge names."""
    mapping = symbolic.symbol_replacements(node.symbol_mapping)
    shape = [symbolic.replace_symbols(extent, mapping) for extent in inner.shape]
    return len(shape) == len(outer.shape) and all(map(dt.core.same_extent, shape, outer.shape))


def read_in_kernel_sdfg(
    hierarchy: list[SDFG], sdfg: SDFG, container: str, index: str
) -> tuple[str, list[symbolic.SymbolicType]] | None:
    """``container[index]`` read in ``sdfg`` (a nest of ``hierarchy``) in the names of ``hierarchy[-1]``: through
    every nest's input binding and symbol mapping; ``None`` when a nest is handed something other than an array
    window of the outer one. A nest that describes the container whole is handed its first element whatever window
    its edge names, so the index is the parent's; one that describes a slice indexes from the window's begin."""
    idx = [symbolic.pystr_to_symbolic(part) for part in index.split(",")] if index else []
    for inner in hierarchy[hierarchy.index(sdfg) : -1]:
        node, state = inner.parent_nsdfg_node, inner.parent
        bound = [e for e in state.in_edges(node) if e.dst_conn == container and not e.data.is_empty()]
        if len(bound) != 1 or not isinstance(bound[0].data.subset, subsets.Range):
            return None
        window = bound[0].data.subset
        outer_desc = state.sdfg.arrays.get(bound[0].data.data)
        if outer_desc is None or isinstance(outer_desc, dt.View) or len(window) != len(idx):
            return None
        mapping = {
            symbolic.pystr_to_symbolic(k): symbolic.pystr_to_symbolic(str(v)) for k, v in node.symbol_mapping.items()
        }
        whole = spans_whole(node, inner.arrays[container], outer_desc)
        shift = propagation.connector_offset_shift(inner.arrays[container], outer_desc, node.symbol_mapping)
        if shift is None or (not whole and any(shift)):
            return None
        offset = shift if whole else window.min_element()
        idx = [begin + symbolic.pystr_to_symbolic(i).subs(mapping) for begin, i in zip(offset, idx)]
        container = bound[0].data.data
    return container, idx


def inline_kernel_reads(
    hierarchy: list[SDFG], index: list[symbolic.SymbolicType], seen: tuple[str, ...] = ()
) -> tuple[list[str], OrderedSet[str]] | None:
    """``index`` as text in the names of ``hierarchy[-1]``, each symbol a nest assigns replaced by the one element
    read it is assigned (:func:`kernel_assigned_read`) through :func:`read_connector`, and the containers read;
    ``None`` if a nest assigns one anything else."""
    reads = OrderedSet()
    replacements = {}
    names = sorted({str(s) for i in index for s in symbolic.pystr_to_symbolic(i).free_symbols})
    for name in names:
        if not any(assigns_symbol(sdfg, name) for sdfg in hierarchy[:-1]):
            continue
        read = kernel_assigned_read(hierarchy, name) if name not in seen else None
        located = read and read_in_kernel_sdfg(hierarchy, *read)
        inner = located and inline_kernel_reads(hierarchy, located[1], (*seen, name))
        if not inner:
            return None
        reads.add(located[0])
        reads.update(inner[1])
        replacements[name] = f"{read_connector(located[0])}[{', '.join(inner[0])}]"
    text = [symbolic.symstr(i) for i in index]
    for name, value in replacements.items():
        text = [re.sub(rf"\b{re.escape(name)}\b", value, part) for part in text]
    return text, reads


def slope_sign(extent: symbolic.SymbolicType, symbol: sympy.Symbol, facts: symbolic.Facts) -> int | None:
    """``1`` if ``extent`` never shrinks as ``symbol`` grows, ``-1`` if it never grows, ``0`` if it does not name it,
    ``None`` if neither is provable. A ``Max``, ``Min`` or sum takes the sign its terms share."""
    if symbol not in extent.free_symbols:
        return 0
    if isinstance(extent, (sympy.Max, sympy.Min, sympy.Add)):
        signs = {slope_sign(term, symbol, facts) for term in extent.args} - {0}
        return signs.pop() if len(signs) == 1 else None
    slope = sympy.diff(extent, symbol)
    if symbolic.provably_nonnegative(slope, facts):
        return 1
    return -1 if symbolic.provably_nonnegative(-slope, facts) else None


def extent_bounds(
    desc: dt.Array, hierarchy: list[SDFG], kernel: Scope, planned: list[ExtentBound] | None = None
) -> list[ExtentBound] | None:
    """A host bound for every shape symbol of ``desc`` the kernel assigns, or ``None`` if one has none: each must be
    assigned one integer element read of data the kernel's SDFG holds in device memory or in memory the host code
    before the kernel reads (``count = counts[b]``). New bounds take names none of the ``planned`` ones has."""

    entry, state = kernel
    kernel_sdfg = state.sdfg
    result = []
    taken = OrderedSet((*kernel_sdfg.arrays, *kernel_sdfg.symbols, *(b.bound for b in planned or [])))
    facts = hierarchy[0].facts()
    for sym in sorted({str(s) for d in desc.shape for s in symbolic.pystr_to_symbolic(d).free_symbols}):
        if not bounded_in(hierarchy, sym):
            continue
        # The maximum of ``sym`` bounds an extent that grows with it, the minimum one that shrinks
        signs = {
            slope_sign(extent, symbolic.symbol(sym), facts) for extent in map(symbolic.pystr_to_symbolic, desc.shape)
        } - {0}
        if len(signs) != 1 or None in signs:
            return None
        lower = signs.pop() < 0
        read = kernel_assigned_read(hierarchy, sym)
        located = read and read_in_kernel_sdfg(hierarchy, *read)
        inlined = located and inline_kernel_reads(hierarchy, located[1])
        if not inlined:
            return None
        container = located[0]
        index, reads = inlined
        ctype = kernel_sdfg.arrays[container].dtype
        on_device = kernel_sdfg.arrays[container].storage in GPU_RESIDENT_STORAGES
        readable = GPU_RESIDENT_STORAGES if on_device else host_storages(entry, state)
        if not np.issubdtype(ctype.type, np.integer) or any(
            kernel_sdfg.arrays[name].storage not in readable for name in (container, *reads)
        ):
            return None
        # A fold before the launch cannot see what the kernel itself stores
        in_kernel = state.scope_subgraph(entry).data_nodes()
        if any(state.in_degree(n) > 0 and n.data in (container, *reads) for n in in_kernel):
            return None
        bound = f"{sym}_{'min' if lower else 'max'}"
        into_kernel = state.parent_graph.in_edges(state)
        if any(bound in e.data.assignments for e in into_kernel) and not any(b.bound == bound for b in result):
            # Already folded for an array this kernel lifted before
            result.append(
                ExtentBound(sym, bound, container, index, ctype, on_device, list(reads), folded=True, lower=lower)
            )
            continue
        bound = utils.find_new_name(bound, taken)
        taken.add(bound)
        result.append(ExtentBound(sym, bound, container, index, ctype, on_device, list(reads), lower=lower))
    return result


def split_off_writers(state: SDFGState, entry: nodes.MapEntry, names: OrderedSet[str]) -> None:
    """Move what writes ``names`` ahead of the kernel ``entry`` in ``state`` (a copy to the device) to a state before
    it, where a fold inserted between the two reads the written values."""
    upstream = sdutil.find_upstream_nodes(entry, state)
    writers = [n for n in state.data_nodes() if n in upstream and n.data in names and state.in_degree(n) > 0]
    if writers:
        helpers.state_fission(SubgraphView(state, writers))


def compute_bound(extent: ExtentBound, kernel: Scope) -> None:
    """Assign ``extent.bound`` before the kernel's state: the maximum, and at least 0, of the element read over the
    kernel's iterations (the minimum, and at most the type's largest value, when ``extent.lower``), folded where the
    data lives (a device map for device data)."""
    entry, kernel_state = kernel
    sdfg = kernel_state.sdfg
    split_off_writers(kernel_state, entry, OrderedSet((extent.container, *extent.reads)))
    storage = dtypes.StorageType.GPU_Global if extent.on_device else dtypes.StorageType.CPU_Heap
    schedule = dtypes.ScheduleType.GPU_Device if extent.on_device else dtypes.ScheduleType.Sequential
    fold, desc = sdfg.add_array(
        f"{extent.bound}_fold", [1], extent.dtype, storage=storage, transient=True, find_new_name=True
    )
    region = kernel_state.parent_graph
    seed_state = region.add_state_before(
        kernel_state, f"bound_{extent.bound}", is_start_block=region.start_block is kernel_state
    )
    seed_tasklet, seed_entry, seed_exit = seed_state.add_mapped_tasklet(
        f"seed_{extent.bound}",
        {"__s": "0:1"},
        {},
        f"o = {np.iinfo(extent.dtype.type).max if extent.lower else 0}",
        {"o": Memlet(f"{fold}[0]")},
        schedule=schedule,
        external_edges=True,
    )
    fold_state = region.add_state_after(seed_state, f"fold_{extent.bound}")
    params = dict(zip(entry.map.params, (f"{b}:{e}+1:{st}" for b, e, st in entry.map.range), strict=True))
    index = ", ".join(extent.index)
    if extent.reads:
        inputs = {
            read_connector(name): Memlet.from_array(name, sdfg.arrays[name])
            for name in OrderedSet((extent.container, *extent.reads))
        }
        code = f"o = {read_connector(extent.container)}[{index}]"
    else:
        inputs, code = {"v": Memlet(f"{extent.container}[{index}]")}, "o = v"
    fold_tasklet, fold_entry, fold_exit = fold_state.add_mapped_tasklet(
        f"fold_{extent.bound}",
        params,
        inputs,
        code,
        {"o": Memlet(f"{fold}[0]", wcr=f"lambda a, b: {'min' if extent.lower else 'max'}(a, b)")},
        schedule=schedule,
        external_edges=True,
    )
    source = fold
    if extent.on_device:
        default = tuple(int(size) for size in Config.get("compiler", "cuda", "default_block_size").split(","))
        seed_entry.map.schedule = seed_entry.map.schedule.replace(block_size=(1, 1, 1))
        fold_entry.map.schedule = fold_entry.map.schedule.replace(block_size=default)
        host, desc = sdfg.add_array(
            f"{extent.bound}_host",
            [1],
            extent.dtype,
            storage=dtypes.StorageType.CPU_Heap,
            transient=True,
            find_new_name=True,
        )
        written = next(e.dst for e in fold_state.out_edges(fold_exit))
        fold_state.add_nedge(written, fold_state.add_write(host), Memlet(f"{host}[0]"))
        source = host
    if extent.bound not in sdfg.symbols:
        sdfg.add_symbol(extent.bound, extent.dtype)
    for edge in region.in_edges(kernel_state):
        if edge.src is fold_state:
            edge.data.assignments[extent.bound] = f"{source}[0]"


def bind_bounds(plan: "LiftPlan") -> None:
    """Fold every new bound before the launch and pass each bound by name into every nest down to the owner."""
    for extent in plan.bounds:
        if not extent.folded:
            compute_bound(extent, plan.kernel)
    for sdfg in sdfg_chain(plan.owner, plan.kernel[1].sdfg)[:-1]:
        node = sdfg.parent_nsdfg_node
        for extent in plan.bounds:
            if extent.bound not in sdfg.symbols:
                sdfg.add_symbol(extent.bound, extent.dtype)
            node.symbol_mapping[extent.bound] = extent.bound


def size_known_at_launch(desc: dt.Array, kernel: Scope, folded: set[str]) -> bool:
    """Whether ``desc``, written in the symbols of the kernel's SDFG, names only symbols defined before the launch
    or ``folded`` there: an allocation made there cannot use a size the kernel computes."""
    entry, state = kernel
    defined = state.symbols_defined_at(entry)
    names = {str(s) for s in desc.free_symbols} - folded
    return all(n in defined for n in names) and not names & set(entry.map.params)


def plan_hops(plan: LiftPlan, inner: dt.Array, kernel_sdfg: SDFG) -> bool:
    """Plan the descriptor of every SDFG from the owner's parent up to the kernel's, starting from the lifted
    ``inner``; ``False`` if a shape names a symbol a nest computes or the launch cannot see."""
    kernel = plan.kernel[0]
    sdfg = plan.owner
    while sdfg is not kernel_sdfg:
        # Bounding by a sequential map below may name a symbol this nest assigns (``i`` of ``map[0:n]``, ``n`` read)
        found = extent_bounds(inner, sdfg_chain(sdfg, kernel_sdfg), plan.kernel, plan.bounds)
        if found is None:
            logger.debug("Not lifting '%s': %s assigns an extent symbol no fold bounds", plan.name, sdfg.name)
            return False
        if found:
            plan.bounds.extend(found)
            bind_extent_symbols(inner, found)
        node, state = sdfg.parent_nsdfg_node, sdfg.parent
        folded = {extent.bound for extent in plan.bounds}
        names = [str(s) for s in inner.free_symbols if str(s) not in folded]
        unknown = [n for n in names if n not in node.symbol_mapping or assigns_symbol(sdfg, n)]
        if unknown:
            logger.debug("Not lifting '%s': %s computes or does not map %s", plan.name, sdfg.name, unknown)
            return False
        outer = copy.deepcopy(inner)
        symbolic.safe_replace(node.symbol_mapping, lambda repl, desc=outer: replace_properties_dict(desc, repl))
        sdict = state.scope_dict()
        entries = enclosing_entries(sdict, sdict[node], kernel if state.sdfg is kernel_sdfg else None)
        levels = make_levels(state.sdfg, state, slicing(entries))
        # A sequential map reuses one slice in each of its iterations, so it is sized by them all, as a level is
        maps = [entry for entry in reversed(entries) if isinstance(entry, nodes.MapEntry)]
        bound_by_levels(outer, make_levels(state.sdfg, state, maps))
        if state.sdfg is not kernel_sdfg:
            bound_by_loops(outer, [state])
        shape, offset = prepend_levels(outer, [level.entry for level in reversed(levels)])
        outer.set_shape(shape, offset=offset)
        outer.transient = False
        outer.storage = dtypes.StorageType.GPU_Global
        plan.hops.append(Hop(node, state, levels, [state.exit_node(e) for e in entries], outer))
        inner, sdfg = outer, state.sdfg
    if not size_known_at_launch(inner, plan.kernel, {extent.bound for extent in plan.bounds}):
        logger.debug("Not lifting '%s': the kernel computes its size", plan.name)
        return False
    # The outermost descriptor is allocated by codegen instead of expected as a kernel input.
    if plan.hops:
        plan.hops[-1].desc.transient = True
    return True


def assign_strides(plan: LiftPlan, own: dt.Array, coalesced: bool) -> None:
    """Give the outermost lifted array packed strides; every nest's descriptor, a view of its trailing dimensions,
    takes the trailing strides."""
    shape = list(plan.hops[-1].desc.shape) if plan.hops else plan.layout.shape
    strides, total_size = lifted_strides(shape, own, coalesced)
    plan.layout = plan.layout._replace(strides=strides[len(shape) - len(plan.layout.shape) :], total_size=total_size)
    for hop in plan.hops:
        hop.desc.set_shape(hop.desc.shape, strides=strides[len(shape) - len(hop.desc.shape) :], total_size=total_size)


def walked_by_pointer(sdfg: SDFG, name: str) -> bool:
    """Whether a tasklet reaches ``name``, through nests and views, by a pointer connector: it walks the slice by
    strides fixed in its text, which hold only while the slice stays consecutive."""
    pending, seen = [(sdfg, name)], set()
    while pending:
        sdfg, name = pending.pop()
        seen.add((sdfg, name))
        for edge in (e for state in sdfg.states() for e in state.edges() if e.data.data == name):
            for node, conn, connectors in (
                (edge.src, edge.src_conn, edge.src.out_connectors),
                (edge.dst, edge.dst_conn, edge.dst.in_connectors),
            ):
                if isinstance(node, nodes.Tasklet) and isinstance(connectors[conn], dtypes.pointer):
                    return True
                if isinstance(node, nodes.NestedSDFG) and conn in node.sdfg.arrays:
                    pending.append((node.sdfg, conn))
                elif isinstance(node, nodes.AccessNode) and isinstance(node.desc(sdfg), dt.View):
                    pending.append((sdfg, node.data))
        pending = [found for found in pending if found not in seen]
    return False


def bind_extent_symbols(desc: dt.Array, bounds: list[ExtentBound]) -> None:
    """Size ``desc`` by ``bounds`` in place of the extent symbols they bound."""
    mapping = {symbolic.symbol(b.symbol): symbolic.symbol(b.bound) for b in bounds}
    desc.set_shape([symbolic.pystr_to_symbolic(d).subs(mapping) for d in desc.shape])


def expand_exact_operand_nodes(owner: SDFG, name: str) -> None:
    """Expand each library node with ``name`` an operand it numbers the dimensions of: the lift prefixes
    that subset with the kernel's dimensions, which a nest of the expansion takes as one slice instead."""
    for state in owner.states():
        for node in [n for n in state.nodes() if isinstance(n, nodes.LibraryNode) and numbers_operand_dimensions(n)]:
            if any(edge.data.data == name for edge in state.all_edges(node)):
                node.expand(owner, state)


def plan_lift(name: str, owner: SDFG, kernel: Scope, coalesced: bool) -> LiftPlan | None:
    """Everything the lift of ``owner``'s ``name`` rewrites, or ``None`` if its size is only known inside the kernel.

    :raises NotImplementedError: The array has no single slice per kernel iteration.
    """
    kernel_sdfg = kernel[1].sdfg
    stop = kernel[0] if owner is kernel_sdfg else None
    expand_exact_operand_nodes(owner, name)
    sdicts = {state: state.scope_dict() for state in owner.states()}
    accesses = [(node, state) for state, sdict in sdicts.items() for node in state.data_nodes() if node.data == name]
    chains = [slicing(enclosing_entries(sdicts[state], sdicts[state][node], stop)) for node, state in accesses]
    deepest = deepest_chain(name, chains)
    desc = owner.arrays[name]
    levels = make_levels(owner, accesses[deepest][1], chains[deepest])
    sized = copy.deepcopy(desc)
    bound_by_levels(sized, levels)
    # A loop around the kernel runs before the launch: its variable is a size the allocation can take
    loops = bound_by_loops(sized, [state for node, state in accesses]) if stop is None else {}
    # An extent the kernel reads per thread is sized by its maximum over the kernel, folded before the launch
    bounds = extent_bounds(sized, sdfg_chain(owner, kernel_sdfg), kernel) or []
    bind_extent_symbols(sized, bounds)
    plan = LiftPlan(
        name,
        owner,
        desc,
        kernel,
        levels,
        lifted_layout(sized, [level.entry for level in reversed(levels)]),
        [],
        [],
        [],
        bounds,
        loops,
    )
    if levels:
        plan_owner_edits(plan, sdicts, stop)
        if stop is None:
            refuse_control_flow_reads(owner, name)
    else:
        # Widening the nest restates memlets, control flow and Python tasklet bodies; ``needs_prefix`` refuses others
        for node in (n for state in sdicts for n in state.nodes() if isinstance(n, nodes.Tasklet)):
            needs_prefix(node, name)
    lifted = copy.deepcopy(sized)
    apply_layout(lifted, plan.layout)
    if not plan_hops(plan, lifted, kernel_sdfg):
        return None
    assign_strides(plan, desc, coalesced and not walked_by_pointer(owner, name))
    return plan


def carry_out_of_kernel(plan: LiftPlan) -> None:
    """Place an access of the array after the kernel, so that code generation allocates it outside. The path to it
    moves no data: a data edge between two accesses of one array is a copy into the whole array."""
    kernel, state = plan.kernel
    accesses = [node for node in state.data_nodes() if node.data == plan.name]
    source = next((node for node in accesses if state.out_degree(node) == 0), accesses[-1])
    sdict = state.scope_dict()
    exits = [state.exit_node(entry) for entry in enclosing_entries(sdict, sdict[source], kernel)]
    state.add_memlet_path(source, *exits, state.add_access(plan.name), memlet=Memlet())


def pass_out_through_nests(plan: LiftPlan) -> None:
    """Declare the array in every SDFG up to the kernel's and connect each nest's copy to its parent's slice."""
    inner_name = plan.name
    for hop in plan.hops:
        outer_name = hop.state.sdfg.add_datadesc(plan.name, hop.desc, find_new_name=True)
        hop.node.add_out_connector(inner_name)
        prefix = level_prefix(hop.levels, [level.entry for level in hop.levels])
        whole = subsets.Range.from_array(hop.desc).ndrange()
        hop.state.add_memlet_path(
            hop.node,
            *hop.exits,
            hop.state.add_access(outer_name),
            src_conn=inner_name,
            memlet=Memlet(data=outer_name, subset=subsets.Range(prefix + whole[len(prefix) :])),
        )
        inner_name = outer_name


def scaled_stride(
    stride: symbolic.SymbolicType,
    old: list[symbolic.SymbolicType],
    new: list[symbolic.SymbolicType],
    bound: dict[sympy.Symbol, sympy.Symbol],
) -> symbolic.SymbolicType:
    """``stride`` of a view of an array whose strides the lift took from ``old`` to ``new``: a multiple of one of them
    stays that multiple of it (``n + 1`` of ``[n + 1, 1]`` takes the lifted row's stride, whatever bounds ``n``).
    Any other takes the bounds of the extent symbols and the factor of the innermost axis.

    :raises NotImplementedError: The result would still step by an extent of one thread or iteration.
    """
    stride, *old = [symbolic.pystr_to_symbolic(value) for value in (stride, *old)]
    new = [symbolic.pystr_to_symbolic(value) for value in new]
    extents = {str(sym) for value in old for sym in value.free_symbols}
    for before, after in zip(old, new, strict=True):
        ratio = symbolic.simplify(stride / before)
        if extents.isdisjoint(str(sym) for sym in ratio.free_symbols):
            return ratio * after
    result = stride.subs(bound) * symbolic.simplify(new[-1] / old[-1].subs(bound))
    left = (extents - {str(sym) for value in new for sym in value.free_symbols}) & {str(s) for s in result.free_symbols}
    if left:
        raise NotImplementedError(f"A view steps by {stride}, whose {sorted(left)} the lifted array has no bound for")
    return result


def restride_views(
    sdfg: SDFG,
    name: str,
    old: list[symbolic.SymbolicType],
    new: list[symbolic.SymbolicType],
    bound: dict[sympy.Symbol, sympy.Symbol],
) -> list[tuple[str, list[symbolic.SymbolicType], list[symbolic.SymbolicType]]]:
    """Views of ``name`` in ``sdfg`` scale their strides as the lift scaled ``old`` to ``new`` (:func:`scaled_stride`).

    :returns: Each view that changed, with its strides before and after.
    """
    restrided = []
    if old == new:
        return restrided
    scaled, pending = {name}, [name]
    while pending:
        viewed = pending.pop()
        for state in sdfg.states():
            for node in state.data_nodes():
                if node.data != viewed:
                    continue
                for edge in state.all_edges(node):
                    other = edge.dst if edge.src is node else edge.src
                    if (
                        isinstance(other, nodes.AccessNode)
                        and other.data not in scaled
                        and isinstance(other.desc(sdfg), dt.View)
                    ):
                        view = other.desc(sdfg)
                        before = list(view.strides)
                        view.set_shape(
                            view.shape,
                            strides=[scaled_stride(st, old, new, bound) for st in before],
                            total_size=scaled_stride(view.total_size, old, new, bound),
                        )
                        restrided.append((other.data, before, list(view.strides)))
                        scaled.add(other.data)
                        pending.append(other.data)
    return restrided


def restride_connected_nests(
    sdfg: SDFG,
    name: str,
    old: list[symbolic.SymbolicType],
    new: list[symbolic.SymbolicType],
    bound: dict[sympy.Symbol, sympy.Symbol],
) -> None:
    """Nests connected to ``name`` that describe it with its own strides ``old`` take ``new``, so their window stays a
    plain slice of the lifted array that ``dealias`` widens; so do the views of it in each of them.

    A nest that already describes the whole container addresses it as the parent does; its edges take the whole of
    it too, so that the window ``dealias`` sees starts at the slice's origin rather than at the accessed elements."""
    outer = sdfg.arrays[name]
    for state in sdfg.states():
        for node in state.nodes():
            if not isinstance(node, nodes.NestedSDFG):
                continue
            edges = [(e.dst_conn, e) for e in state.in_edges(node)] + [(e.src_conn, e) for e in state.out_edges(node)]
            for conn in OrderedSet(c for c, e in edges if c is not None and e.data.data == name):
                inner = node.sdfg.arrays[conn]
                if list(inner.strides) == old:
                    if spans_whole(node, inner, outer):
                        for c, edge in edges:
                            if c == conn and edge.data.data == name:
                                edge.data.subset = subsets.Range.from_array(outer)
                                edge.data.volume = edge.data.subset.num_elements()
                    inner.set_shape(inner.shape, strides=new, total_size=inner.total_size)
                    restride_nests(node.sdfg, conn, old, new, bound)


def restride_nests(
    sdfg: SDFG,
    name: str,
    old: list[symbolic.SymbolicType],
    new: list[symbolic.SymbolicType],
    bound: dict[sympy.Symbol, sympy.Symbol],
) -> None:
    """Restride the views of ``name`` in ``sdfg`` and the nests connected to ``name`` or to one of those views."""
    for data, before, after in [(name, old, new), *restride_views(sdfg, name, old, new, bound)]:
        restride_connected_nests(sdfg, data, before, after, bound)


def move_array(plan: LiftPlan) -> None:
    """Give the planned transient one slice per kernel iteration and allocate it outside the kernel."""
    bind_bounds(plan)
    own_strides = list(plan.desc.strides)
    folded = {symbolic.symbol(b.symbol): symbolic.symbol(b.bound) for b in plan.bounds}
    bound = folded | {variable: value.subs(folded) for variable, value in plan.loops.items()}
    restride_nests(plan.owner, plan.name, own_strides, list(plan.layout.strides[-len(own_strides) :]), bound)
    scopes: dict[SDFGState, OrderedSet[nodes.EntryNode]] = {}
    for state, edge, prefix, scope in plan.edits:
        prefix_memlet(state, edge, plan.name, prefix)
        if scope is not None:
            scopes.setdefault(state, OrderedSet()).add(scope)
    for tasklet, point in plan.tasklets:
        code = prepend_subscript_indices(tasklet.code.as_string, plan.name, point)
        tasklet.code = properties.CodeBlock(code, tasklet.language)
    apply_layout(plan.desc, plan.layout)
    for state, entries in scopes.items():
        tree = state.scope_tree()
        propagation.propagate_memlets_scope(plan.owner, state, [tree[entry] for entry in entries])
    if not plan.hops:
        carry_out_of_kernel(plan)
        return
    plan.desc.transient = False
    pass_out_through_nests(plan)


def find_kernel(sdict: ScopeDict, scope: nodes.EntryNode | None, state: SDFGState, outer: Scope | None) -> Scope | None:
    for entry in enclosing_entries(sdict, scope, None):
        if entry.schedule in dtypes.GPU_KERNEL_SCHEDULES:
            return entry, state
    return outer


def collect_users(
    sdfg: SDFG, outer: Scope | None, register_limit: int, users: dict[tuple[SDFG, str], list[Scope | None]]
) -> None:
    """Record the kernel around every access of a move candidate in ``sdfg`` and the SDFGs nested in it."""
    limit = array_limit(sdfg, register_limit)
    for state in sdfg.states():
        sdict = state.scope_dict()
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                collect_users(node.sdfg, find_kernel(sdict, sdict[node], state, outer), register_limit, users)
            elif isinstance(node, nodes.AccessNode) and is_move_candidate(sdfg.arrays[node.data], limit):
                kernel = find_kernel(sdict, sdict[node], state, outer)
                found = users.setdefault((sdfg, node.data), [])
                if kernel not in found:
                    found.append(kernel)


def allocated_outside(name: str, owner: SDFG, kernels: list[Scope]) -> bool:
    """Whether the allocation lifetime of an array requests an allocation outside of the kernels that use it."""
    for kernel, state in kernels:
        if state.sdfg is not owner:
            return False  # Allocated in a nested SDFG in the kernel
        parents = state.scope_dict()
        scopes = [parents[node] for node in state.data_nodes() if node.root_data == name]
        innermost = scopes[0]
        for scope in scopes[1:]:
            innermost = common_parent_scope(parents, innermost, scope)
        entries = enclosing_entries(parents, innermost, None)
        if allocating_scope_level(entries, owner.arrays[name]) <= entries.index(kernel):
            return False
    return True


def move_candidates(sdfg: SDFG, register_limit: int) -> list[tuple[str, dt.Array, SDFG, list[Scope]]]:
    """Transients that :func:`is_move_candidate`, accessed only inside GPU kernels, with those kernels.

    A constant is a transient too, but the device code holds its values: an array outside would have none."""
    users: dict[tuple[SDFG, str], list[Scope | None]] = {}
    collect_users(sdfg, None, register_limit, users)
    return [
        (name, owner.arrays[name], owner, found)
        for (owner, name), found in users.items()
        if None not in found and name not in owner.constants
    ]


def copies_global_transient_in_kernel(sdfg: SDFG, state: SDFGState, edge: MultiConnectorEdge) -> bool:
    if not (isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode)):
        return False
    if edge.data.is_empty() or edge.data.wcr is not None:
        return False
    descs = (sdfg.arrays[edge.src.data], sdfg.arrays[edge.dst.data])
    # An edge into or out of a view, or setting a reference, aliases its data; it copies nothing.
    if any(isinstance(desc, (dt.View, dt.Reference)) for desc in descs):
        return False
    return (
        all(desc.storage == dtypes.StorageType.GPU_Global for desc in descs)
        and any(desc.transient for desc in descs)
        and (is_devicelevel_gpu(sdfg, state, edge.src) or is_devicelevel_gpu(sdfg, state, edge.dst))
    )


def check_no_global_copy_in_kernel(sdfg: SDFG) -> None:
    """:raises ValueError: A copy into or out of a transient ``GPU_Global`` array survives inside a kernel, where
    nothing can allocate it."""
    offenders = [
        f"  - {edge.src.data} -> {edge.dst.data} in state '{state.label}' ({nsdfg.name})"
        for nsdfg in sdfg.all_sdfgs_recursive()
        for state in nsdfg.states()
        for edge in state.edges()
        if copies_global_transient_in_kernel(nsdfg, state, edge)
    ]
    if offenders:
        raise ValueError(
            "Transient GPU_Global arrays cannot live inside a kernel scope. Offenders:\n" + "\n".join(offenders)
        )


@properties.make_properties
class MoveArrayOutOfKernel(ppl.Pass):
    """Move transient arrays a GPU kernel cannot hold in registers out of the kernel (``GPU_Device`` or
    ``GPU_Persistent`` map).

    A ``Register`` array of constant size up to ``register_limit`` elements stays where it is, and a ``GPU_Global``
    one that small is demoted to ``Register``. Every other kernel-local array (symbolic size, larger than the limit,
    or ``GPU_Global`` and accumulated into) becomes a ``GPU_Global`` array outside the kernel with one disjoint slice
    per kernel and thread-block iteration. Nested SDFGs inside every such level keep their descriptors and receive
    their one slice through the memlet.
    """

    register_limit = properties.Property(
        dtype=int,
        default=16,
        desc="Largest element count of a constant-size kernel-local array kept in per-thread registers; larger and "
        "symbolically-sized ones are moved to GPU_Global memory outside the kernel.",
    )
    layout = properties.Property(
        dtype=str,
        default="coalesced",
        choices=["coalesced", "contiguous"],
        desc="Order of a moved array: ``coalesced`` puts the kernel iterations fastest, so neighboring GPU threads "
        "access neighboring elements; ``contiguous`` keeps the slice of one iteration consecutive.",
    )
    raise_on_unsupported = properties.Property(
        dtype=bool,
        default=True,
        desc="Raise on an array that cannot be given one slice per kernel iteration; otherwise warn and leave it "
        "as it is, as code generation does.",
    )

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.States | ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def plan_or_refuse(self, name: str, owner: SDFG, kernels: list[Scope]) -> LiftPlan | None:
        # Planning changes nothing but expansions, so a refusal leaves the SDFG computing what it did.
        try:
            if len(kernels) > 1:
                raise NotImplementedError(
                    f"Transient '{name}' is shared by the kernels {[kernel for kernel, scope in kernels]}"
                )
            return plan_lift(name, owner, kernels[0], self.layout == "coalesced")
        except NotImplementedError as ex:
            if self.raise_on_unsupported:
                raise
            warnings.warn(f"Not moving '{name}' out of its GPU kernel: {ex}")
            return None

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, object]) -> int | None:
        """Demote or move every kernel-local array registers cannot hold.

        :returns: Number of arrays demoted or moved, or ``None`` if there were none.
        :raises NotImplementedError: An array cannot be given one disjoint slice per kernel iteration, and
                                     ``raise_on_unsupported`` is set.
        :raises ValueError: A transient ``GPU_Global`` copy is left inside a kernel, and ``raise_on_unsupported`` is
                            set.
        """
        candidates = move_candidates(sdfg, self.register_limit)
        if candidates:
            python_backend = Config.get("compiler", "backend") == "python"
            # A CUDA Tile block owns one whole tile, not one slice per ordinary GPU thread. A tile kernel of the Python
            # backend owns its tiles and buffers the same way, but takes any other array from outside: one of a size
            # known only at run time, or one indexed by a run-time value, which a register cannot be, too.
            candidates = [
                (name, desc, owner, kernels)
                for name, desc, owner, kernels in candidates
                if not any(is_tile_kernel(state, entry) for entry, state in kernels)
                and not (
                    python_backend
                    and desc.storage in KERNEL_STORAGES
                    and not symbolic.issymbolic(desc.total_size, owner.constants)
                    and not indexed_at_run_time(owner, name)
                    and any(holds_tile_ops(state.sdfg, state, entry) for entry, state in kernels)
                )
            ]
        # A register cannot accumulate across threads, so a WCR target stays in memory.
        accumulated = OrderedSet(
            e.data.data
            for nsdfg in (sdfg.all_sdfgs_recursive() if candidates else ())
            for state in nsdfg.states()
            for e in state.edges()
            if e.data.wcr is not None
        )
        handled = 0
        moved: OrderedSet = OrderedSet()
        for name, desc, owner, kernels in candidates:
            # One thread leaves the array for the kernel after it: a register would end with the first kernel
            if (
                len(kernels) > 1
                and desc.storage == dtypes.StorageType.GPU_Global
                and all(entry.map.range.num_elements() == 1 for entry, state in kernels)
            ):
                continue
            registers = fits_registers(desc, array_limit(owner, self.register_limit))
            if registers and python_backend and indexed_at_run_time(owner, name):
                registers = False
            if name not in accumulated and registers and not allocated_outside(name, owner, kernels):
                desc.storage = dtypes.StorageType.Register
                handled += 1
                continue
            plan = self.plan_or_refuse(name, owner, kernels)
            if (
                plan is None
                and desc.storage == dtypes.StorageType.Register
                and desc.storage.force
                and symbolic.issymbolic(desc.total_size, owner.constants)
            ):
                # A forced register array of symbolic size would be a per-thread VLA, which no GPU compiler takes.
                raise ValueError(
                    f"Per-thread buffer '{name}' of symbolic size {desc.total_size} in a GPU kernel cannot be given "
                    "one slice of a global buffer allocated before the launch, and a GPU thread has no stack VLA"
                )
            if plan is None:
                continue
            is_requested_inside = desc.lifetime.is_scope or desc.lifetime.is_region
            if is_requested_inside and not allocated_outside(name, owner, kernels):
                warnings.warn(
                    f'Array "{name}" is allocated outside of a GPU kernel instead of the scope or region that its '
                    "lifetime chooses, as the kernel cannot allocate it."
                )
            desc.storage = dtypes.StorageType.GPU_Global
            move_array(plan)
            moved.add(plan.kernel[1].sdfg)
            handled += 1
        # Nests now take one slice of the lifted arrays; restate them as the whole arrays they are connected to.
        for kernel_sdfg in moved:
            dealias.convert_legacy_nested_sdfgs(kernel_sdfg)
        if self.raise_on_unsupported:
            check_no_global_copy_in_kernel(sdfg)
        return handled or None


#: Most elements one array may hold on a thread's stack.
THREAD_CAPACITY = 4096


def numbers_operand_dimensions(node: nodes.LibraryNode) -> bool:
    """Whether ``node`` numbers the dimensions of an operand subset in properties, which a dimension prepended to the
    subset shifts: such a node is expanded before the move."""
    return node.operand_subsets == "exact" or isinstance(node, (TensorDot, TensorTranspose))
