# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""InsertTileLoadStore -- boundary lib-node insertion + scalar bridge dispatch (design section 3 + 3.3).

Per tile-tagged Map body NSDFG, walk every non-transient AccessNode; stage each
per-tile-subset access through a fresh transient shaped per the per-dim lattice (section 4):

* CONSTANT every tile dim -> ``Scalar`` (or len-1 Array) transient. Direct AN -> AN
  scalar copy (no tasklet); lib node consumes it as ``Scalar`` operand w/ hardware splat.
* >=1 dim in {LINEAR, AFFINE, REPLICATE, MODULAR} -> ``(K_0, ..., K_{K-1})`` Array
  transient. AN -> TileGather -> transient (read) / transient -> TileScatter -> AN (write).
* Any dim GATHER -> same tile-shape transient; TileGather / TileScatter carries
  ``gather_dims=...`` + variable-shape ``_idx_<d>`` connectors fed by PreparePerLaneIndices.

Inside-body counterpart of STAGE_GLOBAL_THROUGH_SCALARS_SPEC.md: outer global accesses
flow through staged transients, lib nodes at the body boundary. No non-transient
AccessNode survives mid-body dataflow.
"""

import ast
import copy
from collections.abc import Sequence
from typing import Any, Optional

from dace import data, dtypes, properties, subsets, symbolic
from dace.libraries.standard.helper import collapse_shape_and_strides
from dace.libraries.tileops import MaskedCopyLibraryNode, TileGather, TileScatter
from dace.libraries.tileops.nodes import TILE_TRANSFER_NODES
from dace.libraries.tileops.nodes.masked_copy import LOAD_STORAGES, STORE_STORAGES
from dace.memlet import Memlet
from dace.optionals import required
from dace.ordered import OrderedSet
from dace.sdfg import SDFG
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.narrowing import as_expr, as_range
from dace.sdfg.nodes import AccessNode, Node
from dace.sdfg.state import SDFGState
from dace.subsets import Subset
from dace.symbolic import equal, has_one_marker
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.vectorization.utils.broadcast import is_scalar_or_len1_source, splat_scalar_to_tile
from dace.transformation.passes.vectorization.utils.errors import VectorizeUnsupported
from dace.transformation.passes.vectorization.utils.map_predicates import (
    check_tile_widths,
    is_scatter_add,
    lane_widths,
    map_tile_widths,
    tile_body_nsdfgs,
)
from dace.transformation.passes.vectorization.utils.pass_invariants import (
    assert_invariant,
    memlet_subset_matches_descriptor,
    no_duplicate_connector_edges,
    no_memlet_dim_mismatch,
    no_transient_scalar_stores,
)
from dace.transformation.passes.vectorization.utils.subsets import an_side_subset, infer_edge_endpoints
from dace.transformation.passes.vectorization.utils.tile_access import (
    PerDimKind,
    TileAccess,
    build_symbol_definition_map,
    classify_tile_access,
    pair_window,
)


def _assert_post_stage_invariants(state: SDFGState) -> None:
    # Loud-fail audit of design 3.8.3 invariants after staging.
    sdfg = state.sdfg
    for edge in state.edges():
        mem = edge.data
        # An empty memlet is an ordering edge, not a copy; identity checks miss it.
        if mem is None or mem.is_empty():
            continue
        src_is_libnode = isinstance(edge.src, TILE_TRANSFER_NODES)
        dst_is_libnode = isinstance(edge.dst, TILE_TRANSFER_NODES)
        if (src_is_libnode or dst_is_libnode) and mem.other_subset is not None:
            node_label = edge.dst.label if dst_is_libnode else edge.src.label
            conn = edge.dst_conn if dst_is_libnode else edge.src_conn
            raise AssertionError(
                f"design 3.8.3 (1) violation: lib-node-adjacent edge "
                f"carries stale ``other_subset`` (other_subset={mem.other_subset!r}, "
                f"data={mem.data!r}, subset={mem.subset!r}); offending node "
                f"{node_label!r} connector {conn!r} in state {state.label!r}. "
                f"Use :func:`_libnode_boundary_memlet` when constructing memlets "
                f"at lib-node connector boundaries."
            )
        if isinstance(edge.src, AccessNode) and isinstance(edge.dst, AccessNode):
            src_desc = sdfg.arrays.get(edge.src.data)
            dst_desc = sdfg.arrays.get(edge.dst.data)
            # Allow AN -> AN when either endpoint is a Scalar transient (CONSTANT bridge) or a tile transient
            # writes a non-transient output; codegen lowers it as CopyND with the per-tile subset.
            either_is_scalar = isinstance(src_desc, data.Scalar) or isinstance(dst_desc, data.Scalar)
            bridge_to_output = (
                src_desc is not None and src_desc.transient and dst_desc is not None and not dst_desc.transient
            )
            # Symmetric input-staging: input bridge ``non-transient ->
            # widened-tile transient`` mirrors output writeback; both CopyND-handled via
            # memlet subset (``src[i:i+W]``).
            input_staging = (
                src_desc is not None and not src_desc.transient and dst_desc is not None and dst_desc.transient
            )
            # Intra-staging chain: tile bridge -> next tile transient, both widened to the
            # same K-D tile shape (no Scalar). CopyND emits a direct W-element copy.
            intra_staging = False
            if src_desc is not None and dst_desc is not None:
                src_is_tile = src_desc.transient and not isinstance(src_desc, data.Scalar)
                dst_is_tile = dst_desc.transient and not isinstance(dst_desc, data.Scalar)
                intra_staging = src_is_tile and dst_is_tile
            if not (either_is_scalar or bridge_to_output or input_staging or intra_staging):
                src_data, src_subset, dst_data, dst_subset = infer_edge_endpoints(edge, sdfg, state)
                raise AssertionError(
                    f"design 3.8.3 (2) violation: AN -> AN edge survives staging "
                    f"but neither endpoint is a Scalar bridge or a transient->output "
                    f"writeback. src={src_data!r}[{src_subset}] -> "
                    f"dst={dst_data!r}[{dst_subset}] "
                    f"(memlet data={mem.data!r}, subset={mem.subset!r}) "
                    f"in state {state.label!r}. Non-Scalar AN -> AN edges must be "
                    f"routed through a tile lib node (TileGather / TileScatter)."
                )


def an_side_memlet(edge: MultiConnectorEdge[Memlet], an: AccessNode, sdfg: SDFG, state: SDFGState) -> Memlet:
    """``edge``'s memlet spelled on ``an``'s side: a self-copy ``A[i, j] -> A[j, i]`` names both ends ``A``, so only
    the edge's direction tells the subset ``an`` holds."""
    memlet = Memlet.from_memlet(edge.data)
    memlet.data = an.data
    memlet.subset = an_side_subset(edge, an, sdfg, state)
    memlet.other_subset = None
    return memlet


def _side_of(memlet: Memlet, name: str) -> Memlet:
    """``memlet`` spelled on the side of ``name``: a copy edge's memlet may name the other container, with ``name``'s
    subset as its other subset."""
    if memlet.data == name or memlet.other_subset is None:
        return memlet
    return Memlet(data=name, subset=copy.deepcopy(memlet.other_subset))


def _libnode_boundary_memlet(other_memlet: Memlet) -> Memlet:
    # Memlet for an edge adjacent to a tile lib node (AN -> Load._src, TileScatter._dst -> AN, etc.).
    # ``dynamic`` survives: a may-write must not become a definite write of the whole subset
    return Memlet(data=other_memlet.data, subset=copy.deepcopy(other_memlet.subset), dynamic=other_memlet.dynamic)


# Legacy ``_topo_sort_access_nodes`` deleted: two-phase staging + classifier-side
# inference make iteration order irrelevant; plain ``state.nodes()`` is used.


def stage_constant_access(
    state: SDFGState, an: AccessNode, name_hint: str = "constant_bridge", src_subset: Optional["subsets.Range"] = None
) -> str:
    """Stage a CONSTANT-only access on ``an`` through a fresh ``Scalar`` transient.

    Mint transient ``dace.data.Scalar`` of ``an``'s dtype; emit direct AN -> AN edge, no copy
    tasklet (design 3.6). Per design 3.1: CONSTANT every tile dim -> source loop-invariant
    across lanes; consuming lib node sees a ``Scalar`` operand + emits a hardware splat (AVX-512
    ``_mm512_set1_pd``, SVE ``svdup_f64``, etc.).

    :param state: State holding ``an``.
    :param an: Non-transient AccessNode being staged.
    :param name_hint: Bridge transient name hint; uniquified.
    :param src_subset: Exact CONSTANT element the consumer reads (single element, all tile dims
        size 1). Copy moves only that element.
    :returns: Name of the staged transient (AccessNode + AN -> AN edge added).
    """
    name_hint = _safe_bridge_hint(name_hint)
    sdfg = state.sdfg
    desc = sdfg.arrays[an.data]
    dtype = desc.dtype
    bridge_name, _ = sdfg.add_scalar(
        name_hint, dtype, transient=True, storage=dtypes.StorageType.Register, find_new_name=True
    )
    bridge_an = state.add_access(bridge_name)
    # Copy exactly the loop-invariant element the consumer reads (``aa[0, j]``), not the whole array
    # or a hardcoded ``0:1``. The fallbacks apply only when the caller passes no subset.
    if src_subset is not None:
        sub = subsets.Range(list(src_subset.ranges))
    elif len(desc.shape) == 1:
        sub = subsets.Range.from_string("0:1")
    else:
        sub = subsets.Range([(0, s - 1, 1) for s in desc.shape])
    state.add_edge(an, None, bridge_an, None, Memlet(data=an.data, subset=sub))
    return bridge_name


def _safe_bridge_hint(name_hint: str) -> str:
    # Keep a staged-transient name out of the reserved ``__return`` namespace.
    if name_hint.startswith("__return"):
        return "tile_" + name_hint.lstrip("_")
    return name_hint


def refuse_linearized_multi_var_dim(
    record: TileAccess, array_name: str, subset: Subset, iter_vars: tuple[str, ...]
) -> None:
    """Refuse an access whose single array dim is indexed JOINTLY by several tile iter-vars.

    ``flat[N*i + j]`` under a ``(i, j)`` tile is a 2-D access flattened onto a 1-D array. The
    classifier reports that dim as AFFINE with NO stride (no single iter-var owns it), so
    ``_pad_to_tile_dims`` finds nothing for the second iter-var and pads it to a BROADCAST stride
    of 0 -- a read would then splat one cell across its lanes, and a write would have every lane
    of that dim race for the same cell. The cell set is a ``W_0 x W_1`` box at strides
    ``(N, 1)`` over ONE array dim, which a per-array-dim tile window cannot spell, so refuse and
    leave the kernel un-tiled rather than emit a broadcast in place of a stride.
    """
    for d, kind in enumerate(record.per_dim_kind):
        # Stop 4 of ``classify_tile_access`` is the only site pairing AFFINE with a ``None``
        # stride: jointly affine in more than one tile iter-var.
        if kind == PerDimKind.AFFINE and record.dim_strides[d] is None:
            raise VectorizeUnsupported(
                f"{array_name}{subset} dim {d} is indexed jointly by several of the tile iter-vars "
                f"{iter_vars} (a linearized multi-dimensional access); the lane set is a strided box "
                f"over ONE array dim, which a per-dim tile window cannot express"
            )


def stages_as_masked_copy(
    desc: data.Data,
    window: subsets.Range,
    tile_shape: tuple[Any, ...],
    widths: tuple[int, ...],
    dim_strides: tuple[Any, ...] | None,
    dims: tuple[int, ...] | None,
    replicate_factor_per_dim: tuple[Any, ...] | None,
    gather_dims: tuple[int, ...],
    src_kind: str,
    stores: bool,
    pair: bool = False,
) -> bool:
    """Whether a tile access is a copy of ``window`` onto the tile, so that :class:`MaskedCopyLibraryNode` is its node.

    The window addresses the array with its offset, extents and steps, and the copy matches lane ``l`` of the tile to lane
    ``l`` of the window. That is the access the tile node makes only when the tile dims map to the array dims in order,
    each step of the window is the stride coefficient of its tile dim, no lane shares an element or reads through an
    index tile, and the window has the extents of the tile, and the storage of the array is one a masked copy moves a
    tile from or to. Every other access (a gather, a replicated, transposed or broadcast one) is a
    :class:`TileGather` or :class:`TileScatter`. A ``pair`` window has a whole trailing pair dim after the lanes.
    """
    if src_kind != "Tile" or gather_dims or tuple(tile_shape) != tuple(widths) or all(w == 1 for w in widths):
        return False
    tile_storage = dtypes.StorageType.Register
    if ((tile_storage, desc.storage) if stores else (desc.storage, tile_storage)) not in (
        STORE_STORAGES if stores else LOAD_STORAGES
    ):
        return False
    if any(equal(factor, 1) is not True for factor in replicate_factor_per_dim or ()):
        return False
    ranges, strides = window.ranges, desc.strides
    if pair:
        ranges, strides = ranges[:-1], strides[:-1]
    ndim = len(ranges)
    if len(window.ranges) != len(desc.shape):
        return False
    tile_dims = list(dims) if dims else list(range(ndim - len(widths), ndim))
    if tile_dims != sorted(tile_dims):
        return False
    coefficients = list(dim_strides) if dim_strides else [1] * len(widths)
    if any(equal(ranges[dim][2], coefficient) is not True for dim, coefficient in zip(tile_dims, coefficients)):
        return False
    window_extents = collapse_shape_and_strides(subsets.Range(ranges), strides)[0]
    tile_extents = [w for w in widths if w != 1]
    return len(window_extents) == len(tile_extents) and all(
        equal(a, b) is True for a, b in zip(window_extents, tile_extents)
    )


def stage_tile_load(
    state: SDFGState,
    an: AccessNode,
    widths: tuple[int, ...],
    src_subset: Memlet,
    name_hint: str = "tile_bridge",
    dim_strides: tuple[int, ...] | None = None,
    replicate_factor_per_dim: tuple[int, ...] | None = None,
    src_dims: tuple[int, ...] | None = None,
    gather_dims: tuple[int, ...] = (),
    idx_sources: dict[int, AccessNode] | None = None,
    mask_an: AccessNode | None = None,
    dst_shape: tuple[Any, ...] | None = None,
    src_kind: str = "Tile",
    pair: bool = False,
) -> tuple[str, MaskedCopyLibraryNode | TileGather]:
    """Stage a tile-shaped access on ``an`` through a fresh `(widths,)` Array transient.

    Mint transient ``Array(shape=widths, ...)`` of ``an``'s dtype and add the load between ``an`` and it: a
    :class:`MaskedCopyLibraryNode` for a window the tile copies (:func:`stages_as_masked_copy`), else a
    :class:`TileGather` (a replicated, transposed or broadcast tile, and the gather case, where ``gather_dims`` is
    non-empty and ``idx_sources`` gives per-dim ``_idx_<d>`` AccessNodes, usually from
    :func:`materialise_per_lane_index_tile`).

    :param state: State holding ``an``.
    :param an: Non-transient AccessNode being staged.
    :param widths: Tile widths ``(W_0, ..., W_{K-1})``.
    :param src_subset: Memlet on the ``an -> load`` edge (per-tile region).
    :param name_hint: Transient name hint; uniquified.
    :param dim_strides: Per-dim stride coefficients forwarded to :class:`TileGather`. Default all 1s (LINEAR).
    :param replicate_factor_per_dim: Per-dim REPLICATE factors; default all 1s.
    :param src_dims: Source-array dim permutation. Default = ``TileGather`` default (innermost ``K`` dims in order).
    :param gather_dims: Sorted tuple of gathering tile dims (empty for the structured case).
    :param idx_sources: ``{d: AccessNode}`` for each ``d in gather_dims``. Required when ``gather_dims`` non-empty.
    :param dst_shape: Optional bridge descriptor shape, distinct from ``widths``. Used by the
        gather-index builder (:meth:`InsertTileLoadStore._stage_array_read_tile`) to mint a
        full-K ``(W_d if dep else ONE)`` index tile while ``TileGather`` loops only over the dep
        dims. ``ONE`` markers carry per-tile-dim dependency positionally (design 9.2, user
        2026-06-14). Default ``widths``.
    :param src_kind: ``TileGather`` source-operand kind. ``"Tile"`` (default) is the per-lane
        indexed read; ``"Scalar"`` broadcasts a volume-1 source across every lane (``tile <-
        a[0]``). ``"Symbol"`` has no ``_src`` connector and is not staged from an AccessNode.
    :param pair: Whether the window takes a whole trailing pair dim (:func:`pair_window`), a ``(widths..., 2)`` tile.
    :returns: ``(bridge_name, load_node)`` -- staged transient name + the load node.
    :raises ValueError: When ``gather_dims`` non-empty and ``set(gather_dims) != set(idx_sources)``.
    """
    src_subset = _side_of(src_subset, an.data)
    if gather_dims and (idx_sources is None or set(gather_dims) != set(idx_sources)):
        raise ValueError(
            f"stage_tile_load: gather_dims {gather_dims!r} must match the keys of "
            f"idx_sources {sorted(idx_sources) if idx_sources else None}"
        )
    name_hint = _safe_bridge_hint(name_hint)
    sdfg = state.sdfg
    desc = sdfg.arrays[an.data]
    dtype = desc.dtype
    bridge_shape = tuple(dst_shape) if dst_shape is not None else tuple(widths) + ((2,) if pair else ())
    # A ``ONE``-marked (collapsed) descriptor dim needs the ``ONE`` constant on
    # the SDFG; ``ONE == 1`` so the broadcast dim is genuinely length-1.
    if any(has_one_marker(s) for s in bridge_shape) and "ONE" not in sdfg.constants_prop:
        sdfg.add_constant("ONE", 1, data.Scalar(dtypes.int32))
    bridge_name, _ = sdfg.add_array(
        name_hint,
        shape=bridge_shape,
        dtype=dtype,
        transient=True,
        storage=dtypes.StorageType.Register,
        find_new_name=True,
    )
    bridge_an = state.add_access(bridge_name)
    # Wire ``has_mask`` + ``_mask`` when a mask AN is in scope (design 6.5). The
    # mask AN is the body's ``_tile_iter_mask`` access, ``bool[widths]``.
    has_mask_wired = mask_an is not None
    if stages_as_masked_copy(
        desc,
        src_subset.subset,
        bridge_shape[: len(widths)] if pair else bridge_shape,
        widths,
        dim_strides,
        src_dims,
        replicate_factor_per_dim,
        gather_dims,
        src_kind,
        False,
        pair,
    ):
        load = MaskedCopyLibraryNode(f"load_{bridge_name}", widths=widths, has_mask=has_mask_wired)
    elif pair:
        raise VectorizeUnsupported(f"{an.data}{src_subset.subset}: a pair tile moves as a copy of its window only")
    else:
        load = TileGather(
            name=f"load_{bridge_name}",
            widths=widths,
            dim_strides=dim_strides,
            replicate_factor_per_dim=replicate_factor_per_dim,
            src_dims=src_dims,
            gather_dims=gather_dims,
            has_mask=has_mask_wired,
            src_kind=src_kind,
        )
    state.add_node(load)
    # ``AN -> load`` is a lib-node-boundary edge (design 3.8.2): drop
    # ``other_subset`` (the connector descriptor defines the dest shape).
    state.add_edge(an, None, load, load.INPUT_CONNECTOR_NAME, _libnode_boundary_memlet(src_subset))
    for d in gather_dims:
        idx_an = required(idx_sources)[d]
        idx_desc = sdfg.arrays[idx_an.data]
        idx_subset = ", ".join(f"0:{s}" for s in idx_desc.shape)
        state.add_edge(idx_an, None, load, f"_idx_{d}", Memlet(f"{idx_an.data}[{idx_subset}]"))
    if has_mask_wired:
        mask_subset_str = ", ".join(f"0:{w}" for w in widths)
        state.add_edge(mask_an, None, load, "_mask", Memlet(f"{mask_an.data}[{mask_subset_str}]"))
    # ``_dst`` covers the FULL bridge descriptor (``bridge_shape``, maybe the
    # ``ONE``-padded index-tile shape not ``widths``); expansion writes
    # ``_dst[tile_offset(widths)]`` into the ``(W_d / ONE)`` buffer (consistent volume).
    dst_subset_str = ", ".join(f"0:{s}" for s in bridge_shape)
    state.add_edge(load, load.OUTPUT_CONNECTOR_NAME, bridge_an, None, Memlet(f"{bridge_name}[{dst_subset_str}]"))
    return bridge_name, load


def stage_tile_store(
    state: SDFGState,
    an: AccessNode,
    widths: tuple[int, ...],
    dst_subset: Memlet,
    name_hint: str = "tile_store_bridge",
    dim_strides: tuple[int, ...] | None = None,
    dst_dims: tuple[int, ...] | None = None,
    gather_dims: tuple[int, ...] = (),
    idx_sources: dict[int, AccessNode] | None = None,
    mask_an: AccessNode | None = None,
    wcr: str | None = None,
    pair: bool = False,
) -> tuple[str, MaskedCopyLibraryNode | TileScatter]:
    """Stage a tile-shaped WRITE to ``an`` through a fresh ``(widths,)`` Array transient.

    Destination-side symmetric of :func:`stage_tile_load`: mint transient ``Array(shape=widths, ...)`` and add the
    store between it and ``an``, a :class:`MaskedCopyLibraryNode` or a :class:`TileScatter`.

    :param state: State holding ``an``.
    :param an: Non-transient AccessNode being staged (destination).
    :param widths: Tile widths ``(W_0, ..., W_{K-1})``.
    :param dst_subset: Memlet on the ``store -> an`` edge (per-tile window on dest array).
    :param name_hint: Bridge transient name hint; uniquified.
    :param dim_strides: Per-dim stride coefficients forwarded to :class:`TileScatter`.
    :param dst_dims: Destination-array dim permutation; default innermost ``K`` dims.
    :param gather_dims: Sorted tuple of scattering tile dims (empty for structured full-tile-window case).
    :param idx_sources: ``{d: AccessNode}`` for each ``d in gather_dims``. Required when ``gather_dims`` non-empty.
    :param wcr: The sum a scatter-add combines its lanes with, which the scatter applies atomically.
    :param pair: Whether the window takes a whole trailing pair dim (:func:`pair_window`), a ``(widths..., 2)`` tile.
    :returns: ``(bridge_name, store_node)`` -- staged transient name + the store node.
    :raises ValueError: When ``gather_dims`` non-empty and ``set(gather_dims) != set(idx_sources)``.
    """
    dst_subset = _side_of(dst_subset, an.data)
    if gather_dims and (idx_sources is None or set(gather_dims) != set(idx_sources)):
        raise ValueError(
            f"stage_tile_store: gather_dims {gather_dims!r} must match the keys of "
            f"idx_sources {sorted(idx_sources) if idx_sources else None}"
        )
    name_hint = _safe_bridge_hint(name_hint)
    sdfg = state.sdfg
    desc = sdfg.arrays[an.data]
    dtype = desc.dtype
    shape = tuple(widths) + ((2,) if pair else ())
    bridge_name, _ = sdfg.add_array(
        name_hint, shape=shape, dtype=dtype, transient=True, storage=dtypes.StorageType.Register, find_new_name=True
    )
    bridge_an = state.add_access(bridge_name)
    has_mask_wired = mask_an is not None
    if stages_as_masked_copy(
        desc, dst_subset.subset, widths, widths, dim_strides, dst_dims, None, gather_dims, "Tile", True, pair
    ):
        store = MaskedCopyLibraryNode(f"store_{bridge_name}", widths=widths, has_mask=has_mask_wired)
    elif pair:
        raise VectorizeUnsupported(f"{an.data}{dst_subset.subset}: a pair tile moves as a copy of its window only")
    else:
        store = TileScatter(
            name=f"store_{bridge_name}",
            widths=widths,
            dim_strides=dim_strides,
            dst_dims=dst_dims,
            gather_dims=gather_dims,
            has_mask=has_mask_wired,
            wcr=wcr,
        )
    state.add_node(store)
    src_subset_str = ", ".join(f"0:{w}" for w in shape)
    state.add_edge(bridge_an, None, store, store.INPUT_CONNECTOR_NAME, Memlet(f"{bridge_name}[{src_subset_str}]"))
    for d in gather_dims:
        idx_an = required(idx_sources)[d]
        idx_desc = sdfg.arrays[idx_an.data]
        idx_subset = ", ".join(f"0:{s}" for s in idx_desc.shape)
        state.add_edge(idx_an, None, store, f"_idx_{d}", Memlet(f"{idx_an.data}[{idx_subset}]"))
    if has_mask_wired:
        mask_subset_str = ", ".join(f"0:{w}" for w in widths)
        state.add_edge(mask_an, None, store, "_mask", Memlet(f"{mask_an.data}[{mask_subset_str}]"))
    # ``store -> AN`` is a lib-node-boundary edge (symmetric to the read side at stage_tile_load).
    written = _libnode_boundary_memlet(dst_subset)
    # Lanes addressed through index tiles touch only the elements they name, not the whole subset
    written.dynamic = written.dynamic or bool(gather_dims)
    written.wcr = wcr
    state.add_edge(store, store.OUTPUT_CONNECTOR_NAME, an, None, written)
    return bridge_name, store


@properties.make_properties
@transformation.explicit_cf_compatible
class InsertTileLoadStore(ppl.Pass):
    """Walk every tile-tagged Map's body NSDFG; per non-transient AccessNode read the
    AN-incident memlet's per-tile subset, classify via :func:`classify_tile_access`, stage
    through a fresh lattice-sized transient (dispatch per module docstring; design 3.3).

    :ivar widths: Per-tile-dim widths ``(W_0, ..., W_{K-1})``, innermost-last. Per-map spec
        rebuilt by slicing the last ``K`` params off ``map_entry.map.params``.
    """

    CATEGORY: str = "Vectorization"

    widths = properties.Property(
        dtype=tuple,
        default=(8,),
        desc="Per-dim tile widths, innermost-last; length in {1, 2, 3}.",
    )
    body_widths = properties.Property(
        dtype=tuple,
        default=(8,),
        desc="Widths of the map whose body is being staged (map_tile_widths), narrower than ``widths`` on a short dim.",
    )
    as_tile_iota = properties.Property(
        dtype=bool,
        default=False,
        desc="Produce expression index tiles as TileIota nodes instead of CPP tasklets.",
    )

    def __init__(self, widths: tuple[int, ...] = (8,), as_tile_iota: bool = False) -> None:
        """:param widths: Per-tile-dim widths, innermost-last.
        :param as_tile_iota: Produce expression index tiles as ``TileIota`` nodes.
        :raises ValueError: If ``widths`` length not in ``{1, 2, 3}``.
        """
        super().__init__()
        check_tile_widths("InsertTileLoadStore", widths)
        self.widths = tuple(widths)
        self.body_widths = self.widths
        self.as_tile_iota = as_tile_iota

    def modifies(self) -> ppl.Modifies:
        return (
            ppl.Modifies.AccessNodes
            | ppl.Modifies.Memlets
            | ppl.Modifies.Descriptors
            | ppl.Modifies.Tasklets
            | ppl.Modifies.Nodes
        )

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def _stage_inner_body(self, state: SDFGState, inner_sdfg: SDFG, iter_vars: tuple[str, ...]) -> int:
        # Two-phase staging: all global READS then all global WRITES, both complete BEFORE
        # :class:`ConvertTaskletsToTileOps` emits vector ops.
        staged = 0
        mask_name = self._find_inner_mask_name(inner_sdfg)
        for inner_state in inner_sdfg.states():
            staged += self._stage_reads_in_state(inner_state, inner_sdfg, iter_vars, mask_name)
            # Between reads and writes: resize every Scalar / (1,) Array transient AN
            # downstream of a tile-input tasklet to tile-shape (W,). Recursive BFS so multi-hop
            # scalar chains all resize, else ConvertTaskletsToTileOps emits a Tile-kind output
            # only on the first chain link.
            self._resize_scalar_chain_downstream_of_tiles(inner_state, lane_widths(self.body_widths, iter_vars))
            staged += self._stage_writes_in_state(inner_state, inner_sdfg, iter_vars, mask_name)
        return staged

    def _stage_reads_in_state(
        self, inner_state: SDFGState, inner_sdfg: SDFG, iter_vars: tuple[str, ...], mask_name: str | None
    ) -> int:
        # Phase 1: stage every global READ in ``inner_state``. One symbol-definition map for the phase,
        # taken before any read is rerouted through a tile.
        staged = 0
        sym_defs = build_symbol_definition_map(inner_sdfg, inner_state)
        for an in [n for n in inner_state.nodes() if isinstance(n, AccessNode)]:
            desc = inner_sdfg.arrays.get(an.data)
            if desc is None or desc.transient:
                continue
            pre_stage_out_edges = list(inner_state.out_edges(an))
            if not pre_stage_out_edges:
                continue  # No reads -- sink AN handled by phase 2.
            # An empty out-edge has no subset, so it reports the full array and hides a gather read.
            pre_stage_out_edges = [e for e in pre_stage_out_edges if not e.data.is_empty()]
            if not pre_stage_out_edges:
                continue
            try:
                src_data, src_subset, _dst_data, _dst_subset = infer_edge_endpoints(
                    pre_stage_out_edges[0], inner_sdfg, inner_state
                )
            except Exception:  # noqa: BLE001
                continue
            subset = (
                src_subset
                if src_data == an.data
                else an_side_subset(pre_stage_out_edges[0], an, inner_sdfg, inner_state)
            )
            if subset is None:
                continue
            record = classify_tile_access(
                subset, iter_vars=iter_vars, inner_sdfg=inner_sdfg, state=inner_state, sym_defs=sym_defs
            )
            if not record.per_dim_kind:
                continue
            refuse_linearized_multi_var_dim(record, an.data, subset, iter_vars)
            kinds = set(record.per_dim_kind)
            if PerDimKind.GATHER in kinds:
                # GATHER read: one AN may be read through several distinct indirect indices (ICON
                # ``z_kin_hor_e[.., edge_idx[..,0..2]]``); stage one index tile + TileGather per distinct subset.
                gather_groups: dict[str, list] = {}
                for e in pre_stage_out_edges:
                    try:
                        e_sd, e_ss, _edd, _eds = infer_edge_endpoints(e, inner_sdfg, inner_state)
                        e_sub = e_ss if e_sd == an.data else an_side_subset(e, an, inner_sdfg, inner_state)
                    except Exception:  # noqa: BLE001
                        e_sub = None
                    gather_groups.setdefault(str(e_sub), []).append((e, e_sub))
                for group in gather_groups.values():
                    g_edges = [e for e, _s in group]
                    g_subset = next((s for _e, s in group if s is not None), subset)
                    g_record = classify_tile_access(
                        g_subset, iter_vars=iter_vars, inner_sdfg=inner_sdfg, state=inner_state
                    )
                    gather_source_dims = tuple(
                        k for k, kind in enumerate(g_record.per_dim_kind) if kind == PerDimKind.GATHER
                    )
                    idx_sources: dict[int, AccessNode] = {}
                    if pair_window(desc, g_subset):
                        # A pair tile moves as a copy of its window only: a gather would take the pair dim as a lane
                        # dim. The map stays scalar and correct.
                        raise VectorizeUnsupported(f"InsertTileLoadStore: a gather of the float pairs of {an.data!r}")
                    for k in gather_source_dims:
                        begin_str = str(g_subset.ranges[k][0])
                        # Per-lane index as TILE LIB NODES (TileGather of the data-dep
                        # array read into a (W_d if dep else ONE) tile + TileBinop for
                        # arithmetic). No CPP fallback.
                        idx_an = self._stage_index_via_tileops(
                            inner_state,
                            inner_sdfg,
                            iter_vars,
                            begin_str,
                            name_hint=f"_idx_{an.data}_{k}",
                            mask_an=self._mask_an(inner_state, mask_name),
                        )
                        if idx_an is None:
                            # A refusal, not a crash: SymbolSSA's ``j_0 + 1`` (TSVC s341's compaction
                            # rank) has no tile-op lowering, and the map stays scalar and correct.
                            raise VectorizeUnsupported(
                                f"InsertTileLoadStore: could not build a tile-op gather index for "
                                f"{begin_str!r} (read of '{an.data}' source dim {k}, iter_vars={iter_vars}). "
                                f"The CPP per-lane materialiser was removed (user 2026-06-14: no CPP index "
                                f"tasklets); this index shape needs a tile-op lowering path."
                            )
                        idx_sources[k] = idx_an
                    # Gather dims span the full extent; non-gather dims keep their per-tile begin so the base carries
                    # the linear/constant offset of a mixed gather+linear access (``zqx[jo-1, 0, _for_it_88]``).
                    _gset = set(gather_source_dims)
                    _gparts = [
                        (f"0:{s}" if d in _gset else str(g_subset.ranges[d][0])) for d, s in enumerate(desc.shape)
                    ]
                    src_subset_memlet = Memlet(data=an.data, subset=", ".join(_gparts))
                    # Map each tile dim to the source dim its iter-var indexes; the innermost-K default is wrong when
                    # the linear tile dim is an outer source dim (Fortran ``zqx[_for_it_88, 0, jo-1]``).
                    _g_strides, _g_repl, _g_src_dims = self._pad_to_tile_dims(
                        g_record, iter_vars, src_arr_strides=tuple(desc.strides) if desc.strides else None
                    )
                    bridge_name, _ = stage_tile_load(
                        inner_state,
                        an,
                        widths=lane_widths(self.body_widths, iter_vars),
                        src_subset=src_subset_memlet,
                        name_hint=f"{an.data}_gather",
                        dim_strides=_g_strides,
                        replicate_factor_per_dim=_g_repl,
                        src_dims=_g_src_dims,
                        gather_dims=gather_source_dims,
                        idx_sources=idx_sources,
                        mask_an=self._mask_an(inner_state, mask_name),
                    )
                    self._rewire_consumers_to_bridge(inner_state, an, bridge_name, g_edges, iter_vars=iter_vars)
                    staged += 1
                continue
            # CONSTANT / structured reads may also appear with several distinct subsets on one
            # AN (``e_bln[jb,0..2,jc]`` -- same tile dim ``jc``, distinct constant middle
            # index). Group out-edges by AN-side subset, stage one bridge per group (else all
            # consumers alias to index 0). Same contract as the gather branch.
            struct_groups: dict[str, list] = {}
            for e in pre_stage_out_edges:
                try:
                    e_sd, e_ss, _edd, _eds = infer_edge_endpoints(e, inner_sdfg, inner_state)
                    e_sub = e_ss if e_sd == an.data else an_side_subset(e, an, inner_sdfg, inner_state)
                except Exception:  # noqa: BLE001
                    e_sub = None
                struct_groups.setdefault(str(e_sub), []).append((e, e_sub))
            for sgroup in struct_groups.values():
                s_edges = [e for e, _s in sgroup]
                s_record = record
                if len(struct_groups) > 1:
                    s_sub = next((s for _e, s in sgroup if s is not None), subset)
                    s_record = classify_tile_access(
                        s_sub, iter_vars=iter_vars, inner_sdfg=inner_sdfg, state=inner_state
                    )
                if set(s_record.per_dim_kind) == {PerDimKind.CONSTANT}:
                    # Stage EXACTLY the single loop-invariant element (not the whole array);
                    # else an N-D ``an`` copies its full shape into the scalar bridge (see
                    # ``stage_constant_access``).
                    try:
                        const_sub = an_side_subset(s_edges[0], an, inner_sdfg, inner_state)
                    except Exception:  # noqa: BLE001 -- exotic edge: descriptor-shape default
                        const_sub = None
                    # A Scalar bridge is valid only for a single-element broadcast. A multi-element iter-var-absent
                    # subset (s481/s482/s275 boundary buffer ``a[0:N]``) takes the plain-copy path.
                    import dace.symbolic as symbolic

                    if const_sub is not None and any(bool(symbolic.simplify(sz - 1) != 0) for sz in const_sub.size()):
                        continue
                    # ``a[i:i+W] = a0[0]`` is a bare copy with no consuming lib node to splat the value, so broadcast
                    # into a real ``(W,)`` tile and let the rewire stage the TileScatter.
                    if const_sub is not None and all(
                        self._is_global_tile_copy_consumer(inner_state, e, iter_vars) for e in s_edges
                    ):
                        bridge_name, _ = stage_tile_load(
                            inner_state,
                            an,
                            widths=lane_widths(self.body_widths, iter_vars),
                            src_subset=Memlet(data=an.data, subset=const_sub),
                            name_hint=f"{an.data}_bcast",
                            src_kind="Scalar",
                            mask_an=self._mask_an(inner_state, mask_name),
                        )
                        self._rewire_consumers_to_bridge(inner_state, an, bridge_name, s_edges, iter_vars=iter_vars)
                        staged += 1
                        continue
                    bridge_name = stage_constant_access(
                        inner_state, an, name_hint=f"{an.data}_const", src_subset=const_sub
                    )
                    self._rewire_consumers_to_bridge(inner_state, an, bridge_name, s_edges, iter_vars=iter_vars)
                    staged += 1
                    continue
                # Structured tile load: LINEAR / AFFINE / REPLICATE / MODULAR (possibly mixed with CONSTANT).
                src_subset_memlet = an_side_memlet(s_edges[0], an, inner_sdfg, inner_state)
                # Pass src strides so the diagonal-as-affine path can combine per-dim
                # strides when one iter-var dominates multiple source dims.
                src_arr_strides = tuple(desc.strides) if desc.strides else None
                # Each tile dim strides along the array dim its iter-var indexes: Fortran ``A[i, j]`` with strides
                # ``(1, M)`` strides ``i`` by 1, not ``M``. Diagonal ``A[i, i]``: see :meth:`_pad_to_tile_dims`.
                dim_strides, replicate, _s_src_dims = self._pad_to_tile_dims(
                    s_record, iter_vars, src_arr_strides=src_arr_strides
                )
                bridge_name, _ = stage_tile_load(
                    inner_state,
                    an,
                    widths=lane_widths(self.body_widths, iter_vars),
                    src_subset=src_subset_memlet,
                    name_hint=f"{an.data}_tile",
                    dim_strides=dim_strides,
                    replicate_factor_per_dim=replicate,
                    src_dims=_s_src_dims,
                    mask_an=self._mask_an(inner_state, mask_name),
                    pair=pair_window(desc, src_subset_memlet.subset),
                )
                self._rewire_consumers_to_bridge(inner_state, an, bridge_name, s_edges, iter_vars=iter_vars)
                staged += 1
        return staged

    def _stage_writes_in_state(
        self, inner_state: SDFGState, inner_sdfg: SDFG, iter_vars: tuple[str, ...], mask_name: str | None
    ) -> int:
        # Phase 2: stage every global WRITE in ``inner_state``, on one symbol-definition map for the phase.
        staged = 0
        sym_defs = build_symbol_definition_map(inner_sdfg, inner_state)
        # A node of an array writing into another node of the same array (an inlined body's write leaving its scope
        # through the node it also reads) moves no data: the first node's own producers are staged. Only the
        # ordering remains, and it must be in place before any node is judged a pure sink.
        for e in list(inner_state.edges()):
            if (
                isinstance(e.src, AccessNode)
                and isinstance(e.dst, AccessNode)
                and e.src.data == e.dst.data
                and not e.data.is_empty()
                and not inner_sdfg.arrays[e.src.data].transient
                # Only an identity copy: a shifted one (``A[1:N] <- A[0:N-1]``) moves data.
                and (e.data.other_subset is None or e.data.other_subset == e.data.subset)
            ):
                inner_state.remove_edge(e)
                inner_state.add_nedge(e.src, e.dst, Memlet())
        for an in [n for n in inner_state.nodes() if isinstance(n, AccessNode)]:
            desc = inner_sdfg.arrays.get(an.data)
            if desc is None or desc.transient:
                continue
            pre_stage_in_edges = list(inner_state.in_edges(an))
            if not pre_stage_in_edges:
                continue  # No write to stage (pure source -- the read phase owns it).
            # An empty in-edge has no subset, so it reports the full array and hides a per-tile write.
            pre_stage_in_edges = [e for e in pre_stage_in_edges if not e.data.is_empty()]
            if not pre_stage_in_edges:
                continue
            if any(isinstance(e.src, TILE_TRANSFER_NODES) for e in pre_stage_in_edges):
                continue  # Already staged by phase 1's bridge->output insertion.
            # Stage a pure sink, or an in-place RMW intermediate written and re-read in one state (cloudsc
            # ``zqx_v = zqx_v + zqx_l``) whose reads are already bridged; otherwise leave the AN alone. An ordering
            # (empty) out-edge reads nothing.
            pre_stage_out_edges = [e for e in inner_state.out_edges(an) if not e.data.is_empty()]
            if pre_stage_out_edges and not all(isinstance(e.dst, TILE_TRANSFER_NODES) for e in pre_stage_out_edges):
                continue
            # Several writes can land on ONE AN at distinct elements (``zsolqa[1, 4, i]`` and
            # ``zsolqa[4, 1, i]``). One TileScatter per AN would store every producer at the first
            # edge's subset, so group by AN-side subset -- the same contract as the read phase.
            write_groups: dict[str, list] = {}
            try:
                for e in pre_stage_in_edges:
                    write_groups.setdefault(str(an_side_subset(e, an, inner_sdfg, inner_state)), []).append(e)
            except Exception:  # noqa: BLE001
                continue
            for w_edges in write_groups.values():
                staged += self.stage_write_group(inner_state, inner_sdfg, an, w_edges, iter_vars, mask_name, sym_defs)
        return staged

    def stage_write_group(
        self,
        inner_state: SDFGState,
        inner_sdfg: SDFG,
        an: AccessNode,
        w_edges: list[MultiConnectorEdge[Memlet]],
        iter_vars: tuple[str, ...],
        mask_name: str | None,
        sym_defs: dict[str, Any] | None = None,
    ) -> int:
        """Stage the writes into ``an`` that share one AN-side subset through one TileScatter.

        :param sym_defs: The state's symbol-definition map when the caller already built it.
        :return: 1 if a TileScatter was staged, 0 if the group stays a direct write.
        """
        desc = inner_sdfg.arrays[an.data]
        wsubset = an_side_subset(w_edges[0], an, inner_sdfg, inner_state)
        wrecord = classify_tile_access(
            wsubset, iter_vars=iter_vars, inner_sdfg=inner_sdfg, state=inner_state, sym_defs=sym_defs
        )
        if not wrecord.per_dim_kind:
            return 0
        refuse_linearized_multi_var_dim(wrecord, an.data, wsubset, iter_vars)
        wkinds = set(wrecord.per_dim_kind)
        if wkinds == {PerDimKind.CONSTANT}:
            return 0  # Loop-invariant write stays as direct producer -> AN copy (design 3.6).
        if PerDimKind.GATHER in wkinds:
            # SCATTER: build per-lane idx tile(s) as TILE LIB NODES + TileScatter with gather_dims.
            scatter_source_dims = tuple(k for k, kind in enumerate(wrecord.per_dim_kind) if kind == PerDimKind.GATHER)
            if pair_window(desc, wsubset):
                # As for a gather: a scatter of pairs (qe_cegterg's diagonal ``vc[i, i, 0:2]``) took the pair dim as a
                # lane dim with stride 0. The map stays scalar and correct.
                raise VectorizeUnsupported(f"InsertTileLoadStore: a scatter of the float pairs of {an.data!r}")
            idx_sources_w: dict[int, AccessNode] = {}
            for k in scatter_source_dims:
                begin_str = str(wsubset.ranges[k][0])
                # Build the per-lane scatter index as TILE LIB NODES (same
                # (W_d if dep else ONE) tile as the gather side). No CPP fallback.
                idx_an = self._stage_index_via_tileops(
                    inner_state,
                    inner_sdfg,
                    iter_vars,
                    begin_str,
                    name_hint=f"_idx_scatter_{an.data}_{k}",
                    mask_an=self._mask_an(inner_state, mask_name),
                )
                if idx_an is None:
                    # A refusal, as for the gather index: the map stays scalar and correct (vloc_psi_k_acc's
                    # ``psic[nl[igk[i]]]`` binds its index through interstate symbols).
                    raise VectorizeUnsupported(
                        f"InsertTileLoadStore: could not build a tile-op scatter index for "
                        f"{begin_str!r} (write of '{an.data}' dest dim {k}, iter_vars={iter_vars}). "
                        f"The CPP per-lane materialiser was removed (user 2026-06-14: no CPP index "
                        f"tasklets); this index shape needs a tile-op lowering path."
                    )
                idx_sources_w[k] = idx_an
            # Dest base: scatter dims span full extent (per-lane idx gives position);
            # NON-scatter dims keep their per-tile begin so base carries the
            # linear/constant offset (mixed scatter+linear, e.g. ``zratio[jo-1,
            # _for_it_88]``). See the read-gather note.
            scatter_dim_set = set(scatter_source_dims)
            dest_parts = [
                (f"0:{s}" if d in scatter_dim_set else str(wsubset.ranges[d][0])) for d, s in enumerate(desc.shape)
            ]
            dst_subset_memlet = Memlet(data=an.data, subset=", ".join(dest_parts))
            # Per-tile-dim lane stride + dest-dim mapping (see read-gather note): each tile
            # dim maps to the dest dim its iter-var indexes so scatter adds the per-lane
            # offset for LINEAR tile dims under any layout (Fortran ``zratio[_for_it_88,
            # jo-1]`` -- tile dim0).
            scatter_strides, scatter_replacements, scatter_dst_dims = self._pad_to_tile_dims(
                wrecord, iter_vars, src_arr_strides=tuple(desc.strides) if desc.strides else None
            )
            bridge_name, scatter_store = stage_tile_store(
                inner_state,
                an,
                widths=lane_widths(self.body_widths, iter_vars),
                dst_subset=dst_subset_memlet,
                name_hint=f"{an.data}_scatter_out",
                dim_strides=scatter_strides,
                dst_dims=scatter_dst_dims,
                gather_dims=scatter_source_dims,
                idx_sources=idx_sources_w,
                mask_an=self._mask_an(inner_state, mask_name),
                wcr=w_edges[0].data.wcr if is_scatter_add(inner_state, w_edges[0]) else None,
            )
            self._rewire_producers_to_bridge(
                inner_state, an, bridge_name, w_edges, lane_widths(self.body_widths, iter_vars)
            )
            return 1
        # Structured tile store: LINEAR / AFFINE / REPLICATE / MODULAR.
        dst_subset_memlet = an_side_memlet(w_edges[0], an, inner_sdfg, inner_state)
        dst_arr_strides = tuple(desc.strides) if desc.strides else None
        # Each tile dim writes along the array dim its iter-var indexes (Fortran ``C[i, j]`` strides the
        # ``i``-tile by 1); diagonal ``C[i, i]`` uses the combined byte stride.
        dim_strides_w, structured_replacements, store_dst_dims = self._pad_to_tile_dims(
            wrecord, iter_vars, src_arr_strides=dst_arr_strides
        )
        bridge_name, structured_store = stage_tile_store(
            inner_state,
            an,
            widths=lane_widths(self.body_widths, iter_vars),
            dst_subset=dst_subset_memlet,
            name_hint=f"{an.data}_tile_out",
            dim_strides=dim_strides_w,
            dst_dims=store_dst_dims,
            mask_an=self._mask_an(inner_state, mask_name),
            pair=pair_window(desc, dst_subset_memlet.subset),
        )
        self._rewire_producers_to_bridge(
            inner_state, an, bridge_name, w_edges, lane_widths(self.body_widths, iter_vars)
        )
        return 1

    def _pad_to_tile_dims(
        self,
        record: TileAccess,
        iter_vars: tuple[str, ...],
        src_arr_strides: Sequence[symbolic.SymbolicType] | None = None,
    ) -> tuple[tuple[symbolic.SymbolicType, ...], tuple[int, ...], tuple[int | None, ...] | None]:
        # Pad classifier's per-source-dim arrays (``dim_strides``, ``replicate_factor_per_dim``) to full per-tile-dim
        # length ``K``.
        from collections import defaultdict

        K = len(iter_vars)
        widths = lane_widths(self.body_widths, iter_vars)
        ndim = len(src_arr_strides) if src_arr_strides is not None else None

        def _stride_is_one(s: symbolic.SymbolicType | int) -> bool:
            # Unit stride is literal int 1; symbolic (``N``, ``N*M``) isn't int-convertible.
            try:
                return int(as_expr(s)) == 1
            except (TypeError, ValueError):
                return False

        # Multi-map: iter_var -> list of source dim indices it dominates.
        iv_to_src_dims: dict[str, list[int]] = defaultdict(list)
        for d, iv_name in enumerate(record.dim_iter_var):
            if iv_name is not None:
                iv_to_src_dims[iv_name].append(d)
        padded_strides = []
        padded_replicate = []
        # Basis computed HERE with the coefficient (interdependent): ``offset_via_strides``
        # forms ``coeff[k] * strides[src_dims[k]] * __l<k>``, so coeff is only correct against
        # its derived basis. Computing them apart (earlier bug) let a non-C layout / diagonal
        # mismatch inflate the offset.
        padded_src_dims = []
        for k in range(K):
            iv = iter_vars[k]
            # Positional default basis = the lib node's own default (innermost K
            # source dims). Used for broadcast dims and as the diagonal fallback.
            pos_default = (ndim - K + k) if ndim is not None else None
            if iv in iv_to_src_dims:
                dims_for_iv = iv_to_src_dims[iv]
                if len(dims_for_iv) == 1:
                    # Single source dim: coeff = affine multiplier, basis = the dim the
                    # iter-var indexes. Correct under ANY layout (Fortran fix: unit-stride dim
                    # need NOT be last).
                    d = dims_for_iv[0]
                    s = record.dim_strides[d]
                    padded_strides.append(s if s is not None else 1)
                    r = record.replicate_factor_per_dim[d]
                    padded_replicate.append(r if r is not None else 1)
                    padded_src_dims.append(d)
                elif src_arr_strides is None:
                    # Diagonal, legacy fallback (no strides supplied): pick the first
                    # dim and leave the basis to the caller / lib-node default.
                    d = dims_for_iv[0]
                    s = record.dim_strides[d]
                    padded_strides.append(s if s is not None else 1)
                    r = record.replicate_factor_per_dim[d]
                    padded_replicate.append(r if r is not None else 1)
                    padded_src_dims.append(pos_default)
                else:
                    # Diagonal: combine per-dim affine strides into one byte stride. ``offset_via_strides`` multiplies
                    # it by ``strides[basis]``, so basis must be a unit-stride indexed dim.
                    all_affine = all(record.dim_strides[d] is not None for d in dims_for_iv)
                    if not all_affine:
                        raise NotImplementedError(
                            f"diagonal access on iter-var {iv!r} spans dims {dims_for_iv}; "
                            f"at least one per-dim stride is None (non-affine) -- "
                            f"cannot express as a single linear stride. Refusing per the "
                            f"diagonal-as-affine design (no gather fallback)."
                        )
                    # No unit-stride spanned dim (diagonal over a strided view in every dim):
                    # positional default would multiply ``combined`` by a NON-unit stride +
                    # inflate the offset (silent OOB / wrong values). Refuse loudly rather than
                    # mis-stride (user: refuse, don't miscompile).
                    unit_dim = next((d for d in dims_for_iv if _stride_is_one(src_arr_strides[d])), None)
                    if unit_dim is None:
                        raise NotImplementedError(
                            f"diagonal access on iter-var {iv!r} spans dims {dims_for_iv} with no unit-stride "
                            f"source dim (strides {[src_arr_strides[d] for d in dims_for_iv]}); the combined "
                            f"byte-stride coeff has no ``strides[basis] == 1`` dim to carry it, so "
                            f"``offset_via_strides`` would inflate it. Refusing per the diagonal-as-affine "
                            f"design (rather than silently mis-striding via the positional default)."
                        )
                    combined = sum(record.dim_strides[d] * src_arr_strides[d] for d in dims_for_iv)
                    padded_strides.append(combined)
                    padded_replicate.append(1)
                    padded_src_dims.append(unit_dim)
            else:
                # BROADCAST tile dim -- this iter_var absent from the subset. stride 0 -> basis
                # irrelevant (term is zero); keep positional default for a stable mapping.
                padded_strides.append(0)
                padded_replicate.append(widths[k])
                padded_src_dims.append(pos_default)
        # When no strides were supplied the basis cannot be resolved here; signal
        # ``None`` so the caller falls back to the lib node's positional default.
        src_dims_out = tuple(padded_src_dims) if src_arr_strides is not None else None
        return tuple(padded_strides), tuple(padded_replicate), src_dims_out

    def _index_symbol_subscripts(self, inner_sdfg: SDFG, inner_state: SDFGState, begin_str: str) -> dict[str, Any]:
        # Map each data-dependent index symbol in ``begin_str`` to the pure array-read :class:`~dace.symbolic.Subscript`
        # defining it.
        import dace.symbolic as symbolic

        defs = build_symbol_definition_map(inner_sdfg, state=inner_state)

        def _chase(name: str, seen: set[str]) -> symbolic.Subscript | None:
            if name in seen:
                return None
            seen.add(name)
            d = defs.get(name)
            if d is None:
                return None
            if isinstance(d, symbolic.Subscript):
                return d
            if d.is_Symbol:  # bare-symbol alias -> follow the chain
                return _chase(str(d), seen)
            return None  # arithmetic definition -> not a pure array read

        out: dict[str, Any] = {}
        for s in symbolic.pystr_to_symbolic(begin_str).free_symbols:
            sub = _chase(str(s), set())
            if sub is not None:
                out[str(s)] = sub
        return out

    def _stage_array_read_tile(
        self,
        inner_state: SDFGState,
        inner_sdfg: SDFG,
        iter_vars: tuple[str, ...],
        sub: ast.Subscript,
        name_hint: str,
        mask_an: AccessNode | None,
    ) -> AccessNode | None:
        # Stage a pure array-read ``Subscript`` as a structured :class:`TileGather` -> per-lane index-tile AccessNode,
        # generalised to K tile dims.
        from dace.symbolic import ONE

        widths = lane_widths(self.body_widths, iter_vars)
        K = len(iter_vars)
        arr_name = str(sub.args[0])
        idx_exprs = list(sub.args[1:])
        arr_desc = inner_sdfg.arrays.get(arr_name)
        if arr_desc is None:
            return None
        arr_subset = subsets.Range([(e, e, 1) for e in idx_exprs])
        record = classify_tile_access(arr_subset, iter_vars=iter_vars, inner_sdfg=inner_sdfg, state=inner_state)
        if PerDimKind.GATHER in set(record.per_dim_kind):
            return None  # nested gather: the index read is itself a gather
        # Map each tile iter-var to the (first) source dim it indexes; tile dim d
        # is a dependency iff its iter-var appears in the read.
        iv_to_src_dim: dict[str, int] = {}
        for k, iv in enumerate(record.dim_iter_var):
            if iv is not None and iv not in iv_to_src_dim:
                iv_to_src_dim[iv] = k
        dep_dims = tuple(d for d in range(K) if iter_vars[d] in iv_to_src_dim)
        if not dep_dims:
            return None  # index does not vary per lane -> not a real gather
        dep_src_dims = tuple(iv_to_src_dim[iter_vars[d]] for d in dep_dims)
        dep_widths = tuple(widths[d] for d in dep_dims)
        dim_strides = tuple((record.dim_strides[k] if record.dim_strides[k] is not None else 1) for k in dep_src_dims)
        replicate = tuple(
            (record.replicate_factor_per_dim[k] if record.replicate_factor_per_dim[k] is not None else 1)
            for k in dep_src_dims
        )
        # Full-K-dim descriptor: W on dep dims (positional), ONE elsewhere.
        dep_set = set(dep_dims)
        dst_shape = tuple(widths[d] if d in dep_set else ONE for d in range(K))
        # Source window: a source dim mapped to a dep tile dim spans that tile
        # dim's width; every other (constant) source dim is a point read.
        src_tile_w = {iv_to_src_dim[iter_vars[d]]: widths[d] for d in dep_dims}
        parts = [(f"{e}:{e}+{src_tile_w[k]}" if k in src_tile_w else f"{e}") for k, e in enumerate(idx_exprs)]
        src_subset = Memlet(f"{arr_name}[{', '.join(parts)}]")
        arr_an = inner_state.add_access(arr_name)
        # Wire the mask only when the index read spans ALL K tile dims (full-tile mask shape ==
        # dep widths). A partial-dep (ONE-padded) index read can't consume the full-tile mask;
        # kept tail-safe by the load window, not masking (mask gates the DATA store, not the
        # index read).
        mask_for_read = mask_an if (mask_an is not None and len(dep_dims) == K) else None
        tile_name, _ = stage_tile_load(
            inner_state,
            arr_an,
            widths=dep_widths,
            src_subset=src_subset,
            name_hint=name_hint,
            dim_strides=dim_strides,
            replicate_factor_per_dim=replicate,
            src_dims=dep_src_dims,
            mask_an=mask_for_read,
            dst_shape=dst_shape,
        )
        return next(n for n in inner_state.nodes() if isinstance(n, AccessNode) and n.data == tile_name)

    def _stage_index_via_tileops(
        self,
        inner_state: SDFGState,
        inner_sdfg: SDFG,
        iter_vars: tuple[str, ...],
        begin_str: str,
        name_hint: str,
        mask_an: AccessNode | None,
    ) -> AccessNode | None:
        # Build a per-lane gather/scatter index as TILE LIB NODES.
        import re

        import dace.symbolic as symbolic

        parsed = symbolic.pystr_to_symbolic(begin_str)
        # A symbol defined as arithmetic over an array read stands for that arithmetic: SymbolSSA's
        # ``j_0 = rank[i] - 1`` makes TSVC s342's ``j_0 + 1`` gather read ``rank[i]``. Substituting it
        # lets the read be staged below like any inline subscript; the symbol chase follows only a
        # bare read or a bare-symbol alias.
        defs = build_symbol_definition_map(inner_sdfg, state=inner_state)
        arithmetic = {}
        for s in parsed.free_symbols:
            d = defs.get(str(s))
            if (
                d is not None
                and not isinstance(d, symbolic.Subscript)
                and not d.is_Symbol
                and d.atoms(symbolic.Subscript)
            ):
                arithmetic[s] = d
        if arithmetic:
            parsed = parsed.xreplace(arithmetic)
            begin_str = str(parsed)
        # A bare array read IS the index (``A[idx[ii]]`` -> Range begin ``idx[ii]``), not a hoisted
        # symbol: stage it directly (also covers the unit fixtures that skip frontend hoisting).
        if isinstance(parsed, symbolic.Subscript):
            return self._stage_array_read_tile(
                inner_state, inner_sdfg, iter_vars, parsed, name_hint=name_hint, mask_an=mask_an
            )
        sym_subs = self._index_symbol_subscripts(inner_sdfg, inner_state, begin_str)
        # Fold INLINE array subscripts of a COMPOUND index (``LEN_1D - ip[i] - 1``, s4114) into the
        # same ``{name: Subscript}`` machinery as frontend-promoted gather-index symbols:
        # substitute each distinct inline subscript with a fresh symbol so the arithmetic-combine
        # tasklet below treats an inline read identically to a hoisted one.
        inline_subs = sorted(set(parsed.atoms(symbolic.Subscript)), key=str)
        if inline_subs:
            for i, sub in enumerate(inline_subs):
                fresh = f"__gidx_inl{i}"
                parsed = parsed.xreplace({sub: symbolic.symbol(fresh)})
                sym_subs[fresh] = sub
            begin_str = str(parsed)
        if not sym_subs:
            # Expression gather (``py_mod(i, K)``, ``i**2``, no array read): compute the per-lane index with a CPP
            # lane loop or, for a tile program, a ``TileIota``.
            free = {str(s) for s in parsed.free_symbols}
            if any(v in free for v in iter_vars):
                from dace.transformation.passes.vectorization.utils.tasklets import materialise_lane_id_index_tile

                return materialise_lane_id_index_tile(
                    inner_state,
                    begin_str,
                    iter_vars,
                    lane_widths(self.body_widths, iter_vars),
                    name_hint=name_hint,
                    as_tile_iota=self.as_tile_iota,
                )
            return None  # no data-dependent symbol / not a lane expr
        sym_to_conn: dict[str, tuple[str, AccessNode]] = {}
        for i, (sname, sub) in enumerate(sorted(sym_subs.items())):
            tile_an = self._stage_array_read_tile(
                inner_state, inner_sdfg, iter_vars, sub, name_hint=f"{name_hint}_load{i}", mask_an=mask_an
            )
            if tile_an is None:
                return None  # inner read unsupported
            sym_to_conn[sname] = (f"_in{i}", tile_an)
        # Pure single-symbol index (``begin_str == "jo"`` / ``"__sym"``): the
        # load tile IS the index -- no arithmetic tasklet needed.
        stripped = begin_str.strip()
        if len(sym_to_conn) == 1 and stripped in sym_to_conn:
            return sym_to_conn[stripped][1]
        # Arithmetic index (``jo - 1``): one Python tasklet over the original index text with data symbols
        # renamed to connectors (word-boundary substitution); every input index tile must have full shape.
        in_shapes = [tuple(inner_sdfg.arrays[tile.data].shape) for (_, tile) in sym_to_conn.values()]
        common = in_shapes[0]
        if any(s != common for s in in_shapes[1:]):
            raise NotImplementedError(
                f"_stage_index_via_tileops: arithmetic gather index {begin_str!r} mixes index tiles of "
                f"differing shapes {in_shapes}; broadcasting collapsed index tiles through tile-op "
                f"arithmetic is a design boundary (discuss before extending)."
            )
        if any(has_one_marker(s) for s in common):
            raise NotImplementedError(
                f"_stage_index_via_tileops: arithmetic gather index {begin_str!r} over a partially-"
                f"collapsed index tile {common}; tile-op arithmetic carries integer widths and cannot "
                f"operate on a ONE broadcast dim (discuss ONE-aware TileBinop/TileUnop)."
            )
        body = begin_str
        for sname, (conn, _tile) in sym_to_conn.items():
            body = re.sub(rf"\b{re.escape(sname)}\b", conn, body)
        idx_dtype = inner_sdfg.arrays[next(iter(sym_to_conn.values()))[1].data].dtype
        out_name, _ = inner_sdfg.add_array(
            name_hint,
            shape=common,
            dtype=idx_dtype,
            transient=True,
            storage=dtypes.StorageType.Register,
            find_new_name=True,
        )
        out_an = inner_state.add_access(out_name)
        t = inner_state.add_tasklet(
            name=f"idxarith_{out_name}",
            inputs=OrderedSet(conn for conn, _ in sym_to_conn.values()),
            outputs={"_out"},
            code=f"_out = {body}",
            language=dtypes.Language.Python,
        )
        full = ", ".join(f"0:{s}" for s in common)
        for sname, (conn, tile_an) in sym_to_conn.items():
            inner_state.add_edge(tile_an, None, t, conn, Memlet(f"{tile_an.data}[{full}]"))
        inner_state.add_edge(t, "_out", out_an, None, Memlet(f"{out_name}[{full}]"))
        return out_an

    def _find_inner_mask_name(self, inner_sdfg: SDFG) -> str | None:
        # Find the body-NSDFG's iteration mask array name, or None if no mask is in scope.
        from dace.transformation.passes.vectorization.utils.name_schemes import TileNameScheme

        base = TileNameScheme.ITER_MASK
        if base in inner_sdfg.arrays:
            return base
        for name in inner_sdfg.arrays:
            if name.startswith(f"{base}_"):
                return name
        return None

    def _is_global_tile_copy_consumer(
        self, inner_state: SDFGState, edge: MultiConnectorEdge[Memlet], iter_vars: tuple[str, ...]
    ) -> bool:
        # True when ``edge`` copies straight into a global array over a tile-varying window -- the shape
        # :meth:`stage_store_to_output` can turn into a ``TileScatter``.
        if not iter_vars or not isinstance(edge.dst, AccessNode):
            return False
        inner_sdfg = inner_state.sdfg
        desc = inner_sdfg.arrays.get(edge.dst.data)
        if not isinstance(desc, data.Array) or desc.transient or len(desc.shape) < len(iter_vars):
            return False
        try:
            dst_sub = an_side_subset(edge, edge.dst, inner_sdfg, inner_state)
        except Exception:  # noqa: BLE001 -- exotic edge: not a shape we can classify
            return False
        if dst_sub is None:
            return False
        record = classify_tile_access(dst_sub, iter_vars=iter_vars, inner_sdfg=inner_sdfg, state=inner_state)
        kinds = set(record.per_dim_kind)
        return bool(kinds) and kinds != {PerDimKind.CONSTANT} and PerDimKind.GATHER not in kinds

    def _mask_an(self, inner_state: SDFGState, mask_name: str | None) -> AccessNode | None:
        # The iteration-mask AccessNode to wire into a consumer, or None when no mask is in scope.
        return self._find_mask_producer_an(inner_state, mask_name) if mask_name else None

    def _find_mask_producer_an(self, inner_state: SDFGState, mask_name: str) -> AccessNode | None:
        # Find the AccessNode the TileMaskGen writes to (its OUTPUT side).
        from dace.libraries.tileops import TileMaskGen

        for n in inner_state.nodes():
            if not isinstance(n, TileMaskGen):
                continue
            for out_edge in inner_state.out_edges(n):
                if (
                    out_edge.src_conn == "_o"
                    and isinstance(out_edge.dst, AccessNode)
                    and out_edge.dst.data == mask_name
                ):
                    return out_edge.dst
        # Cross-state fallback: the mask may be produced by a TileMaskGen in an earlier state; without it
        # the masked-tail scatter store runs unmasked and writes out of bounds.
        sdfg = inner_state.sdfg
        if mask_name in sdfg.arrays and any(isinstance(n, TileMaskGen) for s in sdfg.states() for n in s.nodes()):
            existing = next((n for n in inner_state.nodes() if isinstance(n, AccessNode) and n.data == mask_name), None)
            return existing if existing is not None else inner_state.add_access(mask_name)
        return None

    def _bridge_memlet(self, inner_sdfg: SDFG, bridge_name: str) -> Memlet:
        # Build a memlet for the WHOLE bridge transient (matches the converter's contract that rewired edges feed the
        # entire tile).
        desc = inner_sdfg.arrays[bridge_name]
        shape = tuple(desc.shape) if desc.shape else None
        if shape and len(shape) > 0:
            subset = ", ".join(f"0:{s}" for s in shape)
            return Memlet(f"{bridge_name}[{subset}]")
        # Scalar bridge (dace.data.Scalar) -- no subset.
        return Memlet(data=bridge_name)

    def _find_existing_bridge_an(self, inner_state: SDFGState, bridge_name: str, side: str) -> AccessNode | None:
        # Find the existing bridge AccessNode the staging helper just created -- ``side='read'`` = one w/ IN edges
        # (TileGather's _dst target); ``side='write'`` = one w/ OUT edges (TileScatter's _src source).
        for node in inner_state.nodes():
            if not isinstance(node, AccessNode) or node.data != bridge_name:
                continue
            if side == "read" and inner_state.in_degree(node) > 0:
                return node
            if side == "write" and inner_state.out_degree(node) > 0:
                return node
        return None

    def _rewire_producers_to_bridge(
        self,
        inner_state: SDFGState,
        original_an: AccessNode,
        bridge_name: str,
        original_in_edges: list[MultiConnectorEdge[Memlet]],
        widths: tuple[int, ...],
    ) -> None:
        # Write-side symmetric of :meth:`_rewire_consumers_to_bridge`.
        bridge_memlet_template = self._bridge_memlet(inner_state.sdfg, bridge_name)
        bridge_is_tile = bridge_memlet_template.subset is not None and bridge_memlet_template.subset.num_elements() != 1
        shared_bridge_an = self._find_existing_bridge_an(inner_state, bridge_name, side="write")
        for old_edge in original_in_edges:
            if (
                isinstance(old_edge.src, TILE_TRANSFER_NODES)
                and old_edge.src_conn == old_edge.src.OUTPUT_CONNECTOR_NAME
            ):
                continue
            bridge_an = shared_bridge_an or inner_state.add_access(bridge_name)
            if bridge_is_tile and is_scalar_or_len1_source(inner_state, old_edge):
                # A single-element producer cannot fill W lanes (WidenAccesses keeps it Scalar on purpose); splat
                # it through ``TileGather(Scalar)`` instead of reading past its one element.
                src_memlet = Memlet(
                    data=old_edge.src.data, subset=an_side_subset(old_edge, old_edge.src, inner_state.sdfg, inner_state)
                )
                splat_scalar_to_tile(
                    inner_state,
                    f"{bridge_name}_bcast",
                    old_edge.src,
                    old_edge.src_conn,
                    src_memlet,
                    bridge_an,
                    old_edge.dst_conn,
                    bridge_name,
                    widths,
                )
                inner_state.remove_edge(old_edge)
                continue
            new_memlet = Memlet.from_memlet(bridge_memlet_template)
            # Per 3.8.3 row 1: AN -> AN edges survive only when the destination is a
            # Scalar bridge (CONSTANT staging output). For Array tile bridges the
            # consumer reads the FULL tile -- bridge_memlet_template encodes that and
            # ``other_subset`` would carry a stale value (``[0]`` from a former Scalar).
            # The copy's memlet may name either end; the source side is read off the edge.
            if (
                isinstance(old_edge.src, AccessNode)
                and old_edge.data.other_subset is not None
                and isinstance(inner_state.sdfg.arrays.get(old_edge.src.data), data.Scalar)
            ):
                source = old_edge.data.get_src_subset(old_edge, inner_state)
                new_memlet.other_subset = subsets.Range(list(as_range(source).ranges))
            inner_state.add_edge(old_edge.src, old_edge.src_conn, bridge_an, old_edge.dst_conn, new_memlet)
            inner_state.remove_edge(old_edge)

    def stage_store_to_output(
        self,
        inner_state: SDFGState,
        bridge_an: AccessNode,
        consumer_an: AccessNode,
        iter_vars: tuple[str, ...],
        orig_edge: MultiConnectorEdge[Memlet] | None = None,
    ) -> bool:
        # Phase A1: insert :class:`TileScatter` between a tile-shape bridge and a non-transient output AN.
        sdfg = inner_state.sdfg
        bridge_desc = sdfg.arrays.get(bridge_an.data)
        consumer_desc = sdfg.arrays.get(consumer_an.data)
        if bridge_desc is None or consumer_desc is None:
            return False
        if not isinstance(bridge_desc, data.Array) or not isinstance(consumer_desc, data.Array):
            return False
        if bridge_desc.transient is False:
            return False
        if consumer_desc.transient is True:
            return False
        K = len(iter_vars)
        widths = lane_widths(self.body_widths, iter_vars)
        consumer_shape = tuple(consumer_desc.shape)
        D = len(consumer_shape)
        if D < K:
            return False
        # Per-iteration begin for each consumer dim, taken from the original write memlet's consumer-side subset: an
        # OUTER (non-tile) dim's own begin, a tile dim's begin when it is its iterator shifted by a constant
        # (``acc[i - 1]``). Full extent / the bare iterator only as a fallback when that subset is missing or
        # rank-mismatched.
        prefix_begins = None
        tile_begins: list = [iter_vars[k] for k in range(K)]
        if orig_edge is not None:
            try:
                _sd, _ss, dst_data, dst_subset = infer_edge_endpoints(orig_edge, sdfg, inner_state)
                if dst_data == consumer_an.data and dst_subset is not None and len(dst_subset.ranges) == D:
                    if not self.tile_dims_trail(dst_subset, iter_vars):
                        # A tile iterator indexes another dimension (the mirror ``corr[j, i]`` of a symmetrize, the
                        # row iterator first): store along the dimension it indexes
                        return self.stage_placed_store(inner_state, bridge_an, consumer_an, dst_subset, iter_vars)
                    prefix_begins = [dst_subset.ranges[d][0] for d in range(D - K)]
                    for k in range(K):
                        begin = symbolic.pystr_to_symbolic(dst_subset.ranges[D - K + k][0])
                        named = [s for s in begin.free_symbols if str(s) == iter_vars[k]]
                        if len(named) == 1 and named[0] not in (begin - named[0]).free_symbols:
                            tile_begins[k] = begin
            except VectorizeUnsupported:
                raise
            except Exception:  # noqa: BLE001 -- exotic edge; fall back to full extent
                prefix_begins = None
        if prefix_begins is not None:
            prefix_parts = [f"{b}:{b} + 1" for b in prefix_begins]
        else:
            prefix_parts = [f"0:{consumer_shape[d]}" for d in range(D - K)]
        tile_parts = [f"{tile_begins[k]}:{tile_begins[k]} + {widths[k]}" for k in range(K)]
        dst_subset_str = ", ".join(prefix_parts + tile_parts)
        # Mask the bridge -> output store when an iteration mask is in scope, else the tail lanes write out
        # of bounds. The mask producer may live in another state.
        mask_name = self._find_inner_mask_name(sdfg)
        mask_an = self._find_mask_producer_an(inner_state, mask_name) if mask_name else None
        dst_window = subsets.Range.from_string(dst_subset_str)
        if stages_as_masked_copy(consumer_desc, dst_window, widths, widths, None, None, None, (), "Tile", True):
            store = MaskedCopyLibraryNode(
                f"store_{bridge_an.data}_to_{consumer_an.data}", widths=widths, has_mask=mask_an is not None
            )
        else:
            store = TileScatter(
                name=f"store_{bridge_an.data}_to_{consumer_an.data}", widths=widths, has_mask=mask_an is not None
            )
        inner_state.add_node(store)
        src_subset_str = ", ".join(f"0:{w}" for w in widths)
        inner_state.add_edge(
            bridge_an, None, store, store.INPUT_CONNECTOR_NAME, Memlet(f"{bridge_an.data}[{src_subset_str}]")
        )
        if mask_an is not None:
            mask_subset_str = ", ".join(f"0:{w}" for w in widths)
            inner_state.add_edge(mask_an, None, store, "_mask", Memlet(f"{mask_an.data}[{mask_subset_str}]"))
        inner_state.add_edge(
            store, store.OUTPUT_CONNECTOR_NAME, consumer_an, None, Memlet(data=consumer_an.data, subset=dst_subset_str)
        )
        return True

    @staticmethod
    def tile_dims_trail(dst_subset: subsets.Range, iter_vars: tuple[str, ...]) -> bool:
        """Whether tile iterator ``k`` of ``K`` appears in destination dimension ``D - K + k`` and in no other."""
        dims, count = len(dst_subset.ranges), len(iter_vars)
        for d, rng in enumerate(dst_subset.ranges):
            names = {str(sym) for sym in symbolic.pystr_to_symbolic(rng[0]).free_symbols}
            for k, var in enumerate(iter_vars):
                if (var in names) != (d == dims - count + k):
                    return False
        return True

    def stage_placed_store(
        self,
        inner_state: SDFGState,
        bridge_an: AccessNode,
        consumer_an: AccessNode,
        dst_subset: subsets.Range,
        iter_vars: tuple[str, ...],
    ) -> bool:
        """Store ``bridge_an`` into ``consumer_an`` along the destination dimensions the tile iterators index, as the
        structured write phase does (:meth:`stage_write_group`)."""
        sdfg = inner_state.sdfg
        desc = sdfg.arrays[consumer_an.data]
        record = classify_tile_access(dst_subset, iter_vars=iter_vars, inner_sdfg=sdfg, state=inner_state)
        kinds = set(record.per_dim_kind)
        if not kinds or kinds == {PerDimKind.CONSTANT} or PerDimKind.GATHER in kinds:
            raise VectorizeUnsupported(
                f"InsertTileLoadStore: the store into '{consumer_an.data}' at {dst_subset} is no structured tile window"
            )
        refuse_linearized_multi_var_dim(record, consumer_an.data, dst_subset, iter_vars)
        strides, replicate, dst_dims = self._pad_to_tile_dims(
            record, iter_vars, src_arr_strides=tuple(desc.strides) if desc.strides else None
        )
        widths = lane_widths(self.body_widths, iter_vars)
        mask_name = self._find_inner_mask_name(sdfg)
        mask_an = self._find_mask_producer_an(inner_state, mask_name) if mask_name else None
        label = f"store_{bridge_an.data}_to_{consumer_an.data}"
        if stages_as_masked_copy(desc, dst_subset, widths, widths, strides, dst_dims, None, (), "Tile", True):
            store = MaskedCopyLibraryNode(label, widths=widths, has_mask=mask_an is not None)
        else:
            store = TileScatter(
                name=label, widths=widths, dim_strides=strides, dst_dims=dst_dims, has_mask=mask_an is not None
            )
        inner_state.add_node(store)
        lanes = ", ".join(f"0:{w}" for w in widths)
        inner_state.add_edge(bridge_an, None, store, store.INPUT_CONNECTOR_NAME, Memlet(f"{bridge_an.data}[{lanes}]"))
        if mask_an is not None:
            inner_state.add_edge(mask_an, None, store, "_mask", Memlet(f"{mask_an.data}[{lanes}]"))
        written = Memlet(data=consumer_an.data, subset=copy.deepcopy(dst_subset))
        inner_state.add_edge(store, store.OUTPUT_CONNECTOR_NAME, consumer_an, None, written)
        return True

    def _resize_scalar_chain_downstream_of_tiles(
        self, inner_state: SDFGState, widths: tuple[int, ...] | None = None
    ) -> int:
        # Phase A6: for ``dst[idx[i]] = src[i] + 1.0`` (``i`` the vector param) the WHOLE chain should be tile-shape --
        # no scalar transients between the tile source (TileGather output) and tile sink (TileScatter input).
        from dace.sdfg.nodes import Tasklet

        sdfg = inner_state.sdfg
        widths = self.body_widths if widths is None else widths
        target_shape = (widths[0],) if len(widths) == 1 else tuple(widths)
        target_subset = ", ".join(f"0:{w}" for w in widths)

        def _has_tile_shaped_input(node: Node) -> bool:
            for e in inner_state.in_edges(node):
                if e.data is None:
                    continue
                src_desc = sdfg.arrays.get(e.data.data)
                if not isinstance(src_desc, data.Array):
                    continue
                src_shape = tuple(src_desc.shape)
                for s, w in zip(src_shape, widths):
                    try:
                        if int(s) == w:
                            return True
                    except (TypeError, ValueError):
                        continue
            return False

        # ANALYZE: BFS from tile-input tasklets, collect ANs to resize.
        to_resize: list[str] = []
        memlets_to_update: list = []
        queue: list = [n for n in inner_state.nodes() if isinstance(n, Tasklet) and _has_tile_shaped_input(n)]
        seen_tasklets = {id(t) for t in queue}
        while queue:
            tasklet = queue.pop(0)
            for e in inner_state.out_edges(tasklet):
                if not isinstance(e.dst, AccessNode):
                    continue
                desc = sdfg.arrays.get(e.dst.data)
                if desc is None or not desc.transient:
                    continue
                if not (isinstance(desc, data.Scalar) or (isinstance(desc, data.Array) and tuple(desc.shape) == (1,))):
                    continue
                if e.dst.data not in to_resize:
                    to_resize.append(e.dst.data)
                memlets_to_update.append(e)
                # Walk downstream of this AN: capture all out-edges, queue any
                # further tasklets so we resize THEIR scalar outputs too.
                for downstream in inner_state.out_edges(e.dst):
                    # Ordering edge, not part of the tile-shape chain: forcing a subset malforms it.
                    if downstream.data.is_empty():
                        continue
                    memlets_to_update.append(downstream)
                    if isinstance(downstream.dst, Tasklet) and id(downstream.dst) not in seen_tasklets:
                        seen_tasklets.add(id(downstream.dst))
                        queue.append(downstream.dst)
        if not to_resize:
            return 0
        # APPLY: batched mutation.
        for scalar_data in to_resize:
            old_desc = sdfg.arrays[scalar_data]
            new_desc = data.Array(
                dtype=old_desc.dtype, shape=target_shape, transient=True, storage=dtypes.StorageType.Register
            )
            sdfg.arrays[scalar_data] = new_desc
        for edge in memlets_to_update:
            edge.data.subset = subsets.Range.from_string(target_subset)
        return len(to_resize)

    def _rewire_consumers_to_bridge(
        self,
        inner_state: SDFGState,
        original_an: AccessNode,
        bridge_name: str,
        original_out_edges: list[MultiConnectorEdge[Memlet]],
        iter_vars: tuple[str, ...] = (),
    ) -> None:
        # Redirect each consumer edge that read from ``original_an`` to the SAME bridge AccessNode the staging helper
        # produced (TileGather._dst target).
        bridge_memlet_template = self._bridge_memlet(inner_state.sdfg, bridge_name)
        shared_bridge_an = self._find_existing_bridge_an(inner_state, bridge_name, side="read")
        for old_edge in original_out_edges:
            if isinstance(old_edge.dst, AccessNode) and old_edge.dst.data == bridge_name:
                continue
            if isinstance(old_edge.dst, TILE_TRANSFER_NODES) and old_edge.dst_conn == old_edge.dst.INPUT_CONNECTOR_NAME:
                continue
            bridge_an = shared_bridge_an or inner_state.add_access(bridge_name)
            if is_scatter_add(inner_state, old_edge):
                # A copy that adds into data-indexed elements keeps its target subset, which the write phase scatters
                target = old_edge.data.get_dst_subset(old_edge, inner_state)
                source = copy.deepcopy(bridge_memlet_template.subset)
                added = Memlet(data=old_edge.dst.data, subset=target, other_subset=source, wcr=old_edge.data.wcr)
                inner_state.add_edge(bridge_an, None, old_edge.dst, old_edge.dst_conn, added)
                inner_state.remove_edge(old_edge)
                continue
            # Every transient is already widened, so the only scalar write left is to a non-transient output
            # (``no_transient_scalar_stores``). Non-Scalar consumers go through a TileScatter, not CopyND.
            if (
                iter_vars
                and isinstance(old_edge.dst, AccessNode)
                and self.stage_store_to_output(inner_state, bridge_an, old_edge.dst, iter_vars, old_edge)
            ):
                inner_state.remove_edge(old_edge)
                continue
            new_memlet = Memlet.from_memlet(bridge_memlet_template)
            # Per 3.8.3 row 1: AN -> AN edges survive only when the destination is a
            # Scalar bridge (CONSTANT staging output). For Array tile bridges the
            # consumer reads the FULL tile -- bridge_memlet_template encodes that and
            # ``other_subset`` would carry a stale value (``[0]`` from a former Scalar).
            # The copy's memlet may name either end; the destination side is read off the edge.
            if (
                isinstance(old_edge.dst, AccessNode)
                and old_edge.data.other_subset is not None
                and isinstance(inner_state.sdfg.arrays.get(old_edge.dst.data), data.Scalar)
            ):
                target = old_edge.data.get_dst_subset(old_edge, inner_state)
                new_memlet.other_subset = subsets.Range(list(as_range(target).ranges))
            inner_state.add_edge(bridge_an, None, old_edge.dst, old_edge.dst_conn, new_memlet)
            inner_state.remove_edge(old_edge)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Walk every tile-tagged body NSDFG; stage each global access.

        :param sdfg: Top-level SDFG.
        :param pipeline_results: Pipeline results (unused).
        :returns: Number of ANs staged across the SDFG, or ``None`` if zero.
        """
        total = 0
        for _state, nsdfg_node, map_entry in tile_body_nsdfgs(sdfg, self.widths):
            self.body_widths = map_tile_widths(_state, map_entry, self.widths)
            params = map_entry.map.params
            iter_vars = tuple(params[len(params) - len(self.body_widths) :])
            try:
                total += self._stage_inner_body(_state, nsdfg_node.sdfg, iter_vars)
            except VectorizeUnsupported as unsupported:
                # Confined to the map being staged when the raiser could not name one.
                raise VectorizeUnsupported(
                    str(unsupported), unsupported.maps or (map_entry.map.label,)
                ) from unsupported
            finally:
                self.body_widths = self.widths
            # Audit the design 3.8.3 lib-node-boundary invariant on every touched
            # body state: loud failure surfaces stale ``other_subset`` at staging
            # time, not as ``StopIteration`` in codegen's strided-copy shape inference.
            for inner_state in nsdfg_node.sdfg.states():
                _assert_post_stage_invariants(inner_state)
        # Post-conditions.
        assert_invariant(
            no_memlet_dim_mismatch(sdfg),
            "InsertTileLoadStore",
            "memlet subset and other_subset have matching dimensionality",
        )
        assert_invariant(
            no_duplicate_connector_edges(sdfg),
            "InsertTileLoadStore",
            "no duplicate connector edges (lib-node / NSDFG / tasklet)",
        )
        assert_invariant(
            memlet_subset_matches_descriptor(sdfg),
            "InsertTileLoadStore",
            "every memlet subset rank matches its descriptor rank",
        )
        assert_invariant(
            no_transient_scalar_stores(sdfg),
            "InsertTileLoadStore",
            "no scalar stores except to a non-transient program output",
        )
        return total or None


@properties.make_properties
@transformation.explicit_cf_compatible
class PruneUnreadConstantBridges(ppl.Pass):
    """Drop a one-element bridge :class:`InsertTileLoadStore` staged a loop-invariant read through, once nothing reads
    it: the consumer it was staged for may have become a reduction that writes the element instead. A target that
    holds registers as values (the Python tile dialects, CUDA Tile C++) would otherwise read that element before any
    program wrote it."""

    CATEGORY: str = "Vectorization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.AccessNodes | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        removed = 0
        for nested in sdfg.all_sdfgs_recursive():
            # An interstate edge or a loop or branch condition reads a container without an access node
            accesses: dict[str, int] = {
                name: 1 for edge in nested.all_interstate_edges() for name in edge.data.read_symbols()
            }
            for region in nested.all_control_flow_regions():
                accesses.update(dict.fromkeys(map(str, region.free_symbols), 1))
            for state in nested.states():
                for node in state.data_nodes():
                    accesses[node.data] = accesses.get(node.data, 0) + 1
            for state in nested.states():
                for node in list(state.data_nodes()):
                    desc = nested.arrays[node.data]
                    in_edges = state.in_edges(node)
                    if (
                        not desc.transient
                        or desc.total_size != 1
                        or accesses[node.data] != 1
                        or state.out_degree(node) != 0
                        or len(in_edges) != 1
                        or not isinstance(in_edges[0].src, AccessNode)
                    ):
                        continue
                    source = in_edges[0].src
                    state.remove_node(node)
                    if state.degree(source) == 0:
                        state.remove_node(source)
                    nested.remove_data(node.data, validate=False)
                    removed += 1
        return removed or None
