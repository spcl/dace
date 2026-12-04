# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Shared imports, symbols, and reusable SDFG fixtures for the topical
vectorization test files in this directory.

All `_get_*_sdfg` fixtures and the `run_vectorization_test` harness live here
so each topical `test_*.py` file imports them rather than redefining.
"""

import copy
import os
import re
from collections.abc import Callable

import numpy

import dace
from dace import InterstateEdge
from dace.properties import CodeBlock
from dace.sdfg import ControlFlowRegion
from dace.sdfg.sdfg import scope_bound_names
from dace.sdfg.state import ConditionalBlock
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA, BranchMode, RemainderStrategy
from tests.passes.vectorization.tile_assertions import tile_library_nodes

N = dace.symbol("N")
S1 = dace.symbol("S1")
S2 = dace.symbol("S2")
S = dace.symbol("S")
klev = dace.symbol("klev")
kidia = dace.symbol("kidia")
kfdia = dace.symbol("kfdia")
n = dace.symbol("n")  # number of rows
m = dace.symbol("m")  # number of columns
nnz = dace.symbol("nnz")  # number of nonzeros
C = 32
ssym = dace.symbolic.symbol("ssym")
Y = dace.symbolic.symbol("Y")
X = dace.symbolic.symbol("X")
KLON = dace.symbol("KLON")
KLEV = dace.symbol("KLEV")
NCLDQL = dace.symbol("NCLDQL")
NCLDQI = dace.symbol("NCLDQI")


def undeclare_scope_bound_symbols(sdfg: dace.SDFG) -> None:
    """The builders declare one symbol set on both SDFGs; a map or loop of ``sdfg`` binds some of them, and an
    iterator is never an SDFG symbol."""
    for name in sorted(scope_bound_names(sdfg) & sdfg.symbols.keys()):
        sdfg.remove_symbol(name)


def _innermost_map_K(sdfg: dace.SDFG, loop_to_map_permissive: bool = False) -> int | None:
    """Return the number of params of the innermost map in ``sdfg``.

    Walks every map entry; an entry is "innermost" when no other map
    entry lies anywhere downstream within its scope. When the SDFG has
    no MapEntry yet but DOES contain ``LoopRegion``s, a throwaway probe
    runs ``LoopToMap`` (the orchestrator's front-of-pipeline stage) on a
    deep copy so callers see the K the orchestrator will tile.

    :param sdfg: SDFG to inspect.
    :param loop_to_map_permissive: probe ``LoopToMap`` the way the caller will run it. A scatter
        loop (``a[idx[i]] = ...``) only parallelises permissively, so a strict probe reports no
        map for a kernel the orchestrator does tile -- and the harness then skipped the pass.
    :returns: ``len(map.params)`` of the first innermost map found, or
        ``None`` when no map is present even after the probe ``LoopToMap``.
    """

    def _scan(graph):
        cands = []
        for n, g in graph.all_nodes_recursive():
            if not (isinstance(n, dace.nodes.MapEntry) and isinstance(g, dace.SDFGState)):
                continue
            between = g.all_nodes_between(n, g.exit_node(n)) or set()
            if any(isinstance(m, dace.nodes.MapEntry) for m in between):
                continue
            cands.append(n)
        return cands

    candidates = _scan(sdfg)
    if candidates:
        return len(candidates[0].map.params)

    # No map yet — probe LoopToMap on a copy so loop-carrying kernels
    # (e.g. raw Python ``@dace.program`` for-loops) still report K.
    from dace.transformation.interstate import LoopToMap

    probe = copy.deepcopy(sdfg)
    probe.apply_transformations_repeated(LoopToMap(), permissive=loop_to_map_permissive, validate=False)
    candidates = _scan(probe)
    if not candidates:
        return None
    return len(candidates[0].map.params)


def _collapsible_innermost_K(sdfg: dace.SDFG, loop_to_map_permissive: bool = False) -> int | None:
    """Return the K an innermost map exposes *after* collapsing nested maps.

    A realistic K-dim kernel (``LoopToMap`` -> ``simplify``) leaves
    perfectly-nested single-param maps (``for i: for j:`` becomes an ``i``
    map wrapping a ``j`` map), so a raw param count reports K=1 and the
    tile arm would silently degrade a 2D kernel to a 1D inner-dim tile.
    Mirror the orchestrator's front-of-pipeline ``MapCollapse`` on a
    throwaway copy to report the K the orchestrator will actually tile.

    :param sdfg: SDFG to inspect (not mutated).
    :returns: ``len(map.params)`` of the innermost map after collapse, or
        ``None`` when no map is present.
    """
    from dace.sdfg import infer_types
    from dace.transformation.dataflow import MapCollapse

    probe = copy.deepcopy(sdfg)
    # Mirror the orchestrator's front-of-pipeline schedule assignment BEFORE probing the
    # collapse (VectorizeMultiDim runs ``set_default_schedule_and_storage_types`` ahead of
    # ``normalize_loop_nests``). It stamps the outer map ``CPU_Multicore`` and nested maps
    # ``Sequential``, and ``MapCollapse(permissive=False)`` refuses a schedule-mismatched pair.
    # Probing on the raw ``Default``==``Default`` SDFG over-reports K -- a collapse the real
    # pipeline cannot perform -- so the tile arm would request a K the orchestrator can't tile.
    # Assigning schedules first reports the K the orchestrator actually reaches (e.g. a 2-D
    # ``for i: for j:`` nest with a parallel outer + sequential inner reports K=1, matching the
    # tiler; a 4-D nest whose 3 inner maps are all Sequential still collapses to K=3).
    infer_types.set_default_schedule_and_storage_types(probe, None)
    probe.apply_transformations_repeated(MapCollapse(), permissive=False, validate=False)
    return _innermost_map_K(probe, loop_to_map_permissive)


def _auto_tile_widths(sdfg: dace.SDFG, vector_width: int, loop_to_map_permissive: bool = False) -> tuple[int, ...]:
    """Pick ``widths`` for ``VectorizeCPUMultiDim`` from the SDFG's
    innermost map's *collapsed* dimensionality.

    :param sdfg: SDFG to inspect.
    :param vector_width: Innermost-dim tile width
        (forwarded from the test).
    :returns: ``(vector_width,)`` for K=1, ``(8, vector_width)`` for
        K=2 (or higher). Caps at K=2 — the v2 MVP exercises K=1 and
        K=2; K=3 is supported by the lib nodes but not auto-picked. The K
        is taken after a probe ``MapCollapse`` so a perfectly-nested 2D
        kernel picks K=2 (not the un-collapsed-map K=1).

        K=2 is rejected — and the chooser drops to K=1 — when the outer
        tiled dim's trip is statically known and < 8 (the outer tile width).
        E.g. ``[4, 8192]`` returns ``(vector_width,)`` because a (8, W)
        tile cannot fit the 4-wide outer dim. The inner dim still tiles
        at W; the outer dim sequentialises (CLOUDSC ``klon, 5, 5`` pattern).
    """
    K = _collapsible_innermost_K(sdfg, loop_to_map_permissive)
    if K is None or K < 1:
        return (vector_width,)
    if K == 1:
        return (vector_width,)
    # K >= 2: verify the outer tiled dim's static trip can fit the outer
    # tile width (8). If it can't, drop to K=1 — the inner W-wide dim
    # still tiles, the outer dim sequentialises.
    if not _outer_tiled_dim_fits(sdfg, outer_tile_width=8):
        return (vector_width,)
    return (8, vector_width)


def _outer_tiled_dim_fits(sdfg: dace.SDFG, outer_tile_width: int) -> bool:
    """Return ``False`` when the post-collapse innermost map's second-from-
    last dim has a statically-known trip < ``outer_tile_width``.

    Symbolic trips return ``True`` (assumed to fit; the runtime guard
    emitted by :class:`MarkTileDims` catches a runtime violation). Returns
    ``True`` when no map is found (caller already handled K via
    ``_collapsible_innermost_K``).
    """
    from dace.transformation.dataflow import MapCollapse

    probe = copy.deepcopy(sdfg)
    probe.apply_transformations_repeated(MapCollapse(), permissive=False, validate=False)
    for n, g in probe.all_nodes_recursive():
        if not (isinstance(n, dace.nodes.MapEntry) and isinstance(g, dace.SDFGState)):
            continue
        between = g.all_nodes_between(n, g.exit_node(n)) or set()
        if any(isinstance(m, dace.nodes.MapEntry) for m in between):
            continue
        ranges = list(n.map.range.ranges)
        if len(ranges) < 2:
            return True  # K=1 only, no outer dim to check
        lb, ub, _ = ranges[-2]
        try:
            trip = int(dace.symbolic.simplify(ub - lb + 1))
        except (TypeError, ValueError):
            return True  # symbolic — assume fits
        return trip >= outer_tile_width
    return True


def _tile_nodes_skip_reason(
    sdfg: dace.SDFG, branch_mode: BranchMode, remainder_strategy: str, emission_style: str, loop_to_map_permissive: bool
):
    """Return a non-empty skip reason for the ``tile_nodes`` arm when
    the test's knob combination is outside the v2 locked-knob shape.

    :param sdfg: The kernel's SDFG (post-simplify, pre-vectorize).
    :returns: A short string explaining the skip, or ``""`` when the
        knobs are compatible with the v2 path.
    """
    if remainder_strategy not in ("scalar", "masked"):
        return f"remainder_strategy={remainder_strategy!r} (tile path supports scalar/masked)"
    if emission_style != "default":
        return f"emission_style={emission_style!r} (tile path supports default)"
    # ``loop_to_map_permissive`` IS supported on the tile path now (threaded into
    # the orchestrator's LoopToMap call) — scatter benchmarks set it True so the
    # scatter loop parallelises and the tile path can vectorise it. No skip.
    if _innermost_map_K(sdfg, loop_to_map_permissive) is None:
        return "no innermost map (v2 has nothing to tile)"
    return ""


def run_vectorization_test(
    dace_func: dace.SDFG | Callable,
    arrays,
    params,
    vector_width=8,
    simplify=True,
    skip_simplify=None,
    sdfg_name=None,
    insert_copies=True,
    cleanup=False,
    from_sdfg=False,
    no_inline=False,
    exact=None,
    branch_mode: BranchMode = BranchMode.MERGE,
    remainder_strategy: str = "scalar",
    param_tag: str = None,
    loop_to_map_permissive: bool = False,
    emission_style: str = "default",
    vectorize_config: str = "tile_nodes",
    scalar_remainder_emit: str = "scalar",
    expect_no_tiling: bool = False,
    canon_lift_copy: bool = True,
):

    import pytest

    # ``--run-full-matrix`` hook: when the flag is set, the test was
    # parametrised over knob fixtures it does NOT declare in its signature.
    # Pick up those knob values from ``request.getfixturevalue`` so the
    # caller's defaults (or explicit kwargs) are overridden by the
    # parametrised value. Tests that DO declare the knob in their signature
    # already passed the right value as a kwarg — those override the
    # request lookup. Tests that don't go through pytest entirely (e.g.
    # __main__ direct invocation) have no active request; fallback to
    # whatever the caller passed.
    try:
        request = pytest.fixture_request_or_none() if hasattr(pytest, "fixture_request_or_none") else None
    except Exception:
        request = None
    if request is None:
        # Resolve the active pytest request via the test's introspection.
        # ``pytest`` doesn't expose a public "current request"; instead we
        # look up the caller's local ``request`` fixture via the harness's
        # frame. Tests that take ``request`` make it visible; for tests that
        # don't, knob fallbacks stay on the kwargs path.
        import inspect

        for frame in inspect.stack()[1:]:
            candidate = frame.frame.f_locals.get("request")
            if candidate is not None and hasattr(candidate, "getfixturevalue"):
                request = candidate
                break
    if request is not None and request.config.getoption("--run-full-matrix", default=False):
        # Override any knob whose fixturename is in the request but the
        # caller did not explicitly pass (i.e. the value is at its default).
        # Identify "explicit" vs "default" via the function default: if the
        # caller passes None or matches the default, treat as default.
        default_branch_mode = BranchMode.MERGE
        default_remainder = "scalar"
        default_emission = "default"
        if branch_mode is default_branch_mode and "branch_mode" in request.fixturenames:
            try:
                branch_mode = request.getfixturevalue("branch_mode")
            except Exception:
                pass
        if remainder_strategy == default_remainder and "remainder_strategy" in request.fixturenames:
            try:
                remainder_strategy = request.getfixturevalue("remainder_strategy")
            except Exception:
                pass
        if emission_style == default_emission and "emission_style" in request.fixturenames:
            try:
                emission_style = request.getfixturevalue("emission_style")
            except Exception:
                pass
    # Create copies for comparison
    arrays_orig = {k: copy.deepcopy(v) for k, v in arrays.items()}
    arrays_vec = {k: copy.deepcopy(v) for k, v in arrays.items()}

    # Suffix the sdfg name with the parametrization keys so each combination
    # of (branch_mode, remainder_strategy) gets its own ``.dacecache/<name>/``
    # build directory. Without this, parallel pytest workers building the
    # same kernel under different parametrizations race on shared cmake state
    # and the loser worker crashes with a stale ``.so`` load error.
    #
    # ``param_tag`` is the convention for tests that ALSO parametrise over an
    # ``opt_parameters`` (or similar) tuple beyond the conftest fixtures.
    # Pass ``param_tag=f"param{idx}"`` from the test body so each tuple gets
    # a unique cache dir. The verbose alternative is to encode the tuple
    # into the sdfg.name directly, but parametrize indices keep names short.
    #
    # When the caller omits ``sdfg_name`` we seed the base from the unique
    # pytest node id (test function + parametrization), so two different
    # test functions that build same-named kernels (e.g. two ``"outer"``
    # NSDFG fixtures, or two files with a ``jacobi2d`` ``@dace.program``)
    # can never collide on a ``.dacecache/<name>/`` build dir. Outside
    # pytest we fall back to the kernel's own name. The suffix below is
    # appended either way, so every parameter group gets a distinct name.
    if sdfg_name is None:
        node_id = os.environ.get("PYTEST_CURRENT_TEST", "")
        if "::" in node_id:
            base = node_id.split("::", 1)[1].split(" (")[0]
        else:
            base = getattr(dace_func, "name", None) or getattr(dace_func, "__name__", "kernel")
        sdfg_name = re.sub(r"\W+", "_", base).strip("_")
    # ``insert_copies`` reaches no pass -- ``VectorizeConfig`` has no such field -- it only
    # discriminates build dirs, so two callers that differ ONLY in it still get their own
    # ``.dacecache/<name>/`` and cannot race CMake mid-configure under xdist.
    tile_tag = f"_c{int(insert_copies)}"
    sdfg_name = (
        f"{sdfg_name}_{branch_mode.name.lower()}_{remainder_strategy}_{emission_style}_{vectorize_config}{tile_tag}"
    )
    if param_tag is not None:
        sdfg_name = f"{sdfg_name}_{param_tag}"

    # Original SDFG
    if not from_sdfg:
        sdfg: dace.SDFG = dace_func.to_sdfg(simplify=False)
        sdfg.name = sdfg_name
        if simplify:
            sdfg.simplify(validate=True, validate_all=True, skip=skip_simplify or set())
    else:
        sdfg: dace.SDFG = dace_func
        # When the caller pre-built the SDFG (from_sdfg=True) and supplied
        # a base sdfg_name, also rename the reference SDFG itself so the
        # unvectorized compile lands in its own .dacecache directory. Without
        # this, every (branch_mode, remainder_strategy, opt_parameters)
        # parametrization shares the same reference build dir and parallel
        # pytest workers race on CMake state — surfaces as FileExistsError /
        # CompilerConfigurationError / OSError loading the .so.
        if sdfg_name is not None:
            sdfg.name = sdfg_name

    c_sdfg = sdfg.compile()

    # Vectorized SDFG
    copy_sdfg: dace.SDFG = copy.deepcopy(sdfg)
    copy_sdfg.name = copy_sdfg.name + "_vectorized"

    if cleanup:
        for e, g in copy_sdfg.all_edges_recursive():
            if isinstance(g, dace.SDFGState):
                if (
                    isinstance(e.src, dace.nodes.AccessNode)
                    and isinstance(e.dst, dace.nodes.AccessNode)
                    and isinstance(g.sdfg.arrays[e.dst.data], dace.data.Scalar)
                    and e.data.other_subset is not None
                ):
                    # Add assignment taskelt
                    src_data = e.src.data
                    src_subset = e.data.subset if e.data.data == src_data else e.data.other_subset
                    dst_data = e.dst.data
                    dst_subset = e.data.subset if e.data.data == dst_data else e.data.other_subset
                    g.remove_edge(e)
                    t = g.add_tasklet(
                        name=f"assign_dst_{dst_data}_from_{src_data}",
                        code="_out = _in",
                        inputs={"_in"},
                        outputs={"_out"},
                    )
                    g.add_edge(
                        e.src, e.src_conn, t, "_in", dace.memlet.Memlet(data=src_data, subset=copy.deepcopy(src_subset))
                    )
                    g.add_edge(
                        t,
                        "_out",
                        e.dst,
                        e.dst_conn,
                        dace.memlet.Memlet(data=dst_data, subset=copy.deepcopy(dst_subset)),
                    )
        copy_sdfg.validate()

    if vectorize_config != "tile_nodes":
        raise ValueError(
            f"legacy vectorize_config {vectorize_config!r} was removed; only the multi-dim "
            f"tile-op path ('tile_nodes') is supported"
        )
    # The tiler's input contract: canonicalized (or dace-parallelized) form. The orchestrator used
    # to canonicalize at its own entry, so every kernel here arrived canonical whether the test said
    # so or not; that entry call is gone -- it cost 98% of the pass -- and the prerequisite is now
    # the caller's. Only the copy is canonicalized: the reference stays the plain scalar oracle the
    # numbers are compared against.
    #
    # ``canon_lift_copy=False`` hands the tiler the raw map a pure copy / zero-init kernel would
    # otherwise lose: canonicalize's ``lift_copy`` stage rewrites ``for i, j: A[i, j] = 0.0`` into a
    # ``FillLibraryNode``, an opaque library node with no per-lane body to widen
    # (``map_predicates.map_body_has_library_node``), so every tile pass skips the map and the
    # vectorizer emits nothing. The knob is the documented escape hatch for exactly that -- a
    # constant-store kernel is the SUBJECT of these tests, so they must not let the lift consume it.
    canonicalize(copy_sdfg, validate=True, lift_copy=canon_lift_copy)
    if loop_to_map_permissive:
        # The vectorizer parallelizes nothing itself; a scatter loop only the caller can vouch for
        # is made a map here, as the caller's parallelization step would.
        ParallelizeLoops(permissive=True).apply_pass(copy_sdfg, {})

    if vectorize_config == "tile_nodes":
        # Tile-op path (``VectorizeCPUMultiDim``), hybrid emit:
        # flat body -> ``EmitTileOps``; already-NSDFG body -> descent
        # (``PromoteNSDFGBodyToTiles``). Both arms must match the scalar reference.
        # v2 tile-op path (VectorizeCPUMultiDim), unified for K=1 and K>=2: the
        # tile lib nodes (TileBinop / TileGather / TileScatter / TileITE / ...)
        # are emitted for every K and then expanded to tasklets (the ``pure``
        # expansion). K=1 is the degenerate single-tile-dim case, handled by
        # the same tile lib nodes — there is no separate 1-D path (the deleted
        # legacy ``VectorizeCPU`` was the only such path and is gone).
        # The locked single-knob shape rejects fixture combinations outside
        # (branch_mode=merge, remainder in {scalar, masked}, emission_style=
        # default); skip per-arm rather than propagate.
        skip_reason = _tile_nodes_skip_reason(
            copy_sdfg,
            branch_mode,
            remainder_strategy,
            emission_style,
            loop_to_map_permissive,
        )
        # ``no innermost map`` means the orchestrator is never called at all, so the
        # comparison below would compare a deep copy of the reference against the
        # reference and pass no matter what. That is a FAILURE unless the caller said
        # so with ``expect_no_tiling=True``; SKIP only the knob-incompatibility cases.
        tile_nodes_noop = False
        if skip_reason:
            if "no innermost map" in skip_reason:
                tile_nodes_noop = True
            else:
                pytest.skip(f"tile_nodes arm: {skip_reason}")
        widths = _auto_tile_widths(copy_sdfg, vector_width, loop_to_map_permissive)
        from dace.transformation.passes.vectorization.vectorize_cpu_multi_dim import (
            VectorizeCPUMultiDim,
        )

        # Map the test knobs to the tile orchestrator's remainder strategy:
        #   remainder=masked  -> masked_tail (mask-free interior + masked
        #     boundary regions);
        #   remainder=scalar  -> scalar_postamble (W-strided interior +
        #     step-1 scalar tail).
        # scalar_postamble is K=1-only by design: passing it (remainder=scalar)
        # at K>=2 makes the orchestrator RAISE NotImplementedError, which the
        # try/except below turns into an honest skip (NOT a silent full_mask
        # fallback, which would hide that the knob is unsupported at K>=2).
        # ``full_mask`` remains a valid VectorizeCPUMultiDim option (the
        # default is ``masked_tail``); it is covered directly by the
        # tile-reduce lib-node tests rather than through this harness mapping.
        if remainder_strategy == "masked":
            tile_remainder = RemainderStrategy.MASKED_TAIL
        else:  # remainder == "scalar"
            tile_remainder = RemainderStrategy.SCALAR_POSTAMBLE
        if not tile_nodes_noop:
            VectorizeCPUMultiDim(
                VectorizeConfig(
                    widths=widths,
                    target_isa=ISA.SCALAR,
                    remainder_strategy=tile_remainder,
                    branch_mode=branch_mode,
                    scalar_remainder_emit=scalar_remainder_emit,
                )
            ).apply_pass(copy_sdfg, {})
        # The vectorizer never rebuilds ``cfg_list``: every region it adds or drops must already be
        # registered exactly where a full rebuild would put it.
        regions = list(copy_sdfg.all_control_flow_regions(recursive=True))
        assert copy_sdfg.cfg_list == regions, "vectorizer left cfg_list out of step with the CFG tree"
        copy_sdfg.validate()
        # Read before ``compile()``, which expands the tile nodes away.
        control = tile_library_nodes(sdfg)
        emitted = tile_library_nodes(copy_sdfg)
        if expect_no_tiling:
            assert len(emitted) <= len(control), (
                f"{sdfg_name}: expect_no_tiling=True but the vectorizer emitted "
                f"{len(emitted) - len(control)} tile lib node(s) -- drop the flag."
            )
        else:
            # The control is the reference's own count, not zero: a caller that passes a pre-built
            # SDFG (``from_sdfg=True``) may hand one that already carries tile nodes. Requiring a
            # STRICT increase keeps what the empty-bracket rule is for -- a refusal restores the
            # pristine graph, so emitted == control and this fails.
            assert len(emitted) > len(control), (
                f"{sdfg_name}: the vectorizer added ZERO tile lib nodes "
                f"(reference {len(control)}, vectorized {len(emitted)})"
                f"{' (no innermost map: the pass was never called)' if tile_nodes_noop else ''}, "
                f"so the comparison below runs the reference against itself "
                f"and passes unconditionally. Re-run with -W error::UserWarning "
                f"to read the refusal reason, or pass expect_no_tiling=True if "
                f"this kernel genuinely has nothing to tile."
            )

    c_copy_sdfg = copy_sdfg.compile()

    # Run both
    c_sdfg(**arrays_orig, **params)

    c_copy_sdfg(**arrays_vec, **params)

    # Compare results
    for name in arrays.keys():
        # ``atol=0``: numpy's 1e-8 default matched ANY two arrays below that magnitude, and
        # cloudsc feeds ``rand * 1e-12``. The slack is relative instead, and sized for the one
        # reordering the tile path is allowed -- a reduction folded per lane instead of
        # left-to-right, which lands a few ulp away. At these kernels' magnitudes (<= 1e4) that
        # is tighter than the 1e-8 it replaces, and at 1e-12 it is 1e-24 rather than vacuous.
        assert numpy.allclose(arrays_orig[name], arrays_vec[name], rtol=1e-12, atol=0), (
            f"{name} Diff: {arrays_orig[name] - arrays_vec[name]}"
        )
        if exact is not None:
            diff = arrays_vec[name] - exact
            assert numpy.allclose(arrays_vec[name], exact, rtol=0, atol=1e-300), (
                f"{name} Diff: max abs diff = {numpy.max(numpy.abs(diff))}"
            )
    return copy_sdfg


def _get_disjoint_chain_sdfg(trivial_if: bool, fortran_layout: bool = False) -> dace.SDFG:
    sd1 = dace.SDFG("disjoint_chain")
    cb1 = ConditionalBlock("cond_if_cond_58", sdfg=sd1, parent=sd1)
    ss1 = sd1.add_state(label="pre", is_start_block=True)
    sd1.add_node(cb1, is_start_block=False)

    cfg1 = dace.ControlFlowRegion(label="cond_58_true", sdfg=sd1, parent=cb1)
    s1 = cfg1.add_state("main_1", is_start_block=True)
    cfg2 = dace.ControlFlowRegion(label="cond_58_false", sdfg=sd1, parent=cb1)
    s2 = cfg2.add_state("main_2", is_start_block=True)

    cb1.add_branch(
        condition=CodeBlock("_if_cond_58 == 1" if not trivial_if else "1 == 1"),
        branch=cfg1,
    )
    cb1.add_branch(
        condition=None,
        branch=cfg2,
    )
    for arr_name, shape in [
        ("zsolqa", (5, 5, C)),
        ("zrainaut", (C,)),
        ("zrainacc", (C,)),
        ("ztp1", (C,)),
    ]:
        sd1.add_array(arr_name, shape, dace.float64)
    sd1.add_scalar("rtt", dace.float64)
    sd1.add_symbol("_if_cond_58", dace.float64)
    sd1.add_symbol("_for_it_52", dace.int64)
    sd1.add_edge(
        src=ss1,
        dst=cb1,
        data=dace.InterstateEdge(
            assignments={
                "_if_cond_58": "ztp1[_for_it_52] <= rtt",
            },
        ),
    )

    for state, d1_access_str, zsolqa_access_str, zsolqa_access_str_rev in [
        (s1, "_for_it_52", "0,3,_for_it_52", "3,0,_for_it_52"),
        (s2, "_for_it_52", "0,2,_for_it_52", "2,0,_for_it_52"),
    ]:
        zrainaut = state.add_access("zrainaut")
        zrainacc = state.add_access("zrainacc")
        zsolqa1 = state.add_access("zsolqa")
        zsolqa2 = state.add_access("zsolqa")
        zsolqa3 = state.add_access("zsolqa")
        zsolqa4 = state.add_access("zsolqa")
        zsolqa5 = state.add_access("zsolqa")
        for i, (tasklet_code, in1, instr1, in2, instr2, out, outstr) in enumerate(
            [
                ("_out = _in1 + _in2", zrainaut, d1_access_str, zsolqa1, zsolqa_access_str, zsolqa2, zsolqa_access_str),
                ("_out = _in1 + _in2", zrainacc, d1_access_str, zsolqa2, zsolqa_access_str, zsolqa3, zsolqa_access_str),
                (
                    "_out = (-_in1) + _in2",
                    zrainaut,
                    d1_access_str,
                    zsolqa3,
                    zsolqa_access_str_rev,
                    zsolqa4,
                    zsolqa_access_str_rev,
                ),
                (
                    "_out = (-_in1) + _in2",
                    zrainacc,
                    d1_access_str,
                    zsolqa4,
                    zsolqa_access_str_rev,
                    zsolqa5,
                    zsolqa_access_str_rev,
                ),
            ]
        ):
            t1 = state.add_tasklet("t1", ["_in1", "_in2"], ["_out"], tasklet_code)
            state.add_edge(in1, None, t1, "_in1", dace.memlet.Memlet(f"{in1.data}[{instr1}]"))
            state.add_edge(in2, None, t1, "_in2", dace.memlet.Memlet(f"{in2.data}[{instr2}]"))
            state.add_edge(t1, "_out", out, None, dace.memlet.Memlet(f"{out.data}[{outstr}]"))

    sd1.validate()

    sd2 = dace.SDFG("disjoin_chain_sdfg")
    p_s1 = sd2.add_state("p_s1", is_start_block=True)

    map_entry, map_exit = p_s1.add_map(name="map1", ndrange={"_for_it_52": dace.subsets.Range([(0, C - 1, 1)])})
    nsdfg = p_s1.add_nested_sdfg(
        sdfg=sd1,
        inputs={"zsolqa", "ztp1", "zrainaut", "zrainacc", "rtt"},
        outputs={"zsolqa"},
        symbol_mapping={"_for_it_52": "_for_it_52"},
    )
    for arr_name, shape in [("zsolqa", (5, 5, C)), ("zrainaut", (C,)), ("zrainacc", (C,)), ("ztp1", (C,))]:
        sd2.add_array(arr_name, shape, dace.float64)
    sd2.add_scalar("rtt", dace.float64)
    for input_name in {"zsolqa", "ztp1", "zrainaut", "zrainacc", "rtt"}:
        a = p_s1.add_access(input_name)
        p_s1.add_edge(
            a, None, map_entry, f"IN_{input_name}", dace.memlet.Memlet.from_array(input_name, sd2.arrays[input_name])
        )
        p_s1.add_edge(
            map_entry,
            f"OUT_{input_name}",
            nsdfg,
            input_name,
            dace.memlet.Memlet.from_array(input_name, sd2.arrays[input_name]),
        )
        map_entry.add_in_connector(f"IN_{input_name}")
        map_entry.add_out_connector(f"OUT_{input_name}")
    for output_name in {"zsolqa"}:
        a = p_s1.add_access(output_name)
        p_s1.add_edge(
            map_exit, f"OUT_{output_name}", a, None, dace.memlet.Memlet.from_array(output_name, sd2.arrays[output_name])
        )
        p_s1.add_edge(
            nsdfg,
            output_name,
            map_exit,
            f"IN_{output_name}",
            dace.memlet.Memlet.from_array(output_name, sd2.arrays[output_name]),
        )
        map_exit.add_in_connector(f"IN_{output_name}")
        map_exit.add_out_connector(f"OUT_{output_name}")

    nsdfg.sdfg.parent_nsdfg_node = nsdfg

    sd1.validate()
    sd2.validate()
    return sd2, p_s1


def _get_disjoint_chain_sdfg_two() -> dace.SDFG:
    sd1 = dace.SDFG("disjoint_chain_two")
    cb1 = ConditionalBlock("cond_if_cond_58", sdfg=sd1, parent=sd1)
    ss1 = sd1.add_state(label="pre", is_start_block=True)
    sd1.add_node(cb1, is_start_block=False)
    sd1.add_symbol("N", dace.int64)

    cfg1 = ControlFlowRegion(label="cond_58_true", sdfg=sd1, parent=cb1)
    s1 = cfg1.add_state("main_1", is_start_block=True)
    cfg2 = ControlFlowRegion(label="cond_58_false", sdfg=sd1, parent=cb1)
    s2 = cfg2.add_state("main_2", is_start_block=True)

    cb1.add_branch(
        condition=CodeBlock("_if_cond_58 == 1"),
        branch=cfg1,
    )
    cb1.add_branch(
        condition=None,
        branch=cfg2,
    )
    for arr_name, shape in [
        ("zsolqa", (5, 5, N)),
        ("zrainaut", (N,)),
        ("zrainacc", (N,)),
        ("ztp1", (N,)),
    ]:
        sd1.add_array(arr_name, shape, dace.float64)
    sd1.add_scalar("rtt", dace.float64)
    sd1.add_symbol("_if_cond_58", dace.float64)
    sd1.add_symbol("_for_it_52", dace.int64)
    sd1.add_edge(
        src=ss1,
        dst=cb1,
        data=InterstateEdge(
            assignments={
                "_if_cond_58": "ztp1[_for_it_52] <= rtt",
            },
        ),
    )

    for state, d1_access_str, zsolqa_access_str, zsolqa_access_str_rev in [
        (s1, "_for_it_52", "3,0,_for_it_52", "0,3,_for_it_52"),
        (s2, "_for_it_52", "2,0,_for_it_52", "0,2,_for_it_52"),
    ]:
        zrainaut = state.add_access("zrainaut")
        zrainacc = state.add_access("zrainacc")
        zsolqa1 = state.add_access("zsolqa")
        zsolqa2 = state.add_access("zsolqa")
        zsolqa3 = state.add_access("zsolqa")
        zsolqa4 = state.add_access("zsolqa")
        zsolqa5 = state.add_access("zsolqa")
        for i, (tasklet_code, in1, instr1, in2, instr2, out, outstr) in enumerate(
            [
                ("_out = _in1 + _in2", zrainaut, d1_access_str, zsolqa1, zsolqa_access_str, zsolqa2, zsolqa_access_str),
                ("_out = _in1 + _in2", zrainacc, d1_access_str, zsolqa2, zsolqa_access_str, zsolqa3, zsolqa_access_str),
                (
                    "_out = (-_in1) + _in2",
                    zrainaut,
                    d1_access_str,
                    zsolqa3,
                    zsolqa_access_str_rev,
                    zsolqa4,
                    zsolqa_access_str_rev,
                ),
                (
                    "_out = (-_in1) + _in2",
                    zrainacc,
                    d1_access_str,
                    zsolqa4,
                    zsolqa_access_str_rev,
                    zsolqa5,
                    zsolqa_access_str_rev,
                ),
            ]
        ):
            t1 = state.add_tasklet("t1", ["_in1", "_in2"], ["_out"], tasklet_code)
            state.add_edge(in1, None, t1, "_in1", dace.memlet.Memlet(f"{in1.data}[{instr1}]"))
            state.add_edge(in2, None, t1, "_in2", dace.memlet.Memlet(f"{in2.data}[{instr2}]"))
            state.add_edge(t1, "_out", out, None, dace.memlet.Memlet(f"{out.data}[{outstr}]"))

    sd1_s2 = sd1.add_state_after(cb1, label="extra")

    z1 = sd1_s2.add_access("zrainacc")
    z2 = sd1_s2.add_access("zrainacc")
    t1 = sd1_s2.add_tasklet("increment", ["_in"], ["_out"], "_out = _in + 1")
    sd1_s2.add_edge(z1, None, t1, "_in", dace.memlet.Memlet("zrainacc[_for_it_52]"))
    sd1_s2.add_edge(t1, "_out", z2, None, dace.memlet.Memlet("zrainacc[_for_it_52]"))
    sd1.validate()

    sd2 = dace.SDFG("sd2")
    sd2.add_symbol("N", dace.int64)
    p_s1 = sd2.add_state("p_s1", is_start_block=True)

    map_entry, map_exit = p_s1.add_map(name="map1", ndrange={"_for_it_52": dace.subsets.Range([(0, N - 1, 1)])})
    nsdfg = p_s1.add_nested_sdfg(
        sdfg=sd1,
        inputs={"zsolqa", "ztp1", "zrainaut", "zrainacc", "rtt"},
        outputs={"zsolqa", "zrainacc"},
        symbol_mapping={"_for_it_52": "_for_it_52"},
    )
    for arr_name, shape in [("zsolqa", (5, 5, N)), ("zrainaut", (N,)), ("zrainacc", (N,)), ("ztp1", (N,))]:
        sd2.add_array(arr_name, shape, dace.float64)
    sd2.add_scalar("rtt", dace.float64)

    for input_name in {"zsolqa", "ztp1", "zrainaut", "zrainacc", "rtt"}:
        a = p_s1.add_access(input_name)
        p_s1.add_edge(
            a, None, map_entry, f"IN_{input_name}", dace.memlet.Memlet.from_array(input_name, sd2.arrays[input_name])
        )
        p_s1.add_edge(
            map_entry,
            f"OUT_{input_name}",
            nsdfg,
            input_name,
            dace.memlet.Memlet.from_array(input_name, sd2.arrays[input_name]),
        )
        map_entry.add_in_connector(f"IN_{input_name}")
        map_entry.add_out_connector(f"OUT_{input_name}")
    for output_name in {"zsolqa", "zrainacc"}:
        a = p_s1.add_access(output_name)
        p_s1.add_edge(
            map_exit, f"OUT_{output_name}", a, None, dace.memlet.Memlet.from_array(output_name, sd2.arrays[output_name])
        )
        p_s1.add_edge(
            nsdfg,
            output_name,
            map_exit,
            f"IN_{output_name}",
            dace.memlet.Memlet.from_array(output_name, sd2.arrays[output_name]),
        )
        map_exit.add_in_connector(f"IN_{output_name}")
        map_exit.add_out_connector(f"OUT_{output_name}")

    nsdfg.sdfg.parent_nsdfg_node = nsdfg

    sd1.validate()
    sd2.validate()
    return sd2, p_s1


def _get_cloudsc_snippet_three(add_scalar: bool, map_range_dependent_subset: bool = False):
    klon = dace.symbolic.symbol("klon")
    klev = dace.symbolic.symbol("klev")
    # Add all arrays to the SDFGs
    in_arrays = {"tendency_tmp_q", "pa", "pq", "tendency_tmp_t", "tendency_tmp_a", "pt"}
    in_scalars = {"kfdia", "kidia", "ptsphy"}
    if add_scalar:
        in_scalars = in_scalars.union({"ralvdcp"})
    out_arrays = {"zqx0", "zqx", "ztp1", "zaorig", "za"}
    arr_shapes = {
        "tendency_tmp_q": ((klon, klev), (1, klon), dace.float64),
        "pa": ((klon, klev), (1, klon), dace.float64),
        "pq": ((klon, klev), (1, klon), dace.float64),
        "tendency_tmp_t": ((klon, klev), (1, klon), dace.float64),
        "tendency_tmp_a": ((klon, klev), (1, klon), dace.float64),
        "pt": ((klon, klev), (1, klon), dace.float64),
        "zqx0": ((klon, klev, 5), (1, klon, klon * klev), dace.float64),
        "zqx": ((klon, klev, 5), (1, klon, klon * klev), dace.float64),
        "ztp1": ((klon, klev), (1, klon), dace.float64),
        "zaorig": ((klon, klev), (1, klon), dace.float64),
        "za": ((klon, klev), (1, klon), dace.float64),
    }
    scalar_dtypes = {
        "kfdia": dace.int64,
        "kidia": dace.int64,
        "ptsphy": dace.float64,
    }
    if add_scalar:
        scalar_dtypes["ralvdcp"] = dace.float64
    outer_sdfg = dace.SDFG("outer")
    inner_sdfg = dace.SDFG("inner")
    inner_state = inner_sdfg.add_state("inner_compute_state", is_start_block=True)
    outer_state = outer_sdfg.add_state("outer_compute_state", is_start_block=True)

    symbols = {"i", "j", "klev", "klon"}
    for sym in symbols:
        inner_sdfg.add_symbol(sym, dace.int64)
        outer_sdfg.add_symbol(sym, dace.int64)

    for sdfg in [inner_sdfg, outer_sdfg]:
        for arr_name in in_arrays.union(out_arrays):
            shape, strides, dtype = arr_shapes[arr_name]
            sdfg.add_array(arr_name, shape, dtype, strides=strides, transient=False)
        for scalar_name in in_scalars:
            if sdfg == inner_sdfg and scalar_name in {"kfdia", "kidia"}:
                continue
            sdfg.add_scalar(scalar_name, scalar_dtypes[scalar_name], transient=False)

    for transient_scl in {"t0_s1", "t0_s2", "t0_s3", "t0_s4", "t0_s5"}:
        inner_sdfg.add_scalar(transient_scl, dace.float64, dace.dtypes.StorageType.Register, True)

    # All tasklets for the inner SDFG
    if add_scalar:
        tasklets = {
            ("ralvdcp", "0", None, None, "_out = - _in1", "t0_s1", "0"),
            ("ptsphy", "0", "tendency_tmp_q", "i, j", "_out = _in2 * _in1", "t0_s2", "0"),
            ("ptsphy", "0", "tendency_tmp_q", "i, j", "_out = _in2 * _in1", "t0_s3", "0"),
            ("ptsphy", "0", "tendency_tmp_a", "i, j", "_out = _in2 * _in1", "t0_s4", "0"),
            ("ptsphy", "0", "tendency_tmp_a", "i, j", "_out = _in2 * _in1", "t0_s5", "0"),
            ("t0_s1", "0", "pt", "i, j", "_out = _in1 + _in2", "ztp1", "i, j"),
            ("t0_s2", "0", "pq", "i, j", "_out = _in2 + _in1", "zqx", "i, j, 4"),
            ("t0_s3", "0", "pq", "i, j", "_out = _in2 + _in1", "zqx0", "i, j, 4"),
            ("t0_s4", "0", "pa", "i, j", "_out = _in2 + _in1", "za", "i, j"),
            ("t0_s5", "0", "pa", "i, j", "_out = _in2 + _in1", "zaorig", "i, j"),
        }
    else:
        tasklets = {
            ("ptsphy", "0", "tendency_tmp_t", "i, j", "_out = _in2 * _in1", "t0_s1", "0"),
            ("ptsphy", "0", "tendency_tmp_q", "i, j", "_out = _in2 * _in1", "t0_s2", "0"),
            ("ptsphy", "0", "tendency_tmp_q", "i, j", "_out = _in2 * _in1", "t0_s3", "0"),
            ("ptsphy", "0", "tendency_tmp_a", "i, j", "_out = _in2 * _in1", "t0_s4", "0"),
            ("ptsphy", "0", "tendency_tmp_a", "i, j", "_out = _in2 * _in1", "t0_s5", "0"),
            ("t0_s1", "0", "pt", "i, j", "_out = _in1 + _in2", "ztp1", "i, j"),
            ("t0_s2", "0", "pq", "i, j", "_out = _in2 + _in1", "zqx", "i, j, 4"),
            ("t0_s3", "0", "pq", "i, j", "_out = _in2 + _in1", "zqx0", "i, j, 4"),
            ("t0_s4", "0", "pa", "i, j", "_out = _in2 + _in1", "za", "i, j"),
            ("t0_s5", "0", "pa", "i, j", "_out = _in2 + _in1", "zaorig", "i, j"),
        }
    access_nodes = dict()
    for in1_arr, in1_subset, in2_arr, in2_subset, tasklet_code, out_arr, out_subset in tasklets:
        in1_an = inner_state.add_access(in1_arr) if in1_arr not in access_nodes else access_nodes[in1_arr]
        if in2_arr is not None:
            in2_an = inner_state.add_access(in2_arr) if in2_arr not in access_nodes else access_nodes[in2_arr]
        out_an = inner_state.add_access(out_arr) if out_arr not in access_nodes else access_nodes[out_arr]
        access_nodes[in1_arr] = in1_an
        if in2_arr is not None:
            access_nodes[in2_arr] = in2_an
        access_nodes[out_arr] = out_an

        t = inner_state.add_tasklet(
            "t_" + out_arr, ["_in1", "_in2"] if in2_arr is not None else ["_in1"], ["_out"], tasklet_code
        )
        access_str1 = f"{in1_arr}[{in1_subset}]" if in1_subset != "0" else in1_arr
        if in2_arr is not None:
            access_str2 = f"{in2_arr}[{in2_subset}]" if in2_subset != "0" else in2_arr
        inner_state.add_edge(in1_an, None, t, "_in1", dace.memlet.Memlet(access_str1))
        if in2_arr is not None:
            inner_state.add_edge(in2_an, None, t, "_in2", dace.memlet.Memlet(access_str2))

        access_str3 = f"{out_arr}[{out_subset}]" if out_subset != "0" else out_arr
        inner_state.add_edge(t, "_out", out_an, None, dace.memlet.Memlet(access_str3))

    inner_symbol_mapping = {sym: sym for sym in symbols}
    in_args = in_arrays.union({"ptsphy"})
    if add_scalar:
        in_args.add("ralvdcp")
    nsdfg = outer_state.add_nested_sdfg(inner_sdfg, sorted(in_args), sorted(out_arrays), inner_symbol_mapping)

    m1_entry, m1_exit = outer_state.add_map(name="m1", ndrange={"j": "0:klev:1"})
    m2_entry, m2_exit = outer_state.add_map(name="m2", ndrange={"i": "kidia-1:kfdia:1"})

    inner_sdfg.validate()

    # Access nodes to map entry
    for arr in in_arrays.union(in_scalars):
        outer_state.add_edge(
            outer_state.add_access(arr),
            None,
            m1_entry,
            f"IN_{arr}",
            dace.memlet.Memlet.from_array(arr, outer_state.sdfg.arrays[arr]),
        )
        m1_entry.add_in_connector(f"IN_{arr}")
    # Access nodes to map entry1 to map entry 2 and nsdfg
    for arr in in_arrays.union(in_scalars):
        if map_range_dependent_subset:
            if arr in in_arrays:
                if arr in {"zqx", "zqx0"}:
                    mem = dace.memlet.Memlet(f"{arr}[0:i+1, 0:j+1, 0:5]")
                else:
                    mem = dace.memlet.Memlet(f"{arr}[0:i+1, 0:j+1]")
            else:
                mem = dace.memlet.Memlet.from_array(arr, outer_state.sdfg.arrays[arr])
        else:
            mem = dace.memlet.Memlet.from_array(arr, outer_state.sdfg.arrays[arr])

        outer_state.add_edge(
            m1_entry,
            f"OUT_{arr}",
            m2_entry,
            f"IN_{arr}" if arr not in {"kidia", "kfdia"} else arr,
            dace.memlet.Memlet.from_array(arr, outer_state.sdfg.arrays[arr]),
        )
        m1_entry.add_out_connector(f"OUT_{arr}", force=True)
        m2_entry.add_in_connector(f"IN_{arr}" if arr not in {"kidia", "kfdia"} else arr, force=True)
        if arr not in {"kidia", "kfdia"}:
            outer_state.add_edge(m2_entry, f"OUT_{arr}", nsdfg, arr, copy.deepcopy(mem))
            m2_entry.add_out_connector(f"OUT_{arr}", force=True)
    # Same for exit nodes
    for arr in out_arrays:
        if map_range_dependent_subset:
            if arr in in_arrays:
                if arr in {"zqx", "zqx0"}:
                    mem = dace.memlet.Memlet(f"{arr}[0:i+1, 0:j+1, 0:5]")
                else:
                    mem = dace.memlet.Memlet(f"{arr}[0:i+1, 0:j+1]")
            else:
                mem = dace.memlet.Memlet.from_array(arr, outer_state.sdfg.arrays[arr])
        else:
            mem = dace.memlet.Memlet.from_array(arr, outer_state.sdfg.arrays[arr])
        outer_state.add_edge(nsdfg, arr, m2_exit, f"IN_{arr}", copy.deepcopy(mem))
        m2_exit.add_in_connector(f"IN_{arr}", force=True)
        outer_state.add_edge(
            m2_exit,
            f"OUT_{arr}",
            m1_exit,
            f"IN_{arr}",
            dace.memlet.Memlet.from_array(arr, outer_state.sdfg.arrays[arr]),
        )
        m1_exit.add_in_connector(f"IN_{arr}", force=True)
        m2_exit.add_out_connector(f"OUT_{arr}", force=True)

    for arr in out_arrays:
        outer_state.add_edge(
            m1_exit,
            f"OUT_{arr}",
            outer_state.add_access(arr),
            None,
            dace.memlet.Memlet.from_array(arr, outer_state.sdfg.arrays[arr]),
        )
        m1_exit.add_out_connector(f"OUT_{arr}", force=True)
    undeclare_scope_bound_symbols(sdfg)
    sdfg.validate()
    return sdfg


def _get_cloudsc_snippet_four():
    klon = dace.symbolic.symbol("klon")
    klev = dace.symbolic.symbol("klev")
    kidia = dace.symbolic.symbol("kidia")
    kfdia = dace.symbolic.symbol("kfdia")
    # Add all arrays to the SDFGs
    in_arrays = {"zsolqb", "zfallsink", "zqlhs"}
    out_arrays = {"zqlhs"}
    arr_shapes = {
        "zqlhs": ((klon, 5, 5), (1, klon, 5 * klon), dace.float64),
        "zfallsink": (
            (
                klon,
                5,
            ),
            (
                1,
                klon,
            ),
            dace.float64,
        ),
        "zsolqb": ((klon, 5, 5), (1, klon, 5 * klon), dace.float64),
    }
    outer_sdfg = dace.SDFG("outer")
    inner_sdfg = dace.SDFG("inner")
    inner_state = inner_sdfg.add_state("inner_compute_state", is_start_block=True)
    outer_state = outer_sdfg.add_state("outer_compute_state", is_start_block=True)

    symbols = {"_for_it_93", "_for_it_91", "_for_it_92", "for_i", "klev", "klon", "kfdia", "kidia"}
    for sym in symbols:
        inner_sdfg.add_symbol(sym, dace.int64)
        outer_sdfg.add_symbol(sym, dace.int64)

    for sdfg in [inner_sdfg, outer_sdfg]:
        for arr_name in in_arrays.union(out_arrays):
            shape, strides, dtype = arr_shapes[arr_name]
            sdfg.add_array(arr_name, shape, dtype, strides=strides, transient=False)

    for transient_scl in {"t0_s1", "t0_s2", "t0_s3", "t0_s4", "t0_s5"}:
        inner_sdfg.add_scalar(transient_scl, dace.float64, dace.dtypes.StorageType.Register, True)

    tasklets = {
        (
            "zfallsink",
            "_for_it_93, _for_it_91",
            None,
            None,
            "_out = _in1 + 1.0",
            "zqlhs@1",
            "_for_it_93, _for_it_92, _for_it_91",
        ),
        (
            "zqlhs@1",
            "_for_it_93, _for_it_92, _for_it_91",
            "zsolqb",
            "_for_it_93, 0, _for_it_91",
            "_out = _in1 + _in2",
            "zqlhs@2",
            "_for_it_93, _for_it_92, _for_it_91",
        ),
        (
            "zqlhs@2",
            "_for_it_93, _for_it_92, _for_it_91",
            "zsolqb",
            "_for_it_93, 1, _for_it_91",
            "_out = _in1 + _in2",
            "zqlhs@3",
            "_for_it_93, _for_it_92, _for_it_91",
        ),
        (
            "zqlhs@3",
            "_for_it_93, _for_it_92, _for_it_91",
            "zsolqb",
            "_for_it_93, 2, _for_it_91",
            "_out = _in1 + _in2",
            "zqlhs@4",
            "_for_it_93, _for_it_92, _for_it_91",
        ),
        (
            "zqlhs@4",
            "_for_it_93, _for_it_92, _for_it_91",
            "zsolqb",
            "_for_it_93, 3, _for_it_91",
            "_out = _in1 + _in2",
            "zqlhs@5",
            "_for_it_93, _for_it_92, _for_it_91",
        ),
        (
            "zqlhs@5",
            "_for_it_93, _for_it_92, _for_it_91",
            "zsolqb",
            "_for_it_93, 4, _for_it_91",
            "_out = _in1 + _in2",
            "zqlhs@6",
            "_for_it_93, _for_it_92, _for_it_91",
        ),
    }
    zqlhs_ans = list()
    for i in range(6):
        zqlhs_an = inner_state.add_access("zqlhs")
        zqlhs_ans.append(zqlhs_an)

    access_nodes = dict()
    for in1_arr, in1_subset, in2_arr, in2_subset, tasklet_code, out_arr, out_subset in tasklets:
        if in1_arr.startswith("zqlhs@"):
            in1_an = zqlhs_ans[int(in1_arr.split("@")[1]) - 1]
            in1_arr = "zqlhs"
        else:
            in1_an = inner_state.add_access(in1_arr) if in1_arr not in access_nodes else access_nodes[in1_arr]

        if in2_arr is not None:
            if in2_arr.startswith("zqlhs@"):
                in2_an = zqlhs_ans[int(in2_arr.split("@")[1]) - 1]
                in2_arr = "zqlhs"
            else:
                in2_an = inner_state.add_access(in2_arr) if in2_arr not in access_nodes else access_nodes[in2_arr]

        if out_arr.startswith("zqlhs@"):
            out_an = zqlhs_ans[int(out_arr.split("@")[1]) - 1]
            out_arr = "zqlhs"
        else:
            out_an = inner_state.add_access(out_arr) if out_arr not in access_nodes else access_nodes[out_arr]

        access_nodes[in1_arr] = in1_an
        if in2_arr is not None:
            access_nodes[in2_arr] = in2_an
        access_nodes[out_arr] = out_an

        t = inner_state.add_tasklet(
            "t_" + out_arr, ["_in1", "_in2"] if in2_arr is not None else ["_in1"], ["_out"], tasklet_code
        )
        access_str1 = f"{in1_arr}[{in1_subset}]" if in1_subset != "0" else in1_arr
        if in2_arr is not None:
            access_str2 = f"{in2_arr}[{in2_subset}]" if in2_subset != "0" else in2_arr
        inner_state.add_edge(in1_an, None, t, "_in1", dace.memlet.Memlet(access_str1))
        if in2_arr is not None:
            inner_state.add_edge(in2_an, None, t, "_in2", dace.memlet.Memlet(access_str2))

        access_str3 = f"{out_arr}[{out_subset}]" if out_subset != "0" else out_arr
        inner_state.add_edge(t, "_out", out_an, None, dace.memlet.Memlet(access_str3))

    inner_symbol_mapping = {sym: sym for sym in symbols}
    in_args = in_arrays
    nsdfg = outer_state.add_nested_sdfg(inner_sdfg, sorted(in_args), sorted(out_arrays), inner_symbol_mapping)

    m1_entry, m1_exit = outer_state.add_map(name="m1", ndrange={"_for_it_93": "kidia-1:kfdia:1"})

    inner_sdfg.validate()

    # Access nodes to map entry
    for arr in in_arrays:
        outer_state.add_edge(
            outer_state.add_access(arr),
            None,
            m1_entry,
            f"IN_{arr}",
            dace.memlet.Memlet.from_array(arr, outer_state.sdfg.arrays[arr]),
        )
        m1_entry.add_in_connector(f"IN_{arr}")
        mem = dace.memlet.Memlet.from_array(arr, outer_state.sdfg.arrays[arr])
        m1_entry.add_out_connector(f"OUT_{arr}", force=True)
        outer_state.add_edge(m1_entry, f"OUT_{arr}", nsdfg, arr, copy.deepcopy(mem))
    # Same for exit nodes
    for arr in out_arrays:
        mem = dace.memlet.Memlet.from_array(arr, outer_state.sdfg.arrays[arr])
        outer_state.add_edge(nsdfg, arr, m1_exit, f"IN_{arr}", copy.deepcopy(mem))
        outer_state.add_edge(
            m1_exit,
            f"OUT_{arr}",
            outer_state.add_access(arr),
            None,
            dace.memlet.Memlet.from_array(arr, outer_state.sdfg.arrays[arr]),
        )
        m1_exit.add_out_connector(f"OUT_{arr}", force=True)
        m1_exit.add_in_connector(f"IN_{arr}", force=True)
    undeclare_scope_bound_symbols(sdfg)
    sdfg.validate()
    return sdfg


def _get_map_inside_nested_map():
    klon = dace.symbolic.symbol("klon")
    # Add all arrays to the SDFGs
    in_arrays = set()
    in_scalars = {
        "kfdia",
        "kidia",
    }
    out_arrays = {"int_array", "int_array2"}
    arr_shapes = {
        "int_array": ((klon, 5, 5), (1, klon, klon * 5), dace.int64),
        "int_array2": ((klon, 5, 5), (1, klon, klon * 5), dace.int64),
    }
    scalar_dtypes = {
        "kfdia": dace.int64,
        "kidia": dace.int64,
    }
    outer_sdfg = dace.SDFG("outer")
    inner_sdfg = dace.SDFG("inner")
    inner_state = inner_sdfg.add_state("inner_compute_state", is_start_block=True)
    outer_state = outer_sdfg.add_state("outer_compute_state", is_start_block=True)

    symbols = {"i", "j", "k", "klev", "klon"}
    for sym in symbols:
        inner_sdfg.add_symbol(sym, dace.int64)
        outer_sdfg.add_symbol(sym, dace.int64)

    for sdfg in [inner_sdfg, outer_sdfg]:
        for arr_name in in_arrays.union(out_arrays):
            shape, strides, dtype = arr_shapes[arr_name]
            sdfg.add_array(arr_name, shape, dtype, strides=strides, transient=False)
        for scalar_name in in_scalars:
            sdfg.add_scalar(scalar_name, scalar_dtypes[scalar_name], transient=False)

    t, map_entry, map_exit = inner_state.add_mapped_tasklet(
        name="assign",
        map_ranges={"j": dace.subsets.Range([(0, 4, 1)]), "k": dace.subsets.Range([(kfdia - 1, kidia - 1, 1)])},
        inputs=dict(),
        code="_out = 0",
        outputs={
            "_out": dace.memlet.Memlet("int_array[k, j, i]"),
        },
        external_edges=True,
        input_nodes=dict(),
        output_nodes={
            "int_array": inner_state.add_access("int_array"),
        },
    )
    for scl_name in {"kfdia", "kidia"}:
        an = inner_state.add_access(scl_name)
        inner_state.add_edge(an, None, map_entry, scl_name, dace.memlet.Memlet(scl_name))
        map_entry.add_in_connector(scl_name)

    inner_symbol_mapping = {sym: sym for sym in symbols}
    in_args = in_scalars
    nsdfg = outer_state.add_nested_sdfg(inner_sdfg, sorted(in_args), sorted(out_arrays), inner_symbol_mapping)

    m1_entry, m1_exit = outer_state.add_map(name="m1", ndrange={"i": "0:5:1"})

    inner_sdfg.validate()

    t2 = inner_state.add_tasklet("t2", set(), ["_out"], "_out = 1")
    inner_state.add_edge(
        t2, "_out", inner_state.add_access("int_array2"), None, dace.memlet.Memlet("int_array2[1,1,1]")
    )

    # Access nodes to map entry
    for arr in in_arrays.union(in_scalars):
        outer_state.add_edge(
            outer_state.add_access(arr),
            None,
            m1_entry,
            f"IN_{arr}",
            dace.memlet.Memlet.from_array(arr, outer_state.sdfg.arrays[arr]),
        )
        m1_entry.add_in_connector(f"IN_{arr}")
        outer_state.add_edge(
            m1_entry, f"OUT_{arr}", nsdfg, arr, dace.memlet.Memlet.from_array(arr, outer_state.sdfg.arrays[arr])
        )
        m1_entry.add_out_connector(f"OUT_{arr}")
    # Same for exit nodes
    for arr in out_arrays:
        outer_state.add_edge(
            nsdfg, arr, m1_exit, f"IN_{arr}", dace.memlet.Memlet.from_array(arr, outer_state.sdfg.arrays[arr])
        )
        m1_exit.add_in_connector(f"IN_{arr}", force=True)
        outer_state.add_edge(
            m1_exit,
            f"OUT_{arr}",
            outer_state.add_access(arr),
            None,
            dace.memlet.Memlet.from_array(arr, outer_state.sdfg.arrays[arr]),
        )
        m1_exit.add_out_connector(f"OUT_{arr}", force=True)
    undeclare_scope_bound_symbols(sdfg)
    sdfg.validate()
    return sdfg


def _get_dependency_edge_to_unary_symbol_sdfg():
    klon = dace.symbolic.symbol("klon")
    # Add all arrays to the SDFGs
    in_arrays = {"int_array"}
    in_scalars = {}
    out_arrays = {"int_array2"}
    arr_shapes = {
        "int_array": ((klon,), (1,), dace.int64),
        "int_array2": ((klon,), (1,), dace.int64),
    }
    scalar_dtypes = {}
    outer_sdfg = dace.SDFG("outer")
    inner_sdfg = dace.SDFG("inner")
    inner_state = inner_sdfg.add_state("inner_compute_state", is_start_block=True)
    outer_state = outer_sdfg.add_state("outer_compute_state", is_start_block=True)

    an1_src = inner_state.add_access("int_array")
    an2_dst = inner_state.add_access("int_array2")
    an_tmp = inner_state.add_access("tmp0")
    inner_state.sdfg.add_scalar("tmp0", dace.int64, dace.dtypes.StorageType.Register, True)
    t1 = inner_state.add_tasklet("t1", set(), ["_out"], "_out = i + 1")
    t2 = inner_state.add_tasklet("t2", ["_in1", "_in2"], ["_out"], "_out = _in1 > _in2")

    inner_state.add_edge(an1_src, None, t1, None, dace.memlet.Memlet(None))
    inner_state.add_edge(t1, "_out", an_tmp, None, dace.memlet.Memlet("tmp0"))
    inner_state.add_edge(an_tmp, None, t2, "_in1", dace.memlet.Memlet("tmp0"))
    inner_state.add_edge(an1_src, None, t2, "_in2", dace.memlet.Memlet("int_array[i]"))
    inner_state.add_edge(t2, "_out", an2_dst, None, dace.memlet.Memlet("int_array2[i]"))

    symbols = {"i", "klon"}
    for sym in symbols:
        inner_sdfg.add_symbol(sym, dace.int64)
        outer_sdfg.add_symbol(sym, dace.int64)

    for sdfg in [inner_sdfg, outer_sdfg]:
        for arr_name in in_arrays.union(out_arrays):
            shape, strides, dtype = arr_shapes[arr_name]
            sdfg.add_array(arr_name, shape, dtype, strides=strides, transient=False)
        for scalar_name in in_scalars:
            sdfg.add_scalar(scalar_name, scalar_dtypes[scalar_name], transient=False)

    inner_symbol_mapping = {sym: sym for sym in symbols}
    in_args = in_arrays.union(in_scalars)
    nsdfg = outer_state.add_nested_sdfg(inner_sdfg, sorted(in_args), sorted(out_arrays), inner_symbol_mapping)

    m1_entry, m1_exit = outer_state.add_map(name="m1", ndrange={"i": "0:klon:1"})

    inner_sdfg.validate()

    # Access nodes to map entry
    for arr in in_arrays.union(in_scalars):
        outer_state.add_edge(
            outer_state.add_access(arr),
            None,
            m1_entry,
            f"IN_{arr}",
            dace.memlet.Memlet.from_array(arr, outer_state.sdfg.arrays[arr]),
        )
        m1_entry.add_in_connector(f"IN_{arr}")
        outer_state.add_edge(
            m1_entry, f"OUT_{arr}", nsdfg, arr, dace.memlet.Memlet.from_array(arr, outer_state.sdfg.arrays[arr])
        )
        m1_entry.add_out_connector(f"OUT_{arr}")
    # Same for exit nodes
    for arr in out_arrays:
        outer_state.add_edge(
            nsdfg, arr, m1_exit, f"IN_{arr}", dace.memlet.Memlet.from_array(arr, outer_state.sdfg.arrays[arr])
        )
        m1_exit.add_in_connector(f"IN_{arr}", force=True)
        outer_state.add_edge(
            m1_exit,
            f"OUT_{arr}",
            outer_state.add_access(arr),
            None,
            dace.memlet.Memlet.from_array(arr, outer_state.sdfg.arrays[arr]),
        )
        m1_exit.add_out_connector(f"OUT_{arr}", force=True)
    undeclare_scope_bound_symbols(sdfg)
    sdfg.validate()
    return sdfg


def _get_unstructured_access_cloudsc_sdfg(layout: str = "C") -> dace.SDFG:
    klon = dace.symbolic.symbol("klon")
    klev = dace.symbolic.symbol("klev")
    sdfg_outer = dace.SDFG(f"unstructured_access_cloudsc_sdfg_{layout.lower()}")
    sdfg_inner = dace.SDFG("inner")

    outer_symbols = {("klon", dace.int64), ("klev", dace.int64)}
    inner_symbols = {
        ("jo", dace.int64),
        ("_for_it_88", dace.int64),
    }  #  ("_for_it_85", dace.int64)
    # Add inner symbols to inner SDFG
    for sname, stype in inner_symbols:
        sdfg_inner.add_symbol(sname, stype)

    # Add outer symbols to both
    for sdfg in [sdfg_outer, sdfg_inner]:
        for sname, stype in outer_symbols:
            sdfg.add_symbol(sname, stype)

    if layout == "Fortran":
        arrays = {
            ("iorder", dace.int64, (klon, 5), (1, klon)),
            ("zqx", dace.float64, (klon, klev, 5), (1, klon, klon * klev)),
            ("zsinksum", dace.float64, (klon, 5), (1, klon)),
            ("zratio", dace.float64, (klon, 5), (1, klon)),
        }
    else:
        assert layout == "C"
        arrays = {
            ("iorder", dace.int64, (5, klon), (klon, 1)),
            ("zqx", dace.float64, (5, klev, klon), (klon * klev, klon, 1)),
            ("zsinksum", dace.float64, (5, klon), (klon, 1)),
            ("zratio", dace.float64, (5, klon), (klon, 1)),
        }
    scalars = {("zmm", dace.float64), ("zrr", dace.float64)}

    # Add arrays
    for sdfg in [sdfg_outer, sdfg_inner]:
        for arr_name, dtype, shape, stride in arrays:
            sdfg.add_array(arr_name, shape, dtype, strides=stride)

    # Add scalars to inner SDFG
    for sname, dtype in scalars:
        sdfg.add_scalar(sname, dtype, dace.dtypes.StorageType.Register, True)

    # Add states
    state_outer = sdfg_outer.add_state("outer_s1", is_start_block=True)
    state_inner1 = sdfg_inner.add_state("inner_s1", is_start_block=True)
    state_inner2 = sdfg_inner.add_state("inner_s2")

    # Populate inner SDFG
    if layout == "Fortran":
        sdfg_inner.add_edge(state_inner1, state_inner2, InterstateEdge(assignments={"jo": "iorder[_for_it_88, 0]"}))
    else:
        sdfg_inner.add_edge(state_inner1, state_inner2, InterstateEdge(assignments={"jo": "iorder[0, _for_it_88]"}))

    zqx = state_inner2.add_access("zqx")
    zsinksum = state_inner2.add_access("zsinksum")
    zratio = state_inner2.add_access("zratio")
    zrr = state_inner2.add_access("zrr")
    zmm = state_inner2.add_access("zmm")

    t1 = state_inner2.add_tasklet("t1", ["_in1"], ["_out"], "_out = max(1e-14, _in1)")
    t2 = state_inner2.add_tasklet("t2", ["_in1", "_in2"], ["_out"], "_out = max(_in1, _in2)")
    t3 = state_inner2.add_tasklet("t3", ["_in1", "_in2"], ["_out"], "_out = _in1 / _in2")

    if layout == "Fortran":
        state_inner2.add_edge(zqx, None, t1, "_in1", dace.memlet.Memlet("zqx[_for_it_88, 0, jo - 1]"))
    else:
        state_inner2.add_edge(zqx, None, t1, "_in1", dace.memlet.Memlet("zqx[ jo - 1, 0, _for_it_88]"))

    state_inner2.add_edge(t1, "_out", zmm, None, dace.memlet.Memlet("zmm"))

    if layout == "Fortran":
        state_inner2.add_edge(zsinksum, None, t2, "_in2", dace.memlet.Memlet("zsinksum[_for_it_88, jo-1]"))
    else:
        state_inner2.add_edge(zsinksum, None, t2, "_in2", dace.memlet.Memlet("zsinksum[jo-1, _for_it_88]"))

    state_inner2.add_edge(zmm, None, t2, "_in1", dace.memlet.Memlet("zmm"))
    state_inner2.add_edge(t2, "_out", zrr, None, dace.memlet.Memlet("zrr"))

    state_inner2.add_edge(zrr, None, t3, "_in2", dace.memlet.Memlet("zrr"))
    state_inner2.add_edge(zmm, None, t3, "_in1", dace.memlet.Memlet("zmm"))

    if layout == "Fortran":
        state_inner2.add_edge(t3, "_out", zratio, None, dace.memlet.Memlet("zratio[_for_it_88, jo -1]"))
    else:
        state_inner2.add_edge(t3, "_out", zratio, None, dace.memlet.Memlet("zratio[jo -1, _for_it_88]"))

    map_entry, map_exit = state_outer.add_map("m1", {"_for_it_88": "0:klon:1"})

    nsdfg = state_outer.add_nested_sdfg(
        sdfg_inner,
        inputs={"zqx", "zsinksum", "iorder"},
        outputs={"zratio"},
        symbol_mapping={"_for_it_88": "_for_it_88"},
    )

    # Add in arrays
    for arr_name in {"zqx", "zsinksum", "iorder"}:
        an = state_outer.add_access(arr_name)
        state_outer.add_edge(
            an,
            None,
            map_entry,
            f"IN_{arr_name}",
            dace.memlet.Memlet.from_array(arr_name, state_outer.sdfg.arrays[arr_name]),
        )
        state_outer.add_edge(
            map_entry,
            f"OUT_{arr_name}",
            nsdfg,
            arr_name,
            dace.memlet.Memlet.from_array(arr_name, state_outer.sdfg.arrays[arr_name]),
        )
        map_entry.add_in_connector(f"IN_{arr_name}")
        map_entry.add_out_connector(f"OUT_{arr_name}")

    # Add out arrays
    for arr_name in {"zratio"}:
        an = state_outer.add_access(arr_name)
        state_outer.add_edge(
            nsdfg,
            arr_name,
            map_exit,
            f"IN_{arr_name}",
            dace.memlet.Memlet.from_array(arr_name, state_outer.sdfg.arrays[arr_name]),
        )
        state_outer.add_edge(
            map_exit,
            f"OUT_{arr_name}",
            an,
            None,
            dace.memlet.Memlet.from_array(arr_name, state_outer.sdfg.arrays[arr_name]),
        )
        map_exit.add_in_connector(f"IN_{arr_name}")
        map_exit.add_out_connector(f"OUT_{arr_name}")

    sdfg_outer.validate()
    return sdfg_outer
