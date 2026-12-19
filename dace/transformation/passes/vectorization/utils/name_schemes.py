# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Centralised synthetic-name schemes for the vectorization pipeline."""

import re
from collections.abc import Iterable, Iterator

import dace
from dace.sdfg import SDFG


class LaneIdScheme:
    """Owner of the unified per-tile-lane symbol scheme (``<base>_lane<d>id_<n>``)."""

    # Trailing-chunk matcher anchored to end of string.
    _CHUNK_TAIL_RE: re.Pattern[str] = re.compile(r"_lane(\d+)id_(\d+)$")

    @staticmethod
    def make_dim(base: str, dim: int, lane: int) -> str:
        """Build ``<base>_lane<dim>id_<lane>``."""
        return f"{base}_lane{dim}id_{lane}"

    @staticmethod
    def make_multi(base: str, chunks: Iterable[tuple[int, int]]) -> str:
        """Build a multi-dim lane-encoded name; empty chunks yield ``base`` unchanged."""
        return base + "".join(f"_lane{d}id_{n}" for d, n in chunks)

    @staticmethod
    def parse(name: str) -> tuple[str, int] | None:
        """Peel one trailing lane chunk; ``None`` when ``name`` has none."""
        m = LaneIdScheme._CHUNK_TAIL_RE.search(name)
        if m is not None and m.end() == len(name):
            return name[: m.start()], int(m.group(2))
        return None

    @staticmethod
    def parse_chunks(name: str) -> tuple[str, tuple[tuple[int, int], ...]] | None:
        """Strip every trailing lane chunk; ``None`` when ``name`` has none."""
        peeled: list[tuple[int, int]] = []
        remaining = name
        while True:
            m = LaneIdScheme._CHUNK_TAIL_RE.search(remaining)
            if m is not None and m.end() == len(remaining):
                peeled.append((int(m.group(1)), int(m.group(2))))
                remaining = remaining[: m.start()]
                continue
            break
        if not peeled:
            return None
        peeled.reverse()
        return remaining, tuple(peeled)

    @staticmethod
    def is_lane_fanned(name: str) -> bool:
        """Whether ``name`` carries any per-tile-lane chunk."""
        return LaneIdScheme.parse(name) is not None

    @staticmethod
    def base_of(name: str) -> str:
        """Strip every trailing lane chunk and return the bare base."""
        parsed = LaneIdScheme.parse_chunks(name)
        return parsed[0] if parsed is not None else name

    @staticmethod
    def peel_dim(name: str, dim: int) -> str | None:
        """Drop the chunk for tile dim ``dim``; ``None`` when ``name`` carries none."""
        parsed = LaneIdScheme.parse_chunks(name)
        if parsed is None:
            return None
        base, chunks = parsed
        kept = [(d, n) for d, n in chunks if d != dim]
        if len(kept) == len(chunks):
            return None
        return LaneIdScheme.make_multi(base, kept)

    @staticmethod
    def varies_with_dim(name: str, dim: int) -> bool:
        """Whether ``name`` carries a chunk for tile dim ``dim``."""
        parsed = LaneIdScheme.parse_chunks(name)
        if parsed is None:
            return False
        return any(d == dim for d, _ in parsed[1])


class TileNameScheme:
    """Owner of the tile-transient names (``_tile``, ``_tile_idx``, masks)."""

    TILE_SUFFIX: str = "_tile"
    IDX_SUFFIX: str = "_tile_idx"
    ITER_MASK: str = "_tile_iter_mask"
    COND_MASK_SUFFIX: str = "_tile_cond_mask"

    @staticmethod
    def make_tile(base: str) -> str:
        """Tile-transient name ``<base>_tile``."""
        return f"{base}{TileNameScheme.TILE_SUFFIX}"

    @staticmethod
    def make_idx(base: str) -> str:
        """Gather/scatter index-tile name ``<base>_tile_idx``."""
        return f"{base}{TileNameScheme.IDX_SUFFIX}"

    @staticmethod
    def make_cond_mask(base: str) -> str:
        """Branch-condition mask name ``<base>_tile_cond_mask``."""
        return f"{base}{TileNameScheme.COND_MASK_SUFFIX}"

    @staticmethod
    def is_tile_transient(name: str) -> bool:
        """Whether ``name`` belongs to the tile-transient family."""
        if name == TileNameScheme.ITER_MASK:
            return True
        for suffix in (
            TileNameScheme.TILE_SUFFIX,
            TileNameScheme.IDX_SUFFIX,
            TileNameScheme.COND_MASK_SUFFIX,
        ):
            if name.endswith(suffix):
                return True
        return False


def _walk_sdfgs(sdfg: SDFG) -> Iterator[SDFG]:
    """Yield ``sdfg`` plus every nested-SDFG body reachable from it."""
    yield sdfg
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, dace.nodes.NestedSDFG):
                yield from _walk_sdfgs(node.sdfg)


def _iter_all_symbol_strings(sdfg: SDFG) -> Iterator[str]:
    """Yield every audited name: arrays, symbols, tasklet connectors, edge assignments."""
    for inner in _walk_sdfgs(sdfg):
        yield from inner.arrays.keys()
        yield from inner.symbols.keys()
        for state in inner.states():
            for node in state.nodes():
                if isinstance(node, dace.nodes.Tasklet):
                    yield from node.in_connectors.keys()
                    yield from node.out_connectors.keys()
        for ise in inner.all_interstate_edges():
            yield from ise.data.assignments.keys()


def assert_no_laneid_in_tile_path(sdfg: SDFG) -> None:
    """Refuse any per-lane encoded name in the tile path.

    :param sdfg: SDFG to audit (recursively).
    :raises AssertionError: If any classified name is lane-fanned.
    """
    leaks = sorted({n for n in _iter_all_symbol_strings(sdfg) if LaneIdScheme.is_lane_fanned(n)})
    if leaks:
        raise AssertionError(
            f"K-dim tile path leaked {len(leaks)} per-lane scalar(s): {leaks!r}. "
            f"Lib-node emission must carry lane offsets implicitly — check the prep passes."
        )
