# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Centralised synthetic-name schemes for the vectorization pipeline."""

import re
from collections.abc import Iterable


class LaneIdScheme:
    """Owner of the unified per-tile-lane symbol scheme (``<base>_lane<d>id_<n>``)."""

    # Trailing-chunk matcher anchored to end of string.
    _CHUNK_TAIL_RE: re.Pattern[str] = re.compile(r"_lane(\d+)id_(\d+)$")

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


class TileNameScheme:
    """Owner of the tile-transient names (masks)."""

    ITER_MASK: str = "_tile_iter_mask"
