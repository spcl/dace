# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""K-dim tile specification for the multi-dim vectorization track."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TileDimSpec:
    """Per-map tile spec (``iter_vars``/``widths``/``global_ubs`` aligned, innermost-last)."""

    iter_vars: tuple[str, ...]
    widths: tuple[int, ...]
    global_ubs: tuple[str, ...]

    def __post_init__(self) -> None:
        if not (1 <= len(self.widths) <= 3):
            raise ValueError(f"TileDimSpec: K must be in {{1, 2, 3}}, got {len(self.widths)}")
        if not (len(self.iter_vars) == len(self.widths) == len(self.global_ubs)):
            raise ValueError(
                f"TileDimSpec: iter_vars / widths / global_ubs lengths must agree; "
                f"got {len(self.iter_vars)}, {len(self.widths)}, {len(self.global_ubs)}"
            )

    @property
    def K(self) -> int:
        """Number of tiled dimensions."""
        return len(self.widths)
