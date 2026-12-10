# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""K-dim tile specification for the v2 multi-dim vectorization track.

A frozen :class:`TileDimSpec` describes which K innermost map parameters are tiled,
with their widths and original exclusive upper bounds. Consumed by the prep and
emitter passes; this module contains no SDFG mutation.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TileDimSpec:
    """Per-map tile specification.

    All three tuples have the same length ``K`` and are ordered
    innermost-last (matches ``map.params[-K:]``). ``global_ubs`` are
    the original exclusive upper bounds captured *before* any
    remainder split, so the mask init has a stable reference.

    :param iter_vars: Per-dim outer-map iter-var name.
    :param widths: Per-dim tile width.
    :param global_ubs: Per-dim exclusive upper-bound expression
        (string form so symbolic expressions survive serialization).
    """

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
        """Return the number of tiled dimensions (1, 2, or 3)."""
        return len(self.widths)
