# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The tile vectorizer's refusal signal.

Lives in ``utils`` so any pass in the pipeline can raise it without importing the
orchestrator that catches it (which imports every pass in turn).
"""


class VectorizeUnsupported(Exception):
    """Refusal to vectorize: the kernel shape is unsound to tile.

    The read-only entry gates (``AssertNoNestedSDFGWCR``, ``AssertNoBodyWCR``) decide before the tile passes mutate:
    violations confined to named maps leave those maps scalar, and only an unconfined violation raises. A refusal
    raised after the tile passes began mutating propagates out of ``VectorizeMultiDim.apply_pass``: the SDFG is NOT
    rolled back. ``maps`` names the maps a refusal is confined to, when the raiser knows them.
    """

    def __init__(self, message: str, maps: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.maps = maps
