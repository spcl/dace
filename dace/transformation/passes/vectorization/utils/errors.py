# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The tile vectorizer's refusal signal.

Lives in ``utils`` so any pass in the pipeline can raise it without importing the
orchestrator that catches it (which imports every pass in turn).
"""


class VectorizeUnsupported(Exception):
    """Refusal to vectorize: the kernel shape is unsound to tile.

    Caught by the orchestrator, which restores the pre-vectorization SDFG.
    ``maps`` confines the refusal to named maps; empty refuses the whole SDFG.
    """

    def __init__(self, message: str, maps: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.maps = maps
