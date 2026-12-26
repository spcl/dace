# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Multi-dim CPU/GPU tile-op vectorization; the pipelines live in
:mod:`~dace.transformation.passes.vectorization.vectorize_multi_dim`."""

# Register the ``vectorized`` Reduce implementation, so expanding a prebuilt
# ``Reduce(implementation='vectorized')`` works without importing the lift pass.
from dace.transformation.passes.vectorization import reduce_expansion  # noqa: F401
