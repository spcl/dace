# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Parallelism under a runtime contract: a loop versioned on an algebraic constraint (``under_constraint``), a
scatter guarded against conflicting indices (``guarded_scatter``), and a loop versioned on a premise about its
containers (``versioning``)."""
