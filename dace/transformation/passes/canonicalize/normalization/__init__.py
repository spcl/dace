# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Normalization: passes that rewrite one construct into the single spelling the later stages match, without changing
what the program computes or how parallel it is.

* :mod:`.normalize_loops_and_maps` -- iteration spaces: 0-based origin (the pipeline), unit stride (vectorization).
* :mod:`.normalize_negative_stride` -- a descending loop counter as an ascending one, loop order kept.
* :mod:`.normalize_integer_division` -- ``int_floor`` in subsets and descriptors, C truncation on interstate edges.
* :mod:`.normalize_map_body` -- a map body as a single nested SDFG (or all tasklets).
* :mod:`.normalize_returns` -- a return slot that only copies an argument whole returns that argument.
* :mod:`.normalize_wcr` -- non-canonical WCR shapes inside map-body nested SDFGs.
* :mod:`.revert_nonreduction_wcr` -- a conflict-free WCR back to an explicit augmented assignment.
* :mod:`.demote_non_structural_symbols` -- a loop-carried symbol shaping no iteration domain or data access, demoted
  to a scalar.

Modules are imported where used, not here, so importing the package pulls in nothing.
"""
