# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""DiGraphMatcher re-export -- matches networkx.algorithms.isomorphism.DiGraphMatcher's constructor
and .subgraph_isomorphisms_iter() shape so callers
(dace/transformation/passes/pattern_matching.py) need no changes beyond the import swap
(`from networkx.algorithms import isomorphism as iso` -> `from dace.graphlib import isomorphism as iso`).
"""

from networkx.algorithms.isomorphism import DiGraphMatcher

__all__ = ["DiGraphMatcher"]
