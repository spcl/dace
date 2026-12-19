# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Re-exports real networkx's edmonds_karp unchanged. Matches
`from networkx.algorithms.flow import edmondskarp; edmondskarp.edmonds_karp` exactly, so
dace/sdfg/analysis/cutout.py needs no changes beyond the import swap.
"""

from networkx.algorithms.flow.edmondskarp import edmonds_karp  # noqa: F401  # this module IS the re-export
