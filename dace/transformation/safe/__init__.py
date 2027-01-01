# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Transformations that cannot change what a program computes.

The package holds:

* :class:`~dace.transformation.safe.transaction.Transaction`, which groups changes to an SDFG so that they can be
  undone together;
* :mod:`~dace.transformation.safe.composition`, the way in which safe changes are written and composed, and the
  checks for code that is written from them;
* :mod:`~dace.transformation.safe.occurrences`, which finds where a name is used;
* :mod:`~dace.transformation.safe.maps` and :mod:`~dace.transformation.safe.map_ranges`, the safe changes to the
  iteration spaces and to the ranges of maps;
* :mod:`~dace.transformation.safe.containers`, the safe changes to containers and their access nodes;
* :mod:`~dace.transformation.safe.names`, the safe changes to names;
* :mod:`~dace.transformation.safe.states`, the safe changes to states.

Transformations and passes are written from these changes with the transactional base classes of
:mod:`dace.transformation.transformation` and :mod:`dace.transformation.pass_pipeline`.
"""

from dace.transformation.safe.composition import atom as atom
from dace.transformation.safe.composition import checking_direct_changes as checking_direct_changes
from dace.transformation.safe.composition import checking_intermediate_validity as checking_intermediate_validity
from dace.transformation.safe.composition import transactional as transactional
from dace.transformation.safe.composition import transactional_method as transactional_method
from dace.transformation.safe.composition import UncertifiedChangeError as UncertifiedChangeError
from dace.transformation.safe.composition import RefusedError as RefusedError
from dace.transformation.safe.composition import apply_or_raise as apply_or_raise
from dace.transformation.safe.composition import can_be_applied as can_be_applied
from dace.transformation.safe.transaction import RollbackError as RollbackError
from dace.transformation.safe.transaction import Transaction as Transaction
