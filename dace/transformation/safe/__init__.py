# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Transformations that cannot change what a program computes.

Under construction. So far the package holds:

* :class:`~dace.transformation.safe.transaction.Transaction`, which groups changes to an SDFG so that they can be
  undone together;
* :mod:`~dace.transformation.safe.composition`, the way in which safe changes are written and composed;
* :mod:`~dace.transformation.safe.occurrences`, which finds where a name is used;
* :mod:`~dace.transformation.safe.maps`, the safe changes to the iteration spaces of maps;
* :mod:`~dace.transformation.safe.containers`, the safe changes to containers and their access nodes;
* :mod:`~dace.transformation.safe.names`, the safe changes to names;
* :mod:`~dace.transformation.safe.states`, the safe changes to states.
"""

from dace.transformation.safe.composition import transactional as transactional
from dace.transformation.safe.composition import RefusedError as RefusedError
from dace.transformation.safe.composition import apply_or_raise as apply_or_raise
from dace.transformation.safe.composition import can_be_applied as can_be_applied
from dace.transformation.safe.transaction import RollbackError as RollbackError
from dace.transformation.safe.transaction import Transaction as Transaction
