# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Transformations that cannot change what a program computes.

Under construction. So far the package holds :class:`~dace.transformation.safe.transaction.Transaction`, which groups
changes to an SDFG so that they can be undone together.
"""

from dace.transformation.safe.transaction import RollbackError as RollbackError
from dace.transformation.safe.transaction import Transaction as Transaction
