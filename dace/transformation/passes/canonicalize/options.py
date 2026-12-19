# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Options of a :func:`~dace.transformation.passes.canonicalize.pipeline.canonicalize` run that passes deep in the
pipeline read: whether to version loops behind runtime guards, and whether to ask the SMT solver."""

import contextlib
import contextvars

#: Version a loop behind a runtime entry guard when a premise is not declared but can be checked.
GUARDS: contextvars.ContextVar[bool] = contextvars.ContextVar("guards", default=True)
#: Ask z3 (when installed) to decide dependences the symbolic tests leave open.
SMT: contextvars.ContextVar[bool] = contextvars.ContextVar("smt", default=True)


@contextlib.contextmanager
def canonicalize_options(guards: bool = True, smt: bool = True):
    """Sets :data:`GUARDS` and :data:`SMT` within the block."""
    guards_token = GUARDS.set(guards)
    smt_token = SMT.set(smt)
    try:
        yield
    finally:
        SMT.reset(smt_token)
        GUARDS.reset(guards_token)
