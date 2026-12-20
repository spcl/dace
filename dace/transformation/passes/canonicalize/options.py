# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Options of a :func:`~dace.transformation.passes.canonicalize.pipeline.canonicalize` run that passes deep in the
pipeline read: whether to version loops behind runtime guards."""

import contextlib
import contextvars

#: Version a loop behind a runtime entry guard when a premise is not declared but can be checked.
GUARDS: contextvars.ContextVar[bool] = contextvars.ContextVar("guards", default=True)


@contextlib.contextmanager
def canonicalize_options(guards: bool = True):
    """Sets :data:`GUARDS` within the block."""
    guards_token = GUARDS.set(guards)
    try:
        yield
    finally:
        GUARDS.reset(guards_token)
