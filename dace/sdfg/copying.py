# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Fast copies of large SDFGs.
"""

import contextlib
import copy
import gc
import pickle
from collections.abc import Iterator
from typing import Any

from dace.sdfg.sdfg import SDFG


@contextlib.contextmanager
def paused_garbage_collection() -> Iterator[None]:
    """
    Pauses the garbage collection of Python, for operations that create many objects and no garbage. It would otherwise
    visit all existing objects several times, which takes longer than copying a large SDFG.
    """
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


class StoredSDFG:
    """
    A copy of an SDFG that is stored in serialized form. Each call to :meth:`load` creates a new SDFG from it.

    Storing and loading an SDFG takes about half the time of ``copy.deepcopy``. The Python functions that the SDFG calls
    (``callback_objects``) are shared with the original, as in a deep copy.
    """

    def __init__(self, sdfg: SDFG):
        """
        :param sdfg: The SDFG to store, which is not modified.
        """
        self._pickled = b""
        self._copy: SDFG | None = None  # Only for SDFGs that cannot be pickled
        self._callbacks: dict[int, dict[str, Any]] = {}
        with paused_garbage_collection():
            if sdfg.parent_sdfg is None:  # The parent would be stored as well
                self._pickle(sdfg)
            if not self._pickled:
                self._copy = copy.deepcopy(sdfg)

    def _pickle(self, sdfg: SDFG) -> None:
        with_callbacks = {i: each for i, each in enumerate(sdfg.all_sdfgs_recursive()) if each.callback_objects}
        self._callbacks = {index: each.callback_objects for index, each in with_callbacks.items()}
        try:
            for each in with_callbacks.values():
                each.callback_objects = {}
            self._pickled = pickle.dumps(sdfg, protocol=pickle.HIGHEST_PROTOCOL)
        except (pickle.PicklingError, TypeError, AttributeError, RecursionError):
            pass  # For example, a constant can be any Python object
        finally:
            for index, each in with_callbacks.items():
                each.callback_objects = self._callbacks[index]
        self._callbacks = {index: dict(objects) for index, objects in self._callbacks.items()}

    def load(self) -> SDFG:
        """Creates a new SDFG that is equal to the stored one."""
        with paused_garbage_collection():
            if self._copy is not None:
                return copy.deepcopy(self._copy)
            sdfg = pickle.loads(self._pickled)
        if self._callbacks:
            for index, each in enumerate(sdfg.all_sdfgs_recursive()):
                if index in self._callbacks:
                    each.callback_objects = dict(self._callbacks[index])
        return sdfg


def copy_sdfg(sdfg: SDFG) -> SDFG:
    """
    Copies an SDFG like ``copy.deepcopy``, but faster.

    :param sdfg: The SDFG to copy.
    :return: The copy.
    """
    return StoredSDFG(sdfg).load()
