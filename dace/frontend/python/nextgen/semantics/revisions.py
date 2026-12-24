# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Detects changes of the program state, so that the results of analyses can be reused until something changes.
"""

import functools
from collections.abc import Callable
from typing import Any

from dace.sdfg.sdfg import NestedDict


class Revision:
    """A number that increases with every change."""

    def __init__(self):
        self.number = 0


def _recorded(method: Callable) -> Callable:
    """A method of a dictionary that also increases the number of its revision."""

    @functools.wraps(method)
    def recorded(self, *args, **kwargs):
        self.revision.number += 1
        return method(self, *args, **kwargs)

    return recorded


class ObservedDict(dict):
    """A dictionary that records changes of its keys and values. Changes within a value are not recorded."""

    def __init__(self, revision: Revision, content: dict[Any, Any]):
        super().__init__(content)
        self.revision = revision

    __setitem__ = _recorded(dict.__setitem__)
    __delitem__ = _recorded(dict.__delitem__)
    __ior__ = _recorded(dict.__ior__)
    clear = _recorded(dict.clear)
    pop = _recorded(dict.pop)
    popitem = _recorded(dict.popitem)
    setdefault = _recorded(dict.setdefault)
    update = _recorded(dict.update)


class ObservedNestedDict(NestedDict):
    """The same as :class:`ObservedDict` for a dictionary with dotted paths."""

    def __init__(self, revision: Revision, content: dict[Any, Any]):
        super().__init__(content)
        self.revision = revision

    __setitem__ = _recorded(NestedDict.__setitem__)
    __delitem__ = _recorded(NestedDict.__delitem__)
    __ior__ = _recorded(NestedDict.__ior__)
    clear = _recorded(NestedDict.clear)
    pop = _recorded(NestedDict.pop)
    popitem = _recorded(NestedDict.popitem)
    setdefault = _recorded(NestedDict.setdefault)
    update = _recorded(NestedDict.update)
