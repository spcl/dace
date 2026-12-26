# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""DaCe library exposing sort primitives.

:class:`~dace.libraries.sort.nodes.sort.Sort` is ``numpy.sort`` / ``numpy.argsort`` along an axis of any real array,
stable and NaN last. It lowers to :class:`~dace.libraries.sort.nodes.integer_sort.IntegerSort` when the keys are
integers. Both have CPU and CUDA/HIP lowerings.
"""

from dace.library import register_library
from .environments import *
from .nodes import *

register_library(__name__, "sort")
