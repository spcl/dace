# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The elements of a constant array print as the symbolic printer would print them, without calling it for plain numbers."""

from unittest import mock

import numpy as np
import pytest

from dace.codegen.common import sym2cpp
from dace.codegen.targets import framecode

VALUES = (
    np.array([[0, -1], [2**31 - 1, 7]]),
    np.array([2**31, -(2**31), 2**63 - 1, -(2**63)]),
    np.array([2**64 - 1], dtype=np.uint64),
    np.array([-0.0, 0.1, 1e-5, 1e300, 5e-324]),
    np.array([0.1, 3.4e38], dtype=np.float32),
    np.array([np.inf, -np.inf, np.nan, 1.0]),
    np.array([True, False]),
    np.array([1 + 2j]),
    np.array([], dtype=np.int64),
)


@pytest.mark.parametrize("values", VALUES, ids=str)
def test_literals_are_those_of_the_symbolic_printer(values: np.ndarray) -> None:
    assert framecode.array_literals(values) == [sym2cpp(value) for value in values.flat]


# Reproducer (never remove): a table of 40,000 numbers took 2 s to print, once per file
@pytest.mark.parametrize("values", (np.arange(8), np.linspace(0, 1, 8)), ids=("int", "float"))
def test_plain_numbers_skip_the_symbolic_printer(values: np.ndarray) -> None:
    with mock.patch.object(framecode, "sym2cpp", autospec=True) as printer:
        framecode.array_literals(values)
    printer.assert_not_called()


if __name__ == "__main__":
    for case in VALUES:
        test_literals_are_those_of_the_symbolic_printer(case)
    test_plain_numbers_skip_the_symbolic_printer(np.arange(8))
    test_plain_numbers_skip_the_symbolic_printer(np.linspace(0, 1, 8))
