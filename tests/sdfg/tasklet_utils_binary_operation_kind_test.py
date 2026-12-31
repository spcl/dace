# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``binary_operation_kind`` returns ``None`` (does not raise) for tasklet bodies SymPy cannot parse."""

import dace
from dace.sdfg import tasklet_utils


def tasklet(code: str, inputs: list[str]) -> dace.nodes.Tasklet:
    """A Python tasklet ``code`` with input connectors ``inputs`` and output ``__out``."""
    state = dace.SDFG("binary_kind").add_state()
    connectors = dict.fromkeys(inputs, dace.float64)
    return state.add_tasklet("t", connectors, {"__out": dace.float64}, code, language=dace.dtypes.Language.Python)


def test_binary_operation_kind_recognizes_two_input_operations() -> None:
    assert tasklet_utils.binary_operation_kind(tasklet("__out = a + b", ["a", "b"])) == "Add"
    assert tasklet_utils.binary_operation_kind(tasklet("__out = a * b", ["a", "b"])) == "Mul"
    assert tasklet_utils.binary_operation_kind(tasklet("__out = min(a, b)", ["a", "b"])) == "Min"
    assert tasklet_utils.binary_operation_kind(tasklet("__out = a - b", ["a", "b"])) is None


def test_binary_operation_kind_returns_none_for_unparsable_bodies() -> None:
    assert tasklet_utils.binary_operation_kind(tasklet("__out = a < b < c", ["a", "b", "c"])) is None
    assert tasklet_utils.binary_operation_kind(tasklet("__out = a[0:2] + b", ["a", "b"])) is None
    assert tasklet_utils.binary_operation_kind(tasklet("__out = a @ b", ["a", "b"])) is None
    assert tasklet_utils.binary_operation_kind(tasklet("__out = [x for x in a] + b", ["a", "b"])) is None


if __name__ == "__main__":
    test_binary_operation_kind_recognizes_two_input_operations()
    test_binary_operation_kind_returns_none_for_unparsable_bodies()
