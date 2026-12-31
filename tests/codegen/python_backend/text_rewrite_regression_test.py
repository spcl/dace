# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The raw-text rewrites of a tile kernel leave string literals and comments alone while real code still lowers."""

import tokenize
import types

import dace
from dace import subsets
from dace.codegen.python.dialects.triton import Triton
from dace.codegen.python.kernel import FLOAT_CONSTANT, HELPER_CALL, TileStatement, code_only_sub


def test_tstring_literal_payload_survives_helper_rewrite() -> None:
    """A t-string literal naming a helper stays byte-identical while plain code still lowers."""
    helper = lambda m: f"DICT[{m[1]}]("
    literal = 'y = t"a py_floor(x) b"\n'
    assert code_only_sub(HELPER_CALL, helper, literal) == literal
    control = 'y = f"a py_floor(x) b"\n'
    assert code_only_sub(HELPER_CALL, helper, control) == control
    assert code_only_sub(HELPER_CALL, helper, "z = py_floor(x)\n") == "z = DICT[py_floor](x)\n"


def test_tstring_literal_payload_survives_float_rewrite() -> None:
    """A t-string literal naming inf/nan stays byte-identical while plain code still lowers."""
    float_repl = lambda m: f'float("{m[1]}")'
    for literal in ['y = t"a inf b"\n', 'y = t"a nan b"\n']:
        assert code_only_sub(FLOAT_CONSTANT, float_repl, literal) == literal
    for control in ['y = f"a inf b"\n', 'y = f"a nan b"\n']:
        assert code_only_sub(FLOAT_CONSTANT, float_repl, control) == control
    assert code_only_sub(FLOAT_CONSTANT, float_repl, "z = inf + nan\n") == 'z = float("inf") + float("nan")\n'


def test_tstring_expression_hole_and_plain_code_still_rewrite() -> None:
    """Expression holes and plain code still lower while comments stay byte-identical."""
    helper = lambda m: f"DICT[{m[1]}]("
    float_repl = lambda m: f'float("{m[1]}")'
    if hasattr(tokenize, "TSTRING_MIDDLE"):
        assert code_only_sub(HELPER_CALL, helper, 'y = t"a {py_floor(x)} b"\n') == ('y = t"a {DICT[py_floor](x)} b"\n')
        assert code_only_sub(HELPER_CALL, helper, 'y = f"a {py_floor(x)} b"\n') == ('y = f"a {DICT[py_floor](x)} b"\n')
    else:
        assert code_only_sub(HELPER_CALL, helper, 'y = t"a {py_floor(x)} b"\n') == ('y = t"a {py_floor(x)} b"\n')
    assert code_only_sub(HELPER_CALL, helper, "z = py_floor(x)\n") == "z = DICT[py_floor](x)\n"
    assert code_only_sub(FLOAT_CONSTANT, float_repl, "z = inf + nan\n") == 'z = float("inf") + float("nan")\n'
    comment = "z = 1  # py_floor(x) inf\n"
    assert code_only_sub(HELPER_CALL, helper, comment) == comment
    assert code_only_sub(FLOAT_CONSTANT, float_repl, comment) == comment


def test_single_lane_width1_offsets_emit_single_lane() -> None:
    """Single-dim width-1 windows address one lane term."""
    sdfg = dace.SDFG("single_lane_width1")
    sdfg.add_array("G", (64,), dace.float64)
    subset = subsets.Range.from_string("0:64")

    class FakeNode:
        widths = [1]

    fake = types.SimpleNamespace(sdfg=sdfg, node=FakeNode(), dialect=Triton(), lanes=lambda: [1])
    element = TileStatement.offsets(fake, "G", subset)
    assert element.indices == ["0 + tl.arange(0, 1)"]
    assert element.tile is True


if __name__ == "__main__":
    test_tstring_literal_payload_survives_helper_rewrite()
    test_tstring_literal_payload_survives_float_rewrite()
    test_tstring_expression_hole_and_plain_code_still_rewrite()
    test_single_lane_width1_offsets_emit_single_lane()
