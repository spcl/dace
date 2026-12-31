# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import dace
from dace.sdfg.tasklet_utils import replace_code


def test_replace_code_substitutes_every_assignment_of_a_multi_statement_tasklet():
    # Reproducer: replace_code raised on 'p = u\nb = c' after its parse fallback was deleted.
    code = replace_code("p = u\nb = c", dace.dtypes.Language.Python, {"u": "x", "c": "y"})
    assert code == "p = x\nb = y"


def test_replace_code_renames_inside_control_flow():
    code = "c = x\nif c > v:\n    nv = c\nelse:\n    nv = v"
    renamed = replace_code(code, dace.dtypes.Language.Python, {"v": "w", "x": "y + 1"})
    assert renamed == "c = y + 1\nif c > w:\n    nv = c\nelse:\n    nv = w"


def test_replace_code_keeps_the_left_hand_side():
    assert replace_code("v = v + 1", dace.dtypes.Language.Python, {"v": "w"}) == "v = (w + 1)"


if __name__ == "__main__":
    test_replace_code_substitutes_every_assignment_of_a_multi_statement_tasklet()
    test_replace_code_keeps_the_left_hand_side()
    test_replace_code_renames_inside_control_flow()
