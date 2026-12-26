# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

import pytest

from dace.transformation import pass_pipeline as ppl


def test_unknown_pass_name_raises_type_error():
    with pytest.raises(TypeError, match="Unknown Pass 'NoSuchPass'"):
        ppl.Pass.from_json({"type": "Pass", "transformation": "NoSuchPass"})


def test_valid_pass_name_deserializes():
    restored = ppl.Pass.from_json({"type": "Pass", "transformation": "VisitorPass"})

    assert type(restored) is ppl.VisitorPass


if __name__ == "__main__":
    test_unknown_pass_name_raises_type_error()
    test_valid_pass_name_deserializes()
