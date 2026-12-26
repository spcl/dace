# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import subprocess
import sys

import pytest

import dace
from dace import dtypes


# Reproducer: struct, pointer and vector have no typename, so to_string raised AttributeError.
@pytest.mark.parametrize(
    "typeclass,expected",
    [
        (dace.struct("Pair", a=dace.int32, b=dace.float64), "Pair"),
        (dtypes.pointer(dace.float32), "float32"),
        (dtypes.vector(dace.float32, 4), "vector(float32, 4)"),
    ],
)
def test_every_typeclass_kind_has_a_string_form(typeclass, expected):
    assert typeclass.to_string() == expected


# Reproducer: reduction_identity had no identity for an exclusive-or reduction.
def test_the_identity_of_an_exclusive_or_reduction_is_zero():
    assert dtypes.reduction_identity(dace.int32, dtypes.ReductionType.Bitwise_Xor) == 0


# Reproducer: a class inside an enum warns on Python 3.12, which stops every program that turns warnings into errors
def test_importing_the_types_raises_no_deprecation_warning():
    subprocess.run([sys.executable, "-W", "error::DeprecationWarning:dace.dtypes", "-c", "import dace"], check=True)


if __name__ == "__main__":
    test_importing_the_types_raises_no_deprecation_warning()
    test_every_typeclass_kind_has_a_string_form(dace.struct("Pair", a=dace.int32, b=dace.float64), "Pair")
    test_every_typeclass_kind_has_a_string_form(dtypes.pointer(dace.float32), "float32")
    test_every_typeclass_kind_has_a_string_form(dtypes.vector(dace.float32, 4), "vector(float32, 4)")
    test_the_identity_of_an_exclusive_or_reduction_is_zero()
