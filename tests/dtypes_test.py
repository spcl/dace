# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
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


if __name__ == "__main__":
    test_every_typeclass_kind_has_a_string_form(dace.struct("Pair", a=dace.int32, b=dace.float64), "Pair")
    test_every_typeclass_kind_has_a_string_form(dtypes.pointer(dace.float32), "float32")
    test_every_typeclass_kind_has_a_string_form(dtypes.vector(dace.float32, 4), "vector(float32, 4)")
    test_the_identity_of_an_exclusive_or_reduction_is_zero()
