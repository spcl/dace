# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Programs that used to trip the non-stree frontend's diagnostics --
reference assignments, Python objects as arguments -- and must lower cleanly
through ``to_sdfg`` and the next-generation frontend.
"""

import numpy as np

import dace


def test_parallel_path_object_attribute_assignment():

    class AttrHolder:
        def __init__(self):
            self.arr = np.zeros(4, dtype=np.float64)

    attr_holder = AttrHolder()

    @dace.program
    def prog(A: dace.float64[4], out: dace.float64[4]):
        attr_holder.arr = A
        out[:] = attr_holder.arr

    # The parallel next-gen lowering runs inside to_sdfg and must not raise
    sdfg = prog.to_sdfg(simplify=False)
    assert sdfg is not None


def test_parallel_path_object_argument():

    @dace.program
    def prog(holder: dace.data.Scalar(dace.dtypes.pyobject()), A: dace.float64[4], out: dace.float64[4]):
        holder.new_data = A
        out[:] = holder.new_data[:]

    sdfg = prog.to_sdfg(simplify=False)
    assert isinstance(sdfg.arrays["holder"].dtype, dace.dtypes.pyobject)


if __name__ == "__main__":
    test_parallel_path_object_attribute_assignment()
    test_parallel_path_object_argument()
