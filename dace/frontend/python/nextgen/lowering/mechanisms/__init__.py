# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Lowering mechanisms, which create schedule tree nodes for a kind of computation, such as elementwise operations.
Lowering rules and :mod:`~dace.frontend.python.nextgen.lowering.dispatch` choose a mechanism based on the operand types.
"""
