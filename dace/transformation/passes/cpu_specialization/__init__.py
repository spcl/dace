# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""CPU device-specialization rewrites: forms that bake in CPU scheduling and are
therefore NOT part of the device-neutral canonical output.

:func:`~dace.transformation.passes.cpu_specialization.pipeline.cpu_specialize` runs the whole band
in order; it is a separate stage from canonicalization and runs after it.
"""
