# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Lowering rules, one module per canonical statement family. Importing a module registers its rules."""

from . import assign, callbacks, calls, control_flow, dataflow_explicit, returns
