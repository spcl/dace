# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Premises: input contracts of a program (:mod:`dace.premises.spec`), and the kinds DaCe defines
(:mod:`dace.premises.builtin`)."""

from dace.premises.builtin import Builtin
from dace.premises.spec import (
    LeanRef,
    PremiseSpec,
    PremiseUse,
    PremiseViolation,
    PremisesSpec,
    Subject,
    assume,
    check,
    lookup,
    parse,
    register,
    registered,
    use,
)

__all__ = [
    "Builtin",
    "LeanRef",
    "PremiseSpec",
    "PremiseUse",
    "PremiseViolation",
    "PremisesSpec",
    "Subject",
    "assume",
    "check",
    "lookup",
    "parse",
    "register",
    "registered",
    "use",
]
