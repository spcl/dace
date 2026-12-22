# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""SDFG canonicalization pipeline subpackage."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dace.transformation.passes.canonicalize.pipeline import CanonicalizationPipeline, canonicalize, stage_labels

__all__ = ["CanonicalizationPipeline", "canonicalize", "stage_labels"]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # avoid an import cycle (code generation and the passes the pipeline runs import modules of this package)
    from dace.transformation.passes.canonicalize import pipeline

    return vars(pipeline)[name]
