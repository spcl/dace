# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Idiom recognizers: canonicalize passes that lift a loop nest to the library node or closed form it computes.

:class:`~dace.transformation.passes.canonicalize.idiom_recognition.recognize.IdiomRecognition` runs them as one pass,
in dependence order. A few run at other points of the recipe because their matchers read another phase's shape: the
early-exit, counter-scan, FFT and pair-sum recognizers at ingest, ``LiftInv`` before maps lower to loops, and the
fused-map ones (``FuseElementwiseIntoGemv``, ``LiftEinsum``) around fusion.
"""
