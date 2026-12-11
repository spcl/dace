# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Idiom recognizers: canonicalize passes that lift a loop nest to the library node or closed form it computes.

:class:`~dace.transformation.passes.canonicalize.idiom_recognition.recognize.IdiomRecognition` runs them as one pass,
in dependence order. A few run at other points of the recipe because their matchers read another phase's shape: the
early-exit, counter-scan and pair-sum recognizers at ingest, and the fused-GEMV row of ``LiftContractions`` and
``LiftEinsum`` around fusion. Real and conjugate-symmetric FFT inputs are marked by the lowering
(:mod:`dace.libraries.fft.hermitian`), hooked at ingest and read again at expansion.
"""
