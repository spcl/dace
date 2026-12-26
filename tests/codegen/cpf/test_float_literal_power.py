# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``x ** 3.0`` is libm ``pow`` in Python, NumPy and Numba: one rounding. The C printers lowered every integral
exponent, float ones too, to a product ``x * x * x``, which rounds twice; icon_aes_graupel's cloud-to-rain rate
``(1 - phi) ** 3.0`` then differed from the Numba reference by an ulp, and the limiter grew it past the bench
tolerance. Only a float exponent whose product rounds like ``pow`` (``2.0``) stays a product."""

import math

import numpy as np

import dace
from dace.codegen.cpf import render
from tests.codegen.cpf.conftest import build_standalone, call_standalone

N = dace.symbol("N")

# Values where the product and ``pow`` round differently, for both exponents
SAMPLES = [0.4049341374504143, 0.30331272607892745, 0.9081128851953352]


@dace.program
def float_powers(a: dace.float64[N], cube: dace.float64[N], fourth: dace.float64[N], square: dace.float64[N]):
    for i in dace.map[0:N]:
        cube[i] = (1.0 - a[i]) ** 3.0
        fourth[i] = a[i] ** 4.0
        square[i] = a[i] ** 2.0


def test_a_float_literal_power_rounds_like_python_pow():
    # Reproducer: icon_aes_graupel CPF C vs Numba, qc ulp drift from ``(1 - phi) ** 3.0`` rendered as a product
    sdfg = float_powers.to_sdfg(simplify=True)
    sdfg.name = "cpf_float_literal_power"
    rendering = render(sdfg, language="c")
    library = build_standalone(rendering.code, sdfg.name, language="c")
    size = len(SAMPLES)
    arguments = {
        "a": np.array(SAMPLES),
        "cube": np.zeros(size),
        "fourth": np.zeros(size),
        "square": np.zeros(size),
        "N": size,
    }
    call_standalone(library, rendering.sdfg, arguments, rendering.arguments)
    assert arguments["cube"].tolist() == [math.pow(1.0 - x, 3.0) for x in SAMPLES]
    assert arguments["fourth"].tolist() == [math.pow(x, 4.0) for x in SAMPLES]
    assert arguments["square"].tolist() == [x * x for x in SAMPLES]
