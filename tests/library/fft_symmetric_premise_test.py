# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The premise expansions of the FFT library node: a complex FFT of a real-valued input runs as a real-to-complex
transform, and a complex inverse FFT of a conjugate-symmetric input as a complex-to-real one."""

import numpy as np
import pytest

import dace
import dace.libraries.fft as fftlib
from dace.libraries.fft.nodes import FFT, IFFT

N0, N1, N2 = (dace.symbol(name) for name in ("N0", "N1", "N2"))


@dace.program
def forward(x: dace.complex128[N0, N1, N2]):
    return np.fft.fftn(x)


@dace.program
def inverse(x: dace.complex128[N0, N1, N2]):
    return np.fft.ifftn(x)


def premise_sdfg(program, hermitian: bool) -> dace.SDFG:
    sdfg = program.to_sdfg()
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, (FFT, IFFT)):
            node.input_hermitian = hermitian
            node.input_real = not hermitian
            node.premise = "set by the test"
    for kind in (fftlib.FFT, fftlib.IFFT):
        kind.default_implementation = "FFTW3"
    try:
        sdfg.expand_library_nodes()
    finally:
        for kind in (fftlib.FFT, fftlib.IFFT):
            kind.default_implementation = "pure"
    return sdfg


def hermitian(shape: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    return np.fft.fftn(rng.standard_normal(shape)).astype(np.complex128)


@pytest.mark.fftw
@pytest.mark.parametrize("shape", [(6, 5, 8), (7, 4, 9)])
def test_real_input_premise_runs_real_to_complex(shape: tuple[int, ...]) -> None:
    sdfg = premise_sdfg(forward, hermitian=False)
    assert any("r2c" in nested.label for nested in sdfg.all_sdfgs_recursive())
    x = np.random.default_rng(1).standard_normal(shape).astype(np.complex128)
    np.testing.assert_allclose(sdfg(x=x.copy(), N0=shape[0], N1=shape[1], N2=shape[2]), np.fft.fftn(x), atol=1e-12)


@pytest.mark.fftw
@pytest.mark.parametrize("shape", [(6, 5, 8), (7, 4, 9)])
def test_hermitian_input_premise_runs_complex_to_real(shape: tuple[int, ...]) -> None:
    sdfg = premise_sdfg(inverse, hermitian=True)
    assert any("c2r" in nested.label for nested in sdfg.all_sdfgs_recursive())
    x = hermitian(shape, np.random.default_rng(2))
    got = sdfg(x=x.copy(), N0=shape[0], N1=shape[1], N2=shape[2])
    np.testing.assert_allclose(got, np.fft.ifftn(x), atol=1e-12)


if __name__ == "__main__":
    for shape in [(6, 5, 8), (7, 4, 9)]:
        test_real_input_premise_runs_real_to_complex(shape)
        test_hermitian_input_premise_runs_complex_to_real(shape)
