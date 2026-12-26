# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

import numpy as np
import pytest

import dace
from dace.config import Config, set_temporary

N = dace.symbol("N")


def _roundtrip_program():
    """A program that stores float32 input as float16 and reads it back as float32.

    This forces both conversion directions of the host ``dace::half``:
    ``half(float)`` on the store and ``operator float()`` on the load.
    """

    @dace.program
    def f32_to_f16_to_f32(inp: dace.float32[N], out: dace.float32[N]):
        tmp = np.ndarray([N], dace.float16)
        for i in dace.map[0:N]:
            with dace.tasklet:
                a << inp[i]
                t >> tmp[i]
                t = a  # float32 -> float16
        for i in dace.map[0:N]:
            with dace.tasklet:
                t << tmp[i]
                o >> out[i]
                o = t  # float16 -> float32

    return f32_to_f16_to_f32


def test_float16_cpu_roundtrip_matches_numpy():
    """Host float32<->float16 conversion must agree with IEEE-754 (NumPy float16).

    Covers zero, exact-rounding, small/subnormal magnitudes, inf, and NaN.
    """
    prog = _roundtrip_program()
    inp = np.array(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            2.0,
            3.0,
            0.5,
            -0.5,
            1.25,
            -2.5,
            100.0,
            1024.0,
            65504.0,
            1e-3,
            6e-5,
            6e-8,
            -6e-8,
            np.inf,
            -np.inf,
            np.nan,
        ],
        dtype=np.float32,
    )
    out = np.full(inp.shape, np.nan, dtype=np.float32)
    prog(inp=inp, out=out, N=inp.size)

    # NumPy's float16 is IEEE-754 round-to-nearest-even -- the reference.
    expected = inp.astype(np.float16).astype(np.float32)
    np.testing.assert_array_equal(out, expected)


def test_float16_cpu_random_roundtrip_matches_numpy():
    """Randomized sweep of the host conversion against NumPy float16."""
    rng = np.random.default_rng(0)
    inp = (rng.standard_normal(4096) * 10.0).astype(np.float32)
    out = np.full(inp.shape, np.nan, dtype=np.float32)

    prog = _roundtrip_program()
    prog(inp=inp, out=out, N=inp.size)

    expected = inp.astype(np.float16).astype(np.float32)
    np.testing.assert_array_equal(out, expected)


def test_float16_cpu_pow():
    """Host ``half ** double`` and ``half ** int`` compile and agree with NumPy."""

    @dace.program
    def half_pow(h: dace.float16[1], d: dace.float64[1], e: dace.int32[1], out: dace.float64[2]):
        with dace.tasklet:
            a << h[0]
            b << d[0]
            c << e[0]
            x >> out[0]
            y >> out[1]
            x = a**b
            y = a**c

    out = np.zeros(2)
    half_pow(h=np.array([2.0], np.float16), d=np.array([0.5]), e=np.array([-1], np.int32), out=out)
    np.testing.assert_allclose(out, [np.sqrt(2.0), 0.5])


def _convert(name: str, source: np.ndarray, dtype: dace.typeclass) -> np.ndarray:
    N = dace.symbol("N")
    sdfg = dace.SDFG(name)
    sdfg.add_array("source", [N], dace.dtypes.dtype_to_typeclass(source.dtype.type))
    sdfg.add_array("result", [N], dtype)
    sdfg.add_state().add_mapped_tasklet(
        "convert",
        {"i": "0:N"},
        {"x": dace.Memlet("source[i]")},
        "y = x",
        {"y": dace.Memlet("result[i]")},
        external_edges=True,
    )
    result = np.zeros(len(source), dtype.type)
    sdfg(source=source, result=result, N=len(source))
    return result


def _assert_same_bits(result: np.ndarray, expected: np.ndarray, bits: type):
    is_nan = np.isnan(expected)
    assert np.array_equal(np.isnan(result), is_nan)
    assert np.array_equal(result[~is_nan].view(bits), expected[~is_nan].view(bits))


@pytest.mark.parametrize("path", ["NO_NATIVE", "FORCE_NATIVE"])
def test_float16_cpu_conversions_match_numpy(path):
    """All values are converted to float, and all roundings from float, in software and with compiler support."""
    # Fast math assumes that there are no infinities and NaNs
    arguments = Config.get("compiler", "cpu", "args").replace("-ffast-math", "") + f" -DDACE_HALF_{path}"
    with set_temporary("compiler", "cpu", "args", value=arguments):
        halves = np.arange(2**16, dtype=np.uint16).view(np.float16).copy()
        floats = halves.astype(np.float32)
        _assert_same_bits(_convert(f"half_to_float_{path}", halves, dace.float32), floats, np.uint32)

        # Every half value, the ties between neighbors, the closest floats around ties, and values out of range
        finite = np.unique(floats[np.isfinite(floats)])
        ties = ((finite[1:].astype(np.float64) + finite[:-1]) / 2).astype(np.float32)
        above, below = np.nextafter(ties, np.float32(np.inf)), np.nextafter(ties, np.float32(-np.inf))
        special = np.array([65519.996, 65520, 65536, 3e38, np.inf, np.nan, 2**-25, 2**-26, 1e-40], np.float32)
        floats = np.concatenate([finite, ties, above, below, special, -special])
        with np.errstate(over="ignore"):
            expected = floats.astype(np.float16)
        _assert_same_bits(_convert(f"float_to_half_{path}", floats, dace.float16), expected, np.uint16)


if __name__ == "__main__":
    test_float16_cpu_roundtrip_matches_numpy()
    test_float16_cpu_random_roundtrip_matches_numpy()
    test_float16_cpu_pow()
    test_float16_cpu_conversions_match_numpy("NO_NATIVE")
    test_float16_cpu_conversions_match_numpy("FORCE_NATIVE")
