# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Every tile op of the SVE header compiles for every element and condition type, natively or cross."""

import pathlib
import platform
import shutil
import subprocess

import pytest

import dace

COMPILER = shutil.which("g++" if platform.machine() == "aarch64" else "aarch64-linux-gnu-g++")

SOURCE = r"""
#include <dace/types.h>
#include <dace/math.h>
#include <dace/tile_ops/arm_sve.h>
using namespace dace::tileops;

template <typename T, char Op>
void binop(T *o, const T *a, const T *b, const bool *m) {
    tile_binop<T, 8, Op, false, false, false>(o, a, b, m);
    tile_binop<T, 8, Op, true, false, true>(o, a, b, m);
    tile_binop<T, Op, false, true, true>(o, a, b, m, 7);
}

template <typename T, typename C>
void ite(T *o, const C *c, const T *t, const T *e, const bool *m) {
    tile_ite<T, C, 8, false, false, false>(o, c, t, e, m);
    tile_ite<T, C, 8, true, true, true>(o, c, t, e, m);
    tile_ite<T, C, false, true, true>(o, c, t, e, m, 7);
}

template <typename T>
void all(T *o, T *a, const T *b, const T *e, const bool *m, const std::int32_t *i32, const std::int64_t *i64,
         const bool *cb, const std::int8_t *c8, const std::uint8_t *cu8, const std::int32_t *c32,
         const std::int64_t *c64, const double *cd, const float *cf) {
    binop<T, '+'>(o, a, b, m);
    binop<T, '-'>(o, a, b, m);
    binop<T, '*'>(o, a, b, m);
    binop<T, '/'>(o, a, b, m);
    binop<T, 'm'>(o, a, b, m);
    binop<T, 'M'>(o, a, b, m);
    binop<T, '<'>(o, a, b, m);
    binop<T, 'l'>(o, a, b, m);
    binop<T, '>'>(o, a, b, m);
    binop<T, 'g'>(o, a, b, m);
    binop<T, '='>(o, a, b, m);
    binop<T, '!'>(o, a, b, m);
    binop<T, '&'>(o, a, b, m);
    binop<T, '|'>(o, a, b, m);
    ite<T, bool>(o, cb, b, e, m);
    ite<T, std::int8_t>(o, c8, b, e, m);
    ite<T, std::uint8_t>(o, cu8, b, e, m);
    ite<T, std::int32_t>(o, c32, b, e, m);
    ite<T, std::int64_t>(o, c64, b, e, m);
    ite<T, float>(o, cf, b, e, m);
    ite<T, double>(o, cd, b, e, m);
    tile_cvt<T, std::int64_t, 8, false, false>(o, i64, m);
    tile_cvt<T, std::int32_t, 8, false, true>(o, i32, m);
    tile_cvt<T, bool, 8, true, true>(o, cb, m);
    tile_cvt<T, float, 8, false, false>(o, cf, m);
    tile_fma<T, 8, false, false, false, false>(o, a, b, e, m);
    tile_fma<T, 8, true, true, false, true>(o, a, b, e, m);
    tile_load<T, 8, false>(o, b, m);
    tile_load<T, 8, true>(o, b, m, 3);
    tile_load<T, true>(o, b, m, 7, 3);
    tile_store<T, 8, false>(o, b, m);
    tile_store<T, 8, true>(o, b, m, 3);
    tile_store<T, true>(o, b, m, 7, 3);
    tile_gather<T, std::int32_t, 8, false>(o, b, i32, m);
    tile_gather<T, std::int64_t, 8, true>(o, b, i64, m);
    tile_gather<T, std::int64_t, true>(o, b, i64, m, 7);
    tile_unop<T, 8, '!', false, true>(o, a, m);
    o[0] = tile_reduce<T, 8, 'M'>(a);
}

#define INSTANTIATE(T)                                                                                      \
    template void all<T>(T *, T *, const T *, const T *, const bool *, const std::int32_t *,                \
                         const std::int64_t *, const bool *, const std::int8_t *, const std::uint8_t *,     \
                         const std::int32_t *, const std::int64_t *, const double *, const float *);
INSTANTIATE(float)
INSTANTIATE(double)
INSTANTIATE(std::int32_t)
INSTANTIATE(std::int64_t)
INSTANTIATE(bool)
INSTANTIATE(std::int8_t)
INSTANTIATE(std::uint8_t)
INSTANTIATE(std::int16_t)
INSTANTIATE(std::uint16_t)
INSTANTIATE(std::uint32_t)
INSTANTIATE(std::uint64_t)
INSTANTIATE(long long)
INSTANTIATE(dace::float16)

void masks(bool *o) { tile_mask_gen<std::int64_t, 8>(o, 0, 5); }
"""


@pytest.mark.skipif(COMPILER is None, reason="no aarch64 C++ compiler")
def test_the_sve_tile_ops_compile_for_every_type(tmp_path: pathlib.Path):
    source = tmp_path / "tile_ops.cpp"
    source.write_text(SOURCE)
    include = pathlib.Path(dace.__file__).parent / "runtime" / "include"
    command = [COMPILER, "-std=c++20", "-march=armv8.2-a+sve", "-fsyntax-only", f"-I{include}", str(source)]

    result = subprocess.run(command, capture_output=True, text=True, check=False)

    assert result.returncode == 0, result.stderr[:4000]
