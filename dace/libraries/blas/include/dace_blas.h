// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <omp.h>

#include <complex>  // std::complex<float>, std::complex<double>
#include <cstdint>

namespace dace {

    namespace blas {

        class BlasConstants {
        public:
            static BlasConstants &Get() {
                static BlasConstants singleton;
                return singleton;
            }

            const void *Complex64Zero() const { return &complex64_zero_; }
            const void *Complex128Zero() const { return &complex128_zero_; }
            const void *Complex64Pone() const { return &complex64_pone_; }
            const void *Complex128Pone() const { return &complex128_pone_; }

        private:
            BlasConstants() = default;

            const std::complex<float> complex64_zero_{0.0f, 0.0f};
            const std::complex<double> complex128_zero_{0.0, 0.0};
            const std::complex<float> complex64_pone_{1.0f, 0.0f};
            const std::complex<double> complex128_pone_{1.0, 0.0};
        };

    }  // namespace blas

}  // namespace dace

// The tile grid ``pr`` x ``pc`` an ``m`` x ``n`` GEMM result splits into over the OpenMP team, each side at least
// ``min_tile`` (``ExpandGemmOpenBLAS.team_call``, which MKL's GEMM shares): one tile inside a parallel region.
// CPF carries the same function as C (``cpf_lowering.OPENBLAS_THREADS_DEFINITION``).
inline void dace_blas_team_grid(int64_t m, int64_t n, int64_t min_tile, int64_t *pr, int64_t *pc) {
    int64_t team = omp_in_parallel() ? 1 : omp_get_max_threads();
    int64_t r = 1, c = team;
    while (c % 2 == 0 && m * c > n * r) {
        r *= 2;
        c /= 2;
    }
    if (r > m / min_tile)
        r = m / min_tile > 0 ? m / min_tile : 1;
    if (c > n / min_tile)
        c = n / min_tile > 0 ? n / min_tile : 1;
    *pr = r;
    *pc = c;
}
