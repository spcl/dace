// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Header-only prefix-scan routines for the DaCe Scan library node's parallel CPU
// expansion (+, *, min, max; inclusive and exclusive, plus a seeded inclusive form).
// Floating-point association is block-wise and NOT reproducible across thread
// counts; use the sequential expansion instead when reproducibility matters.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>

#include "types.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__has_include)
#if __has_include(<unistd.h>)
#include <unistd.h>
#endif
#endif

// Assumes a non-nested context (not checked at runtime); calling from inside an
// existing omp parallel region still gives correct values, just no speedup.

namespace dace {
    namespace scan {

        namespace detail {

#ifdef _OPENMP
// OpenMP has no built-in reduction for a class type; complex needs a user-defined one
// (declared here, not reused from reduction.h, since a UDR is found by unqualified
// lookup from the point of use). Only + and *; see is_ordered below for min/max.
#pragma omp declare reduction(+ : complex64 : omp_out += omp_in) initializer(omp_priv = complex64(0))
#pragma omp declare reduction(+ : complex128 : omp_out += omp_in) initializer(omp_priv = complex128(0))
#pragma omp declare reduction(* : complex64 : omp_out *= omp_in) initializer(omp_priv = complex64(1))
#pragma omp declare reduction(* : complex128 : omp_out *= omp_in) initializer(omp_priv = complex128(1))
#endif

            // Largest team the blocked scan will ask for; bounds the stack array of block totals.
            constexpr int MAX_TEAM = 256;

            // One thread's block total, padded to a cache line.
            template <typename T>
            struct alignas(64) TeamSlot {
                T v;
            };

// Whether the block rescan uses `omp simd reduction(inscan)`. Measured on an inclusive sum of 64M doubles: on
// x86-64 (AVX2) it is up to 1.3x faster than the scalar loop on one thread and equal on four; on aarch64
// (Neoverse V2, gcc 14) it is 1.1-1.25x slower at every thread count. Override with -DDACE_SCAN_SIMD_RESCAN=0/1.
#ifndef DACE_SCAN_SIMD_RESCAN
#if defined(__x86_64__) || defined(_M_X64)
#define DACE_SCAN_SIMD_RESCAN 1
#else
#define DACE_SCAN_SIMD_RESCAN 0
#endif
#endif

            // Fallback tile size when the cache hierarchy cannot be queried.
            constexpr long TILE_BYTES = 1L << 19;

            // One cache level's size in bytes, or 0 if unknown. Queried once and cached.
            inline long cache_bytes(int level) {
#if defined(_SC_LEVEL2_CACHE_SIZE) && defined(_SC_LEVEL1_DCACHE_SIZE) && defined(_SC_LEVEL3_CACHE_SIZE)
                static const long sizes[3] = {sysconf(_SC_LEVEL1_DCACHE_SIZE), sysconf(_SC_LEVEL2_CACHE_SIZE),
                                              sysconf(_SC_LEVEL3_CACHE_SIZE)};
                const long v = (level >= 1 && level <= 3) ? sizes[level - 1] : 0;
                return v > 0 ? v : 0;
#else
                (void)level;
                return 0;
#endif
            }

            // Bytes per thread per tile: half of this machine's L2 (clamped to [64 KB, 1 MB]), so the scan pass
            // re-reads a block that is still in cache after the reduce pass read it. Half of L2 beat L2/8 by 1.1-1.4x
            // on Neoverse V2 at 8-36 threads (fewer tiles, fewer barriers) and matched it at 72.
            inline long tile_bytes() {
                const long l2 = cache_bytes(2);
                if (l2 <= 0)
                    return TILE_BYTES;
                const long derived = l2 / 2;
                if (derived < (1L << 16))
                    return 1L << 16;
                if (derived > (1L << 20))
                    return 1L << 20;
                return derived;
            }

            // Elements one thread takes per tile. A one-thread team takes the whole range in a single
            // tile, since there are no block totals to exchange.
            inline long block_span(long n, long team, long elem_bytes) {
                if (team <= 1)
                    return n;
                const long budget = tile_bytes();
                const long cap = (elem_bytes > 0 && budget / elem_bytes > 0) ? budget / elem_bytes : 1;
                const long even = (n + team - 1) / team;
                return (cap < even) ? cap : even;
            }

            /// Team the blocked scan asks for, clamped to the block-total array.
            inline int team_size() {
#ifdef _OPENMP
                const int m = omp_get_max_threads();
                return (m < MAX_TEAM) ? m : MAX_TEAM;
#else
                return 1;
#endif
            }

            // Size of, and this thread's rank in, the enclosing region; compiles to 1 / 0 without OpenMP.
            inline long team_count() {
#ifdef _OPENMP
                return static_cast<long>(omp_get_num_threads());
#else
                return 1;
#endif
            }

            inline long team_rank() {
#ifdef _OPENMP
                return static_cast<long>(omp_get_thread_num());
#else
                return 0;
#endif
            }

            // Complex has no ordering: min/max are refused by name here, not by a missing operator<.
            template <typename T>
            struct is_ordered : std::integral_constant<bool, !std::is_same<T, complex64>::value &&
                                                                 !std::is_same<T, complex128>::value> {};

            // The min/max neutral elements, matching OpenMP's reduction(min:)/reduction(max:) init.
            template <typename T>
            constexpr T min_identity() {
                static_assert(is_ordered<T>::value,
                              "dace::scan: min/max needs an ordered element type; "
                              "complex64 / complex128 have none -- only sum and product are defined for them.");
                return std::numeric_limits<T>::has_infinity ? std::numeric_limits<T>::infinity()
                                                            : std::numeric_limits<T>::max();
            }

            template <typename T>
            constexpr T max_identity() {
                static_assert(is_ordered<T>::value,
                              "dace::scan: min/max needs an ordered element type; "
                              "complex64 / complex128 have none -- only sum and product are defined for them.");
                // T(...), not a bare -infinity(): keeps both ternary arms the same type.
                return std::numeric_limits<T>::has_infinity ? T(-std::numeric_limits<T>::infinity())
                                                            : std::numeric_limits<T>::lowest();
            }

            // Per-block passes: one function per op, since an OpenMP reduction identifier is not a
            // template parameter. `A` is named explicitly (not deduced from `It`) because a widening
            // scan folds a block into a value the input type cannot hold.
            template <typename A, typename It>
            inline A fold_sum(It f, long lo, long hi) {
                A s = 0;
#pragma omp simd reduction(+ : s)
                for (long i = lo; i < hi; ++i)
                    s = s + f[i];
                return s;
            }

            template <typename A, typename It>
            inline A fold_product(It f, long lo, long hi) {
                A s = 1;
#pragma omp simd reduction(* : s)
                for (long i = lo; i < hi; ++i)
                    s = s * f[i];
                return s;
            }

            template <typename A, typename It>
            inline A fold_min(It f, long lo, long hi) {
                A s = min_identity<A>();
#pragma omp simd reduction(min : s)
                for (long i = lo; i < hi; ++i)
                    s = std::min<A>(s, static_cast<A>(f[i]));
                return s;
            }

            template <typename A, typename It>
            inline A fold_max(It f, long lo, long hi) {
                A s = max_identity<A>();
#pragma omp simd reduction(max : s)
                for (long i = lo; i < hi; ++i)
                    s = std::max<A>(s, static_cast<A>(f[i]));
                return s;
            }

            template <typename It, typename OutIt, typename T>
            inline void scan_incl_sum(It f, OutIt o, long lo, long hi, T seed) {
                T acc = seed;
#if DACE_SCAN_SIMD_RESCAN
#pragma omp simd reduction(inscan, + : acc)
#endif
                for (long i = lo; i < hi; ++i) {
                    acc = acc + f[i];
#if DACE_SCAN_SIMD_RESCAN
#pragma omp scan inclusive(acc)
#endif
                    o[i] = acc;
                }
            }

            template <typename It, typename OutIt, typename T>
            inline void scan_incl_product(It f, OutIt o, long lo, long hi, T seed) {
                T acc = seed;
#if DACE_SCAN_SIMD_RESCAN
#pragma omp simd reduction(inscan, * : acc)
#endif
                for (long i = lo; i < hi; ++i) {
                    acc = acc * f[i];
#if DACE_SCAN_SIMD_RESCAN
#pragma omp scan inclusive(acc)
#endif
                    o[i] = acc;
                }
            }

            template <typename It, typename OutIt, typename T>
            inline void scan_incl_min(It f, OutIt o, long lo, long hi, T seed) {
                T acc = seed;
#if DACE_SCAN_SIMD_RESCAN
#pragma omp simd reduction(inscan, min : acc)
#endif
                for (long i = lo; i < hi; ++i) {
                    acc = std::min<T>(acc, f[i]);
#if DACE_SCAN_SIMD_RESCAN
#pragma omp scan inclusive(acc)
#endif
                    o[i] = acc;
                }
            }

            template <typename It, typename OutIt, typename T>
            inline void scan_incl_max(It f, OutIt o, long lo, long hi, T seed) {
                T acc = seed;
#if DACE_SCAN_SIMD_RESCAN
#pragma omp simd reduction(inscan, max : acc)
#endif
                for (long i = lo; i < hi; ++i) {
                    acc = std::max<T>(acc, f[i]);
#if DACE_SCAN_SIMD_RESCAN
#pragma omp scan inclusive(acc)
#endif
                    o[i] = acc;
                }
            }

            template <typename It, typename OutIt, typename T>
            inline void scan_excl_sum(It f, OutIt o, long lo, long hi, T seed) {
                T acc = seed;
#if DACE_SCAN_SIMD_RESCAN
#pragma omp simd reduction(inscan, + : acc)
#endif
                for (long i = lo; i < hi; ++i) {
                    o[i] = acc;
#if DACE_SCAN_SIMD_RESCAN
#pragma omp scan exclusive(acc)
#endif
                    acc = acc + f[i];
                }
            }

            template <typename It, typename OutIt, typename T>
            inline void scan_excl_product(It f, OutIt o, long lo, long hi, T seed) {
                T acc = seed;
#if DACE_SCAN_SIMD_RESCAN
#pragma omp simd reduction(inscan, * : acc)
#endif
                for (long i = lo; i < hi; ++i) {
                    o[i] = acc;
#if DACE_SCAN_SIMD_RESCAN
#pragma omp scan exclusive(acc)
#endif
                    acc = acc * f[i];
                }
            }

            template <typename It, typename OutIt, typename T>
            inline void scan_excl_min(It f, OutIt o, long lo, long hi, T seed) {
                T acc = seed;
#if DACE_SCAN_SIMD_RESCAN
#pragma omp simd reduction(inscan, min : acc)
#endif
                for (long i = lo; i < hi; ++i) {
                    o[i] = acc;
#if DACE_SCAN_SIMD_RESCAN
#pragma omp scan exclusive(acc)
#endif
                    acc = std::min<T>(acc, f[i]);
                }
            }

            template <typename It, typename OutIt, typename T>
            inline void scan_excl_max(It f, OutIt o, long lo, long hi, T seed) {
                T acc = seed;
#if DACE_SCAN_SIMD_RESCAN
#pragma omp simd reduction(inscan, max : acc)
#endif
                for (long i = lo; i < hi; ++i) {
                    o[i] = acc;
#if DACE_SCAN_SIMD_RESCAN
#pragma omp scan exclusive(acc)
#endif
                    acc = std::max<T>(acc, f[i]);
                }
            }

            // Three-phase blocked scan over one parallel region. `reduce(lo, hi)` folds a block,
            // `scan(lo, hi, off)` writes out[lo:hi] seeded with off, `combine` folds two block totals.
            template <typename T, typename Reduce, typename Scan, typename Combine>
            inline void blocked_scan(long n, long elem_bytes, T seed, Reduce reduce, Scan scan, Combine combine) {
                if (n <= 0)
                    return;
#ifdef _OPENMP
                const int want = team_size();
                // No size test here: a scan too small for a team is expanded to the sequential shape
                // instead, before it ever reaches this function.
                if (want > 1) {
                    // Two banks of totals, alternating by tile: a thread writing tile k+1's total cannot overwrite a
                    // total another thread still reads for tile k, so one barrier per tile suffices.
                    TeamSlot<T> totals[2][MAX_TEAM];
#pragma omp parallel num_threads(want)
                    {
                        const long team = static_cast<long>(omp_get_num_threads());
                        const long me = static_cast<long>(omp_get_thread_num());
                        const long per = block_span(n, team, elem_bytes);
                        const long tile = per * team;
                        T carry = seed;
                        int bank = 0;
                        for (long base = 0; base < n; base += tile, bank ^= 1) {
                            const long end = (base + tile < n) ? base + tile : n;
                            const long lo = (base + me * per < end) ? base + me * per : end;
                            const long hi = (lo + per < end) ? lo + per : end;
                            if (team > 1) {
                                totals[bank][me].v = reduce(lo, hi);
#pragma omp barrier
                                T off = carry, all = carry;
                                for (long q = 0; q < team; ++q) {
                                    if (q == me)
                                        off = all;
                                    all = combine(all, totals[bank][q].v);
                                }
                                scan(lo, hi, off);
                                carry = all;
                            } else {
                                scan(lo, hi, carry);
                            }
                        }
                    }
                    return;
                }
#endif
                scan(0, n, seed);
            }

            // The affine map x -> a*x + b: the carry of a first-order linear recurrence. A plain scan
            // carries a value; this carries a function, which is what makes out[k] = c[k]*out[k-1] + d[k]
            // block at all -- composition is associative, so the three-phase shape above still applies.
            template <typename E>
            struct affine_map {
                E a;
                E b;
            };

            // Compose two affine maps: y applied after x.
            template <typename E>
            inline affine_map<E> affine_compose(const affine_map<E> &x, const affine_map<E> &y) {
                return affine_map<E>{y.a * x.a, y.a * x.b + y.b};
            }

            // Fold one block's coefficients and deltas into a single affine map. The seed carries a == 0,
            // so the running product m.a never spans more than one block and cannot overflow.
            template <typename E, typename CIt, typename DIt>
            inline affine_map<E> fold_affine(CIt c, DIt d, long lo, long hi) {
                affine_map<E> m{static_cast<E>(1), static_cast<E>(0)};
                for (long k = lo; k < hi; ++k) {
                    const E ck = static_cast<E>(c[k]);
                    m.b = ck * m.b + static_cast<E>(d[k]);
                    m.a = ck * m.a;
                }
                return m;
            }

            // Write out[lo:hi] for the recurrence entered with the composed map off. No simd inscan here,
            // unlike the four scalar ops: each element's coefficient is only known at that element, so the
            // chain is a genuine dependent multiply-add; the parallelism is the blocking alone.
            template <typename E, typename CIt, typename DIt, typename OutIt>
            inline void scan_incl_affine(CIt c, DIt d, OutIt o, long lo, long hi, affine_map<E> off) {
                E acc = off.b;
                for (long k = lo; k < hi; ++k) {
                    acc = static_cast<E>(c[k]) * acc + static_cast<E>(d[k]);
                    o[k] = acc;
                }
            }

            // The operators above by ReductionType: a block's fold, its rescan and the combine of two values.
            template <ReductionType OP, typename A, typename It>
            inline A fold_block(It f, long lo, long hi) {
                if constexpr (OP == ReductionType::Sum)
                    return fold_sum<A>(f, lo, hi);
                else if constexpr (OP == ReductionType::Product)
                    return fold_product<A>(f, lo, hi);
                else if constexpr (OP == ReductionType::Min)
                    return fold_min<A>(f, lo, hi);
                else
                    return fold_max<A>(f, lo, hi);
            }

            template <ReductionType OP, bool EXCLUSIVE, typename It, typename OutIt, typename T>
            inline void scan_block(It f, OutIt o, long lo, long hi, T seed) {
                if constexpr (OP == ReductionType::Sum)
                    EXCLUSIVE ? scan_excl_sum(f, o, lo, hi, seed) : scan_incl_sum(f, o, lo, hi, seed);
                else if constexpr (OP == ReductionType::Product)
                    EXCLUSIVE ? scan_excl_product(f, o, lo, hi, seed) : scan_incl_product(f, o, lo, hi, seed);
                else if constexpr (OP == ReductionType::Min)
                    EXCLUSIVE ? scan_excl_min(f, o, lo, hi, seed) : scan_incl_min(f, o, lo, hi, seed);
                else
                    EXCLUSIVE ? scan_excl_max(f, o, lo, hi, seed) : scan_incl_max(f, o, lo, hi, seed);
            }

            template <ReductionType OP, typename T>
            inline T combine(const T &a, const T &b) {
                if constexpr (OP == ReductionType::Sum)
                    return a + b;
                else if constexpr (OP == ReductionType::Product)
                    return a * b;
                else if constexpr (OP == ReductionType::Min)
                    return std::min<T>(a, b);
                else
                    return std::max<T>(a, b);
            }

            // One value per scan chain.
            template <typename T, long K>
            struct chain_values {
                T v[K];
            };

        }  // namespace detail

        // INCLUSIVE
        // The seeded overload is ``out[k] = seed OP in[0] OP ... OP in[k]``; the plain one
        // seeds with the op's identity, which for min/max is the neutral element rather
        // than ``in[0]`` (same result, and it keeps an empty range from reading ``in``).

        template <typename It, typename OutIt, typename T>
        inline void inclusive_sum(It first, It last, OutIt out_first, T seed) {
            using E = typename std::iterator_traits<OutIt>::value_type;
            detail::blocked_scan<E>(
                static_cast<long>(last - first), static_cast<long>(sizeof(E)), static_cast<E>(seed),
                [first](long lo, long hi) { return detail::fold_sum<E>(first, lo, hi); },
                [first, out_first](long lo, long hi, E off) { detail::scan_incl_sum(first, out_first, lo, hi, off); },
                [](E a, E b) { return a + b; });
        }

        template <typename It, typename OutIt>
        inline void inclusive_sum(It first, It last, OutIt out_first) {
            inclusive_sum(first, last, out_first, typename std::iterator_traits<OutIt>::value_type(0));
        }

        template <typename It, typename OutIt, typename T>
        inline void inclusive_product(It first, It last, OutIt out_first, T seed) {
            using E = typename std::iterator_traits<OutIt>::value_type;
            detail::blocked_scan<E>(
                static_cast<long>(last - first), static_cast<long>(sizeof(E)), static_cast<E>(seed),
                [first](long lo, long hi) { return detail::fold_product<E>(first, lo, hi); },
                [first, out_first](long lo, long hi, E off) {
                    detail::scan_incl_product(first, out_first, lo, hi, off);
                },
                [](E a, E b) { return a * b; });
        }

        template <typename It, typename OutIt>
        inline void inclusive_product(It first, It last, OutIt out_first) {
            inclusive_product(first, last, out_first, typename std::iterator_traits<OutIt>::value_type(1));
        }

        template <typename It, typename OutIt, typename T>
        inline void inclusive_min(It first, It last, OutIt out_first, T seed) {
            using E = typename std::iterator_traits<OutIt>::value_type;
            detail::blocked_scan<E>(
                static_cast<long>(last - first), static_cast<long>(sizeof(E)), static_cast<E>(seed),
                [first](long lo, long hi) { return detail::fold_min<E>(first, lo, hi); },
                [first, out_first](long lo, long hi, E off) { detail::scan_incl_min(first, out_first, lo, hi, off); },
                [](E a, E b) { return std::min<E>(a, b); });
        }

        template <typename It, typename OutIt>
        inline void inclusive_min(It first, It last, OutIt out_first) {
            inclusive_min(first, last, out_first,
                          detail::min_identity<typename std::iterator_traits<OutIt>::value_type>());
        }

        template <typename It, typename OutIt, typename T>
        inline void inclusive_max(It first, It last, OutIt out_first, T seed) {
            using E = typename std::iterator_traits<OutIt>::value_type;
            detail::blocked_scan<E>(
                static_cast<long>(last - first), static_cast<long>(sizeof(E)), static_cast<E>(seed),
                [first](long lo, long hi) { return detail::fold_max<E>(first, lo, hi); },
                [first, out_first](long lo, long hi, E off) { detail::scan_incl_max(first, out_first, lo, hi, off); },
                [](E a, E b) { return std::max<E>(a, b); });
        }

        template <typename It, typename OutIt>
        inline void inclusive_max(It first, It last, OutIt out_first) {
            inclusive_max(first, last, out_first,
                          detail::max_identity<typename std::iterator_traits<OutIt>::value_type>());
        }

        // EXCLUSIVE
        // out[0] = seed; out[i] = seed OP in[0] OP ... OP in[i-1]

        template <typename It, typename OutIt, typename T>
        inline void exclusive_sum(It first, It last, OutIt out_first, T seed) {
            using E = typename std::iterator_traits<OutIt>::value_type;
            detail::blocked_scan<E>(
                static_cast<long>(last - first), static_cast<long>(sizeof(E)), static_cast<E>(seed),
                [first](long lo, long hi) { return detail::fold_sum<E>(first, lo, hi); },
                [first, out_first](long lo, long hi, E off) { detail::scan_excl_sum(first, out_first, lo, hi, off); },
                [](E a, E b) { return a + b; });
        }

        template <typename It, typename OutIt, typename T>
        inline void exclusive_product(It first, It last, OutIt out_first, T seed) {
            using E = typename std::iterator_traits<OutIt>::value_type;
            detail::blocked_scan<E>(
                static_cast<long>(last - first), static_cast<long>(sizeof(E)), static_cast<E>(seed),
                [first](long lo, long hi) { return detail::fold_product<E>(first, lo, hi); },
                [first, out_first](long lo, long hi, E off) {
                    detail::scan_excl_product(first, out_first, lo, hi, off);
                },
                [](E a, E b) { return a * b; });
        }

        template <typename It, typename OutIt, typename T>
        inline void exclusive_min(It first, It last, OutIt out_first, T seed) {
            using E = typename std::iterator_traits<OutIt>::value_type;
            detail::blocked_scan<E>(
                static_cast<long>(last - first), static_cast<long>(sizeof(E)), static_cast<E>(seed),
                [first](long lo, long hi) { return detail::fold_min<E>(first, lo, hi); },
                [first, out_first](long lo, long hi, E off) { detail::scan_excl_min(first, out_first, lo, hi, off); },
                [](E a, E b) { return std::min<E>(a, b); });
        }

        template <typename It, typename OutIt, typename T>
        inline void exclusive_max(It first, It last, OutIt out_first, T seed) {
            using E = typename std::iterator_traits<OutIt>::value_type;
            detail::blocked_scan<E>(
                static_cast<long>(last - first), static_cast<long>(sizeof(E)), static_cast<E>(seed),
                [first](long lo, long hi) { return detail::fold_max<E>(first, lo, hi); },
                [first, out_first](long lo, long hi, E off) { detail::scan_excl_max(first, out_first, lo, hi, off); },
                [](E a, E b) { return std::max<E>(a, b); });
        }

        // One of the scans of chains(): in and out over the shared range, entered at seed.
        template <typename It, typename OutIt, typename T>
        struct chain {
            It in;
            OutIt out;
            T seed;
        };
        template <typename It, typename OutIt, typename T>
        chain(It, OutIt, T) -> chain<It, OutIt, T>;

        // Independent scans over one index range [0, n) as one blocked scan: one parallel region, each block of the
        // tiles scanned chain by chain. No chain writes what another reads.
        template <ReductionType OP, bool EXCLUSIVE, typename T, typename... It, typename... OutIt>
        inline void chains(long n, const chain<It, OutIt, T> &...c) {
            constexpr long K = static_cast<long>(sizeof...(It));
            using V = detail::chain_values<T, K>;
            detail::blocked_scan<V>(
                n, static_cast<long>(sizeof(V)), V{{c.seed...}},
                [&](long lo, long hi) { return V{{detail::fold_block<OP, T>(c.in, lo, hi)...}}; },
                [&](long lo, long hi, const V &off) {
                    long k = 0;
                    (detail::scan_block<OP, EXCLUSIVE>(c.in, c.out, lo, hi, off.v[k++]), ...);
                },
                [](V a, const V &b) {
                    for (long k = 0; k < K; ++k)
                        a.v[k] = detail::combine<OP, T>(a.v[k], b.v[k]);
                    return a;
                });
        }

        // Strided inclusive: out[i + s] = out[i] OP in[i] for stride s > 0. Each residue class
        // k in [0, s) is an independent inclusive scan; s == 1 matches the contiguous routines
        // above. The buffer is a row-major matrix of n / s rows by s classes, and choose_strided_plan
        // picks which of its axes the team splits: the classes (CLASSES, one region over
        // line-aligned class blocks, each row's block contiguous), the rows (ROWS, a blocked
        // three-phase scan carrying one total per class), or neither (SEQUENTIAL). CLASSES does
        // not move with thread count; ROWS does, as the unit-stride routines above.

        namespace detail {

            // Row-major sweep carrying S accumulators, S a compile-time constant so it unrolls into registers.
            template <long S, typename It, typename OutIt, typename Seed, typename Op>
            inline void strided_scan_unrolled(It first, OutIt out, long n, Seed seed, Op op) {
                using T = typename std::iterator_traits<It>::value_type;
                T acc[S] = {};
                const long head = (S < n) ? S : n;
                for (long k = 0; k < head; ++k) {
                    acc[k] = seed(k, first[k]);
                    out[k] = acc[k];
                }
                long j = S;
                for (; j + S <= n; j += S) {
                    for (long k = 0; k < S; ++k) {
                        acc[k] = op(acc[k], first[j + k]);
                        out[j + k] = acc[k];
                    }
                }
                for (long k = 0; j + k < n; ++k) {
                    acc[k] = op(acc[k], first[j + k]);
                    out[j + k] = acc[k];
                }
            }

            // Wide strides: the carry lives in out itself, s elements back. Restricted to residue
            // classes [k0, k1) so a thread can own a slice of the classes.
            template <typename It, typename OutIt, typename Seed, typename Op>
            inline void strided_scan_block(It first, OutIt out, long n, long s, long k0, long k1, Seed seed, Op op) {
                if (k0 >= k1)
                    return;
                const long head = (k1 < n) ? k1 : n;
                for (long j = k0; j < head; ++j)
                    out[j] = seed(j, first[j]);
                for (long base = s; base < n; base += s) {
                    const long hi = (base + k1 < n) ? base + k1 : n;
                    for (long j = base + k0; j < hi; ++j)
                        out[j] = op(out[j - s], first[j]);
                }
            }

            // Residue classes per cache line: a thread block must be a multiple of this or two
            // threads write the same line on every row.
            template <typename T>
            constexpr long classes_per_line() {
                return (64 / static_cast<long>(sizeof(T))) > 1 ? (64 / static_cast<long>(sizeof(T))) : 1;
            }

            // Below this element count the fork costs more than the team saves.
            constexpr long PARALLEL_MIN_ELEMENTS = 1L << 16;

            // Minimum bytes of contiguous classes per thread per row for CLASSES.
            constexpr long CLASS_BLOCK_MIN_BYTES = 256;

            // Minimum full rows per thread for ROWS.
            constexpr long ROWS_MIN_PER_THREAD = 2;

            enum class strided_plan { SEQUENTIAL, CLASSES, ROWS };

            struct strided_choice {
                strided_plan plan;
                long team;
            };

            /// The axis a team of up to ``threads`` splits for a strided scan of ``n`` elements of ``elem_bytes`` at
            /// stride
            /// ``s``, and the team: a unit is CLASS_BLOCK_MIN_BYTES of each row (CLASSES) or ROWS_MIN_PER_THREAD rows
            /// (ROWS). The classes when they fill the team, else the rows when they do, else the axis with more units
            /// on a team of that many. A SMALL extent (below 64) is never split while the other axis has more units.
            inline strided_choice choose_strided_plan(long n, long s, long elem_bytes, long threads) {
                if (threads <= 1 || n < PARALLEL_MIN_ELEMENTS || s <= 1)
                    return {strided_plan::SEQUENTIAL, 1};
                const long classes = s * elem_bytes / CLASS_BLOCK_MIN_BYTES;
                const long rows = n / s / ROWS_MIN_PER_THREAD;
                if (classes >= threads)
                    return {strided_plan::CLASSES, threads};
                if (rows >= threads)
                    return {strided_plan::ROWS, threads};
                if (classes < 2 && rows < 2)
                    return {strided_plan::SEQUENTIAL, 1};
                return classes >= rows ? strided_choice{strided_plan::CLASSES, classes}
                                       : strided_choice{strided_plan::ROWS, rows};
            }

            template <typename It, typename OutIt, typename Seed, typename Op>
            inline void strided_scan_sequential(It first, OutIt out, long n, long s, Seed seed, Op op) {
                switch (s) {
                    case 1:
                        strided_scan_unrolled<1>(first, out, n, seed, op);
                        return;
                    case 2:
                        strided_scan_unrolled<2>(first, out, n, seed, op);
                        return;
                    case 3:
                        strided_scan_unrolled<3>(first, out, n, seed, op);
                        return;
                    case 4:
                        strided_scan_unrolled<4>(first, out, n, seed, op);
                        return;
                    case 5:
                        strided_scan_unrolled<5>(first, out, n, seed, op);
                        return;
                    case 6:
                        strided_scan_unrolled<6>(first, out, n, seed, op);
                        return;
                    case 7:
                        strided_scan_unrolled<7>(first, out, n, seed, op);
                        return;
                    case 8:
                        strided_scan_unrolled<8>(first, out, n, seed, op);
                        return;
                    default:
                        strided_scan_block(first, out, n, s, 0, s, seed, op);
                        return;
                }
            }

#ifdef _OPENMP
            // CLASSES: thread t owns a line-aligned block of classes and sweeps every row of it.
            template <typename It, typename OutIt, typename Seed, typename Op>
            inline void strided_scan_classes(It first, OutIt out, long n, long s, Seed seed, Op op, long threads) {
                using T = typename std::iterator_traits<It>::value_type;
                constexpr long line = classes_per_line<T>();
#pragma omp parallel num_threads(static_cast<int>(threads))
                {
                    const long team = static_cast<long>(omp_get_num_threads());
                    const long mine = static_cast<long>(omp_get_thread_num());
                    const long lines = (s + line - 1) / line;
                    const long per = ((lines + team - 1) / team) * line;
                    const long k0 = (mine * per < s) ? mine * per : s;
                    const long k1 = (k0 + per < s) ? k0 + per : s;
                    strided_scan_block(first, out, n, s, k0, k1, seed, op);
                }
            }

            // ROWS block passes over rows [lo, hi): the per-class fold into ``total``, and the scan entered with
            // ``off``. S > 0 is the stride at compile time, carried in registers.
            template <long S, typename It, typename T, typename Op>
            inline void rows_fold(It first, long lo, long hi, long s, T *total, T identity, Op op) {
                if constexpr (S > 0) {
                    T acc[S];
                    for (long k = 0; k < S; ++k)
                        acc[k] = identity;
                    for (long r = lo; r < hi; ++r)
                        for (long k = 0; k < S; ++k)
                            acc[k] = op(acc[k], first[r * S + k]);
                    for (long k = 0; k < S; ++k)
                        total[k] = acc[k];
                } else {
                    for (long k = 0; k < s; ++k)
                        total[k] = identity;
                    for (long r = lo; r < hi; ++r) {
#pragma omp simd
                        for (long k = 0; k < s; ++k)
                            total[k] = op(total[k], first[r * s + k]);
                    }
                }
            }

            template <long S, typename It, typename OutIt, typename T, typename Op>
            inline void rows_scan(It first, OutIt out, long lo, long hi, long s, T *off, Op op) {
                if constexpr (S > 0) {
                    T acc[S];
                    for (long k = 0; k < S; ++k)
                        acc[k] = off[k];
                    for (long r = lo; r < hi; ++r)
                        for (long k = 0; k < S; ++k) {
                            acc[k] = op(acc[k], first[r * S + k]);
                            out[r * S + k] = acc[k];
                        }
                } else {
                    for (long r = lo; r < hi; ++r) {
#pragma omp simd
                        for (long k = 0; k < s; ++k) {
                            off[k] = op(off[k], first[r * s + k]);
                            out[r * s + k] = off[k];
                        }
                    }
                }
            }

            // ROWS: the full rows are cut into per-thread row blocks, tiled so a block is still in L2 when it is
            // rescanned; each block folds to one total per class, a prefix over the team's totals seeds every
            // block, and the ragged last row runs after the region. ``identity`` is OP's neutral element.
            template <long S, typename It, typename OutIt, typename T, typename Init, typename Seed, typename Op>
            inline void strided_scan_rows_of(It first, OutIt out, long n, long stride, T identity, Init init, Seed seed,
                                             Op op, long threads) {
                constexpr long line = classes_per_line<T>();
                // S > 0 fixes the stride at compile time, so the per-row class loops unroll into registers.
                const long s = S > 0 ? S : stride;
                const long rows = n / s;
                const long pitch = ((s + line - 1) / line) * line;
                // Per thread: its block totals, then its private carry and offset.
                std::unique_ptr<T[]> slots(new T[3 * pitch * threads]);
#pragma omp parallel num_threads(static_cast<int>(threads))
                {
                    const long team = static_cast<long>(omp_get_num_threads());
                    const long me = static_cast<long>(omp_get_thread_num());
                    T *totals = slots.get();
                    T *carry = slots.get() + (threads + 2 * me) * pitch;
                    T *off = carry + pitch;
                    const long per = block_span(rows, team, s * static_cast<long>(sizeof(T)));
                    const long tile = per * team;
                    for (long k = 0; k < s; ++k)
                        carry[k] = init(k);
                    for (long base = 0; base < rows; base += tile) {
                        const long end = (base + tile < rows) ? base + tile : rows;
                        const long lo = (base + me * per < end) ? base + me * per : end;
                        const long hi = (lo + per < end) ? lo + per : end;
                        rows_fold<S>(first, lo, hi, s, totals + me * pitch, identity, op);
#pragma omp barrier
                        for (long k = 0; k < s; ++k)
                            off[k] = carry[k];
                        for (long q = 0; q < team; ++q) {
                            const T *theirs = totals + q * pitch;
                            if (q == me)
                                for (long k = 0; k < s; ++k)
                                    off[k] = carry[k];
                            for (long k = 0; k < s; ++k)
                                carry[k] = op(carry[k], theirs[k]);
                        }
                        rows_scan<S>(first, out, lo, hi, s, off, op);
#pragma omp barrier
                    }
                }
                for (long j = rows * s; j < n; ++j)
                    out[j] = (j < s) ? seed(j, first[j]) : op(out[j - s], first[j]);
            }

            template <typename It, typename OutIt, typename T, typename Init, typename Seed, typename Op>
            inline void strided_scan_rows(It first, OutIt out, long n, long s, T identity, Init init, Seed seed, Op op,
                                          long threads) {
                switch (s) {
                    case 2:
                        return strided_scan_rows_of<2>(first, out, n, s, identity, init, seed, op, threads);
                    case 3:
                        return strided_scan_rows_of<3>(first, out, n, s, identity, init, seed, op, threads);
                    case 4:
                        return strided_scan_rows_of<4>(first, out, n, s, identity, init, seed, op, threads);
                    case 5:
                        return strided_scan_rows_of<5>(first, out, n, s, identity, init, seed, op, threads);
                    case 6:
                        return strided_scan_rows_of<6>(first, out, n, s, identity, init, seed, op, threads);
                    case 7:
                        return strided_scan_rows_of<7>(first, out, n, s, identity, init, seed, op, threads);
                    case 8:
                        return strided_scan_rows_of<8>(first, out, n, s, identity, init, seed, op, threads);
                    default:
                        return strided_scan_rows_of<0>(first, out, n, s, identity, init, seed, op, threads);
                }
            }
#endif

            // seed(k, x) opens residue class k at its first element x, init(k) is the value it enters with (seed(k, x)
            // == op(init(k), x)), and op extends it.
            template <typename It, typename OutIt, typename T, typename Init, typename Seed, typename Op>
            inline void strided_scan(It first, OutIt out, long n, long s, T identity, Init init, Seed seed, Op op) {
                if (s <= 0)
                    std::abort();
#ifdef _OPENMP
                const long threads = static_cast<long>(team_size());
                const strided_choice choice = choose_strided_plan(n, s, static_cast<long>(sizeof(T)), threads);
                switch (choice.plan) {
                    case strided_plan::CLASSES:
                        strided_scan_classes(first, out, n, s, seed, op, choice.team);
                        return;
                    case strided_plan::ROWS:
                        strided_scan_rows(first, out, n, s, identity, init, seed, op, choice.team);
                        return;
                    case strided_plan::SEQUENTIAL:
                        break;
                }
#else
                (void)identity;
                (void)init;
#endif
                strided_scan_sequential(first, out, n, s, seed, op);
            }

        }  // namespace detail

        template <typename It, typename OutIt>
        inline void strided_inclusive_sum(It first, OutIt out, long n, long s) {
            using T = typename std::iterator_traits<It>::value_type;
            if (s == 1 && n >= detail::PARALLEL_MIN_ELEMENTS)
                return inclusive_sum(first, first + n, out);
            const T identity = T(0);
            detail::strided_scan(
                first, out, n, s, identity, [identity](long) { return identity; },
                [](long, const T &x) { return T(0) + x; }, [](const T &a, const T &b) { return a + b; });
        }

        // Class k enters at seeds[k]: out[k] = seeds[k] OP in[k].
        template <typename It, typename OutIt, typename SIt>
        inline void strided_inclusive_sum(It first, OutIt out, long n, long s, SIt seeds) {
            using T = typename std::iterator_traits<It>::value_type;
            if (s == 1 && n >= detail::PARALLEL_MIN_ELEMENTS)
                return inclusive_sum(first, first + n, out, static_cast<T>(seeds[0]));
            const auto op = [](const T &a, const T &b) { return a + b; };
            detail::strided_scan(
                first, out, n, s, T(0), [seeds](long k) { return static_cast<T>(seeds[k]); },
                [seeds, op](long k, const T &x) { return op(static_cast<T>(seeds[k]), x); }, op);
        }

        template <typename It, typename OutIt>
        inline void strided_inclusive_product(It first, OutIt out, long n, long s) {
            using T = typename std::iterator_traits<It>::value_type;
            if (s == 1 && n >= detail::PARALLEL_MIN_ELEMENTS)
                return inclusive_product(first, first + n, out);
            const T identity = T(1);
            detail::strided_scan(
                first, out, n, s, identity, [identity](long) { return identity; },
                [](long, const T &x) { return T(1) * x; }, [](const T &a, const T &b) { return a * b; });
        }

        // Class k enters at seeds[k]: out[k] = seeds[k] OP in[k].
        template <typename It, typename OutIt, typename SIt>
        inline void strided_inclusive_product(It first, OutIt out, long n, long s, SIt seeds) {
            using T = typename std::iterator_traits<It>::value_type;
            if (s == 1 && n >= detail::PARALLEL_MIN_ELEMENTS)
                return inclusive_product(first, first + n, out, static_cast<T>(seeds[0]));
            const auto op = [](const T &a, const T &b) { return a * b; };
            detail::strided_scan(
                first, out, n, s, T(1), [seeds](long k) { return static_cast<T>(seeds[k]); },
                [seeds, op](long k, const T &x) { return op(static_cast<T>(seeds[k]), x); }, op);
        }

        template <typename It, typename OutIt>
        inline void strided_inclusive_min(It first, OutIt out, long n, long s) {
            using T = typename std::iterator_traits<It>::value_type;
            if (s == 1 && n >= detail::PARALLEL_MIN_ELEMENTS)
                return inclusive_min(first, first + n, out);
            const T identity = detail::min_identity<T>();
            detail::strided_scan(
                first, out, n, s, identity, [identity](long) { return identity; }, [](long, const T &x) { return x; },
                [](const T &a, const T &b) { return std::min<T>(a, b); });
        }

        // Class k enters at seeds[k]: out[k] = seeds[k] OP in[k].
        template <typename It, typename OutIt, typename SIt>
        inline void strided_inclusive_min(It first, OutIt out, long n, long s, SIt seeds) {
            using T = typename std::iterator_traits<It>::value_type;
            if (s == 1 && n >= detail::PARALLEL_MIN_ELEMENTS)
                return inclusive_min(first, first + n, out, static_cast<T>(seeds[0]));
            const auto op = [](const T &a, const T &b) { return std::min<T>(a, b); };
            detail::strided_scan(
                first, out, n, s, detail::min_identity<T>(), [seeds](long k) { return static_cast<T>(seeds[k]); },
                [seeds, op](long k, const T &x) { return op(static_cast<T>(seeds[k]), x); }, op);
        }

        template <typename It, typename OutIt>
        inline void strided_inclusive_max(It first, OutIt out, long n, long s) {
            using T = typename std::iterator_traits<It>::value_type;
            if (s == 1 && n >= detail::PARALLEL_MIN_ELEMENTS)
                return inclusive_max(first, first + n, out);
            const T identity = detail::max_identity<T>();
            detail::strided_scan(
                first, out, n, s, identity, [identity](long) { return identity; }, [](long, const T &x) { return x; },
                [](const T &a, const T &b) { return std::max<T>(a, b); });
        }

        // Class k enters at seeds[k]: out[k] = seeds[k] OP in[k].
        template <typename It, typename OutIt, typename SIt>
        inline void strided_inclusive_max(It first, OutIt out, long n, long s, SIt seeds) {
            using T = typename std::iterator_traits<It>::value_type;
            if (s == 1 && n >= detail::PARALLEL_MIN_ELEMENTS)
                return inclusive_max(first, first + n, out, static_cast<T>(seeds[0]));
            const auto op = [](const T &a, const T &b) { return std::max<T>(a, b); };
            detail::strided_scan(
                first, out, n, s, detail::max_identity<T>(), [seeds](long k) { return static_cast<T>(seeds[k]); },
                [seeds, op](long k, const T &x) { return op(static_cast<T>(seeds[k]), x); }, op);
        }

        // First-order linear recurrence: out[k] = c[k]*out[k-1] + d[k] over k in [0, n), entered
        // with out[-1] = seed. Reuses blocked_scan with T = affine_map<E>. Reproduces the sequential
        // result exactly within a block; moves with OMP_NUM_THREADS only through the block carries.

        namespace seq {

            // The strided scan on the calling thread, seed(k, x) opening class k at its first element x. s == 1 is the
            // unit-stride rescan.
            template <ReductionType OP, typename It, typename OutIt, typename Seed>
            inline void strided_inclusive_from(It in, OutIt out, long n, long s, Seed seed) {
                using T = typename std::iterator_traits<OutIt>::value_type;
                if (s <= 0)
                    std::abort();
                if (s == 1 && n > 0) {
                    out[0] = seed(0L, in[0]);
                    detail::scan_block<OP, false>(in, out, 1L, n, static_cast<T>(out[0]));
                    return;
                }
                detail::strided_scan_sequential(in, out, n, s, seed,
                                                [](const T &a, const T &b) { return detail::combine<OP, T>(a, b); });
            }

            template <ReductionType OP, typename It, typename OutIt>
            inline void strided_inclusive(It in, OutIt out, long n, long s) {
                using T = typename std::iterator_traits<OutIt>::value_type;
                strided_inclusive_from<OP>(in, out, n, s, [](long, const T &x) { return x; });
            }

            // Class k enters at seeds[k].
            template <ReductionType OP, typename It, typename OutIt, typename SIt>
            inline void strided_inclusive(It in, OutIt out, long n, long s, SIt seeds) {
                using T = typename std::iterator_traits<OutIt>::value_type;
                strided_inclusive_from<OP>(in, out, n, s, [seeds](long k, const T &x) {
                    return detail::combine<OP, T>(static_cast<T>(seeds[k]), x);
                });
            }

        }  // namespace seq

        template <typename CIt, typename DIt, typename OutIt, typename T>
        inline void inclusive_affine(CIt coef, DIt delta, OutIt out_first, long n, T seed) {
            using E = typename std::iterator_traits<OutIt>::value_type;
            using M = detail::affine_map<E>;
            detail::blocked_scan<M>(
                n, static_cast<long>(3 * sizeof(E)), M{static_cast<E>(0), static_cast<E>(seed)},
                [coef, delta](long lo, long hi) { return detail::fold_affine<E>(coef, delta, lo, hi); },
                [coef, delta, out_first](long lo, long hi, M off) {
                    detail::scan_incl_affine<E>(coef, delta, out_first, lo, hi, off);
                },
                [](M x, M y) { return detail::affine_compose<E>(x, y); });
        }

        // Second-order linear recurrence: out[k] = c1[k]*out[k-1] + c2[k]*out[k-2] + d[k], entered with
        // out[-1] = seed1 and out[-2] = seed2. The carry is the affine map of the PAIR (out[k-1], out[k-2]):
        // a 2x2 matrix and a 2-vector, composed as x -> M x + v, with the same blocked scan as above.

        namespace detail {

            template <typename E>
            struct linear2_map {
                E m00, m01, m10, m11;
                E v0, v1;
            };

            // Compose two maps: y applied after x.
            template <typename E>
            inline linear2_map<E> linear2_compose(const linear2_map<E> &x, const linear2_map<E> &y) {
                return linear2_map<E>{y.m00 * x.m00 + y.m01 * x.m10,      y.m00 * x.m01 + y.m01 * x.m11,
                                      y.m10 * x.m00 + y.m11 * x.m10,      y.m10 * x.m01 + y.m11 * x.m11,
                                      y.m00 * x.v0 + y.m01 * x.v1 + y.v0, y.m10 * x.v0 + y.m11 * x.v1 + y.v1};
            }

            // Fold one block: each step is M = [[c1, c2], [1, 0]], v = [d, 0], applied after the running map.
            template <typename E, typename C1It, typename C2It, typename DIt>
            inline linear2_map<E> fold_linear2(C1It c1, C2It c2, DIt d, long lo, long hi) {
                linear2_map<E> m{static_cast<E>(1), static_cast<E>(0), static_cast<E>(0),
                                 static_cast<E>(1), static_cast<E>(0), static_cast<E>(0)};
                for (long k = lo; k < hi; ++k) {
                    const E a = static_cast<E>(c1[k]), b = static_cast<E>(c2[k]);
                    m = linear2_map<E>{a * m.m00 + b * m.m10,
                                       a * m.m01 + b * m.m11,
                                       m.m00,
                                       m.m01,
                                       a * m.v0 + b * m.v1 + static_cast<E>(d[k]),
                                       m.v0};
                }
                return m;
            }

            // Write out[lo:hi] entered with the composed map off; the seed has M == 0, so off.v is the pair.
            template <typename E, typename C1It, typename C2It, typename DIt, typename OutIt>
            inline void scan_incl_linear2(C1It c1, C2It c2, DIt d, OutIt o, long lo, long hi, linear2_map<E> off) {
                E prev = off.v0, prev2 = off.v1;
                for (long k = lo; k < hi; ++k) {
                    const E y = static_cast<E>(c1[k]) * prev + static_cast<E>(c2[k]) * prev2 + static_cast<E>(d[k]);
                    o[k] = y;
                    prev2 = prev;
                    prev = y;
                }
            }

        }  // namespace detail

        // ``seeds`` holds (out[-2], out[-1]) in memory order.
        template <typename C1It, typename C2It, typename DIt, typename OutIt, typename SIt>
        inline void inclusive_linear2(C1It coef, C2It coef2, DIt delta, OutIt out_first, long n, SIt seeds) {
            using E = typename std::iterator_traits<OutIt>::value_type;
            using M = detail::linear2_map<E>;
            const E zero = static_cast<E>(0);
            detail::blocked_scan<M>(
                n, static_cast<long>(4 * sizeof(E)),
                M{zero, zero, zero, zero, static_cast<E>(seeds[1]), static_cast<E>(seeds[0])},
                [coef, coef2, delta](long lo, long hi) { return detail::fold_linear2<E>(coef, coef2, delta, lo, hi); },
                [coef, coef2, delta, out_first](long lo, long hi, M off) {
                    detail::scan_incl_linear2<E>(coef, coef2, delta, out_first, lo, hi, off);
                },
                [](M x, M y) { return detail::linear2_compose<E>(x, y); });
        }

        // Linear-fractional (Moebius) recurrence: out[k] = (p1[k]*out[k-1] + p0[k]) / (q1[k]*out[k-1] + q0[k]), entered
        // with out[-1] = seed. The carry is the projective
        // 2x2 matrix [[p1, p0], [q1, q0]] acting on (x, 1); composition is the matrix product, rescaled by its largest
        // entry (a projective map is the same map at any scale) so a long block's product neither overflows nor
        // underflows.

        namespace detail {

            template <typename E>
            struct moebius_map {
                E m00, m01, m10, m11;
            };

            template <typename E>
            inline moebius_map<E> moebius_rescaled(moebius_map<E> m) {
                using std::abs;
                E big = abs(m.m00);
                big = abs(m.m01) > big ? abs(m.m01) : big;
                big = abs(m.m10) > big ? abs(m.m10) : big;
                big = abs(m.m11) > big ? abs(m.m11) : big;
                if (big == static_cast<E>(0))
                    return m;
                return moebius_map<E>{m.m00 / big, m.m01 / big, m.m10 / big, m.m11 / big};
            }

            // Compose: y applied after x, i.e. the product My * Mx.
            template <typename E>
            inline moebius_map<E> moebius_compose(const moebius_map<E> &x, const moebius_map<E> &y) {
                return moebius_rescaled(moebius_map<E>{y.m00 * x.m00 + y.m01 * x.m10, y.m00 * x.m01 + y.m01 * x.m11,
                                                       y.m10 * x.m00 + y.m11 * x.m10, y.m10 * x.m01 + y.m11 * x.m11});
            }

            template <typename E, typename P1, typename P0, typename Q1, typename Q0>
            inline moebius_map<E> fold_moebius(P1 p1, P0 p0, Q1 q1, Q0 q0, long lo, long hi) {
                moebius_map<E> m{static_cast<E>(1), static_cast<E>(0), static_cast<E>(0), static_cast<E>(1)};
                // Each position of the block, in order: its map composes onto the block's product
                for (long k = lo; k < hi; ++k) {
                    m = moebius_compose(m, moebius_map<E>{static_cast<E>(p1[k]), static_cast<E>(p0[k]),
                                                          static_cast<E>(q1[k]), static_cast<E>(q0[k])});
                }
                return m;
            }

            // Write out[lo:hi] entered with the composed map off. The seed's map is constant ([[0, s], [0, 1]]) and
            // stays so under composition, so off's value is off.m01 / off.m11 whatever it is applied to.
            template <typename E, typename P1, typename P0, typename Q1, typename Q0, typename OutIt>
            inline void scan_incl_moebius(P1 p1, P0 p0, Q1 q1, Q0 q0, OutIt o, long lo, long hi, moebius_map<E> off) {
                E x = off.m01 / off.m11;
                // Each position of the block, in order: the recurrence itself, from the block's entering value
                for (long k = lo; k < hi; ++k) {
                    x = (static_cast<E>(p1[k]) * x + static_cast<E>(p0[k])) /
                        (static_cast<E>(q1[k]) * x + static_cast<E>(q0[k]));
                    o[k] = x;
                }
            }

        }  // namespace detail

        template <typename P1, typename P0, typename Q1, typename Q0, typename OutIt, typename T>
        inline void inclusive_moebius(P1 p1, P0 p0, Q1 q1, Q0 q0, OutIt out_first, long n, T seed) {
            using E = typename std::iterator_traits<OutIt>::value_type;
            using M = detail::moebius_map<E>;
            const E zero = static_cast<E>(0);
            detail::blocked_scan<M>(
                n, static_cast<long>(4 * sizeof(E)), M{zero, static_cast<E>(seed), zero, static_cast<E>(1)},
                [p1, p0, q1, q0](long lo, long hi) { return detail::fold_moebius<E>(p1, p0, q1, q0, lo, hi); },
                [p1, p0, q1, q0, out_first](long lo, long hi, M off) {
                    detail::scan_incl_moebius<E>(p1, p0, q1, q0, out_first, lo, hi, off);
                },
                [](M x, M y) { return detail::moebius_compose<E>(x, y); });
        }

        // Strided affine: x[i] = c[i] * x[i - stride] + d[i] is `stride` independent unit-stride
        // affine scans, one per residue class of the index mod stride. Reuses inclusive_affine
        // unchanged; stride == 1 is the plain contiguous scan.

        namespace detail {

            // Random-access iterator over every stride-th element from origin, so a residue class and a
            // stepped operand look contiguous to the routines above.
            template <typename It>
            struct strided_view {
                using iterator_category = std::random_access_iterator_tag;
                using value_type = typename std::iterator_traits<It>::value_type;
                using difference_type = long;
                using pointer = It;
                using reference = typename std::iterator_traits<It>::reference;

                It base;
                long origin;
                long stride;

                inline reference operator[](long i) const { return base[origin + i * stride]; }
                inline reference operator*() const { return base[origin]; }
                inline strided_view operator+(long n) const { return {base, origin + n * stride, stride}; }
                inline long operator-(const strided_view &other) const { return (origin - other.origin) / stride; }
            };

            template <typename It>
            inline strided_view<It> strided(It base, long origin, long stride) {
                return strided_view<It>{base, origin, stride};
            }

            /// Seeds for a strided scan nothing seeded: every class enters at the monoid's identity.
            ///
            /// A view rather than an allocated array of zeros, because the count is the stride and the
            /// caller would otherwise allocate one element per residue class to say "nothing".
            template <typename E>
            struct zero_seed_view {
                inline E operator[](long) const { return static_cast<E>(0); }
            };

            template <typename E>
            inline zero_seed_view<E> zero_seeds() {
                return zero_seed_view<E>{};
            }

        }  // namespace detail

        /// ``out[k] = coef[k] * out[k - stride] + delta[k]`` over ``n`` elements, seeded per class.
        ///
        /// :param seeds: one seed per residue class, ``seeds[r]`` entering class ``r``. The caller holds
        ///               them because they are the carrier's pre-loop values, which only it can read.
        template <typename CIt, typename DIt, typename OutIt, typename SIt>
        inline void inclusive_affine_strided(CIt coef, DIt delta, OutIt out_first, long n, long stride, SIt seeds) {
            if (stride <= 1) {
                inclusive_affine(coef, delta, out_first, n, seeds[0]);
                return;
            }
            const long classes = stride < n ? stride : n;
// One class per thread, each running its own sequential recurrence. Requesting the team here
// and not inside is deliberate: an inner region would be nested and serialised anyway, and
// this way the classes are what the schedule balances.
#pragma omp parallel for schedule(static)
            for (long r = 0; r < classes; ++r) {
                const long len = (n - r + stride - 1) / stride;
                detail::affine_map<typename std::iterator_traits<OutIt>::value_type> off{
                    static_cast<typename std::iterator_traits<OutIt>::value_type>(0),
                    static_cast<typename std::iterator_traits<OutIt>::value_type>(seeds[r])};
                detail::scan_incl_affine(detail::strided(coef, r, stride), detail::strided(delta, r, stride),
                                         detail::strided(out_first, r, stride), 0L, len, off);
            }
        }

    }  // namespace scan
}  // namespace dace
