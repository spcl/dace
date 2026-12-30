// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef __DACE_REDUCTION_H
#define __DACE_REDUCTION_H

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <type_traits>

// ``types.h`` first: ``math.h`` pulls in ``ITE.h`` before defining ``DACE_CONSTEXPR``,
// so this header is only self-contained when the macros are already in scope.
#include "types.h"

#include "math.h"  // for ::min, ::max
#include "vector.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
// CUDA only: cub's iterators are deprecated in favor of thrust's (CCCL 2.8+ warns). On HIP,
// hipCUB's DeviceReduce requires an iterator with the std::random_access_iterator_tag category,
// which thrust::transform_iterator does not report, so it fails to compile there instead.
#if !defined(__HIPCC__) && !defined(__HIP__) && !defined(WITH_HIP)
#if __has_include(<thrust/iterator/counting_iterator.h>)
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#define DACE_THRUST_ITERATORS
#endif
#endif
// cub is the heaviest header of a CUDA unit, so only the code that names it includes it: the iterators below when
// thrust is absent, and any generated code that uses ``gpucub::`` (the code generator adds cuda/gpucub.cuh then).
// Which CUB this is, and whether it is reachable at all, is answered once in gpucub.cuh: asking for <cub/cub.cuh>
// here instead selected the vendored NVIDIA copy on every HIP build, where it needs cuda.h.
#ifndef DACE_THRUST_ITERATORS
#include "cuda/gpucub.cuh"
#endif
#endif

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <cuda/atomic>  // Acquire-release updates (wcr_acq_rel)
#endif

// Not __HIPCC__: hip_common.h defines it in the host pass too on the NVIDIA platform.
#ifdef __HIP_DEVICE_COMPILE__
// HIP supports the same set of atomic ops as CUDA SM 6.0+
#define DACE_USE_GPU_ATOMICS
#define DACE_USE_GPU_DOUBLE_ATOMICS
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 300
#define DACE_USE_GPU_ATOMICS
#if __CUDA_ARCH__ >= 600
#define DACE_USE_GPU_DOUBLE_ATOMICS
#endif
#endif

// Specializations for reductions implemented in frameworks like OpenMP, MPI

#ifdef _OPENMP
// The folds of numpy.minimum and numpy.maximum, which generated code names from the global namespace too.
#pragma omp declare reduction(min_or_nan:float : omp_out = (omp_in != omp_in || omp_in < omp_out) ? omp_in : omp_out) \
    initializer(omp_priv = INFINITY)
#pragma omp declare reduction(min_or_nan:double : omp_out = (omp_in != omp_in || omp_in < omp_out) ? omp_in : omp_out) \
    initializer(omp_priv = INFINITY)
#pragma omp declare reduction(max_or_nan:float : omp_out = (omp_in != omp_in || omp_out < omp_in) ? omp_in : omp_out) \
    initializer(omp_priv = -INFINITY)
#pragma omp declare reduction(max_or_nan:double : omp_out = (omp_in != omp_in || omp_out < omp_in) ? omp_in : omp_out) \
    initializer(omp_priv = -INFINITY)
#endif

namespace dace {

    // Internal type. See below for wcr_fixed external type, which selects
    // the implementation according to T's properties.
    template <ReductionType REDTYPE, typename T>
    struct _wcr_fixed {
        static DACE_HDFI T reduce_atomic(T *ptr, const T &value);

        DACE_HDFI T operator()(const T &a, const T &b) const;
    };

    /// The value a location holding ``old`` takes when ``value`` is reduced into it. A floating-point minimum or
    /// maximum is the loop ``m = max(m, x)``: a NaN ``value`` never wins and a NaN ``old`` stays. The device's
    /// ``::min`` and ``::max`` drop both, which only suits a fold of values in any grouping, the use of ``_wcr_fixed``.
    template <ReductionType REDTYPE, typename T>
    struct wcr_update {
        DACE_HDFI T operator()(const T &old, const T &value) const {
            constexpr bool minimum = REDTYPE == ReductionType::Min, maximum = REDTYPE == ReductionType::Max;
            if constexpr ((minimum || maximum) && std::is_same<T, half>::value)
                return (minimum ? float(value) < float(old) : float(old) < float(value)) ? value : old;
            else if constexpr ((minimum || maximum) && std::is_floating_point<T>::value)
                return (minimum ? value < old : old < value) ? value : old;
            else
                return _wcr_fixed<REDTYPE, T>()(old, value);
        }
    };

#ifdef DACE_USE_GPU_ATOMICS
    // HIP's atomicCAS takes 32- and 64-bit operands only, and HIP has no atomic at all on the 16-bit
    // floats: CUDA's ``atomicAdd(__half*)`` has no HIP counterpart. CUDA's 16-bit ``atomicCAS`` takes an
    // ``unsigned short`` alone, and its ``atomicMin`` and ``atomicMax`` start at 32 bits. A narrower
    // T is therefore updated by a CAS on the aligned 32-bit word that holds it, splicing the new bits in
    // and writing the neighbouring bytes back as read; a concurrent update to a neighbour changes the
    // word, fails the compare, and retries. Each update is ``wcr(old, value)`` rounded to T, exactly as
    // a native atomic on T would compute it. Returns the old value.
    template <typename T, typename WCR>
    static __device__ __forceinline__ T subword_atomic_update(WCR wcr, T *ptr, const T &value) {
        static_assert(sizeof(T) < sizeof(unsigned int), "only for operands narrower than an atomic word");
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        unsigned int *word = reinterpret_cast<unsigned int *>(addr & ~uintptr_t(sizeof(unsigned int) - 1));
        const unsigned int shift = 8 * (addr & (sizeof(unsigned int) - 1));
        const unsigned int mask = ((1u << (8 * sizeof(T))) - 1u) << shift;
        unsigned int old = *word, assumed;
        T old_value;
        do {
            assumed = old;
            // Both device families are little-endian: T is the low sizeof(T) bytes of the shifted word.
            const unsigned int old_bits = assumed >> shift;
            __builtin_memcpy(&old_value, &old_bits, sizeof(T));
            const T new_value = wcr(old_value, value);
            unsigned int new_bits = 0;
            __builtin_memcpy(&new_bits, &new_value, sizeof(T));
            old = atomicCAS(word, assumed, (assumed & ~mask) | (new_bits << shift));
        } while (assumed != old);
        return old_value;
    }
#endif

#if defined(DACE_USE_GPU_ATOMICS)
    /// The types that GPU atomic functions take for ``T``: they have ``long long`` and ``unsigned long long``
    /// overloads, but not ``long`` and ``unsigned long`` (``int64_t`` and ``uint64_t`` on Linux)
    template <typename T>
    struct _gpu_atomic {
        using bits = T;  // For bitwise operations and exchange, which have no signed 64-bit overloads
        // For bitwise operations on the representation of T, a floating-point number included
        using word = std::conditional_t<std::is_floating_point_v<T>,
                                        std::conditional_t<sizeof(T) == 8, unsigned long long, unsigned int>, T>;
    };
    template <>
    struct _gpu_atomic<long> {
        using bits = std::conditional_t<sizeof(long) == 8, unsigned long long, int>;
        using word = bits;
    };
    template <>
    struct _gpu_atomic<unsigned long> {
        using bits = std::conditional_t<sizeof(long) == 8, unsigned long long, unsigned int>;
        using word = bits;
    };
    template <>
    struct _gpu_atomic<long long> {
        using bits = unsigned long long;
        using word = bits;
    };
#endif

    // Custom reduction with a lambda function
    template <typename T>
    struct wcr_custom {
        template <typename WCR>
        static DACE_HDFI T reduce_atomic(WCR wcr, T *ptr, const T &value) {
            // The slowest kind of atomic operations (locked/compare-and-swap),
            // this should only happen in case of unrecognized lambdas
            T old;
#ifdef DACE_USE_GPU_ATOMICS
            if constexpr (sizeof(T) < sizeof(unsigned int)) {
                old = subword_atomic_update(wcr, ptr, value);
            } else {
                // Adapted from CUDA's pre-v8.0 double atomicAdd implementation
                using A = typename _gpu_atomic<T>::bits;
                T assumed;
                old = *ptr;
                do {
                    assumed = old;
                    old = T(atomicCAS(reinterpret_cast<A *>(ptr), A(assumed), A(wcr(assumed, value))));
                } while (assumed != old);
            }
#else
#pragma omp critical
            {
                old = *ptr;
                *ptr = wcr(old, value);
            }
#endif

            return old;
        }

        // Non-conflicting version --> no critical section
        template <typename WCR>
        static DACE_HDFI T reduce(WCR wcr, T *ptr, const T &value) {
            T old = *ptr;
            *ptr = wcr(old, value);
            return old;
        }
    };

    // Specialization of CAS for float and double
    template <>
    struct wcr_custom<float> {
        template <typename WCR>
        static DACE_HDFI float reduce_atomic(WCR wcr, float *ptr, const float &value) {
// The slowest kind of atomic operations (locked/compare-and-swap),
// this should only happen in case of unrecognized lambdas
#ifdef DACE_USE_GPU_ATOMICS
            // Adapted from CUDA's pre-v8.0 double atomicAdd implementation
            int *iptr = (int *)ptr;
            int old = *iptr, assumed;
            do {
                assumed = old;
                old = atomicCAS(iptr, assumed, __float_as_int(wcr(__int_as_float(assumed), value)));
            } while (assumed != old);
            return __int_as_float(old);
#elif defined(__GNUC__) || defined(__clang__)
            // A compare-and-swap loop on the element itself: one global critical section serializes every thread's
            // updates, also to distinct elements (cp2k_trs4's diagonal ``x[d, c, c] -= v``: 0.5 s per 2.4M updates).
            float old, desired;
            __atomic_load(ptr, &old, __ATOMIC_RELAXED);
            do {
                desired = wcr(old, value);
            } while (!__atomic_compare_exchange(ptr, &old, &desired, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
            return old;
#else
            float old;
#pragma omp critical
            {
                old = *ptr;
                *ptr = wcr(old, value);
            }
            return old;
#endif
        }

        // Non-conflicting version --> no critical section
        template <typename WCR>
        static DACE_HDFI float reduce(WCR wcr, float *ptr, const float &value) {
            float old = *ptr;
            *ptr = wcr(old, value);
            return old;
        }
    };

    template <>
    struct wcr_custom<double> {
        template <typename WCR>
        static DACE_HDFI double reduce_atomic(WCR wcr, double *ptr, const double &value) {
// The slowest kind of atomic operations (locked/compare-and-swap),
// this should only happen in case of unrecognized lambdas
#ifdef DACE_USE_GPU_ATOMICS
            // Adapted from CUDA's pre-v8.0 double atomicAdd implementation
            unsigned long long *iptr = (unsigned long long *)ptr;
            unsigned long long old = *ptr, assumed;
            do {
                assumed = old;
                old = atomicCAS(iptr, assumed, __double_as_longlong(wcr(__longlong_as_double(assumed), value)));
            } while (assumed != old);
            return __longlong_as_double(old);
#elif defined(__GNUC__) || defined(__clang__)
            // A compare-and-swap loop on the element itself: one global critical section serializes every thread's
            // updates, also to distinct elements (cp2k_trs4's diagonal ``x[d, c, c] -= v``: 0.5 s per 2.4M updates).
            double old, desired;
            __atomic_load(ptr, &old, __ATOMIC_RELAXED);
            do {
                desired = wcr(old, value);
            } while (!__atomic_compare_exchange(ptr, &old, &desired, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
            return old;
#else
            double old;
#pragma omp critical
            {
                old = *ptr;
                *ptr = wcr(old, value);
            }
            return old;
#endif
        }

        // Non-conflicting version --> no critical section
        template <typename WCR>
        static DACE_HDFI double reduce(WCR wcr, double *ptr, const double &value) {
            double old = *ptr;
            *ptr = wcr(old, value);
            return old;
        }
    };
    // End of specialization

    template <typename T>
    struct _wcr_fixed<ReductionType::Sum, T> {
        static DACE_HDFI T reduce_atomic(T *ptr, const T &value) {
#ifdef __HIP_DEVICE_COMPILE__
            // No HIP atomicAdd below 32 bits (__half, __hip_bfloat16, 8/16-bit integers): CAS fallback.
            if constexpr (sizeof(T) < sizeof(unsigned int)) {
                return wcr_custom<T>::reduce_atomic(_wcr_fixed<ReductionType::Sum, T>(), ptr, value);
            } else if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
                // atomicAdd on a float or double is a compare-and-swap loop on gfx90a; the hardware add is exact on the
                // coarse-grained device memory hipMalloc returns, which every DaCe GPU_Global container is
                return unsafeAtomicAdd(ptr, value);
            } else {
                return atomicAdd(ptr, value);
            }
#elif defined(DACE_USE_GPU_ATOMICS)
            return atomicAdd(ptr, value);
#elif defined(_OPENMP) && _OPENMP >= 201107
            T old;
#pragma omp atomic capture
            {
                old = *ptr;
                *ptr += value;
            }
            return old;
#else
#pragma omp atomic
            *ptr += value;
            return T(0);  // Unsupported
#endif
        }

        DACE_HDFI T operator()(const T &a, const T &b) const { return a + b; }
    };

// Implementation of double atomicAdd for CUDA architectures prior to 6.0
#if defined(DACE_USE_GPU_ATOMICS) && !defined(DACE_USE_GPU_DOUBLE_ATOMICS)
    template <>
    struct _wcr_fixed<ReductionType::Sum, double> {
        static DACE_HDFI double reduce_atomic(double *ptr, const double &value) {
            unsigned long long int *address_as_ull = (unsigned long long int *)ptr;
            unsigned long long int old = *address_as_ull, assumed;
            do {
                assumed = old;
                old = atomicCAS(address_as_ull, assumed, __double_as_longlong(value + __longlong_as_double(assumed)));
            } while (assumed != old);
            return __longlong_as_double(old);
        }

        DACE_HDFI double operator()(const double &a, const double &b) const { return a + b; }
    };
#endif

#if defined(DACE_USE_GPU_ATOMICS)
    template <>
    struct _wcr_fixed<ReductionType::Sum, int64_t> {
        static DACE_HDFI int64_t reduce_atomic(int64_t *ptr, const int64_t &value) {
            return _wcr_fixed<ReductionType::Sum, unsigned long long>::reduce_atomic(
                (unsigned long long *)ptr, static_cast<unsigned long long>(value));
        }

        DACE_HDFI int64_t operator()(const int64_t &a, const int64_t &b) const { return a + b; }
    };

    template <>
    struct _wcr_fixed<ReductionType::Sum, uint64_t> {
        static DACE_HDFI uint64_t reduce_atomic(uint64_t *ptr, const uint64_t &value) {
            return _wcr_fixed<ReductionType::Sum, unsigned long long>::reduce_atomic(
                (unsigned long long *)ptr, static_cast<unsigned long long>(value));
        }

        DACE_HDFI uint64_t operator()(const uint64_t &a, const uint64_t &b) const { return a + b; }
    };
#endif

    // A complex sum. Neither a device atomic nor OpenMP's takes a complex operand, so each component is added
    // atomically on its own. The components never interact under +, so the final value is exact; the returned ``old``
    // may not be one consistent snapshot of the pair.
    template <typename C, typename R>
    static DACE_HDFI C complex_atomic_add(C *ptr, const C &value) {
        R *parts = reinterpret_cast<R *>(ptr);
        R old_real = _wcr_fixed<ReductionType::Sum, R>::reduce_atomic(parts, value.real());
        R old_imag = _wcr_fixed<ReductionType::Sum, R>::reduce_atomic(parts + 1, value.imag());
        return C(old_real, old_imag);
    }

    template <>
    struct _wcr_fixed<ReductionType::Sum, complex64> {
        static DACE_HDFI complex64 reduce_atomic(complex64 *ptr, const complex64 &value) {
            return complex_atomic_add<complex64, float>(ptr, value);
        }

        DACE_HDFI complex64 operator()(const complex64 &a, const complex64 &b) const { return a + b; }
    };

    template <>
    struct _wcr_fixed<ReductionType::Sum, complex128> {
        static DACE_HDFI complex128 reduce_atomic(complex128 *ptr, const complex128 &value) {
            return complex_atomic_add<complex128, double>(ptr, value);
        }

        DACE_HDFI complex128 operator()(const complex128 &a, const complex128 &b) const { return a + b; }
    };

    template <typename T>
    struct _wcr_fixed<ReductionType::Product, T> {
        static DACE_HDFI T reduce_atomic(T *ptr, const T &value) {
#ifdef DACE_USE_GPU_ATOMICS
            return wcr_custom<T>::reduce_atomic(_wcr_fixed<ReductionType::Product, T>(), ptr, value);
#elif defined(_OPENMP) && _OPENMP >= 201107
            T old;
#pragma omp atomic capture
            {
                old = *ptr;
                *ptr *= value;
            }
            return old;
#else
#pragma omp atomic
            *ptr *= value;
            return T(0);  // Unsupported
#endif
        }

        DACE_HDFI T operator()(const T &a, const T &b) const { return a * b; }
    };

    template <typename T>
    struct _wcr_fixed<ReductionType::Min, T> {
        static DACE_HDFI T reduce_atomic(T *ptr, const T &value) {
#ifdef DACE_USE_GPU_ATOMICS
            // No atomicMin below 32 bits: CAS fallback (see ``subword_atomic_update``).
            if constexpr (sizeof(T) < sizeof(unsigned int)) {
                return wcr_custom<T>::reduce_atomic(_wcr_fixed<ReductionType::Min, T>(), ptr, value);
            } else {
                return atomicMin(ptr, value);
            }
#else
            return wcr_custom<T>::reduce_atomic(_wcr_fixed<ReductionType::Min, T>(), ptr, value);
#endif
        }

        DACE_HDFI T operator()(const T &a, const T &b) const { return ::min(a, b); }
    };

    template <typename T>
    struct _wcr_fixed<ReductionType::Max, T> {
        static DACE_HDFI T reduce_atomic(T *ptr, const T &value) {
#ifdef DACE_USE_GPU_ATOMICS
            // No atomicMax below 32 bits: CAS fallback (see ``subword_atomic_update``).
            if constexpr (sizeof(T) < sizeof(unsigned int)) {
                return wcr_custom<T>::reduce_atomic(_wcr_fixed<ReductionType::Max, T>(), ptr, value);
            } else {
                return atomicMax(ptr, value);
            }
#else
            return wcr_custom<T>::reduce_atomic(_wcr_fixed<ReductionType::Max, T>(), ptr, value);
#endif
        }

        DACE_HDFI T operator()(const T &a, const T &b) const { return ::max(a, b); }
    };

#if defined(DACE_USE_GPU_ATOMICS)
    // The device atomics overload int, unsigned int, long long and unsigned long long only, and
    // int64_t is ``long`` on LP64: route the 64-bit types through the same-signedness long long.
    template <>
    struct _wcr_fixed<ReductionType::Min, int64_t> {
        static DACE_HDFI int64_t reduce_atomic(int64_t *ptr, const int64_t &value) {
            return static_cast<int64_t>(atomicMin((long long *)ptr, static_cast<long long>(value)));
        }

        DACE_HDFI int64_t operator()(const int64_t &a, const int64_t &b) const { return ::min(a, b); }
    };

    template <>
    struct _wcr_fixed<ReductionType::Max, int64_t> {
        static DACE_HDFI int64_t reduce_atomic(int64_t *ptr, const int64_t &value) {
            return static_cast<int64_t>(atomicMax((long long *)ptr, static_cast<long long>(value)));
        }

        DACE_HDFI int64_t operator()(const int64_t &a, const int64_t &b) const { return ::max(a, b); }
    };

    template <>
    struct _wcr_fixed<ReductionType::Min, uint64_t> {
        static DACE_HDFI uint64_t reduce_atomic(uint64_t *ptr, const uint64_t &value) {
            return static_cast<uint64_t>(atomicMin((unsigned long long *)ptr, static_cast<unsigned long long>(value)));
        }

        DACE_HDFI uint64_t operator()(const uint64_t &a, const uint64_t &b) const { return ::min(a, b); }
    };

    template <>
    struct _wcr_fixed<ReductionType::Max, uint64_t> {
        static DACE_HDFI uint64_t reduce_atomic(uint64_t *ptr, const uint64_t &value) {
            return static_cast<uint64_t>(atomicMax((unsigned long long *)ptr, static_cast<unsigned long long>(value)));
        }

        DACE_HDFI uint64_t operator()(const uint64_t &a, const uint64_t &b) const { return ::max(a, b); }
    };
#endif

    // Specialization for floating point types
    template <>
    struct _wcr_fixed<ReductionType::Min, float> {
        static DACE_HDFI float reduce_atomic(float *ptr, const float &value) {
            return wcr_custom<float>::reduce_atomic(wcr_update<ReductionType::Min, float>(), ptr, value);
        }

        DACE_HDFI float operator()(const float &a, const float &b) const { return ::min(a, b); }
    };

    template <>
    struct _wcr_fixed<ReductionType::Max, float> {
        static DACE_HDFI float reduce_atomic(float *ptr, const float &value) {
            return wcr_custom<float>::reduce_atomic(wcr_update<ReductionType::Max, float>(), ptr, value);
        }

        DACE_HDFI float operator()(const float &a, const float &b) const { return ::max(a, b); }
    };

    template <>
    struct _wcr_fixed<ReductionType::Min, double> {
        static DACE_HDFI double reduce_atomic(double *ptr, const double &value) {
            return wcr_custom<double>::reduce_atomic(wcr_update<ReductionType::Min, double>(), ptr, value);
        }

        DACE_HDFI double operator()(const double &a, const double &b) const { return ::min(a, b); }
    };

    template <>
    struct _wcr_fixed<ReductionType::Max, double> {
        static DACE_HDFI double reduce_atomic(double *ptr, const double &value) {
            return wcr_custom<double>::reduce_atomic(wcr_update<ReductionType::Max, double>(), ptr, value);
        }

        DACE_HDFI double operator()(const double &a, const double &b) const { return ::max(a, b); }
    };

    // half has no CUDA atomicMin/Max overload -> 16-bit CAS (smallest atomic word, sm_70+),
    // mirroring the float/double CAS specializations. HIP has no 16-bit CAS -> 32-bit word CAS
    // (``subword_atomic_update``). Host + pre-sm_70: promote to float
    // (half min/max exact through float -> bit-identical either way).
    template <>
    struct _wcr_fixed<ReductionType::Min, half> {
        static DACE_HDFI half reduce_atomic(half *ptr, const half &value) {
#if defined(DACE_USE_GPU_ATOMICS) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            unsigned short int *iptr = (unsigned short int *)ptr;
            unsigned short int old = *iptr, assumed;
            do {
                assumed = old;
                old = atomicCAS(
                    iptr, assumed,
                    __half_as_ushort(wcr_update<ReductionType::Min, half>()(__ushort_as_half(assumed), value)));
            } while (assumed != old);
            return __ushort_as_half(old);
#elif defined(__HIP_DEVICE_COMPILE__)
            return wcr_custom<half>::reduce_atomic(wcr_update<ReductionType::Min, half>(), ptr, value);
#else
            half old = *ptr;
            *ptr = wcr_update<ReductionType::Min, half>()(old, value);
            return old;
#endif
        }

        DACE_HDFI half operator()(const half &a, const half &b) const { return half(::min(float(a), float(b))); }
    };

    template <>
    struct _wcr_fixed<ReductionType::Max, half> {
        static DACE_HDFI half reduce_atomic(half *ptr, const half &value) {
#if defined(DACE_USE_GPU_ATOMICS) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            unsigned short int *iptr = (unsigned short int *)ptr;
            unsigned short int old = *iptr, assumed;
            do {
                assumed = old;
                old = atomicCAS(
                    iptr, assumed,
                    __half_as_ushort(wcr_update<ReductionType::Max, half>()(__ushort_as_half(assumed), value)));
            } while (assumed != old);
            return __ushort_as_half(old);
#elif defined(__HIP_DEVICE_COMPILE__)
            return wcr_custom<half>::reduce_atomic(wcr_update<ReductionType::Max, half>(), ptr, value);
#else
            half old = *ptr;
            *ptr = wcr_update<ReductionType::Max, half>()(old, value);
            return old;
#endif
        }

        DACE_HDFI half operator()(const half &a, const half &b) const { return half(::max(float(a), float(b))); }
    };
    // End of specialization

    // What numpy.minimum and numpy.maximum compute: NaN if an operand is NaN. The order of the operands does not
    // matter, so an update and a fold are the same operator.
    template <typename T>
    struct _wcr_fixed<ReductionType::Min_Or_NaN, T> {
        static DACE_HDFI T reduce_atomic(T *ptr, const T &value) {
            return wcr_custom<T>::reduce_atomic(_wcr_fixed<ReductionType::Min_Or_NaN, T>(), ptr, value);
        }

        DACE_HDFI T operator()(const T &a, const T &b) const { return (b != b || b < a) ? b : a; }
    };

    template <typename T>
    struct _wcr_fixed<ReductionType::Max_Or_NaN, T> {
        static DACE_HDFI T reduce_atomic(T *ptr, const T &value) {
            return wcr_custom<T>::reduce_atomic(_wcr_fixed<ReductionType::Max_Or_NaN, T>(), ptr, value);
        }

        DACE_HDFI T operator()(const T &a, const T &b) const { return (b != b || a < b) ? b : a; }
    };

    template <typename T>
    struct _wcr_fixed<ReductionType::Logical_And, T> {
        // A true term leaves the target alone, whatever nonzero value it holds, and a false one stores 0
        static DACE_HDFI T reduce_atomic(T *ptr, const T &value) {
            T old;
#ifdef DACE_USE_GPU_ATOMICS
            using A = typename _gpu_atomic<T>::word;
            const A old_bits = atomicAnd(reinterpret_cast<A *>(ptr), value ? ~A(0) : A(0));
            __builtin_memcpy(&old, &old_bits, sizeof(T));
#elif defined(_OPENMP) && _OPENMP >= 201107
            if (value) {
#pragma omp atomic read
                old = *ptr;
            } else {
#pragma omp atomic capture
                {
                    old = *ptr;
                    *ptr = T(0);
                }
            }
#else
            if (!value)
                *ptr = T(0);
            old = T(0);  // Unsupported
#endif
            return old;
        }

        DACE_HDFI T operator()(const T &a, const T &b) const { return a && b; }
    };

    template <typename T>
    struct _wcr_fixed<ReductionType::Bitwise_And, T> {
        static DACE_HDFI T reduce_atomic(T *ptr, const T &value) {
#ifdef DACE_USE_GPU_ATOMICS
            using A = typename _gpu_atomic<T>::bits;
            return T(atomicAnd(reinterpret_cast<A *>(ptr), A(value)));
#elif defined(_OPENMP) && _OPENMP >= 201107
            T old;
#pragma omp atomic capture
            {
                old = *ptr;
                *ptr &= value;
            }
            return old;
#else
#pragma omp atomic
            *ptr &= value;
            return T(0);  // Unsupported
#endif
        }

        DACE_HDFI T operator()(const T &a, const T &b) const { return a & b; }
    };

    template <typename T>
    struct _wcr_fixed<ReductionType::Logical_Or, T> {
        // A false term leaves the target alone, and a true one stores a nonzero value
        static DACE_HDFI T reduce_atomic(T *ptr, const T &value) {
            T old;
#ifdef DACE_USE_GPU_ATOMICS
            using A = typename _gpu_atomic<T>::word;
            A *word = reinterpret_cast<A *>(ptr);
            A old_bits;
            if constexpr (std::is_floating_point_v<T>) {
                // A bit set in a floating-point number makes no useful one: store 1 instead
                const T one = T(1);
                A one_bits;
                __builtin_memcpy(&one_bits, &one, sizeof(T));
                old_bits = value ? atomicExch(word, one_bits) : atomicOr(word, A(0));
            } else {
                old_bits = atomicOr(word, A(value ? 1 : 0));
            }
            __builtin_memcpy(&old, &old_bits, sizeof(T));
#elif defined(_OPENMP) && _OPENMP >= 201107
            if (value) {
#pragma omp atomic capture
                {
                    old = *ptr;
                    *ptr = T(1);
                }
            } else {
#pragma omp atomic read
                old = *ptr;
            }
#else
            if (value)
                *ptr = T(1);
            old = T(0);  // Unsupported
#endif
            return old;
        }

        DACE_HDFI T operator()(const T &a, const T &b) const { return a || b; }
    };

#if defined(DACE_USE_GPU_ATOMICS)
    // No device atomic takes a byte, so a bool is updated through the aligned 32-bit word that holds
    // it, with a mask that touches only its byte. A bool byte holds 0 or 1: OR-ing in a 1 sets it, and
    // AND-ing its byte to 0 clears it, which is exactly logical or/and. GPUs are little-endian, so byte
    // k of the word is bits 8k..8k+7.
    static DACE_HDFI unsigned int *bool_word(bool *ptr, unsigned int *shift) {
        size_t address = reinterpret_cast<size_t>(ptr);
        *shift = 8 * static_cast<unsigned int>(address & 3);
        return reinterpret_cast<unsigned int *>(address & ~static_cast<size_t>(3));
    }

    template <>
    struct _wcr_fixed<ReductionType::Logical_Or, bool> {
        static DACE_HDFI bool reduce_atomic(bool *ptr, const bool &value) {
            unsigned int shift;
            unsigned int *word = bool_word(ptr, &shift);
            unsigned int old = atomicOr(word, value ? (1u << shift) : 0u);
            return ((old >> shift) & 0xFFu) != 0;
        }

        DACE_HDFI bool operator()(const bool &a, const bool &b) const { return a || b; }
    };

    template <>
    struct _wcr_fixed<ReductionType::Logical_And, bool> {
        static DACE_HDFI bool reduce_atomic(bool *ptr, const bool &value) {
            unsigned int shift;
            unsigned int *word = bool_word(ptr, &shift);
            unsigned int old = atomicAnd(word, value ? 0xFFFFFFFFu : ~(0xFFu << shift));
            return ((old >> shift) & 0xFFu) != 0;
        }

        DACE_HDFI bool operator()(const bool &a, const bool &b) const { return a && b; }
    };
#endif

    template <typename T>
    struct _wcr_fixed<ReductionType::Bitwise_Or, T> {
        static DACE_HDFI T reduce_atomic(T *ptr, const T &value) {
#ifdef DACE_USE_GPU_ATOMICS
            using A = typename _gpu_atomic<T>::bits;
            return T(atomicOr(reinterpret_cast<A *>(ptr), A(value)));
#elif defined(_OPENMP) && _OPENMP >= 201107
            T old;
#pragma omp atomic capture
            {
                old = *ptr;
                *ptr |= value;
            }
            return old;
#else
#pragma omp atomic
            *ptr |= value;
            return T(0);  // Unsupported
#endif
        }

        DACE_HDFI T operator()(const T &a, const T &b) const { return a | b; }
    };

    template <typename T>
    struct _wcr_fixed<ReductionType::Logical_Xor, T> {
        // A bitwise xor with 1 leaves a target of 2 nonzero, whatever the terms are
        static DACE_HDFI T reduce_atomic(T *ptr, const T &value) {
            return wcr_custom<T>::reduce_atomic(_wcr_fixed<ReductionType::Logical_Xor, T>(), ptr, value);
        }

        DACE_HDFI T operator()(const T &a, const T &b) const { return !a != !b; }
    };

    template <typename T>
    struct _wcr_fixed<ReductionType::Bitwise_Xor, T> {
        static DACE_HDFI T reduce_atomic(T *ptr, const T &value) {
#ifdef DACE_USE_GPU_ATOMICS
            using A = typename _gpu_atomic<T>::bits;
            return T(atomicXor(reinterpret_cast<A *>(ptr), A(value)));
#elif defined(_OPENMP) && _OPENMP >= 201107
            T old;
#pragma omp atomic capture
            {
                old = *ptr;
                *ptr ^= value;
            }
            return old;
#else
#pragma omp atomic
            *ptr ^= value;
            return T(0);  // Unsupported
#endif
        }

        DACE_HDFI T operator()(const T &a, const T &b) const { return a ^ b; }
    };

    template <typename T>
    struct _wcr_fixed<ReductionType::Exchange, T> {
        static DACE_HDFI T reduce_atomic(T *ptr, const T &value) {
#ifdef DACE_USE_GPU_ATOMICS
            using A = typename _gpu_atomic<T>::bits;
            return T(atomicExch(reinterpret_cast<A *>(ptr), A(value)));
#else
            T old;
#pragma omp critical
            {
                old = *ptr;
                *ptr = value;
            }
            return old;
#endif
        }

        DACE_HDFI T operator()(const T &, const T &b) const { return b; }
    };

    //////////////////////////////////////////////////////////////////////////

    // Specialization that regresses to critical section / locked update for
    // unsupported types
    template <typename T>
    using EnableIfScalar = typename std::enable_if<std::is_scalar<T>::value>::type;

    // Any vector type that is not of length 1, or struct/complex types
    // do not support atomics. In these cases, we regress to locked updates.
    template <ReductionType REDTYPE, typename T, typename SFINAE = void>
    struct wcr_fixed {
        static DACE_HDFI T reduce(T *ptr, const T &value) {
            T old = *ptr;
            *ptr = wcr_update<REDTYPE, T>()(old, value);
            return old;
        }

        static DACE_HDFI T reduce_atomic(T *ptr, const T &value) {
            return wcr_custom<T>::template reduce_atomic<decltype(_wcr_fixed<REDTYPE, T>())>(_wcr_fixed<REDTYPE, T>(),
                                                                                             ptr, value);
        }
    };

    // A complex type is not scalar, so the generic wcr_fixed would send a complex sum to the CAS
    // fallback, which cannot swap a 16-byte value on the device. This specialization uses the complex
    // atomic defined above.
    template <typename T>
    struct wcr_fixed<
        ReductionType::Sum, T,
        typename std::enable_if<std::is_same<T, complex64>::value || std::is_same<T, complex128>::value>::type> {
        static DACE_HDFI T reduce(T *ptr, const T &value) {
            T old = *ptr;
            *ptr = old + value;
            return old;
        }

        static DACE_HDFI T reduce_atomic(T *ptr, const T &value) {
            return _wcr_fixed<ReductionType::Sum, T>::reduce_atomic(ptr, value);
        }

        DACE_HDFI T operator()(const T &a, const T &b) const { return a + b; }
    };

    /*
     * Updates that the threads of a warp combine before one of them applies the result (floating-point reductions,
     * whose contending atomic updates are slow: in shared memory, they are compare-and-swap loops). The code
     * generator emits, for the updates of a scope that every thread of the warp runs:
     *
     *     if (warp_whole() && (warp_same_location(p0) & warp_same_location(p1) & ...)) {
     *         v0 = wcr_fixed<...>::warp_combine(v0); ...
     *         if (warp_leader()) { <atomic updates of p0, p1, ...> }
     *     } else { <atomic updates of p0, p1, ...> }
     *
     * One condition for all of a scope's updates keeps the compiler from adding out-of-line fallbacks to their
     * shuffles. Without warp shuffles (host code, HIP), warp_whole() is false.
     */
    static DACE_HDFI bool warp_whole() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && !defined(__HIPCC__)
        return __activemask() == 0xffffffffu;
#else
        return false;
#endif
    }

    // Whether every thread of the (whole) warp updates the same location
    static DACE_HDFI bool warp_same_location(const void *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && !defined(__HIPCC__)
        int same = 0;
        __match_all_sync(0xffffffffu, reinterpret_cast<unsigned long long>(ptr), &same);
        return same != 0;
#else
        (void)ptr;
        return false;
#endif
    }

    // Whether this thread applies the combined updates of its warp
    static DACE_HDFI bool warp_leader() {
#if defined(__CUDA_ARCH__)
        unsigned lane;
        asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
        return lane == 0;
#else
        return true;
#endif
    }

    // When atomics are supported, use _wcr_fixed normally
    template <ReductionType REDTYPE, typename T>
    struct wcr_fixed<REDTYPE, T, EnableIfScalar<T> > {
        static DACE_HDFI T reduce(T *ptr, const T &value) {
            T old = *ptr;
            *ptr = wcr_update<REDTYPE, T>()(old, value);
            return old;
        }

        static DACE_HDFI T reduce_atomic(T *ptr, const T &value) {
            return _wcr_fixed<REDTYPE, T>::reduce_atomic(ptr, value);
        }

        /**
         * The reduction of ``value`` over the threads of a warp (all of them active), for updates that the threads
         * combine before one of them applies the result (see ``warp_whole``).
         */
        static DACE_HDFI T warp_combine(T value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && !defined(__HIPCC__)
            __DACE_UNROLL
            for (int offset = 16; offset > 0; offset >>= 1)
                value = _wcr_fixed<REDTYPE, T>()(value, __shfl_xor_sync(0xffffffffu, value, offset));
#endif
            return value;
        }

        DACE_HDFI T operator()(const T &a, const T &b) const { return _wcr_fixed<REDTYPE, T>()(a, b); }

        // Vector -> Scalar versions
        template <int N>
        static DACE_HDFI T vreduce(T *ptr, const dace::vec<T, N> &value) {
            T old = *ptr;

            T scal = value[0];
            __DACE_UNROLL
            for (int i = 1; i < N; ++i)
                scal = _wcr_fixed<REDTYPE, T>()(scal, value[i]);

            *ptr = wcr_update<REDTYPE, T>()(old, scal);
            return old;
        }

        template <int N>
        static DACE_HDFI T vreduce_atomic(T *ptr, const dace::vec<T, N> &value) {
            T scal = value[0];
            __DACE_UNROLL
            for (int i = 1; i < N; ++i)
                scal = _wcr_fixed<REDTYPE, T>()(scal, value[i]);

            return _wcr_fixed<REDTYPE, T>::reduce_atomic(ptr, scal);
        }
    };

    //////////////////////////////////////////////////////////////////////////
    // dace::reduce -- the CPU lowering of the Reduce library node. Two shapes: dace::reduce::<op>
    // is parallel (an OpenMP reduction clause), dace::reduce::seq::<op> is sequential (naked loop).
    // Every entry folds n elements from in, s apart, into seed and returns the result; seed carries
    // the identity, so n <= 0 returns it untouched.
    //
    // FP association: the parallel form reassociates, so a floating-point result moves with
    // OMP_NUM_THREADS; the sequential form is bit-reproducible (sum/product fold pairwise, matching
    // numpy). min/max: a NaN in the data never wins in either form; a NaN seed propagates through
    // the sequential form but is unspecified in the parallel one. Integer/bitwise/logical ops are
    // exact and thread-count independent.

    namespace reduce {

        // The supported element types, in one place. Each has an OpenMP reduction: built in, declared
        // below (complex), or declared in types.h (the low-precision structs).
        template <typename T>
        struct is_reducible : std::integral_constant<bool, std::is_arithmetic<T>::value> {};
        template <>
        struct is_reducible<complex64> : std::true_type {};
        template <>
        struct is_reducible<complex128> : std::true_type {};
        template <>
        struct is_reducible<float16> : std::true_type {};
        template <>
        struct is_reducible<bfloat16> : std::true_type {};
        template <>
        struct is_reducible<float8_e4m3fn> : std::true_type {};
        template <>
        struct is_reducible<float8_e5m2> : std::true_type {};

        // The reducible set MINUS the complex types, which have neither an ordering nor a boolean
        // conversion: ``min`` / ``max`` and ``&&`` / ``||`` are defined on exactly this set. Only ``+`` and
        // ``*`` are defined on a complex operand, matching the OpenMP reductions declared below.
        template <typename T>
        struct is_real : is_reducible<T> {};
        template <>
        struct is_real<complex64> : std::false_type {};
        template <>
        struct is_real<complex128> : std::false_type {};

        // ``&`` / ``|`` / ``^`` exist for an integral operand only, in C++ and in OpenMP alike.
        template <typename T>
        struct is_bitwise : std::integral_constant<bool, std::is_integral<T>::value> {};

#ifdef _OPENMP
// Complex needs a user-defined reduction (OpenMP has none for a class type), and only ``+`` / ``*``.
#pragma omp declare reduction(+ : complex64 : omp_out += omp_in) initializer(omp_priv = complex64(0))
#pragma omp declare reduction(+ : complex128 : omp_out += omp_in) initializer(omp_priv = complex128(0))
#pragma omp declare reduction(* : complex64 : omp_out *= omp_in) initializer(omp_priv = complex64(1))
#pragma omp declare reduction(* : complex128 : omp_out *= omp_in) initializer(omp_priv = complex128(1))
#endif

        namespace detail {

            /// Returns ``seed``; the single place an unsupported element type is refused. Every entry point
            /// runs its seed through one of these three before touching the data, so an out-of-policy element
            /// type is a NAMED static assertion rather than whatever the op's operator noise happens to be.
            template <typename T, typename U>
            inline T checked_seed(T seed) {
                static_assert(
                    is_reducible<T>::value && is_reducible<U>::value,
                    "dace::reduce: unsupported element type. Supported: builtin arithmetic types, "
                    "dace::complex64 / complex128, and dace::float16 / bfloat16 / float8_e4m3fn / float8_e5m2.");
                return seed;
            }

            /// ``min`` / ``max`` and the logical ops: the reducible set minus complex.
            template <typename T, typename U>
            inline T real_seed(T seed) {
                static_assert(is_real<T>::value && is_real<U>::value,
                              "dace::reduce: min/max and the logical reductions need a real element type. "
                              "dace::complex64 / complex128 have no ordering and no boolean conversion -- only "
                              "sum and product are defined for them.");
                return checked_seed<T, U>(seed);
            }

            /// ``&`` / ``|`` / ``^``: integral operands only.
            template <typename T, typename U>
            inline T bitwise_seed(T seed) {
                static_assert(is_bitwise<T>::value && is_bitwise<U>::value,
                              "dace::reduce: the bitwise reductions need an integral element type. No bitwise "
                              "operator exists for a floating-point or complex operand.");
                return checked_seed<T, U>(seed);
            }

            /// The element, as an operand of the accumulator's type. Two complex types of DIFFERENT width do
            /// not combine -- ``std::complex<double> + std::complex<float>`` matches no ``operator+`` -- so that
            /// pair alone is widened here. Every other in-policy pair combines on its own and is passed through
            /// untouched, which keeps a narrow accumulator over wider input rounding exactly where it did.
            template <typename T, typename U>
            inline auto operand(const U &x) {
                if constexpr (is_reducible<T>::value && !is_real<T>::value && !is_real<U>::value &&
                              !std::is_same<T, U>::value)
                    return T(x);
                else
                    return x;
            }

            /// Left-to-right fold of ``n`` elements of ``in`` taken ``s`` apart, seeded with ``seed``. The
            /// caller has already run ``seed`` through its op's policy check.
            template <typename T, typename U, typename Op>
            inline T fold(const U *in, long n, long s, T seed, Op op) {
                T acc = seed;
                if (s == 1) {
                    for (long i = 0; i < n; ++i)
                        acc = op(acc, in[i]);
                } else {
                    for (long i = 0; i < n; ++i)
                        acc = op(acc, in[i * s]);
                }
                return acc;
            }

            /// Elements below which the pairwise walk stops splitting and folds the block through the lanes
            /// below. numpy's own block size, and for the same reason: large enough that the recursion is
            /// amortised over real work, small enough that the block's error stays under the tree's.
            constexpr long PAIRWISE_BLOCK = 128;

            /// The bottom of the pairwise walk: ``n >= 1`` elements of ``in`` taken ``s`` apart, folded through
            /// eight independent chains and combined as a tree.
            ///
            /// Eight because the additions within one chain are then the only ones that wait on each other, so
            /// the block runs at the adder's throughput rather than its latency -- and because eight partials
            /// each grow eight times slower than one running total would, which is the accuracy half of the
            /// same choice. numpy's reduction has this shape.
            template <typename T, typename U, typename Op, typename Merge>
            inline T fold_block(const U *in, long n, long s, Op op, Merge merge) {
                if (n < 8) {
                    T acc = static_cast<T>(operand<T, U>(in[0]));
                    for (long i = 1; i < n; ++i)
                        acc = op(acc, in[i * s]);
                    return acc;
                }
                T r0 = static_cast<T>(operand<T, U>(in[0]));
                T r1 = static_cast<T>(operand<T, U>(in[s]));
                T r2 = static_cast<T>(operand<T, U>(in[2 * s]));
                T r3 = static_cast<T>(operand<T, U>(in[3 * s]));
                T r4 = static_cast<T>(operand<T, U>(in[4 * s]));
                T r5 = static_cast<T>(operand<T, U>(in[5 * s]));
                T r6 = static_cast<T>(operand<T, U>(in[6 * s]));
                T r7 = static_cast<T>(operand<T, U>(in[7 * s]));
                long i = 8;
                for (; i + 7 < n; i += 8) {
                    r0 = op(r0, in[i * s]);
                    r1 = op(r1, in[(i + 1) * s]);
                    r2 = op(r2, in[(i + 2) * s]);
                    r3 = op(r3, in[(i + 3) * s]);
                    r4 = op(r4, in[(i + 4) * s]);
                    r5 = op(r5, in[(i + 5) * s]);
                    r6 = op(r6, in[(i + 6) * s]);
                    r7 = op(r7, in[(i + 7) * s]);
                }
                for (; i < n; ++i)
                    r0 = op(r0, in[i * s]);
                return merge(merge(merge(r0, r1), merge(r2, r3)), merge(merge(r4, r5), merge(r6, r7)));
            }

            /// Pairwise (binary tree) fold of ``n >= 1`` elements of ``in`` taken ``s`` apart, with no seed --
            /// the leftmost element IS the seed, so no identity is needed and the caller's seed is merged once
            /// at the top. Sequential and deterministic like ``fold``, but the rounding error of a floating
            /// point accumulation grows as O(log n) rather than O(n): a left-to-right fold stops moving as soon
            /// as the accumulator outgrows the addend, and a tree keeps the partials the same size as each
            /// other. ``op`` combines the accumulator with an element, ``merge`` two accumulators.
            template <typename T, typename U, typename Op, typename Merge>
            inline T pairwise(const U *in, long n, long s, Op op, Merge merge) {
                if (n <= PAIRWISE_BLOCK)
                    return fold_block<T, U>(in, n, s, op, merge);
                const long half = n / 2;
                return merge(pairwise<T, U>(in, half, s, op, merge),
                             pairwise<T, U>(in + half * s, n - half, s, op, merge));
            }

            /// ``pairwise`` for an accumulator that rounds, ``fold`` for one that does not.
            ///
            /// An integral accumulator reassociates exactly, so the tree would buy it nothing and cost it the
            /// recursion. Everything else -- float, double, complex, the low-precision structs -- is where the
            /// association is the whole question.
            template <typename T, typename U, typename Op, typename Merge>
            inline T associative_fold(const U *in, long n, long s, T seed, Op op, Merge merge) {
                if constexpr (std::is_integral<T>::value) {
                    return fold(in, n, s, seed, op);
                } else {
                    if (n <= 0)
                        return seed;
                    return merge(seed, pairwise<T, U>(in, n, s, op, merge));
                }
            }

        }  // namespace detail

        // Parallel shape.

        template <typename T, typename U>
        inline T sum(const U *in, long n, long s, T seed) {
            T acc = detail::checked_seed<T, U>(seed);
            if (s == 1) {
#pragma omp parallel for simd reduction(+ : acc)
                for (long i = 0; i < n; ++i)
                    acc = static_cast<T>(acc + detail::operand<T, U>(in[i]));
            } else {
#pragma omp parallel for reduction(+ : acc)
                for (long i = 0; i < n; ++i)
                    acc = static_cast<T>(acc + detail::operand<T, U>(in[i * s]));
            }
            return acc;
        }

        template <typename T, typename U>
        inline T product(const U *in, long n, long s, T seed) {
            T acc = detail::checked_seed<T, U>(seed);
            if (s == 1) {
#pragma omp parallel for simd reduction(* : acc)
                for (long i = 0; i < n; ++i)
                    acc = static_cast<T>(acc * detail::operand<T, U>(in[i]));
            } else {
#pragma omp parallel for reduction(* : acc)
                for (long i = 0; i < n; ++i)
                    acc = static_cast<T>(acc * detail::operand<T, U>(in[i * s]));
            }
            return acc;
        }

        // min/max carry no ``simd``: no vectorizer folds the NaN-swallowing ``(b < a) ? b : a`` without
        // reassociating comparisons, and clang warns about the transformation it refused. Measured free.
        // The ``reduction(op : acc)`` clause and the bare operator below are ILL-FORMED for a rejected T
        // (no ``operator<``/``&``/``&&`` for a class type such as complex) -- and on this compiler, a hard
        // error raised from THAT statement suppresses the ``static_assert`` above rather than joining it, so
        // the user sees the pragma's generic complaint instead of the runtime's named one. ``if constexpr``
        // keeps the policy-violating statement out of the instantiation entirely: the assert is then the
        // only diagnostic. Guard, don't restructure -- the taken branch is untouched for every legal T.
        template <typename T, typename U>
        inline T min(const U *in, long n, long s, T seed) {
            T acc = detail::real_seed<T, U>(seed);
            if constexpr (is_real<T>::value && is_real<U>::value) {
                if (s == 1) {
#pragma omp parallel for reduction(min : acc)
                    for (long i = 0; i < n; ++i)
                        acc = std::min<T>(acc, static_cast<T>(in[i]));
                } else {
#pragma omp parallel for reduction(min : acc)
                    for (long i = 0; i < n; ++i)
                        acc = std::min<T>(acc, static_cast<T>(in[i * s]));
                }
            }
            return acc;
        }

        template <typename T, typename U>
        inline T max(const U *in, long n, long s, T seed) {
            T acc = detail::real_seed<T, U>(seed);
            if constexpr (is_real<T>::value && is_real<U>::value) {
                if (s == 1) {
#pragma omp parallel for reduction(max : acc)
                    for (long i = 0; i < n; ++i)
                        acc = std::max<T>(acc, static_cast<T>(in[i]));
                } else {
#pragma omp parallel for reduction(max : acc)
                    for (long i = 0; i < n; ++i)
                        acc = std::max<T>(acc, static_cast<T>(in[i * s]));
                }
            }
            return acc;
        }

        // As ``min``, and NaN if there is one. The declared reduction has no order of its operands to keep, so these
        // carry
        // ``simd``: GCC folds them in vectors, which it does not do for ``min`` and ``max`` above.
        template <typename T, typename U>
        inline T min_or_nan(const U *in, long n, long s, T seed) {
            T acc = detail::real_seed<T, U>(seed);
            const _wcr_fixed<ReductionType::Min_Or_NaN, T> op;
            if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
                if (s == 1) {
#pragma omp parallel for simd reduction(min_or_nan : acc)
                    for (long i = 0; i < n; ++i)
                        acc = op(acc, static_cast<T>(in[i]));
                } else {
#pragma omp parallel for reduction(min_or_nan : acc)
                    for (long i = 0; i < n; ++i)
                        acc = op(acc, static_cast<T>(in[i * s]));
                }
                return acc;
            }
            return detail::fold(in, n, s, acc, [op](T a, U b) { return op(a, static_cast<T>(b)); });
        }

        template <typename T, typename U>
        inline T max_or_nan(const U *in, long n, long s, T seed) {
            T acc = detail::real_seed<T, U>(seed);
            const _wcr_fixed<ReductionType::Max_Or_NaN, T> op;
            if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
                if (s == 1) {
#pragma omp parallel for simd reduction(max_or_nan : acc)
                    for (long i = 0; i < n; ++i)
                        acc = op(acc, static_cast<T>(in[i]));
                } else {
#pragma omp parallel for reduction(max_or_nan : acc)
                    for (long i = 0; i < n; ++i)
                        acc = op(acc, static_cast<T>(in[i * s]));
                }
                return acc;
            }
            return detail::fold(in, n, s, acc, [op](T a, U b) { return op(a, static_cast<T>(b)); });
        }

        // Names its own reduction: the built-in ``&`` initializes its private copy from an unsigned all-ones
        // literal that clang reports as a signedness change on signed ``T``. Same identity, spelled -1.
        template <typename T, typename U>
        inline T bitwise_and(const U *in, long n, long s, T seed) {
            T acc = detail::bitwise_seed<T, U>(seed);
            if constexpr (is_bitwise<T>::value && is_bitwise<U>::value) {
#pragma omp declare reduction(dace_band:T : omp_out = static_cast<T>(omp_out & omp_in)) \
    initializer(omp_priv = static_cast<T>(-1))
                if (s == 1) {
#pragma omp parallel for simd reduction(dace_band : acc)
                    for (long i = 0; i < n; ++i)
                        acc = static_cast<T>(acc & in[i]);
                } else {
#pragma omp parallel for reduction(dace_band : acc)
                    for (long i = 0; i < n; ++i)
                        acc = static_cast<T>(acc & in[i * s]);
                }
            }
            return acc;
        }

        template <typename T, typename U>
        inline T bitwise_or(const U *in, long n, long s, T seed) {
            T acc = detail::bitwise_seed<T, U>(seed);
            if constexpr (is_bitwise<T>::value && is_bitwise<U>::value) {
                if (s == 1) {
#pragma omp parallel for simd reduction(| : acc)
                    for (long i = 0; i < n; ++i)
                        acc = static_cast<T>(acc | in[i]);
                } else {
#pragma omp parallel for reduction(| : acc)
                    for (long i = 0; i < n; ++i)
                        acc = static_cast<T>(acc | in[i * s]);
                }
            }
            return acc;
        }

        template <typename T, typename U>
        inline T bitwise_xor(const U *in, long n, long s, T seed) {
            T acc = detail::bitwise_seed<T, U>(seed);
            if constexpr (is_bitwise<T>::value && is_bitwise<U>::value) {
                if (s == 1) {
#pragma omp parallel for simd reduction(^ : acc)
                    for (long i = 0; i < n; ++i)
                        acc = static_cast<T>(acc ^ in[i]);
                } else {
#pragma omp parallel for reduction(^ : acc)
                    for (long i = 0; i < n; ++i)
                        acc = static_cast<T>(acc ^ in[i * s]);
                }
            }
            return acc;
        }

        template <typename T, typename U>
        inline T logical_and(const U *in, long n, long s, T seed) {
            T acc = detail::real_seed<T, U>(seed);
            if constexpr (is_real<T>::value && is_real<U>::value) {
                if (s == 1) {
#pragma omp parallel for simd reduction(&& : acc)
                    for (long i = 0; i < n; ++i)
                        acc = static_cast<T>(acc && in[i]);
                } else {
#pragma omp parallel for reduction(&& : acc)
                    for (long i = 0; i < n; ++i)
                        acc = static_cast<T>(acc && in[i * s]);
                }
            }
            return acc;
        }

        template <typename T, typename U>
        inline T logical_or(const U *in, long n, long s, T seed) {
            T acc = detail::real_seed<T, U>(seed);
            if constexpr (is_real<T>::value && is_real<U>::value) {
                if (s == 1) {
#pragma omp parallel for simd reduction(|| : acc)
                    for (long i = 0; i < n; ++i)
                        acc = static_cast<T>(acc || in[i]);
                } else {
#pragma omp parallel for reduction(|| : acc)
                    for (long i = 0; i < n; ++i)
                        acc = static_cast<T>(acc || in[i * s]);
                }
            }
            return acc;
        }

        // Sequential shape.

        namespace seq {

            template <typename T, typename U>
            inline T sum(const U *in, long n, long s, T seed) {
                return detail::associative_fold(
                    in, n, s, detail::checked_seed<T, U>(seed),
                    [](T a, U b) { return static_cast<T>(a + detail::operand<T, U>(b)); },
                    [](T a, T b) { return static_cast<T>(a + b); });
            }

            template <typename T, typename U>
            inline T product(const U *in, long n, long s, T seed) {
                return detail::associative_fold(
                    in, n, s, detail::checked_seed<T, U>(seed),
                    [](T a, U b) { return static_cast<T>(a * detail::operand<T, U>(b)); },
                    [](T a, T b) { return static_cast<T>(a * b); });
            }

            // Same ``if constexpr`` guard as the parallel shape above: the lambda body below is ill-formed for
            // a rejected T (no ``&``/``&&`` for a class type), and instantiating it alongside the ``static_assert``
            // in ``real_seed``/``bitwise_seed`` lets the compiler's own operator error mask the runtime's named
            // one. Keeping the fold out of the instantiation for a policy-violating T leaves only the assert.
            template <typename T, typename U>
            inline T min(const U *in, long n, long s, T seed) {
                T acc = detail::real_seed<T, U>(seed);
                if constexpr (is_real<T>::value && is_real<U>::value)
                    acc = detail::fold(in, n, s, acc, [](T a, U b) { return std::min<T>(a, static_cast<T>(b)); });
                return acc;
            }

            template <typename T, typename U>
            inline T max(const U *in, long n, long s, T seed) {
                T acc = detail::real_seed<T, U>(seed);
                if constexpr (is_real<T>::value && is_real<U>::value)
                    acc = detail::fold(in, n, s, acc, [](T a, U b) { return std::max<T>(a, static_cast<T>(b)); });
                return acc;
            }

            // ``min`` / ``max`` with a NaN anywhere in the run as the result: the new element also wins when it is NaN.
            template <typename T, typename U>
            inline T min_or_nan(const U *in, long n, long s, T seed) {
                T acc = detail::real_seed<T, U>(seed);
                const _wcr_fixed<ReductionType::Min_Or_NaN, T> op;
                if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
                    if (s == 1) {
#pragma omp simd reduction(min_or_nan : acc)
                        for (long i = 0; i < n; ++i)
                            acc = op(acc, static_cast<T>(in[i]));
                        return acc;
                    }
                }
                return detail::fold(in, n, s, acc, [op](T a, U b) { return op(a, static_cast<T>(b)); });
            }

            template <typename T, typename U>
            inline T max_or_nan(const U *in, long n, long s, T seed) {
                T acc = detail::real_seed<T, U>(seed);
                const _wcr_fixed<ReductionType::Max_Or_NaN, T> op;
                if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
                    if (s == 1) {
#pragma omp simd reduction(max_or_nan : acc)
                        for (long i = 0; i < n; ++i)
                            acc = op(acc, static_cast<T>(in[i]));
                        return acc;
                    }
                }
                return detail::fold(in, n, s, acc, [op](T a, U b) { return op(a, static_cast<T>(b)); });
            }

            template <typename T, typename U>
            inline T bitwise_and(const U *in, long n, long s, T seed) {
                T acc = detail::bitwise_seed<T, U>(seed);
                if constexpr (is_bitwise<T>::value && is_bitwise<U>::value)
                    acc = detail::fold(in, n, s, acc, [](T a, U b) { return static_cast<T>(a & b); });
                return acc;
            }

            template <typename T, typename U>
            inline T bitwise_or(const U *in, long n, long s, T seed) {
                T acc = detail::bitwise_seed<T, U>(seed);
                if constexpr (is_bitwise<T>::value && is_bitwise<U>::value)
                    acc = detail::fold(in, n, s, acc, [](T a, U b) { return static_cast<T>(a | b); });
                return acc;
            }

            template <typename T, typename U>
            inline T bitwise_xor(const U *in, long n, long s, T seed) {
                T acc = detail::bitwise_seed<T, U>(seed);
                if constexpr (is_bitwise<T>::value && is_bitwise<U>::value)
                    acc = detail::fold(in, n, s, acc, [](T a, U b) { return static_cast<T>(a ^ b); });
                return acc;
            }

            template <typename T, typename U>
            inline T logical_and(const U *in, long n, long s, T seed) {
                T acc = detail::real_seed<T, U>(seed);
                if constexpr (is_real<T>::value && is_real<U>::value)
                    acc = detail::fold(in, n, s, acc, [](T a, U b) { return static_cast<T>(a && b); });
                return acc;
            }

            template <typename T, typename U>
            inline T logical_or(const U *in, long n, long s, T seed) {
                T acc = detail::real_seed<T, U>(seed);
                if constexpr (is_real<T>::value && is_real<U>::value)
                    acc = detail::fold(in, n, s, acc, [](T a, U b) { return static_cast<T>(a || b); });
                return acc;
            }

        }  // namespace seq
    }  // namespace reduce

    /**
     * Write-conflict resolutions whose old value the program reads, as acquire-release atomic updates.
     *
     * A thread that reads the old value of an update sees every write made before the updates it observed
     * (by their threads), and its own writes made before its update are visible to the threads that observe
     * it. This makes "the last thread to arrive continues the work of all" safe: e.g., the thread that brings
     * a counter to zero may read what all other threads wrote before decrementing it. Updates whose old
     * value is not read stay relaxed (atomic, but unordered).
     *
     * ``BLOCK`` limits the guarantee to the threads of one GPU thread block (data in shared memory).
     */
    template <bool BLOCK = false>
    struct wcr_acq_rel {
        static DACE_HDFI void release() {
#if defined(__CUDA_ARCH__)
            ::cuda::atomic_thread_fence(::cuda::memory_order_release, SCOPE);
#elif defined(__HIP_DEVICE_COMPILE__)
            if constexpr (BLOCK)
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
            else
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#else
            std::atomic_thread_fence(std::memory_order_release);
#endif
        }

        static DACE_HDFI void acquire() {
#if defined(__CUDA_ARCH__)
            ::cuda::atomic_thread_fence(::cuda::memory_order_acquire, SCOPE);
#elif defined(__HIP_DEVICE_COMPILE__)
            if constexpr (BLOCK)
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
            else
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#else
            std::atomic_thread_fence(std::memory_order_acquire);
#endif
        }

        /// Any atomic update (a callable that performs it and returns the old value), between fences
        template <typename UPDATE>
        static DACE_HDFI auto fenced(UPDATE &&update) {
            release();
            auto old = update();
            acquire();
            return old;
        }

        /// A built-in reduction: one acquire-release atomic instruction where the GPU has it
        template <ReductionType REDTYPE, typename T>
        static DACE_HDFI T fixed(T *ptr, const T &value) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            constexpr bool integer =
                std::is_integral<T>::value && !std::is_same<T, bool>::value && (sizeof(T) == 4 || sizeof(T) == 8);
            constexpr bool floating = std::is_same<T, float>::value || std::is_same<T, double>::value;
            if constexpr ((REDTYPE == ReductionType::Sum && (integer || floating)) ||
                          (integer && (REDTYPE == ReductionType::Min || REDTYPE == ReductionType::Max ||
                                       REDTYPE == ReductionType::Bitwise_And || REDTYPE == ReductionType::Bitwise_Or ||
                                       REDTYPE == ReductionType::Bitwise_Xor || REDTYPE == ReductionType::Exchange))) {
                return native<REDTYPE>(ptr, value);
            }
#endif
            return fenced([&] { return wcr_fixed<REDTYPE, T>::reduce_atomic(ptr, value); });
        }

    private:
#if defined(__CUDACC__) && !defined(__HIPCC__)
        static constexpr ::cuda::thread_scope SCOPE = BLOCK ? ::cuda::thread_scope_block : ::cuda::thread_scope_device;
#endif

#if defined(__CUDA_ARCH__)
        template <ReductionType REDTYPE, typename T>
        static __device__ __forceinline__ T native(T *ptr, const T &value) {
            ::cuda::atomic_ref<T, SCOPE> ref(*ptr);
            constexpr auto order = ::cuda::memory_order_acq_rel;
            if constexpr (REDTYPE == ReductionType::Sum)
                return ref.fetch_add(value, order);
            else if constexpr (REDTYPE == ReductionType::Min)
                return ref.fetch_min(value, order);
            else if constexpr (REDTYPE == ReductionType::Max)
                return ref.fetch_max(value, order);
            else if constexpr (REDTYPE == ReductionType::Bitwise_And)
                return ref.fetch_and(value, order);
            else if constexpr (REDTYPE == ReductionType::Bitwise_Or)
                return ref.fetch_or(value, order);
            else if constexpr (REDTYPE == ReductionType::Bitwise_Xor)
                return ref.fetch_xor(value, order);
            else
                return ref.exchange(value, order);
        }
#elif defined(__HIP_DEVICE_COMPILE__)
        template <ReductionType REDTYPE, typename T>
        static __device__ __forceinline__ T native(T *ptr, const T &value) {
            constexpr int scope = BLOCK ? __HIP_MEMORY_SCOPE_WORKGROUP : __HIP_MEMORY_SCOPE_AGENT;
            if constexpr (REDTYPE == ReductionType::Sum)
                return __hip_atomic_fetch_add(ptr, value, __ATOMIC_ACQ_REL, scope);
            else if constexpr (REDTYPE == ReductionType::Min)
                return __hip_atomic_fetch_min(ptr, value, __ATOMIC_ACQ_REL, scope);
            else if constexpr (REDTYPE == ReductionType::Max)
                return __hip_atomic_fetch_max(ptr, value, __ATOMIC_ACQ_REL, scope);
            else if constexpr (REDTYPE == ReductionType::Bitwise_And)
                return __hip_atomic_fetch_and(ptr, value, __ATOMIC_ACQ_REL, scope);
            else if constexpr (REDTYPE == ReductionType::Bitwise_Or)
                return __hip_atomic_fetch_or(ptr, value, __ATOMIC_ACQ_REL, scope);
            else if constexpr (REDTYPE == ReductionType::Bitwise_Xor)
                return __hip_atomic_fetch_xor(ptr, value, __ATOMIC_ACQ_REL, scope);
            else
                return __hip_atomic_exchange(ptr, value, __ATOMIC_ACQ_REL, scope);
        }
#endif
    };

// Not CUDA-only: ``Reduce``'s device expansion emits ``dace::stridedIterator`` for a strided
// segmented reduce, and that expansion serves both backends.
#if defined(__CUDACC__) || defined(__HIPCC__)
    struct StridedIteratorHelper {
        explicit StridedIteratorHelper(size_t stride) : stride(stride) {}
        size_t stride;

        __host__ __device__ __forceinline__ size_t operator()(const size_t &index) const { return index * stride; }
    };

    inline auto stridedIterator(size_t stride) {
#ifdef DACE_THRUST_ITERATORS
        thrust::counting_iterator
#else
        gpucub::CountingInputIterator
#endif
            <int>
                counting_iterator(0);
        StridedIteratorHelper conversion_op(stride);
#ifdef DACE_THRUST_ITERATORS
        thrust::transform_iterator<decltype(conversion_op), decltype(counting_iterator)> itr(counting_iterator,
                                                                                             conversion_op);
#else
        gpucub::TransformInputIterator<int, decltype(conversion_op), decltype(counting_iterator)> itr(counting_iterator,
                                                                                                      conversion_op);
#endif

        return itr;
    }
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
    // The lane-xor shuffle of one value. The vendor intrinsics take arithmetic types only, so a complex value
    // shuffles its real and imaginary parts.
    template <typename T>
    DACE_DFI T warp_shfl_xor(T v, int lane_mask) {
#if defined(__CUDACC__)
        return __shfl_xor_sync(0xffffffff, v, lane_mask);
#else
        return __shfl_xor(v, lane_mask);
#endif
    }

#ifdef DACE_THRUST_COMPLEX
    template <typename T>
    DACE_DFI thrust::complex<T> warp_shfl_xor(thrust::complex<T> v, int lane_mask) {
        return thrust::complex<T>(warp_shfl_xor(v.real(), lane_mask), warp_shfl_xor(v.imag(), lane_mask));
    }
#endif
#endif

#if defined(__CUDACC__)
    template <ReductionType REDTYPE, typename T>
    struct warpReduce {
        static DACE_DFI T reduce(T v) {
            for (int i = 1; i < 32; i = i * 2)
                v = _wcr_fixed<REDTYPE, T>()(v, warp_shfl_xor(v, i));
            return v;
        }

        template <int NUM_MW>
        static DACE_DFI T mini_reduce(T v) {
            for (int i = 1; i < NUM_MW; i = i * 2)
                v = _wcr_fixed<REDTYPE, T>()(v, warp_shfl_xor(v, i));
            return v;
        }
    };
#elif defined(__HIPCC__)
    template <ReductionType REDTYPE, typename T>
    struct warpReduce {
        static DACE_DFI T reduce(T v) {
            for (int i = 1; i < warpSize; i = i * 2)
                v = _wcr_fixed<REDTYPE, T>()(v, warp_shfl_xor(v, i));
            return v;
        }

        template <int NUM_MW>
        static DACE_DFI T mini_reduce(T v) {
            for (int i = 1; i < NUM_MW; i = i * 2)
                v = _wcr_fixed<REDTYPE, T>()(v, warp_shfl_xor(v, i));
            return v;
        }
    };
#endif

}  // namespace dace

#endif  // __DACE_REDUCTION_H
