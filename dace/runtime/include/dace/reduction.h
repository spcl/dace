// Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
#ifndef __DACE_REDUCTION_H
#define __DACE_REDUCTION_H

#include <atomic>
#include <cstdint>
#include <type_traits>

#include "types.h"
#include "vector.h"
#include "math.h"  // for ::min, ::max

#ifdef __CUDACC__
#if __has_include(<cub/cub.cuh>)
    #include <cub/cub.cuh>
    #include <thrust/iterator/counting_iterator.h>
    #include <thrust/iterator/transform_iterator.h>
    // The cub iterators are deprecated in favour of these, and warn from CCCL 2.8 on (CUDA 12.8).
    // Only the bundled cub predates thrust here, so that fallback keeps the cub spelling.
    #define DACE_THRUST_ITERATORS
#else
    #include "../../../external/cub/cub/device/device_segmented_reduce.cuh"
    #include "../../../external/cub/cub/device/device_reduce.cuh"
    #include "../../../external/cub/cub/block/block_reduce.cuh"
    #include "../../../external/cub/cub/iterator/counting_input_iterator.cuh"
    #include "../../../external/cub/cub/iterator/transform_input_iterator.cuh"
#endif
#endif

#if defined(__CUDACC__) && !defined(__HIPCC__)
    #include <cuda/atomic>  // Acquire-release updates (wcr_acq_rel)
#endif

#ifdef __HIPCC__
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

namespace dace {

    // Internal type. See below for wcr_fixed external type, which selects
    // the implementation according to T's properties.
    template <ReductionType REDTYPE, typename T>
    struct _wcr_fixed
    {
        static DACE_HDFI T reduce_atomic(T *ptr, const T& value);

        DACE_HDFI T operator()(const T &a, const T &b) const;
    };


#if defined(__cpp_lib_atomic_ref) && __cpp_lib_atomic_ref >= 201806L
    /// Whether the CPU updates ``T`` atomically without a lock (``std::atomic_ref`` needs a trivially copyable type)
    template <typename T, bool = std::is_trivially_copyable<T>::value>
    struct _cpu_lock_free : std::false_type {};
    template <typename T>
    struct _cpu_lock_free<T, true> : std::bool_constant<std::atomic_ref<T>::is_always_lock_free> {};
#endif

    /// An atomic update with ``wcr`` on the CPU: a compare-and-swap loop where the CPU updates ``T`` without a lock,
    /// a critical section (one lock for all updates of the program) otherwise. Relaxed: acquire-release updates add
    /// fences around it (``wcr_acq_rel``).
    template <typename T, typename WCR>
    inline T _cpu_atomic_update(WCR wcr, T *ptr, const T& value) {
        #if defined(__cpp_lib_atomic_ref) && __cpp_lib_atomic_ref >= 201806L
            if constexpr (_cpu_lock_free<T>::value) {
                std::atomic_ref<T> ref(*ptr);
                T old = ref.load(std::memory_order_relaxed);
                while (!ref.compare_exchange_weak(old, wcr(old, value), std::memory_order_relaxed)) {}
                return old;
            } else
        #endif
        {
            T old;
            #pragma omp critical
            {
                old = *ptr;
                *ptr = wcr(old, value);
            }
            return old;
        }
    }

    // Custom reduction with a lambda function
    template <typename T>
    struct wcr_custom {
        template <typename WCR>
        static DACE_HDFI T reduce_atomic(WCR wcr, T *ptr, const T& value) {
            // The slowest kind of atomic operations (locked/compare-and-swap),
            // this should only happen in case of unrecognized lambdas
            T old;
            #ifdef DACE_USE_GPU_ATOMICS
                // Adapted from CUDA's pre-v8.0 double atomicAdd implementation
                T assumed;
                old = *ptr;
                do {
                    assumed = old;
                    old = atomicCAS(ptr, assumed, wcr(assumed, value));
                } while (assumed != old);
            #else
                old = _cpu_atomic_update(wcr, ptr, value);
            #endif

            return old;
        }

        // Non-conflicting version --> no critical section
        template <typename WCR>
        static DACE_HDFI T reduce(WCR wcr, T *ptr, const T& value) {
            T old = *ptr;
            *ptr = wcr(old, value);
            return old;
        }
    };

    // Specialization of CAS for float and double
    template <>
    struct wcr_custom<float> {
        template <typename WCR>
        static DACE_HDFI float reduce_atomic(WCR wcr, float *ptr, const float& value) {
            // The slowest kind of atomic operations (locked/compare-and-swap),
            // this should only happen in case of unrecognized lambdas
            #ifdef DACE_USE_GPU_ATOMICS
                // Adapted from CUDA's pre-v8.0 double atomicAdd implementation
                auto *iptr = reinterpret_cast<int *>(ptr);
                int old = *iptr, assumed;
                do {
                    assumed = old;
                    old = atomicCAS(iptr, assumed,
                        __float_as_int(wcr(__int_as_float(assumed), value)));
                } while (assumed != old);
                return __int_as_float(old);
            #else
                return _cpu_atomic_update(wcr, ptr, value);
            #endif
        }

        // Non-conflicting version --> no critical section
        template <typename WCR>
        static DACE_HDFI float reduce(WCR wcr, float *ptr, const float& value) {
            float old = *ptr;
            *ptr = wcr(old, value);
            return old;
        }
    };

    template <>
    struct wcr_custom<double> {
        template <typename WCR>
        static DACE_HDFI double reduce_atomic(WCR wcr, double *ptr, const double& value) {
            // The slowest kind of atomic operations (locked/compare-and-swap),
            // this should only happen in case of unrecognized lambdas
            #ifdef DACE_USE_GPU_ATOMICS
                // Adapted from CUDA's pre-v8.0 double atomicAdd implementation
                auto *iptr = reinterpret_cast<unsigned long long *>(ptr);
                unsigned long long old = *iptr, assumed;  // The bits of the double, not its value
                do {
                    assumed = old;
                    old = atomicCAS(
                        iptr, assumed,
                        __double_as_longlong(
                                wcr(__longlong_as_double(assumed),
                                    value)));
                } while (assumed != old);
                return __longlong_as_double(old);
            #else
                return _cpu_atomic_update(wcr, ptr, value);
            #endif
        }

        // Non-conflicting version --> no critical section
        template <typename WCR>
        static DACE_HDFI double reduce(WCR wcr, double *ptr, const double& value) {
            double old = *ptr;
            *ptr = wcr(old, value);
            return old;
        }
    };
    // End of specialization

#if defined(DACE_USE_GPU_ATOMICS)
    /// The types that GPU atomic functions take for ``T``: they have ``long long`` and ``unsigned long long`` overloads,
    /// but not ``long`` and ``unsigned long`` (``int64_t`` and ``uint64_t`` on Linux)
    template <typename T>
    struct _gpu_atomic {
        using type = T;  // For minimum and maximum
        using bits = T;  // For bitwise operations and exchange, which have no signed 64-bit overloads
    };
    template <>
    struct _gpu_atomic<long> {
        using type = std::conditional_t<sizeof(long) == 8, long long, int>;
        using bits = std::conditional_t<sizeof(long) == 8, unsigned long long, int>;
    };
    template <>
    struct _gpu_atomic<unsigned long> {
        using type = std::conditional_t<sizeof(long) == 8, unsigned long long, unsigned int>;
        using bits = type;
    };
    template <>
    struct _gpu_atomic<long long> {
        using type = long long;
        using bits = unsigned long long;
    };
#endif

    template <typename T>
    struct _wcr_fixed<ReductionType::Sum, T> {

        static DACE_HDFI T reduce_atomic(T *ptr, const T& value) {
            #ifdef DACE_USE_GPU_ATOMICS
                return atomicAdd(ptr, value);
            #elif defined (_OPENMP) && _OPENMP >= 201107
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
                return T(0); // Unsupported
            #endif
        }

        DACE_HDFI T operator()(const T &a, const T &b) const { return a + b; }
    };

// Implementation of double atomicAdd for CUDA architectures prior to 6.0
#if defined(DACE_USE_GPU_ATOMICS) && !defined(DACE_USE_GPU_DOUBLE_ATOMICS)
    template <>
    struct _wcr_fixed<ReductionType::Sum, double> {

        static DACE_HDFI double reduce_atomic(double *ptr, const double& value) {
            auto *address_as_ull = reinterpret_cast<unsigned long long *>(ptr);
            unsigned long long int old = *address_as_ull, assumed;
            do {
                assumed = old;
                old = atomicCAS(address_as_ull, assumed,
                __double_as_longlong(value + __longlong_as_double(assumed)));
            } while (assumed != old);
            return __longlong_as_double(old);
        }

        DACE_HDFI double operator()(const double &a, const double &b) const { return a + b; }
    };
#endif

#if defined(DACE_USE_GPU_ATOMICS)
    template <>
    struct _wcr_fixed<ReductionType::Sum, int64_t> {

        static DACE_HDFI int64_t reduce_atomic(int64_t *ptr, const int64_t& value) {
            return _wcr_fixed<ReductionType::Sum, unsigned long long>::reduce_atomic(
                reinterpret_cast<unsigned long long *>(ptr),
                static_cast<unsigned long long>(value));
        }

        DACE_HDFI int64_t operator()(const int64_t &a, const int64_t &b) const { return a + b; }
    };

    template <>
    struct _wcr_fixed<ReductionType::Sum, uint64_t> {

        static DACE_HDFI uint64_t reduce_atomic(uint64_t *ptr, const uint64_t& value) {
            return _wcr_fixed<ReductionType::Sum, unsigned long long>::reduce_atomic(
                reinterpret_cast<unsigned long long *>(ptr),
                static_cast<unsigned long long>(value));
        }

        DACE_HDFI uint64_t operator()(const uint64_t &a, const uint64_t &b) const { return a + b; }
    };
#endif

    template <typename T>
    struct _wcr_fixed<ReductionType::Product, T> {

        static DACE_HDFI T reduce_atomic(T *ptr, const T& value) {
            #ifdef DACE_USE_GPU_ATOMICS
                return wcr_custom<T>::reduce_atomic(
                    _wcr_fixed<ReductionType::Product, T>(), ptr, value);
            #elif defined (_OPENMP) && _OPENMP >= 201107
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
                return T(0); // Unsupported
            #endif
        }


        DACE_HDFI T operator()(const T &a, const T &b) const { return a * b; }
    };

    template <typename T>
    struct _wcr_fixed<ReductionType::Min, T> {

        static DACE_HDFI T reduce_atomic(T *ptr, const T& value) {
            #ifdef DACE_USE_GPU_ATOMICS
                using A = typename _gpu_atomic<T>::type;
                return T(atomicMin(reinterpret_cast<A *>(ptr), A(value)));
            #else
                return wcr_custom<T>::reduce_atomic(
                    _wcr_fixed<ReductionType::Min, T>(), ptr, value);
            #endif
        }


        DACE_HDFI T operator()(const T &a, const T &b) const { return ::min(a, b); }
    };

    template <typename T>
    struct _wcr_fixed<ReductionType::Max, T> {

        static DACE_HDFI T reduce_atomic(T *ptr, const T& value) {
            #ifdef DACE_USE_GPU_ATOMICS
                using A = typename _gpu_atomic<T>::type;
                return T(atomicMax(reinterpret_cast<A *>(ptr), A(value)));
            #else
                return wcr_custom<T>::reduce_atomic(
                    _wcr_fixed<ReductionType::Max, T>(), ptr, value);
            #endif
        }


        DACE_HDFI T operator()(const T &a, const T &b) const { return ::max(a, b); }
    };

    // Specialization for floating point types
    template <>
    struct _wcr_fixed<ReductionType::Min, float> {

        static DACE_HDFI float reduce_atomic(float *ptr, const float& value) {
            return wcr_custom<float>::reduce_atomic(
                _wcr_fixed<ReductionType::Min, float>(), ptr, value);
        }


        DACE_HDFI float operator()(const float &a, const float &b) const { return ::min(a, b); }
    };

    template <>
    struct _wcr_fixed<ReductionType::Max, float> {

        static DACE_HDFI float reduce_atomic(float *ptr, const float& value) {
            return wcr_custom<float>::reduce_atomic(
                _wcr_fixed<ReductionType::Max, float>(), ptr, value);
        }

        DACE_HDFI float operator()(const float &a, const float &b) const { return ::max(a, b); }
    };

    template <>
    struct _wcr_fixed<ReductionType::Min, double> {

        static DACE_HDFI double reduce_atomic(double *ptr, const double& value) {
            return wcr_custom<double>::reduce_atomic(
                _wcr_fixed<ReductionType::Min, double>(), ptr, value);
        }


        DACE_HDFI double operator()(const double &a, const double &b) const { return ::min(a, b); }
    };

    template <>
    struct _wcr_fixed<ReductionType::Max, double> {

        static DACE_HDFI double reduce_atomic(double *ptr, const double& value) {
            return wcr_custom<double>::reduce_atomic(
                _wcr_fixed<ReductionType::Max, double>(), ptr, value);
        }

        DACE_HDFI double operator()(const double &a, const double &b) const { return ::max(a, b); }
    };
    // End of specialization

    template <typename T>
    struct _wcr_fixed<ReductionType::Logical_And, T> {

        static DACE_HDFI T reduce_atomic(T *ptr, const T& value) {
            #ifdef DACE_USE_GPU_ATOMICS
                return atomicAnd(ptr, value ? T(1) : T(0));
            #elif defined (_OPENMP) && _OPENMP >= 201107
                T old;
                T val = (value ? T(1) : T(0));
                #pragma omp atomic capture
                {
                    old = *ptr;
                    *ptr &= val;
                }
                return old;
            #else
                T val = (value ? T(1) : T(0));
                #pragma omp atomic
                *ptr &= val;
                return T(0); // Unsupported
            #endif
        }


        DACE_HDFI T operator()(const T &a, const T &b) const { return a && b; }
    };

    template <typename T>
    struct _wcr_fixed<ReductionType::Bitwise_And, T> {

        static DACE_HDFI T reduce_atomic(T *ptr, const T& value) {
            #ifdef DACE_USE_GPU_ATOMICS
                using A = typename _gpu_atomic<T>::bits;
                return T(atomicAnd(reinterpret_cast<A *>(ptr), A(value)));
            #elif defined (_OPENMP) && _OPENMP >= 201107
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
                return T(0); // Unsupported
            #endif
        }


        DACE_HDFI T operator()(const T &a, const T &b) const { return a & b; }
    };

    template <typename T>
    struct _wcr_fixed<ReductionType::Logical_Or, T> {

        static DACE_HDFI T reduce_atomic(T *ptr, const T& value) {
            #ifdef DACE_USE_GPU_ATOMICS
                return atomicOr(ptr, value ? T(1) : T(0));
            #elif defined (_OPENMP) && _OPENMP >= 201107
                T old;
                T val = (value ? T(1) : T(0));
                #pragma omp atomic capture
                {
                    old = *ptr;
                    *ptr |= val;
                }
                return old;
            #else
                T val = (value ? T(1) : T(0));
                #pragma omp atomic
                *ptr |= val;
                return T(0); // Unsupported
            #endif
        }


        DACE_HDFI T operator()(const T &a, const T &b) const { return a || b; }
    };

    template <typename T>
    struct _wcr_fixed<ReductionType::Bitwise_Or, T> {

        static DACE_HDFI T reduce_atomic(T *ptr, const T& value) {
            #ifdef DACE_USE_GPU_ATOMICS
                using A = typename _gpu_atomic<T>::bits;
                return T(atomicOr(reinterpret_cast<A *>(ptr), A(value)));
            #elif defined (_OPENMP) && _OPENMP >= 201107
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
                return T(0); // Unsupported
            #endif
        }


        DACE_HDFI T operator()(const T &a, const T &b) const { return a | b; }
    };

    template <typename T>
    struct _wcr_fixed<ReductionType::Logical_Xor, T> {

        static DACE_HDFI T reduce_atomic(T *ptr, const T& value) {
            #ifdef DACE_USE_GPU_ATOMICS
                return atomicXor(ptr, value ? T(1) : T(0));
            #elif defined (_OPENMP) && _OPENMP >= 201107
                T old;
                T val = (value ? T(1) : T(0));
                #pragma omp atomic capture
                {
                    old = *ptr;
                    *ptr ^= val;
                }
                return old;
            #else
                T val = (value ? T(1) : T(0));
                #pragma omp atomic
                *ptr ^= val;
                return T(0); // Unsupported
            #endif
        }


        DACE_HDFI T operator()(const T &a, const T &b) const { return a != b; }
    };

    template <typename T>
    struct _wcr_fixed<ReductionType::Bitwise_Xor, T> {

        static DACE_HDFI T reduce_atomic(T *ptr, const T& value) {
            #ifdef DACE_USE_GPU_ATOMICS
                using A = typename _gpu_atomic<T>::bits;
                return T(atomicXor(reinterpret_cast<A *>(ptr), A(value)));
            #elif defined (_OPENMP) && _OPENMP >= 201107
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
                return T(0); // Unsupported
            #endif
        }


        DACE_HDFI T operator()(const T &a, const T &b) const { return a ^ b; }
    };

    template <typename T>
    struct _wcr_fixed<ReductionType::Exchange, T> {

        static DACE_HDFI T reduce_atomic(T *ptr, const T& value) {
            #ifdef DACE_USE_GPU_ATOMICS
                using A = typename _gpu_atomic<T>::bits;
                return T(atomicExch(reinterpret_cast<A *>(ptr), A(value)));
            #else
                return _cpu_atomic_update([](const T &, const T &b) { return b; }, ptr, value);
            #endif
        }

        DACE_HDFI T operator()(const T &a, const T &b) const { return b; }
    };

    //////////////////////////////////////////////////////////////////////////

    // Specialization that regresses to critical section / locked update for
    // unsupported types
    template<typename T>
    using EnableIfScalar = typename std::enable_if<std::is_scalar<T>::value>::type;

    // Any vector type that is not of length 1, or struct/complex types
    // do not support atomics. In these cases, we regress to locked updates.
    template <ReductionType REDTYPE, typename T, typename SFINAE = void>
    struct wcr_fixed
    {
        static DACE_HDFI T reduce(T *ptr, const T& value)
        {
            T old = *ptr;
            *ptr = _wcr_fixed<REDTYPE, T>()(old, value);
            return old;
        }

        static DACE_HDFI T reduce_atomic(T *ptr, const T& value)
        {
            return wcr_custom<T>::template reduce_atomic<decltype(_wcr_fixed<REDTYPE, T>())>(
                _wcr_fixed<REDTYPE, T>(), ptr, value);
        }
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
    struct wcr_fixed<REDTYPE, T, EnableIfScalar<T> >
    {
        static DACE_HDFI T reduce(T *ptr, const T& value)
        {
            T old = *ptr;
            *ptr = _wcr_fixed<REDTYPE, T>()(old, value);
            return old;
        }

        static DACE_HDFI T reduce_atomic(T *ptr, const T& value)
        {
            return _wcr_fixed<REDTYPE, T>::reduce_atomic(ptr, value);
        }

        /**
         * The reduction of ``value`` over the threads of a warp (all of them active), for updates that the threads
         * combine before one of them applies the result (see ``warp_whole``).
         */
        static DACE_HDFI T warp_combine(T value)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && !defined(__HIPCC__)
            __DACE_UNROLL
            for (int offset = 16; offset > 0; offset >>= 1)
                value = _wcr_fixed<REDTYPE, T>()(value, __shfl_xor_sync(0xffffffffu, value, offset));
#endif
            return value;
        }

        DACE_HDFI T operator()(const T &a, const T &b) const
        {
            return _wcr_fixed<REDTYPE, T>()(a, b);
        }

        // Vector -> Scalar versions
        template <int N>
        static DACE_HDFI T vreduce(T *ptr, const dace::vec<T, N>& value)
        {
            T old = *ptr;

            T scal = value[0];
            __DACE_UNROLL
            for (int i = 1; i < N; ++i)
              scal = _wcr_fixed<REDTYPE, T>()(scal, value[i]);

            *ptr = _wcr_fixed<REDTYPE, T>()(old, scal);
            return old;
        }

        template <int N>
        static DACE_HDFI T vreduce_atomic(T *ptr, const dace::vec<T, N>& value)
        {
            T scal = value[0];
            __DACE_UNROLL
            for (int i = 1; i < N; ++i)
              scal = _wcr_fixed<REDTYPE, T>()(scal, value[i]);

            return _wcr_fixed<REDTYPE, T>::reduce_atomic(ptr, scal);
        }
    };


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
                if constexpr (BLOCK) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
                else __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            #else
                std::atomic_thread_fence(std::memory_order_release);
            #endif
        }

        static DACE_HDFI void acquire() {
            #if defined(__CUDA_ARCH__)
                ::cuda::atomic_thread_fence(::cuda::memory_order_acquire, SCOPE);
            #elif defined(__HIP_DEVICE_COMPILE__)
                if constexpr (BLOCK) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
                else __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            #else
                std::atomic_thread_fence(std::memory_order_acquire);
            #endif
        }

        /// Any atomic update (a callable that performs it and returns the old value), between fences
        template <typename UPDATE>
        static DACE_HDFI auto fenced(UPDATE&& update) {
            release();
            auto old = update();
            acquire();
            return old;
        }

        /// A built-in reduction: one acquire-release atomic instruction where the GPU has it
        template <ReductionType REDTYPE, typename T>
        static DACE_HDFI T fixed(T *ptr, const T& value) {
            #if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
                constexpr bool integer = std::is_integral<T>::value && !std::is_same<T, bool>::value &&
                                         (sizeof(T) == 4 || sizeof(T) == 8);
                constexpr bool floating = std::is_same<T, float>::value || std::is_same<T, double>::value;
                if constexpr ((REDTYPE == ReductionType::Sum && (integer || floating)) ||
                              (integer && (REDTYPE == ReductionType::Min || REDTYPE == ReductionType::Max ||
                                           REDTYPE == ReductionType::Bitwise_And ||
                                           REDTYPE == ReductionType::Bitwise_Or ||
                                           REDTYPE == ReductionType::Bitwise_Xor ||
                                           REDTYPE == ReductionType::Exchange))) {
                    return native<REDTYPE>(ptr, value);
                }
            #endif
            return fenced([&] { return wcr_fixed<REDTYPE, T>::reduce_atomic(ptr, value); });
        }

    private:
        #if defined(__CUDACC__) && !defined(__HIPCC__)
            static constexpr ::cuda::thread_scope SCOPE = BLOCK ? ::cuda::thread_scope_block
                                                                : ::cuda::thread_scope_device;
        #endif

        #if defined(__CUDA_ARCH__)
            template <ReductionType REDTYPE, typename T>
            static __device__ __forceinline__ T native(T *ptr, const T& value) {
                ::cuda::atomic_ref<T, SCOPE> ref(*ptr);
                constexpr auto order = ::cuda::memory_order_acq_rel;
                if constexpr (REDTYPE == ReductionType::Sum) return ref.fetch_add(value, order);
                else if constexpr (REDTYPE == ReductionType::Min) return ref.fetch_min(value, order);
                else if constexpr (REDTYPE == ReductionType::Max) return ref.fetch_max(value, order);
                else if constexpr (REDTYPE == ReductionType::Bitwise_And) return ref.fetch_and(value, order);
                else if constexpr (REDTYPE == ReductionType::Bitwise_Or) return ref.fetch_or(value, order);
                else if constexpr (REDTYPE == ReductionType::Bitwise_Xor) return ref.fetch_xor(value, order);
                else return ref.exchange(value, order);
            }
        #elif defined(__HIP_DEVICE_COMPILE__)
            template <ReductionType REDTYPE, typename T>
            static __device__ __forceinline__ T native(T *ptr, const T& value) {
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
                else return __hip_atomic_exchange(ptr, value, __ATOMIC_ACQ_REL, scope);
            }
        #endif
    };


#ifdef __CUDACC__
    struct StridedIteratorHelper {
	explicit StridedIteratorHelper(size_t stride)
	    : stride(stride) {}
	size_t stride;

	__host__ __device__ __forceinline__
	size_t operator()(const size_t &index) const {
	    return index * stride;
	}
    };

    inline auto stridedIterator(size_t stride) {
        #ifdef DACE_THRUST_ITERATORS
        thrust::counting_iterator
        #else
        cub::CountingInputIterator
        #endif
        <int> counting_iterator(0);
        StridedIteratorHelper conversion_op(stride);
        #ifdef DACE_THRUST_ITERATORS
        thrust::transform_iterator<decltype(conversion_op), decltype(counting_iterator)> itr(counting_iterator, conversion_op);
        #else
        cub::TransformInputIterator<int, decltype(conversion_op), decltype(counting_iterator)> itr(counting_iterator, conversion_op);
        #endif

        return itr;
    }
#endif

#if defined(__CUDACC__)
    template <ReductionType REDTYPE, typename T>
    struct warpReduce {
        static DACE_DFI T reduce(T v)
        {
            for (int i = 1; i < 32; i = i * 2)
                v = _wcr_fixed<REDTYPE, T>()(v, __shfl_xor_sync(0xffffffff, v, i));
            return v;
        }

        template<int NUM_MW>
        static DACE_DFI T mini_reduce(T v)
        {
            for (int i = 1; i < NUM_MW; i = i * 2)
                v = _wcr_fixed<REDTYPE, T>()(v, __shfl_xor_sync(0xffffffff, v, i));
            return v;
        }
    };
#elif defined(__HIPCC__)
    template <ReductionType REDTYPE, typename T>
    struct warpReduce {
        static DACE_DFI T reduce(T v)
        {
            for (int i = 1; i < warpSize; i = i * 2)
                v = _wcr_fixed<REDTYPE, T>()(v, __shfl_xor(v, i));
            return v;
        }

        template<int NUM_MW>
        static DACE_DFI T mini_reduce(T v)
        {
            for (int i = 1; i < NUM_MW; i = i * 2)
                v = _wcr_fixed<REDTYPE, T>()(v, __shfl_xor(v, i));
            return v;
        }
    };
#endif

}  // namespace dace


#endif  // __DACE_REDUCTION_H
