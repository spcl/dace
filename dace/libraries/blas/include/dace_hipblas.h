// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>  // for __float2half
#define HIPBLAS_V2         // hipComplex / hipDoubleComplex
#if __has_include(<hipblas/hipblas.h>)
#include <hipblas/hipblas.h>
#else
#include <hipblas.h>
#endif

#include <cstddef>    // size_t
#include <stdexcept>  // std::runtime_error
#include <string>     // std::to_string
#include <optional>

namespace dace {

    namespace blas {

        // A function, not a macro: CPF's standalone output may contain no preprocessor definitions.
        static void CheckHipError(hipError_t const status, char const *call) {
            if (status != hipSuccess) {
                throw std::runtime_error(std::string(call) + " failed: " + hipGetErrorString(status));
            }
        }

        static void CheckHipblasError(hipblasStatus_t const &status) {
            if (status != HIPBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("hipBLAS failed with error code: " + std::to_string(status));
            }
        }

        // Whether the GPU runtime still answers. At process exit it may already be unloading; a handle is then the
        // driver's to reclaim, and destroying it would fail or reach into a runtime that is gone.
        static bool GpuRuntimeAlive() {
            int device = 0;
            return hipGetDevice(&device) == hipSuccess;
        }

        static hipblasHandle_t CreateHipblasHandle() {
            hipblasHandle_t handle;
            CheckHipblasError(hipblasCreate(&handle));
            return handle;
        }

        /**
         * Class for HIPBLAS constants. Contains preallocated values for zero, one,
         * custom alpha and custom beta values.
         **/
        class _HipblasConstants {
        public:
            __half const *HalfZero() const { return (__half *)zero_; }
            float const *FloatZero() const { return (float *)zero_; }
            double const *DoubleZero() const { return (double *)zero_; }
            hipComplex const *Complex64Zero() const { return (hipComplex *)zero_; }
            hipDoubleComplex const *Complex128Zero() const { return (hipDoubleComplex *)zero_; }
            __half const *HalfPone() const { return half_pone_; }
            float const *FloatPone() const { return float_pone_; }
            double const *DoublePone() const { return double_pone_; }
            hipComplex const *Complex64Pone() const { return complex64_pone_; }
            hipDoubleComplex const *Complex128Pone() const { return complex128_pone_; }

            __half *HalfAlpha() const { return (__half *)custom_alpha_; }
            float *FloatAlpha() const { return (float *)custom_alpha_; }
            double *DoubleAlpha() const { return (double *)custom_alpha_; }
            hipComplex *Complex64Alpha() const { return (hipComplex *)custom_alpha_; }
            hipDoubleComplex *Complex128Alpha() const { return (hipDoubleComplex *)custom_alpha_; }

            __half *HalfBeta() const { return (__half *)custom_beta_; }
            float *FloatBeta() const { return (float *)custom_beta_; }
            double *DoubleBeta() const { return (double *)custom_beta_; }
            hipComplex *Complex64Beta() const { return (hipComplex *)custom_beta_; }
            hipDoubleComplex *Complex128Beta() const { return (hipDoubleComplex *)custom_beta_; }

            _HipblasConstants() {
                // Allocate constant zero with the largest used size
                CheckHipError(hipMalloc(&zero_, sizeof(hipDoubleComplex) * 1), "hipMalloc");
                CheckHipError(hipMemset(zero_, 0, sizeof(hipDoubleComplex) * 1), "hipMemset");

                // Allocate constant one
                CheckHipError(hipMalloc(&half_pone_, sizeof(__half) * 1), "hipMalloc");
                __half half_pone = __float2half(1.0f);
                CheckHipError(hipMemcpy(half_pone_, &half_pone, sizeof(__half) * 1, hipMemcpyHostToDevice),
                              "hipMemcpy");
                CheckHipError(hipMalloc(&float_pone_, sizeof(float) * 1), "hipMalloc");
                float float_pone = 1.0f;
                CheckHipError(hipMemcpy(float_pone_, &float_pone, sizeof(float) * 1, hipMemcpyHostToDevice),
                              "hipMemcpy");
                CheckHipError(hipMalloc(&double_pone_, sizeof(double) * 1), "hipMalloc");
                double double_pone = 1.0;
                CheckHipError(hipMemcpy(double_pone_, &double_pone, sizeof(double) * 1, hipMemcpyHostToDevice),
                              "hipMemcpy");
                CheckHipError(hipMalloc(&complex64_pone_, sizeof(hipComplex) * 1), "hipMalloc");
                hipComplex complex64_pone = make_hipFloatComplex(1.0f, 0.0f);
                CheckHipError(
                    hipMemcpy(complex64_pone_, &complex64_pone, sizeof(hipComplex) * 1, hipMemcpyHostToDevice),
                    "hipMemcpy");
                CheckHipError(hipMalloc(&complex128_pone_, sizeof(hipDoubleComplex) * 1), "hipMalloc");
                hipDoubleComplex complex128_pone = make_hipDoubleComplex(1.0, 0.0);
                CheckHipError(
                    hipMemcpy(complex128_pone_, &complex128_pone, sizeof(hipDoubleComplex) * 1, hipMemcpyHostToDevice),
                    "hipMemcpy");

                // Allocate custom factors and default to zero
                CheckHipError(hipMalloc(&custom_alpha_, sizeof(hipDoubleComplex) * 1), "hipMalloc");
                CheckHipError(hipMemset(custom_alpha_, 0, sizeof(hipDoubleComplex) * 1), "hipMemset");
                CheckHipError(hipMalloc(&custom_beta_, sizeof(hipDoubleComplex) * 1), "hipMalloc");
                CheckHipError(hipMemset(custom_beta_, 0, sizeof(hipDoubleComplex) * 1), "hipMemset");
            }

            _HipblasConstants(_HipblasConstants const &) = delete;

            ~_HipblasConstants() {
                CheckHipError(hipFree(zero_), "hipFree");
                CheckHipError(hipFree(half_pone_), "hipFree");
                CheckHipError(hipFree(float_pone_), "hipFree");
                CheckHipError(hipFree(double_pone_), "hipFree");
                CheckHipError(hipFree(complex64_pone_), "hipFree");
                CheckHipError(hipFree(complex128_pone_), "hipFree");
                CheckHipError(hipFree(custom_alpha_), "hipFree");
                CheckHipError(hipFree(custom_beta_), "hipFree");
            }

            _HipblasConstants &operator=(_HipblasConstants const &) = delete;

            void CheckError(hipblasStatus_t const &status) {
                if (status != HIPBLAS_STATUS_SUCCESS) {
                    throw std::runtime_error("hipBLAS failed with error code: " + std::to_string(status));
                }
            }

            void *zero_;
            __half *half_pone_;
            float *float_pone_;
            double *double_pone_;
            hipComplex *complex64_pone_;
            hipDoubleComplex *complex128_pone_;
            void *custom_alpha_;
            void *custom_beta_;
        };

        /**
         * HIPBLAS wrapper class for DaCe. Once constructed, the class can be used to
         * get or create the HIPBLAS library handle (hipblasHandle_t), or get pre-allocated
         * constants (see ``_HipblasConstants`` class) for HIPBLAS calls. One per process,
         * like the GPU itself.
         * The class is constructed when the HIPBLAS DaCe library is used.
         **/
        class HipblasHandle {
        public:
            HipblasHandle() = default;
            HipblasHandle(HipblasHandle const &) = delete;

            hipblasHandle_t &Get() {
                if (!handle_) {
                    hipblasHandle_t handle = CreateHipblasHandle();
                    hipblasSetPointerMode(handle, HIPBLAS_POINTER_MODE_DEVICE);
                    handle_ = handle;
                }
                return *handle_;
            }

            _HipblasConstants &Constants() {
                if (!constants_)
                    constants_.emplace();
                return *constants_;
            }

            // A destructor that throws terminates the process. Teardown failures have nowhere left to go, so
            // they are dropped rather than turned into a crash that hides whatever the program computed. A handle
            // that lives across calls is destroyed at unload or at exit, where the runtime may be gone: then it is
            // left to the driver.
            ~HipblasHandle() {
                if (handle_ && GpuRuntimeAlive())
                    (void)hipblasDestroy(*handle_);
            }

            HipblasHandle &operator=(HipblasHandle const &) = delete;

            std::optional<hipblasHandle_t> handle_;
            std::optional<_HipblasConstants> constants_;
        };

    }  // namespace blas

}  // namespace dace
