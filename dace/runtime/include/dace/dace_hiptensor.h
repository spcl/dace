// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// hipTensor mirrors the cuTENSOR v2 surface call for call -- descriptor, permutation, plan
// preference, plan, execute, destroy -- so the expansion body is shared and only the names differ.
// The one genuine divergence is the data type: cuTENSOR takes the CUDA-wide ``cudaDataType``,
// hipTensor takes its own ``hiptensorDataType_t`` (``HIPTENSOR_R_32F``, not ``HIP_R_32F``), which
// is why the type map lives per environment rather than being shared.
#include <hip/hip_runtime.h>
#include <hiptensor/hiptensor.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <optional>

namespace dace {
    namespace linalg {

        static void CheckHipTensorError(hiptensorStatus_t const &status) {
            if (status != HIPTENSOR_STATUS_SUCCESS) {
                throw std::runtime_error("hipTensor failed with error code: " +
                                         std::string(hiptensorGetErrorString(status)));
            }
        }

        // Largest power-of-two byte alignment of ``ptr``, at most 256: the most a tensor descriptor may
        // promise for it. An operand at an element offset into its array is only element-aligned.
        static uint32_t OperandAlignment(const void *ptr) {
            const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
            return static_cast<uint32_t>(std::min<uintptr_t>(256, address & (~address + 1)));
        }

        static hiptensorHandle_t CreateHipTensorHandle() {
            hiptensorHandle_t handle;
            CheckHipTensorError(hiptensorCreate(&handle));
            return handle;
        }

        class HipTensorHandle {
        public:
            HipTensorHandle() = default;
            HipTensorHandle(HipTensorHandle const &) = delete;

            hiptensorHandle_t &Get() {
                if (!handle_) {
                    handle_ = CreateHipTensorHandle();
                }
                return *handle_;
            }

            ~HipTensorHandle() {
                if (handle_)
                    hiptensorDestroy(*handle_);
            }

            HipTensorHandle &operator=(HipTensorHandle const &) = delete;

            std::optional<hiptensorHandle_t> handle_;
        };

    }  // namespace linalg
}  // namespace dace
