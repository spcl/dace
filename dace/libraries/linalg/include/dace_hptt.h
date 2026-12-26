// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <hptt.h>

#include <complex>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace dace {

    namespace linalg {

        namespace {

            // This program's HPTT plans of element type `T`, made under one lock. Internal linkage, as
            // `dace::fft::Plans`: a static with external linkage is one object per process, shared by every loaded
            // program. A plan is a `shared_ptr`, so the plans go when the program unloads.
            template <typename T>
            struct HpttPlans {
                std::mutex mutex;
                std::map<std::vector<long long>, std::shared_ptr<hptt::Transpose<T>>> plans;
            };

            template <typename T>
            HpttPlans<T> &HpttPlanCache() {
                static HpttPlans<T> cache;
                return cache;
            }

            // Appends the bits of `value` (real, or both parts of a complex) to `key`.
            inline void HpttKeyValue(std::vector<long long> &key, double value) {
                long long bits;
                std::memcpy(&bits, &value, sizeof(bits));
                key.push_back(bits);
            }
            template <typename R>
            inline void HpttKeyValue(std::vector<long long> &key, std::complex<R> value) {
                HpttKeyValue(key, double(value.real()));
                HpttKeyValue(key, double(value.imag()));
            }

        }  // namespace

        // `b = alpha * permute(a, perm) + beta * b`, row-major, as `?TensorTranspose` computes it, with the plan made
        // once per layout: `?TensorTranspose` makes and frees a plan on every call. A plan holds its operands'
        // addresses, so a call sets them before it executes; inside a parallel region each thread keeps its own plans
        // for that reason.
        template <typename T>
        void HpttTranspose(const int *perm, int dim, T alpha, const T *a, const int *size, const int *outer_a, T beta,
                           T *b, const int *outer_b, int threads) {
            std::vector<long long> key;
            key.reserve(4 * dim + 10);
            key.push_back(dim);
            for (const int *field : {perm, size, outer_a, outer_b})
                key.insert(key.end(), field, field + dim);
            HpttKeyValue(key, alpha);
            HpttKeyValue(key, beta);
            key.push_back(threads);
            // HPTT's kernels may depend on the operands' alignment, not on the addresses themselves
            key.push_back((long long)(reinterpret_cast<std::uintptr_t>(a) % 64));
            key.push_back((long long)(reinterpret_cast<std::uintptr_t>(b) % 64));
#ifdef _OPENMP
            key.push_back(omp_in_parallel() ? omp_get_thread_num() : -1);
#endif
            HpttPlans<T> &cache = HpttPlanCache<T>();
            std::shared_ptr<hptt::Transpose<T>> plan;
            {
                std::lock_guard<std::mutex> lock(cache.mutex);
                typename std::map<std::vector<long long>, std::shared_ptr<hptt::Transpose<T>>>::iterator found =
                    cache.plans.find(key);
                if (found == cache.plans.end()) {
                    plan = hptt::create_plan(perm, dim, alpha, a, size, outer_a, beta, b, outer_b, hptt::ESTIMATE,
                                             threads, nullptr, true);
                    cache.plans.emplace(key, plan);
                } else {
                    plan = found->second;
                }
            }
            plan->setInputPtr(a);
            plan->setOutputPtr(b);
            plan->execute();
        }

    }  // namespace linalg

}  // namespace dace
