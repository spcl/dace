// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
//
// ARM SVE backend of the K=1 tile-op intrinsics (sibling of dace/tile_ops/scalar.h, same
// dace::tileops signatures). Lane types: float, double, int32_t, int64_t; every other element
// type (bool, the 8 and 16 bit ones) runs a portable scalar loop. A bool mask or one-byte
// condition is widened to the lane width. Producers zero-fill inactive lanes, array writers
// skip them (RMW); see the per-function comments below for the per-op detail.
#pragma once

#include <arm_sve.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "dace/tile_ops/common.h"

#if !defined(__ARM_FEATURE_SVE)
#error Included the SVE tile-op header without SVE support
#endif

namespace dace {
    namespace tileops {

        // 32-bit-lane (f32 / s32) primitives

        // predicated contiguous load
        inline svfloat32_t sve_ld1(svbool_t pg, const float *__restrict__ p) { return svld1_f32(pg, p); }
        inline svint32_t sve_ld1(svbool_t pg, const std::int32_t *__restrict__ p) { return svld1_s32(pg, p); }
        inline svfloat64_t sve_ld1(svbool_t pg, const double *__restrict__ p) { return svld1_f64(pg, p); }
        inline svint64_t sve_ld1(svbool_t pg, const std::int64_t *__restrict__ p) { return svld1_s64(pg, p); }

        // predicated contiguous store
        inline void sve_st1(svbool_t pg, float *__restrict__ p, svfloat32_t v) { svst1_f32(pg, p, v); }
        inline void sve_st1(svbool_t pg, std::int32_t *__restrict__ p, svint32_t v) { svst1_s32(pg, p, v); }
        inline void sve_st1(svbool_t pg, double *__restrict__ p, svfloat64_t v) { svst1_f64(pg, p, v); }
        inline void sve_st1(svbool_t pg, std::int64_t *__restrict__ p, svint64_t v) { svst1_s64(pg, p, v); }

        // splat
        inline svfloat32_t sve_dup(float v) { return svdup_f32(v); }
        inline svint32_t sve_dup(std::int32_t v) { return svdup_s32(v); }
        inline svfloat64_t sve_dup(double v) { return svdup_f64(v); }
        inline svint64_t sve_dup(std::int64_t v) { return svdup_s64(v); }

        // arithmetic / min / max (don't-care inactive lanes, ``_x``)
        inline svfloat32_t sve_add(svbool_t pg, svfloat32_t a, svfloat32_t b) { return svadd_f32_x(pg, a, b); }
        inline svint32_t sve_add(svbool_t pg, svint32_t a, svint32_t b) { return svadd_s32_x(pg, a, b); }
        inline svfloat64_t sve_add(svbool_t pg, svfloat64_t a, svfloat64_t b) { return svadd_f64_x(pg, a, b); }
        inline svint64_t sve_add(svbool_t pg, svint64_t a, svint64_t b) { return svadd_s64_x(pg, a, b); }

        inline svfloat32_t sve_sub(svbool_t pg, svfloat32_t a, svfloat32_t b) { return svsub_f32_x(pg, a, b); }
        inline svint32_t sve_sub(svbool_t pg, svint32_t a, svint32_t b) { return svsub_s32_x(pg, a, b); }
        inline svfloat64_t sve_sub(svbool_t pg, svfloat64_t a, svfloat64_t b) { return svsub_f64_x(pg, a, b); }
        inline svint64_t sve_sub(svbool_t pg, svint64_t a, svint64_t b) { return svsub_s64_x(pg, a, b); }

        inline svfloat32_t sve_mul(svbool_t pg, svfloat32_t a, svfloat32_t b) { return svmul_f32_x(pg, a, b); }
        inline svint32_t sve_mul(svbool_t pg, svint32_t a, svint32_t b) { return svmul_s32_x(pg, a, b); }
        inline svfloat64_t sve_mul(svbool_t pg, svfloat64_t a, svfloat64_t b) { return svmul_f64_x(pg, a, b); }
        inline svint64_t sve_mul(svbool_t pg, svint64_t a, svint64_t b) { return svmul_s64_x(pg, a, b); }

        inline svfloat32_t sve_div(svbool_t pg, svfloat32_t a, svfloat32_t b) { return svdiv_f32_x(pg, a, b); }
        inline svint32_t sve_div(svbool_t pg, svint32_t a, svint32_t b) { return svdiv_s32_x(pg, a, b); }
        inline svfloat64_t sve_div(svbool_t pg, svfloat64_t a, svfloat64_t b) { return svdiv_f64_x(pg, a, b); }
        inline svint64_t sve_div(svbool_t pg, svint64_t a, svint64_t b) { return svdiv_s64_x(pg, a, b); }

        // FMIN/FMAX propagate NaN and pick -0 over +0; ``std::min(a,b)`` is
        // (b < a) ? b : a and ``std::max(a,b)`` is (a < b) ? b : a. Only a
        // compare-select reproduces that for fp (an operand swap does not: FMIN is
        // commutative on NaN). Integer SMIN/SMAX are already exact.
        inline svfloat32_t sve_min(svbool_t pg, svfloat32_t a, svfloat32_t b) {
            return svsel_f32(svcmplt_f32(pg, b, a), b, a);
        }
        inline svint32_t sve_min(svbool_t pg, svint32_t a, svint32_t b) { return svmin_s32_x(pg, a, b); }
        inline svfloat64_t sve_min(svbool_t pg, svfloat64_t a, svfloat64_t b) {
            return svsel_f64(svcmplt_f64(pg, b, a), b, a);
        }
        inline svint64_t sve_min(svbool_t pg, svint64_t a, svint64_t b) { return svmin_s64_x(pg, a, b); }

        inline svfloat32_t sve_max(svbool_t pg, svfloat32_t a, svfloat32_t b) {
            return svsel_f32(svcmplt_f32(pg, a, b), b, a);
        }
        inline svint32_t sve_max(svbool_t pg, svint32_t a, svint32_t b) { return svmax_s32_x(pg, a, b); }
        inline svfloat64_t sve_max(svbool_t pg, svfloat64_t a, svfloat64_t b) {
            return svsel_f64(svcmplt_f64(pg, a, b), b, a);
        }
        inline svint64_t sve_max(svbool_t pg, svint64_t a, svint64_t b) { return svmax_s64_x(pg, a, b); }

        // fused multiply-add: svmla_x(pg, c, a, b) == c + a*b (single rounding)
        // fp only -- the integer tile_fma path uses scalar ``std::fma`` (see tile_fma).
        inline svfloat32_t sve_mla(svbool_t pg, svfloat32_t c, svfloat32_t a, svfloat32_t b) {
            return svmla_f32_x(pg, c, a, b);
        }
        inline svfloat64_t sve_mla(svbool_t pg, svfloat64_t c, svfloat64_t a, svfloat64_t b) {
            return svmla_f64_x(pg, c, a, b);
        }

        // comparisons -> svbool_t (active set = ``pg`` AND (a OP b))
        inline svbool_t sve_cmplt(svbool_t pg, svfloat32_t a, svfloat32_t b) { return svcmplt_f32(pg, a, b); }
        inline svbool_t sve_cmplt(svbool_t pg, svint32_t a, svint32_t b) { return svcmplt_s32(pg, a, b); }
        inline svbool_t sve_cmplt(svbool_t pg, svfloat64_t a, svfloat64_t b) { return svcmplt_f64(pg, a, b); }
        inline svbool_t sve_cmplt(svbool_t pg, svint64_t a, svint64_t b) { return svcmplt_s64(pg, a, b); }

        inline svbool_t sve_cmple(svbool_t pg, svfloat32_t a, svfloat32_t b) { return svcmple_f32(pg, a, b); }
        inline svbool_t sve_cmple(svbool_t pg, svint32_t a, svint32_t b) { return svcmple_s32(pg, a, b); }
        inline svbool_t sve_cmple(svbool_t pg, svfloat64_t a, svfloat64_t b) { return svcmple_f64(pg, a, b); }
        inline svbool_t sve_cmple(svbool_t pg, svint64_t a, svint64_t b) { return svcmple_s64(pg, a, b); }

        inline svbool_t sve_cmpgt(svbool_t pg, svfloat32_t a, svfloat32_t b) { return svcmpgt_f32(pg, a, b); }
        inline svbool_t sve_cmpgt(svbool_t pg, svint32_t a, svint32_t b) { return svcmpgt_s32(pg, a, b); }
        inline svbool_t sve_cmpgt(svbool_t pg, svfloat64_t a, svfloat64_t b) { return svcmpgt_f64(pg, a, b); }
        inline svbool_t sve_cmpgt(svbool_t pg, svint64_t a, svint64_t b) { return svcmpgt_s64(pg, a, b); }

        inline svbool_t sve_cmpge(svbool_t pg, svfloat32_t a, svfloat32_t b) { return svcmpge_f32(pg, a, b); }
        inline svbool_t sve_cmpge(svbool_t pg, svint32_t a, svint32_t b) { return svcmpge_s32(pg, a, b); }
        inline svbool_t sve_cmpge(svbool_t pg, svfloat64_t a, svfloat64_t b) { return svcmpge_f64(pg, a, b); }
        inline svbool_t sve_cmpge(svbool_t pg, svint64_t a, svint64_t b) { return svcmpge_s64(pg, a, b); }

        inline svbool_t sve_cmpeq(svbool_t pg, svfloat32_t a, svfloat32_t b) { return svcmpeq_f32(pg, a, b); }
        inline svbool_t sve_cmpeq(svbool_t pg, svint32_t a, svint32_t b) { return svcmpeq_s32(pg, a, b); }
        inline svbool_t sve_cmpeq(svbool_t pg, svfloat64_t a, svfloat64_t b) { return svcmpeq_f64(pg, a, b); }
        inline svbool_t sve_cmpeq(svbool_t pg, svint64_t a, svint64_t b) { return svcmpeq_s64(pg, a, b); }

        inline svbool_t sve_cmpne(svbool_t pg, svfloat32_t a, svfloat32_t b) { return svcmpne_f32(pg, a, b); }
        inline svbool_t sve_cmpne(svbool_t pg, svint32_t a, svint32_t b) { return svcmpne_s32(pg, a, b); }
        inline svbool_t sve_cmpne(svbool_t pg, svfloat64_t a, svfloat64_t b) { return svcmpne_f64(pg, a, b); }
        inline svbool_t sve_cmpne(svbool_t pg, svint64_t a, svint64_t b) { return svcmpne_s64(pg, a, b); }

        // ``v != 0`` predicate (for And / Or logical truthiness + tile_ite cond)
        inline svbool_t sve_cmpne0(svbool_t pg, svfloat32_t v) { return svcmpne_n_f32(pg, v, 0.0f); }
        inline svbool_t sve_cmpne0(svbool_t pg, svint32_t v) { return svcmpne_n_s32(pg, v, 0); }
        inline svbool_t sve_cmpne0(svbool_t pg, svfloat64_t v) { return svcmpne_n_f64(pg, v, 0.0); }
        inline svbool_t sve_cmpne0(svbool_t pg, svint64_t v) { return svcmpne_n_s64(pg, v, 0); }

        // select (cond ? a : b)
        inline svfloat32_t sve_sel(svbool_t c, svfloat32_t a, svfloat32_t b) { return svsel_f32(c, a, b); }
        inline svint32_t sve_sel(svbool_t c, svint32_t a, svint32_t b) { return svsel_s32(c, a, b); }
        inline svfloat64_t sve_sel(svbool_t c, svfloat64_t a, svfloat64_t b) { return svsel_f64(c, a, b); }
        inline svint64_t sve_sel(svbool_t c, svint64_t a, svint64_t b) { return svsel_s64(c, a, b); }

        // Lane count + ``svwhilelt`` predicate keyed on the element width. 32-bit lanes
        // (f32 / s32) use svcntw / svwhilelt_b32; 64-bit lanes (f64 / s64) use svcntd /
        // svwhilelt_b64.
        template <typename T>
        inline int sve_cnt() {
            if constexpr (sizeof(T) == 4)
                return (int)svcntw();
            else
                return (int)svcntd();
        }
        template <typename T>
        inline svbool_t sve_whilelt(int i, int n) {
            if constexpr (sizeof(T) == 4)
                return svwhilelt_b32(i, n);
            else
                return svwhilelt_b64(i, n);
        }

        // The element types with SVE lane overloads above.
        template <typename T>
        constexpr bool sve_native = std::is_same<T, float>::value || std::is_same<T, double>::value ||
                                    std::is_same<T, std::int32_t>::value || std::is_same<T, std::int64_t>::value;

        // Build the active-lane predicate ``m = pg AND (bytes[i + lane] != 0)`` from a
        // ``bool[]`` lane mask or a one-byte condition. The bytes are zero-extended to the
        // lane width under ``pg`` so the active set is always a subset of ``pg``.
        template <typename T, typename ByteT>
        inline svbool_t sve_mask(svbool_t pg, const ByteT *__restrict__ bytes, int i) {
            static_assert(sizeof(ByteT) == 1, "one byte per element");
            const std::uint8_t *p = reinterpret_cast<const std::uint8_t *>(bytes + i);
            if constexpr (sizeof(T) == 4) {
                return svcmpne_n_u32(pg, svld1ub_u32(pg, p), 0);
            } else {
                return svcmpne_n_u64(pg, svld1ub_u64(pg, p), 0);
            }
        }

        // Per-lane apply of a binary op on two same-type SVE vectors under predicate
        // ``pg``, yielding a vector of the element type. Comparisons / logicals select
        // ``T(1)`` / ``T(0)``; And / Or are LOGICAL (compare-to-zero + predicate
        // combine), NOT bitwise.
        template <typename T, char Op, typename VecT>
        inline VecT sve_tile_apply(svbool_t pg, VecT a, VecT b) {
            if constexpr (Op == '+')
                return sve_add(pg, a, b);
            else if constexpr (Op == '-')
                return sve_sub(pg, a, b);
            else if constexpr (Op == '*')
                return sve_mul(pg, a, b);
            else if constexpr (Op == '/')
                return sve_div(pg, a, b);
            else if constexpr (Op == 'm')
                return sve_min(pg, a, b);
            else if constexpr (Op == 'M')
                return sve_max(pg, a, b);
            else {
                const VecT one = sve_dup(T(1));
                const VecT zero = sve_dup(T(0));
                if constexpr (Op == '<')
                    return sve_sel(sve_cmplt(pg, a, b), one, zero);
                else if constexpr (Op == 'l')
                    return sve_sel(sve_cmple(pg, a, b), one, zero);
                else if constexpr (Op == '>')
                    return sve_sel(sve_cmpgt(pg, a, b), one, zero);
                else if constexpr (Op == 'g')
                    return sve_sel(sve_cmpge(pg, a, b), one, zero);
                else if constexpr (Op == '=')
                    return sve_sel(sve_cmpeq(pg, a, b), one, zero);
                else if constexpr (Op == '!')
                    return sve_sel(sve_cmpne(pg, a, b), one, zero);
                else if constexpr (Op == '&') {
                    svbool_t r = svand_b_z(pg, sve_cmpne0(pg, a), sve_cmpne0(pg, b));
                    return sve_sel(r, one, zero);
                } else /* Or */ {
                    svbool_t r = svorr_b_z(pg, sve_cmpne0(pg, a), sve_cmpne0(pg, b));
                    return sve_sel(r, one, zero);
                }
            }
        }

        // Load int32 / int64 elements into s64 lanes, sign-extending int32 ones.
        template <typename IdxT>
        inline svint64_t sve_load_idx64(svbool_t pg, const IdxT *__restrict__ idx, int i) {
            if constexpr (std::is_same<IdxT, std::int64_t>::value) {
                return svld1_s64(pg, idx + i);
            } else {
                return svld1sw_s64(pg, (const std::int32_t *)(idx + i));
            }
        }

        // tile_binop : out[i] = a-operand <op> b-operand
        // PRODUCER -> ZERO-FILL inactive (operand reads are in-tile, always safe).
        template <typename T, char Op, bool BroadcastA, bool BroadcastB, bool Masked>
        inline void tile_binop(T *__restrict__ out, const T *__restrict__ a, const T *__restrict__ b,
                               const bool *__restrict__ mask, int vlen) {
            // No SVE modulo intrinsic, and ``sve_tile_apply``'s catch-all is logical-OR.
            if constexpr (!sve_native<T> || Op == '%' || Op == 'p') {
                for (int i = 0; i < vlen; ++i) {
                    const T av = BroadcastA ? a[0] : a[i];
                    const T bv = BroadcastB ? b[0] : b[i];
                    if constexpr (Masked)
                        out[i] = mask[i] ? tile_apply<T, Op>(av, bv) : T(0);
                    else
                        out[i] = tile_apply<T, Op>(av, bv);
                }
            } else {
                using VecT = decltype(sve_dup(T(0)));  // vec type for T, from the sve_dup overload set
                const VecT zero = sve_dup(T(0));
                for (int i = 0; i < vlen; i += sve_cnt<T>()) {
                    svbool_t pg = sve_whilelt<T>(i, vlen);
                    const VecT av = (!BroadcastA) ? sve_ld1(pg, a + i) : sve_dup(a[0]);
                    const VecT bv = (!BroadcastB) ? sve_ld1(pg, b + i) : sve_dup(b[0]);
                    VecT res = sve_tile_apply<T, Op, VecT>(pg, av, bv);
                    if constexpr (Masked) {
                        svbool_t m = sve_mask<T>(pg, mask, i);
                        res = sve_sel(m, res, zero);  // zero-fill in-tile-but-masked-off lanes
                    }
                    sve_st1(pg, out + i, res);
                }
            }
        }
        template <typename T, int VLEN, char Op, bool BroadcastA, bool BroadcastB, bool Masked>
        inline void tile_binop(T *__restrict__ out, const T *__restrict__ a, const T *__restrict__ b,
                               const bool *__restrict__ mask) {
            tile_binop<T, Op, BroadcastA, BroadcastB, Masked>(out, a, b, mask, VLEN);
        }

        // tile_cvt : out[i] = (T)a[i], rounded as the C cast rounds it
        // PRODUCER -> ZERO-FILL inactive. int64 / int32 to double and int32 to float convert whole lanes.
        template <typename T, typename S, int VLEN, bool Broadcast, bool Masked>
        inline void tile_cvt(T *__restrict__ out, const S *__restrict__ a, const bool *__restrict__ mask) {
            constexpr bool to_double = std::is_same<T, double>::value &&
                                       (std::is_same<S, std::int64_t>::value || std::is_same<S, std::int32_t>::value);
            constexpr bool to_float = std::is_same<T, float>::value && std::is_same<S, std::int32_t>::value;
            if constexpr (Broadcast || !(to_double || to_float)) {
                DACE_LANE_SIMD
                for (int i = 0; i < VLEN; ++i) {
                    const S av = Broadcast ? a[0] : a[i];
                    if constexpr (Masked)
                        out[i] = mask[i] ? static_cast<T>(av) : T(0);
                    else
                        out[i] = static_cast<T>(av);
                }
            } else {
                for (int i = 0; i < VLEN; i += sve_cnt<T>()) {
                    svbool_t pg = sve_whilelt<T>(i, VLEN);
                    svbool_t rp = pg;
                    if constexpr (Masked)
                        rp = sve_mask<T>(pg, mask, i);
                    if constexpr (to_float) {
                        sve_st1(pg, out + i, svcvt_f32_s32_z(rp, svld1_s32(rp, a + i)));
                    } else {
                        sve_st1(pg, out + i, svcvt_f64_s64_z(rp, sve_load_idx64<S>(rp, a, i)));
                    }
                }
            }
        }

        // tile_fma: out[i] = fma(a, b, c) = a*b + c (single rounding). Producer, zero-fill inactive.
        // Integers use scalar std::fma rather than an SVE MLA, to agree bit-for-bit with the scalar
        // fallback path.
        template <typename T, bool BroadcastA, bool BroadcastB, bool BroadcastC, bool Masked>
        inline void tile_fma(T *__restrict__ out, const T *__restrict__ a, const T *__restrict__ b,
                             const T *__restrict__ c, const bool *__restrict__ mask, int vlen) {
            if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
                using VecT = decltype(sve_dup(T(0)));  // vec type for T, from the sve_dup overload set
                const VecT zero = sve_dup(T(0));
                for (int i = 0; i < vlen; i += sve_cnt<T>()) {
                    svbool_t pg = sve_whilelt<T>(i, vlen);
                    const VecT av = (!BroadcastA) ? sve_ld1(pg, a + i) : sve_dup(a[0]);
                    const VecT bv = (!BroadcastB) ? sve_ld1(pg, b + i) : sve_dup(b[0]);
                    const VecT cv = (!BroadcastC) ? sve_ld1(pg, c + i) : sve_dup(c[0]);
                    VecT res = sve_mla(pg, cv, av, bv);  // c + a*b
                    if constexpr (Masked) {
                        svbool_t m = sve_mask<T>(pg, mask, i);
                        res = sve_sel(m, res, zero);  // zero-fill in-tile-but-masked-off lanes
                    }
                    sve_st1(pg, out + i, res);
                }
            } else {
                // Integer / other types: scalar std::fma to match the pure path bit-for-bit.
                for (int i = 0; i < vlen; ++i) {
                    const T av = BroadcastA ? a[0] : a[i];
                    const T bv = BroadcastB ? b[0] : b[i];
                    const T cv = BroadcastC ? c[0] : c[i];
                    if constexpr (Masked)
                        out[i] = mask[i] ? T(std::fma(av, bv, cv)) : T(0);
                    else
                        out[i] = T(std::fma(av, bv, cv));
                }
            }
        }
        template <typename T, int VLEN, bool BroadcastA, bool BroadcastB, bool BroadcastC, bool Masked>
        inline void tile_fma(T *__restrict__ out, const T *__restrict__ a, const T *__restrict__ b,
                             const T *__restrict__ c, const bool *__restrict__ mask) {
            tile_fma<T, BroadcastA, BroadcastB, BroadcastC, Masked>(out, a, b, c, mask, VLEN);
        }

        // tile_ite : out[i] = cond[i] ? t : e
        // PRODUCER -> ZERO-FILL inactive. ``cond`` is a ``CondT`` truthiness array
        // (stored 1/0); the select predicate is ``cond != 0``.
        template <typename T, typename CondT, bool BroadcastThen, bool BroadcastElse, bool Masked>
        inline void tile_ite(T *__restrict__ out, const CondT *__restrict__ cond, const T *__restrict__ t,
                             const T *__restrict__ e, const bool *__restrict__ mask, int vlen) {
            // A condition wider than one byte selects lanes only where it is as wide as the data.
            constexpr bool byte_cond = std::is_integral<CondT>::value && sizeof(CondT) == 1;
            if constexpr (!sve_native<T> || !(byte_cond || (sve_native<CondT> && sizeof(CondT) == sizeof(T)))) {
                for (int i = 0; i < vlen; ++i) {
                    const T tv = BroadcastThen ? t[0] : t[i];
                    const T ev = BroadcastElse ? e[0] : e[i];
                    if constexpr (Masked)
                        out[i] = mask[i] ? (cond[i] ? tv : ev) : T(0);
                    else
                        out[i] = cond[i] ? tv : ev;
                }
            } else {
                using VecT = decltype(sve_dup(T(0)));  // vec type for T, from the sve_dup overload set
                const VecT zero = sve_dup(T(0));
                for (int i = 0; i < vlen; i += sve_cnt<T>()) {
                    svbool_t pg = sve_whilelt<T>(i, vlen);
                    const VecT tv = (!BroadcastThen) ? sve_ld1(pg, t + i) : sve_dup(t[0]);
                    const VecT ev = (!BroadcastElse) ? sve_ld1(pg, e + i) : sve_dup(e[0]);
                    svbool_t cp;
                    if constexpr (byte_cond)
                        cp = sve_mask<T>(pg, cond, i);
                    else
                        cp = sve_cmpne0(pg, sve_ld1(pg, cond + i));
                    VecT res = sve_sel(cp, tv, ev);
                    if constexpr (Masked) {
                        svbool_t m = sve_mask<T>(pg, mask, i);
                        res = sve_sel(m, res, zero);
                    }
                    sve_st1(pg, out + i, res);
                }
            }
        }
        template <typename T, typename CondT, int VLEN, bool BroadcastThen, bool BroadcastElse, bool Masked>
        inline void tile_ite(T *__restrict__ out, const CondT *__restrict__ cond, const T *__restrict__ t,
                             const T *__restrict__ e, const bool *__restrict__ mask) {
            tile_ite<T, CondT, BroadcastThen, BroadcastElse, Masked>(out, cond, t, e, mask, VLEN);
        }

        // Whether the gather / scatter indices ``i * stride`` of a tile fit their lanes: 32-bit data takes int32 ones.
        template <typename T>
        inline bool sve_index_lanes_hold(std::int64_t stride, int vlen) {
            const std::int64_t limit = std::numeric_limits<std::int32_t>::max() / vlen;
            return sizeof(T) != 4 || (stride >= -limit && stride <= limit);
        }

        // tile_load : dst[i] = src[i * stride]
        // PRODUCER -> ZERO-FILL inactive + GUARDED read (predicated load never
        // dereferences an inactive lane, so an OOB tail lane is safe). A stride != 1
        // becomes an index gather over the ``i + lane`` ramp scaled by ``stride``.
        template <typename T, bool Masked>
        inline void tile_load(T *__restrict__ dst, const T *__restrict__ src, const bool *__restrict__ mask, int vlen,
                              std::int64_t stride = 1) {
            const auto per_lane = [&] {
                for (int i = 0; i < vlen; ++i) {
                    if constexpr (Masked)
                        dst[i] = mask[i] ? src[i * stride] : T(0);
                    else
                        dst[i] = src[i * stride];
                }
            };
            if constexpr (!sve_native<T>) {
                per_lane();
            } else if (!sve_index_lanes_hold<T>(stride, vlen)) {
                per_lane();
            } else {
                using VecT = decltype(sve_dup(T(0)));  // vec type for T, from the sve_dup overload set
                const VecT zero = sve_dup(T(0));
                for (int i = 0; i < vlen; i += sve_cnt<T>()) {
                    svbool_t pg = sve_whilelt<T>(i, vlen);
                    svbool_t rp = pg;  // read predicate (guards the dereference)
                    if constexpr (Masked)
                        rp = sve_mask<T>(pg, mask, i);
                    VecT v;
                    if (stride == 1) {
                        v = sve_ld1(rp, src + i);
                    } else {
                        if constexpr (sizeof(T) == 4) {
                            svint32_t ramp = svindex_s32((std::int32_t)i, 1);
                            svint32_t vidx = svmul_n_s32_x(rp, ramp, (std::int32_t)stride);
                            if constexpr (std::is_same<T, float>::value)
                                v = svld1_gather_s32index_f32(rp, src, vidx);
                            else
                                v = svld1_gather_s32index_s32(rp, src, vidx);
                        } else {
                            svint64_t ramp = svindex_s64((std::int64_t)i, 1);
                            svint64_t vidx = svmul_n_s64_x(rp, ramp, stride);
                            if constexpr (std::is_same<T, double>::value)
                                v = svld1_gather_s64index_f64(rp, src, vidx);
                            else
                                v = svld1_gather_s64index_s64(rp, src, vidx);
                        }
                    }
                    if constexpr (Masked)
                        v = sve_sel(rp, v, zero);  // zero-fill masked-off lanes
                    sve_st1(pg, dst + i, v);
                }
            }
        }
        template <typename T, int VLEN, bool Masked>
        inline void tile_load(T *__restrict__ dst, const T *__restrict__ src, const bool *__restrict__ mask,
                              std::int64_t stride = 1) {
            tile_load<T, Masked>(dst, src, mask, VLEN, stride);
        }

        // tile_store : dst[i * stride] = src[i]
        // WRITER -> RMW skip-inactive (inactive / masked-off lane never written, so the
        // destination array / OOB tail is never touched). A stride != 1 becomes an
        // index scatter over the ``i + lane`` ramp scaled by ``stride``.
        template <typename T, bool Masked>
        inline void tile_store(T *__restrict__ dst, const T *__restrict__ src, const bool *__restrict__ mask, int vlen,
                               std::int64_t stride = 1) {
            const auto per_lane = [&] {
                for (int i = 0; i < vlen; ++i) {
                    if constexpr (Masked) {
                        if (mask[i])
                            dst[i * stride] = src[i];
                    } else {
                        dst[i * stride] = src[i];
                    }
                }
            };
            if constexpr (!sve_native<T>) {
                per_lane();
            } else if (!sve_index_lanes_hold<T>(stride, vlen)) {
                per_lane();
            } else {
                for (int i = 0; i < vlen; i += sve_cnt<T>()) {
                    svbool_t pg = sve_whilelt<T>(i, vlen);
                    svbool_t wp = pg;  // write predicate (skip-inactive)
                    if constexpr (Masked)
                        wp = sve_mask<T>(pg, mask, i);
                    auto v = sve_ld1(wp, src + i);
                    if (stride == 1) {
                        sve_st1(wp, dst + i, v);
                    } else {
                        if constexpr (sizeof(T) == 4) {
                            svint32_t ramp = svindex_s32((std::int32_t)i, 1);
                            svint32_t vidx = svmul_n_s32_x(wp, ramp, (std::int32_t)stride);
                            if constexpr (std::is_same<T, float>::value)
                                svst1_scatter_s32index_f32(wp, dst, vidx, v);
                            else
                                svst1_scatter_s32index_s32(wp, dst, vidx, v);
                        } else {
                            svint64_t ramp = svindex_s64((std::int64_t)i, 1);
                            svint64_t vidx = svmul_n_s64_x(wp, ramp, stride);
                            if constexpr (std::is_same<T, double>::value)
                                svst1_scatter_s64index_f64(wp, dst, vidx, v);
                            else
                                svst1_scatter_s64index_s64(wp, dst, vidx, v);
                        }
                    }
                }
            }
        }
        template <typename T, int VLEN, bool Masked>
        inline void tile_store(T *__restrict__ dst, const T *__restrict__ src, const bool *__restrict__ mask,
                               std::int64_t stride = 1) {
            tile_store<T, Masked>(dst, src, mask, VLEN, stride);
        }

        // tile_gather : dst[i] = src[idx[i]]
        // PRODUCER -> ZERO-FILL inactive + GUARDED read (predicated gather never
        // dereferences an inactive lane, so a garbage / OOB index is safe).
        template <typename T, typename IdxT, bool Masked>
        inline void tile_gather(T *__restrict__ dst, const T *__restrict__ src, const IdxT *__restrict__ idx,
                                const bool *__restrict__ mask, int vlen) {
            // 32-bit data takes 32-bit indices only: its lanes cannot hold a 64-bit one.
            constexpr bool lane_index =
                std::is_same<IdxT, std::int32_t>::value || (std::is_same<IdxT, std::int64_t>::value && sizeof(T) == 8);
            if constexpr (!sve_native<T> || !lane_index) {
                for (int i = 0; i < vlen; ++i) {
                    if constexpr (Masked)
                        dst[i] = mask[i] ? src[idx[i]] : T(0);
                    else
                        dst[i] = src[idx[i]];
                }
            } else {
                using VecT = decltype(sve_dup(T(0)));  // vec type for T, from the sve_dup overload set
                const VecT zero = sve_dup(T(0));
                for (int i = 0; i < vlen; i += sve_cnt<T>()) {
                    svbool_t pg = sve_whilelt<T>(i, vlen);
                    svbool_t rp = pg;
                    if constexpr (Masked)
                        rp = sve_mask<T>(pg, mask, i);
                    VecT v;
                    if constexpr (sizeof(T) == 4) {
                        svint32_t vidx = svld1_s32(rp, idx + i);
                        if constexpr (std::is_same<T, float>::value)
                            v = svld1_gather_s32index_f32(rp, src, vidx);
                        else
                            v = svld1_gather_s32index_s32(rp, src, vidx);
                    } else {
                        svint64_t vidx = sve_load_idx64<IdxT>(rp, idx, i);
                        if constexpr (std::is_same<T, double>::value)
                            v = svld1_gather_s64index_f64(rp, src, vidx);
                        else
                            v = svld1_gather_s64index_s64(rp, src, vidx);
                    }
                    if constexpr (Masked)
                        v = sve_sel(rp, v, zero);
                    sve_st1(pg, dst + i, v);
                }
            }
        }
        template <typename T, typename IdxT, int VLEN, bool Masked>
        inline void tile_gather(T *__restrict__ dst, const T *__restrict__ src, const IdxT *__restrict__ idx,
                                const bool *__restrict__ mask) {
            tile_gather<T, IdxT, Masked>(dst, src, idx, mask, VLEN);
        }

        // tile_mask_gen
        // out[l] = (base + l) < ub. SVE: per 64-bit-lane chunk, svindex + svcmplt give
        // the active predicate; narrowing svst1b writes 1/0 bytes. (Written on an x86
        // dev box -- SVE path not hardware-exercised; semantics mirror scalar.h.)
        template <typename IdxT, int VLEN>
        inline void tile_mask_gen(bool *__restrict__ out, IdxT base, IdxT ub) {
            const std::int64_t n = (std::int64_t)ub;
            const std::int64_t cnt = svcntd();
            for (std::int64_t i = 0; i < VLEN; i += cnt) {
                svbool_t wp = svwhilelt_b64((uint64_t)i, (uint64_t)VLEN);  // valid out lanes
                svint64_t lanes = svindex_s64((std::int64_t)base + i, 1);  // base+i + {0,1,...}
                svbool_t active = svcmplt(wp, lanes, n);                   // (base+i+l) < ub
                svint64_t ones = svdup_n_s64_z(active, 1);                 // 1 active / 0 else
                svst1b_s64(wp, reinterpret_cast<signed char *>(out) + i, ones);
            }
        }

    }  // namespace tileops
}  // namespace dace
