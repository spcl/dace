// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef __DACE_MATH_H
#define __DACE_MATH_H

#include <cfloat>
#include <cmath>
#include <complex>
#include <limits>
#include <numeric>
#include <type_traits>

#include "ITE.h"
#include "nan.h"
#include "pi.h"
#include "types.h"

#ifdef DACE_THRUST_COMPLEX
#include <thrust/complex.h>
#endif

// dace::math: A namespace that contains typeless math functions

// Math functions that are Python/sympy built-ins and must reside outside
// of the DaCe namespace for ease of code generation

// Math and python builtins
using std::abs;

// Ternary workarounds so that vector types work
// template <typename T>
// DACE_CONSTEXPR DACE_HDFI T min(const T& a, const T& b) {
//     return (a < b) ? a : b;
// }
// template <typename T>
// DACE_CONSTEXPR DACE_HDFI T max(const T& a, const T& b) {
//     return (a > b) ? a : b;
// }

// min/max/Min/Max operand kinds: 1 floating-point (half included), 2 signed integer, 3 unsigned integer, 0 any
// other type (vectors, complex), which is not checked. Operands of one kind mix (float with double upcasts,
// int with int64 widens); floating-point with integer, or signed with unsigned, is rejected at compile time.
// The 16-bit floats, ``float16`` and ``bfloat16``, on the host and the device
template <typename T>
struct _dace_is_half
    : std::integral_constant<bool, std::is_same<T, dace::float16>::value || std::is_same<T, dace::bfloat16>::value> {};
#define DACE_HALF_TYPE(H) std::enable_if_t<_dace_is_half<H>::value, int> = 0

// ``std::common_type`` of a 16-bit float and a built-in has no answer (``true ? h : 1.0`` is ambiguous), so
// every helper that names its result through it -- ``IfExpr``, the variadic ``min``/``max`` -- dropped out of
// overload resolution. Answer it the way the operators promote: the half counts as a float. Any other pairing
// keeps the standard rule (the type of the conditional expression, or no ``type`` when that is ill-formed).
template <typename A, typename B, typename = void>
struct _dace_half_ternary_type {};
template <typename A, typename B>
struct _dace_half_ternary_type<A, B, std::void_t<decltype(false ? std::declval<A>() : std::declval<B>())>> {
    using type = std::decay_t<decltype(false ? std::declval<A>() : std::declval<B>())>;
};
#define DACE_HALF_COMMON_TYPE(H)                                                                                   \
    namespace std {                                                                                                \
        template <typename T>                                                                                      \
        struct common_type<H, T>                                                                                   \
            : conditional<is_arithmetic<T>::value, common_type<float, T>, _dace_half_ternary_type<H, T>>::type {}; \
        template <typename T>                                                                                      \
        struct common_type<T, H>                                                                                   \
            : conditional<is_arithmetic<T>::value, common_type<T, float>, _dace_half_ternary_type<T, H>>::type {}; \
        template <>                                                                                                \
        struct common_type<H, H> {                                                                                 \
            using type = H;                                                                                        \
        };                                                                                                         \
    }  // namespace std
DACE_HALF_COMMON_TYPE(dace::float16)
DACE_HALF_COMMON_TYPE(dace::bfloat16)
#undef DACE_HALF_COMMON_TYPE

static_assert(std::is_same_v<std::common_type_t<dace::float16, float>, float>);
static_assert(std::is_same_v<std::common_type_t<dace::float16, double>, double>);
static_assert(std::is_same_v<std::common_type_t<double, dace::float16>, double>);
static_assert(std::is_same_v<std::common_type_t<dace::float16, int>, float>);
static_assert(std::is_same_v<std::common_type_t<dace::float16, dace::float16>, dace::float16>);

template <typename T>
struct _dace_minmax_kind : std::integral_constant<int, (std::is_floating_point<T>::value || _dace_is_half<T>::value) ? 1
                                                       : !std::is_integral<T>::value                                 ? 0
                                                       : std::is_signed<T>::value ? 2
                                                                                  : 3> {};
template <typename... Ts>
struct _dace_minmax_same_kind : std::true_type {};
template <typename T0, typename T1, typename... Ts>
struct _dace_minmax_same_kind<T0, T1, Ts...>
    : std::integral_constant<bool, (_dace_minmax_kind<T0>::value == 0 || _dace_minmax_kind<T1>::value == 0 ||
                                    _dace_minmax_kind<T0>::value == _dace_minmax_kind<T1>::value) &&
                                       _dace_minmax_same_kind<T1, Ts...>::value> {};
#define _DACE_MINMAX_MIXED_MSG                                                                            \
    "DaCe min/max: mixing floating-point with integer, or signed with unsigned integer arguments is not " \
    "allowed. Cast the operands to a common type (e.g. write min(x, 1.0) instead of min(x, 1))."

// A later argument wins only by comparing strictly better, so a tie (or a NaN operand)
// keeps the earlier one, matching Python's and std::max/min's behavior.
template <typename T>
DACE_CONSTEXPR DACE_HDFI T min(const T &val);
template <typename T, typename... Ts>
DACE_CONSTEXPR DACE_HDFI typename std::common_type<T, Ts...>::type min(const T &a, const Ts &...ts);
template <typename T>
DACE_CONSTEXPR DACE_HDFI T max(const T &val);
template <typename T, typename... Ts>
DACE_CONSTEXPR DACE_HDFI typename std::common_type<T, Ts...>::type max(const T &a, const Ts &...ts);

// The 16-bit floats are not trivially convertible: other types would be implicitly converted to them -- a float
// or double rounded to 16 bits before the comparison (``min(1e-20, h)`` answering 0). Those compare in the wider
// type instead and return it.
template <typename H, DACE_HALF_TYPE(H), typename... Ts>
DACE_CONSTEXPR DACE_HDFI H min(const H &a, const H &b, const Ts &...c);
template <typename H, typename T, DACE_HALF_TYPE(H), typename... Ts>
DACE_CONSTEXPR DACE_HDFI auto min(const H &a, const T &b, const Ts &...c);
template <typename T, typename H, DACE_HALF_TYPE(H), typename... Ts>
DACE_CONSTEXPR DACE_HDFI auto min(const T &a, const H &b, const Ts &...c);
template <typename H, DACE_HALF_TYPE(H), typename... Ts>
DACE_CONSTEXPR DACE_HDFI H max(const H &a, const H &b, const Ts &...c);
template <typename H, typename T, DACE_HALF_TYPE(H), typename... Ts>
DACE_CONSTEXPR DACE_HDFI auto max(const H &a, const T &b, const Ts &...c);
template <typename T, typename H, DACE_HALF_TYPE(H), typename... Ts>
DACE_CONSTEXPR DACE_HDFI auto max(const T &a, const H &b, const Ts &...c);
template <typename H, std::enable_if_t<_dace_is_half<H>::value, int>, typename... Ts>
DACE_CONSTEXPR DACE_HDFI H min(const H &a, const H &b, const Ts &...c) {
    return (b < a) ? min(b, c...) : min(a, c...);
}
template <typename H, typename T, std::enable_if_t<_dace_is_half<H>::value, int>, typename... Ts>
DACE_CONSTEXPR DACE_HDFI auto min(const H &a, const T &b, const Ts &...c) {
    if constexpr (std::is_floating_point<T>::value) {
        return min(T(a), b, c...);
    } else {
        static_assert(_dace_minmax_same_kind<H, T, Ts...>::value, _DACE_MINMAX_MIXED_MSG);
        return H((H(b) < a) ? min(H(b), c...) : min(a, c...));
    }
}
template <typename T, typename H, std::enable_if_t<_dace_is_half<H>::value, int>, typename... Ts>
DACE_CONSTEXPR DACE_HDFI auto min(const T &a, const H &b, const Ts &...c) {
    if constexpr (std::is_floating_point<T>::value) {
        return min(a, T(b), c...);
    } else {
        static_assert(_dace_minmax_same_kind<H, T, Ts...>::value, _DACE_MINMAX_MIXED_MSG);
        return H((b < H(a)) ? min(b, c...) : min(H(a), c...));
    }
}
template <typename H, std::enable_if_t<_dace_is_half<H>::value, int>, typename... Ts>
DACE_CONSTEXPR DACE_HDFI H max(const H &a, const H &b, const Ts &...c) {
    return (a < b) ? max(b, c...) : max(a, c...);
}
template <typename H, typename T, std::enable_if_t<_dace_is_half<H>::value, int>, typename... Ts>
DACE_CONSTEXPR DACE_HDFI auto max(const H &a, const T &b, const Ts &...c) {
    if constexpr (std::is_floating_point<T>::value) {
        return max(T(a), b, c...);
    } else {
        static_assert(_dace_minmax_same_kind<H, T, Ts...>::value, _DACE_MINMAX_MIXED_MSG);
        return H((a < H(b)) ? max(H(b), c...) : max(a, c...));
    }
}
template <typename T, typename H, std::enable_if_t<_dace_is_half<H>::value, int>, typename... Ts>
DACE_CONSTEXPR DACE_HDFI auto max(const T &a, const H &b, const Ts &...c) {
    if constexpr (std::is_floating_point<T>::value) {
        return max(a, T(b), c...);
    } else {
        static_assert(_dace_minmax_same_kind<H, T, Ts...>::value, _DACE_MINMAX_MIXED_MSG);
        return H((H(a) < b) ? max(b, c...) : max(H(a), c...));
    }
}

template <typename T>
DACE_CONSTEXPR DACE_HDFI T min(const T &val) {
    return val;
}
template <typename T, typename... Ts>
DACE_CONSTEXPR DACE_HDFI typename std::common_type<T, Ts...>::type min(const T &a, const Ts &...ts) {
    static_assert(_dace_minmax_same_kind<std::decay_t<T>, std::decay_t<Ts>...>::value, _DACE_MINMAX_MIXED_MSG);
    return (min(ts...) < a) ? min(ts...) : a;
}

template <typename T>
DACE_CONSTEXPR DACE_HDFI T max(const T &val) {
    return val;
}
template <typename T, typename... Ts>
DACE_CONSTEXPR DACE_HDFI typename std::common_type<T, Ts...>::type max(const T &a, const Ts &...ts) {
    static_assert(_dace_minmax_same_kind<std::decay_t<T>, std::decay_t<Ts>...>::value, _DACE_MINMAX_MIXED_MSG);
    return (a < max(ts...)) ? max(ts...) : a;
}

// Implement to support a match wtih Fortran's intrinsic EXPONENT
template <typename T, std::enable_if_t<std::is_floating_point<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI int frexp(const T &a) {
    int exponent = 0;
    std::frexp(a, &exponent);
    return exponent;
}

// Fortran SCALE(x, n): x * 2^n.
template <typename T, std::enable_if_t<std::is_floating_point<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI T ldexp(const T &x, int n) {
    return std::ldexp(x, n);
}

// Fortran EXPONENT(x), one above C's ilogb, whose double overload would win over a template of that name.
template <typename T, std::enable_if_t<std::is_floating_point<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI int ftn_exponent(const T &x) {
    int e = 0;
    std::frexp(x, &e);
    return e;
}

// Implement to support Fortran's intrinsic NINT - round, but return an integer
template <typename T, std::enable_if_t<std::is_floating_point<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI int iround(const T &a) {
    return static_cast<int>(round(a));
}

template <typename T, typename T2,
          std::enable_if_t<std::is_integral<T>::value && std::is_integral<T2>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI T int_ceil(T numerator, T2 denominator) {
    // Quotient plus one when the remainder points the way of the exact quotient: no ``numerator + denominator``
    // sum to overflow (a grid split by INT_MAX), and the ceiling of a negative quotient too.
    return numerator / denominator +
           ((numerator % denominator != 0 && ((numerator % denominator > 0) == (denominator > 0))) ? 1 : 0);
}

template <typename T, typename T2,
          std::enable_if_t<!(std::is_integral<T>::value && std::is_integral<T2>::value)> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI T int_ceil(T numerator, T2 denominator) {
    return T(std::ceil(numerator / denominator));
}

template <typename T, std::enable_if_t<std::is_integral<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI T ceiling(T arg) {
    return arg;
}

static DACE_HDFI float ceiling(float arg) { return std::ceil(arg); }

static DACE_HDFI double ceiling(double arg) { return std::ceil(arg); }

template <typename T, typename T2>
static DACE_CONSTEXPR DACE_HDFI T int_floor(T numerator, T2 denominator) {
    // C's truncating division; a floating-point quotient is truncated explicitly
    if constexpr (std::is_floating_point<T>::value || std::is_floating_point<T2>::value) {
        return T(std::trunc(numerator / denominator));
    } else {
        return numerator / denominator;
    }
}

// The largest r with r * r <= n, and -1 for a negative n: exact on every integer (Newton's iteration, no floating
// sqrt).
template <typename T>
static DACE_CONSTEXPR DACE_HDFI T int_sqrt(const T &n) {
    if (n < 2)
        return n < 0 ? T(-1) : n;
    T x = n, y = (x + 1) / 2;
    while (y < x) {
        x = y;
        y = (x + n / x) / 2;
    }
    return x;
}

template <typename T>
static DACE_CONSTEXPR DACE_HDFI int sgn(T val) {
    return (T(0) < val) - (val < T(0));
}

template <typename T, typename T2>
static DACE_CONSTEXPR DACE_HDFI T bitwise_and(const T &left_operand, const T2 &right_operand) {
    return left_operand & right_operand;
}

template <typename T, typename T2>
static DACE_CONSTEXPR DACE_HDFI T bitwise_or(const T &left_operand, const T2 &right_operand) {
    return left_operand | right_operand;
}

template <typename T, typename T2>
static DACE_CONSTEXPR DACE_HDFI T bitwise_xor(const T &left_operand, const T2 &right_operand) {
    return left_operand ^ right_operand;
}

// Unary: only ``T`` is deducible. A second template parameter (copied from the binary helpers
// above) made every call ``bitwise_invert(x)`` fail with "couldn't deduce template parameter 'T2'".
template <typename T>
static DACE_CONSTEXPR DACE_HDFI T bitwise_invert(const T &value) {
    return ~value;
}

template <typename T, typename T2>
static DACE_CONSTEXPR DACE_HDFI T right_shift(const T &left_operand, const T2 &right_operand) {
    return left_operand >> right_operand;
}

template <typename T, typename T2>
static DACE_CONSTEXPR DACE_HDFI T left_shift(const T &left_operand, const T2 &right_operand) {
    return left_operand << right_operand;
}

// Logical (zero-fill) shifts: operate on the unsigned representation so a signed right
// shift does not sign-extend, matching Fortran ISHFT semantics.
template <typename T, typename T2>
static DACE_CONSTEXPR DACE_HDFI T logical_left_shift(const T &left_operand, const T2 &right_operand) {
    return static_cast<T>(static_cast<typename std::make_unsigned<T>::type>(left_operand) << right_operand);
}

template <typename T, typename T2>
static DACE_CONSTEXPR DACE_HDFI T logical_right_shift(const T &left_operand, const T2 &right_operand) {
    return static_cast<T>(static_cast<typename std::make_unsigned<T>::type>(left_operand) >> right_operand);
}

#define AND(x, y) ((x) && (y))
#define OR(x, y) ((x) || (y))

template <typename T>
static DACE_CONSTEXPR DACE_HDFI T ROUND(const T &value) {
    return round(value);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
// Mixed half / built-in arithmetic operators. ``half`` converts to float and is constructible
// from every arithmetic type, so ``half < 1e-14`` or ``float / half`` matches both the built-in
// operator and ``operator<op>(__half, __half)`` and nvcc rejects it as ambiguous. These exact
// matches win: the half is promoted to float and the built-in operator runs, so the result
// follows the usual promotion (half op float -> float, half op double -> double).
#define DACE_HALF_MIXED_OP(OP)                                                        \
    template <typename T, std::enable_if_t<std::is_arithmetic<T>::value> * = nullptr> \
    DACE_HDFI auto operator OP(const dace::float16 &a, const T &b) {                  \
        return float(a) OP b;                                                         \
    }                                                                                 \
    template <typename T, std::enable_if_t<std::is_arithmetic<T>::value> * = nullptr> \
    DACE_HDFI auto operator OP(const T &a, const dace::float16 &b) {                  \
        return a OP float(b);                                                         \
    }
DACE_HALF_MIXED_OP(+)
DACE_HALF_MIXED_OP(-)
DACE_HALF_MIXED_OP(*)
DACE_HALF_MIXED_OP(/)
DACE_HALF_MIXED_OP(<)
DACE_HALF_MIXED_OP(<=)
DACE_HALF_MIXED_OP(>)
DACE_HALF_MIXED_OP(>=)
DACE_HALF_MIXED_OP(==)
DACE_HALF_MIXED_OP(!=)
#undef DACE_HALF_MIXED_OP

// Compound assignment into a built-in (``float x; x += h``): the built-in ``+=`` takes any
// promoted arithmetic right operand, and half converts to each of them equally well.
#define DACE_HALF_MIXED_ASSIGN_OP(OP)                                                 \
    template <typename T, std::enable_if_t<std::is_arithmetic<T>::value> * = nullptr> \
    DACE_HDFI T &operator OP## = (T & a, const dace::float16 &b) {                    \
        return a = static_cast<T>(a OP float(b));                                     \
    }
DACE_HALF_MIXED_ASSIGN_OP(+)
DACE_HALF_MIXED_ASSIGN_OP(-)
DACE_HALF_MIXED_ASSIGN_OP(*)
DACE_HALF_MIXED_ASSIGN_OP(/)
#undef DACE_HALF_MIXED_ASSIGN_OP

// The half-only functions below are templates on purpose. ``half`` lives in the global namespace,
// so argument-dependent lookup finds these globals from inside ``dace::math`` too, where they would
// tie with the non-template half overloads there (``dace::math::exp(half)`` and ``tanh`` in
// dace/cuda/halfvec.cuh, the ones further down in this file). On a tie the non-template wins.
#define DACE_HALF_ONLY template <typename H, std::enable_if_t<std::is_same<H, dace::float16>::value> * = nullptr>

// ``abs(half)`` would otherwise be ambiguous between the float/double/long double std::abs.
DACE_HALF_ONLY DACE_HDFI H abs(const H &a) { return __habs(a); }

// libm functions called unqualified (``sin(h)``): each std:: overload is equally good for a half,
// so this exact match runs the float version and rounds back. A half paired with a built-in in a
// binary function follows the operators above: the half is promoted to float.
#define DACE_HALF_UNARY(NAME) \
    DACE_HALF_ONLY DACE_HDFI H NAME(const H &a) { return H(std::NAME(float(a))); }
#define DACE_HALF_BINARY(NAME)                                                                           \
    DACE_HALF_ONLY DACE_HDFI H NAME(const H &a, const H &b) { return H(std::NAME(float(a), float(b))); } \
    template <typename T, std::enable_if_t<std::is_arithmetic<T>::value> * = nullptr>                    \
    DACE_HDFI auto NAME(const dace::float16 &a, const T &b) {                                            \
        return std::NAME(float(a), b);                                                                   \
    }                                                                                                    \
    template <typename T, std::enable_if_t<std::is_arithmetic<T>::value> * = nullptr>                    \
    DACE_HDFI auto NAME(const T &a, const dace::float16 &b) {                                            \
        return std::NAME(a, float(b));                                                                   \
    }
DACE_HALF_UNARY(sqrt)
DACE_HALF_UNARY(cbrt)
DACE_HALF_UNARY(exp)
DACE_HALF_UNARY(exp2)
DACE_HALF_UNARY(expm1)
DACE_HALF_UNARY(log)
DACE_HALF_UNARY(log2)
DACE_HALF_UNARY(log10)
DACE_HALF_UNARY(log1p)
DACE_HALF_UNARY(sin)
DACE_HALF_UNARY(cos)
DACE_HALF_UNARY(tan)
DACE_HALF_UNARY(asin)
DACE_HALF_UNARY(acos)
DACE_HALF_UNARY(atan)
DACE_HALF_UNARY(sinh)
DACE_HALF_UNARY(cosh)
DACE_HALF_UNARY(tanh)
DACE_HALF_UNARY(asinh)
DACE_HALF_UNARY(acosh)
DACE_HALF_UNARY(atanh)
DACE_HALF_UNARY(erf)
DACE_HALF_UNARY(erfc)
DACE_HALF_UNARY(tgamma)
DACE_HALF_UNARY(lgamma)
DACE_HALF_UNARY(floor)
DACE_HALF_UNARY(ceil)
DACE_HALF_UNARY(trunc)
DACE_HALF_UNARY(round)
DACE_HALF_UNARY(rint)
DACE_HALF_UNARY(nearbyint)
DACE_HALF_BINARY(fmod)
DACE_HALF_BINARY(remainder)
DACE_HALF_BINARY(atan2)
DACE_HALF_BINARY(hypot)
DACE_HALF_BINARY(fmin)
DACE_HALF_BINARY(fmax)
DACE_HALF_BINARY(fdim)
DACE_HALF_BINARY(copysign)
#undef DACE_HALF_UNARY
#undef DACE_HALF_BINARY
#undef DACE_HALF_ONLY

#endif

#if !defined(__CUDACC__) && !defined(__HIPCC__)
// As on the device: ``abs`` of a 16-bit float is that float, not the ``float`` it converts to
template <typename H, DACE_HALF_TYPE(H)>
DACE_HDFI H abs(const H &a) {
    return H(std::abs(float(a)));
}
#endif

// Integer and floating-point floor division, outside DACE_SYNTHESIS: loop bounds and indices print it
// Computes integer floor, rounding the remainder towards negative infinity.
// https://stackoverflow.com/a/39304947
template <typename T, std::enable_if_t<std::is_integral<T>::value && std::is_signed<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI T int_floor_ni(T numerator, T denominator) {
    // Not std::div: it is host-only, and nvcc silently drops it from device code.
    const T quotient = numerator / denominator;
    const T remainder = numerator % denominator;
    const T corr = (remainder != 0 && ((remainder < 0) != (denominator < 0)));
    return quotient - corr;
}
template <typename T, std::enable_if_t<std::is_integral<T>::value && std::is_unsigned<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI T int_floor_ni(T numerator, T denominator) {
    T quotient = numerator / denominator;
    T remainder = numerator % denominator;
    T corr = (remainder != 0 && ((remainder < 0) != (denominator < 0)));
    return quotient - corr;
}

// Computes NumPy divmod: the quotient rounded toward negative infinity, and the remainder, which
// takes the divisor's sign. ``py_floor`` (``//``) and ``py_mod`` (``%``) are its two halves.
// Integers never trap: ``x // 0`` and ``x % 0`` are 0, and ``MIN // -1`` wraps to ``MIN`` with
// remainder 0, as NumPy answers.
template <typename T, std::enable_if_t<std::is_integral<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI void py_divmod(T numerator, T denominator, T &quotient, T &remainder) {
    if (denominator == 0) {
        quotient = 0;
        remainder = 0;
    } else if (numerator == std::numeric_limits<T>::min() && denominator == static_cast<T>(-1)) {
        quotient = numerator;
        remainder = 0;
    } else if (denominator > 0 && (denominator & (denominator - 1)) == 0) {
        // A power of two: the arithmetic shift and the two's-complement mask round toward minus infinity, as // and %
#if defined(__CUDA_ARCH__)
        const int shift = __ffsll(static_cast<long long>(denominator)) - 1;
#else
        const int shift = __builtin_ctzll(static_cast<unsigned long long>(denominator));
#endif
        quotient = static_cast<T>(numerator >> shift);
        remainder = static_cast<T>(numerator & (denominator - 1));
    } else {
        quotient = static_cast<T>(numerator / denominator);
        remainder = static_cast<T>(numerator % denominator);
        if (remainder != 0 && ((remainder < 0) != (denominator < 0))) {
            quotient = static_cast<T>(quotient - 1);
            remainder = static_cast<T>(remainder + denominator);
        }
    }
}
// Floating point follows NumPy's npy_divmod: the remainder is fmod's, which is exact, and the
// quotient is recovered from it and snapped to an integer. ``floor(a / b)`` is not: the division
// rounds first (``1.0 // 0.1`` would be 10, ``5 % inf`` nan, ``1e300 % 7`` off by 1e283).
template <typename T, std::enable_if_t<std::is_floating_point<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI void py_divmod(T numerator, T denominator, T &quotient, T &remainder) {
    // Divided before any comparison: under -fno-signed-zeros GCC substitutes +0 for a divisor known
    // to equal zero, so ``-5 // -0.`` would give -inf.
    const T ratio = numerator / denominator;
    remainder = std::fmod(numerator, denominator);
    if (denominator == 0) {
        quotient = ratio;
        return;
    }
    quotient = (numerator - remainder) / denominator;
    if (remainder == 0) {
        remainder = std::copysign(T(0), denominator);
    } else if ((denominator < 0) != (remainder < 0)) {
        remainder += denominator;
        quotient -= 1;
    }
    if (quotient == 0) {
        quotient = std::copysign(T(0), ratio);
    } else {
        const T floored = std::floor(quotient);
        quotient = (quotient - floored > T(0.5)) ? floored + 1 : floored;
    }
}

// Computes Python floor division (also NumPy floor_divide)
template <typename T, std::enable_if_t<std::is_arithmetic<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI T py_floor(T numerator, T denominator) {
    T quotient = 0;
    T remainder = 0;
    py_divmod(numerator, denominator, quotient, remainder);
    return quotient;
}
// Mixed operand types promote to their common type.
template <typename T1, typename T2, std::enable_if_t<!std::is_same<T1, T2>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI auto py_floor(const T1 &numerator, const T2 &denominator)
    -> decltype(numerator + denominator) {
    using T = decltype(numerator + denominator);
    return py_floor<T>((T)numerator, (T)denominator);
}
#ifndef DACE_SYNTHESIS
template <typename T>
static DACE_CONSTEXPR DACE_HDFI std::complex<T> py_floor(const std::complex<T> &numerator,
                                                         const std::complex<T> &denominator) {
    std::complex<T> quotient = numerator / denominator;
    quotient.real(std::floor(quotient.real()));
    quotient.imag(0);
    return quotient;
}

// Computes NumPy float power
template <typename T>
static DACE_CONSTEXPR DACE_HDFI double np_float_pow(const T &base, const T &exponent) {
    return std::pow((double)base, (double)exponent);
}
template <typename T>
static DACE_CONSTEXPR DACE_HDFI std::complex<double> np_float_pow(const std::complex<T> &base,
                                                                  const std::complex<T> &exponent) {
    return std::pow((std::complex<double>)base, (std::complex<double>)exponent);
}

// Computes Python modulus (also NumPy remainder): the remainder half of py_divmod. Recomputing it as
// num - (num // den) * den is wrong for an integer zero divisor: that yields the numerator, while
// NumPy yields 0 without trapping. py_divmod also fixes the quotient at MIN // -1.
// NOTE: This is different than Python math.remainder and C remainder,
// which are equivalent to the IEEE remainder: num - round(num / den) * den
template <typename T, std::enable_if_t<std::is_integral<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI T py_mod(T numerator, T denominator) {
    T quotient = 0;
    T remainder = 0;
    py_divmod(numerator, denominator, quotient, remainder);
    return remainder;
}
// fmod is exact; the formula above rounds the division first (1.0 % 0.1, 1e20 % 3, 5 % inf)
template <typename T, std::enable_if_t<std::is_floating_point<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI T py_mod(const T &numerator, const T &denominator) {
    const T remainder = (T)std::fmod(numerator, denominator);
    // A zero remainder takes the denominator's sign, as Python's does (-0.0 % 3 is 0.0)
    if (remainder == 0)
        return (T)std::copysign((T)0, denominator);
    return ((remainder < 0) != (denominator < 0)) ? remainder + denominator : remainder;
}
#ifndef DACE_SYNTHESIS
template <typename T>
static DACE_CONSTEXPR DACE_HDFI std::complex<T> py_mod(const std::complex<T> &numerator,
                                                       const std::complex<T> &denominator) {
    return numerator - py_floor(numerator, denominator) * denominator;
}
#endif

template <typename T1, typename T2, std::enable_if_t<!std::is_same<T1, T2>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI auto py_mod(const T1 &numerator, const T2 &denominator)
    -> decltype(numerator + denominator) {
    using T = decltype(numerator + denominator);
    return py_mod<T>((T)numerator, (T)denominator);
}

// C modulus (CMod): truncating.
template <typename T, std::enable_if_t<std::is_integral<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI T c_mod(T numerator, T denominator) {
    return numerator % denominator;
}
template <typename T, std::enable_if_t<std::is_floating_point<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI T c_mod(T numerator, T denominator) {
    return (T)std::fmod(numerator, denominator);
}
template <typename T1, typename T2, std::enable_if_t<!std::is_same<T1, T2>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI auto c_mod(const T1 &numerator, const T2 &denominator)
    -> decltype(numerator + denominator) {
    using T = decltype(numerator + denominator);
    return c_mod<T>((T)numerator, (T)denominator);
}

// Fortran MOD (FtnMod).
template <typename T1, typename T2>
static DACE_CONSTEXPR DACE_HDFI auto ftn_mod(const T1 &numerator, const T2 &denominator)
    -> decltype(c_mod(numerator, denominator)) {
    return c_mod(numerator, denominator);
}

// Fortran MODULO (FtnModulo): floored.
template <typename T1, typename T2>
static DACE_CONSTEXPR DACE_HDFI auto ftn_modulo(const T1 &numerator, const T2 &denominator)
    -> decltype(py_mod(numerator, denominator)) {
    return py_mod(numerator, denominator);
}

// Computes C/C++ divmod (std::div)
template <typename T, std::enable_if_t<std::is_integral<T>::value && std::is_signed<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI void cpp_divmod(T numerator, T denominator, T &quotient, T &remainder) {
    auto divresult = std::div(numerator, denominator);
    quotient = (T)divresult.quot;
    remainder = (T)divresult.rem;
}
template <typename T, std::enable_if_t<std::is_integral<T>::value && std::is_unsigned<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI void cpp_divmod(T numerator, T denominator, T &quotient, T &remainder) {
    quotient = numerator / denominator;
    remainder = numerator % denominator;
}
template <typename T, std::enable_if_t<std::is_floating_point<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI void cpp_divmod(T numerator, T denominator, T &quotient, T &remainder) {
    quotient = (T)std::floor(numerator / denominator);
    remainder = (T)std::fmod(numerator, denominator);
}

// Computes absolute value (support for unsigned integers)
template <typename T, std::enable_if_t<std::is_integral<T>::value && std::is_unsigned<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI T abs(const T &a) {
    return a;
}

// Rounds to nearest integer (support for complex numbers)
template <typename T>
static DACE_CONSTEXPR DACE_HDFI std::complex<T> round(const std::complex<T> &a) {
    return std::complex<T>(round(a.real()), round(a.imag()));
}

// Rounds to nearest integer, halfway cases to even like numpy.rint (support for complex numbers)
template <typename T>
static DACE_CONSTEXPR DACE_HDFI std::complex<T> nearbyint(const std::complex<T> &a) {
    return std::complex<T>(nearbyint(a.real()), nearbyint(a.imag()));
}

// Returns an indication of the sign of a number
// For non-complex numbers: -1 if x < 0, 0 if x == 0, 1 if x > 1
// For complex numbers: sign(x.real) + 0j if x.real !=0, else sign(x.imag) + 0j
template <typename T>
static DACE_CONSTEXPR DACE_HDFI T sign(const T &x) {
    return T((T(0) < x) - (x < T(0)));
    // return (x < 0) ? -1 : ( (x > 0) ? 1 : 0);
}
template <typename T>
static DACE_CONSTEXPR DACE_HDFI std::complex<T> sign(const std::complex<T> &x) {
    return (x.real() != 0) ? std::complex<T>(sign(x.real()), 0) : std::complex<T>(sign(x.imag()), 0);
}
// Numpy v2.0 or higher for complex inputs: sign(x) = x / abs(x)
template <typename T>
static DACE_CONSTEXPR DACE_HDFI T sign_numpy_2(const T &x) {
    return T((T(0) < x) - (x < T(0)));
    // return (x < 0) ? -1 : ( (x > 0) ? 1 : 0);
}
template <typename T>
static DACE_CONSTEXPR DACE_HDFI std::complex<T> sign_numpy_2(const std::complex<T> &x) {
    return (x.real() != 0 && x.imag() != 0) ? x / std::abs(x) : std::complex<T>(0, 0);
}

// Computes the Heaviside step function
template <typename T>
static DACE_CONSTEXPR DACE_HDFI T heaviside(const T &a, const T &b) {
    return (a < 0) ? 0 : ((a > 0) ? 1 : b);
}
template <typename T>
static DACE_CONSTEXPR DACE_HDFI T heaviside(const T &a) {
    return (a > 0) ? 1 : 0;
}

// Computes the conjugate of a number (support for non-complex numbers)
template <typename T>
static DACE_CONSTEXPR DACE_HDFI T conj(const T &a) {
    return a;
}

// Computes 2 raised to the given power n (support for complex numbers)
template <typename T>
static DACE_CONSTEXPR DACE_HDFI std::complex<T> exp2(const std::complex<T> &n) {
    return std::exp(n * std::log(T(2)));
}

// Computes the base-2 logarithm of n (support for complex numbers)
template <typename T>
static DACE_CONSTEXPR DACE_HDFI std::complex<T> log2(const std::complex<T> &n) {
    T radius = std::abs(n);
    T theta = std::arg(n);
    return std::complex<T>(std::log2(radius), theta / std::log(T(2)));
}

// Computes the e raised to the given power n, minus 1.0 (support for complex
// numbers)
template <typename T>
static DACE_CONSTEXPR DACE_HDFI std::complex<T> expm1(const std::complex<T> &n) {
    return std::exp(n) - T(1);
}

// Computes the base-e logarithm of 1 + n (support for complex numbers)
template <typename T>
static DACE_CONSTEXPR DACE_HDFI std::complex<T> log1p(const std::complex<T> &n) {
    return std::log(n + T(1));
}

// Computes the reciprocal of a number
template <typename T>
static DACE_CONSTEXPR DACE_HDFI T reciprocal(const T &a) {
    return T(1) / a;
}
template <typename T>
static DACE_CONSTEXPR DACE_HDFI std::complex<T> reciprocal(const std::complex<T> &a) {
    return T(1) / a;
}

#if __cplusplus < 201703L

// Compute the greates common divisor of two integers
template <typename T>
static DACE_CONSTEXPR DACE_HDFI T gcd(T a, T b) {
    // Modern Euclidian algorithm
    // (Knuth, Art of Computer Programming - Vol. 2 Seminumerical Algorithms)
    while (b != 0) {
        auto t = b;
        b = a % b;
        a = t;
    }
    return a;
}

// Compute the least common multiple of two integers
template <typename T>
static DACE_CONSTEXPR DACE_HDFI T lcm(T a, T b) {
    // lcm(a, b) = |a * b| / gcd(a, b)
    // more efficient lcm(a, b) = (|a| / gcd(a, b)) * |b|
    if (a == 0 && b == 0)  // special case
        return 0;
    return (abs(a) / gcd(a, b)) * abs(b);
}

#else

// Compute the greates common divisor of two integers
template <typename T>
static DACE_CONSTEXPR DACE_HDFI T gcd(const T &a, const T &b) {
    return std::gcd(a, b);
}

// Compute the least common multiple of two integers
template <typename T>
static DACE_CONSTEXPR DACE_HDFI T lcm(const T &a, const T &b) {
    return std::lcm(a, b);
}

#endif

// Converts angles from degrees to radians
template <typename T>
static DACE_CONSTEXPR DACE_HDFI T deg2rad(const T &a) {
    return a * M_PI / T(180);
}

// Converts angles from radians to degrees
template <typename T>
static DACE_CONSTEXPR DACE_HDFI T rad2deg(const T &a) {
    return a * T(180) / M_PI;
}

// Determines if the given (floating point) number has finite value
// (support for complex numbers)
template <typename T>
static DACE_CONSTEXPR DACE_HDFI bool isfinite(const std::complex<T> &a) {
    return std::isfinite(a.real()) && std::isfinite(a.imag());
}
template <typename T>
static DACE_CONSTEXPR DACE_HDFI bool isfinite(const T &a) {
    return std::isfinite(a);
}

// Determines if the given (floating point) number is a positive or negative
// infinity (support for complex numbers)
template <typename T>
static DACE_CONSTEXPR DACE_HDFI bool isinf(const std::complex<T> &a) {
    return std::isinf(a.real()) || std::isinf(a.imag());
}
template <typename T>
static DACE_CONSTEXPR DACE_HDFI bool isinf(const T &a) {
    return std::isinf(a);
}

// Determines if the given (floating point) number is not-a-number (NaN) value
// (support for complex numbers)
template <typename T>
static DACE_CONSTEXPR DACE_HDFI bool isnan(const std::complex<T> &a) {
    return std::isnan(a.real()) || std::isnan(a.imag());
}
template <typename T>
static DACE_CONSTEXPR DACE_HDFI bool isnan(const T &a) {
    return std::isnan(a);
}

// Determines if the given floating point number a is negative
template <typename T>
static DACE_CONSTEXPR DACE_HDFI bool signbit(const T &a) {
    return std::signbit(a);
}

// Computes modf (compatibility between Python tasklets and C++ modf)
template <typename T, std::enable_if_t<std::is_integral<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI void np_modf(const T &a, double &integral, double &fractional) {
    integral = double(a);
    fractional = double(0);
}
template <typename T, std::enable_if_t<!std::is_integral<T>::value && std::is_floating_point<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI void np_modf(const T &a, T &integral, T &fractional) {
    fractional = std::modf(a, &integral);
}

// Computes frexp (compatibility between Python tasklets and C++ frexp)
template <typename T, std::enable_if_t<std::is_floating_point<T>::value> * = nullptr>
static DACE_CONSTEXPR DACE_HDFI void np_frexp(const T &a, T &mantissa, int &exponent) {
    mantissa = std::frexp(a, &exponent);
}

#endif

namespace dace {
    namespace math {
        static DACE_CONSTEXPR_HOSTDEV typeless_pi pi{};
        static DACE_CONSTEXPR typeless_nan nan{};
        //////////////////////////////////////////////////////

        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T exp(const T &a) {
            return (T)std::exp(a);
        }

#ifdef DACE_THRUST_COMPLEX
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI thrust::complex<T> pow(const thrust::complex<T> &a, const thrust::complex<T> &b) {
            return (thrust::complex<T>)thrust::pow(a, b);
        }
#endif
        // ``a ** b`` by multiplication. A scalar seeds at ``T(1)``, so ``ipow(a, 0) == 1``. A vector type has no
        // scalar constructor and seeds at ``a``, so it needs ``b >= 1`` (codegen emits a literal 1 for exponent 0).
        // Must stay DACE_CONSTEXPR: RelaxIntegerPowers lowers integer powers in shapes/strides to ipow, called from
        // the codegen's constexpr helpers. The half vectors multiply on the device only, and only kernels raise them.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T ipow(const T a, const unsigned int b) {
            if constexpr (std::is_constructible<T, int>::value) {
                T result = T(1);
                for (unsigned int i = 0; i < b; ++i)
                    result *= a;
                return result;
            } else {
                T result = a;
                for (unsigned int i = 1; i < b; ++i)
                    result *= a;
                return result;
            }
        }

        // ``ipow(2, k)`` of a 64-bit ``k`` is a 64-bit product: a narrower integer base takes the exponent's type
        template <typename T, typename U,
                  std::enable_if_t<std::is_integral<T>::value && std::is_integral<U>::value && (sizeof(U) > 4) &&
                                   (sizeof(U) > sizeof(T))> * = nullptr>
        DACE_CONSTEXPR DACE_HDFI U ipow(const T a, const U b) {
            return ipow(static_cast<U>(a), static_cast<unsigned int>(b));
        }

        // ``a ** b``. An integral exponent multiplies, and takes the reciprocal for a negative ``b``; an integral
        // base with a signed exponent gives a double, as the frontend types ``int ** signed int`` (``2 ** -1`` is
        // ``0.5``). Any other exponent falls back to ``std::pow``.
        template <typename T, typename U>
        DACE_CONSTEXPR DACE_HDFI auto pow(const T &a, const U &b) {
            if constexpr (std::is_integral<U>::value && std::is_constructible<T, int>::value) {
                using R =
                    typename std::conditional<std::is_integral<T>::value && std::is_signed<U>::value, double, T>::type;
                if constexpr (std::is_signed<U>::value) {
                    if (b < 0)
                        return R(R(1) / ipow(R(a), 0u - static_cast<unsigned int>(b)));
                }
                return ipow(R(a), static_cast<unsigned int>(b));
            } else {
                return std::pow(a, b);
            }
        }
        // std::pow has no half overload, so a half argument makes the float/double/long double
        // overloads equally good (ambiguous).
        template <typename T, std::enable_if_t<std::is_floating_point<T>::value> * = nullptr>
        DACE_HDFI auto pow(const dace::float16 &a, const T &b) {
            return std::pow(T(a), b);
        }
        template <typename T, std::enable_if_t<std::is_arithmetic<T>::value> * = nullptr>
        DACE_HDFI auto pow(const T &a, const dace::float16 &b) {
            return std::pow(a, float(b));
        }
        static DACE_HDFI dace::float16 pow(const dace::float16 &a, const dace::float16 &b) {
            return dace::float16(std::pow(float(a), float(b)));
        }
        // ``a ** (p / q)`` computed in F (float for a half, double for an integral base) and returned as R (the base's
        // type, double for an integral base as ``int ** float`` in NumPy). Dividing in F avoids integer division and
        // half overflow.
        template <typename T, typename P, typename Q>
        DACE_HDFI auto rational_pow(const T &a, const P &p, const Q &q) {
            using R = typename std::conditional<std::is_integral<T>::value, double, T>::type;
            using F = typename std::conditional<std::is_integral<T>::value, double, decltype(a + 0.0f)>::type;
            const F e = F(p) / F(q);
            return R(pow(F(a), e));
        }

        template <typename T, typename std::enable_if<std::is_integral<T>::value>::type * = nullptr>
        DACE_CONSTEXPR DACE_HDFI T ifloor(const T &a) {
            return a;
        }

        template <typename T, typename std::enable_if<std::is_floating_point<T>::value>::type * = nullptr>
        DACE_CONSTEXPR DACE_HDFI int ifloor(const T &a) {
            return (int)std::floor(a);
        }

        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T sin(const T &a) {
            return std::sin(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T sinh(const T &a) {
            return std::sinh(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T cos(const T &a) {
            return std::cos(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T cosh(const T &a) {
            return std::cosh(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T tan(const T &a) {
            return std::tan(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T tanh(const T &a) {
            return std::tanh(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T sqrt(const T &a) {
            return std::sqrt(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T log(const T &a) {
            return std::log(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T log10(const T &a) {
            return std::log10(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T log1p(const T &a) {
            return std::log1p(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T log2(const T &a) {
            return std::log2(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T exp2(const T &a) {
            return (T)std::exp2(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T expm1(const T &a) {
            return (T)std::expm1(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T asin(const T &a) {
            return std::asin(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T asinh(const T &a) {
            return std::asinh(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T acos(const T &a) {
            return std::acos(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T acosh(const T &a) {
            return std::acosh(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T atan(const T &a) {
            return std::atan(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T atan2(const T &a, const T &b) {
            return std::atan2(a, b);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T atanh(const T &a) {
            return std::atanh(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T cbrt(const T &a) {
            return std::cbrt(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T fmod(const T &a, const T &b) {
            return std::fmod(a, b);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T lgamma(const T &a) {
            return std::lgamma(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T tgamma(const T &a) {
            return std::tgamma(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T ceil(const T &a) {
            return std::ceil(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T trunc(const T &a) {
            return std::trunc(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T erf(const T &a) {
            return std::erf(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T erfc(const T &a) {
            return std::erfc(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T nearbyint(const T &a) {
            return std::nearbyint(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T round(const T &a) {
            return std::round(a);
        }
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI T hypot(const T &a, const T &b) {
            return std::hypot(a, b);
        }

        // Fused multiply-add ``a*b + c``, where ``cppunparse`` sends the tasklet-body
        // ``fma(a, b, c)``.  Forwards verbatim, so 32/64-bit stay bit-identical.
        template <typename T, typename U, typename V>
        DACE_CONSTEXPR DACE_HDFI auto fma(const T &a, const U &b, const V &c) {
            return std::fma(a, b, c);
        }

// A 16-bit float makes all three std::fma overloads equally good (ambiguous), so this
// routes through float explicitly. Not DACE_CONSTEXPR: __half(float) never folds.
#define DACE_MATH_FMA_LP(TYPE)                                               \
    static DACE_HDFI TYPE fma(const TYPE &a, const TYPE &b, const TYPE &c) { \
        return TYPE(std::fma(float(a), float(b), float(c)));                 \
    }
        DACE_MATH_FMA_LP(dace::float16)
        DACE_MATH_FMA_LP(dace::bfloat16)
#undef DACE_MATH_FMA_LP

// 16-bit floats have no libm entry of their own: cast to fp32, call that, cast back -- the same
// route ``fma`` above needed, rather than leaning on user-defined-conversion ranking between the
// float/double/long double overloads of ``std::sqrt``/``exp``/``log``.
#define DACE_MATH_UNARY_LP(NAME, TYPE) \
    static DACE_HDFI TYPE NAME(const TYPE &a) { return TYPE(std::NAME(float(a))); }
        DACE_MATH_UNARY_LP(sqrt, dace::float16)
        DACE_MATH_UNARY_LP(sqrt, dace::bfloat16)
// ``dace::float16`` IS ``half`` under CUDA, where dace/cuda/halfvec.cuh already declares a native
// ``exp(half)``: a second, equally viable overload makes every fp16 ``exp`` ambiguous and nvcc
// rejects the whole translation unit. HIP compiles that header too, and gets its ``exp(half)`` there.
#if !defined(__CUDACC__) && !defined(__HIPCC__)
        DACE_MATH_UNARY_LP(exp, dace::float16)
#endif
        DACE_MATH_UNARY_LP(exp, dace::bfloat16)
        DACE_MATH_UNARY_LP(log, dace::float16)
        DACE_MATH_UNARY_LP(log, dace::bfloat16)
#if defined(__CUDACC__) || defined(__HIPCC__)
        DACE_MATH_UNARY_LP(cbrt, dace::float16)
        DACE_MATH_UNARY_LP(exp2, dace::float16)
        DACE_MATH_UNARY_LP(expm1, dace::float16)
        DACE_MATH_UNARY_LP(log10, dace::float16)
        DACE_MATH_UNARY_LP(log1p, dace::float16)
        DACE_MATH_UNARY_LP(log2, dace::float16)
        DACE_MATH_UNARY_LP(sin, dace::float16)
        DACE_MATH_UNARY_LP(sinh, dace::float16)
        DACE_MATH_UNARY_LP(cos, dace::float16)
        DACE_MATH_UNARY_LP(cosh, dace::float16)
        DACE_MATH_UNARY_LP(tan, dace::float16)
        DACE_MATH_UNARY_LP(asin, dace::float16)
        DACE_MATH_UNARY_LP(asinh, dace::float16)
        DACE_MATH_UNARY_LP(acos, dace::float16)
        DACE_MATH_UNARY_LP(acosh, dace::float16)
        DACE_MATH_UNARY_LP(atan, dace::float16)
        DACE_MATH_UNARY_LP(atanh, dace::float16)
        DACE_MATH_UNARY_LP(lgamma, dace::float16)
        DACE_MATH_UNARY_LP(tgamma, dace::float16)
        DACE_MATH_UNARY_LP(ceil, dace::float16)
        DACE_MATH_UNARY_LP(trunc, dace::float16)
        DACE_MATH_UNARY_LP(erf, dace::float16)
        DACE_MATH_UNARY_LP(erfc, dace::float16)
        DACE_MATH_UNARY_LP(nearbyint, dace::float16)
        DACE_MATH_UNARY_LP(round, dace::float16)
#endif
#undef DACE_MATH_UNARY_LP

#if defined(__CUDACC__) || defined(__HIPCC__)
        // The binary ones take ``(const T&, const T&)``, so a half beside a built-in deduces no ``T``.
        // As with the operators, the half is promoted to float; half with half stays half.
#define DACE_MATH_BINARY_HALF(NAME)                                                       \
    static DACE_HDFI dace::float16 NAME(const dace::float16 &a, const dace::float16 &b) { \
        return dace::float16(std::NAME(float(a), float(b)));                              \
    }                                                                                     \
    template <typename T, std::enable_if_t<std::is_arithmetic<T>::value> * = nullptr>     \
    DACE_HDFI auto NAME(const dace::float16 &a, const T &b) {                             \
        return std::NAME(float(a), b);                                                    \
    }                                                                                     \
    template <typename T, std::enable_if_t<std::is_arithmetic<T>::value> * = nullptr>     \
    DACE_HDFI auto NAME(const T &a, const dace::float16 &b) {                             \
        return std::NAME(a, float(b));                                                    \
    }
        DACE_MATH_BINARY_HALF(atan2)
        DACE_MATH_BINARY_HALF(fmod)
        DACE_MATH_BINARY_HALF(hypot)
#undef DACE_MATH_BINARY_HALF
#endif

#ifdef DACE_THRUST_COMPLEX
// ``std::`` has no ``thrust::complex`` overloads; only functions thrust implements are listed.
#define DACE_MATH_THRUST_COMPLEX(NAME)                                              \
    template <typename T>                                                           \
    DACE_CONSTEXPR DACE_HDFI thrust::complex<T> NAME(const thrust::complex<T> &a) { \
        return thrust::NAME(a);                                                     \
    }
        DACE_MATH_THRUST_COMPLEX(exp)
        DACE_MATH_THRUST_COMPLEX(log)
        DACE_MATH_THRUST_COMPLEX(log10)
        DACE_MATH_THRUST_COMPLEX(sqrt)
        DACE_MATH_THRUST_COMPLEX(sin)
        DACE_MATH_THRUST_COMPLEX(cos)
        DACE_MATH_THRUST_COMPLEX(tan)
        DACE_MATH_THRUST_COMPLEX(sinh)
        DACE_MATH_THRUST_COMPLEX(cosh)
        DACE_MATH_THRUST_COMPLEX(tanh)
        DACE_MATH_THRUST_COMPLEX(asin)
        DACE_MATH_THRUST_COMPLEX(acos)
        DACE_MATH_THRUST_COMPLEX(atan)
        DACE_MATH_THRUST_COMPLEX(asinh)
        DACE_MATH_THRUST_COMPLEX(acosh)
        DACE_MATH_THRUST_COMPLEX(atanh)
#undef DACE_MATH_THRUST_COMPLEX
#endif
    }  // namespace math

    namespace cmath {
        template <typename T>
        DACE_CONSTEXPR std::complex<T> exp(const std::complex<T> &a) {
            return std::exp(a);
        }

#ifdef DACE_THRUST_COMPLEX
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI thrust::complex<T> exp(const thrust::complex<T> &a) {
            return thrust::exp(a);
        }
#endif

        template <typename T>
        DACE_CONSTEXPR std::complex<T> conj(const std::complex<T> &a) {
            return std::conj(a);
        }

#ifdef DACE_THRUST_COMPLEX
        template <typename T>
        DACE_CONSTEXPR DACE_HDFI thrust::complex<T> conj(const thrust::complex<T> &a) {
            return thrust::conj(a);
        }
#endif
    }  // namespace cmath

}  // namespace dace

// Codegen emits the bare ``ipow`` in loop bounds and interstate edges, only for an exponent proven non-negative
using dace::math::ipow;

#endif  // __DACE_MATH_H
