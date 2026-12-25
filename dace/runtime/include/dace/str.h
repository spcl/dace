// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
#ifndef __DACE_STR_H
#define __DACE_STR_H

#include <charconv>
#include <cmath>
#include <string>
#include <type_traits>

namespace dace {

    // Converts a number to the text that str() returns in Python. Used by formatted strings in tasklets.
    template <typename T>
    std::string str(const T &value) {
        if constexpr (std::is_same_v<T, bool>) {
            return value ? "True" : "False";
        } else if constexpr (std::is_integral_v<T>) {
            return std::to_string(value);
        } else {
            const double number = static_cast<double>(value);
            if (std::isnan(number))
                return "nan";
            if (std::isinf(number))
                return number < 0 ? "-inf" : "inf";
            const double magnitude = std::abs(number);
            const bool is_fixed = magnitude == 0 || (magnitude >= 1e-4 && magnitude < 1e16);
            const auto format = is_fixed ? std::chars_format::fixed : std::chars_format::scientific;
            char buffer[64];
            std::to_chars_result end;
            if constexpr (std::is_same_v<T, float>)
                end = std::to_chars(buffer, buffer + sizeof(buffer), value, format);
            else
                end = std::to_chars(buffer, buffer + sizeof(buffer), number, format);
            std::string result(buffer, end.ptr);
            if (is_fixed && result.find('.') == std::string::npos)
                result += ".0";
            return result;
        }
    }

}  // namespace dace

#endif  // __DACE_STR_H
