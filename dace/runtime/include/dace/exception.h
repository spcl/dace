// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
#ifndef __DACE_EXCEPTION_H
#define __DACE_EXCEPTION_H

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace dace {

    /**
     * The exception that a program raised (see dace.dtypes.callback, ``deferred``).
     *
     * Programs do not throw C++ exceptions and do not need Python. They record the first exception, whose name is not
     * null, and return. The caller obtains this object with ``__dace_get_exception``.
     *
     * If a callback into Python raises an exception, the function that called it only sets ``failed``. In both cases,
     * the program tests this flag after the call and jumps to its end. dace.codegen.compiled_sdfg.ProgramException must
     * have the same layout.
     */
    struct ProgramException {
        static constexpr std::size_t ARGUMENT_BYTES = 16;

        std::atomic<const char *> name{nullptr};  ///< The function that raises the exception in Python
        const char *description = nullptr;        ///< The statement that raises the exception
        unsigned char *arguments = nullptr;       ///< The arguments of the function, ARGUMENT_BYTES bytes each
        std::atomic<bool> claimed{false};
        std::atomic<bool> failed{false};  ///< Whether the program must end, also set by the caller (from callbacks)

        ProgramException() = default;
        ProgramException(const ProgramException &) = delete;
        ProgramException &operator=(const ProgramException &) = delete;
        ~ProgramException() { std::free(arguments); }

        /// Records an exception, unless the program already raised one. Threads can call this at the same time.
        template <typename... Arguments>
        void record(const char *function, const char *statement, const Arguments &...values) {
            static_assert(((sizeof(Arguments) <= ARGUMENT_BYTES) && ...), "Arguments must be scalars");
            if (claimed.exchange(true))
                return;
            std::free(arguments);
            arguments = static_cast<unsigned char *>(std::calloc(sizeof...(Arguments) + 1, ARGUMENT_BYTES));
            [[maybe_unused]] unsigned char *next = arguments;
            ((std::memcpy(next, &values, sizeof(Arguments)), next += ARGUMENT_BYTES), ...);
            description = statement;
            name.store(function, std::memory_order_release);
            failed.store(true, std::memory_order_release);
        }

        /// Whether the program or a callback raised an exception
        bool occurred() const { return failed.load(std::memory_order_relaxed); }

        void reset() {
            name.store(nullptr, std::memory_order_relaxed);
            claimed.store(false, std::memory_order_relaxed);
            failed.store(false, std::memory_order_relaxed);
        }
    };

}  // namespace dace

/// Whether the program must end because of an exception, for the code of tasklets
#define __dace_exception_occurred() (__state->exception.occurred())

#endif  // __DACE_EXCEPTION_H
