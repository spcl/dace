// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
#ifndef __DACE_PYTHON_ARRAYS_H
#define __DACE_PYTHON_ARRAYS_H

#include <cstddef>
#include <cstdint>
#include <new>

namespace dace {

    /**
     * Allocates the arrays of a program that callbacks receive. A Python function can keep its arguments, so that their
     * memory must exist as long as a Python object refers to it.
     *
     * The Python interpreter sets the functions with ``__dace_get_python_arrays`` after it initialized the program. If
     * they are null, as in programs that other languages call, the program owns the memory.
     * dace.codegen.compiled_sdfg.PythonArrays must have the same layout.
     */
    struct PythonArrays {
        void *(*allocate_function)(std::uint64_t bytes) = nullptr;  ///< Returns null if there is not enough memory
        void (*release_function)(void *pointer) = nullptr;          ///< Python may still use the memory afterwards

        template <typename T>
        T *allocate(std::size_t size) const {
            if (allocate_function == nullptr)
                return static_cast<T *>(::operator new(size * sizeof(T)));
            void *result = allocate_function(size * sizeof(T));
            if (result == nullptr)
                throw std::bad_alloc();
            return static_cast<T *>(result);
        }

        void release(void *pointer) const {
            if (release_function == nullptr)
                ::operator delete(pointer);
            else
                release_function(pointer);
        }
    };

}  // namespace dace

#endif  // __DACE_PYTHON_ARRAYS_H
