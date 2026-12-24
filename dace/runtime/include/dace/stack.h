// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef __DACE_STACK_H
#define __DACE_STACK_H

// Room for arrays whose size only the running program knows, on the stack of the main thread and of every OpenMP
// thread. Every program calls dace::stack::make_room(whether it has some) in its initializer, before its first parallel
// region: a team that another program started keeps its stacks, so the first program of a process has to ask for the
// size, whatever its own arrays.
//
// - Main thread: the soft stack limit goes up to the hard limit. A soft limit below the usual 8 MB was chosen by the
//   user and stays.
// - OpenMP threads: OMP_STACKSIZE (or KMP_/GOMP_STACKSIZE) if it is set, otherwise THREAD_STACK, less where the address
//   space or the memory the system may promise is limited. Only what a thread touches becomes real memory.
//
// A thread the user started, and called the program on, keeps the stack it was started with. So do the threads of a
// team that ran before the first program. They are not ended: their thread-private data belongs to whoever set it.

#ifndef _WIN32
#include <pthread.h>
#include <sys/resource.h>
#include <unistd.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __APPLE__
#include <dlfcn.h>
#elif defined(_OPENMP)
// Only LLVM's runtime (and those made from it) has these two; which runtime the process has shows at load time only.
extern "C" __attribute__((weak)) void kmp_set_stacksize_s(size_t);
extern "C" __attribute__((weak)) size_t kmp_get_stacksize_s(void);
#endif
#endif

namespace dace {
    namespace stack {

#ifdef _WIN32
        static inline void make_room(bool) {}  // the linker fixes the stack size
#else

        static constexpr size_t THREAD_STACK = size_t(512) << 20;
        static constexpr rlim_t LOWEST_DEFAULT = rlim_t(8000) << 10;  // macOS starts with 8176 KB, Linux with 8192 KB

        static inline void raise_main_thread_limit() {
            struct rlimit limit;
            if (getrlimit(RLIMIT_STACK, &limit) != 0 || limit.rlim_cur < LOWEST_DEFAULT ||
                limit.rlim_cur == limit.rlim_max)
                return;
            limit.rlim_cur = limit.rlim_max;
            setrlimit(RLIMIT_STACK, &limit);
        }

#ifdef _OPENMP
        // The size the user asked for in bytes, 0 without one. A number without a unit counts kilobytes, bytes for
        // KMP_STACKSIZE.
        static inline size_t requested_by_user() {
            for (const char *name : {"KMP_STACKSIZE", "OMP_STACKSIZE", "GOMP_STACKSIZE"}) {
                const char *text = std::getenv(name);
                if (!text)
                    continue;
                char *unit;
                const size_t number = std::strtoull(text, &unit, 10);
                while (*unit == ' ')
                    ++unit;
                switch (*unit) {
                    case 'b':
                    case 'B':
                        return number;
                    case 'k':
                    case 'K':
                        return number << 10;
                    case 'm':
                    case 'M':
                        return number << 20;
                    case 'g':
                    case 'G':
                        return number << 30;
                    default:
                        return name[0] == 'K' ? number : number << 10;
                }
            }
            return 0;
        }

        // A field of /proc/meminfo in bytes, 0 if there is none.
        static inline size_t memory_info(const char *field) {
            size_t value = 0;
            if (FILE *info = std::fopen("/proc/meminfo", "r")) {
                char line[256];
                while (std::fgets(line, sizeof(line), info))
                    if (std::strncmp(line, field, std::strlen(field)) == 0) {
                        value = std::strtoull(line + std::strlen(field) + 1, nullptr, 10) << 10;
                        break;
                    }
                std::fclose(info);
            }
            return value;
        }

        // THREAD_STACK, or a share of half the address space that is left where that is limited: a stack that cannot be
        // reserved stops the program when its team starts.
        static inline size_t affordable() {
            size_t size = THREAD_STACK;
            const size_t threads = size_t(omp_get_max_threads());
            const auto share = [&](size_t limit, size_t used) {
                const size_t part = (limit > used ? limit - used : 0) / 2 / threads;
                if (part < size)
                    size = part;
            };
            struct rlimit space;
            if (getrlimit(RLIMIT_AS, &space) == 0 && space.rlim_cur != RLIM_INFINITY) {
                size_t pages = 0;
                if (FILE *own = std::fopen("/proc/self/statm", "r")) {
                    if (std::fscanf(own, "%zu", &pages) != 1)
                        pages = 0;
                    std::fclose(own);
                }
                share(size_t(space.rlim_cur), pages * size_t(sysconf(_SC_PAGESIZE)));
            }
            if (FILE *mode = std::fopen("/proc/sys/vm/overcommit_memory", "r")) {
                const bool strict = std::fgetc(mode) == '2';  // every reserved stack counts as used memory
                std::fclose(mode);
                if (strict)
                    share(memory_info("CommitLimit"), memory_info("Committed_AS"));
            }
            return size & ~((size_t(1) << 16) - 1);  // whole pages, whatever their size
        }

        static inline void size_openmp_threads(bool large_arrays) {
            if (omp_in_parallel())
                return;  // the threads that run this program exist already
            const size_t asked = requested_by_user();
            const size_t wanted = asked ? asked : affordable();
#ifdef __APPLE__
            const auto llvm_set = reinterpret_cast<void (*)(size_t)>(dlsym(RTLD_DEFAULT, "kmp_set_stacksize_s"));
            const auto llvm_get = reinterpret_cast<size_t (*)()>(dlsym(RTLD_DEFAULT, "kmp_get_stacksize_s"));
#else
            void (*const llvm_set)(size_t) = kmp_set_stacksize_s;
            size_t (*const llvm_get)() = kmp_get_stacksize_s;
#endif
            if (llvm_set && llvm_get) {
                const size_t current = llvm_get();
                if (current == wanted || (!asked && current > wanted))
                    return;
                llvm_set(wanted);
                // The runtime takes no size once it has started threads.
                if (large_arrays && !asked && llvm_get() < wanted)
                    std::fprintf(
                        stderr,
                        "DaCe: the OpenMP threads of this process already run with stacks of %zu MB. Large arrays of "
                        "this program may overflow them; if it crashes, start the process with OMP_STACKSIZE=%zuM.\n",
                        current >> 20, wanted >> 20);
                return;
            }
#ifdef __GLIBC__
            // GCC's runtime starts its threads with the default attributes unless OMP_STACKSIZE was set when it was
            // loaded.
            pthread_attr_t attributes;
            if (pthread_getattr_default_np(&attributes) != 0)
                return;
            size_t current = 0;
            pthread_attr_getstacksize(&attributes, &current);
            if (current != wanted && (asked || current < wanted) && pthread_attr_setstacksize(&attributes, wanted) == 0)
                pthread_setattr_default_np(&attributes);
            pthread_attr_destroy(&attributes);
#endif
        }
#endif  // _OPENMP

        static inline void make_room(bool large_arrays) {
            raise_main_thread_limit();
#ifdef _OPENMP
            size_openmp_threads(large_arrays);
#endif
        }
#endif  // _WIN32

    }  // namespace stack
}  // namespace dace

#endif  // __DACE_STACK_H
