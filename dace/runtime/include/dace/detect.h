// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef __DACE_DETECT_H
#define __DACE_DETECT_H

// Duplicate detection and find-first helpers shared by library-node expansions.

#include <cmath>
#include <cstdint>
#include <exception>
#include <memory>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "types.h"

namespace dace {

    //: Elements one SIMD block of find_first_index scans before checking for an early exit.
    static constexpr long long FIND_FIRST_SIMD_BLOCK = 64;

    //: Chunk size of find_first_index, as a multiple of sqrt(span).
    static constexpr double FIND_FIRST_CHUNK_SCALE = 8.0;

    //: Floor on how many chunks each thread gets.
    static constexpr long long FIND_FIRST_CHUNKS_PER_THREAD = 4;

    // Chunk size find_first_index splits a span-element range into.
    inline long long find_first_chunk(long long span, bool parallel) {
        long long chunk = (long long)(FIND_FIRST_CHUNK_SCALE * std::sqrt((double)span));
        long long threads = 1;
#ifdef _OPENMP
        if (parallel)
            threads = (long long)omp_get_max_threads();
#endif
        long long ceiling = span / (FIND_FIRST_CHUNKS_PER_THREAD * threads);
        if (ceiling < 1)
            ceiling = 1;
        if (chunk > ceiling)
            chunk = ceiling;
        if (chunk < 1)
            chunk = 1;
        return chunk;
    }

    //: Minimum elements before spawning an OpenMP team for duplicate or positivity scans.
    static constexpr long long DETECT_OMP_MIN_ELEMENTS = 16384;

    //: Prefix detect_collision probes serially first: floor plus a multiple of sqrt(capacity). By the birthday
    //: bound, indices drawn from capacity slots repeat within ~sqrt(capacity) entries, so a repeating index ends
    //: the check there instead of after two full passes.
    static constexpr long long DETECT_PREFIX_FLOOR = 1024;
    static constexpr double DETECT_PREFIX_SCALE = 4.0;

    /**
     * Duplicate detection over a scatter index: tagged-write + verify, O(n), no sort.
     * Returns 1 if any duplicate was found, 0 otherwise. ``owner`` needs no initialization;
     * values outside ``[lowest, lowest + capacity)`` are skipped: the caller says they are no slot.
     */
    template <typename T, typename TagT>
    inline long long detect_collision(const T *idx, long long n, TagT *owner, long long capacity, bool parallel = true,
                                      long long lowest = 0) {
        // A guard (parallel) whose team has one thread runs its scatter in order either way, correct for any indices:
        // report a collision (never unsafe) and skip the two passes. A nested caller (parallel false) gets the exact
        // answer.
#ifdef _OPENMP
        if (parallel && omp_get_max_threads() == 1)
            return 1;
#else
        if (parallel)
            return 1;
#endif
        // Tag + verify a prefix: a duplicate there ends the check, a prefix spanning all of idx is the answer.
        long long head = DETECT_PREFIX_FLOOR + (long long)(DETECT_PREFIX_SCALE * std::sqrt((double)capacity));
        if (head > n)
            head = n;
        for (long long i = 0; i < head; ++i) {
            const long long v = static_cast<long long>(idx[i]) - lowest;
            if (v >= 0 && v < capacity)
                owner[v] = static_cast<TagT>(i);
        }
        for (long long i = 0; i < head; ++i) {
            const long long v = static_cast<long long>(idx[i]) - lowest;
            if (v >= 0 && v < capacity && static_cast<long long>(owner[v]) != i)
                return 1;
        }
        if (head == n)
            return 0;
        // Tag stores race by design (the last writer wins): relaxed atomics, ordered before pass 2 by the barrier that
        // ends the loop.
#pragma omp parallel for if (parallel : parallel && n >= DETECT_OMP_MIN_ELEMENTS)
        for (long long i = 0; i < n; ++i) {
            const long long v = static_cast<long long>(idx[i]) - lowest;
            if (v >= 0 && v < capacity) {
#pragma omp atomic write
                owner[v] = static_cast<TagT>(i);
            }
        }
        long long c = 0;
#pragma omp parallel for simd if (parallel : parallel && n >= DETECT_OMP_MIN_ELEMENTS) reduction(| : c)
        for (long long i = 0; i < n; ++i) {
            const long long v = static_cast<long long>(idx[i]) - lowest;
            if (v >= 0 && v < capacity)
                c |= (static_cast<long long>(owner[v]) != i) ? 1LL : 0LL;
        }
        return c;
    }

    // detect_collision sizing its own tag buffer over the span of the values from `lowest` on; costs one extra pass,
    // and the buffer is kept per thread, grown only with that span, so a repeat call pays no allocation. A buffer that
    // cannot be had reports a collision, and so does a span over 2 * (n + reach), where `reach` (0: unknown) is the
    // scattered array's extent: slots span at most `reach`, so only values that are no slot (a masked scatter's far
    // sentinel) can be that far apart. Prefer the overload above when the values' range is known.
    template <typename T>
    inline long long detect_collision(const T *idx, long long n, bool parallel = true, long long lowest = 0,
                                      long long reach = 0) {
#ifdef _OPENMP
        if (parallel && omp_get_max_threads() == 1)
            return 1;
#else
        if (parallel)
            return 1;
#endif
        long long mn = INT64_MAX;
        long long mx = INT64_MIN;
#pragma omp parallel for simd if (parallel : parallel && n >= DETECT_OMP_MIN_ELEMENTS) reduction(min : mn) \
    reduction(max : mx)
        for (long long i = 0; i < n; ++i) {
            const long long v = static_cast<long long>(idx[i]);
            mn = v >= lowest && v < mn ? v : mn;
            mx = v >= lowest && v > mx ? v : mx;
        }
        if (mx < mn)
            return 0;  // no value is a slot
        const unsigned long long span = static_cast<unsigned long long>(mx) - static_cast<unsigned long long>(mn) + 1;
        if (reach > 0 && span / 2 > static_cast<unsigned long long>(n) + static_cast<unsigned long long>(reach))
            return 1;
        static thread_local std::vector<long long> owner;
        if (owner.size() < span) {
            try {
                owner.resize(static_cast<size_t>(span));
            } catch (const std::exception &) {
                return 1;
            }
        }
        return detect_collision(idx, n, owner.data(), static_cast<long long>(span), parallel, mn);
    }

    /**
     * Duplicate detection within each of ``rows`` consecutive rows of ``idx`` (``n / rows`` values each), O(n):
     * a value may repeat across rows, not inside one. Threads take blocks of rows, each with its own marker of
     * ``capacity`` slots filled with -1 once per call and stamped with the row, so no reset between rows.
     * Thread 0 uses ``owner``; every other thread keeps its marker across calls. Returns 1 if a row holds a duplicate,
     * 0 otherwise; values outside
     * ``[0, capacity)`` are skipped.
     */
    template <typename T, typename TagT>
    inline long long detect_collision(const T *idx, long long n, long long rows, TagT *owner, long long capacity,
                                      bool parallel) {
        // Same one-thread rule as the tag-array overload.
#ifdef _OPENMP
        if (parallel && omp_get_max_threads() == 1)
            return 1;
#else
        if (parallel)
            return 1;
#endif
        const long long cols = rows > 0 ? n / rows : 0;
        long long c = 0;
#pragma omp parallel if (parallel : parallel && n >= DETECT_OMP_MIN_ELEMENTS) reduction(| : c)
        {
            TagT *mark = owner;
#ifdef _OPENMP
            // Threads other than 0 keep their marker across calls, grown only with capacity.
            static thread_local std::vector<TagT> spare;
            if (omp_get_thread_num() != 0) {
                if (static_cast<long long>(spare.size()) < capacity)
                    spare.resize(static_cast<size_t>(capacity));
                mark = spare.data();
            }
#endif
            for (long long v = 0; v < capacity; ++v)
                mark[v] = static_cast<TagT>(-1);
#pragma omp for schedule(static)
            for (long long r = 0; r < rows; ++r) {
                for (long long i = r * cols; i < (r + 1) * cols; ++i) {
                    const long long v = static_cast<long long>(idx[i]);
                    if (v < 0 || v >= capacity)
                        continue;
                    if (static_cast<long long>(mark[v]) == r)
                        c = 1;
                    mark[v] = static_cast<TagT>(r);
                }
            }
        }
        return c;
    }

    // Whether every element of `a` is strictly positive: 1 if all are, 0 if any is not.
    template <typename T>
    inline long long detect_all_positive(const T *a, long long n, bool parallel = true) {
        long long ok = 1;
#pragma omp parallel for simd if (parallel : parallel && n >= DETECT_OMP_MIN_ELEMENTS) reduction(min : ok)
        for (long long i = 0; i < n; ++i) {
            const long long flag = a[i] > 0 ? 1 : 0;
            ok = flag < ok ? flag : ok;
        }
        return ok;
    }

    /**
     * The smallest ``i`` in ``[begin, end)`` for which ``pred(i)`` holds, or ``end`` if none does.
     * ``pred`` must be side-effect free. The shared hint races by design but never goes below
     * the answer, so a lost update only costs pruning, never correctness.
     */
    template <typename Pred>
    inline long long find_first_index(long long begin, long long end, Pred pred, bool parallel = true) {
        if (begin >= end)
            return end;
        const long long span = end - begin;
        const long long chunk = find_first_chunk(span, parallel);
        const long long nchunks = (span + chunk - 1) / chunk;
        long long best = end;
        long long hint = end;

#pragma omp parallel for schedule(dynamic, 1) if (parallel : parallel) reduction(min : best)
        for (long long c = 0; c < nchunks; ++c) {
            long long seen;
#pragma omp atomic read
            seen = hint;
            const long long lo = begin + c * chunk;
            if (lo >= seen)
                continue;  // this chunk cannot hold the minimum
            long long hi = lo + chunk;
            if (hi > end)
                hi = end;
            if (hi > seen)
                hi = seen;  // nothing at or past the hint can win

            long long found = end;
            for (long long b = lo; b < hi; b += FIND_FIRST_SIMD_BLOCK) {
                long long be = b + FIND_FIRST_SIMD_BLOCK;
                if (be > hi)
                    be = hi;
                long long block = end;
#pragma omp simd reduction(min : block)
                for (long long i = b; i < be; ++i) {
                    const long long v = pred(i) ? i : end;
                    block = v < block ? v : block;
                }
                if (block < end) {
                    found = block;
                    break;
                }
            }
            if (found < end) {
                if (found < best)
                    best = found;  // the ANSWER: a reduction, so no update can be lost
                long long cur;
#pragma omp atomic read
                cur = hint;
                if (found < cur) {
                    // advisory hint, races by design (see function doc)
#pragma omp atomic write
                    hint = found;
                }
            }
        }
        return best;
    }

}  // namespace dace

#endif  // __DACE_DETECT_H
