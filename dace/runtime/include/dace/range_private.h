// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// Range-privatized scatter reductions on the CPU (``Map.omp_range_privatize``): each thread of a parallel loop takes
// one contiguous chunk of its iterations (``Order``: in index order, or sorted by the first row each writes when that
// narrows the threads' spans enough to pay), accumulates into a private copy of only the rows its chunk writes, and
// the copies are folded into the shared array by row owner in a fixed thread order.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#if __has_include(<unistd.h>)
#include <unistd.h>
#endif
#if __has_include(<sys/resource.h>)
#include <sys/resource.h>
#endif

#include "reduction.h"

namespace dace {
namespace range_private {

// The value a private row starts at: the identity of ``R`` on ``T``.
template <ReductionType R, typename T>
inline T identity() {
  if constexpr (R == ReductionType::Sum || R == ReductionType::Logical_Or || R == ReductionType::Bitwise_Or ||
                R == ReductionType::Bitwise_Xor) {
    return T(0);
  } else if constexpr (R == ReductionType::Product || R == ReductionType::Logical_And) {
    return T(1);
  } else if constexpr (R == ReductionType::Bitwise_And) {
    static_assert(std::is_integral<T>::value, "bitwise reduction of a non-integral type");
    return T(~T(0));
  } else if constexpr (R == ReductionType::Min) {
    static_assert(std::numeric_limits<T>::is_specialized, "min reduction of an unordered type");
    return std::numeric_limits<T>::has_infinity ? std::numeric_limits<T>::infinity() : std::numeric_limits<T>::max();
  } else {
    static_assert(R == ReductionType::Max, "operator without a range-private identity");
    static_assert(std::numeric_limits<T>::is_specialized, "max reduction of an unordered type");
    return std::numeric_limits<T>::has_infinity ? -std::numeric_limits<T>::infinity()
                                                : std::numeric_limits<T>::lowest();
  }
}

// A thread updates the shared rows atomically instead of privatizing its span when the span has more than this
// many rows per update: filling and folding a row then costs more than the atomic updates it saves (fitted on
// MI300A to random indices, 24 and 48 threads; sorted sparse indices would break even nearer one row per update).
constexpr int64_t kRowsPerUpdate = 6;

// Sorting the iterations pays when the threads' private rows exceed this many bytes per thread unsorted.
constexpr int64_t kSortBytesPerThread = int64_t(1) << 20;
// ... and sorting narrows them at least this many times.
constexpr int64_t kSortGain = 2;
// Most buckets the iterations are counting-sorted into.
constexpr int64_t kSortBuckets = 4096;
// Most iterations a chunk's start moves forward to the first one writing no row of the chunk before it.
constexpr int64_t kCutSearch = 4096;

// Most iterations of a chunk the sample ahead of the pre-pass visits.
constexpr int64_t kSampleIterations = 1024;

// Whether an order of ``n`` iterations fits in the memory this process may still take (true where it cannot tell):
// the memory the system has free, and at most the ``RLIMIT_DATA`` soft limit (a harness's heap cap, which ``new``
// meets as ``std::bad_alloc``). Its keys and the permutation a sort adds take ``2 n`` int64, held to half of it.
inline bool fits_in_memory(int64_t n) {
  int64_t bytes = std::numeric_limits<int64_t>::max();
#if defined(_SC_AVPHYS_PAGES) && defined(_SC_PAGESIZE)
  const long pages = sysconf(_SC_AVPHYS_PAGES), page = sysconf(_SC_PAGESIZE);
  if (pages > 0 && page > 0) {
    bytes = int64_t(pages) * page;
  }
#endif
#if defined(RLIMIT_DATA)
  rlimit data;
  if (getrlimit(RLIMIT_DATA, &data) == 0 && data.rlim_cur != RLIM_INFINITY) {
    bytes = std::min<int64_t>(bytes, int64_t(data.rlim_cur));
  }
#endif
  return n < bytes / int64_t(4 * sizeof(int64_t));
}

// The stride at which a chunk of ``n`` iterations is sampled.
inline int64_t sample_step(int64_t n) { return std::max<int64_t>(1, n / kSampleIterations); }

// One accumulator of ``rows`` rows of ``row`` elements, shared by a team of at most ``nthreads`` threads.
// ``kAtomic``: the body can update the shared rows atomically instead, which a thread does when its span is long.
template <ReductionType R, typename T, bool kAtomic>
class Accumulator {
 public:
  Accumulator(int nthreads, int64_t rows, int64_t row) : spans_(nthreads), rows_(rows), row_(row) {}

  // Thread ``t``, which writes rows ``[lo, hi]`` with ``updates`` updates: returns the base its body accumulates
  // through, ``shared`` itself when ``atomic`` is set or no other thread writes those rows (``owned``), else a
  // private copy of those rows filled with the identity.
  T* open(int t, T* shared, int64_t lo, int64_t hi, int64_t updates, bool owned, bool& atomic) {
    lo = std::max<int64_t>(lo, 0);
    hi = std::min<int64_t>(hi, rows_ - 1);
    atomic = kAtomic && !owned && (hi < lo || hi - lo + 1 > kRowsPerUpdate * updates);
    Span& span = spans_[t];
    if (owned || atomic || hi < lo) {
      span.lo = 1;
      span.hi = 0;
      return shared;
    }
    const int64_t size = (hi - lo + 1) * row_;
    span.data.reset(new T[size]);
    std::fill_n(span.data.get(), size, identity<R, T>());
    span.lo = lo;
    span.hi = hi;
    return span.data.get() - lo * row_;
  }

  // Thread ``t`` of ``nthreads``, once every thread's body is done: folds its private rows into ``shared`` and
  // frees them. The union of all spans is cut into one block per thread; in round ``r`` thread ``t`` folds into
  // block ``(t + r) % nthreads`` once that block's previous folder is done, so every block takes its threads'
  // rows in one fixed order and the result does not depend on the schedule.
  void combine(int t, int nthreads, T* shared) {
    int64_t first = std::numeric_limits<int64_t>::max(), last = std::numeric_limits<int64_t>::min();
    for (int s = 0; s < nthreads; ++s) {
      if (spans_[s].hi >= spans_[s].lo) {
        first = std::min(first, spans_[s].lo);
        last = std::max(last, spans_[s].hi);
      }
    }
    Span& mine = spans_[t];
    const int64_t total = last - first + 1;
    const T* src = mine.hi >= mine.lo ? mine.data.get() - mine.lo * row_ : nullptr;
    for (int r = 0; r < nthreads && last >= first; ++r) {
      const int b = (t + r) % nthreads;
      Span& owner = spans_[b];
      while (owner.turn.load(std::memory_order_acquire) != r) {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
      }
      const int64_t lo = std::max(mine.lo, first + total * b / nthreads);
      const int64_t hi = std::min(mine.hi + 1, first + total * (b + 1) / nthreads);
      for (int64_t i = lo * row_; i < hi * row_; ++i) {
        wcr_fixed<R, T>::reduce(shared + i, src[i]);
      }
      owner.turn.store(r + 1, std::memory_order_release);
    }
    mine.data.reset();
  }

 private:
  struct alignas(64) Span {
    int64_t lo = 1, hi = 0;
    std::unique_ptr<T[]> data;
    std::atomic<int> turn{0};
  };
  std::vector<Span> spans_;
  const int64_t rows_, row_;
};

// The iterations ``[0, n)`` of a range-privatized map over a team, one contiguous chunk per thread, and the rows each
// thread's chunk writes per group of accumulators sharing their write sites. The pre-pass ``note``s every iteration
// in identity order; ``arrange`` then keeps that order or counting-sorts the iterations by the first row each
// writes, whichever the private rows favour, and sets the spans of the chunks in the chosen order.
class Order {
 public:
  static constexpr int64_t kNone = std::numeric_limits<int64_t>::max();

  Order(int nthreads, int64_t n, int groups) : n_(std::max<int64_t>(n, 0)), groups_(groups), stats_(nthreads) {
    restart();
  }

  // Forgets the order, so the pre-pass can ``note`` and ``arrange`` again. One thread, outside the passes.
  void restart() {
    for (Stats& s : stats_) {
      s = Stats();
      s.lo.assign(groups_, kNone);
      s.hi.assign(groups_, std::numeric_limits<int64_t>::min());
      s.updates.assign(groups_, 0);
      s.dlo.assign(groups_, kNone);
      s.dhi.assign(groups_, std::numeric_limits<int64_t>::min());
      s.owned.assign(groups_, 0);
    }
    perm_.reset();
    bounds_.clear();
    teams_ = 0;
  }

  // Whether this order, once ``arrange``d by a team of ``nthreads``, is the one a new ``Order(nthreads, n, groups)``
  // would build from the same indices.
  bool fits(int nthreads, int64_t n, int groups) const {
    return teams_ == nthreads && int(stats_.size()) == nthreads && n_ == std::max<int64_t>(n, 0) && groups_ == groups;
  }

  // The size of the team that ``arrange``d this order, 0 before.
  int teams() const { return teams_; }

  // The first iteration of chunk ``t`` of ``nthreads``: the even split until ``arrange`` moves it.
  int64_t first(int t, int nthreads) const { return bounds_.empty() ? n_ * t / nthreads : bounds_[t]; }

  // The iteration at position ``k`` of the chosen order.
  int64_t operator[](int64_t k) const { return perm_ ? perm_[k] : k; }

  // Whether the chosen order is the index order: then position ``k`` is iteration ``k``.
  bool identity() const { return !perm_; }

  // Every thread of the team, ahead of its pre-pass, with a sample of its chunk: every ``step``-th iteration wrote
  // rows ``[lo[g], hi[g]]`` of group ``g``, ``updates[g]`` times. Whether the samples already show that every
  // thread will update every group atomically (the rows its sample spans exceed ``kRowsPerUpdate`` per update of
  // the whole chunk): then no pre-pass and no order are needed, the unarranged order opens every accumulator
  // atomic. Every thread gets the same answer. The pre-pass keeps one key per iteration; an order whose keys exceed
  // the free memory is not built either when every group can update atomically (dbcsr's 10^11 block pairs).
  bool sampled_atomic(int t, int nthreads, const int64_t* lo, const int64_t* hi, const int64_t* updates, int64_t step,
                      const bool* atomic, const int64_t* rows) {
    bool mine = true, atomics = true, small = true;
    for (int g = 0; g < groups_; ++g) {
      mine = mine && atomic[g] && lo[g] <= hi[g] && hi[g] - lo[g] + 1 > kRowsPerUpdate * updates[g] * step;
      atomics = atomics && atomic[g];
      small = small && rows[g] <= updates[g] * step;
    }
    stats_[t].sampled = mine;
    stats_[t].small = small;
#pragma omp barrier
    bool all = true, every_small = true;
    for (int s = 0; s < nthreads; ++s) {
      all = all && stats_[s].sampled;
      every_small = every_small && stats_[s].small;
    }
    if (all) {
      return true;
    }
    if (every_small) {
      // Every row of every group takes no more updates than a chunk makes: each thread takes private copies of all
      // rows, which costs less than the pre-pass that would narrow them.
      Stats& stats = stats_[t];
      for (int g = 0; g < groups_; ++g) {
        stats.lo[g] = 0;
        stats.hi[g] = rows[g] - 1;
        stats.updates[g] = updates[g] * step;
      }
      return true;
    }
    if (t == 0 && !keys_ && (!atomics || fits_in_memory(std::max<int64_t>(n_, 1)))) {
      keys_.reset(new int64_t[std::max<int64_t>(n_, 1)]);
    }
#pragma omp barrier
    return !keys_;
  }

  // Thread ``t``'s iteration ``k`` writes rows ``[lo[g], hi[g]]`` of group ``g`` (none where ``lo[g] > hi[g]``),
  // ``updates[g]`` times.
  void note(int t, int64_t k, const int64_t* lo, const int64_t* hi, const int64_t* updates) {
    Stats& s = stats_[t];
    int64_t key = kNone;
    for (int g = 0; g < groups_; ++g) {
      s.updates[g] += updates[g];
      if (lo[g] > hi[g]) {
        continue;
      }
      key = std::min(key, lo[g]);
      s.lo[g] = std::min(s.lo[g], lo[g]);
      s.hi[g] = std::max(s.hi[g], hi[g]);
    }
    keys_[k] = key;
    if (key == kNone) {
      return;
    }
    s.kmin = std::min(s.kmin, key);
    s.kmax = std::max(s.kmax, key);
    for (int g = 0; g < groups_; ++g) {
      if (lo[g] <= hi[g]) {
        s.dlo[g] = std::min(s.dlo[g], lo[g] - key);
        s.dhi[g] = std::max(s.dhi[g], hi[g] - key);
      }
    }
  }

  // Every thread of the team, after its pre-pass: sorts when the private rows of all threads unsorted exceed
  // ``kSortBytesPerThread`` per thread and ``kSortGain`` times their estimate sorted (``row_bytes[g]``: the bytes of
  // a row of every accumulator of group ``g``). An unsorted order in which every thread would update every group
  // atomically (``atomic[g]``: all accumulators of group ``g`` can) is kept: the sort would buy private rows the
  // atomic updates already do without. Every thread decides alike from the published spans.
  void arrange(int t, int nthreads, const int64_t* row_bytes, const bool* atomic) {
#pragma omp barrier
    if (t == 0) {
      teams_ = nthreads;
    }
    int64_t kmin = kNone, kmax = std::numeric_limits<int64_t>::min(), unsorted = 0, sorted = 0;
    for (int s = 0; s < nthreads; ++s) {
      kmin = std::min(kmin, stats_[s].kmin);
      kmax = std::max(kmax, stats_[s].kmax);
      for (int g = 0; g < groups_; ++g) {
        if (stats_[s].hi[g] >= stats_[s].lo[g]) {
          unsorted += (stats_[s].hi[g] - stats_[s].lo[g] + 1) * row_bytes[g];
        }
      }
    }
    std::vector<int64_t> dlo(groups_, kNone), dhi(groups_, std::numeric_limits<int64_t>::min());
    for (int g = 0; g < groups_; ++g) {
      for (int s = 0; s < nthreads; ++s) {
        dlo[g] = std::min(dlo[g], stats_[s].dlo[g]);
        dhi[g] = std::max(dhi[g], stats_[s].dhi[g]);
      }
    }
    if (kmax < kmin) {
      return;
    }
    if (unsorted <= kSortBytesPerThread * nthreads) {
      own(t, nthreads, dlo, dhi);
      return;
    }
    bool atomics = true;
    for (int s = 0; s < nthreads; ++s) {
      for (int g = 0; g < groups_; ++g) {
        const int64_t rows = stats_[s].hi[g] - stats_[s].lo[g] + 1;
        atomics = atomics && (rows <= 0 || (atomic[g] && rows > kRowsPerUpdate * stats_[s].updates[g]));
      }
    }
    if (atomics) {
      own(t, nthreads, dlo, dhi);
      return;
    }
    const int64_t keys = kmax - kmin + 1;
    for (int g = 0; g < groups_; ++g) {
      if (dhi[g] >= dlo[g]) {
        sorted += nthreads * ((keys + nthreads - 1) / nthreads + dhi[g] - dlo[g] + 1) * row_bytes[g];
      }
    }
    if (unsorted <= kSortGain * sorted) {
      own(t, nthreads, dlo, dhi);
      return;
    }
    sort(t, nthreads, kmin, keys);
    int64_t lo = kNone, hi = std::numeric_limits<int64_t>::min();
    for (int64_t k = first(t, nthreads); k < first(t + 1, nthreads); ++k) {
      const int64_t key = keys_[perm_[k]];
      if (key != kNone) {
        lo = std::min(lo, key);
        hi = std::max(hi, key);
      }
    }
    Stats& mine = stats_[t];
    for (int g = 0; g < groups_; ++g) {
      int64_t updates = 0;
      for (int s = 0; s < nthreads; ++s) {
        updates += stats_[s].updates[g];
      }
      mine.sorted_updates.push_back(updates / nthreads);
      mine.sorted_lo.push_back(hi < lo || dhi[g] < dlo[g] ? 1 : lo + dlo[g]);
      mine.sorted_hi.push_back(hi < lo || dhi[g] < dlo[g] ? 0 : hi + dhi[g]);
    }
#pragma omp barrier
    mine.lo.swap(mine.sorted_lo);
    mine.hi.swap(mine.sorted_hi);
    mine.updates.swap(mine.sorted_updates);
    own(t, nthreads, dlo, dhi);
  }

  // Thread ``t``'s rows and updates of group ``g`` in the chosen order, once ``arrange``d.
  int64_t lo(int t, int g) const { return stats_[t].lo[g]; }
  int64_t hi(int t, int g) const { return stats_[t].hi[g]; }
  int64_t updates(int t, int g) const { return stats_[t].updates[g]; }
  // Whether no other thread's chunk writes a row of group ``g`` thread ``t``'s chunk writes, once ``arrange``d.
  bool owned(int t, int g) const { return stats_[t].owned[g] != 0; }

 private:
  // The key of the iteration at position ``k`` of the chosen order.
  int64_t key(int64_t k) const { return keys_[(*this)[k]]; }

  // Every thread, once the order is chosen: moves the start of each chunk forward, by at most ``kCutSearch``
  // iterations and half the chunk, to the first iteration from which on the chunk writes no row the chunk before
  // it writes (rows bound by ``[key + dlo, key + dhi]``), so the iterations writing one row stay on one thread; a
  // chunk with no such cut in reach keeps its start. Then marks the groups whose rows, bound by ``[first key + dlo,
  // last key + dhi]`` of each chunk, no other chunk reaches. A thread owning them writes the shared rows in
  // iteration order, with neither a private copy nor a fold.
  void own(int t, int nthreads, const std::vector<int64_t>& dlo, const std::vector<int64_t>& dhi) {
    Stats& mine = stats_[t];
    int64_t dl = kNone, dh = std::numeric_limits<int64_t>::min();
    for (int g = 0; g < groups_; ++g) {
      if (dhi[g] >= dlo[g]) {
        dl = std::min(dl, dlo[g]);
        dh = std::max(dh, dhi[g]);
      }
    }
    if (nthreads < 2 || dh < dl) {
      return;
    }
    const int64_t start = n_ * t / nthreads, end = n_ * (t + 1) / nthreads;
    const bool sorted = perm_ != nullptr;
    mine.dkmax = sorted ? std::numeric_limits<int64_t>::min() : mine.kmax;
    if (sorted) {
      for (int64_t k = start; k < end; ++k) {
        if (key(k) != kNone) {
          mine.dkmax = std::max(mine.dkmax, key(k));
        }
      }
    }
#pragma omp barrier
    mine.cut = start;
    const int64_t below = t > 0 ? stats_[t - 1].dkmax : std::numeric_limits<int64_t>::min();
    if (below != std::numeric_limits<int64_t>::min()) {
      // ``after[k - start]``: the least key from ``k`` to the end of the chunk.
      const int64_t limit = start + std::min<int64_t>((end - start) / 2, kCutSearch);
      std::vector<int64_t> after(limit - start + 1, kNone);
      for (int64_t k = limit; k < end; ++k) {
        after.back() = std::min(after.back(), key(k));
      }
      for (int64_t k = limit - 1; k >= start; --k) {
        after[k - start] = std::min(after[k - start + 1], key(k));
      }
      int64_t top = below;
      for (int64_t k = start; k < limit; ++k) {
        if (after[k - start] != kNone && top + dh < after[k - start] + dl) {
          mine.cut = k;
          break;
        }
        if (key(k) != kNone) {
          top = std::max(top, key(k));
        }
      }
    }
#pragma omp barrier
#pragma omp single
    {
      std::vector<int64_t> bounds(nthreads + 1, n_);
      for (int s = 0; s < nthreads; ++s) {
        bounds[s] = s == 0 ? 0 : stats_[s].cut;
      }
      bounds_.swap(bounds);
    }
    mine.moved = first(t, nthreads) != start || first(t + 1, nthreads) != end;
    const bool noted = !sorted && !mine.moved;
    mine.ckmin = noted ? mine.kmin : kNone;
    mine.ckmax = noted ? mine.kmax : std::numeric_limits<int64_t>::min();
    if (!noted) {
      for (int64_t k = first(t, nthreads); k < first(t + 1, nthreads); ++k) {
        const int64_t c = key(k);
        if (c != kNone) {
          mine.ckmin = std::min(mine.ckmin, c);
          mine.ckmax = std::max(mine.ckmax, c);
        }
      }
    }
#pragma omp barrier
    for (int g = 0; g < groups_; ++g) {
      if (dhi[g] < dlo[g]) {
        continue;
      }
      if (mine.moved) {
        mine.lo[g] = mine.ckmax < mine.ckmin ? 1 : mine.ckmin + dlo[g];
        mine.hi[g] = mine.ckmax < mine.ckmin ? 0 : mine.ckmax + dhi[g];
      }
      if (mine.ckmax < mine.ckmin) {
        continue;
      }
      bool alone = true;
      for (int s = 0; s < nthreads && alone; ++s) {
        const Stats& other = stats_[s];
        alone = s == t || other.ckmax < other.ckmin || other.ckmax + dhi[g] < mine.ckmin + dlo[g] ||
                mine.ckmax + dhi[g] < other.ckmin + dlo[g];
      }
      mine.owned[g] = alone;
    }
  }

  // Stable counting sort of the iterations by key into at most ``kSortBuckets`` buckets, the keyless ones last.
  void sort(int t, int nthreads, int64_t kmin, int64_t keys) {
    const int64_t buckets = std::min(keys, kSortBuckets);
    auto bucket = [&](int64_t k) {
      const int64_t key = keys_[k];
      return key == kNone ? buckets : (key - kmin) * buckets / keys;
    };
    std::vector<int64_t>& count = stats_[t].count;
    count.assign(buckets + 1, 0);
    for (int64_t k = first(t, nthreads); k < first(t + 1, nthreads); ++k) {
      ++count[bucket(k)];
    }
#pragma omp single
    perm_.reset(new int64_t[std::max<int64_t>(n_, 1)]);
    std::vector<int64_t> offset(buckets + 1);
    int64_t at = 0;
    for (int64_t b = 0; b <= buckets; ++b) {
      for (int s = 0; s < nthreads; ++s) {
        if (s == t) {
          offset[b] = at;
        }
        at += stats_[s].count[b];
      }
    }
    for (int64_t k = first(t, nthreads); k < first(t + 1, nthreads); ++k) {
      perm_[offset[bucket(k)]++] = k;
    }
#pragma omp barrier
  }

  struct alignas(64) Stats {
    int64_t kmin = kNone, kmax = std::numeric_limits<int64_t>::min();
    // The keys of the chunk ``own`` settles, and whether that chunk differs from the even split.
    int64_t ckmin = kNone, ckmax = std::numeric_limits<int64_t>::min();
    // The last key of the even chunk, and the start ``own`` moves it to.
    int64_t dkmax = std::numeric_limits<int64_t>::min(), cut = 0;
    bool moved = false;
    // Whether the thread's sample alone decides for atomic updates, or for private copies of every row.
    bool sampled = false, small = false;
    std::vector<int64_t> lo, hi, updates, dlo, dhi, count, sorted_lo, sorted_hi, sorted_updates;
    std::vector<char> owned;
  };
  const int64_t n_;
  const int groups_;
  std::vector<Stats> stats_;
  std::unique_ptr<int64_t[]> keys_, perm_;
  std::vector<int64_t> bounds_;
  int teams_ = 0;
};

// The order a range-privatized map keeps in ``cache`` across executions: the cached one if ``stale`` is unset and it
// ``fits``, then ``reuse`` is set and the pre-pass may be skipped, else a new one stored there.
inline Order& cached_order(std::shared_ptr<void>& cache, bool stale, int nthreads, int64_t n, int groups, bool& reuse) {
  Order* order = static_cast<Order*>(cache.get());
  reuse = !stale && order != nullptr && order->fits(nthreads, n, groups);
  if (!reuse) {
    cache = std::make_shared<Order>(nthreads, n, groups);
    order = static_cast<Order*>(cache.get());
  }
  return *order;
}

}  // namespace range_private
}  // namespace dace
