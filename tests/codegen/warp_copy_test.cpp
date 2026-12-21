// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// Standalone correctness test for dace/warp_copy.h: line, 2D line gather, 3D loop.
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "dace/warp_copy.h"

using namespace dace::warp_copy;

template <typename T>
bool test_line(int length) {
    std::vector<T> src(length), dst(length, T(0));
    for (int i = 0; i < length; ++i)
        src[i] = T(i);
    for (int lane = 0; lane < WARP_SIZE; ++lane)
        CopyImplementation<CopyKind::Line, T, 2>::run(dst.data(), src.data(), length, lane);
    for (int i = 0; i < length; ++i)
        if (dst[i] != src[i])
            return false;
    return true;
}

template <typename T>
bool test_gather(int rows, int lines, int length) {
    std::vector<T> src(static_cast<size_t>(rows) * length);
    std::vector<T> dst(static_cast<size_t>(lines) * length, T(0));
    std::vector<int> index(lines);
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < length; ++i)
            src[static_cast<size_t>(r) * length + i] = T(r * 1000 + i);
    for (int c = 0; c < lines; ++c)
        index[c] = (c * 3 + 1) % rows;
    const int warps = 2;
    for (int warp = 0; warp < warps; ++warp)
        for (int lane = 0; lane < WARP_SIZE; ++lane)
            CopyImplementation<CopyKind::Gather, T, 2>::run(dst.data(), src.data(), index.data(), lines, length, length,
                                                            length, lane, warp, warps);
    for (int c = 0; c < lines; ++c)
        for (int i = 0; i < length; ++i)
            if (dst[static_cast<size_t>(c) * length + i] != src[static_cast<size_t>(index[c]) * length + i])
                return false;
    return true;
}

template <typename T>
bool test_gather_3d(int outer, int rows, int lines, int length) {
    std::vector<T> src(static_cast<size_t>(outer) * rows * length);
    std::vector<T> dst(static_cast<size_t>(outer) * lines * length, T(0));
    std::vector<int> index(lines);
    for (int c = 0; c < lines; ++c)
        index[c] = (c * 5 + 2) % rows;
    for (size_t i = 0; i < src.size(); ++i)
        src[i] = T(i);
    for (int warp = 0; warp < 1; ++warp)
        for (int lane = 0; lane < WARP_SIZE; ++lane)
            CopyImplementation<CopyKind::Gather3D, T, 2>::run(
                dst.data(), src.data(), index.data(), lines, length, outer, static_cast<int>(lines * length),
                static_cast<int>(rows * length), length, length, lane, warp, 1);
    for (int o = 0; o < outer; ++o)
        for (int c = 0; c < lines; ++c)
            for (int i = 0; i < length; ++i)
                if (dst[static_cast<size_t>(o) * lines * length + static_cast<size_t>(c) * length + i] !=
                    src[static_cast<size_t>(o) * rows * length + static_cast<size_t>(index[c]) * length + i])
                    return false;
    return true;
}

int main() {
    bool ok = true;
    ok &= test_line<double>(100);
    ok &= test_line<float>(100);
    ok &= test_line<_Float16>(100);
    ok &= test_gather<double>(8, 6, 40);
    ok &= test_gather<float>(8, 6, 40);
    ok &= test_gather<_Float16>(8, 6, 40);
    ok &= test_gather_3d<float>(3, 8, 6, 40);
    ok &= test_gather_3d<_Float16>(3, 8, 6, 40);
    std::printf(ok ? "WARP-COPY OK\n" : "WARP-COPY FAILED\n");
    return ok ? 0 : 1;
}
