# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compile and numerically validate ``horizontal_fold`` of ``dace/horizontal_reduce.h``, which the vectorized reduction
expansion calls. Every operator is checked against a reference fold, for runs shorter than, equal to and longer than whole
vectors, and for odd and unit widths.
"""

import subprocess
import textwrap
from pathlib import Path

import dace

INCLUDE = str(Path(dace.__file__).parent / "runtime" / "include")
#: The standard DaCe builds generated code with. Pinning c++17 here un-gates the day the runtime
#: headers reach for a C++20 feature -- ``dace/codegen/common.py`` clamps generated code to >= 20.
STD = f"-std=c++{dace.Config.get('compiler', 'cpp_standard')}"

SRC = textwrap.dedent("""
    #include "dace/horizontal_reduce.h"
    #include <algorithm>
    #include <cstdio>
    int failures = 0;
    template <int W, typename T, typename U, typename Op>
    void check(const char *name, const U *in, T initial, T neutral, Op op) {
      for (int n = 0; n <= 19; ++n) {
        T want = initial;
        for (int i = 0; i < n; ++i) want = op(want, (T)in[i]);
        if (horizontal_fold<W>(in, n, initial, neutral, op) != want) { printf("%s W=%d n=%d FAIL\\n", name, W, n); ++failures; }
      }
    }
    template <int W>
    void check_width() {
      // Small whole numbers and powers of two: every order of the fold gives the exact result
      double a[19], p[19];
      int b[19];
      signed char c[19];
      for (int i = 0; i < 19; ++i) { a[i] = (i * 7) % 11 - 5; p[i] = i % 3 ? 2 : 0.5; b[i] = (i * 37) % 64; c[i] = 100; }
      check<W>("add", a, 3.0, 0.0, [](double x, double y) { return x + y; });
      check<W>("mul", p, 3.0, 1.0, [](double x, double y) { return x * y; });
      check<W>("max", a, -9.0, -1e300, [](double x, double y) { return std::max(x, y); });
      check<W>("min", a, 9.0, 1e300, [](double x, double y) { return std::min(x, y); });
      check<W>("band", b, 63, ~0, [](int x, int y) { return x & y; });
      check<W>("bor", b, 64, 0, [](int x, int y) { return x | y; });
      check<W>("bxor", b, 5, 0, [](int x, int y) { return x ^ y; });
      check<W>("widening add", c, 0L, 0L, [](long x, long y) { return x + y; });
    }
    int main() {
      check_width<1>();
      check_width<5>();
      check_width<8>();
      return failures;
    }
    """)


def test_scalar_horizontal_reduce_compiles_and_is_correct(tmp_path):
    src = tmp_path / "hreduce_check.cpp"
    src.write_text(SRC)
    exe = tmp_path / "hreduce_check"
    compile_res = subprocess.run(["g++", STD, "-I", INCLUDE, str(src), "-o", str(exe)], capture_output=True, text=True)
    assert compile_res.returncode == 0, f"compile failed:\n{compile_res.stderr}"
    run_res = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run_res.returncode == 0, f"runtime check failed:\n{run_res.stdout}"


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        test_scalar_horizontal_reduce_compiles_and_is_correct(Path(directory))
