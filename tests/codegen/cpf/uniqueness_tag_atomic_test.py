# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The uniqueness check's tag pass stores ``owner[idx[i]] = i`` from many threads at once, and two positions naming one
slot race on it by design: the last writer wins, and pass 2 reads back which one did. Racing plain stores are a data
race, so every copy of the pass (the CPF C and C++ renderings, the device rendering, the dace runtime headers) stores
with a relaxed atomic, and the barrier or kernel boundary between the passes orders them before the verify pass.
"""

import pathlib
import re

import numpy as np

import dace
from dace import cpf_lowering
from dace.codegen.cpf import render as render_sdfg
from tests.codegen.cpf.conftest import build_standalone, call_standalone
from tests.codegen.cpf.test_emission_c_helper_functions import duplicate_check_sdfg

RUNTIME = pathlib.Path(dace.__file__).parent / "runtime" / "include" / "dace"

#: A parallel tag store: an OpenMP atomic write right before the store into the tag array.
ATOMIC_TAG_STORE = re.compile(r"#pragma omp atomic write\s*\n\s*owner\[v\] =")


def parallel_tag_loop(code: str) -> str:
    """The text from the first ``omp parallel for`` that stores tags to the end of that loop."""
    start = code.index("#pragma omp parallel for if (parallel")
    return code[start : code.index("reduction(| : c)", start)]


# Reproducer (never remove): the uniqueness check's tag pass stored owner[idx[i]] = i with plain racing stores from
# every thread, a formal data race (camera-ready item, cpf-workspace notes/TODO.md sec. 3)
def test_every_parallel_tag_store_is_a_relaxed_atomic():
    sdfg = duplicate_check_sdfg()
    sdfg.name = "uniqueness_tag_atomic_c"
    c_code = render_sdfg(sdfg, language="c").code
    for label, code in (
        ("C rendering", c_code),
        ("C++ rendering", cpf_lowering.INLINE_DEFINITIONS["detect_collision"]),
        ("runtime detect.h", (RUNTIME / "detect.h").read_text()),
    ):
        loop = parallel_tag_loop(code)
        assert ATOMIC_TAG_STORE.search(loop), f"{label}: the parallel tag store is not atomic:\n{loop}"

    for label, code in (
        ("device rendering", cpf_lowering.HIP_DEVICE_INLINE_DEFINITIONS["detect_collision_device"]),
        ("runtime cuda/detect.cuh", (RUNTIME / "cuda" / "detect.cuh").read_text()),
    ):
        assert "__hip_atomic_store(slot, value, __ATOMIC_RELAXED" in code, f"{label}: no relaxed HIP tag store"
        assert re.search(r"owner\[v\] = ", code) is None, f"{label}: a plain tag store is left"
        assert re.search(r"\*flag = 1ull", code) is None, f"{label}: lanes set the flag with plain stores"


def test_the_atomic_tag_pass_still_finds_a_collision_past_the_serial_prefix():
    """``n`` well past the serial prefix and the 16384 threshold, so the parallel passes decide; a repeat at the
    tail is found and a permutation is not. A team of one thread gets "collision" without a check, so the test sets its
    own team size, whatever the environment or an earlier test left."""
    n = 100_000
    sdfg = duplicate_check_sdfg()
    sdfg.name = "uniqueness_tag_atomic_run"
    rendering = render_sdfg(sdfg, language="c")
    library = build_standalone(rendering.code, sdfg.name, language="c")
    threads = library.omp_get_max_threads()
    library.omp_set_num_threads(4)
    try:
        for repeat in (False, True):
            ip = np.random.default_rng(11).permutation(n).astype(np.int32)
            if repeat:
                ip[n - 3] = ip[n // 2]
            count = np.zeros(1, dtype=np.int64)
            call_standalone(library, rendering.sdfg, {"ip": ip, "count": count, "N": n})
            assert count[0] == int(repeat), (repeat, count)
    finally:
        library.omp_set_num_threads(threads)


if __name__ == "__main__":
    test_every_parallel_tag_store_is_a_relaxed_atomic()
    test_the_atomic_tag_pass_still_finds_a_collision_past_the_serial_prefix()
