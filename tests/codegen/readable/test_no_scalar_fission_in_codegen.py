# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The readable generator must NOT SSA-version reassigned scalars.

Scalar fission (``PrivatizeScalars`` / ``ScalarFission``) used to run inside the readable-generator
pipeline in ``codegen.py`` behind a ``ssa_loop_scalars`` knob. It was wired out: it is an
optimization pass and belongs in the caller's pipeline, ahead of WCR formation. By codegen time an
accumulator chain is already a WCR memlet, and WCR is a read-modify-write -- starting a fresh SSA
version at one drops the running value, which silently miscompiled CloudSC ``full_cpu``.

These tests pin the resulting contract: a scalar reassigned several times stays ONE mutable variable
in the readable output. The bit-identical compile-and-run check on the same reassigned-scalar shape
lives in ``test_decl_placement.py``.
"""

import re

import dace
from dace import dtypes
from tests.codegen.readable.conftest import EXPERIMENTAL, generated_code, use_implementation


def reassign_scalar_sdfg(name):
    """State-scope value scalar ``s`` reassigned three times -- one mutable variable, three writes."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True, storage=dtypes.StorageType.Register)
    state = sdfg.add_state("main")
    a = state.add_read("A")
    prev = state.add_access("s")
    t1 = state.add_tasklet("t1", {"inp"}, {"o"}, "o = inp + 1.0")
    state.add_edge(a, None, t1, "inp", dace.Memlet("A[0]"))
    state.add_edge(t1, "o", prev, None, dace.Memlet("s[0]"))
    for k in (2, 3):
        nxt = state.add_access("s")
        t = state.add_tasklet(f"t{k}", {"inp"}, {"o"}, f"o = inp + {float(k)}")
        state.add_edge(prev, None, t, "inp", dace.Memlet("s[0]"))
        state.add_edge(t, "o", nxt, None, dace.Memlet("s[0]"))
        prev = nxt
    w = state.add_write("out")
    t_out = state.add_tasklet("t4", {"inp"}, {"o"}, "o = inp")
    state.add_edge(prev, None, t_out, "inp", dace.Memlet("s[0]"))
    state.add_edge(t_out, "o", w, None, dace.Memlet("out[0]"))
    sdfg.validate()
    return sdfg


def assignment_targets(code):
    """Every assignment target in the emitted body, so a versioned name would show up as ``s_0``.

    Matches every spelling a write to ``s`` can take: a bare ``s = (...)``, a ``const double s = (...)``,
    and the ``double s = (...)`` binding the default fused declaration produces for a mutable scalar's FIRST
    write.
    """
    targets = []
    for raw in code.splitlines():
        line = raw.split("////")[0].strip()
        match = re.match(r"(?:(?:const\s+)?\w+\s+)?(s(?:_\d+)?)\s*=\s*\(", line)
        if match:
            targets.append(match.group(1))
    return targets


def test_reassigned_scalar_stays_one_variable(require_experimental):
    """No SSA versioning at codegen: ``s`` is written three times under its own single name."""
    with use_implementation(EXPERIMENTAL):
        code = generated_code(reassign_scalar_sdfg("nofission"))

    targets = assignment_targets(code)
    assert targets == ["s", "s", "s"], targets  # one mutable variable, three writes -- no s_0 / s_1
    assert "const double s" not in code  # not const: it is reassigned
    # exactly one declaration (``double s;`` or the fused ``double s = ...``), not three shadowing ones
    assert len(re.findall(r"\bdouble s\b", code)) == 1, code


if __name__ == "__main__":
    test_reassigned_scalar_stays_one_variable(None)
    print("OK")
