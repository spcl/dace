# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""How the readable generator binds a READ-ONLY scalar.

``by_ref`` emits ``const T& x`` -- the legacy convention; forming the
reference never copies. The two spellings are semantically identical, so the readable
result must be bit-identical to legacy's.

The binding is emitted by ``cpp.emit_memlet_reference`` for a nested-SDFG argument, which is the only
caller that passes an authoritative ``is_write=False`` (``vconn in node.out_connectors``); a plain
tasklet copy-in is a non-const local. So the fixture below is a nested SDFG with a read-only scalar
in-connector. The legacy generator binds by const reference as well.
"""

import numpy as np

import dace
from tests.codegen.readable.conftest import EXPERIMENTAL, LEGACY, generated_code, run_isolated, use_implementation

N = dace.symbol("N")
#: The scalar's declaration in the generated nested-SDFG signature.
BY_REF = "const double& "


def _nsdfg_scalar_arg_sdfg(name="abi"):
    """out[j] *= s, with `s` a READ-ONLY scalar argument of a (non-inlined) nested SDFG."""
    inner = dace.SDFG("inner_nsdfg_scalar_arg_sdfg")
    inner.add_scalar("sc", dace.float64)
    inner.add_array("io", [N], dace.float64)
    ist = inner.add_state("n")
    ime, imx = ist.add_map("im", dict(j="0:N"))
    it = ist.add_tasklet("it", {"v", "s"}, {"w"}, "w = v * s")
    ist.add_memlet_path(ist.add_read("io"), ime, it, dst_conn="v", memlet=dace.Memlet("io[j]"))
    ist.add_memlet_path(ist.add_read("sc"), ime, it, dst_conn="s", memlet=dace.Memlet("sc[0]"))
    ist.add_memlet_path(it, imx, ist.add_write("io"), src_conn="w", memlet=dace.Memlet("io[j]"))

    sdfg = dace.SDFG(name)
    sdfg.add_array("o", [N], dace.float64)
    sdfg.add_transient("tmp", [1], dace.float64)
    st = sdfg.add_state("init")
    tk = st.add_tasklet("mk", {}, {"r"}, "r = 3.0")
    st.add_edge(tk, "r", st.add_access("tmp"), None, dace.Memlet("tmp[0]"))
    st2 = sdfg.add_state_after(st, "use")
    nn = st2.add_nested_sdfg(inner, {"sc", "io"}, {"io"}, symbol_mapping={"N": N})
    nn.no_inline = True  # keep the nested SDFG as a real function so its args are emitted
    st2.add_edge(st2.add_read("tmp"), None, nn, "sc", dace.Memlet("tmp[0]"))
    st2.add_edge(st2.add_read("o"), None, nn, "io", dace.Memlet("o[0:N]"))
    st2.add_edge(nn, "io", st2.add_write("o"), None, dace.Memlet("o[0:N]"))
    sdfg.validate()
    return sdfg


def _scalar_arg_decl(code):
    """The nested-SDFG signature's `sc` parameter declaration."""
    for line in code.splitlines():
        if "inner" in line and "sc" in line and "const double" in line:
            return line.strip()
    return ""


def generate(impl, sdfg=None):
    """Generated C++ for the fixture under `impl`. Pass an existing `sdfg` to generate the SAME
    object twice -- the SDFG name is baked into the output, so two differently-named builds are never
    byte-comparable."""
    sdfg = sdfg if sdfg is not None else _nsdfg_scalar_arg_sdfg(f"abi_{impl}")
    with use_implementation(impl):
        return generated_code(sdfg)


def test_readable_default_is_by_ref():
    """The readable generator's DEFAULT binds by const reference -- the legacy ABI."""
    decl = _scalar_arg_decl(generate(EXPERIMENTAL))
    assert BY_REF in decl, decl


def test_readable_matches_legacy_abi_by_default():
    """The readable default reproduces legacy's scalar binding exactly."""
    sdfg = _nsdfg_scalar_arg_sdfg("abi_match")  # ONE object -> the two outputs are comparable
    assert _scalar_arg_decl(generate(EXPERIMENTAL, sdfg)).count(BY_REF) == _scalar_arg_decl(
        generate(LEGACY, sdfg)
    ).count(BY_REF)


def test_binding_is_bit_exact():
    """The binding is semantically a reference -> bit-identical results vs legacy."""

    def run(impl):

        def build_and_run():
            with use_implementation(impl):
                sdfg = _nsdfg_scalar_arg_sdfg(f"abirun_{impl}")
                csdfg = sdfg.compile()
            o = np.arange(16, dtype=np.float64)
            csdfg(o=o, N=16)
            return {"o": o}

        return run_isolated(build_and_run)

    legacy = run(LEGACY)
    experimental = run(EXPERIMENTAL)
    assert np.array_equal(legacy["o"], experimental["o"])
    assert np.array_equal(experimental["o"], np.arange(16, dtype=np.float64) * 3.0)


if __name__ == "__main__":
    test_readable_default_is_by_ref()
    test_readable_matches_legacy_abi_by_default()
    test_binding_is_bit_exact()
    print("ok")
