# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for ``compiler.interface=auto``: per-SDFG selection between the nanobind
and the ctypes interface, decided by ``compiler.resolve_compiler_interface``."""

import numpy as np
import pytest

import dace
from dace.config import set_temporary


def _supported_sdfg(name: str) -> dace.SDFG:
    """A trivially nanobind-supported SDFG: one primitive array, one scalar."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_scalar("alpha", dace.float64)
    state = sdfg.add_state()
    t = state.add_tasklet("t", {"a_in", "s_in"}, {"a_out"}, "a_out = a_in + s_in")
    state.add_edge(state.add_read("A"), None, t, "a_in", dace.Memlet("A[0]"))
    state.add_edge(state.add_read("alpha"), None, t, "s_in", dace.Memlet("alpha[0]"))
    state.add_edge(t, "a_out", state.add_write("A"), None, dace.Memlet("A[0]"))
    return sdfg


def _callback_sdfg(name: str) -> dace.SDFG:
    """An SDFG with a callback argument - out of the nanobind interface's scope."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_symbol("cb", dace.callback(dace.float64, dace.float64))
    state = sdfg.add_state()
    t = state.add_tasklet("t", {}, {"o"}, "o = cb(1.0)")
    state.add_edge(t, "o", state.add_write("A"), None, dace.Memlet("A[0]"))
    return sdfg


def _structure_sdfg(name: str) -> dace.SDFG:
    """An SDFG with a Structure argument - out of the nanobind interface's scope."""
    csr = dace.data.Structure(dict(data=dace.float32[4]), name="OnlyData")
    sdfg = dace.SDFG(name)
    sdfg.add_datadesc("A", csr)
    sdfg.add_state()
    return sdfg


def _opaque_array_sdfg(name: str) -> dace.SDFG:
    """An SDFG whose argument array has an opaque (custom C++) element type -
    out of the nanobind interface's scope."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [4], dace.opaque("non_trivial"))
    sdfg.append_global_code("struct non_trivial { double v; };")
    sdfg.add_state()
    return sdfg


def test_resolve_compiler_interface():
    """The external decision function: explicit values pass through, auto
    inspects the SDFG, and no SDFG means the ctypes-compatible answer. The
    config value is a string; the resolution returns a descriptor instance
    with per-compile fields at their defaults."""
    from dace.codegen.compiler import resolve_compiler_interface
    from dace.codegen.ctypes_compiled_sdfg import CtypesInterfaceSpec
    from dace.codegen.nanobind_compiled_sdfg import NanobindInterfaceSpec

    supported = _supported_sdfg("resolve_supported_probe")
    unsupported = _callback_sdfg("resolve_callback_probe")

    with set_temporary("compiler", "interface", value="auto"):
        decided = resolve_compiler_interface(supported)
        assert isinstance(decided, NanobindInterfaceSpec)
        assert decided.source_hash is None  # Filled in by compile(), not here.
        assert isinstance(resolve_compiler_interface(unsupported), CtypesInterfaceSpec)
        assert isinstance(resolve_compiler_interface(None), CtypesInterfaceSpec)
    with set_temporary("compiler", "interface", value="ctypes"):
        assert isinstance(resolve_compiler_interface(supported), CtypesInterfaceSpec)
        assert isinstance(resolve_compiler_interface(unsupported), CtypesInterfaceSpec)
    with set_temporary("compiler", "interface", value="nanobind"):
        # Explicit nanobind is a demand, not a hint: the decision function
        # honors it and the codegen refusal (fail-fast) is the backstop.
        assert isinstance(resolve_compiler_interface(supported), NanobindInterfaceSpec)
        assert isinstance(resolve_compiler_interface(unsupported), NanobindInterfaceSpec)
    with set_temporary("compiler", "interface", value="no_such_interface"):
        with pytest.raises(ValueError, match="compiler.interface"):
            resolve_compiler_interface(supported)


def test_auto_falls_back_to_ctypes_without_nanobind_package(monkeypatch):
    """``auto`` in an environment without the nanobind package resolves to ctypes instead of
    crashing at compile time, and says so once -- nanobind is a declared dependency, so its
    absence usually means a broken installation and a silent fallback would mask it."""
    import warnings

    from dace.codegen import compiler

    monkeypatch.setattr(compiler, "_nanobind_available", lambda: False)
    compiler._warn_nanobind_unavailable.cache_clear()
    supported = _supported_sdfg("no_nanobind_probe")
    with set_temporary("compiler", "interface", value="auto"):
        with pytest.warns(UserWarning, match="nanobind package is not installed"):
            assert isinstance(compiler.resolve_compiler_interface(supported), compiler.CtypesInterfaceSpec)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # the warning fires once per process, not per compile
            assert isinstance(compiler.resolve_compiler_interface(supported), compiler.CtypesInterfaceSpec)
    compiler._warn_nanobind_unavailable.cache_clear()


def test_explicit_nanobind_ignores_availability_probe(monkeypatch):
    """Explicit ``nanobind`` stays a demand even without the package: resolution passes it
    through unchanged, and the hard CompilerConfigurationError at compile time is the backstop."""
    from dace.codegen import compiler

    monkeypatch.setattr(compiler, "_nanobind_available", lambda: False)
    with set_temporary("compiler", "interface", value="nanobind"):
        assert isinstance(
            compiler.resolve_compiler_interface(_supported_sdfg("demand_probe")), compiler.NanobindInterfaceSpec
        )


def test_auto_selects_nanobind_for_supported_sdfg():
    from dace.codegen.nanobind_compiled_sdfg import NanobindCompiledSDFG

    with set_temporary("compiler", "interface", value="auto"):
        csdfg = _supported_sdfg("auto_supported_prog").compile()
        assert isinstance(csdfg, NanobindCompiledSDFG)
        a = np.zeros(10)
        csdfg(A=a, alpha=2.0)
        assert a[0] == 2.0


def test_auto_falls_back_to_ctypes_for_callbacks():
    from dace.codegen.ctypes_compiled_sdfg import CtypesCompiledSDFG

    with set_temporary("compiler", "interface", value="auto"):
        csdfg = _callback_sdfg("auto_callback_prog").compile()
        assert isinstance(csdfg, CtypesCompiledSDFG)
        a = np.zeros(10)
        csdfg(A=a, cb=lambda x: x + 41.0)
        assert a[0] == 42.0


def test_auto_falls_back_to_ctypes_for_structures():
    from dace.codegen.ctypes_compiled_sdfg import CtypesCompiledSDFG

    with set_temporary("compiler", "interface", value="auto"):
        # Compile only (no execution: a Structure call needs a built ctypes
        # object; the selection is what is under test).
        csdfg = _structure_sdfg("auto_structure_prog").compile()
        assert isinstance(csdfg, CtypesCompiledSDFG)


def test_auto_falls_back_to_ctypes_for_opaque_elements():
    from dace.codegen.ctypes_compiled_sdfg import CtypesCompiledSDFG

    with set_temporary("compiler", "interface", value="auto"):
        # Compile only: calling needs a buffer of the custom C++ type; the
        # selection (and that the bindings TU is never generated) is the test.
        csdfg = _opaque_array_sdfg("auto_opaque_prog").compile()
        assert isinstance(csdfg, CtypesCompiledSDFG)


def test_explicit_nanobind_refuses_opaque_elements():
    with set_temporary("compiler", "interface", value="nanobind"):
        with pytest.raises(NotImplementedError, match="ctypes"):
            _opaque_array_sdfg("explicit_nanobind_opaque_prog").compile()


def test_explicit_nanobind_refuses_unsupported_sdfg():
    with set_temporary("compiler", "interface", value="nanobind"):
        with pytest.raises(NotImplementedError, match="ctypes"):
            _callback_sdfg("explicit_nanobind_callback_prog").compile()


def test_explicit_ctypes_still_ctypes():
    from dace.codegen.ctypes_compiled_sdfg import CtypesCompiledSDFG

    with set_temporary("compiler", "interface", value="ctypes"):
        csdfg = _supported_sdfg("explicit_ctypes_prog").compile()
        assert isinstance(csdfg, CtypesCompiledSDFG)


def test_auto_invalid_sdfg_raises_validation_error():
    """Regression: ``auto`` decides the interface before the SDFG is validated. An invalid SDFG
    must still raise the validation error, not an unrelated one from inspecting the arguments
    (an access node to an undefined container used to raise a ``KeyError``)."""
    from dace.codegen.compiler import resolve_compiler_interface
    from dace.codegen.ctypes_compiled_sdfg import CtypesInterfaceSpec

    sdfg = _supported_sdfg("auto_invalid_prog")
    sdfg.start_state.add_access("undefined_container")
    with set_temporary("compiler", "interface", value="auto"):
        assert isinstance(resolve_compiler_interface(sdfg), CtypesInterfaceSpec)
        with pytest.raises(dace.sdfg.InvalidSDFGError, match="undefined_container"):
            sdfg.compile()


def test_auto_selects_nanobind_for_unexpanded_library_node_placeholders():
    """Regression: ``auto`` decides the interface before the library nodes are expanded. ``Ger``
    has the placeholder symbols ``n`` and ``m``, which are free symbols of the SDFG until the
    expansion but have no type in ``sdfg.symbols``. They must not make the inspection fail (it
    used to raise a ``KeyError``) and must not push the SDFG to ctypes."""
    from dace.codegen.compiler import resolve_compiler_interface
    from dace.codegen.nanobind_compiled_sdfg import NanobindCompiledSDFG, NanobindInterfaceSpec
    from dace.libraries.blas.nodes import Ger

    sdfg = dace.SDFG("auto_ger_placeholder_prog")
    sdfg.add_array("A", [4, 3], dace.float64)
    sdfg.add_array("x", [4], dace.float64)
    sdfg.add_array("y", [3], dace.float64)
    sdfg.add_array("res", [4, 3], dace.float64)
    state = sdfg.add_state()
    ger = Ger("ger", alpha=2.0)
    ger.implementation = "pure"
    for conn, name in (("_A", "A"), ("_x", "x"), ("_y", "y")):
        state.add_edge(state.add_read(name), None, ger, conn, dace.Memlet.from_array(name, sdfg.arrays[name]))
    state.add_edge(ger, "_res", state.add_write("res"), None, dace.Memlet.from_array("res", sdfg.arrays["res"]))
    assert {"n", "m"} <= sdfg.free_symbols and not sdfg.symbols

    with set_temporary("compiler", "interface", value="auto"):
        assert isinstance(resolve_compiler_interface(sdfg), NanobindInterfaceSpec)
        csdfg = sdfg.compile()
    assert isinstance(csdfg, NanobindCompiledSDFG)
    a, x, y = np.random.rand(4, 3), np.random.rand(4), np.random.rand(3)
    res = np.zeros((4, 3))
    csdfg(A=a, x=x, y=y, res=res)
    assert np.allclose(res, a + 2.0 * np.outer(x, y))


def test_auto_nanobind_renames_when_ctypes_holds_the_identity():
    """An identity resident as a loaded ctypes DLL must drive the rename loop
    for a nanobind compile of the same identity: dlopen short-circuits on the
    pathname and would hand importlib the stale ctypes mapping."""
    from dace.codegen.nanobind_compiled_sdfg import NanobindCompiledSDFG

    with set_temporary("cache", value="unique"):
        with set_temporary("compiler", "interface", value="ctypes"):
            c1 = _supported_sdfg("resident_tester").compile()
            a1 = np.zeros(10)
            c1(A=a1, alpha=3.0)  # Actually load the ctypes DLL into the process.
            assert a1[0] == 3.0
        with set_temporary("compiler", "interface", value="auto"):
            c2 = _supported_sdfg("resident_tester").compile()
            assert isinstance(c2, NanobindCompiledSDFG)
            a2 = np.zeros(10)
            c2(A=a2, alpha=5.0)
            assert a2[0] == 5.0
        # c1 must stay referenced (and its DLL mapped) through the whole block.
        assert a1[0] == 3.0


if __name__ == "__main__":
    test_resolve_compiler_interface()
    test_auto_selects_nanobind_for_supported_sdfg()
    test_auto_falls_back_to_ctypes_for_callbacks()
    test_auto_falls_back_to_ctypes_for_structures()
    test_explicit_nanobind_refuses_unsupported_sdfg()
    test_explicit_ctypes_still_ctypes()
    test_auto_invalid_sdfg_raises_validation_error()
    test_auto_selects_nanobind_for_unexpanded_library_node_placeholders()
    test_auto_nanobind_renames_when_ctypes_holds_the_identity()
    test_explicit_nanobind_refuses_opaque_elements()
    test_auto_falls_back_to_ctypes_for_opaque_elements()
    test_explicit_nanobind_ignores_availability_probe()
    test_auto_falls_back_to_ctypes_without_nanobind_package()
