# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for the nanobind-based `CompiledSDFG` interface (`compiler.interface=nanobind`)."""

import os
import sys

import numpy as np
import pytest

import dace
from dace.config import set_temporary


@pytest.fixture
def nanobind_interface():
    """Pins ``compiler.interface`` to nanobind for the duration of a test.

    Not ``autouse`` (a good third of this file compiles nothing).
    ``set_temporary`` beats a ``DACE_compiler_interface`` export, so these
    tests exercise the nanobind interface in every CI leg.
    """
    with set_temporary("compiler", "interface", value="nanobind"):
        yield


def test_axpy_nanobind_interface(nanobind_interface):
    """Stage-1 acceptance: an axpy-class SDFG runs end-to-end on the nanobind interface."""
    N = dace.symbol("N")

    @dace.program
    def axpy_nanobind(A: dace.float64[N], B: dace.float64[N], alpha: dace.float64):
        B[:] = alpha * A + B

    sdfg = axpy_nanobind.to_sdfg()
    csdfg = sdfg.compile()
    assert isinstance(csdfg, dace.codegen.nanobind_compiled_sdfg.NanobindCompiledSDFG)

    n = 32
    a = np.random.rand(n)
    b = np.random.rand(n)
    expected = 2.0 * a + b
    csdfg(A=a, B=b, alpha=np.float64(2.0), N=np.int32(n))

    assert np.allclose(b, expected)
    # The module is registered under dace.generated.<folder magic>.<name>.
    from dace.codegen.nanobind_bindings import nanobind_qualified_module_name

    qualname = nanobind_qualified_module_name(csdfg.sdfg.build_folder, sdfg.name)
    assert qualname.startswith("dace.generated.")
    assert qualname.endswith(f".{sdfg.name}")
    assert qualname in sys.modules
    # The stub-based loader is not involved on this path.
    assert type(csdfg).__name__ == "NanobindCompiledSDFG"


def test_nanobind_interface_wrong_dtype_raises(nanobind_interface):
    """A wrong-dtype array is rejected by the generated marshalling code with a typed error."""
    import pytest

    N = dace.symbol("N")

    @dace.program
    def axpy_nanobind_dtype(A: dace.float64[N], B: dace.float64[N], alpha: dace.float64):
        B[:] = alpha * A + B

    csdfg = axpy_nanobind_dtype.to_sdfg().compile()
    assert isinstance(csdfg, dace.codegen.nanobind_compiled_sdfg.NanobindCompiledSDFG)
    n = 8
    a = np.random.rand(n).astype(np.float32)  # wrong dtype
    b = np.random.rand(n)
    with pytest.raises(Exception):
        csdfg(A=a, B=b, alpha=np.float64(2.0), N=np.int32(n))


def test_nanobind_interface_same_name_recompile(nanobind_interface):
    """Recompiling under an already-imported module name silently renames (sys.modules increment)."""
    # Pins the rename machinery; reuse has its own test.
    with set_temporary("compiler", "nanobind_reuse_loaded", value=False):
        N = dace.symbol("N")

        @dace.program
        def axpy_nanobind_rename(A: dace.float64[N], B: dace.float64[N], alpha: dace.float64):
            B[:] = alpha * A + B

        sdfg1 = axpy_nanobind_rename.to_sdfg()
        base_name = sdfg1.name
        csdfg1 = sdfg1.compile()
        assert isinstance(csdfg1, dace.codegen.nanobind_compiled_sdfg.NanobindCompiledSDFG)

        # Fresh SDFG with the same name: the module name is taken, so the
        # compile path must rename and recompile instead of silently reusing
        # the already-imported (stale) module.
        sdfg2 = axpy_nanobind_rename.to_sdfg()
        assert sdfg2.name == base_name
        csdfg2 = sdfg2.compile()
        assert isinstance(csdfg2, dace.codegen.nanobind_compiled_sdfg.NanobindCompiledSDFG)

        n = 16
        a = np.random.rand(n)
        b = np.random.rand(n)
        expected = 3.0 * a + b
        csdfg2(A=a, B=b, alpha=np.float64(3.0), N=np.int32(n))
        assert np.allclose(b, expected)
        assert csdfg2.sdfg.name == f"{base_name}_0"
        from dace.codegen.nanobind_bindings import nanobind_qualified_module_name

        assert nanobind_qualified_module_name(csdfg2.sdfg.build_folder, f"{base_name}_0") in sys.modules


def test_nanobind_interface_return_value(nanobind_interface):
    """A program with a return array allocates it in Python and returns it."""
    N = dace.symbol("N")

    @dace.program
    def add_one_nanobind(A: dace.float64[N]):
        return A + 1.0

    csdfg = add_one_nanobind.to_sdfg().compile()
    assert isinstance(csdfg, dace.codegen.nanobind_compiled_sdfg.NanobindCompiledSDFG)
    n = 24
    a = np.random.rand(n)
    result = csdfg(A=a, N=np.int32(n))
    assert isinstance(result, np.ndarray)
    assert np.allclose(result, a + 1.0)


def test_nanobind_interface_return_override_accepted_by_default(nanobind_interface):
    """A caller-provided __return buffer is written in place and returned,
    matching the ctypes interface (no option gates it; the in-binding shape
    validation below is the safety net)."""

    @dace.program
    def double_ret_ovr(A: dace.float64[20]):
        return A * 2

    csdfg = double_ret_ovr.to_sdfg().compile()
    a = np.random.rand(20)
    out = np.zeros(20, dtype=np.float64)
    result = csdfg(A=a, __return=out)
    assert result is out  # the caller's buffer is returned
    assert np.allclose(out, a * 2)  # ...and written in place


def test_nanobind_interface_return_override_wrong_dtype_rejected_by_binding(nanobind_interface):
    """No Python-side type check is imposed: a buffer the nanobind binding
    cannot accept (wrong dtype) is rejected by the binding."""
    import pytest

    @dace.program
    def double_ret_dtype(A: dace.float64[20]):
        return A * 2

    csdfg = double_ret_dtype.to_sdfg().compile()
    a = np.random.rand(20)
    wrong = np.zeros(20, dtype=np.float32)  # binding expects float64
    with pytest.raises(Exception):
        csdfg(A=a, __return=wrong)


def test_nanobind_interface_return_override_too_small_rejected(nanobind_interface):
    """A caller-provided return buffer smaller than the symbol-derived size is
    rejected (out-of-bounds writes); a LARGER buffer is legitimate and passes,
    its tail untouched."""
    import pytest

    @dace.program
    def double_ret_shape(A: dace.float64[20]):
        return A * 2

    csdfg = double_ret_shape.to_sdfg().compile()
    a = np.random.rand(20)
    with pytest.raises(Exception, match="shape"):
        csdfg(A=a, __return=np.zeros(16, dtype=np.float64))  # too small
    big = np.ones(25, dtype=np.float64)
    result = csdfg(A=a, __return=big)
    assert result is big
    assert np.allclose(big[:20], a * 2)  # prefix written...
    assert np.allclose(big[20:], 1.0)  # ...tail untouched


def test_nanobind_interface_positional_and_extra_kwargs(nanobind_interface):
    """Positional calls work, and extra keyword arguments are absorbed (old-interface behavior)."""
    N = dace.symbol("N")

    @dace.program
    def axpy_nanobind_pos(A: dace.float64[N], B: dace.float64[N], alpha: dace.float64):
        B[:] = alpha * A + B

    csdfg = axpy_nanobind_pos.to_sdfg().compile()
    n = 16
    a = np.random.rand(n)
    b = np.random.rand(n)
    expected = 2.0 * a + b
    csdfg(a, b, np.float64(2.0), N=np.int32(n), unused_extra_argument=42)
    assert np.allclose(b, expected)


def test_nanobind_interface_has_gpu_code(nanobind_interface):
    """The handle and the shell expose has_gpu_code (False for a CPU-only SDFG)."""
    N = dace.symbol("N")

    @dace.program
    def axpy_nanobind_gpuq(A: dace.float64[N], B: dace.float64[N], alpha: dace.float64):
        B[:] = alpha * A + B

    csdfg = axpy_nanobind_gpuq.to_sdfg().compile()
    assert csdfg.has_gpu_code is False


def test_nanobind_interface_state_pointer(nanobind_interface):
    """state_pointer raises while the state is uninitialized or after finalize."""
    import pytest

    N = dace.symbol("N")

    @dace.program
    def axpy_nanobind_stateptr(A: dace.float64[N], B: dace.float64[N], alpha: dace.float64):
        B[:] = alpha * A + B

    csdfg = axpy_nanobind_stateptr.to_sdfg().compile()
    handle = csdfg._handle

    with pytest.raises(RuntimeError):
        handle.state_pointer  # not initialized yet

    n = 8
    a = np.random.rand(n)
    b = np.random.rand(n)
    csdfg(A=a, B=b, alpha=np.float64(2.0), N=np.int32(n))
    assert isinstance(csdfg, dace.codegen.nanobind_compiled_sdfg.NanobindCompiledSDFG)
    assert handle.state_pointer != 0

    csdfg.finalize()
    with pytest.raises(RuntimeError):
        handle.state_pointer  # finalized


def test_nanobind_interface_get_state_struct_parity():
    """get_state_struct exposes the same leading state-struct pointer fields as
    the ctypes interface, as a live ctypes.Structure overlay of state memory."""
    import ctypes

    # Builds under BOTH interfaces, so it cannot take the nanobind_interface
    # fixture and pins each interface itself below; a leg that exports nanobind
    # would otherwise make the ctypes half a second nanobind build and the
    # comparison vacuous.
    #
    # The ctypes half needs DEVELOPMENT folder mode: its get_state_struct
    # recovers the layout by parsing the generated src/cpu/<name>.cpp, and
    # production mode trims the sources away (it also moves the .so up out of
    # build/). The nanobind half bakes the field names in at codegen time and
    # does not care.

    def build_and_fields(interface):
        with (
            set_temporary("compiler", "interface", value=interface),
            set_temporary("compiler", "build_folder_mode", value="development"),
        ):
            N = dace.symbol("N")
            sdfg = dace.SDFG(f"ststruct_parity_{interface}")
            sdfg.add_array("A", [N], dace.float64)
            # A persistent transient becomes a named pointer field in the state struct.
            sdfg.add_transient("buf", [N], dace.float64, lifetime=dace.AllocationLifetime.Persistent)
            st = sdfg.add_state()
            st.add_nedge(st.add_read("A"), st.add_write("buf"), dace.Memlet("A[0:N]"))
            st.add_nedge(st.add_read("buf"), st.add_write("A"), dace.Memlet("buf[0:N]"))
            csdfg = sdfg.compile()
            csdfg(A=np.ones(8), N=np.int32(8))  # initialize the state
            struct = csdfg.get_state_struct()
            assert isinstance(struct, ctypes.Structure)
            names = [name for name, _ in struct._fields_]
            csdfg.finalize()
            return names

    nb_fields = build_and_fields("nanobind")
    ct_fields = build_and_fields("ctypes")
    assert nb_fields == ct_fields
    assert any("buf" in f for f in nb_fields)  # the persistent transient's pointer field


def test_nanobind_interface_rename_own_build_folder(nanobind_interface):
    """A collision-renamed program is compiled into its own build folder, not in-place."""
    import os

    # Pins the rename machinery; reuse has its own test.
    with set_temporary("compiler", "nanobind_reuse_loaded", value=False):
        N = dace.symbol("N")

        @dace.program
        def axpy_nanobind_ownfolder(A: dace.float64[N], B: dace.float64[N], alpha: dace.float64):
            B[:] = alpha * A + B

        sdfg1 = axpy_nanobind_ownfolder.to_sdfg()
        base_name = sdfg1.name
        original_folder = sdfg1.build_folder
        sdfg1.compile()

        csdfg2 = axpy_nanobind_ownfolder.to_sdfg().compile()
        renamed = csdfg2.sdfg.name
        assert renamed == f"{base_name}_0"

        # Own folder, derived from the new name - no artifacts of the renamed
        # program inside the original build folder. DaCe may append the SDFG
        # hash to the build-folder basename to disambiguate a pre-existing
        # cache directory (as happens on CI), so match the prefix, not equality.
        renamed_folder = csdfg2.sdfg.build_folder
        assert os.path.basename(renamed_folder).startswith(renamed)
        assert os.path.isfile(os.path.join(renamed_folder, "INTERFACE"))
        assert not os.path.isfile(os.path.join(original_folder, "build", f"lib{renamed}.so"))


def test_nanobind_interface_reuse_unchanged_module(nanobind_interface):
    """Recompiling an UNCHANGED SDFG whose identity is already loaded reuses
    the loaded module via the baked `source_sdfg_hash`; a CHANGED SDFG still
    renames-and-rebuilds."""
    import sympy

    from dace import symbolic

    # The comparison rides on hash_sdfg(); clear the known cross-test sympy
    # cache pollution so an unrelated prior test cannot flip a hash bit
    # (see the symbolic-serialization flake).
    sympy.core.cache.clear_cache()
    symbolic.deserialize_symbolic.cache_clear()

    N = dace.symbol("N")

    @dace.program
    def axpy_nanobind_reuse(A: dace.float64[N], B: dace.float64[N], alpha: dace.float64):
        B[:] = alpha * A + B

    sdfg = axpy_nanobind_reuse.to_sdfg()
    base_name = sdfg.name
    c1 = sdfg.compile()
    assert hasattr(c1.module, "source_sdfg_hash")

    c2 = sdfg.compile()
    assert c2.sdfg.name == base_name  # not renamed...
    assert c2.module is c1.module  # ...the very same loaded module

    n = 16
    a = np.random.rand(n)
    b = np.random.rand(n)
    expected = 2.0 * a + b
    c2(A=a, B=b, alpha=np.float64(2.0), N=np.int32(n))
    assert np.allclose(b, expected)

    # A changed SDFG must still rename-and-rebuild.
    sdfg.instrument = dace.InstrumentationType.Timer
    c3 = sdfg.compile()
    assert c3.sdfg.name == f"{base_name}_0"


def test_nanobind_interface_reuse_refused_after_foreign_rebuild():
    """A ctypes rebuild of the same identity flips the folder's INTERFACE
    marker: a later nanobind compile must NOT reuse the stale sys.modules
    entry and renames into its own folder instead."""
    import sympy

    from dace import symbolic
    from dace.codegen.ctypes_compiled_sdfg import CtypesCompiledSDFG
    from dace.codegen.nanobind_compiled_sdfg import NanobindCompiledSDFG

    sympy.core.cache.clear_cache()
    symbolic.deserialize_symbolic.cache_clear()

    N = dace.symbol("N")

    @dace.program
    def axpy_foreign_rebuild(A: dace.float64[N], B: dace.float64[N], alpha: dace.float64):
        B[:] = alpha * A + B

    sdfg = axpy_foreign_rebuild.to_sdfg()
    base_name = sdfg.name

    with set_temporary("compiler", "interface", value="nanobind"):
        c1 = sdfg.compile()
    assert isinstance(c1, NanobindCompiledSDFG)

    # Rebuild the SAME folder on the ctypes interface (flips the marker).
    with set_temporary("compiler", "interface", value="ctypes"):
        c2 = sdfg.compile()
    assert isinstance(c2, CtypesCompiledSDFG)

    # The unchanged SDFG under nanobind: the loaded module's identity is
    # taken but its folder no longer holds a nanobind artifact - reuse must
    # be refused and the compile renamed into its own folder.
    with set_temporary("compiler", "interface", value="nanobind"):
        c3 = sdfg.compile()
    assert isinstance(c3, NanobindCompiledSDFG)
    assert c3.sdfg.name == f"{base_name}_0"

    n = 16
    a = np.random.rand(n)
    b = np.random.rand(n)
    expected = 2.0 * a + b
    c3(A=a, B=b, alpha=np.float64(2.0), N=np.int32(n))
    assert np.allclose(b, expected)


def test_nanobind_interface_external_nested_sdfg(nanobind_interface):
    """An SDFG carrying an UNRESOLVED external nested SDFG compiles, runs and
    takes part in content reuse: the reuse key is computed on a resolved
    deepcopy, while ``self`` must stay unresolved."""
    import os
    import tempfile

    import sympy

    from dace import symbolic

    # The reuse assertions ride on hash_sdfg(); clear the known cross-test
    # sympy cache pollution (see test_nanobind_interface_reuse_unchanged_module).
    sympy.core.cache.clear_cache()
    symbolic.deserialize_symbolic.cache_clear()

    inner = dace.SDFG("nb_ext_inner")
    inner.add_array("xin", [1], dace.float64)
    inner.add_array("xout", [1], dace.float64)
    istate = inner.add_state()
    itask = istate.add_tasklet("inc", {"a"}, {"b"}, "b = a + 1")
    istate.add_edge(istate.add_read("xin"), None, itask, "a", dace.Memlet("xin[0]"))
    istate.add_edge(itask, "b", istate.add_write("xout"), None, dace.Memlet("xout[0]"))

    fd, filename = tempfile.mkstemp(suffix=".sdfg")
    try:
        inner.save(filename)

        outer = dace.SDFG("nb_ext_outer")
        outer.add_array("A", [1], dace.float64)
        outer.add_array("B", [1], dace.float64)
        state = outer.add_state()
        nsdfg = state.add_nested_sdfg(None, {"xin"}, {"xout"}, name="nb_ext_inner", external_path=filename)
        state.add_edge(state.add_read("A"), None, nsdfg, "xin", dace.Memlet("A[0]"))
        state.add_edge(nsdfg, "xout", state.add_write("B"), None, dace.Memlet("B[0]"))

        a = np.array([2.0])
        b = np.zeros(1)
        outer(A=a, B=b)
        assert b[0] == 3.0
        # The caller's object stays unresolved (only copies are loaded).
        assert nsdfg.sdfg is None

        # The hash rides on the resolved copy, so an unchanged external
        # SDFG reuses the loaded module (no rename, no rebuild).
        c1 = outer.compile()
        c2 = outer.compile()
        assert c2.sdfg.name == outer.name
        assert c2.module is c1.module
    finally:
        os.close(fd)
        os.unlink(filename)


def test_nanobind_interface_handle_sdfg_isolated(nanobind_interface):
    """The handle's ``sdfg`` is isolated from the caller's object on EVERY
    compile() return path; passing ``self`` leaked later mutations of the
    original into the handle."""
    # The else-branch leg (c4) rebuilds from the generated sources, which
    # only exist in development folder mode (production trims them) - and
    # an existing folder's FOLDER_MODE marker overrides the config, so the
    # WHOLE test pins development mode.
    with set_temporary("compiler", "build_folder_mode", value="development"):
        N = dace.symbol("N")

        @dace.program
        def axpy_nanobind_isolated(A: dace.float64[N], B: dace.float64[N], alpha: dace.float64):
            B[:] = alpha * A + B

        sdfg = axpy_nanobind_isolated.to_sdfg()
        base_name = sdfg.name

        c1 = sdfg.compile()  # freshly built (codegen deepcopy)
        assert c1.sdfg is not sdfg

        c2 = sdfg.compile()  # content-reuse path
        assert c2.sdfg is not sdfg

        with set_temporary("compiler", "use_cache", value=True):
            c3 = sdfg.compile()  # cached-binary path
            assert c3.sdfg is not sdfg

        # regenerate_code=False + existing folder: the else branch. Reuse
        # must be off, or it would win first.
        with set_temporary("compiler", "nanobind_reuse_loaded", value=False):
            sdfg.regenerate_code = False
            try:
                c4 = sdfg.compile()
            finally:
                sdfg.regenerate_code = True
            assert c4.sdfg is not sdfg

        # Mutating the original afterwards does not leak into any handle.
        sdfg.name = f"{base_name}_mutation_probe"
        try:
            for c in (c1, c2, c3, c4):
                assert c.sdfg.name != sdfg.name
        finally:
            sdfg.name = base_name


def test_nanobind_interface_rename_explicit_folder_stays(nanobind_interface, tmp_path):
    """An explicitly-set build folder is the user's contract: a collision-renamed
    program builds in place inside it (the fixed-folder regime, same behaviour
    as cache mode 'single') instead of re-deriving its own folder."""
    import os

    # Pins the rename machinery; reuse has its own test.
    with set_temporary("compiler", "nanobind_reuse_loaded", value=False):
        N = dace.symbol("N")

        @dace.program
        def axpy_nanobind_explfolder(A: dace.float64[N], B: dace.float64[N], alpha: dace.float64):
            B[:] = alpha * A + B

        folder = str(tmp_path / "pinned")

        sdfg1 = axpy_nanobind_explfolder.to_sdfg()
        base_name = sdfg1.name
        sdfg1.build_folder = folder
        csdfg1 = sdfg1.compile()

        sdfg2 = axpy_nanobind_explfolder.to_sdfg()
        sdfg2.build_folder = folder
        csdfg2 = sdfg2.compile()

        # Renamed, but still in the pinned folder - never relocated.
        assert csdfg2.sdfg.name == f"{base_name}_0"
        assert os.path.realpath(csdfg2.sdfg.build_folder) == os.path.realpath(folder)
        assert os.path.realpath(os.path.dirname(csdfg2.filename)).startswith(os.path.realpath(folder))

        n = 16
        a = np.random.rand(n)
        b = np.random.rand(n)
        expected = 3.0 * a + b
        csdfg2(A=a, B=b, alpha=np.float64(3.0), N=np.int32(n))
        assert np.allclose(b, expected)
        b2 = np.random.rand(n)
        expected2 = 2.0 * a + b2
        csdfg1(A=a, B=b2, alpha=np.float64(2.0), N=np.int32(n))
        assert np.allclose(b2, expected2)


def test_nanobind_interface_rename_third_compile_consistent(nanobind_interface):
    """Three same-named compiles yield base, _0, _1 - the collision probe must
    track the folder each candidate actually builds into, or the third compile
    would silently reuse the stale _0 module."""
    # Pins the rename machinery; reuse has its own test.
    with set_temporary("compiler", "nanobind_reuse_loaded", value=False):
        N = dace.symbol("N")

        @dace.program
        def axpy_nanobind_thrice(A: dace.float64[N], B: dace.float64[N], alpha: dace.float64):
            B[:] = alpha * A + B

        sdfg1 = axpy_nanobind_thrice.to_sdfg()
        base_name = sdfg1.name
        csdfg1 = sdfg1.compile()
        csdfg2 = axpy_nanobind_thrice.to_sdfg().compile()
        csdfg3 = axpy_nanobind_thrice.to_sdfg().compile()

        assert csdfg2.sdfg.name == f"{base_name}_0"
        assert csdfg3.sdfg.name == f"{base_name}_1"

        # All three dispatch into live, correct code.
        n = 16
        a = np.random.rand(n)
        for csdfg, alpha in ((csdfg1, 2.0), (csdfg2, 3.0), (csdfg3, 4.0)):
            b = np.random.rand(n)
            expected = alpha * a + b
            csdfg(A=a, B=b, alpha=np.float64(alpha), N=np.int32(n))
            assert np.allclose(b, expected)


def test_nanobind_interface_report_follows_rename(nanobind_interface):
    """Instrumentation reports of a collision-renamed program are found via
    the compiled handle's sdfg; the ORIGINAL object keeps looking in its
    identity-derived folder and finds nothing."""
    N = dace.symbol("N")

    @dace.program
    def axpy_nanobind_report(A: dace.float64[N], B: dace.float64[N], alpha: dace.float64):
        B[:] = alpha * A + B

    # First compile occupies the (folder, name) identity.
    axpy_nanobind_report.to_sdfg().compile()

    # The instrumented recompile of the same name is renamed away.
    sdfg = axpy_nanobind_report.to_sdfg()
    sdfg.instrument = dace.InstrumentationType.Timer
    csdfg = sdfg.compile()
    assert csdfg.sdfg.name == f"{sdfg.name}_0"

    n = 8
    a = np.random.rand(n)
    b = np.random.rand(n)
    csdfg(A=a, B=b, alpha=np.float64(2.0), N=np.int32(n))
    csdfg.finalize()  # __dace_exit is what saves the report

    # Diagnostics for the CI-only failure of the first assert (passes
    # locally standalone, under the full CI env, and in full-file runs):
    # where did the report go?
    import os

    folder = str(csdfg.sdfg.build_folder)
    perf = os.path.join(folder, "perf")
    diag = (
        f'cwd="{os.getcwd()}", build_folder="{folder}" '
        f"(exists={os.path.isdir(folder)}), perf exists={os.path.isdir(perf)}, "
        f"perf content={os.listdir(perf) if os.path.isdir(perf) else 'n/a'}, "
        f'original folder="{sdfg.build_folder}" (exists={os.path.isdir(str(sdfg.build_folder))})'
    )
    assert csdfg.sdfg.get_latest_report() is not None, diag
    assert sdfg.get_latest_report() is None, diag


def test_nanobind_interface_perf_folder_modes(nanobind_interface):
    """The perf/ report folder follows the folder-mode contract on the
    nanobind interface too: production creates it exactly when the SDFG is
    instrumented, development always (a missing folder would silently drop
    every report)."""
    import os

    N = dace.symbol("N")

    @dace.program
    def axpy_nanobind_perfdir(A: dace.float64[N], B: dace.float64[N], alpha: dace.float64):
        B[:] = alpha * A + B

    # Production mode: no perf/ without instrumentation, perf/ with it.
    with set_temporary("compiler", "build_folder_mode", value="production"):
        csdfg = axpy_nanobind_perfdir.to_sdfg().compile()
        assert not os.path.isdir(os.path.join(csdfg.sdfg.build_folder, "perf"))

        sdfg2 = axpy_nanobind_perfdir.to_sdfg()
        sdfg2.instrument = dace.InstrumentationType.Timer
        csdfg2 = sdfg2.compile()  # collision-renamed - irrelevant here
        assert os.path.isdir(os.path.join(csdfg2.sdfg.build_folder, "perf"))

    # Development mode: perf/ exists even without instrumentation.
    with set_temporary("compiler", "build_folder_mode", value="development"):
        sdfg3 = axpy_nanobind_perfdir.to_sdfg()
        csdfg3 = sdfg3.compile()  # renamed again - fresh folder
        assert os.path.isdir(os.path.join(csdfg3.sdfg.build_folder, "perf"))


def test_nanobind_interface_sdfg_safe_call_refused(nanobind_interface):
    """SDFG.safe_call() is refused on the nanobind interface: after a
    collision rename, post-call queries on the original SDFG would silently
    look in the wrong folder. compile() + CompiledSDFG.safe_call() is the
    supported route."""
    sdfg = dace.SDFG("sdfg_safe_call_refuse_probe")
    sdfg.add_array("A", [4], dace.float64)
    with pytest.raises(NotImplementedError, match="safe_call"):
        sdfg.safe_call(A=np.zeros(4))


def test_nanobind_interface_workspace(nanobind_interface):
    """External-memory workspace functions work on the nanobind interface."""
    N = dace.symbol("N")

    @dace.program
    def extmem_nanobind(a: dace.float64[N]):
        workspace = dace.ndarray([N], dace.float64, lifetime=dace.AllocationLifetime.External)
        workspace[:] = a
        workspace += 1
        a[:] = workspace

    csdfg = extmem_nanobind.to_sdfg().compile()

    n = 20
    a = np.random.rand(n)
    # Positional: `a` must map to the SDFG argument `a` (user-facing
    # order), NOT to the C++ initialize's first parameter `N`.
    csdfg.initialize(a, N=np.int32(n))
    # Symbol values are never stored on the handle; the workspace entry
    # points take them per call. Any subset of the __call__ arguments is
    # accepted - the binding picks the ones it needs.
    sizes = csdfg.get_workspace_sizes(N=np.int32(n))
    assert sizes == {dace.StorageType.CPU_Heap: n * 8}

    wsp = np.random.rand(n)
    # The full __call__-style argument set (including arrays) is accepted.
    csdfg.set_workspace(dace.StorageType.CPU_Heap, wsp, a=a, N=np.int32(n))

    ref = a + 1
    csdfg(a=a, N=np.int32(n))
    assert np.allclose(a, ref)
    assert np.allclose(wsp, ref)

    # The state-struct field names are baked in at codegen time; the
    # external workspace pointer is one of them.
    fields = csdfg.state_fields()
    assert isinstance(fields, list) and len(fields) > 0
    assert any("workspace" in f for f in fields)

    # get_state_struct returns a live, mutable ctypes.Structure overlay of
    # the state memory - parity with the ctypes interface.
    import ctypes

    struct = csdfg.get_state_struct()
    assert isinstance(struct, ctypes.Structure)
    assert [name for name, _ in struct._fields_] == fields
    # The structure aliases the actual state memory at state_pointer.
    assert ctypes.addressof(struct) == csdfg._handle.state_pointer
    # The workspace pointer set via set_workspace is readable through it.
    wsp_field = next(f for f in fields if "workspace" in f)
    assert getattr(struct, wsp_field) is not None


def test_nanobind_interface_get_exported_function(nanobind_interface):
    """Arbitrary exported symbols stay reachable, with the wrapper as keep-alive."""
    N = dace.symbol("N")

    @dace.program
    def axpy_nanobind_expfun(A: dace.float64[N], B: dace.float64[N], alpha: dace.float64):
        B[:] = alpha * A + B

    csdfg = axpy_nanobind_expfun.to_sdfg().compile()
    func = csdfg.get_exported_function(f"__dace_exit_{csdfg.sdfg.name}")
    assert func is not None
    assert func.__compiled_sdfg__ is csdfg
    assert csdfg.get_exported_function("definitely_not_a_symbol") is None


def test_nanobind_interface_pyobject_array_and_return_binding():
    """pyobject ARRAY arguments and pyobject RETURNS both bind through the
    array-interface dict (DLPack refuses object arrays outright); a pyobject
    return additionally decays to the single contained object (ctypes
    parity)."""
    from dace import dtypes
    from dace.codegen.nanobind_bindings import generate_bindings_code

    # Array argument: nb::object parameter, pointer from the interface dict.
    arg_sdfg = dace.SDFG("pyobject_arr_bind_probe")
    arg_sdfg.add_array("objs", [4], dtypes.pyobject())
    code = generate_bindings_code(arg_sdfg)
    assert "nb::object objs" in code
    assert "__array_interface__" in code
    assert "objs__ts[1] != 'O'" in code  # object arrays are typestr '|O' - no size suffix
    assert "reinterpret_cast<pyobject *>(objs__ptr)" in code

    # Return value: allocated as a numpy object array, decayed via .item().
    ret_sdfg = dace.SDFG("pyobject_return_bind_probe")
    ret_sdfg.add_array("__return", [1], dtypes.pyobject())
    code = generate_bindings_code(ret_sdfg)
    assert '__mod.attr("dtype")("object")' in code
    assert 'return __return__obj.attr("item")();' in code


def test_nanobind_interface_pyobject_array_arg_e2e(nanobind_interface):
    """E2E: every slot of an object array reaches the program as the address
    of the caller's Python object (on CPython ``id()`` is that address); the
    caller's array owns the references (ctypes lifetime contract)."""
    from dace import dtypes

    sdfg = dace.SDFG("pyobject_array_passthrough")
    sdfg.add_array("objs", [3], dtypes.pyobject())
    sdfg.add_array("A", [3], dace.uint64)
    state = sdfg.add_state()
    me, mx = state.add_map("m", dict(i="0:3"))
    t = state.add_tasklet(
        "t", {"o_in"}, {"a_out"}, "a_out = reinterpret_cast<unsigned long long>(o_in);", language=dace.Language.CPP
    )
    state.add_memlet_path(state.add_read("objs"), me, t, dst_conn="o_in", memlet=dace.Memlet("objs[i]"))
    state.add_memlet_path(t, mx, state.add_write("A"), src_conn="a_out", memlet=dace.Memlet("A[i]"))

    csdfg = sdfg.compile()

    class Payload:
        def __init__(self, tag):
            self.tag = tag

    payloads = [Payload(0), Payload(1), Payload(2)]
    objs = np.empty(3, dtype=object)
    objs[:] = payloads
    a = np.zeros(3, dtype=np.uint64)
    csdfg(objs=objs, A=a)

    assert list(a) == [id(p) for p in payloads]  # identity, not copies


def test_nanobind_interface_pyobject_return_e2e(nanobind_interface):
    """E2E: a pyobject return comes back as the object itself, not as a 1-element
    object array. Asserted against the ctypes interface in the same test, since
    the decay-to-single-object convention is what is being matched."""
    from dace import dtypes

    # A hashable payload type (shared across both halves): the ctypes
    # marshaller keys its pyobject keep-alive registry by the argument itself.
    class Payload:
        pass

    def build_and_run(interface):
        with set_temporary("compiler", "interface", value=interface):
            sdfg = dace.SDFG(f"pyobj_ret_parity_{interface}")
            sdfg.add_scalar("obj", dtypes.pyobject())
            sdfg.add_array("__return", [1], dtypes.pyobject())
            sdfg.arg_names = ["obj"]
            st = sdfg.add_state()
            t = st.add_tasklet("t", {"o_in"}, {"o"}, "o = o_in;", language=dace.Language.CPP)
            st.add_edge(st.add_read("obj"), None, t, "o_in", dace.Memlet("obj[0]"))
            st.add_edge(t, "o", st.add_write("__return"), None, dace.Memlet("__return[0]"))
            csdfg = sdfg.compile()
            payload = Payload()
            return csdfg(obj=payload), payload

    nb_result, nb_payload = build_and_run("nanobind")
    assert nb_result is nb_payload  # the object itself, and the very same one

    ct_result, ct_payload = build_and_run("ctypes")
    assert ct_result is ct_payload
    assert type(nb_result) is type(ct_result)


def test_nanobind_interface_pyobject_scalar_binding():
    """A pyobject scalar argument binds as nb::object and forwards the raw
    PyObject* (reinterpret_cast to the opaque `pyobject` typedef)."""
    from dace import dtypes
    from dace.codegen.nanobind_bindings import generate_bindings_code

    sdfg = dace.SDFG("pyobject_scalar_bind_probe")
    sdfg.add_scalar("obj", dtypes.pyobject())
    sdfg.add_array("A", [4], dace.float64)

    code = generate_bindings_code(sdfg)
    assert "nb::object obj" in code
    assert "reinterpret_cast<pyobject>(obj.ptr())" in code
    assert 'nb::arg("obj")' in code


def test_nanobind_interface_pyobject_scalar_arg_e2e(nanobind_interface):
    """A pyobject scalar argument passes through as an opaque PyObject*:
    the program sees the very address of the caller's object (identity
    preserved; on CPython ``id()`` is that address)."""
    from dace import dtypes

    sdfg = dace.SDFG("pyobject_passthrough")
    sdfg.add_scalar("obj", dtypes.pyobject())
    sdfg.add_array("A", [1], dace.uint64)
    state = sdfg.add_state()
    t = state.add_tasklet(
        "t", {"o_in"}, {"a_out"}, "a_out = reinterpret_cast<unsigned long long>(o_in);", language=dace.Language.CPP
    )
    state.add_edge(state.add_read("obj"), None, t, "o_in", dace.Memlet("obj[0]"))
    state.add_edge(t, "a_out", state.add_write("A"), None, dace.Memlet("A[0]"))

    csdfg = sdfg.compile()

    class Payload:
        pass

    payload = Payload()
    a = np.zeros(1, dtype=np.uint64)
    csdfg(obj=payload, A=a)
    assert a[0] == id(payload)


def test_nanobind_interface_unset_workspace_refused(nanobind_interface):
    """An SDFG with external memory must refuse to run before set_workspace was
    called - running anyway dereferences a null workspace pointer (silent UB
    under ctypes). The requirement is per state: finalize() drops the
    association, so a re-initialized handle must be refused again."""
    N = dace.symbol("N")

    @dace.program
    def extmem_guard_probe(a: dace.float64[N]):
        workspace = dace.ndarray([N], dace.float64, lifetime=dace.AllocationLifetime.External)
        workspace[:] = a
        workspace += 1
        a[:] = workspace

    csdfg = extmem_guard_probe.to_sdfg().compile()

    n = 20
    a = np.random.rand(n)
    with pytest.raises(RuntimeError, match="[Ee]xternal memory .* was not set"):
        csdfg(a=a, N=np.int32(n))

    csdfg.initialize(a, N=np.int32(n))
    wsp = np.random.rand(n)
    csdfg.set_workspace(dace.StorageType.CPU_Heap, wsp, a=a, N=np.int32(n))
    ref = a + 1
    csdfg(a=a, N=np.int32(n))
    assert np.allclose(a, ref)

    # finalize() frees the state the workspace was set on: a fresh state
    # must demand a fresh set_workspace.
    csdfg.finalize()
    with pytest.raises(RuntimeError, match="[Ee]xternal memory .* was not set"):
        csdfg(a=a, N=np.int32(n))


def test_nanobind_interface_workspace_guard_only_with_external_memory():
    """The workspace guard is compiled in exactly when the SDFG has external
    memory - a plain SDFG carries neither the flags nor the check."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    plain = dace.SDFG("ws_guard_free_probe")
    plain.add_array("A", [10], dace.float64)
    code = generate_bindings_code(plain)
    assert "was not set" not in code
    assert "m_ws_set_" not in code

    ext = dace.SDFG("ws_guard_probe")
    ext.add_array("A", [10], dace.float64)
    ext.add_array(
        "wsp",
        [10],
        dace.float64,
        transient=True,
        storage=dace.StorageType.CPU_Heap,
        lifetime=dace.AllocationLifetime.External,
    )
    code = generate_bindings_code(ext)
    assert "m_ws_set_CPU_Heap" in code
    assert "was not set" in code


def test_nanobind_interface_raw_code_objects_build_ctypes_folder(tmp_path):
    """generate_program_folder with sdfg=None (raw helper code objects, as
    parse_state_struct_test's cuda_helper builds) can generate no bindings, so
    the folder must be a plain ctypes-style artifact regardless of
    compiler.interface - and must not be refused as an unknown interface."""
    import ctypes
    import os

    from dace.codegen import codeobject, targets
    from dace.codegen import compiler as comp
    from dace.codegen.ctypes_compiled_sdfg import ReloadableDLL

    helper_code = """
    #include <dace/dace.h>
    extern "C" {
        DACE_EXPORTED int the_answer() { return 42; }
    }
    """
    program = codeobject.CodeObject("nb_raw_helper", helper_code, "cpp", targets.cpu.CPUCodeGen, "RawHelper")
    path = str(tmp_path / "raw_helper")
    with set_temporary("compiler", "interface", value="nanobind"):
        comp.generate_program_folder(None, [program], path)
        comp.configure_and_compile(path)
    with open(os.path.join(path, "INTERFACE")) as fh:
        assert fh.read().strip() == "ctypes"
    # configure_and_compile derives the program name from the folder name.
    dll = ReloadableDLL(comp.get_binary_name(path, "raw_helper"))
    dll.load()
    fn = dll.get_symbol("the_answer")
    fn.restype = ctypes.c_int
    assert fn() == 42
    dll.unload()


def test_nanobind_interface_initialize_returns_state_handle(nanobind_interface):
    """initialize() returns the state pointer (ctypes-interface parity): it is
    the value functions from get_exported_function take as their state
    argument - SDFG.call_with_instrumented_data passes it to the compiled
    report setter, and a None return reaches C as a null state and crashes."""

    @dace.program
    def init_handle_probe(A: dace.float64[10]):
        A += 1.0

    sdfg = init_handle_probe.to_sdfg()
    csdfg = sdfg.compile()
    handle = csdfg.initialize(np.zeros(10))
    import ctypes

    assert isinstance(handle, ctypes.c_void_p)
    assert handle.value == csdfg._handle.state_pointer
    assert handle.value  # non-null


def test_nanobind_interface_handle_metadata_binding():
    """The handle exposes the codegen-time call metadata - the return-array
    names - so the Python wrapper does not re-derive them from naming
    conventions. The single-vs-tuple return convention is compiled into
    call()'s return statement, not exposed."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    # Multi-value returns: names in order, returned as a tuple by call().
    sdfg = dace.SDFG("metadata_probe_rets")
    sdfg.add_array("__return_0", [4], dace.float64)
    sdfg.add_array("__return_1", [4], dace.float64)
    code = generate_bindings_code(sdfg)
    assert 'nb::make_tuple("__return_0", "__return_1")' in code
    assert "return nb::make_tuple(__return_0__obj, __return_1__obj);" in code

    # Single-value return: the bare array is returned.
    sdfg = dace.SDFG("metadata_probe_single")
    sdfg.add_array("__return", [4], dace.float64)
    sdfg.add_array("A", [10], dace.float64)
    code = generate_bindings_code(sdfg)
    assert 'nb::make_tuple("__return")' in code
    assert "return __return__obj;" in code

    # No returns: an empty tuple.
    sdfg = dace.SDFG("metadata_probe_empty")
    sdfg.add_array("A", [10], dace.float64)
    code = generate_bindings_code(sdfg)
    assert '"return_names", [](DaceHandle_metadata_probe_empty &) { return nb::make_tuple(); }' in code


def test_nanobind_interface_symbol_inference_binding():
    """A size symbol not in arg_names binds as an optional parameter with a shape-derived fallback."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    N = dace.symbol("N")
    M = dace.symbol("M")

    @dace.program
    def sym_infer_probe(A: dace.float64[N + 1], B: dace.float64[10]):
        B[0] = A[0] * N + M  # M appears in no shape: not inferable

    # Explicit simplify=True: the simplify pipeline marks the arrays
    # non-nullable (optional=False), which this test's unguarded-fallback
    # asserts rely on; the unsimplified path has its own test below.
    code = generate_bindings_code(sym_infer_probe.to_sdfg(simplify=True))
    # N: optional, inferred from A's shape (inverted expression N = shape - 1).
    assert "N__opt" in code
    assert 'nb::arg("N") = nb::none()' in code
    assert "A.shape(0)" in code
    # M: optional too, but omitting it is a clear error naming the symbol.
    assert 'nb::arg("M") = nb::none()' in code
    assert "missing argument 'M'" in code


def test_nanobind_interface_symbol_inference(nanobind_interface):
    """Omitted size symbols are inferred from array shapes; explicit values still win."""
    N = dace.symbol("N")

    @dace.program
    def infer_e2e_nanobind(A: dace.float64[N], B: dace.float64[N]):
        B[:] = A + B

    csdfg = infer_e2e_nanobind.to_sdfg().compile()
    n = 12
    a = np.random.rand(n)
    b = np.random.rand(n)
    expected = a + b
    csdfg(A=a, B=b)  # no N: inferred from A.shape
    assert np.allclose(b, expected)

    # Explicit N still wins (and behaves as before).
    a2 = np.random.rand(n)
    b2 = np.random.rand(n)
    expected2 = a2 + b2
    csdfg(A=a2, B=b2, N=np.int32(n))
    assert np.allclose(b2, expected2)


def test_nanobind_interface_symbol_inference_unsimplified_binding():
    """Inference works on an unsimplified SDFG (``optional=None`` arrays):
    nullability is opt-in, so the arrays bind plain and the shape fallback
    needs no guard."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    N = dace.symbol("N")

    @dace.program
    def sym_infer_unsimplified(A: dace.float64[N + 1], B: dace.float64[10]):
        B[0] = A[0] * N

    code = generate_bindings_code(sym_infer_unsimplified.to_sdfg(simplify=False))
    assert "N__opt" in code
    assert 'nb::arg("N") = nb::none()' in code
    assert "A.shape(0)" in code


def test_nanobind_interface_symbol_inference_unsimplified(nanobind_interface):
    """E2E: omitting a size symbol works on an unsimplified SDFG too (the CI
    legs run with automatic simplification off)."""
    N = dace.symbol("N")

    @dace.program
    def infer_e2e_unsimplified(A: dace.float64[N], B: dace.float64[N]):
        B[:] = A + B

    csdfg = infer_e2e_unsimplified.to_sdfg(simplify=False).compile()
    n = 9
    a = np.random.rand(n)
    b = np.random.rand(n)
    expected = a + b
    csdfg(A=a, B=b)  # no N: inferred from A.shape through the guard
    assert np.allclose(b, expected)


def test_nanobind_interface_symbol_inference_stride_binding():
    """A symbol appearing only in an array's strides is inferable too - DaCe
    descriptor strides and DLPack (nb::ndarray::stride) both count elements."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    S = dace.symbol("S")
    sdfg = dace.SDFG("sym_infer_stride_probe")
    sdfg.add_array("A", [4], dace.float64, strides=[S], total_size=4 * S)
    sdfg.add_array("B", [4], dace.float64)
    sdfg.arg_names = ["A", "B"]
    # A must actually be read: since upstream #2529 an unused array no longer
    # contributes its stride symbols to arglist(), so a stateless probe would
    # have no S to infer at all.
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "copy",
        dict(i="0:4"),
        dict(inp=dace.Memlet("A[i]")),
        "out = inp",
        dict(out=dace.Memlet("B[i]")),
        external_edges=True,
    )

    code = generate_bindings_code(sdfg)
    assert "S__opt" in code
    assert 'nb::arg("S") = nb::none()' in code
    assert "A.stride(0)" in code


def test_nanobind_interface_symbol_inference_stride(nanobind_interface):
    """E2E: a stride symbol is inferred from the passed array's actual stride."""
    S = dace.symbol("S")
    sdfg = dace.SDFG("sym_infer_stride_e2e")
    sdfg.add_array("A", [4], dace.float64, strides=[S], total_size=4 * S)
    sdfg.add_array("B", [4], dace.float64)
    sdfg.arg_names = ["A", "B"]
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "copy",
        dict(i="0:4"),
        dict(inp=dace.Memlet("A[i]")),
        "out = inp",
        dict(out=dace.Memlet("B[i]")),
        external_edges=True,
    )

    csdfg = sdfg.compile()
    base = np.arange(12.0)
    a = base[::3]  # stride of 3 elements, shape (4,)
    b = np.zeros(4)
    csdfg(A=a, B=b)  # no S: inferred from A.stride(0)
    assert np.allclose(b, base[::3])


def test_nanobind_interface_return_shape_from_inferred_symbol(nanobind_interface):
    """A symbolic-shaped return no longer requires its symbols explicitly:
    allocation happens in the binding AFTER compiled symbol inference, so an
    inferred symbol can size the return array (previously the Python-side
    allocation demanded the symbol per call)."""
    N = dace.symbol("N")

    @dace.program
    def infer_ret_nanobind(A: dace.float64[N]):
        return A + 1.0

    csdfg = infer_ret_nanobind.to_sdfg().compile()
    a = np.random.rand(16)
    result = csdfg(A=a)  # N inferred from A's shape sizes the return
    assert result.shape == (16,)
    assert np.allclose(result, a + 1.0)


def test_nanobind_interface_symbol_inference_missing(nanobind_interface):
    """An omitted symbol that cannot be inferred raises an error naming it."""
    import pytest

    M = dace.symbol("M")

    @dace.program
    def infer_missing_nanobind(A: dace.float64[10], B: dace.float64[10]):
        B[:] = A * M

    csdfg = infer_missing_nanobind.to_sdfg().compile()
    a = np.random.rand(10)
    b = np.zeros(10)
    with pytest.raises(Exception, match="missing argument 'M'.*not inferable"):
        csdfg(A=a, B=b)
    csdfg(A=a, B=b, M=np.int32(3))  # explicit still works
    assert np.allclose(b, a * 3)


def test_nanobind_interface_arg_names_symbol_not_inferred():
    """A symbol listed in ``SDFG.arg_names`` binds as a plain REQUIRED scalar;
    only absence from ``arg_names`` makes a symbol an inference candidate."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    N = dace.symbol("N")

    @dace.program
    def argname_symbol_probe(A: dace.float64[N]):
        A[:] = A + 1.0

    # The frontend's arg_names is ['A']: N is an artifact symbol,
    # optional + shape-inferred.
    artifact = argname_symbol_probe.to_sdfg(simplify=True)
    assert "N" not in artifact.arg_names
    code = generate_bindings_code(artifact)
    assert "N__opt" in code
    assert 'nb::arg("N") = nb::none()' in code
    assert "A.shape(0)" in code

    # The same program with N promoted into arg_names: a plain required
    # scalar parameter, and no fallback is generated at all.
    explicit = argname_symbol_probe.to_sdfg(simplify=True)
    explicit.arg_names = explicit.arg_names + ["N"]
    code = generate_bindings_code(explicit)
    assert "N__opt" not in code
    assert 'nb::arg("N") = nb::none()' not in code
    assert 'nb::arg("N")' in code
    assert "A.shape(0)" not in code


def test_nanobind_interface_symbol_inference_cross_symbol(nanobind_interface):
    """``A[a + b]`` with ``b`` listed in ``arg_names``: an omitted ``a`` is
    inferable as ``A.shape(0) - b``. Hand-built via the SDFG API (the frontend
    rejects a parameter named like a symbol), and the memlet must use the
    symbols - a shape-only symbol does not enter ``arglist()``."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    def build():
        a = dace.symbol("a")
        b = dace.symbol("b")
        sdfg = dace.SDFG("cross_sym_infer_probe")
        sdfg.add_array("A", [a + b], dace.float64)
        state = sdfg.add_state()
        tasklet = state.add_tasklet("set_last", {}, {"o"}, "o = 1.0")
        state.add_edge(tasklet, "o", state.add_write("A"), None, dace.Memlet("A[a + b - 1]"))
        sdfg.arg_names = ["A", "b"]
        return sdfg

    # Binding: 'a' is optional with the cross-symbol fallback; 'b' is a plain
    # required parameter the fallback references by name.
    code = generate_bindings_code(build())
    assert "a__opt" in code
    assert "A.shape(0) - b" in code
    assert "missing argument 'a'" not in code

    csdfg = build().compile()
    A = np.zeros(10)
    csdfg(A=A, b=np.int32(4))  # no 'a': inferred as A.shape(0) - b = 6
    assert A[9] == 1.0

    # An explicit 'a' still wins over the inference.
    A2 = np.zeros(10)
    csdfg(A=A2, b=np.int32(4), a=np.int32(6))
    assert A2[9] == 1.0


def test_nanobind_interface_bool_scalar_binds_via_caster():
    """A bool scalar binds through the shared dace_bool caster in
    <dace/nanobind_helpers.h>: nanobind's own bool caster accepts only an
    exact Python bool, and numpy.bool_ has no __index__."""
    import os

    from dace.codegen.nanobind_bindings import generate_bindings_code

    sdfg = dace.SDFG("bool_scalar_bind_probe")
    sdfg.add_scalar("flag", dace.bool)
    sdfg.add_array("__return", [1], dace.bool)
    state = sdfg.add_state()
    r = state.add_read("flag")
    w = state.add_write("__return")
    state.add_edge(r, None, w, None, sdfg.make_array_memlet("flag"))

    code = generate_bindings_code(sdfg)
    # The binding param goes through the custom caster, cast back to bool for
    # the kernel call. The kernel's own extern-C declaration still takes
    # `bool flag` - that is correct - so this asserts the binding param
    # specifically, not the whole TU.
    assert "const dace::nanobind_detail::dace_bool &flag" in code
    assert "static_cast<bool>(flag.value)" in code

    # The call() signature itself must not take the parameter as a plain bool
    # (nanobind's bool caster would then reject numpy.bool_ again).
    call_signature = code.split("nb::object call(")[1].split(") {")[0]
    assert "dace_bool &flag" in call_signature
    assert " bool flag" not in call_signature

    # The caster itself is static, shared content in the helpers header (only
    # public CPython API - nanobind's internals change across major versions).
    helpers_path = os.path.join(os.path.dirname(dace.__file__), "runtime", "include", "dace", "nanobind_helpers.h")
    with open(helpers_path) as fp:
        helpers = fp.read()
    assert "struct type_caster<dace::nanobind_detail::dace_bool>" in helpers
    assert "PyNumber_Index" in helpers
    assert "nb::detail::load_" not in helpers


def test_nanobind_interface_bool_symbol_condition(nanobind_interface):
    """A bool SYMBOL (used in an interstate condition) is an init argument: the
    dace_bool binding parameter is passed by its raw name into init_impl and
    the program call, so the type must convert to bool wherever the name is
    used - the explicit cast only covers the program-call argument list."""
    import numpy as np

    sdfg = dace.SDFG("bool_symbol_cond_probe")
    sdfg.add_symbol("cond", dace.bool)
    sdfg.add_array("__return", [1], dace.float64)
    start = sdfg.add_state(is_start_block=True)
    s_true = sdfg.add_state()
    s_false = sdfg.add_state()
    for state, val in ((s_true, 1.0), (s_false, 2.0)):
        t = state.add_tasklet("write", {}, {"out"}, f"out = {val}")
        w = state.add_write("__return")
        state.add_edge(t, "out", w, None, dace.Memlet("__return[0]"))
    sdfg.add_edge(start, s_true, dace.InterstateEdge(condition="cond"))
    sdfg.add_edge(start, s_false, dace.InterstateEdge(condition="not cond"))

    csdfg = sdfg.compile()
    assert csdfg(cond=np.True_)[0] == 1.0  # numpy.bool_ on the symbol path
    assert csdfg(cond=False)[0] == 2.0


def test_nanobind_interface_bool_scalar_numpy_input(nanobind_interface):
    """A numpy.bool_ scalar argument is accepted end-to-end on the nanobind interface."""
    import numpy as np

    sdfg = dace.SDFG("bool_scalar_numpy_e2e")
    sdfg.add_scalar("flag", dace.bool)
    sdfg.add_array("__return", [1], dace.bool)
    state = sdfg.add_state()
    r = state.add_read("flag")
    w = state.add_write("__return")
    state.add_edge(r, None, w, None, sdfg.make_array_memlet("flag"))

    csdfg = sdfg.compile()
    assert csdfg(flag=np.True_)[0]  # numpy.bool_ (the previously-rejected case)
    assert not csdfg(flag=np.False_)[0]
    assert csdfg(flag=True)[0]  # python bool still works


def test_nanobind_interface_string_argument(nanobind_interface):
    """A ``dtypes.string`` scalar marshals a Python ``str`` into the kernel
    and ``None`` as a null pointer (ctypes parity)."""

    @dace.program
    def string_arg_nanobind(s: str, out: dace.int8[1]):

        @dace.tasklet("CPP")
        def read():
            sin << s
            o >> out[0]
            """
            o = (sin == nullptr) ? -1 : sin[0];
            """

    csdfg = string_arg_nanobind.to_sdfg().compile()
    assert isinstance(csdfg, dace.codegen.nanobind_compiled_sdfg.NanobindCompiledSDFG)

    out = np.zeros(1, dtype=np.int8)
    csdfg(s="A", out=out)
    assert out[0] == ord("A")  # 65 - the first byte reached the kernel
    csdfg(s="Zoo", out=out)
    assert out[0] == ord("Z")  # first byte only
    csdfg(s=None, out=out)
    assert out[0] == -1  # None arrived as a null pointer


def test_nanobind_interface_optional_array(nanobind_interface):
    """An optional (nullable) array accepts both a real array and ``None`` (a null pointer)."""

    @dace.program
    def optional_arg_nanobind(a: dace.float64[1] | None, out: dace.float64[1]):
        if a is None:
            out[0] = -1.0
        else:
            out[0] = a[0]

    sdfg = optional_arg_nanobind.to_sdfg()
    assert sdfg.arrays["a"].optional is True
    csdfg = sdfg.compile()

    out = np.zeros(1)
    csdfg(a=np.array([3.5]), out=out)
    assert out[0] == 3.5  # a real array is passed by reference

    out = np.zeros(1)
    csdfg(a=None, out=out)
    assert out[0] == -1.0  # None arrived as a null pointer


def test_nanobind_interface_nullable_args_enable_none():
    """Nullable arguments emit ``nb::arg(...).none()``: nanobind rejects None
    without it, and ``std::optional``'s implicit None acceptance is
    version-dependent."""
    from dace import dtypes
    from dace.codegen.nanobind_bindings import generate_bindings_code

    sdfg = dace.SDFG("nullable_probe")
    sdfg.add_scalar("s", dtypes.string)
    sdfg.add_array("opt", [1], dtypes.float64)
    sdfg.arrays["opt"].optional = True
    sdfg.add_array("req", [1], dtypes.float64)
    sdfg.arrays["req"].optional = False

    code = generate_bindings_code(sdfg)
    # String scalar and optional array must accept None.
    assert 'nb::arg("s").none()' in code
    assert 'nb::arg("opt").noconvert().none()' in code
    # A non-optional array must NOT accept None.
    assert 'nb::arg("req").noconvert()' in code
    assert 'nb::arg("req").noconvert().none()' not in code


def test_nanobind_interface_must_pass_symbols_extracted_first():
    """Must-pass symbols are extracted at the top of ``call()``, before the
    inferable-symbol deductions, so a deduction may reference an
    explicitly-passed symbol."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    a = dace.symbol("a")  # inferable from A's shape
    z = dace.symbol("z")  # appears in no shape/stride: must be passed

    @dace.program
    def must_pass_first_probe(A: dace.float64[a], B: dace.float64[10]):
        B[0] = A[0] * a + z

    code = generate_bindings_code(must_pass_first_probe.to_sdfg(simplify=True))
    call_body = code.split("nb::object call(")[1]
    # 'z' (must-pass) is unwrapped before 'a' (deduced) - plain arglist order
    # would put 'a' first.
    assert "missing argument 'z'" in call_body
    z_extract = call_body.index("const int z = *z__opt;")
    a_deduce = call_body.index("const int a = a__opt.has_value()")
    assert z_extract < a_deduce


def test_nanobind_interface_load_reuses_same_artifact(nanobind_interface):
    """Loading the same artifact path again reuses the module (one module, many handles)."""
    from dace.codegen.nanobind_bindings import load_nanobind_module

    N = dace.symbol("N")

    @dace.program
    def load_reuse_nanobind(A: dace.float64[N], B: dace.float64[N], alpha: dace.float64):
        B[:] = alpha * A + B

    csdfg = load_reuse_nanobind.to_sdfg().compile()
    module = load_nanobind_module(csdfg.module.__file__, csdfg.sdfg.name, csdfg.sdfg.build_folder)
    assert module is csdfg.module


def test_nanobind_interface_load_distinct_artifact_coexists(nanobind_interface):
    """Artifacts in different folders coexist: the registration magic derives
    from the build folder, so only the same (folder, name) pair reuses a
    loaded module."""
    import os
    import shutil
    import tempfile

    from dace.codegen.nanobind_bindings import load_nanobind_module, nanobind_qualified_module_name
    from dace.codegen.nanobind_compiled_sdfg import NanobindCompiledSDFG

    N = dace.symbol("N")

    @dace.program
    def load_distinct_nanobind(A: dace.float64[N], B: dace.float64[N], alpha: dace.float64):
        B[:] = alpha * A + B

    csdfg = load_distinct_nanobind.to_sdfg().compile()
    # A copy of the .so in a different folder is a distinct artifact.
    copied_folder = tempfile.mkdtemp()
    copied = os.path.join(copied_folder, os.path.basename(csdfg.module.__file__))
    shutil.copy(csdfg.module.__file__, copied)
    # Identical content means identical C++ type identity (same content
    # hash in the type namespace), so nanobind warns about the duplicate
    # registration - expected and harmless here, the code is the same.
    import warnings as warnings_mod

    with warnings_mod.catch_warnings():
        warnings_mod.simplefilter("ignore", RuntimeWarning)
        module = load_nanobind_module(copied, csdfg.sdfg.name, copied_folder)
    assert module is not csdfg.module
    assert nanobind_qualified_module_name(copied_folder, csdfg.sdfg.name) in sys.modules
    assert nanobind_qualified_module_name(copied_folder, csdfg.sdfg.name) != nanobind_qualified_module_name(
        csdfg.sdfg.build_folder, csdfg.sdfg.name
    )

    # A handle minted from the copy works (and the original still does).
    n = 8
    a = np.random.rand(n)
    b = np.random.rand(n)
    expected = 2.0 * a + b
    csdfg2 = NanobindCompiledSDFG(csdfg.sdfg, module, csdfg.sdfg.arg_names)
    csdfg2(A=a, B=b, alpha=np.float64(2.0), N=np.int32(n))
    assert np.allclose(b, expected)


def test_nanobind_interface_load_magic_collision_detected():
    """A folder-magic hash collision (same registry key, different file) is a
    hard error instead of silently aliasing two artifacts."""
    import types

    from dace.codegen.nanobind_bindings import load_nanobind_module, nanobind_qualified_module_name

    bogus_folder = "/nonexistent/collision_probe"
    bogus = f"{bogus_folder}/libcollision_probe.so"
    key = nanobind_qualified_module_name(bogus_folder, "collision_probe")
    # Plant a module under the key that claims to come from a different file,
    # as a hash collision between two folders would produce.
    sys.modules[key] = types.SimpleNamespace(__file__="/some/other/artifact.so")
    try:
        with pytest.raises(ValueError, match="collision"):
            load_nanobind_module(bogus, "collision_probe", bogus_folder)
    finally:
        del sys.modules[key]


def test_nanobind_interface_load_unverifiable_module_rejected():
    """A registry hit whose module has no ``__file__`` cannot be verified as
    ours, so it must not be reused silently - it is rejected like a mismatch."""
    import types

    from dace.codegen.nanobind_bindings import load_nanobind_module, nanobind_qualified_module_name

    folder = "/nonexistent/unverifiable_probe"
    library = f"{folder}/libunverifiable_probe.so"
    key = nanobind_qualified_module_name(folder, "unverifiable_probe")
    sys.modules[key] = types.SimpleNamespace()
    try:
        with pytest.raises(ValueError, match="collision"):
            load_nanobind_module(library, "unverifiable_probe", folder)
    finally:
        del sys.modules[key]


def test_nanobind_interface_same_name_different_programs_coexist(nanobind_interface):
    """Two different programs sharing an SDFG name load side by side: the
    sys.modules key carries the folder magic and the C++ namespace a content
    hash, so nanobind's process-wide type registry cannot conflate their
    handle types."""

    def make(addend):
        sdfg = dace.SDFG("coexist_tester")
        sdfg.add_array("A", [4], dace.float64)
        state = sdfg.add_state()
        tasklet = state.add_tasklet("t", {"i"}, {"o"}, f"o = i + {addend}")
        state.add_edge(state.add_read("A"), None, tasklet, "i", dace.Memlet("A[0]"))
        state.add_edge(tasklet, "o", state.add_write("A"), None, dace.Memlet("A[0]"))
        return sdfg

    # Distinct build folders per content: the default 'name' cache would
    # collide the folders and trigger the same-path rename instead. This also
    # overrides a DACE_cache export (the nanobind CI sets 'unique', under which
    # same-named programs in one process share a folder and rename).
    with set_temporary("cache", value="hash"):
        csdfg1 = make(1.0).compile()
        csdfg2 = make(2.0).compile()

    # Neither was renamed: same-name coexistence, not the rename loop.
    assert csdfg1.sdfg.name == "coexist_tester", (
        f'Build folders `csdfg1({csdfg1.sdfg.name}) = "{csdfg1.filename}"`, `csdfg2({csdfg2.sdfg.name}) = "{csdfg2.filename}"`'
    )
    assert csdfg2.sdfg.name == "coexist_tester", (
        f'Build folders `csdfg1({csdfg1.sdfg.name}) = "{csdfg1.filename}"`, `csdfg2({csdfg2.sdfg.name}) = "{csdfg2.filename}"`'
    )

    a = np.zeros(4)
    csdfg1(A=a)
    assert a[0] == 1.0
    b = np.zeros(4)
    csdfg2(A=b)
    assert b[0] == 2.0
    # The first handle still dispatches into its own program.
    c = np.zeros(4)
    csdfg1(A=c)
    assert c[0] == 1.0


def test_nanobind_interface_type_namespace_carries_content_hash():
    """The generated C++ namespace is <name>_<content hash>: same-named but
    different SDFGs get distinct type identities (nanobind conflates
    identically-named types across modules). Only disambiguation is required
    of the hash - hash_sdfg() carries no cross-version stability promise."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    def make(addend):
        sdfg = dace.SDFG("nshash_tester")
        sdfg.add_array("A", [4], dace.float64)
        state = sdfg.add_state()
        tasklet = state.add_tasklet("t", {"i"}, {"o"}, f"o = i + {addend}")
        state.add_edge(state.add_read("A"), None, tasklet, "i", dace.Memlet("A[0]"))
        state.add_edge(tasklet, "o", state.add_write("A"), None, dace.Memlet("A[0]"))
        return sdfg

    def type_namespace(code):
        marker = "namespace dace { namespace generated { namespace "
        return code.split(marker)[1].split(" ")[0]

    ns_a = type_namespace(generate_bindings_code(make(1.0)))
    ns_b = type_namespace(generate_bindings_code(make(2.0)))
    assert ns_a.startswith("nshash_tester_")
    assert ns_a != ns_b  # distinct per content - the property that matters


def test_nanobind_interface_safe_call(nanobind_interface):
    """safe_call runs the SDFG in a subprocess: it forwards in/out output, and a
    crash (writing to a null pointer) surfaces as an exception instead of killing
    the calling process."""
    import pytest

    @dace.program
    def safe_call_nanobind(A: dace.float64[5], B: dace.float64[5], ub: dace.int64):
        for i in range(5):
            with dace.tasklet("CPP"):
                b << B[i]
                u << ub
                a >> A[i]
                """
                if (u == 0) { *((double*)nullptr) = 42.0; }
                a = b + 1;
                """

    csdfg = safe_call_nanobind.to_sdfg().compile()

    A = np.zeros(5)
    B = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    csdfg.safe_call(A, B, 5)
    assert np.allclose(A, B + 1)  # in/out array forwarded back from the subprocess

    # The null write in the subprocess must raise here, not crash the test.
    A = np.zeros(5)
    B = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    with pytest.raises(RuntimeError):
        csdfg.safe_call(A, B, 0)


def test_nanobind_interface_safe_call_kwargs(nanobind_interface):
    """safe_call accepts the keyword-argument call form."""

    @dace.program
    def safe_call_kwargs_nanobind(A: dace.float64[5], B: dace.float64[5], ub: dace.int64):
        for i in range(5):
            with dace.tasklet("CPP"):
                b << B[i]
                u << ub
                a >> A[i]
                """
                a = b + 1;
                """

    csdfg = safe_call_kwargs_nanobind.to_sdfg().compile()
    A = np.zeros(5)
    B = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    csdfg.safe_call(A=A, B=B, ub=5)
    assert np.allclose(A, B + 1)


def test_nanobind_interface_safe_call_return_rejected(nanobind_interface):
    """safe_call does not support return values (parity with the ctypes path)."""
    import pytest

    @dace.program
    def safe_call_return_nanobind(A: dace.float64[5]):
        return A + 1

    csdfg = safe_call_return_nanobind.to_sdfg().compile()
    with pytest.raises(NotImplementedError):
        csdfg.safe_call(np.zeros(5))


def test_nanobind_interface_complex_array(nanobind_interface):
    """A complex128 array argument compiles and runs (dace::complex128 resolves via the dace type header)."""
    N = dace.symbol("N")

    @dace.program
    def complex_scale_nanobind(A: dace.complex128[N], B: dace.complex128[N]):
        B[:] = A + A

    csdfg = complex_scale_nanobind.to_sdfg().compile()
    assert isinstance(csdfg, dace.codegen.nanobind_compiled_sdfg.NanobindCompiledSDFG)

    n = 16
    a = (np.random.rand(n) + 1j * np.random.rand(n)).astype(np.complex128)
    b = np.zeros(n, dtype=np.complex128)
    csdfg(A=a, B=b, N=np.int32(n))
    assert np.allclose(b, a + a)


def test_nanobind_interface_includes_umbrella_header():
    """The generated TU includes the precompilable umbrella header
    (<dace/nanobind.h>) instead of spelling the includes out itself; the
    umbrella must provide the dace type headers and every opt-in stl caster
    header the bindings rely on."""
    from dace import dtypes
    from dace.codegen.nanobind_bindings import generate_bindings_code

    sdfg = dace.SDFG("dace_type_header_probe")
    sdfg.add_array("c", [4], dtypes.complex128)
    code = generate_bindings_code(sdfg)
    assert "#include <dace/nanobind.h>" in code
    assert "#include <nanobind/" not in code, "nanobind includes belong in the umbrella header"

    header_path = os.path.join(os.path.dirname(dace.__file__), "runtime", "include", "dace", "nanobind.h")
    with open(header_path) as fp:
        header = fp.read()
    # The std headers must be explicit: the generated code uses these types
    # directly, and relying on transitive inclusion breaks under stdlibs that
    # do not leak them (LLVM's libc++).
    for include in (
        "<cstdint>",
        "<optional>",
        "<stdexcept>",
        "<string>",
        "<dace/types.h>",
        "<dace/vector.h>",
        "<dace/pyinterop.h>",
        "<dace/math.h>",
        "<nanobind/nanobind.h>",
        "<nanobind/ndarray.h>",
        "<nanobind/stl/complex.h>",
        "<nanobind/stl/optional.h>",
        "<nanobind/stl/string.h>",
        "<dace/nanobind_helpers.h>",
    ):
        assert f"#include {include}" in header


def test_nanobind_interface_generated_tu_is_self_contained(tmp_path):
    """A representative generated TU syntax-checks under clang++ (libc++
    where available): GCC's libstdc++ leaks std headers transitively, so a
    generated dependency on a transitive include cannot land silently."""
    import shutil
    import subprocess
    import sysconfig

    clangxx = shutil.which("clang++")
    if clangxx is None:
        pytest.skip("clang++ not available")
    import nanobind as nanobind_pkg

    from dace import dtypes, symbolic
    from dace.codegen.nanobind_bindings import generate_bindings_code

    N = dace.symbol("N")
    sdfg = dace.SDFG("self_contained_probe")
    sdfg.add_array("A", [10], dtypes.float64)
    sdfg.arrays["A"].optional = True  # std::optional<nb::ndarray>
    sdfg.add_scalar("s", dtypes.string)  # std::optional<std::string>
    sdfg.add_scalar("b", dtypes.bool_)  # the dace_bool caster
    sdfg.add_array("P", [4], dtypes.pyobject())  # std::uintptr_t via __array_interface__
    # In-binding allocation with the shape codegen would produce for N**2
    # (RelaxIntegerPowers runs in generate_code, which this probe bypasses):
    # the emitted dace::math::ipow must resolve through the umbrella header.
    sdfg.add_array("__return", [symbolic.ipow(N, 2)], dtypes.float64)
    state = sdfg.add_state()
    t = state.add_tasklet("t", {"a_in", "s_in", "b_in", "p_in"}, {"o"}, "o = a_in")
    state.add_edge(state.add_read("A"), None, t, "a_in", dace.Memlet("A[0]"))
    state.add_edge(state.add_read("s"), None, t, "s_in", dace.Memlet("s[0]"))
    state.add_edge(state.add_read("b"), None, t, "b_in", dace.Memlet("b[0]"))
    state.add_edge(state.add_read("P"), None, t, "p_in", dace.Memlet("P[0]"))
    state.add_edge(t, "o", state.add_write("__return"), None, dace.Memlet("__return[0]"))

    tu = tmp_path / "probe_nanobind.cpp"
    tu.write_text(generate_bindings_code(sdfg))

    dace_include = os.path.join(os.path.dirname(dace.__file__), "runtime", "include")
    args = [
        clangxx,
        "-std=c++20",
        "-fsyntax-only",
        f"-I{dace_include}",
        f"-I{nanobind_pkg.include_dir()}",
        f"-I{sysconfig.get_paths()['include']}",
    ]
    # Prefer libc++, THE stdlib without transitive-include leakage; fall back
    # to clang over libstdc++ (still a second compiler's view) if unavailable.
    # The probe must include a header: syntax-checking an empty TU succeeds
    # even when the libc++ headers are not installed.
    libcxx_probe = tmp_path / "libcxx_probe.cpp"
    libcxx_probe.write_text("#include <cstdint>\nint main() { return 0; }\n")
    if (
        subprocess.run([clangxx, "-stdlib=libc++", "-fsyntax-only", str(libcxx_probe)], capture_output=True).returncode
        == 0
    ):
        args.append("-stdlib=libc++")
    result = subprocess.run(args + [str(tu)], capture_output=True, text=True)
    assert result.returncode == 0, f"generated TU is not self-contained:\n{result.stderr}"


def test_nanobind_interface_vector_array(nanobind_interface):
    """A vector (veclen) array binds as its base scalar (the kernel pointer
    stays dace::vec<float,2>*). Sentinel padding around both buffers catches
    any access past the intended N vectors."""
    N = dace.symbol("N")
    vtype = dace.vector(dace.float32, 2)

    sdfg = dace.SDFG("vec_copy_nanobind")
    sdfg.add_array("x", [N], vtype)
    sdfg.add_array("y", [N], vtype)
    state = sdfg.add_state()
    state.add_edge(state.add_access("x"), None, state.add_access("y"), None, dace.Memlet("x[0:N]"))

    csdfg = sdfg.compile()
    assert isinstance(csdfg, dace.codegen.nanobind_compiled_sdfg.NanobindCompiledSDFG)

    n = 8
    floats = 2 * n  # a veclen-2 array of N vectors is 2*N base scalars
    pad = 8  # guard scalars on each side
    sentinel = np.float32(-999.0)

    x_buf = np.full(pad + floats + pad, sentinel, dtype=np.float32)
    x_buf[pad : pad + floats] = np.arange(floats, dtype=np.float32)
    y_buf = np.full(pad + floats + pad, sentinel, dtype=np.float32)

    x = x_buf[pad : pad + floats].reshape(n, 2)  # contiguous interior view
    y = y_buf[pad : pad + floats].reshape(n, 2)
    csdfg(x=x, y=y, N=np.int32(n))

    assert np.allclose(y, x)  # data copied
    assert np.all(y_buf[:pad] == sentinel)  # no under-write
    assert np.all(y_buf[pad + floats :] == sentinel)  # no over-write


def test_nanobind_interface_vector_uses_base_scalar():
    """A vector array's nb::ndarray uses the base scalar; the cast target
    stays dace::vec*."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    sdfg = dace.SDFG("vec_scalar_probe")
    sdfg.add_array("v", [4], dace.vector(dace.float32, 2))
    code = generate_bindings_code(sdfg)
    assert "nb::ndarray<float" in code  # base scalar in the ndarray type
    assert "nb::ndarray<dace::vec" not in code  # never the struct
    assert "reinterpret_cast<dace::vec<float, 2> *>" in code  # true pointer type kept


def test_nanobind_interface_filename(nanobind_interface):
    """`filename` returns the resolved absolute path to the built .so (parity with CompiledSDFG)."""
    import pathlib

    N = dace.symbol("N")

    @dace.program
    def axpy_nanobind_filename(A: dace.float64[N], B: dace.float64[N], alpha: dace.float64):
        B[:] = alpha * A + B

    csdfg = axpy_nanobind_filename.to_sdfg().compile()
    assert isinstance(csdfg, dace.codegen.nanobind_compiled_sdfg.NanobindCompiledSDFG)

    expected = str(pathlib.Path(csdfg.module.__file__).resolve())
    assert csdfg.filename == expected
    p = pathlib.Path(csdfg.filename)
    assert p.is_absolute()
    assert p.exists()
    assert csdfg.filename.endswith(".so")


def test_nanobind_interface_single_element_tuple_return(nanobind_interface):
    """A one-element tuple return comes back as a 1-tuple, not a bare array
    (``__return_0`` vs ``__return``; a bare len==1 check would collapse it)."""
    N = dace.symbol("N")

    @dace.program
    def one_tuple_nanobind(A: dace.float64[N]):
        return (A + 1.0,)

    csdfg = one_tuple_nanobind.to_sdfg().compile()
    n = 8
    a = np.random.rand(n)
    result = csdfg(A=a, N=np.int32(n))
    assert isinstance(result, tuple)
    assert len(result) == 1
    assert np.allclose(result[0], a + 1.0)


def test_nanobind_interface_non_array_return_rejected():
    """A non-array return value is refused at codegen (returns are arrays only)."""
    import pytest

    from dace import dtypes
    from dace.codegen.nanobind_bindings import generate_bindings_code

    sdfg = dace.SDFG("non_array_return_probe")
    sdfg.add_scalar("__return", dtypes.float64)
    with pytest.raises(NotImplementedError, match="arrays only"):
        generate_bindings_code(sdfg)


def test_nanobind_interface_many_return_values(nanobind_interface):
    """More than ten return values keep their numeric order (not lexicographic `sorted`).

    With `sorted`, `__return_10` would precede `__return_2`, permuting the tuple.
    """

    @dace.program
    def many_returns_nanobind():
        return 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12

    csdfg = many_returns_nanobind.to_sdfg().compile()
    result = csdfg()
    assert isinstance(result, tuple)
    assert len(result) == 12
    assert tuple(int(r[0]) for r in result) == tuple(range(1, 13))


def test_nanobind_interface_gpu_array_binding():
    """A GPU_Global array binds as a device ndarray (cuda/rocm per the
    configured backend); CPU arrays, scalars and container arrays stay on
    nb::device::cpu."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    def build():
        sdfg = dace.SDFG("gpu_array_probe")
        sdfg.add_array("A", [10], dace.float64, storage=dace.StorageType.GPU_Global)
        sdfg.arrays["A"].optional = False
        sdfg.add_array("B", [10], dace.float64)
        sdfg.arrays["B"].optional = False
        # Nullable GPU array: the device annotation applies inside the optional.
        sdfg.add_array("C", [10], dace.float64, storage=dace.StorageType.GPU_Global)
        sdfg.arrays["C"].optional = True
        return sdfg

    from dace.codegen.common import get_gpu_backend

    # get_gpu_backend() caches the configured backend process-wide, so each
    # config change needs a cache_clear (and a final one so later tests do not
    # inherit "hip").
    try:
        with set_temporary("compiler", "cuda", "backend", value="cuda"):
            get_gpu_backend.cache_clear()
            code = generate_bindings_code(build())
        assert "nb::ndarray<double, nb::device::cuda> A" in code
        assert "nb::ndarray<double, nb::device::cpu> B" in code
        assert "std::optional<nb::ndarray<double, nb::device::cuda>> C" in code

        with set_temporary("compiler", "cuda", "backend", value="hip"):
            get_gpu_backend.cache_clear()
            code = generate_bindings_code(build())
        assert "nb::ndarray<double, nb::device::rocm> A" in code
        assert "nb::ndarray<double, nb::device::cpu> B" in code
    finally:
        get_gpu_backend.cache_clear()


@pytest.mark.gpu
def test_nanobind_interface_gpu_arrays(nanobind_interface):
    """E2E: CuPy arrays pass directly to GPU-storage parameters; a host numpy
    array for a GPU parameter is rejected at dispatch."""
    cp = pytest.importorskip("cupy")

    N = dace.symbol("N")

    # The explicit GPU_Global annotations keep the *arguments* on the
    # device - apply_gpu_transformations alone would leave them on the
    # host and insert copies, binding CPU parameters.
    @dace.program
    def gpu_axpy_nanobind(
        A: dace.float64[N] @ dace.StorageType.GPU_Global, B: dace.float64[N] @ dace.StorageType.GPU_Global
    ):
        B[:] = A + B

    sdfg = gpu_axpy_nanobind.to_sdfg()
    sdfg.apply_gpu_transformations()
    csdfg = sdfg.compile()

    n = 32
    a = cp.random.rand(n)
    b = cp.random.rand(n)
    expected = cp.asnumpy(a + b)
    csdfg(A=a, B=b, N=np.int32(n))
    assert np.allclose(cp.asnumpy(b), expected)

    with pytest.raises(TypeError):
        csdfg(A=np.random.rand(n), B=b, N=np.int32(n))


def test_nanobind_interface_gpu_return_binding():
    """A GPU_Global __return binds as a device ndarray (pin: the GPU-argument
    device selection must keep covering return arrays)."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    sdfg = dace.SDFG("gpu_return_probe")
    sdfg.add_array("A", [10], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.arrays["A"].optional = False
    sdfg.add_array("__return", [10], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.arrays["__return"].optional = False

    with set_temporary("compiler", "cuda", "backend", value="cuda"):
        code = generate_bindings_code(sdfg)
    # The return binds as a defaulted nb::object; the setup casts it (or the
    # in-binding allocation) to a DEVICE ndarray view for the pointer.
    assert 'nb::arg("__return").none() = nb::none()' in code
    assert "nb::cast<nb::ndarray<double, nb::device::cuda>>(__return__obj, false)" in code


def test_nanobind_interface_gpu_error_record_binding():
    """With a GPU target present, the binding reads the SDFG's OWN error
    record (``__dace_gpu_last_error``) after each call, never the
    process-global CUDA last-error slot (shared with every other GPU user)."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    sdfg = dace.SDFG("gpu_error_record_probe")
    sdfg.add_array("A", [10], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.arrays["A"].optional = False

    with set_temporary("compiler", "cuda", "backend", value="cuda"):
        code = generate_bindings_code(sdfg, gpu_backend="cuda")
    assert "int __dace_gpu_last_error(" in code
    assert code.count("check_gpu_error();") >= 1, "the record is never consulted after a program call"
    assert "cudaGetErrorString" in code
    assert 'def_prop_rw("gpu_error_check"' in code


def test_nanobind_interface_gpu_error_record_absent_on_cpu():
    """A CPU-only module must not reference the GPU error record: the symbol
    only exists when a GPU target emitted its init/exit pair, so an undue
    declaration would be a link error. The ``gpu_error_check`` toggle is
    uniformly present (inert without GPU code)."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    sdfg = dace.SDFG("cpu_no_gpu_error_probe")
    sdfg.add_array("A", [10], dace.float64)
    code = generate_bindings_code(sdfg)
    assert "__dace_gpu_last_error" not in code
    assert "GetErrorString" not in code
    assert 'def_prop_rw("gpu_error_check"' in code


def test_nanobind_interface_gpu_error_check_toggle(nanobind_interface):
    """E2E (CPU): the wrapper's ``gpu_error_check`` is backed by the compiled
    handle, so the compiled code - not Python - honors the toggle."""

    @dace.program
    def gpu_check_toggle_probe(A: dace.float64[10]):
        A += 1.0

    sdfg = gpu_check_toggle_probe.to_sdfg()
    csdfg = sdfg.compile()
    assert csdfg.gpu_error_check is True
    assert csdfg._handle.gpu_error_check is True
    csdfg.gpu_error_check = False
    assert csdfg._handle.gpu_error_check is False
    a = np.ones(10)
    csdfg(A=a)
    assert np.allclose(a, 2.0)


def test_nanobind_interface_return_allocation_module_choice():
    """The in-binding allocation imports CuPy only for GPU_Global returns and
    NumPy for host returns - a CPU-only module must never touch cupy (its
    absence then surfaces naturally as an import error at call time)."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    cpu = dace.SDFG("ret_alloc_cpu_probe")
    cpu.add_array("__return", [10], dace.float64)
    cpu_code = generate_bindings_code(cpu)
    assert 'nb::module_::import_("numpy")' in cpu_code
    assert '"cupy"' not in cpu_code

    gpu = dace.SDFG("ret_alloc_gpu_probe")
    gpu.add_array("__return", [10], dace.float64, storage=dace.StorageType.GPU_Global)
    gpu.arrays["__return"].optional = False
    with set_temporary("compiler", "cuda", "backend", value="cuda"):
        gpu_code = generate_bindings_code(gpu)
    assert 'nb::module_::import_("cupy")' in gpu_code


@pytest.mark.gpu
def test_nanobind_interface_gpu_return_values(nanobind_interface):
    """E2E: a GPU program's return value comes back as a CuPy array."""
    cp = pytest.importorskip("cupy")

    @dace.program
    def gpu_ret_nanobind(A: dace.float64[10] @ dace.StorageType.GPU_Global):
        return A + 1.0

    sdfg = gpu_ret_nanobind.to_sdfg()
    sdfg.apply_gpu_transformations()
    csdfg = sdfg.compile()

    a = cp.random.rand(10)
    result = csdfg(A=a)
    assert isinstance(result, cp.ndarray)
    assert np.allclose(cp.asnumpy(result), cp.asnumpy(a) + 1.0)


@pytest.mark.gpu
def test_nanobind_interface_gpu_has_gpu_code(nanobind_interface):
    """``has_gpu_code`` is True for a GPU SDFG. The property is backed by the
    compiled handle, and only its False case is covered end-to-end (on a
    CPU-only program, in test_nanobind_interface_has_gpu_code)."""
    cp = pytest.importorskip("cupy")
    N = dace.symbol("N")

    @dace.program
    def gpu_has_code_nanobind(A: dace.float64[N] @ dace.StorageType.GPU_Global):
        A += 1.0

    sdfg = gpu_has_code_nanobind.to_sdfg()
    sdfg.apply_gpu_transformations()
    csdfg = sdfg.compile()

    assert csdfg.has_gpu_code is True
    assert csdfg._handle.has_gpu_code is True

    n = 8
    a = cp.ones(n)
    csdfg(A=a, N=np.int32(n))
    assert np.allclose(cp.asnumpy(a), 2.0)


@pytest.mark.gpu
def test_nanobind_interface_gpu_workspace(nanobind_interface):
    """External-memory workspace in DEVICE memory: a CuPy buffer's device
    pointer survives ``set_workspace``'s unconstrained ``nb::ndarray<>``
    binding (the CPU_Heap test does not cover this)."""
    cp = pytest.importorskip("cupy")
    N = dace.symbol("N")

    @dace.program
    def extmem_gpu_nanobind(a: dace.float64[N] @ dace.StorageType.GPU_Global):
        workspace = dace.ndarray(
            [N], dace.float64, storage=dace.StorageType.GPU_Global, lifetime=dace.AllocationLifetime.External
        )
        workspace[:] = a
        workspace += 1
        a[:] = workspace

    sdfg = extmem_gpu_nanobind.to_sdfg()
    sdfg.apply_gpu_transformations()
    csdfg = sdfg.compile()

    n = 20
    a = cp.random.rand(n)
    csdfg.initialize(a, N=np.int32(n))
    sizes = csdfg.get_workspace_sizes(N=np.int32(n))
    assert sizes == {dace.StorageType.GPU_Global: n * 8}

    wsp = cp.zeros(n, dtype=cp.float64)
    csdfg.set_workspace(dace.StorageType.GPU_Global, wsp, a=a, N=np.int32(n))

    ref = cp.asnumpy(a) + 1
    csdfg(a=a, N=np.int32(n))
    assert np.allclose(cp.asnumpy(a), ref)
    assert np.allclose(cp.asnumpy(wsp), ref)  # the caller's device buffer was the workspace

    # The external workspace pointer is a named field of the state struct.
    fields = csdfg.state_fields()
    assert any("workspace" in f for f in fields)


@pytest.mark.gpu
def test_nanobind_interface_gpu_error_check(monkeypatch):
    """The GPU error check lives in the compiled binding: its exception
    propagates unchanged, and the wrapper NEVER consults the process-global
    GPU runtime slot."""
    import types

    from dace.codegen import common
    from dace.codegen.nanobind_compiled_sdfg import NanobindCompiledSDFG

    sdfg = dace.SDFG("gpu_error_probe")
    sdfg.add_array("A", [10], dace.float64, storage=dace.StorageType.GPU_Global)

    calls = []

    class FakeHandle:
        has_gpu_code = True
        return_names = ()
        pending_error = None

        def __call__(self, *args, **kwargs):
            calls.append(kwargs)
            if self.pending_error is not None:
                # What the compiled check_gpu_error() throw surfaces as.
                raise RuntimeError(f'An error was detected when calling "gpu_error_probe": {self.pending_error}')

    handle = FakeHandle()
    stub_module = types.SimpleNamespace(make_compiled_sdfg=lambda: handle, __file__="<stub>")
    csdfg = NanobindCompiledSDFG(sdfg, stub_module, ["A"])

    # The wrapper must never reach for the process-global slot on any path.
    def forbidden_runtime():
        raise AssertionError("the wrapper consulted the process-global GPU runtime slot")

    monkeypatch.setattr(common, "get_gpu_runtime", forbidden_runtime)

    # No recorded error: the call goes through, without touching the runtime.
    csdfg(A=object())
    assert len(calls) == 1

    # A recorded error raises from the binding and propagates unchanged.
    handle.pending_error = "illegal memory access"
    with pytest.raises(RuntimeError, match="illegal memory access"):
        csdfg(A=object())


def test_nanobind_interface_gpu_error_check_disabled():
    """The gpu_error_check toggle (replacing ctypes' fast_call(do_gpu_check))
    is honored by the compiled binding, so the wrapper's only job is to keep
    the handle's property in sync: the constructor argument and the property
    setter must both write through."""
    import types

    from dace.codegen.nanobind_compiled_sdfg import NanobindCompiledSDFG

    sdfg = dace.SDFG("gpu_error_disable_probe")
    sdfg.add_array("A", [10], dace.float64, storage=dace.StorageType.GPU_Global)

    class FakeHandle:
        has_gpu_code = True
        return_names = ()
        gpu_error_check = None  # written by the wrapper

        def __call__(self, *args, **kwargs):
            pass

    handle = FakeHandle()
    stub_module = types.SimpleNamespace(make_compiled_sdfg=lambda: handle, __file__="<stub>")

    # Default (constructor arg True) reaches the handle.
    csdfg = NanobindCompiledSDFG(sdfg, stub_module, ["A"])
    assert handle.gpu_error_check is True
    assert csdfg.gpu_error_check is True

    # The property writes through and reads back from the handle.
    csdfg.gpu_error_check = False
    assert handle.gpu_error_check is False
    assert csdfg.gpu_error_check is False

    # The constructor argument reaches the handle too.
    handle2 = FakeHandle()
    stub_module2 = types.SimpleNamespace(make_compiled_sdfg=lambda: handle2, __file__="<stub>")
    csdfg2 = NanobindCompiledSDFG(sdfg, stub_module2, ["A"], gpu_error_check=False)
    assert handle2.gpu_error_check is False
    assert csdfg2.gpu_error_check is False


def test_nanobind_interface_finalize_exit_code_binding():
    """The generated finalize() hands the __dace_exit code back to Python
    instead of throwing - only the wrapper can translate GPU error codes
    (it needs the Python-side GPU runtime)."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    sdfg = dace.SDFG("finalize_code_probe")
    sdfg.add_array("A", [10], dace.float64)

    code = generate_bindings_code(sdfg)
    assert "int finalize()" in code
    assert "An error was detected after running" not in code


def test_nanobind_interface_finalize_error_translation(monkeypatch):
    """A nonzero __dace_exit code raises from the wrapper's finalize(); with
    GPU code the numeric code is translated through the GPU runtime and the
    syncdebug hint is appended (ctypes parity: CompiledSDFG.finalize /
    _get_error_text)."""
    import types

    from dace.codegen import common
    from dace.codegen.nanobind_compiled_sdfg import NanobindCompiledSDFG

    class FakeHandle:
        has_gpu_code = False
        return_names = ()
        is_single_value_ret = False
        exit_code = 0

        def finalize(self):
            return self.exit_code

    def make_wrapper(handle):
        stub_module = types.SimpleNamespace(make_compiled_sdfg=lambda: handle, __file__="<stub>")
        return NanobindCompiledSDFG(dace.SDFG("finalize_error_probe"), stub_module, [])

    # Exit code 0: nothing raises.
    make_wrapper(FakeHandle()).finalize()

    # CPU-only: the raw code is reported as-is (no GPU runtime involved).
    handle = FakeHandle()
    handle.exit_code = 1
    with pytest.raises(RuntimeError, match='An error was detected after running "finalize_error_probe": 1'):
        make_wrapper(handle).finalize()

    # GPU code: the code goes through the runtime's get_error_string.
    class GpuHandle(FakeHandle):
        has_gpu_code = True

    class FakeRuntime:
        def get_error_string(self, code):
            assert code == 700
            return "an illegal memory access was encountered"

    monkeypatch.setattr(common, "get_gpu_runtime", lambda: FakeRuntime())
    handle = GpuHandle()
    handle.exit_code = 700
    with pytest.raises(RuntimeError, match="an illegal memory access was encountered. Consider"):
        make_wrapper(handle).finalize()


def test_nanobind_interface_float16_array_binding():
    """A float16 array binds as nb::ndarray<dace::float16> through the shared
    dtype_traits specialization in the runtime helpers header."""
    import os

    from dace.codegen.nanobind_bindings import generate_bindings_code

    sdfg = dace.SDFG("float16_array_probe")
    sdfg.add_array("A", [10], dace.float16)

    code = generate_bindings_code(sdfg)
    assert "nb::ndarray<dace::float16" in code
    assert "dtype_traits" not in code  # static content lives in the header

    helpers_path = os.path.join(os.path.dirname(dace.__file__), "runtime", "include", "dace", "nanobind_helpers.h")
    with open(helpers_path) as fp:
        helpers = fp.read()
    assert "struct dtype_traits<dace::float16>" in helpers
    assert "dlpack::dtype_code::Float" in helpers


def test_nanobind_interface_float16_scalar_still_rejected():
    """A float16 *scalar* argument stays unsupported (it would need a value
    type-caster, not an ndarray dtype trait) and points at the ctypes interface."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    sdfg = dace.SDFG("float16_scalar_probe")
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_scalar("s", dace.float16)

    with pytest.raises(NotImplementedError, match="float16"):
        generate_bindings_code(sdfg)


@pytest.mark.skipif(sys.platform == "win32", reason="half compile probe uses g++")
def test_nanobind_interface_float16_end_to_end(nanobind_interface):
    """E2E: a float16[N] in / float16[N] out program round-trips through the
    real compiled nanobind module, and a passed float16 array is by-reference."""
    N = dace.symbol("N")

    @dace.program
    def add_half_nanobind(A: dace.float16[N], B: dace.float16[N]):
        B[:] = A + dace.float16(1.0)

    csdfg = add_half_nanobind.to_sdfg().compile()
    assert isinstance(csdfg, dace.codegen.nanobind_compiled_sdfg.NanobindCompiledSDFG)

    n = 16
    a = (np.arange(n) * 0.5).astype(np.float16)
    b = np.zeros(n, dtype=np.float16)
    csdfg(A=a, B=b, N=np.int32(n))
    assert b.dtype == np.float16
    assert np.allclose(b.astype(np.float32), a.astype(np.float32) + 1.0)


def test_nanobind_interface_float16_return_value(nanobind_interface):
    """E2E: a float16 return array comes back as a numpy float16 array."""
    N = dace.symbol("N")

    @dace.program
    def add_one_half_nanobind(A: dace.float16[N]):
        return A + dace.float16(1.0)

    csdfg = add_one_half_nanobind.to_sdfg().compile()
    n = 12
    a = (np.arange(n) * 0.25).astype(np.float16)
    result = csdfg(A=a, N=np.int32(n))
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float16
    assert np.allclose(result.astype(np.float32), a.astype(np.float32) + 1.0)


def test_nanobind_interface_scalar_widening_cast(nanobind_interface):
    """Safe widening scalar casts (int -> double, exact-width numpy scalars) are accepted."""

    @dace.program
    def widen_prog(a: dace.float64):
        return a + 1.0

    csdfg = widen_prog.to_sdfg().compile()
    result = csdfg(2)  # Python int -> double (widening), accepted
    assert np.isclose(result[0], 3.0)
    result = csdfg(np.float64(2.0))  # exact-width numpy scalar, accepted
    assert np.isclose(result[0], 3.0)


def _structure_reject_probe(name: str, container: bool = False):
    """A minimal SDFG whose argument ``A`` is a Structure (or a ContainerArray of one)."""
    csr = dace.data.Structure(dict(data=dace.float32[4]), name="OnlyData")
    sdfg = dace.SDFG(name)
    sdfg.add_datadesc("A", csr[4] if container else csr)
    return sdfg


def test_nanobind_interface_structure_rejected():
    """Structure arguments are outside the nanobind interface's scope: refused at
    codegen with a ctypes-pointing error."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    with pytest.raises(NotImplementedError, match="ctypes"):
        generate_bindings_code(_structure_reject_probe("structure_reject_probe"))


def test_nanobind_interface_container_array_rejected():
    """ContainerArray arguments are outside the nanobind interface's scope."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    with pytest.raises(NotImplementedError, match="ctypes"):
        generate_bindings_code(_structure_reject_probe("container_reject_probe", container=True))


def test_nanobind_interface_record_array_rejected():
    """Record-dtype (dtypes.struct element) arrays are outside the nanobind
    interface's scope, as inputs and as returns."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    pair = dace.struct("pair", idx=dace.int32, val=dace.float64)

    sdfg = dace.SDFG("record_array_reject_probe")
    sdfg.add_array("p", [4], pair)
    with pytest.raises(NotImplementedError, match="ctypes"):
        generate_bindings_code(sdfg)

    sdfg = dace.SDFG("record_return_reject_probe")
    sdfg.add_array("__return", [4], pair)
    with pytest.raises(NotImplementedError, match="ctypes"):
        generate_bindings_code(sdfg)


def test_nanobind_interface_callback_rejected():
    """Callback arguments are outside the nanobind interface's scope (their
    marshalling needs the ctypes trampoline machinery)."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    sdfg = dace.SDFG("callback_reject_probe")
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_symbol("cb", dace.callback(dace.float64, dace.float64))
    state = sdfg.add_state()
    t = state.add_tasklet("t", {}, {"o"}, "o = cb(1.0)")
    state.add_edge(t, "o", state.add_write("A"), None, dace.Memlet("A[0]"))

    with pytest.raises(NotImplementedError, match="ctypes"):
        generate_bindings_code(sdfg)


def test_nanobind_interface_lowp_rejected():
    """bfloat16/float8 (ml_dtypes-backed) data is outside the nanobind
    interface's scope in every form: scalars, arrays and returns."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    for name, add in (
        ("lowp_scalar_reject_probe", lambda s: s.add_scalar("x", dace.bfloat16)),
        ("lowp_array_reject_probe", lambda s: s.add_array("A", [4], dace.bfloat16)),
        ("lowp_fp8_reject_probe", lambda s: s.add_array("A", [4], dace.float8_e4m3fn)),
        ("lowp_return_reject_probe", lambda s: s.add_array("__return", [4], dace.bfloat16)),
    ):
        sdfg = dace.SDFG(name)
        add(sdfg)
        with pytest.raises(NotImplementedError, match="ctypes"):
            generate_bindings_code(sdfg)


def test_nanobind_interface_non_primitive_elements_rejected():
    """Opaque/pointer element and scalar types have no nb::ndarray dtype or
    caster; they are out of scope in every form (argument, return, scalar)."""
    from dace.codegen.nanobind_bindings import generate_bindings_code

    for name, add in (
        ("opaque_array_reject_probe", lambda s: s.add_array("A", [4], dace.opaque("non_trivial"))),
        ("opaque_return_reject_probe", lambda s: s.add_array("__return", [4], dace.opaque("non_trivial"))),
        ("opaque_scalar_reject_probe", lambda s: s.add_scalar("x", dace.opaque("non_trivial"))),
        ("pointer_array_reject_probe", lambda s: s.add_array("A", [4], dace.pointer(dace.float64))),
        ("pointer_scalar_reject_probe", lambda s: s.add_scalar("x", dace.pointer(dace.float64))),
    ):
        sdfg = dace.SDFG(name)
        add(sdfg)
        with pytest.raises(NotImplementedError, match="ctypes"):
            generate_bindings_code(sdfg)


def test_nanobind_interface_unsupported_reason_predicate():
    """`unsupported_reason` is the codegen refusals' predicate: None for a
    supported SDFG, the refusal reason for an out-of-scope one."""
    from dace.codegen.nanobind_bindings import unsupported_reason

    supported = dace.SDFG("predicate_supported_probe")
    supported.add_array("A", [4], dace.float64)
    supported.add_scalar("x", dace.float64)
    supported.add_array("__return", [4], dace.float64)
    assert unsupported_reason(supported) is None

    assert "Structure" in unsupported_reason(_structure_reject_probe("predicate_structure_probe"))

    lowp = dace.SDFG("predicate_lowp_probe")
    lowp.add_array("A", [4], dace.bfloat16)
    assert unsupported_reason(lowp) is not None

    opaque = dace.SDFG("predicate_opaque_probe")
    opaque.add_array("A", [4], dace.opaque("non_trivial"))
    assert "non-primitive" in unsupported_reason(opaque)


def _many_bool_arguments_sdfg(name: str, n: int) -> dace.SDFG:
    """An SDFG with ``n`` arrays ``A<i>`` and ``n`` bool scalars ``b<i>``, interleaved in the
    binding order; every ``A<i>[0]`` is incremented iff ``b<i>`` is set."""
    sdfg = dace.SDFG(name)
    state = sdfg.add_state()
    for i in range(n):
        sdfg.add_array(f"A{i}", [2], dace.float64)
        sdfg.add_scalar(f"b{i}", dace.bool_)
        t = state.add_tasklet(f"t{i}", {"a", "c"}, {"o"}, "o = (a + 1) if c else a")
        state.add_edge(state.add_read(f"A{i}"), None, t, "a", dace.Memlet(f"A{i}[0]"))
        state.add_edge(state.add_read(f"b{i}"), None, t, "c", dace.Memlet(f"b{i}[0]"))
        state.add_edge(t, "o", state.add_write(f"A{i}"), None, dace.Memlet(f"A{i}[0]"))
    sdfg.arg_names = [f"{x}{i}" for i in range(n) for x in ("A", "b")]
    return sdfg


def test_nanobind_interface_struct_parameters_by_reference():
    """The struct-typed scalar parameters (``dace_bool`` and the ``std::optional`` of an omittable
    symbol) are taken by ``const &``, in ``call()`` and in ``initialize()``: by value they crash
    GCC's IPA-SRA pass once they sit at a parameter index of 256 or more (see the note in
    ``nanobind_bindings._argument_binding``)."""
    import re

    from dace.codegen.nanobind_bindings import generate_bindings_code

    N = dace.symbol("N")
    sdfg = dace.SDFG("struct_params_by_ref_probe")
    sdfg.add_symbol("cond", dace.bool)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_scalar("flag", dace.bool)
    state = sdfg.add_state()
    t = state.add_tasklet("t", {"a", "f"}, {"o"}, "o = a + f + cond + N")
    state.add_edge(state.add_read("A"), None, t, "a", dace.Memlet("A[0]"))
    state.add_edge(state.add_read("flag"), None, t, "f", dace.Memlet("flag[0]"))
    state.add_edge(t, "o", state.add_write("A"), None, dace.Memlet("A[0]"))
    sdfg.arg_names = ["A", "flag", "cond"]

    code = generate_bindings_code(sdfg)
    assert "const dace::nanobind_detail::dace_bool &flag" in code
    assert "const dace::nanobind_detail::dace_bool &cond" in code
    assert "const std::optional<int> &N__opt" in code
    for method in ("nb::object call(", "void initialize("):
        assert method in code, method
        signature = code.split(method)[1].split(") {")[0]
        # Every struct-typed parameter carries `const` and `&`, none is taken by value.
        by_value = re.findall(r"(?<!const )(?:dace::nanobind_detail::dace_bool|std::optional<[\w ]+>) \w+", signature)
        assert not by_value, (method, by_value)


def test_nanobind_interface_many_struct_parameters_compile():
    """Regression: with 256 or more parameters, a ``dace_bool`` taken by value crashed GCC 13 (the
    CI compiler) with an internal compiler error in the IPA-SRA pass, and GCC 16.2 silently
    passed ``false`` for the bools beyond index 255. 280 arguments put many of them beyond that
    index, the check of the results catches the miscompilation."""
    from dace.codegen.nanobind_compiled_sdfg import NanobindCompiledSDFG

    n = 140
    sdfg = _many_bool_arguments_sdfg("many_struct_parameters", n)
    with set_temporary("compiler", "interface", value="nanobind"):
        csdfg = sdfg.compile()
    assert isinstance(csdfg, NanobindCompiledSDFG)
    arrays = [np.zeros(2) for _ in range(n)]
    kwargs = {f"A{i}": a for i, a in enumerate(arrays)}
    kwargs.update({f"b{i}": (i % 2 == 0) for i in range(n)})
    csdfg(**kwargs)
    assert all(a[0] == (1.0 if i % 2 == 0 else 0.0) for i, a in enumerate(arrays))


def test_nanobind_interface_too_many_arguments_rejected():
    """Beyond ``_MAX_BOUND_ARGUMENTS`` the signature of the binding exceeds the ``constexpr``
    evaluation depth of the compiler: ``auto`` selects ctypes and explicit nanobind is refused."""
    from dace.codegen import nanobind_bindings
    from dace.codegen.compiler import resolve_compiler_interface
    from dace.codegen.ctypes_compiled_sdfg import CtypesInterfaceSpec

    limit = nanobind_bindings._MAX_BOUND_ARGUMENTS
    at_limit = dace.SDFG("arguments_at_limit_probe")
    for i in range(limit):
        at_limit.add_array(f"A{i}", [2], dace.float64)
    assert nanobind_bindings.unsupported_reason(at_limit) is None

    above_limit = dace.SDFG("arguments_above_limit_probe")
    for i in range(limit + 1):
        above_limit.add_array(f"A{i}", [2], dace.float64)
    assert f"{limit + 1} arguments" in nanobind_bindings.unsupported_reason(above_limit)
    with pytest.raises(NotImplementedError, match="ctypes"):
        nanobind_bindings.generate_bindings_code(above_limit)
    with set_temporary("compiler", "interface", value="auto"):
        assert isinstance(resolve_compiler_interface(above_limit), CtypesInterfaceSpec)


def test_nanobind_interface_array_like_wrapper_arguments(nanobind_interface):
    """The wrapper repairs a failed dispatch once by swapping array-like
    wrappers (NDSL Quantity, GT4Py storages) for zero-copy views, preserving
    by-reference semantics; the fast path stays a pure passthrough for native
    types."""

    @dace.program
    def tester(A: dace.float64[10]):
        A += 1.0

    class ArrayLike:
        def __init__(self, arr):
            self._arr = arr

        @property
        def __array_interface__(self):
            return self._arr.__array_interface__

    csdfg = tester.to_sdfg().compile()
    base = np.zeros(10)
    csdfg(A=ArrayLike(base))
    # Written by reference through the wrapper's zero-copy view.
    assert np.allclose(base, 1.0)
    # A genuinely wrong argument still raises the ORIGINAL dispatch error.
    with pytest.raises(TypeError):
        csdfg(A="definitely not an array")


def test_nanobind_interface_array_like_copying_wrapper_rejected():
    """Only objects offering the NumPy array interface are unwrapped (zero-copy). An object that
    ``dtypes.is_array()`` accepts through ``data_ptr()`` but whose ``__array__()`` hands out a
    copy must keep raising the original dispatch error: converting it with ``np.asarray()`` made
    the call succeed while the SDFG wrote into the copy, silently losing the output."""

    @dace.program
    def copying_wrapper_tester(A: dace.float64[4]):
        A += 1.0

    class CopyingWrapper:
        def __init__(self):
            self.buf = np.zeros(4)
            self.shape = self.buf.shape

        def data_ptr(self):
            return self.buf.ctypes.data

        def __array__(self, dtype=None, copy=None):
            return self.buf.copy()

    from dace import dtypes

    with set_temporary("compiler", "interface", value="nanobind"):
        csdfg = copying_wrapper_tester.to_sdfg().compile()
    wrapper = CopyingWrapper()
    assert dtypes.is_array(wrapper) and not hasattr(wrapper, "__array_interface__")
    # The original error, describing the caller's object and not a converted array.
    with pytest.raises(TypeError, match="CopyingWrapper"):
        csdfg(A=wrapper)
    assert np.all(wrapper.buf == 0.0)


def test_nanobind_interface_positional_arguments_map_to_arg_names(nanobind_interface):
    """Positional arguments bind by ``arg_names`` (ctypes parity), never by
    the binding's parameter order: extras are dropped with a warning, a
    pos+kw duplicate is an error. A raw passthrough let an extra positional
    fall onto the next binding slot and silently replace a keyword."""
    sdfg = dace.SDFG("positional_map_prog")
    sdfg.add_array("x", [10], dace.float64)
    sdfg.add_array("g", [10], dace.float64)
    state = sdfg.add_state()
    t = state.add_tasklet("t", {"xin"}, {"gout"}, "gout = xin + 1.0")
    state.add_edge(state.add_read("x"), None, t, "xin", dace.Memlet("x[0]"))
    state.add_edge(t, "gout", state.add_write("g"), None, dace.Memlet("g[0]"))
    sdfg.arg_names = ["x"]

    csdfg = sdfg.compile()
    x = np.zeros(10)
    g = np.zeros(10)
    junk = np.zeros(10)
    with pytest.warns(UserWarning, match="positional"):
        csdfg(x, junk, g=g)
    assert g[0] == 1.0
    with pytest.raises(TypeError, match="both positionally and as"):
        csdfg(x, x=x)


def test_nanobind_interface_return_shape_symbol_not_in_arglist(nanobind_interface):
    """A symbol appearing only in a return descriptor's shape is absent from
    ``arglist()`` but must bind as a parameter - and must NOT be forwarded to
    the extern "C" program call, whose signature does not take it."""
    sym = dace.symbol("RETSYM", dace.int64)
    sdfg = dace.SDFG("ret_only_symbol_prog")
    sdfg.add_symbol("RETSYM", dace.int64)
    sdfg.add_array("__return", [sym], dace.float64)
    state = sdfg.add_state()
    t = state.add_tasklet("t", {}, {"o"}, "o = 42.0")
    state.add_edge(t, "o", state.add_write("__return"), None, dace.Memlet("__return[0]"))

    # The premise that makes this a hazard: the symbol is NOT in the arglist.
    assert "RETSYM" not in sdfg.arglist()

    csdfg = sdfg.compile()
    out = csdfg(RETSYM=5)
    assert out.shape == (5,)
    assert out[0] == 42.0
    # With no inference source, omitting the symbol is a clear error.
    with pytest.raises(Exception, match="missing argument 'RETSYM'"):
        csdfg()


def test_nanobind_interface_symbolic_power_return_shape(nanobind_interface):
    """A power in a return shape (``N**2``) unparses to ``dace::math::ipow``
    in the bindings' allocation and validation expressions; the umbrella
    header must provide dace/math.h or the module does not compile."""
    N = dace.symbol("N", dace.int64)
    sdfg = dace.SDFG("ipow_return_shape_prog")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("__return", [N**2], dace.float64)
    state = sdfg.add_state()
    t = state.add_tasklet("t", {"a_in"}, {"o"}, "o = a_in + 1.0")
    state.add_edge(state.add_read("A"), None, t, "a_in", dace.Memlet("A[0]"))
    state.add_edge(t, "o", state.add_write("__return"), None, dace.Memlet("__return[0]"))

    csdfg = sdfg.compile()
    out = csdfg(A=np.full(3, 41.0), N=3)
    assert out.shape == (9,)
    assert out[0] == 42.0


if __name__ == "__main__":
    # test_axpy_nanobind_interface()  # require pytest fixture
    # test_nanobind_interface_wrong_dtype_raises()  # require pytest fixture
    # test_nanobind_interface_same_name_recompile()  # require pytest fixture
    # test_nanobind_interface_return_value()  # require pytest fixture
    # test_nanobind_interface_positional_and_extra_kwargs()  # require pytest fixture
    # test_nanobind_interface_has_gpu_code()  # require pytest fixture
    # test_nanobind_interface_state_pointer()  # require pytest fixture
    # test_nanobind_interface_string_argument()  # require pytest fixture
    # test_nanobind_interface_optional_array()  # require pytest fixture
    test_nanobind_interface_nullable_args_enable_none()
    # test_nanobind_interface_load_reuses_same_artifact()  # require pytest fixture
    # test_nanobind_interface_load_distinct_artifact_coexists()  # require pytest fixture
    # test_nanobind_interface_safe_call()  # require pytest fixture
    # test_nanobind_interface_safe_call_kwargs()  # require pytest fixture
    # test_nanobind_interface_safe_call_return_rejected()  # require pytest fixture
    # test_nanobind_interface_complex_array()  # require pytest fixture
    # test_nanobind_interface_vector_array()  # require pytest fixture
    test_nanobind_interface_vector_uses_base_scalar()
    # test_nanobind_interface_filename()  # require pytest fixture
    # test_nanobind_interface_single_element_tuple_return()  # require pytest fixture
    test_nanobind_interface_non_array_return_rejected()
    # test_nanobind_interface_many_return_values()  # require pytest fixture
    # test_nanobind_interface_scalar_widening_cast()  # require pytest fixture
    test_nanobind_interface_get_state_struct_parity()
    test_nanobind_interface_reuse_refused_after_foreign_rebuild()
    test_nanobind_interface_pyobject_array_and_return_binding()
    test_nanobind_interface_pyobject_scalar_binding()
    test_nanobind_interface_workspace_guard_only_with_external_memory()
    test_nanobind_interface_handle_metadata_binding()
    test_nanobind_interface_symbol_inference_binding()
    test_nanobind_interface_symbol_inference_unsimplified_binding()
    test_nanobind_interface_symbol_inference_stride_binding()
    test_nanobind_interface_arg_names_symbol_not_inferred()
    test_nanobind_interface_bool_scalar_binds_via_caster()
    test_nanobind_interface_must_pass_symbols_extracted_first()
    test_nanobind_interface_load_magic_collision_detected()
    test_nanobind_interface_load_unverifiable_module_rejected()
    test_nanobind_interface_type_namespace_carries_content_hash()
    test_nanobind_interface_includes_umbrella_header()
    test_nanobind_interface_gpu_array_binding()
    test_nanobind_interface_gpu_return_binding()
    test_nanobind_interface_gpu_error_record_binding()
    test_nanobind_interface_gpu_error_record_absent_on_cpu()
    test_nanobind_interface_return_allocation_module_choice()
    test_nanobind_interface_gpu_error_check_disabled()
    test_nanobind_interface_finalize_exit_code_binding()
    test_nanobind_interface_float16_array_binding()
    test_nanobind_interface_float16_scalar_still_rejected()
    test_nanobind_interface_structure_rejected()
    test_nanobind_interface_container_array_rejected()
    test_nanobind_interface_record_array_rejected()
    test_nanobind_interface_callback_rejected()
    test_nanobind_interface_lowp_rejected()
    test_nanobind_interface_non_primitive_elements_rejected()
    test_nanobind_interface_unsupported_reason_predicate()
    test_nanobind_interface_struct_parameters_by_reference()
    test_nanobind_interface_many_struct_parameters_compile()
    test_nanobind_interface_too_many_arguments_rejected()
    test_nanobind_interface_array_like_copying_wrapper_rejected()
