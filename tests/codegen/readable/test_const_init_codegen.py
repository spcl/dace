# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Literal-only data of the readable CPU generator is a ``constexpr`` initializer with no runtime initialization;
single-use scalars become ``const`` definitions in the scope of their readers."""

import re

import numpy as np

import dace
from dace import data as dt
from tests.codegen.readable.common import (
    EXPERIMENTAL,
    LEGACY,
    assert_bit_exact,
    generated_code,
    run_variant,
    use_implementation,
)


def gen(sdfg_factory, name):
    sdfg = sdfg_factory(name)
    with use_implementation(EXPERIMENTAL):
        return sdfg, generated_code(sdfg)


def array_const_sdfg(name, shape, values, read=True):
    """Element-wise constant init of a transient, then B = A + arr."""
    sdfg = dace.SDFG(name)
    n = int(np.prod(shape))
    sdfg.add_array("A", [n], dace.float64)
    sdfg.add_array("B", [n], dace.float64)
    sdfg.add_transient("arr", [n], dace.float64)
    s1 = sdfg.add_state("init")
    acc = s1.add_access("arr")
    for i, v in values.items():
        t = s1.add_tasklet("set_%d" % i, {}, {"o"}, "o = %s" % v)
        s1.add_edge(t, "o", acc, None, dace.Memlet("arr[%d]" % i))
    s2 = sdfg.add_state_after(s1, "compute")
    ra, rr, wb = s2.add_access("A"), s2.add_access("arr"), s2.add_access("B")
    me, mx = s2.add_map("m", dict(i="0:%d" % n))
    t2 = s2.add_tasklet("add", {"a", "r"}, {"o"}, "o = a + r")
    s2.add_memlet_path(ra, me, t2, dst_conn="a", memlet=dace.Memlet("A[i]"))
    s2.add_memlet_path(rr, me, t2, dst_conn="r", memlet=dace.Memlet("arr[i]"))
    s2.add_memlet_path(t2, mx, wb, src_conn="o", memlet=dace.Memlet("B[i]"))
    sdfg.validate()
    return sdfg


def no_redundant_init(code, name):
    token = re.compile(r"\b%s\b" % re.escape(name))
    for line in code.splitlines():
        if token.search(line):
            assert "new" not in line or "constexpr" in line, f"runtime alloc of const {name}: {line}"
            assert "memset" not in line, f"redundant memset of const {name}: {line}"


def test_array_constexpr_partial_zerofill():
    """Only indices 1 and 2 are written: the constexpr zero-fills the others."""
    sdfg, code = gen(lambda name: array_const_sdfg(name, (4,), {1: "5.0", 2: "6.0"}), "ap_exp")
    lines = [l for l in code.splitlines() if "constexpr" in l and "arr[" in l and "= {" in l]
    assert lines, "partial-init array not constexpr"
    no_redundant_init(code, "arr")
    base = dict(A=np.zeros(4), B=np.zeros(4))
    build = lambda name: array_const_sdfg(name, (4,), {1: "5.0", 2: "6.0"})
    experimental = run_variant(build, "ap_exp_run", EXPERIMENTAL, base)["B"]
    legacy = run_variant(build, "ap_leg_run", LEGACY, base)["B"]
    assert np.array_equal(experimental, [0.0, 5.0, 6.0, 0.0])
    assert np.array_equal(legacy[[1, 2]], experimental[[1, 2]])


def map_filled_table_sdfg(name):
    """``tbl[i] = 2.0`` filled by a map, then B = A + tbl."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    sdfg.add_transient("tbl", [4], dace.float64)
    init = sdfg.add_state("init")
    init.add_mapped_tasklet("fill", dict(i="0:4"), {}, "o = 2.0", dict(o=dace.Memlet("tbl[i]")), external_edges=True)
    compute = sdfg.add_state_after(init, "compute")
    compute.add_mapped_tasklet(
        "add",
        dict(i="0:4"),
        dict(a=dace.Memlet("A[i]"), t=dace.Memlet("tbl[i]")),
        "o = a + t",
        dict(o=dace.Memlet("B[i]")),
        external_edges=True,
    )
    return sdfg


def test_map_filled_table_is_constexpr():
    """A map-filled constant table is a ``constexpr`` initializer with no runtime allocation."""
    sdfg, code = gen(map_filled_table_sdfg, "cinit_code")
    assert any("constexpr" in l and "tbl[" in l and "= {" in l for l in code.splitlines()), code
    assert not any("tbl = new" in l for l in code.splitlines()), code
    assert dace.Config.get("compiler", "cpu", "implementation") == LEGACY
    A = np.arange(4, dtype=np.float64)
    experimental = run_variant(map_filled_table_sdfg, "cinit_run", EXPERIMENTAL, dict(A=A, B=np.zeros(4)))
    assert np.array_equal(experimental["B"], A + 2.0)


def scalar_constant_subscript_sdfg(name):
    """``out[i] = C[0]`` on a 0-d SDFG constant, emitted as a bare ``constexpr double C``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("out", [4], dace.float64)
    sdfg.add_constant("C", np.float64(3.0), dt.Scalar(dace.float64))
    st = sdfg.add_state("main")
    me, mx = st.add_map("m", dict(i="0:4"))
    t = st.add_tasklet("r", {}, {"o"}, "o = C[0]", language=dace.Language.Python)
    oacc = st.add_access("out")
    st.add_edge(me, None, t, None, dace.Memlet())
    st.add_memlet_path(t, mx, oacc, src_conn="o", memlet=dace.Memlet("out[i]"))
    sdfg.validate()
    return sdfg


def test_scalar_constant_subscript_lowered_to_bare_name():
    code = gen(scalar_constant_subscript_sdfg, "sc_exp")[1]
    assert "C[" not in code and "= C;" in code


def const_chain_sdfg(name, n=4, m=3):
    """``res[j] = (((0 + X[0, j]) + X[1, j]) + ...)`` through scope-local partial sums ``p<i>``.

    The seed ``p0`` becomes an SDFG constant, which keeps the ``a`` connector of ``acc0`` and its ``{ }`` block.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("X", [n, m], dace.float64)
    sdfg.add_array("res", [m], dace.float64)
    for i in list(range(1, n)) + [0]:
        sdfg.add_scalar(
            "p%d" % i,
            dace.float64,
            transient=True,
            storage=dace.StorageType.Register,
            lifetime=dace.AllocationLifetime.Scope,
        )
    st = sdfg.add_state("main")
    me, mx = st.add_map("outer", dict(j="0:%d" % m))
    rx = st.add_read("X")
    partials = {i: st.add_access("p%d" % i) for i in range(n)}
    seed = st.add_tasklet("seed", {}, {"o"}, "o = 0.0")
    st.add_edge(me, None, seed, None, dace.Memlet())
    st.add_edge(seed, "o", partials[0], None, dace.Memlet("p0[0]"))
    for i in range(n):
        t = st.add_tasklet("acc%d" % i, {"a", "x"}, {"o"}, "o = a + x")
        st.add_edge(partials[i], None, t, "a", dace.Memlet("p%d[0]" % i))
        st.add_memlet_path(rx, me, t, dst_conn="x", memlet=dace.Memlet("X[%d, j]" % i))
        if i + 1 < n:
            st.add_edge(t, "o", partials[i + 1], None, dace.Memlet("p%d[0]" % (i + 1)))
        else:
            mx.add_in_connector("IN_res")
            mx.add_out_connector("OUT_res")
            st.add_edge(t, "o", mx, "IN_res", dace.Memlet("res[j]"))
            st.add_edge(mx, "OUT_res", st.add_write("res"), None, dace.Memlet("res[0:%d]" % m))
    sdfg.validate()
    return sdfg


def scope_end_line(lines, decl_line):
    """Index of the line that closes the C++ block ``lines[decl_line]`` was declared in."""
    depth = 0
    for index in range(decl_line + 1, len(lines)):
        depth += lines[index].count("{") - lines[index].count("}")
        if depth < 0:
            return index
    return len(lines)


def assert_declared_in_readers_scope(code, names):
    """Each of ``names`` is declared once and still in scope at its last use."""
    lines = code.splitlines()
    for name in names:
        decl = re.compile(r"^\s*(const\s+)?double\s+%s\s*(=|;)" % name)
        use = re.compile(r"\b%s\b" % name)
        decl_lines = [i for i, l in enumerate(lines) if decl.match(l)]
        assert len(decl_lines) == 1, f"{name}: expected exactly one declaration, got {decl_lines}"
        end = scope_end_line(lines, decl_lines[0])
        uses = [i for i, l in enumerate(lines) if i != decl_lines[0] and use.search(l)]
        assert uses, f"{name}: no use found -- the chain was folded away, test is vacuous"
        assert max(uses) < end, (
            f"{name} is declared at line {decl_lines[0] + 1} in a block that closes "
            f"at line {end + 1}, but is used at line {max(uses) + 1}:\n"
            + "\n".join(lines[decl_lines[0] : max(uses) + 1])
        )


def test_chain_scalars_are_const_and_in_scope_of_their_readers():
    """Single-use scalars are ``const`` definitions, declared outside the block of a producer that keeps one."""
    sdfg, code = gen(const_chain_sdfg, "const_chain_exp")
    for name in ("p2", "p3"):
        assert re.search(r"^\s*const double %s = .*;\s*(?://.*)?$" % name, code, re.MULTILINE), code
    assert "{  // acc0" in code, "acc0 no longer needs its own block; the test is vacuous"
    assert_declared_in_readers_scope(code, ["p1", "p2", "p3"])
    X = np.arange(12.0).reshape(4, 3)
    experimental = assert_bit_exact(const_chain_sdfg, "const_chain_run", dict(X=X, res=np.zeros(3)))[1]
    assert np.array_equal(experimental["res"], X.sum(axis=0))


TableN = dace.symbol("TableN")
TableK = dace.symbol("TableK")


@dace.program
def table_two_nest_levels(a: dace.float64[TableN, 3], out: dace.float64[TableN, 3]):
    tbl = np.ndarray([3], dtype=np.int32)
    tbl[0] = 2
    tbl[1] = 3
    tbl[2] = -1
    for i in dace.map[0:TableN]:
        for k in range(TableK):
            for j in dace.map[0:3]:
                for t in range(k + 1):
                    out[i, j] = out[i, j] + a[i, j] * tbl[(j + t) % 3] + t


def test_constexpr_table_passed_through_two_nested_sdfg_levels():
    """A constexpr table reaching a nested SDFG's nested SDFG whole stays a ``const T*`` parameter."""
    with use_implementation(EXPERIMENTAL):
        sdfg = table_two_nest_levels.to_sdfg(simplify=True)
        code = generated_code(sdfg)
        assert re.search(r"constexpr\s+int\s+tbl\[3\]\s*=\s*\{2, 3, -1\}", code)
        assert "int**" not in code
        a = np.random.default_rng(0).random((5, 3))
        out = np.zeros((5, 3))
        sdfg(a=a, out=out, TableN=5, TableK=4)
    tbl = np.array([2, 3, -1])
    ref = np.zeros((5, 3))
    for k in range(4):
        for j in range(3):
            for t in range(k + 1):
                ref[:, j] += a[:, j] * tbl[(j + t) % 3] + t
    assert np.allclose(out, ref)


if __name__ == "__main__":
    test_array_constexpr_partial_zerofill()
    test_map_filled_table_is_constexpr()
    test_scalar_constant_subscript_lowered_to_bare_name()
    test_chain_scalars_are_const_and_in_scope_of_their_readers()
    test_constexpr_table_passed_through_two_nested_sdfg_levels()
