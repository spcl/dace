# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Names of the index helpers of the readable generator.

A nested SDFG connector equals the parent container it is connected to except for its offset, which
keeps the index space the inside is written in (one-based Fortran arrays). Under the SAME connector name
that is another ``<name>_idx`` body, so the second one takes a fresh name.
Separately, ``_flush_generated_functions`` must emit each helper once per OUTPUT FILE (not per stream),
so an un-inlined nested-SDFG function does not re-emit an identical helper into the same host TU.
"""

import re

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from tests.codegen.readable.conftest import EXPERIMENTAL, use_implementation

N = dace.symbol("N")

#: A generated ``<name>_idx`` helper definition. The integer ctype is matched with ``\w+`` (the emitted
#: type is ``int64_t``/``int32_t``, NOT ``long long``) so the match cannot silently go vacuous. Named
#: groups expose the helper name and its ``return`` body, so a test can assert two same-named helpers
#: are byte-identical (a benign duplicate) versus different-bodied (the ODR bug the pass exists to kill).
HELPER_DEF = re.compile(
    r"static\s+DACE_HDFI\s+constexpr\s+\w+\s+(?P<name>\w+_idx(?:_\d+)?)\s*"
    r"\((?P<params>[^)]*)\)\s*\{\s*return\s+(?P<body>[^;]+);\s*\}"
)


def _helper_bodies(code):
    """name -> list of full definition strings for every ``<name>_idx`` helper in ``code``."""
    out = {}
    for m in HELPER_DEF.finditer(code):
        out.setdefault(m.group("name"), []).append(m.group(0).strip())
    return out


def _nested_sdfg(name, offset):
    """A standalone nested SDFG over ``name[N, N]`` indexed from ``offset``, reading+writing a 2x2 corner
    element-wise (so codegen registers a ``<name>_idx`` helper built from the offset)."""
    nsdfg = dace.SDFG("inner")
    nsdfg.add_array(name, [N, N], dace.float64)
    nsdfg.arrays[name].offset = list(offset)
    ns = nsdfg.add_state("n")
    an = ns.add_access(name)
    me, mx = ns.add_map("im", dict(i=f"{-offset[0]}:{-offset[0]} + 2", j=f"{-offset[1]}:{-offset[1]} + 2"))
    tk = ns.add_tasklet("t", {"x"}, {"o"}, "o = x + 1.0")
    ns.add_memlet_path(an, me, tk, dst_conn="x", memlet=dace.Memlet(f"{name}[i,j]"))
    an2 = ns.add_access(name)
    ns.add_memlet_path(tk, mx, an2, src_conn="o", memlet=dace.Memlet(f"{name}[i,j]"))
    return nsdfg


def _nested_view_sdfg(inner_offset, inner_name="A", outer_name="A", outer_start=0):
    """Parent ``outer_name[N,N]`` element-wise map, plus a no_inline nested SDFG whose connector ``inner_name``
    is the whole container, indexed from ``inner_offset``. The parent indexes from ``outer_start``. Returns the top
    SDFG."""
    sdfg = dace.SDFG("nested_view")
    sdfg.add_array(outer_name, [N, N], dace.float64)
    sdfg.arrays[outer_name].offset = [-outer_start, -outer_start]
    whole = f"{outer_start}:N + {outer_start}"

    nsdfg = _nested_sdfg(inner_name, inner_offset)

    st = sdfg.add_state("main")
    # parent element-wise access -> outer A_idx (strides N,1)
    pr, pw = st.add_access(outer_name), st.add_access(outer_name)
    pme, pmx = st.add_map("pm", dict(i=whole, j=whole))
    ptk = st.add_tasklet("pt", {"x"}, {"o"}, "o = x * 2.0")
    st.add_memlet_path(pr, pme, ptk, dst_conn="x", memlet=dace.Memlet(f"{outer_name}[i,j]"))
    st.add_memlet_path(ptk, pmx, pw, src_conn="o", memlet=dace.Memlet(f"{outer_name}[i,j]"))
    # nested SDFG bound to a 2x2 sub-block of the parent array
    ar, aw = st.add_access(outer_name), st.add_access(outer_name)
    nn = st.add_nested_sdfg(nsdfg, {inner_name}, {inner_name}, symbol_mapping={"N": N})
    nn.no_inline = True
    st.add_edge(ar, None, nn, inner_name, dace.Memlet(f"{outer_name}[{whole}, {whole}]"))
    st.add_edge(nn, inner_name, aw, None, dace.Memlet(f"{outer_name}[{whole}, {whole}]"))
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("kernel", ["trisolv", "lu", "ludcmp"])
# Reproducer: Readable codegen: fix BLAS/reduction-lowered corpus kernels (f06067736c)
def test_uninlined_kernel_no_duplicate_idx(kernel):
    """The reproduction: a real kernel with every nested SDFG forced no_inline must emit each
    ``<name>_idx`` at most once per translation unit (no ODR redefinition)."""
    import importlib.util
    import os

    base = os.path.join(os.path.dirname(__file__), "..", "..", "corpus", "polybench", "linear_algebra", "solvers")
    path = os.path.join(base, f"{kernel}.py")
    assert os.path.exists(path), "in-repo polybench corpus not present in this build"
    spec = importlib.util.spec_from_file_location(f"k_{kernel}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sdfg = getattr(mod, kernel).to_sdfg(simplify=True)
    for n, parent in sdfg.all_nodes_recursive():
        if isinstance(n, nodes.NestedSDFG):
            n.no_inline = True
    with use_implementation(EXPERIMENTAL):
        for co in sdfg.generate_code():
            if co.language != "cpp":
                continue
            counts = {}
            for m in HELPER_DEF.finditer(co.code):
                counts[m.group("name")] = counts.get(m.group("name"), 0) + 1
            # Guard against a silently-vacuous run: a regex that stopped matching (e.g. the emitted integer
            # ctype changed) would make this test pass on anything, so it must match every emitted helper.
            emitted = len(re.findall(r"\bDACE_HDFI\b", co.code))
            assert sum(counts.values()) == emitted, f"{kernel}/{co.name}: HELPER_DEF regex is stale"
            dups = {k: v for k, v in counts.items() if v > 1}
            assert not dups, f"{kernel}/{co.name}: duplicate index helpers in one TU: {dups}"


# #
# The names + per-file dedup produce collision-free emitted C++.
# #
def test_synthetic_view_emits_no_colliding_helper(require_experimental):
    """End-to-end reproduction on a synthetic SDFG: a nested ``A`` indexed from a different offset than
    the parent ``A``, forced ``no_inline``, must NOT yield two ``A_idx`` helpers (identical OR
    different-bodied). The parent keeps ``A_idx`` and the view gets its own uniquely-named helper."""
    sdfg = _nested_view_sdfg((-1, -1))
    sdfg.specialize({"N": 5})
    with use_implementation(EXPERIMENTAL):
        objs = sdfg.generate_code()
    matched = 0
    for co in objs:
        if co.language != "cpp":
            continue
        bodies = _helper_bodies(co.code)
        matched += sum(len(v) for v in bodies.values())
        for name, defs in bodies.items():
            assert len(defs) == 1, f"{co.name}: helper {name} defined {len(defs)}x in one TU: {defs}"
        assert len(set(bodies) & {"A_idx"}) <= 1
    assert matched >= 2, "expected at least the parent A_idx and the view's helper"


def test_synthetic_view_helpers_have_distinct_bodies(require_experimental):
    """The view's helper is not just uniquely named: its body reflects the view's own offset."""
    sdfg = _nested_view_sdfg((-1, -1))
    sdfg.specialize({"N": 5})
    with use_implementation(EXPERIMENTAL):
        code = "\n".join(co.code for co in sdfg.generate_code() if co.language == "cpp")
    bodies = _helper_bodies(code)
    a_helpers = {k: v[0] for k, v in bodies.items() if re.fullmatch(r"A_idx(_\d+)?", k)}
    assert len(a_helpers) == 2, f"expected parent + view helper, got {sorted(a_helpers)}"
    assert len({HELPER_DEF.fullmatch(text)["body"] for text in a_helpers.values()}) == 2, a_helpers


def test_three_nested_layouts_of_one_name_have_three_helpers():
    """``A`` with another offset at each of three nesting levels: every offset keeps its own helper."""
    middle = _nested_view_sdfg((-2, -2), outer_start=1)
    sdfg = dace.SDFG("three_levels")
    sdfg.add_array("A", [N, N], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "outer",
        dict(i="0:N", j="0:N"),
        {"x": dace.Memlet("A[i, j]")},
        "o = x * 2.0",
        {"o": dace.Memlet("A[i, j]")},
        external_edges=True,
    )
    after = sdfg.add_state_after(state)
    nested = after.add_nested_sdfg(middle, {"A"}, {"A"}, symbol_mapping={"N": N})
    nested.no_inline = True
    after.add_edge(after.add_read("A"), None, nested, "A", dace.Memlet("A[0:N, 0:N]"))
    after.add_edge(nested, "A", after.add_write("A"), None, dace.Memlet("A[0:N, 0:N]"))
    sdfg.validate()
    with use_implementation(EXPERIMENTAL):
        code = "\n".join(co.code for co in sdfg.generate_code() if co.language == "cpp")
    bodies = _helper_bodies(code)
    assert set(bodies) == {"A_idx", "A_idx_0", "A_idx_1"}, bodies
    assert len({HELPER_DEF.fullmatch(defs[0])["body"] for defs in bodies.values()}) == 3, bodies


def helper_named_container_sdfg() -> dace.SDFG:
    """``B = (A + A_idx) * 2`` through a transient ``T``, beside a ``T_size`` input: ``A_idx`` and ``T_size`` are the
    names the readable generator would give the index helper of ``A`` and the size helper of ``T``."""
    sdfg = dace.SDFG("helper_named_container")
    for name in ("A", "A_idx", "B", "T_size"):
        sdfg.add_array(name, [4, 3], dace.float64)
    sdfg.add_transient("T", [4, 3], dace.float64)
    state = sdfg.add_state("s")
    t = state.add_access("T")
    state.add_mapped_tasklet(
        "add",
        dict(i="0:4", j="0:3"),
        {"a": dace.Memlet("A[i, j]"), "b": dace.Memlet("A_idx[i, j]"), "c": dace.Memlet("T_size[i, j]")},
        "o = a + b + c",
        {"o": dace.Memlet("T[i, j]")},
        external_edges=True,
        output_nodes={"T": t},
    )
    state.add_mapped_tasklet(
        "scale",
        dict(i="0:4", j="0:3"),
        {"x": dace.Memlet("T[i, j]")},
        "o = x * 2.0",
        {"o": dace.Memlet("B[i, j]")},
        external_edges=True,
        input_nodes={"T": t},
    )
    sdfg.validate()
    return sdfg


def test_helper_is_named_apart_from_a_container():
    """A helper is a file-scope function, so a container named like it would shadow it at every call."""
    sdfg = helper_named_container_sdfg()
    with use_implementation(EXPERIMENTAL):
        code = "\n".join(co.code for co in sdfg.generate_code() if co.language == "cpp")
        helpers = set(re.findall(r"(?:constexpr|consteval)\s+\w+\s+(\w+_(?:idx|size)\w*)\s*\(", code))
        assert {"A_idx", "T_size"}.isdisjoint(helpers), helpers
        assert {"A_idx_0", "T_size_0"} <= helpers, helpers

        a, a_idx, t_size = (np.random.default_rng(seed).random((4, 3)) for seed in range(3))
        b = np.zeros((4, 3))
        sdfg(A=a, A_idx=a_idx, B=b, T_size=t_size)
    assert np.allclose(b, (a + a_idx + t_size) * 2.0)


if __name__ == "__main__":
    for k in ("trisolv", "lu", "ludcmp"):
        test_uninlined_kernel_no_duplicate_idx(k)
    test_three_nested_layouts_of_one_name_have_three_helpers()
    test_helper_is_named_apart_from_a_container()
    print("ok")
