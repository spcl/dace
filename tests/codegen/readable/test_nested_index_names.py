# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""CanonicalizeNestedIndexNames gives each data name one ``(ndim, strides, offset)`` signature, so two ``<name>_idx``
helpers never share a name; a helper is also named apart from any container."""

import re

import numpy as np

import dace
from dace.transformation.passes.canonicalize_nested_index_names import CanonicalizeNestedIndexNames
from tests.codegen.readable.common import EXPERIMENTAL, use_implementation

N = dace.symbol("N")


def nested_view_sdfg(inner_shape, inner_strides, inner_name="A"):
    """Parent ``A[N, N]`` map beside a no_inline nested SDFG with a local ``inner_name`` of other strides."""
    sdfg = dace.SDFG("nested_view")
    sdfg.add_array("A", [N, N], dace.float64)

    nsdfg = dace.SDFG("inner")
    nsdfg.add_array(inner_name, inner_shape, dace.float64, strides=inner_strides, transient=True)
    ns = nsdfg.add_state("n")
    an = ns.add_access(inner_name)
    me, mx = ns.add_map("im", dict(i="0:2", j="0:2"))
    tk = ns.add_tasklet("t", {"x"}, {"o"}, "o = x + 1.0")
    ns.add_memlet_path(an, me, tk, dst_conn="x", memlet=dace.Memlet(f"{inner_name}[i,j]"))
    an2 = ns.add_access(inner_name)
    ns.add_memlet_path(tk, mx, an2, src_conn="o", memlet=dace.Memlet(f"{inner_name}[i,j]"))

    st = sdfg.add_state("main")
    # parent element-wise access -> outer A_idx (strides N,1)
    pr, pw = st.add_access("A"), st.add_access("A")
    pme, pmx = st.add_map("pm", dict(i="0:N", j="0:N"))
    ptk = st.add_tasklet("pt", {"x"}, {"o"}, "o = x * 2.0")
    st.add_memlet_path(pr, pme, ptk, dst_conn="x", memlet=dace.Memlet("A[i,j]"))
    st.add_memlet_path(ptk, pmx, pw, src_conn="o", memlet=dace.Memlet("A[i,j]"))
    nn = st.add_nested_sdfg(nsdfg, {}, {}, symbol_mapping={"N": N})
    nn.no_inline = True
    sdfg.validate()
    return sdfg


def signatures(sdfg):
    sigs = {}
    for sub in sdfg.all_sdfgs_recursive():
        for name, desc in sub.arrays.items():
            if isinstance(desc, dace.data.Array):
                sig = (len(desc.shape), tuple(str(s) for s in desc.strides), tuple(str(o) for o in desc.offset))
                sigs.setdefault(name, set()).add(sig)
    return sigs


def test_nested_array_named_like_parent_is_renamed():
    sdfg = nested_view_sdfg([2, 2], [2, 1])
    assert len(signatures(sdfg)["A"]) == 2
    assert CanonicalizeNestedIndexNames().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert all(len(sigs) == 1 for sigs in signatures(sdfg).values())
    inner = next(sub for sub in sdfg.all_sdfgs_recursive() if sub is not sdfg)
    assert "A" in sdfg.arrays and "A" not in inner.arrays and "A_0" in inner.arrays


def test_distinct_inner_name_kept():
    """A nested connector whose name is not present in the parent is never renamed."""
    sdfg = nested_view_sdfg([2, 2], [2, 1], inner_name="_inner")
    renamed = CanonicalizeNestedIndexNames().apply_pass(sdfg, {})
    sdfg.validate()
    assert renamed is None
    sigs = signatures(sdfg)
    assert set(sigs["_inner"]) and set(sigs["A"])  # both present, no collision


def helper_named_container_sdfg() -> dace.SDFG:
    """``B = (A + A_idx) * 2`` through a transient ``T``, with inputs named ``A_idx`` and ``T_size`` like the
    helpers of ``A`` and ``T``."""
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
    """A helper gets a fresh name when a container has its default name."""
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
    test_nested_array_named_like_parent_is_renamed()
    test_distinct_inner_name_kept()
    test_helper_is_named_apart_from_a_container()
