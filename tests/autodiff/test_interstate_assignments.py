# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests preservation of interstate edge symbol assignments in autodiff via per-symbol replay tapes."""

import numpy as np
import pytest

import dace
from dace.autodiff import AutoDiffException, BackwardPassGenerator, add_backward_pass
from dace.autodiff import utils as ad_utils
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.analysis import loop_analysis

N = 5


@pytest.mark.autodiff
@pytest.mark.parametrize("declare_loop_var", [False, True])
@pytest.mark.parametrize("simplify", [False, True])
def test_interstate_assignment_in_loop(declare_loop_var, simplify):
    """Interstate assignment k = idx[i] inside a LoopRegion is replayed in reverse (repros #5a and #5b)."""
    sdfg = dace.SDFG(f"interstate_loop_{int(declare_loop_var)}_{int(simplify)}")
    if declare_loop_var:
        sdfg.add_symbol("i", dace.int32)
    sdfg.add_array("idx", [N], dace.int32)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    loop = LoopRegion("loop_i", f"i < {N}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)

    s1 = loop.add_state("assign_src", is_start_block=True)
    s2 = loop.add_state("compute")
    loop.add_edge(s1, s2, dace.InterstateEdge(assignments={"k": "idx[i]"}))

    xr = s2.add_read("x")
    yw = s2.add_write("y")
    sq = s2.add_tasklet("sq", {"a"}, {"b"}, "b = a * a")
    s2.add_edge(xr, None, sq, "a", dace.Memlet("x[k]"))
    s2.add_edge(sq, "b", yw, None, dace.Memlet("y[i]"))

    sum_s = sdfg.add_state_after(loop, "sum_state")
    sum_s.add_mapped_tasklet(
        "sum",
        dict(j=f"0:{N}"),
        dict(yi=dace.Memlet("y[j]")),
        "lo = yi",
        dict(lo=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
    )
    sdfg.validate()

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=simplify)
    sdfg.validate()

    rng = np.random.default_rng(0)
    x = rng.random(N)

    for idx_vals in ([3, 1, 4, 0, 2], [2, 2, 0, 1, 2]):
        idx = np.array(idx_vals, dtype=np.int32)
        y = np.zeros(N)
        loss = np.zeros(1)
        gradient_x = np.zeros(N)
        gradient_loss = np.ones(1)

        sdfg(idx=idx, x=x, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss)

        expected_loss = np.sum(x[idx] ** 2)
        expected_grad = np.zeros(N)
        for k_val in idx_vals:
            expected_grad[k_val] += 2.0 * x[k_val]

        assert np.allclose(loss, expected_loss)
        assert np.allclose(gradient_x, expected_grad)


@pytest.mark.autodiff
def test_interstate_symbol_reassigned_multiple_times():
    """Reassigning the same symbol on consecutive edges restores each state's exact value in reverse."""
    sdfg = dace.SDFG("interstate_reassign")
    sdfg.add_array("idx", [2], dace.int32)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [2], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    s0 = sdfg.add_state("s0", is_start_block=True)
    s1 = sdfg.add_state("s1")
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={"k": "idx[0]"}))
    sdfg.add_edge(s1, s2, dace.InterstateEdge(assignments={"k": "idx[1]"}))

    # s1: y[0] = x[k] * x[k]
    t1 = s1.add_tasklet("sq", {"a"}, {"b"}, "b = a * a")
    s1.add_edge(s1.add_read("x"), None, t1, "a", dace.Memlet("x[k]"))
    s1.add_edge(t1, "b", s1.add_write("y"), None, dace.Memlet("y[0]"))

    # s2: y[1] = 3.0 * x[k]
    t2 = s2.add_tasklet("scale", {"a"}, {"b"}, "b = 3.0 * a")
    s2.add_edge(s2.add_read("x"), None, t2, "a", dace.Memlet("x[k]"))
    s2.add_edge(t2, "b", s2.add_write("y"), None, dace.Memlet("y[1]"))

    sum_s = sdfg.add_state_after(s2, "sum_state")
    sum_s.add_mapped_tasklet(
        "sum",
        dict(j="0:2"),
        dict(yi=dace.Memlet("y[j]")),
        "lo = yi",
        dict(lo=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
    )
    sdfg.validate()

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=True)
    sdfg.validate()

    x = np.array([1.5, 2.5, 3.5, 4.5, 5.5])
    idx = np.array([1, 4], dtype=np.int32)
    y = np.zeros(2)
    loss = np.zeros(1)
    gradient_x = np.zeros(N)
    gradient_loss = np.ones(1)

    sdfg(idx=idx, x=x, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss)

    expected_grad = np.zeros(N)
    expected_grad[1] += 2.0 * x[1]
    expected_grad[4] += 3.0
    assert np.allclose(loss, x[1] ** 2 + 3.0 * x[4])
    assert np.allclose(gradient_x, expected_grad)


@pytest.mark.autodiff
def test_interstate_symbol_read_from_overwritten_array():
    """Tape replay preserves symbol values even when the source array is overwritten afterward."""
    sdfg = dace.SDFG("interstate_overwritten_idx")
    sdfg.add_array("idx", [N], dace.int32)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    loop = LoopRegion("loop_i", f"i < {N}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)

    s1 = loop.add_state("assign_src", is_start_block=True)
    s2 = loop.add_state("compute_and_clobber")
    loop.add_edge(s1, s2, dace.InterstateEdge(assignments={"k": "idx[i]"}))

    # Read x[k] and also clobber idx[i] = 0 in the same iteration.
    sq = s2.add_tasklet("sq", {"a"}, {"b"}, "b = a * a")
    s2.add_edge(s2.add_read("x"), None, sq, "a", dace.Memlet("x[k]"))
    s2.add_edge(sq, "b", s2.add_write("y"), None, dace.Memlet("y[i]"))

    clobber = s2.add_tasklet("clobber", {}, {"z"}, "z = 0")
    s2.add_edge(clobber, "z", s2.add_write("idx"), None, dace.Memlet("idx[i]"))

    sum_s = sdfg.add_state_after(loop, "sum_state")
    sum_s.add_mapped_tasklet(
        "sum",
        dict(j=f"0:{N}"),
        dict(yi=dace.Memlet("y[j]")),
        "lo = yi",
        dict(lo=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
    )
    sdfg.validate()

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=True)
    sdfg.validate()

    rng = np.random.default_rng(3)
    x = rng.random(N)
    idx_orig = np.array([4, 2, 0, 3, 1], dtype=np.int32)
    idx = idx_orig.copy()
    y = np.zeros(N)
    loss = np.zeros(1)
    gradient_x = np.zeros(N)
    gradient_loss = np.ones(1)

    sdfg(idx=idx, x=x, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss)

    assert np.all(idx == 0)
    assert np.allclose(loss, np.sum(x[idx_orig] ** 2))
    assert np.allclose(gradient_x, 2.0 * x)


@pytest.mark.autodiff
def test_interstate_conditional_flag_in_loop():
    """Branch guard symbol assigned per loop iteration is replayed accurately in the reversed loop."""
    sdfg = dace.SDFG("interstate_flag_in_loop")
    sdfg.add_array("mask", [N], dace.int32)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    init_s = sdfg.add_state("init", is_start_block=True)
    init_s.add_mapped_tasklet(
        "zero_y", dict(j=f"0:{N}"), {}, "out = 0.0", dict(out=dace.Memlet("y[j]")), external_edges=True
    )

    loop = LoopRegion("loop_i", f"i < {N}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(init_s, loop, dace.InterstateEdge())

    s_load = loop.add_state("load_flag", is_start_block=True)
    s_guard = loop.add_state("guard")
    s_then = loop.add_state("then_body")
    s_end = loop.add_state("branch_end")

    loop.add_edge(s_load, s_guard, dace.InterstateEdge(assignments={"flag": "mask[i]"}))
    loop.add_edge(s_guard, s_then, dace.InterstateEdge(condition="flag > 0"))
    loop.add_edge(s_then, s_end, dace.InterstateEdge())
    loop.add_edge(s_guard, s_end, dace.InterstateEdge(condition="not (flag > 0)"))

    sq = s_then.add_tasklet("sq", {"a"}, {"b"}, "b = a * a")
    s_then.add_edge(s_then.add_read("x"), None, sq, "a", dace.Memlet("x[i]"))
    s_then.add_edge(sq, "b", s_then.add_write("y"), None, dace.Memlet("y[i]"))

    sum_s = sdfg.add_state_after(loop, "sum_state")
    sum_s.add_mapped_tasklet(
        "sum",
        dict(j=f"0:{N}"),
        dict(yi=dace.Memlet("y[j]")),
        "lo = yi",
        dict(lo=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
    )
    sdfg.validate()

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=True)
    sdfg.validate()

    rng = np.random.default_rng(5)
    x = rng.random(N)
    mask = np.array([1, 0, 1, 0, 1], dtype=np.int32)
    y = np.zeros(N)
    loss = np.zeros(1)
    gradient_x = np.zeros(N)
    gradient_loss = np.ones(1)

    sdfg(mask=mask, x=x, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss)

    expected_grad = np.where(mask > 0, 2.0 * x, 0.0)
    assert np.allclose(loss, np.sum(np.where(mask > 0, x * x, 0.0)))
    assert np.allclose(gradient_x, expected_grad)


@pytest.mark.autodiff
@pytest.mark.parametrize("update", ["i = i + 1", "i = i - (-1)"])
def test_interstate_symbolic_loop_bound(update: str):
    """Both spellings of a positive stride must support symbolic bounds and zero-trip loops."""
    M = dace.symbol("M", dace.int32)
    sdfg = dace.SDFG("interstate_sym_bound")
    sdfg.add_symbol("M", dace.int32)
    sdfg.add_array("idx", [M], dace.int32)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [M], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    loop = LoopRegion("loop_i", "i < M", "i", "i = 0", update)
    sdfg.add_node(loop, is_start_block=True)

    s1 = loop.add_state("assign_src", is_start_block=True)
    s2 = loop.add_state("compute")
    loop.add_edge(s1, s2, dace.InterstateEdge(assignments={"k": "idx[i]"}))

    sq = s2.add_tasklet("sq", {"a"}, {"b"}, "b = a * a")
    s2.add_edge(s2.add_read("x"), None, sq, "a", dace.Memlet("x[k]"))
    s2.add_edge(sq, "b", s2.add_write("y"), None, dace.Memlet("y[i]"))

    sum_s = sdfg.add_state_after(loop, "sum_state")
    sum_s.add_mapped_tasklet(
        "sum",
        dict(j="0:M"),
        dict(yi=dace.Memlet("y[j]")),
        "lo = yi",
        dict(lo=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
    )
    sdfg.validate()

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=True)
    sdfg.validate()

    rng = np.random.default_rng(7)
    x = rng.random(N)

    for m_val, idx_vals in ((4, [3, 0, 4, 1]), (0, [])):
        idx = np.array(idx_vals, dtype=np.int32)
        y = np.zeros(m_val)
        loss = np.zeros(1)
        gradient_x = np.zeros(N)
        gradient_loss = np.ones(1)

        sdfg(idx=idx, x=x, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss, M=m_val)

        expected_grad = np.zeros(N)
        for k_val in idx_vals:
            expected_grad[k_val] += 2.0 * x[k_val]
        assert np.allclose(loss, np.sum(x[idx_vals] ** 2) if m_val > 0 else 0.0)
        assert np.allclose(gradient_x, expected_grad)


@pytest.mark.autodiff
def test_interstate_assignment_separate_sdfgs():
    """Replay assignments both entering and inside a loop with separate forward and backward SDFGs."""
    sdfg = dace.SDFG("interstate_separate")
    sdfg.add_array("idx", [N], dace.int32)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    start = sdfg.add_state("start", is_start_block=True)
    loop = LoopRegion("loop_i", f"i < {N}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(start, loop, dace.InterstateEdge(assignments={"last": str(N - 1)}))
    s1 = loop.add_state("assign_src", is_start_block=True)
    s2 = loop.add_state("compute")
    loop.add_edge(s1, s2, dace.InterstateEdge(assignments={"k": "idx[last - i]"}))

    sq = s2.add_tasklet("sq", {"a"}, {"b"}, "b = a * a")
    s2.add_edge(s2.add_read("x"), None, sq, "a", dace.Memlet("x[k]"))
    s2.add_edge(sq, "b", s2.add_write("y"), None, dace.Memlet("y[i]"))

    sum_s = sdfg.add_state_after(loop, "sum_state")
    sum_s.add_mapped_tasklet(
        "sum",
        dict(j=f"0:{N}"),
        dict(yi=dace.Memlet("y[j]")),
        "lo = yi",
        dict(lo=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
    )
    sdfg.validate()

    bwd_sdfg = add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=False, separate_sdfgs=True)
    sdfg.validate()
    bwd_sdfg.validate()

    rng = np.random.default_rng(10)
    x = rng.random(N)
    idx = np.array([2, 4, 0, 1, 3], dtype=np.int32)
    y = np.zeros(N)
    loss = np.zeros(1)
    gradient_x = np.zeros(N)
    gradient_loss = np.ones(1)

    # Allocate shared non-transient tape arrays forwarded between forward and backward SDFGs.
    shared_tapes = {}
    for name, desc in sdfg.arrays.items():
        if not desc.transient and name not in ("idx", "x", "y", "loss"):
            shared_tapes[name] = np.zeros(desc.shape, dtype=desc.dtype.as_numpy_dtype())

    sdfg(idx=idx, x=x, y=y, loss=loss, **shared_tapes)
    bwd_args = {
        k: v
        for k, v in dict(
            idx=idx, x=x, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss, **shared_tapes
        ).items()
        if k in bwd_sdfg.arrays and not bwd_sdfg.arrays[k].transient
    }
    bwd_sdfg(**bwd_args)

    assert np.allclose(y, x[idx[::-1]] ** 2)
    assert np.allclose(loss, np.sum(x[idx] ** 2))
    assert np.allclose(gradient_x, 2.0 * x)


@pytest.mark.autodiff
@pytest.mark.parametrize("simplify", [False, True])
def test_interstate_assignment_in_nested_sdfg(simplify):
    """Interstate assignment replay forwards tape arrays cleanly out of a NestedSDFG."""
    inner = dace.SDFG(f"inner_interstate_{int(simplify)}")
    inner.add_array("x", [N], dace.float64)
    inner.add_array("tmp", [N], dace.float64, transient=True)
    inner.add_array("y", [N], dace.float64)

    loop = LoopRegion("loop_i", f"i < {N}", "i", "i = 0", "i = i + 1")
    inner.add_node(loop, is_start_block=True)
    s1 = loop.add_state("assign_src", is_start_block=True)
    s2 = loop.add_state("compute")
    loop.add_edge(s1, s2, dace.InterstateEdge(assignments={"k": f"{N - 1} - i"}))

    sq = s2.add_tasklet("sq", {"a"}, {"b"}, "b = a * a")
    s2.add_edge(s2.add_read("x"), None, sq, "a", dace.Memlet("x[k]"))
    s2.add_edge(sq, "b", s2.add_write("tmp"), None, dace.Memlet("tmp[i]"))

    copy_s = inner.add_state_after(loop, "copy_out")
    copy_s.add_mapped_tasklet(
        "copy_y",
        dict(j=f"0:{N}"),
        dict(a=dace.Memlet("tmp[j]")),
        "b = a",
        dict(b=dace.Memlet("y[j]")),
        external_edges=True,
    )
    inner.validate()

    outer = dace.SDFG(f"outer_interstate_{int(simplify)}")
    outer.add_array("x", [N], dace.float64)
    outer.add_array("y", [N], dace.float64)
    outer.add_array("loss", [1], dace.float64)

    st = outer.add_state("call_inner", is_start_block=True)
    nsdfg = st.add_nested_sdfg(inner, inputs=["x"], outputs=["y"])
    st.add_edge(st.add_read("x"), None, nsdfg, "x", dace.Memlet(f"x[0:{N}]"))
    st.add_edge(nsdfg, "y", st.add_write("y"), None, dace.Memlet(f"y[0:{N}]"))

    sum_s = outer.add_state_after(st, "sum_state")
    sum_s.add_mapped_tasklet(
        "sum",
        dict(j=f"0:{N}"),
        dict(yi=dace.Memlet("y[j]")),
        "lo = yi",
        dict(lo=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
    )
    outer.validate()

    add_backward_pass(sdfg=outer, inputs=["x"], outputs=["loss"], simplify=simplify)
    outer.validate()

    rng = np.random.default_rng(11)
    x = rng.random(N)
    y = np.zeros(N)
    loss = np.zeros(1)
    gradient_x = np.zeros(N)
    gradient_loss = np.ones(1)

    outer(x=x, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss)

    assert np.allclose(loss, np.sum(x[::-1] ** 2))
    assert np.allclose(gradient_x, 2.0 * x)


@pytest.mark.autodiff
def test_interstate_self_updating_input_symbol():
    """Updating a caller-provided input symbol on an interstate edge preserves its initial value in reverse."""
    sdfg = dace.SDFG("interstate_input_sym")
    sdfg.add_symbol("k", dace.int32)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [2], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    s0 = sdfg.add_state("s0", is_start_block=True)
    t0 = s0.add_tasklet("sq", {"a"}, {"b"}, "b = a * a")
    s0.add_edge(s0.add_read("x"), None, t0, "a", dace.Memlet("x[k]"))
    s0.add_edge(t0, "b", s0.add_write("y"), None, dace.Memlet("y[0]"))

    s1 = sdfg.add_state("s1")
    sdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={"k": "k + 1"}))
    t1 = s1.add_tasklet("scale", {"a"}, {"b"}, "b = 3.0 * a")
    s1.add_edge(s1.add_read("x"), None, t1, "a", dace.Memlet("x[k]"))
    s1.add_edge(t1, "b", s1.add_write("y"), None, dace.Memlet("y[1]"))

    sum_s = sdfg.add_state_after(s1, "sum_state")
    sum_s.add_mapped_tasklet(
        "sum",
        dict(j="0:2"),
        dict(yi=dace.Memlet("y[j]")),
        "lo = yi",
        dict(lo=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
    )
    sdfg.validate()

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=True)
    sdfg.validate()

    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.zeros(2)
    loss = np.zeros(1)
    gradient_x = np.zeros(N)
    gradient_loss = np.ones(1)

    sdfg(x=x, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss, k=2)

    expected_grad = np.zeros(N)
    expected_grad[2] += 2.0 * x[2]
    expected_grad[3] += 3.0
    assert np.allclose(loss, x[2] ** 2 + 3.0 * x[3])
    assert np.allclose(gradient_x, expected_grad)


@pytest.mark.autodiff
def test_interstate_unbounded_loop_raises_autodiff_exception():
    """A loop bounded by an interstate-assigned local symbol raises AutoDiffException instead of an invalid SDFG."""
    sdfg = dace.SDFG("interstate_unbounded")
    sdfg.add_symbol("M", dace.int32)
    sdfg.add_array("bounds", [1], dace.int32)
    sdfg.add_array("idx", [N], dace.int32)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    init_s = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion("loop_i", "i < M", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(init_s, loop, dace.InterstateEdge(assignments={"M": "bounds[0]"}))

    s1 = loop.add_state("s1", is_start_block=True)
    s2 = loop.add_state("s2")
    loop.add_edge(s1, s2, dace.InterstateEdge(assignments={"k": "idx[i]"}))
    sq = s2.add_tasklet("sq", {"a"}, {"b"}, "b = a * a")
    s2.add_edge(s2.add_read("x"), None, sq, "a", dace.Memlet("x[k]"))
    s2.add_edge(sq, "b", s2.add_write("y"), None, dace.Memlet("y[i]"))

    sum_s = sdfg.add_state_after(loop, "sum_state")
    sum_s.add_mapped_tasklet(
        "sum",
        dict(j=f"0:{N}"),
        dict(yi=dace.Memlet("y[j]")),
        "lo = yi",
        dict(lo=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
    )
    sdfg.validate()

    with pytest.raises(AutoDiffException, match="Cannot statically bound interstate tape size"):
        add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=False)


def _nested_assignment_sdfg(bound: str) -> dace.SDFG:
    """Assign k on every iteration of an inner loop whose bound depends on i."""
    sdfg = dace.SDFG("interstate_nested_bound")
    sdfg.add_symbol("K", dace.int32)
    sdfg.add_array("x", [10], dace.float64)
    sdfg.add_array("y", [10], dace.float64)
    outer = LoopRegion("outer", "i < 10", "i", "i = 0", "i = i + 1")
    inner = LoopRegion("inner", f"j < {bound}", "j", "j = 0", "j = j + 1")
    sdfg.add_node(outer, is_start_block=True)
    outer.add_node(inner, is_start_block=True)
    source = inner.add_state("source", is_start_block=True)
    body = inner.add_state("body")
    inner.add_edge(source, body, dace.InterstateEdge(assignments={"k": "i"}))
    tasklet = body.add_tasklet("copy", {"a"}, {"b"}, "b = a")
    body.add_edge(body.add_read("x"), None, tasklet, "a", dace.Memlet("x[k]"))
    body.add_edge(tasklet, "b", body.add_write("y"), None, dace.Memlet("y[i]"))
    return sdfg


@pytest.mark.autodiff
@pytest.mark.parametrize("bound", ["9*i - i*i + 1", "K*i + 50"])
def test_interstate_unsafe_nested_bound(bound: str):
    """The maximum may be inside the range or at either endpoint depending on K."""
    sdfg = _nested_assignment_sdfg(bound)
    with pytest.raises(AutoDiffException, match="Cannot statically bound interstate tape size for loop 'inner'"):
        add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["y"], simplify=False, separate_sdfgs=True)


@pytest.mark.autodiff
def test_interstate_affine_nested_bound():
    """A negative coefficient puts the longest inner loop at i = 0."""
    sdfg = _nested_assignment_sdfg("10 - i")
    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["y"], simplify=False, separate_sdfgs=True)
    # Ten outer iterations of at most ten trips, plus the final value transferred to the backward SDFG.
    assert sdfg.arrays["__ad_sym_tape_k"].shape == (101,)


@pytest.mark.autodiff
def test_symbolic_step_direction_and_tape_bounds():
    """A loop comparison gives the reversal direction, but does not prove a tape bound."""
    forward = LoopRegion("up", "i < N", "i", "i = 0", "i = i + step")
    reverse = LoopRegion("down", "i >= 0", "i", "i = N - 1", "i = i - step")
    assert ad_utils.get_stride_sign(forward) == 1
    assert ad_utils.get_stride_sign(reverse) == -1
    assert loop_analysis.loop_range(forward) is None
    assert loop_analysis.loop_range(reverse) is None


@pytest.mark.autodiff
@pytest.mark.parametrize("update", ["i = i - (-1); offset = offset + 2", "i -= -1; offset += 2"])
def test_interstate_multiple_loop_updates(update: str):
    """Reversing a double-negative stride must also undo the other update in the loop header."""
    sdfg = _nested_assignment_sdfg("10 - i")
    sdfg.add_symbol("offset", dace.int32)
    forward_loop = sdfg.start_block
    forward_loop.update_statement = dace.properties.CodeBlock(update)
    backward = add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["y"], simplify=False, separate_sdfgs=True)
    forward_updates = loop_analysis.get_assignments(forward_loop.update_statement)
    assert loop_analysis.get_loop_stride(forward_loop) == 1
    assert dace.symbolic.pystr_to_symbolic(forward_updates["offset"]) == dace.symbol("offset") + 2
    outer = next(block for block in backward.nodes() if isinstance(block, LoopRegion))
    updates = loop_analysis.get_assignments(outer.update_statement)
    assert loop_analysis.get_loop_stride(outer) == -1
    assert dace.symbolic.pystr_to_symbolic(updates["offset"]) == dace.symbol("offset") - 2


def _scalar_assignment_sdfg(value: str) -> dace.SDFG:
    """Assign a scalar and an index on the same edge."""
    sdfg = dace.SDFG("interstate_dtype")
    sdfg.add_array("x", [1], dace.float64)
    sdfg.add_array("y", [1], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)
    body = sdfg.add_state("body")
    sdfg.add_edge(start, body, dace.InterstateEdge(assignments={"scale": value, "k": "0"}))
    tasklet = body.add_tasklet("sq", {"a"}, {"b"}, "b = a * a")
    body.add_edge(body.add_read("x"), None, tasklet, "a", dace.Memlet("x[k]"))
    body.add_edge(tasklet, "b", body.add_write("y"), None, dace.Memlet("y[0]"))
    return sdfg


@pytest.mark.autodiff
def test_interstate_unknown_dtype():
    """An unknown return type cannot safely be stored in an integer tape."""
    sdfg = _scalar_assignment_sdfg("custom_scale(x[0])")
    with pytest.raises(AutoDiffException, match="Cannot infer dtype of interstate symbol 'scale'"):
        add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["y"], simplify=False)


@pytest.mark.autodiff
def test_interstate_tape_name_collisions():
    """The same tape names must be available in both graphs and preserve the inferred float type."""
    sdfg = _scalar_assignment_sdfg("x[0]")
    sdfg.add_symbol("__ad_sym_tape_scale", dace.int32)
    sdfg.add_array("__ad_sym_sp_scale", [1], dace.int32)
    backward = dace.SDFG("interstate_dtype_backward")
    backward.add_constant("__ad_sym_tape_scale_0", 13)
    backward.add_constant("__ad_sym_sp_arr_scale", 14)

    generator = BackwardPassGenerator(
        sdfg=sdfg, backward_sdfg=backward, required_gradients=["x"], given_gradients=["y"]
    )
    generator.backward()
    for graph in (sdfg, backward):
        graph.validate()
        assert graph.arrays["__ad_sym_tape_scale_1"].dtype == dace.float64
        assert graph.symbols["__ad_sym_sp_scale_0"] == dace.int64
        assert graph.arrays["__ad_sym_sp_arr_scale_0"].dtype == dace.int64


if __name__ == "__main__":
    test_interstate_assignment_in_loop(False, True)
    test_interstate_symbol_reassigned_multiple_times()
    test_interstate_symbol_read_from_overwritten_array()
    test_interstate_conditional_flag_in_loop()
    test_interstate_symbolic_loop_bound("i = i + 1")
    test_interstate_symbolic_loop_bound("i = i - (-1)")
    test_interstate_assignment_separate_sdfgs()
    test_interstate_assignment_in_nested_sdfg(True)
    test_interstate_self_updating_input_symbol()
    test_interstate_unbounded_loop_raises_autodiff_exception()
    test_interstate_unsafe_nested_bound("9*i - i*i + 1")
    test_interstate_unsafe_nested_bound("K*i + 50")
    test_interstate_affine_nested_bound()
    test_symbolic_step_direction_and_tape_bounds()
    test_interstate_multiple_loop_updates("i = i - (-1); offset = offset + 2")
    test_interstate_multiple_loop_updates("i -= -1; offset += 2")
    test_interstate_unknown_dtype()
    test_interstate_tape_name_collisions()
