# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

import numpy as np
import pytest

import dace
from dace.autodiff import add_backward_pass
from dace.libraries.standard.nodes.copy import CopyLibraryNode


@pytest.mark.autodiff
def test_copy_libnode_basic_auto():
    """Small contiguous CPU copy uses default 'Auto' (MemcpyCPU) without breaking autodiff."""
    N = 3
    sdfg = dace.SDFG("copy_libnode_basic")
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [N], dace.float64, transient=True)
    sdfg.add_array("loss", [1], dace.float64)

    state = sdfg.add_state("fwd", is_start_block=True)
    y = state.add_access("y")
    # A dotted label must also yield a valid identifier for the reverse map.
    copy = CopyLibraryNode(name="copy.x")
    state.add_node(copy)
    state.add_edge(state.add_read("x"), None, copy, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet(f"x[0:{N}]"))
    state.add_edge(copy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, y, None, dace.Memlet(f"y[0:{N}]"))
    red = state.add_reduce("lambda a, b: a + b", axes=None, identity=0.0)
    state.add_edge(y, None, red, None, dace.Memlet(f"y[0:{N}]"))
    state.add_edge(red, None, state.add_write("loss"), None, dace.Memlet("loss[0]"))

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"])
    sdfg.validate()
    rev_maps = [
        n.map
        for st in sdfg.states()
        for n in st.nodes()
        if isinstance(n, dace.nodes.MapEntry) and n.map.label.startswith("_reverse_copy_x")
    ]
    assert len(rev_maps) == 1 and rev_maps[0].schedule == dace.ScheduleType.Sequential

    x = np.arange(1.0, N + 1)
    gx = np.zeros(N)
    loss = np.zeros(1)
    sdfg(x=x, loss=loss, gradient_x=gx, gradient_loss=np.ones(1))
    assert np.allclose(loss, np.sum(x))
    assert np.allclose(gx, np.ones(N))


@pytest.mark.autodiff
def test_copy_libnode_gradient_accumulation():
    """Gradients from multiple CopyLibraryNode consumers of the same input accumulate."""
    N = 4
    sdfg = dace.SDFG("copy_libnode_accum")
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y1", [N], dace.float64, transient=True)
    sdfg.add_array("y2", [N], dace.float64, transient=True)
    sdfg.add_array("z", [N], dace.float64, transient=True)
    sdfg.add_array("loss", [1], dace.float64)

    state = sdfg.add_state("fwd", is_start_block=True)
    rx = state.add_read("x")
    y1 = state.add_access("y1")
    y2 = state.add_access("y2")

    c1 = CopyLibraryNode(name="copy_1")
    c2 = CopyLibraryNode(name="copy_2")
    state.add_nodes_from([c1, c2])
    state.add_edge(rx, None, c1, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet(f"x[0:{N}]"))
    state.add_edge(c1, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, y1, None, dace.Memlet(f"y1[0:{N}]"))
    state.add_edge(rx, None, c2, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet(f"x[0:{N}]"))
    state.add_edge(c2, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, y2, None, dace.Memlet(f"y2[0:{N}]"))

    z = state.add_access("z")
    state.add_mapped_tasklet(
        "combine",
        dict(i=f"0:{N}"),
        dict(a=dace.Memlet("y1[i]"), b=dace.Memlet("y2[i]")),
        "out = 2.0 * a + 3.0 * b",
        dict(out=dace.Memlet("z[i]")),
        external_edges=True,
        input_nodes={"y1": y1, "y2": y2},
        output_nodes={"z": z},
    )
    red = state.add_reduce("lambda a, b: a + b", axes=None, identity=0.0)
    state.add_edge(z, None, red, None, dace.Memlet(f"z[0:{N}]"))
    state.add_edge(red, None, state.add_write("loss"), None, dace.Memlet("loss[0]"))

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"])
    sdfg.validate()

    x = np.arange(1.0, N + 1)
    gx = np.zeros(N)
    loss = np.zeros(1)
    sdfg(x=x, loss=loss, gradient_x=gx, gradient_loss=np.ones(1))
    assert np.allclose(loss, 5.0 * np.sum(x))
    assert np.allclose(gx, np.full(N, 5.0))


@pytest.mark.autodiff
@pytest.mark.parametrize("subset, overwritten", [("1:6:2", [1, 3, 5]), ("0:6:4:2", [0, 1, 4, 5])])
def test_copy_libnode_partial_overwrite(subset, overwritten):
    """After out[:] = x and out[subset] = y, only the untouched positions still depend on x."""
    sdfg = dace.SDFG("copy_libnode_partial_overwrite")
    sdfg.add_array("x", [6], dace.float64)
    sdfg.add_array("y", [len(overwritten)], dace.float64)
    sdfg.add_array("out", [6], dace.float64)

    init = sdfg.add_state("init", is_start_block=True)
    overwrite = sdfg.add_state_after(init, "overwrite")
    for state, src, dst in [(init, "x", "out[0:6]"), (overwrite, "y", f"out[{subset}]")]:
        copy = CopyLibraryNode(name=f"copy_{src}")
        state.add_node(copy)
        src_memlet = dace.Memlet.from_array(src, sdfg.arrays[src])
        state.add_edge(state.add_read(src), None, copy, copy.INPUT_CONNECTOR_NAME, src_memlet)
        state.add_edge(copy, copy.OUTPUT_CONNECTOR_NAME, state.add_write("out"), None, dace.Memlet(dst))

    backward = add_backward_pass(sdfg=sdfg, inputs=["x", "y"], outputs=["out"], separate_sdfgs=True)
    seed = np.arange(1.0, 7.0)
    gx = np.zeros_like(seed)
    gy = np.zeros(len(overwritten))
    backward(gradient_out=seed.copy(), gradient_x=gx, gradient_y=gy)

    expected_x = seed.copy()
    expected_x[overwritten] = 0
    np.testing.assert_array_equal(gx, expected_x)
    np.testing.assert_array_equal(gy, seed[overwritten])


@pytest.mark.autodiff
def test_copy_libnode_single_element():
    """Single-element CopyLibraryNode reverses via a scalar Python tasklet."""
    N = 4
    sdfg = dace.SDFG("copy_libnode_single")
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [1], dace.float64, transient=True)
    sdfg.add_array("loss", [1], dace.float64)

    state = sdfg.add_state("fwd", is_start_block=True)
    y = state.add_access("y")
    copy = CopyLibraryNode(name="copy_one")
    state.add_node(copy)
    state.add_edge(state.add_read("x"), None, copy, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("x[2]"))
    state.add_edge(copy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, y, None, dace.Memlet("y[0]"))
    t = state.add_tasklet("scale", {"__in"}, {"__out"}, "__out = 4.0 * __in")
    state.add_edge(y, None, t, "__in", dace.Memlet("y[0]"))
    state.add_edge(t, "__out", state.add_write("loss"), None, dace.Memlet("loss[0]"))

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"])
    sdfg.validate()

    x = np.arange(1.0, N + 1)
    gx = np.zeros(N)
    loss = np.zeros(1)
    sdfg(x=x, loss=loss, gradient_x=gx, gradient_loss=np.ones(1))
    assert np.allclose(loss, [4.0 * x[2]])
    assert np.allclose(gx, [0.0, 0.0, 4.0, 0.0])


@pytest.mark.autodiff
def test_copy_libnode_strided_subslice():
    """Strided and offset 2D sub-slice copy routes gradients to the exact source elements."""
    sdfg = dace.SDFG("copy_libnode_strided")
    sdfg.add_array("x", [5, 4], dace.float64)
    sdfg.add_array("w", [2, 3], dace.float64)
    sdfg.add_array("y", [2, 3], dace.float64, transient=True)
    sdfg.add_array("z", [2, 3], dace.float64, transient=True)
    sdfg.add_array("loss", [1], dace.float64)

    state = sdfg.add_state("fwd", is_start_block=True)
    y = state.add_access("y")
    copy = CopyLibraryNode(name="copy_strided")
    state.add_node(copy)
    state.add_edge(state.add_read("x"), None, copy, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("x[1:5:2, 1:4]"))
    state.add_edge(copy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, y, None, dace.Memlet("y[0:2, 0:3]"))

    z = state.add_access("z")
    state.add_mapped_tasklet(
        "mul",
        dict(i="0:2", j="0:3"),
        dict(a=dace.Memlet("y[i, j]"), b=dace.Memlet("w[i, j]")),
        "out = a * b",
        dict(out=dace.Memlet("z[i, j]")),
        external_edges=True,
        input_nodes={"y": y},
        output_nodes={"z": z},
    )
    red = state.add_reduce("lambda a, b: a + b", axes=None, identity=0.0)
    state.add_edge(z, None, red, None, dace.Memlet("z[0:2, 0:3]"))
    state.add_edge(red, None, state.add_write("loss"), None, dace.Memlet("loss[0]"))

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"])
    sdfg.validate()

    x = np.arange(20.0).reshape(5, 4).copy()
    w = np.arange(1.0, 7.0).reshape(2, 3).copy()
    gx = np.zeros_like(x)
    loss = np.zeros(1)
    sdfg(x=x, w=w, loss=loss, gradient_x=gx, gradient_loss=np.ones(1))

    expected_gx = np.zeros_like(x)
    expected_gx[1:5:2, 1:4] = w
    assert np.allclose(loss, np.sum(x[1:5:2, 1:4] * w))
    assert np.allclose(gx, expected_gx)


@pytest.mark.autodiff
def test_copy_libnode_reshape():
    """Rank-mismatched reshape CopyLibraryNode preserves element correspondence in backward."""
    sdfg = dace.SDFG("copy_libnode_reshape")
    sdfg.add_array("x", [2, 3], dace.float64)
    sdfg.add_array("w", [6], dace.float64)
    sdfg.add_array("y", [6], dace.float64, transient=True)
    sdfg.add_array("z", [6], dace.float64, transient=True)
    sdfg.add_array("loss", [1], dace.float64)

    state = sdfg.add_state("fwd", is_start_block=True)
    y = state.add_access("y")
    copy = CopyLibraryNode(name="copy_reshape")
    state.add_node(copy)
    state.add_edge(state.add_read("x"), None, copy, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("x[0:2, 0:3]"))
    state.add_edge(copy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, y, None, dace.Memlet("y[0:6]"))

    z = state.add_access("z")
    state.add_mapped_tasklet(
        "mul",
        dict(i="0:6"),
        dict(a=dace.Memlet("y[i]"), b=dace.Memlet("w[i]")),
        "out = a * b",
        dict(out=dace.Memlet("z[i]")),
        external_edges=True,
        input_nodes={"y": y},
        output_nodes={"z": z},
    )
    red = state.add_reduce("lambda a, b: a + b", axes=None, identity=0.0)
    state.add_edge(z, None, red, None, dace.Memlet("z[0:6]"))
    state.add_edge(red, None, state.add_write("loss"), None, dace.Memlet("loss[0]"))

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"])
    sdfg.validate()
    code = sdfg.generate_code()[0].code
    bwd_block = code[code.index("_reverse_copy_reshape_tasklet") :]
    assert "reduce_atomic" not in bwd_block

    x = np.arange(1.0, 7.0).reshape(2, 3).copy()
    w = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    gx = np.zeros_like(x)
    loss = np.zeros(1)
    sdfg(x=x, w=w, loss=loss, gradient_x=gx, gradient_loss=np.ones(1))

    assert np.allclose(loss, np.sum(x.reshape(6) * w))
    assert np.allclose(gx, w.reshape(2, 3))


@pytest.mark.autodiff
def test_copy_libnode_symbolic_size():
    """CopyLibraryNode with symbolic extent propagates symbols into the backward nested SDFG."""
    N = dace.symbol("N")
    sdfg = dace.SDFG("copy_libnode_symbolic")
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [N], dace.float64, transient=True)
    sdfg.add_array("loss", [1], dace.float64)

    state = sdfg.add_state("fwd", is_start_block=True)
    y = state.add_access("y")
    copy = CopyLibraryNode(name="copy_sym")
    state.add_node(copy)
    state.add_edge(state.add_read("x"), None, copy, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("x[0:N]"))
    state.add_edge(copy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, y, None, dace.Memlet("y[0:N]"))
    red = state.add_reduce("lambda a, b: a + b", axes=None, identity=0.0)
    state.add_edge(y, None, red, None, dace.Memlet("y[0:N]"))
    state.add_edge(red, None, state.add_write("loss"), None, dace.Memlet("loss[0]"))

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"])
    sdfg.validate()

    n_val = 5
    x = np.arange(1.0, n_val + 1)
    gx = np.zeros(n_val)
    loss = np.zeros(1)
    sdfg(x=x, loss=loss, gradient_x=gx, gradient_loss=np.ones(1), N=n_val)
    assert np.allclose(loss, np.sum(x))
    assert np.allclose(gx, np.ones(n_val))


@pytest.mark.autodiff
def test_copy_libnode_strided_reshape_no_atomics():
    """Non-contiguous rank-mismatched copy stays affine on the WCR write (no atomics even under OpenMP)."""
    M = dace.symbol("M")
    sdfg = dace.SDFG("copy_libnode_strided_reshape")
    sdfg.add_array("x", [2 * M, 3], dace.float64)
    sdfg.add_array("w", [3 * M], dace.float64)
    sdfg.add_array("y", [3 * M], dace.float64, transient=True)
    sdfg.add_array("z", [3 * M], dace.float64, transient=True)
    sdfg.add_array("loss", [1], dace.float64)

    state = sdfg.add_state("fwd", is_start_block=True)
    y = state.add_access("y")
    copy = CopyLibraryNode(name="copy_sreshape")
    state.add_node(copy)
    state.add_edge(
        state.add_read("x"), None, copy, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("x[0:2*M:2, 0:3]")
    )
    state.add_edge(copy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, y, None, dace.Memlet("y[0:3*M]"))

    z = state.add_access("z")
    state.add_mapped_tasklet(
        "mul",
        dict(i="0:3*M"),
        dict(a=dace.Memlet("y[i]"), b=dace.Memlet("w[i]")),
        "out = a * b",
        dict(out=dace.Memlet("z[i]")),
        external_edges=True,
        input_nodes={"y": y},
        output_nodes={"z": z},
    )
    red = state.add_reduce("lambda a, b: a + b", axes=None, identity=0.0)
    state.add_edge(z, None, red, None, dace.Memlet("z[0:3*M]"))
    state.add_edge(red, None, state.add_write("loss"), None, dace.Memlet("loss[0]"))

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"])
    sdfg.validate()
    code = sdfg.generate_code()[0].code
    bwd_block = code[code.index("_reverse_copy_sreshape_tasklet") :]
    assert "reduce_atomic" not in bwd_block

    m_val = 2
    x = np.arange(12.0).reshape(2 * m_val, 3).copy()
    w = np.arange(1.0, 3 * m_val + 1)
    gx = np.zeros_like(x)
    loss = np.zeros(1)
    sdfg(x=x, w=w, loss=loss, gradient_x=gx, gradient_loss=np.ones(1), M=m_val)

    expected_gx = np.zeros_like(x)
    expected_gx[0 : 2 * m_val : 2, 0:3] = w.reshape(m_val, 3)
    assert np.allclose(loss, np.sum(x[0 : 2 * m_val : 2, 0:3].reshape(3 * m_val) * w))
    assert np.allclose(gx, expected_gx)


@pytest.mark.autodiff
def test_copy_libnode_fortran_strided_loop_order():
    """Fortran-order strided copy puts unit-stride axis innermost in backward."""
    sdfg = dace.SDFG("copy_libnode_fortran")
    sdfg.add_array("x", [4, 5], dace.float64, strides=[1, 4])
    sdfg.add_array("y", [4, 2], dace.float64, strides=[1, 4], transient=True)
    sdfg.add_array("loss", [1], dace.float64)

    state = sdfg.add_state("fwd", is_start_block=True)
    y = state.add_access("y")
    copy = CopyLibraryNode(name="copy_f")
    state.add_node(copy)
    state.add_edge(state.add_read("x"), None, copy, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("x[0:4, 1:5:2]"))
    state.add_edge(copy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, y, None, dace.Memlet("y[0:4, 0:2]"))
    red = state.add_reduce("lambda a, b: a + b", axes=None, identity=0.0)
    state.add_edge(y, None, red, None, dace.Memlet("y[0:4, 0:2]"))
    state.add_edge(red, None, state.add_write("loss"), None, dace.Memlet("loss[0]"))

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"])
    sdfg.validate()

    rev_maps = [
        n.map
        for st in sdfg.states()
        for n in st.nodes()
        if isinstance(n, dace.nodes.MapEntry) and n.map.label.startswith("_reverse_copy_f")
    ]
    assert len(rev_maps) == 1 and rev_maps[0].params == ["__i1", "__i0"]

    x = np.asfortranarray(np.arange(20.0).reshape(4, 5))
    gx = np.zeros_like(x, order="F")
    loss = np.zeros(1)
    sdfg(x=x, loss=loss, gradient_x=gx, gradient_loss=np.ones(1))
    expected_gx = np.zeros_like(x, order="F")
    expected_gx[0:4, 1:5:2] = 1.0
    assert np.allclose(loss, np.sum(x[0:4, 1:5:2]))
    assert np.allclose(gx, expected_gx)


@pytest.mark.autodiff
def test_copy_libnode_gpu_single_element_and_shmem_guard():
    """Host-level GPU single-element copy lowers on GPU; block-collective GPU_Shared is rejected."""
    from dace.autodiff.implementations.dace_copy_node import ReverseCopy

    sdfg = dace.SDFG("copy_libnode_gpu_single")
    sdfg.add_array("x", [4], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("y", [1], dace.float64, storage=dace.StorageType.GPU_Global, transient=True)
    sdfg.add_array("loss", [1], dace.float64, storage=dace.StorageType.GPU_Global)

    state = sdfg.add_state("fwd", is_start_block=True)
    y = state.add_access("y")
    copy = CopyLibraryNode(name="copy_gpu_one")
    state.add_node(copy)
    state.add_edge(state.add_read("x"), None, copy, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("x[2]"))
    state.add_edge(copy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, y, None, dace.Memlet("y[0]"))
    state.add_mapped_tasklet(
        "scale",
        dict(i="0:1"),
        dict(__in=dace.Memlet("y[i]")),
        "__out = 4.0 * __in",
        dict(__out=dace.Memlet("loss[i]")),
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
        input_nodes={"y": y},
    )

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"])
    sdfg.validate()
    gpu_rev_maps = [
        n
        for st in sdfg.states()
        for n in st.nodes()
        if isinstance(n, dace.nodes.MapEntry)
        and n.map.label.startswith("_reverse_copy_gpu_one")
        and n.map.schedule == dace.ScheduleType.GPU_Device
    ]
    assert len(gpu_rev_maps) == 1

    # Block-collective GPU_Shared copy (outside GPU_ThreadBlock) must not be accepted.
    shm_sdfg = dace.SDFG("copy_libnode_shm_collective")
    shm_sdfg.add_array("g", [32], dace.float64, storage=dace.StorageType.GPU_Global)
    shm_sdfg.add_array("s", [32], dace.float64, storage=dace.StorageType.GPU_Shared, transient=True)
    st = shm_sdfg.add_state("s0", is_start_block=True)
    me, mx = st.add_map("blk", dict(b="0:1"), schedule=dace.ScheduleType.GPU_Device)
    shm_copy = CopyLibraryNode(name="shm_c")
    st.add_node(shm_copy)
    st.add_memlet_path(
        st.add_read("g"), me, shm_copy, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME, memlet=dace.Memlet("g[0:32]")
    )
    st.add_edge(shm_copy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, st.add_access("s"), None, dace.Memlet("s[0:32]"))
    assert not ReverseCopy.backward_can_be_applied(shm_copy, st, shm_sdfg)
