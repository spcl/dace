# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Shared producers may write directly into disjoint concatenation slices."""

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.transformation.dataflow import RedundantArray


def _make_graph(batch=1):
    sdfg = dace.SDFG("shared_concat")
    for name, shape, transient in (
        ("x", [batch, 3, 4], False),
        ("a", [batch, 3, 4], True),
        ("b", [batch, 3, 4], True),
        ("cat", [batch, 6, 4], True),
        ("y", [batch, 6, 4], False),
    ):
        sdfg.add_array(name, shape, dace.float32, transient=transient)
    state = sdfg.add_state()
    x, a, b, cat, y = [state.add_access(name) for name in ("x", "a", "b", "cat", "y")]
    ranges = {"n": f"0:{batch}", "i": "0:3", "j": "0:4"}
    for label, source, target, expression, output_index in (
        ("encoder", x, a, "v * 2", "i"),
        ("pool", a, b, "v + 1", "i"),
        ("decoder", b, cat, "v * 3", "i"),
    ):
        entry, exit = state.add_map(label, ranges)
        tasklet = state.add_tasklet(label, {"v"}, {"o"}, f"o = {expression}")
        state.add_memlet_path(source, entry, tasklet, dst_conn="v", memlet=dace.Memlet(f"{source.data}[n,i,j]"))
        state.add_memlet_path(
            tasklet, exit, target, src_conn="o", memlet=dace.Memlet(f"{target.data}[n,{output_index},j]")
        )
    state.add_nedge(a, cat, dace.Memlet(f"a[0:{batch},0:3,0:4] -> [0:{batch},3:6,0:4]"))
    state.add_nedge(cat, y, dace.Memlet(f"cat[0:{batch},0:6,0:4]"))
    sdfg.validate()
    xform = RedundantArray()
    xform.setup_match(
        sdfg, sdfg.cfg_id, state.block_id, {RedundantArray.in_array: a, RedundantArray.out_array: cat}, 0, override=True
    )
    return sdfg, state, a, cat, xform


@pytest.mark.parametrize("simplify", [False, True])
def test_shared_concat_preserves_early_reader(simplify):
    sdfg, state, a, cat, xform = _make_graph()
    if simplify:
        sdfg.simplify()
    else:
        assert xform.can_be_applied(state, 0, sdfg)
        assert xform.apply(state, sdfg) is a
        assert isinstance(a.desc(sdfg), dace.data.View)
    sdfg.validate()
    x = np.arange(12, dtype=np.float32).reshape(1, 3, 4).copy()
    y = np.empty((1, 6, 4), dtype=np.float32)
    sdfg(x=x, y=y)
    np.testing.assert_array_equal(y, np.concatenate(((x * 2 + 1) * 3, x * 2), axis=1))

    # Generate HIP sources from the same dataflow without GPU execution.
    for desc in sdfg.arrays.values():
        desc.storage = dace.StorageType.GPU_Global
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry):
            node.schedule = dace.ScheduleType.GPU_Device
    with (
        dace.config.set_temporary("compiler", "cuda", "backend", value="hip"),
        dace.config.set_temporary("compiler", "cuda", "max_concurrent_streams", value=-1),
    ):
        from dace.codegen.common import get_gpu_backend

        get_gpu_backend.cache_clear()
        try:
            code = "\n".join(c.clean_code for c in sdfg.generate_code())
        finally:
            get_gpu_backend.cache_clear()
    # The graph still copies cat into y; the skip copy itself is gone.
    assert code.count("hipMemcpyDeviceToDevice") == 1
    assert "24 * sizeof(float)" in code


@pytest.mark.parametrize(
    "hazard",
    [
        "overlap",
        "source_live",
        "target_live",
        "strides",
        "input",
        "output",
        "view",
        "partial",
        "dynamic",
        "reduction",
        "dtype",
        "target_access",
    ],
)
def test_shared_concat_rejects_unsafe_aliases(hazard):
    sdfg, state, a, cat, xform = _make_graph(batch=2 if hazard == "strides" else 1)
    copy = state.edges_between(a, cat)[0]
    if hazard == "overlap":
        state.in_edges(cat)[0].data.subset = dace.subsets.Range.from_string("0,3:6,0:4")
    elif hazard in ("source_live", "target_live"):
        later = sdfg.add_state()
        later.add_read("a" if hazard == "source_live" else "cat")
    elif hazard == "input":
        a.desc(sdfg).transient = False
    elif hazard == "output":
        cat.desc(sdfg).transient = False
    elif hazard == "view":
        sdfg.add_view("alias", [1, 3, 4], dace.float32)
        view = state.add_access("alias")
        state.add_edge(a, None, view, "views", dace.Memlet("a[0,0:3,0:4]"))
    elif hazard == "partial":
        state.in_edges(a)[0].data.subset = dace.subsets.Range.from_string("0,0:2,0:4")
    elif hazard == "dynamic":
        copy.data.dynamic = True
    elif hazard == "reduction":
        copy.data.wcr = "lambda x, y: x + y"
    elif hazard == "dtype":
        cat.desc(sdfg).dtype = dace.float64
    elif hazard == "target_access":
        state.add_read("cat")
    assert not xform.can_be_applied(state, 0, sdfg)
