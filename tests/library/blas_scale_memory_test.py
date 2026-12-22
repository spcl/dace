# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A wired BLAS scale works from host and from device memory in every GPU expansion of every node that takes one."""

import numpy as np
import pytest

import dace
from dace.libraries.blas import nodes as blas
from dace.sdfg import infer_types, nodes
from dace.sdfg.scope import is_devicelevel_gpu

GPU = dace.StorageType.GPU_Global
HOST = (dace.StorageType.Default, dace.StorageType.CPU_Heap, dace.StorageType.CPU_Pinned)
M, K, N, B = 4, 3, 5, 2

#: kind -> (operands, input connector -> array, output (connector, array), numpy reference of (arrays, alpha, beta))
CASES = {
    "axpy": (
        {"x": (N,), "y": (N,), "r": (N,)},
        {"_x": "x", "_y": "y"},
        ("_res", "r"),
        lambda v, a, b: a * v["x"] + v["y"],
    ),
    "scal": ({"x": (N,), "r": (N,)}, {"_x": "x"}, ("_res", "r"), lambda v, a, b: a * v["x"]),
    "ger": (
        {"x": (M,), "y": (N,), "A": (M, N), "r": (M, N)},
        {"_x": "x", "_y": "y", "_A": "A"},
        ("_res", "r"),
        lambda v, a, b: a * np.outer(v["x"], v["y"]) + v["A"],
    ),
    "gemv": (
        {"A": (M, K), "x": (K,), "y": (M,)},
        {"_A": "A", "_x": "x", "_y": "y"},
        ("_y", "y"),
        lambda v, a, b: a * v["A"] @ v["x"] + b * v["y"],
    ),
    "symv": (
        {"S": (M, M), "x": (M,), "y": (M,), "r": (M,)},
        {"_A": "S", "_x": "x", "_yin": "y"},
        ("_yout", "r"),
        lambda v, a, b: a * v["S"] @ v["x"] + b * v["y"],
    ),
    "symm": (
        {"S": (M, M), "B": (M, N), "C": (M, N), "r": (M, N)},
        {"_A": "S", "_B": "B", "_Cin": "C"},
        ("_Cout", "r"),
        lambda v, a, b: a * v["S"] @ v["B"] + b * v["C"],
    ),
    "syrk": (
        {"A": (M, K), "C": (M, M), "r": (M, M)},
        {"_A": "A", "_Cin": "C"},
        ("_Cout", "r"),
        lambda v, a, b: np.where(np.tri(M, dtype=bool), a * v["A"] @ v["A"].T + b * v["C"], v["C"]),
    ),
    "syr2k": (
        {"A": (M, K), "A2": (M, K), "C": (M, M), "r": (M, M)},
        {"_A": "A", "_B": "A2", "_Cin": "C"},
        ("_Cout", "r"),
        lambda v, a, b: np.where(
            np.tri(M, dtype=bool), a * (v["A"] @ v["A2"].T + v["A2"] @ v["A"].T) + b * v["C"], v["C"]
        ),
    ),
    "gemm": (
        {"A": (M, K), "Bm": (K, N), "C": (M, N)},
        {"_a": "A", "_b": "Bm", "_c": "C"},
        ("_c", "C"),
        lambda v, a, b: a * v["A"] @ v["Bm"] + b * v["C"],
    ),
    "matmul": (
        {"A": (M, K), "Bm": (K, N), "r": (M, N)},
        {"_a": "A", "_b": "Bm"},
        ("_c", "r"),
        lambda v, a, b: a * v["A"] @ v["Bm"],
    ),
    "batched_matmul": (
        {"A": (B, M, K), "Bm": (B, K, N), "C": (B, M, N)},
        {"_a": "A", "_b": "Bm"},
        ("_c", "C"),
        lambda v, a, b: a * v["A"] @ v["Bm"] + b * v["C"],
    ),
    "einsum": (
        {"A": (M, K), "Bm": (K, N), "r": (M, N)},
        {"a": "A", "b": "Bm"},
        ("c", "r"),
        lambda v, a, b: a * v["A"] @ v["Bm"],
    ),
}
NODES = {
    "axpy": lambda: blas.Axpy("axpy", a=1, n=N),
    "scal": lambda: blas.Scal("scal"),
    "ger": lambda: blas.Ger("ger"),
    "gemv": lambda: blas.Gemv("gemv"),
    "symv": lambda: blas.Symv("symv"),
    "symm": lambda: blas.Symm("symm"),
    "syrk": lambda: blas.Syrk("syrk"),
    "syr2k": lambda: blas.Syr2k("syr2k"),
    "gemm": lambda: blas.Gemm("gemm"),
    "matmul": lambda: blas.MatMul("matmul"),
    "batched_matmul": lambda: blas.BatchedMatMul("bmm"),
    "einsum": lambda: blas.Einsum("einsum"),
}
TAKES_BETA = ("gemv", "symv", "symm", "syrk", "syr2k", "gemm", "batched_matmul")

#: ``device``: every container is on the GPU and a kernel computes the scales. ``offloaded``: the host program with a
#: map computing the scales, through ``apply_gpu_transformations``. ``host``: the scales are host inputs of the program.
SOURCES = ("device", "offloaded", "host")
#: ``both``: alpha and beta wired. A number: alpha wired, beta that literal.
BETAS = ("both", 0, 1, 0.5)

PARAMETERS = [
    (kind, implementation, source, beta)
    for kind in CASES
    for implementation in (["pure"] if kind == "einsum" else ["pure", "cuBLAS"])
    for source in SOURCES
    for beta in (BETAS if kind in TAKES_BETA else ("both",))
]


def scale_values(kind: str, beta) -> dict[str, float]:
    values = {"alpha": 2.5}
    if kind in TAKES_BETA and beta == "both":
        values["beta"] = -0.75
    return values


def build(kind: str, implementation: str, source: str, beta, offload: bool = True) -> dace.SDFG:
    shapes, inputs, (out_connector, out_array) = CASES[kind][:3]
    sdfg = dace.SDFG(f"scale_{kind}_{implementation}_{source}_{str(beta).replace('.', '_')}")
    storage = GPU if source == "device" else dace.StorageType.Default
    for name, shape in shapes.items():
        sdfg.add_array(name, shape, dace.float64, storage=storage)
    wired = list(scale_values(kind, beta))
    state = sdfg.add_state("call")
    if source == "host":
        for name in wired:
            sdfg.add_array(name, [1], dace.float64)
    else:
        sdfg.add_array("s", [len(wired)], dace.float64, storage=storage)
        compute = sdfg.add_state_before(state, "compute", is_start_block=True)
        for index, name in enumerate(wired):
            sdfg.add_transient(name, [1], dace.float64, storage=storage)
            compute.add_mapped_tasklet(
                f"make_{name}",
                {"i": "0:1"},
                {"v": dace.Memlet(f"s[{index}]")},
                "o = 2 * v",
                {"o": dace.Memlet(f"{name}[i]")},
                schedule=dace.ScheduleType.GPU_Device if source == "device" else dace.ScheduleType.Default,
                external_edges=True,
            )
    node = NODES[kind]()
    if kind in TAKES_BETA:
        # A wired scalar multiplies the property of a composed coefficient and replaces the property of the others
        node.beta = int("_beta" in node.composed_coefficients) if beta == "both" else beta
    node.implementation = None if kind in ("einsum", "matmul") else implementation
    if kind == "einsum":
        node.einsum_str = "ij,jk->ik"
        node.add_in_connector("a")
        node.add_in_connector("b")
        node.add_out_connector("c")
    elif kind in ("gemv", "gemm") and "_y" not in node.in_connectors and "_c" not in node.in_connectors:
        node.add_in_connector("_y" if kind == "gemv" else "_c", force=True)
    for name in wired:
        node.add_in_connector(f"_{name}")
    state.add_node(node)
    for connector, array in inputs.items():
        state.add_edge(state.add_read(array), None, node, connector, dace.Memlet.from_array(array, sdfg.arrays[array]))
    for name in wired:
        state.add_edge(state.add_read(name), None, node, f"_{name}", dace.Memlet(f"{name}[0]"))
    state.add_edge(
        node,
        out_connector,
        state.add_write(out_array),
        None,
        dace.Memlet.from_array(out_array, sdfg.arrays[out_array]),
    )
    if source != "device" and offload:
        sdfg.apply_gpu_transformations(simplify=False)
    if kind == "matmul":
        # MatMul only specializes: pick the implementation on the Gemm it becomes
        ((matmul, parent),) = [(n, g) for n, g in sdfg.all_nodes_recursive() if isinstance(n, blas.MatMul)]
        matmul.expand(parent)
        (gemm,) = [n for n, g in sdfg.all_nodes_recursive() if isinstance(n, blas.Gemm)]
        gemm.implementation = implementation
    return sdfg


def misplaced_reads(sdfg: dace.SDFG) -> list[str]:
    """Every read of an array from the memory the reading code cannot reach."""
    wrong = []
    for nsdfg in sdfg.all_sdfgs_recursive():
        for edge in nsdfg.all_interstate_edges(recursive=True):
            wrong.extend(
                f"interstate edge of {nsdfg.label} reads {name} on the host"
                for name in edge.data.free_symbols & set(nsdfg.arrays)
                if nsdfg.arrays[name].storage == GPU
            )
        for state in nsdfg.states():
            for node in state.nodes():
                if not isinstance(node, (nodes.Tasklet, nodes.NestedSDFG)):
                    continue
                kernel = is_devicelevel_gpu(nsdfg, state, node)
                for edge in state.in_edges(node):
                    if edge.data.is_empty():
                        continue
                    root = state.memlet_path(edge)[0].src
                    name = root.data if isinstance(root, nodes.AccessNode) else edge.data.data
                    desc = nsdfg.arrays[name]
                    if isinstance(node, nodes.NestedSDFG):
                        inner = node.sdfg.arrays[edge.dst_conn]
                        if not kernel and desc.storage == GPU and inner.storage != GPU:
                            wrong.append(f"{name} is read on the host into {node.label}.{edge.dst_conn}")
                        continue
                    by_pointer = isinstance(node.in_connectors[edge.dst_conn], dace.pointer)
                    # A memlet of several elements reaches host code as a pointer; one element is loaded there
                    loaded = edge.data.subset.num_elements() == 1 and not by_pointer
                    if not kernel and desc.storage == GPU and loaded and node.language == dace.Language.CPP:
                        wrong.append(f"{node.label} dereferences device {name} on the host")
                    host_array = isinstance(desc, dace.data.Array) and not desc.transient and desc.storage in HOST
                    if kernel and host_array:
                        wrong.append(f"kernel {node.label} dereferences host {name}")
    return wrong


@pytest.mark.parametrize("kind,implementation,source,beta", PARAMETERS)
def test_every_scale_is_read_where_it_lives(kind, implementation, source, beta):
    # Code generation sizes per-block buffers by the device, which need not be present here
    with (
        dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"),
        dace.config.set_temporary("compiler", "cuda", "device_multiprocessors", value=1),
    ):
        sdfg = build(kind, implementation, source, beta)
        sdfg.expand_library_nodes()
        sdfg.validate()
        wrong = misplaced_reads(sdfg)
        assert not wrong, wrong
        sdfg.generate_code()


@pytest.mark.parametrize("kind", CASES)
def test_a_host_scale_stays_on_the_host_and_places_nothing(kind):
    offloaded = build(kind, "pure", "host", "both")
    copied = {
        edge.src.data
        for state in offloaded.states()
        for edge in state.edges()
        if isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode)
    }
    assert not copied & set(scale_values(kind, "both")), copied

    # Device operands and host scales: the operands alone say where the node runs
    sdfg = build(kind, "pure", "host", "both", offload=False)
    for name in CASES[kind][0]:
        sdfg.arrays[name].storage = GPU
    infer_types.set_default_schedule_and_storage_types(sdfg, None)
    schedules = {node.schedule for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.LibraryNode)}
    assert schedules == {dace.ScheduleType.GPU_Device}


def run(kind: str, implementation: str, source: str, beta) -> None:
    import cupy  # Deferred: the optional GPU dependency, needed only where a GPU runs this test.

    shapes, out_array, reference = CASES[kind][0], CASES[kind][2][1], CASES[kind][3]
    rng = np.random.default_rng(1)
    values = {name: rng.random(shape) for name, shape in shapes.items()}
    if "S" in values:
        values["S"] = values["S"] + values["S"].T
    scales = scale_values(kind, beta)
    # Without a wired beta the literal one applies; the nodes that take none scale nothing
    literal = 0 if beta == "both" else beta
    expected = reference(values, scales["alpha"], scales.get("beta", literal))

    sdfg = build(kind, implementation, source, beta)
    arguments = {name: value.copy() for name, value in values.items()}
    if source == "host":
        arguments.update({name: np.array([value]) for name, value in scales.items()})
    else:
        arguments["s"] = np.array(list(scales.values())) / 2
    if source == "device":
        arguments = {name: value if name in scales else cupy.asarray(value) for name, value in arguments.items()}
    sdfg(**arguments)
    result = arguments[out_array]
    result = result.get() if source == "device" else result
    np.testing.assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("kind,implementation,source,beta", PARAMETERS)
def test_every_scale_computes_on_the_gpu(kind, implementation, source, beta):
    run(kind, implementation, source, beta)


if __name__ == "__main__":
    for parameters in PARAMETERS:
        test_every_scale_is_read_where_it_lives(*parameters)
        test_every_scale_computes_on_the_gpu(*parameters)
