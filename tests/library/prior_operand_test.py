# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``beta`` scales the value that comes in on the prior operand's connector, whichever memory it is in, and the old value
of the output only without an edge there. The cases of a test share one SDFG, a state each."""

import numpy as np
import pytest

import dace
from dace.libraries.blas.environments.libxsmm import LIBXSMM
from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.blas.nodes.gemv import Gemv
from dace.libraries.blas.nodes.ger import Ger
from dace.libraries.blas.nodes.matmul import MatMul
from dace.libraries.blas.nodes.symm import Symm
from dace.libraries.blas.nodes.symv import Symv
from dace.libraries.blas.nodes.syr2k import Syr2k
from dace.libraries.blas.nodes.syrk import Syrk
from dace.libraries.sparse import CSRMM, CSRMV
from dace.transformation.passes.complex_to_real_pairs import ComplexToRealPairs

ADD = "lambda x, y: x + y"
TYPES = pytest.mark.parametrize("dtype", [dace.float64, dace.complex128], ids=["real", "complex"])
#: Where the value beta scales comes from: no edge, the output's own subset, another array, a stepped window of one, a
#: column-major one, and other elements of the output's array, apart from the output or interleaved with it.
PRIORS = {
    "none": None,
    "output": "C[0:5:2, 0:5]",
    "array": "D[0:3, 0:5]",
    "stepped": "E[1:7:2, 2, 0:5]",
    "fortran": "F[0:3, 0:5]",
    "apart": "C[6:9, 0:5]",
    "interleaved": "C[1:6:2, 0:5]",
}
SHAPES = {"A": (3, 4), "B": (4, 5), "C": (9, 5), "D": (3, 5), "E": (7, 3, 5), "F": (3, 5)}


def taken(memlet: str, data: dict[str, np.ndarray]) -> np.ndarray:
    name, subset = memlet[:-1].split("[")
    parts = (tuple(int(x) for x in part.split(":")) for part in subset.split(","))
    return data[name][tuple(part[0] if len(part) == 1 else slice(*part) for part in parts)]


def random_array(shape, dtype, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.random(shape) + (1j * rng.random(shape) if dtype.is_complex() else 0)
    return values.astype(dtype.as_numpy_dtype())


class Cases:
    """One SDFG with a state per case, whose containers carry the number of the case."""

    def __init__(self, name: str, dtype, storage=dace.StorageType.Default) -> None:
        self.sdfg, self.dtype, self.storage = dace.SDFG(name), dtype, storage
        self.data: dict[str, np.ndarray] = {}
        self.expected: list[tuple[str, str, np.ndarray]] = []

    def add(self, label: str, node, reads: dict, writes: tuple[str, str], shapes: dict, expected, wcr=None) -> None:
        """``expected`` maps the case's arrays, by their names in ``shapes``, to the output array."""
        at = f"_{len(self.expected)}"
        data = {name: random_array(shape, self.dtype, i) for i, (name, shape) in enumerate(shapes.items())}
        state = self.sdfg.add_state_after(self.last, label) if self.expected else self.sdfg.add_state(label)
        self.last = state
        state.add_node(node)
        for name, shape in shapes.items():
            strides = [int(np.prod(shape[:d])) for d in range(len(shape))] if name == "F" else None
            self.sdfg.add_array(name + at, shape, self.dtype, strides=strides, storage=self.storage)
        for connector, memlet in reads.items():
            name = memlet.split("[")[0]
            node.add_in_connector(connector, force=True)
            state.add_edge(state.add_read(name + at), None, node, connector, dace.Memlet(memlet.replace("[", at + "[")))
        connector, memlet = writes
        name = memlet.split("[")[0]
        write = dace.Memlet(memlet.replace("[", at + "["), wcr=wcr)
        state.add_edge(node, connector, state.add_write(name + at), None, write)
        wanted = data[name].copy()
        taken(memlet, {name: wanted})[...] = expected(data)
        self.data |= {key + at: np.asfortranarray(value) if key == "F" else value for key, value in data.items()}
        self.expected.append((label, name + at, wanted))

    def check(self, backend: str = "cpp") -> None:
        self.sdfg.validate()
        with dace.config.set_temporary("compiler", "backend", value=backend):
            self.sdfg(**self.data)
        wrong = []
        for label, name, wanted in self.expected:
            found = self.data[name]
            found = found if isinstance(found, np.ndarray) else found.get()
            if not np.allclose(found, wanted, rtol=1e-12, atol=0):
                wrong.append(f"{label}: off by {np.abs(found - wanted).max():.3g}")
        assert not wrong, wrong


def add_products(cases: Cases, implementation: str | None, node_type: type = Gemm) -> None:
    for beta in (0, 1, 2):
        for prior, memlet in PRIORS.items():
            node = node_type("product", alpha=3, beta=beta)
            for connector in set(node.in_connectors) - {"_a", "_b"}:
                node.remove_in_connector(connector)
            if implementation:
                node.implementation = implementation
            cases.add(
                f"beta{beta}_{prior}",
                node,
                {"_a": "A[0:3, 0:4]", "_b": "B[0:4, 0:5]"} | ({"_c": memlet} if memlet else {}),
                ("_c", "C[0:5:2, 0:5]"),
                SHAPES,
                lambda d, beta=beta, memlet=memlet or PRIORS["output"]: 3 * d["A"] @ d["B"] + beta * taken(memlet, d),
            )


@TYPES
@pytest.mark.parametrize("implementation", ["pure", "rowwise", "OpenBLAS", "Planned", "LIBXSMM", "CuPy"])
def test_gemm(implementation: str, dtype) -> None:
    if implementation == "LIBXSMM" and (dtype.is_complex() or not LIBXSMM.is_installed()):
        pytest.skip("LIBXSMM is not installed, or generates no complex product")
    cases = Cases(f"prior_gemm_{implementation}_{dtype.to_string()}", dtype)
    add_products(cases, implementation)
    cases.check("python" if implementation == "CuPy" else "cpp")


@pytest.mark.gpu
@TYPES
def test_gemm_on_the_gpu(dtype) -> None:
    import cupy

    cases = Cases(f"prior_gemm_cublas_{dtype.to_string()}", dtype, dace.StorageType.GPU_Global)
    add_products(cases, "cuBLAS")
    cases.data = {name: cupy.asarray(value, order="K") for name, value in cases.data.items()}
    cases.check()


@TYPES
def test_matmul(dtype) -> None:
    cases = Cases(f"prior_matmul_{dtype.to_string()}", dtype)
    add_products(cases, None, MatMul)
    for prior, memlet in {"none": None, "output": "w[0:3]", "array": "D[0:3, 1]", "apart": "w[3:6]"}.items():
        cases.add(
            f"vector_{prior}",
            MatMul("product", beta=2),
            {"_a": "A[0:3, 0:4]", "_b": "B[0:4, 0]"} | ({"_c": memlet} if memlet else {}),
            ("_c", "w[0:3]"),
            SHAPES | {"w": (6,)},
            lambda d, memlet=memlet or "w[0:3]": d["A"] @ d["B"][:, 0] + 2 * taken(memlet, d),
        )
    cases.check()


@TYPES
@pytest.mark.parametrize("implementation", ["pure", "OpenBLAS", "CuPy"])
def test_vector_and_symmetric_nodes(implementation: str, dtype) -> None:
    if implementation == "OpenBLAS" and dtype.is_complex():
        pytest.skip("CBLAS has no complex symv")
    cases = Cases(f"prior_others_{implementation}_{dtype.to_string()}", dtype)
    shapes = {"A": (4, 4), "B": (4, 4), "C": (8, 4), "D": (4, 4), "x": (4,), "y": (8,), "z": (8,)}
    low = np.tril(np.ones((4, 4), dtype=bool))

    def symmetric(a: np.ndarray) -> np.ndarray:
        return np.where(low, a, a.T)

    for beta in (0, 1, 2):
        for vector, matrix in (("y[0:4]", "C[0:4, 0:4]"), ("z[0:8:2]", "D[0:4, 0:4]"), ("y[4:8]", "C[4:8, 0:4]")):
            in_y, in_c = (lambda d, v=vector, b=beta: b * taken(v, d)), (lambda d, m=matrix, b=beta: b * taken(m, d))
            at = f"{beta}_{vector[0]}{vector[2]}"
            made = [(Gemv("gemv", beta=beta), {"_A": "A[0:4, 0:4]", "_x": "x[0:4]", "_y": vector}, ("_y", "y[0:4]"))]
            wanted = [lambda d, f=in_y: d["A"] @ d["x"] + f(d)]
            made.append((Ger("ger"), {"_A": matrix, "_x": "x[0:4]", "_y": "z[0:4]"}, ("_res", "C[0:4, 0:4]")))
            wanted.append(lambda d, m=matrix: np.outer(d["x"], d["z"][:4]) + taken(m, d))
            if implementation != "CuPy":  # the nodes with a CuPy expansion are the two above
                made += [
                    (
                        Symv("symv", beta=beta),
                        {"_A": "A[0:4, 0:4]", "_x": "x[0:4]", "_yin": vector},
                        ("_yout", "y[0:4]"),
                    ),
                    (
                        Symm("symm", beta=beta),
                        {"_A": "A[0:4, 0:4]", "_B": "B[0:4, 0:4]", "_Cin": matrix},
                        ("_Cout", "C[0:4, 0:4]"),
                    ),
                    (Syrk("syrk", beta=beta), {"_A": "A[0:4, 0:4]", "_Cin": matrix}, ("_Cout", "C[0:4, 0:4]")),
                    (
                        Syr2k("syr2k", beta=beta),
                        {"_A": "A[0:4, 0:4]", "_B": "B[0:4, 0:4]", "_Cin": matrix},
                        ("_Cout", "C[0:4, 0:4]"),
                    ),
                ]
                wanted += [
                    lambda d, f=in_y: symmetric(d["A"]) @ d["x"] + f(d),
                    lambda d, f=in_c: symmetric(d["A"]) @ d["B"] + f(d),
                    lambda d, f=in_c, m=matrix: np.where(low, d["A"] @ d["A"].T + f(d), taken(m, d)),
                    lambda d, f=in_c, m=matrix: np.where(
                        low, d["A"] @ d["B"].T + d["B"] @ d["A"].T + f(d), taken(m, d)
                    ),
                ]
            for (node, reads, writes), value in zip(made, wanted):
                node.implementation = implementation
                cases.add(f"{node.label}_{at}", node, reads, writes, shapes, value)
    cases.check("python" if implementation == "CuPy" else "cpp")


@pytest.mark.parametrize("implementation", ["pure", "OpenBLAS"])
def test_an_operand_read_from_the_old_output_is_read_before_the_copy(implementation: str) -> None:
    """``C = f(C) @ B + 2 * D``: the copy of ``D`` into ``C`` comes after ``f`` has read ``C``."""
    sdfg = dace.SDFG(f"prior_order_{implementation}")
    for name in "BCD":
        sdfg.add_array(name, (4, 4), dace.float64)
    sdfg.add_transient("T", (4, 4), dace.float64)
    state = sdfg.add_state()
    made = state.add_access("T")
    point = {"i": "0:4", "j": "0:4"}
    reads, writes = {"c": dace.Memlet("C[i, j]")}, {"t": dace.Memlet("T[i, j]")}
    state.add_mapped_tasklet("f", point, reads, "t = c + 1", writes, output_nodes={"T": made}, external_edges=True)
    node = Gemm("gemm", beta=2)
    node.implementation = implementation
    state.add_edge(made, None, node, "_a", dace.Memlet("T[0:4, 0:4]"))
    state.add_edge(state.add_read("B"), None, node, "_b", dace.Memlet("B[0:4, 0:4]"))
    state.add_edge(state.add_read("D"), None, node, "_c", dace.Memlet("D[0:4, 0:4]"))
    state.add_edge(node, "_c", state.add_write("C"), None, dace.Memlet("C[0:4, 0:4]"))
    b, c, d = (random_array((4, 4), dace.float64, seed) for seed in range(3))
    expected = (c + 1) @ b + 2 * d
    sdfg(B=b, C=c, D=d)
    np.testing.assert_allclose(c, expected, rtol=1e-12)


def filled_first(state: dace.SDFGState, name: str, value: float) -> dace.nodes.AccessNode:
    """The access node of ``name`` after a map that stores ``value`` in every element of it."""
    shape = state.sdfg.arrays[name].shape
    point = {f"i{d}": f"0:{size}" for d, size in enumerate(shape)}
    written = {"o": dace.Memlet(f"{name}[{', '.join(point)}]")}
    filled = state.add_access(name)
    fill = f"o = {value}"
    state.add_mapped_tasklet("fill", point, {}, fill, written, output_nodes={name: filled}, external_edges=True)
    return filled


@pytest.mark.parametrize("in_map", [False, True])
@pytest.mark.parametrize("node_type", [Gemm, Gemv])
def test_a_value_beta_drops_is_still_written_before_the_node(node_type: type, in_map: bool) -> None:
    """A map fills the output and beta is 0: the node does not read the fill, but overwrites it."""
    sdfg = dace.SDFG(f"prior_order_{node_type.__name__}_{int(in_map)}")
    state = sdfg.add_state()
    window = "b, 0:64" if in_map else "0:64"
    matrix, out = (node_type is Gemm), "_c" if node_type is Gemm else "_y"
    for name in "ABC":
        shape = [4] * in_map + [64] * (2 if matrix or name == "A" else 1)
        sdfg.add_array(name, shape, dace.float64)
    node = node_type("product")
    node.implementation = "pure"
    state.add_node(node)
    node.add_in_connector(out, force=True)
    scope = state.add_map("batch", {"b": "0:4"}) if in_map else None
    operands = {"_a" if matrix else "_A": state.add_read("A"), "_b" if matrix else "_x": state.add_read("B")}
    for connector, read in (operands | {out: filled_first(state, "C", 7.0)}).items():
        subset = window if len(sdfg.arrays[read.data].shape) == 1 + in_map else f"{window}, 0:64"
        path = [read, scope[0], node] if scope else [read, node]
        state.add_memlet_path(*path, dst_conn=connector, memlet=dace.Memlet(f"{read.data}[{subset}]"))
    path = [node, scope[1], state.add_write("C")] if scope else [node, state.add_write("C")]
    subset = f"{window}, 0:64" if matrix else window
    state.add_memlet_path(*path, src_conn=out, memlet=dace.Memlet(f"C[{subset}]"))

    node.expand(state)

    [fill] = [n for n in state.nodes() if isinstance(n, dace.nodes.MapExit) and n.map.label == "fill_map"]
    [product] = [n for n in state.nodes() if isinstance(n, dace.nodes.NestedSDFG)]
    assert product in {edge.dst for edge in state.edge_bfs(fill)}
    a, b, c = (random_array(sdfg.arrays[name].shape, dace.float64, seed) for seed, name in enumerate("ABC"))
    sdfg(A=a, B=b, C=c)
    np.testing.assert_allclose(c, a @ b if matrix else (a @ b[..., None])[..., 0], rtol=1e-12)


def test_a_complex_product_keeps_the_order_of_a_value_beta_drops() -> None:
    sdfg = product_after_a_fill(Gemm("product"), "_a", "_b", "_c", dace.complex128)
    assert ComplexToRealPairs().apply_pass(sdfg, {}) is not None
    [state] = sdfg.states()
    [fill] = [n for n in state.nodes() if isinstance(n, dace.nodes.MapExit)]
    behind = {edge.dst for edge in state.edge_bfs(fill)}
    assert all(n in behind for n in state.nodes() if isinstance(n, Gemm))


def product_after_a_fill(node, a: str, b: str, c: str, dtype) -> dace.SDFG:
    """``C = 7``, then ``node`` writes its product of ``A`` and ``B`` to ``C``, which it also has as an input."""
    sdfg = dace.SDFG(f"after_a_fill_{type(node).__name__}")
    for name in "ABC":
        sdfg.add_array(name, (8, 8), dtype)
    state = sdfg.add_state()
    state.add_node(node)
    node.add_in_connector(c, force=True)
    for connector, read in ((a, state.add_read("A")), (b, state.add_read("B")), (c, filled_first(state, "C", 7.0))):
        state.add_edge(read, None, node, connector, dace.Memlet(f"{read.data}[0:8, 0:8]"))
    state.add_edge(node, "_c", state.add_write("C"), None, dace.Memlet("C[0:8, 0:8]"))
    return sdfg


@pytest.mark.parametrize("node_type", [CSRMM, CSRMV])
def test_a_sparse_product_adds_to_what_was_written_before(node_type: type) -> None:
    """``C = 7``, then ``C = I @ B + C`` in place: the expansion drops the input and keeps its order."""
    sdfg = dace.SDFG(f"after_a_fill_{node_type.__name__}")
    columns = [64] if node_type is CSRMM else []
    for name, shape, dtype in (
        ("vals", [64], dace.float64),
        ("rows", [65], dace.int32),
        ("cols", [64], dace.int32),
        ("B", [64, *columns], dace.float64),
        ("C", [64, *columns], dace.float64),
    ):
        sdfg.add_array(name, shape, dtype)
    state = sdfg.add_state()
    node = node_type("product", beta=1.0)
    node.implementation = "pure"
    reads = {"_a_vals": "vals", "_a_rows": "rows", "_a_cols": "cols", "_b": "B"}
    for connector, read in (
        {c: state.add_read(n) for c, n in reads.items()} | {"_cin": filled_first(state, "C", 7.0)}
    ).items():
        state.add_edge(read, None, node, connector, dace.Memlet.from_array(read.data, sdfg.arrays[read.data]))
    state.add_edge(node, "_c", state.add_write("C"), None, dace.Memlet.from_array("C", sdfg.arrays["C"]))

    node.expand(state)

    [fill] = [n for n in state.nodes() if isinstance(n, dace.nodes.MapExit) and n.map.label == "fill_map"]
    [product] = [n for n in state.nodes() if isinstance(n, dace.nodes.NestedSDFG)]
    assert product in {edge.dst for edge in state.edge_bfs(fill)}
    b, c = random_array([64, *columns], dace.float64, 0), np.zeros([64, *columns])
    identity = {"rows": np.arange(65, dtype=np.int32), "cols": np.arange(64, dtype=np.int32), "vals": np.ones(64)}
    sdfg(**identity, B=b, C=c)
    np.testing.assert_allclose(c, b + 7, rtol=1e-12)


def test_a_product_in_a_parallel_map_and_a_real_value_for_a_complex_output() -> None:
    sdfg = dace.SDFG("prior_in_map")
    for name, dtype in (("A", dace.complex128), ("B", dace.complex128), ("C", dace.complex128), ("D", dace.float64)):
        sdfg.add_array(name, (20, 4, 4), dtype)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("batch", {"b": "0:20"}, schedule=dace.ScheduleType.CPU_Multicore)
    node = Gemm("gemm", beta=2)
    node.implementation = "OpenBLAS"
    for connector, name in (("_a", "A"), ("_b", "B"), ("_c", "D")):
        memlet = dace.Memlet(f"{name}[b, 0:4, 0:4]")
        state.add_memlet_path(state.add_read(name), entry, node, dst_conn=connector, memlet=memlet)
    state.add_memlet_path(node, exit_node, state.add_write("C"), src_conn="_c", memlet=dace.Memlet("C[b, 0:4, 0:4]"))
    a, b, c = (random_array((20, 4, 4), dace.complex128, seed) for seed in range(3))
    d = random_array((20, 4, 4), dace.float64, 3)
    sdfg(A=a, B=b, C=c, D=d)
    np.testing.assert_allclose(c, a @ b + 2 * d, rtol=1e-12)


@pytest.mark.parametrize("node_type", [Gemm, MatMul])
def test_complex_products_over_pairs(node_type: type) -> None:
    """``ComplexToRealPairs`` splits the product into real ones, the first of which takes the value beta scales."""
    cases = Cases(f"prior_pairs_{node_type.__name__}", dace.complex128)
    add_products(cases, None, node_type)
    for node, _ in cases.sdfg.all_nodes_recursive():
        if isinstance(node, Gemm):
            node.implementation = None
    assert ComplexToRealPairs().apply_pass(cases.sdfg, {}) is not None
    for node, _ in cases.sdfg.all_nodes_recursive():
        if isinstance(node, Gemm):
            node.implementation = "pure"
    # The parts of each element are neighbours in memory, in a column-major array too
    pairs = {name: np.stack([value.real, value.imag], axis=-1) for name, value in cases.data.items()}
    for name in pairs:
        if name.startswith("F"):
            pairs[name] = np.moveaxis(pairs[name], -1, 0).ravel(order="F").copy()
    cases.sdfg(**pairs)
    wrong = [
        label
        for label, name, wanted in cases.expected
        if not np.allclose(pairs[name][..., 0] + 1j * pairs[name][..., 1], wanted, rtol=1e-12)
    ]
    assert not wrong, wrong


@pytest.mark.parametrize("node_type", [Gemm, MatMul])
def test_a_resolution_folds_the_whole_value(node_type: type) -> None:
    """``C = max(C, A @ B + beta * D)``, and a sum, for a value that comes in on an edge."""
    cases = Cases(f"prior_wcr_{node_type.__name__}", dace.float64)
    folds = {"sum": (ADD, np.add), "max": ("lambda x, y: max(x, y)", np.maximum)}
    for name, (wcr, fold) in folds.items():
        for beta, memlet in ((0, None), (2, "D[0:3, 0:5]"), (2, "C[0:5:2, 0:5]")):
            node = node_type("product", beta=beta)
            cases.add(
                f"{name}_{beta}_{(memlet or 'none')[0]}",
                node,
                {"_a": "A[0:3, 0:4]", "_b": "B[0:4, 0:5]"} | ({"_c": memlet} if memlet else {}),
                ("_c", "C[0:5:2, 0:5]"),
                SHAPES,
                lambda d, fold=fold, beta=beta, memlet=memlet: fold(
                    d["C"][0:5:2], d["A"] @ d["B"] + (beta * taken(memlet, d) if memlet else 0)
                ),
                wcr=wcr,
            )
    cases.check()


@pytest.mark.parametrize("node_type", [Gemm, MatMul, BatchedMatMul])
def test_a_resolution_and_beta_on_the_same_old_value_are_refused(node_type: type) -> None:
    sdfg = dace.SDFG(f"prior_twice_{node_type.__name__}")
    batch = "0:2, " if node_type is BatchedMatMul else ""
    for name in "ABC":
        sdfg.add_array(name, (2, 3, 3) if batch else (3, 3), dace.float64)
    state = sdfg.add_state()
    node = node_type("product")
    node.beta = 2
    state.add_edge(state.add_read("A"), None, node, "_a", dace.Memlet(f"A[{batch}0:3, 0:3]"))
    state.add_edge(state.add_read("B"), None, node, "_b", dace.Memlet(f"B[{batch}0:3, 0:3]"))
    state.add_edge(node, "_c", state.add_write("C"), None, dace.Memlet(f"C[{batch}0:3, 0:3]", wcr=ADD))
    with pytest.raises(ValueError, match="product.*beta scales the output C"):
        sdfg.expand_library_nodes()


def test_products_added_from_a_parallel_map_lose_none() -> None:
    """``C += A[p] @ B[p]`` for every ``p`` of a parallel map: the sums conflict, so each is folded atomically."""
    sdfg = dace.SDFG("prior_conflict")
    sdfg.add_array("A", (200, 4, 4), dace.float64)
    sdfg.add_array("B", (200, 4, 4), dace.float64)
    sdfg.add_array("C", (4, 4), dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("terms", {"p": "0:200"}, schedule=dace.ScheduleType.CPU_Multicore)
    node = MatMul("product")
    state.add_memlet_path(state.add_read("A"), entry, node, dst_conn="_a", memlet=dace.Memlet("A[p, 0:4, 0:4]"))
    state.add_memlet_path(state.add_read("B"), entry, node, dst_conn="_b", memlet=dace.Memlet("B[p, 0:4, 0:4]"))
    written = dace.Memlet("C[0:4, 0:4]", wcr=ADD)
    state.add_memlet_path(node, exit_node, state.add_write("C"), src_conn="_c", memlet=written)
    a, b = random_array((200, 4, 4), dace.float64, 0), random_array((200, 4, 4), dace.float64, 1)
    c = random_array((4, 4), dace.float64, 2)
    expected = c + (a @ b).sum(axis=0)
    sdfg(A=a, B=b, C=c)
    np.testing.assert_allclose(c, expected, rtol=1e-12)


def test_host_and_device_memory_do_not_mix() -> None:
    sdfg = dace.SDFG("prior_two_memories")
    for name in "ABCD":
        storage = dace.StorageType.Default if name == "D" else dace.StorageType.GPU_Global
        sdfg.add_array(name, (3, 3), dace.float64, storage=storage)
    state = sdfg.add_state()
    node = Gemm("product", beta=2)
    node.implementation = "cuBLAS"
    for connector, name in (("_a", "A"), ("_b", "B"), ("_c", "D")):
        state.add_edge(state.add_read(name), None, node, connector, dace.Memlet(f"{name}[0:3, 0:3]"))
    state.add_edge(node, "_c", state.add_write("C"), None, dace.Memlet("C[0:3, 0:3]"))
    with pytest.raises(ValueError, match="product: D on _c and C are not both in GPU memory"):
        node.expand(state)


if __name__ == "__main__":
    pytest.main([__file__])
