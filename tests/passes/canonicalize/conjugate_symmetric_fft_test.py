# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Real and conjugate-symmetric FFT inputs, read from the HERMITIAN premise by the FFT lowering (QE gamma-point
storage: ``psi`` through ``nl`` at G and its conjugate through ``nlm`` at -G). Declared facts mark them, and
undeclared ones are versioned under an entry check; the expansion reads the premise itself,
so an SDFG that skips canonicalize still expands to the real transforms."""

import numpy as np
import pytest

import dace
import dace.libraries.fft as fftlib
from dace import PremiseKind as P
from dace.libraries.fft.hermitian import mark_hermitian_inputs
from dace.libraries.fft.nodes import FFT, IFFT
from dace.sdfg.state import ConditionalBlock
from dace.transformation.passes.canonicalize.pipeline import canonicalize

B, NPW, NR, N1, N2, N3 = (dace.symbol(name) for name in ("B", "NPW", "NR", "N1", "N2", "N3"))
GRID = (3, 4, 5)


@dace.program
def gamma_exchange(
    psi: dace.complex128[B, NPW],
    nl: dace.int32[NPW],
    nlm: dace.int32[NPW],
    phi: dace.float64[NR],
    fac: dace.float64[NPW],
    out: dace.complex128[B, NPW],
):
    facb = np.zeros(NR, dtype=np.float64)
    facb[nl] = fac
    facb[nlm] = fac
    psic = np.zeros(NR, dtype=np.complex128)
    temp = np.zeros(NR, dtype=np.complex128)
    rhoc = np.zeros(NR, dtype=np.complex128)
    rhocg = np.zeros(NR, dtype=np.complex128)
    vc = np.zeros(NR, dtype=np.complex128)
    vcr = np.zeros(NR, dtype=np.complex128)
    rg = np.zeros(NR, dtype=np.complex128)
    for b in range(B):
        psic[:] = 0.0
        psic[nl] = psi[b, :]
        psic[nlm] = np.conj(psi[b, :])
        temp[:] = np.fft.ifftn(psic.reshape((N3, N2, N1)), axes=(-3, -2, -1)).reshape((NR,))
        rhoc[:] = phi * temp
        rhocg[:] = np.fft.fftn(rhoc.reshape((N3, N2, N1)), axes=(-3, -2, -1)).reshape((NR,))
        vc[:] = facb * rhocg
        vcr[:] = np.fft.ifftn(vc.reshape((N3, N2, N1)), axes=(-3, -2, -1)).reshape((NR,))
        rg[:] = np.fft.fftn((vcr * phi).reshape((N3, N2, N1)), axes=(-3, -2, -1)).reshape((NR,))
        out[b, :] = rg[nl]


def reference(psi, nl, nlm, phi, fac):
    out = np.zeros_like(psi)
    facb = np.zeros(phi.size)
    facb[nl] = fac
    facb[nlm] = fac
    for b in range(psi.shape[0]):
        psic = np.zeros(phi.size, dtype=np.complex128)
        psic[nl] = psi[b]
        psic[nlm] = np.conj(psi[b])
        temp = np.fft.ifftn(psic.reshape(GRID)).ravel()
        vcr = np.fft.ifftn((facb * np.fft.fftn((phi * temp).reshape(GRID)).ravel()).reshape(GRID)).ravel()
        out[b] = np.fft.fftn((vcr * phi).reshape(GRID)).ravel()[nl]
    return out


def half_grid() -> tuple[np.ndarray, np.ndarray]:
    """One grid point of every +-G pair (G = -G once), and the point of -G."""
    flat = np.arange(int(np.prod(GRID)))
    neg = np.ravel_multi_index(tuple(-i % n for i, n in zip(np.unravel_index(flat, GRID), GRID)), GRID)
    keep = flat <= neg
    return flat[keep].astype(np.int32), neg[keep].astype(np.int32)


def gamma_data(rng: np.random.Generator) -> dict[str, np.ndarray]:
    nl, nlm = half_grid()
    psi = rng.standard_normal((2, nl.size)) + 1j * rng.standard_normal((2, nl.size))
    psi[:, nl == nlm] = psi[:, nl == nlm].real
    phi = rng.standard_normal(int(np.prod(GRID)))
    return {"psi": psi, "nl": nl, "nlm": nlm, "phi": phi, "fac": rng.uniform(0.5, 2.0, nl.size)}


def ingested(declared: bool, stages: tuple[str, ...] | None = ("ingest",)) -> dace.SDFG:
    sdfg = gamma_exchange.to_sdfg(simplify=False)
    if declared:
        sdfg.add_premise("psi", P.HERMITIAN(plus="nl", minus="nlm", grid=("N3", "N2", "N1")))
    canonicalize(sdfg, target="cpu", validate=True, stages=stages)
    return sdfg


def transforms(sdfg: dace.SDFG) -> list[tuple[str, bool]]:
    return [
        (type(node).__name__, node.input_real or node.input_hermitian)
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, (FFT, IFFT))
    ]


def run(sdfg: dace.SDFG, data: dict[str, np.ndarray], **outputs: np.ndarray) -> np.ndarray:
    for kind in (fftlib.FFT, fftlib.IFFT):
        kind.default_implementation = "FFTW3"
    try:
        sdfg.expand_library_nodes()
    finally:
        for kind in (fftlib.FFT, fftlib.IFFT):
            kind.default_implementation = "pure"
    out = np.zeros_like(data["psi"])
    sizes = dict(B=2, NPW=data["nl"].size, NR=data["phi"].size, N1=GRID[2], N2=GRID[1], N3=GRID[0])
    sdfg(**{name: value.copy() for name, value in data.items()}, out=out, **outputs, **sizes)
    return out


def test_hermitian_fact_validates_and_round_trips():
    sdfg = gamma_exchange.to_sdfg(simplify=False)
    grid = (N3, N2, N1)
    fact = dace.symbolic.Premise(dace.symbolic.FactKind.HERMITIAN, partners=("nl", "nlm"), grid=grid)
    sdfg.add_premise("psi", P.HERMITIAN(plus="nl", minus="nlm", grid=grid))
    loaded = dace.SDFG.from_json(sdfg.to_json())
    assert loaded.premises("psi") == (fact,)
    loaded.replace_dict({"nlm": "minus"})
    assert loaded.premises("psi")[0].partners == ("nl", "minus")
    with pytest.raises(TypeError, match="missing a required argument"):
        sdfg.add_premise("phi", P.HERMITIAN)
    with pytest.raises(dace.symbolic.InconsistentPremisesError):
        sdfg.add_premise("phi", P.HERMITIAN(plus="nl", minus="x", grid=grid))


def test_a_declared_premise_runs_every_transform_real():
    sdfg = ingested(declared=True)
    assert transforms(sdfg) == [("IFFT", True), ("FFT", True), ("IFFT", True), ("FFT", True)]
    assert not any(isinstance(block, ConditionalBlock) for block in sdfg.nodes())


def test_a_guarded_premise_checks_at_entry_and_versions_each_call():
    """Reproducer (qe_vexx_gamma at L, GH200): versioning the band loop on the check kept the loop sequential in both
    copies, 2x slower than no premise; the version now sits at each FFT call and the loops stay as they are."""
    sdfg = ingested(declared=False)
    assert sdfg.start_block.label == "hermitian_check"
    assumed = [e.data.assignments for e in sdfg.edges() if "hermitian_violations" in e.data.assignments]
    assert assumed == [{"hermitian_violations": "hermitian_violations_count"}]
    assert not any(isinstance(block, ConditionalBlock) for block in sdfg.nodes())
    assert transforms(sdfg) == [("IFFT", True), ("FFT", True), ("IFFT", True), ("FFT", True)]
    guards = [node.premise_guard for node, parent in sdfg.all_nodes_recursive() if isinstance(node, (FFT, IFFT))]
    assert guards == ["hermitian_violations"] * 4


def expanded(sdfg: dace.SDFG) -> dace.SDFG:
    """``sdfg`` with every library node expanded through the FFTW3 vendor path."""
    for kind in (fftlib.FFT, fftlib.IFFT):
        kind.default_implementation = "FFTW3"
    try:
        sdfg.expand_library_nodes()
    finally:
        for kind in (fftlib.FFT, fftlib.IFFT):
            kind.default_implementation = "pure"
    return sdfg


def test_the_expansion_runs_real_transforms_from_ingest_marks():
    labels = [nested.label for nested in expanded(ingested(declared=True)).all_sdfgs_recursive()]
    assert any("r2c" in label for label in labels)
    assert any("c2r" in label for label in labels)
    assert not any("checked" in label for label in labels)


def test_the_expansion_versions_guarded_calls_from_ingest_marks():
    sdfg = expanded(ingested(declared=False))
    assert any("checked" in nested.label for nested in sdfg.all_sdfgs_recursive())


@pytest.mark.fftw
@pytest.mark.parametrize("declared", [True, False])
def test_the_real_transforms_match_numpy(declared: bool):
    data = gamma_data(np.random.default_rng(3))
    got = run(ingested(declared=declared, stages=None), data)
    np.testing.assert_allclose(got, reference(**data), atol=1e-11)


@pytest.mark.fftw
@pytest.mark.parametrize("bad", [False, True])
def test_the_entry_check_counts_violations_after_canonicalize(bad: bool):
    """Reproducer: the check's ``if violated: b = 1`` count lost its WCR in canonicalize and summed unset privates, so
    gamma data took the complex fallback."""
    data = gamma_data(np.random.default_rng(4))
    if bad:
        data["nl"][2], data["nlm"][2] = data["nlm"][1], data["nl"][1]
    sdfg = ingested(declared=False, stages=None)
    sdfg.add_array("count", [1], dace.int64)
    (last,) = [block for block in sdfg.nodes() if sdfg.out_degree(block) == 0]
    probe = sdfg.add_state_after(last, "probe")
    tasklet = probe.add_tasklet("probe", {}, {"o"}, "o = hermitian_violations")
    probe.add_edge(tasklet, "o", probe.add_write("count"), None, dace.Memlet("count[0]"))
    count = np.full(1, -1, np.int64)
    run(sdfg, data, count=count)
    assert (count[0] > 0) == bad


@pytest.mark.fftw
@pytest.mark.parametrize("violation", ["imaginary_at_g0", "point_hit_twice"])
def test_the_guarded_fallback_runs_data_the_check_rejects(violation: str):
    data = gamma_data(np.random.default_rng(4))
    if violation == "imaginary_at_g0":
        data["psi"][:, 0] += 0.5j  # G = 0 is its own negation: psi there must be real
    else:
        data["nl"][2], data["nlm"][2] = data["nlm"][1], data["nl"][1]  # G of index 2 is -G of index 1
    got = run(ingested(declared=False, stages=None), data)
    np.testing.assert_allclose(got, reference(**data), atol=1e-11)


def inverse_of(name: str, size) -> tuple[dace.SDFG, dace.SDFGState, dace.nodes.AccessNode, IFFT]:
    """An SDFG whose first state is for the writes of the transient ``grid``, which an inverse FFT then reads."""
    sdfg = dace.SDFG(name)
    sdfg.add_transient("grid", [size], dace.complex128)
    sdfg.add_array("out", [size], dace.complex128)
    writes = sdfg.add_state("writes", is_start_block=True)
    state = sdfg.add_state_after(writes, "transform")
    node = IFFT("ifft")
    whole = dace.Memlet(f"grid[0:{size}]"), dace.Memlet(f"out[0:{size}]")
    state.add_edge(state.add_read("grid"), None, node, "_inp", whole[0])
    state.add_edge(node, "_out", state.add_write("out"), None, whole[1])
    return sdfg, writes, writes.add_access("grid"), node


# Reproducer: qe_vexx_k failed in code generation, "'NoneType' object has no attribute 'ndrange'"
def test_an_edge_that_only_orders_the_tasklet_is_not_its_write():
    sdfg, state, grid, node = inverse_of("ordered_fill", 6)
    entry, exit_node = state.add_map("fill", {"k": "0:6"})
    tasklet = state.add_tasklet("one", {}, {"o"}, "o = 1.0")
    state.add_edge(entry, None, tasklet, None, dace.Memlet())
    state.add_edge(tasklet, None, exit_node, None, dace.Memlet())
    state.add_memlet_path(tasklet, exit_node, grid, src_conn="o", memlet=dace.Memlet("grid[k]"))

    assert mark_hermitian_inputs(sdfg) == 1 and node.input_hermitian


@pytest.mark.parametrize("position, symmetric", [("k", True), ("1", False)])
def test_the_write_of_the_grid_decides_and_not_another_output(position: str, symmetric: bool):
    """Zeros with a one at point 1 alone are not conjugate-symmetric, whatever else the tasklet fills."""
    sdfg, state, grid, node = inverse_of(f"two_outputs_{int(symmetric)}", 6)
    sdfg.add_transient("other", [6], dace.float64)
    zero = state.add_mapped_tasklet(
        "zero", {"k": "0:6"}, {}, "o = 0.0", {"o": dace.Memlet("grid[k]")}, external_edges=True
    )[2]
    entry, exit_node = state.add_map("fill", {"k": "0:6"})
    tasklet = state.add_tasklet("ones", {}, {"a", "b"}, "a = 1.0\nb = 1.0")
    state.add_edge(state.out_edges(zero)[0].dst, None, entry, None, dace.Memlet())
    state.add_edge(entry, None, tasklet, None, dace.Memlet())
    state.add_memlet_path(tasklet, exit_node, state.add_access("other"), src_conn="a", memlet=dace.Memlet("other[k]"))
    state.add_memlet_path(tasklet, exit_node, grid, src_conn="b", memlet=dace.Memlet(f"grid[{position}]"))

    assert (mark_hermitian_inputs(sdfg) == 1) == symmetric
    assert node.input_hermitian == symmetric


@pytest.mark.parametrize("position, symmetric", [("k", True), ("NPW - 1 - k", False)])
def test_a_conjugate_stored_at_other_points_is_no_mirror(position: str, symmetric: bool):
    """``grid[minus[k]] = t[k]`` mirrors ``grid[plus[k]] = v[k]`` only where ``t[k]`` is ``conj(v[k])``."""
    sdfg, state, grid, node = inverse_of(f"mirror_{int(symmetric)}", NR)
    sdfg.add_array("v", [NPW], dace.complex128)
    sdfg.add_transient("t", [NPW], dace.complex128)
    for index in ("plus", "minus"):
        sdfg.add_array(index, [NPW], dace.int32)
    sdfg.add_premise("v", P.HERMITIAN(plus="plus", minus="minus", grid=("NR",)))
    params = {"k": "0:NPW"}
    fill = state.add_mapped_tasklet(
        "zero", {"k": "0:NR"}, {}, "o = 0.0", {"o": dace.Memlet("grid[k]")}, external_edges=True
    )[2]
    conj = state.add_mapped_tasklet(
        "conj",
        params,
        {"x": dace.Memlet("v[k]")},
        "o = conj(x)",
        {"o": dace.Memlet(f"t[{position}]")},
        external_edges=True,
    )[2]
    zeroed, t = state.out_edges(fill)[0].dst, state.out_edges(conj)[0].dst
    for index, value, source in (("plus", "v", state.add_read("v")), ("minus", "t", t)):
        entry, exit_node = state.add_map(index, params)
        tasklet = state.add_tasklet(index, {"p", "x"}, {"o"}, "o[p] = x")
        state.add_edge(zeroed, None, entry, None, dace.Memlet())
        state.add_memlet_path(state.add_read(index), entry, tasklet, dst_conn="p", memlet=dace.Memlet(f"{index}[k]"))
        state.add_memlet_path(source, entry, tasklet, dst_conn="x", memlet=dace.Memlet(f"{value}[k]"))
        state.add_memlet_path(
            tasklet, exit_node, grid, src_conn="o", memlet=dace.Memlet("grid[0:NR]", volume=1, dynamic=True)
        )

    assert (mark_hermitian_inputs(sdfg) == 1) == symmetric
    assert node.input_hermitian == symmetric


if __name__ == "__main__":
    test_hermitian_fact_validates_and_round_trips()
    test_a_declared_premise_runs_every_transform_real()
    test_a_guarded_premise_checks_at_entry_and_versions_each_call()
    test_the_expansion_runs_real_transforms_from_ingest_marks()
    test_the_expansion_versions_guarded_calls_from_ingest_marks()
    test_the_real_transforms_match_numpy(True)
    test_the_real_transforms_match_numpy(False)
    test_the_entry_check_counts_violations_after_canonicalize(False)
    test_the_entry_check_counts_violations_after_canonicalize(True)
    test_the_guarded_fallback_runs_data_the_check_rejects("imaginary_at_g0")
    test_the_guarded_fallback_runs_data_the_check_rejects("point_hit_twice")
    test_an_edge_that_only_orders_the_tasklet_is_not_its_write()
    for at, expected in [("k", True), ("1", False)]:
        test_the_write_of_the_grid_decides_and_not_another_output(at, expected)
    for at, expected in [("k", True), ("NPW - 1 - k", False)]:
        test_a_conjugate_stored_at_other_points_is_no_mirror(at, expected)
