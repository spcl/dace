# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Real and conjugate-symmetric FFT inputs, read from the HERMITIAN premise by the FFT lowering (QE gamma-point
storage: ``psi`` through ``nl`` at G and its conjugate through ``nlm`` at -G). Declared facts mark them, guards
version the loop under an entry check, and without either they stay complex; the expansion reads the premise itself,
so an SDFG that skips canonicalize still expands to the real transforms."""

import numpy as np
import pytest

import dace
import dace.libraries.fft as fftlib
from dace.libraries.fft.nodes import FFT, IFFT
from dace.sdfg.state import ConditionalBlock, LoopRegion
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


def ingested(declared: bool, guards: bool, stages: tuple[str, ...] | None = ("ingest",)) -> dace.SDFG:
    sdfg = gamma_exchange.to_sdfg(simplify=False)
    if declared:
        grid = tuple(dace.symbolic.pystr_to_symbolic(n) for n in ("N3", "N2", "N1"))
        fact = dace.symbolic.Premise(dace.symbolic.PremiseKind.HERMITIAN, partners=("nl", "nlm"), grid=grid)
        sdfg.add_data_assumption("psi", fact)
    with dace.config.set_temporary("optimizer", "canonicalization", "guards", value=guards):
        canonicalize(sdfg, target="cpu", validate=True, stages=stages)
    return sdfg


def loop_count(sdfg: dace.SDFG) -> int:
    return sum(isinstance(region, LoopRegion) for region in sdfg.all_control_flow_regions(recursive=True))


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
    fact = dace.symbolic.Premise(dace.symbolic.PremiseKind.HERMITIAN, partners=("nl", "nlm"), grid=grid)
    sdfg.add_data_assumption("psi", fact)
    loaded = dace.SDFG.from_json(sdfg.to_json())
    assert loaded.data_assumptions("psi") == (fact,)
    loaded.replace_dict({"nlm": "minus"})
    assert loaded.data_assumptions("psi")[0].partners == ("nl", "minus")
    with pytest.raises(dace.symbolic.InconsistentAssumptionsError):
        sdfg.add_data_assumption("phi", dace.symbolic.Premise(dace.symbolic.PremiseKind.HERMITIAN))
    with pytest.raises(dace.symbolic.InconsistentAssumptionsError):
        sdfg.add_data_assumption(
            "phi", dace.symbolic.Premise(dace.symbolic.PremiseKind.HERMITIAN, partners=("nl", "x"), grid=grid)
        )


def test_a_declared_premise_runs_every_transform_real():
    sdfg = ingested(declared=True, guards=False)
    assert transforms(sdfg) == [("IFFT", True), ("FFT", True), ("IFFT", True), ("FFT", True)]
    assert not any(isinstance(block, ConditionalBlock) for block in sdfg.nodes())


def test_without_facts_or_guards_every_transform_stays_complex():
    sdfg = ingested(declared=False, guards=False)
    assert [flag for kind, flag in transforms(sdfg)] == [False] * 4


def test_a_guarded_premise_checks_at_entry_and_versions_each_call():
    """Reproducer (qe_vexx_gamma at L, GH200): versioning the band loop on the check kept the loop sequential in both
    copies, 2x slower than no premise; the version now sits at each FFT call and the loops stay as they are."""
    sdfg = ingested(declared=False, guards=True)
    assert sdfg.start_block.label == "hermitian_check"
    assumed = [e.data.assignments for e in sdfg.edges() if "hermitian_violations" in e.data.assignments]
    assert assumed == [{"hermitian_violations": "hermitian_violations_count"}]
    assert not any(isinstance(block, ConditionalBlock) for block in sdfg.nodes())
    assert loop_count(sdfg) == loop_count(ingested(declared=False, guards=False))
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
    labels = [nested.label for nested in expanded(ingested(declared=True, guards=False)).all_sdfgs_recursive()]
    assert any("r2c" in label for label in labels)
    assert any("c2r" in label for label in labels)
    assert not any("checked" in label for label in labels)


def test_the_expansion_versions_guarded_calls_from_ingest_marks():
    sdfg = expanded(ingested(declared=False, guards=True))
    assert any("checked" in nested.label for nested in sdfg.all_sdfgs_recursive())


@pytest.mark.fftw
@pytest.mark.parametrize("declared", [True, False])
def test_the_real_transforms_match_numpy(declared: bool):
    data = gamma_data(np.random.default_rng(3))
    got = run(ingested(declared=declared, guards=not declared, stages=None), data)
    np.testing.assert_allclose(got, reference(**data), atol=1e-11)


@pytest.mark.fftw
@pytest.mark.parametrize("bad", [False, True])
def test_the_entry_check_counts_violations_after_canonicalize(bad: bool):
    """Reproducer: the check's ``if violated: b = 1`` count lost its WCR in canonicalize and summed unset privates, so
    gamma data took the complex fallback."""
    data = gamma_data(np.random.default_rng(4))
    if bad:
        data["nl"][2], data["nlm"][2] = data["nlm"][1], data["nl"][1]
    sdfg = ingested(declared=False, guards=True, stages=None)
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
    got = run(ingested(declared=False, guards=True, stages=None), data)
    np.testing.assert_allclose(got, reference(**data), atol=1e-11)


if __name__ == "__main__":
    test_hermitian_fact_validates_and_round_trips()
    test_a_declared_premise_runs_every_transform_real()
    test_without_facts_or_guards_every_transform_stays_complex()
    test_a_guarded_premise_checks_at_entry_and_versions_each_call()
    test_the_expansion_runs_real_transforms_from_ingest_marks()
    test_the_expansion_versions_guarded_calls_from_ingest_marks()
    test_the_real_transforms_match_numpy(True)
    test_the_real_transforms_match_numpy(False)
    test_the_entry_check_counts_violations_after_canonicalize(False)
    test_the_entry_check_counts_violations_after_canonicalize(True)
    test_the_guarded_fallback_runs_data_the_check_rejects("imaginary_at_g0")
    test_the_guarded_fallback_runs_data_the_check_rejects("point_hit_twice")
