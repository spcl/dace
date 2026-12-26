# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The ``TBLIS`` Einsum expansion: one TBLIS call per contraction BLAS does not serve, a refusal for the rest."""

import subprocess
import sys

import numpy as np
import pytest

import dace
from dace.frontend.common.einsum import EinsumParser
from dace.libraries.blas.nodes.einsum import Einsum
from dace.libraries.linalg.environments.tblis import TBLIS

SIZES = {"a": 3, "b": 4, "i": 5, "j": 6, "k": 7, "l": 2, "s": 6}

#: einsum -> whether TBLIS takes it (``False``: a GEMM, GEMV, DOT or in-order reduction ``specialize`` serves)
CASES = {
    "sj,j->j": True,
    "ijk,jl->ikl": True,
    "aij,bj->abi": True,
    "ij,ij->i": True,
    "ij->ji": True,
    "ijk->ki": True,
    "ij,jk->ik": False,
    "bij,bj->bi": False,
    "ijk->ik": False,
}


def einsum_sdfg(spec: str, beta: float, implementation: str) -> tuple[dace.SDFG, list[str], str]:
    lhs, out = spec.split("->")
    terms = lhs.split(",")
    name = "".join(c if c.isalpha() else "_" for c in spec)
    sdfg = dace.SDFG(f"einsum_{implementation.lower()}_{name}_{int(beta)}")
    state = sdfg.add_state()
    node = Einsum("contract")
    node.einsum_str = spec
    node.beta = beta
    node.implementation = implementation
    state.add_node(node)
    for index, term in enumerate(terms):
        sdfg.add_array(f"in{index}", [SIZES[c] for c in term], dace.float64)
        node.add_in_connector(f"_ein{index}")
        memlet = dace.Memlet.from_array(f"in{index}", sdfg.arrays[f"in{index}"])
        state.add_edge(state.add_read(f"in{index}"), None, node, f"_ein{index}", memlet)
    sdfg.add_array("out", [SIZES[c] for c in out], dace.float64)
    node.add_out_connector("_out")
    state.add_edge(node, "_out", state.add_write("out"), None, dace.Memlet.from_array("out", sdfg.arrays["out"]))
    return sdfg, terms, out


def tasklet_code(sdfg: dace.SDFG) -> str:
    return "\n".join(n.code.as_string for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet))


def run_against_numpy(sdfg: dace.SDFG, spec: str, terms: list[str], out: str, beta: float) -> None:
    rng = np.random.default_rng(3)
    inputs = [rng.random([SIZES[c] for c in term]) for term in terms]
    prior = rng.random([SIZES[c] for c in out])
    arguments = {f"in{index}": array for index, array in enumerate(inputs)}
    arguments["out"] = prior.copy()
    sdfg(**arguments)
    np.testing.assert_allclose(arguments["out"], np.einsum(spec, *inputs) + beta * prior, rtol=1e-12)


def test_a_permuted_reduction_is_no_in_order_reduce():
    # Reproducer: specialize lowered ``ijk->ki`` to a Reduce, which keeps the axes in input order (wrong result)
    assert EinsumParser("ijk->ik").is_reduce()
    assert not EinsumParser("ijk->ki").is_reduce()
    sdfg, terms, out = einsum_sdfg("ijk->ki", 0.0, "specialize")
    sdfg.expand_library_nodes()
    assert not any(isinstance(n, dace.libraries.standard.Reduce) for n, parent in sdfg.all_nodes_recursive())
    run_against_numpy(sdfg, "ijk->ki", terms, out, 0.0)


def test_a_stacked_accumulation_sums_its_private_label_then_contracts_through_tblis():
    # Reproducer: ``acc[j] += q[s, j] * t[j]`` expanded to a collapsed map with an atomic add per element
    sdfg, terms, out = einsum_sdfg("sj,j->j", 1.0, "TBLIS")
    sdfg.expand_library_nodes()
    code = tasklet_code(sdfg)
    assert code.index('tblis_tensor_add(NULL, NULL, &A, "sj", &C, "j")') < code.index("tblis_tensor_mult(")
    assert not any(
        e.data.wcr is not None for e, parent in sdfg.all_edges_recursive() if isinstance(e.data, dace.Memlet)
    )
    if TBLIS.is_installed():
        run_against_numpy(sdfg, "sj,j->j", terms, out, 1.0)


TBLIS_TAKES = sorted(spec for spec in CASES if CASES[spec])
BLAS_SERVES = sorted(spec for spec in CASES if not CASES[spec])


@pytest.mark.parametrize("beta", [0.0, 1.0])
@pytest.mark.parametrize("spec", TBLIS_TAKES)
def test_tblis_computes_what_numpy_does(spec: str, beta: float):
    sdfg, terms, out = einsum_sdfg(spec, beta, "TBLIS")
    sdfg.expand_library_nodes()
    assert "tblis_" in tasklet_code(sdfg)
    if TBLIS.is_installed():
        run_against_numpy(sdfg, spec, terms, out, beta)


@pytest.mark.parametrize("beta", [0.0, 1.0])
@pytest.mark.parametrize("spec", BLAS_SERVES)
def test_tblis_refuses_what_blas_serves(spec: str, beta: float):
    sdfg = einsum_sdfg(spec, beta, "TBLIS")[0]
    with pytest.raises(NotImplementedError, match="TBLIS takes a single contraction"):
        sdfg.expand_library_nodes()


@pytest.mark.parametrize("beta", [0.0, 1.0])
@pytest.mark.parametrize("spec", BLAS_SERVES)
def test_specialize_serves_what_tblis_refuses_and_links_no_tblis(spec: str, beta: float):
    sdfg, terms, out = einsum_sdfg(spec, beta, "specialize")
    sdfg.expand_library_nodes()
    assert "tblis_" not in tasklet_code(sdfg)
    # Reproducer: a TBLIS-then-specialize expansion kept the TBLIS environment, so the einsums BLAS serves included
    # tblis.h and failed to build wherever TBLIS is missing
    needed = {
        env for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.CodeNode) for env in n.environments
    }
    assert TBLIS.full_class_path() not in needed, needed
    run_against_numpy(sdfg, spec, terms, out, beta)


#: Imports only LAPACK and BLAS, then expands an Einsum to TBLIS by name.
LAPACK_FIRST = """
import dace.libraries.lapack
from dace.libraries.blas.nodes.einsum import Einsum
import dace
sdfg = dace.SDFG("lapack_first")
sdfg.add_array("a", [4, 4], dace.float64)
sdfg.add_array("b", [4, 4], dace.float64)
sdfg.add_array("c", [4], dace.float64)
state = sdfg.add_state()
node = Einsum("e")
node.einsum_str = "ij,ij->i"
node.add_in_connector("_a"); node.add_in_connector("_b"); node.add_out_connector("_c")
state.add_node(node)
state.add_edge(state.add_read("a"), None, node, "_a", dace.Memlet("a"))
state.add_edge(state.add_read("b"), None, node, "_b", dace.Memlet("b"))
state.add_edge(node, "_c", state.add_write("c"), None, dace.Memlet("c"))
print(node.expand(state, "TBLIS"))
"""


def test_lapack_imports_first_and_einsum_still_finds_tblis():
    # Reproducer: BLAS's einsum imported the linalg environments at load, so ``import dace.libraries.lapack`` first
    # failed with "cannot import name 'Getrf' from partially initialized module"
    done = subprocess.run([sys.executable, "-c", LAPACK_FIRST], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().endswith("TBLIS")


if __name__ == "__main__":
    test_lapack_imports_first_and_einsum_still_finds_tblis()
    test_a_permuted_reduction_is_no_in_order_reduce()
    test_a_stacked_accumulation_sums_its_private_label_then_contracts_through_tblis()
    for coefficient in (0.0, 1.0):
        for case in TBLIS_TAKES:
            test_tblis_computes_what_numpy_does(case, coefficient)
        for case in BLAS_SERVES:
            test_tblis_refuses_what_blas_serves(case, coefficient)
            test_specialize_serves_what_tblis_refuses_and_links_no_tblis(case, coefficient)
