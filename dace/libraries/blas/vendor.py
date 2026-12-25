# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The CPU (CBLAS) and GPU (cuBLAS, hipBLAS) expansions every vendor-backed BLAS node shares."""

from collections.abc import Callable

from dace import library
from dace.libraries import hip_dialect
from dace.libraries.blas import environments
from dace.transformation.transformation import ExpandTransformation


def vendor_expansion(
    name: str, environment: type, gpu_environment: type | None, call: Callable, unsupported: Callable
) -> type[ExpandTransformation]:
    """One vendor expansion: validates the node, refuses what ``unsupported(node, state, sdfg, gpu_environment)``
    reports, and returns ``call(node, state, sdfg, gpu_environment)``."""

    def expansion(node, parent_state, parent_sdfg, **kwargs):
        node.validate(parent_sdfg, parent_state)
        expansion_class.require_supported(node, parent_state, parent_sdfg)
        return call(node, parent_state, parent_sdfg, gpu_environment)

    def reason(node, state, sdfg):
        return unsupported(node, state, sdfg, gpu_environment)

    attributes = {
        "environments": [environment],
        "expansion": staticmethod(expansion),
        "unsupported": staticmethod(reason),
        "__module__": call.__module__,
    }
    expansion_class = library.expansion(type(name, (ExpandTransformation,), attributes))
    return expansion_class


def vendor_expansions(node_name: str, call: Callable, unsupported: Callable) -> dict[str, type[ExpandTransformation]]:
    """The OpenBLAS, MKL, cuBLAS and hipBLAS expansions of a node, each validating the node and returning
    ``call(node, state, sdfg, gpu_environment)``; the CPU libraries get ``None``, as both are CBLAS. An expansion
    raises on what ``unsupported(node, state, sdfg, gpu_environment)`` reports. hipBLAS is the cuBLAS expansion
    renamed; rocBLAS is its older name."""
    backends = {
        "OpenBLAS": (environments.openblas.OpenBLAS, False),
        "MKL": (environments.intel_mkl.IntelMKL, False),
        "cuBLAS": (environments.cublas.cuBLAS, True),
    }
    expansions = {}
    for implementation, (environment, gpu) in backends.items():
        name = f"Expand{node_name}{implementation[0].upper()}{implementation[1:]}"
        expansions[implementation] = vendor_expansion(
            name, environment, environment if gpu else None, call, unsupported
        )
    expansions["hipBLAS"] = hip_dialect.hip_expansion(
        f"Expand{node_name}HipBLAS", expansions["cuBLAS"], environments.hipblas.hipBLAS, hip_dialect.BLAS
    )
    expansions["rocBLAS"] = expansions["hipBLAS"]
    return expansions
