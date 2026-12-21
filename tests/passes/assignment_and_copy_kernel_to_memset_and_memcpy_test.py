# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for :class:`AssignmentAndCopyKernelToMemsetAndMemcpy`.

Verifies the lifting of in-map memset / element-wise-copy patterns to ``FillLibraryNode``
and ``CopyLibraryNode`` instances, across pure / CPU / CUDA expansion variants.
"""

import copy
import functools

import numpy
import pytest

import dace
from dace import graphlib
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.properties import CodeBlock
from dace.sdfg import infer_types
from dace.sdfg.dealias import convert_legacy_nested_sdfgs
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.assignment_and_copy_kernel_to_memset_and_memcpy import (
    AssignmentAndCopyKernelToMemsetAndMemcpy,
)
from dace.transformation.passes.canonicalize.value_forwarding import ForwardValues

# Global dimension size for all test arrays
DIM_SIZE = 10
D = dace.symbol("D")
EXPANSION_TYPES = ["pure", "CPU", pytest.param("CUDA", marks=pytest.mark.gpu)]


@pytest.fixture
def xp(expansion_type):
    if expansion_type == "CUDA":
        import cupy

        return cupy
    return numpy


def _get_sdfg(
    num_memcpies: int,
    num_memsets: int,
    extra_computation: bool,
    non_zero: bool,
    subset_in_first_dim: bool,
) -> dace.SDFG:
    """Build an SDFG with a configurable number of memcpy/memset map paths,
    optionally adding extra computation, non-zero fills, or a first-dim subset."""

    sdfg = dace.SDFG("main")
    state = sdfg.add_state("memset_memcpy_maps")

    # Define the iteration space of the map (controls which indices are touched)
    map_entry, map_exit = state.add_map(
        name="memcpy_memset_map",
        ndrange={
            "i": dace.subsets.Range([(0, DIM_SIZE - 1, 1)])
            if not subset_in_first_dim
            else dace.subsets.Range([(2, DIM_SIZE - 1, 1)]),
            "j": dace.subsets.Range([(0, DIM_SIZE - 1, 1)]),
        },
    )

    # Select memset value: 0.0 or 1.0 depending on ``non_zero``
    assign_value = "0" if not non_zero else "1"

    # Create each memcpy or memset node
    for i in range(num_memcpies + num_memsets):
        is_memcpy = i < num_memcpies
        ch = chr(ord("A") + i)  # Name arrays alphabetically: A, B, C, ...

        in_name, out_name = f"{ch}_IN", f"{ch}_OUT"

        # Add 2D arrays for input and output
        for name in (in_name, out_name):
            sdfg.add_array(
                name=name,
                shape=(DIM_SIZE, DIM_SIZE),
                dtype=dace.float64,
                transient=False,
            )

        # Build the tasklet: memcpy = pass-through, memset = constant assignment
        tasklet_name = f"{'memcpy' if is_memcpy else 'memset'}_{i}"
        tasklet_code = "_out = _in" if is_memcpy else f"_out = {assign_value}"

        tasklet = state.add_tasklet(
            name=tasklet_name,
            inputs={"_in"} if is_memcpy else set(),
            outputs={"_out"},
            code=tasklet_code,
        )
        tasklet.add_out_connector("_out")

        # Handle input connection for memcpy
        if is_memcpy:
            # Connect array -> map -> tasklet
            state.add_edge(
                state.add_access(in_name),
                None,
                map_entry,
                f"IN_{in_name}",
                dace.memlet.Memlet(
                    f"{in_name}[2:{DIM_SIZE}, 0:{DIM_SIZE}]"
                    if subset_in_first_dim
                    else f"{in_name}[0:{DIM_SIZE}, 0:{DIM_SIZE}]"
                ),
            )
            map_entry.add_in_connector(f"IN_{in_name}")
            map_entry.add_out_connector(f"OUT_{in_name}")
            tasklet.add_in_connector("_in")
            state.add_edge(
                map_entry,
                f"OUT_{in_name}",
                tasklet,
                "_in",
                dace.memlet.Memlet(f"{in_name}[i, j]"),
            )
        else:
            # Memset has no input, only output dependency
            state.add_edge(
                map_entry,
                None,
                tasklet,
                None,
                dace.memlet.Memlet(None),
            )

        # If enabled, add extra computation: double every other result
        if extra_computation and i % 2 == 0:
            sdfg.add_scalar(
                f"tmp_{i}",
                dace.float64,
                storage=dace.dtypes.StorageType.Register,
                transient=True,
            )
            tmp_access = state.add_access(f"tmp_{i}")

            # Store tasklet result in temporary
            state.add_edge(tasklet, "_out", tmp_access, None, dace.memlet.Memlet(f"tmp_{i}[0]"))

            # Add extra tasklet that doubles the value
            extra_tasklet = state.add_tasklet(
                name=f"{tasklet_name}_extra_work",
                inputs={"_in"},
                outputs={"_out"},
                code="_out = 2 * _in",
            )
            extra_tasklet.add_in_connector("_in")
            extra_tasklet.add_out_connector("_out")

            state.add_edge(
                tmp_access,
                None,
                extra_tasklet,
                "_in",
                dace.memlet.Memlet(f"tmp_{i}[0]"),
            )
            state.add_edge(
                extra_tasklet,
                "_out",
                map_exit,
                f"IN_{out_name}",
                dace.memlet.Memlet(f"{out_name}[i, j]"),
            )
        else:
            # Normal write path: tasklet -> map_exit
            state.add_edge(
                tasklet,
                "_out",
                map_exit,
                f"IN_{out_name}",
                dace.memlet.Memlet(f"{out_name}[i, j]"),
            )

        # Final output: map_exit -> output array
        state.add_edge(
            map_exit,
            f"OUT_{out_name}",
            state.add_access(out_name),
            None,
            dace.memlet.Memlet(
                f"{out_name}[2:{DIM_SIZE}, 0:{DIM_SIZE}]"
                if subset_in_first_dim
                else f"{out_name}[0:{DIM_SIZE}, 0:{DIM_SIZE}]"
            ),
        )
        map_exit.add_in_connector(f"IN_{out_name}")
        map_exit.add_out_connector(f"OUT_{out_name}")

    sdfg.validate()
    return sdfg


def _get_num_memcpy_library_nodes(sdfg: dace.SDFG) -> int:
    return sum(isinstance(node, CopyLibraryNode) for node, state in sdfg.all_nodes_recursive())


def _get_num_memset_library_nodes(sdfg: dace.SDFG) -> int:
    return sum(isinstance(node, FillLibraryNode) for node, state in sdfg.all_nodes_recursive())


def _get_num_nested_sdfgs(sdfg: dace.SDFG) -> int:
    return sum(isinstance(node, dace.nodes.NestedSDFG) for node, state in sdfg.all_nodes_recursive())


# FillLibraryNode and CopyLibraryNode use different impl-name vocabularies.
# Tests parametrize on the Memset names; map them to the Copy names here.
_COPY_IMPL_FROM_EXPANSION_TYPE = {
    "pure": "MappedTasklet",
    "CPU": "MemcpyCPU",
    "CUDA": "MemcpyCUDA1D",
}


def _set_lib_node_type(sdfg: dace.SDFG, expansion_type: str):
    for n, g in sdfg.all_nodes_recursive():
        if isinstance(n, CopyLibraryNode):
            n.implementation = _COPY_IMPL_FROM_EXPANSION_TYPE.get(expansion_type, expansion_type)
        elif isinstance(n, FillLibraryNode):
            n.implementation = expansion_type


def set_dtype_to_gpu_if_expansion_type_is_cuda(sdfg: dace.SDFG, expansion_type: str):
    if expansion_type != "CUDA":
        return

    for arr in sdfg.arrays.values():
        if not isinstance(arr, dace.data.Scalar):
            arr.storage = dace.dtypes.StorageType.GPU_Global
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, dace.nodes.NestedSDFG):
                set_dtype_to_gpu_if_expansion_type_is_cuda(node.sdfg, expansion_type)


def temporarily_disable_autoopt_and_serialization(func):

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        orig_autoopt = dace.config.Config.get("optimizer", "autooptimize")
        orig_serialization = dace.config.Config.get("testing", "serialization")
        try:
            dace.config.Config.set("optimizer", "autooptimize", value=False)
            dace.config.Config.set("testing", "serialization", value=False)
            return func(*args, **kwargs)
        finally:
            dace.config.Config.set("optimizer", "autooptimize", value=orig_autoopt)
            dace.config.Config.set("testing", "serialization", value=orig_serialization)

    return wrapper


def _sdfg_from_program(program) -> dace.SDFG:
    # simplify: nested-SDFG simplifications affect pass applicability. The fold reads ``A[i]`` straight into the
    # copy tasklet, as canonicalize does before it runs the lift.
    sdfg = program.to_sdfg()
    sdfg.simplify()
    ForwardValues(scopes=False).apply_pass(sdfg, {})
    return sdfg


def _prepare_sdfg(sdfg: dace.SDFG, expansion_type: str, name_suffix: str = "") -> dace.SDFG:
    suffix = f"_{name_suffix}" if name_suffix else ""
    sdfg.name = sdfg.name + suffix + f"_expansion_type_{expansion_type}"
    set_dtype_to_gpu_if_expansion_type_is_cuda(sdfg, expansion_type)
    return sdfg


def _expand_and_validate(sdfg: dace.SDFG, expansion_type: str):
    _set_lib_node_type(sdfg, expansion_type)
    infer_types.set_default_schedule_and_storage_types(sdfg, None)
    sdfg.expand_library_nodes(recursive=True)
    sdfg.validate()


@dace.program
def double_memset_with_dynamic_connectors(
    kfdia: dace.int32, kidia: dace.int32, llindex3: dace.float64[D, D], zsinksum: dace.float64[D]
):
    for i, j in dace.map[0:D:1, kidia - 1 : kfdia :]:
        llindex3[i, j] = 0.0
    for j in dace.map[kidia - 1 : kfdia : 1]:
        zsinksum[j] = 0.0


@dace.program
def double_memcpy_with_dynamic_connectors(
    kfdia: dace.int32,
    kidia: dace.int32,
    llindex3_in: dace.float64[D, D],
    zsinksum_in: dace.float64[D],
    llindex3_out: dace.float64[D, D],
    zsinksum_out: dace.float64[D],
):
    for i, j in dace.map[0:D:1, kidia - 1 : kfdia :]:
        llindex3_out[i, j] = llindex3_in[i, j]
    for j in dace.map[kidia - 1 : kfdia : 1]:
        zsinksum_out[j] = zsinksum_in[j]


@dace.program
def nested_memset_maps_with_dynamic_connectors(
    kidia: dace.int64, kfdia: dace.int64, llindex: dace.float64[5, 5, D], zsinksum: dace.float64[5, D]
):
    for i in dace.map[0:5]:
        sym_kidia = kidia
        sym_kfdia = kfdia
        for j, k in dace.map[0:5, sym_kidia:sym_kfdia:1]:
            llindex[i, j, k] = 0.0
        for k in dace.map[sym_kidia:sym_kfdia:1]:
            zsinksum[i, k] = 0.0


@dace.program
def nested_memcpy_maps_with_dynamic_connectors(
    kidia: dace.int64,
    kfdia: dace.int64,
    llindex_in: dace.float64[5, 5, D],
    zsinksum_in: dace.float64[5, D],
    llindex_out: dace.float64[5, 5, D],
    zsinksum_out: dace.float64[5, D],
):
    for i in dace.map[0:5]:
        sym_kidia = kidia
        sym_kfdia = kfdia
        for j, k in dace.map[0:5, sym_kidia:sym_kfdia:1]:
            llindex_out[i, j, k] = llindex_in[i, j, k]
        for k in dace.map[sym_kidia:sym_kfdia:1]:
            zsinksum_out[i, k] = zsinksum_in[i, k]


@dace.program
def nested_memcpy_maps_with_dimension_change(
    kidia: dace.int64, kfdia: dace.int64, zcovptot: dace.float64[D], pcovptot: dace.float64[D, D]
):
    for i in range(D):
        sym_kidia = kidia
        sym_kfdia = kfdia
        for j in dace.map[sym_kidia:sym_kfdia]:
            pcovptot[i, j] = zcovptot[j]


@dace.program
def nested_memset_maps_with_dimension_change(kidia: dace.int64, kfdia: dace.int64, pcovptot: dace.float64[D, D]):
    for i in range(D):
        sym_kidia = kidia
        sym_kfdia = kfdia
        for j in dace.map[sym_kidia:sym_kfdia]:
            pcovptot[i, j] = 0.0


@pytest.mark.parametrize("expansion_type", EXPANSION_TYPES)
@temporarily_disable_autoopt_and_serialization
def test_nested_memcpy_maps_with_dimension_change(expansion_type, xp):
    sdfg = _prepare_sdfg(_sdfg_from_program(nested_memcpy_maps_with_dimension_change), expansion_type)
    AssignmentAndCopyKernelToMemsetAndMemcpy(overapproximate_first_dimensions=True).apply_pass(sdfg, {})
    assert _get_num_memcpy_library_nodes(sdfg) == 1
    assert _get_num_memset_library_nodes(sdfg) == 0

    A_IN = xp.random.rand(DIM_SIZE)
    B_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    _expand_and_validate(sdfg, expansion_type)
    sdfg(zcovptot=A_IN, pcovptot=B_IN, kidia=0, kfdia=DIM_SIZE, D=DIM_SIZE)
    assert xp.allclose(A_IN, B_IN)


@pytest.mark.parametrize("expansion_type", EXPANSION_TYPES)
@temporarily_disable_autoopt_and_serialization
def test_nested_memset_maps_with_dimension_change(expansion_type, xp):
    sdfg = _prepare_sdfg(_sdfg_from_program(nested_memset_maps_with_dimension_change), expansion_type)
    AssignmentAndCopyKernelToMemsetAndMemcpy(overapproximate_first_dimensions=True).apply_pass(sdfg, {})
    assert _get_num_memset_library_nodes(sdfg) == 1
    assert _get_num_memcpy_library_nodes(sdfg) == 0

    B_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    _expand_and_validate(sdfg, expansion_type)
    sdfg(pcovptot=B_IN, kidia=0, kfdia=DIM_SIZE, D=DIM_SIZE)
    assert xp.allclose(B_IN, 0.0)


@pytest.mark.parametrize("expansion_type", EXPANSION_TYPES)
@temporarily_disable_autoopt_and_serialization
def test_nested_memset_maps_with_dynamic_connectors(expansion_type, xp):
    sdfg = _prepare_sdfg(_sdfg_from_program(nested_memset_maps_with_dynamic_connectors), expansion_type)

    AssignmentAndCopyKernelToMemsetAndMemcpy(overapproximate_first_dimensions=False).apply_pass(sdfg, {})
    assert _get_num_memset_library_nodes(sdfg) == 1
    AssignmentAndCopyKernelToMemsetAndMemcpy(overapproximate_first_dimensions=True).apply_pass(sdfg, {})
    assert _get_num_memset_library_nodes(sdfg) == 2

    A_IN = xp.random.rand(5, 5, DIM_SIZE)
    B_IN = xp.random.rand(5, DIM_SIZE)

    _expand_and_validate(sdfg, expansion_type)
    sdfg(llindex=A_IN, zsinksum=B_IN, kidia=0, kfdia=DIM_SIZE, D=DIM_SIZE)
    assert xp.allclose(A_IN, 0.0)
    assert xp.allclose(B_IN, 0.0)


@pytest.mark.parametrize("expansion_type", EXPANSION_TYPES)
@temporarily_disable_autoopt_and_serialization
def test_nested_memcpy_maps_with_dynamic_connectors(expansion_type, xp):
    sdfg = _prepare_sdfg(_sdfg_from_program(nested_memcpy_maps_with_dynamic_connectors), expansion_type)

    AssignmentAndCopyKernelToMemsetAndMemcpy(overapproximate_first_dimensions=False).apply_pass(sdfg, {})
    assert _get_num_memcpy_library_nodes(sdfg) == 1
    AssignmentAndCopyKernelToMemsetAndMemcpy(overapproximate_first_dimensions=True).apply_pass(sdfg, {})
    assert _get_num_memcpy_library_nodes(sdfg) == 2

    A_IN = xp.random.rand(5, 5, DIM_SIZE)
    A_OUT = xp.random.rand(5, 5, DIM_SIZE)
    B_IN = xp.random.rand(5, DIM_SIZE)
    B_OUT = xp.random.rand(5, DIM_SIZE)
    _expand_and_validate(sdfg, expansion_type)
    sdfg(llindex_in=A_IN, zsinksum_in=B_IN, llindex_out=A_OUT, zsinksum_out=B_OUT, kidia=0, kfdia=DIM_SIZE, D=DIM_SIZE)
    assert xp.allclose(A_IN, A_OUT)
    assert xp.allclose(B_IN, B_OUT)


@pytest.mark.parametrize("expansion_type", EXPANSION_TYPES)
@temporarily_disable_autoopt_and_serialization
def test_double_memset_with_dynamic_connectors(expansion_type, xp):
    sdfg = _prepare_sdfg(_sdfg_from_program(double_memset_with_dynamic_connectors), expansion_type)

    A_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    B_IN = xp.ones(DIM_SIZE)

    p = AssignmentAndCopyKernelToMemsetAndMemcpy()
    p.overapproximate_first_dimension = True
    p.apply_pass(sdfg, {})
    for n, g in sdfg.all_nodes_recursive():
        if isinstance(n, dace.nodes.NestedSDFG):
            p.apply_pass(n.sdfg, {})
    sdfg.validate()

    assert _get_num_memcpy_library_nodes(sdfg) == 0
    assert _get_num_memset_library_nodes(sdfg) == 2

    # Two-stage expansion: first with default impl, then force the chosen impl.
    sdfg.expand_library_nodes(recursive=True)
    sdfg.validate()
    _expand_and_validate(sdfg, expansion_type)
    sdfg(llindex3=A_IN, zsinksum=B_IN, D=DIM_SIZE, kfdia=1, kidia=DIM_SIZE)

    assert xp.all(B_IN == 0.0), f"zsinksum should be fully zeroed {B_IN}"
    assert xp.all(A_IN == 0.0), f"llindex3 should be fully zeroed {A_IN}"


@pytest.mark.parametrize("expansion_type", EXPANSION_TYPES)
@temporarily_disable_autoopt_and_serialization
def test_double_memcpy_with_dynamic_connectors(expansion_type, xp):
    sdfg = _prepare_sdfg(_sdfg_from_program(double_memcpy_with_dynamic_connectors), expansion_type)

    A_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    B_IN = xp.random.rand(DIM_SIZE)
    A_OUT = xp.random.rand(DIM_SIZE, DIM_SIZE)
    B_OUT = xp.random.rand(DIM_SIZE)

    p = AssignmentAndCopyKernelToMemsetAndMemcpy(overapproximate_first_dimensions=True)
    p.overapproximate_first_dimension = True
    p.apply_pass(sdfg, {})
    for n, g in sdfg.all_nodes_recursive():
        if isinstance(n, dace.nodes.NestedSDFG):
            p.apply_pass(n.sdfg, {})
    sdfg.validate()
    assert _get_num_memcpy_library_nodes(sdfg) == 2
    assert _get_num_memset_library_nodes(sdfg) == 0

    # Two-stage expansion: first with default impl, then force the chosen impl.
    sdfg.expand_library_nodes(recursive=True)
    sdfg.validate()
    _expand_and_validate(sdfg, expansion_type)
    sdfg(
        llindex3_in=A_IN, zsinksum_in=B_IN, llindex3_out=A_OUT, zsinksum_out=B_OUT, D=DIM_SIZE, kfdia=1, kidia=DIM_SIZE
    )

    assert xp.all(B_IN == B_OUT)
    assert xp.all(A_IN == A_OUT)


@pytest.mark.parametrize("expansion_type", EXPANSION_TYPES)
@temporarily_disable_autoopt_and_serialization
def test_simple_memcpy(expansion_type, xp):
    sdfg = _prepare_sdfg(_get_sdfg(1, 0, False, False, False), expansion_type, "simple_memcpy")
    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    sdfg.validate()
    assert _get_num_memcpy_library_nodes(sdfg) == 1
    assert _get_num_memset_library_nodes(sdfg) == 0

    A_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    A_OUT = xp.zeros_like(A_IN)
    _expand_and_validate(sdfg, expansion_type)
    sdfg(A_IN=A_IN, A_OUT=A_OUT)

    assert xp.allclose(A_IN, A_OUT)


@pytest.mark.parametrize("expansion_type", EXPANSION_TYPES)
@temporarily_disable_autoopt_and_serialization
def test_simple_memset(expansion_type, xp):
    sdfg = _prepare_sdfg(_get_sdfg(0, 1, False, False, False), expansion_type, "simple_memset")
    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    assert _get_num_memcpy_library_nodes(sdfg) == 0
    assert _get_num_memset_library_nodes(sdfg) == 1

    A_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    A_OUT = xp.zeros_like(A_IN)
    _expand_and_validate(sdfg, expansion_type)
    sdfg(A_IN=A_IN, A_OUT=A_OUT)

    assert xp.allclose(A_OUT, 0.0)


@pytest.mark.parametrize("expansion_type", EXPANSION_TYPES)
@temporarily_disable_autoopt_and_serialization
def test_multi_memcpy(expansion_type, xp):
    sdfg = _prepare_sdfg(_get_sdfg(2, 0, False, False, False), expansion_type, "multi_memcpy")
    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    assert _get_num_memcpy_library_nodes(sdfg) == 2
    assert _get_num_memset_library_nodes(sdfg) == 0

    A_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    A_OUT = xp.zeros_like(A_IN)
    B_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    B_OUT = xp.zeros_like(B_IN)
    _expand_and_validate(sdfg, expansion_type)
    sdfg(A_IN=A_IN, A_OUT=A_OUT, B_IN=B_IN, B_OUT=B_OUT)

    assert xp.allclose(A_IN, A_OUT)
    assert xp.allclose(B_IN, B_OUT)


@pytest.mark.parametrize("expansion_type", EXPANSION_TYPES)
@temporarily_disable_autoopt_and_serialization
def test_multi_memset(expansion_type, xp):
    sdfg = _prepare_sdfg(_get_sdfg(0, 2, False, False, False), expansion_type, "multi_memset")
    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    assert _get_num_memcpy_library_nodes(sdfg) == 0
    assert _get_num_memset_library_nodes(sdfg) == 2

    A_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    A_OUT = xp.zeros_like(A_IN)
    B_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    B_OUT = xp.zeros_like(B_IN)
    _expand_and_validate(sdfg, expansion_type)
    sdfg(A_IN=A_IN, A_OUT=A_OUT, B_IN=B_IN, B_OUT=B_OUT)

    assert xp.allclose(A_OUT, 0.0)
    assert xp.allclose(B_OUT, 0.0)


@pytest.mark.parametrize("expansion_type", EXPANSION_TYPES)
@temporarily_disable_autoopt_and_serialization
def test_multi_mixed(expansion_type, xp):
    sdfg = _prepare_sdfg(_get_sdfg(1, 1, False, False, False), expansion_type, "multi_mixed")
    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    assert _get_num_memcpy_library_nodes(sdfg) == 1
    assert _get_num_memset_library_nodes(sdfg) == 1

    A_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    A_OUT = xp.zeros_like(A_IN)
    B_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    B_OUT = xp.zeros_like(B_IN)
    _expand_and_validate(sdfg, expansion_type)
    sdfg(A_IN=A_IN, A_OUT=A_OUT, B_IN=B_IN, B_OUT=B_OUT)

    assert xp.allclose(A_IN, A_OUT)
    assert xp.allclose(B_OUT, 0.0)


@pytest.mark.parametrize("expansion_type", EXPANSION_TYPES)
@temporarily_disable_autoopt_and_serialization
def test_simple_with_extra_computation(expansion_type, xp):
    sdfg = _prepare_sdfg(_get_sdfg(2, 2, True, False, False), expansion_type, "simple_with_extra_computation")
    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})

    A_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    A_OUT = xp.zeros_like(A_IN)
    B_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    B_OUT = xp.zeros_like(B_IN)
    C_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    C_OUT = xp.zeros_like(C_IN)
    D_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    D_OUT = xp.zeros_like(D_IN)
    _expand_and_validate(sdfg, expansion_type)
    sdfg(A_IN=A_IN, A_OUT=A_OUT, B_IN=B_IN, B_OUT=B_OUT, C_IN=C_IN, C_OUT=C_OUT, D_IN=D_IN, D_OUT=D_OUT)

    assert xp.allclose(A_OUT, 2 * A_IN)
    assert xp.allclose(B_OUT, B_IN)
    assert xp.allclose(C_OUT, 0.0)
    assert xp.allclose(D_OUT, 0.0)


@pytest.mark.parametrize("expansion_type", EXPANSION_TYPES)
@temporarily_disable_autoopt_and_serialization
def test_simple_non_zero(expansion_type, xp):
    sdfg = _prepare_sdfg(_get_sdfg(0, 1, False, True, False), expansion_type, "simple_nonzero")
    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})

    A_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    A_OUT = xp.zeros_like(A_IN)
    _expand_and_validate(sdfg, expansion_type)
    sdfg(A_IN=A_OUT, A_OUT=A_OUT)

    assert xp.allclose(A_OUT, 1.0)


@pytest.mark.parametrize("expansion_type", EXPANSION_TYPES)
@temporarily_disable_autoopt_and_serialization
def test_mixed_overapprox(expansion_type, xp):
    sdfg = _prepare_sdfg(_get_sdfg(2, 2, False, False, True), expansion_type, "mixed_overapprox")
    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    sdfg.validate()

    A_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    A_OUT = xp.zeros_like(A_IN)
    B_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    B_OUT = xp.zeros_like(B_IN)
    C_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    C_OUT = xp.zeros_like(C_IN)
    D_IN = xp.random.rand(DIM_SIZE, DIM_SIZE)
    D_OUT = xp.zeros_like(D_IN)

    _expand_and_validate(sdfg, expansion_type)
    sdfg(A_IN=A_IN, A_OUT=A_OUT, B_IN=B_IN, B_OUT=B_OUT, C_IN=C_IN, C_OUT=C_OUT, D_IN=D_IN, D_OUT=D_OUT)

    assert xp.allclose(C_OUT, 0.0)
    assert xp.allclose(D_OUT, 0.0)
    assert xp.allclose(B_OUT[2:10, 0:10], B_IN[2:10, 0:10])
    assert xp.allclose(A_IN[2:10, 0:10], A_OUT[2:10, 0:10])


def _get_nested_memcpy_with_dimension_change_and_fortran_strides(
    full_inner_range: bool = True, fortran_strides: bool = True
):
    sdfg = dace.SDFG("nested_memcpy_with_dimension_change_and_fortran_strides")
    inner_sdfg = dace.SDFG(name="inner_sdfg")

    for sd in [sdfg, inner_sdfg]:
        sd.add_symbol("D", dace.int64)
    # The outer loop binds the iterator; only the nested SDFG declares it
    inner_sdfg.add_symbol("_for_it_0", dace.int64)

    scl_names = ["kfdia", "kidia"]

    for sd in [sdfg, inner_sdfg]:
        for scl_name in scl_names:
            sd.add_scalar(name=scl_name, dtype=dace.int64)
        for arr_name, shape, strides in [
            ("zcovptot", (D,), (1,)),
            ("pcovptot", (D, D), (1, D) if fortran_strides else (D, 1)),
        ]:
            if not full_inner_range and arr_name == "pcovptot" and sd == inner_sdfg:
                sd.add_array(
                    name=arr_name,
                    shape=(D,),
                    dtype=dace.float64,
                    transient=False,
                    strides=(1,) if fortran_strides else (D,),
                )
            else:
                sd.add_array(
                    name=arr_name,
                    shape=shape,
                    dtype=dace.float64,
                    transient=False,
                    strides=strides,
                )

    for_cfg = LoopRegion(
        label="for1",
        condition_expr=CodeBlock("_for_it_0 < D"),
        loop_var="_for_it_0",
        initialize_expr=CodeBlock("_for_it_0 = 0"),
        update_expr=CodeBlock("_for_it_0 = _for_it_0 + 1"),
    )
    sdfg.add_node(for_cfg, True)
    inner_state = for_cfg.add_state(label="s1", is_start_block=True)
    nsdfg_node = inner_state.add_nested_sdfg(
        sdfg=inner_sdfg,
        inputs={"kfdia", "kidia", "zcovptot"},
        outputs={"pcovptot"},
        symbol_mapping={"_for_it_0": "_for_it_0", "D": "D"},
        name="inner_sdfg_node",
    )
    assert "_for_it_0" in inner_sdfg.symbols
    assert "_for_it_0" not in sdfg.free_symbols
    assert "_for_it_0" in inner_sdfg.free_symbols

    inner_inner_state = inner_sdfg.add_state(label="s2", is_start_block=True)

    for in_name in {"kfdia", "kidia", "zcovptot"}:
        inner_state.add_edge(
            inner_state.add_access(in_name),
            None,
            nsdfg_node,
            in_name,
            dace.memlet.Memlet.from_array(in_name, sdfg.arrays[in_name]),
        )

    for out_name in {"pcovptot"}:
        inner_state.add_edge(
            nsdfg_node,
            out_name,
            inner_state.add_access(out_name),
            None,
            dace.memlet.Memlet("pcovptot[0:D, _for_it_0]" if not full_inner_range else "pcovptot[0:D, 0:D]"),
        )

    inner_inner_state.add_mapped_tasklet(
        name="cpy",
        map_ranges={"i": dace.subsets.Range([(0, D - 1, 1)])},
        input_nodes={"zcovptot": inner_inner_state.add_access("zcovptot")},
        output_nodes={"pcovptot": inner_inner_state.add_access("pcovptot")},
        external_edges=True,
        code="_out = _in",
        inputs={"_in": dace.memlet.Memlet("zcovptot[i]")},
        outputs={"_out": dace.memlet.Memlet("pcovptot[i, _for_it_0]" if full_inner_range else "pcovptot[i]")},
    )
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg


# expected_memcpy is 1 only with fortran_strides=True -- C-strides can't be
# collapsed into a single memcpy because of the dimension change.
@pytest.mark.parametrize("expansion_type", EXPANSION_TYPES)
@pytest.mark.parametrize(
    "full_inner_range,fortran_strides,expected_memcpy",
    [(True, True, 1), (False, True, 1), (True, False, 0), (False, False, 0)],
)
@temporarily_disable_autoopt_and_serialization
def test_nested_memcpy_with_dimension_change_and_strides(
    expansion_type, xp, full_inner_range, fortran_strides, expected_memcpy
):
    sdfg = _get_nested_memcpy_with_dimension_change_and_fortran_strides(
        full_inner_range=full_inner_range, fortran_strides=fortran_strides
    )
    _prepare_sdfg(sdfg, expansion_type, f"full_inner_range_{full_inner_range}_fortran_strides_{fortran_strides}")

    AssignmentAndCopyKernelToMemsetAndMemcpy(overapproximate_first_dimensions=True).apply_pass(sdfg, {})
    assert _get_num_memcpy_library_nodes(sdfg) == expected_memcpy
    assert _get_num_memset_library_nodes(sdfg) == 0

    A_IN = xp.fromfunction(lambda x: x, (DIM_SIZE,), dtype=xp.float64).copy()
    B_IN = xp.fromfunction(lambda x, y: x * DIM_SIZE + y, (DIM_SIZE, DIM_SIZE), dtype=xp.float64).copy()
    # The array's memory order has to be the one pcovptot declares; a C array bound to the
    # Fortran-strided descriptor is read transposed, which the call now refuses.
    if fortran_strides:
        B_IN = xp.asfortranarray(B_IN)
    _expand_and_validate(sdfg, expansion_type)
    sdfg(zcovptot=A_IN, pcovptot=B_IN, kidia=0, kfdia=DIM_SIZE, D=DIM_SIZE)

    for j in range(DIM_SIZE):
        assert xp.allclose(B_IN[0:DIM_SIZE, j], A_IN), f"{j}: {B_IN[0:DIM_SIZE, j] - A_IN}"


def test_transpose_map_is_not_lifted_to_memcpy():
    """A ``_out = _in`` map whose in/out subsets permute the map indices is a
    transpose, not a copy, so it is left unlifted (no ``CopyLibraryNode``)."""
    sdfg = dace.SDFG("transpose_pin")
    sdfg.add_array("A", [5, 3], dace.float64)
    sdfg.add_array("AT", [3, 5], dace.float64)
    state = sdfg.add_state("main")
    a = state.add_access("A")
    at = state.add_access("AT")
    me, mx = state.add_map("transpose_map", {"i": "0:5", "j": "0:3"})
    t = state.add_tasklet("tr", {"_in"}, {"_out"}, "_out = _in")
    state.add_memlet_path(a, me, t, dst_conn="_in", memlet=dace.Memlet("A[i, j]"))
    state.add_memlet_path(t, mx, at, src_conn="_out", memlet=dace.Memlet("AT[j, i]"))

    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    assert _get_num_memcpy_library_nodes(sdfg) == 0, (
        "Transpose pattern (in subset [i, j], out subset [j, i]) was incorrectly "
        "lifted to a CopyLibraryNode -- the pass treats permutation as pure copy."
    )


def test_inkernel_memset_is_not_lifted():
    """A memset map nested inside a ``GPU_Device`` map is left unlifted (no
    ``FillLibraryNode``) because ``cudaMemsetAsync`` cannot run from device code."""

    @dace.program
    def kernel_with_inner_memset(A: dace.float64[128, 64] @ dace.StorageType.GPU_Global):
        for i in dace.map[0:128] @ dace.ScheduleType.GPU_Device:
            scratch = dace.define_local([64], numpy.float64, storage=dace.StorageType.GPU_Global)
            for j in dace.map[0:64] @ dace.ScheduleType.Sequential:
                scratch[j] = 0
            A[i, :] = scratch

    sdfg = kernel_with_inner_memset.to_sdfg(simplify=True)
    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    assert _get_num_memset_library_nodes(sdfg) == 0, (
        "An in-kernel memset (Sequential map inside GPU_Device) was lifted to a "
        "FillLibraryNode -- but cudaMemsetAsync is host-only and cannot run from "
        "device code. The pass should skip maps nested in any GPU scope."
    )


def test_single_element_memset_is_not_lifted():
    """A memset over a single-element array is left unlifted (no
    ``FillLibraryNode``) because its pure expansion collapses to an empty map."""

    @dace.program
    def single_element_zero(A: dace.float64[1]):
        for i in dace.map[0:1]:
            A[i] = 0

    sdfg = single_element_zero.to_sdfg(simplify=True)
    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    assert _get_num_memset_library_nodes(sdfg) == 0, (
        "A single-element memset was lifted to a FillLibraryNode; the pure "
        "expansion would collapse to an empty map and crash propagation."
    )


def test_single_element_memcpy_is_not_lifted():
    """A memcpy over a single element is left unlifted (no ``CopyLibraryNode``)
    because its pure expansion collapses to a degenerate map."""

    @dace.program
    def single_element_copy(A: dace.float64[1], B: dace.float64[1]):
        for i in dace.map[0:1]:
            B[i] = A[i]

    sdfg = single_element_copy.to_sdfg(simplify=True)
    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    assert _get_num_memcpy_library_nodes(sdfg) == 0, (
        "A single-element memcpy was lifted to a CopyLibraryNode; the pure "
        "expansion would collapse to an empty map and crash propagation."
    )


def test_shared_passthrough_connector_blocks_lift():
    """A memset whose ``MapExit`` passthrough connector is shared with a compute
    tasklet is left unlifted (no ``FillLibraryNode``) and the SDFG stays valid."""
    sdfg = dace.SDFG("shared_passthrough_pin")
    sdfg.add_array("A", [10], dace.float64, dace.StorageType.GPU_Global)
    state = sdfg.add_state("main")
    a = state.add_access("A")
    me, mx = state.add_map("kernel", {"i": "0:10"}, schedule=dace.ScheduleType.GPU_Device)
    # Two tasklets sharing the SAME ``MapExit.IN_A`` passthrough -- like
    # the deriche pattern where a boundary memset and a per-thread
    # compute both write to a single aggregate ``MapExit OUT_A -> A``
    # edge. ``add_memlet_path`` auto-renames conflicting connectors, so
    # build the shared-connector topology with explicit ``add_edge`` /
    # ``add_in_connector``.
    t_zero = state.add_tasklet("zero", set(), {"_out"}, "_out = 0")
    t_compute = state.add_tasklet("compute", set(), {"_out"}, "_out = 3.14")
    state.add_nedge(me, t_zero, dace.Memlet())
    state.add_nedge(me, t_compute, dace.Memlet())
    mx.add_in_connector("IN_A")
    mx.add_out_connector("OUT_A")
    state.add_edge(t_zero, "_out", mx, "IN_A", dace.Memlet("A[i]"))
    state.add_edge(t_compute, "_out", mx, "IN_A", dace.Memlet("A[i]"))
    state.add_edge(mx, "OUT_A", a, None, dace.Memlet("A[0:10]"))

    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    assert _get_num_memset_library_nodes(sdfg) == 0, (
        "Memset over a shared MapExit passthrough connector was lifted to a "
        "FillLibraryNode; this severs the compute tasklet's data path."
    )
    # SDFG should still be valid (no orphan connectors / edges left behind).
    sdfg.validate()


def test_lift_drops_dynamic_range_connector_with_arbitrary_name():
    # The map_entry receives a dynamic-range scalar on a CUSTOM-named connector
    # (not the auto-generated ``__map_*`` prefix). The libnode doesn't iterate
    # so the dynamic input must not be propagated; otherwise the libnode ends
    # up with a dangling connector that codegen later trips on.
    Ub = dace.symbol("Ub")
    sdfg = dace.SDFG("arbitrary_dyn_conn")
    sdfg.add_array("src", [DIM_SIZE, DIM_SIZE], dace.float64)
    sdfg.add_array("dst", [DIM_SIZE, DIM_SIZE], dace.float64)
    sdfg.add_scalar("upper_bound", dace.int32)
    state = sdfg.add_state("s")
    src = state.add_access("src")
    dst = state.add_access("dst")
    ub = state.add_access("upper_bound")

    me, mx = state.add_map("cpy_map", {"i": "0:Ub", "j": "0:Ub"})
    me.add_in_connector("Ub_in")
    state.add_edge(ub, None, me, "Ub_in", dace.Memlet("upper_bound[0]"))

    t = state.add_tasklet("copy_t", {"_in"}, {"_out"}, "_out = _in")
    state.add_memlet_path(src, me, t, dst_conn="_in", memlet=dace.Memlet("src[i, j]"))
    state.add_memlet_path(t, mx, dst, src_conn="_out", memlet=dace.Memlet("dst[i, j]"))

    AssignmentAndCopyKernelToMemsetAndMemcpy(overapproximate_first_dimensions=True).apply_pass(sdfg, {})
    sdfg.validate()
    for n, _ in sdfg.all_nodes_recursive():
        if isinstance(n, CopyLibraryNode):
            assert "Ub_in" not in n.in_connectors


# A dynamic map-range bound (a scalar fed into the map entry) becomes a symbol
# in the lifted library node's subset. Since the updated libnodes reject dynamic
# input connectors, the pass promotes that scalar to an in-scope symbol. When the
# scalar is NOT written in the map's state it is hoisted to a preceding-state
# interstate-edge assignment; when it IS written there the map is nested in its
# own SDFG (whole arrays passed in, scalar arriving as a read-only input) and
# lifted inside. Both are automatic end-effects, not configurable.


@dace.program
def _memset_1d_dynamic_bound(kfdia: dace.int32, kidia: dace.int32, zsinksum: dace.float64[D]):
    for j in dace.map[kidia - 1 : kfdia : 1]:
        zsinksum[j] = 0.0


@pytest.mark.parametrize("expansion_type", EXPANSION_TYPES)
@temporarily_disable_autoopt_and_serialization
def test_dynamic_bound_param_uses_symbol_hoist(expansion_type, xp):
    """A read-only scalar bound is hoisted to a symbol on a preceding state; no nested SDFG is created."""
    sdfg = _prepare_sdfg(_sdfg_from_program(_memset_1d_dynamic_bound), expansion_type, "hoist")

    AssignmentAndCopyKernelToMemsetAndMemcpy(overapproximate_first_dimensions=False).apply_pass(sdfg, {})
    assert _get_num_memset_library_nodes(sdfg) == 1
    assert _get_num_nested_sdfgs(sdfg) == 0, "a read-only bound must be hoisted, not nested"

    B_IN = xp.ones(DIM_SIZE)
    _expand_and_validate(sdfg, expansion_type)
    sdfg(zsinksum=B_IN, kidia=3, kfdia=8, D=DIM_SIZE)
    expected = xp.ones(DIM_SIZE)
    expected[2:8] = 0.0
    assert xp.allclose(B_IN, expected)


def _build_in_state_written_bound_sdfg() -> dace.SDFG:
    """``base`` -> tasklet -> ``bnd_val`` -> (dynamic range) memset map, all in one state.

    The bound scalar ``bnd_val`` is written in the map's own state, so the pass must use the
    nested-SDFG fallback rather than a preceding-state hoist.
    """
    sdfg = dace.SDFG("written_bound")
    sdfg.add_array("A", [DIM_SIZE], dace.float64)
    sdfg.add_scalar("base", dace.int64)
    sdfg.add_scalar("bnd_val", dace.int64, transient=True)
    sdfg.add_symbol("bound", dace.int64)
    state = sdfg.add_state("main")

    base = state.add_read("base")
    bnd = state.add_access("bnd_val")
    mk = state.add_tasklet("mkbound", {"b"}, {"o"}, "o = b + 5")
    state.add_edge(base, None, mk, "b", dace.Memlet("base[0]"))
    state.add_edge(mk, "o", bnd, None, dace.Memlet("bnd_val[0]"))

    a = state.add_write("A")
    me, mx = state.add_map("m", {"i": "0:bound:1"})
    zero = state.add_tasklet("zero", {}, {"o"}, "o = 0.0")
    state.add_edge(me, None, zero, None, dace.Memlet())
    state.add_edge(zero, "o", mx, "IN_A", dace.Memlet("A[i]"))
    state.add_edge(mx, "OUT_A", a, None, dace.Memlet("A[0:bound]"))
    mx.add_in_connector("IN_A")
    mx.add_out_connector("OUT_A")
    state.add_edge(bnd, None, me, "bound", dace.Memlet("bnd_val[0]"))
    me.add_in_connector("bound")
    return sdfg


@pytest.mark.parametrize("expansion_type", EXPANSION_TYPES)
@temporarily_disable_autoopt_and_serialization
def test_dynamic_bound_written_in_state_uses_nesting(expansion_type, xp):
    """A bound scalar written in the map's own state forces the nested-SDFG fallback."""
    sdfg = _prepare_sdfg(_build_in_state_written_bound_sdfg(), expansion_type, "nest")

    AssignmentAndCopyKernelToMemsetAndMemcpy(overapproximate_first_dimensions=False).apply_pass(sdfg, {})
    assert _get_num_memset_library_nodes(sdfg) == 1
    assert _get_num_nested_sdfgs(sdfg) == 1, "an in-state-written bound must be isolated in a nested SDFG"

    A_IN = xp.ones(DIM_SIZE)
    _expand_and_validate(sdfg, expansion_type)
    sdfg(A=A_IN, base=4)  # bound = 9
    expected = xp.ones(DIM_SIZE)
    expected[0:9] = 0.0
    assert xp.allclose(A_IN, expected)


@pytest.mark.parametrize("expansion_type", EXPANSION_TYPES)
@temporarily_disable_autoopt_and_serialization
def test_dynamic_bound_contiguity_per_overapprox(expansion_type, xp):
    """Without overapprox only the contiguous (1D) dynamic memset lifts; the 2D partial-inner one is
    non-contiguous and is left alone until overapprox widens its stride-1 dim to the full extent."""
    sdfg = _prepare_sdfg(_sdfg_from_program(double_memset_with_dynamic_connectors), expansion_type, "contig")

    AssignmentAndCopyKernelToMemsetAndMemcpy(overapproximate_first_dimensions=False).apply_pass(sdfg, {})
    assert _get_num_memset_library_nodes(sdfg) == 1
    AssignmentAndCopyKernelToMemsetAndMemcpy(overapproximate_first_dimensions=True).apply_pass(sdfg, {})
    assert _get_num_memset_library_nodes(sdfg) == 2

    A_IN = xp.ones((DIM_SIZE, DIM_SIZE))
    B_IN = xp.ones(DIM_SIZE)
    _expand_and_validate(sdfg, expansion_type)
    sdfg(llindex3=A_IN, zsinksum=B_IN, D=DIM_SIZE, kfdia=DIM_SIZE, kidia=1)
    assert xp.all(A_IN == 0.0)
    assert xp.all(B_IN == 0.0)


def _sdfg_with_shared_input_connector() -> dace.SDFG:
    """A map whose single entry connector feeds BOTH a liftable copy and a compute tasklet.

    One scope connector carrying several edges is the shape a Fortran body produces once its
    statements are lifted into one map: every read of the same array goes through the connector
    that was created for it. CLOUDSC arrives with two ``zqx`` edges on one MapEntry connector.
    ``_get_sdfg`` above gives every path its own connector, so this is wired explicitly.
    """
    sdfg = dace.SDFG("shared_input_connector")
    state = sdfg.add_state("body", is_start_block=True)
    for name in ("A_IN", "A_OUT", "C_OUT"):
        sdfg.add_array(name=name, shape=(DIM_SIZE, DIM_SIZE), dtype=dace.float64, transient=False)

    map_entry, map_exit = state.add_map(
        name="shared_map",
        ndrange={
            "i": dace.subsets.Range([(0, DIM_SIZE - 1, 1)]),
            "j": dace.subsets.Range([(0, DIM_SIZE - 1, 1)]),
        },
    )
    map_entry.add_in_connector("IN_1")
    map_entry.add_out_connector("OUT_1")
    state.add_edge(
        state.add_access("A_IN"), None, map_entry, "IN_1", dace.memlet.Memlet(f"A_IN[0:{DIM_SIZE}, 0:{DIM_SIZE}]")
    )

    # Path 1: the element-wise copy the pass lifts to a CopyLibraryNode.
    copy_tasklet = state.add_tasklet(name="copy", inputs={"_in"}, outputs={"_out"}, code="_out = _in")
    state.add_edge(map_entry, "OUT_1", copy_tasklet, "_in", dace.memlet.Memlet("A_IN[i, j]"))
    # Path 2: compute, reading A_IN through the SAME entry connector. Must survive the lift.
    compute_tasklet = state.add_tasklet(name="compute", inputs={"_in"}, outputs={"_out"}, code="_out = _in * 2.0")
    state.add_edge(map_entry, "OUT_1", compute_tasklet, "_in", dace.memlet.Memlet("A_IN[i, j]"))

    for index, (tasklet, out_name) in enumerate(((copy_tasklet, "A_OUT"), (compute_tasklet, "C_OUT"))):
        conn = index + 1
        map_exit.add_in_connector(f"IN_{conn}")
        map_exit.add_out_connector(f"OUT_{conn}")
        state.add_edge(tasklet, "_out", map_exit, f"IN_{conn}", dace.memlet.Memlet(f"{out_name}[i, j]"))
        state.add_edge(
            map_exit,
            f"OUT_{conn}",
            state.add_access(out_name),
            None,
            dace.memlet.Memlet(f"{out_name}[0:{DIM_SIZE}, 0:{DIM_SIZE}]"),
        )
    sdfg.validate()
    return sdfg


@temporarily_disable_autoopt_and_serialization
# Reproducer: fix: measure passthrough sharing on the side that fans out (5d14c1d8f7)
def test_lifting_a_copy_keeps_a_connector_its_other_edge_still_uses():
    """Regression: a shared entry passthrough must block the lift, not be torn out from under it.

    The pass refuses to lift a path whose passthrough connector is shared with other tasklets, but
    it measured sharing with ``in_edges_by_connector`` alone. That reads the wrong side of a map
    ENTRY: ``IN_x`` holds the single producer edge while ``OUT_x`` carries one edge per reader, so a
    connector feeding both a copy and a compute tasklet counted as unshared. The lift then removed
    the shared outer read edge together with the ``IN_1`` / ``OUT_1`` pair, leaving the compute
    tasklet on a connector its map no longer had: ``InvalidSDFGNodeError: Memlet A_IN[i, j] coming
    from nonexistent connector OUT_1``. Seen on CLOUDSC full_cpu (canon_cpu and canon_gpu) in the
    parallelize phase's ``lift_copy`` stage, on two ``zqx`` edges sharing one MapEntry connector.
    """
    sdfg = _sdfg_with_shared_input_connector()
    entry = next(n for n in next(iter(sdfg.states())).nodes() if isinstance(n, dace.nodes.MapEntry))
    state = next(iter(sdfg.states()))
    assert len(list(state.out_edges_by_connector(entry, "OUT_1"))) == 2

    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    assert _get_num_memcpy_library_nodes(sdfg) == 0, "a shared entry passthrough must block the lift"

    orphaned = [
        (str(e.src), e.src_conn, str(e.dst))
        for st in sdfg.states()
        for e in st.edges()
        if e.src_conn is not None and e.src_conn not in e.src.out_connectors
    ]
    assert not orphaned, f"edges left on a deleted out-connector: {orphaned}"
    sdfg.validate()

    A_IN = numpy.random.rand(DIM_SIZE, DIM_SIZE)
    A_OUT = numpy.zeros_like(A_IN)
    C_OUT = numpy.zeros_like(A_IN)
    _expand_and_validate(sdfg, "pure")
    sdfg(A_IN=A_IN, A_OUT=A_OUT, C_OUT=C_OUT)
    assert numpy.allclose(A_OUT, A_IN)
    assert numpy.allclose(C_OUT, 2.0 * A_IN)


def test_dynamic_range_connector_shadowing_a_data_descriptor():
    """A dynamic map range may be named after the scalar it reads; that name cannot become a symbol.

    The Fortran frontend emits exactly this for CLOUDSC's ``DO JL=KIDIA,KFDIA``: a Scalar descriptor
    ``kfdia`` feeding a dynamic-range connector also called ``kfdia``. Hoisting it to an SDFG symbol
    raised ``FileExistsError: Cannot create symbol "kfdia", the name is used by a data descriptor``,
    because the guard only consulted ``sdfg.symbols``. The pass must nest instead of hoisting.
    """
    sdfg = dace.SDFG("dynamic_range_connector_shadows_data")
    sdfg.add_scalar("kfdia", dace.int64, transient=False)
    sdfg.add_array("A_OUT", [DIM_SIZE], dace.float64, transient=False)
    state = sdfg.add_state(is_start_block=True)

    map_entry, map_exit = state.add_map("memset_map", {"i": "0:kfdia"})
    map_entry.add_in_connector("kfdia")
    state.add_edge(state.add_access("kfdia"), None, map_entry, "kfdia", dace.memlet.Memlet("kfdia[0]"))

    tasklet = state.add_tasklet("memset", set(), {"_out"}, "_out = 0.0")
    state.add_edge(map_entry, None, tasklet, None, dace.memlet.Memlet(None))
    state.add_edge(tasklet, "_out", map_exit, "IN_A_OUT", dace.memlet.Memlet("A_OUT[i]"))
    map_exit.add_in_connector("IN_A_OUT")
    map_exit.add_out_connector("OUT_A_OUT")
    state.add_edge(map_exit, "OUT_A_OUT", state.add_access("A_OUT"), None, dace.memlet.Memlet(f"A_OUT[0:{DIM_SIZE}]"))
    sdfg.validate()

    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})

    assert "kfdia" not in sdfg.symbols, "the shadowing dynamic range must not be hoisted to a symbol"
    sdfg.validate()


def _sdfg_with_a_sibling_ordering_edge(ordered: bool) -> dace.SDFG:
    """A liftable memset that also sequences a sibling tasklet in the SAME map body.

    ``ordered=False`` is the over-refusal control: byte-identical apart from the empty memlet,
    and the pass must still lift it.
    """
    sdfg = dace.SDFG(f"sibling_ordering_{'dep' if ordered else 'free'}")
    state = sdfg.add_state("body", is_start_block=True)
    for name in ("A_OUT", "B_IN", "B_OUT"):
        sdfg.add_array(name=name, shape=(DIM_SIZE,), dtype=dace.float64, transient=False)

    map_entry, map_exit = state.add_map(name="body_map", ndrange={"i": dace.subsets.Range([(0, DIM_SIZE - 1, 1)])})

    fill = state.add_tasklet(name="fill", inputs={}, outputs={"_out": None}, code="_out = 0.0")
    state.add_edge(map_entry, None, fill, None, dace.memlet.Memlet(None))
    bump = state.add_tasklet(name="bump", inputs={"_in": None}, outputs={"_out": None}, code="_out = _in * 2.0")

    # Added BEFORE the data edge, so a lift that picks the tasklet's output positionally reads THIS
    # one -- an empty memlet whose ``subset`` is None -- rather than the write it means to measure.
    if ordered:
        state.add_edge(fill, None, bump, None, dace.memlet.Memlet())

    map_entry.add_in_connector("IN_B")
    map_entry.add_out_connector("OUT_B")
    state.add_edge(state.add_access("B_IN"), None, map_entry, "IN_B", dace.memlet.Memlet(f"B_IN[0:{DIM_SIZE}]"))
    state.add_edge(map_entry, "OUT_B", bump, "_in", dace.memlet.Memlet("B_IN[i]"))

    for tasklet, out_name in ((fill, "A_OUT"), (bump, "B_OUT")):
        map_exit.add_in_connector(f"IN_{out_name}")
        map_exit.add_out_connector(f"OUT_{out_name}")
        state.add_edge(tasklet, "_out", map_exit, f"IN_{out_name}", dace.memlet.Memlet(f"{out_name}[i]"))
        state.add_edge(
            map_exit,
            f"OUT_{out_name}",
            state.add_access(out_name),
            None,
            dace.memlet.Memlet(f"{out_name}[0:{DIM_SIZE}]"),
        )
    sdfg.validate()
    return sdfg


@temporarily_disable_autoopt_and_serialization
# Reproducer: fix: memset/memcpy lift refuses a body node's ordering edge (173eb30ee4)
def test_a_body_ordering_edge_blocks_the_lift():
    """Regression: a body node's happens-before must block the lift, not be torn out with it.

    The lift deletes the tasklet and keeps only the map's access nodes, so every edge the tasklet
    carries besides the two on the matched path is dropped; ``carry_ordering_edges`` re-attaches
    the SCOPE nodes' ordering only, never a body node's. This shape is reachable only on a SECOND
    canonicalize -- the first run's map body has no such sibling ordering yet -- and npbench
    ``cavity_flow`` hit it as ``TypeError: 'NoneType' object is not iterable``, the empty memlet
    picked up positionally as the tasklet's write and carrying no subset to do arithmetic on.
    """
    sdfg = _sdfg_with_a_sibling_ordering_edge(ordered=True)
    state = next(iter(sdfg.states()))
    fill = next(n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet) and n.label == "fill")

    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})

    assert _get_num_memset_library_nodes(sdfg) == 0, "a body ordering edge must block the lift"
    assert [(e.src.label, e.dst.label) for e in state.edges() if e.data.is_empty() and e.src is fill] == [
        ("fill", "bump")
    ]
    sdfg.validate()

    A_OUT = numpy.ones(DIM_SIZE)
    B_IN = numpy.arange(DIM_SIZE, dtype=numpy.float64)
    B_OUT = numpy.zeros(DIM_SIZE)
    sdfg(A_OUT=A_OUT, B_IN=B_IN, B_OUT=B_OUT)
    assert numpy.allclose(A_OUT, 0.0)
    assert numpy.allclose(B_OUT, 2.0 * B_IN)


@temporarily_disable_autoopt_and_serialization
# Reproducer: fix: memset/memcpy lift refuses a body node's ordering edge (173eb30ee4)
def test_the_same_body_without_the_ordering_edge_still_lifts():
    """Over-refusal control for :func:`test_a_body_ordering_edge_blocks_the_lift`."""
    sdfg = _sdfg_with_a_sibling_ordering_edge(ordered=False)

    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})

    assert _get_num_memset_library_nodes(sdfg) == 1, "only the ordering edge may block this lift"
    sdfg.validate()

    A_OUT = numpy.ones(DIM_SIZE)
    B_IN = numpy.arange(DIM_SIZE, dtype=numpy.float64)
    B_OUT = numpy.zeros(DIM_SIZE)
    _expand_and_validate(sdfg, "pure")
    sdfg(A_OUT=A_OUT, B_IN=B_IN, B_OUT=B_OUT)
    assert numpy.allclose(A_OUT, 0.0)
    assert numpy.allclose(B_OUT, 2.0 * B_IN)


def sdfg_with_independent_memset_maps(map_count: int) -> dace.SDFG:
    sdfg = dace.SDFG("independent_memsets")
    state = sdfg.add_state("body", is_start_block=True)
    for k in range(map_count):
        name = f"A{k}"
        sdfg.add_array(name=name, shape=(DIM_SIZE,), dtype=dace.float64, transient=False)
        map_entry, map_exit = state.add_map(
            name=f"zero_{name}", ndrange={"i": dace.subsets.Range([(0, DIM_SIZE - 1, 1)])}
        )
        fill = state.add_tasklet(name=f"fill_{name}", inputs={}, outputs={"out": None}, code="out = 0.0")
        state.add_edge(map_entry, None, fill, None, dace.memlet.Memlet(None))
        map_exit.add_in_connector(f"IN_{name}")
        map_exit.add_out_connector(f"OUT_{name}")
        state.add_edge(fill, "out", map_exit, f"IN_{name}", dace.memlet.Memlet(f"{name}[i]"))
        state.add_edge(
            map_exit, f"OUT_{name}", state.add_access(name), None, dace.memlet.Memlet(f"{name}[0:{DIM_SIZE}]")
        )
    sdfg.validate()
    return sdfg


def test_lifted_memsets_follow_map_order_not_memory_addresses():
    """The pass visits maps in graph order, so every rebuild lifts them in the order they were built."""
    keep_alive = []
    orders = []
    for rebuild in range(12):
        keep_alive.append([object() for attempt in range(rebuild * 1543)])
        sdfg = sdfg_with_independent_memset_maps(8)
        state = next(iter(sdfg.states()))
        AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
        orders.append(
            [state.out_edges(node)[0].dst.data for node in state.nodes() if isinstance(node, FillLibraryNode)]
        )
    assert orders == [[f"A{k}" for k in range(8)]] * 12, orders


def test_a_copy_tasklet_writing_through_a_wcr_is_not_lifted_as_a_copy():
    """``a[i] = a[i] * c[i]`` lowers to a tasklet copying ``c[i]`` whose write combines through a multiply WCR; the
    map detector lifted it as a plain copy ``c -> a`` and dropped the old value (TSVC s212 under canonicalize)."""
    n = 16
    sdfg = dace.SDFG("wcr_copy_is_not_a_copy")
    sdfg.add_array("a", [n], dace.float64)
    sdfg.add_array("c", [n], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "scale",
        dict(i=f"0:{n}"),
        dict(__in=dace.Memlet("c[i]")),
        "__out = __in",
        dict(__out=dace.Memlet("a[i]", wcr="lambda x, y: x * y")),
        external_edges=True,
    )
    sdfg.validate()

    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})

    assert _get_num_memcpy_library_nodes(sdfg) == 0, "a WCR write is not a copy"
    sdfg.validate()
    rng = numpy.random.default_rng(0)
    a0, c = rng.random(n) + 0.5, rng.random(n) + 0.5
    a = a0.copy()
    sdfg(a=a, c=c)
    assert numpy.allclose(a, a0 * c), a - a0 * c


def test_a_loop_in_a_nested_sdfg_of_a_gpu_map_stays_a_loop():
    """A lifted transfer would expand to the host-only ``cudaMemcpyAsync`` inside the kernel."""
    inner = dace.SDFG("nested_copy_loop")
    inner.add_array("src", [4], dace.float64)
    inner.add_array("dst", [4], dace.float64)
    loop = LoopRegion("copy", "i < 4", "i", "i = 0", "i = i + 1", sdfg=inner)
    inner.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("copy", {"__inp"}, {"__out"}, "__out = __inp")
    body.add_edge(body.add_read("src"), None, tasklet, "__inp", dace.Memlet("src[i]"))
    body.add_edge(tasklet, "__out", body.add_write("dst"), None, dace.Memlet("dst[i]"))

    sdfg = dace.SDFG("gpu_map_over_nested_copy_loop")
    sdfg.add_array("A", [8, 4], dace.float64)
    sdfg.add_array("B", [8, 4], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"k": "0:8"}, schedule=dace.ScheduleType.GPU_Device)
    nested = state.add_nested_sdfg(inner, {"src"}, {"dst"})
    state.add_memlet_path(state.add_read("A"), entry, nested, dst_conn="src", memlet=dace.Memlet("A[k, 0:4]"))
    state.add_memlet_path(nested, exit_node, state.add_write("B"), src_conn="dst", memlet=dace.Memlet("B[k, 0:4]"))

    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    assert any(isinstance(r, LoopRegion) for r in inner.all_control_flow_regions())


def test_a_strided_copy_loop_is_not_a_copy():
    """``for i in range(0, 8, 2): dst[i] = src[i]`` moves every other element, no single contiguous run: the loop
    stays and computes what it computed (dwt2d_daubechies)."""
    sdfg = dace.SDFG("strided_copy_loop")
    sdfg.add_array("src", [8], dace.float64)
    sdfg.add_array("dst", [8], dace.float64)
    loop = LoopRegion("copy", "i < 8", "i", "i = 0", "i = i + 2", sdfg=sdfg)
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("copy", {"__inp"}, {"__out"}, "__out = __inp")
    body.add_edge(body.add_read("src"), None, tasklet, "__inp", dace.Memlet("src[i]"))
    body.add_edge(tasklet, "__out", body.add_write("dst"), None, dace.Memlet("dst[i]"))

    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    sdfg.validate()

    assert _get_num_memcpy_library_nodes(sdfg) == 0
    src = numpy.arange(8, dtype=numpy.float64)
    dst = numpy.zeros(8)
    sdfg(src=src, dst=dst)
    expected = numpy.zeros(8)
    expected[::2] = src[::2]
    numpy.testing.assert_array_equal(dst, expected)


def test_a_flattened_index_is_not_a_copy():
    """``dst[ii, jj] = src[3 * jj + ii]`` reads column-major: the dense box and the volume match a row-major copy."""
    sdfg = dace.SDFG("flattened_index")
    sdfg.add_array("src", [12], dace.float64)
    sdfg.add_array("dst", [3, 4], dace.float64)
    sdfg.add_state(is_start_block=True).add_mapped_tasklet(
        "cp",
        {"ii": "0:3", "jj": "0:4"},
        {"i": dace.Memlet("src[jj * 3 + ii]")},
        "o = i",
        {"o": dace.Memlet("dst[ii, jj]")},
        external_edges=True,
    )
    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    assert _get_num_memcpy_library_nodes(sdfg) == 0


def test_a_callback_tasklet_with_no_edges_survives_the_sweep():
    sdfg = dace.SDFG("orphan_callback")
    sdfg.add_symbol("callback_fn", dace.callback(None))
    state = sdfg.add_state(is_start_block=True)
    tasklet = state.add_tasklet("call", {}, {}, "callback_fn()")
    AssignmentAndCopyKernelToMemsetAndMemcpy.remove_orphans(state)
    assert tasklet in state.nodes()


def test_lifted_copy_leaves_the_rest_of_the_map_ordered():
    """Map ``Y[i] = X[i + 1]; X[0] = IN[i]`` reads the X a first map writes: the copy goes, the rest still follows it."""
    sdfg = dace.SDFG("lift_keeps_rest_ordered")
    for name in ("X", "Y", "IN"):
        sdfg.add_array(name, [DIM_SIZE], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    x_written = state.add_access("X")
    state.add_mapped_tasklet(
        "first",
        {"i": "0:10"},
        {"a": dace.Memlet("IN[i]")},
        "b = a",
        {"b": dace.Memlet("X[i]")},
        external_edges=True,
        output_nodes={"X": x_written},
    )
    entry, exit_node = state.add_map("second", {"i": "0:9"})
    copy_tasklet = state.add_tasklet("copy_x", {"a"}, {"b"}, "b = a")
    rest = state.add_tasklet("rest", {"a"}, {"b"}, "b = a")
    state.add_memlet_path(x_written, entry, copy_tasklet, dst_conn="a", memlet=dace.Memlet("X[i + 1]"))
    state.add_memlet_path(copy_tasklet, exit_node, state.add_write("Y"), src_conn="b", memlet=dace.Memlet("Y[i]"))
    state.add_memlet_path(state.add_read("IN"), entry, rest, dst_conn="a", memlet=dace.Memlet("IN[i]"))
    state.add_memlet_path(rest, exit_node, state.add_write("X"), src_conn="b", memlet=dace.Memlet("X[0]"))
    sdfg.validate()

    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    sdfg.validate()
    assert any(isinstance(n, CopyLibraryNode) for n in state.nodes())
    assert dace.graphlib.has_path(state.nx, x_written, rest)


def nested_transfer_sdfg(kind: str, depth: int = 2, siblings: int = 2, dynamic: bool = False) -> dace.SDFG:
    sdfg = dace.SDFG(f"nested_{kind}_{depth}_{siblings}_{dynamic}")
    state = sdfg.add_state("body", is_start_block=True)
    params = ("i", "j", "k")[:depth]
    extents = (4, 5, 3)[:depth]
    entries, exits = [], []
    for axis, (param, extent) in enumerate(zip(params, extents)):
        bound = f"bound_{axis}" if dynamic else str(extent)
        entry, exit_node = state.add_map(
            f"level_{axis}",
            {param: f"0:{bound}"},
            schedule=dace.ScheduleType.CPU_Multicore if axis == 0 else dace.ScheduleType.Sequential,
        )
        entries.append(entry)
        exits.append(exit_node)
    for outer, inner in zip(entries, entries[1:]):
        state.add_nedge(outer, inner, dace.Memlet())
    if dynamic:
        for axis, entry in enumerate(entries):
            bound, scalar = f"bound_{axis}", f"extent_{axis}"
            sdfg.add_scalar(scalar, dace.int64)
            entry.add_in_connector(bound)
            state.add_edge(state.add_read(scalar), None, entry, bound, dace.Memlet(f"{scalar}[0]"))

    indices = ", ".join(params)
    shape = extents
    for sibling in range(siblings):
        output = f"A{sibling}_OUT"
        sdfg.add_array(output, shape, dace.float64)
        tasklet = state.add_tasklet(
            f"transfer_{sibling}",
            {"inp"} if kind == "copy" else {},
            {"out"},
            "out = inp" if kind == "copy" else "out = 0.0",
        )
        if kind == "copy":
            source_name = f"A{sibling}_IN"
            sdfg.add_array(source_name, shape, dace.float64)
            source = state.add_read(source_name)
            state.add_memlet_path(
                source, *entries, tasklet, dst_conn="inp", memlet=dace.Memlet(f"{source_name}[{indices}]")
            )
        else:
            state.add_nedge(entries[-1], tasklet, dace.Memlet())
        destination = state.add_write(output)
        if dynamic:
            exits[-1].add_in_connector(f"IN_{output}")
            state.add_edge(tasklet, "out", exits[-1], f"IN_{output}", dace.Memlet(f"{output}[{indices}]"))
            for level in range(depth - 1, -1, -1):
                coordinates = list(params[:level]) + [f"0:bound_{axis}" for axis in range(level, depth)]
                memlet = dace.Memlet(f"{output}[{', '.join(coordinates)}]")
                exits[level].add_out_connector(f"OUT_{output}")
                if level == 0:
                    state.add_edge(exits[level], f"OUT_{output}", destination, None, memlet)
                else:
                    exits[level - 1].add_in_connector(f"IN_{output}")
                    state.add_edge(exits[level], f"OUT_{output}", exits[level - 1], f"IN_{output}", memlet)
        else:
            state.add_memlet_path(
                tasklet, *reversed(exits), destination, src_conn="out", memlet=dace.Memlet(f"{output}[{indices}]")
            )
    sdfg.validate()
    return sdfg


def map_entry_count(sdfg: dace.SDFG) -> int:
    return sum(isinstance(node, dace.nodes.MapEntry) for node, state in sdfg.all_nodes_recursive())


def test_two_level_memsets_with_siblings_lift_atomically():
    sdfg = nested_transfer_sdfg("fill", siblings=5)
    lifted = AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    assert lifted == 5
    assert _get_num_memset_library_nodes(sdfg) == 5
    assert map_entry_count(sdfg) == 0
    state = next(iter(sdfg.states()))
    for node in state.nodes():
        if isinstance(node, FillLibraryNode):
            assert str(state.out_edges(node)[0].data.subset) == "0:4, 0:5"
    assert AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {}) is None
    arrays = {f"A{sibling}_OUT": numpy.full((4, 5), 0.75) for sibling in range(5)}
    sdfg(**arrays)
    assert all(numpy.all(array == 0.0) for array in arrays.values())


def test_three_level_copies_lift_without_collapsing_a_partial_nest():
    sdfg = nested_transfer_sdfg("copy", depth=3)
    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    assert _get_num_memcpy_library_nodes(sdfg) == 2
    assert map_entry_count(sdfg) == 0
    arrays = {f"A{sibling}_IN": numpy.random.default_rng(sibling).random((4, 5, 3)) for sibling in range(2)}
    outputs = {f"A{sibling}_OUT": numpy.zeros((4, 5, 3)) for sibling in range(2)}
    sdfg(**arrays, **outputs)
    for sibling in range(2):
        numpy.testing.assert_array_equal(outputs[f"A{sibling}_OUT"], arrays[f"A{sibling}_IN"])


def test_nested_dynamic_bounds_at_every_level_lift_to_symbols():
    sdfg = nested_transfer_sdfg("fill", dynamic=True)
    AssignmentAndCopyKernelToMemsetAndMemcpy(overapproximate_first_dimensions=True).apply_pass(sdfg, {})
    assert _get_num_memset_library_nodes(sdfg) == 2
    assert map_entry_count(sdfg) == 0
    assert "bound_0" in sdfg.symbols
    assert "bound_1" not in sdfg.symbols
    arrays = {f"A{sibling}_OUT": numpy.full((4, 5), 0.75) for sibling in range(2)}
    sdfg(**arrays, extent_0=4, extent_1=5)
    assert all(numpy.all(array == 0.0) for array in arrays.values())


def test_an_intermediate_wcr_keeps_the_whole_nested_transfer():
    sdfg = nested_transfer_sdfg("fill")
    state = next(iter(sdfg.states()))
    inner = next(
        node for node in state.nodes() if isinstance(node, dace.nodes.MapEntry) and node.map.label == "level_1"
    )
    outer = next(
        node for node in state.nodes() if isinstance(node, dace.nodes.MapEntry) and node.map.label == "level_0"
    )
    inner_exit, outer_exit = state.exit_node(inner), state.exit_node(outer)
    edge = next(edge for edge in state.out_edges(inner_exit) if edge.dst is outer_exit)
    edge.data.wcr = "lambda old, new: old + new"
    reference_sdfg = copy.deepcopy(sdfg)
    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    assert _get_num_memset_library_nodes(sdfg) == 0
    assert map_entry_count(sdfg) == 2
    arrays = {f"A{sibling}_OUT": numpy.full((4, 5), 0.75) for sibling in range(2)}
    expected = {name: array.copy() for name, array in arrays.items()}
    reference_sdfg(**expected)
    sdfg(**arrays)
    for name, array in arrays.items():
        numpy.testing.assert_array_equal(array, expected[name])


def ordered_writer_sdfg(kind: str) -> dace.SDFG:
    n = 8
    sdfg = dace.SDFG(f"ordered_writer_{kind}")
    sdfg.add_array("s", [n], dace.float64, transient=False)
    sdfg.add_array("x", [n], dace.float64, transient=False)
    state = sdfg.add_state("body", is_start_block=True)

    def add_fill(label):
        entry, exit_node = state.add_map(label, {"i": f"0:{n}"})
        tasklet = state.add_tasklet(f"{label}_tasklet", {}, {"out"}, "out = 0.0")
        dest = state.add_access("s")
        state.add_edge(entry, None, tasklet, None, dace.Memlet(None))
        exit_node.add_in_connector("IN_s")
        exit_node.add_out_connector("OUT_s")
        state.add_edge(tasklet, "out", exit_node, "IN_s", dace.Memlet("s[i]"))
        state.add_edge(exit_node, "OUT_s", dest, None, dace.Memlet(f"s[0:{n}]"))
        return entry, exit_node, dest

    def add_wcr(label):
        entry, exit_node = state.add_map(label, {"i": f"0:{n}"})
        tasklet = state.add_tasklet(f"{label}_tasklet", {"inp"}, {"out"}, "out = inp")
        src = state.add_access("x")
        dest = state.add_access("s")
        state.add_edge(src, None, entry, "IN_x", dace.Memlet(f"x[0:{n}]"))
        entry.add_in_connector("IN_x")
        entry.add_out_connector("OUT_x")
        state.add_edge(entry, "OUT_x", tasklet, "inp", dace.Memlet("x[i]"))
        state.add_edge(entry, None, tasklet, None, dace.Memlet(None))
        exit_node.add_in_connector("IN_s")
        exit_node.add_out_connector("OUT_s")
        state.add_edge(tasklet, "out", exit_node, "IN_s", dace.Memlet("s[i]", wcr="lambda old, new: old + new"))
        state.add_edge(exit_node, "OUT_s", dest, None, dace.Memlet(f"s[0:{n}]", wcr="lambda old, new: old + new"))
        return entry, exit_node, dest

    if kind == "fill_then_wcr":
        _, _, fill_dest = add_fill("fill")
        wcr_entry, _, _ = add_wcr("acc")
        state.add_nedge(fill_dest, wcr_entry, dace.Memlet())
    elif kind == "wcr_then_fill":
        _, _, wcr_dest = add_wcr("acc")
        fill_entry, _, _ = add_fill("fill")
        state.add_nedge(wcr_dest, fill_entry, dace.Memlet())
    elif kind == "unordered":
        add_fill("fill")
        add_wcr("acc")
    elif kind == "order_into_exit":
        _, fill_exit, _ = add_fill("fill")
        _, _, wcr_dest = add_wcr("acc")
        state.add_nedge(wcr_dest, fill_exit, dace.Memlet())
    elif kind == "order_direct_dst":
        _, _, fill_dest = add_fill("fill")
        _, _, wcr_dest = add_wcr("acc")
        state.add_nedge(wcr_dest, fill_dest, dace.Memlet())
    else:
        raise ValueError(kind)
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("kind", ["fill_then_wcr", "wcr_then_fill"])
def test_an_ordered_wcr_writer_still_lifts_and_keeps_its_order(kind):
    """A same-array WCR writer that the state graph orders against the fill lets it lift, in that order."""
    sdfg = ordered_writer_sdfg(kind)
    state = next(iter(sdfg.states()))
    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    sdfg.validate()

    fills = [n for n in state.nodes() if isinstance(n, FillLibraryNode)]
    assert len(fills) == 1, f"the ordered fill must lift, got {len(fills)} FillLibraryNodes"
    libnode = fills[0]
    fill_dest = next(e.dst for e in state.out_edges(libnode) if not e.data.is_empty())
    wcr_dest = next(
        n
        for n in state.nodes()
        if isinstance(n, dace.nodes.AccessNode)
        and n.data == "s"
        and n is not fill_dest
        and any(e.data.wcr is not None for e in state.in_edges(n))
    )
    if kind == "fill_then_wcr":
        assert graphlib.has_path(state.nx, libnode, wcr_dest)
    else:
        assert graphlib.has_path(state.nx, wcr_dest, libnode)

    x = numpy.arange(8, dtype=numpy.float64) + 1.0
    s = numpy.full(8, 100.0)
    sdfg(s=s, x=x)
    expected = x if kind == "fill_then_wcr" else numpy.zeros(8)
    numpy.testing.assert_allclose(s, expected)


@pytest.mark.parametrize("kind", ["unordered", "order_into_exit", "order_direct_dst"])
def test_a_same_array_writer_the_lift_cannot_order_blocks_it(kind):
    """An unordered writer, or one ordered only through an edge the lift drops, keeps the fill a map."""
    sdfg = ordered_writer_sdfg(kind)
    AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    assert _get_num_memset_library_nodes(sdfg) == 0
    sdfg.validate()
    if kind != "unordered":
        s = numpy.full(8, 100.0)
        x = numpy.arange(8, dtype=numpy.float64) + 1.0
        sdfg(s=s, x=x)
        numpy.testing.assert_allclose(s, x)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
