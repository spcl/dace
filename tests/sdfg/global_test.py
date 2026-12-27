# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests of data containers that are global variables of the generated code (``AllocationLifetime.Global``)."""

import copy
import ctypes
import os
import subprocess

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.codegen import codegen
from dace.config import Config
from dace.sdfg.validation import InvalidSDFGError
from dace.transformation import pass_pipeline as ppl
from dace.transformation.auto.auto_optimize import auto_optimize
from dace.transformation.auto.data_placement import ApplyGPUStorage, MakeTransientsPersistent
from dace.transformation.interstate import GPUTransformSDFG, InlineMultistateSDFG, InlineSDFG, LoopToMap, StateFusion
from dace.transformation.passes.dead_dataflow_elimination import DeadDataflowElimination

GLOBAL = dtypes.AllocationLifetime.Global


def _add_global(sdfg: dace.SDFG, name: str, size=4, transient=True, dtype=dace.float64, **kwargs):
    return sdfg.add_array(name, [size], dtype, transient=transient, lifetime=GLOBAL, **kwargs)


def _increment_sdfg(name: str, variable: str, **kwargs) -> dace.SDFG:
    """Creates an SDFG that adds one to every element of a global variable."""
    sdfg = dace.SDFG(name)
    _add_global(sdfg, variable, **kwargs)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "increment",
        {"i": "0:4"},
        {"value": dace.Memlet(f"{variable}[i]")},
        "incremented = value + 1",
        {"incremented": dace.Memlet(f"{variable}[i]")},
        external_edges=True,
    )
    return sdfg


def _copy_sdfg(name: str, variable: str, output: str, **kwargs) -> dace.SDFG:
    """Creates an SDFG that copies a global variable to an argument."""
    sdfg = dace.SDFG(name)
    _add_global(sdfg, variable, **kwargs)
    sdfg.add_array(output, [4], dace.float64)
    state = sdfg.add_state()
    state.add_nedge(state.add_read(variable), state.add_write(output), dace.Memlet(f"{variable}[0:4]"))
    return sdfg


def _shared_between_nested_sdfgs(name: str) -> dace.SDFG:
    """Creates an SDFG in which one nested SDFG increments a global variable and another one reads it afterwards."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("result", [4], dace.float64)
    first = sdfg.add_state("first")
    first.add_nested_sdfg(_increment_sdfg("increment", "counter"), {}, {})
    second = sdfg.add_state_after(first, "second")
    node = second.add_nested_sdfg(_copy_sdfg("copy", "counter", "output"), {}, {"output"})
    second.add_edge(node, "output", second.add_write("result"), None, dace.Memlet("result[0:4]"))
    return sdfg


def _increment_twice_sdfg(name: str, variable: str) -> dace.SDFG:
    """Creates an SDFG that increments a global variable, first by itself and then in a nested SDFG."""
    sdfg = _increment_sdfg(name, variable)
    state = sdfg.add_state_after(sdfg.start_state)
    state.add_nested_sdfg(_increment_sdfg("increment", variable), {}, {}).no_inline = True
    return sdfg


def _library_with_variable(tmp_path, name: str, contents: str) -> str:
    """Compiles a shared library from C++ code."""
    source = tmp_path / f"{name}.cpp"
    source.write_text(contents)
    library = tmp_path / f"lib{name}.so"
    compiler = Config.get("compiler", "cpu", "executable") or "c++"
    subprocess.run([compiler, "-shared", "-fPIC", str(source), "-o", str(library)], check=True)
    return str(library)


def test_global_variable_keeps_its_contents_and_can_be_accessed_by_name():
    sdfg = _increment_sdfg("global_increment", "global_increment_values")
    assert "global_increment_values" not in sdfg.arglist()
    csdfg = sdfg.compile()
    csdfg()
    csdfg()
    values = csdfg.get_global_variable("global_increment_values")
    assert list(values) == [2, 2, 2, 2]

    # What is written from the outside is visible inside
    values[1] = 10
    csdfg()
    assert list(values) == [3, 11, 3, 3]


def test_global_scalar():
    sdfg = dace.SDFG("global_scalar")
    sdfg.add_scalar("global_scalar_value", dace.int64, transient=True, lifetime=GLOBAL)
    sdfg.add_array("result", [1], dace.int64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("add", {"value"}, {"updated", "out"}, "updated = value + 3\nout = value + 3")
    state.add_edge(state.add_read("global_scalar_value"), None, tasklet, "value", dace.Memlet("global_scalar_value[0]"))
    state.add_edge(
        tasklet, "updated", state.add_write("global_scalar_value"), None, dace.Memlet("global_scalar_value[0]")
    )
    state.add_edge(tasklet, "out", state.add_write("result"), None, dace.Memlet("result[0]"))
    csdfg = sdfg.compile()
    result = np.zeros([1], np.int64)
    for expected in (3, 6, 9):
        csdfg(result=result)
        assert result[0] == expected
    assert csdfg.get_global_variable("global_scalar_value")[0] == 9
    with pytest.raises(KeyError, match="does not define a global variable"):
        csdfg.get_global_variable("result")


def test_global_structure():
    pair = dace.data.Structure(
        {"first": dace.data.Scalar(dace.int32), "second": dace.data.Scalar(dace.float64)}, name="GlobalPair", byval=True
    )
    pair.transient = True
    pair.lifetime = GLOBAL
    sdfg = dace.SDFG("global_structure")
    sdfg.add_datadesc("global_structure_value", pair)
    sdfg.add_array("result", [1], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("add", {"value"}, {"updated", "out"}, "updated = value + 0.5\nout = value + 0.5")
    member = "global_structure_value.second"
    state.add_edge(state.add_read(member), None, tasklet, "value", dace.Memlet(f"{member}[0]"))
    state.add_edge(tasklet, "updated", state.add_write(member), None, dace.Memlet(f"{member}[0]"))
    state.add_edge(tasklet, "out", state.add_write("result"), None, dace.Memlet("result[0]"))
    csdfg = sdfg.compile()
    result = np.zeros([1])
    for expected in (0.5, 1.0):
        csdfg(result=result)
        assert result[0] == expected
    assert csdfg.get_global_variable("global_structure_value").second == 1.0


@pytest.mark.parametrize("inline", (False, True))
def test_global_variable_shared_by_nested_sdfgs(inline):
    sdfg = _shared_between_nested_sdfgs(f"global_shared_{inline}")
    if inline:
        assert sdfg.apply_transformations_repeated(InlineMultistateSDFG) == 2
        assert not any(isinstance(node, dace.nodes.NestedSDFG) for node, _ in sdfg.all_nodes_recursive())
        assert sdfg.arrays["counter"].lifetime is GLOBAL
    csdfg = sdfg.compile()
    result = np.zeros([4])
    for expected in (1, 2):
        csdfg(result=result)
        assert np.all(result == expected)


def test_global_variable_passed_to_a_nested_sdfg():
    """A global variable may also be an argument of a nested SDFG, whose descriptor is a copy of the original."""
    nested = _copy_sdfg("copy_argument", "values", "output")
    nested.arrays["values"].transient = False
    sdfg = dace.SDFG("global_as_argument")
    _add_global(sdfg, "values")
    sdfg.add_array("result", [4], dace.float64)
    first = sdfg.add_state()
    first.add_mapped_tasklet("set", {"i": "0:4"}, {}, "out = i", {"out": dace.Memlet("values[i]")}, external_edges=True)
    second = sdfg.add_state_after(first)
    node = second.add_nested_sdfg(nested, {"values"}, {"output"})
    second.add_edge(second.add_read("values"), None, node, "values", dace.Memlet("values[0:4]"))
    second.add_edge(node, "output", second.add_write("result"), None, dace.Memlet("result[0:4]"))
    result = np.zeros([4])
    sdfg(result=result)
    assert np.array_equal(result, np.arange(4))


def test_imported_global_variable(tmp_path):
    """A container that is not transient refers to a variable that is defined elsewhere."""
    library = _library_with_variable(
        tmp_path, "imported_values", 'extern "C" { double imported_values[4] = {1, 2, 3, 4}; }'
    )
    sdfg = _increment_sdfg("global_import", "imported_values", transient=False)
    copied = _copy_sdfg("copy_import", "imported_values", "output", transient=False)
    state = sdfg.add_state_after(sdfg.start_state)
    sdfg.add_array("result", [4], dace.float64)
    node = state.add_nested_sdfg(copied, {}, {"output"})
    state.add_edge(node, "output", state.add_write("result"), None, dace.Memlet("result[0:4]"))
    assert set(sdfg.arglist()) == {"result"}

    ctypes.CDLL(library, mode=ctypes.RTLD_GLOBAL)
    result = np.zeros([4])
    sdfg(result=result)
    assert np.array_equal(result, [2, 3, 4, 5])


def test_simplification_keeps_accesses_to_global_variables():
    sdfg = dace.SDFG("global_simplify")
    _add_global(sdfg, "global_simplify_values")
    sdfg.add_array("values", [4], dace.float64)
    sdfg.add_array("result", [4], dace.float64)
    state = sdfg.add_state()
    # A redundant copy, if the variable was private
    variable = state.add_access("global_simplify_values")
    state.add_nedge(state.add_read("values"), variable, dace.Memlet("values[0:4]"))
    state.add_nedge(variable, state.add_write("result"), dace.Memlet("global_simplify_values[0:4]"))
    sdfg.simplify()
    assert any(node.data == "global_simplify_values" for node in sdfg.start_state.data_nodes())

    values = np.random.rand(4)
    result = np.zeros([4])
    csdfg = sdfg.compile()
    csdfg(values=values, result=result)
    assert np.array_equal(result, values)
    assert np.array_equal(csdfg.get_global_variable("global_simplify_values"), values)


def test_writes_to_global_variables_are_not_dead():
    sdfg = _increment_sdfg("global_dead_write", "global_dead_write_values")
    elimination = DeadDataflowElimination()
    elimination.remove_persistent_memory = True
    ppl.Pipeline([elimination]).apply_pass(sdfg, {})
    assert sdfg.start_state.number_of_nodes() > 0

    # The same goes for nested SDFGs without outputs
    sdfg = dace.SDFG("global_dead_nested_write")
    sdfg.add_state().add_nested_sdfg(_increment_sdfg("increment", "counter"), {}, {})
    sdfg.simplify()
    accesses = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.AccessNode)]
    assert "counter" in {node.data for node in accesses}


def test_transformations_see_global_variables_of_nested_sdfgs():
    sdfg = _shared_between_nested_sdfgs("global_hidden_dependency")
    assert sdfg.apply_transformations_repeated([StateFusion, InlineSDFG]) == 0

    loop_sdfg = dace.SDFG("global_hidden_loop_dependency")
    loop = dace.sdfg.state.LoopRegion("loop", "i < 5", "i", "i = 0", "i = i + 1")
    loop_sdfg.add_node(loop, is_start_block=True)
    loop.add_state(is_start_block=True).add_nested_sdfg(_increment_sdfg("increment", "counter"), {}, {})
    assert loop_sdfg.apply_transformations(LoopToMap) == 0


def test_loops_do_not_privatize_global_variables():
    sdfg = dace.SDFG("global_in_loop")
    _add_global(sdfg, "last", size=1)
    loop = dace.sdfg.state.LoopRegion("loop", "i < 5", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state(is_start_block=True)
    tasklet = state.add_tasklet("set", {}, {"out"}, "out = i")
    state.add_edge(tasklet, "out", state.add_write("last"), None, dace.Memlet("last[0]"))
    assert sdfg.apply_transformations(LoopToMap) == 0


def test_only_private_transients_become_persistent():
    sdfg = _copy_sdfg("global_persistent", "global_persistent_values", "output")
    sdfg.add_transient("private", [4], dace.float64)
    state = sdfg.add_state_after(sdfg.start_state)
    state.add_nedge(state.add_read("output"), state.add_write("private"), dace.Memlet("output[0:4]"))

    assert MakeTransientsPersistent().apply_pass(sdfg, {}) == {sdfg.cfg_id: {"private"}}
    assert sdfg.arrays["private"].lifetime == dtypes.AllocationLifetime.Persistent
    assert sdfg.arrays["global_persistent_values"].lifetime == GLOBAL


def test_auto_optimize_keeps_global_variables():
    sdfg = _increment_sdfg("global_auto_optimize", "global_auto_optimize_values")
    auto_optimize(sdfg, dace.DeviceType.CPU)
    assert sdfg.arrays["global_auto_optimize_values"].lifetime == GLOBAL
    csdfg = sdfg.compile()
    csdfg()
    csdfg()
    assert list(csdfg.get_global_variable("global_auto_optimize_values")) == [2, 2, 2, 2]


@pytest.mark.parametrize("transient", (True, False), ids=("defined", "imported"))
def test_gpu_transformation_keeps_global_variables_on_the_host(transient):
    sdfg = _increment_sdfg("global_gpu_transform", "counter", transient=transient)
    sdfg.add_array("argument", [4], dace.float64)
    storage = sdfg.arrays["counter"].storage
    assert ApplyGPUStorage().apply_pass(sdfg, {}) == {"argument"}
    assert sdfg.apply_transformations(GPUTransformSDFG) == 1

    assert sdfg.arrays["counter"].lifetime == GLOBAL
    assert sdfg.arrays["counter"].storage == storage
    assert sdfg.arrays["counter"].transient == transient
    assert sdfg.arrays["gpu_counter"].storage == dtypes.StorageType.GPU_Global
    assert sdfg.arrays["gpu_counter"].is_private
    maps = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert [n.map.schedule for n in maps] == [dtypes.ScheduleType.GPU_Device]
    copies = {
        (e.src.data, e.dst.data)
        for e, _ in sdfg.all_edges_recursive()
        if isinstance(e.data, dace.Memlet)
        and isinstance(e.src, dace.nodes.AccessNode)
        and isinstance(e.dst, dace.nodes.AccessNode)
    }
    assert copies == {("counter", "gpu_counter"), ("gpu_counter", "counter")}
    sdfg.validate()


def test_gpu_transformation_of_global_variables_in_nested_sdfgs():
    # Every nested SDFG copies the variable from the host and back
    sdfg = _shared_between_nested_sdfgs("global_gpu_nested")
    assert sdfg.apply_transformations(GPUTransformSDFG, options={"simplify": False}) == 1
    for _, name, desc in sdfg.arrays_recursive():
        assert (desc.lifetime == GLOBAL) == (name == "counter")
    sdfg.validate()

    # A copy in the outer SDFG would not contain what the nested SDFG writes, so only the nested SDFG is transformed
    sdfg = _increment_twice_sdfg("global_gpu_hidden", "counter")
    assert sdfg.apply_transformations(GPUTransformSDFG, options={"simplify": False}) == 1
    (nested,) = (nsdfg for nsdfg in sdfg.all_sdfgs_recursive() if nsdfg is not sdfg)
    assert "gpu_counter" not in sdfg.arrays and "gpu_counter" in nested.arrays
    sdfg.validate()

    # Global variables cannot be used in kernels, so the map stays on the host
    sdfg = dace.SDFG("global_gpu_map")
    state = sdfg.add_state()
    entry, exit_node = state.add_map("repeat", {"i": "0:4"})
    node = state.add_nested_sdfg(_increment_sdfg("increment", "counter"), {}, {})
    state.add_nedge(entry, node, dace.Memlet())
    state.add_nedge(node, exit_node, dace.Memlet())
    sdfg.apply_transformations(GPUTransformSDFG)
    assert entry.map.schedule != dtypes.ScheduleType.GPU_Device
    sdfg.validate()

    # The members of global structures cannot be copied
    sdfg = dace.SDFG("global_gpu_structure")
    structure = dace.data.Structure({"value": dace.float64}, name="GlobalOnGPU", byval=True)
    structure.transient = True
    structure.lifetime = GLOBAL
    sdfg.add_datadesc("structure", structure)
    sdfg.add_state()
    sdfg.validate()
    assert sdfg.apply_transformations(GPUTransformSDFG) == 0


@pytest.mark.gpu
def test_auto_optimize_global_variables_on_gpu():
    sdfg = _increment_sdfg("global_auto_optimize_gpu", "global_auto_optimize_gpu_values")
    auto_optimize(sdfg, dace.DeviceType.GPU, use_gpu_storage=True)
    assert any(
        isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.GPU_Device
        for n, _ in sdfg.all_nodes_recursive()
    )
    csdfg = sdfg.compile()
    csdfg()
    csdfg()
    values = csdfg.get_global_variable("global_auto_optimize_gpu_values")
    assert list(values) == [2, 2, 2, 2]
    values[1] = 10
    csdfg()
    assert list(values) == [3, 11, 3, 3]


@pytest.mark.gpu
def test_gpu_transformation_sees_writes_of_nested_sdfgs():
    sdfg = _increment_twice_sdfg("global_gpu_twice", "global_gpu_twice_values")
    sdfg.apply_transformations(GPUTransformSDFG, options={"simplify": False})
    csdfg = sdfg.compile()
    csdfg()
    csdfg()
    assert list(csdfg.get_global_variable("global_gpu_twice_values")) == [4, 4, 4, 4]


def test_global_variable_survives_the_schedule_tree():
    sdfg = _shared_between_nested_sdfgs("global_schedule_tree")
    result = np.zeros([4])
    roundtrip = sdfg.as_schedule_tree().as_sdfg()
    variables = [name for _, name, desc in roundtrip.arrays_recursive() if desc.lifetime is GLOBAL]
    assert set(variables) == {"counter"}
    roundtrip(result=result)
    assert np.all(result == 1)


def test_global_variable_requires_a_constant_size():
    sdfg = dace.SDFG("global_symbolic_size")
    sdfg.add_symbol("size", dace.int64)
    _add_global(sdfg, "values", size=dace.symbol("size", dace.int64))
    sdfg.add_state()
    with pytest.raises(InvalidSDFGError, match="size of a global variable must be constant.*Persistent"):
        sdfg.validate()


def test_global_structures_are_stored_by_value():
    sdfg = dace.SDFG("global_structure_with_pointers")
    structure = dace.data.Structure({"values": dace.float64[4]}, name="GlobalWithPointer", byval=True)
    structure.transient = True
    structure.lifetime = GLOBAL
    sdfg.add_datadesc("structure", structure)
    sdfg.add_state()
    with pytest.raises(InvalidSDFGError, match="stored by value, including their members"):
        sdfg.validate()


def test_global_variable_may_have_the_size_of_a_constant():
    sdfg = dace.SDFG("global_constant_size")
    sdfg.add_constant("size", 4)
    _add_global(sdfg, "values", size=dace.symbol("size", dace.int64))
    sdfg.add_state()
    sdfg.validate()


@pytest.mark.parametrize(
    "storage", (dtypes.StorageType.GPU_Global, dtypes.StorageType.CPU_Pinned, dtypes.StorageType.CPU_ThreadLocal)
)
def test_global_variable_requires_host_memory(storage):
    sdfg = _increment_sdfg("global_storage", "values", storage=storage)
    with pytest.raises(InvalidSDFGError, match="global variables are always in ordinary host memory"):
        sdfg.validate()


def test_global_variable_cannot_be_used_in_a_gpu_kernel():
    sdfg = dace.SDFG("global_in_kernel")
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"i": "0:4"}, schedule=dtypes.ScheduleType.GPU_Device)
    node = state.add_nested_sdfg(_increment_sdfg("increment", "counter"), {}, {})
    state.add_nedge(entry, node, dace.Memlet())
    state.add_nedge(node, exit_node, dace.Memlet())
    with pytest.raises(InvalidSDFGError, match="cannot be accessed in a GPU kernel"):
        sdfg.validate()


@pytest.mark.parametrize(
    "change",
    ({"size": 5}, {"dtype": dace.float32}, {"transient": False}, {"alignment": 128}),
    ids=("size", "type", "defined_and_imported", "alignment"),
)
def test_global_variable_with_different_definitions(change):
    sdfg = dace.SDFG("global_different_definitions")
    arguments = {"size": 4, "dtype": dace.float64, "transient": True}
    _add_global(sdfg, "values", **arguments)
    nested = dace.SDFG("other_definition")
    alignment = change.get("alignment")
    _add_global(nested, "values", **{**arguments, **{k: v for k, v in change.items() if k != "alignment"}})
    if alignment is not None:
        nested.arrays["values"].alignment = alignment
    nested.add_state()
    sdfg.add_state().add_nested_sdfg(nested, {}, {})
    with pytest.raises(
        InvalidSDFGError, match='"values" is defined differently.*"global_different_definitions" and "other_definition"'
    ):
        sdfg.validate()
    # The names would clash or refer to the wrong variable, so code generation refuses as well
    with pytest.raises(InvalidSDFGError, match="defined differently"):
        codegen.generate_code(copy.deepcopy(sdfg), validate=False)


@pytest.mark.parametrize("kind", ("container", "symbol", "constant", "argument"))
def test_names_of_global_variables_are_unique(kind):
    nested = dace.SDFG("other_use")
    nested.add_state()
    sdfg = dace.SDFG("global_unique_names")
    _add_global(sdfg, "values")
    state = sdfg.add_state()
    if kind == "container":
        nested.add_array("values", [4], dace.float64, transient=True)
        state.add_nested_sdfg(nested, {}, {})
        expected = "another container"
    elif kind == "symbol":
        nested.add_symbol("values", dace.int64)
        state.add_nested_sdfg(nested, {}, {}, {"values": 1})
        expected = "a symbol"
    elif kind == "constant":
        nested.add_constant("values", 1)
        state.add_nested_sdfg(nested, {}, {})
        expected = "a constant"
    else:
        sdfg.add_array("other", [4], dace.float64)
        nested.add_array("values", [4], dace.float64)
        nested.start_state.add_mapped_tasklet(
            "read", {"i": "0:4"}, {"a": dace.Memlet("values[i]")}, "pass", {}, external_edges=True
        )
        node = state.add_nested_sdfg(nested, {"values"}, {})
        state.add_edge(state.add_read("other"), None, node, "values", dace.Memlet("other[0:4]"))
        expected = "an argument that receives other data"
    with pytest.raises(
        InvalidSDFGError, match=f'"values" is a global container.*is {expected} in the SDFG "other_use"'
    ):
        sdfg.validate()


if __name__ == "__main__":
    pytest.main([os.path.abspath(__file__)])
