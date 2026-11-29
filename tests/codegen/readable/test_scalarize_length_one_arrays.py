# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The readable generator's length-one-array conversion switch and its ABI boundaries."""

import numpy as np

import dace
from dace import data as dt
from dace.config import set_temporary
from dace.transformation.passes.length_one_array_scalar_conversion import ConvertLengthOneArraysToScalars
from tests.codegen.readable.common import EXPERIMENTAL, LEGACY, generated_code, run_isolated, use_implementation

SCALARIZE_KEY = ("compiler", "cpu", "codegen_params", "scalarize_length_one_arrays")


def length_one_sdfg(name: str) -> dace.SDFG:
    """Add a signature scalar through a length-one transient buffer."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("inp", [1], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_transient("tmp", [1], dace.float64)
    init = sdfg.add_state("init")
    init.add_nedge(init.add_read("inp"), init.add_access("tmp"), dace.Memlet("tmp[0]"))
    finish = sdfg.add_state_after(init, "finish")
    entry, exit_node = finish.add_map("m", {"i": "0:1"})
    tasklet = finish.add_tasklet("add", {"a", "b"}, {"o"}, "o = a + b")
    finish.add_memlet_path(finish.add_read("inp"), entry, tasklet, dst_conn="a", memlet=dace.Memlet("inp[i]"))
    finish.add_memlet_path(finish.add_access("tmp"), entry, tasklet, dst_conn="b", memlet=dace.Memlet("tmp[i]"))
    finish.add_memlet_path(tasklet, exit_node, finish.add_write("out"), src_conn="o", memlet=dace.Memlet("out[i]"))
    sdfg.validate()
    return sdfg


def generate(name: str, scalarize: bool, implementation: str = EXPERIMENTAL) -> str:
    with (
        use_implementation(implementation),
        set_temporary(*SCALARIZE_KEY, value=scalarize),
    ):
        return generated_code(length_one_sdfg(name))


def test_default_backend_is_legacy_opt_in():
    assert dace.Config.get_default("compiler", "cpu", "implementation") == LEGACY


def test_scalar_switch_controls_storage_without_changing_the_signature():
    scalar = generate("scalarized", True)
    array = generate("kept_array", False)
    assert "double tmp;" in scalar
    assert "double* __restrict__ tmp =" not in scalar
    assert "double* __restrict__ tmp =" in array
    for code, name in ((scalar, "scalarized"), (array, "kept_array")):
        assert (
            f"__program_{name}_internal({name}_state_t*__state, double * __restrict__ inp, double * __restrict__ out)"
            in code
        )


def test_legacy_ignores_the_scalar_switch():
    assert generate("legacy_scalar", True, LEGACY) == generate("legacy_scalar", False, LEGACY)


def test_scalar_switch_variants_match_legacy():

    def run(implementation: str, scalarize: bool):

        def build_and_run():
            with (
                use_implementation(implementation),
                set_temporary(*SCALARIZE_KEY, value=scalarize),
            ):
                compiled = length_one_sdfg(f"scalarize_run_{implementation}_{scalarize}").compile()
            inp = np.array([3.5])
            out = np.zeros(1)
            compiled(inp=inp, out=out)
            return {"out": out}

        return run_isolated(build_and_run)

    legacy = run(LEGACY, False)
    for scalarize in (True, False):
        readable = run(EXPERIMENTAL, scalarize)
        np.testing.assert_array_equal(readable["out"], legacy["out"])
        np.testing.assert_array_equal(readable["out"], np.array([7.0]))


def test_readable_codegen_does_not_mutate_cuda_arguments():
    before = dace.Config.get("compiler", "cuda", "args")
    generate("cuda_args_unchanged", True)
    assert dace.Config.get("compiler", "cuda", "args") == before


def test_scalar_conversion_excludes_gpu_kernel_outputs():
    sdfg = dace.SDFG("gpu_output")
    sdfg.add_array("a", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_transient("acc", [1], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "sum",
        {"i": "0:8"},
        {"a": dace.Memlet("a[i]")},
        "o = a",
        {"o": dace.Memlet("acc[0]", wcr="lambda x, y: x + y")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    converted = ConvertLengthOneArraysToScalars(skip_gpu_outputs=True).apply_pass(sdfg, {})
    assert converted is None or "acc" not in converted
    assert isinstance(sdfg.arrays["acc"], dt.Array)


if __name__ == "__main__":
    test_default_backend_is_legacy_opt_in()
    test_scalar_switch_controls_storage_without_changing_the_signature()
    test_legacy_ignores_the_scalar_switch()
    test_scalar_switch_variants_match_legacy()
    test_readable_codegen_does_not_mutate_cuda_arguments()
    test_scalar_conversion_excludes_gpu_kernel_outputs()
