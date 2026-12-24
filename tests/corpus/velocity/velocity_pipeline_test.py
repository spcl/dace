# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""ICON velocity tendencies through the pipeline: dace-fortran parses the Fortran, ``ConfigPropagation`` bakes the
namelist configuration into one external SDFG per combination, and each variant is parallelized -- and offloaded for
the GPU -- and checked against the gfortran build of the same source.

Needs a dace-fortran checkout in ``DACE_FORTRAN_ROOT`` (its velocity translation unit and its e2e harness), with
dace-fortran installed over this DaCe. The ``dace-fortran`` workflow provides both.
"""

import importlib.util
import json
import os
from pathlib import Path

import pytest

import dace
from dace.sdfg.state import ConditionalBlock
from dace.transformation.passes.config_propagation import ConfigPropagation
from tests.corpus.velocity.velocity_hook import block_maps, kernels, pipeline, without_fallbacks

pytestmark = [pytest.mark.long, pytest.mark.dace_fortran, pytest.mark.llvm22]

ENTRY = "mo_velocity_advection::velocity_tendencies"
DOMAINS = {"lvn_only": [0, 1], "istep": [1, 2], "ldeepatmo": [0], "lextra_diffu": [1]}
CONFIG_NAMES = tuple(DOMAINS)
#: Maps after parallelization per (lvn_only, istep); the unspecialized kernel has 39. Fewer maps is what
#: pruning the configuration branches buys, so a change here is a change in what the pipeline removes.
MAPS = {(0, 1): 34, (0, 2): 26, (1, 1): 27, (1, 2): 19}
#: The one loop with a run-time check ahead of it: the cell loop fills ``z_w_con_c`` and ``cfl_clipping`` for the columns
#: of one refinement range and reads them for another, which holds on ICON's meshes and is not known when compiling. The
#: counts are those of the arm that runs when the check holds, and every other loop is a map in both arms.
FALLBACK = "loop_jb_187"
#: Block maps kept on the host and the kernels they launch, per (lvn_only, istep).
#: ``maxvcfl = 0`` and ``vcflmax[jb] = maxvcfl``, one element per block, are statements of the host block loop: the
#: maximum over ``vcflmax`` is taken on the host, so a kernel for each would only add two launches per block and a copy.
OFFLOADED = {(0, 1): (8, 25), (0, 2): (7, 18), (1, 1): (6, 20), (1, 2): (5, 13)}


def launches(sdfg: dace.SDFG, host: dace.nodes.MapEntry) -> bool:
    """Whether a kernel lies in the scope of the block map ``host``, nested SDFGs included."""
    state = next(state for node, state in sdfg.all_nodes_recursive() if node is host)
    for node in state.scope_subgraph(host).nodes():
        inner = node.sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.NestedSDFG) else [(node, state)]
        if any(
            isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dace.ScheduleType.GPU_Device for n, parent in inner
        ):
            return True
    return False


def dace_fortran_root() -> Path:
    root = Path(os.environ.get("DACE_FORTRAN_ROOT", ""))
    assert (root / "dace_fortran").is_dir(), "DACE_FORTRAN_ROOT must name a dace-fortran checkout"
    return root


def velocity_source() -> Path:
    return dace_fortran_root() / "tests" / "icon" / "atmosphere" / "velocity_advection_inlined_single_tu.f90"


def load_dace_fortran_module(name: str, relative: str):
    """A dace-fortran test helper by path: this checkout's own ``tests`` package shadows dace-fortran's."""
    spec = importlib.util.spec_from_file_location(name, dace_fortran_root() / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def velocity_sdfg(out_dir: Path) -> dace.SDFG:
    from dace_fortran.build import build_sdfg

    return build_sdfg(velocity_source().read_text(), entry=ENTRY, name="velocity_tendencies", out_dir=str(out_dir))


def config(lvn_only: int, istep: int) -> dict[str, int]:
    return {"lvn_only": lvn_only, "istep": istep, "ldeepatmo": 0, "lextra_diffu": 1}


def branch_conditions(sdfg: dace.SDFG) -> list[str]:
    return [
        cond.as_string
        for block in sdfg.all_control_flow_blocks(recursive=True)
        if isinstance(block, ConditionalBlock)
        for cond, branch in block.branches
        if cond is not None
    ]


def run_against_gfortran(lvn_only: int, istep: int, device: str, monkeypatch) -> dict:
    root = dace_fortran_root()
    harness = load_dace_fortran_module("dace_fortran_e2e", "tests/icon/ocean/_ocean_e2e.py")
    mesh = load_dace_fortran_module("dace_fortran_icon_mesh", "tests/icon/atmosphere/_icon_mesh.py")

    # The harness child imports dace-fortran's ``tests`` package and this hook by name
    paths = [str(root), str(Path(__file__).resolve().parent), os.environ.get("PYTHONPATH", "")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in paths if p))
    monkeypatch.setenv("OCEAN_E2E_SDFG_HOOK", "velocity_hook:run")
    monkeypatch.setenv("VT_CONFIG", json.dumps(config(lvn_only, istep)))
    monkeypatch.setenv("VT_DEVICE", device)
    # A random 8 x 8 block patch with locality-biased connectivity, 7 full levels
    patch = mesh.velocity_patch(refin_extent=harness._REFIN_CTRL_EXTENT)
    # nflatlev is a DO lower bound, so its BSS 0 would start jk at 0, out of bounds
    patch["module_seeds"] |= {"nflatlev": 1, "nrdmax": 1, "lextra_diffu": 1}
    result = harness.run_kernel_e2e(
        velocity_source(),
        ENTRY,
        seed=1001,
        scalar_overrides={"lvn_only": lvn_only, "istep": istep, "ldeepatmo": 0},
        **patch,
    )
    assert result["passed"], result["output"][-3500:]
    assert f"VT_PIPELINE maps={MAPS[lvn_only, istep]} loops=0 fallbacks=['{FALLBACK}']" in result["output"]
    assert result["n_changed"] > 0, "no output changed: the kernel did no work"
    return result


def test_config_propagation_prunes_every_config_branch(tmp_path):
    sdfg = velocity_sdfg(tmp_path)
    before = len(branch_conditions(sdfg))
    out = tmp_path / "variants"
    root = ConfigPropagation(DOMAINS, str(out)).apply_pass(sdfg, {})

    dispatch = [b for b in root.nodes() if isinstance(b, ConditionalBlock)]
    # One branch per variant, then the generic fallback for values outside the domains
    assert len(dispatch) == 1 and len(dispatch[0].branches) == len(MAPS) + 1
    variants = sorted(f"velocity_tendencies_lvn_only_{l}_istep_{s}_ldeepatmo_0_lextra_diffu_1.sdfgz" for l, s in MAPS)
    assert sorted(p.name for p in out.iterdir()) == sorted(variants + ["velocity_tendencies_generic.sdfgz"])
    for name in variants:
        variant = dace.SDFG.from_file(str(out / name))
        conditions = branch_conditions(variant)
        assert not [c for c in conditions if any(n in c for n in CONFIG_NAMES)], name
        assert len(conditions) < before, name


@pytest.mark.parametrize("lvn_only, istep", sorted(MAPS))
def test_cpu_pipeline_matches_gfortran(lvn_only, istep, monkeypatch):
    result = run_against_gfortran(lvn_only, istep, "cpu", monkeypatch)
    assert result["max_diff"] == 0.0, f"differs from gfortran, max |d| = {result['max_diff']:.3e}"


@pytest.mark.parametrize("lvn_only, istep", sorted(OFFLOADED))
def test_gpu_offload_launches_from_the_block_loops(lvn_only, istep, tmp_path):
    """Every block loop stays a host loop and launches its column work: what the GPU runner runs, checked anywhere.
    A block loop that launches nothing (the maximum over the blocks' CFL numbers) is threaded as in the CPU form."""
    sdfg = velocity_sdfg(tmp_path)
    pipeline(sdfg, config(lvn_only, istep), "gpu")
    sdfg.validate()

    parallel, fallbacks = without_fallbacks(sdfg)
    assert fallbacks == [FALLBACK]
    assert (len(block_maps(parallel)), kernels(parallel)) == OFFLOADED[lvn_only, istep]
    hosts = block_maps(sdfg)
    # A block loop that launches kernels runs them one block at a time; one left with host work only runs as its CPU
    # form does, threaded unless canonicalization left it sequential
    schedules = {entry.map.label: (entry.map.schedule, launches(sdfg, entry)) for entry in hosts}
    host_forms = (dace.ScheduleType.Sequential, dace.ScheduleType.CPU_Multicore)
    assert all(
        schedule == dace.ScheduleType.Sequential if launched else schedule in host_forms
        for schedule, launched in schedules.values()
    ), schedules
    assert any(code.title == "CUDA" for code in sdfg.generate_code())


@pytest.mark.gpu
@pytest.mark.parametrize("lvn_only, istep", sorted(OFFLOADED))
def test_gpu_pipeline_matches_gfortran(lvn_only, istep, monkeypatch):
    result = run_against_gfortran(lvn_only, istep, "gpu", monkeypatch)
    host_maps, launched = OFFLOADED[lvn_only, istep]
    assert f"VT_GPU host_maps={host_maps} kernels={launched}" in result["output"]
    # nvcc contracts a * b + c into one rounding where gfortran rounds twice
    assert result["max_diff"] <= 1e-14, f"differs from gfortran, max |d| = {result['max_diff']:.3e}"
