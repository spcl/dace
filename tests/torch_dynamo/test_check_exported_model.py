# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Exercise the exported-model inspection sample's explicit compilation pipeline."""

import json
import sys

import pytest

pytest.importorskip("torch")

import torch

import dace
from samples.ml import check_exported_model


class _ExportedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("offset", torch.tensor(0.25))

    def forward(self, x, *, shift):
        self.offset.add_(1.0)
        x.add_(shift)
        return {"result": torch.sin(x) * 2 + self.offset, "aliases": (x, x[:, 0]), "constant": 7}


@pytest.mark.torch
@pytest.mark.parametrize("optimize", [False, True])
def test_explicit_sdfg_pipeline(tmp_path, monkeypatch, optimize):
    """Preserve kwargs, output structure, aliases and mutations through the prepared runtime."""
    model_path = tmp_path / "model.pt2"
    exported = torch.export.export(_ExportedModel(), (torch.randn(3, 4),), kwargs={"shift": 0.5})
    torch.export.save(exported, model_path)
    output_dir = tmp_path / "inspection"
    argv = ["check_exported_model", str(model_path), "--output-dir", str(output_dir)]
    if not optimize:
        argv.append("--no-auto-optimize")
    monkeypatch.setattr(sys, "argv", argv)
    assert check_exported_model.main() == 0
    report = json.loads((output_dir / "report.json").read_text())
    assert report["correctness"] == "passed"
    graph = report["graphs"][0]
    before = dace.SDFG.from_file(graph["before_lowering"])
    after = dace.SDFG.from_file(graph["after_lowering"])
    assert before.name == after.name
    if optimize:
        optimized = dace.SDFG.from_file(graph["optimized"])
        count_maps = lambda sdfg: sum(isinstance(n, dace.nodes.MapEntry) for n, _ in sdfg.all_nodes_recursive())
        assert count_maps(optimized) < count_maps(after)
    else:
        assert "optimized" not in graph


@pytest.mark.torch
def test_generate_gpu_sdfg_without_compilation(tmp_path, monkeypatch):
    """A saved GPU graph generates sources without a GPU or a compiler invocation."""
    sdfg = dace.SDFG("gpu_code_review")
    for name in ("x", "y"):
        sdfg.add_array(name, [16], dace.float32, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "twice",
        {"i": "0:16"},
        {"a": dace.Memlet("x[i]")},
        "b = 2 * a",
        {"b": dace.Memlet("y[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    model_path = tmp_path / "gpu.sdfgz"
    sdfg.save(str(model_path))
    output_dir = tmp_path / "inspection"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_exported_model",
            str(model_path),
            "--generate-only",
            "--gpu-backend",
            "hip",
            "--output-dir",
            str(output_dir),
        ],
    )

    def forbidden_compile(*args, **kwargs):
        pytest.fail("generation-only mode must not compile the SDFG")

    monkeypatch.setattr(dace.SDFG, "compile", forbidden_compile)
    assert check_exported_model.main() == 0
    report = json.loads((output_dir / "report.json").read_text())
    assert report["correctness"] == "not checked"
    assert report["max_concurrent_streams"] == -1
    source_dir = output_dir / "code" / "src"
    assert list(source_dir.rglob("*.cpp"))
    gpu_sources = list((source_dir / "cuda" / "hip").glob("*.cpp"))
    assert gpu_sources
    assert any("__global__" in source.read_text() for source in gpu_sources)
    code = "\n".join(source.read_text() for source in source_dir.rglob("*.cpp"))
    assert "hipStreamSynchronize" not in code
    assert "hipStreamWaitEvent" not in code
    assert "hipEventRecord" not in code
    assert "gpu_context->streams[0]" not in code
    assert "_args, 0, nullptr);" in code
