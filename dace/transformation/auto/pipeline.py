# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The auto-optimization pass pipeline."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import sympy

from dace import SDFG, config, dtypes, properties
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.auto.data_placement import (
    ApplyGPUStorage,
    MakeTransientsPersistent,
    MoveSmallArraysToStack,
    OffloadToGPU,
)
from dace.transformation.auto.fusion import GreedySubgraphFusion, SimplifyAndFuseMaps, StencilFusion
from dace.transformation.auto.library_nodes import ExpandLibraryNodes, SetFastImplementations
from dace.transformation.auto.parallelization import (
    AutoParallelize,
    CollapseMaps,
    CollapseOptimizedMaps,
    EliminateTrivialMaps,
    MoveLoopsIntoMaps,
)
from dace.transformation.auto.wcr_tiling import TileWCRs


@properties.make_properties
@transformation.explicit_cf_compatible
class DisableOpenMPSections(ppl.Pass):
    """
    Disables OpenMP parallel sections in an SDFG and its nested SDFGs. This usually increases performance at the
    expense of parallelism within a state.
    """

    CATEGORY: str = "Optimization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing  # Only modifies a property of the SDFG itself

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.NestedSDFGs)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """
        Disables OpenMP sections.

        :param sdfg: The SDFG to modify.
        :param pipeline_results: The results of previous pipeline steps.
        :return: The number of modified SDFGs, or None if there were none.
        """
        modified = [nsdfg for nsdfg in sdfg.all_sdfgs_recursive() if nsdfg.openmp_sections]
        for nsdfg in modified:
            nsdfg.openmp_sections = False
        return len(modified) or None


@properties.make_properties
@transformation.explicit_cf_compatible
class SpecializeSymbols(ppl.Pass):
    """Specializes an SDFG for known values of its free symbols."""

    CATEGORY: str = "Optimization"

    symbols = properties.Property(
        dtype=dict, default={}, category="Parameters", desc="Maps symbol names to their (integer or real) values."
    )

    def __init__(self, symbols: dict[str, Any] | None = None):
        """
        :param symbols: Maps symbols to values. Entries that are not numbers are ignored, so that all arguments of a
                        program can be given.
        """
        self.symbols = {
            str(s): int(v) if isinstance(v, sympy.Integer) else v
            for s, v in (symbols or {}).items()
            if isinstance(v, (int, float, sympy.Integer))
        }

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Symbols | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.Symbols)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, Any] | None:
        """
        Adds the known free symbols of the given SDFG as constants.

        :param sdfg: The SDFG to modify.
        :param pipeline_results: The results of previous pipeline steps.
        :return: The symbols that were specialized with their values, or None if there were none.
        """
        free_symbols = sdfg.free_symbols
        known_symbols = {s: v for s, v in self.symbols.items() if s in free_symbols}
        sdfg.specialize(known_symbols)
        return known_symbols or None

    def report(self, pass_retval: dict[str, Any]) -> str:
        return f"Specializing the SDFG for symbols {pass_retval}"


def _contained_passes(pipeline: ppl.Pipeline) -> Iterator[ppl.Pass]:
    """Iterates over the passes in a pipeline, including the ones in nested pipelines."""
    for p in pipeline.passes:
        yield p
        if isinstance(p, ppl.Pipeline):
            yield from _contained_passes(p)


@dataclass(unsafe_hash=True)
@properties.make_properties
@transformation.explicit_cf_compatible
class AutoOptimizePass(ppl.Pipeline):
    """
    A pipeline of heuristics that optimizes an SDFG to decent performance on a device. In order, it:

        * Removes trivial maps, converts loops to maps, and collapses nested maps
        * Offloads the SDFG to the GPU, if the GPU is the target device
        * Simplifies the SDFG and greedily fuses maps, then stencils
        * Moves loops into maps
        * Tiles maps with write-conflict resolution and streams, and collapses the resulting maps
        * Chooses the fastest implementation of every library node, which code generation expands
        * Disables OpenMP sections, moves small arrays to the stack, and makes other transients persistent
        * Specializes the SDFG for the given symbol values

    The properties of the pipeline configure its passes when the object is created. All other properties of the passes
    can be set with ``pass_options``. For example:

    .. code-block:: python

        AutoOptimizePass(
            device=dace.DeviceType.GPU,
            tile_size=64,
            skip={'MoveLoopsIntoMaps'},
            pass_options={'GreedySubgraphFusion.permutations_only': False},
        ).apply_pass(sdfg, {})

    :note: These heuristics are still experimental and may harm correctness in certain cases.
    """

    CATEGORY: str = "Optimization"

    device = properties.EnumProperty(
        dtype=dtypes.DeviceType,
        default=dtypes.DeviceType.CPU,
        category="Parameters",
        desc="The device to optimize for.",
    )
    symbols = properties.Property(
        dtype=dict, default={}, category="Parameters", desc="Known symbol values to specialize the SDFG for."
    )
    use_gpu_storage = properties.Property(
        dtype=bool,
        default=False,
        category="Parameters",
        desc="Change the storage of non-transient data to GPU global memory if the device is a GPU.",
    )
    tile_size = properties.Property(
        dtype=int,
        default=None,
        allow_none=True,
        category="Parameters",
        desc="Tile size of write-conflicted maps, and the maximum size of arrays on the stack. None uses the "
        "configuration entry `optimizer.autotile_size`.",
    )
    prefer_partial_parallelism = properties.Property(
        dtype=bool,
        default=None,
        allow_none=True,
        category="Parameters",
        desc="Prefer extracting parallel dimensions over tiling write-conflicted maps. None uses the configuration "
        "entry `optimizer.autotile_partial_parallelism`.",
    )
    stencil_tile_strides = properties.ShapeProperty(
        dtype=tuple, default=(1,), category="Parameters", desc="Strides of stencil tiles in each dimension."
    )
    library_priority = properties.ListProperty(
        element_type=str,
        default=[],
        category="Parameters",
        desc="Library node implementations that take priority over the ones detected for the device, in order.",
    )
    library_blocklist = properties.ListProperty(
        element_type=str, default=[], category="Parameters", desc="Library node implementations that must not be used."
    )
    skip = properties.SetProperty(
        element_type=str, default=set(), category="Applicability", desc="Set of pass names to skip."
    )
    validate = properties.Property(
        dtype=bool,
        default=True,
        category="Diagnostics",
        desc="Whether to validate the SDFG at the end of the pipeline.",
    )
    validate_all = properties.Property(
        dtype=bool, default=False, category="Diagnostics", desc="Whether to validate the SDFG after each pass."
    )

    def __init__(
        self,
        device: dtypes.DeviceType = dtypes.DeviceType.CPU,
        symbols: dict[str, Any] | None = None,
        use_gpu_storage: bool = False,
        tile_size: int | None = None,
        prefer_partial_parallelism: bool | None = None,
        stencil_tile_strides: tuple[int, ...] = (1,),
        library_priority: list[str] | None = None,
        library_blocklist: list[str] | None = None,
        skip: set[str] | None = None,
        validate: bool = True,
        validate_all: bool = False,
        pass_options: dict[str, Any] | None = None,
    ):
        """
        Creates the pipeline. See the properties of this class for the parameters that are not listed below.

        :param skip: Names of passes to skip. A pass that another one depends on cannot be skipped by itself.
        :param pass_options: Values for other properties of the passes, given as ``{'PassName.property': value}``.
        :raises ValueError: If a skipped pass or an option does not refer to a pass of this pipeline.
        """
        self.device = device
        self.use_gpu_storage = use_gpu_storage
        self.tile_size = tile_size
        self.prefer_partial_parallelism = prefer_partial_parallelism
        self.stencil_tile_strides = stencil_tile_strides
        self.library_priority = library_priority or []
        self.library_blocklist = library_blocklist or []
        self.skip = skip or set()
        self.validate = validate
        self.validate_all = validate_all

        specialize = SpecializeSymbols(symbols)
        self.symbols = specialize.symbols

        gpu_passes = [ApplyGPUStorage(), OffloadToGPU()]
        passes: list[ppl.Pass] = [
            EliminateTrivialMaps(validate_all=validate_all),
            # The CPU lifts a loop that refills a problem-sized buffer, its private copies on the heap
            AutoParallelize(validate_all=validate_all, private_large_fills=device == dtypes.DeviceType.CPU),
            CollapseMaps(validate_all=validate_all),
            *gpu_passes,
            SimplifyAndFuseMaps(validate_all=validate_all),
            GreedySubgraphFusion(),
            StencilFusion(tile_strides=stencil_tile_strides, unroll_loops=device == dtypes.DeviceType.GPU),
            MoveLoopsIntoMaps(validate_all=validate_all),
            TileWCRs(tile_size, prefer_partial_parallelism),
            CollapseOptimizedMaps(validate_all=validate_all),
            SetFastImplementations(device, library_priority, library_blocklist),
            # Code generation expands the nodes: until then, a Gemm is a Gemm to whatever pass comes next
            ExpandLibraryNodes(expand=False),
            DisableOpenMPSections(),
            MoveSmallArraysToStack(tile_size),
            MakeTransientsPersistent(device),
            specialize,
        ]
        all_names = {type(p).__name__ for p in passes}
        if unknown := self.skip - all_names:
            raise ValueError(f"Cannot skip passes that are not in the pipeline: {sorted(unknown)}")

        excluded = set(self.skip)
        if device != dtypes.DeviceType.GPU:
            excluded |= {type(p).__name__ for p in gpu_passes}
        elif not use_gpu_storage:
            excluded.add(ApplyGPUStorage.__name__)
        super().__init__([p for p in passes if type(p).__name__ not in excluded])

        # The pipeline adds missing dependencies by itself
        contained = list(_contained_passes(self))
        if required := self.skip & {type(p).__name__ for p in self.passes}:
            raise ValueError(f"Cannot skip passes that other passes depend on: {sorted(required)}")

        pass_options = pass_options or {}
        all_names |= {type(p).__name__ for p in contained}
        if unknown := {option for option in pass_options if option.split(".")[0] not in all_names}:
            raise ValueError(f"Options refer to passes that are not in the pipeline: {sorted(unknown)}")
        for p in contained:
            p.set_opts(pass_options)

    def pass_order(self) -> Iterable[ppl.Pass]:
        """
        Applies the passes in the order in which they are listed. Passes that others depend on are not applied by
        themselves, but before the passes that need them.

        :return: The passes to apply.
        """
        dependencies = {dep if isinstance(dep, type) else type(dep) for dep in ppl.unique_dependencies(self.passes)}
        return [p for p in self.passes if type(p) not in dependencies]

    def apply_subpass(self, sdfg: SDFG, p: ppl.Pass, state: dict[str, Any]) -> Any | None:
        # A nested pipeline tracks which of its own results are valid, so it starts without the results of this one
        result = p.apply_pass(sdfg, {} if isinstance(p, ppl.Pipeline) else state)
        if result is None:
            return None

        sdfg.reset_cfg_list()
        if config.Config.get_bool("debugprint") and not isinstance(p, ppl.Pipeline):
            if report := p.report(result):
                print(report)
        if self.validate_all:
            sdfg.validate()
        return result

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, Any] | None:
        """
        Optimizes the given SDFG in-place.

        :param sdfg: The SDFG to optimize.
        :param pipeline_results: The results of previous pipeline steps.
        :return: A dictionary of ``{Pass subclass name: return value}`` for applied passes, or None if no pass applied.
        """
        result = super().apply_pass(sdfg, pipeline_results)
        if self.validate and not self.validate_all:
            sdfg.validate()
        return result
