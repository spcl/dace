# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""SDFG canonicalization pipeline."""

import contextlib
import os
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from dace import SDFG, data, properties, symbolic
from dace.config import Config, set_temporary
from dace.libraries.fft.hermitian import MarkHermitianInputs
from dace.ordered import OrderedSet
from dace.sdfg.state import ControlFlowRegion
from dace.sdfg.utils import specialize_scalars, specialize_symbols
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.dataflow.map_collapse import MapCollapse
from dace.transformation.dataflow.map_for_loop import MapToForLoop
from dace.transformation.dataflow.mapreduce import MapReduceFusion, MapWCRFusion
from dace.transformation.dataflow.nested_map_fission import NestedMapFission
from dace.transformation.dataflow.redundant_array import RedundantArray, RedundantMapReadCopy
from dace.transformation.dataflow.trivial_map_elimination import TrivialMapElimination
from dace.transformation.interstate.trivial_loop_elimination import TrivialLoopElimination
from dace.transformation.passes.analysis import canon_stats
from dace.transformation.passes.analysis.float_to_discrete import FloatToDiscreteFlow
from dace.transformation.passes.analysis.infer_premises import InferPremises
from dace.transformation.passes.array_elimination import ArrayElimination
from dace.transformation.passes.assignment_and_copy_kernel_to_memset_and_memcpy import (
    AssignmentAndCopyKernelToMemsetAndMemcpy,
)
from dace.transformation.passes.break_anti_dependence import BreakAntiDependence
from dace.transformation.passes.canonicalize.cascade_iedge_assignments_up import (
    CascadeInterstateEdgeAssignmentsUp,
    HoistAssignmentsToLoopBodyHead,
)
from dace.transformation.passes.canonicalize.collapse_noop_cast import CollapseNoOpCast
from dace.transformation.passes.canonicalize.dead_stores import EliminateDeadStores
from dace.transformation.passes.canonicalize.eliminate_trivial_tasklets import EliminateTrivialTasklets
from dace.transformation.passes.canonicalize.empty_state_elimination import EmptyStateElimination
from dace.transformation.passes.canonicalize.expand_fill_copy import ExpandFillCopy
from dace.transformation.passes.canonicalize.expand_index_remaps import ExpandIndexRemaps
from dace.transformation.passes.canonicalize.forward_to_element import ForwardToElement
from dace.transformation.passes.canonicalize.fuse_scopes import FuseScopes
from dace.transformation.passes.canonicalize.guards import NormalizeGuards
from dace.transformation.passes.canonicalize.hoist_element_seed import HoistElementSeed
from dace.transformation.passes.canonicalize.hoist_symbol_assignments import HoistSymbolAssignments
from dace.transformation.passes.canonicalize.idiom_recognition.carried import (
    FoldCombines,
    LiftReductions,
    ReductionPhase,
)
from dace.transformation.passes.canonicalize.idiom_recognition.lift_contractions import LiftContractions
from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import LiftScans
from dace.transformation.passes.canonicalize.idiom_recognition.recognize import IdiomRecognition
from dace.transformation.passes.canonicalize.induction_variable_substitution import (
    ClosedFormSubstitution,
    LoopCarriedRotationSubstitution,
)
from dace.transformation.passes.canonicalize.inline_scalar_constants import InlineScalarConstants
from dace.transformation.passes.canonicalize.loop_distribution import DistributeLoops
from dace.transformation.passes.canonicalize.merge_duplicate_reads import MergeDuplicateReads
from dace.transformation.passes.canonicalize.merge_duplicate_scalars import MergeDuplicateScalars
from dace.transformation.passes.canonicalize.move_loop_into_map_gated import MoveLoopIntoMapGated
from dace.transformation.passes.canonicalize.normalization.demote_non_structural_symbols import (
    DemoteNonStructuralSymbols,
)
from dace.transformation.passes.canonicalize.normalization.iteration_domains import NormalizeIterationDomains
from dace.transformation.passes.canonicalize.normalization.normalize_integer_division import NormalizeIntegerDivision
from dace.transformation.passes.canonicalize.normalization.normalize_map_body import NormalizeMapBody
from dace.transformation.passes.canonicalize.normalization.normalize_negative_stride import NormalizeNegativeStride
from dace.transformation.passes.canonicalize.normalization.normalize_returns import NormalizeReturnedArguments
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR
from dace.transformation.passes.canonicalize.normalization.revert_nonreduction_wcr import RevertNonReductionWCR
from dace.transformation.passes.canonicalize.one_element_copies_to_tasklets import OneElementCopiesToTasklets
from dace.transformation.passes.canonicalize.premises import PremiseRewrites
from dace.transformation.passes.canonicalize.premises.assume_symbol_constraints import (
    AssumeSymbolConstraints,
    declare_nonnegative_symbols,
)
from dace.transformation.passes.canonicalize.prune_and_inline_nested_sdfgs import PruneAndInlineNestedSDFGs
from dace.transformation.passes.canonicalize.redundant_ordering_edge_elimination import RedundantOrderingEdgeElimination
from dace.transformation.passes.canonicalize.reorder_state_for_loop_fusion import ReorderStateForLoopFusion
from dace.transformation.passes.canonicalize.require_structured_control_flow import RequireStructuredControlFlow
from dace.transformation.passes.canonicalize.reroll_unrolled_loops import RerollUnrolledLoops
from dace.transformation.passes.canonicalize.route_ordering_through_data import RouteOrderingThroughData
from dace.transformation.passes.canonicalize.shrink_map_local_transients import ShrinkMapLocalTransients
from dace.transformation.passes.canonicalize.split_local_transients import SplitLocalTransients
from dace.transformation.passes.canonicalize.supply_num_threads import SupplyNumThreads
from dace.transformation.passes.canonicalize.symbol_dedup import SymbolDedup
from dace.transformation.passes.canonicalize.symmetrize import LiftSymmetrize
from dace.transformation.passes.canonicalize.untile_loops import UntileMaps
from dace.transformation.passes.canonicalize.value_forwarding import ForwardValues
from dace.transformation.passes.canonicalize.while_to_for import WhileToFor
from dace.transformation.passes.consolidate_edges import ConsolidateEdges
from dace.transformation.passes.constant_propagation import ConstantPropagation
from dace.transformation.passes.constant_tables import ConstantTables, read_constant_tables
from dace.transformation.passes.cpu_specialization.recompute_elementwise_reads import RecomputeElementwiseReads
from dace.transformation.passes.dead_dataflow_elimination import DeadDataflowElimination
from dace.transformation.passes.dead_state_elimination import DeadStateElimination
from dace.transformation.passes.detach_disjoint_reads import DetachDisjointReads
from dace.transformation.passes.empty_loop_elimination import EmptyLoopElimination
from dace.transformation.passes.equalize_symbol_dtypes import EqualizeSymbolDtypes, equalize
from dace.transformation.passes.fusion_inline import FuseStates, InlineControlFlowRegions
from dace.transformation.passes.length_one_array_scalar_conversion import ConvertLengthOneArraysToScalars
from dace.transformation.passes.loop_invariant_code_motion import LoopInvariantCodeMotion
from dace.transformation.passes.minimize_access_strides import MinimizeAccessStrides
from dace.transformation.passes.optional_arrays import OptionalArrayInference
from dace.transformation.passes.parallelization.contracts.guarded_scatter import ScatterToGuardedMaps
from dace.transformation.passes.parallelization.contracts.versioning import (
    VersionUnderPremises,
)
from dace.transformation.passes.parallelization.parallelize import Parallelize
from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops
from dace.transformation.passes.parallelization_prep import (
    DEFAULT_PEEL_LIMIT,
    BestEffortLoopPeeling,
    ModuloBandSplit,
    ShortLoopUnroll,
)
from dace.transformation.passes.pattern_matching import (
    PatternApplyOnceEverywhere,
    PatternMatchAndApply,
    PatternMatchAndApplyRepeated,
)
from dace.transformation.passes.promote_constant_index_access import PromoteConstantIndexAccess
from dace.transformation.passes.prune_symbols import RemoveUnusedSymbols
from dace.transformation.passes.rematerialize_derived_temporaries import RematerializeDerivedTemporaries
from dace.transformation.passes.remove_views import RemoveViews
from dace.transformation.passes.scalar_fission import PrivatizeScalars, PrivatizeScalarsAndArrays
from dace.transformation.passes.scalar_to_symbol import ScalarToSymbolPromotion
from dace.transformation.passes.simplification.continue_to_condition import ContinueToCondition
from dace.transformation.passes.simplification.control_flow_raising import ControlFlowRaising
from dace.transformation.passes.simplification.prune_empty_conditional_branches import PruneEmptyConditionalBranches
from dace.transformation.passes.simplify import SimplifyPass
from dace.transformation.passes.symbol_propagation import SymbolPropagation
from dace.transformation.passes.symbol_ssa import SymbolSSA
from dace.transformation.passes.unique_loop_iterators import UniqueLoopIterators
from dace.transformation.passes.vectorization.propagate_index_subsets import PropagateIndexSubsets
from dace.transformation.passes.vectorization.tasklet_preprocessing_passes import RewriteModuloToPyMod

#: Canonicalization's simplify fuses states with StateFusionExtended's extra merges.
CANON_SIMPLIFY_OPTIONS: dict[str, Any] = {"FuseStates.aggressive_merges": True}


def disable_openmp_sections(sdfg: SDFG) -> None:
    """Opt ``sdfg`` and every nested SDFG out of ``#pragma omp parallel sections``."""
    for nested in sdfg.all_sdfgs_recursive():
        nested.openmp_sections = False


def structural_cleanup(label: str) -> list[tuple[str, ppl.Pass]]:
    """Tidy symbols, then the state machine, between phases; never ``SimplifyPass`` mid-pipeline."""
    return [(label, StructuralCleanup())]


@properties.make_properties
@transformation.explicit_cf_compatible
class PropagateSymbols(ppl.Pass):
    """``SymbolPropagation`` then ``ConstantPropagation``, the order the recipe always wants them in, as one unit."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return SymbolPropagation().modifies() | ConstantPropagation().modifies()

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified != ppl.Modifies.Nothing

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> bool | None:
        tables = read_constant_tables(sdfg)
        symbols = SymbolPropagation().apply_pass(sdfg, {})
        constants = ConstantPropagation().apply_pass(sdfg, {})
        return True if tables or symbols is not None or constants is not None else None


def symbol_phase() -> list[ppl.Pass]:
    """Merge the symbols that are one value, fold what is known, drop what that left unread."""
    return [SymbolDedup(), PropagateSymbols(), RemoveUnusedSymbols()]


@properties.make_properties
@transformation.explicit_cf_compatible
class PropagateAndPrune(ppl.Pass):
    """Fold symbols and constants, then drop the dataflow that folding made dead -- TWICE."""

    CATEGORY: str = "Canonicalization"

    #: Rounds to run. Two is the measured requirement, not a guess.
    ROUNDS: int = 2

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return True

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        changed = 0
        for _ in range(self.ROUNDS):
            # A Pipeline per round, not bare passes: DeadDataflowElimination declares a
            # ControlFlowBlockReachability dependency that only a Pipeline resolves.
            pipeline = ppl.Pipeline([PropagateSymbols(), DeadDataflowElimination()])
            # A round that modified nothing hands every later round the identical graph.
            if not changed_the_graph(pipeline, pipeline.apply_pass(sdfg, {})):
                break
            changed += 1
        return changed or None


@properties.make_properties
@transformation.explicit_cf_compatible
class DeadStateEliminationEverywhere(ppl.Pass):
    """``DeadStateElimination`` in every nested SDFG: the symbol phase folds their guards too."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return DeadStateElimination().modifies()

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return DeadStateElimination().should_reapply(modified)

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        removed = [DeadStateElimination().apply_pass(nested, {}) for nested in sdfg.all_sdfgs_recursive()]
        return sum(len(result) for result in removed if result) or None


@properties.make_properties
@transformation.explicit_cf_compatible
class StructuralCleanup(ppl.Pass):
    """The between-phase structural cleanup, as ONE unit."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return True

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def units(self) -> list[ppl.Pass]:
        """The block's members, in order."""
        walk_fuse = FuseStates(aggressive_merges=True)
        walk_fuse.progress = False
        return [
            EqualizeSymbolDtypes(),
            *symbol_phase(),
            SymbolDedup(),
            ForwardValues(scopes=False),
            walk_fuse,
            EmptyStateElimination(),
            DeadStateEliminationEverywhere(),
            RedundantOrderingEdgeElimination(),
            # Views split in NormalizeIterationDomains read their array directly again.
            RemoveViews(),
            # After state fusion so a copy shares a state with its readers.
            ppl.Pipeline([ArrayElimination(fold_ordered_copies=True, nested=True, write_through=True)]),
            ForwardValues(),
        ]

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        changed = 0
        settled = Settled()
        for unit in self.units():
            if settled.skip(unit):
                continue
            unit_changed = changed_the_graph(unit, unit.apply_pass(sdfg, {}))
            settled.record(unit, unit_changed)
            changed += unit_changed
        return changed or None


def run_structural_cleanup(sdfg: SDFG) -> None:
    """Apply the between-phase structural cleanup once, to a finished SDFG."""
    for label, unit in structural_cleanup("structural_cleanup"):
        unit.apply_pass(sdfg, {})


def _inline_single_state(label: str) -> list[tuple[str, ppl.Pass]]:
    """Flatten single-state nested bodies; un-inlined bodies report whole-array memlets and refuse dependence tests."""
    return [(label, RouteOrderingThroughData()), (label, PruneAndInlineNestedSDFGs())]


class _ThenIfChanged(ppl.Pass):
    """Run ``first`` in order, then ``then`` only when a watched unit rewrote the graph."""

    CATEGORY: str = "Canonicalization"

    def __init__(self, first: list[tuple[ppl.Pass, bool]], then: list[ppl.Pass]) -> None:
        super().__init__()
        self.first = first
        self.then = then

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> bool | None:
        rewrote = run_then = False
        for unit, watched in self.first:
            unit_changed = changed_the_graph(unit, unit.apply_pass(sdfg, {}))
            rewrote = rewrote or unit_changed
            run_then = run_then or (watched and unit_changed)
        if not run_then:
            return True if rewrote else None
        for unit in self.then:
            unit.apply_pass(sdfg, {})
        return True


# Per-target knob presets; explicit knob args to ``canonicalize(..., target=...)`` override them.
CPU_DEFAULTS: dict[str, Any] = {
    "interchange_carry_with_map": True,
    "scatter_to_guarded_maps": True,
    "normalize_loop_and_map_origin": True,
}
GPU_DEFAULTS: dict[str, Any] = {
    "interchange_carry_with_map": False,
    "scatter_to_guarded_maps": True,
    "normalize_loop_and_map_origin": True,
}
TARGET_DEFAULTS: dict[str, dict[str, Any]] = {"cpu": CPU_DEFAULTS, "gpu": GPU_DEFAULTS}


def _resolve_target_default(target: str, knob: str, explicit: Any | None, fallback: Any) -> Any:
    """Pick ``explicit`` if not ``None``, else the per-target preset, else ``fallback``."""
    if explicit is not None:
        return explicit
    return TARGET_DEFAULTS.get(target, {}).get(knob, fallback)


#: Indices one find-first chunk searches (CPU: last-level-cache sized, GPU: ~4x a full grid).
FIND_FIRST_CHUNK: dict[str, int] = {"cpu": 1 << 20, "gpu": 1 << 21}


# Phased canonicalization recipe: the paper's phases in order, with structural cleanup between them.

Stages = list[tuple[str, ppl.Pass]]

NORMALIZE_STATEMENTS = "normalize_statements"
LIFT_SEMANTICS = "lift_semantics"
DERIVE_PARALLELISM = "derive_parallelism"
RECOMPOSE = "recompose"
#: Maximal fusion alone, so a caller can own the fusion decisions (NestForge stage 2).
FUSE = "fuse"
#: The raised and simplified input, before any phase.
INGEST = "ingest"
#: The between-phase rail.
CLEANUP = "cleanup"
#: The terminal bookkeeping.
FINISH = "finish"
#: Map-invariant guards leave their maps, after fusion.
HOIST_GUARDS = "hoist_guards"

#: Round cap of the statement fixpoint; another round only when invariant motion changed the graph.
NORMALIZE_ROUNDS = 3
NORMALIZE_DRIVERS = ("LoopInvariantCodeMotion",)
#: Round caps of the inner (collapse x fuse x fuse states) and outer (permute, inner, condition fusion) fixpoints.
FUSION_INNER_ROUNDS = 4
FUSION_OUTER_ROUNDS = 3


def prepared(units: list[ppl.Pass]) -> list[ppl.Pass]:
    """Switch off per-unit validation and progress bars."""
    for unit in units:
        disable_unit_validation(unit)
        if isinstance(unit, PatternMatchAndApplyRepeated):
            unit.progress = False
    return units


@transformation.explicit_cf_compatible
class PhaseFixpoint(ppl.Pass):
    """Run fresh units in order until a round changes nothing, at most ``max_rounds``."""

    CATEGORY: str = "Canonicalization"

    def __init__(
        self, name: str, factory: Callable[[], list[ppl.Pass]], max_rounds: int, drivers: tuple[str, ...] = ()
    ) -> None:
        super().__init__()
        self.name = name
        self.factory = factory
        self.max_rounds = max_rounds
        self.drivers = drivers

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> set[type[ppl.Pass] | ppl.Pass]:
        return set()

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: the number of rounds that changed the graph, or ``None``."""
        rounds = 0
        settled = Settled()
        for round_index in range(self.max_rounds):
            changed = again = False
            for unit in prepared(self.factory()):
                if settled.skip(unit):
                    continue
                unit_changed = changed_the_graph(unit, unit.apply_pass(sdfg, {}))
                settled.record(unit, unit_changed)
                changed = changed or unit_changed
                again = again or (unit_changed and (not self.drivers or type(unit).__name__ in self.drivers))
            rounds += changed
            if not again:
                break
        return rounds or None


def rail(label: str = CLEANUP) -> Stages:
    """Between-phase cleanup: flatten single-state bodies, then structural cleanup."""
    return [*_inline_single_state(label), (label, StructuralCleanup())]


def clean_anti_dependency_units() -> list[ppl.Pass]:
    """Break WAR/WAW anti-dependences by renaming."""
    return [
        PrivatizeScalarsAndArrays(),
        PromoteConstantIndexAccess(),
    ]


def dead_dataflow_units() -> list[ppl.Pass]:
    return [
        ppl.FixedPointPipeline(
            [DeadDataflowElimination(), ArrayElimination(fold_ordered_copies=True, nested=True, write_through=True)]
        ),
        EliminateDeadStores(),
    ]


def first_lift() -> ParallelizeLoops:
    """LoopToMap on every loop it accepts, sibling chains held for ``WavefrontSkew``."""
    lift = ParallelizeLoops(propagate=False, hold_sibling_chains=True)
    # A loop refused on a scratch buffer only lifts with the buffer expanded per iteration
    lift.expand_buffers = True
    return lift


def statement_round(target: str = "cpu", peel_limit: int = 4) -> list[ppl.Pass]:
    """One round of statement normalization: IV substitution, split, privatize, invariant motion, WCR normalization,
    dead dataflow."""
    promote = ScalarToSymbolPromotion()
    promote.transients_only = False
    # Fold copies before IV matchers (tsvc s318).
    units: list[ppl.Pass] = [promote, PropagateAndPrune()]
    units += [ForwardValues()]
    units += [PropagateIndexSubsets(), RemoveUnusedSymbols(), PropagateAndPrune()]
    units += [ForwardValues(scopes=False), DistributeLoops(target=target, peel_limit=peel_limit)]
    units += clean_anti_dependency_units()
    units += [LoopInvariantCodeMotion()]
    units += dead_dataflow_units()
    return units


def normalize_symbols(peel_limit: int = 4) -> list[ppl.Pass]:
    """One spelling for loop-carried symbols: to-for, unique iterators, SSA, closed forms, LICM, demotion."""
    return [
        WhileToFor(),
        UniqueLoopIterators(),
        SymbolSSA(),
        ClosedFormSubstitution(),
        LoopCarriedRotationSubstitution(peel_limit),
        CascadeInterstateEdgeAssignmentsUp(),
        DemoteNonStructuralSymbols(),
    ]


def ingest(target: str) -> Stages:
    """Raise control flow and settle one spelling, then first SimplifyPass and cleanup."""
    s: Stages = [
        # ``return b`` hands back ``b`` with no ``__return`` copy.
        (INGEST, NormalizeReturnedArguments()),
        # Frontend integer ``/`` is C's, not sympy's.
        (INGEST, NormalizeIntegerDivision()),
        (INGEST, ControlFlowRaising()),
        (INGEST, RequireStructuredControlFlow()),
        (INGEST, RemoveViews()),
        (INGEST, EliminateTrivialTasklets()),
        (INGEST, ForwardValues(scopes=False)),
        (INGEST, CollapseNoOpCast()),
        (INGEST, NormalizeNegativeStride()),
        (INGEST, ContinueToCondition()),
        (INGEST, SupplyNumThreads()),
        # Pure maps from the start so normalization sees maps, not opaque library nodes.
        (INGEST, ExpandIndexRemaps()),
        (INGEST, SimplifyPass(pass_options=CANON_SIMPLIFY_OPTIONS)),
        # Constant table before fusion moves its fill into a loop.
        (INGEST, ConstantTables(expand=False)),
        # Scalar constants read as literals for folding and index tests.
        (INGEST, InlineScalarConstants()),
        # Raised break guard reads through a prep region the matcher does not see through.
        (INGEST, LiftReductions(phase=ReductionPhase.FIND_FIRST, chunk=FIND_FIRST_CHUNK[target])),
        # Counter still a symbol bumped on an edge; later it becomes dataflow scalar.
        (INGEST, LiftScans(lift_compaction=False, lift_finite=False, lift_scan=False)),
        # Weight trailing zeros make later iterations no-ops: stop the loop there.
        (
            INGEST,
            VersionUnderPremises(
                guards=Config.get_bool("optimizer", "canonicalization", "guards"),
                columns=False,
                disjoint=False,
                segments=False,
                levels=False,
                constraints=False,
            ),
        ),
    ]
    s += [(INGEST, StructuralCleanup()), (INGEST, MarkHermitianInputs())]
    return s + [(INGEST, LiftSymmetrize(pairs=True))]


def normalize_statements(
    unroll_limit: int,
    target: str,
    normalize_loop_and_map_origin: bool,
    peel_limit: int = 4,
) -> Stages:
    """Lower maps to loops, reroll/untile/unroll, statement fixpoint, perfect nesting, then SimplifyPass."""
    label = NORMALIZE_STATEMENTS
    s: Stages = []
    s += [
        (label, NormalizeGuards(final_distribute=True)),
        (label, ConvertLengthOneArraysToScalars()),
        # Frontend ``+=`` in a map body is WCR; conflict-free ones are plain updates.
        (label, RevertNonReductionWCR()),
    ]
    lower_maps = MapToForLoop()
    lower_maps.keep_reductions_parallel = True
    # While updates are still maps, so lowering cannot strand add and copy-back in different states.
    s += [(label, ForwardValues())]
    s += [
        (label, PatternApplyOnceEverywhere([lower_maps], state_local=True)),
        (label, PruneAndInlineNestedSDFGs(multistate=True)),
    ]
    s += [(label, NormalizeIterationDomains(normalize_origin=False)), (label, EliminateTrivialTasklets())]
    s += [
        (label, StructuralCleanup()),
        (label, ppl.Pipeline([FuseScopes(adjacent_only=True)])),
    ]
    if unroll_limit > 0:
        s += [(label, ShortLoopUnroll(unroll_limit))]
    # Constant table reads as values so no index reads data that is not data.
    s += [(label, ConstantTables())]
    # IV substitution closes multi-bumped counters only in SSA form.
    s += [(label, unit) for unit in normalize_symbols(peel_limit)]
    # Scratch arrays overwritten per iteration split per loop.
    s += [(label, SplitLocalTransients())]
    # If/else-if chain storing one element is one statement for the split below.
    s += [(label, NormalizeGuards(rows=(1, 4, 5)))]
    # ``acc = 0; for l: acc += t`` accumulates: single reduction spelling for the lifts.
    s += [(label, ForwardToElement())]
    s += [
        (
            label,
            PhaseFixpoint(
                "statements", lambda: statement_round(target, peel_limit), NORMALIZE_ROUNDS, drivers=NORMALIZE_DRIVERS
            ),
        )
    ]
    # Promotion can expose a staged affine increment (s318) after symbol normalization; close it before lifting.
    s += [(label, ClosedFormSubstitution())]
    # Split stores one chain per element: each is a select now.
    s += [(label, NormalizeGuards(rows=(1, 4, 5)))]
    # Assignments out of loops and to the start so no state stands between maps.
    s += [(label, HoistSymbolAssignments())]
    # Unrolled bodies show ``a[4*i + c]`` copies only once IV substitution closed the counter.
    s += [(label, RerollUnrolledLoops())]
    s += [(label, DistributeLoops(target=target, peel_limit=peel_limit))]
    s += [(label, PatternApplyOnceEverywhere([TrivialLoopElimination()]))]
    s += [(label, MinimizeAccessStrides())]
    if normalize_loop_and_map_origin:
        s += [(label, NormalizeIterationDomains())]
    # The special cleanup after normalization.
    s += [(label, SimplifyPass(pass_options=CANON_SIMPLIFY_OPTIONS))]
    return s


def lift_semantics(lift: bool, lift_copy: bool, interchange_carry_with_map: bool, target: str) -> Stages:
    """Recognize library operators on the normalized loop nests."""
    return [(LIFT_SEMANTICS, IdiomRecognition(target, lift, lift_copy, interchange_carry_with_map))]


def derive_parallelism(
    peel_limit: int,
    scatter_to_guarded_maps: bool,
    assume_parallel_guards: bool,
    lift_copy: bool,
    interchange_carry_with_map: bool,
    target: str,
    validate: bool = False,
    wavefront: bool = True,
    lift: bool = True,
) -> Stages:
    """LoopToMap, rescue the loops it refused, LoopToMap again, guarded and reduction loops, wavefront skew."""
    label = DERIVE_PARALLELISM
    s: Stages = []
    # CPU scatters become gathers before judging; GPU keeps scatters (atomics cheaper than indirect loads).
    if target == "cpu":
        scatter_guards = Config.get_bool("optimizer", "canonicalization", "guards")
        s += [
            (
                label,
                VersionUnderPremises(
                    guards=scatter_guards,
                    columns=False,
                    disjoint=False,
                    segments=False,
                    tails=False,
                    levels=False,
                    constraints=False,
                ),
            )
        ]
    # SSA leaves one definition per name, which is when propagation can substitute it (``j = j_0 + 1`` into ``b[j]``);
    # the lifts above (a compaction's ``j = total``) write fresh definitions the ingest SSA never saw.
    s += [(label, SymbolSSA())]
    # Single definitions forward before loops are judged.
    s += [(label, PropagateSymbols())]
    s += [(label, HoistSymbolAssignments())]
    # Demoted guards read as opaque scalars to the anti-dependence proof; run both directions.
    s += [(label, BreakAntiDependence(forward_reads=True)), (label, BreakAntiDependence())]
    # Promotion can resurrect a demoted counter: demote again before lifting.
    s += [(label, DemoteNonStructuralSymbols())]
    s += [(label, PrivatizeScalars())]
    # Workspace whose pre-loop fill is unobserved becomes per-iteration private.
    s += [(label, EliminateDeadStores())]
    # Constant slot rewritten each iteration is private, copied out from the last writer.
    s += [(label, PromoteConstantIndexAccess(last_write=True))]
    # Conditionally stored scalar read later splits at the store around a max-scan.
    s += [(label, DistributeLoops(target=target, peel_limit=peel_limit))]
    # Guarded single-bit store is a logical reduction, not a conflict.
    s += [(label, LiftReductions())]
    # Wrapping modulo maps as affine bands after splitting.
    segments: list = []
    split: list[tuple[ppl.Pass, bool]] = []
    rescue: list[tuple[ppl.Pass, bool]] = []
    if peel_limit > 0:
        split = [(ModuloBandSplit(peel_limit, segments=segments, validate=validate), True)]
        rescue = [
            (BestEffortLoopPeeling(peel_limit, segments=segments, validate=validate), True),
        ]
    # Symbol units tidy what a split, rotation or peel left; run only when one happened.
    s += [
        (
            label,
            _ThenIfChanged(
                [
                    *split,
                    (first_lift(), False),
                    *rescue,
                    *((unit, False) for unit in dead_dataflow_units()),
                    (PrivatizeScalarsAndArrays(), False),
                ],
                # Peeling copies a loop with the symbols its body assigns
                [PropagateSymbols(), *normalize_symbols(peel_limit)],
            ),
        )
    ]
    # Split/peel recurrences lift on the split segments only, before levels sequentialize them.
    s += [
        (LIFT_SEMANTICS, IdiomRecognition(target, interchange_carry_with_map=interchange_carry_with_map, only=segments))
    ]
    # Fill map from stride specialization lifts before cleanup fuses a second writer into its state.
    if lift_copy:
        s += [(LIFT_SEMANTICS, AssignmentAndCopyKernelToMemsetAndMemcpy())]
    if target == "gpu":
        s += [(label, PatternApplyOnceEverywhere([NestedMapFission()]))]
    # First lift nests scratch scalars as symbols so dependence tests read table lookups.
    s += [(label, PropagateAndPrune())]
    # Config ``guards`` off drops versioning behind an entry guard.
    guards = Config.get_bool("optimizer", "canonicalization", "guards")
    # Per-column injective scatter: short corner loop outside, element loops map without atomics.
    s += [
        (
            label,
            VersionUnderPremises(
                guards=guards,
                disjoint=False,
                segments=False,
                tails=False,
                levels=False,
                symmetric=False,
                constraints=False,
            ),
        )
    ]
    if guards:
        s += [
            (
                label,
                VersionUnderPremises(
                    guards=guards,
                    constraints=True,
                    assume_constraints=assume_parallel_guards,
                    lift_reductions=lift,
                    columns=False,
                    disjoint=False,
                    segments=False,
                    tails=False,
                    levels=False,
                    symmetric=False,
                ),
            )
        ]
        # Segment updates versioned on a disjointness check.
        s += [
            (
                label,
                VersionUnderPremises(
                    columns=False, segments=False, tails=False, levels=False, symmetric=False, constraints=False
                ),
            )
        ]
    # CPU: scatter updates versioned on distinct slots before reductions; GPU: reductions first, guard the rest.
    guarded_scatters: Stages = []
    if scatter_to_guarded_maps and guards:
        guarded_scatters = [
            (label, PropagateSymbols()),
            (
                label,
                ScatterToGuardedMaps(
                    emit_unparallelized_else_branch=True,
                    assume_no_conflicts=assume_parallel_guards,
                    check_key_rows=True,
                    version_updates=target == "cpu",
                ),
            ),
        ]
    if target == "cpu":
        s += guarded_scatters
    # Accumulators become reduction loops, then derive again.
    s += [
        (label, LiftReductions(phase=ReductionPhase.ACCUMULATOR_CHAINS)),
        (label, ParallelizeLoops(propagate=False, hold_sibling_chains=True)),
        (label, PrivatizeScalarsAndArrays()),
    ]
    # Inlined bodies expose in-place accumulations.
    s += [
        (
            label,
            _ThenIfChanged(
                [
                    *[(unit, isinstance(unit, PruneAndInlineNestedSDFGs)) for _, unit in _inline_single_state(label)],
                    (StructuralCleanup(), False),
                    # Reductions surface onto the map boundary for lifts and fusion; WCR from access nodes.
                    (NormalizeWCR(), False),
                    (LiftReductions(carried_probe=True), True),
                ],
                [
                    ParallelizeLoops(propagate=False, hold_sibling_chains=True),
                    PrivatizeScalarsAndArrays(),
                ],
            ),
        )
    ]
    if target != "cpu":
        s += guarded_scatters
    # Segment loops lift behind the guard checking their confinement facts.
    if guards:
        # Read/write-disjoint nests version on an O(1) disjointness check.
        s += [
            (
                label,
                VersionUnderPremises(
                    columns=False, segments=False, tails=False, levels=False, symmetric=False, constraints=False
                ),
            )
        ]
        s += [
            (
                label,
                _ThenIfChanged(
                    [
                        (
                            VersionUnderPremises(
                                columns=False,
                                disjoint=False,
                                tails=False,
                                levels=False,
                                symmetric=False,
                                constraints=False,
                            ),
                            True,
                        )
                    ],
                    symbol_phase(),
                ),
            )
        ]
    # Level-scheduled rows lift on a declared schedule, else behind an entry check.
    s += [
        (
            label,
            _ThenIfChanged(
                [
                    (
                        VersionUnderPremises(
                            columns=False,
                            segments=False,
                            disjoint=False,
                            tails=False,
                            symmetric=False,
                            constraints=False,
                        ),
                        True,
                    )
                ],
                symbol_phase(),
            ),
        )
    ]
    # Wavefront: map what now maps, then skew the nests left sequential on a carried dependence.
    s += [(label, RevertNonReductionWCR()), *_inline_single_state(label)]
    s += [(label, EliminateTrivialTasklets())]
    if target == "gpu":
        s += [(label, ppl.Pipeline([ReorderStateForLoopFusion()]))]
    s += [(label, ppl.Pipeline([FuseScopes(perform_map_fusion=False)]))]
    s += [(label, Parallelize(target=target, hold_sibling_chains=False, wavefront=wavefront))]
    return s


def maximal_fusion(target: str, after: Callable[[], list[ppl.Pass]] | None = None) -> PhaseFixpoint:
    """Maximal fusion to a fixpoint inside a fixpoint that re-permutes and fuses conditions."""

    def inner_round() -> list[ppl.Pass]:
        return [
            # Map fusion needs shared states; consolidated edges fuse more states.
            ConsolidateEdges(),
            FuseStates(aggressive_merges=True, order_array_seeds=True),
            PatternApplyOnceEverywhere([MapCollapse()]),
            DetachDisjointReads(),
            # Free tasklets blocking fusion distribute first.
            ppl.Pipeline([FuseScopes(partial_reduce_fusion=True)]),
            # Expanded-reduce WCR nests MapCollapse refuses.
            PatternApplyOnceEverywhere([MapReduceFusion(), MapWCRFusion()]),
            *(unit for stage_label, unit in _inline_single_state(RECOMPOSE)),
            StructuralCleanup(),
        ]

    def outer_round() -> list[ppl.Pass]:
        return [
            MinimizeAccessStrides(),
            MoveLoopIntoMapGated(target=target),
            *(unit for stage_label, unit in _inline_single_state(RECOMPOSE)),
            PhaseFixpoint("fusion", inner_round, FUSION_INNER_ROUNDS),
            # Conditionals whose neighbours became maps move into maps for the next round.
            NormalizeGuards(final_distribute=True),
            NormalizeGuards(),
            NormalizeMapBody(),
            *(after() if after is not None else []),
        ]

    return PhaseFixpoint("maximal_fusion", outer_round, FUSION_OUTER_ROUNDS)


def after_fusion_units(lift: bool, lift_copy: bool, target: str) -> list[ppl.Pass]:
    """Lift and tidy what fusion exposed; closes each maximal-fusion round."""
    units: list[ppl.Pass] = [UntileMaps(), MergeDuplicateScalars()]
    units += [PatternApplyOnceEverywhere([TrivialMapElimination()])]
    # Fused map form needed before these matchers fire.
    if lift_copy:
        units += [AssignmentAndCopyKernelToMemsetAndMemcpy()]
    if lift:
        units += [LiftContractions(after_fusion=target)]
    # Fusion joined a slice update's map with its result copy across frontend states.
    units += [
        ForwardValues(),
        ppl.FixedPointPipeline(
            [DeadDataflowElimination(), ArrayElimination(fold_ordered_copies=True, nested=True, write_through=True)]
        ),
        PruneEmptyConditionalBranches(),
        PatternApplyOnceEverywhere([RedundantArray()]),
        RematerializeDerivedTemporaries(),
        # Zero-seeded scalar sum into one element collapses the outer map.
        ForwardToElement(),
        PatternApplyOnceEverywhere([MapCollapse()]),
    ]
    return units


def recompose(lift: bool, lift_copy: bool, target: str) -> Stages:
    """Maximal fusion to a fixpoint; lift what fusion exposed; final tidy."""
    label = RECOMPOSE
    # Propagated memlets show always-executed accesses for fusion to prove with.
    s: Stages = [(label, InferPremises())]
    if target == "cpu":
        s += [(label, EliminateDeadStores(peel=False)), (label, RecomputeElementwiseReads())]
    # WCR map from fused-gemv row fuses with the matrix producer.
    s += [(label, LiftContractions(scalar=False))]
    s += [
        # Per-iteration assignments between body states keep their maps apart.
        (label, HoistAssignmentsToLoopBodyHead()),
        (label, EmptyStateElimination()),
        (label, PatternApplyOnceEverywhere([TrivialMapElimination()])),
        (label, EmptyLoopElimination()),
        (label, NormalizeGuards(final_distribute=True)),
    ]
    s += rail(label)
    # Overwritten-unread memsets go before fusion; finish reruns for fills lifted after. Fill copies are fills too.
    s += [(label, ForwardValues(fill_only=True))]
    # Rows nothing reads lose fills/stores, as do writes wholly overwritten unread.
    s += [(label, EliminateDeadStores())]
    # Leftover fills/copies become maps so fusion joins them with producers/consumers.
    s += [(label, ExpandFillCopy()), (label, StructuralCleanup())]

    s += [(FUSE, maximal_fusion(target, lambda: after_fusion_units(lift, lift_copy, target)))]
    return s


def finish() -> Stages:
    """Terminal bookkeeping: late dead stores, symbols, annotations, guards, hints, views."""
    s: Stages = [(FINISH, StructuralCleanup()), (FINISH, EliminateDeadStores(peel=False))]
    # Map-invariant guards leave their maps after fusion, one clean map per branch.
    s += [(HOIST_GUARDS, NormalizeGuards()), *rail(HOIST_GUARDS)]
    s += [
        (FINISH, OptionalArrayInference()),
        (FINISH, ConvertLengthOneArraysToScalars(single_element=True)),
        # Fusion writes later overwritten in the same map body.
        (FINISH, EliminateDeadStores()),
        (FINISH, InlineControlFlowRegions()),
        (FINISH, AssumeSymbolConstraints()),
        # ``//`` on compound sympy leaves a floor; renormalize.
        (FINISH, NormalizeIntegerDivision()),
        # Runtime call opaque to symbolic/SMT reasoning; spell for codegen once analysis is done.
        (FINISH, RewriteModuloToPyMod()),
        # Fusion leaves plain copies through its intermediates
        (FINISH, EliminateTrivialTasklets()),
        (FINISH, ForwardValues(scopes=True)),
        # Staging copies sit in readers' map scope only after terminal inlining.
        (FINISH, PatternApplyOnceEverywhere([RedundantMapReadCopy()])),
        # Forwarding leaves one-element copies as tasklets; lowering earlier blocks perfect-nest collapse.
        (FINISH, OneElementCopiesToTasklets()),
        # Terminal inlining leaves nests perfect that fusion saw imperfect.
        (FINISH, PatternApplyOnceEverywhere([MapCollapse()])),
        # Collapsed row-write-only nests shrink their row axis.
        (FINISH, EliminateDeadStores()),
        # Cut rows leave one-iteration maps; drop the trivial parameter.
        (FINISH, PatternApplyOnceEverywhere([TrivialMapElimination()])),
        # Map-local temporaries dead except at one element become scalars once shrunk.
        (FINISH, ShrinkMapLocalTransients()),
        (FINISH, ConvertLengthOneArraysToScalars(single_element=True)),
        # Folds give each element reader its own read before the last cleanup.
        (FINISH, MergeDuplicateReads()),
        # Scalar-staged reductions write their element.
        (FINISH, ForwardToElement()),
        # The constant such an element starts from is one fill over the blocks, not a store between their kernels
        (FINISH, HoistElementSeed()),
        # ``x = max(x, Reduce(max, A))`` is the Reduce folding onto x (velocity's max_vcfl_dyn)
        (FINISH, FoldCombines()),
        (FINISH, ppl.Pipeline([ArrayElimination(fold_ordered_copies=True, nested=True, write_through=True)])),
    ]
    return s


def build_stages(
    unroll_limit: int = 0,
    peel_limit: int = DEFAULT_PEEL_LIMIT,
    interchange_carry_with_map: bool = True,
    scatter_to_guarded_maps: bool = True,
    normalize_loop_and_map_origin: bool = True,
    assume_parallel_guards: bool = False,
    target: str = "cpu",
    lift: bool = True,
    lift_copy: bool = False,
    semantic_lifting: bool = True,
    validate: bool = False,
    wavefront: bool = True,
) -> Stages:
    """Build the canonicalization recipe: the paper's phases in order (see the section comment above)."""
    lift, lift_copy = semantic_lifting and lift, semantic_lifting and lift_copy
    s = ingest(target)
    s += normalize_statements(unroll_limit, target, normalize_loop_and_map_origin, peel_limit)
    s += lift_semantics(lift, lift_copy, interchange_carry_with_map, target)
    s += rail()
    s += derive_parallelism(
        peel_limit,
        scatter_to_guarded_maps,
        assume_parallel_guards,
        lift_copy,
        interchange_carry_with_map,
        target,
        validate,
        wavefront,
        lift=lift,
    )
    s += recompose(lift, lift_copy, target)
    s += finish()
    prepared([unit for stage_label, unit in s])
    return s


def disable_unit_validation(unit: ppl.Pass) -> None:
    """Turn off a stage unit's own validation, nested pipeline members included."""
    if isinstance(unit, (PatternMatchAndApply, FuseScopes)):
        unit.validate = False
        unit.validate_all = False
    if isinstance(unit, NormalizeWCR):
        unit.validate = False
    if isinstance(unit, ppl.Pipeline):
        for member in unit.passes:
            disable_unit_validation(member)
    if isinstance(unit, _ThenIfChanged):
        for member in (*(pair[0] for pair in unit.first), *unit.then):
            disable_unit_validation(member)
    if isinstance(unit, IdiomRecognition):
        for member in unit.units:
            disable_unit_validation(member)


def _assert_self_contained(unit: ppl.Pass) -> None:
    """Guard the empty-``pipeline_results`` invariant."""
    assert not unit.depends_on() or isinstance(unit, ppl.Pipeline), (
        f"{type(unit).__name__} has dependencies but is not a self-resolving "
        f"Pipeline; wrap it so its depends_on() is satisfied."
    )


def changed_the_graph(unit: ppl.Pass, result: Any) -> bool:
    """Whether ``result`` reports a rewrite: plain ``Pipeline`` returns its whole dict even when
    unchanged (unlike ``FixedPointPipeline``), which would pin the caller's dirty flag forever."""
    if result is None:
        return False
    if type(unit) is ppl.Pipeline:
        return any(name in unit._pass_names for name in result)
    return True


#: Units a rerun leaves unchanged on a graph no unit changed since their last run; a run then skips them.
SETTLED_UNITS: tuple[type[ppl.Pass], ...] = (
    StructuralCleanup,
    RouteOrderingThroughData,
    PruneAndInlineNestedSDFGs,
    PropagateAndPrune,
    SymbolDedup,
    HoistSymbolAssignments,
    PrivatizeScalars,
    PrivatizeScalarsAndArrays,
)


class Settled:
    """The change clock of one run of units: a unit of :data:`SETTLED_UNITS` is skipped when no unit has changed the
    graph since it last ran."""

    __slots__ = ("clock", "ran_at")

    def __init__(self) -> None:
        self.clock = 0
        self.ran_at: dict[type, int] = {}

    @staticmethod
    def tracked(unit: ppl.Pass) -> bool:
        return type(unit) in SETTLED_UNITS and not getattr(unit, "multistate", False)

    def skip(self, unit: ppl.Pass) -> bool:
        return self.tracked(unit) and self.ran_at.get(type(unit)) == self.clock

    def record(self, unit: ppl.Pass, changed: bool, dirties: bool = True) -> None:
        """Note that ``unit`` ran; ``dirties`` is whether its change earns the settled units another run."""
        if changed and dirties:
            self.clock += 1
        if self.tracked(unit):
            # A non-dirtying composite (``StructuralCleanup``) runs a single sweep rather than a
            # fixpoint, so it is settled only once a sweep reports no change.
            if not changed or dirties:
                self.ran_at[type(unit)] = self.clock
            else:
                self.ran_at.pop(type(unit), None)


@properties.make_properties
@transformation.explicit_cf_compatible
class CanonicalizationPipeline(ppl.Pass):
    """Rewrite an SDFG into its canonical form."""

    CATEGORY: str = "Canonicalization"

    validate = properties.Property(
        dtype=bool,
        default=False,
        desc="Validate the SDFG once at the end. OFF by default, with validate_all: validation is a "
        "whole-SDFG walk and it is a measurable share of the pipeline on a large graph. Turn validate on "
        "to check the result, and validate_all as well to find WHICH stage broke it.",
    )
    validate_all = properties.Property(
        dtype=bool,
        default=False,
        desc="Validate the SDFG after EVERY stage that reported a modification, which pinpoints the "
        "stage that produced an invalid SDFG instead of only catching it at the end. OFF by default: "
        "it is one whole-SDFG walk per modifying stage, so on a large graph it costs more than the passes "
        "it watches. Turn it on to bisect a stage that produced "
        "an invalid SDFG; the end-of-pipeline ``validate`` still catches the break either way.",
    )
    dump_dir = properties.Property(
        dtype=str,
        default=None,
        allow_none=True,
        desc="Directory to save the SDFG into after every stage, for bisecting which stage broke it. "
        "None (default) disables dumping entirely.",
    )
    unroll_limit = properties.Property(
        dtype=int,
        default=0,
        desc="Unroll constant-trip loops <= this many iterations (0, the default, leaves them to the specializations).",
    )
    peel_limit = properties.Property(
        dtype=int, default=DEFAULT_PEEL_LIMIT, desc="Best-effort loop peeling before parallelize (0 disables)."
    )
    target = properties.Property(
        dtype=str, default="cpu", choices=["cpu", "gpu"], desc="Per-target knob preset selector ('cpu' or 'gpu')."
    )
    interchange_carry_with_map = properties.Property(
        dtype=bool,
        default=True,
        desc="LiftScans: relocate the carry LoopRegion INTO the per-column Map (on for CPU, off for GPU).",
    )
    scatter_to_guarded_maps = properties.Property(
        dtype=bool,
        default=True,
        desc="Run ScatterToGuardedMaps in derive_parallelism to lift scatter loops with a sort-based guard.",
    )
    normalize_loop_and_map_origin = properties.Property(
        dtype=bool,
        default=True,
        desc="Run NormalizeIterationDomains at the end of normalize_statements, rebasing every Map range / "
        "LoopRegion counter to a 0-based begin while keeping the stride, so every later phase sees 0-based "
        "loops (a Fortran 1:n loop as 0:n-1). On by default on both targets (see CPU_DEFAULTS).",
    )
    wavefront = properties.Property(
        dtype=bool,
        default=True,
        desc="Skew loops refused on a carried dependence into wavefronts (WavefrontSkew). Off, they stay sequential "
        "loops, for a caller that applies the skew itself. On by default.",
    )

    assume_parallel_guards = properties.Property(
        dtype=bool,
        default=False,
        desc="Assume every parallel-guard condition holds: VersionUnderPremises + "
        "ScatterToGuardedMaps emit only the parallel Map (no if-else fallback, no sort/trap). "
        "Unsound if a condition is violated at runtime; default keeps the sound guards.",
    )
    lift = properties.Property(
        dtype=bool,
        default=True,
        desc="Lift tensor-contraction (matmul) maps to Einsum library nodes (False keeps them as WCR loop nests).",
    )
    lift_copy = properties.Property(
        dtype=bool,
        default=False,
        desc="Lift contiguous copy/zero-init maps to Copy/Fill library nodes. Off by default: a map fuses with its "
        "producers and consumers and runs in parallel, a memset or memcpy does neither.",
    )
    semantic_lifting = properties.Property(
        dtype=bool,
        default=True,
        desc="Master gate for the post-LoopToMap map->library-node lifts (Einsum + Copy/Fill). "
        "False (set by the vectorizer) keeps the residual as raw maps it can lower.",
    )
    stages = properties.ListProperty(
        element_type=str,
        allow_none=True,
        default=None,
        desc="Stage labels to run, in recipe order; None (default) runs every stage. A label "
        "absent from the recipe raises ValueError.",
    )

    def __init__(
        self,
        validate: bool = False,
        validate_all: bool = False,
        unroll_limit: int = 0,
        peel_limit: int | None = None,
        target: str = "cpu",
        interchange_carry_with_map: bool | None = None,
        scatter_to_guarded_maps: bool | None = None,
        normalize_loop_and_map_origin: bool | None = None,
        assume_parallel_guards: bool = False,
        specialize_constants: dict[str, int] | None = None,
        lift: bool = True,
        lift_copy: bool = False,
        semantic_lifting: bool = True,
        dump_dir: str | None = None,
        stages: Sequence[str] | None = None,
        wavefront: bool = True,
    ) -> None:
        if target not in TARGET_DEFAULTS:
            raise ValueError(f"target must be one of {sorted(TARGET_DEFAULTS)}; got {target!r}")
        self.validate = validate
        self.validate_all = validate_all
        self.dump_dir = dump_dir
        self.unroll_limit = unroll_limit
        self.target = target
        # Per-target knobs: ``None`` -> preset; explicit value overrides preset.
        self.peel_limit = DEFAULT_PEEL_LIMIT if peel_limit is None else peel_limit
        self.interchange_carry_with_map = _resolve_target_default(
            target, "interchange_carry_with_map", interchange_carry_with_map, fallback=True
        )
        self.scatter_to_guarded_maps = _resolve_target_default(
            target, "scatter_to_guarded_maps", scatter_to_guarded_maps, fallback=True
        )
        self.normalize_loop_and_map_origin = _resolve_target_default(
            target, "normalize_loop_and_map_origin", normalize_loop_and_map_origin, fallback=True
        )
        self.assume_parallel_guards = assume_parallel_guards
        self.lift = lift
        self.lift_copy = lift_copy
        self.semantic_lifting = semantic_lifting
        self.stages = list(stages) if stages is not None else None
        self.wavefront = wavefront
        self._specialize_constants = specialize_constants or {}

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def build_stages(self) -> list[tuple[str, ppl.Pass]]:
        """Build this pipeline's flat recipe, honoring every knob property."""
        return build_stages(
            unroll_limit=self.unroll_limit,
            peel_limit=self.peel_limit,
            interchange_carry_with_map=self.interchange_carry_with_map,
            scatter_to_guarded_maps=self.scatter_to_guarded_maps,
            normalize_loop_and_map_origin=self.normalize_loop_and_map_origin,
            assume_parallel_guards=self.assume_parallel_guards,
            target=self.target,
            lift=self.lift,
            lift_copy=self.lift_copy,
            semantic_lifting=self.semantic_lifting,
            validate=self.validate,
            wavefront=self.wavefront,
        )

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """Canonicalize ``sdfg`` in place."""
        disable_openmp_sections(sdfg)
        # Specialize first so symbolic trip counts become concrete and unroll.
        if self._specialize_constants:
            # Scalar arguments fold through scalars; symbols through symbols.
            scalars = {
                name: value
                for name, value in self._specialize_constants.items()
                if isinstance(sdfg.arrays.get(name), data.Scalar)
            }
            specialize_scalars(sdfg, scalars)
            specialize_symbols(sdfg, {n: v for n, v in self._specialize_constants.items() if n not in scalars})
        stages = self.build_stages()
        if self.stages is not None:
            known_labels = OrderedSet(label for label, _ in stages)
            unknown = [label for label in self.stages if label not in known_labels]
            if unknown:
                raise ValueError(f"unknown canonicalization stage label(s): {unknown}")
            wanted = OrderedSet(self.stages)
            stages = [(label, unit) for label, unit in stages if label in wanted]
        if self.dump_dir:
            os.makedirs(self.dump_dir, exist_ok=True)
            sdfg.save(os.path.join(self.dump_dir, "000_input.sdfgz"), compress=True)
        # Settled units skip until a unit touches the graph again.
        settled = Settled()
        recorder = canon_stats.of(sdfg)
        for index, (label, unit) in enumerate(stages, start=1):
            is_cleanup = isinstance(unit, StructuralCleanup)
            if settled.skip(unit):
                continue
            _assert_self_contained(unit)
            # Pipelines validate their own members; scope validation to the changing sub-pass.
            is_pipeline = isinstance(unit, ppl.Pipeline)
            if self.validate_all and isinstance(unit, ppl.Pipeline):
                unit.validate_subpasses = True
            if recorder is not None:
                recorder.stage_start(label, unit)
            result = unit.apply_pass(sdfg, {})
            if recorder is not None:
                recorder.stage_done(sdfg)
            settled.record(unit, changed_the_graph(unit, result), dirties=not is_cleanup)
            if self.validate_all and result is not None and not is_pipeline:
                sdfg.validate()
            # Dump every stage: no-change stages can still have rewritten the graph.
            if self.dump_dir:
                sdfg.save(os.path.join(self.dump_dir, f"{index:03d}_{label}.sdfgz"), compress=True)
        disable_openmp_sections(sdfg)
        equalize(sdfg)
        FloatToDiscreteFlow().apply_pass(sdfg, {})
        if self.validate:
            sdfg.validate()
        return len(stages)


def stage_labels(target: str = "cpu") -> list[str]:
    """Ordered, de-duplicated stage labels of the canonicalization recipe for ``target``."""
    seen = OrderedSet(label for label, _ in CanonicalizationPipeline(target=target).build_stages())
    return list(seen)


def canonicalize(
    sdfg: SDFG,
    validate: bool = False,
    validate_all: bool = False,
    unroll_limit: int = 0,
    peel_limit: int | None = None,
    target: str = "cpu",
    interchange_carry_with_map: bool | None = None,
    scatter_to_guarded_maps: bool | None = None,
    normalize_loop_and_map_origin: bool | None = None,
    assume_parallel_guards: bool = False,
    specialize_constants: dict[str, int] | None = None,
    lift: bool = True,
    lift_copy: bool = False,
    semantic_lifting: bool = True,
    dump_dir: str | None = None,
    stages: Sequence[str] | None = None,
    nonnegative_symbols: Iterable[str] | None = None,
    stats: dict | str | None = None,
    wavefront: bool = True,
) -> SDFG:
    """Canonicalize ``sdfg`` in place and return it."""
    arguments = (
        validate,
        validate_all,
        unroll_limit,
        peel_limit,
        target,
        interchange_carry_with_map,
        scatter_to_guarded_maps,
        normalize_loop_and_map_origin,
        assume_parallel_guards,
        specialize_constants,
        lift,
        lift_copy,
        semantic_lifting,
        dump_dir,
        stages,
        wavefront,
    )
    recorder = canon_stats.CanonStats(sdfg.name) if stats is not None else None
    recording = recorder.recording(sdfg) if recorder is not None else contextlib.nullcontext()
    with recording:
        if nonnegative_symbols is not None:
            declare_nonnegative_symbols(sdfg, nonnegative_symbols)
        InferPremises().apply_pass(sdfg, {})
        # Loop bounds are string-backed; re-parse them under the SDFG's symbol dtypes.
        authority = {name: dtype for nested in sdfg.all_sdfgs_recursive() for name, dtype in nested.symbols.items()}
        with symbolic.serialization_symbol_dtypes(authority):
            result = canonicalize_under_authority(sdfg, *arguments)
    if recorder is None:
        return result
    recorder.finish(sdfg)
    if isinstance(stats, dict):
        stats.update(recorder.as_dict())
    else:
        recorder.write(stats)
    return sdfg


def canonicalize_under_authority(
    sdfg: SDFG,
    validate: bool,
    validate_all: bool,
    unroll_limit: int,
    peel_limit: int | None,
    target: str,
    interchange_carry_with_map: bool | None,
    scatter_to_guarded_maps: bool | None,
    normalize_loop_and_map_origin: bool | None,
    assume_parallel_guards: bool,
    specialize_constants: dict[str, int] | None,
    lift: bool,
    lift_copy: bool,
    semantic_lifting: bool,
    dump_dir: str | None,
    stages: Sequence[str] | None = None,
    wavefront: bool = True,
) -> SDFG:
    """The body of :func:`canonicalize`, run with the SDFG's symbol dtypes already in scope."""
    with set_temporary("optimizer", "canonicalization", "private_large_fills", value=target == "cpu"):
        CanonicalizationPipeline(
            validate=validate,
            validate_all=validate_all,
            unroll_limit=unroll_limit,
            peel_limit=peel_limit,
            target=target,
            interchange_carry_with_map=interchange_carry_with_map,
            scatter_to_guarded_maps=scatter_to_guarded_maps,
            normalize_loop_and_map_origin=normalize_loop_and_map_origin,
            assume_parallel_guards=assume_parallel_guards,
            specialize_constants=specialize_constants,
            lift=lift,
            lift_copy=lift_copy,
            semantic_lifting=semantic_lifting,
            dump_dir=dump_dir,
            stages=stages,
            wavefront=wavefront,
        ).apply_pass(sdfg, {})
    # Premise rewrites last: rewriting hides the original facts from earlier passes.
    PremiseRewrites().apply_pass(sdfg, {})
    # Guard stage runs last, so nothing cleans its redundant empty states here; a rerun does.
    EmptyStateElimination().apply_pass(sdfg, {})
    DeadStateElimination().apply_pass(sdfg, {})
    # Single-source regions leave the entry implicit: pins serialize inconsistently.
    for region in sdfg.all_control_flow_regions(recursive=True):
        if isinstance(region, ControlFlowRegion) and len(region.source_nodes()) == 1:
            region._start_block = None
            region._cached_start_block = None
    # Whole-buffer WCR accumulators codegen as OpenMP array-section reductions.
    for nested in sdfg.all_sdfgs_recursive():
        nested.openmp_array_reductions = True
    # Pipeline opts out of omp sections; a global opt-in must not undo it.
    assert not any(nested.openmp_sections for nested in sdfg.all_sdfgs_recursive())
    return sdfg
