# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
from .analysis import StateReachability, AccessSets, FindAccessStates
from .array_elimination import ArrayElimination
from .cast_nested_sdfg_arguments import CastNestedSDFGArguments
from .canonicalize import CanonicalizationPipeline
from .consolidate_edges import ConsolidateEdges
from .constant_propagation import ConstantPropagation
from .dead_dataflow_elimination import DeadDataflowElimination
from .dead_state_elimination import DeadStateElimination
from .flatten_maps import FlattenMaps
from .full_map_fusion import FullMapFusion
from .fusion_inline import FuseStates, InlineSDFGs
from .hoist_shared_transients import HoistSharedTransients
from .loop_local_memory_reduction import LoopLocalMemoryReduction
from .loop_range_reduction import LoopRangeReduction
from .memlet_access_policies import AssignLoopCursors
from .memlet_access_policy_lowering import LowerMemletAccessPolicies
from .optional_arrays import OptionalArrayInference
from .pattern_matching import PatternMatchAndApply, PatternMatchAndApplyRepeated, PatternApplyOnceEverywhere
from .predicate_to_integer_array import PredicateToIntegerArray
from .prune_symbols import RemoveUnusedSymbols
from .scalar_to_symbol import ScalarToSymbolPromotion
from .length_one_array_scalar_conversion import ConvertLengthOneArraysToScalars, ConvertScalarsToLengthOneArrays
from .simplify import SimplifyPass
from .symbol_propagation import SymbolPropagation
from .transient_reuse import TransientReuse

from .util import available_passes
