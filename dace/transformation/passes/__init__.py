# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
from .analysis import StateReachability, AccessSets, FindAccessStates
from .array_elimination import ArrayElimination
from .cast_nested_sdfg_arguments import CastNestedSDFGArguments
from .consolidate_edges import ConsolidateEdges
from .constant_propagation import ConstantPropagation
from .dead_dataflow_elimination import DeadDataflowElimination
from .dead_state_elimination import DeadStateElimination
from .full_map_fusion import FullMapFusion
from .fuse_maps import FuseMaps
from .fusion_inline import FuseStates, InlineSDFGs
from .gpu_block_size_selection import SelectGPUDeviceBlockSize, pick_gpu_block_size, select_gpu_device_block_size
from .instrument_with_timer import InstrumentWithTimer
from .loop_local_memory_reduction import LoopLocalMemoryReduction
from .loop_range_reduction import LoopRangeReduction
from .memlet_access_policies import AssignLoopCursors
from .memlet_access_policy_lowering import LowerMemletAccessPolicies
from .optional_arrays import OptionalArrayInference
from .persistent_transients import MakeTransientsPersistent
from .pattern_matching import PatternMatchAndApply, PatternMatchAndApplyRepeated, PatternApplyOnceEverywhere
from .predicate_to_integer_array import PredicateToIntegerArray
from .prune_symbols import RemoveUnusedSymbols
from .scalar_fission import ArrayFission, PrivatizeScalarsAndArrays, ScalarFission
from .region_boundary_states import RegionBoundaryStates
from .scalar_to_symbol import ScalarToSymbolPromotion
from .length_one_array_scalar_conversion import ConvertLengthOneArraysToScalars, ConvertScalarsToLengthOneArrays
from .simplify import SimplifyPass
from .simplify_induction_variables import SimplifyInductionVariables
from .symbol_propagation import SymbolPropagation
from .transient_reuse import TransientReuse
from .offset_loop_and_maps import OffsetLoopsAndMaps
from .outline_to_external_calls import OutlineToExternalCalls, outline_to_external_calls
from .util import available_passes
