# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy
import functools
from collections.abc import Iterator
from typing import Any

import dace
from dace import config, cpf_lowering, data, dtypes
from dace.codegen import common
from dace.codegen import exceptions as exc
from dace.codegen.codeobject import CodeObject
from dace.codegen.common import warn_if_cxx_miscompiles_inline_selects
from dace.codegen.instrumentation import InstrumentationProvider
from dace.codegen.targets import cpp, experimental_cpu, framecode
from dace.codegen.targets.experimental_cpu import same_constant
from dace.codegen.tile_kernels import check_tile_toolchain, expand_outside_tile_kernels, tile_kernels
from dace.config import Config
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.sdfg import SDFG, infer_types, nodes
from dace.sdfg.infer_types import mapped_symbol_types, same_scalar_kind
from dace.sdfg.memlet_utils import unnamed_subset
from dace.sdfg.propagation import propagate_memlet
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import AbstractControlFlowRegion, LoopRegion, SDFGState
from dace.transformation import pass_pipeline
from dace.transformation.dataflow.fuse_identical_connectors import FuseIdenticalConnectors
from dace.transformation.interstate.multistate_inline import InlineMultistateSDFG
from dace.transformation.interstate.sdfg_nesting import InlineSDFG
from dace.transformation.pass_pipeline import FixedPointPipeline, Pipeline
from dace.transformation.passes import pattern_matching
from dace.transformation.passes.analysis.scopes import ScopedSymbolResolver
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import resolve_nested_output_wcr
from dace.transformation.passes.canonicalize.split_local_transients import SplitLocalTransients
from dace.transformation.passes.canonicalize_nested_index_names import CanonicalizeNestedIndexNames
from dace.transformation.passes.cast_nested_sdfg_arguments import CastNestedSDFGArguments
from dace.transformation.passes.cpu_specialization.specialize_transfers_under_threshold import (
    SpecializeTransfersUnderThreshold,
)
from dace.transformation.passes.equalize_symbol_dtypes import equalize
from dace.transformation.passes.gpu_shared_memory import PrivatizeKernelSharedMemory
from dace.transformation.passes.gpu_specialization.codegen_preprocess_passes import InferDefaultSchedulesAndStorages
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import GPU_STREAM_ARRAY
from dace.transformation.passes.inline_tasklet_connectors import InlineTaskletConnectors
from dace.transformation.passes.insert_async_waits import InsertAsyncWaits
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies
from dace.transformation.passes.length_one_array_scalar_conversion import ConvertLengthOneArraysToScalars
from dace.transformation.passes.lower_consume import LowerConsumeScopes
from dace.transformation.passes.lower_dynamic_thread_block_maps import LowerDynamicThreadBlockMaps
from dace.transformation.passes.lower_nested_gpu_device_maps import NestedGPUDeviceMapLowering
from dace.transformation.passes.lower_symbol_mapping_reads import LowerSymbolMappingReads
from dace.transformation.passes.mark_simd_maps import MarkSIMDMaps
from dace.transformation.passes.move_array_out_of_kernel import MoveArrayOutOfKernel
from dace.transformation.passes.multiple_buffering import LowerMultipleBuffering
from dace.transformation.passes.promote_constant_transients import PromoteConstantTransients
from dace.transformation.passes.region_boundary_states import RegionBoundaryStates
from dace.transformation.passes.relax_integer_powers import RelaxIntegerPowers
from dace.transformation.passes.rename_reserved_names import RenameReservedNames
from dace.transformation.passes.returns_to_output_buffers import ReturnsToOutputBuffers
from dace.transformation.passes.scalar_promotion import PromoteScalarOutputsToArrays
from dace.transformation.passes.simplification.control_flow_raising import ControlFlowRaising
from dace.transformation.passes.undefined_stores import DropUndefinedStores
from dace.transformation.passes.unique_names import UniqueNames


def generate_headers(sdfg: SDFG, frame: framecode.DaCeCodeGenerator) -> str:
    """Generate a header file for the SDFG"""
    proto = ""
    proto += "#include <dace/dace.h>\n"
    init_params = (sdfg.name, sdfg.name, sdfg.init_signature(free_symbols=frame.free_symbols(sdfg)))
    call_params = sdfg.signature(with_types=True, for_call=False, arglist=frame.arglist)
    if len(call_params) > 0:
        call_params = ", " + call_params
    params = (sdfg.name, sdfg.name, call_params)
    exit_params = (sdfg.name, sdfg.name)
    proto += "typedef void * %sHandle_t;\n" % sdfg.name
    proto += 'extern "C" %sHandle_t __dace_init_%s(%s);\n' % init_params
    proto += 'extern "C" int __dace_exit_%s(%sHandle_t handle);\n' % exit_params
    proto += 'extern "C" void __program_%s(%sHandle_t handle%s);\n' % params

    return proto


def generate_dummy(sdfg: SDFG, frame: framecode.DaCeCodeGenerator) -> str:
    """Generates a C program that calls this SDFG, guessing scalar values and allocating array args."""
    al = frame.arglist
    init_params = sdfg.init_signature(for_call=True, free_symbols=frame.free_symbols(sdfg))
    params = sdfg.signature(with_types=False, for_call=True, arglist=frame.arglist)
    if len(params) > 0:
        params = ", " + params

    allocations = ""
    deallocations = ""

    for argname, arg in al.items():
        if isinstance(arg, data.Scalar):
            allocations += "    " + str(arg.as_arg(name=argname, with_types=True)) + " = 42;\n"

    for argname, arg in al.items():
        if isinstance(arg, data.Array):
            dims_mul = cpp.sym2cpp(functools.reduce(lambda a, b: a * b, arg.shape, 1))
            basetype = str(arg.dtype)
            allocations += (
                "    "
                + str(arg.as_arg(name=argname, with_types=True))
                + " = ("
                + basetype
                + "*) calloc("
                + dims_mul
                + ", sizeof("
                + basetype
                + ")"
                + ");\n"
            )
            deallocations += "    free(" + argname + ");\n"

    return f"""#include <cstdlib>
#include "../include/{sdfg.name}.h"

int main(int argc, char **argv) {{
    {sdfg.name}Handle_t handle;
    int err;
{allocations}

    handle = __dace_init_{sdfg.name}({init_params});
    __program_{sdfg.name}(handle{params});
    err = __dace_exit_{sdfg.name}(handle);

{deallocations}

    return err;
}}
"""


def _get_codegen_targets(sdfg: SDFG, frame: framecode.DaCeCodeGenerator):
    """Collects code generation targets and instrumentation providers for the SDFG into the frame code generator."""
    disp = frame._dispatcher
    provider_mapping = InstrumentationProvider.get_provider_mapping()
    disp.instrumentation[dtypes.InstrumentationType.No_Instrumentation] = None
    disp.instrumentation[dtypes.DataInstrumentationType.No_Instrumentation] = None
    for node, parent in sdfg.all_nodes_recursive():
        # Query nodes and scopes
        if isinstance(node, SDFGState):
            frame.targets.add(disp.get_state_dispatcher(node.sdfg, node))
        elif isinstance(node, dace.nodes.EntryNode):
            frame.targets.add(disp.get_scope_dispatcher(node.schedule))
        elif isinstance(node, dace.nodes.Node):
            state: SDFGState = parent
            nsdfg = state.parent
            frame.targets.add(disp.get_node_dispatcher(nsdfg, state, node))

        # Array allocation
        if isinstance(node, dace.nodes.AccessNode):
            state: SDFGState = parent
            nsdfg = state.parent
            desc = node.desc(nsdfg)
            frame.targets.add(disp.get_array_dispatcher(desc.storage))

        # Copies/memlets: only check outgoing edges of access nodes/tasklets, to avoid duplicate checks.
        if isinstance(node, (dace.nodes.AccessNode, dace.nodes.Tasklet)):
            state: SDFGState = parent
            for e in state.out_edges(node):
                if e.data.is_empty():
                    continue
                mtree = state.memlet_tree(e)
                if mtree.downwards:
                    # Rooted at src_node
                    for leaf_e in mtree.leaves():
                        dst_node = leaf_e.dst
                        if leaf_e.data.is_empty():
                            continue
                        tgt = disp.get_copy_dispatcher(node, dst_node, leaf_e, state.parent, state)
                        if tgt is not None:
                            frame.targets.add(tgt)
                else:
                    # Rooted at dst_node
                    dst_node = mtree.root().edge.dst
                    tgt = disp.get_copy_dispatcher(node, dst_node, e, state.parent, state)
                    if tgt is not None:
                        frame.targets.add(tgt)

        # Instrumentation-related query
        if isinstance(node, SDFGState):
            disp.instrumentation[node.symbol_instrument] = provider_mapping[node.symbol_instrument]
        # MapEntry forwards ``instrument`` to its Map
        if isinstance(
            node,
            (SDFGState, dace.nodes.AccessNode, dace.nodes.Tasklet, dace.nodes.NestedSDFG, dace.nodes.MapEntry),
        ):
            disp.instrumentation[node.instrument] = provider_mapping[node.instrument]
        elif isinstance(node, dace.nodes.MapExit):
            disp.instrumentation[node.map.instrument] = provider_mapping[node.map.instrument]

    if sdfg.instrument != dtypes.InstrumentationType.No_Instrumentation:
        disp.instrumentation[sdfg.instrument] = provider_mapping[sdfg.instrument]


def passes_thread_local_data(state: SDFGState, node: "dace.nodes.NestedSDFG") -> bool:
    """Whether an edge of the nested SDFG carries ``CPU_ThreadLocal`` data."""
    return any(
        e.data.data is not None and state.sdfg.arrays[e.data.data].storage == dtypes.StorageType.CPU_ThreadLocal
        for e in state.all_edges(node)
    )


def inline_host_nested_sdfgs(sdfg: SDFG, validate: bool = True) -> None:
    """Inlines the host nested SDFGs of ``sdfg``, validating after each inliner when ``validate`` is set.

    Does not inline a nested SDFG in a GPU scope, one marked ``no_inline``, one passed thread-local data, or one
    whose symbol mapping feeds a declared symbol a value of another scalar kind.
    """
    # Pins the nests that stay for the sweep and unpins them afterwards
    resolver = ScopedSymbolResolver()
    pinned = [
        node
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.NestedSDFG)
        and not node.no_inline
        and isinstance(parent, SDFGState)
        and (
            is_devicelevel_gpu(parent.sdfg, parent, node)
            or passes_thread_local_data(parent, node)
            or any(
                not same_scalar_kind(declared, mapped)
                for _, declared, mapped in mapped_symbol_types(parent, node, resolver.defined_at)
            )
        )
    ]
    for node in pinned:
        node.no_inline = True
    try:
        for inliner in (InlineSDFG(), InlineMultistateSDFG()):
            apply_node_pattern_repeated(sdfg, inliner)
            if validate:
                sdfg.validate()
    finally:
        for node in pinned:
            node.no_inline = False


def share_root_constants(sdfg: SDFG) -> None:
    """A host nested SDFG reads a root constant of the same name and value directly, as the root's own code does: the
    argument that carried it becomes the nested SDFG's copy of that constant, which the unit declares once at file
    scope (:func:`dace.codegen.targets.experimental_cpu.file_scope_constants`)."""
    for nested in sdfg.all_sdfgs_recursive():
        node, state = nested.parent_nsdfg_node, nested.parent
        if node is None or is_devicelevel_gpu(state.sdfg, state, node):
            continue
        for edge in list(state.in_edges(node)):
            name = edge.dst_conn
            inner = nested.arrays.get(name)
            if edge.data.data != name or inner is None or inner.transient or name in node.out_connectors:
                continue
            # The caller's own ``name`` is the root constant: the root itself, or a nest this sweep shared it with
            shared, outer = sdfg.constants_prop.get(name), state.sdfg.constants_prop.get(name)
            if shared is None or outer is None or not same_constant(outer, shared):
                continue
            if not same_constant((inner, shared[1]), shared):
                continue
            state.remove_memlet_path(edge)
            node.remove_in_connector(name)
            inner.transient = True
            nested.constants_prop[name] = shared


def apply_node_pattern_repeated(sdfg: SDFG, xform: "dace.transformation.transformation.PatternTransformation") -> None:
    """``sdfg.apply_transformations_repeated(xform)`` for a single-node pattern, without validation.

    Probes and applies in the matcher's own order -- regions, then states, then nodes, restarting
    after every application -- but finds candidates by walking instead of collapsing every state into
    a networkx graph once per sweep.
    """
    single_state = pattern_matching.get_transformation_metadata([xform])[1]
    expr_index, pattern, options = single_state[0][1], single_state[0][2], single_state[0][4]
    pattern_node_id = next(iter(pattern))
    node_type = pattern.nodes[pattern_node_id]["node"].node
    applied = True
    while applied:
        applied = False
        # Every probe of a sweep parses under its SDFG's unchanged symbols: prepare them once per SDFG, not per probe
        # (QE h_psi's host inlining spent most of codegen re-preparing them). An application ends the sweep.
        authorities: dict[SDFG, Any] = {}
        for region, state_id, state, node_id in node_pattern_candidates(sdfg, node_type):
            if region.sdfg not in authorities:
                authorities[region.sdfg] = pattern_matching.match_authority(region.sdfg)
            match = pattern_matching._try_to_match_transformation(
                state,
                None,
                {node_id: pattern_node_id},
                region.sdfg,
                xform,
                expr_index,
                pattern,
                state_id,
                False,
                options,
                {},
                authority=authorities[region.sdfg],
            )
            if match is not None:
                match.apply(state, region.sdfg)
                applied = True
                break


def node_pattern_candidates(
    sdfg: SDFG, node_type: type
) -> Iterator[tuple[AbstractControlFlowRegion, int, SDFGState, int]]:
    """``(region, state index, state, node index)`` for every ``node_type`` node, in matcher order."""
    for region in sdfg.all_control_flow_regions(recursive=True):
        for state_id, state in enumerate(region.nodes()):
            if isinstance(state, SDFGState):
                for node_id, node in enumerate(state.nodes()):
                    if isinstance(node, node_type):
                        yield region, state_id, state, node_id


def sdfg_uses_gpu(sdfg: SDFG) -> bool:
    """True when any descriptor lives in GPU storage or any scope/library node carries a GPU
    schedule -- the SDFGs the experimental CUDA generator will emit device code for."""
    if any(
        desc.storage in (dtypes.StorageType.GPU_Global, dtypes.StorageType.GPU_Shared)
        for _, _, desc in sdfg.arrays_recursive()
    ):
        return True
    return any(
        isinstance(node, (nodes.EntryNode, nodes.ExitNode, nodes.LibraryNode)) and node.schedule in dtypes.GPU_SCHEDULES
        for node, _ in sdfg.all_nodes_recursive()
    )


def describe_resolutions_on_targets(sdfg: SDFG) -> None:
    """Puts the memlet of every write-conflict-resolving copy on the container it writes. ``Memlet(data=source,
    wcr=...)`` means the same, but conflict detection and the generators take the memlet's side for the written one:
    they would add into the source, or miss that iterations share the target."""
    for graph in sdfg.all_sdfgs_recursive():
        for state in graph.states():
            outer_edges = []
            for edge in state.edges():
                memlet = edge.data
                if memlet.wcr is None:
                    continue
                path = state.memlet_path(edge)
                source, target = path[0].src, path[-1].dst
                if not (isinstance(source, nodes.AccessNode) and isinstance(target, nodes.AccessNode)):
                    continue
                if source.data == target.data or memlet.data != source.data:
                    continue
                # The end inside the scope holds the elements of one iteration, the other edges follow from it
                leaves_scope = isinstance(path[0].dst, nodes.ExitNode)
                if edge is not (path[0] if leaves_scope or len(path) == 1 else path[-1]):
                    continue
                memlet.try_initialize(graph, state, edge)
                written = memlet.get_dst_subset(edge, state)
                if written is None:
                    written = unnamed_subset(memlet.subset, graph.arrays[target.data])
                described = copy.deepcopy(memlet)
                described.data, described.subset, described.other_subset = target.data, written, memlet.subset
                edge.data = described
                described.try_initialize(graph, state, edge)
                if leaves_scope:
                    outer_edges.append(path)
            # Once every copy inside is described on its target, the edges of one exit connector agree
            for path in outer_edges:
                for inner, outer in zip(path, path[1:]):
                    outer.data = propagate_memlet(state, inner.data, outer.src, True, connector=outer.src_conn[4:])


def lower_implicit_copies(sdfg: SDFG) -> None:
    """Lift implicit copies to :class:`CopyLibraryNode` instances and expand them.

    An implicit copy edge is a write that no node performs, so nothing can be ordered against it: an
    empty memlet constraining that write has no node to point at once the copy is emitted inline.
    Lifting the copy to a node gives the write an owner, which is why both generators run this.

    Expansion is restricted to the nodes this created -- ``RewriteCopyForLayout`` needs the shared
    pass's other callers unexpanded.
    """
    InsertExplicitCopies().apply_pass(sdfg, {})
    # Expansion inherits the library node's schedule, so resolve the inserted nodes before expanding them.
    infer_types.set_default_schedule_and_storage_types(sdfg, None)
    # Pin the lifted copies' implementations here, so the expansion below needs no config query.
    SpecializeTransfersUnderThreshold().apply_pass(sdfg, {})
    # A masked tile copy is a copy too, but a CUDA Tile C++ kernel writes its own (``compiler.cuda.tile_backend``)

    expand_outside_tile_kernels(sdfg, predicate=lambda n: isinstance(n, CopyLibraryNode))
    if cpf_lowering.standalone():
        # A self-copy (q[5, :] -> q[0, :]) expands into a nest binding q twice; CPF renders one argument.
        sdfg.apply_transformations_repeated([FuseIdenticalConnectors], validate=False)
    infer_types.infer_connector_types(sdfg)
    infer_types.set_default_schedule_and_storage_types(sdfg, None)


def unselected_cuda_target() -> str:
    """The CUDA target not chosen in ``compiler.cuda.implementation``. Both share the GPU schedule types,
    so instantiating both would register duplicate dispatchers."""
    cuda_impl = config.Config.get("compiler", "cuda", "implementation")
    if cuda_impl not in ("legacy", "experimental"):
        raise ValueError(
            f"Invalid compiler.cuda.implementation: {cuda_impl!r}. Please select one of 'legacy' or 'experimental'."
        )
    return "experimental_cuda" if cuda_impl == "legacy" else "cuda"


def generate_code(sdfg: SDFG, validate=True) -> list[CodeObject]:
    """
    Generates code as a list of code objects for a given SDFG.

    :param sdfg: The SDFG to use
    :param validate: If True, validates the SDFG before generating the code.
    :return: List of code objects that correspond to files to compile.
    """
    # Lowering for emission is not a step of the program's history. Recorded, the first library
    # expansion deep-copied the whole SDFG into ``orig_sdfg``, and ``SDFG.save`` serialized that
    # copy a second time only to strip it again.
    with config.set_temporary("store_history", value=False):
        return lower_and_generate_code(sdfg, validate)


def lower_and_generate_code(sdfg: SDFG, validate: bool) -> list[CodeObject]:
    """Lower ``sdfg`` in place and generate its code. Lowering first runs ``CastNestedSDFGArguments``, so a
    nested SDFG argument of another dtype gets a converting copy in the caller's SDFG."""
    from dace.codegen.target import TargetCodeGenerator  # Avoid import loop

    # Before anything is emitted: the compiler that will build it is a property of the machine, not
    # of this SDFG, and the failure it causes is a silent wrong number much later.
    warn_if_cxx_miscompiles_inline_selects()

    # A store without contents (``np.empty`` in a loop body) informs passes only: no target gets code for it
    DropUndefinedStores().apply_pass(sdfg, {})
    if Config.get("compiler", "backend") != "python":
        RenameReservedNames().apply_pass(sdfg, {})
    # Convert mismatched nested SDFG arguments before the copies they introduce are inferred and expanded.
    CastNestedSDFGArguments().apply_pass(sdfg, {})

    if validate:
        sdfg.validate()

    describe_resolutions_on_targets(sdfg)

    # An array read in a symbol mapping has no edge: no generator knows the container's name there, or hands it over
    LowerSymbolMappingReads().apply_pass(sdfg, {})

    if Config.get("compiler", "backend") == "python":
        from dace.codegen.python import PythonTarget, emit, prepare

        prepare.prepare(sdfg)
        return [CodeObject(sdfg.name, emit.generate(sdfg), "py", PythonTarget, "Frame", linkable=False, sdfg=sdfg)]

    if Config.get_bool("testing", "serialization"):
        import difflib
        import filecmp
        import os
        import shutil
        import tempfile

        from dace.sdfg import SDFG

        with (
            tempfile.NamedTemporaryFile(suffix="_.sdfg", delete=False) as tmp1,
            tempfile.NamedTemporaryFile(suffix="_.sdfg", delete=False) as tmp2,
        ):
            tmp1_path = tmp1.name
            tmp2_path = tmp2.name

        try:
            sdfg.save(tmp1_path, hash=False)
            sdfg2 = SDFG.from_file(tmp1_path)
            sdfg2.save(tmp2_path, hash=False)

            print("Testing SDFG serialization...")
            if not filecmp.cmp(tmp1_path, tmp2_path):
                with open(tmp1_path) as f1, open(tmp2_path) as f2:
                    diff = difflib.unified_diff(
                        f1.readlines(),
                        f2.readlines(),
                        fromfile="test.sdfg  (first save)",
                        tofile="test2.sdfg (after roundtrip)",
                    )
                diff = "".join(diff)

                shutil.copy(tmp1_path, "test.sdfg")
                shutil.copy(tmp2_path, "test2.sdfg")
                raise RuntimeError(f"SDFG serialization failed - files do not match:\n{diff}")

        finally:
            try:
                os.remove(tmp1_path)
                os.remove(tmp2_path)
            except OSError:
                pass

    # A standalone unit is called by position, so its entry drops the ``__return`` names too
    ReturnsToOutputBuffers(entry=cpf_lowering.standalone()).apply_pass(sdfg, {})

    if config.Config.get_bool("optimizer", "detect_control_flow"):
        # TODO: move earlier / into modular codegen; kept here for now to preserve legacy-test semantics.
        FixedPointPipeline([ControlFlowRaising()]).apply_pass(sdfg, {})

    # Consume scopes become maps over their processing elements, so they follow map code generation on
    # every target. Before type inference (the lowering adds tasklets) and before explicit copies.
    LowerConsumeScopes().apply_pass(sdfg, {})
    # Data sized by a symbol that a region's incoming edge assigns can only be allocated once the region is entered.
    # A transient each branch of a conditional allocates with its own size gets a copy per branch, allocated there
    SplitLocalTransients().apply_pass(sdfg, {})
    RegionBoundaryStates().apply_pass(sdfg, {})

    # Before generating the code, run type inference on the SDFG connectors
    infer_types.infer_connector_types(sdfg)

    infer_types.set_default_schedule_and_storage_types(sdfg, None)

    # Dynamic thread-block maps not lowered before code generation become thread-block maps that drive a work queue

    LowerDynamicThreadBlockMaps().apply_pass(sdfg, {})

    # Give every implicit copy a node of its own, before the expansion below lowers it. An implicit
    # copy is a write no node performs, so an empty memlet ordering that write has nothing to point
    # at and the copy is free to move ahead of a write it must follow. The readable generator lifts its
    # copies further down, after its scalar normalization.
    copies_lifted = False
    if config.Config.get_bool("compiler", "cpu", "explicit_copy") and not common.readable_cpu():
        lower_implicit_copies(sdfg)
        copies_lifted = True

    # Recursively expand library nodes that have not yet been expanded. An expansion builds its bounds from
    # strings, so the result is rebuilt at the dtypes the SDFG declares before the passes below read it.
    # A CUDA Tile C++ kernel launches one tile thread, which runs the whole tile, and writes its tile nodes itself
    # (``compiler.cuda.tile_backend``)

    # Lower memlet access policies (e.g. loop-carried address cursors) to ordinary SDFG constructs on this
    # code-generation copy of the SDFG. This is a no-op unless a memlet carries a non-default policy. It must
    # follow InsertExplicitCopies (which moves the policy of a lifted copy onto the library node's operand
    # memlet) and precede library-node expansion (whose generated code addresses the rewritten operands).
    from dace.transformation.passes.memlet_access_policy_lowering import LowerMemletAccessPolicies

    LowerMemletAccessPolicies().apply_pass(sdfg, {})

    # Lower multiple buffering into plain loops, then make memory engine loads asynchronous by placing their waits
    # (pipelined on per-slot barriers in the lowered loops). Must happen after the copies are explicit and their
    # implementations chosen, because this decides whether a staged copy can be asynchronous. Must happen before
    # expansion, which reads the waits.
    async_passes = [InsertAsyncWaits()]
    if any(
        isinstance(cfg, LoopRegion) and cfg.pipeline_depth >= 2 for cfg in sdfg.all_control_flow_regions(recursive=True)
    ):
        async_passes.insert(0, LowerMultipleBuffering())
    if pass_pipeline.Pipeline(async_passes).apply_pass(sdfg, {}):
        infer_types.infer_connector_types(sdfg)
        infer_types.set_default_schedule_and_storage_types(sdfg, None)

    # GPU device maps nested in kernels become guarded or grid-strided parts of their kernel

    NestedGPUDeviceMapLowering().apply_pass(sdfg, {})

    # Pin copy/fill implementations before any expansion reads them: the threshold
    # and re-entry decision lives here, not in the emitter.
    SpecializeTransfersUnderThreshold().apply_pass(sdfg, {})
    kernels = tile_kernels(sdfg)
    check_tile_toolchain(bool(kernels))
    for tile_kernel, _ in kernels:
        tile_kernel.map.gpu_block_size = [1, 1, 1]
    expand_outside_tile_kernels(sdfg)
    if kernels:
        # A tile kernel is one C++ function, whose nested SDFGs share its names as the Python backend's do
        UniqueNames().apply_pass(sdfg, {})
    equalize(sdfg)

    resolve_nested_output_wcr(sdfg)

    # Decide which maps may carry an OpenMP simd clause; the CPU target only renders it.
    # The readable path marks once after its inlining (below), so it skips this pre-inline mark.
    if config.Config.get_bool("compiler", "cpu", "simd_maps") and not common.readable_cpu():
        MarkSIMDMaps().apply_pass(sdfg, {})

    # After expansion, run another pass of connector/type inference
    infer_types.infer_connector_types(sdfg)
    infer_types.set_default_schedule_and_storage_types(sdfg, None)

    # Readable generator: inlines nested SDFGs, promotes constants and inlines tasklet connectors
    if common.readable_cpu():
        # The readable generator never emits sections: maps carry the parallelism.
        for nsdfg in sdfg.all_sdfgs_recursive():
            nsdfg.openmp_sections = False
        # No inlining when an access node carries data instrumentation; validated once at the end of this branch
        if not any(
            isinstance(node, dace.nodes.AccessNode)
            and node.instrument != dtypes.DataInstrumentationType.No_Instrumentation
            for node, parent in sdfg.all_nodes_recursive()
        ):
            inline_host_nested_sdfgs(sdfg, validate=False)
        if cpf_lowering.standalone():
            share_root_constants(sdfg)
        # Marks the maps that inlining turned into leaves
        if config.Config.get_bool("compiler", "cpu", "simd_maps"):
            MarkSIMDMaps().apply_pass(sdfg, {})
        infer_types.infer_connector_types(sdfg)
        infer_types.set_default_schedule_and_storage_types(sdfg, None)
        # Single-value transients become Scalars before the copy lowering; GPU kernel outputs stay arrays

        ConvertLengthOneArraysToScalars(skip_gpu_outputs=True).apply_pass(sdfg, {})
        promote_gpu_scalars = PromoteScalarOutputsToArrays()
        promote_gpu_scalars.gpu = True
        Pipeline([InferDefaultSchedulesAndStorages(), promote_gpu_scalars]).apply_pass(sdfg, {})
        infer_types.infer_connector_types(sdfg)
        infer_types.set_default_schedule_and_storage_types(sdfg, None)
        # Lifts implicit copies to CopyLibraryNodes, whatever ``explicit_copy`` says
        lower_implicit_copies(sdfg)
        # Transients that only store literals become ``constexpr`` SDFG constants. No scalar fission here.
        PromoteConstantTransients().apply_pass(sdfg, {})
        # The CUDA preprocess lifts in-kernel arrays too, but after the inlining below froze their accesses
        # into tasklet code, so the readable path lifts them first.
        if sdfg_uses_gpu(sdfg):
            move_arrays = MoveArrayOutOfKernel()
            move_arrays.raise_on_unsupported = False
            if move_arrays.apply_pass(sdfg, {}) is not None:
                infer_types.infer_connector_types(sdfg)
                infer_types.set_default_schedule_and_storage_types(sdfg, None)
        # Renames shared containers, so it must precede the inlining that writes data names into tasklet code.
        PrivatizeKernelSharedMemory().apply_pass(sdfg, {})
        InlineTaskletConnectors().apply_pass(sdfg, {})
        # A nested SDFG that stays gets data names apart from differently-strided parent arrays
        CanonicalizeNestedIndexNames().apply_pass(sdfg, {})
        if validate:
            sdfg.validate()

    elif (
        config.Config.get("compiler", "cuda", "implementation") == "experimental"
        and not copies_lifted
        and sdfg_uses_gpu(sdfg)
    ):
        # The experimental CUDA generator lowers implicit copies whatever ``explicit_copy`` says
        lower_implicit_copies(sdfg)

    # Right before codegen, not in simplify: until here SymPy's power laws can still fold ``Pow``
    # (``R**i * R**(K-i-1) -> R**(K-1)``), which the opaque ``ipow`` would freeze.
    RelaxIntegerPowers().apply_pass(sdfg, {})

    frame = framecode.DaCeCodeGenerator(sdfg)

    if "?" in frame.arglist.keys():
        raise exc.CodegenError(
            f"SDFG '{sdfg.name}' has undefined symbols in its arguments. "
            "Please ensure all symbols are defined before generating code."
        )

    # The legacy CPU generator declares the stream array without binding it to the context's streams
    if GPU_STREAM_ARRAY in sdfg.arrays and not common.readable_cpu():
        raise exc.CodegenError(
            f"SDFG '{sdfg.name}' uses the experimental CUDA generator's '{GPU_STREAM_ARRAY}' array, which the legacy "
            "CPU generator cannot bind. Select compiler.cpu.implementation 'experimental_readable', or "
            "compiler.cuda.implementation 'legacy'."
        )

    # Instantiate CPU first (as it is used by the other code generators)
    # TODO: Refactor the parts used by other code generators out of CPU
    from dace.codegen.targets import cpu

    default_target = cpu.CPUCodeGen
    for k, v in TargetCodeGenerator.extensions().items():
        # If another target has already been registered as CPU, use it instead
        if v["name"] == "cpu":
            default_target = k
    # The readable generator is not a registered target and overrides any registered 'cpu' target
    if common.readable_cpu():
        default_target = experimental_cpu.ExperimentalCPUCodeGen
    targets = {"cpu": default_target(frame, sdfg)}

    disabled_cuda_target = unselected_cuda_target()

    targets.update(
        {
            v["name"]: k(frame, sdfg)
            for k, v in TargetCodeGenerator.extensions().items()
            if v["name"] not in (*targets, disabled_cuda_target)
        }
    )

    _get_codegen_targets(sdfg, frame)

    for target in frame.targets:
        target.preprocess(sdfg)

    # Give the allocator a state at each loop/conditional boundary, so a transient whose shape depends
    # on a symbol assigned inside the block allocates after that symbol is defined.
    framecode.pad_control_flow_region_boundaries(sdfg)

    frame._dispatcher.instrumentation = {
        k: v() if v is not None else None for k, v in frame._dispatcher.instrumentation.items()
    }

    # NOTE: THE SDFG IS ASSUMED TO BE FROZEN (not change) FROM THIS POINT ONWARDS

    (global_code, frame_code, used_targets, used_environments) = frame.generate_code(sdfg, None)
    target_objects = [
        CodeObject(
            sdfg.name,
            global_code + frame_code,
            "cpp",
            cpu.CPUCodeGen,
            "Frame",
            environments=used_environments,
            sdfg=sdfg,
        )
    ]

    for tgt in used_targets:
        target_objects.extend(tgt.get_generated_codeobjects())

    # Ensure that no new targets were dynamically added
    assert set(frame._dispatcher.used_targets) == set(frame.targets - {frame})

    dummy = CodeObject(
        sdfg.name,
        generate_headers(sdfg, frame),
        "h",
        cpu.CPUCodeGen,
        "CallHeader",
        target_type="../../include",
        linkable=False,
    )
    target_objects.append(dummy)

    for env in dace.library.get_environments_and_dependencies(used_environments):
        if hasattr(env, "codeobjects"):
            target_objects.extend(env.codeobjects)

    dummy = CodeObject(
        sdfg.name + "_main",
        generate_dummy(sdfg, frame),
        "cpp",
        cpu.CPUCodeGen,
        "SampleMain",
        target_type="../../sample",
        linkable=False,
    )
    target_objects.append(dummy)

    return target_objects


##################################################################
