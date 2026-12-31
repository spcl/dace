# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import collections
import pathlib
import re
import warnings
from collections.abc import Collection
from collections.abc import Set as AbstractSet
from typing import Any

import networkx as nx
import numpy as np
from ordered_set import OrderedSet

import dace
from dace import config, cpf_lowering, data, dtypes, symbolic, tile_functions
from dace.cli import progress
from dace.codegen import control_flow as cflow
from dace.codegen import dispatcher as disp
from dace.codegen.common import codeblock_to_cpp, readable_cpu, sym2cpp
from dace.codegen.growing_transients import GrowthChecks, Lifetime
from dace.codegen.prettycode import CodeIOStream
from dace.codegen.target import TargetCodeGenerator
from dace.sdfg import SDFG, SDFGState, nodes, utils
from dace.sdfg import scope as sdscope
from dace.sdfg.analysis import cfg as cfg_analysis
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SymbolResolver,
    UnstructuredControlFlow,
    last_condition_negates_the_others,
)
from dace.sdfg.type_inference import infer_expr_type
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.analysis.scopes import AccessInstances, AllocationScopes, CodegenAnalysisPipeline
from dace.transformation.passes.cpu_specialization import supply_num_threads
from dace.transformation.passes.persistent_transients import reassigned_symbols
from dace.transformation.passes.privatize_transients import surely_written_subsets

# Public re-exports: these control-flow helpers moved to loop_analysis, but callers may still import
# them from framecode. Assigning them here keeps that import path working without an unused import.
contains = loop_analysis.contains
precedes = loop_analysis.precedes
reachable = loop_analysis.reachable

#: Scalar constants of these types are written as ``constexpr float``: their vendor types have no constexpr
#: constructor.
LOW_PRECISION_CONSTANT_TYPES = frozenset({dtypes.float16, dtypes.bfloat16})

#: Guarded so a build without OpenMP still compiles; ``1`` is the honest count there, not a guess.
#: ``omp_get_max_threads`` reports the POOL size outside a parallel region, which is where this is
#: emitted -- the top of the program function, before any region opens and before any allocation.
NUM_THREADS_DECL = """#ifdef _OPENMP
    const {ctype} {name} = omp_get_max_threads();
#else
    const {ctype} {name} = 1;
#endif"""

NUM_THREADS_INCLUDE = """#ifdef _OPENMP
#include <omp.h>
#endif"""


def shared_iterator_type(first: dtypes.typeclass, second: dtypes.typeclass) -> dtypes.typeclass:
    """The type of the one C++ variable of two loops with the same iterator. It is signed if one of them is: a loop that
    counts down to 0 never ends with an unsigned iterator."""
    widest = dtypes.result_type_of(first, second)
    unsigned = [np.issubdtype(t.type, np.unsignedinteger) for t in (first, second, widest)]
    if unsigned != [True, False, True] and unsigned != [False, True, True]:
        return widest
    return dtypes.int64 if widest.bytes >= 4 else dtypes.int32


def num_threads_is_used(sdfg: SDFG, used_symbols: AbstractSet | None = None) -> bool:
    """Whether anything in ``sdfg`` or its nested SDFGs reads the reserved thread-count symbol.

    ``all_symbols=False`` is the load-bearing argument: ``free_symbols`` counts every name in
    ``sdfg.symbols``, so a symbol that is merely DECLARED reads as used and every program would pay
    for a definition it never names. The narrower set covers descriptor sizes, which is the use that
    has no other spelling -- a per-thread buffer is read by the ALLOCATION, not by an edge, a memlet
    or a tasklet.

    :param used_symbols: ``sdfg.used_symbols(all_symbols=False)`` when the caller already holds it.
    """
    used = sdfg.used_symbols(all_symbols=False) if used_symbols is None else used_symbols
    return symbolic.NUM_THREADS_SYMBOL in {str(sym) for sym in used}


def _get_or_eval_sdfg_first_arg(func, sdfg):
    if callable(func):
        return func(sdfg)
    return func


def constant_as_stored(desc: data.Array, value: Any) -> np.ndarray:
    """The elements of constant ``value`` in the order ``desc`` lays them out in memory.

    ``value`` holds the elements by index, and the code reads element ``i`` at ``sum(i * strides)``: a Fortran-ordered
    constant written in index order reads its transpose. A value that is not of the descriptor's shape, or a
    descriptor with symbolic strides, is written in index order.
    """
    value = np.asarray(value)
    try:
        shape = tuple(int(extent) for extent in desc.shape)
        strides = tuple(int(stride) for stride in desc.strides)
        size = int(desc.total_size)
    except TypeError:
        return value
    if value.shape != shape or not value.size:
        return value
    offsets = sum(index * stride for index, stride in zip(np.indices(shape), strides))
    stored = np.zeros(max(size, int(offsets.max()) + 1), dtype=value.dtype)
    stored[offsets] = value
    return stored


def array_literals(values: np.ndarray) -> list[str]:
    """The elements of ``values`` as C++ literals. Plain numbers skip the symbolic printer, which takes 20 to 60 us each."""
    if values.dtype.kind in "iu":
        # A wider integer needs a suffix
        plain = values.size == 0 or -(2**31) < int(values.min()) and int(values.max()) < 2**31
    else:
        plain = values.dtype in (np.float32, np.float64) and np.isfinite(values).all()
    if plain:
        return [repr(value) for value in values.ravel().tolist()]
    return [sym2cpp(value) for value in values.flat]


class DaCeCodeGenerator:
    """DaCe code generator class that writes the generated code for SDFG
    state machines, and uses a dispatcher to generate code for
    individual states based on the target."""

    def __init__(self, sdfg: SDFG):
        self._dispatcher = disp.TargetDispatcher(self)
        self._dispatcher.register_state_dispatcher(self)
        self._initcode = CodeIOStream()
        self._exitcode = CodeIOStream()
        # File-scope stream of the SDFG whose control flow is being generated (see ``generate_states``)
        self.region_function_stream = CodeIOStream()
        self.statestruct: list[str] = []
        self.environments: list[Any] = []
        # OrderedSet for the same reason as used_targets: codegen.py iterates this to order
        # the preprocess() calls, and a TargetCodeGenerator hashes by id().
        self.targets: set[TargetCodeGenerator] = OrderedSet()
        self.to_allocate: collections.defaultdict[
            SDFG | SDFGState | nodes.EntryNode,
            list[tuple[SDFG, SDFGState | None, nodes.AccessNode | None, bool, bool, bool]],
        ] = collections.defaultdict(list)
        self.where_allocated: dict[tuple[SDFG, str], SDFG] = {}
        # The local constants that hold the pointers to persistent data in the program function while its states are
        # generated (see ``cpp.ptr``)
        self.function_pointers: dict[tuple[SDFG, str], str] = {}
        #: Forced register arrays of a split declaration at an allocation site no loop repeats: on the function's frame.
        self.frame_allocated: set[tuple[SDFG, str]] = set()
        #: Arrays a block frees on entry, ahead of allocating them anew at their new size, by that block.
        self.to_reallocate: collections.defaultdict[ControlFlowBlock, list] = collections.defaultdict(list)
        #: Forced register arrays a loop iteration allocates, by the block they are declared ahead of as a VLA.
        self.allocated_ahead: collections.defaultdict[ControlFlowBlock, list] = collections.defaultdict(list)
        #: ``(cfg_id, name)`` of a persistent array -> the local pointer a CPU reduction clause names it by, while bound.
        self.reduction_aliases: dict[tuple[int, str], str] = {}
        # (cfg_id, symbol) -> ctype of a loop counter the readable generator declares in its for-init clause
        self.loop_local_counters: dict[tuple[int, str], str] = {}
        # (id(obj), keep_defined_in_mapping) -> (obj, result). The object itself is kept alive here so its address
        # cannot be recycled by a later, unrelated object for as long as the entry lives
        # (a WeakValueDictionary would not do this: it lets obj die and the id go stale).
        self.fsyms: dict[tuple[int, bool], tuple[Any, frozenset[str]]] = {}
        # cfg_id -> structured_control_flow result
        self.structured_cfg: dict[int, bool] = {}
        self._symbols_and_constants: dict[int, set[str]] = {}
        # The symbols visible in each state, shared by all nodes of the state (filled during code generation)
        self._symbol_resolver = SymbolResolver()
        self._struct_types: dict[SDFG, dict[str, dtypes.struct]] = {}
        fsyms = self.free_symbols(sdfg)
        self.arglist = sdfg.arglist(scalars_only=False, free_symbols=fsyms)

        self.resolve_symbols_and_constants(sdfg)

    def resolve_symbols_and_constants(self, sdfg: SDFG) -> None:
        """(Re)build the per-``cfg_id`` cache of the symbols and constants each SDFG in the hierarchy sees.

        A target that adds nested SDFGs while preprocessing rebuilds it, as their ``cfg_id``s are new. What the changed
        SDFGs use is asked anew.
        """
        self.fsyms.clear()
        self._symbols_and_constants: dict[int, set[str]] = {}
        # resolve all symbols and constants
        # first handle root
        sdfg.reset_cfg_list()
        self._symbols_and_constants[sdfg.cfg_id] = set(self.free_symbols(sdfg)).union(sdfg.constants_prop.keys())
        # then recurse
        for nested, state in sdfg.all_nodes_recursive():
            if isinstance(nested, nodes.NestedSDFG):
                state: SDFGState

                nsdfg = nested.sdfg

                # found a new nested sdfg: resolve symbols and constants
                result = set(self.free_symbols(nsdfg)).union(nsdfg.constants_prop.keys())

                # A symbol of the parent reaches the nested SDFG only through the symbol mapping, as a same-named one
                # of the nested SDFG is its own, which the nested SDFG may assign itself.
                parent_constants = self._symbols_and_constants[nsdfg.parent_sdfg.cfg_id]
                result |= {
                    inner
                    for inner, outer in nested.symbol_mapping.items()
                    if {str(sym) for sym in symbolic.pystr_to_symbolic(outer).free_symbols} <= parent_constants
                }

                # check for constant inputs
                for edge in state.in_edges(nested):
                    if edge.data.data in parent_constants:
                        # this edge is constant => propagate to nested sdfg
                        result.add(edge.dst_conn)

                self._symbols_and_constants[nsdfg.cfg_id] = result

    # Cached fields
    def symbols_and_constants(self, sdfg: SDFG):
        return self._symbols_and_constants[sdfg.cfg_id]

    def free_symbols(self, obj: Any, keep_defined_in_mapping: bool = False) -> frozenset[str]:
        k = (id(obj), keep_defined_in_mapping)
        cached = self.fsyms.get(k)
        if cached is not None and cached[0] is obj:
            return cached[1]
        if keep_defined_in_mapping:
            # The symbols a nested SDFG's header and call pass; interstate edges do not take the flag
            result = obj.used_symbols(all_symbols=False, keep_defined_in_mapping=True)
        elif hasattr(obj, "used_symbols"):
            result = obj.used_symbols(all_symbols=False)
        else:
            result = obj.free_symbols
        # Frozen so a caller's `fsyms |= ...` rebinds its own local name instead of
        # mutating the shared cache entry (frozenset has no __ior__, so `|=` falls
        # back to `fsyms = fsyms | ...`, which creates a new object).
        result = frozenset(result)
        self.fsyms[k] = (obj, result)
        return result

    def symbols_defined_at(self, state: SDFGState, node: nodes.Node) -> dict[str, dtypes.typeclass]:
        """
        Returns the symbols available to a node, as ``SDFGState.symbols_defined_at``. The part of the result that
        depends only on the state (the SDFG symbols and those defined along the control flow leading to the state)
        is computed once per state, since the SDFG does not change while its code is generated.

        :param state: The state containing the node.
        :param node: The node.
        :return: A dictionary mapping symbol names to their types, which the caller may modify.
        """
        return self._symbol_resolver.defined_at(state, node)

    def struct_types(self, sdfg: SDFG) -> dict[str, dtypes.struct]:
        """
        Returns the struct types of the data containers of an SDFG by name, computed once per SDFG during code
        generation.

        :param sdfg: The SDFG.
        :return: A dictionary mapping struct type names to the struct types.
        """
        result = self._struct_types.get(sdfg)
        if result is None:
            from dace.codegen.targets.cpp import StructInitializer  # Avoid circular import

            result = self._struct_types[sdfg] = StructInitializer.struct_types(sdfg)
        return result

    ##################################################################
    # Target registry

    @property
    def dispatcher(self):
        return self._dispatcher

    ##################################################################
    # Code generation

    def preprocess(self, sdfg: SDFG) -> None:
        """
        Called before code generation. Used for making modifications on the SDFG prior to code generation.

        :note: Post-conditions assume that the SDFG will NOT be changed after this point.
        :param sdfg: The SDFG to modify in-place.
        """
        pass

    def generate_constants(self, sdfg: SDFG, callsite_stream: CodeIOStream, skip: Collection[str] = ()):
        # Write constants, except ``skip`` (declared once at file scope already)
        for cstname, (csttype, cstval) in sdfg.constants_prop.items():
            if cstname in skip:
                continue
            if isinstance(csttype, data.Array):
                stored = constant_as_stored(csttype, cstval)
                const_str = "constexpr " + csttype.dtype.ctype + " " + cstname + "[" + str(stored.size) + "] = {"
                # Each element as a C++ literal (bool and complex included), at its own width
                const_str += ", ".join(array_literals(stored))
                const_str += "};\n"
                callsite_stream.write(const_str, sdfg)
            elif csttype.dtype in LOW_PRECISION_CONSTANT_TYPES:
                # ``__hip_bfloat16``, ``__half`` and their CUDA twins have no constexpr constructor, so a
                # ``constexpr`` of one is ill-formed (resnet18's fused accumulator ``constexpr __hip_bfloat16 ... = 0``).
                # Every value of a 16-bit float is exact in ``float``, and each converts from it where it is used.
                callsite_stream.write(f"constexpr float {cstname} = {sym2cpp(np.float32(cstval))};\n", sdfg)
            else:
                callsite_stream.write(f"constexpr {csttype.dtype.ctype} {cstname} = {sym2cpp(cstval)};\n", sdfg)

    def generate_fileheader(
        self, sdfg: SDFG, global_stream: CodeIOStream, backend: str = "frame", include_hash: bool = True
    ):
        """Generate a header in every output file that includes custom types
        and constants.

        :param sdfg: The input SDFG.
        :param global_stream: Stream to write to (global).
        :param backend: Whose backend this header belongs to.
        :param include_hash: Whether the frame header includes ``include/hash.h``.
        """
        from dace.codegen.targets.cpp import mangle_dace_state_struct_name  # Avoid circular import

        standalone = cpf_lowering.standalone()
        # Hash file include
        if backend == "frame" and include_hash and not standalone:
            global_stream.write('#include "../../include/hash.h"\n', sdfg)

        #########################################################
        # Target- and environment-based includes. Skipped entirely for CPF: its preamble carries the
        # system headers (:data:`~dace.cpf_lowering.BASE_HEADERS` plus whatever the emitted text
        # turns out to call), and the DaCe headers in these lists are the ones CPF exists to do
        # without. Dropping a header an expansion really needed does not hide the problem -- that
        # expansion also emits the ``dace::`` symbol the header declares, which
        # ``dace.codegen.cpf.verify`` reports against the SDFG construct that asked for it.
        if not standalone:
            for target in self._dispatcher.used_targets:
                headers = target.get_includes()
                if backend in headers:
                    global_stream.write("\n".join('#include "' + h + '"' for h in headers[backend]), sdfg)

            for env in self.environments:
                if len(env.headers) > 0:
                    if not isinstance(env.headers, dict):
                        headers = {"frame": env.headers}
                    else:
                        headers = env.headers
                    if backend in headers:
                        global_stream.write("\n".join('#include "' + h + '"' for h in headers[backend]), sdfg)

        #########################################################
        # Custom types
        # OrderedSet, not set: typeclass.__hash__ folds in hash(self.type), which for a struct is
        # the default id()-based hash of ctypes.Structure -- that id() moves with ASLR run to run,
        # so a plain set() emitted these definitions in a different order every process even under
        # a fixed PYTHONHASHSEED. Insertion order here is first-occurrence order in the SDFG, which
        # is deterministic.
        datatypes = OrderedSet()
        # Types of this SDFG
        for _, arrname, arr in sdfg.arrays_recursive():
            if arr is not None:
                datatypes.add(arr.dtype)

        emitted = OrderedSet()

        def _emit_definitions(dtype: dtypes.typeclass, wrote_something: bool) -> bool:
            if isinstance(dtype, dtypes.pointer):
                wrote_something = _emit_definitions(dtype._typeclass, wrote_something)
            elif isinstance(dtype, dtypes.struct):
                for field in dtype.fields.values():
                    wrote_something = _emit_definitions(field, wrote_something)
                if not wrote_something:
                    global_stream.write("", sdfg)
                if dtype not in emitted:
                    global_stream.write(dtype.emit_definition(), sdfg)
                    wrote_something = True
                    emitted.add(dtype)
            return wrote_something

        # Emit unique definitions
        wrote_something = False
        for typ in datatypes:
            wrote_something = _emit_definitions(typ, wrote_something)
        if wrote_something:
            global_stream.write("", sdfg)

        #########################################################
        # Write constants
        self.generate_constants(sdfg, global_stream)

        #########################################################
        # Write state struct. A HOST CPF rendering has no state: its entry point takes the
        # arguments directly, and everything a state field would hold (persistent buffers,
        # instrumentation reports, environment handles) is either demoted to SDFG lifetime or
        # refused outright by :func:`~dace.codegen.cpf.render`. Emitting an empty struct nobody
        # dereferences would only invite one back.
        #
        # A DEVICE rendering does have one field it cannot do without: the stream every launch and
        # every copy is issued on. So the struct is emitted, the entry function declares it as a
        # local (:func:`~dace.cpf_lowering.device_entry_prologue`), and the generated body reaches
        # it through the same ``__state`` it always did.
        # Without boilerplate the struct is emitted only while something still lives in it.
        keep_struct = not cpf_lowering.no_boilerplate() or bool(self.statestruct)
        if not standalone or (cpf_lowering.device() and backend == "frame" and keep_struct):
            structstr = "\n".join(self.statestruct)
            global_stream.write(
                f"""
struct {mangle_dace_state_struct_name(sdfg)} {{
    {structstr}
}};

""",
                sdfg,
            )

        # Global code is hand-written expansion C++ exactly as a native tasklet body is -- a device
        # library expansion puts its launch wrapper here rather than in the tasklet, because the
        # ``<<<>>>`` is device-compiler syntax -- so it needs the same re-spelling. Without it the
        # ``dace::`` names in a wrapper reach ``dace.codegen.cpf.verify`` unlowered and the whole
        # rendering is refused for a symbol CPF does define.
        for sd in sdfg.all_sdfgs_recursive():
            for key in (None, backend):
                if key not in sd.global_code:
                    continue
                code = codeblock_to_cpp(sd.global_code[key])
                if standalone:
                    code = cpf_lowering.rewrite_native_code(code)
                global_stream.write(code, sd)

    def generate_header(self, sdfg: SDFG, global_stream: CodeIOStream, callsite_stream: CodeIOStream):
        """Generate the header of the frame-code. Code exists in a separate
        function for overriding purposes.

        :param sdfg: The input SDFG.
        :param global_stream: Stream to write to (global).
        :param callsite_stream: Stream to write to (at call site).
        """
        # Write frame code - header. The runtime header is the whole point of CPF's absence: the
        # standalone preamble (system headers plus the inline definitions the unit actually calls)
        # is prepended afterwards by :func:`~dace.codegen.cpf.render`, which is the only place that
        # can see the finished text and therefore which helpers it uses.
        if not cpf_lowering.standalone():
            global_stream.write(
                "/* DaCe AUTO-GENERATED FILE. DO NOT MODIFY */\n" + "#include <dace/dace.h>\n#include <dace/stack.h>\n",
                sdfg,
            )
        elif not cpf_lowering.no_boilerplate():  # a unit without boilerplate is the agent's to edit
            global_stream.write("/* DaCe AUTO-GENERATED FILE. DO NOT MODIFY */\n", sdfg)

        # Write header required by environments
        for env in self.environments:
            self.statestruct.extend(env.state_fields)

        # Instrumentation preamble
        # NOTE: Some instrumentation providers (e.g. GPU_TX_MARKERS) never write to
        # __state->report, so skip the report machinery unless at least one active provider does.
        if any(i is not None and i.writes_to_report() for i in self._dispatcher.instrumentation.values()):
            self.statestruct.append("dace::perf::Report report;")
            # Reset report if written every invocation
            if config.Config.get_bool("instrumentation", "report_each_invocation"):
                callsite_stream.write("__state->report.reset();", sdfg)

        self.generate_fileheader(sdfg, global_stream, "frame")

    def generate_footer(self, sdfg: SDFG, global_stream: CodeIOStream, callsite_stream: CodeIOStream):
        """Generate the footer of the frame-code. Code exists in a separate
        function for overriding purposes.

        :param sdfg: The input SDFG.
        :param global_stream: Stream to write to (global).
        :param callsite_stream: Stream to write to (at call site).
        """
        from dace.codegen.targets.cpp import mangle_dace_state_struct_name  # Avoid circular import

        if cpf_lowering.standalone():
            self.generate_standalone_footer(sdfg, callsite_stream)
            return
        fname = sdfg.name
        params = sdfg.signature(arglist=self.arglist)
        paramnames = sdfg.signature(False, for_call=True, arglist=self.arglist)
        initparams = sdfg.init_signature(free_symbols=self.free_symbols(sdfg))
        initparamnames = sdfg.init_signature(for_call=True, free_symbols=self.free_symbols(sdfg))

        # Invoke all instrumentation providers
        for instr in self._dispatcher.instrumentation.values():
            if instr is not None:
                instr.on_sdfg_end(sdfg, callsite_stream, global_stream)

        # Instrumentation saving
        if config.Config.get_bool("instrumentation", "report_each_invocation") and any(
            i is not None and i.writes_to_report() for i in self._dispatcher.instrumentation.values()
        ):
            callsite_stream.write(
                '__state->report.save("{}", __HASH_{});'.format(pathlib.Path(sdfg.build_folder) / "perf", sdfg.name),
                sdfg,
            )

        # Write closing brace of program
        callsite_stream.write("}", sdfg)

        # Write awkward footer to avoid 'extern "C"' issues
        params_comma = (", " + params) if params else ""
        initparams_comma = (", " + initparams) if initparams else ""
        paramnames_comma = (", " + paramnames) if paramnames else ""
        initparamnames_comma = (", " + initparamnames) if initparamnames else ""
        # Drain per invocation, not just per state: contamination can arrive between any two
        # calls. Declared rather than included, since it lives in the generated .cu.
        gpu_drain_decl = ""
        gpu_drain_call = ""
        # getattr: a user-registered code generator need not define target_name. Both GPU generators
        # define the drain in their .cu, so both get the per-call declaration.
        if any(
            getattr(target, "target_name", None) in ("cuda", "experimental_cuda")
            for target in self._dispatcher.used_targets
        ):
            gpu_drain_decl = (
                f"DACE_EXPORTED void __dace_gpu_drain_error({mangle_dace_state_struct_name(fname)} *__state);\n"
            )
            gpu_drain_call = "    __dace_gpu_drain_error(__state);\n"

        callsite_stream.write(
            f"""
{gpu_drain_decl}DACE_EXPORTED void __program_{fname}({mangle_dace_state_struct_name(fname)} *__state{params_comma})
{{
{gpu_drain_call}    __program_{fname}_internal(__state{paramnames_comma});
}}""",
            sdfg,
        )

        for target in self._dispatcher.used_targets:
            if target.has_initializer:
                callsite_stream.write(
                    f"DACE_EXPORTED int __dace_init_{target.target_name}({mangle_dace_state_struct_name(sdfg)} *__state{initparams_comma});\n",
                    sdfg,
                )
            if target.has_finalizer:
                callsite_stream.write(
                    f"DACE_EXPORTED int __dace_exit_{target.target_name}({mangle_dace_state_struct_name(sdfg)} *__state);\n",
                    sdfg,
                )

        callsite_stream.write(
            f"""
DACE_EXPORTED {mangle_dace_state_struct_name(sdfg)} *__dace_init_{sdfg.name}({initparams})
{{""",
            sdfg,
        )
        # Before anything here can start a team: threads keep the stack they start with
        large_arrays = any(
            desc.transient and desc.storage == dtypes.StorageType.Register and desc.storage.force
            for nested, name, desc in sdfg.arrays_recursive()
        )
        callsite_stream.write(f"    dace::stack::make_room({str(large_arrays).lower()});\n", sdfg)

        # Invoke all instrumentation providers
        for instr in self._dispatcher.instrumentation.values():
            if instr is not None:
                instr.on_sdfg_init_begin(sdfg, callsite_stream, global_stream)

        callsite_stream.write(
            f"""
    int __result = 0;
    {mangle_dace_state_struct_name(sdfg)} *__state = new {mangle_dace_state_struct_name(sdfg)}();""",
            sdfg,
        )

        for target in self._dispatcher.used_targets:
            if target.has_initializer:
                callsite_stream.write(
                    f"__result |= __dace_init_{target.target_name}(__state{initparamnames_comma});", sdfg
                )
        # A failed target initializer leaves its part of the state struct unset, and everything below
        # allocates against it -- persistent GPU arrays dereference __state->gpu_context, which
        # __dace_init_cuda never constructs when it bails out on a missing device. Leave here first.
        callsite_stream.write(
            """
    if (__result) {
        delete __state;
        return nullptr;
    }
""",
            sdfg,
        )
        for env in self.environments:
            init_code = _get_or_eval_sdfg_first_arg(env.init_code, sdfg)
            if init_code:
                callsite_stream.write("{  // Environment: " + env.__name__, sdfg)
                callsite_stream.write(init_code)
                callsite_stream.write("}")

        for sd in sdfg.all_sdfgs_recursive():
            if None in sd.init_code:
                callsite_stream.write(codeblock_to_cpp(sd.init_code[None]), sd)
            if "frame" in sd.init_code:
                callsite_stream.write(codeblock_to_cpp(sd.init_code["frame"]), sd)

        callsite_stream.write(self._initcode.getvalue(), sdfg)

        callsite_stream.write(
            """
    if (__result) {
        delete __state;
        return nullptr;
    }
""",
            sdfg,
        )
        # Invoke all instrumentation providers
        for instr in self._dispatcher.instrumentation.values():
            if instr is not None:
                instr.on_sdfg_init_end(sdfg, callsite_stream, global_stream)
        callsite_stream.write(
            f"""
    return __state;
}}

DACE_EXPORTED int __dace_exit_{sdfg.name}({mangle_dace_state_struct_name(sdfg)} *__state)
{{
""",
            sdfg,
        )
        # Invoke all instrumentation providers
        for instr in self._dispatcher.instrumentation.values():
            if instr is not None:
                instr.on_sdfg_exit_begin(sdfg, callsite_stream, global_stream)
        callsite_stream.write(
            """
    int __err = 0;
""",
            sdfg,
        )

        # Instrumentation saving
        if not config.Config.get_bool("instrumentation", "report_each_invocation") and any(
            i is not None and i.writes_to_report() for i in self._dispatcher.instrumentation.values()
        ):
            callsite_stream.write(
                '__state->report.save("{}", __HASH_{});'.format(pathlib.Path(sdfg.build_folder) / "perf", sdfg.name),
                sdfg,
            )

        callsite_stream.write(self._exitcode.getvalue(), sdfg)

        for sd in sdfg.all_sdfgs_recursive():
            if None in sd.exit_code:
                callsite_stream.write(codeblock_to_cpp(sd.exit_code[None]), sd)
            if "frame" in sd.exit_code:
                callsite_stream.write(codeblock_to_cpp(sd.exit_code["frame"]), sd)

        for target in self._dispatcher.used_targets:
            if target.has_finalizer:
                callsite_stream.write(
                    f"""
    int __err_{target.target_name} = __dace_exit_{target.target_name}(__state);
    if (__err_{target.target_name}) {{
        __err = __err_{target.target_name};
    }}
""",
                    sdfg,
                )
        for env in reversed(self.environments):
            finalize_code = _get_or_eval_sdfg_first_arg(env.finalize_code, sdfg)
            if finalize_code:
                callsite_stream.write("{  // Environment: " + env.__name__, sdfg)
                callsite_stream.write(finalize_code)
                callsite_stream.write("}")

        callsite_stream.write("delete __state;\n", sdfg)
        # Invoke all instrumentation providers
        for instr in self._dispatcher.instrumentation.values():
            if instr is not None:
                instr.on_sdfg_exit_end(sdfg, callsite_stream, global_stream)
        callsite_stream.write("return __err;\n}\n", sdfg)

    def generate_standalone_footer(self, sdfg: SDFG, callsite_stream: CodeIOStream):
        """Close CPF's entry function, and nothing else.

        The ordinary footer emits four things CPF cannot have: the ``__program_<name>`` wrapper and
        the ``__dace_init_<name>`` / ``__dace_exit_<name>`` pair (all three take a state pointer),
        and the instrumentation report save (a ``dace::perf::Report`` field on that state). CPF's
        entry function IS the program, so only its closing brace is left.

        Init/exit code is REFUSED rather than dropped. Both come from SDFG properties a user set on
        purpose (``sdfg.init_code`` / ``exit_code``, or an environment's initializer); silently
        skipping them would render a program that quietly does less than the SDFG it came from,
        which is exactly the failure the numeric gate cannot catch when the skipped code only sets
        something up.
        """
        refused = []
        # A device unit runs the state's setup and teardown inside its entry (``device_entry_prologue``).
        if not cpf_lowering.device() and (self._initcode.getvalue().strip() or self._exitcode.getvalue().strip()):
            refused.append("generated init/exit code")
        for sd in sdfg.all_sdfgs_recursive():
            if any(block.as_string.strip() for block in sd.init_code.values()):
                refused.append(f"{sd.name}.init_code")
            if any(block.as_string.strip() for block in sd.exit_code.values()):
                refused.append(f"{sd.name}.exit_code")
        # An environment is refused only when it has something to RUN or LINK. Most carry nothing
        # but a header list (the ``standard`` library's ``CPU`` is only ``<cstring>``, ``<numeric>``
        # and friends), and those cost the rendering nothing -- CPF supplies the system headers
        # itself. One with initialization code, a state field or a link dependency is a different
        # thing: it needs a handshake or a library that a single self-contained unit does not have.
        for env in self.environments:
            # A vendor library is called through its own headers and linked by the caller
            # (:data:`~dace.cpf_lowering.VENDOR_LIBRARIES`); what its DaCe environment would set up, the unit defines.
            if env.__name__ in cpf_lowering.VENDOR_LIBRARIES:
                continue
            # An environment CPF supplies for itself is not a hole in the rendering: see
            # :data:`~dace.cpf_lowering.DEVICE_PROVIDED_ENVIRONMENTS` for what each one is and what
            # replaces it.
            if cpf_lowering.device() and env.__name__ in cpf_lowering.DEVICE_PROVIDED_ENVIRONMENTS:
                continue
            needs = [
                kind
                for kind, value in (
                    ("initialization code", getattr(env, "init_code", "")),
                    ("finalization code", getattr(env, "finalize_code", "")),
                    ("state fields", getattr(env, "state_fields", ())),
                    ("linked libraries", getattr(env, "cmake_libraries", ())),
                    ("CMake packages", getattr(env, "cmake_packages", ())),
                )
                if value
            ]
            # Libraries alone are a link-line input, not code: CPF hands them to the caller (``Rendering.link``).
            if needs and needs != ["linked libraries"]:
                refused.append(f"the {env.__name__} environment ({', '.join(needs)})")
        if len(self._dispatcher.instrumentation) > 2:
            refused.append("instrumentation")
        if refused:
            raise NotImplementedError(
                "CPF cannot render this SDFG standalone: it needs "
                + "; ".join(refused)
                + ", which runs outside the entry function and has no place to run in a "
                "single self-contained translation unit"
            )
        if cpf_lowering.no_boilerplate() and cpf_lowering.device():
            # What the drain guard did: nothing the entry launched is still running when it returns.
            callsite_stream.write("DACE_GPU_CHECK(gpuDeviceSynchronize());\n", sdfg)
        callsite_stream.write("}", sdfg)

    def generate_external_memory_management(self, sdfg: SDFG, callsite_stream: CodeIOStream):
        """
        If external data descriptors are found in the SDFG (or any nested SDFGs),
        this function will generate exported functions to (1) get the required memory size
        per storage location (``__dace_get_external_memory_size_<STORAGE>``, where ``<STORAGE>``
        can be ``CPU_Heap`` or any other ``dtypes.StorageType``); and (2) set the externally-allocated
        pointer to the generated code's internal state (``__dace_set_external_memory_<STORAGE>``).
        """
        from dace.codegen.targets.cpp import mangle_dace_state_struct_name  # Avoid circular import

        # Collect external arrays
        ext_arrays: dict[dtypes.StorageType, list[tuple[SDFG, str, data.Data]]] = collections.defaultdict(list)
        for subsdfg, aname, arr in sdfg.arrays_recursive():
            if arr.lifetime == dtypes.AllocationLifetime.External and arr.transient is True:
                ext_arrays[arr.storage].append((subsdfg, aname, arr))

        # External lifetime means the CALLER owns the buffer and hands it in through
        # ``__dace_set_external_memory_<storage>`` before the program runs. CPF has no such
        # handshake -- its entry function takes the arglist and nothing else -- so an SDFG that
        # needs one cannot be rendered, and saying so beats emitting a kernel that reads a pointer
        # that was never set.
        if cpf_lowering.standalone():
            if ext_arrays:
                names = sorted(name for arrays in ext_arrays.values() for _, name, _ in arrays)
                raise NotImplementedError(
                    "CPF cannot render this SDFG standalone: "
                    + ", ".join(names)
                    + " have External lifetime, which requires the caller to supply the "
                    "buffer through an init handshake CPF does not emit"
                )
            return

        # Only generate functions as necessary
        if not ext_arrays:
            return

        initparams = sdfg.init_signature(free_symbols=self.free_symbols(sdfg))
        initparams_comma = (", " + initparams) if initparams else ""

        for storage, arrays in ext_arrays.items():
            size = 0
            for subsdfg, aname, arr in arrays:
                size += arr.total_size_in_bytes

            # Size query functions
            callsite_stream.write(
                f"""
DACE_EXPORTED size_t __dace_get_external_memory_size_{storage.name}({mangle_dace_state_struct_name(sdfg)} *__state{initparams_comma})
{{
    return {sym2cpp(size)};
}}
""",
                sdfg,
            )

            # Pointer set functions
            callsite_stream.write(
                f"""
DACE_EXPORTED void __dace_set_external_memory_{storage.name}({mangle_dace_state_struct_name(sdfg)} *__state, char *ptr{initparams_comma})
{{""",
                sdfg,
            )

            offset = 0
            for subsdfg, aname, arr in arrays:
                allocname = f"__state->__{subsdfg.cfg_id}_{aname}"
                callsite_stream.write(f"{allocname} = decltype({allocname})(ptr + {sym2cpp(offset)});", subsdfg)
                offset += arr.total_size_in_bytes

            # Footer
            callsite_stream.write("}", sdfg)

    def structured_control_flow(self, sdfg: SDFG) -> bool:
        """Whether every region of ``sdfg`` is a line graph of unconditional edges (no ``goto`` crosses a state).

        A region with a conditional out-edge is not structured.
        """
        cached = self.structured_cfg.get(sdfg.cfg_id)
        if cached is None:
            cached = next(utils.unstructured_control_flow(sdfg), None) is None
            self.structured_cfg[sdfg.cfg_id] = cached
        return cached

    def state_needs_brace(self, state: SDFGState) -> bool:
        """Whether a non-empty state body needs its own C scope.

        Always true under the legacy generator. Under the readable generator, false when the control flow is
        structured, the state allocates nothing, the state is uninstrumented, and every top-level node is an
        uninstrumented map entry/exit or access node.
        """
        if not readable_cpu():
            return True
        if state.instrument != dtypes.InstrumentationType.No_Instrumentation:
            return True
        if not self.structured_control_flow(state.sdfg) or self.to_allocate.get(state):
            return True
        scope = state.scope_dict()
        for node in state.nodes():
            if scope[node] is not None:
                continue
            if isinstance(node, (nodes.MapEntry, nodes.MapExit)):
                if node.map.instrument != dtypes.InstrumentationType.No_Instrumentation:
                    return True
            elif isinstance(node, nodes.AccessNode):
                if node.instrument != dtypes.DataInstrumentationType.No_Instrumentation:
                    return True
            else:
                return True
        return False

    def generate_state(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        state: SDFGState,
        global_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
        generate_state_footer: bool = True,
    ):
        sid = state.block_id

        # Emit internal transient array allocation
        self.allocate_arrays_in_scope(sdfg, cfg, state, global_stream, callsite_stream)

        callsite_stream.write("\n")

        # Invoke all instrumentation providers
        for instr in self._dispatcher.instrumentation.values():
            if instr is not None:
                instr.on_state_begin(sdfg, cfg, state, callsite_stream, global_stream)

        #####################
        # Create dataflow graph for state's children.

        # DFG to code scheme: Only generate code for nodes whose all
        # dependencies have been executed (topological sort).
        # For different connected components, run them concurrently.

        components = dace.sdfg.concurrent_subgraphs(state)

        if len(components) <= 1:
            self._dispatcher.dispatch_subgraph(
                sdfg, cfg, state, sid, global_stream, callsite_stream, skip_entry_node=False
            )
        else:
            if sdfg.openmp_sections:
                callsite_stream.write("#pragma omp parallel sections\n{")
            for c in components:
                if sdfg.openmp_sections:
                    callsite_stream.write("#pragma omp section\n{")
                self._dispatcher.dispatch_subgraph(
                    sdfg, cfg, c, sid, global_stream, callsite_stream, skip_entry_node=False
                )
                if sdfg.openmp_sections:
                    callsite_stream.write("} // End omp section")
            if sdfg.openmp_sections:
                callsite_stream.write("} // End omp sections")

        #####################
        # Write state footer

        if generate_state_footer:
            # Emit internal transient array deallocation
            self.deallocate_arrays_in_scope(sdfg, state.parent_graph, state, global_stream, callsite_stream)

            # Invoke all instrumentation providers
            for instr in self._dispatcher.instrumentation.values():
                if instr is not None:
                    instr.on_state_end(sdfg, cfg, state, callsite_stream, global_stream)

    def generate_states(self, sdfg: SDFG, global_stream: CodeIOStream, callsite_stream: CodeIOStream) -> set[SDFGState]:
        states_generated = set()

        opbar = progress.OptionalProgressBar(sdfg.num_states(), title=f"Generating code (SDFG {sdfg.cfg_id})")

        # Create closure + function for state dispatcher
        def dispatch_state(state: SDFGState) -> str:
            stream = CodeIOStream()
            self._dispatcher.dispatch_state(state, global_stream, stream)
            opbar.next()
            states_generated.add(state)  # For sanity check
            return stream.getvalue()

        # A region's allocations write their helpers (index and size functions) to file scope, as a state's do
        enclosing, self.region_function_stream = self.region_function_stream, global_stream
        try:
            callsite_stream.write(
                cflow.control_flow_region_to_code(sdfg, dispatch_state, self, dict(sdfg.symbols)), sdfg
            )
        finally:
            self.region_function_stream = enclosing

        opbar.done()

        return states_generated

    def _hoist_persistent_pointers(self, sdfg: SDFG, callsite_stream: CodeIOStream) -> dict[tuple[SDFG, str], str]:
        """
        Declares local constants with the pointers to the persistent and external CPU arrays of the top-level SDFG
        at the beginning of the program function. Their state struct members do not change during a call, but
        compilers reload them after stores they cannot prove unrelated, which they give up on in large functions.

        :param sdfg: The top-level SDFG.
        :param callsite_stream: The stream of the program function.
        :return: The local constant of each array, by SDFG and name.
        """
        from dace.codegen.targets import cpp  # Avoid import loop

        if not config.Config.get_bool("compiler", "cpu", "hoist_persistent_pointers"):
            return {}
        pointers: dict[tuple[SDFG, str], str] = {}
        for name, desc in sdfg.arrays.items():
            if (
                not desc.transient
                or type(desc) is not data.Array
                or not desc.lifetime.outlives_call
                or desc.storage
                not in (dtypes.StorageType.Default, dtypes.StorageType.CPU_Heap, dtypes.StorageType.CPU_Pinned)
            ):
                continue
            member = cpp.ptr(name, desc, sdfg, self)
            if not member.startswith("__state->"):
                continue
            try:
                defined_type, dtype = self._dispatcher.defined_vars.get(member, is_global=True)
            except KeyError:  # Not allocated by the CPU code generator
                continue
            local = "__p" + member[len("__state->") :]
            callsite_stream.write(f"{dtype.as_arg(f'const {local}')} = {member};", sdfg)
            self._dispatcher.defined_vars.add_global(local, defined_type, dtype)
            pointers[(sdfg, name)] = local
        return pointers

    def _get_schedule(self, scope: nodes.EntryNode | SDFGState | SDFG) -> dtypes.ScheduleType:
        TOP_SCHEDULE = dtypes.ScheduleType.Sequential
        if scope is None:
            return TOP_SCHEDULE
        elif isinstance(scope, nodes.EntryNode):
            return scope.schedule
        elif isinstance(scope, (SDFGState, SDFG)):
            sdfg: SDFG = scope if isinstance(scope, SDFG) else scope.parent
            if sdfg.parent_nsdfg_node is None:
                return TOP_SCHEDULE

            # Go one SDFG up
            pstate = sdfg.parent
            pscope = pstate.entry_node(sdfg.parent_nsdfg_node)
            if pscope is not None:
                return self._get_schedule(pscope)
            return self._get_schedule(pstate)
        else:
            raise TypeError

    def _can_allocate(
        self, sdfg: SDFG, state: SDFGState, desc: data.Data, scope: nodes.EntryNode | SDFGState | SDFG
    ) -> bool:
        # Views allocate no memory: they are bound at their access node, whose subset may use scope parameters
        if isinstance(desc, data.View):
            return True

        schedule = self._get_schedule(scope)
        # if not dtypes.can_allocate(desc.storage, schedule):
        #     return False
        if dtypes.can_allocate(desc.storage, schedule):
            return True

        # Check for device-level memory recursively
        node = scope if isinstance(scope, nodes.EntryNode) else None
        cstate = scope if isinstance(scope, SDFGState) else state
        csdfg = scope if isinstance(scope, SDFG) else sdfg

        if desc.storage in dtypes.GPU_STORAGES:
            return sdscope.is_devicelevel_gpu(csdfg, cstate, node)

        return False

    def determine_allocation_lifetime(self, top_sdfg: SDFG):
        """
        Determines where (at which scope/state/SDFG) each data descriptor will be allocated/deallocated.

        :param top_sdfg: The top-level SDFG to determine for.
        """
        # Every read-only analysis codegen needs, resolved once through one pipeline.
        analysis_results = CodegenAnalysisPipeline().apply_pass(top_sdfg, {})
        alloc_scopes = analysis_results[AllocationScopes.__name__]
        instances = analysis_results[AccessInstances.__name__]
        access_instances = instances["access_instances"]
        code_instances = instances["code_instances"]
        shared_transients = instances["shared_transients"]

        # Symbols-and-constants stays here: it is memoized on this code generator, not on the SDFG.
        fsyms = {sdfg.cfg_id: self.symbols_and_constants(sdfg) for sdfg in top_sdfg.all_sdfgs_recursive()}
        # Free is not constant: a size symbol the tree also assigns changes between the hoist point and the use
        reassigned = {sdfg.cfg_id: reassigned_symbols(sdfg) for sdfg in top_sdfg.all_sdfgs_recursive()}
        # Dominator trees per region, shared by every container the region allocates
        dom_cache: dict[ControlFlowRegion, tuple[DominatorTree, DominatorTree, object]] = {}
        # Each walks the SDFG, so they are computed once and not once per container: the position of every state in
        # ``states()``, and the symbols every region assigns
        state_order: dict[SDFG, dict[SDFGState, int]] = {}
        assigned: dict[AbstractControlFlowRegion, set[str]] = {}

        for sdfg, name, desc in top_sdfg.arrays_recursive():
            if isinstance(desc, data.DistributedDescriptor):
                self._dispatcher.defined_vars.add_global(
                    f"__state->{name}", disp.DefinedType.Scalar, desc.state_field_dtype
                )
                self.where_allocated[(sdfg, name)] = top_sdfg
                continue
            # NOTE: The members of structures are allocated with the structure, regardless of their own properties.
            top_transient = desc.transient
            top_storage = desc.storage
            top_lifetime = desc.lifetime
            if top_lifetime.is_region and top_lifetime.levels_up != -1 and not isinstance(desc, data.Array):
                # Only arrays can be declared and allocated at different locations
                warn_adjusted_lifetime(name, desc, "only arrays can be allocated within the regions of an SDFG")
                top_lifetime = dtypes.AllocationLifetime.Region(levels_up=-1)
            if not top_transient:
                continue
            if name in sdfg.constants_prop:
                # Constants do not need to be allocated
                continue

            # NOTE: In the code below we infer where a transient should be
            # declared, allocated, and deallocated. The information is stored
            # in the `to_allocate` dictionary. The key of each entry is the
            # scope where one of the above actions must occur, while the value
            # is a tuple containing the following information:
            # 1. The SDFG object that containts the transient.
            # 2. The State id where the action should (approx.) take place.
            # 3. The Access Node id of the transient in the above State.
            # 4. True if declaration should take place, otherwise False.
            # 5. True if allocation should take place, otherwise False.
            # 6. True if deallocation should take place, otherwise False.

            first_state_instance, first_node_instance = access_instances[sdfg.cfg_id].get(name, [(None, None)])[0]
            last_state_instance, last_node_instance = access_instances[sdfg.cfg_id].get(name, [(None, None)])[-1]

            # Cases
            if top_lifetime.outlives_call:
                # Persistent memory is allocated in initialization code and
                # exists in the library state structure

                # If unused, skip
                if first_node_instance is None:
                    continue

                definition = desc.as_arg(name=f"__{sdfg.cfg_id}_{name}") + ";"

                if top_storage != dtypes.StorageType.CPU_ThreadLocal:  # If thread-local, skip struct entry
                    self.statestruct.append(definition)

                self.to_allocate[top_sdfg].append((sdfg, first_state_instance, first_node_instance, True, True, True))
                self.where_allocated[(sdfg, name)] = top_sdfg
                continue
            elif top_lifetime is dtypes.AllocationLifetime.Global:
                # Global memory is allocated in the beginning of the program
                # exists in the library state structure (to be passed along
                # to the right SDFG)

                # If unused, skip
                if first_node_instance is None:
                    continue

                definition = desc.as_arg(name=f"__{sdfg.cfg_id}_{name}") + ";"
                self.statestruct.append(definition)

                self.to_allocate[top_sdfg].append((sdfg, first_state_instance, first_node_instance, True, True, True))
                self.where_allocated[(sdfg, name)] = top_sdfg
                continue

            # The rest of the cases change the starting scope we attempt to
            # allocate from, since the descriptors may only be allocated higher
            # in the hierarchy (e.g., in the case of GPU global memory inside
            # a kernel).
            alloc_scope: nodes.EntryNode | SDFGState | SDFG = None
            alloc_state: SDFGState = None
            if name in shared_transients[sdfg.cfg_id]:
                # SDFG descriptors are allocated in the beginning of their SDFG
                alloc_scope = sdfg
                if first_state_instance is not None:
                    alloc_state = first_state_instance
                # If unused, skip
                if first_node_instance is None:
                    continue
            elif top_lifetime.is_automatic or top_lifetime.is_scope or top_lifetime.is_region:
                # Scope memory (default) is either allocated in the innermost
                # scope (e.g., Map, Consume) it is used in (i.e., greatest
                # common denominator), or in the SDFG if used in multiple states
                curscope: nodes.EntryNode | SDFGState = None
                curstate: SDFGState = None

                # Does the array appear in inter-state edges or loop / conditional block conditions etc.?
                multistate = name in alloc_scopes["meta_symbols"][sdfg.cfg_id]

                # Code nodes reading the container directly from their code (no
                # AccessNode) count as uses for the scope decision as well.
                code_users = code_instances[sdfg.cfg_id].get(name, [])
                # A state with neither an access node for `name` nor a code user of it contributes
                # nothing below, so skipping it avoids its scope_dict and node walk.
                relevant = alloc_scopes["root_data_states"][sdfg.cfg_id].get(name, frozenset()) | {
                    s for s, user in code_users
                }
                order = state_order.get(sdfg)
                if order is None:
                    order = state_order[sdfg] = {state: index for index, state in enumerate(sdfg.states())}
                for state in sorted((s for s in relevant if s in order), key=order.__getitem__):
                    if multistate:
                        break
                    sdict = state.scope_dict()
                    state_code_users = {n for s, n in code_users if s is state}
                    for node in state.nodes():
                        if node not in state_code_users:
                            if not isinstance(node, nodes.AccessNode):
                                continue
                            if node.root_data != name:
                                continue

                        # If already found in another state, set scope to SDFG
                        if curstate is not None and curstate != state:
                            multistate = True
                            break
                        curstate = state

                        # Current scope (or state object if top-level)
                        scope = sdict[node] or state
                        if curscope is None:
                            curscope = scope
                            continue
                        # States always win
                        if isinstance(scope, SDFGState):
                            curscope = scope
                            continue
                        # Lower/Higher/Disjoint scopes: find common denominator
                        if isinstance(curscope, SDFGState):
                            if scope in curscope.nodes():
                                continue
                        # Scopes that share no scope meet at the top level of the state
                        curscope = sdscope.common_parent_scope(sdict, scope, curscope) or state

                    if multistate:
                        break

                if multistate:
                    alloc_scope = sdfg
                else:
                    alloc_scope = curscope
                    alloc_state = curstate
                    if not top_lifetime.is_automatic and curstate is not None:
                        # The scopes around all accesses, starting with the innermost
                        entries = []
                        while isinstance(curscope, nodes.EntryNode):
                            entries.append(curscope)
                            curscope = curstate.entry_node(curscope)
                        num_levels = len(entries) + 1
                        level = sdscope.allocating_scope_level(entries, desc)
                        requested_level = num_levels - 1
                        if top_lifetime.is_scope:
                            requested_level = sdscope.nesting_level(top_lifetime.levels_up, num_levels)
                            if not -num_levels <= top_lifetime.levels_up < num_levels:
                                warn_adjusted_lifetime(name, desc, f"there are {num_levels} levels")
                        if level != requested_level:
                            warn_adjusted_lifetime(name, desc, f"{top_storage} cannot be allocated outside of a kernel")
                        if level < len(entries):
                            alloc_scope = entries[level]
                        else:
                            alloc_scope = curstate if top_lifetime.is_scope else sdfg
            else:
                raise TypeError(f'Unrecognized allocation lifetime "{desc.lifetime}"')

            if alloc_scope is None:  # No allocation necessary
                continue

            # If descriptor cannot be allocated in this scope, traverse up the
            # scope tree until it is possible
            cursdfg = sdfg
            curstate = alloc_state
            curscope = alloc_scope
            while not self._can_allocate(cursdfg, curstate, desc, curscope):
                if curscope is None:
                    break
                if isinstance(curscope, nodes.EntryNode):
                    # Go one scope up
                    curscope = curstate.entry_node(curscope)
                    if curscope is None:
                        curscope = curstate
                elif isinstance(curscope, (SDFGState, SDFG)):
                    cursdfg: SDFG = curscope if isinstance(curscope, SDFG) else curscope.parent
                    # Go one SDFG up
                    if cursdfg.parent_nsdfg_node is None:
                        curscope = None
                        curstate = None
                        cursdfg = None
                    else:
                        curstate = cursdfg.parent
                        curscope = curstate.entry_node(cursdfg.parent_nsdfg_node)
                        cursdfg = cursdfg.parent_sdfg
                else:
                    raise TypeError

            if curscope is None:
                curscope = top_sdfg
            if curscope is not alloc_scope and not top_lifetime.is_automatic:
                warn_adjusted_lifetime(name, desc, f"{top_storage} memory cannot be allocated there")

            # Allocating in every iteration of a loop loses the values that the loop carries. Thus, by default, allocate
            # just before the outermost loop in which the size stays the same. This is also correct if the loop carries no
            # values, as the contents of a new allocation are undefined. Containers with defined contents (zeroed memory,
            # streams) are allocated where they are used.
            in_innermost_region = False
            is_automatic = top_lifetime.is_automatic or (top_lifetime.is_scope and alloc_scope is sdfg)
            if top_lifetime.is_scope and alloc_scope is sdfg:
                warn_adjusted_lifetime(name, desc, "it is used in several states")
            is_zeroed = any(node.setzero for _, node in access_instances[sdfg.cfg_id].get(name, []))
            if (
                ((is_automatic and not is_zeroed) or top_lifetime.is_region)
                and isinstance(desc, (data.Array, data.Scalar))
                and not isinstance(desc, (data.View, data.Reference))
                and first_state_instance is not None
                and cursdfg is sdfg
                and not isinstance(curscope, nodes.EntryNode)
                and self._can_allocate(sdfg, first_state_instance, desc, sdfg)
            ):
                # A size symbol the SDFG also assigns changes, although it is one of its arguments
                changing_sizes = {str(s) for s in desc.free_symbols} - (
                    set(fsyms[sdfg.cfg_id]) - reassigned[sdfg.cfg_id]
                )
                if register_of_literal_size(desc):
                    changing_sizes = set()
                states = dtypes.deduplicate([state for state, _ in access_instances[sdfg.cfg_id][name]])
                block = None
                if is_automatic:
                    if not changing_sizes:
                        if any(in_cycle(state) for state in states):
                            curscope = sdfg
                    else:
                        loops = [
                            b
                            for b in blocks_with_constant_size(states, changing_sizes, assigned)
                            if isinstance(b, LoopRegion)
                        ]
                        if loops:
                            block = loops[-1]
                        elif in_unstructured_loop(states, changing_sizes, assigned):
                            warnings.warn(
                                f'Container "{name}" is allocated in every iteration of a loop that has no loop region, '
                                "as its size is only known after the SDFG starts. Values do not carry over between "
                                "iterations."
                            )
                else:
                    around = cfg_analysis.blocks_around(states)
                    level = sdscope.nesting_level(top_lifetime.levels_up, len(around) + 1)
                    if not -len(around) - 1 <= top_lifetime.levels_up <= len(around):
                        warn_adjusted_lifetime(name, desc, f"there are {len(around) + 1} levels")
                    can_allocate_separately = desc.storage in (
                        dtypes.StorageType.CPU_Heap,
                        dtypes.StorageType.CPU_Pinned,
                        dtypes.StorageType.GPU_Global,
                    )
                    if level < len(around) and not changing_sizes and not can_allocate_separately:
                        # The allocation is the declaration of a variable, which has to be visible to all uses
                        if level == 0 and len(states) == 1:
                            curscope = states[0]
                        else:
                            warn_adjusted_lifetime(name, desc, f"{top_storage} is allocated once per function")
                    elif level < len(around) or changing_sizes:
                        # Allocating in a region is the same as allocating just before the next inner region. If control
                        # flow leaves the region from there, the allocation has to be further out to be freed.
                        candidates = blocks_with_constant_size(states, changing_sizes, assigned)
                        if level > len(candidates):
                            level = len(candidates)
                            symbols = ", ".join(sorted(changing_sizes))
                            warn_adjusted_lifetime(name, desc, f"its size changes in the region (symbols: {symbols})")
                        requested_level = level
                        while 0 < level < len(candidates) and leaves_parent_region(candidates[level - 1]):
                            level += 1
                        if level != requested_level:
                            warn_adjusted_lifetime(name, desc, "break or continue would skip its deallocation")
                        block = candidates[level - 1] if level > 0 else None
                        in_innermost_region = level == 0

                if block is not None:
                    self.to_allocate[sdfg].append((sdfg, None, nodes.AccessNode(name), True, False, False))
                    self.to_allocate[block].append(
                        (sdfg, first_state_instance, first_node_instance, False, True, False)
                    )
                    self.to_allocate[block].append((sdfg, last_state_instance, last_node_instance, False, False, True))
                    self.where_allocated[(sdfg, name)] = sdfg
                    continue

            # Check if Array/View is dependent on non-free SDFG symbols
            # NOTE: Tuple is (SDFG, State, Node, declare, allocate, deallocate)
            fsymbols = fsyms[sdfg.cfg_id]
            if not isinstance(curscope, nodes.EntryNode) and (
                in_innermost_region
                or (
                    not register_of_literal_size(desc)
                    and utils.is_nonfree_sym_dependent(first_node_instance, desc, first_state_instance, fsymbols)
                )
            ):
                # Allocate in first State, deallocate in last State
                if first_state_instance != last_state_instance:
                    instances: list[tuple[SDFGState, nodes.AccessNode]] = access_instances[sdfg.cfg_id][name]

                    # A view gets "allocated" everywhere it appears
                    if isinstance(desc, data.View):
                        for s, n in instances:
                            self.to_allocate[s].append((sdfg, s, n, False, True, False))
                            self.to_allocate[s].append((sdfg, s, n, False, False, True))
                        self.where_allocated[(sdfg, name)] = cursdfg
                        continue

                    access_states = {state for state, _ in instances}
                    first_block, last_block = paired_allocation_blocks(
                        [state for state, _ in instances], dom_cache=dom_cache
                    )
                    alloc_state = first_block if isinstance(first_block, SDFGState) else first_state_instance
                    alloc_block = allocation_block(first_block, desc, access_states)
                    sized_blocks, resized_blocks = late_allocation_block(
                        alloc_block, last_block, name, desc, access_states
                    )
                    if (
                        len(sized_blocks) == 1
                        and sized_blocks[0] is alloc_block
                        and getattr(desc.storage, "force", False)
                        and scope_allocation_repeats_per_iteration(alloc_block)
                        and straight_line(alloc_block.parent_graph)
                    ):
                        # A forced register a loop iteration allocates is a VLA declared in the code block that holds
                        # every access, ahead of the block that allocates it: it dies with the iteration.
                        self.allocated_ahead[alloc_block].append(
                            (sdfg, alloc_state, first_node_instance, True, True, False)
                        )
                        self.where_allocated[(sdfg, name)] = cursdfg
                        continue
                    if first_block is first_state_instance and not in_innermost_region:
                        self.to_allocate[curscope].append(
                            (sdfg, first_state_instance, first_node_instance, True, False, False)
                        )
                    else:
                        # Declare in SDFG scope
                        # NOTE: Even if we declare the data at a common dominator, we keep the first and last node
                        # instances. This is especially needed for Views which require both the SDFGState and the
                        # AccessNode.
                        self.to_allocate[curscope].append((sdfg, None, nodes.AccessNode(name), True, False, False))
                    # Over the blocks that allocate it: one, or one per arm of a conditional that sizes it
                    for curscope in sized_blocks:
                        if getattr(desc.storage, "force", False) and not scope_allocation_repeats_per_iteration(
                            curscope
                        ):
                            self.frame_allocated.add((sdfg, name))
                        self.to_allocate[curscope].append((sdfg, alloc_state, first_node_instance, False, True, False))
                    # Over the blocks that resize it: each frees the buffer it holds before allocating anew
                    for curscope in resized_blocks:
                        self.to_reallocate[curscope].append((sdfg, alloc_state, first_node_instance))
                    curscope = last_block
                    # A control flow region has no state to dispatch the deallocation through
                    dealloc_state = curscope if isinstance(curscope, SDFGState) else instances[-1][0]
                    self.to_allocate[curscope].append((sdfg, dealloc_state, last_node_instance, False, False, True))
                else:
                    curscope = first_state_instance
                    self.to_allocate[curscope].append(
                        (sdfg, first_state_instance, first_node_instance, True, True, True)
                    )
            else:
                self.to_allocate[curscope].append((sdfg, first_state_instance, first_node_instance, True, True, True))
            if isinstance(curscope, SDFG):
                self.where_allocated[(sdfg, name)] = curscope
            else:
                self.where_allocated[(sdfg, name)] = cursdfg

    def order_views_after_their_sources(self, entries: list[tuple[Any, ...]]) -> list[int]:
        """Order allocations so a view is bound only once the container it points into exists.

        ``to_allocate`` is filled in descriptor order, which says nothing about who views whom. A
        view emitted first takes the address of a pointer that is still null, or still holds the
        previous iteration's freed buffer -- the read through it is then wild.
        """
        allocated_at: dict[str, int] = {}
        for index, (_, _, node, _, allocate, _) in enumerate(entries):
            # A scope entry also lands here, and it names no data.
            if allocate and isinstance(node, nodes.AccessNode) and node.data not in allocated_at:
                allocated_at[node.data] = index

        def source_of(index: int) -> int | None:
            tsdfg, state, node, _, allocate, _ = entries[index]
            if not allocate or state is None or not isinstance(node, nodes.AccessNode):
                return None
            if not isinstance(node.desc(tsdfg), data.View):
                return None
            # A view bound through a scope resolves to the scope node, which names no data.
            viewed = utils.get_view_node(state, node)
            if not isinstance(viewed, nodes.AccessNode) or viewed.data == node.data:
                return None
            source = allocated_at.get(viewed.data)
            return None if source == index else source

        # Depth in the view chain, so a stable sort leaves every unrelated allocation where it was.
        depth: dict[int, int] = {}
        for start in range(len(entries)):
            chain: list[int] = []
            index: int | None = start
            while index is not None and index not in depth and index not in chain:
                chain.append(index)
                index = source_of(index)
            base = 0 if index is None or index in chain else depth[index]
            for offset, member in enumerate(reversed(chain)):
                depth[member] = base + offset + 1
        return sorted(range(len(entries)), key=lambda index: depth[index])

    def allocate_arrays_in_scope(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        scope: nodes.EntryNode | ControlFlowBlock | SDFG,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        if len(self.to_allocate[scope]) == 0:
            return
        for instr in self._dispatcher.instrumentation.values():
            if instr is not None:
                instr.on_allocation_begin(sdfg, scope, callsite_stream)
        """ Dispatches allocation of all arrays in the given scope. """
        # A resize frees the buffer of the old size first; the pointer stays declared for the new one
        for tsdfg, state, node in self.to_reallocate.get(scope, []):
            declared = self._dispatcher.declared_arrays.snapshot()
            self._dispatcher.dispatch_deallocate(
                tsdfg,
                state.parent_graph,
                state,
                state.block_id,
                node,
                node.desc(tsdfg),
                function_stream,
                callsite_stream,
            )
            self._dispatcher.declared_arrays.restore(declared)
        entries = self.to_allocate[scope]
        for index in self.order_views_after_their_sources(entries):
            tsdfg, state, node, declare, allocate, _ = entries[index]
            if state is not None:
                state_id = state.block_id
            else:
                state_id = -1

            desc = node.desc(tsdfg)

            self._dispatcher.dispatch_allocate(
                tsdfg,
                cfg if state is None else state.parent_graph,
                state,
                state_id,
                node,
                desc,
                function_stream,
                callsite_stream,
                declare,
                allocate,
            )
            # Inside a map scope no assignment runs, and its threads would share the capacity
            if allocate and isinstance(node, nodes.AccessNode) and not isinstance(scope, nodes.EntryNode):
                callsite_stream.write(self.growth.allocated(tsdfg, node.data), tsdfg)
        for instr in self._dispatcher.instrumentation.values():
            if instr is not None:
                instr.on_allocation_end(sdfg, scope, callsite_stream)

    def deallocate_arrays_in_scope(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        scope: nodes.EntryNode | ControlFlowBlock | SDFG,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):
        if len(self.to_allocate[scope]) == 0:
            return
        for instr in self._dispatcher.instrumentation.values():
            if instr is not None:
                instr.on_deallocation_begin(sdfg, scope, callsite_stream)
        """ Dispatches deallocation of all arrays in the given scope. """
        for tsdfg, state, node, _, _, deallocate in self.to_allocate[scope]:
            if not deallocate:
                continue
            if state is not None:
                state_id = state.block_id
            else:
                state_id = -1

            desc = node.desc(tsdfg)

            if isinstance(node, nodes.AccessNode):
                callsite_stream.write(self.growth.freed(tsdfg, node.data), tsdfg)
            self._dispatcher.dispatch_deallocate(
                tsdfg, state.parent_graph, state, state_id, node, desc, function_stream, callsite_stream
            )
        for instr in self._dispatcher.instrumentation.values():
            if instr is not None:
                instr.on_deallocation_end(sdfg, scope, callsite_stream)

    def generate_code(
        self, sdfg: SDFG, schedule: dtypes.ScheduleType | None, cfg_id: str = ""
    ) -> tuple[str, str, set[TargetCodeGenerator], set[str]]:
        """
        Generate frame code for a given SDFG, calling registered targets'
        code generation callbacks for them to generate their own code.

        :param sdfg: The SDFG to generate code for.
        :param schedule: The schedule the SDFG is currently located, or
                         None if the SDFG is top-level.
        :param cfg_id: An optional string id given to the SDFG label
        :return: A tuple of the generated global frame code, local frame
                 code, and a set of targets that have been used in the
                 generation of this SDFG.
        """
        if len(cfg_id) == 0 and sdfg.cfg_id != 0:
            cfg_id = "_%d" % sdfg.cfg_id

        global_stream = CodeIOStream()
        callsite_stream = CodeIOStream()

        is_top_level = sdfg.parent is None

        # Analyze allocation lifetime of SDFG and all nested SDFGs
        if is_top_level:
            self.determine_allocation_lifetime(sdfg)
            # Arrays allocated anew ahead of their use: resized ones, and VLAs a loop iteration declares
            sized_anew = {
                (tsdfg.cfg_id, node.data) for entries in self.to_reallocate.values() for tsdfg, _, node in entries
            } | {
                (tsdfg.cfg_id, node.data) for entries in self.allocated_ahead.values() for tsdfg, _, node, *_ in entries
            }
            lifetimes: dict[tuple[int, str], Lifetime] = collections.defaultdict(lambda: Lifetime([], []))
            for scope, entries in self.to_allocate.items():
                if isinstance(scope, nodes.EntryNode):  # No assignment runs inside a map scope
                    continue
                for tsdfg, _, node, _, allocate, deallocate in entries:
                    if allocate:
                        lifetimes[(tsdfg.cfg_id, node.data)].allocated.append(scope)
                    if deallocate:
                        lifetimes[(tsdfg.cfg_id, node.data)].freed.append(scope)
            self.growth = GrowthChecks(sdfg, sized_anew, dict(lifetimes))
            self.statestruct.extend(self.growth.members())

        # Generate code
        ###########################

        # Keep track of allocated variables
        allocated = set()

        # Add symbol mappings to allocated variables
        if sdfg.parent_nsdfg_node is not None:
            allocated |= sdfg.parent_nsdfg_node.symbol_mapping.keys()

        # Invoke all instrumentation providers
        for instr in self._dispatcher.instrumentation.values():
            if instr is not None:
                instr.on_sdfg_begin(sdfg, callsite_stream, global_stream, self)

        # ORDER IS THE POINT: a per-thread buffer's size names this symbol and allocations are
        # emitted at program entry, ahead of every state, so nothing the graph runs can define it in
        # time. Only the top level declares it -- nested SDFGs inline into this same function.
        # One walk answers both the thread-count check and the argument list below.
        top_used_symbols = sdfg.used_symbols(all_symbols=False) if is_top_level else None
        if is_top_level and num_threads_is_used(sdfg, top_used_symbols):
            global_stream.write(NUM_THREADS_INCLUDE, sdfg)
            callsite_stream.write(
                NUM_THREADS_DECL.format(
                    ctype=supply_num_threads.symbol_dtype(sdfg).ctype, name=symbolic.NUM_THREADS_SYMBOL
                ),
                sdfg,
            )

        # A CPF entry with a workspace refuses one too small for its layout before any array points into it. A device
        # entry checks above its prologue instead, whose state allocations take their slots first.
        workspace_check = cpf_lowering.workspace_check() if is_top_level and not cpf_lowering.device() else ""
        if workspace_check:
            callsite_stream.write(workspace_check, sdfg)
        # Allocate outer-level transients
        callsite_stream.write(self.growth.locals(sdfg), sdfg)
        self.allocate_arrays_in_scope(sdfg, sdfg, sdfg, global_stream, callsite_stream)

        outside_symbols = sdfg.arglist(free_symbols=top_used_symbols) if is_top_level else set()

        # Define constants as top-level-allocated. A constexpr array is registered with its const pointer ctype.
        for cname, (ctype, _) in sdfg.constants_prop.items():
            if isinstance(ctype, data.Array):
                self.dispatcher.defined_vars.add(
                    cname, disp.DefinedType.Pointer, dtypes.pointer(ctype.dtype), read_only=True
                )
            else:
                self.dispatcher.defined_vars.add(cname, disp.DefinedType.Scalar, ctype.dtype, read_only=True)

        # Allocate inter-state variables
        global_symbols = dict(sdfg.symbols)
        global_symbols.update({aname: arr.dtype for aname, arr in sdfg.arrays.items()})
        interstate_symbols = {}
        for cfr in sdfg.all_control_flow_regions():
            if isinstance(cfr, LoopRegion) and cfr.loop_variable and cfr.init_statement is not None:
                # All loops with this iterator share one C++ variable
                iterator = cfr.loop_variable
                own = cfr.new_symbols(global_symbols).get(iterator, global_symbols.get(iterator))
                widest = shared_iterator_type(own, interstate_symbols.get(iterator, own))
                interstate_symbols[iterator] = global_symbols[iterator] = widest
                # Further loop-carried symbols defined by the init statement (e.g. address cursors)
                for name, rhs in loop_analysis.get_assignments(cfr.init_statement).items():
                    if name == cfr.loop_variable or name in interstate_symbols:
                        continue
                    if name in global_symbols:
                        interstate_symbols[name] = global_symbols[name]
                    else:
                        interstate_symbols[name] = infer_expr_type(rhs, global_symbols)
                        global_symbols[name] = interstate_symbols[name]

            for e in cfr.dfs_edges(cfr.start_block):
                symbols = e.data.new_symbols(sdfg, global_symbols)
                # Inferred symbols only take precedence if global symbol not defined or None
                symbols = {
                    k: v if (k not in global_symbols or global_symbols[k] is None) else global_symbols[k]
                    for k, v in symbols.items()
                }
                interstate_symbols.update(symbols)
                global_symbols.update(symbols)

        try:
            edge_codegen = self.dispatcher.get_scope_dispatcher(schedule)
        except KeyError:
            edge_codegen = self.dispatcher.get_generic_node_dispatcher()

        for isvarName, isvarType in interstate_symbols.items():
            if isvarType is None:
                raise TypeError(f"Type inference failed for symbol {isvarName}")

            # NOTE: NestedSDFGs frequently contain tautologies in their symbol mapping, e.g., `'i': i`. Do not
            # redefine the symbols in such cases.
            # Additionally, do not redefine a symbol with its type if it was already defined
            # as part of the function's arguments
            if not is_top_level and isvarName in sdfg.parent_nsdfg_node.symbol_mapping:
                continue
            if isvarName not in outside_symbols:
                edge_codegen.emit_interstate_variable_declaration(isvarName, isvarType, callsite_stream, sdfg)
            # If the variable is passed as an input argument to the SDFG, do not need to declare it

        callsite_stream.write("\n", sdfg)

        #######################################################################
        # Generate actual program body

        if is_top_level:
            self.function_pointers = self._hoist_persistent_pointers(sdfg, callsite_stream)
        # Printed expressions type each symbol by this SDFG's declaration, not by the object found in the expression. A
        # complex interstate scalar is no symbol (symbols are real), so it is left out.
        symbol_types = {
            k: v for k, v in global_symbols.items() if v is not None and v not in (dtypes.complex64, dtypes.complex128)
        }
        with symbolic.printing_symbol_types(symbol_types):
            states_generated = self.generate_states(sdfg, global_stream, callsite_stream)
        if is_top_level:
            # Code generated from here on (e.g., deallocation in the exit function) uses the state struct
            self.function_pointers = {}

        #######################################################################

        # Sanity check
        if len(states_generated) != sdfg.num_states():
            raise RuntimeError(
                f"Not all states were generated in SDFG {sdfg.label}!\n  Generated: {[s.label for s in states_generated]}\n  Missing: {[s.label for s in (set(sdfg.states()) - states_generated)]}"
            )

        # Deallocate transients
        self.deallocate_arrays_in_scope(sdfg, sdfg, sdfg, global_stream, callsite_stream)

        # Now that we have all the information about dependencies, generate
        # header and footer
        if is_top_level:
            header_stream = CodeIOStream()
            header_global_stream = CodeIOStream()
            footer_stream = CodeIOStream()
            footer_global_stream = CodeIOStream()

            # Get all environments used in the generated code, including
            # dependent environments
            from dace.codegen.targets.cpp import mangle_dace_state_struct_name

            self.environments = dace.library.get_environments_and_dependencies(self._dispatcher.used_environments)

            self.generate_header(sdfg, header_global_stream, header_stream)
            if not cpf_lowering.standalone():
                # CPF places the tile functions in its preamble with the rest of its inline definitions.
                header_global_stream.write(
                    tile_functions.definitions_in(global_stream.getvalue() + callsite_stream.getvalue()), sdfg
                )

            # Open program function
            params = sdfg.signature(arglist=self.arglist)
            if cpf_lowering.standalone():
                # CPF's entry point IS the program: no state pointer, no ``__program_`` wrapper to
                # forward through, and C linkage so a ctypes / dlopen caller finds it under the
                # SDFG's own name. The argument list is unchanged, so the signature stays the one
                # ``sdfg.arglist()`` describes -- which is what the test harness builds its ctypes
                # argument types from.
                # ``extern "C"`` is a C++ construct and the C dialect's ABI is already C's.
                linkage = "" if cpf_lowering.standalone_c() else 'extern "C" '
                function_signature = f"{linkage}void {sdfg.name}({params})\n{{"
                if cpf_lowering.device():
                    # The device handshake the ordinary build puts in __dace_init / __dace_exit,
                    # which a single entry point has nowhere to put but here. The generated body
                    # then reads ``__state->gpu_context->streams`` exactly as it always did, so
                    # nothing downstream of this line knows the state is a local.
                    function_signature += "\n" + cpf_lowering.workspace_check()
                    function_signature += cpf_lowering.device_entry_prologue(
                        mangle_dace_state_struct_name(sdfg),
                        self._initcode.getvalue(),
                        self._exitcode.getvalue(),
                        has_state=bool(self.statestruct),
                        has_context=any(field.endswith(" *gpu_context;") for field in self.statestruct),
                    )
            else:
                if params:
                    params = ", " + params
                function_signature = (
                    f"void __program_{sdfg.name}_internal({mangle_dace_state_struct_name(sdfg)}*__state{params})\n{{"
                )

            self.generate_footer(sdfg, footer_global_stream, footer_stream)
            self.generate_external_memory_management(sdfg, footer_stream)

            header_global_stream.write(global_stream.getvalue())
            header_global_stream.write(footer_global_stream.getvalue())
            generated_header = header_global_stream.getvalue()

            all_code = CodeIOStream()
            all_code.write(function_signature)
            all_code.write(header_stream.getvalue())
            all_code.write(callsite_stream.getvalue())
            all_code.write(footer_stream.getvalue())
            generated_code = all_code.getvalue()
            if cpf_lowering.no_boilerplate() and cpf_lowering.device() and not self.statestruct:
                # A host nested function was given the state pointer before the struct was known to stay empty;
                # without boilerplate an empty struct is not emitted, so neither is that parameter or its argument.
                generated_header, generated_code = (
                    drop_state_parameter(text, mangle_dace_state_struct_name(sdfg))
                    for text in (generated_header, generated_code)
                )
        else:
            generated_header = global_stream.getvalue()
            generated_code = callsite_stream.getvalue()

        # Clean up generated code
        # NOTE: The lines are collected in a list and joined once, since repeatedly appending to (and truncating) one
        # string copies the code generated so far for every line.
        goto_ctr = collections.Counter(re.findall(r"goto (.*?);", generated_code))
        empty_statement = re.compile(r"^\s*;\s*")
        label_line = re.compile(r"^\s*([a-zA-Z_][a-zA-Z_0-9]*):\s*[;]?\s*////.*$")
        clean_lines = []
        last_line = ""
        for line in generated_code.split("\n"):
            # Empty line
            if not line.strip():
                continue
            # Empty line with semicolon
            if empty_statement.match(line):
                continue
            # Label that might be unused
            label = label_line.findall(line)
            if len(label) > 0:
                if label[0] not in goto_ctr:
                    last_line = ""
                    continue
                if f"goto {label[0]};" in last_line and goto_ctr[label[0]] == 1:  # goto followed by label
                    # ``last_line`` is non-empty only if it is the last line kept
                    clean_lines.pop()
                    last_line = ""
                    continue
            clean_lines.append(line)
            last_line = line
        clean_code = "".join(line + "\n" for line in clean_lines)

        # Return the generated global and local code strings
        return (generated_header, clean_code, self._dispatcher.used_targets, self._dispatcher.used_environments)


def drop_state_parameter(code: str, state_struct: str) -> str:
    """``code`` without the state pointer its nested functions take (``<struct> *__state``) and pass (``__state``).

    :param code: generated code whose state struct is not emitted.
    :param state_struct: the mangled state struct name.
    :returns: the code with every such parameter and argument removed.
    """
    code = re.sub(rf"\b{re.escape(state_struct)} \*__state(, |(?=\)))", "", code)
    return re.sub(r"(?<=\()__state(, |(?=\)))", "", code)


def scope_allocation_repeats_per_iteration(state: SDFGState) -> bool:
    """Whether a scope allocation placed at ``state`` re-runs on every iteration of an enclosing loop.

    Ascends exactly as the dominator walk does: a block that is its region's entry is dominated by
    whatever dominates the region, so the region collapses to a single node in its parent and the walk
    continues. Reaching a :class:`LoopRegion` on that path means the allocation sits in a loop body.
    """
    block: ControlFlowBlock = state
    region = block.parent_graph
    while region is not None and not isinstance(region, SDFG):
        if isinstance(region, LoopRegion):
            return True
        block, region = region, region.parent_graph
    return False


def straight_line(region: ControlFlowRegion) -> bool:
    """Whether ``region``'s blocks run as one sequence with no edge that jumps (a conditional edge or a branch is a
    ``goto``), so a VLA declared ahead of one of them is in scope until the region ends and no jump crosses it."""
    return (
        not isinstance(region, UnstructuredControlFlow)
        and all(region.out_degree(block) <= 1 for block in region.nodes())
        and all(edge.data.is_unconditional() for edge in region.edges())
    )


def register_of_literal_size(desc: data.Data) -> bool:
    """Whether ``desc`` is a register array whose allocation names no symbol, whatever its shape names. Its declaration
    is its allocation: made later, in the block of a state, it would hide the pointer declared for the others."""
    return (
        isinstance(desc, data.Array)
        and not isinstance(desc, (data.View, data.Reference))
        and desc.storage == dtypes.StorageType.Register
        and not symbolic.issymbolic(desc.total_size)
    )


def allocation_block(state: SDFGState, desc: data.Data, access_states: set[SDFGState]) -> ControlFlowBlock:
    """
    The block whose entry allocates ``desc``, given the state that dominates its accesses. Allocating there would read
    a symbol ``desc`` is sized by before it is assigned when the assignment comes later on the only path to the
    accesses: on the edge leaving a block, or on an edge inside a control flow region the path passes through. The
    allocation then moves past each such block, to the first block after the last assignment; a control flow region
    allocates on entry.

    :param state: The state that dominates the accesses of ``desc``.
    :param desc: The descriptor to allocate.
    :param access_states: The states that access ``desc`` or read it on an adjacent edge.
    """
    sizes = {str(sym) for sym in desc.free_symbols}

    def accesses(block: ControlFlowBlock) -> bool:
        if isinstance(block, SDFGState):
            return block in access_states
        return any(inner in access_states for inner in block.states())

    def assigns_inside(block: ControlFlowBlock) -> bool:
        return isinstance(block, AbstractControlFlowRegion) and any(
            edge.data.assignments.keys() & sizes for edge in block.all_interstate_edges()
        )

    block = state
    while not accesses(block):
        out_edges = block.parent_graph.out_edges(block)
        if len(out_edges) != 1:
            break
        successor = out_edges[0].dst
        if not (
            out_edges[0].data.assignments.keys() & sizes
            or assigns_inside(block)
            or (assigns_inside(successor) and not accesses(successor))
        ):
            break
        block = successor
    return block


def late_allocation_block(
    alloc_block: ControlFlowBlock,
    last_block: ControlFlowBlock,
    name: str,
    desc: data.Data,
    access_states: set[SDFGState],
) -> tuple[list[ControlFlowBlock], list[ControlFlowBlock]]:
    """
    The blocks whose entry allocates ``desc`` when a symbol it is sized by is assigned between ``alloc_block`` and
    ``last_block``, inside a branch or a loop (QE's ``qgm``: one conditional sizes and fills it, a later one reads
    it). Its declaration stays at ``alloc_block``, where the size is not yet assigned; the allocation follows the
    assignment. Without such an assignment, the block is ``alloc_block``. When every arm of one conditional sizes it
    (Fortran's ``allocate`` with an arm's own extents in each arm), each arm allocates: one of them runs per path.

    :param alloc_block: The block :func:`allocation_block` picked.
    :param last_block: The block whose exit frees ``desc``.
    :param name: The name of ``desc``.
    :param desc: The descriptor to allocate.
    :param access_states: The states that access ``desc`` or read it on an adjacent edge.
    A size assigned after an access keeps ``alloc_block``, as before this placement existed. A size changed between
    two uses reallocates at each assignment, when every read after it follows a write after it (Fortran's
    ``DEALLOCATE`` and ``ALLOCATE`` at a new size, QE ``vexxace_gamma``'s ``rmexx_d``).
    :returns: The blocks that allocate ``desc``, and those of them that free the buffer of the old size first.

    :raises NotImplementedError: When the size is assigned at more than one place or in a loop the free does not run
                                 in, or changes while a value of ``desc`` lives across it.
    """
    sizes = {str(sym) for sym in desc.free_symbols}
    region = alloc_block.parent_graph
    while not any(last_block is block for block in region.nodes()):
        if isinstance(last_block, SDFG):
            return [alloc_block], []
        last_block = last_block.parent_graph

    def accesses(graph: ControlFlowBlock) -> bool:
        return (
            graph in access_states if isinstance(graph, SDFGState) else any(s in access_states for s in graph.states())
        )

    span = loop_analysis.reachable(alloc_block, region.successors) & loop_analysis.reachable(
        last_block, region.predecessors
    )
    edges = [e for e in region.edges() if e.src in span and e.dst in span]
    edges += [e for b in span if isinstance(b, AbstractControlFlowRegion) for e in b.all_interstate_edges()]

    def sized_after(edge) -> ControlFlowBlock:
        """The first block after ``edge`` that runs once its assignment is final, lifted out of regions that do not
        access ``desc`` (a loop summing the size)."""
        graph, block = edge.src.parent_graph, edge.dst
        while graph is not region and not accesses(graph):
            outer = graph.parent_graph
            if isinstance(outer, ConditionalBlock):
                graph, outer = outer, outer.parent_graph
            out_edges = outer.out_edges(graph)
            if len(out_edges) != 1:
                raise NotImplementedError(f"No single block follows {graph} to allocate {desc} after its size")
            graph, block = outer, out_edges[0].dst
        return allocation_block(block, desc, access_states)

    sizing_edges = [e for e in edges if e.data.assignments.keys() & sizes]
    blocks = list({id(block): block for block in map(sized_after, sizing_edges)}.values())
    if not blocks:
        return [alloc_block], []
    # The size is final at the block every other assignment runs before (QE's nij: set to 0, then summed in a loop)
    last = [b for b in blocks if all(o is b or loop_analysis.precedes(o, b) for o in blocks)]
    if len(last) != 1:
        # Or at the last assignment in each arm of one conditional that sizes it on every path (QE h_psi's tg_v)
        last = [b for b in blocks if not any(o is not b and loop_analysis.precedes(b, o) for o in blocks)]
        if not one_per_arm(last):
            raise NotImplementedError(f"{desc} is sized at {len(blocks)} places: it would need a reallocation")
    refuse_loops(last, region, desc)
    # Accessed before the assignment: the earlier accesses use the size in force at the dominating block, as before;
    # accessed on both sides of a size that changes in between needs a reallocation, however many places assign it (a
    # buffer sized N + 2, read, then filled to N + 3 overflowed when the first size lay before the span)
    if any(loop_analysis.precedes(state, block) for state in access_states for block in last):
        # An in-edge read runs before that edge's assignments and is recorded on its source state too (tmp1 in N = tmp1[0])
        later = [state for state in access_states if uses_in_state_or_after(state, name)]
        if not any(after(block, state) for state in later for block in last):
            return [alloc_block], []
        # Each assignment frees and allocates anew: no value may cross it, nor may a register be resized
        refuse_loops(blocks, region, desc)
        if getattr(desc.storage, "force", False) or not all(
            written_before_read(block, name, [state for state in later if after(block, state)]) for block in blocks
        ):
            raise NotImplementedError(f"{desc} is sized at {len(blocks)} places: it would need a reallocation")
        return [alloc_block, *blocks], blocks
    return last, []


def refuse_loops(blocks: list[ControlFlowBlock], region: ControlFlowRegion, desc: data.Data) -> None:
    """Refuse a block of ``blocks`` that sits in a loop inside ``region``, where the free does not run."""
    for block in blocks:
        outer = block.parent_graph
        while outer is not region:
            if isinstance(outer, LoopRegion):
                raise NotImplementedError(f"{desc} is sized in {outer}, which reallocates it per iteration")
            outer = outer.parent_graph


def after(block: ControlFlowBlock, state: SDFGState) -> bool:
    """Whether ``state`` is ``block``, lies in it, or runs after it on some path."""
    return block is state or loop_analysis.precedes(block, state) or loop_analysis.contains(block, state)


def written_before_read(block: ControlFlowBlock, name: str, states: list[SDFGState]) -> bool:
    """Whether each of ``states`` that reads ``name`` follows another of them that writes it, as
    :meth:`~dace.transformation.passes.canonicalize.split_local_transients.SplitLocalTransients.sequential_blocks` asks of a
    split: the buffer ``block`` allocates anew carries no value from before. A read on a path that skips every write
    reads undefined values, as Fortran's does after ``ALLOCATE`` (QE matcalc's ``rmexx`` when ``calbec`` is skipped)."""
    writes = [s for s in states if any(n.data == name and surely_written_subsets(s, n) for n in s.data_nodes())]
    reads = [
        s
        for s in states
        if any(n.data == name and s.out_degree(n) > 0 for n in s.data_nodes())
        or any(name in n.free_symbols for n in s.nodes() if not isinstance(n, nodes.AccessNode))
        or any(name in e.data.used_arrays(s.sdfg.arrays) for e in s.parent_graph.out_edges(s))
    ]
    return all(any(w is not r and loop_analysis.precedes(w, r) for w in writes) for r in reads)


def uses_in_state_or_after(state: SDFGState, name: str) -> bool:
    """Whether ``state`` uses container ``name`` in its own graph or on an out-edge, not only on an in-edge."""
    if any(node.data == name for node in state.data_nodes()):
        return True
    if any(name in node.free_symbols for node in state.nodes() if not isinstance(node, nodes.AccessNode)):
        return True
    arrays = state.sdfg.arrays
    return any(name in edge.data.used_arrays(arrays) for edge in state.parent_graph.out_edges(state))


def one_per_arm(blocks: list[ControlFlowBlock]) -> bool:
    """Whether ``blocks`` lie one in each arm of one conditional that has an else, so exactly one of them runs on every
    path through it."""
    if len(blocks) < 2:
        return False
    # The conditional holding the first block, climbing out until one holds every block
    owner = blocks[0].parent_graph
    while owner is not None and not (
        isinstance(owner, ConditionalBlock) and all(loop_analysis.contains(owner, b) for b in blocks[1:])
    ):
        owner = owner.parent_graph if not isinstance(owner, SDFG) else None
    if owner is None:
        return False
    arms = [region for condition, region in owner.branches]
    conditions = tuple(c.as_string for c, region in owner.branches if c is not None)
    if len(conditions) == len(arms) and not last_condition_negates_the_others(conditions):
        return False
    # Over the arms: each holds exactly one of the blocks
    return len(blocks) == len(arms) and all(sum(loop_analysis.contains(arm, b) for b in blocks) == 1 for arm in arms)


def pad_control_flow_region_boundaries(top_sdfg: SDFG):
    """Add an empty state before and after each loop / conditional block.

    A transient whose shape depends on a symbol assigned *inside* such a block is
    allocated at the closest common dominator state of its accesses; without a
    state on the block's boundary that dominator can precede the symbol's
    definition, emitting ``new T[sym]`` with an undefined ``sym``.  A landing
    state on either side gives the allocator a valid placement where the symbol
    is already defined.  Runs before codegen freezes the SDFG.
    """
    for cfg in list(top_sdfg.all_control_flow_regions()):
        for block in list(cfg.nodes()):
            if isinstance(block, (ConditionalBlock, LoopRegion)):
                cfg.add_state_before(block, is_start_block=block is cfg.start_block)
                cfg.add_state_after(block)
    top_sdfg.reset_cfg_list()


def blocks_in_cycle(region: ControlFlowRegion, block: ControlFlowBlock) -> set[ControlFlowBlock]:
    """The blocks of a region that share a cycle with one of its blocks, or an empty set if it is in no cycle."""
    if isinstance(region, ConditionalBlock) or not any(True for _ in region.successors(block)):
        return set()
    descendants = nx.descendants(region.nx, block)
    cycle = descendants & nx.ancestors(region.nx, block)
    has_self_loop = any(successor is block for successor in region.successors(block))
    return cycle | {block} if cycle or has_self_loop else set()


def assigned_symbols(region: AbstractControlFlowRegion, known: dict[AbstractControlFlowRegion, set[str]]) -> set[str]:
    """The symbols that a region (or SDFG) assigns: on its edges, or as the variables of its loops. ``known`` holds the
    answers for one SDFG tree that does not change."""
    assigned = known.get(region)
    if assigned is None:
        assigned = known[region] = {
            symbol for edge in region.all_interstate_edges() for symbol in edge.data.assignments
        }
        for block in (region, *region.all_control_flow_regions()):
            if isinstance(block, LoopRegion) and block.loop_variable:
                assigned.add(block.loop_variable)
    return assigned


def in_cycle(state: SDFGState) -> bool:
    """Whether a state may run more than once in one execution of its SDFG: in a loop region, or in a cycle of blocks."""
    block = state
    while not isinstance(block, SDFG):
        region = block.parent_graph
        if isinstance(region, LoopRegion):
            return True
        if blocks_in_cycle(region, block):
            return True
        block = region
    return False


def in_unstructured_loop(
    states: list[SDFGState], sizes: set[str], known: dict[AbstractControlFlowRegion, set[str]]
) -> bool:
    """
    Whether a cycle of control flow blocks (i.e., not a loop region) contains all accesses of a container, and does not
    change its size.

    :param states: The states that access the container.
    :param sizes: The symbols in the size of the container that are assigned in the SDFG.
    :param known: See :func:`assigned_symbols`.
    """
    block = states[0]
    while not isinstance(block, SDFG):
        region = block.parent_graph
        cycle = blocks_in_cycle(region, block)
        inside = {state for other in cycle for state in ([other] if isinstance(other, SDFGState) else other.states())}
        if cycle and inside.issuperset(states):
            assigned = {
                symbol
                for edge in region.edges()
                if edge.src in cycle and edge.dst in cycle
                for symbol in edge.data.assignments
            }
            for other in cycle:
                if isinstance(other, AbstractControlFlowRegion):
                    assigned |= assigned_symbols(other, known)
            return not assigned & sizes
        block = region
    return False


def warn_adjusted_lifetime(name: str, desc: data.Data, reason: str) -> None:
    """Warns that a data container is allocated at a different level than its lifetime requests."""
    lifetime = str(desc.lifetime).removeprefix("AllocationLifetime.")
    if desc.lifetime.is_scope or desc.lifetime.is_region:
        lifetime = f"{desc.lifetime.name}(levels_up={desc.lifetime.levels_up})"
    warnings.warn(f'Container "{name}" cannot have the lifetime {lifetime}, using the closest one: {reason}.')


def blocks_with_constant_size(
    states: list[SDFGState], sizes: set[str], known: dict[AbstractControlFlowRegion, set[str]]
) -> list[ControlFlowBlock]:
    """
    Finds the blocks around all accesses of a container in which the size of the container stays the same. The container
    can be allocated just before each of these blocks, but not before the blocks around them, which change the size.

    :param states: The states that access the container.
    :param sizes: The symbols in the size of the container that are assigned in the SDFG.
    :param known: See :func:`assigned_symbols`.
    :return: The blocks, starting with the innermost.
    """
    if not sizes <= assigned_symbols(states[0].sdfg, known):
        return []  # A symbol has no value before the blocks
    result = []
    for block in cfg_analysis.blocks_around(states):
        if assigned_symbols(block, known) & sizes:
            break
        result.append(block)
    return result


def leaves_parent_region(block: ControlFlowBlock) -> bool:
    """Whether a ``break`` or ``continue`` in a block ends an iteration of a loop around the block."""
    if isinstance(block, LoopRegion):
        return False
    if isinstance(block, (BreakBlock, ContinueBlock)):
        return True
    if isinstance(block, ConditionalBlock):
        return any(leaves_parent_region(branch) for _, branch in block.branches)
    return isinstance(block, ControlFlowRegion) and any(leaves_parent_region(inner) for inner in block.nodes())


class DominatorTree:
    """The tree of ``immediate`` (a root maps to itself) with DFS entry/exit times: ``a`` dominates ``b`` iff ``b``'s
    interval lies within ``a``'s, so no transitive closure is built."""

    def __init__(self, immediate: dict[ControlFlowBlock, ControlFlowBlock]) -> None:
        self.immediate = immediate
        children: dict[ControlFlowBlock, list[ControlFlowBlock]] = collections.defaultdict(list)
        roots = {parent for parent in immediate.values() if immediate.get(parent, parent) is parent}
        for block, parent in immediate.items():
            if parent is not block:
                children[parent].append(block)
        self.entry: dict[ControlFlowBlock, int] = {}
        self.exit: dict[ControlFlowBlock, int] = {}
        clock = 0
        for root in roots:
            stack = [(root, iter(children[root]))]
            self.entry[root] = clock
            clock += 1
            while stack:
                block, pending = stack[-1]
                child = next(pending, None)
                if child is None:
                    self.exit[block] = clock
                    clock += 1
                    stack.pop()
                elif child not in self.entry:
                    self.entry[child] = clock
                    clock += 1
                    stack.append((child, iter(children[child])))

    def dominates(self, a: ControlFlowBlock, b: ControlFlowBlock) -> bool:
        if a is b:
            return True
        if a not in self.entry or b not in self.entry:
            return False
        return self.entry[a] <= self.entry[b] and self.exit[b] <= self.exit[a]


def common_dominator(tree: DominatorTree, blocks) -> Any:
    """The nearest block that dominates every one of ``blocks`` in ``tree``."""
    cur = blocks[0]
    while any(not tree.dominates(cur, block) for block in blocks):
        cur = tree.immediate[cur]
    return cur


def region_dominators(
    region: ControlFlowRegion,
    dom_cache: dict[ControlFlowRegion, tuple[DominatorTree, DominatorTree, object]] | None = None,
) -> tuple[DominatorTree, DominatorTree, object]:
    """The dominator and post-dominator trees of ``region``'s own blocks, and the exit node its sinks lead to."""
    if dom_cache is not None and region in dom_cache:
        return dom_cache[region]
    exit_node = object()
    graph = nx.DiGraph()
    graph.add_nodes_from(region.nodes())
    graph.add_edges_from((edge.src, edge.dst) for edge in region.edges())
    graph.add_edges_from((sink, exit_node) for sink in region.sink_nodes())
    result = (
        DominatorTree(utils.immediate_dominators(graph, region.start_block)),
        DominatorTree(utils.immediate_dominators(graph.reverse(), exit_node)),
        exit_node,
    )
    if dom_cache is not None:
        dom_cache[region] = result
    return result


def paired_blocks_in(
    region: ControlFlowRegion,
    blocks: list[ControlFlowBlock],
    dom_cache: dict[ControlFlowRegion, tuple[DominatorTree, DominatorTree, object]] | None = None,
) -> tuple | None:
    """Blocks ``(first, last)`` of ``region`` where ``first`` dominates and ``last`` post-dominates ``blocks`` and
    each other in ``region``'s own graph, or ``None`` when no block of ``region`` post-dominates them."""
    dom, postdom, exit_node = region_dominators(region, dom_cache)
    if any(block not in dom.immediate or block not in postdom.immediate for block in blocks):
        return None
    first, last = common_dominator(dom, blocks), common_dominator(postdom, blocks)
    while True:
        new_first = common_dominator(dom, [*blocks, last]) if last is not exit_node else first
        new_last = common_dominator(postdom, [*blocks, new_first])
        if new_first is first and new_last is last:
            return None if last is exit_node else (first, last)
        first, last = new_first, new_last


def paired_allocation_blocks(
    states: list[SDFGState],
    dom_cache: dict[ControlFlowRegion, tuple[DominatorTree, DominatorTree, object]] | None = None,
) -> tuple[ControlFlowBlock, ControlFlowBlock]:
    """The block whose entry allocates and the block whose exit frees a container accessed in ``states``.

    Both are blocks of one control flow region, the first dominating and the second post-dominating every access and
    each other there, so each allocation is freed exactly once, wherever the accesses sit in branches or loop bodies.
    The region is the innermost one holding every access; a conditional counts as one block of its parent.
    """
    chains = []
    for state in states:
        chain = [state]
        while not isinstance(chain[-1], SDFG):
            chain.append(chain[-1].parent_graph)
        chains.append(chain)
    region = next(
        r
        for r in chains[0][1:]
        if not isinstance(r, ConditionalBlock) and all(any(r is other for other in chain) for chain in chains[1:])
    )
    blocks = []
    for chain in chains:
        block = chain[next(i for i, r in enumerate(chain) if r is region) - 1]
        if not any(block is other for other in blocks):
            blocks.append(block)
    while True:
        pair = paired_blocks_in(region, blocks, dom_cache)
        if pair is not None:
            return entered_block(pair[0], chains, dom_cache), pair[1]
        if isinstance(region, SDFG):
            raise NotImplementedError(f"No block pair allocates and frees a container accessed in {states}")
        blocks = [region]
        region = region.parent_graph
        while isinstance(region, ConditionalBlock):
            blocks, region = [region], region.parent_graph


def entered_block(
    block: ControlFlowBlock,
    chains: list[list[ControlFlowBlock]],
    dom_cache: dict[ControlFlowRegion, tuple[DominatorTree, DominatorTree, object]] | None = None,
) -> ControlFlowBlock:
    """Descends from a region that runs its body once per entry (not a loop or a conditional) to the block in it that
    every entry passes and that dominates the accesses on ``chains`` there: an allocation at that block follows the
    assignments the region makes first (a call region binding the size symbols of its result)."""
    while isinstance(block, ControlFlowRegion) and not isinstance(block, LoopRegion):
        inner = []
        for chain in chains:
            at = next((i for i, r in enumerate(chain) if r is block), None)
            if at is not None and not any(chain[at - 1] is other for other in inner):
                inner.append(chain[at - 1])
        dom, postdom, _ = region_dominators(block, dom_cache)
        if not inner or any(b not in dom.immediate for b in inner):
            return block
        dom_block = common_dominator(dom, inner)
        if not postdom.dominates(dom_block, block.start_block):
            return block
        block = dom_block
    return block
