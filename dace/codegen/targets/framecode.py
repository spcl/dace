# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import collections
import pathlib
import re
from collections.abc import Collection
from collections.abc import Set as AbstractSet
from typing import Any

import numpy as np

import dace
from dace import config, cpf_lowering, data, dtypes, graphlib, symbolic, tile_functions
from dace.cli import progress
from dace.codegen import control_flow as cflow
from dace.codegen import dispatcher as disp
from dace.codegen.common import codeblock_to_cpp, sym2cpp
from dace.codegen.prettycode import CodeIOStream
from dace.codegen.target import TargetCodeGenerator
from dace.ordered import OrderedSet
from dace.sdfg import SDFG, SDFGState, nodes, utils
from dace.sdfg import scope as sdscope
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SymbolResolver,
    UnstructuredControlFlow,
    last_condition_negates_the_others,
)
from dace.sdfg.symbol_repo import assumption_check, program_assumptions
from dace.sdfg.type_inference import infer_expr_type
from dace.sdfg.validation import validate_declared_symbols
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.analysis.scopes import AccessInstances, AllocationScopes, CodegenAnalysisPipeline
from dace.transformation.passes.canonicalize import supply_num_threads
from dace.transformation.passes.persistent_transients import reassigned_symbols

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
        #: Forced register arrays of a split declaration at an allocation site no loop repeats: on the function's frame.
        self.frame_allocated: set[tuple[SDFG, str]] = set()
        #: Arrays a block frees on entry, ahead of allocating them anew at their new size, by that block.
        self.to_reallocate: collections.defaultdict[ControlFlowBlock, list] = collections.defaultdict(list)
        #: Forced register arrays a loop iteration allocates, by the block they are declared ahead of as a VLA.
        self.allocated_ahead: collections.defaultdict[ControlFlowBlock, list] = collections.defaultdict(list)
        #: ``(cfg_id, name)`` of a persistent array -> the local pointer a CPU reduction clause names it by, while bound.
        self.reduction_aliases: dict[tuple[int, str], str] = {}
        # (cfg_id, symbol) -> ctype, for each loop-local counter the readable generator declares in its
        # for-init clause instead of hoisting. Keyed by cfg_id: two SDFGs may each own a counter of the same
        # name, and only one of them may qualify.
        self.loop_local_counters: dict[tuple[int, str], str] = {}
        # (id(obj), keep_defined_in_mapping) -> (obj, result). The object itself is kept alive here so its address
        # cannot be recycled by a later, unrelated object for as long as the entry lives
        # (a WeakValueDictionary would not do this: it lets obj die and the id go stale).
        self.fsyms: dict[tuple[int, bool], tuple[Any, frozenset[str]]] = {}
        # cfg_id -> whether that SDFG's control flow is fully structured (line-graph regions only).
        # Consulted by state_needs_brace to gate the experimental readable state-scope elision.
        self._structured_cfg: dict[int, bool] = {}
        self._symbols_and_constants: dict[int, set[str]] = {}
        # The symbols visible in each state, shared by all nodes of the state (filled during code generation)
        self._symbol_resolver = SymbolResolver()
        self._struct_types: dict[SDFG, dict[str, dtypes.struct]] = {}
        fsyms = self.free_symbols(sdfg)
        validate_declared_symbols(sdfg, fsyms)
        self.arglist = sdfg.arglist(scalars_only=False, free_symbols=fsyms)

        self.resolve_symbols_and_constants(sdfg)

    def resolve_symbols_and_constants(self, sdfg: SDFG) -> None:
        """(Re)build the per-``cfg_id`` cache of the symbols and constants each SDFG in the hierarchy sees.

        A target that adds nested SDFGs while preprocessing rebuilds it, as their ``cfg_id``s are new.
        """
        self._symbols_and_constants: dict[int, set[str]] = {}
        # resolve all symbols and constants
        # first handle root
        sdfg.reset_cfg_list()
        # The symbols the generated function receives (``arglist``'s set): a symbol only an interstate edge assigns
        # is not among them, so an array it sizes is allocated after the assignment, not at entry.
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
                # sym2cpp, not str: a numpy bool prints as Python 'True', and complex as '(1+2j)'.
                # .flat keeps the numpy scalar, so sym2cpp still sees the element's own width.
                const_str += ", ".join(sym2cpp(stored.flat[i]) for i in range(stored.size))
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
            :param include_hash: Whether to include ``include/hash.h``. Only meaningful for the
                                 ``frame`` backend, and only the frame code actually uses the
                                 ``__HASH_<name>`` macro it defines (to name an instrumentation
                                 report). The include is written with a path relative to the frame's
                                 own directory (``src/<target>/``), so a file emitted one level
                                 deeper -- a split nested-SDFG translation unit under
                                 ``src/cpu/nsdfg/`` -- must pass False and would otherwise fail to
                                 resolve the include.

        Every TU that needs the state type re-emits an identical ``<sdfg>_state_t`` definition --
        the frame, each ``.cu``, each split nest. It is never forward-declared: Streams and
        persistent storage are state fields, so any TU may dereference ``__state``.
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
            global_stream.write("/* DaCe AUTO-GENERATED FILE. DO NOT MODIFY */\n" + "#include <dace/dace.h>\n", sdfg)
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

        # What the caller declared of the symbols and the orders proofs took from their scales; init refuses symbol
        # values that break one
        assumptions = program_assumptions(sdfg)
        if assumptions:
            readable = {name for name in self.free_symbols(sdfg) if not name.startswith("__dace")}
            callsite_stream.write(assumption_check(sdfg.name, initparams, assumptions, readable), sdfg)

        callsite_stream.write(
            f"""
DACE_EXPORTED {mangle_dace_state_struct_name(sdfg)} *__dace_init_{sdfg.name}({initparams})
{{""",
            sdfg,
        )
        if assumptions:
            callsite_stream.write(
                f"    if (__dace_check_assumptions_{sdfg.name}({initparamnames}) != 0) return nullptr;\n", sdfg
            )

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
            # An environment CPF supplies for itself is not a hole in the rendering: see
            # :data:`~dace.cpf_lowering.DEVICE_PROVIDED_ENVIRONMENTS` for what each one is and what
            # replaces it.
            if env.__name__ in cpf_lowering.PROVIDED_ENVIRONMENTS:
                continue
            # A vendor library is called through its own headers and linked by the caller
            # (:data:`~dace.cpf_lowering.VENDOR_LIBRARIES`); what its DaCe environment would set up, the unit defines.
            if env.__name__ in cpf_lowering.VENDOR_LIBRARIES:
                continue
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

    def _readable_cpu_active(self) -> bool:
        """The readable experimental CPU code generator is selected (``compiler.cpu.implementation``)."""
        return config.Config.get("compiler", "cpu", "implementation") == "experimental_readable"

    def _structured_control_flow(self, sdfg: SDFG) -> bool:
        """Whether ``sdfg``'s control flow can only emit gotos that never cross a state-body
        declaration: every region is a strict line graph -- each block has at most one out-edge and
        that edge is UNCONDITIONAL -- with no ``UnstructuredControlFlow`` region. Branching is then
        carried by ``ConditionalBlock`` (its branch bodies each ``{ }``-scoped) and loops by
        ``LoopRegion``, so the emitted state machine only falls through between siblings.

        This is STRICTER than ``control_flow.py``'s ``contains_irreducible`` on purpose: a block with a
        single CONDITIONAL out-edge has ``out_degree == 1`` yet ``control_flow.py`` emits it via the
        ``exit_on_else`` path as ``if (cond) { goto __state_dst; } else { goto __state_exit_<cfg>; }``.
        That ``goto __state_exit`` jumps forward over every following sibling state, so if any crossed
        state had its C scope elided and declared something, the jump would cross an initialization
        (ill-formed C++). Rejecting conditional out-edges removes that hazard. An unstructured region
        (raw multi-edge goto branching) is likewise rejected. Cached per ``cfg_id``. When False, the
        experimental state-scope elision is disabled and every state keeps its scope (matching legacy).
        """
        key = sdfg.cfg_id
        cached = self._structured_cfg.get(key)
        if cached is not None:
            return cached
        result = next(utils.unstructured_control_flow(sdfg), None) is None
        self._structured_cfg[key] = result
        return result

    def state_needs_brace(self, state: SDFGState) -> bool:
        """Whether a non-empty state's body must be wrapped in its own ``{ ... }`` C scope.

        Always True for the legacy generator, so its output is byte-identical. The experimental readable
        generator drops the scope only when the state provably declares NOTHING at its own (state-body)
        scope, so no inter-state ``goto`` can cross an initialization.

        ``to_allocate`` is necessary but NOT a complete inventory of state-scope declarations -- the
        shared tasklet path also emits, directly at state-body scope (``cpu.py`` ``outer_stream_begin``,
        not via ``to_allocate``): inter-tasklet ``code->code`` register temporaries (``T tmp;`` -- for a
        non-trivially-constructible type a goto cannot cross it) and node-level instrumentation timers.
        Rather than enumerate every such source, this is a default-deny positive whitelist: elide only
        when every top-level node is a map scope (``MapEntry``/``MapExit``, whose loops brace their own
        bodies and whose scope transients allocate inside those loops) or an ``AccessNode`` (no decl).
        Any other top-level node -- a state-level tasklet, nested SDFG, library node, reduction, etc. --
        or any node-level instrumentation keeps the scope. Combined with ``_structured_control_flow``
        (no crossing goto) and ``to_allocate`` empty (no tracked transient), the elided state is
        guaranteed declaration-free.
        """
        if not self._readable_cpu_active():
            return True
        if state.instrument != dtypes.InstrumentationType.No_Instrumentation:
            return True
        if not self._structured_control_flow(state.sdfg):
            return True
        if self.to_allocate.get(state):
            return True
        scope = state.scope_dict()
        for node in state.nodes():
            if scope[node] is not None:
                continue  # nested inside a map -> that scope braces it (and its declarations)
            # An instrumented node declares its timers at state scope, so the brace must bound them.
            # Read each property directly and against ITS OWN enum: a Property is stored under a
            # mangled ``_name``, so a ``vars(node).get('instrument')`` lookup silently returns the
            # default and never fires; and an AccessNode's ``instrument`` is a DataInstrumentationType,
            # which never compares equal to an InstrumentationType member of the same name.
            if isinstance(node, (nodes.MapEntry, nodes.MapExit)):
                if node.map.instrument != dtypes.InstrumentationType.No_Instrumentation:
                    return True
            elif isinstance(node, nodes.AccessNode):
                if node.instrument != dtypes.DataInstrumentationType.No_Instrumentation:
                    return True
            else:
                return True  # a top-level tasklet / nested SDFG / library node may declare at state scope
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
        # Views and references allocate no memory: a view is bound at its access node, whose subset may use scope
        # parameters, and a reference is a pointer set where it is used
        if isinstance(desc, (data.View, data.Reference)):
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

        for sdfg, name, desc in top_sdfg.arrays_recursive(include_nested_data=True):
            if isinstance(desc, data.DistributedDescriptor):
                self._dispatcher.defined_vars.add_global(
                    f"__state->{name}", disp.DefinedType.Scalar, desc.state_field_dtype.ctype
                )
                self.where_allocated[(sdfg, name)] = top_sdfg
                continue
            # NOTE: Assuming here that all Structure members share transient/storage/lifetime properties.
            # TODO: Study what is needed in the DaCe stack to ensure this assumption is correct.
            top_desc = sdfg.arrays[name.split(".")[0]]
            top_transient = top_desc.transient
            top_storage = top_desc.storage
            top_lifetime = top_desc.lifetime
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
            if top_lifetime in (dtypes.AllocationLifetime.Persistent, dtypes.AllocationLifetime.External):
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
            if name in shared_transients[sdfg.cfg_id] or top_lifetime is dtypes.AllocationLifetime.SDFG:
                # SDFG descriptors are allocated in the beginning of their SDFG
                alloc_scope = sdfg
                if first_state_instance is not None:
                    alloc_state = first_state_instance
                # If unused, skip
                if first_node_instance is None:
                    continue
            elif top_lifetime == dtypes.AllocationLifetime.State:
                # State memory is either allocated in the beginning of the
                # containing state or the SDFG (if used in more than one state)
                states_with_data = alloc_scopes["data_states"][sdfg.cfg_id].get(name, [])
                curstate: SDFGState = states_with_data[0] if states_with_data else None
                multistate = len(states_with_data) > 1
                if multistate:
                    alloc_scope = sdfg
                else:
                    alloc_scope = curstate
                    alloc_state = curstate
            elif top_lifetime == dtypes.AllocationLifetime.Scope:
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
                for state in sdfg.states():
                    if multistate:
                        break
                    if state not in relevant:
                        continue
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
                elif (
                    isinstance(curscope, SDFGState)
                    and curstate is not None
                    and desc.storage
                    in (dtypes.StorageType.CPU_Heap, dtypes.StorageType.GPU_Global, dtypes.StorageType.Default)
                    and scope_allocation_repeats_per_iteration(curstate)
                    and first_node_instance is not None
                    and not utils.is_nonfree_sym_dependent(
                        first_node_instance, desc, first_state_instance, fsyms[sdfg.cfg_id]
                    )
                    and not {str(s) for s in desc.free_symbols} & reassigned[sdfg.cfg_id]
                ):
                    # Placing it at the one state that uses it re-allocates the buffer on every iteration of
                    # the enclosing loop; the SDFG entry dominates that state, so one buffer serves them all.
                    # Only the PLACEMENT moves -- ``desc.lifetime`` stays Scope. A size the tree assigns stays
                    # at the use: at the entry it would keep its first value (QE cegterg's growing subspace).
                    alloc_scope = sdfg
                    alloc_state = curstate
                else:
                    alloc_scope = curscope
                    alloc_state = curstate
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

            # Check if Array/View is dependent on non-free SDFG symbols
            # NOTE: Tuple is (SDFG, State, Node, declare, allocate, deallocate)
            fsymbols = fsyms[sdfg.cfg_id]
            if not isinstance(curscope, nodes.EntryNode) and utils.is_nonfree_sym_dependent(
                first_node_instance, desc, first_state_instance, fsymbols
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
                    first_block, last_block = paired_allocation_blocks([state for state, _ in instances])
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
                    if first_block is first_state_instance:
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
        self.allocate_arrays_in_scope(sdfg, sdfg, sdfg, global_stream, callsite_stream)

        outside_symbols = sdfg.arglist(free_symbols=top_used_symbols) if is_top_level else set()

        # Define constants as top-level-allocated. A constexpr array registers its POINTER ctype, as every
        # allocation site does: a nested SDFG's parameter bound to it registers the pointer too, so the
        # element ctype here made one consumer add the ``*`` itself and the next level add it again.
        for cname, (ctype, _) in sdfg.constants_prop.items():
            if isinstance(ctype, data.Array):
                self.dispatcher.defined_vars.add(
                    cname, disp.DefinedType.Pointer, "const " + dtypes.pointer(ctype.dtype).ctype
                )
            else:
                self.dispatcher.defined_vars.add(cname, disp.DefinedType.Scalar, ctype.dtype.ctype)

        # Allocate inter-state variables
        global_symbols = dict(sdfg.symbols)
        global_symbols.update({aname: arr.dtype for aname, arr in sdfg.arrays.items()})
        interstate_symbols = {}
        for cfr in sdfg.all_control_flow_regions():
            if isinstance(cfr, LoopRegion) and cfr.loop_variable is not None and cfr.init_statement is not None:
                if not cfr.loop_variable in interstate_symbols:
                    declared = sdfg.symbol_repo.declared(cfr).types.get(cfr.loop_variable)
                    if declared is not None:
                        interstate_symbols[cfr.loop_variable] = declared
                    elif cfr.loop_variable in global_symbols:
                        interstate_symbols[cfr.loop_variable] = global_symbols[cfr.loop_variable]
                    else:
                        l_end = loop_analysis.get_loop_end(cfr)
                        l_start = loop_analysis.get_init_assignment(cfr)
                        l_step = loop_analysis.get_loop_stride(cfr)
                        # Only the readable parts: ``get_loop_end`` is None for any condition that
                        # is not ``i <op> X``. See ``LoopRegion.new_symbols``, which carries the
                        # same guard -- this is the second place the same three expressions are
                        # inferred from, and it crashed for the same reason.
                        parts = [expr for expr in (l_start, l_step, l_end) if expr is not None]
                        if not parts:
                            continue
                        sym_type = dtypes.result_type_of(*(infer_expr_type(part, global_symbols) for part in parts))
                        interstate_symbols[cfr.loop_variable] = sym_type
                if not cfr.loop_variable in global_symbols:
                    global_symbols[cfr.loop_variable] = interstate_symbols[cfr.loop_variable]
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

        # Printed expressions type each symbol by this SDFG's declaration, not by the object found in the expression. A
        # complex interstate scalar is no symbol (symbols are real), so it is left out.
        symbol_types = {
            k: v for k, v in global_symbols.items() if v is not None and v not in (dtypes.complex64, dtypes.complex128)
        }
        with symbolic.serialization_symbol_dtypes(symbol_types, inherit=True):
            states_generated = self.generate_states(sdfg, global_stream, callsite_stream)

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
            if self._readable_cpu_active():
                from dace.codegen.targets.experimental_cpu import deduplicate_includes  # Avoid circular import

                generated_header = deduplicate_includes(generated_header)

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

    span = reachable(alloc_block, region.successors) & reachable(last_block, region.predecessors)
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
    last = [b for b in blocks if all(o is b or precedes(o, b) for o in blocks)]
    if len(last) != 1:
        # Or at the last assignment in each arm of one conditional that sizes it on every path (QE h_psi's tg_v)
        last = [b for b in blocks if not any(o is not b and precedes(b, o) for o in blocks)]
        if not one_per_arm(last):
            raise NotImplementedError(f"{desc} is sized at {len(blocks)} places: it would need a reallocation")
    refuse_loops(last, region, desc)
    # Accessed before the assignment: the earlier accesses use the size in force at the dominating block, as before;
    # accessed on both sides of a size that changes in between needs a reallocation, however many places assign it (a
    # buffer sized N + 2, read, then filled to N + 3 overflowed when the first size lay before the span)
    if any(precedes(state, block) for state in access_states for block in last):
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
    return block is state or precedes(block, state) or contains(block, state)


def written_before_read(block: ControlFlowBlock, name: str, states: list[SDFGState]) -> bool:
    """Whether each of ``states`` that reads ``name`` follows another of them that writes it, as
    :meth:`~dace.transformation.passes.split_branch_transients.SplitBranchTransients.sequential_blocks` asks of a
    split: the buffer ``block`` allocates anew carries no value from before. A read on a path that skips every write
    reads undefined values, as Fortran's does after ``ALLOCATE`` (QE matcalc's ``rmexx`` when ``calbec`` is skipped)."""
    writes = [s for s in states if any(n.data == name and s.in_degree(n) > 0 for n in s.data_nodes())]
    reads = [
        s
        for s in states
        if any(n.data == name and s.out_degree(n) > 0 for n in s.data_nodes())
        or any(name in n.free_symbols for n in s.nodes() if not isinstance(n, nodes.AccessNode))
        or any(name in e.data.used_arrays(s.sdfg.arrays) for e in s.parent_graph.out_edges(s))
    ]
    return all(any(w is not r and precedes(w, r) for w in writes) for r in reads)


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
        isinstance(owner, ConditionalBlock) and all(contains(owner, b) for b in blocks[1:])
    ):
        owner = owner.parent_graph if not isinstance(owner, SDFG) else None
    if owner is None:
        return False
    arms = [region for condition, region in owner.branches]
    conditions = tuple(c.as_string for c, region in owner.branches if c is not None)
    if len(conditions) == len(arms) and not last_condition_negates_the_others(conditions):
        return False
    # Over the arms: each holds exactly one of the blocks
    return len(blocks) == len(arms) and all(sum(contains(arm, b) for b in blocks) == 1 for arm in arms)


def contains(block: ControlFlowBlock, state: SDFGState) -> bool:
    """Whether ``state`` lies inside the region ``block``."""
    graph = state.parent_graph
    while graph is not None and not isinstance(graph, SDFG):
        if graph is block:
            return True
        graph = graph.parent_graph
    return False


def precedes(first: ControlFlowBlock, block: ControlFlowBlock) -> bool:
    """Whether ``first`` runs before ``block`` is entered on some path, in one iteration of the loops around both."""
    chain = [first]
    while not isinstance(chain[-1], SDFG):
        chain.append(chain[-1].parent_graph)
    if any(block is other for other in chain):
        return False
    inner = block
    while not any(inner.parent_graph is other for other in chain):
        inner = inner.parent_graph
    common = inner.parent_graph
    if isinstance(common, ConditionalBlock):
        return False
    start = chain[next(i for i, r in enumerate(chain) if r is common) - 1]
    return inner in reachable(start, common.successors)


def reachable(start: ControlFlowBlock, step) -> set[ControlFlowBlock]:
    """``start`` and every block ``step`` (a region's ``successors`` or ``predecessors``) reaches from it."""
    seen, stack = {start}, [start]
    while stack:
        for nxt in step(stack.pop()):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def common_dominator(idom: dict, blocks) -> Any:
    """The nearest block that dominates every one of ``blocks`` in the tree of ``idom`` (a root maps to itself)."""
    paths = []
    for block in blocks:
        path = [block]
        while idom[path[-1]] is not path[-1]:
            path.append(idom[path[-1]])
        paths.append(path)
    return next(block for block in paths[0] if all(any(block is other for other in path) for path in paths[1:]))


def region_dominators(region: ControlFlowRegion) -> tuple[dict, dict, object]:
    """The immediate dominators and post-dominators of ``region``'s own blocks, and the exit node its sinks lead to."""
    exit_node = object()
    graph = graphlib.DiGraph()
    graph.add_nodes_from(region.nodes())
    graph.add_edges_from((edge.src, edge.dst) for edge in region.edges())
    graph.add_edges_from((sink, exit_node) for sink in region.sink_nodes())
    return (
        utils.immediate_dominators(graph, region.start_block),
        utils.immediate_dominators(graph.reverse(), exit_node),
        exit_node,
    )


def paired_blocks_in(region: ControlFlowRegion, blocks: list[ControlFlowBlock]) -> tuple | None:
    """Blocks ``(first, last)`` of ``region`` where ``first`` dominates and ``last`` post-dominates ``blocks`` and
    each other in ``region``'s own graph, or ``None`` when no block of ``region`` post-dominates them."""
    idom, ipostdom, exit_node = region_dominators(region)
    if any(block not in idom or block not in ipostdom for block in blocks):
        return None
    first, last = common_dominator(idom, blocks), common_dominator(ipostdom, blocks)
    while True:
        new_first = common_dominator(idom, [*blocks, last]) if last is not exit_node else first
        new_last = common_dominator(ipostdom, [*blocks, new_first])
        if new_first is first and new_last is last:
            return None if last is exit_node else (first, last)
        first, last = new_first, new_last


def paired_allocation_blocks(states: list[SDFGState]) -> tuple[ControlFlowBlock, ControlFlowBlock]:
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
        pair = paired_blocks_in(region, blocks)
        if pair is not None:
            return entered_block(pair[0], chains), pair[1]
        if isinstance(region, SDFG):
            raise NotImplementedError(f"No block pair allocates and frees a container accessed in {states}")
        blocks = [region]
        region = region.parent_graph
        while isinstance(region, ConditionalBlock):
            blocks, region = [region], region.parent_graph


def entered_block(block: ControlFlowBlock, chains: list[list[ControlFlowBlock]]) -> ControlFlowBlock:
    """Descends from a region that runs its body once per entry (not a loop or a conditional) to the block in it that
    every entry passes and that dominates the accesses on ``chains`` there: an allocation at that block follows the
    assignments the region makes first (a call region binding the size symbols of its result)."""
    while isinstance(block, ControlFlowRegion) and not isinstance(block, LoopRegion):
        inner = []
        for chain in chains:
            at = next((i for i, r in enumerate(chain) if r is block), None)
            if at is not None and not any(chain[at - 1] is other for other in inner):
                inner.append(chain[at - 1])
        idom, ipostdom, _ = region_dominators(block)
        if not inner or any(b not in idom for b in inner):
            return block
        dom = common_dominator(idom, inner)
        passed = block.start_block
        while passed is not dom and ipostdom[passed] is not passed:
            passed = ipostdom[passed]
        if passed is not dom:
            return block
        block = dom
    return block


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
