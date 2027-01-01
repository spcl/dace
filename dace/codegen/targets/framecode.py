# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import collections
import copy
import pathlib
import re
import warnings
from collections.abc import Collection
from typing import Any

import networkx as nx
import numpy as np

import dace
from dace import config, data, dtypes, symbolic
from dace.cli import progress
from dace.codegen import control_flow as cflow
from dace.codegen import dispatcher as disp
from dace.codegen.common import codeblock_to_cpp, sym2cpp
from dace.codegen.prettycode import CodeIOStream
from dace.codegen.target import TargetCodeGenerator
from dace.memlet import Memlet
from dace.sdfg import SDFG, SDFGState, nodes, utils
from dace.sdfg import scope as sdscope
from dace.sdfg.analysis import cfg as cfg_analysis
from dace.sdfg.analysis.schedule_tree.frontend_nodes import EXCEPTION_FLAG
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
    SymbolResolver,
)
from dace.sdfg.type_inference import infer_expr_type
from dace.transformation.passes.analysis import FindReferenceSources, loop_analysis


def _get_or_eval_sdfg_first_arg(func, sdfg):
    if callable(func):
        return func(sdfg)
    return func


def _raises_exceptions(sdfg: SDFG) -> bool:
    """Whether the program can raise exceptions, by itself or in a callback (see ``dace.dtypes.callback``)."""
    return any(
        isinstance(stype, dtypes.callback) for each in sdfg.all_sdfgs_recursive() for stype in each.symbols.values()
    )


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

    def __init__(self, sdfg: SDFG, shared_arrays: Collection[tuple[SDFG, str]] = ()):
        """
        :param sdfg: The top-level SDFG to generate code for.
        :param shared_arrays: The SDFGs and names of the arrays whose memory callbacks receive (see
                              :mod:`dace.codegen.shared_arrays`).
        """
        self.shared_arrays = shared_arrays
        self._dispatcher = disp.TargetDispatcher(self)
        self._dispatcher.register_state_dispatcher(self)
        self._initcode = CodeIOStream()
        self._exitcode = CodeIOStream()
        self.statestruct: list[str] = []
        self.environments: list[Any] = []
        self.targets: set[TargetCodeGenerator] = set()
        self.to_allocate: collections.defaultdict[
            SDFG | SDFGState | nodes.EntryNode,
            list[tuple[SDFG, SDFGState | None, nodes.AccessNode | None, bool, bool, bool]],
        ] = collections.defaultdict(list)
        self.where_allocated: dict[tuple[SDFG, str], SDFG] = {}
        # The local constants that hold the pointers to persistent data in the program function while its states are
        # generated (see ``cpp.ptr``)
        self.function_pointers: dict[tuple[SDFG, str], str] = {}
        # Free symbols by object identity. Each entry holds its object, as the identity of an object that was freed
        # (e.g., a temporary subgraph view) may be given to another one.
        self.fsyms: dict[tuple[int, bool], tuple[Any, set[str]]] = {}
        self._symbols_and_constants: dict[int, set[str]] = {}
        # The symbols visible in each state, shared by all nodes of the state (filled during code generation)
        self._symbol_resolver = SymbolResolver()
        self._struct_types: dict[SDFG, dict[str, dtypes.struct]] = {}
        self._has_exceptions = _raises_exceptions(sdfg)
        self._may_raise: dict[SDFG, bool] = {}
        fsyms = self.free_symbols(sdfg)
        self.arglist = sdfg.arglist(scalars_only=False, free_symbols=fsyms)

        # resolve all symbols and constants
        # first handle root
        sdfg.reset_cfg_list()
        self._symbols_and_constants[sdfg.cfg_id] = sdfg.free_symbols.union(sdfg.constants_prop.keys())
        # then recurse
        for nested, state in sdfg.all_nodes_recursive():
            if isinstance(nested, nodes.NestedSDFG):
                state: SDFGState

                nsdfg = nested.sdfg

                # found a new nested sdfg: resolve symbols and constants
                result = nsdfg.free_symbols.union(nsdfg.constants_prop.keys())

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

    def free_symbols(self, obj: Any, keep_defined_in_mapping: bool = False):
        k = (id(obj), keep_defined_in_mapping)
        if k in self.fsyms:
            return self.fsyms[k][1]
        if keep_defined_in_mapping:
            # The symbols a nested SDFG's header and call pass; interstate edges do not take the flag
            result = obj.used_symbols(all_symbols=False, keep_defined_in_mapping=True)
        elif hasattr(obj, "used_symbols"):
            result = obj.used_symbols(all_symbols=False)
        else:
            result = obj.free_symbols
        if isinstance(obj, SDFG):
            result = {name for name in result if not obj.is_deferred_callback(name)}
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

    def generate_constants(self, sdfg: SDFG, callsite_stream: CodeIOStream):
        # Write constants
        for cstname, (csttype, cstval) in sdfg.constants_prop.items():
            if isinstance(csttype, data.Array):
                stored = constant_as_stored(csttype, cstval)
                const_str = "constexpr " + csttype.dtype.ctype + " " + cstname + "[" + str(stored.size) + "] = {"
                const_str += ", ".join(str(value) for value in stored.flat) + "};\n"
                callsite_stream.write(const_str, sdfg)
            else:
                callsite_stream.write(f"constexpr {csttype.dtype.ctype} {cstname} = {sym2cpp(cstval)};\n", sdfg)

    def generate_fileheader(self, sdfg: SDFG, global_stream: CodeIOStream, backend: str = "frame"):
        """Generate a header in every output file that includes custom types
        and constants.

        :param sdfg: The input SDFG.
        :param global_stream: Stream to write to (global).
        :param backend: Whose backend this header belongs to.
        """
        from dace.codegen.targets.cpp import mangle_dace_state_struct_name  # Avoid circular import

        # Hash file include
        if backend == "frame":
            global_stream.write('#include "../../include/hash.h"\n', sdfg)

        #########################################################
        # Target-based includes
        for target in self._dispatcher.used_targets:
            headers = target.get_includes()
            if backend in headers:
                global_stream.write("\n".join('#include "' + h + '"' for h in headers[backend]), sdfg)

        # Environment-based includes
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
        datatypes = set()
        # Types of this SDFG
        for _, arrname, arr in sdfg.arrays_recursive():
            if arr is not None:
                datatypes.add(arr.dtype)

        emitted = set()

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
        # Write state struct
        structstr = "\n".join(self.statestruct)
        global_stream.write(
            f"""
struct {mangle_dace_state_struct_name(sdfg)} {{
    {structstr}
}};

""",
            sdfg,
        )

        for sd in sdfg.all_sdfgs_recursive():
            if None in sd.global_code:
                global_stream.write(codeblock_to_cpp(sd.global_code[None]), sd)
            if backend in sd.global_code:
                global_stream.write(codeblock_to_cpp(sd.global_code[backend]), sd)

    def generate_header(self, sdfg: SDFG, global_stream: CodeIOStream, callsite_stream: CodeIOStream):
        """Generate the header of the frame-code. Code exists in a separate
        function for overriding purposes.

        :param sdfg: The input SDFG.
        :param global_stream: Stream to write to (global).
        :param callsite_stream: Stream to write to (at call site).
        """
        # Write frame code - header
        global_stream.write("/* DaCe AUTO-GENERATED FILE. DO NOT MODIFY */\n" + "#include <dace/dace.h>\n", sdfg)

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

        if self._has_exceptions:
            self.statestruct.append("dace::ProgramException exception;")
        if self.shared_arrays:
            self.statestruct.append("dace::SharedArrays shared_arrays;")

        self.generate_fileheader(sdfg, global_stream, "frame")

    def generate_footer(self, sdfg: SDFG, global_stream: CodeIOStream, callsite_stream: CodeIOStream):
        """Generate the footer of the frame-code. Code exists in a separate
        function for overriding purposes.

        :param sdfg: The input SDFG.
        :param global_stream: Stream to write to (global).
        :param callsite_stream: Stream to write to (at call site).
        """
        from dace.codegen.targets.cpp import mangle_dace_state_struct_name  # Avoid circular import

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
        # getattr: a user-registered code generator need not define target_name.
        if any(getattr(target, "target_name", None) == "cuda" for target in self._dispatcher.used_targets):
            gpu_drain_decl = (
                f"DACE_EXPORTED void __dace_gpu_drain_error({mangle_dace_state_struct_name(fname)} *__state);\n"
            )
            gpu_drain_call = "    __dace_gpu_drain_error(__state);\n"

        exception_reset = ""
        if self._has_exceptions:
            exception_reset = "    __state->exception.reset();\n"
            callsite_stream.write(
                f"""
DACE_EXPORTED const dace::ProgramException *__dace_get_exception({mangle_dace_state_struct_name(fname)} *__state)
{{
    return &__state->exception;
}}""",
                sdfg,
            )
        if self.shared_arrays:
            callsite_stream.write(
                f"""
DACE_EXPORTED int __dace_share_array({mangle_dace_state_struct_name(fname)} *__state, void *address, void (*release)(void *), void **begin, std::size_t *alignment)
{{
    return __state->shared_arrays.share(address, release, begin, alignment);
}}

DACE_EXPORTED void __dace_free_array(void *array, std::size_t alignment)
{{
    dace::SharedArrays::free(array, alignment);
}}""",
                sdfg,
            )

        callsite_stream.write(
            f"""
{gpu_drain_decl}DACE_EXPORTED void __program_{fname}({mangle_dace_state_struct_name(fname)} *__state{params_comma})
{{
{gpu_drain_call}{exception_reset}    __program_{fname}_internal(__state{paramnames_comma});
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

        callsite_stream.write(cflow.control_flow_region_to_code(sdfg, dispatch_state, self, sdfg.symbols), sdfg)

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

    def _reference_aliases(self, sources: dict[str, set[Memlet | nodes.CodeNode]]) -> dict[str, set[str]]:
        """
        Invert :class:`~dace.transformation.passes.analysis.FindReferenceSources`
        into a map from each container to the references that may point at its
        storage.

        A reference set makes a reference alias the source's storage, so every
        access to the reference is an access to the source. Allocation analysis
        reasons over access nodes, which do not record that relationship: a
        transient set into a reference inside a branch appears in that branch
        only, and is therefore freed at its end -- while the reference still
        points at it and is read after the join. Counting the reference's
        occurrences as occurrences of the source keeps the source allocated for
        as long as anything can reach its memory.

        Chains (a reference set from another reference) are followed here to a
        fixed point rather than through the pass's ``recursive`` property, which
        dereferences ``.data`` on sources that may be code nodes.

        :param sources: One SDFG's entry of the pass result: reference name ->
                        the memlets (or code nodes) that set it.
        :return: Source container name -> names of the references aliasing it.
        """
        direct: dict[str, set[str]] = collections.defaultdict(set)
        for reference, reference_sources in sources.items():
            for source in reference_sources:
                # A reference set by a tasklet points at memory this SDFG does
                # not own, so no container's lifetime can cover it.
                if isinstance(source, nodes.CodeNode) or source.data is None:
                    continue
                direct[source.data].add(reference)

        aliases = {source: set(references) for source, references in direct.items()}
        changed = True
        while changed:
            changed = False
            for source, references in aliases.items():
                extended = set(references)
                for reference in references:
                    extended |= direct.get(reference, set())
                if extended != references:
                    aliases[source] = extended
                    changed = True
        return aliases

    def determine_allocation_lifetime(self, top_sdfg: SDFG):
        """
        Determines where (at which scope/state/SDFG) each data descriptor will be allocated/deallocated.

        :param top_sdfg: The top-level SDFG to determine for.
        """
        # Gather shared transients, free symbols, and first/last appearance
        shared_transients = {}
        fsyms = {}
        reference_aliases: dict[int, dict[str, set[str]]] = {}
        reference_sources = FindReferenceSources().apply_pass(top_sdfg, {})
        access_instances: dict[int, dict[str, list[tuple[SDFGState, nodes.AccessNode]]]] = {}
        code_instances: dict[int, dict[str, list[tuple[SDFGState, nodes.Node]]]] = {}
        dom_cache: dict[ControlFlowRegion, tuple[DominatorTree, DominatorTree, object]] = {}
        for sdfg in top_sdfg.all_sdfgs_recursive():
            # A structure is allocated together with its members, so using a member is a use of the structure
            shared_transients[sdfg.cfg_id] = {
                name.split(".")[0] for name in sdfg.shared_transients(check_toplevel=False, include_nested_data=True)
            }
            fsyms[sdfg.cfg_id] = self.symbols_and_constants(sdfg)
            reference_aliases[sdfg.cfg_id] = self._reference_aliases(reference_sources.get(sdfg.cfg_id, {}))

            #############################################
            # Look for all states in which a scope-allocated array is used in
            instances: dict[str, list[tuple[SDFGState, nodes.AccessNode]]] = collections.defaultdict(list)
            code_uses: dict[str, list[tuple[SDFGState, nodes.Node]]] = collections.defaultdict(list)
            array_names = set(sdfg.arrays.keys())
            # A use with no access node of its own is stood in for by an access node that is in no state; a view's
            # pointer comes from its viewed edge, so a view is never stood in for
            standin_names = {n for n in array_names if not isinstance(sdfg.arrays[n], data.View)}
            # Iterate topologically to get state-order
            for state in cfg_analysis.blockorder_topological_sort(sdfg, ignore_nonstate_blocks=True):
                for node in state.data_nodes():
                    if node.data in sdfg.arrays and node.data != node.root_data:
                        if node.root_data in standin_names:
                            instances[node.root_data].append((state, nodes.AccessNode(node.root_data)))
                    elif node.data in array_names:
                        instances[node.data].append((state, node))

                # A code node may name a container in its code alone (no connector, memlet or access node)
                for node in state.nodes():
                    if not isinstance(node, nodes.CodeNode):
                        continue
                    for used in sorted({name.split(".")[0] for name in node.free_symbols & standin_names}):
                        instances[used].append((state, nodes.AccessNode(used)))
                        code_uses[used].append((state, node))

                # Look in the surrounding edges for usage
                edge_fsyms: set[str] = set()
                for e in state.parent_graph.all_edges(state):
                    edge_fsyms |= e.data.free_symbols
                for edge_array in sorted({name.split(".")[0] for name in edge_fsyms & standin_names}):
                    instances[edge_array].append((state, nodes.AccessNode(edge_array)))
            #############################################

            access_instances[sdfg.cfg_id] = instances
            code_instances[sdfg.cfg_id] = code_uses

        # Per-SDFG information for scope-lifetime arrays, computed on first use
        control_flow_symbols: dict[int, set[str]] = {}
        root_data_accesses: dict[int, dict[str, dict[SDFGState, list[nodes.AccessNode]]]] = {}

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

                if sdfg.cfg_id not in control_flow_symbols:
                    # Symbols used by inter-state edges and loop / conditional block conditions etc., and the access
                    # nodes of each data container (by state), are shared by all arrays of the SDFG.
                    cf_syms: set[str] = set()
                    for isedge in sdfg.all_interstate_edges():
                        cf_syms |= self.free_symbols(isedge.data)
                    for cfg in sdfg.all_control_flow_regions():
                        cf_syms |= cfg.used_symbols(all_symbols=True, with_contents=False)
                    control_flow_symbols[sdfg.cfg_id] = {str(sym).split(".")[0] for sym in cf_syms}
                    accesses: dict[str, dict[SDFGState, list[nodes.AccessNode]]] = collections.defaultdict(dict)
                    for state in sdfg.states():
                        for node in state.nodes():
                            if isinstance(node, nodes.AccessNode):
                                accesses[node.root_data].setdefault(state, []).append(node)
                    root_data_accesses[sdfg.cfg_id] = accesses

                # Does the array appear in inter-state edges or loop / conditional block conditions etc.?
                multistate = name in control_flow_symbols[sdfg.cfg_id]

                # Code nodes naming the container in their code are uses as well, and so are accesses through a reference
                # to it: a transient set into a reference in a branch must outlive reads of the reference after the join
                state_uses: dict[SDFGState, list[nodes.Node]] = {}
                for used in (name, *reference_aliases[sdfg.cfg_id].get(name, ())):
                    for state, state_accesses in root_data_accesses[sdfg.cfg_id].get(used, {}).items():
                        state_uses.setdefault(state, []).extend(state_accesses)
                for state, node in code_instances[sdfg.cfg_id].get(name, []):
                    state_uses.setdefault(state, []).append(node)
                for state, state_accesses in state_uses.items():
                    if multistate:
                        break
                    sdict = state.scope_dict()
                    for node in state_accesses:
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
                changing_sizes = {str(s) for s in desc.free_symbols} - set(fsyms[sdfg.cfg_id])
                used_names = (name, *reference_aliases[sdfg.cfg_id].get(name, ()))
                states = dtypes.deduplicate(
                    [state for used in used_names for state, _ in access_instances[sdfg.cfg_id].get(used, [])]
                )
                block = None
                if is_automatic:
                    if not changing_sizes:
                        if any(in_cycle(state) for state in states):
                            curscope = sdfg
                    else:
                        loops = [
                            b for b in blocks_with_constant_size(states, changing_sizes) if isinstance(b, LoopRegion)
                        ]
                        if loops:
                            block = loops[-1]
                        elif in_unstructured_loop(states, changing_sizes):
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
                        # Allocating in a region is the same as allocating just before the next inner region
                        candidates = blocks_with_constant_size(states, changing_sizes)
                        if level > len(candidates):
                            level = len(candidates)
                            symbols = ", ".join(sorted(changing_sizes))
                            warn_adjusted_lifetime(name, desc, f"its size changes in the region (symbols: {symbols})")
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
                or utils.is_nonfree_sym_dependent(first_node_instance, desc, first_state_instance, fsymbols)
            ):
                # Allocate in first State, deallocate in last State
                if first_state_instance != last_state_instance:
                    # If any state is not reachable from first state, find common denominators in the form of
                    # dominator and postdominator.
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

                    curscope = allocation_block(first_block, desc, access_states)
                    alloc_state = curscope if isinstance(curscope, SDFGState) else first_state_instance
                    self.to_allocate[curscope].append((sdfg, alloc_state, first_node_instance, False, True, False))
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
        for tsdfg, state, node, declare, allocate, _ in self.to_allocate[scope]:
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

    def deallocate_arrays_on_jump(
        self, jump: ControlFlowBlock, function_stream: CodeIOStream, callsite_stream: CodeIOStream
    ) -> None:
        """
        Dispatches deallocation of all arrays that are allocated when control flow reaches a jump, and that would be
        deallocated in the blocks that the jump skips. Arrays that are deallocated at the end of the SDFG are not
        included, as every jump ends up there.

        :param jump: The break, continue, or return block, or a state that ends the program after an exception.
        :param function_stream: Stream to write to (global).
        :param callsite_stream: Stream to write to (at call site).
        """
        sdfg = jump.sdfg
        allocated_at: dict[str, ControlFlowBlock] = {}
        deallocated_at: dict[str, tuple[ControlFlowBlock, SDFGState, nodes.AccessNode]] = {}
        for block in sdfg.all_control_flow_blocks():
            for owner, state, node, _, allocate, deallocate in self.to_allocate.get(block, ()):
                if owner is not sdfg or isinstance(node.desc(sdfg), (data.View, data.Reference)):
                    continue
                if deallocate and block is jump:
                    allocated_at.pop(node.data, None)
                    continue  # A state deallocates its arrays before the jump
                if allocate:
                    allocated_at[node.data] = block
                if deallocate:
                    deallocated_at[node.data] = (block, state, node)

        # The code after the jump still uses the arrays
        with self._dispatcher.declared_arrays.preserved():
            for name, (block, state, node) in deallocated_at.items():
                if is_allocated_at_jump(jump, allocated_at[name], block):
                    self._dispatcher.dispatch_deallocate(
                        sdfg,
                        state.parent_graph,
                        state,
                        state.block_id,
                        node,
                        node.desc(sdfg),
                        function_stream,
                        callsite_stream,
                    )

    def may_raise(self, sdfg: SDFG, node: nodes.Node) -> bool:
        """
        Whether a node can end the program with an exception: a tasklet that calls a Python function or raises an
        exception itself, or a nested SDFG with such a tasklet.

        :param sdfg: The SDFG that contains the node.
        :param node: The node.
        """
        if not self._has_exceptions:
            return False
        if isinstance(node, nodes.Tasklet):
            return node.calls_callback(sdfg)
        if isinstance(node, nodes.NestedSDFG):
            if node.sdfg not in self._may_raise:
                self._may_raise[node.sdfg] = any(self.state_may_raise(state) for state in node.sdfg.states())
            return self._may_raise[node.sdfg]
        return False

    def state_may_raise(self, state: SDFGState) -> bool:
        """Whether a node of a state can end the program with an exception (see :meth:`may_raise`)."""
        return self._has_exceptions and any(self.may_raise(state.sdfg, node) for node in state.nodes())

    def has_exit_after_exception(self, state: SDFGState, node: nodes.Node) -> bool:
        """
        Whether the control flow of the SDFG leaves it after an exception in a tasklet, so that no check is necessary: a
        return block follows the state, or a condition that uses the ``EXCEPTION_FLAG`` that the tasklet writes.
        """
        if not isinstance(node, nodes.Tasklet) or state.entry_node(node) is not None:
            return False
        if any(edge.data.data == EXCEPTION_FLAG for edge in state.out_edges(node)):
            return True
        successors = state.parent_graph.successors(state)
        return len(successors) == 1 and isinstance(successors[0], ReturnBlock)

    def needs_exit_after_exception(self, state: SDFGState) -> bool:
        """Whether a node of a state can raise an exception after which the SDFG itself does not end the program."""
        return self._has_exceptions and any(
            self.may_raise(state.sdfg, node) and not self.has_exit_after_exception(state, node)
            for node in state.nodes()
        )

    def scope_may_raise(self, state: SDFGState, entry: nodes.EntryNode) -> bool:
        """Whether a node in a scope can end the program with an exception (see :meth:`may_raise`)."""
        return self._has_exceptions and any(
            self.may_raise(state.sdfg, node) for node in state.scope_subgraph(entry, include_entry=False).nodes()
        )

    def generate_iteration_exit(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        entry: nodes.MapEntry,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        """
        Ends an iteration of a map after an exception. The other iterations check for exceptions when they start.

        :param sdfg: The SDFG that contains the map.
        :param cfg: The control flow region that contains the map.
        :param entry: The entry of the map, which must consist of loops.
        :param function_stream: Stream to write to (global).
        :param callsite_stream: Stream to write to, within the innermost loop.
        """
        callsite_stream.write(f"if ({cflow.EXCEPTION_OCCURRED}) {{", sdfg)
        with self._dispatcher.declared_arrays.preserved():  # The code after the jump still uses the arrays
            self.deallocate_arrays_in_scope(sdfg, cfg, entry, function_stream, callsite_stream)
        callsite_stream.write("continue;\n}", sdfg)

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

        # Allocate outer-level transients
        self.allocate_arrays_in_scope(sdfg, sdfg, sdfg, global_stream, callsite_stream)

        # The arguments of the top-level SDFG were computed on construction and are those that the generated function
        # signature and the targets use, so they are reused instead of traversing the whole SDFG again
        outside_symbols = self.arglist if is_top_level else set()

        # Define constants as top-level-allocated
        for cname, (ctype, _) in sdfg.constants_prop.items():
            if isinstance(ctype, data.Array):
                self.dispatcher.defined_vars.add(
                    cname, disp.DefinedType.Pointer, dtypes.pointer(ctype.dtype), read_only=True
                )
            else:
                self.dispatcher.defined_vars.add(cname, disp.DefinedType.Scalar, ctype.dtype, read_only=True)

        # Allocate inter-state variables
        global_symbols = copy.deepcopy(sdfg.symbols)
        global_symbols.update({aname: arr.dtype for aname, arr in sdfg.arrays.items()})
        interstate_symbols = {}
        for cfr in sdfg.all_control_flow_regions():
            if isinstance(cfr, LoopRegion) and cfr.loop_variable is not None and cfr.init_statement is not None:
                if not cfr.loop_variable in interstate_symbols:
                    if cfr.loop_variable in global_symbols:
                        interstate_symbols[cfr.loop_variable] = global_symbols[cfr.loop_variable]
                    else:
                        interstate_symbols[cfr.loop_variable] = loop_analysis.get_loop_variable_type(
                            cfr, global_symbols
                        )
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

        if is_top_level:
            self.function_pointers = self._hoist_persistent_pointers(sdfg, callsite_stream)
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

            # Open program function
            params = sdfg.signature(arglist=self.arglist)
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


def blocks_in_cycle(region: ControlFlowRegion, block: ControlFlowBlock) -> set[ControlFlowBlock]:
    """The blocks of a region that share a cycle with one of its blocks, or an empty set if it is in no cycle."""
    if isinstance(region, ConditionalBlock) or not any(True for _ in region.successors(block)):
        return set()
    descendants = nx.descendants(region.nx, block)
    cycle = descendants & nx.ancestors(region.nx, block)
    has_self_loop = any(successor is block for successor in region.successors(block))
    return cycle | {block} if cycle or has_self_loop else set()


def assigned_symbols(region: AbstractControlFlowRegion) -> set[str]:
    """The symbols that a region (or SDFG) assigns: on its edges, or as the variables of its loops."""
    assigned = {symbol for edge in region.all_interstate_edges() for symbol in edge.data.assignments}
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


def in_unstructured_loop(states: list[SDFGState], sizes: set[str]) -> bool:
    """
    Whether a cycle of control flow blocks (i.e., not a loop region) contains all accesses of a container, and does not
    change its size.

    :param states: The states that access the container.
    :param sizes: The symbols in the size of the container that are assigned in the SDFG.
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
                    assigned |= assigned_symbols(other)
            return not assigned & sizes
        block = region
    return False


def warn_adjusted_lifetime(name: str, desc: data.Data, reason: str) -> None:
    """Warns that a data container is allocated at a different level than its lifetime requests."""
    lifetime = str(desc.lifetime).removeprefix("AllocationLifetime.")
    if desc.lifetime.is_scope or desc.lifetime.is_region:
        lifetime = f"{desc.lifetime.name}(levels_up={desc.lifetime.levels_up})"
    warnings.warn(f'Container "{name}" cannot have the lifetime {lifetime}, using the closest one: {reason}.')


def blocks_with_constant_size(states: list[SDFGState], sizes: set[str]) -> list[ControlFlowBlock]:
    """
    Finds the blocks around all accesses of a container in which the size of the container stays the same. The container
    can be allocated just before each of these blocks, but not before the blocks around them, which change the size.

    :param states: The states that access the container.
    :param sizes: The symbols in the size of the container that are assigned in the SDFG.
    :return: The blocks, starting with the innermost.
    """
    if not sizes <= assigned_symbols(states[0].sdfg):
        return []  # A symbol has no value before the blocks
    result = []
    for block in cfg_analysis.blocks_around(states):
        if assigned_symbols(block) & sizes:
            break
        result.append(block)
    return result


def regions_left_by_jump(jump: ControlFlowBlock) -> list[ControlFlowRegion]:
    """
    The control flow regions whose remaining blocks a jump skips, innermost first. Return blocks, and states that raise an
    exception, leave the SDFG.
    """
    regions = [jump.parent_graph]
    while not isinstance(regions[-1], SDFG) and (
        not isinstance(jump, (BreakBlock, ContinueBlock)) or not isinstance(regions[-1], LoopRegion)
    ):
        regions.append(regions[-1].parent_graph)
    return regions


def block_in_region(region: ControlFlowRegion, inner: ControlFlowBlock) -> ControlFlowBlock:
    """The block of ``region`` that is or contains the block ``inner``."""
    while inner.parent_graph is not region:
        inner = inner.parent_graph
    return inner


def is_allocated_at_jump(jump: ControlFlowBlock, first: ControlFlowBlock, last: ControlFlowBlock) -> bool:
    """
    Whether a container is allocated when control flow reaches a jump that skips its deallocation.

    :param jump: The break, continue, or return block.
    :param first: The block that allocates the container on entry.
    :param last: The block that deallocates the container on exit. In its region, it post-dominates the block that is or
                 contains ``first``, which in turn dominates it (see :func:`paired_allocation_blocks`).
    """
    region = last.parent_graph
    if not any(region is left for left in regions_left_by_jump(jump)):
        return False  # The jump stays in the region, or is not in it
    allocation, jump_block = block_in_region(region, first), block_in_region(region, jump)
    while allocation is jump_block:
        if allocation is first:
            return True
        region = allocation
        allocation, jump_block = block_in_region(region, first), block_in_region(region, jump)

    # Search for a path from the allocation to the jump on which the container is not deallocated
    visited, stack = {allocation}, [allocation]
    while stack:
        block = stack.pop()
        if block is jump_block:
            return True
        if block is last:
            continue
        for successor in block.parent_graph.successors(block):
            if successor not in visited:
                visited.add(successor)
                stack.append(successor)
    return False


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
