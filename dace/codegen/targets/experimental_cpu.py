# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Experimental readable CPU code generator (``compiler.cpu.implementation = experimental_readable``).

Tasklets whose connectors ``InlineTaskletConnectors`` inlined access arrays directly, through one
``<array>_idx(...)`` index function per array. GPU kernels emit their tasklets through this generator too.
"""

import ast
import re

import numpy
from pygments.lexers import CppLexer
from pygments.token import Token

from dace import data as dt
from dace import dtypes, symbolic
from dace.codegen import cppunparse
from dace.codegen.codeobject import CODE_ANNOTATION
from dace.codegen.common import sym2cpp
from dace.codegen.dispatcher import DefinedType
from dace.codegen.targets import cpp
from dace.codegen.targets.cpu import CPUCodeGen
from dace.config import Config
from dace.frontend.python import astutils
from dace.frontend.python.astutils import rname
from dace.properties import CodeBlock
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.replace import tokenize_cpp
from dace.sdfg.state import AbstractControlFlowRegion, LoopRegion
from dace.sdfg.utils import dynamic_map_inputs
from dace.utils import find_new_name

# Host+device callable helpers usable in constant expressions; a constant size folds with ``consteval``
INDEX_FUNCTION_QUALIFIER = "static DACE_HDFI constexpr"
SIZE_CONSTEVAL_QUALIFIER = "static DACE_HDFI consteval"
# Declarator punctuation declared_identifiers looks through (``double *p``, ``std::vector<double> v``)
DECLARATOR_TOKENS = frozenset({"*", "&", ">"})
INCLUDE_LINE = re.compile(r"^\s*#\s*include\s")
PREPROCESSOR_IF = re.compile(r"^\s*#\s*if")
PREPROCESSOR_ENDIF = re.compile(r"^\s*#\s*endif")


def counter_init_assigns_only(loop: LoopRegion) -> bool:
    """Whether ``loop``'s init statement is exactly ``<loop_variable> = <expr>``."""
    code = loop.init_statement.code
    if not isinstance(code, list) or len(code) != 1:
        return False
    stmt = code[0]
    return (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == loop.loop_variable
    )


def counter_used_outside_loop(name: str, loop: LoopRegion, sdfg: SDFG) -> bool:
    """Whether ``name`` is used outside ``loop``: a LoopRegion leaks its counter's final value.

    Regions are asked without contents (those come as their own blocks), states with them.
    """
    inside = {id(loop)} | {id(block) for block in loop.all_control_flow_blocks()}
    for block in sdfg.all_control_flow_blocks():
        if id(block) in inside:
            continue
        with_contents = not isinstance(block, AbstractControlFlowRegion)
        if name in block.used_symbols(all_symbols=True, with_contents=with_contents):
            return True
    inside_edges = {id(edge) for edge in loop.all_interstate_edges()}
    for edge in sdfg.all_interstate_edges():
        if id(edge) in inside_edges:
            continue
        if name in edge.data.free_symbols or name in edge.data.assignments:
            return True
    # A descriptor whose shape/strides mention the counter is materialised outside the loop.
    for desc in sdfg.arrays.values():
        if name in {str(s) for s in desc.free_symbols}:
            return True
    return False


def loop_local_counter_ctype(name: str, dtype: dtypes.typeclass, sdfg: SDFG) -> str | None:
    """C++ type to declare a counter in its ``for``-init clause, or ``None`` to keep it hoisted."""
    owners = [
        cfr
        for cfr in sdfg.all_control_flow_regions()
        if isinstance(cfr, LoopRegion) and cfr.loop_variable == name and cfr.init_statement is not None
    ]
    if len(owners) != 1:
        return None
    loop = owners[0]
    if loop.inverted or not counter_init_assigns_only(loop) or counter_used_outside_loop(name, loop, sdfg):
        return None
    if loop_variable_in_instrument_conditions(loop, name):
        return None
    return dtype.ctype


def loop_variable_in_instrument_conditions(loop: LoopRegion, name: str) -> bool:
    """Whether instrumentation code emitted outside ``loop`` may reference ``name``."""
    sdfg = loop.sdfg
    name_re = re.compile(r"\b" + re.escape(name) + r"\b")
    for node, parent in sdfg.all_nodes_recursive():
        if not isinstance(node, nodes.AccessNode):
            continue
        cond = node.instrument_condition
        if isinstance(cond, CodeBlock) and cond.as_string and name_re.search(cond.as_string):
            return True
    for state in sdfg.states():
        sym_instr = state.symbol_instrument
        if sym_instr != dtypes.DataInstrumentationType.No_Instrumentation and name in state.defined_symbols():
            return True
        sym_cond = state.symbol_instrument_condition
        if isinstance(sym_cond, CodeBlock) and sym_cond.as_string and name_re.search(sym_cond.as_string):
            return True
    return False


def size_qualifier(is_constant: bool) -> str:
    """``consteval`` for a constant ``<array>_size`` under C++20, else ``constexpr``."""
    if not is_constant:
        return INDEX_FUNCTION_QUALIFIER
    standard = int(str(Config.get("compiler", "cpp_standard")).strip())
    return SIZE_CONSTEVAL_QUALIFIER if standard >= 20 else INDEX_FUNCTION_QUALIFIER


def format_index_access(ptrname: str, fnname: str, indices: list[str], extra: list[str]) -> str:
    call_args = [sym2cpp(symbolic.pystr_to_symbolic(ix)) for ix in indices] + list(extra)
    return "%s[%s(%s)]" % (ptrname, fnname, ", ".join(call_args))


def parenthesized_ptr(expr: str) -> str:
    """Parenthesizes a pointer expression spliced for a connector, so ``<conn>[i]`` binds the base."""
    return expr if expr.isidentifier() else f"({expr})"


def index_expr_nodes(slicenode: ast.AST) -> list[ast.AST]:
    return list(slicenode.elts) if isinstance(slicenode, ast.Tuple) else [slicenode]


def deduplicate_includes(code: str) -> str:
    """Drops repeated ``#include`` lines outside preprocessor conditionals, keeping the first of each."""
    seen: set[str] = set()
    depth = 0
    kept: list[str] = []
    for line in code.split("\n"):
        if PREPROCESSOR_IF.match(line):
            depth += 1
        elif PREPROCESSOR_ENDIF.match(line):
            depth = max(depth - 1, 0)
        elif depth == 0 and INCLUDE_LINE.match(line):
            key = CODE_ANNOTATION.sub("", line).strip()
            if key in seen:
                continue
            seen.add(key)
        kept.append(line)
    return "\n".join(kept)


# Not registered as a target: ``codegen.lower_and_generate_code`` selects it explicitly
class ExperimentalCPUCodeGen(CPUCodeGen):
    def __init__(self, frame, sdfg):
        super().__init__(frame, sdfg)
        # Helper name -> C++ definition, for ``<array>_idx`` and ``<array>_size`` helpers
        self.index_functions: dict[str, str] = {}
        self.size_functions: dict[str, str] = {}
        # Output file key -> helper names already written to it
        self.emitted_functions: dict[int, set[str]] = {}
        # (base name, signature) -> helper name, so same-named arrays of different shape get distinct helpers
        self.helper_names: dict[tuple, str] = {}
        self.program_sdfg = sdfg
        self.program_names: set[str] | None = None
        self.body_declarations: dict[int, set[str]] = {}
        # id(C++ tasklet) -> {connector: inlined access}
        self.cpp_inline: dict[int, dict[str, str]] = {}
        # id(writing tasklet) -> (scalar name, C++ type), for definitions fused into the write
        self.const_scalar_definitions: dict[int, tuple[str, str]] = {}

    def emit_interstate_variable_declaration(self, name, dtype, callsite_stream, sdfg):
        local_ctype = loop_local_counter_ctype(name, dtype, sdfg)
        if local_ctype is not None:
            self._frame.loop_local_counters[(sdfg.cfg_id, name)] = local_ctype
            self._frame.dispatcher.defined_vars.add(name, DefinedType.Scalar, local_ctype)
            return
        super().emit_interstate_variable_declaration(name, dtype, callsite_stream, sdfg)

    def get_generated_codeobjects(self):
        objects = super().get_generated_codeobjects()
        for obj in objects:
            obj.code = deduplicate_includes(obj.code)
        return objects

    def map_scope_needs_brace(self, sdfg, state_dfg, node: nodes.MapEntry) -> bool:
        # Dynamic map inputs, a persistent thread id and timers are declared ahead of the loops
        return bool(
            dynamic_map_inputs(state_dfg, node)
            or node.map.schedule == dtypes.ScheduleType.CPU_Persistent
            or node.map.instrument != dtypes.InstrumentationType.No_Instrumentation
        )

    def make_keyword_remover(self, sdfg, memlets):
        return ReadableKeywordRemover(sdfg, memlets, sdfg.constants, self)

    def connector_needs_copy(self, node: nodes.CodeNode, conn: str) -> bool:
        if not isinstance(node, nodes.Tasklet):
            return True
        if node.language == dtypes.Language.CPP:
            return conn not in self.cpp_inline.get(id(node), {})
        if node.language != dtypes.Language.Python:
            return True
        # InlineTaskletConnectors rewrote inlined connectors out of the body
        return any(isinstance(n, ast.Name) and n.id == conn for stmt in node.code.code for n in ast.walk(stmt))

    def _generate_Tasklet(self, sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream, codegen=None):
        # Before the base generator asks connector_needs_copy
        if isinstance(node, nodes.Tasklet) and node.language == dtypes.Language.CPP:
            state_dfg = cfg.nodes()[state_id]
            self.cpp_inline[id(node)] = self.compute_cpp_inline(sdfg, state_dfg, node)
        super()._generate_Tasklet(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream, codegen)
        self.flush_generated_functions(function_stream, cfg, state_id, node)

    def _generate_AITasklet(self, sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream, codegen=None):
        super()._generate_AITasklet(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream, codegen)
        self.flush_generated_functions(function_stream, cfg, state_id, node)

    def tasklet_body_comment(self, node) -> str:
        return ""

    def tasklet_body_open_marker(self, node) -> str:
        return ""

    def tasklet_body_close_marker(self, node) -> str:
        return ""

    def emit_tasklet_body_block(self, callsite_stream, cfg, state_id, node, inner_body, postamble, has_locals) -> None:
        # A connector-free single assignment is one brace-free line; anything else keeps its scope
        definition = self.const_scalar_definitions.pop(id(node), None)
        if not has_locals and self.single_statement_body(node):
            # The label comment goes before the stream's annotation and ends the line
            line = CODE_ANNOTATION.sub("", inner_body).strip()
            if line:
                if definition is not None:
                    name, ctype = definition
                    if re.match(r"%s\s*=[^=]" % re.escape(name), line):
                        line = "const %s %s" % (ctype, line)
                    else:
                        callsite_stream.write("%s %s;" % (ctype, name), cfg, state_id, node)
                callsite_stream.write("%s  // %s\n" % (line, node.label), cfg, state_id, node)
                return
        if definition is not None:
            name, ctype = definition
            callsite_stream.write("%s %s;" % (ctype, name), cfg, state_id, node)
        callsite_stream.write("{  // %s" % node.label, cfg, state_id, node)
        callsite_stream.write(inner_body, cfg, state_id, node)
        callsite_stream.write(postamble)
        callsite_stream.write("}", cfg, state_id, node)

    def single_statement_body(self, node) -> bool:
        if not isinstance(node, nodes.Tasklet) or node.language != dtypes.Language.Python:
            return False
        stmts = node.code.code
        return len(stmts) == 1 and isinstance(stmts[0], (ast.Assign, ast.AugAssign))

    def rewrite_cpp_tasklet_body(self, node, sdfg, state_dfg) -> str:
        """The C++ body with inlined connectors replaced; lexed, so literals and comments stay."""
        body = node.code.as_string
        inline = self.cpp_inline.get(id(node))
        if not inline:
            return body
        return "".join(
            inline[value] if tok_type in Token.Name and value in inline else value
            for tok_type, value in CppLexer().get_tokens(body)
        )

    def compute_cpp_inline(self, sdfg, state_dfg, node) -> dict[str, str]:
        """``{connector: C++ access}`` for each connector of a C++ tasklet that can be inlined."""
        # The lexer folds a directive (``#pragma omp ... reduction(+:_out[0])``) into one token: keep the copies
        if re.search(r"(?m)^[ \t]*#", node.code.as_string):
            return {}
        in_map: dict[str, str] = {}
        out_map: dict[str, str] = {}
        in_edges = {}
        out_edges = {}
        for edge in state_dfg.in_edges(node):
            access = self.cpp_connector_access(sdfg, state_dfg, node, edge, is_output=False)
            if access is not None:
                in_map[edge.dst_conn] = access
                in_edges[edge.dst_conn] = edge
        for edge in state_dfg.out_edges(node):
            access = self.cpp_connector_access(sdfg, state_dfg, node, edge, is_output=True)
            if access is not None:
                out_map[edge.src_conn] = access
                out_edges[edge.src_conn] = edge

        # An in/out connector is inlined only if both sides resolve to the same access
        inout = set(node.in_connectors) & set(node.out_connectors)
        inline: dict[str, str] = {}
        for name in dict.fromkeys((*in_map, *out_map)):
            if name in inout:
                if name in in_map and name in out_map and in_map[name] == out_map[name]:
                    inline[name] = in_map[name]
            else:
                inline[name] = in_map.get(name, out_map.get(name))

        self.drop_captured_inlines(node, inline)

        # The skipped copy dispatch is what marks its target as used (e.g. CUDA setup for a cudaMemcpy)
        for name in inline:
            if name in in_edges:
                self.register_inlined_copy_target(sdfg, state_dfg, node, in_edges[name], is_output=False)
            if name in out_edges:
                self.register_inlined_copy_target(sdfg, state_dfg, node, out_edges[name], is_output=True)
        return inline

    def drop_captured_inlines(self, node, inline: dict[str, str]) -> None:
        """Drops each connector whose access names a local the body declares (``tblis_tensor A``).

        Dropping one puts its name back into the body, hence the fixpoint.
        """
        if not inline:
            return
        declared = self.declared_identifiers(node)
        while True:
            occupied = declared - set(inline)
            captured = [c for c, access in inline.items() if not occupied.isdisjoint(tokenize_cpp.findall(access))]
            if not captured:
                return
            for conn in captured:
                del inline[conn]

    def declared_identifiers(self, node) -> set[str]:
        """Names the C++ body declares: an identifier after a keyword, an identifier, or a declarator comma.

        Over-approximates (``a * b`` reads as a declaration): a false positive only keeps a copy.
        """
        key = id(node)
        cached = self.body_declarations.get(key)
        if cached is not None:
            return cached
        declared: set[str] = set()
        previous = None  # last significant token, with the declarator punctuation skipped
        in_declarator_list = False
        for token_type, value in CppLexer().get_tokens(node.code.as_string):
            if token_type in Token.Text or token_type in Token.Comment or value in DECLARATOR_TOKENS:
                continue
            if token_type in Token.Name:
                if previous is not None and (
                    previous[0] in Token.Keyword
                    or previous[0] in Token.Name
                    or (in_declarator_list and previous[1] == ",")
                ):
                    declared.add(value)
                    in_declarator_list = True
                else:
                    in_declarator_list = False
            elif value != ",":
                in_declarator_list = False
            previous = (token_type, value)
        self.body_declarations[key] = declared
        return declared

    def register_inlined_copy_target(self, sdfg, state_dfg, node, edge, is_output: bool) -> None:
        if is_output:
            src_node, dst_node = node, state_dfg.memlet_path(edge)[-1].dst
        else:
            src_node, dst_node = state_dfg.memlet_path(edge)[0].src, node
        target = self._dispatcher.get_copy_dispatcher(src_node, dst_node, edge, sdfg, state_dfg)
        if target is not None:
            self._dispatcher.used_targets.add(target)

    def cpp_connector_access(self, sdfg, state_dfg, node, edge, is_output: bool) -> str | None:
        """C++ access for one C++-tasklet connector, or None to keep its copy."""
        conn = edge.src_conn if is_output else edge.dst_conn
        memlet = edge.data
        if not conn or memlet.data not in sdfg.arrays or memlet.wcr is not None:
            return None
        path = state_dfg.memlet_path(edge)
        if not isinstance(path[-1].dst if is_output else path[0].src, nodes.AccessNode):
            return None
        desc = sdfg.arrays[memlet.data]
        # Plain flat-indexed data only (views included)
        if isinstance(desc, (dt.Reference, dt.ContainerArray)) or not isinstance(desc, (dt.Array, dt.Scalar)):
            return None
        subset = memlet.subset
        conntype = node.out_connectors[conn] if is_output else node.in_connectors[conn]

        # A pointer connector is the base pointer of the subset
        if isinstance(conntype, dtypes.pointer) or subset.num_elements() != 1:
            ptrname = self.ptr(memlet.data, desc, sdfg)
            try:
                defined_type, _ = self._dispatcher.defined_vars.get(ptrname)
            except KeyError:
                defined_type = None
            if defined_type is not None:
                return parenthesized_ptr(cpp.cpp_ptr_expr(sdfg, memlet, defined_type, codegen=self))
            offset = cpp.cpp_offset_expr(desc, subset)
            return ptrname if offset == "0" else parenthesized_ptr("%s + %s" % (ptrname, offset))

        indices = [str(rng[0]) for rng in subset.ranges]
        info = self.array_index_access(sdfg, desc, memlet.data)
        if info is None:
            return self.ptr(memlet.data, desc, sdfg)
        ptrname, fnname, ndim, extra = info
        if len(indices) != ndim:
            return None
        return format_index_access(ptrname, fnname, indices, extra)

    def const_scalar_writer(self, sdfg, dfg, node, nodedesc, declaration_stream, allocation_stream):
        """The tasklet whose single write, in one state and scope with only tasklet neighbors, defines the scalar."""
        if type(nodedesc) is not dt.Scalar or "." in node.data:
            return None
        if (
            not nodedesc.transient
            or nodedesc.lifetime != dtypes.AllocationLifetime.Scope
            or nodedesc.storage
            not in (dtypes.StorageType.Register, dtypes.StorageType.Default, dtypes.StorageType.CPU_Heap)
            or node.setzero
            or declaration_stream is not allocation_stream
            or node.data in sdfg.constants_prop
            or not isinstance(dfg, SDFGState)
        ):
            return None
        state: SDFGState = dfg
        name = node.data
        if any(
            isinstance(other_node, nodes.AccessNode) and other_node.root_data == name and other_state is not state
            for other_node, other_state in sdfg.all_nodes_recursive()
        ):
            return None
        if any(name in (edge.data.free_symbols | edge.data.read_symbols()) for edge in sdfg.all_interstate_edges()):
            return None
        if any(
            name in region.used_symbols(all_symbols=True, with_contents=False)
            for region in sdfg.all_control_flow_regions()
        ):
            return None
        access_nodes = [access for access in state.data_nodes() if access.data == name]
        writes = [edge for access in access_nodes for edge in state.in_edges(access) if not edge.data.is_empty()]
        if len(writes) != 1 or writes[0].data.wcr is not None:
            return None
        writer = writes[0].src
        if not isinstance(writer, nodes.Tasklet) or state.out_degree(writer) != 1:
            return None
        scope_dict = state.scope_dict()
        scope = scope_dict[writer]
        for access in access_nodes:
            if scope_dict[access] is not scope:
                return None
            if state.in_degree(access) == 0 and state.out_degree(access) > 0:
                return None
            for edge in state.all_edges(access):
                neighbor = edge.dst if edge.src is access else edge.src
                if not isinstance(neighbor, nodes.Tasklet) or scope_dict[neighbor] is not scope:
                    return None
        return writer

    def allocate_array(
        self,
        sdfg,
        cfg,
        dfg,
        state_id,
        node,
        nodedesc,
        function_stream,
        declaration_stream,
        allocation_stream,
        allocate_nested_data: bool = True,
    ):
        writer = self.const_scalar_writer(sdfg, dfg, node, nodedesc, declaration_stream, allocation_stream)
        if writer is None:
            super().allocate_array(
                sdfg,
                cfg,
                dfg,
                state_id,
                node,
                nodedesc,
                function_stream,
                declaration_stream,
                allocation_stream,
                allocate_nested_data,
            )
        else:
            name = self.ptr(node.data, nodedesc, sdfg)
            if not self._dispatcher.defined_vars.has(name):
                self.const_scalar_definitions[id(writer)] = (name, nodedesc.dtype.ctype)
                self._dispatcher.defined_vars.add(name, DefinedType.Scalar, nodedesc.dtype.ctype)
        # heap_alloc_stmt may have registered an ``<array>_size`` helper
        self.flush_generated_functions(function_stream, cfg, state_id, node)

    def fused_heap_declarator(
        self, sdfg, name: str, nodedesc: dt.Data, arrsize, declared: bool, declaration_stream, allocation_stream
    ) -> str | None:
        """``T* __restrict__ p`` when declaration and allocation share one scope.

        Not when already declared in an outer scope, nor for state-struct pointers (Persistent/External
        lifetimes get two streams): a fused definition would shadow them.
        """
        if declared or declaration_stream is not allocation_stream:
            return None
        return self.array_pointer_declarator(name, nodedesc)

    def array_pointer_declarator(self, name: str, nodedesc: dt.Data) -> str:
        restrict = "" if nodedesc.may_alias else "__restrict__ "
        return "%s* %s%s" % (nodedesc.dtype.ctype, restrict, name)

    def heap_alloc_stmt(
        self,
        alloc_name: str,
        ctype: str,
        arrsize: str,
        alignment: int = 0,
        sdfg: SDFG | None = None,
        nodedesc: dt.Data | None = None,
        data_name: str | None = None,
    ) -> str:
        count = arrsize
        if sdfg is not None and nodedesc is not None and data_name is not None:
            registered = self.register_size_function(data_name, nodedesc)
            if registered is not None:
                fnname, call_args = registered
                count = "%s(%s)" % (fnname, ", ".join(call_args))
        return super().heap_alloc_stmt(alloc_name, ctype, count, alignment, sdfg, nodedesc, data_name)

    def flush_generated_functions(self, function_stream, cfg, state_id, node) -> None:
        # Once per output file: a delegating GPU generator owns the device file
        file_key = id(self) if self.calling_codegen is self else id(self.calling_codegen)
        emitted = self.emitted_functions.setdefault(file_key, set())
        for registry in (self.index_functions, self.size_functions):
            for name, defn in registry.items():
                if name in emitted:
                    continue
                function_stream.write(defn + "\n", cfg, state_id, node)
                emitted.add(name)

    def array_index_access(self, sdfg, desc, data_name: str):
        """``(ptrname, fnname, ndim, extra_syms)`` of the ``<array>_idx`` helper, or None for a by-value scalar."""
        ptrname = self.ptr(data_name, desc, sdfg)
        if self.is_value_scalar(ptrname, desc):
            return None
        ndim = len(desc.shape)
        fnname, extra_syms = self.register_index_function(data_name, desc)
        return (ptrname, fnname, ndim, extra_syms)

    def is_value_scalar(self, ptrname: str, desc) -> bool:
        """Whether ``ptrname`` is emitted as a C++ value rather than a pointer."""
        for registry in (self._dispatcher.defined_vars, self._dispatcher.declared_arrays):
            if registry.has(ptrname):
                defined_type, _ = registry.get(ptrname)
                return defined_type == DefinedType.Scalar
        # Undeclared: only a GPU-global Scalar is a pointer
        return isinstance(desc, dt.Scalar) and desc.storage != dtypes.StorageType.GPU_Global

    def unshadowed_helper_name(self, fnname: str, registry: dict[str, str]) -> str:
        """``fnname``, renamed if a program name (a parameter or local at a call) would shadow it."""
        if self.program_names is None:
            self.program_names = {
                name
                for sd in self.program_sdfg.all_sdfgs_recursive()
                for names in (sd.arrays, sd.symbols, sd.constants)
                for name in names
            }
        if fnname not in self.program_names:
            return fnname
        return find_new_name(fnname, self.program_names | registry.keys())

    def register_helper(
        self, registry: dict[str, str], base: str, suffix: str, sig: tuple, qualifier: str, params: list[str], body: str
    ) -> str:
        """Registers the ``<base><suffix>`` helper once per signature and returns its name."""
        key = (base, suffix, sig)
        if key in self.helper_names:
            return self.helper_names[key]
        fnname = base + suffix
        if fnname in registry:
            fnname = "%s_%d%s" % (base, len(self.helper_names), suffix)
        fnname = self.unshadowed_helper_name(fnname, registry)
        self.helper_names[key] = fnname
        args = ", ".join("int64_t " + p for p in params)
        registry[fnname] = "%s int64_t %s(%s) { return %s; }" % (qualifier, fnname, args, body)
        return fnname

    def register_index_function(self, data_name: str, desc: dt.Data) -> tuple[str, list[str]]:
        """``(name, extra symbols)`` of the ``<name>_idx`` helper of ``data_name``."""
        ndim = len(desc.shape)
        dim_syms = [symbolic.symbol("__d%d" % i) for i in range(ndim)]
        strides = [symbolic.pystr_to_symbolic(str(s)) for s in desc.strides]
        offset = [symbolic.pystr_to_symbolic(str(o)) for o in desc.offset]
        flatexpr = sum(dim_syms[i] * strides[i] for i in range(ndim)) + sum(offset[i] * strides[i] for i in range(ndim))
        extra_names = sorted(str(s) for s in flatexpr.free_symbols - set(dim_syms))
        sig = (ndim, tuple(str(s) for s in desc.strides), tuple(str(o) for o in desc.offset))
        params = [str(d) for d in dim_syms] + extra_names
        fnname = self.register_helper(
            self.index_functions,
            re.sub(r"\W", "_", data_name),
            "_idx",
            sig,
            INDEX_FUNCTION_QUALIFIER,
            params,
            sym2cpp(flatexpr),
        )
        return fnname, extra_names

    def register_size_function(self, data_name: str, desc: dt.Data) -> tuple[str, list[str]] | None:
        """``(name, call args)`` of the ``<array>_size`` helper, or None for a bare symbol or data-dependent size."""
        total = symbolic.pystr_to_symbolic(str(desc.total_size))
        # A data-dependent size names a container the free-standing helper cannot see
        if total.is_Symbol or symbolic.arrays(total):
            return None
        call_args = sorted(str(s) for s in total.free_symbols)
        fnname = self.register_helper(
            self.size_functions,
            re.sub(r"\W", "_", data_name),
            "_size",
            (str(total), tuple(call_args)),
            size_qualifier(not call_args),
            call_args,
            sym2cpp(total),
        )
        return fnname, call_args


class NestedMultiDimSubscriptLowerer(ast.NodeTransformer):
    """Lowers a multi-dimensional subscript inside an index (``A[idx[i, j]]``), which sympy would turn into a tuple."""

    def __init__(self, remover: "ReadableKeywordRemover"):
        self.remover = remover

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        if isinstance(node.slice, ast.Tuple) and self.remover.is_bare_data(rname(node)):
            access = self.remover.bare_access(node)
            if access is not None:
                return ast.copy_location(ast.Name(id=access), node)
        return self.generic_visit(node)


class ReadableKeywordRemover(cpp.DaCeKeywordRemover):
    """Also lowers direct array accesses (``A[i, j]``) to ``A[A_idx(i, j)]``."""

    def __init__(self, sdfg, memlets, constants, codegen):
        super().__init__(sdfg, memlets, constants, codegen)
        # Operand text -> dtype, so the unparser can type a literal next to a ``dace::float16``
        self.operand_dtypes: dict[str, dtypes.typeclass] = {
            conn: entry[3] for conn, entry in memlets.items() if conn is not None
        }

    def is_bare_data(self, name: str) -> bool:
        return name not in self.memlets and name not in self.constants and name in self.sdfg.arrays

    def is_scalar_constant(self, name: str) -> bool:
        """A 0-d SDFG constant is a bare ``constexpr T name``: ``name[0]`` lowers to ``name``."""
        return name in self.constants and numpy.ndim(self.constants[name]) == 0

    def bare_access(self, node: ast.AST) -> str | None:
        name = rname(node)
        desc = self.sdfg.arrays[name]
        info = self.codegen.array_index_access(self.sdfg, desc, name)
        if info is None:
            return self.codegen.ptr(name, desc, self.sdfg)
        ptrname, fnname, ndim, extra_syms = info
        if not isinstance(node, ast.Subscript):
            return None
        indices = self.index_list(node.slice)
        if len(indices) != ndim:
            return None
        return format_index_access(ptrname, fnname, indices, extra_syms)

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        target_node = node.targets[-1]
        target = rname(target_node)
        if not self.is_bare_data(target):
            return super().visit_Assign(node)
        # One statement, so the unparser does not declare the target as a new ``auto``
        value = self.visit(astutils.copy_tree(node.value))
        lhs = self.bare_access(target_node)
        if lhs is None:
            return self.generic_visit(node)
        rhs = cppunparse.cppunparse(value, expr_semicolon=False, defined_symbols=self.operand_dtypes)
        plain = "%s = %s;" % (lhs, rhs)
        return self._replace_assignment(ast.Name(id=plain), node)

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        target = rname(node)
        if self.is_scalar_constant(target):
            return ast.copy_location(ast.Name(id=target), node)
        if not self.is_bare_data(target):
            return super().visit_Subscript(node)
        access = self.bare_access(node)
        if access is None:
            return self.generic_visit(node)
        self.operand_dtypes[access] = self.sdfg.arrays[target].dtype
        return ast.copy_location(ast.Name(id=access), node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        name = rname(node)
        if self.is_bare_data(name):
            desc = self.sdfg.arrays[name]
            ptrname = self.codegen.ptr(name, desc, self.sdfg)
            if self.codegen.is_value_scalar(ptrname, desc):
                self.operand_dtypes[ptrname] = desc.dtype
                return ast.copy_location(ast.Name(id=ptrname), node)
        return super().visit_Name(node)

    def index_list(self, slicenode: ast.AST) -> list[str]:
        lowerer = NestedMultiDimSubscriptLowerer(self)
        return [ast.unparse(lowerer.visit(astutils.copy_tree(e))) for e in index_expr_nodes(slicenode)]
