# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Experimental "readable" CPU code generator (``compiler.cpu.implementation = experimental_readable``).

Changes only how tasklets and array accesses are emitted: accesses go through a generated
``<array>_idx(...)`` index function (a CPF unit writes the flat offset itself unless asked for the helpers),
tasklets whose connectors ``InlineTaskletConnectors`` inlined access arrays directly, and transients that only store literals are ``constexpr`` SDFG constants
(``PromoteConstantTransients``). The GPU
generator emits device tasklets through the shared CPU instance, so this also applies inside kernels.
"""

import ast
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple, Optional

import numpy
import sympy
from pygments.lexers import CppLexer
from pygments.token import Token

from dace import cpf_lowering, dtypes, symbolic
from dace import data as dt
from dace.codegen import cppunparse
from dace.codegen.codeobject import CODE_ANNOTATION
from dace.codegen.common import emits_tree_reductions, sym2cpp
from dace.codegen.dispatcher import DefinedType
from dace.codegen.prettycode import CodeIOStream
from dace.codegen.targets import cpp
from dace.codegen.targets.cpu import (
    CPUCodeGen,
    LoopCounterIndex,
    aligned_new_value,
    loop_counter_index,
    loop_local_counter_loop,
    pointee,
    reduction_alias,
    use_aligned_operator_new,
)
from dace.config import Config
from dace.cpf_lowering import LoopClass, Reason
from dace.frontend.python import astutils
from dace.frontend.python.astutils import rname
from dace.optionals import required
from dace.ordered import OrderedSet
from dace.properties import CodeBlock
from dace.sdfg import SDFG, nodes, type_inference
from dace.sdfg import scope as sdfg_scope
from dace.sdfg.narrowing import as_basic, as_expr
from dace.sdfg.state import SDFGState
from dace.sdfg.utils import dynamic_map_inputs
from dace.transformation.passes.canonicalize.annotate_loop_kinds import MAP_DIMENSIONS, PARALLEL
from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import NESTED_REASON
from dace.utils import find_new_name

#: The pragma of a loop whose iterations run as vector lanes of one thread.
SIMD_PRAGMA = re.compile(r"^\s*#pragma omp simd\b", re.MULTILINE)
#: An array section of a thread pragma's ``reduction`` clause: ``reduction(+:h[0:M])`` -> ``h``, ``0``, ``M``.
REDUCED_SECTION = re.compile(r"#pragma omp parallel\b.*?\breduction\([^:]+:\s*(\w+)\[([^:\]]+):([^\]]+)\]")


#: The class-line note of a standalone range-privatized map (``CPUCodeGen.open_standalone_range_private``).
RANGE_PRIVATE_NOTE = (
    "; each thread holds a private copy of only the rows its chunk writes (range-private, see the lowering above), "
    "or updates the shared rows atomically where those rows are too spread, combined after the loop"
)
#: What a multi-dimensional range-privatized map's loop says in place of :data:`MAP_DIMENSIONS`.
COLLAPSED_DIMENSIONS = "the {count} parallel loops over {params} run as one loop over {counter}, which steps {params}"


def with_private_copies(text: str, header: CodeIOStream) -> str:
    """``text`` with, on its class line, what the thread pragma's array-section reduction costs: OpenMP gives every
    thread a private copy of the section and combines them after the loop, which an agent weighs against atomics."""
    sections = REDUCED_SECTION.findall(header.getvalue())
    if not sections or not text.startswith(LoopClass.PARALLEL.prefix):
        return text
    first, newline, notes = text.partition("\n")
    for name, start, length in sections:
        first += (
            f"; each thread holds a private copy of the {length} elements {name}[{start}:{length}], combined into "
            f"{name} after the loop; alt: omp atomic updates of {name}, where a copy per thread does not fit in memory"
        )
    return f"{first}{newline}{notes}"


# ``<array>_idx`` / symbolic ``<array>_size`` qualifier: host+device callable, inlined, constexpr.
INDEX_FUNCTION_QUALIFIER = "static DACE_HDFI constexpr"
# Constant ``<array>_size`` qualifier: ``consteval`` folds the extent at compile time (C++20).
SIZE_CONSTEVAL_QUALIFIER = "static DACE_HDFI consteval"
# Standalone output has no ``types.h`` defining ``DACE_HDFI``, so its host expansion is written out; nvcc warns
# about an unreferenced internal function, and a unit need not use every helper.
STANDALONE_INDEX_FUNCTION_QUALIFIER = "[[maybe_unused]] static constexpr inline"
STANDALONE_SIZE_CONSTEVAL_QUALIFIER = "[[maybe_unused]] static consteval inline"
# The same in a standalone device unit, where kernels call the helpers: nvcc admits a host ``constexpr`` function in
# device code only under ``--expt-relaxed-constexpr``, which a judge's build need not pass.
STANDALONE_DEVICE_INDEX_FUNCTION_QUALIFIER = "[[maybe_unused]] static __host__ __device__ constexpr inline"
STANDALONE_DEVICE_SIZE_CONSTEVAL_QUALIFIER = "[[maybe_unused]] static __host__ __device__ consteval inline"
# C has no constexpr functions; gcc and clang emit the same code for this and a macro at -O1 and up.
STANDALONE_C_INDEX_FUNCTION_QUALIFIER = "static inline"
# The 64-bit integer spellings a declared variable may carry.
WIDE_INTEGER_CTYPES = frozenset({"int64_t", "uint64_t", "long long", "unsigned long long", "size_t", "long"})
# Identifier tokens of code without an AST here; over-matching only costs a refusal.
IDENTIFIER_TOKENS = re.compile(r"[A-Za-z_]\w*")
# Declarator punctuation _declared_identifiers looks through (``double *p``, ``T &r``, ``vector<T> v``).
DECLARATOR_TOKENS = frozenset({"*", "&", ">"})
INCLUDE_LINE = re.compile(r"^\s*#\s*include\s")
PREPROCESSOR_IF = re.compile(r"^\s*#\s*if")
PREPROCESSOR_ENDIF = re.compile(r"^\s*#\s*endif")
# Storages of a scalar held by value in a plain brace.
VALUE_SCALAR_STORAGES = (dtypes.StorageType.Register, dtypes.StorageType.Default, dtypes.StorageType.CPU_Heap)


def scalar_decl() -> str:
    """Where a mutable scope scalar is declared, per ``codegen_params.scalar_decl``: ``eager`` (``T x;`` at the top of
    its scope), ``late`` (``T x;`` right before its first use) or ``late_fused`` (the default: ``T x = expr;``, the
    declaration is the first write, ``const T x = expr;`` when it is the only one)."""
    return Config.get("compiler", "cpu", "codegen_params", "scalar_decl")


#: A one-trip map in a thread team, which renders as thread 0's block.
THREAD_ZERO = (
    LoopClass.SEQUENTIAL.prefix
    + Reason.NOT_A_LOOP.value
    + ": the map's one iteration runs on thread 0 of the team, and the other threads wait at "
    "the barrier after it"
)
THREAD_ZERO_NOWAIT = (
    LoopClass.SEQUENTIAL.prefix
    + Reason.NOT_A_LOOP.value
    + ": the map's one iteration runs on thread 0 of the team; the other threads do not wait "
    "for it (nowait)"
)


def enclosing_parallel_map(
    sdfg: SDFG, state: SDFGState | None, node: nodes.Node | None
) -> tuple[nodes.MapEntry, str] | None:
    """The nearest map around ``node`` that runs in parallel (a thread team's loop, a GPU kernel or thread-level map),
    looking through the nested SDFGs that hold it (from ``sdfg``'s own holder when ``state`` is ``None``), and the name
    its counter has where ``node`` is: the symbol each nested SDFG on the way maps it to, "" when one maps it to none
    (the helper function of that SDFG has no such name); ``None`` if there is none."""
    parallel = (dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.CPU_Persistent, *dtypes.GPU_SCHEDULES)
    scope = state.entry_node(node) if state is not None else None
    holders: list[nodes.NestedSDFG] = []
    while True:
        while scope is None:
            holder = sdfg.parent_nsdfg_node
            if holder is None:
                return None
            holders.append(holder)
            state, sdfg = sdfg.parent, sdfg.parent_sdfg
            scope = state.entry_node(holder)
        if isinstance(scope, nodes.MapEntry) and scope.map.schedule in parallel:
            name = scope.map.params[0]
            for holder in reversed(holders):
                name = next((inner for inner, outer in holder.symbol_mapping.items() if str(outer) == name), "")
            return scope, name
        scope = state.entry_node(scope)


def nested_reason(outer: nodes.MapEntry, name: str) -> str:
    """Why a loop inside the parallel map ``outer``, whose counter is called ``name`` there
    (:func:`enclosing_parallel_map`), runs in order: a thread team runs its body on every thread, and a map
    counter the loop's function does not have is named as the calling function's."""
    if outer.map.schedule == dtypes.ScheduleType.CPU_Persistent:
        return "inside a thread team: each thread of the team runs these iterations in order"
    where = name or f"{outer.map.params[0]} of the calling function"
    if outer.map.schedule in dtypes.GPU_SCHEDULES:
        return f"inside GPU kernel loop {where}: each thread runs these iterations in order"
    return f"{NESTED_REASON} {where}"


def map_hint(node: nodes.MapEntry) -> str:
    """The comment a map renders with. A map born in codegen (copy lowering) has no label, and a Map is
    data-parallel by definition; a multi-dimensional one renders as one nested ``for`` per dimension under a single
    comment, which names them all."""
    text = node.specialization_hint or PARALLEL
    if len(node.map.params) > 1:
        text += "\n" + MAP_DIMENSIONS.format(count=len(node.map.params), params=", ".join(node.map.params))
    return text


@dataclass(slots=True)
class InstrumentReferences:
    """Instrumentation code of ``sdfg`` that may name a loop counter outside its loop: condition texts and
    the symbols symbol-instrumented states dump."""

    sdfg: SDFG
    condition_texts: list[str]
    dumped_symbols: OrderedSet[str]


@dataclass(slots=True)
class DeclarationRun:
    """Counter-gate indices for one run of interstate declarations, which ``framecode`` emits back to back
    into one SDFG's callsite stream before any state is generated."""

    sdfg: SDFG
    stream: CodeIOStream
    counters: LoopCounterIndex
    instruments: InstrumentReferences | None = None


def experimental_loop_local_counter_ctype(name: str, dtype: dtypes.typeclass, run: DeclarationRun) -> str | None:
    """C++ type to declare a LoopRegion counter inside its ``for``-init clause, or None to keep it hoisted. Gates
    match :func:`dace.codegen.targets.cpu.loop_local_counter_loop`, plus instrumentation references.
    """
    loop = loop_local_counter_loop(name, run.counters)
    if loop is None:
        return None
    loop_sdfg = loop.sdfg
    if run.instruments is None or run.instruments.sdfg is not loop_sdfg:
        run.instruments = instrument_references(loop_sdfg)
    if loop_variable_in_instrument_conditions(name, run.instruments):
        return None
    return dtype.ctype


def instrument_references(sdfg: SDFG) -> InstrumentReferences:
    """Instrumentation emitted around state boundaries, where a ``for``-init counter is not in scope."""
    condition_texts: list[str] = []
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.AccessNode):
            cond = node.instrument_condition
            if isinstance(cond, CodeBlock) and cond.as_string:
                condition_texts.append(cond.as_string)
    dumped_symbols: OrderedSet[str] = OrderedSet()
    for state in sdfg.states():
        if state.symbol_instrument != dtypes.DataInstrumentationType.No_Instrumentation:
            dumped_symbols.update(state.defined_symbols())
        sym_cond = state.symbol_instrument_condition
        if isinstance(sym_cond, CodeBlock) and sym_cond.as_string:
            condition_texts.append(sym_cond.as_string)
    return InstrumentReferences(sdfg, condition_texts, dumped_symbols)


def loop_variable_in_instrument_conditions(name: str, refs: InstrumentReferences) -> bool:
    """Whether instrumentation code emitted outside its loop may reference ``name``."""
    if name in refs.dumped_symbols:
        return True
    name_re = re.compile(r"\b" + re.escape(name) + r"\b")
    return any(name_re.search(text) for text in refs.condition_texts)


def code_blocks_of(value) -> tuple[CodeBlock, ...]:
    """The ``CodeBlock`` values of one property value: bare, or inside a list / dict. Walking properties
    finds code of node classes this file does not know, so the deferral gate refuses on them."""
    if isinstance(value, CodeBlock):
        return (value,)
    if isinstance(value, dict):
        return tuple(v for v in value.values() if isinstance(v, CodeBlock))
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(v for v in value if isinstance(v, CodeBlock))
    return ()


def identifiers_in(blocks) -> set[str]:
    """Identifier tokens of a sequence of ``CodeBlock``s."""
    names: set[str] = set()
    for block in blocks:
        text = block.as_string
        if text:
            names |= set(IDENTIFIER_TOKENS.findall(text))
    return names


def index_function_qualifier() -> str:
    """Qualifier of the ``<array>_idx`` / ``<array>_size`` helpers: the standalone CPF spelling or the in-tree one."""
    if cpf_lowering.device():
        return STANDALONE_DEVICE_INDEX_FUNCTION_QUALIFIER
    if cpf_lowering.standalone():
        return STANDALONE_INDEX_FUNCTION_QUALIFIER
    return INDEX_FUNCTION_QUALIFIER


def size_qualifier(is_constant: bool) -> str:
    """``consteval`` for a constant ``<array>_size`` extent under C++20+, else ``constexpr``."""
    if not (is_constant and int(str(Config.get("compiler", "cpp_standard")).strip()) >= 20):
        return index_function_qualifier()
    if cpf_lowering.device():
        return STANDALONE_DEVICE_SIZE_CONSTEVAL_QUALIFIER
    return STANDALONE_SIZE_CONSTEVAL_QUALIFIER if cpf_lowering.standalone() else SIZE_CONSTEVAL_QUALIFIER


def c_heap_alloc_stmt(alloc_name: str, ctype: str, count: str, nodedesc: dt.Data | None) -> str:
    """The C allocation of a heap transient, paired with ``free``. ``aligned_alloc`` needs a multiple of
    the alignment, so the byte count is rounded up.

    :param alloc_name: the assignment target: a pointer name or a full declarator.
    :param ctype: the element type.
    :param count: the printed element count.
    :param nodedesc: the descriptor, read for its alignment.
    :returns: the allocation statement.
    """
    # Explicit ``size_t`` cast: an implicit signed-to-size_t conversion is a -Wsign-conversion diagnostic.
    if nodedesc is None or not use_aligned_operator_new(nodedesc):
        return "%s = malloc(sizeof(%s) * (size_t)(%s));\n" % (alloc_name, ctype, count)
    alignment = aligned_new_value(nodedesc)
    bytes_needed = "((sizeof(%s) * (size_t)(%s) + %d) / %d) * %d" % (ctype, count, alignment - 1, alignment, alignment)
    return "%s = aligned_alloc(%d, %s);\n" % (alloc_name, alignment, bytes_needed)


def format_index_helper(qualifier: str, ctype: str, fnname: str, parameters: list[str], body: str) -> str:
    """The ``<array>_idx`` / ``<array>_size`` helper as a function, scoped and typed unlike a macro. C
    gets ``static inline`` since it has no spelling for the C++ qualifier.

    :param qualifier: the C++ qualifier, ignored in C.
    :param ctype: the integer type the helper computes in.
    :param fnname: the helper's name.
    :param parameters: the parameter names, in order.
    :param body: the printed expression over ``parameters``.
    :returns: the definition to emit once per translation unit.
    """
    declared = ", ".join("%s %s" % (ctype, name) for name in parameters)
    if not cpf_lowering.standalone_c():
        return "%s %s %s(%s) { return %s; }" % (qualifier, ctype, fnname, declared, body)
    return "%s %s %s(%s) { return %s; }" % (
        STANDALONE_C_INDEX_FUNCTION_QUALIFIER,
        ctype,
        fnname,
        declared or "void",
        body,
    )


class IndexAccess(NamedTuple):
    """A registered ``<array>_idx`` helper and how to call it: ``kept`` are the positions of the indices it takes,
    every index unless a CPF helper dropped the ones its body does not read. Without helpers (``fnname`` empty),
    ``strides`` holds ``(position, stride)`` of each kept index, ``offset`` the constant part of the flat offset and
    ``wide`` tells whether a name is declared with a 64-bit integer type, as the helper's ``int64_t`` parameters."""

    ptrname: str
    fnname: str
    ndim: int
    extra: list[str]
    kept: tuple[int, ...]
    strides: tuple[tuple[int, sympy.Basic], ...] = ()
    offset: sympy.Basic = sympy.Integer(0)
    wide: Callable[[str], bool] = lambda name: False
    #: The pointer stands for one value, read and written as ``*ptr`` (:func:`cpf_lowering.dereferenced_out_parameter`).
    deref: bool = False


def wide_index(index: sympy.Basic, wide: Callable[[str], bool]) -> bool:
    """Whether ``index`` computes in 64 bits already: it reads a 64-bit name and multiplies no two narrow ones, so
    every operation has a 64-bit operand."""
    narrow = {str(s) for s in index.free_symbols if not wide(str(s))}
    if len(narrow) == len(index.free_symbols):
        return False
    for term in sympy.Add.make_args(sympy.expand(index)):
        if sum(power for factor, power in term.as_powers_dict().items() if str(factor) in narrow) > 1:
            return False
    return True


def inline_offset(info: IndexAccess, indices: list[str | sympy.Basic]) -> str:
    """The flat offset the ``<array>_idx`` helper would return, written out: ``i * M + j``. The index leads each
    product so the product computes in its 64-bit type; a narrow index is cast to ``int64_t`` first."""
    terms: list[str] = []
    for position, stride in info.strides:
        index = symbolic.pystr_to_symbolic(indices[position])
        if index == 0:
            continue
        printed = sym2cpp(index)
        if stride == 1:
            terms.append(printed)
            continue
        if not wide_index(index, info.wide):
            printed = "(int64_t)" + (printed if index.is_Atom else f"({printed})")
        factors = sorted(sympy.Mul.make_args(stride), key=lambda f: (not f.is_Number, str(f)))
        terms.append(" * ".join([printed] + [sym2cpp(f) for f in factors if f != 1]))
    if info.offset != 0:
        terms.append(sym2cpp(info.offset))
    return " + ".join(terms) or "0"


def format_index_access(info: IndexAccess, indices: list[str | sympy.Basic]) -> str:
    """C++ ``ptr[fn(idx.., extra..)]`` access through a registered ``<array>_idx`` index function, passing the
    indices at ``kept``; without a helper, ``ptr[offset]`` (:func:`inline_offset`)."""
    if not info.fnname:
        offset = inline_offset(info, indices)
        return "*" + info.ptrname if info.deref and offset == "0" else "%s[%s]" % (info.ptrname, offset)
    passed = [indices[position] for position in info.kept]
    call_args = [sym2cpp(symbolic.pystr_to_symbolic(ix)) for ix in passed] + list(info.extra)
    return "%s[%s(%s)]" % (info.ptrname, info.fnname, ", ".join(call_args))


def index_parameter_names(ndim: int, extra_names: list[str]) -> list[str]:
    """The index parameters of an ``<array>_idx`` helper: ``i0, i1, ...`` in a CPF unit, which is read, unless an
    extent symbol already takes one of those names; ``__d0, __d1, ...`` otherwise."""
    readable = ["i%d" % position for position in range(ndim)]
    if cpf_lowering.standalone() and not set(readable) & set(extra_names):
        return readable
    return ["__d%d" % position for position in range(ndim)]


def flat_offset(indices: list, desc: dt.Data):
    """Flat element offset ``index . strides + offset . strides``, as the ``<array>_idx`` helper computes."""
    strides = [symbolic.pystr_to_symbolic(str(s)) for s in desc.strides]
    offset = [symbolic.pystr_to_symbolic(str(o)) for o in desc.offset]
    flat = sum(as_expr(symbolic.pystr_to_symbolic(indices[i])) * as_expr(strides[i]) for i in range(len(strides)))
    return flat + sum(as_expr(offset[i]) * as_expr(strides[i]) for i in range(len(strides)))


def parenthesized_ptr(expr: str) -> str:
    """A base-pointer expression safe to substitute textually for a connector: ``a + 1`` subscripted by
    the body would parse as ``a + (1[_i])``, so a non-identifier is parenthesized."""
    return expr if expr.isidentifier() else f"({expr})"


def index_expr_nodes(slicenode: ast.AST) -> list[ast.AST]:
    """The per-dimension index expressions of a subscript's slice."""
    if isinstance(slicenode, ast.Tuple):
        return list(slicenode.elts)
    return [slicenode]


def deduplicate_includes(code: str) -> str:
    """Drop repeated ``#include`` lines of assembled global code, keeping the first of each. Includes
    under ``#if`` are kept and not counted; lines compare without their ``////__DACE`` annotation.
    """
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


# Not registered with the target registry: ``dace.codegen.codegen.generate_code`` selects it for
# ``compiler.cpu.implementation = experimental_readable``, and registering would instantiate it twice.
class ExperimentalCPUCodeGen(CPUCodeGen):
    """Human-readable CPU/GPU-kernel code generator (see module docstring)."""

    experimental_codegen = True

    def __init__(self, frame, sdfg):
        super().__init__(frame, sdfg)
        # Helper name -> C++ definition, for ``<array>_idx`` and ``<array>_size`` helpers.
        self._index_functions: dict[str, str] = {}
        self._size_functions: dict[str, str] = {}
        #: File-scope pointer of a persistent buffer -> its descriptor (_register_persistent_holder)
        self._persistent_holders: dict[str, dt.Data] = {}
        # Output-file key -> helper names already flushed into that file (see _flush_generated_functions).
        self._emitted_functions: dict[int | str, set[str]] = {}
        # Stream -> the output-file key of its first flush (see _flush_generated_functions).
        # Keyed by the stream itself: an ``id`` of a stream already written out is reused by a later unit's stream
        self._stream_file_keys: dict[CodeIOStream, int | str] = {}
        # (base name, signature) -> helper name, so same-named arrays of different shape get distinct helpers.
        self._index_sig_to_name: dict[tuple, str] = {}
        # Index helper name -> the positions of the indices it takes (IndexAccess.kept).
        self._index_kept: dict[str, tuple[int, ...]] = {}
        self._size_sig_to_name: dict[tuple, str] = {}
        # Container, symbol and constant names of the whole program, built on the first helper registration.
        self._program_sdfg = sdfg
        self._program_names: set[str] | None = None
        # id(tasklet) -> identifiers in its body / identifiers its C++ body declares.
        self._body_identifiers: dict[int, set[str]] = {}
        self._body_declarations: dict[int, set[str]] = {}
        # id(C++ tasklet) -> {connector: inlined access}; listed connectors skip their copy-in/out.
        self._cpp_inline: dict[int, dict[str, str]] = {}
        # scalar_decl = late: a mutable scope-lifetime value scalar whose ``T x;`` declaration
        # was deferred by allocate_array is held here until the first tasklet that uses it is emitted
        # (see late_declarable_scalar / emit_pending_late_decls). ptrname -> declaration info. Empty in
        # the default ``eager`` mode, so the emit hook is a no-op and the output stays byte-identical.
        self._late_pending: dict[tuple[int, str], dict] = {}
        # Deferral-gate caches keyed by id() of frozen codegen-time objects; None means "not analysable".
        self._eager_alloc_scopes: dict[tuple[int, str], list] | None = None
        self._name_owners: dict[int, dict[str, set[int]] | None] = {}
        self._node_references: dict[int, set[str] | None] = {}
        self._nested_free_names: dict[int, set[str] | None] = {}
        # Origin GUIDs of library-node descriptions already written into this unit (see emit_provenance).
        self._emitted_provenance: set[str] = set()
        self.declaration_run: DeclarationRun | None = None

    def emit_interstate_variable_declaration(self, name, dtype, callsite_stream, sdfg):
        """LoopRegion counters are declared in their ``for``-init clause; other interstate symbols stay
        hoisted."""
        run = self.declaration_run
        if run is None or run.sdfg is not sdfg or run.stream is not callsite_stream:
            run = DeclarationRun(sdfg, callsite_stream, loop_counter_index(sdfg))
            self.declaration_run = run
        local_ctype = experimental_loop_local_counter_ctype(name, dtype, run)
        if local_ctype is not None:
            self._frame.loop_local_counters[(sdfg.cfg_id, name)] = local_ctype
            self._frame.dispatcher.defined_vars.add(name, DefinedType.Scalar, local_ctype)
            return
        super().emit_interstate_variable_declaration(name, dtype, callsite_stream, sdfg)

    def get_generated_codeobjects(self):
        # Split-nest / external units assemble global code from per-tasklet writes, so includes repeat.
        objects = super().get_generated_codeobjects()
        for obj in objects:
            obj.code = deduplicate_includes(obj.code)
        return objects

    def map_scope_needs_brace(self, sdfg, state_dfg, node: nodes.MapEntry) -> bool:
        """Whether the map's ``{ }`` scope bounds a declaration; without one the braces only nest."""
        if dynamic_map_inputs(state_dfg, node):
            return True
        if node.map.schedule == dtypes.ScheduleType.CPU_Persistent:
            return True
        if node.map.instrument != dtypes.InstrumentationType.No_Instrumentation:
            return True
        # A complex-type ``#pragma omp declare reduction`` and a persistent array's reduction alias
        # (``T* __rd_<cfg>_<array> = ...;``) are declared ahead of the loop: a sibling map reducing into the same
        # array declares the same name.
        if (
            node.map.schedule == dtypes.ScheduleType.CPU_Multicore
            and emits_tree_reductions(self.experimental_codegen)
            and any(
                declare is not None or reduction_alias(sdfg, dname) is not None
                for unused_op, unused_target, dname, declare in self._collect_omp_reductions(sdfg, state_dfg, node)
            )
        ):
            return True
        # So is a sequential map's register accumulator (``T __acc_<depth>_<index>_<array> = ...;``).
        if node.map.schedule == dtypes.ScheduleType.Sequential:
            return any(held[5] != held[4] for held in self._collect_sequential_accumulators(sdfg, state_dfg, node))
        return False

    def emit_provenance(self, node, cfg, state_id, callsite_stream) -> None:
        """Write the ``// <original library node>`` line CPF recorded for an expansion, once per
        description per unit. A no-op outside standalone rendering. Under ``HintDetail.KINDS`` only a description that
        names a class (a scan) writes it, as :func:`cpf_lowering.kind_line`; under ``HintDetail.NONE`` nothing."""
        record = cpf_lowering.describe(node.guid)
        detail = cpf_lowering.hint_detail()
        if record is None or detail is cpf_lowering.HintDetail.NONE:
            return
        origin, description = record
        if origin in self._emitted_provenance:
            return
        lines = str(description).splitlines()
        if detail is cpf_lowering.HintDetail.KINDS:
            kind = cpf_lowering.kind_line(str(description))
            lines = [kind] if kind else []
        if not lines:
            return
        self._emitted_provenance.add(origin)
        for line in lines:
            if line.strip():
                callsite_stream.write("// %s" % line, cfg, state_id, node)

    def _generate_MapEntry(self, sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream):
        self.emit_provenance(node, cfg, state_id, callsite_stream)
        text = map_hint(node)
        if self.thread_zero_block(sdfg, cfg.state(state_id), node):
            # Rendered as thread 0's block, not a loop: the comment says what runs, not what a loop would be.
            text = "\n".join([THREAD_ZERO_NOWAIT if node.map.omp_nowait else THREAD_ZERO, *text.split("\n")[1:]])
        # The header first, so the comment can say whether it carries ``omp simd``
        header = CodeIOStream()
        super()._generate_MapEntry(sdfg, cfg, dfg, state_id, node, function_stream, header)
        simd = SIMD_PRAGMA.search(header.getvalue()) is not None
        text = with_private_copies(self.with_not_parallelized(sdfg, cfg.state(state_id), node, text, simd), header)
        # A standalone range-privatized map's loop is the body loop after its rebuild and pre-pass loops
        plan = self._range_private_maps.get(node.map)
        lead, body = "", header.getvalue()
        if plan is not None and plan["standalone"]:
            first, newline, notes = text.partition("\n")
            text = f"{first}{RANGE_PRIVATE_NOTE}{newline}{notes}"
            # The chunk loop runs the map's dimensions as one linear counter, not as nested loops
            nest = MAP_DIMENSIONS.format(count=len(node.map.params), params=", ".join(node.map.params))
            collapsed = COLLAPSED_DIMENSIONS.format(
                count=len(node.map.params), params=", ".join(node.map.params), counter=f"{plan['prefix']}_k"
            )
            text = text.replace(nest, collapsed)
            head = f"for (int64_t {plan['prefix']}_k = {plan['prefix']}_first;"
            lead, sep, rest = body.partition(head)
            body = sep + rest
        else:
            # Declarations ahead of the loop (a held one-element reduction's local) go above the comment, which
            # belongs on the loop's own pragma or head
            head_lines = body.split("\n")
            first_loop = next(
                (
                    n
                    for n, line in enumerate(head_lines)
                    if line.lstrip().startswith(("#pragma", "for ", "for(", "if ("))
                ),
                0,
            )
            lead, body = "\n".join(head_lines[:first_loop]), "\n".join(head_lines[first_loop:])
        if lead:
            callsite_stream.write(lead, cfg, state_id, node)
        hint = cpf_lowering.hint_comment(text)
        if hint:
            callsite_stream.write(hint.rstrip("\n"), cfg, state_id, node)
        callsite_stream.write(body, cfg, state_id, node)

    def with_not_parallelized(
        self, sdfg: SDFG, state: SDFGState, node: nodes.MapEntry, text: str, simd: bool = False
    ) -> str:
        """``text`` with, on its class line, why a ``parallel`` map that renders as a plain loop (schedule
        ``Sequential``: no thread pragma on CPU, no kernel on GPU) is not run in parallel. The loop stays ``parallel``
        because it is; a pass that made it sequential gave its own reason, and only the enclosing loop's name is
        added here. A loop that carries ``omp simd`` (``simd``) is vectorized, so its note says that instead of
        ``not parallelized``; a loop a GPU pass spread over a kernel's threads keeps its line as the pass wrote it."""
        first, newline, notes = text.partition("\n")
        if (
            not first.startswith(LoopClass.PARALLEL.prefix)
            or node.map.schedule != dtypes.ScheduleType.Sequential
            or cpf_lowering.SPREAD_OVER_THREADS in first
        ):
            return text
        note = cpf_lowering.VECTORIZED_ONLY if simd else cpf_lowering.NOT_PARALLELIZED
        found = enclosing_parallel_map(sdfg, state, node)
        if cpf_lowering.NOT_PARALLELIZED in first:
            if found is not None and first.endswith(NESTED_REASON):
                first = first.removesuffix(NESTED_REASON) + nested_reason(*found)
            return f"{first.replace(cpf_lowering.NOT_PARALLELIZED, note)}{newline}{notes}"
        if found is None:
            if state.entry_node(node) is None and any(
                isinstance(child, nodes.MapEntry) and child.map.schedule == dtypes.ScheduleType.CPU_Multicore
                for child in state.scope_children()[node]
            ):
                reason = "generated as sequential (small dimension): the loop inside it shares out the threads"
            else:
                reason = "generated as sequential: no thread pragma or kernel was chosen for it"
        else:
            reason = nested_reason(*found)
        return f"{first}{note}{reason}{newline}{notes}"

    def thread_zero_block(self, sdfg: SDFG, state: SDFGState, node: nodes.MapEntry) -> bool:
        """Whether ``CPUCodeGen._generate_MapEntry`` renders ``node`` as ``if (omp_get_thread_num() == 0)``."""
        if node.map.schedule != dtypes.ScheduleType.CPU_Multicore or len(node.map.range) != 1:
            return False
        in_team = sdfg_scope.is_in_scope(sdfg, state, node, [dtypes.ScheduleType.CPU_Persistent])
        reductions = (
            self._collect_omp_reductions(sdfg, state, node) if emits_tree_reductions(self.experimental_codegen) else []
        )
        return self.one_trip_in_team(node, in_team, reductions)

    def make_keyword_remover(self, sdfg, memlets, defined_symbols):
        return ReadableKeywordRemover(sdfg, memlets, sdfg.constants, self, defined_symbols)

    def _connector_needs_copy(self, node, conn) -> bool:
        # NestedSDFGs and other code nodes keep their connectors as function arguments.
        if not isinstance(node, nodes.Tasklet):
            return True
        if node.language == dtypes.Language.CPP:
            return conn not in self._cpp_inline.get(id(node), {})
        # Other non-Python bodies (MLIR, OpenCL, ...) are emitted verbatim.
        if node.language != dtypes.Language.Python:
            return True
        # InlineTaskletConnectors rewrote inlined connectors out of the body.
        return conn in self._used_identifiers(node)

    def _used_identifiers(self, node) -> set[str]:
        key = id(node)
        cached = self._body_identifiers.get(key)
        if cached is not None:
            return cached
        code = node.code.as_string if node.code else ""
        if node.language == dtypes.Language.Python:
            ids = {n.id for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Name)}
        else:
            ids = set(IDENTIFIER_TOKENS.findall(code))
        self._body_identifiers[key] = ids
        return ids

    def _generate_Tasklet(self, sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream, codegen=None):
        # Decide C++ connector inlining before the base generator asks _connector_needs_copy.
        if isinstance(node, nodes.Tasklet) and node.language == dtypes.Language.CPP:
            state_dfg = cfg.nodes()[state_id]
            self._cpp_inline[id(node)] = self._compute_cpp_inline(sdfg, state_dfg, node)
        super()._generate_Tasklet(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream, codegen)
        self._flush_generated_functions(function_stream, cfg, state_id, node)

    def _generate_AITasklet(self, sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream, codegen=None):
        # No connector inlining: the compile check shows the model its own code back.
        super()._generate_Tasklet(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream, codegen)
        self._flush_generated_functions(function_stream, cfg, state_id, node)

    # No tasklet banner or separators: outside CPF each tasklet line carries a trailing ``// <label>``.

    def tasklet_body_comment(self, node) -> str:
        return ""

    def tasklet_body_open_marker(self, node) -> str:
        return ""

    def tasklet_body_close_marker(self, node) -> str:
        return ""

    def emit_tasklet_body_block(self, callsite_stream, cfg, state_id, node, inner_body, postamble, has_locals) -> None:
        self.emit_provenance(node, cfg, state_id, callsite_stream)
        # The label is a DaCe name, not a verdict: a CPF rendering is read as code and carries none, unless a tool
        # that maps the unit's lines back to tasklets asks for it (``render(tasklet_labels=True)``)
        named = not cpf_lowering.standalone() or cpf_lowering.tasklet_labels()
        label = "  // %s" % node.label if named else ""
        # A connector-free single-statement tasklet collapses onto one brace-free line; anything with
        # locals keeps its own ``{ }`` so a declaration cannot leak into the map body.
        if not has_locals and self._single_statement_body(node):
            # Strip the baked-in ``////__DACE`` tag so ``// <label>`` lands before the stream's fresh one.
            line = re.sub(r"[ \t]*////__(DACE:|CODEGEN;).*", "", inner_body).strip()
            if line:
                # Only here is the line known to be brace-free, the one place a fused declaration is visible.
                line = self.explicit_store_conversion(cfg, state_id, node, line)
                line = self.fuse_pending_decl(node, line)
                self.emit_pending_late_decls(cfg, state_id, node, callsite_stream)
                callsite_stream.write("%s%s\n" % (line, label), cfg, state_id, node)
                return
        self.emit_pending_late_decls(cfg, state_id, node, callsite_stream)
        if cpf_lowering.standalone() and not label:
            from dace.codegen import cpf  # Avoid import loop: cpf drives this generator

            # The connector locals fold into their uses, typed by the tasklet's own connectors and data.
            block = "{\n%s\n%s\n}" % (re.sub(r"[ \t]*////__(DACE:|CODEGEN;).*", "", inner_body), postamble)
            callsite_stream.write(
                cpf.collapse_connector_blocks(block, self.block_types(cfg, state_id, node)), cfg, state_id, node
            )
            return
        callsite_stream.write("{%s" % label, cfg, state_id, node)
        callsite_stream.write(inner_body, cfg, state_id, node)
        callsite_stream.write(postamble)
        callsite_stream.write("}", cfg, state_id, node)

    def memlet_lvalue(self, sdfg, memlet, ptr: str) -> str:
        lvalue = pointee(ptr)
        desc = sdfg.arrays.get(memlet.data)
        # Only the element the memlet itself names: a caller-added offset keeps the pointer form.
        if not cpf_lowering.standalone() or desc is None or str(memlet.subset.num_elements()) != "1":
            return lvalue
        if ptr != cpp.cpp_ptr_expr(sdfg, memlet, DefinedType.Pointer, codegen=self):
            return lvalue
        info = self.array_index_access(sdfg, desc, memlet.data)
        if info is None or info.ndim != len(memlet.subset):
            return lvalue
        starts = [str(start) for start in memlet.subset.min_element()]
        return format_index_access(info, starts)

    def block_types(self, cfg, state_id: int, node) -> dict[str, str]:
        """The C type of each container a tasklet's edges name, and of each sequential accumulator in scope."""
        state = cfg.state(state_id)
        arrays = state.sdfg.arrays
        types = {
            edge.data.data: arrays[edge.data.data].dtype.ctype
            for edge in [*state.in_edges(node), *state.out_edges(node)]
            if edge.data.data in arrays
        }
        types.update((acc["var"], acc["ctype"]) for frame in self._seq_accumulator_stack for acc in frame.values())
        return types

    @staticmethod
    def tasklet_read_types(cfg, state_id: int, node) -> dict[str, dtypes.typeclass]:
        """Types of every name a tasklet body may read: its connectors and its data containers, since an
        inlined body names the data (``expr_times_a[0, 0]``)."""
        reads = {name: dtype for name, dtype in node.in_connectors.items() if isinstance(dtype, dtypes.typeclass)}
        state = cfg.state(state_id)
        arrays = state.sdfg.arrays
        for edge in state.in_edges(node):
            data = edge.data.data
            if data in arrays:
                reads.setdefault(data, arrays[data].dtype)
        return reads

    def explicit_store_conversion(self, cfg, state_id: int, node, line: str) -> str:
        """Cast a fused store's right-hand side when its type differs from the out connector's, which an
        implicit conversion would report as ``-Wfloat-conversion``. Standalone renders only.

        :param cfg: the control-flow graph being emitted.
        :param state_id: index of the state holding the tasklet.
        :param node: the tasklet, whose body is one assignment.
        :param line: the emitted statement.
        :returns: the statement, cast when the types differ.
        """
        if not cpf_lowering.standalone() or node.language != dtypes.Language.Python:
            return line
        if len(node.out_connectors) != 1:
            return line
        dst = next(iter(node.out_connectors.values()))
        if not isinstance(dst, dtypes.typeclass) or isinstance(dst, (dtypes.pointer, dtypes.vector)):
            return line
        value = self.assigned_expression(node)
        if value is None:
            return line
        try:
            src = type_inference.infer_expr_type(value, self.tasklet_read_types(cfg, state_id, node))
        except Exception:  # inference is best-effort: an unknown call is not a reason to fail codegen
            return line
        if src is None or src == dst or isinstance(src, (dtypes.pointer, dtypes.vector)):
            return line
        split = re.search(r"(?<![=!<>+\-*/%&|^])=(?!=)", line)
        if split is None:
            return line
        head, tail = line[: split.start()], line[split.end() :].strip()
        if not tail.endswith(";"):
            return line
        value = tail[:-1].strip()
        if cpf_lowering.standalone_c():
            return f"{head}= ({dst.ctype})({value});"
        return f"{head}= static_cast<{dst.ctype}>({value});"

    @staticmethod
    def assigned_expression(node):
        """The Python source of the single assignment's right-hand side, or ``None``."""
        try:
            body = ast.parse(node.code.as_string).body
        except (SyntaxError, TypeError, ValueError):
            return None
        if len(body) != 1 or not isinstance(body[0], (ast.Assign, ast.AnnAssign)):
            return None
        return astutils.unparse(body[0].value) if body[0].value is not None else None

    def _single_statement_body(self, node) -> bool:
        if not isinstance(node, nodes.Tasklet) or node.language != dtypes.Language.Python:
            return False
        stmts = node.code.code
        if isinstance(stmts, str):
            stmts = ast.parse(stmts).body
        return len(stmts) == 1 and isinstance(stmts[0], (ast.Assign, ast.AugAssign))

    def rewrite_cpp_tasklet_body(self, node, sdfg, state_dfg) -> str:
        """The C++ body of a native tasklet with every inlinable connector replaced by its access. Only
        pygments ``Token.Name`` tokens are rewritten, so strings and comments stay untouched."""
        body = node.code.as_string
        inline = self._cpp_inline.get(id(node)) or {}
        if not inline:
            return body
        # ``decltype(_in)`` names a value type, ``decltype(a[i])`` a reference: ``decltype(_in)(re, im)`` must stay a cast
        body = re.sub(
            r"\bdecltype\(\s*(%s)\s*\)" % "|".join(map(re.escape, inline)), r"std::decay_t<decltype(\1)>", body
        )
        out: list[str] = []
        for tok_type, value in CppLexer().get_tokens(body):
            if tok_type in Token.Name and value in inline:
                out.append(inline[value])
            else:
                out.append(value)
        return "".join(out)

    def _compute_cpp_inline(self, sdfg, state_dfg, node) -> dict[str, str]:
        """``{connector: access}`` for every connector of a native tasklet that can be inlined: a scalar as
        an ``<array>_idx(...)`` access, a pointer / whole subset as a base-pointer expression."""
        # A preprocessor line (``ExpandReduceOpenMP``'s ``#pragma omp ... reduction(op:_out[0])``) lexes as
        # one token, so a connector in it cannot be rewritten; keep the classic copies for the tasklet.
        if re.search(r"(?m)^[ \t]*#", node.code.as_string):
            return {}
        in_map: dict[str, str] = {}
        out_map: dict[str, str] = {}
        in_edges: dict[str, object] = {}
        out_edges: dict[str, object] = {}
        for edge in state_dfg.in_edges(node):
            access = self._cpp_connector_access(sdfg, state_dfg, node, edge, is_output=False)
            if access is not None:
                in_map[edge.dst_conn] = access
                in_edges[edge.dst_conn] = edge
        for edge in state_dfg.out_edges(node):
            access = self._cpp_connector_access(sdfg, state_dfg, node, edge, is_output=True)
            if access is not None:
                out_map[edge.src_conn] = access
                out_edges[edge.src_conn] = edge

        # An inout connector is inlined only if both sides resolve to the same access.
        inout = set(node.in_connectors) & set(node.out_connectors)
        inline: dict[str, str] = {}
        for name in dict.fromkeys((*in_map, *out_map)):
            if name in inout:
                if name in in_map and name in out_map and in_map[name] == out_map[name]:
                    inline[name] = in_map[name]
            else:
                inline[name] = in_map.get(name, out_map.get(name))

        self._drop_captured_inlines(node, inline)

        # Skipping the copy dispatch also skips registering its target (e.g. the CUDA setup a host-side
        # cudaMemcpy needs), so register it here.
        for name in inline:
            if name in in_edges:
                self._register_inlined_copy_target(sdfg, state_dfg, node, in_edges[name], is_output=False)
            if name in out_edges:
                self._register_inlined_copy_target(sdfg, state_dfg, node, out_edges[name], is_output=True)
        return inline

    def _drop_captured_inlines(self, node, inline: dict[str, str]) -> None:
        # Drop every connector whose access text names an identifier the body declares (``tblis_tensor A``
        # against an array ``A``): spliced in, it would bind to the local. Reads do not shadow. Dropping a
        # connector puts its name back into the body, hence the fixpoint.
        if not inline:
            return
        declared = self._declared_identifiers(node)
        while True:
            occupied = declared - set(inline)
            captured = [c for c, access in inline.items() if not occupied.isdisjoint(IDENTIFIER_TOKENS.findall(access))]
            if not captured:
                return
            for conn in captured:
                del inline[conn]

    def _declared_identifiers(self, node) -> set[str]:
        # Names a C++ body declares, over-approximated from tokens: an identifier after a keyword or
        # another identifier, or continuing its comma list, looking through DECLARATOR_TOKENS. ``a * b``
        # reads as a declaration too, which only costs a refusal.
        key = id(node)
        cached = self._body_declarations.get(key)
        if cached is not None:
            return cached
        declared: set[str] = set()
        previous = None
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
        self._body_declarations[key] = declared
        return declared

    def _register_inlined_copy_target(self, sdfg, state_dfg, node, edge, is_output: bool) -> None:
        if is_output:
            src_node, dst_node = node, state_dfg.memlet_path(edge)[-1].dst
        else:
            src_node, dst_node = state_dfg.memlet_path(edge)[0].src, node
        target = self._dispatcher.get_copy_dispatcher(src_node, dst_node, edge, sdfg, state_dfg)
        if target is not None:
            self._dispatcher.used_targets.add(target)

    def _cpp_connector_access(self, sdfg, state_dfg, node, edge, is_output: bool) -> str | None:
        # C++ access for one native-tasklet connector, or None to keep the classic copy.
        conn = edge.src_conn if is_output else edge.dst_conn
        memlet = edge.data
        if not conn:
            return None
        if memlet.data is None or memlet.data not in sdfg.arrays:
            return None
        # Only data in memory, never a tasklet-to-tasklet connector.
        path = state_dfg.memlet_path(edge)
        far = path[-1].dst if is_output else path[0].src
        if not isinstance(far, nodes.AccessNode):
            return None
        desc = sdfg.arrays[memlet.data]
        # Plain arrays (views included) and scalars with flat addressing only.
        if isinstance(desc, (dt.Stream, dt.Reference, dt.ContainerArray, dt.Structure)):
            return None
        if not isinstance(desc, (dt.Array, dt.Scalar)):
            return None
        if memlet.wcr is not None:
            return None
        subset = memlet.subset
        if subset is None:
            return None
        conntype = node.out_connectors[conn] if is_output else node.in_connectors[conn]

        # Pointer / whole-subset connector (a library-call argument): the base pointer at the subset start.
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

        # Single element: an ``<array>_idx`` access, as in ReadableKeywordRemover._bare_access.
        indices = [str(rb) for (rb, _re, _rs) in subset.ranges]
        info = self.array_index_access(sdfg, desc, memlet.data)
        if info is None:
            return self.ptr(memlet.data, desc, sdfg)
        if len(indices) != info.ndim:
            return None
        return format_index_access(info, indices)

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
        if self.defer_scalar_declaration(sdfg, dfg, node, nodedesc):
            return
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
        # heap_alloc_stmt may have registered an ``<array>_size`` helper.
        self._flush_generated_functions(function_stream, cfg, state_id, node)

    def fused_heap_declarator(
        self, sdfg, name: str, nodedesc: dt.Data, arrsize, declared: bool, declaration_stream, allocation_stream
    ) -> str | None:
        """Declarator fusing ``T *p;`` and ``p = new T[...];`` into ``T* __restrict__ p = new T[...];``, or
        None to keep the split pair. Sound only when both land in one scope: the pointer was not already
        declared in an enclosing scope (``declared``), and the declaration and allocation share a stream
        (Persistent and External lifetimes allocate into ``__dace_init``, where a local would shadow the
        state-struct member).
        """
        if declared or declaration_stream is not allocation_stream:
            return None
        return self.array_pointer_declarator(name, nodedesc)

    def array_pointer_declarator(self, name: str, nodedesc: dt.Data) -> str:
        """``T* __restrict__ name`` for a heap array pointer; no ``__restrict__`` for a ``may_alias``
        descriptor or when ``compiler.cpu.codegen_params.heap_ptr_restrict`` is ``none``."""
        emit_restrict = (
            not nodedesc.may_alias
            and Config.get("compiler", "cpu", "codegen_params", "heap_ptr_restrict") == "restrict"
        )
        restrict = "__restrict__ " if emit_restrict else ""
        return "%s* %s%s" % (nodedesc.dtype.ctype, restrict, name)

    def heap_alloc_stmt(
        self,
        alloc_name: str,
        ctype: str,
        arrsize: str,
        alignment: int = 0,
        sdfg: Optional["SDFG"] = None,
        nodedesc: dt.Data | None = None,
        data_name: str | None = None,
    ) -> str:
        # A rendering that places its heap transients in the caller's workspace points into it instead.
        slot = cpf_lowering.workspace_slot(alloc_name, data_name, nodedesc, ctype)
        if slot is not None:
            return slot
        # The base aligned ``operator new[]``, with the count through an ``<array>_size`` helper when one
        # is worthwhile (_register_size_function).
        count = arrsize
        if sdfg is not None and nodedesc is not None and data_name is not None and cpf_lowering.index_helpers():
            registered = self._register_size_function(data_name, nodedesc)
            if registered is not None:
                fnname, call_args = registered
                count = "%s(%s)" % (fnname, ", ".join(call_args))
        if not cpf_lowering.standalone():
            return super().heap_alloc_stmt(alloc_name, ctype, count, alignment, sdfg, nodedesc, data_name)
        # A persistent transient without a workspace lives in a file-scope ``static`` pointer: allocated by the first
        # call, reallocated only by a call that needs more -- one buffer across calls, as the state struct of the
        # ordinary generators keeps it -- and freed when the program exits or the library is unloaded.
        holder = cpf_lowering.persistent_static(data_name, nodedesc)
        if holder is not None:
            holder = self._register_persistent_holder(holder, ctype, nodedesc)
            return (
                f"if ({holder}_count < (size_t)({count})) {{\n"
                f"{self.standalone_heap_free_stmt(holder, True, nodedesc)}"
                f"{self.standalone_heap_alloc_stmt(holder, ctype, count, nodedesc)}"
                f"{holder}_count = (size_t)({count});\n"
                f"}}\n"
                f"{alloc_name} = {holder};\n"
            )
        return self.standalone_heap_alloc_stmt(alloc_name, ctype, count, nodedesc)

    def _register_persistent_holder(self, holder: str, ctype: str, nodedesc: dt.Data) -> str:
        """Define the file-scope pointer ``holder`` (and its ``_count``) of a persistent buffer, with its release at exit:
        the destructor of a ``static`` guard in C++, a ``destructor`` function in C. A name another buffer already
        holds in this file gets a suffix."""
        name, suffix = holder, 0
        while name in self._persistent_holders and self._persistent_holders[name] is not nodedesc:
            suffix += 1
            name = f"{holder}_{suffix}"
        if name in self._persistent_holders:
            return name
        self._persistent_holders[name] = nodedesc
        release = self.standalone_heap_free_stmt(name, True, nodedesc)
        # The caller of the unit cannot see from the signature that calls share state.
        contract = (
            f"// {name}: one buffer every call of this unit shares, reallocated without a lock when a call needs "
            "more. Calls running at once corrupt it: serialize them, or render the unit with a workspace argument.\n"
        )
        if cpf_lowering.standalone_c():
            defn = contract + (
                f"static {ctype} *{name} = NULL;\n"
                f"static size_t {name}_count = 0;\n"
                f"__attribute__((destructor)) static void {name}_release(void) {{\n{release}}}"
            )
        else:
            # the guard's TYPE has internal linkage too: a named namespace-scope class makes its destructor a weak
            # symbol, and two units of one library holding a buffer of one name (a GPU kernel's host and device
            # units) would share it, freeing one unit's pointer twice at unload
            defn = contract + (
                f"static {ctype} *{name} = nullptr;\n"
                f"static size_t {name}_count = 0;\n"
                f"namespace {{\n"
                f"struct {name}_release_t {{\n"
                f"~{name}_release_t() {{\n{release}}}\n"
                f"}} {name}_release;\n"
                f"}}"
            )
        self._size_functions[name] = defn
        return name

    @staticmethod
    def standalone_heap_alloc_stmt(alloc_name: str, ctype: str, count: str, nodedesc: dt.Data | None) -> str:
        """A CPF unit's heap allocation: ``aligned_alloc`` in C, the aligned ``new`` in C++ (no DaCe header)."""
        if cpf_lowering.standalone_c():
            return c_heap_alloc_stmt(alloc_name, ctype, count, nodedesc)
        placement = ""
        if nodedesc is not None and use_aligned_operator_new(nodedesc):
            placement = " (std::align_val_t(%d))" % aligned_new_value(nodedesc)
        return "%s = new%s %s[%s];\n" % (alloc_name, placement, ctype, count)

    def heap_free_stmt(self, alloc_name: str, is_array: bool, nodedesc: dt.Data | None = None) -> str:
        """The matching free: ``free`` for both allocation shapes in C. Nothing for an array in the workspace or
        in a persistent ``static`` pointer."""
        if nodedesc is not None and (
            cpf_lowering.carved_from_workspace(nodedesc) or cpf_lowering.persistent_static_desc(nodedesc)
        ):
            return ""
        if cpf_lowering.standalone():
            return self.standalone_heap_free_stmt(alloc_name, is_array, nodedesc)
        return super().heap_free_stmt(alloc_name, is_array, nodedesc)

    @staticmethod
    def standalone_heap_free_stmt(alloc_name: str, is_array: bool, nodedesc: dt.Data | None) -> str:
        """The free paired with :meth:`standalone_heap_alloc_stmt`."""
        if cpf_lowering.standalone_c():
            return "free(%s);\n" % alloc_name
        # A CPF unit includes no DaCe header, so it spells the aligned delete paired with its aligned ``new``
        # itself. The direct operator call skips destructors and relies on the new-expression emitting no array
        # cookie -- both only hold for trivially destructible element types.
        if is_array and nodedesc is not None and use_aligned_operator_new(nodedesc):
            return (
                "static_assert(std::is_trivially_destructible<%s>::value, "
                '"aligned heap deallocation skips destructors");\n'
                "::operator delete[](%s, std::align_val_t(%d));\n"
                % (nodedesc.dtype.ctype, alloc_name, aligned_new_value(nodedesc))
            )
        return "delete[] %s;\n" % alloc_name if is_array else "delete %s;\n" % alloc_name

    def _flush_generated_functions(self, function_stream, cfg, state_id, node) -> None:
        # Emit each registered helper once per output file, since many streams feed one unit. Host code
        # keys on this generator (the frame .cpp); device code keys on the delegating GPU codegen, which owns
        # the single .cu.
        file_key = id(self.calling_codegen)
        # A stream belongs to one file: the legacy GPU codegen also hands its device stream to allocations it
        # dispatches without delegating, which would key that same file as host code and emit every helper twice.
        file_key = self._stream_file_keys.setdefault(function_stream, file_key)
        emitted = self._emitted_functions.setdefault(file_key, set())
        for registry in (self._index_functions, self._size_functions):
            for name, defn in registry.items():
                if name in emitted:
                    continue
                function_stream.write(defn + "\n", cfg, state_id, node)
                emitted.add(name)

    def defer_scalar_declaration(self, sdfg, dfg, node, desc) -> bool:
        """Register a mutable scope scalar for a late declaration at its first-use tasklet and return True,
        or return False to keep the eager one. See :meth:`late_declarable_scalar` for the gate."""
        placement = self.late_declarable_scalar(sdfg, dfg, node, desc)
        if placement is None:
            return False
        scope_tasklets, setzero = placement
        ptrname = self.ptr(node.data, desc, sdfg)
        self._dispatcher.defined_vars.add(ptrname, DefinedType.Scalar, desc.dtype.ctype)
        state: SDFGState = dfg
        # Only a writer can carry a fused ``T x = expr;``; a ``setzero`` scalar's ``T x = 0;`` never fuses.
        writers = {id(edge.src) for an in state.data_nodes() if an.data == node.data for edge in state.in_edges(an)}
        # Keyed per SDFG: a nested SDFG generated inside this scope may reuse the name
        self._late_pending[(id(sdfg), ptrname)] = {
            "ctype": desc.dtype.ctype,
            "ptrname": ptrname,
            "setzero": setzero,
            "tasklets": {id(t) for t in scope_tasklets},
            "writers": writers,
            "fusable": scalar_decl() == "late_fused" and not setzero,
        }
        return True

    def late_declarable_scalar(self, sdfg, dfg, node, desc) -> tuple[set[nodes.Tasklet], bool] | None:
        """``(neighbor_tasklets, setzero)`` if the declaration of scalar ``desc`` (allocated at ``node`` in
        state ``dfg``) may move to its first use, else ``None``.

        Sound only for a plain transient value scalar whose every access is a direct-child tasklet of one
        scope. Two refusals cover all remaining uses: the allocation planner's scope for the eager
        declaration must be that scope (:meth:`eager_allocation_scope`), and nothing but those accesses
        and tasklets may mention the name (:meth:`name_owners`)."""
        # ``late_fused`` also needs the eager declaration skipped, and first use is the nearest correct place.
        if scalar_decl() == "eager":
            return None
        if not isinstance(desc, dt.Scalar) or isinstance(desc, (dt.View, dt.Reference, dt.Stream)):
            return None
        if not desc.transient or node.data in sdfg.constants_prop:
            return None
        if desc.lifetime != dtypes.AllocationLifetime.Scope:
            return None
        if desc.storage not in VALUE_SCALAR_STORAGES:
            return None
        if not isinstance(dfg, SDFGState):
            return None
        state: SDFGState = dfg
        name = node.data
        access_nodes = [n for n in state.data_nodes() if n.data == name]
        if not access_nodes:
            return None
        scope_dict = state.scope_dict()
        # One scope (state top level or one map body) is the brace the eager declaration occupies too.
        scopes = {scope_dict[n] for n in access_nodes}
        if len(scopes) != 1:
            return None
        scope = scopes.pop()
        neighbor_tasklets: set[nodes.Tasklet] = set()
        has_write = False
        for an in access_nodes:
            # An ordering edge neither reads nor writes
            edges = [e for e in state.all_edges(an) if not e.data.is_empty()]
            if any(e.dst is an for e in edges):
                has_write = True
            elif edges:
                # Read before any write in this state: the value is carried from a previous execution,
                # which a declaration re-entered per execution would lose.
                return None
            for edge in edges:
                other = edge.dst if edge.src is an else edge.src
                if not isinstance(other, nodes.Tasklet) or scope_dict[other] is not scope:
                    return None
                neighbor_tasklets.add(other)
        if not has_write or not neighbor_tasklets:
            return None
        if self.eager_allocation_scope(sdfg, name) is not (state if scope is None else scope):
            return None
        owners = self.name_owners(sdfg)
        if owners is None:
            return None
        permitted = {id(n) for n in access_nodes} | {id(t) for t in neighbor_tasklets}
        if not owners.get(name, frozenset()) <= permitted:
            return None
        return neighbor_tasklets, node.setzero

    def eager_allocation_scope(self, sdfg: SDFG, name: str) -> nodes.EntryNode | SDFGState | SDFG | None:
        """The scope the frame's allocation planner picked for ``name``'s eager declaration, or ``None`` for
        no entry or several. The planner already saw every use, so an unanticipated use shows up as a
        scope mismatch, i.e. a refusal.
        """
        table = self._eager_alloc_scopes
        if table is None:
            table = {}
            for alloc_scope, entries in required(self._frame).to_allocate.items():
                for tsdfg, _, alloc_node, _, _, _ in entries:
                    table.setdefault((id(tsdfg), required(alloc_node).data), []).append(alloc_scope)
            self._eager_alloc_scopes = table
        found = table.get((id(sdfg), name))
        if found is None or len(found) != 1:
            return None
        return found[0]

    def name_mentions(self, sdfg: SDFG) -> list[tuple[set[str], tuple[int, ...]]] | None:
        """Every ``(names, owner ids)`` mention in ``sdfg``, or ``None`` if a node cannot be analysed. A
        memlet's names are charged to both endpoints; interstate edges and loop / branch conditions to
        ``id(sdfg)``, an owner no candidate permits. Names come from a crude tokenizer, since
        ``used_symbols`` cannot see a container named in a C++ body."""
        mentions: list[tuple[set[str], tuple[int, ...]]] = []
        for state in sdfg.states():
            for graph_node in state.nodes():
                references = self.node_name_references(graph_node, sdfg)
                if references is None:
                    return None
                mentions.append((references, (id(graph_node),)))
            for edge in state.edges():
                names = set(edge.data.free_symbols)
                if edge.data.data:
                    names.add(edge.data.data)
                mentions.append((names, (id(edge.src), id(edge.dst))))
        own = (id(sdfg),)
        mentions.extend(
            (edge.data.read_symbols() | set(edge.data.assignments.keys()), own) for edge in sdfg.all_interstate_edges()
        )
        mentions.extend((self.code_property_names(block), own) for block in sdfg.all_control_flow_blocks())
        # ``get_meta_codeblocks``: loop control and branch conditions (ConditionalBlock keeps them
        # outside its properties).
        mentions.extend(
            (identifiers_in(region.get_meta_codeblocks()), own) for region in sdfg.all_control_flow_regions()
        )
        return mentions

    def name_owners(self, sdfg: SDFG) -> dict[str, set[int]] | None:
        """Every name in ``sdfg`` mapped to the ids of the nodes that may mention it, or ``None`` if some
        node cannot be analysed. Built once per SDFG."""
        key = id(sdfg)
        if key in self._name_owners:
            return self._name_owners[key]
        mentions = self.name_mentions(sdfg)
        owners: dict[str, set[int]] | None = None
        if mentions is not None:
            owners = {}
            for names, owner_ids in mentions:
                for used in names:
                    owners.setdefault(used, set()).update(owner_ids)
        self._name_owners[key] = owners
        return owners

    def node_name_references(self, graph_node: nodes.Node, sdfg: SDFG) -> set[str] | None:
        """Every name the C++ lowered from ``graph_node`` may reference, or ``None`` when that cannot be
        decided. Code properties are read generically, so unknown node classes are still covered."""
        key = id(graph_node)
        if key in self._node_references:
            return self._node_references[key]
        if isinstance(graph_node, nodes.AccessNode):
            references: set[str] | None = {graph_node.data, graph_node.root_data}
        elif isinstance(graph_node, nodes.NestedSDFG):
            # Emitted inline, so names it does not define resolve to the enclosing scope.
            nested = self.nested_free_names(graph_node.sdfg) if graph_node.sdfg is not None else None
            references = (
                None if nested is None else set(graph_node.free_symbols) | self.code_property_names(graph_node) | nested
            )
        elif isinstance(graph_node, nodes.Tasklet):
            references = (
                set(graph_node.free_symbols) | self.code_property_names(graph_node) | self._used_identifiers(graph_node)
            )
        elif isinstance(graph_node, nodes.CodeNode):
            # A library node lowers through its own ``generate_code``, which this file cannot read.
            references = None
        else:
            # Scope nodes carry only property symbols (map ranges etc.), reported by ``free_symbols``.
            references = set(graph_node.free_symbols)
        self._node_references[key] = references
        return references

    def nested_free_names(self, nested: SDFG) -> set[str] | None:
        """Names used inside ``nested`` that it does not define itself, or ``None`` if a node cannot be
        analysed."""
        key = id(nested)
        if key in self._nested_free_names:
            return self._nested_free_names[key]
        mentions = self.name_mentions(nested)
        result: set[str] | None = None
        if mentions is not None:
            names: set[str] = set()
            for mentioned, _ in mentions:
                names |= mentioned
            result = names - (nested.arrays.keys() | nested.symbols.keys() | nested.constants_prop.keys())
        self._nested_free_names[key] = result
        return result

    def code_property_names(self, holder) -> set[str]:
        """Identifier tokens of every ``CodeBlock`` property of a node or control-flow block."""
        names: set[str] = set()
        for _, value in holder.properties():
            names |= identifiers_in(code_blocks_of(value))
        return names

    def fuse_pending_decl(self, tasklet, line: str) -> str:
        """Fold a pending declaration into ``line``, the brace-free statement of ``tasklet`` (``x = expr;``
        becomes ``T x = expr;``). Unchanged unless ``scalar_decl`` is ``late_fused`` and the text itself
        spells the scalar's first write."""
        for key, info in list(self._late_pending.items()):
            if not info["fusable"] or id(tasklet) not in info["writers"]:
                continue
            ptrname = info["ptrname"]
            assignment = re.match(r"%s\s*=([^=].*)" % re.escape(ptrname), line)
            if assignment is None or re.search(r"\b%s\b" % re.escape(ptrname), assignment.group(1)):
                continue
            del self._late_pending[key]
            # The only writer of a scalar no other scope sees: written once, then only read
            const = "const " if len(info["writers"]) == 1 else ""
            return "%s%s %s" % (const, info["ctype"], line)
        return line

    def emit_pending_late_decls(self, cfg, state_id, tasklet, callsite_stream) -> None:
        """Emit before ``tasklet`` the deferred ``T x;`` of every scalar it uses first."""
        if not self._late_pending:
            return
        for key, info in list(self._late_pending.items()):
            if id(tasklet) not in info["tasklets"]:
                continue
            zero = " = 0" if info["setzero"] else ""
            callsite_stream.write("%s %s%s;" % (info["ctype"], info["ptrname"], zero), cfg, state_id, tasklet)
            del self._late_pending[key]

    def array_index_access(self, sdfg, desc, data_name: str):
        """Register the ``<array>_idx`` helper of ``data_name`` and return ``(ptrname, fnname, ndim,
        extra_syms)``, or None for a by-value scalar."""
        ptrname = self.ptr(data_name, desc, sdfg)
        if self._is_value_scalar(ptrname, desc):
            return None
        ndim = len(desc.shape)
        # ``a_idx(i0) { return i0; }`` is text an agent reads at every access for nothing.
        identity = ndim == 1 and str(desc.strides[0]) == "1" and str(desc.offset[0]) == "0"
        if not cpf_lowering.index_helpers() or (cpf_lowering.standalone() and identity):
            strides = tuple(
                (position, symbolic.pystr_to_symbolic(str(stride)))
                for position, stride in enumerate(desc.strides)
                if symbolic.pystr_to_symbolic(str(stride)) != 0
            )
            offset = as_basic(flat_offset([0] * ndim, desc))
            return IndexAccess(
                ptrname,
                "",
                ndim,
                [],
                tuple(p for p, stride in strides),
                strides,
                offset,
                lambda n: self.wide_name(sdfg, n),
                cpf_lowering.dereferenced_out_parameter(sdfg, desc),
            )
        fnname, extra_syms = self._register_index_function(data_name, desc)
        return IndexAccess(ptrname, fnname, ndim, extra_syms, self._index_kept[fnname])

    def wide_name(self, sdfg, name: str) -> bool:
        """Whether ``name`` is declared with a 64-bit integer type: a map parameter (``map_loop_ctypes``), a
        variable the dispatcher declared (a GPU thread index), or an SDFG symbol."""
        if name in self.loop_variable_bytes:
            return self.loop_variable_bytes[name] >= 8
        for registry in (self._dispatcher.defined_vars, self.calling_codegen._dispatcher.defined_vars):
            if registry.has(name):
                return registry.get(name)[1].strip() in WIDE_INTEGER_CTYPES
        return name in sdfg.symbols and sdfg.symbols[name].bytes >= 8

    def _is_value_scalar(self, ptrname: str, desc) -> bool:
        # Plain value (``x``) or pointer (``x[...]``), by the emitted DefinedType; an undeclared name falls
        # back to storage (a GPU-global Scalar is a device pointer).
        for registry in (self._dispatcher.defined_vars, self._dispatcher.declared_arrays):
            if registry.has(ptrname):
                defined_type, _ = registry.get(ptrname)
                return defined_type == DefinedType.Scalar
        return isinstance(desc, dt.Scalar) and desc.storage != dtypes.StorageType.GPU_Global

    def unshadowed_helper_name(self, fnname: str, registry: dict[str, str]) -> str:
        """``fnname``, or a fresh name when a container, symbol or constant of the program is called ``fnname``:
        helpers are file-scope functions, so a parameter or local of the same name shadows them at every call."""
        if self._program_names is None:
            self._program_names = {
                name
                for sd in self._program_sdfg.all_sdfgs_recursive()
                for names in (sd.arrays, sd.symbols, sd.constants)
                for name in names
            }
        if fnname not in self._program_names:
            return fnname
        return find_new_name(fnname, self._program_names | registry.keys())

    def _register_index_function(self, data_name: str, desc):
        # Register the ``<name>_idx`` helper once per signature; return (name, extra symbol names).
        ndim = len(desc.shape)
        # Placeholders first: the readable names are chosen once the extent symbols are known.
        placeholders = [symbolic.symbol("__d%d" % i) for i in range(ndim)]
        free = as_basic(flat_offset(placeholders, desc)).free_symbols
        extra = sorted((free - set(placeholders)), key=lambda s: str(s))
        extra_names = [str(s) for s in extra]

        base = re.sub(r"\W", "_", data_name)
        sig = (ndim, tuple(str(s) for s in desc.strides), tuple(str(o) for o in desc.offset))
        key = (base, sig)
        if key in self._index_sig_to_name:
            return self._index_sig_to_name[key], extra_names

        fnname = base + "_idx"
        if fnname in self._index_functions:  # same name, different signature
            fnname = "%s_%dd_%d_idx" % (base, ndim, len(self._index_sig_to_name))
        fnname = self.unshadowed_helper_name(fnname, self._index_functions)
        self._index_sig_to_name[key] = fnname

        dim_syms = [symbolic.symbol(name) for name in index_parameter_names(ndim, extra_names)]
        flatexpr = flat_offset(dim_syms, desc)
        ctype = "int64_t"
        # A CPF helper takes only the indices its body reads (a dimension of stride 0 reads none).
        kept = tuple(range(ndim))
        if cpf_lowering.standalone():
            kept = tuple(position for position in kept if placeholders[position] in free)
        self._index_kept[fnname] = kept
        parameters = [str(dim_syms[position]) for position in kept] + list(extra_names)
        self._index_functions[fnname] = format_index_helper(
            index_function_qualifier(), ctype, fnname, parameters, sym2cpp(flatexpr)
        )
        return fnname, extra_names

    def _register_size_function(self, data_name: str, desc) -> tuple[str, list[str]] | None:
        # Register the ``<array>_size`` helper of ``desc.total_size``; return (name, call args), or None
        # for a bare symbol (no readability win) or a data-dependent size, whose container would not be in
        # scope in a free-standing helper (spmv's ``A_indptr[i + 1] - A_indptr[i]``).
        total = symbolic.pystr_to_symbolic(str(desc.total_size))
        if total.is_Symbol:
            return None
        if symbolic.arrays(total):
            return None
        free = sorted(total.free_symbols, key=lambda s: str(s))
        call_args = [str(s) for s in free]
        is_constant = len(free) == 0

        base = re.sub(r"\W", "_", data_name)
        sig = (str(total), tuple(call_args))
        key = (base, sig)
        if key in self._size_sig_to_name:
            return self._size_sig_to_name[key], call_args

        fnname = base + "_size"
        if fnname in self._size_functions:  # same name, different signature
            fnname = "%s_%d_size" % (base, len(self._size_sig_to_name))
        fnname = self.unshadowed_helper_name(fnname, self._size_functions)
        self._size_sig_to_name[key] = fnname

        self._size_functions[fnname] = format_index_helper(
            size_qualifier(is_constant), "int64_t", fnname, list(call_args), sym2cpp(total)
        )
        return fnname, call_args


class NestedMultiDimSubscriptLowerer(ast.NodeTransformer):
    """Rewrites a nested multi-dim subscript (``idx[i, j]``) inside an index expression to its
    ``<array>_idx`` text. Left as a ``Tuple`` slice it would lower to ``std::make_tuple``; a rank-1 nested
    subscript already round-trips and is left alone."""

    def __init__(self, remover: "ReadableKeywordRemover"):
        self.remover = remover

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        if isinstance(node.slice, ast.Tuple) and self.remover._is_bare_data(rname(node)):
            access = self.remover._bare_access(node)
            if access is not None:
                return ast.copy_location(ast.Name(id=access), node)
        return self.generic_visit(node)


class ReadableKeywordRemover(cpp.DaCeKeywordRemover):
    """The classic keyword remover that also lowers direct array accesses (``A[i, j]`` for ``A`` in
    ``sdfg.arrays``, left by InlineTaskletConnectors) to ``A[A_idx(i, j, ...)]``."""

    def __init__(self, sdfg, memlets, constants, codegen, defined_symbols=None):
        super().__init__(sdfg, memlets, constants, codegen, defined_symbols)
        #: Operand text -> dtype for the statements rendered here, so the C++ printer can type a bare
        #: literal against a ``dace::float16`` operand. Inlined connectors are keyed by their access text.
        self.operand_dtypes: dict[str, dtypes.typeclass] = {
            conn: entry[3] for conn, entry in memlets.items() if conn is not None
        }

    def _is_bare_data(self, name: str) -> bool:
        return name not in self.memlets and name not in self.constants and name in self.sdfg.arrays

    def _scalar_constant_name(self, name: str) -> str | None:
        # A 0-d SDFG constant (a PromoteConstantTransients-promoted scalar) is a bare ``constexpr T name``; the classic
        # ``_subscript_expr`` would fail on its empty stride list.
        if name in self.constants and numpy.ndim(self.constants[name]) == 0:
            return name
        return None

    def _bare_access(self, node: ast.AST) -> str | None:
        # C++ access for a direct (inlined) access to an SDFG array.
        name = rname(node)
        desc = self.sdfg.arrays[name]
        info = self.codegen.array_index_access(self.sdfg, desc, name)
        if info is None:
            return self.codegen.ptr(name, desc, self.sdfg)
        if not isinstance(node, ast.Subscript):
            return None
        indices = self._index_list(node.slice)
        if len(indices) != info.ndim:
            return None
        # An index that reads a container (``A[i + off[0]]``) names it as the generated code does.
        indices = [cpp.containers_by_pointer(self.sdfg, symbolic.pystr_to_symbolic(ix), self.codegen) for ix in indices]
        return format_index_access(info, indices)

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        target_node = node.targets[-1]
        target = rname(target_node)
        if not self._is_bare_data(target):
            return super().visit_Assign(node)
        # A bare-data target is never WCR. One statement, so the unparser does not declare the LHS ``auto``.
        value = self.visit(astutils.copy_tree(node.value))
        lhs = self._bare_access(target_node)
        if lhs is None:
            return self.generic_visit(node)
        # ``IT(c, v)`` is no C++ function: ``cpp_assignment`` lowers it to ``if (c) { lhs = v; }``
        plain = cppunparse.cpp_assignment(
            lhs, value, defined_symbols={**self.defined_symbols, **self.operand_dtypes}, data_names=self.operand_dtypes
        )
        return self._replace_assignment(ast.Name(id=plain), node)

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        target = rname(node)
        bare_const = self._scalar_constant_name(target)
        if bare_const is not None:
            return ast.copy_location(ast.Name(id=bare_const), node)
        if not self._is_bare_data(target):
            return super().visit_Subscript(node)
        access = self._bare_access(node)
        if access is None:
            return self.generic_visit(node)
        self.operand_dtypes[access] = self.sdfg.arrays[target].dtype
        return ast.copy_location(ast.Name(id=access), node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        name = rname(node)
        if self._is_bare_data(name):
            desc = self.sdfg.arrays[name]
            ptrname = self.codegen.ptr(name, desc, self.sdfg)
            if self.codegen._is_value_scalar(ptrname, desc):
                self.operand_dtypes[ptrname] = desc.dtype
                return ast.copy_location(ast.Name(id=ptrname), node)
        return super().visit_Name(node)

    def _index_list(self, slicenode: ast.AST) -> list[str]:
        lowerer = NestedMultiDimSubscriptLowerer(self)
        return [ast.unparse(lowerer.visit(astutils.copy_tree(e))) for e in index_expr_nodes(slicenode)]
