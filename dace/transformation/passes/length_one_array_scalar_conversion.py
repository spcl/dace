# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Passes that move data between length-1 ``Array`` and ``Scalar`` form.

``ConvertLengthOneArraysToScalars`` rewrites every length-1 ``Array`` (shape ``(1,)``) to a true
``Scalar`` and drops the now-redundant ``[0]`` accessors from interstate-edge assignments,
conditional-block guards, loop-region conditions and memlet subsets.
``ConvertScalarsToLengthOneArrays`` is the inverse (``Scalar`` -> length-1 ``Array``).

Transient descriptors are rewritten IN PLACE (same name): a transient is SDFG-internal, so turning it
into the other form changes nothing a caller sees.

A NON-transient descriptor is part of the SDFG signature -- rewriting it in place would change the
caller's contract (the caller passes a 1-element numpy buffer for an ``Array`` but a by-value scalar
for a ``Scalar``, and a by-value scalar cannot receive a written-back result). ``preserve_abi`` is how
such a descriptor is converted anyway WITHOUT touching that contract: it is never rewritten, only
STAGED through copy states, so the SDFG signature is byte-identical after the pass while the body
computes on the other form. Set ``preserve_abi`` to opt in; left clear, non-transients are skipped
entirely and only transients convert.

Staging one non-transient means:

* the signature descriptor ``alpha`` (a length-1 ``Array``) is KEPT,
* a fresh transient ``Scalar`` ``scal_alpha`` is introduced and every body reference to ``alpha`` is
  repointed to it,
* a copy-IN ``scal_alpha = alpha[0]`` is prepended in a new start state (only if ``alpha`` is read or
  written: the copy-out reads the old value on a path that does not write),
* a copy-OUT ``alpha[0] = scal_alpha`` is appended in a new sink state (only if ``alpha`` is written).

The whole SDFG body then computes on the plain scalar while the signature is unchanged. The inverse
pass stages a non-transient ``Scalar`` into a length-1 ``Array`` the same way. The fresh descriptor is
always allocated with ``find_new_name`` so repeated forward/inverse application never collides on a
name it created earlier.

The HLFIR Fortran frontend uses ``ConvertLengthOneArraysToScalars`` as a post-generation cleanup:
``Scalar`` data on the SDFG signature binds to a plain Python ``int`` / ``float`` whereas a length-1
``Array`` needs a 1-element numpy buffer.
"""

import ast
import itertools
import re
from collections.abc import Callable
from collections.abc import Set as AbstractSet

from ordered_set import OrderedSet

import dace
from dace import Memlet, dtypes, properties, subsets, symbolic
from dace.libraries.standard.nodes.reduce import Reduce
from dace.properties import CodeBlock
from dace.sdfg import SDFG, InterstateEdge, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ConditionalBlock, LoopRegion, ReturnBlock, is_read
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation

#: Rewrites one source-text slot; see :func:`rewrite_code_slots`.
CodeSlotRewriter = Callable[[str], str]


def rewrite_code_slots(sdfg: SDFG, rewrite: CodeSlotRewriter) -> None:
    """Apply ``rewrite`` to every slot of ``sdfg`` that names a descriptor as source TEXT rather than
    through a memlet: interstate-edge assignments and conditions, ``ConditionalBlock`` branch guards,
    ``LoopRegion`` init / update / condition statements, and ``NestedSDFG.symbol_mapping`` values.

    Shared by every pass that swaps a descriptor between ``Scalar`` and length-1 ``Array`` form: the
    slots to visit are a property of the SDFG state machine, not of the direction of the swap, so only
    the per-slot string transform differs between callers.

    Scoped to ``sdfg`` alone -- it does NOT descend into nested SDFGs, because which inner descriptor
    a rewritten outer name corresponds to is pass-specific (connector matching vs. a transient-only
    rule), and a blind descent would rewrite an unrelated inner descriptor that merely shares the name.

    :param sdfg: SDFG whose code slots are rewritten in place.
    :param rewrite: maps a slot's source text to its replacement.
    """
    for edge in sdfg.all_interstate_edges():
        ise = edge.data
        if ise is None:
            continue
        for key, value in list(ise.assignments.items()):
            if isinstance(value, str):
                ise.assignments[key] = rewrite(value)
        if isinstance(ise.condition, CodeBlock):
            ise.condition = CodeBlock(rewrite(ise.condition.as_string), ise.condition.language)

    for block in sdfg.all_control_flow_blocks():
        if isinstance(block, ConditionalBlock):
            for branch in block.branches:
                # Mutate the CodeBlock rather than reassigning the entry: ``add_branch`` appends a
                # list but ``remove_branch`` rebuilds them as tuples, so assignment raises there.
                if isinstance(branch[0], CodeBlock):
                    branch[0].as_string = rewrite(branch[0].as_string)
        elif isinstance(block, LoopRegion):
            # init/update are optional -- a ``while`` LoopRegion has only the condition.
            if isinstance(block.init_statement, CodeBlock):
                block.init_statement = CodeBlock(rewrite(block.init_statement.as_string), block.init_statement.language)
            if isinstance(block.update_statement, CodeBlock):
                block.update_statement = CodeBlock(
                    rewrite(block.update_statement.as_string), block.update_statement.language
                )
            if isinstance(block.loop_condition, CodeBlock):
                block.loop_condition = CodeBlock(rewrite(block.loop_condition.as_string), block.loop_condition.language)

    for state in sdfg.states():
        for node in state.nodes():
            if not isinstance(node, nodes.NestedSDFG):
                continue
            for key, value in list(node.symbol_mapping.items()):
                text = value if isinstance(value, str) else str(value)
                rewritten = rewrite(text)
                if rewritten != text:
                    # Parse the text that ``rewrite`` returns into a symbolic expression before storing
                    # it. The mapping is declared to hold symbolic expressions, and code that asks a raw
                    # string whether it is symbolic is told no. Stored as text, ``'nat * nh'`` looks
                    # like a constant to ``ConstantPropagation``, which then substitutes the caller's
                    # symbol names into a nest that has no mapping for them (npbench ``vexx_k``). The
                    # rewrite is an AST round trip, so it reprints even an untouched value and this
                    # branch is taken far more often than a rename actually happens.
                    node.symbol_mapping[key] = symbolic.pystr_to_symbolic(rewritten)


class ScalarRefRewriter(ast.NodeTransformer):
    """Collapse ``old[i]`` to ``new`` and rename a bare ``old`` to ``new``.

    Any element index collapses, literal or computed, one per dimension of an all-ones array: the array has
    one element, so whatever the index expressions are, they name element 0. A computed index left in place
    would subscript the new scalar, as in ``scal_index_xk[index_xkq_index]`` on npbench ``vexx_k``, which does
    not compile.

    :param rename: Mapping from each rewritten descriptor's old name to its new name.
    """

    def __init__(self, rename: dict[str, str]):
        self.rename = rename

    def visit_Subscript(self, node: ast.Subscript):
        index = node.slice.value if isinstance(node.slice, ast.Index) else node.slice
        indices = index.elts if isinstance(index, ast.Tuple) else [index]
        if (
            isinstance(node.value, ast.Name)
            and node.value.id in self.rename
            and not any(isinstance(i, ast.Slice) for i in indices)
        ):
            return ast.copy_location(ast.Name(id=self.rename[node.value.id], ctx=node.ctx), node)
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name):
        if node.id in self.rename:
            return ast.copy_location(ast.Name(id=self.rename[node.id], ctx=node.ctx), node)
        return node


class ElementRefRewriter(ast.NodeTransformer):
    """Inverse of :class:`ScalarRefRewriter`: point a bare ``old`` at ``new[0]``.

    :param rename: Mapping from each rewritten descriptor's old name to its new name.
    """

    def __init__(self, rename: dict[str, str]):
        self.rename = rename

    def visit_Subscript(self, node: ast.Subscript):
        # An already-subscripted reference is only renamed; its index is rewritten on its own.
        if isinstance(node.value, ast.Name) and node.value.id in self.rename:
            node.slice = self.visit(node.slice)
            node.value = ast.Name(id=self.rename[node.value.id], ctx=node.value.ctx)
            return node
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name):
        if node.id not in self.rename:
            return node
        element = ast.Subscript(
            value=ast.Name(id=self.rename[node.id], ctx=ast.Load()), slice=ast.Constant(value=0), ctx=node.ctx
        )
        return ast.fix_missing_locations(ast.copy_location(element, node))


def _rewrite_with(expr: str, rewriter: ast.NodeTransformer) -> str:
    """Apply ``rewriter`` to ``expr`` parsed as Python.

    :param expr: Source expression to rewrite; text that does not parse is returned unchanged.
    :param rewriter: Transformer to apply to the parsed tree.
    :returns: The rewritten source.
    """
    try:
        tree = ast.parse(expr)
    except SyntaxError:
        return expr
    # ``ast.unparse``, not ``astutils.unparse``: the latter parenthesizes every binary operation,
    # which would rewrite slots this pass did not touch.
    return ast.unparse(rewriter.visit(tree))


def rewrite_refs(expr: str, rename: dict[str, str]) -> str:
    """Collapse each rewritten descriptor's redundant ``old[0]`` accessor and rename it to ``new``.

    An attribute (``obj.old``) is never a descriptor reference, and a name inside a string literal is
    not code; the AST distinguishes both. When ``old == new`` this only strips the ``[0]``.

    :param expr: Source expression to rewrite.
    :param rename: Mapping from each rewritten descriptor's old name to its new name.
    :returns: ``expr`` with each ``old[0]`` / ``old`` rewritten to ``new``.
    """
    return _rewrite_with(expr, ScalarRefRewriter(rename))


def rewrite_refs_to_element(expr: str, rename: dict[str, str]) -> str:
    """Inverse of :func:`rewrite_refs`: point a bare reference at element 0 of a now-length-1 array.

    :param expr: Source expression to rewrite.
    :param rename: Mapping from each rewritten descriptor's old name to its new name.
    :returns: ``expr`` with each bare ``old`` rewritten to ``new[0]``.
    """
    return _rewrite_with(expr, ElementRefRewriter(rename))


def repoint_memlet_to_element(edge: "dace.sdfg.graph.MultiConnectorEdge", rename: dict[str, str]) -> None:
    """Re-point one edge's memlet at the rewritten descriptors, collapsing each rewritten side's subset
    to the single element ``0``.

    A memlet names only ONE side of a copy edge (``data`` / ``subset``); the opposite side's index
    lives in ``other_subset``. The two sides are rewritten INDEPENDENTLY here -- the named side being
    a rewritten descriptor says nothing about the other side, whose index must survive untouched when
    it is not itself rewritten. Mutating in place (rather than building a replacement ``Memlet`` from
    a handful of fields) is what keeps ``other_subset`` -- and volume, ``wcr_nonatomic``, ``allow_oob``
    and the cached src/dst orientation -- from being silently dropped.

    :param edge: edge whose memlet is rewritten in place.
    :param rename: mapping from each rewritten descriptor's old name to its new name.
    """
    mem = edge.data
    # An empty memlet is a pure ORDERING edge -- it names no descriptor and must survive untouched.
    if mem is None or mem.is_empty() or mem.data is None:
        return
    if mem.data in rename:
        mem.data = rename[mem.data]
        mem.subset = subsets.Range.from_string("0")
    # The other side collapses only when IT is a rewritten descriptor, else validation rejects the rank.
    if mem.other_subset is not None and any(
        isinstance(n, nodes.AccessNode) and n.data in rename.values() and n.data != mem.data
        for n in (edge.src, edge.dst)
    ):
        mem.other_subset = subsets.Range.from_string("0")


#: A bare identifier, not preceded by a word character or ``.``: every name a code slot can reference.
IDENTIFIER_RE = re.compile(r"(?<![\w.])([A-Za-z_]\w*)")


def one_element(desc: "dace.data.Data") -> bool:
    """Whether every extent of ``desc`` is 1, symbolic extents that simplify to 1 included."""
    return all(symbolic.equal(dim, 1) is True for dim in desc.shape)


#: The library connectors that write one result element: a dot product's, a LAPACK routine's ``info``.
RESULT_CONNECTORS = frozenset({"_result", "_res"})


def single_result(edge: "dace.sdfg.graph.MultiConnectorEdge", lib: nodes.LibraryNode) -> bool:
    """Whether ``lib`` writes one element through ``edge``: its expansion declares that output a ``(1,)`` array, which a
    Scalar feeds (``Array.is_equivalent``)."""
    if edge.src is not lib or edge.data.wcr is not None:
        return False
    if edge.src_conn not in RESULT_CONNECTORS and not (isinstance(lib, Reduce) and edge.src_conn == "_out"):
        return False
    # A GPU expansion (``CUDA (block)``, ``GPUAuto``) is raw C++ that indexes its output ``out[0]``
    if lib.schedule in dtypes.GPU_SCHEDULES or (lib.implementation or "").startswith(("CUDA", "GPU")):
        return False
    return symbolic.equal(edge.data.subset.num_elements(), 1) is True


def scalarize_descriptor(sdfg: SDFG, name: str) -> None:
    """Turn the one-element array ``name`` of ``sdfg`` into a Scalar of the same transience in place, and index it
    as one in every memlet and code slot of ``sdfg``."""
    arr = sdfg.arrays[name]
    sdfg.remove_data(name, validate=False)
    sdfg.add_scalar(
        name,
        dtype=arr.dtype,
        storage=dtypes.StorageType.Default if arr.storage == dtypes.StorageType.CPU_Heap else arr.storage,
        transient=arr.transient,
        lifetime=arr.lifetime,
        debuginfo=arr.debuginfo,
        find_new_name=False,
    )
    rename = {name: name}
    for state in sdfg.states():
        for edge in state.edges():
            repoint_memlet_to_element(edge, rename)
    rewrite_code_slots(sdfg, lambda text: rewrite_refs(text, rename))


def control_flow_reads(sdfg: SDFG) -> OrderedSet[str]:
    """Names ``sdfg`` reads from control flow: gate conditions, loop bounds, assignment right-hand sides.

    Staging repoints those references at the staged descriptor, so they count as reads for the copy-in
    decision although no AccessNode exists; without them a gate scalar is declared, read and never written.
    """
    names: OrderedSet[str] = OrderedSet()

    def collect(src: str) -> str:
        names.update(IDENTIFIER_RE.findall(src))
        return src

    rewrite_code_slots(sdfg, collect)
    return names


def descriptor_is_written(sdfg: SDFG, name: str) -> bool:
    """True if ``name`` is written anywhere in ``sdfg`` (some AccessNode of it has a non-empty in-edge).

    An empty-memlet in-edge only orders the node after its source and moves no data.
    """
    for state in sdfg.states():
        for node in state.nodes():
            if (
                isinstance(node, nodes.AccessNode)
                and node.data == name
                and any(not edge.data.is_empty() for edge in state.in_edges(node))
            ):
                return True
    return False


def descriptor_access_summary(sdfg: SDFG) -> tuple[set[str], set[str], set[str]]:
    """``(read, written, written_by_gpu_map)`` name sets for every descriptor of ``sdfg``, in one
    walk -- the same answers as the three predicates above, asked for all names at once."""
    read: set[str] = set()
    written: set[str] = set()
    gpu_written: set[str] = set()
    for state in sdfg.states():
        for node in state.nodes():
            if not isinstance(node, nodes.AccessNode):
                continue
            if is_read(state, node):
                read.add(node.data)
            in_edges = state.in_edges(node)
            if any(not e.data.is_empty() for e in in_edges):
                written.add(node.data)
                if any(
                    isinstance(e.src, nodes.MapExit) and e.src.map.schedule in dtypes.GPU_SCHEDULES for e in in_edges
                ):
                    gpu_written.add(node.data)
    return read, written, gpu_written


def staging_access_summary(sdfg: SDFG, stage_nontransients: bool) -> tuple[set[str], set[str], set[str]]:
    """:func:`descriptor_access_summary`, with control-flow reads counted as reads when staging."""
    read, written, gpu_written = descriptor_access_summary(sdfg)
    if stage_nontransients:
        read = read | control_flow_reads(sdfg)
    return read, written, gpu_written


#: Label prefixes of the states staging creates; ``add_state`` uniquifies, so match by prefix.
STAGING_STATE_PREFIXES = ("stage_copyin", "stage_copyout")


def restaging_skips(sdfg: SDFG, read: set[str], written: set[str]) -> OrderedSet[str]:
    """Signature names staging leaves alone: optional ones, which may be absent where the copies stand, unreferenced ones,
    and ones only earlier staging states reference.

    Staging keeps the signature array, so without the second group a re-run finds it eligible again and
    chains another copy hop onto the first.
    """
    in_staging: OrderedSet[str] = OrderedSet()
    elsewhere: OrderedSet[str] = OrderedSet()
    for state in sdfg.states():
        names = in_staging if state.label.startswith(STAGING_STATE_PREFIXES) else elsewhere
        names.update(node.data for node in state.data_nodes())
    staged_only = in_staging - elsewhere
    return OrderedSet(
        name
        for name, desc in sdfg.arrays.items()
        if not desc.transient
        and (
            (isinstance(desc, dace.data.Array) and desc.optional)
            or name in staged_only
            or (name not in read and name not in written)
        )
    )


def _copyin_state(sdfg: SDFG) -> SDFGState:
    """A new start state to hold copy-IN edges (prepended before the current start)."""
    return sdfg.add_state_before(sdfg.start_state, "stage_copyin", is_start_block=True)


def _copyout_states(sdfg: SDFG) -> list[SDFGState]:
    """New states to hold copy-OUT edges: a sink that all top-level sinks lead into, and one before each return."""
    returns = [block for block in sdfg.all_control_flow_blocks() if isinstance(block, ReturnBlock)]
    sinks = [n for n in sdfg.nodes() if sdfg.out_degree(n) == 0 and n not in returns]
    outs = []
    if sinks:
        outs.append(sdfg.add_state("stage_copyout"))
        for s in sinks:
            sdfg.add_edge(s, outs[0], InterstateEdge())
    for block in returns:
        region = block.parent_graph
        outs.append(region.add_state_before(block, "stage_copyout", is_start_block=block is region.start_block))
    return outs


def scalars_nests_only_read(sdfg: SDFG) -> set[str]:
    """The transient ``Scalar``s of ``sdfg`` that some nested SDFG takes and no nested SDFG writes."""
    taken: set[str] = set()
    written: set[str] = set()
    for state in sdfg.states():
        for nest in state.nodes():
            if not isinstance(nest, nodes.NestedSDFG):
                continue
            taken.update(e.data.data for e in state.in_edges(nest) if e.data.data is not None)
            written.update(e.data.data for e in state.out_edges(nest) if e.data.data is not None)
    return {
        name
        for name in taken - written
        if type(sdfg.arrays.get(name)) is dace.data.Scalar and sdfg.arrays[name].transient
    }


@properties.make_properties
@transformation.explicit_cf_compatible
class ConvertLengthOneArraysToScalars(ppl.Pass):
    """Rewrite every length-1 ``Array`` (shape ``(1,)``) to a true ``Scalar`` of the same dtype, and
    drop the ``[0]`` accessors that referenced it. Transient arrays are rewritten in place; a
    non-transient array is STAGED into a fresh transient scalar (with copy-in/out) only when
    ``preserve_abi`` is set -- see the module docstring.

    Length-1 arrays of an ``opaque`` dtype (an external handle such as ``MPI_Request`` / ``MPI_Comm``)
    are left untouched: a consumer that takes the handle through a pointer connector needs the source
    to stay an ``Array`` so it lowers to a pointer. A ``View`` (or a length-1 array that backs one) is
    left untouched too: a ``Scalar`` cannot carry the ``views`` alias edge, and a scalar source is
    emitted ``const`` so a write through the view fails to compile.

    :param recursive: Recurse into nested SDFGs (only their transient length-1 arrays are rewritten --
        a non-transient nested-SDFG arg is part of its parent's signature).
    :param preserve_abi: Also convert non-transient (signature) length-1 arrays, keeping the ABI
        intact: the array stays on the signature and is STAGED into a fresh transient scalar with a
        copy-in (first state) and copy-out (last state), never rewritten. Default ``False`` -- only
        transient arrays are scalarized.
    :param filter: Optional whitelist NARROWING which top-level descriptors are eligible. ``None``
        (default) -- no restriction. A set -- rewrite ONLY named descriptors that are ALSO eligible
        under the other gates; an empty set rewrites nothing. Gates the top-level rewrite only, not the
        nested-SDFG transient recursion.
    :param single_element: Also rewrite a higher-rank single-element array (every dim == 1, e.g. a
        ``(1, 1)`` map-fusion scratch buffer), not just a rank-1 length-1 array.
    :param skip_gpu_outputs: If ``True``, length-1 arrays that are outputs of a GPU-scheduled map are
        left as arrays. This is useful right before CPU codegen, where scalarizing a GPU kernel output
        would force an expensive round-trip through the host scalar ABI.
    """

    recursive = properties.Property(
        dtype=bool, default=True, category="Applicability", desc="Recurse into nested SDFGs (transient-only there)."
    )
    preserve_abi = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="Convert non-transient length-1 arrays too, keeping the ABI intact by staging them into "
        "fresh transient scalars (copy-in/out) instead of rewriting the signature array. Default only "
        "scalarizes transients.",
    )
    filter = properties.SetProperty(
        element_type=str,
        default=None,
        allow_none=True,
        category="Applicability",
        desc="Optional whitelist restricting which top-level descriptors are eligible. ``None`` -- no "
        "restriction. A set -- only named descriptors that are ALSO eligible under the other gates are "
        "rewritten; an empty set rewrites nothing. Does not gate the nested-SDFG recursion.",
    )
    single_element = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="Also rewrite a higher-rank single-element array (every dim == 1, e.g. a (1, 1) map-fusion "
        "scratch buffer), not just a rank-1 length-1 array.",
    )
    skip_gpu_outputs = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="Leave length-1 arrays that are outputs of GPU-scheduled maps as arrays.",
    )

    def __init__(
        self,
        recursive: bool = True,
        preserve_abi: bool = False,
        filter: "AbstractSet[str] | None" = None,
        single_element: bool = False,
        skip_gpu_outputs: bool = False,
    ):
        super().__init__()
        self.recursive = recursive
        self.preserve_abi = preserve_abi
        self.filter = None if filter is None else frozenset(filter)
        self.single_element = single_element
        self.skip_gpu_outputs = skip_gpu_outputs

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.Memlets | ppl.Modifies.Symbols | ppl.Modifies.States

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def _blocked_descriptors(self, sdfg: SDFG) -> set[str]:
        """Descriptor names that must stay ``Array`` regardless of shape.

        Four reasons, decided in one walk over the access nodes:

        * a ``View`` cannot carry the ``views`` alias edge, so a length-1 array that BACKS a view
          must stay an aliasable source;
        * a neighbor generates code we cannot rewrite from ``buf[0]`` to ``buf``: an unexpanded
          library node, a non-Python (C++) tasklet, or a GPU-scheduled map that uses the buffer as a
          multi-thread collective;
        * a nested SDFG takes a higher-rank single-element array through a connector;
        * a device array may alias: a device ``Scalar`` is a pointer too, but cannot say so.

        For GPU maps we only block the *input* side (edges into a ``MapEntry``) and the *partial* side
        (edges from an inside node into a ``MapExit``). A ``MapExit``-to-outside edge is a normal map
        output; it can be scalarized and is widened back by ``PromoteGPUScalarsToArrays`` when needed.
        """
        blocked: set[str] = set()
        for state in sdfg.states():
            for node in state.nodes():
                if not isinstance(node, nodes.AccessNode):
                    continue
                arr = sdfg.arrays.get(node.data)
                if isinstance(arr, dace.data.View):
                    ve = sdutil.get_view_edge(state, node)
                    if ve is not None:
                        other = ve.src if ve.dst is node else ve.dst
                        if isinstance(other, nodes.AccessNode):
                            blocked.add(other.data)
                if not isinstance(arr, dace.data.Array):
                    continue
                if arr.may_alias and arr.storage == dtypes.StorageType.GPU_Global:
                    blocked.add(node.data)
                    continue
                for edge in itertools.chain(state.in_edges(node), state.out_edges(node)):
                    nb = edge.src if edge.dst is node else edge.dst
                    if self.neighbor_keeps_array(state, edge, nb, node.data):
                        blocked.add(node.data)
                        break
                    # An empty memlet only orders a map-local buffer inside its scope: no kernel input or output.
                    if edge.data.is_empty():
                        continue
                    if isinstance(nb, nodes.MapEntry) and nb.map.schedule in dtypes.GPU_SCHEDULES:
                        # Blocks arrays feeding the entry (node -> MapEntry) and arrays living inside
                        # the body that receive an input from it (MapEntry -> node).
                        blocked.add(node.data)
                        break
                    if isinstance(nb, nodes.MapExit) and nb.map.schedule in dtypes.GPU_SCHEDULES:
                        # Partial WCR outputs from inside the body (node -> MapExit) are always
                        # blocked: codegen cannot emit them as a scalar collective.
                        if edge.src is node:
                            blocked.add(node.data)
                            break
                        # Normal MapExit -> outside outputs are allowed by default, but the caller may
                        # opt out: scalarizing a non-transient GPU kernel output forces a host scalar ABI
                        # round-trip. Transient outputs are scalarized and widened back by the GPU-scalar
                        # promotion pass when they live in device memory.
                        if self.skip_gpu_outputs and edge.dst is node and not arr.transient:
                            blocked.add(node.data)
                            break
        return blocked

    def connector_follows(
        self, state: SDFGState, nest: nodes.NestedSDFG, edge: "dace.sdfg.graph.MultiConnectorEdge", name: str
    ) -> bool:
        """Whether the descriptor ``nest`` takes ``name`` through can become a Scalar with it: one element, a
        connector that carries ``name`` alone, and nothing inside ``nest`` that keeps it an array."""
        conn = edge.dst_conn if edge.dst is nest else edge.src_conn
        inner = nest.sdfg.arrays.get(conn)
        if any(e.data.data != name for e in state.all_edges(nest) if conn in (e.dst_conn, e.src_conn)):
            return False
        if type(inner) is dace.data.Scalar:
            return True
        if type(inner) is not dace.data.Array or not one_element(inner) or isinstance(inner.dtype, dtypes.opaque):
            return False
        return conn not in self._blocked_descriptors(nest.sdfg)

    def neighbor_keeps_array(
        self, state: SDFGState, edge: "dace.sdfg.graph.MultiConnectorEdge", nb: nodes.Node, name: str
    ) -> bool:
        """Whether ``nb``, at the other end of ``edge``, generates code that needs ``name`` to stay an array: a library
        node other than one writing a single result, a non-Python tasklet, a nested SDFG whose connector cannot
        follow."""
        if isinstance(nb, nodes.LibraryNode):
            return not single_result(edge, nb)
        if isinstance(nb, nodes.Tasklet):
            return nb.language != dtypes.Language.Python
        # A connector takes a Scalar for a ``(1,)`` array only (``Array.is_equivalent``): a higher rank needs the
        # nested SDFG's own descriptor to become a Scalar with it.
        return isinstance(nb, nodes.NestedSDFG) and not self.nest_takes(state, nb, edge, name)

    def nest_takes(
        self, state: SDFGState, nest: nodes.NestedSDFG, edge: "dace.sdfg.graph.MultiConnectorEdge", name: str
    ) -> bool:
        """Whether ``nest`` still takes ``name`` once it is a Scalar: a ``(1,)`` array connector does as it is."""
        return len(state.sdfg.arrays[name].shape) == 1 or self.connector_follows(state, nest, edge, name)

    def scalarize_connectors(self, sdfg: SDFG, names: set[str]) -> None:
        """Make each one-element descriptor through which a nested SDFG of ``sdfg`` takes one of ``names`` a
        Scalar, and so on into the nests inside it: the caller passes ``&s``, the callee reads ``s``."""
        for state in sdfg.states():
            for nest in [n for n in state.nodes() if isinstance(n, nodes.NestedSDFG)]:
                followed: set[str] = set()
                for edge in state.all_edges(nest):
                    conn = edge.dst_conn if edge.dst is nest else edge.src_conn
                    if edge.data.data not in names or conn in followed:
                        continue
                    if not self.connector_follows(state, nest, edge, edge.data.data):
                        continue
                    if type(nest.sdfg.arrays[conn]) is dace.data.Array:
                        scalarize_descriptor(nest.sdfg, conn)
                    for connectors in (nest.in_connectors, nest.out_connectors):
                        if conn in connectors:
                            connectors[conn] = nest.sdfg.arrays[conn].dtype
                    followed.add(conn)
                if followed:
                    self.scalarize_connectors(nest.sdfg, followed)

    def _is_eligible(
        self, sdfg: SDFG, arr_name: str, arr: "dace.data.Data", blocked: set[str], apply_filter: bool
    ) -> bool:
        """Whether a descriptor is a length-1 (or, with ``single_element``, all-ones) array we may
        rewrite: not a View / view source / opaque, and passing the filter."""
        # ``ArrayReference`` derives from ``Array``, so it reaches here like any other array. Rewriting
        # one to a transient Scalar destroys the pointer alias and sends writes to a local instead --
        # the same reason ``View`` is excluded, and a silent miscompile rather than a validation error.
        if not isinstance(arr, dace.data.Array) or isinstance(arr, (dace.data.View, dace.data.Reference)):
            return False
        if arr_name in blocked:
            return False
        is_len1 = len(arr.shape) == 1 and one_element(arr)
        is_single = self.single_element and len(arr.shape) >= 1 and one_element(arr)
        if not (is_len1 or is_single):
            return False
        if isinstance(arr.dtype, dace.dtypes.opaque):
            return False
        if apply_filter and self.filter is not None and arr_name not in self.filter:
            return False
        return True

    def _rewrite(self, sdfg: SDFG, apply_filter: bool, stage_nontransients: bool) -> set[str]:
        """Scalarize length-1 arrays in ``sdfg`` (modified in place).

        Transient arrays are scalarized in place (same name). If ``stage_nontransients``, each
        non-transient length-1 array is staged into a fresh transient scalar with copy-in/out.

        :param sdfg: SDFG to rewrite.
        :param apply_filter: Whether the top-level ``filter`` set gates the rewrite here (``False`` in
            the nested-SDFG recursion: the filter names outer-level descriptors).
        :param stage_nontransients: Whether to stage non-transient arrays (top level only).
        :returns: Names of the descriptors that are now scalar-referenced in the body, nested SDFGs included.
        """
        blocked = self._blocked_descriptors(sdfg)
        # Hoisted: the loop below only calls ``remove_data`` / ``add_scalar``; the state rewrite is
        # after it, so no access node moves and these name sets cannot go stale.
        is_read_set, is_written_set, gpu_written_set = staging_access_summary(sdfg, stage_nontransients)
        # Re-staging an already staged signature array would chain a second copy hop onto the first.
        blocked.update(restaging_skips(sdfg, is_read_set, is_written_set))
        # rename[old] = the name the body should reference after the rewrite (== old for a transient
        # scalarized in place; a fresh scalar name for a staged non-transient). staged carries the
        # kept signature array plus its read/write direction so copy-in/out can be wired afterwards.
        rename: dict[str, str] = {}
        staged: list[tuple[str, str, bool, bool]] = []  # (array_name, scalar_name, is_read, is_written)

        for arr_name, arr in list(sdfg.arrays.items()):
            if not self._is_eligible(sdfg, arr_name, arr, blocked, apply_filter):
                continue
            if arr.transient:
                sdfg.remove_data(arr_name, validate=False)
                sdfg.add_scalar(
                    arr_name,
                    dtype=arr.dtype,
                    # A heap scalar is a new/delete per allocation scope; storage inference puts a Default one on the stack.
                    storage=dtypes.StorageType.Default if arr.storage == dtypes.StorageType.CPU_Heap else arr.storage,
                    transient=True,
                    lifetime=arr.lifetime,
                    debuginfo=arr.debuginfo,
                    find_new_name=False,
                )
                rename[arr_name] = arr_name
            elif stage_nontransients:
                # The copy-out writes the staged value back on every path: a write the body may skip needs the copy-in.
                is_written = arr_name in is_written_set
                is_read = is_written or arr_name in is_read_set
                # The staged scalar is what the BODY accesses, and the copy edges below are the
                # transfer; inheriting device storage makes every host reference to it invalid.
                storage = arr.storage if arr_name in gpu_written_set else dtypes.StorageType.Default
                # Fresh name every time (find_new_name): a re-run over an already-staged array never
                # collides with the scalar an earlier run created.
                scal_name, _ = sdfg.add_scalar(
                    f"scal_{arr_name}",
                    dtype=arr.dtype,
                    storage=storage,
                    transient=True,
                    lifetime=arr.lifetime,
                    debuginfo=arr.debuginfo,
                    find_new_name=True,
                )
                rename[arr_name] = scal_name
                staged.append((arr_name, scal_name, is_read, is_written))

        # Rewrite every body reference of a rewritten descriptor to its target name, collapsing the
        # length-1 subset to the scalar element.
        for state in sdfg.states():
            for node in state.nodes():
                if isinstance(node, nodes.AccessNode) and node.data in rename:
                    node.data = rename[node.data]
            for edge in state.edges():
                repoint_memlet_to_element(edge, rename)

        rewrite_code_slots(sdfg, lambda text: rewrite_refs(text, rename))

        # Wire copy-in / copy-out for the staged non-transients. One shared start/sink state holds all.
        if staged:
            copyin = _copyin_state(sdfg) if any(r for _, _, r, _ in staged) else None
            copyouts = _copyout_states(sdfg) if any(w for _, _, _, w in staged) else []
            for arr_name, scal_name, is_read, is_written in staged:
                if is_read:
                    a = copyin.add_read(arr_name)
                    s = copyin.add_write(scal_name)
                    copyin.add_nedge(a, s, Memlet(data=arr_name, subset="0"))
                for copyout in copyouts if is_written else ():
                    s = copyout.add_read(scal_name)
                    a = copyout.add_write(arr_name)
                    copyout.add_nedge(s, a, Memlet(data=arr_name, subset="0"))

        # Offset / dimension symbols carried purely for the rewritten arrays are now dead; drop them so
        # the signature shrinks. ``used_symbols(all_symbols=True)`` covers every reference site.
        referenced: set[str] = {str(s) for s in sdfg.used_symbols(all_symbols=True)}
        for nm in list(sdfg.symbols):
            if nm in referenced:
                continue
            prefixes = [f"offset_{a}_d" for a in rename] + [f"{a}_d" for a in rename]
            if any(nm.startswith(p) for p in prefixes):
                sdfg.remove_symbol(nm)

        # A nested SDFG's connector descriptor follows the array it takes, so no single-element array is left. It also
        # follows a transient that already was a Scalar, where every nest only reads it: the callee takes ``const T``,
        # not a ``const T*`` it indexes at ``[0]``. A callee that writes one keeps the pointer, the one indirection C
        # has (a C++ unit gets its reference from the device pass, DemoteKernelInternalArraysToScalars).
        self.scalarize_connectors(sdfg, set(rename.values()) | scalars_nests_only_read(sdfg))

        rewritten = set(rename)
        if self.recursive:
            for state in sdfg.states():
                for node in state.nodes():
                    if isinstance(node, nodes.NestedSDFG):
                        # Nested-SDFG recursion is transient-only (a non-transient inner arg belongs to
                        # the parent's signature) and the filter names outer descriptors, so neither
                        # staging nor filtering applies inside.
                        rewritten |= self._rewrite(node.sdfg, apply_filter=False, stage_nontransients=False)

        return rewritten

    def apply_pass(self, sdfg: SDFG, _: dict) -> set[str] | None:
        rewritten = self._rewrite(sdfg, apply_filter=True, stage_nontransients=self.preserve_abi)
        if rewritten:
            # An accessor may have been the last read of a symbol
            sdutil.prune_stale_symbol_mappings(sdfg)
        return rewritten or None


@properties.make_properties
@transformation.explicit_cf_compatible
class ConvertScalarsToLengthOneArrays(ppl.Pass):
    """Inverse of ``ConvertLengthOneArraysToScalars``: rewrite every ``Scalar`` to a length-1 ``Array``
    (shape ``(1,)``). Transient scalars are rewritten in place; a non-transient scalar is STAGED into a
    fresh transient length-1 array (with copy-in/out) only when ``preserve_abi`` is set. Useful when a
    consumer requires a 1-element buffer rather than a by-value scalar.

    ``Scalar`` data of an ``opaque`` dtype (an external handle such as ``MPI_Request`` / ``MPI_Comm``)
    is left untouched, the symmetric counterpart of the ``opaque`` exemption in the forward pass.

    :param recursive: Recurse into nested SDFGs (transient-only there).
    :param preserve_abi: Also convert non-transient (signature) scalars, keeping the ABI intact: the
        scalar stays on the signature and is STAGED into a fresh transient length-1 array with
        copy-in/out, never rewritten. Default ``False`` -- only transient scalars are arrayized.
    :param filter: Optional whitelist NARROWING which top-level descriptors are eligible (mirrors the
        forward pass). ``None`` (default) -- no restriction; an empty set rewrites nothing.
    """

    recursive = properties.Property(
        dtype=bool, default=True, category="Applicability", desc="Recurse into nested SDFGs (transient-only there)."
    )
    preserve_abi = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="Convert non-transient scalars too, keeping the ABI intact by staging them into fresh "
        "transient length-1 arrays (copy-in/out) instead of rewriting the signature scalar. Default "
        "only arrayizes transients.",
    )
    filter = properties.SetProperty(
        element_type=str,
        default=None,
        allow_none=True,
        category="Applicability",
        desc="Optional whitelist restricting which top-level descriptors are eligible. ``None`` -- no "
        "restriction; an empty set rewrites nothing. Does not gate the nested-SDFG recursion.",
    )

    def __init__(self, recursive: bool = True, preserve_abi: bool = False, filter: "AbstractSet[str] | None" = None):
        super().__init__()
        self.recursive = recursive
        self.preserve_abi = preserve_abi
        self.filter = None if filter is None else frozenset(filter)

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.Memlets | ppl.Modifies.States

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def _rewrite(self, sdfg: SDFG, apply_filter: bool, stage_nontransients: bool) -> set[str]:
        """Arrayize scalars in ``sdfg`` (modified in place); mirror of the forward ``_rewrite``.

        :param sdfg: SDFG to rewrite.
        :param apply_filter: Whether the top-level ``filter`` set gates the rewrite here.
        :param stage_nontransients: Whether to stage non-transient scalars (top level only).
        :returns: Names of the descriptors that are now array-referenced in the body, nested SDFGs included.
        """
        rename: dict[str, str] = {}
        staged: list[tuple[str, str, bool, bool]] = []  # (scalar_name, array_name, is_read, is_written)
        # Hoisted for the same reason as in the forward pass.
        is_read_set, is_written_set, _ = staging_access_summary(sdfg, stage_nontransients)

        for name, desc in list(sdfg.arrays.items()):
            if not isinstance(desc, dace.data.Scalar) or isinstance(desc.dtype, dace.dtypes.opaque):
                continue
            if apply_filter and self.filter is not None and name not in self.filter:
                continue
            if desc.transient:
                sdfg.remove_data(name, validate=False)
                sdfg.add_array(
                    name,
                    shape=(1,),
                    dtype=desc.dtype,
                    storage=desc.storage,
                    transient=True,
                    lifetime=desc.lifetime,
                    debuginfo=desc.debuginfo,
                    find_new_name=False,
                )
                rename[name] = name
            elif stage_nontransients:
                # The copy-out writes the staged value back on every path: a write the body may skip needs the copy-in.
                is_written = name in is_written_set
                is_read = is_written or name in is_read_set
                # ``find_new_name`` makes add_array return ``(name, desc)``; binding the tuple as the
                # name leaves every rename target a tuple and the first Memlet built from it raises
                # ``Invalid type "tuple" for property data``. The forward pass unpacks the same way.
                arr_name, _ = sdfg.add_array(
                    f"arr_{name}",
                    shape=(1,),
                    dtype=desc.dtype,
                    storage=desc.storage,
                    transient=True,
                    lifetime=desc.lifetime,
                    debuginfo=desc.debuginfo,
                    find_new_name=True,
                )
                rename[name] = arr_name
                staged.append((name, arr_name, is_read, is_written))

        for state in sdfg.states():
            for node in state.nodes():
                if isinstance(node, nodes.AccessNode) and node.data in rename:
                    node.data = rename[node.data]
            for edge in state.edges():
                repoint_memlet_to_element(edge, rename)

        # A bare textual reference now names an Array, so it must index element 0 to stay a value.
        rewrite_code_slots(sdfg, lambda text: rewrite_refs_to_element(text, rename))

        if staged:
            copyin = _copyin_state(sdfg) if any(r for _, _, r, _ in staged) else None
            copyouts = _copyout_states(sdfg) if any(w for _, _, _, w in staged) else []
            for scal_name, arr_name, is_read, is_written in staged:
                if is_read:
                    s = copyin.add_read(scal_name)
                    a = copyin.add_write(arr_name)
                    copyin.add_nedge(s, a, Memlet(data=arr_name, subset="0"))
                for copyout in copyouts if is_written else ():
                    a = copyout.add_read(arr_name)
                    s = copyout.add_write(scal_name)
                    copyout.add_nedge(a, s, Memlet(data=arr_name, subset="0"))

        rewritten = set(rename)
        if self.recursive:
            for state in sdfg.states():
                for node in state.nodes():
                    if isinstance(node, nodes.NestedSDFG):
                        rewritten |= self._rewrite(node.sdfg, apply_filter=False, stage_nontransients=False)
        return rewritten

    def apply_pass(self, sdfg: SDFG, _: dict) -> set[str] | None:
        rewritten = self._rewrite(sdfg, apply_filter=True, stage_nontransients=self.preserve_abi)
        return rewritten or None
