# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scalar to symbol promotion functionality."""

import ast
import collections
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from ordered_set import OrderedSet

import dace
from dace import data as dt
from dace import dtypes, nodes, subsets, symbolic, utils
from dace import memlet as mm
from dace import properties as props
from dace import sdfg as sd
from dace.frontend.python import astutils
from dace.libraries.tileops.ops import TYPECLASS_BY_NAME
from dace.sdfg import SDFG
from dace.sdfg import graph as gr
from dace.sdfg import utils as sdutils
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import is_written
from dace.sdfg.type_inference import infer_expr_type
from dace.transformation import helpers as xfh
from dace.transformation import pass_pipeline as passes
from dace.transformation.passes.canonicalize.normalization.demote_non_structural_symbols import structural_scalars
from dace.transformation.transformation import explicit_cf_compatible

# Every ``aname[subexpr]`` occurrence in C++ tasklet code.
CPP_SUBSCRIPT_RE = re.compile(r"([a-zA-Z_][a-zA-Z_0-9]*?)\[(.*?)\]")


def _is_signed_integer(dtype: dtypes.typeclass) -> bool:
    return isinstance(dtype, dtypes.typeclass) and np.issubdtype(dtype.type, np.signedinteger)


def is_lossless_integer_cast(node: ast.Call, symbols: dict[str, dtypes.typeclass]) -> bool:
    """
    Returns True if the given call is a ``dace.<signed integer type>(name)`` cast that widens (or keeps) a signed
    integer. Such a cast does not change the value of its argument, and the Python frontend inserts one on the
    operand narrower than the result of a binary operation (e.g., ``dace.int64(i) - j`` for an ``int32`` symbol ``i``
    and an ``int64`` scalar ``j``), where C's usual arithmetic conversions would widen the operand identically.

    :param node: The call node to test.
    :param symbols: A mapping from names (symbols and tasklet connectors) to their data types.
    :return: True if the cast does not change the value of its argument.
    :note: Dropping the cast can still change the result of the enclosing expression if another operand is not
           already as wide (e.g., ``dace.int64(i) * dace.int64(j)`` for ``int32`` ``i`` and ``j``), so
           :class:`AttributedCallDetector` accepts at most one widening cast per expression.
    """
    if not (isinstance(node.func, ast.Attribute) and astutils.rname(node.func.value) == "dace"):
        return False
    if len(node.args) != 1 or node.keywords or not isinstance(node.args[0], ast.Name):
        return False
    target = TYPECLASS_BY_NAME.get(node.func.attr)
    source = symbols.get(node.args[0].id)
    return _is_signed_integer(target) and _is_signed_integer(source) and source.bytes <= target.bytes


class AttributedCallDetector(ast.NodeVisitor):
    """Detects calls to functions that are attributes."""

    def __init__(self, symbols: dict[str, dtypes.typeclass]):
        """
        :param symbols: A mapping from names (symbols and tasklet connectors) to their data types, used to identify
                        casts that can be dropped (see :func:`is_lossless_integer_cast`).
        """
        self.detected = False
        self.symbols = symbols
        self.widening_casts = 0

    def visit_Call(self, node: ast.Call) -> Any:
        if isinstance(node.func, ast.Attribute):
            # Special case: calling attributed functions on constants (e.g., dace.int64(2))
            if len(node.args) == 1 and astutils.is_constant(node.args[0]) and astutils.rname(node.func.value) == "dace":
                return self.generic_visit(node)
            # Special case: widening a signed integer name (e.g., dace.int64(i) for an int32 symbol i). Only one
            # widening cast is allowed, so that the remaining operands already carry the wider type.
            if is_lossless_integer_cast(node, self.symbols):
                if self.symbols[node.args[0].id].bytes < TYPECLASS_BY_NAME[node.func.attr].bytes:
                    self.widening_casts += 1
                if self.widening_casts <= 1:
                    return self.generic_visit(node)

            self.detected = True
            return
        return self.generic_visit(node)


class RemoveConstantAttributes(ast.NodeTransformer):
    """
    Removes calls to functions that are attributes, if they point to a constant value for a cast, and drops lossless
    integer casts of names (see :func:`is_lossless_integer_cast`).
    """

    def visit_Call(self, node: ast.Call) -> Any:
        # Assuming AttributedCallDetector already filtered relevant cases
        if isinstance(node.func, ast.Attribute):
            if len(node.args) == 1 and isinstance(node.args[0], ast.Name):
                return node.args[0]
            val = astutils.evalnode(node, {"dace": dace})
            return astutils.create_constant(val, node)
        return self.generic_visit(node)


def find_promotable_scalars(sdfg: sd.SDFG, transients_only: bool = True, integers_only: bool = True) -> set[str]:
    """
    Finds scalars that can be promoted to symbols in the given SDFG.
    Conditions for matching a scalar for symbol-promotion are as follows:

        * Size of data must be 1, it must not be a stream and must be transient.
        * Only inputs to candidate scalars must be either arrays or tasklets.
        * All tasklets that lead to it must have one statement, one output,
          and may have zero or more **array** inputs and not be in a scope.
        * Scalar must not be accessed with a write-conflict resolution.
        * Scalar must not be written to more than once in a state.
        * If scalar is not integral (i.e., int type), it must also appear in
          an inter-state condition to be promotable.

    These conditions must apply on all occurences of the scalar in order for
    it to be promotable.

    :param sdfg: The SDFG to query.
    :param transients_only: If False, also considers global data descriptors (e.g., arguments).
    :param integers_only: If False, also considers non-integral descriptors for promotion.
    :return: A set of promotable scalar names.
    """
    # Keep set of active candidates
    candidates: set[str] = set()

    # General array checks
    for aname, desc in sdfg.arrays.items():
        if isinstance(desc, dt.DistributedDescriptor):
            continue
        if isinstance(desc, (dt.View, dt.StructureView)):
            continue
        if isinstance(desc, dt.Stream):
            continue
        if transients_only and not desc.transient:
            continue
        if not desc.transient and not isinstance(desc, dt.Scalar):
            # A non-transient length-1 ARRAY is a buffer the caller passes by reference and reads
            # back (``c=np.array([1], np.int32)``); only a by-value SCALAR argument is a symbol in
            # disguise. Promoting the array would change the call interface, not just the graph.
            continue
        if desc.total_size != 1:
            continue
        if desc.lifetime in (dtypes.AllocationLifetime.Persistent, dtypes.AllocationLifetime.External):
            continue
        candidates.add(aname)

    # Check all occurrences of candidates in SDFG and filter out
    candidates_seen: set[str] = set()
    for state in sdfg.states():
        candidates_in_state: set[str] = set()

        # Containers this state PRODUCES. A definition that depends on one of them cannot be
        # hoisted into a preceding state, which is what promotion does (``state_fission`` peels the
        # defining subgraph off in front). The per-edge checks below catch a dependence carried by a
        # data EDGE; this set is what catches one carried by a memlet SUBSET, where the container is
        # named as if it were a symbol and no edge records the read at all.
        state_writes = {n.data for n in state.data_nodes() if is_written(state, n)}

        for node in state.nodes():
            if not isinstance(node, nodes.AccessNode):
                continue
            candidate = node.data
            if candidate not in candidates:
                continue

            # A View bound to this candidate loses its binding: promotion rebuilds the edge from
            # the assignment tasklet. The filter above only refuses candidates that ARE views.
            if any(e.dst_conn == "views" for e in state.out_edges(node)) or any(
                e.src_conn == "views" for e in state.in_edges(node)
            ):
                candidates.remove(candidate)
                continue

            # If candidate is read by a library node, or feeds a write-conflict resolution, skip
            removed = False
            for oe in state.out_edges(node):
                for e in state.memlet_tree(oe):
                    if isinstance(e.dst, nodes.LibraryNode):
                        candidates.remove(candidate)
                        removed = True
                        break
                    # Step 3.3 of remove_scalar_reads writes the promoted value into an AccessNode
                    # destination with a HOST tasklet. When that destination lives in device memory
                    # the tasklet is a host write to a GPU container, which validation rejects
                    # ("stored as StorageType.GPU_Global but accessed on host"). Declining to
                    # promote leaves the scalar copy, which is correct on either device.
                    if (
                        isinstance(e.dst, nodes.AccessNode)
                        and e.dst.data in sdfg.arrays
                        and sdfg.arrays[e.dst.data].storage
                        in (dtypes.StorageType.GPU_Global, dtypes.StorageType.GPU_Shared)
                    ):
                        candidates.remove(candidate)
                        removed = True
                        break
                    # An outgoing WCR edge makes this scalar a reduction SOURCE
                    # (``x -(wcr)-> arr``): promoting ``x`` to a symbol rewrites
                    # ``arr = wcr(arr, x)`` into a plain ``arr = x`` overwrite, silently
                    # dropping the reduction. Keep it a scalar. (Mirrors the incoming-WCR
                    # guard below, which only covers a scalar WRITTEN by a WCR.)
                    if e.data.wcr is not None:
                        candidates.remove(candidate)
                        removed = True
                        break
                if removed:
                    break
            if removed:
                continue
            # End of read check

            # If candidate is read-only, continue normally (an ordering edge into it writes nothing)
            if not is_written(state, node):
                # A read-only occurrence still FINDS the candidate, which the closing
                # ``candidates_seen`` intersection needs. Record it only for a NON-transient
                # scalar: its value comes from the caller, so the promoted symbol is exact.
                # A read-only transient has no writer anywhere, so promoting it would mint a
                # free symbol for a value the SDFG never defines -- that one stays unseen.
                if not sdfg.arrays[candidate].transient:
                    candidates_in_state.add(candidate)
                continue

            # A WRITTEN non-transient is an OUTPUT of this SDFG. A symbol is not an output, so
            # promoting one silently drops the value the caller was going to read back (an argmax's
            # index result comes out zero). Only a read-only argument may become a symbol.
            if not sdfg.arrays[candidate].transient:
                candidates.remove(candidate)
                continue

            # Candidate may only be accessed in a top-level scope
            if state.entry_node(node) is not None:
                candidates.remove(candidate)
                continue

            # Candidate may only be written to once within a state
            if candidate in candidates_in_state:
                if state.in_degree(node) == 1:
                    candidates.remove(candidate)
                    continue
            candidates_in_state.add(candidate)

            # If input is not a single array nor tasklet, skip
            if state.in_degree(node) > 1:
                candidates.remove(candidate)
                continue
            edge = state.in_edges(node)[0]

            # Edge must not be empty. An ordering edge defines no value, so this node is not a
            # writer -- and a bare ``continue`` kept the candidate while skipping every remaining
            # rejection below, leaving a scalar that nothing assigns. Promotion then strips the
            # descriptor and Step 2 fissions out whatever the ordering edge came from and deletes
            # it: silent wrong numbers, on a graph that still validates. Refusing the candidate is
            # conservative -- a scalar with a real write elsewhere loses its promotion too -- but
            # this pass has no way to tell the two apart from one node.
            if edge.data.is_empty():
                candidates.remove(candidate)
                continue

            # Edge must not be WCR
            if edge.data.wcr is not None:
                candidates.remove(candidate)
                continue

            # Check inputs
            if isinstance(edge.src, nodes.AccessNode):
                # Ensure that the storage is the same, or that the host reads both alike: a scratch scalar stored in a
                # register beside the array it copies from (CloudSC's ``iphase_index = iphase[jm]`` in a nested SDFG)
                kept = sdfg.arrays[edge.src.data].storage, sdfg.arrays[candidate].storage
                if kept[0] != kept[1] and not all(
                    dtypes.can_access(dtypes.ScheduleType.CPU_Multicore, k) for k in kept
                ):
                    candidates.remove(candidate)
                    continue
                # The promoted symbol is read on host interstate edges, which cannot read device memory
                if not dtypes.can_access(dtypes.ScheduleType.CPU_Multicore, sdfg.arrays[edge.src.data].storage):
                    candidates.remove(candidate)
                    continue
                # If input is array, ensure it is not a stream
                if isinstance(sdfg.arrays[edge.src.data], dt.Stream):
                    candidates.remove(candidate)
                    continue
                # Ensure no inputs exist to the array
                if state.in_degree(edge.src) > 0:
                    candidates.remove(candidate)
                    continue
                # ... nor to anything its read subset indexes with.
                if {str(s) for s in edge.data.free_symbols} & state_writes:
                    candidates.remove(candidate)
                    continue
            elif isinstance(edge.src, nodes.Tasklet):
                # If input tasklet has more than one output, skip
                if state.out_degree(edge.src) > 1:
                    candidates.remove(candidate)
                    continue

                for tinput in state.in_edges(edge.src):
                    # If inputs to tasklets are not arrays, skip
                    if not isinstance(tinput.src, nodes.AccessNode):
                        candidates.remove(candidate)
                        break
                    # If edge memlet is empty, skip
                    if tinput.data.is_empty():
                        candidates.remove(candidate)
                        break
                    if isinstance(sdfg.arrays[tinput.src.data], dt.Stream):
                        candidates.remove(candidate)
                        break
                    # If input array has inputs of its own (cannot promote within same state), skip
                    if state.in_degree(tinput.src) > 0:
                        candidates.remove(candidate)
                        break
                    # If input is not a single-element memlet, skip
                    if tinput.data.dynamic or tinput.data.subset.num_elements() != 1:
                        candidates.remove(candidate)
                        break
                    # Same reason, one indirection out: an INDEX that is itself produced here.
                    # ``U[argmax_index, j]`` records no read edge for ``argmax_index`` -- it is a
                    # symbol inside the subset -- so the degree test above never sees it, and
                    # rayleigh_ritz_rotation promoted a definition whose index the same state was
                    # still computing. The hoisted read then indexed with the INT_MAX initialiser
                    # and segfaulted.
                    if {str(s) for s in tinput.data.free_symbols} & state_writes:
                        candidates.remove(candidate)
                        break
                else:
                    # Check that tasklets have only one statement
                    cb: props.CodeBlock = edge.src.code
                    if edge.src.has_side_effects(sdfg):
                        candidates.remove(candidate)
                        continue
                    if cb.language is dtypes.Language.Python:
                        if len(cb.code) > 1 or not isinstance(cb.code[0], ast.Assign):
                            candidates.remove(candidate)
                            continue
                        # Ensure the candidate is assigned to
                        if len(cb.code[0].targets) != 1 or astutils.rname(cb.code[0].targets[0]) != edge.src_conn:
                            candidates.remove(candidate)
                            continue
                        # Ensure that the candidate is not assigned through
                        # an "attribute" call, e.g., "dace.int64". These calls
                        # are not supported currently by the SymPy-based
                        # symbolic module.
                        # The detector reads the types only at a call of an attribute, so the
                        # whole-SDFG ``defined_symbols`` walk is paid only by code holding one.
                        value = cb.code[0].value
                        if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) for n in ast.walk(value)):
                            # The symbols the state sees, loop variables included
                            tasklet_types = {
                                **state.defined_symbols(),
                                **{e.dst_conn: sdfg.arrays[e.data.data].dtype for e in state.in_edges(edge.src)},
                            }
                            detector = AttributedCallDetector(tasklet_types)
                            detector.visit(value)
                            if detector.detected:
                                candidates.remove(candidate)
                                continue
                    elif cb.language is dtypes.Language.CPP:
                        # Try to match a single C assignment
                        cstr = cb.as_string.strip()
                        # Since we cannot remove subscripts from C++ tasklets,
                        # if the type of the data is an array we will also skip
                        if re.match(r"^[a-zA-Z_][a-zA-Z_0-9]*\s*=.*;$", cstr) is None:
                            candidates.remove(candidate)
                            continue
                        newcode = translate_cpp_tasklet_to_python(cstr)
                        try:
                            ast.parse(str(newcode))
                        except SyntaxError:
                            # if we cannot parse the expression to pythonize it, we cannot promote the candidate
                            candidates.remove(candidate)
                            continue
                    else:  # Other languages are currently unsupported
                        candidates.remove(candidate)
                        continue
            else:  # If input is not an acceptable node type, skip
                candidates.remove(candidate)
        candidates_seen |= candidates_in_state

    # Interstate symbols are still needed to keep read-only / interstate-only
    # candidates in the final intersection below.
    interstate_symbols = set()
    interstate_assigned = set()
    for edge in sdfg.all_interstate_edges():
        interstate_symbols |= edge.data.free_symbols
        interstate_assigned |= edge.data.assignments.keys()
    for reg in sdfg.all_control_flow_regions():
        interstate_symbols |= reg.used_symbols(all_symbols=True, with_contents=False)

    # The ``integers_only`` filter targets INTEGER-LIKE scalars (bool + the
    # integer types -- exactly ``dtypes.INTEGER_TYPES``) on the ordinary in-state
    # promotion path: a non-integer transient scalar there gains nothing from
    # becoming a symbol. Scalars that feed an inter-state CONDITION are EXEMPT --
    # an upstream canon pass has already symbolicized the condition to reference
    # the scalar, so it MUST be promoted (float included) or codegen emits an
    # undeclared-symbol error (tsvc_2_5 ``ext_break_*`` / ``move_if_data_dep_nest``:
    # ``a_index = a[i]; if a_index > b_index``). A complex condition scalar --
    # mandelbrot's ``abs(Z[i]) < 2.0`` -- promotes safely because ``Abs`` of a
    # complex value yields a real in codegen (``dace/runtime/include/dace/pyinterop.h``
    # deduces ``Abs``'s return type via ``decltype(abs(val))``), so the guard is a
    # ``double < double`` comparison: no complex symbol type, no array leak.
    for candidate in candidates - interstate_symbols:
        if integers_only and sdfg.arrays[candidate].dtype not in dtypes.INTEGER_TYPES:
            candidates.remove(candidate)

    # A COMPLEX scalar can never be a symbol: codegen has no complex symbol type,
    # and promoting one whose value is an array-element read ``z = arr[idx]`` turns
    # that read into an interstate assignment that leaks the complex array ``arr``
    # into the (nested) SDFG's symbols as a bogus INTEGER symbol -- codegen then
    # emits ``arr[idx]`` subscripting an ``int`` (npbench ``contour_integral``:
    # ``z = int_pts[idx]`` with complex ``int_pts`` -> ``int_pts`` demoted to an
    # ``int`` symbol -> ``invalid types 'int[int]' for array subscript``). This
    # drops complex candidates EVEN on the interstate-condition path that the
    # ``integers_only`` filter above exempts: an ``abs(z) < 1`` guard over a complex
    # ``z`` must read ``z`` as data, never symbolicize the complex value. (Real
    # ``abs``/mask condition scalars stay promotable -- their descriptor is bool /
    # real, not complex.)
    for candidate in set(candidates):
        if sdfg.arrays[candidate].dtype.as_numpy_dtype().kind == "c":
            candidates.discard(candidate)

    # A by-value argument that only memlet subsets name (``a[inc + i]``) has no access node: the caller passes the
    # index, so it is a symbol as exact as one an access node reads.
    subset_names = {str(s) for state in sdfg.states() for e in state.edges() for s in e.data.free_symbols}
    arguments = {c for c in candidates if not sdfg.arrays[c].transient}

    # Only keep candidates that were found in SDFG.
    candidates &= candidates_seen | interstate_symbols | (subset_names & arguments)

    # A promotable TRANSIENT must have a definition: a data write in some state (``candidates_seen``)
    # or an existing inter-state assignment. A never-written transient that only appears in
    # inter-state expressions has no value to promote -- promoting it merely deletes the container
    # and mints an undefined free symbol, silently changing the SDFG's signature (and turning a
    # warned uninitialized-transient read into a silent one). Non-transients are exempt: their
    # definition is the caller.
    for candidate in list(candidates):
        if (
            sdfg.arrays[candidate].transient
            and candidate not in candidates_seen
            and candidate not in interstate_assigned
        ):
            candidates.remove(candidate)

    return candidates


class TaskletPromoter(ast.NodeTransformer):
    """
    Promotes scalars to symbols in Tasklets.
    If connector name is used in tasklet as subscript, modifies to symbol name.
    If connector is used as a standard name, modify tasklet code to use symbol.
    """

    def __init__(self, connector: str, symbol: str) -> None:
        """
        Initializes AST transformer.

        :param connector: Connector name (replacement source).
        :param symbol: Symbol name (replacement target).
        """
        self.conn = connector
        self.symbol = symbol

    def visit_Name(self, node: ast.Name) -> Any:
        # Convert connector to symbol
        if node.id == self.conn:
            node.id = self.symbol
        return self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> Any:
        # Convert subscript to symbol name
        node_name = astutils.rname(node)
        if node_name == self.conn:
            return ast.copy_location(ast.Name(id=self.symbol, ctx=ast.Load()), node)
        return self.generic_visit(node)


class TaskletPromoterDict(ast.NodeTransformer):
    """
    Promotes scalars to symbols in Tasklets.
    If connector name is used in tasklet as subscript, modifies to symbol name.
    If connector is used as a standard name, modify tasklet code to use symbol.
    """

    def __init__(self, conn_to_sym: dict[str, str]) -> None:
        """
        Initializes AST transformer.

        :param conn_to_sym: Connector name (replacement source) to symbol name (replacement target)
                            replacement dictionary.
        """
        self.conn_to_sym = conn_to_sym

    def visit_Name(self, node: ast.Name) -> Any:
        # Convert connector to symbol
        if node.id in self.conn_to_sym:
            node.id = self.conn_to_sym[node.id]
        return self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> Any:
        # Convert subscript to symbol name
        node_name = astutils.rname(node)
        if node_name in self.conn_to_sym:
            return ast.copy_location(ast.Name(id=self.conn_to_sym[node_name], ctx=ast.Load()), node)
        return self.generic_visit(node)


class TaskletIndirectionPromoter(ast.NodeTransformer):
    """
    Promotes indirect memory access in Tasklets to symbolic memlets.
    After visiting an AST, self.{in,out}_mapping will be filled with mappings
    from unique new connector names to sets of individual memlets.
    """

    def __init__(
        self, in_edges: dict[str, mm.Memlet], out_edges: dict[str, mm.Memlet], sdfg: sd.SDFG, defined_syms: set[str]
    ) -> None:
        """
        Initializes AST transformer.

        """
        self.in_edges = in_edges
        self.out_edges = out_edges
        self.arrays = {k: sdfg.arrays[v.data] for k, v in in_edges.items() if k is not None}
        self.arrays.update({k: sdfg.arrays[v.data] for k, v in out_edges.items() if k is not None})
        self.sdfg = sdfg
        self.defined = defined_syms
        self.connector_names = set(in_edges.keys()) | set(out_edges.keys())
        self.in_mapping: dict[str, tuple[str, subsets.Range]] = {}
        self.out_mapping: dict[str, tuple[str, subsets.Range]] = {}
        self.do_not_remove: set[str] = set()

    def _get_requested_range(self, node: ast.Subscript, memlet_subset: subsets.Subset) -> subsets.Subset:
        """
        Returns the requested range from a subscript node, which consists of the memlet subset composed with the
        tasklet subset.

        :param node: The subscript node.
        :param memlet_subset: The memlet subset.
        :return: The requested range.
        """
        arrname, tasklet_slice = astutils.subscript_to_ast_slice(node)
        arrname = arrname if arrname in self.arrays else None
        if len(tasklet_slice) < len(memlet_subset):
            new_tasklet_slice = [(None, None, None)] * len(memlet_subset)
            # Unsqueeze all index dimensions from orig_subset into tasklet_subset
            j = 0
            for i, (start, end, _) in enumerate(memlet_subset.ndrange()):
                if start != end:
                    new_tasklet_slice[i] = tasklet_slice[j]
                    j += 1

            # Sanity check
            if j != len(tasklet_slice):
                raise IndexError(
                    f"Only {j} out of {len(tasklet_slice)} indices were provided in subset expression "
                    f'"{astutils.unparse(node)}", found during composing with memlet of subset '
                    f'"{memlet_subset}".'
                )
            tasklet_slice = new_tasklet_slice

        tasklet_subset = subsets.Range(astutils.astrange_to_symrange(tasklet_slice, self.arrays, arrname))
        return memlet_subset.compose(tasklet_subset)

    def visit_Subscript(self, node: ast.Subscript) -> Any:
        # ``arr[i][j]`` is ``arr[i, j]``: compose the whole chain with the memlet, never its prefix ``arr[i]``
        node = flatten_index_chain(node)
        # Convert subscript to symbol name
        node = self.generic_visit(node)
        node_name = astutils.rname(node)
        if node_name in self.in_edges:
            new_name = utils.find_new_name(node_name, self.connector_names)
            self.connector_names.add(new_name)

            subset = self._get_requested_range(node, self.in_edges[node_name].subset)
            # Check if range can be collapsed
            if _range_is_promotable(subset, self.defined):
                self.in_mapping[new_name] = (node_name, subset)
                return ast.copy_location(ast.Name(id=new_name, ctx=ast.Load()), node)
            else:
                self.do_not_remove.add(node_name)
        elif node_name in self.out_edges:
            new_name = utils.find_new_name(node_name, self.connector_names)
            self.connector_names.add(new_name)

            subset = self._get_requested_range(node, self.out_edges[node_name].subset)
            # Check if range can be collapsed
            if _range_is_promotable(subset, self.defined):
                self.out_mapping[new_name] = (node_name, subset)
                return ast.copy_location(ast.Name(id=new_name, ctx=ast.Store()), node)
            else:
                self.do_not_remove.add(node_name)
        return node


def flatten_index_chain(node: ast.Subscript) -> ast.Subscript:
    """``arr[i][j]`` as ``arr[i, j]`` when every level of the chain picks single elements (no slice); any other node
    unchanged. Numpy indexes both alike."""
    levels: list[ast.expr] = []
    base: ast.expr = node
    while isinstance(base, ast.Subscript):
        levels.insert(0, base.slice)
        base = base.value
    if len(levels) < 2:
        return node
    indices = [index for level in levels for index in (level.elts if isinstance(level, ast.Tuple) else [level])]
    if any(isinstance(index, ast.Slice) for index in indices):
        return node
    flat = ast.Subscript(value=base, slice=ast.Tuple(elts=indices, ctx=ast.Load()), ctx=node.ctx)
    return ast.copy_location(flat, node)


def _range_is_promotable(subset: subsets.Range, defined: set[str]) -> bool:
    """Helper function that determines whether a range is promotable."""
    # Some free symbols remain, we cannot promote
    if len(subset.free_symbols - defined) > 0:
        return False
    return True


def _handle_connectors(
    state: sd.SDFGState,
    node: nodes.Tasklet,
    mapping: dict[str, tuple[str, subsets.Range]],
    ignore: set[str],
    in_edges: bool,
) -> bool:
    """
    Adds new connectors and removes unused connectors after indirection
    promotion.
    """
    if in_edges:
        orig_edges = {e.dst_conn: e for e in state.in_edges(node)}
    else:
        orig_edges = {e.src_conn: e for e in state.out_edges(node)}
    for cname, (orig, subset) in mapping.items():
        if in_edges:
            node.add_in_connector(cname)
        else:
            node.add_out_connector(cname)
        # Add new edge (an update keeps its write-conflict resolution, and a dynamic access stays dynamic)
        orig_edge = orig_edges[orig]
        memlet = mm.Memlet(data=orig_edge.data.data, subset=subset, wcr=orig_edge.data.wcr)
        memlet.dynamic = orig_edge.data.dynamic
        if in_edges:
            state.add_edge(orig_edge.src, orig_edge.src_conn, orig_edge.dst, cname, memlet)
        else:
            state.add_edge(orig_edge.src, cname, orig_edge.dst, orig_edge.dst_conn, memlet)
    # Remove connectors and edges
    conns_to_remove = {v[0] for v in mapping.values()} - ignore
    for conn in conns_to_remove:
        state.remove_edge(orig_edges[conn])
        if in_edges:
            node.remove_in_connector(conn)
        else:
            node.remove_out_connector(conn)


def _cpp_indirection_promoter(
    code: str, in_edges: dict[str, mm.Memlet], out_edges: dict[str, mm.Memlet], sdfg: sd.SDFG, defined_syms: set[str]
) -> tuple[str, dict[str, tuple[str, subsets.Range]], dict[str, tuple[str, subsets.Range]], set[str]]:
    """
    Promotes indirect memory access in C++ Tasklets to symbolic memlets.
    """
    in_mapping: dict[str, tuple[str, subsets.Range]] = {}
    out_mapping: dict[str, tuple[str, subsets.Range]] = {}
    do_not_remove: set[str] = set()
    latest: collections.defaultdict[str, int] = collections.defaultdict(int)

    # String replacement
    repl: dict[tuple[int, int], str] = {}

    # Find all occurrences of "aname[subexpr]"
    for m in CPP_SUBSCRIPT_RE.finditer(code):
        node_name = m.group(1)
        subexpr = m.group(2)
        if node_name in (set(in_edges.keys()) | set(out_edges.keys())):
            try:
                # NOTE: This is not necessarily a Python string. If fails,
                #       we skip this indirection.
                symexpr = symbolic.pystr_to_symbolic(subexpr)
            except TypeError:
                do_not_remove.add(node_name)
                continue

            latest[node_name] += 1
            new_name = f"{node_name}_{latest[node_name]}"

            # subexpr is always a one-dimensional index
            # Find non-scalar dimension to replace in memlet
            if node_name in in_edges:
                orig_subset = in_edges[node_name].subset
            else:
                orig_subset = out_edges[node_name].subset

            try:
                first_nonscalar_dim = next(i for i, s in enumerate(orig_subset.size()) if s != 1)
            except StopIteration:
                first_nonscalar_dim = 0

            # Make subset out of range and new sub-expression
            other_subset = subsets.Range(
                orig_subset.ndrange()[:first_nonscalar_dim]
                + [(subexpr, subexpr, 1)]
                + orig_subset.ndrange()[first_nonscalar_dim + 1 :]
            )
            subset = orig_subset.compose(other_subset)

            # Check if range can be collapsed
            if _range_is_promotable(subset, defined_syms):
                if node_name in in_edges:
                    in_mapping[new_name] = (node_name, subset)
                else:
                    out_mapping[new_name] = (node_name, subset)
                repl[m.span()] = new_name
            else:
                do_not_remove.add(node_name)

    # Make all string replacements
    for (begin, end), replacement in sorted(repl.items(), reverse=True):
        code = code[:begin] + replacement + code[end:]

    return code, in_mapping, out_mapping, do_not_remove


def tasklet_subscripts_a_connector(state: sd.SDFGState, node: nodes.Tasklet) -> bool:
    """Whether ``node`` has a subscript the indirection promoters could rewrite: one naming a connector."""
    connectors = OrderedSet(e.dst_conn for e in state.in_edges(node))
    connectors.update(e.src_conn for e in state.out_edges(node))
    if node.code.language is dtypes.Language.Python:
        return any(
            isinstance(sub, ast.Subscript) and astutils.rname(sub) in connectors
            for stmt in node.code.code
            for sub in ast.walk(stmt)
        )
    if node.code.language is dtypes.Language.CPP:
        return any(m.group(1) in connectors for m in CPP_SUBSCRIPT_RE.finditer(node.code.as_string))
    return False


def remove_symbol_indirection(sdfg: sd.SDFG):
    """
    Converts indirect memory accesses that involve only symbols into explicit
    memlets.

    :param sdfg: The SDFG to run the pass on.
    :note: Operates in-place.
    """
    # The defined-symbol walk is the whole cost; skip it when no tasklet subscripts a connector.
    if not any(
        isinstance(node, nodes.Tasklet) and tasklet_subscripts_a_connector(state, node)
        for state in sdfg.states()
        for node in state.nodes()
    ):
        return
    for state, node, defined_syms in sdutils.traverse_sdfg_with_defined_symbols(sdfg):
        if not isinstance(node, nodes.Tasklet):
            continue
        # Strip subscripts one by one
        while True:
            in_mapping = {}
            out_mapping = {}
            do_not_remove = {}
            if node.code.language is dtypes.Language.Python:
                promo = TaskletIndirectionPromoter(
                    {e.dst_conn: e.data for e in state.in_edges(node)},
                    {e.src_conn: e.data for e in state.out_edges(node)},
                    sdfg,
                    defined_syms.keys(),
                )
                for stmt in node.code.code:
                    promo.visit(stmt)
                in_mapping = promo.in_mapping
                out_mapping = promo.out_mapping
                do_not_remove = promo.do_not_remove
            elif node.code.language is dtypes.Language.CPP:
                (node.code.code, in_mapping, out_mapping, do_not_remove) = _cpp_indirection_promoter(
                    node.code.as_string,
                    {e.dst_conn: e.data for e in state.in_edges(node)},
                    {e.src_conn: e.data for e in state.out_edges(node)},
                    sdfg,
                    defined_syms.keys(),
                )

            # Nothing more to do
            if len(in_mapping) + len(out_mapping) == 0:
                break

            # Handle input/output connectors
            _handle_connectors(state, node, in_mapping, do_not_remove, True)
            _handle_connectors(state, node, out_mapping, do_not_remove, False)


def remove_scalar_reads(sdfg: sd.SDFG, array_names: dict[str, str]):
    """
    Removes all instances of a promoted symbol's read accesses in an SDFG.
    This removes each read-only access node as well as all of its descendant
    edges (in memlet trees) and connectors. Descends recursively to nested
    SDFGs and modifies tasklets (Python and C++).

    :param sdfg: The SDFG to operate on.
    :param array_names: Mapping between scalar names to replace and their
                        replacement symbol name.
    :note: Operates in-place on the SDFG.
    """
    for state in sdfg.states():
        scalar_nodes = [n for n in state.nodes() if isinstance(n, nodes.AccessNode) and n.data in array_names]
        for node in scalar_nodes:
            if node not in state:
                continue
            symname = array_names[node.data]
            # The node goes; what an ordering edge held behind it, its readers still wait for
            if state.in_degree(node):
                state.keep_order_through([node])
            # ... and so does a store it fed, which becomes a tasklet below: ``keep_order_through`` sees a sink nothing
            # reads and skips it, and the read the ordering edge put first (``z_index = z[i]`` before ``z[i] = w``) would
            # race the store
            held = [e.src for e in state.in_edges(node) if e.data.is_empty()]
            for out_edge in state.out_edges(node):
                if out_edge.data.is_empty():
                    continue
                for e in state.memlet_tree(out_edge):
                    # Step 3.1
                    dst = e.dst
                    state.remove_edge_and_connectors(e)
                    if isinstance(dst, nodes.Tasklet):
                        # Step 3.2
                        if dst.language is dtypes.Language.Python:
                            promo = TaskletPromoter(e.dst_conn, symname)
                            for stmt in dst.code.code:
                                promo.visit(stmt)
                        elif dst.language is dtypes.Language.CPP:
                            # Replace whole-word matches (identifiers) in code
                            dst.code.code = re.sub(rf"\b{re.escape(e.dst_conn)}\b", symname, dst.code.as_string)
                    elif isinstance(dst, nodes.AccessNode):
                        # Step 3.3
                        t = state.add_tasklet("symassign", {}, {"__out"}, f"__out = {symname}")
                        state.add_edge(
                            t, "__out", dst, e.dst_conn, mm.Memlet(data=dst.data, subset=e.data.dst_subset, volume=1)
                        )
                        # Reassign destination for check below
                        dst = t
                    elif isinstance(dst, nodes.NestedSDFG):
                        tmp_symname = symname
                        val = 1
                        while tmp_symname in dst.sdfg.symbols or tmp_symname in dst.sdfg.arrays:
                            # Find new symbol name
                            tmp_symname = f"{symname}_{val}"
                            val += 1

                        # Descend recursively to remove scalar
                        remove_scalar_reads(dst.sdfg, {e.dst_conn: tmp_symname})
                        for ise in dst.sdfg.all_interstate_edges():
                            ise.data.replace(e.dst_conn, tmp_symname)
                            # Remove subscript occurrences as well
                            for aname, aval in ise.data.assignments.items():
                                vast = ast.parse(aval)
                                vast = astutils.RemoveSubscripts({tmp_symname}).visit(vast)
                                ise.data.assignments[aname] = astutils.unparse(vast)
                            ise.data.replace(tmp_symname + "[0]", tmp_symname)
                        promo = TaskletPromoterDict({e.dst_conn: tmp_symname})
                        for reg in dst.sdfg.all_control_flow_regions():
                            meta_codes = reg.get_meta_codeblocks()
                            for cd in meta_codes:
                                for stmt in cd.code:
                                    promo.visit(stmt)

                        # Set symbol mapping
                        dst.sdfg.remove_data(e.dst_conn, validate=False)
                        # The remaining uses of the scalar's name are symbolic (e.g., in the symbol mapping of an
                        # SDFG nested further, or in a memlet): they now refer to the symbol
                        if e.dst_conn != tmp_symname:
                            dst.sdfg.replace_dict({e.dst_conn: tmp_symname}, replace_keys=False)
                        dst.remove_in_connector(e.dst_conn)
                        dst.sdfg.add_symbol(tmp_symname, sdfg.arrays[node.data].dtype)
                        # A symbol, not its name: ConstantPropagation keeps a non-symbolic mapping value as a constant
                        dst.symbol_mapping[tmp_symname] = symbolic.pystr_to_symbolic(symname)
                    elif isinstance(dst, nodes.EntryNode) and e.dst_conn and not e.dst_conn.startswith("IN_"):
                        # Dynamic scope input: replaced by the symbol in the whole scope
                        state.scope_subgraph(dst).replace_dict({e.dst_conn: symname})
                    elif isinstance(dst, (nodes.EntryNode, nodes.ExitNode)):
                        # Skip
                        continue
                    else:
                        raise ValueError(f'Node type "{type(dst).__name__}" not supported for promotion')

                    # If nodes were disconnected, reconnect with empty memlet. Do this before the ordering guard
                    # below: that guard asks for scopes, and the memlet-tree removal can leave a scope entry with
                    # no path to its contents until this edge is back.
                    if isinstance(e.src, nodes.EntryNode) and len(state.edges_between(e.src, dst)) == 0:
                        state.add_nedge(e.src, dst, mm.Memlet())

                    # An empty memlet into the removed scalar node is an ORDER, not a value: every reader of the
                    # promoted value must keep waiting for what that edge ordered it behind. ``keep_order_through``
                    # only carries orders whose endpoints conflict on data, so a read-only argument's explicit
                    # order would otherwise be dropped when its access node goes. Reconnect the ordering sources
                    # to the reader here (Step 3.3's ``symassign`` tasklet included, since ``dst`` was reassigned).
                    for src in held:
                        if (
                            src in state
                            and dst in state
                            and src is not dst
                            and state.entry_node(src) is state.entry_node(dst)
                            and not state.edges_between(src, dst)
                        ):
                            state.add_nedge(src, dst, mm.Memlet())

        # Remove newly-isolated nodes, and read nodes left with ordering edges only (their order was kept above)
        state.remove_nodes_from(
            [n for n in scalar_nodes if n in state and all(e.data.is_empty() for e in state.all_edges(n))]
        )


class TruncatingIntegerDivision(ast.NodeTransformer):
    """Spells a tasklet's ``a / b`` on two integers as the truncation C computes.

    A tasklet's ``/`` on integers is C's, which truncates toward zero; an interstate assignment reads ``/`` as true
    division, so a promoted ``nb = (n + 255) / 256`` became the fraction ``n/256 + 255/256`` once a pass parsed it
    (vexx's block count turned a loop bound into ``ngm/256 + 511/256``). The dividend minus its C remainder is an exact
    multiple of the divisor, where flooring and truncating agree.
    """

    def __init__(self, types: dict[str, dtypes.typeclass]) -> None:
        self.types = types

    def is_integer(self, node: ast.expr) -> bool:
        dtype = infer_expr_type(astutils.unparse(node), self.types)
        return isinstance(dtype, dtypes.typeclass) and np.issubdtype(dtype.type, np.integer)

    def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
        self.generic_visit(node)
        if not (isinstance(node.op, ast.Div) and self.is_integer(node.left) and self.is_integer(node.right)):
            return node
        remainder = ast.Call(func=ast.Name(id="CMod", ctx=ast.Load()), args=[node.left, node.right], keywords=[])
        exact = ast.BinOp(left=node.left, op=ast.Sub(), right=remainder)
        call = ast.Call(func=ast.Name(id="int_floor", ctx=ast.Load()), args=[exact, node.right], keywords=[])
        return ast.copy_location(call, node)


def truncate_integer_divisions(code: str, types: dict[str, dtypes.typeclass]) -> str:
    """``code`` (a Python expression) with every ``/`` between two integers spelled as C's truncation."""
    return astutils.unparse(TruncatingIntegerDivision(types).visit(ast.parse(code, mode="eval")).body)


def translate_cpp_tasklet_to_python(code: str):
    newcode: str = ""
    newcode = re.findall(r".*?=\s*(.*);", code)[0]
    # We need to also translate the tasklet itself from CPP to Python
    newcode = re.sub(r"\|\|", " or ", newcode)
    newcode = re.sub(r"\&\&", " and ", newcode)
    return newcode


@dataclass(unsafe_hash=True)
@props.make_properties
@explicit_cf_compatible
class ScalarToSymbolPromotion(passes.Pass):
    CATEGORY: str = "Simplification"

    ignore = props.SetProperty(
        element_type=str, default=set(), category="Applicability", desc="Fields that should not be promoted."
    )
    transients_only = props.Property(
        dtype=bool, default=True, category="Applicability", desc="Promote only transients."
    )
    integers_only = props.Property(
        dtype=bool, default=True, category="Applicability", desc="Allow promotion of integer scalars only."
    )
    structural_only = props.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="Promote only the scalars that access data or shape it (canonicalization's symbol rule); counts, sums "
        "and flags stay scalars.",
    )

    def modifies(self) -> passes.Modifies:
        return passes.Modifies.Descriptors | passes.Modifies.Symbols | passes.Modifies.Nodes | passes.Modifies.Edges

    def apply_pass(self, sdfg: SDFG, _: dict[Any, Any]) -> set[str]:
        """
        Promotes all matching transient scalars to SDFG symbols, changing all
        tasklets to inter-state assignments. This enables the transformed symbols
        to be used within states as part of memlets, and allows further
        transformations (such as loop detection) to use the information for
        optimization.

        :param sdfg: The SDFG to run the pass on.
        :param ignore: An optional set of strings of scalars to ignore.
        :param transients_only: If False, also considers global data descriptors (e.g., arguments).
        :param integers_only: If False, also considers non-integral descriptors for promotion.
        :return: Set of promoted scalars.
        """
        # Process:
        # 1. Find scalars to promote
        # 2. For every assignment tasklet/access:
        #    2.1. Fission state to isolate assignment
        #    2.2. Replace assignment with inter-state edge assignment
        # 3. For every read of the scalar:
        #    3.1. If destination is tasklet, remove node, edges, and connectors
        #    3.2. If used in tasklet as subscript or connector, modify tasklet code
        #    3.3. If destination is array, change to tasklet that copies symbol data
        # 4. Remove newly-isolated access nodes
        # 5. Remove data descriptors and add symbols to SDFG
        # 6. Replace subscripts in all interstate conditions and assignments
        # 7. Make indirections with symbols a single memlet
        ignore = self.ignore
        transients_only = self.transients_only
        integers_only = self.integers_only

        to_promote = find_promotable_scalars(sdfg, transients_only=transients_only, integers_only=integers_only)
        if ignore:
            to_promote -= ignore
        if self.structural_only:
            to_promote &= structural_scalars(sdfg, to_promote)
        if len(to_promote) == 0:
            return None

        for state in sdfg.states():
            scalar_nodes = [n for n in state.nodes() if isinstance(n, nodes.AccessNode) and n.data in to_promote]
            # Step 2: Assignment tasklets
            for node in scalar_nodes:
                if node not in state or not is_written(state, node):
                    continue
                in_edge = state.in_edges(node)[0]
                input = in_edge.src

                # There is only zero or one incoming edges by definition
                tasklet_inputs = [e.src for e in state.in_edges(input)]
                # Step 2.1
                new_state = xfh.state_fission(gr.SubgraphView(state, set([input, node] + tasklet_inputs)))
                if state.edges_between(input, node):  # Edge still there after fission, remove manually
                    state.remove_edge_and_connectors(state.edges_between(input, node)[0])
                new_isedge: sd.InterstateEdge = new_state.parent_graph.out_edges(new_state)[0]
                # Step 2.2
                node: nodes.AccessNode = new_state.sink_nodes()[0]
                input = new_state.in_edges(node)[0].src
                if isinstance(input, nodes.Tasklet):
                    # Convert tasklet to interstate edge
                    newcode: str = ""
                    if input.language is dtypes.Language.Python:
                        # Remove attributed calls of constant values (e.g., dace.int32(2))
                        RemoveConstantAttributes().visit(input.code.code[0])

                        newcode = astutils.unparse(input.code.code[0].value)
                    elif input.language is dtypes.Language.CPP:
                        newcode = translate_cpp_tasklet_to_python(input.code.as_string.strip())
                    connector_types = {e.dst_conn: sdfg.arrays[e.data.data].dtype for e in new_state.in_edges(input)}
                    newcode = truncate_integer_divisions(newcode, {**sdfg.symbols, **connector_types})

                    # Replace tasklet inputs with incoming edges
                    for e in new_state.in_edges(input):
                        memlet_str: str = e.data.data
                        if e.data.subset is not None and not isinstance(sdfg.arrays[memlet_str], dt.Scalar):
                            memlet_str += f"[{e.data.subset}]"
                        newcode = re.sub(rf"\b{re.escape(e.dst_conn)}\b", memlet_str, newcode)
                    # Add interstate edge assignment
                    new_isedge.data.assignments[node.data] = newcode
                elif isinstance(input, nodes.AccessNode):
                    memlet: mm.Memlet = in_edge.data
                    # The read subset may live on ``src_subset`` (when the
                    # memlet distinguishes src/dst) or on ``subset`` (the
                    # common case for an AccessNode -> AccessNode copy
                    # after canonicalize's scalar-slice fold). The Scalar
                    # check must look at the SOURCE descriptor
                    # (``input.data``), not the write-side descriptor
                    # (``memlet.data`` -- often the scalar being
                    # promoted): an array source like ``a[i]`` whose
                    # write target is the scalar ``x`` must keep its
                    # subscript ``[i]``, otherwise the resulting
                    # interstate assignment ``x = a`` references the
                    # whole array.
                    read_subset = memlet.src_subset if memlet.src_subset is not None else memlet.subset
                    if read_subset is not None and not isinstance(sdfg.arrays[input.data], dt.Scalar):
                        new_isedge.data.assignments[node.data] = "%s[%s]" % (input.data, read_subset)
                    else:
                        new_isedge.data.assignments[node.data] = input.data

                # Clean up all nodes after assignment was transferred
                new_state.remove_nodes_from(new_state.nodes())

        # Step 3: Scalar reads
        remove_scalar_reads(sdfg, {k: k for k in to_promote})

        # Step 4: Isolated nodes
        for state in sdfg.states():
            scalar_nodes = [n for n in state.nodes() if isinstance(n, nodes.AccessNode) and n.data in to_promote]
            state.remove_nodes_from([n for n in scalar_nodes if len(state.all_edges(n)) == 0])

        # Step 5: Data descriptor management
        new_local_symbols: set[str] = set()
        for scalar in [name for name in sdfg.arrays if name in to_promote]:
            desc = sdfg.arrays[scalar]
            # A scalar argument its caller declared nonnegative carries that fact on as a symbol
            declared = sdfg.parent_sdfg is None and any(fact.is_nonnegative() for fact in sdfg.data_assumptions(scalar))
            sdfg.remove_data(scalar, validate=False)
            # If the scalar is already a symbol (e.g., as part of an array size),
            # do not re-add the symbol
            if scalar not in sdfg.symbols:
                sdfg.add_symbol(scalar, dtypes.symbol_type_of_scalar(desc.dtype))
                if desc.transient:
                    new_local_symbols.add(scalar)
                if declared:
                    sdfg.set_symbol_assumptions(scalar, frozenset({symbolic.Predicate.NONNEGATIVE}))

        # Step 6: Inter-state edge cleanup
        cleanup_re = {s: re.compile(rf"\b{re.escape(s)}\[.*?\]") for s in to_promote}
        promo = TaskletPromoterDict({k: k for k in to_promote})
        for edge in sdfg.all_interstate_edges():
            ise: InterstateEdge = edge.data
            # Condition
            if not edge.data.is_unconditional():
                if ise.condition.language is dtypes.Language.Python:
                    for stmt in ise.condition.code:
                        promo.visit(stmt)
                elif ise.condition.language is dtypes.Language.CPP:
                    for scalar in to_promote:
                        ise.condition = cleanup_re[scalar].sub(scalar, ise.condition.as_string)

            # Assignments
            for aname, assignment in ise.assignments.items():
                for scalar in to_promote:
                    if scalar in assignment:
                        # NOTE: At least in Python 3.7, the string `assignment` is a copy of `ise.assignments[aname]`.
                        # Performing all substitutions in `assignment` and finally setting `ise.assignments[aname]`
                        # should work for all Python versions.
                        assignment = cleanup_re[scalar].sub(scalar, assignment.strip())
                ise.assignments[aname] = assignment
        for reg in sdfg.all_control_flow_regions():
            meta_codes = reg.get_meta_codeblocks()
            for cd in meta_codes:
                for stmt in cd.code:
                    promo.visit(stmt)

        # Step 7: Indirection
        remove_symbol_indirection(sdfg)

        # Step 8: A promoted transient that some read may reach unassigned (e.g., written and read under the same
        # condition) would be a free symbol, i.e., a new argument of the SDFG. Such a read sees an undefined value
        # anyway, so give the symbol an initial value on entry instead.
        if new_local_symbols:
            unassigned = new_local_symbols & {str(s) for s in sdfg.free_symbols}
            if unassigned:
                sdfg.add_state_before(
                    sdfg.start_block,
                    "init_promoted_scalars",
                    is_start_block=True,
                    assignments=dict.fromkeys(sorted(unassigned), "0"),
                )

        return to_promote or None

    def report(self, pass_retval: set[str]) -> str:
        return f"Promoted {len(pass_retval)} scalars to symbols: {pass_retval}"
