# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Contains functionality to perform find-and-replace of symbols in SDFGs."""

import ast
import re
import warnings
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Optional

import sympy as sp

import dace
from dace import data, dtypes, journal, properties, symbolic
from dace.codegen import cppunparse
from dace.frontend.python.astutils import ASTFindReplace
from dace.memlet import Memlet
from dace.sdfg import nodes

if TYPE_CHECKING:
    from dace.sdfg.state import StateSubgraphView

tokenize_cpp = re.compile(r"\b\w+\b")


def _symbol_name(sym) -> str:
    """``str(sym)``, without invoking the SymPy printer for plain symbols."""
    if type(sym) is symbolic.symbol or type(sym) is sp.Symbol:
        return sym.name
    return str(sym)


def _internal_replace(sym, symrepl):
    # A SymExpr is a (exact, over-approximation) pair, not a sympy.Basic, so the guard below
    # would hand it back untouched. Strip-mined bounds are SymExprs and sit in the same range
    # tuple as plain ones, so skipping them renames a range's start and leaves its end naming
    # the old symbol. Rewrite both halves; SymExpr collapses back when they agree.
    if isinstance(sym, symbolic.SymExpr):
        return symbolic.SymExpr(_internal_replace(sym.expr, symrepl), _internal_replace(sym.approx, symrepl))
    if not isinstance(sym, sp.Basic):
        return sym

    # Filter out only relevant replacements
    fsyms = set(map(str, sym.free_symbols))
    # TODO/NOTE: Could we return the generated strings below as free symbols from Attr instead or ther will be issues?
    for s in set(fsyms):
        if "." in s:
            tokens = s.split(".")
            fsyms.update(".".join(tokens[:i]) for i in range(1, len(tokens)))
    newrepl = {k: v for k, v in symrepl.items() if _symbol_name(k) in fsyms}
    if not newrepl:
        return sym

    return sym.subs(newrepl)


def _replsym(symlist, symrepl):
    """Helper function to replace symbols in various symbolic expressions."""
    if symlist is None:
        return None
    if isinstance(symlist, (symbolic.SymExpr, symbolic.symbol, sp.Basic)):
        return _internal_replace(symlist, symrepl)
    for i, dim in enumerate(symlist):
        try:
            symlist[i] = tuple(_internal_replace(d, symrepl) for d in dim)
        except TypeError:
            symlist[i] = _internal_replace(dim, symrepl)
    return symlist


def replace_dict(
    subgraph: "StateSubgraphView",
    repl: dict[str, str],
    symrepl: dict[symbolic.SymbolicType, symbolic.SymbolicType] | None = None,
):
    """
    Finds and replaces all occurrences of a set of symbols/arrays in the given subgraph.

    :param subgraph: The given graph or subgraph to replace in.
    :param repl: Dictionary of replacements (key -> value).
    :param symrepl: Optional cached dictionary of ``repl`` as symbolic expressions.
    """
    if symrepl is None:
        symrepl = {
            symbolic.pystr_to_symbolic(symname): symbolic.pystr_to_symbolic(new_name)
            if isinstance(new_name, str)
            else new_name
            for symname, new_name in repl.items()
        }

    # Replace AccessNode with tasklet with constant value
    sdfg = subgraph.sdfg
    if isinstance(subgraph, dace.SDFGState):
        state = subgraph
        for node in subgraph.nodes():
            # Make sure to replace only Scalar AccessNodes with no incoming edges
            if isinstance(node, nodes.AccessNode):
                if node.data in state.sdfg.arrays:
                    desc = node.desc(state)
                # In case the AccessNode name was replaced in the sdfg.arrays but not in the SDFG itself
                # then we have to look for the replaced value in the sdfg.arrays
                elif node.data in repl and repl[node.data] in state.sdfg.arrays:
                    desc = state.sdfg.arrays[repl[node.data]]
                else:
                    continue
                if state.in_degree(node) == 0 and not desc.transient and isinstance(desc, data.Scalar):
                    node_data_symbolic = dace.symbolic.pystr_to_symbolic(node.data)
                    if node_data_symbolic in symrepl:
                        tasklet = state.add_tasklet(
                            name="constant",
                            inputs={},
                            outputs={f"{node.data}_value"},
                            code=f"{node.data}_value = {symrepl[node_data_symbolic]}",
                        )
                        # Type the container like the scalar it replaces, so connectors below keep matching
                        access_node_name, _ = sdfg.add_transient(f"{node.data}", [1], desc.dtype, find_new_name=True)
                        tmp_an = state.add_access(access_node_name)
                        state.add_edge(
                            tasklet, f"{node.data}_value", tmp_an, None, Memlet.simple(access_node_name, "0")
                        )
                        # Replace all edges that were passing through the original AccessNode with the new AccessNode which is
                        # connected to the tasklet. This is done to avoid ConstantPropagation from replacing the edges' data
                        # with the constant value, which would break the SDFG.
                        for edge in state.out_edges(node):
                            for producer_tree in state.memlet_tree(edge).traverse_children(include_self=True):
                                producer_edge = producer_tree.edge
                                if producer_edge.data.data == node.data:
                                    producer_edge.data.data = access_node_name
                            state.add_edge(tmp_an, None, edge.dst, edge.dst_conn, deepcopy(edge.data))
                            state.remove_edge(edge)
                        state.remove_node(node)

    # Replace in node properties
    for node in subgraph.nodes():
        replace_properties_dict(node, repl, symrepl, sdfg)

    # Replace in memlets
    for edge in subgraph.edges():
        if edge.data.data in repl:
            edge.data.data = str(repl[edge.data.data])
        if edge.data.subset is not None and repl.keys() & edge.data.subset.free_symbols:
            edge.data.subset = _replsym(edge.data.subset, symrepl)
        if edge.data.other_subset is not None and repl.keys() & edge.data.other_subset.free_symbols:
            edge.data.other_subset = _replsym(edge.data.other_subset, symrepl)
        if repl.keys() & set(map(str, edge.data.volume.free_symbols)):
            edge.data.volume = _replsym(edge.data.volume, symrepl)


def replace(subgraph: "StateSubgraphView", name: str, new_name: str):
    """
    Finds and replaces all occurrences of a symbol or array in the given subgraph.

    :param subgraph: The given graph or subgraph to replace in.
    :param name: Name to find.
    :param new_name: Name to replace.
    """
    if str(name) == str(new_name):
        return
    replace_dict(subgraph, {name: new_name})


def rename_clashing_tasklet_connectors(sdfg: "dace.SDFG", reserved: set[str]) -> None:
    """
    Renames every connector of a tasklet in ``sdfg`` (not in nested SDFGs) that is named like one of ``reserved``, in
    its edges and code. Supports Python and C++ tasklets.

    :param sdfg: The SDFG whose tasklets to rename the connectors of.
    :param reserved: The names a connector may not take.
    """
    for state in sdfg.states():
        for node in state.nodes():
            if not isinstance(node, nodes.Tasklet):
                continue
            conns = node.in_connectors.keys() | node.out_connectors.keys()
            taken = reserved | conns | sdfg.arrays.keys() | sdfg.symbols.keys()
            renames: dict[str, str] = {}
            for conn in sorted(conns & reserved):
                renames[conn] = dace.utils.find_new_name(conn, taken)
                taken.add(renames[conn])
            if not renames:
                continue
            node.in_connectors = {renames.get(k, k): v for k, v in node.in_connectors.items()}
            node.out_connectors = {renames.get(k, k): v for k, v in node.out_connectors.items()}
            for e in state.in_edges(node):
                e.dst_conn = renames.get(e.dst_conn, e.dst_conn)
            for e in state.out_edges(node):
                e.src_conn = renames.get(e.src_conn, e.src_conn)
            if node.code.language is dtypes.Language.Python:
                for name in (n for stmt in node.code.code for n in ast.walk(stmt) if isinstance(n, ast.Name)):
                    name.id = renames.get(name.id, name.id)
            else:
                node.code.as_string = tokenize_cpp.sub(lambda m: renames.get(m[0], m[0]), node.code.as_string)


def declared_ctype(name: str, sdfg: Optional["dace.SDFG"]) -> str | None:
    """C type ``name`` is declared with in ``sdfg``: a symbol's type, or a scalar's. ``None`` when
    ``name`` is neither, as a map parameter is."""
    if sdfg is None:
        return None
    if name in sdfg.symbols:
        return sdfg.symbols[name].ctype
    desc = sdfg.arrays.get(name)
    if isinstance(desc, data.Scalar):
        return desc.dtype.ctype
    return None


def code_mentions(statements: list[ast.AST], repl: dict[Any, Any]) -> bool:
    """
    Tells whether replacing names in Python statements can change them: whether one of the names to replace is an
    identifier or the name of a keyword argument in the statements.

    :param statements: The statements.
    :param repl: The replacements, by name or by ``ast.Name`` node.
    :return: False only if the replacement leaves the statements as they are.
    """
    names = set()
    for key in repl:
        if isinstance(key, str):
            names.add(key)
        elif isinstance(key, ast.Name):
            names.add(key.id)
        else:
            return True
    for statement in statements:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and node.id in names:
                return True
            if isinstance(node, ast.keyword) and node.arg in names:
                return True
    return False


def replace_in_codeblock(
    codeblock: properties.CodeBlock,
    repl: dict[str, str],
    node: Any | None = None,
    sdfg: Optional["dace.SDFG"] = None,
):
    code = codeblock.code
    if isinstance(code, str) and code:
        lang = codeblock.language
        if lang is dtypes.Language.CPP:  # Replace in C++ code
            prefix = ""
            tokenized = tokenize_cpp.findall(code)
            active_replacements = set()
            for name, new_name in repl.items():
                if name not in tokenized:
                    continue
                # Shadow with the declared type: ``auto`` deduces from the replacement expression,
                # so ``i = 2`` would narrow an int64 symbol to int. A map parameter has no declared
                # type here, and ``auto`` then copies the index variable's own.
                ctype = declared_ctype(name, sdfg) or "auto"
                replacement = f"{ctype} {name} = {cppunparse.pyexpr2cpp(new_name)};\n"
                prefix = replacement + prefix
                active_replacements.add(name)

            if prefix:
                if journal.open_journals:
                    journal.touch(codeblock)
                codeblock.code = prefix + code
                if node and isinstance(node, dace.nodes.Tasklet):
                    # Ignore replaced symbols since they no longer exist as reads
                    node.ignored_symbols = node.ignored_symbols.union(active_replacements)

        else:
            warnings.warn(
                f"Replacement of {name} with {new_name} was not made for string tasklet code of language {lang}"
            )

    elif codeblock.code is not None:
        if journal.open_journals and code_mentions(codeblock.code, repl):
            # The statements are rewritten in place, and the journal holds them by reference
            journal.touch(codeblock)
            codeblock.code = deepcopy(codeblock.code)
        afr = ASTFindReplace(repl)
        for stmt in codeblock.code:
            afr.visit(stmt)


def replace_list_property_item(
    item: Any, element_type: type, repl: dict[str, str], symrepl: dict[symbolic.SymbolicType, symbolic.SymbolicType]
) -> Any:
    """
    Applies a replacement to a single element of a ``ListProperty``.

    List properties do not only hold symbolic expressions (e.g., booleans, C declarations, or arbitrary
    objects), so the replacement is dispatched on the declared element type.

    :param item: The list element to replace in.
    :param element_type: The list property's declared element type.
    :param repl: Mapping from names to replacements.
    :param symrepl: Symbolic version of ``repl``.
    :return: The replaced element, or ``item`` itself if nothing applies.
    """
    # ``bool`` is a subclass of ``int``, so check the value and not only the declared type
    if isinstance(item, bool) or element_type is bool:
        return item

    if element_type is str:
        # String lists hold names (e.g., ``Map.params``): replace whole identifiers only
        if not isinstance(item, str) or item not in repl:
            return item
        new_name = str(repl[item])
        return new_name if new_name.isidentifier() else item

    is_symbolic_type = element_type is symbolic.SymExpr or (
        isinstance(element_type, type) and issubclass(element_type, sp.Basic)
    )
    if element_type in (int, float) or is_symbolic_type:
        try:
            newitem = symbolic.pystr_to_symbolic(str(item)).subs(symrepl)
        except (AttributeError, TypeError, ValueError, SyntaxError, sp.SympifyError):
            return item
        if element_type in (int, float):
            try:
                return element_type(newitem)
            except (AttributeError, TypeError, ValueError):
                return item
        return newitem

    return item


def replace_properties_dict(
    node: Any,
    repl: dict[str, str],
    symrepl: dict[symbolic.SymbolicType, symbolic.SymbolicType] | None = None,
    sdfg: Optional["dace.SDFG"] = None,
):
    if symrepl is None:
        symrepl = {
            symbolic.pystr_to_symbolic(symname): symbolic.pystr_to_symbolic(new_name)
            if isinstance(new_name, str)
            else new_name
            for symname, new_name in repl.items()
        }

    for propclass, propval in node.properties():
        if propval is None:
            continue
        pname = propclass.attr_name
        if isinstance(propclass, properties.SymbolicProperty):
            # NOTE: `propval` can be a numeric constant instead of a symbolic expression.
            # A plain number becomes an expression. An expression in which nothing is replaced, among them every
            # constant, comes back as the same object.
            value = propval
            if not isinstance(value, (sp.Basic, symbolic.SymExpr)):
                value = symbolic.pystr_to_symbolic(str(value))
            new_value = _internal_replace(value, symrepl)
            if new_value is not propval:
                setattr(node, pname, new_value)
        elif isinstance(propclass, properties.DataProperty):
            if propval in repl:
                setattr(node, pname, repl[propval])
        elif isinstance(propclass, properties.RangeProperty):
            # A Range is mutable: substitute in place, which keeps its tile sizes.
            propval.replace(symrepl)
        elif isinstance(propclass, properties.ShapeProperty):
            new_shape = _replsym(list(propval), symrepl)
            if any(new is not old for new, old in zip(new_shape, propval)):
                setattr(node, pname, new_shape)
        elif isinstance(propclass, properties.CodeProperty):
            # Don't replace variables that appear as an input or an output
            # connector, as this should shadow the outer declaration.
            reduced_repl = set(repl.keys())
            if isinstance(node, nodes.Node):
                reduced_repl -= set(node.in_connectors.keys()) | set(node.out_connectors.keys())
            reduced_repl = {k: repl[k] for k in reduced_repl}
            replace_in_codeblock(propval, reduced_repl, node, sdfg)
        elif isinstance(propclass, properties.DictProperty) and pname == "symbol_mapping":
            # Symbol mappings for nested SDFGs
            for symname, old_mapping in propval.items():
                sym_mapping = old_mapping
                # A string round trip re-mints every symbol in the value with the default dtype and no assumptions.
                if not isinstance(sym_mapping, sp.Basic):
                    sym_mapping = symbolic.pystr_to_symbolic(str(sym_mapping))
                new_mapping = _internal_replace(sym_mapping, symrepl)
                if new_mapping is not old_mapping:
                    if journal.open_journals:
                        journal.touch(propval)
                    propval[symname] = new_mapping
        elif isinstance(propclass, properties.ListProperty):
            newval = [replace_list_property_item(item, propclass.element_type, repl, symrepl) for item in propval]
            if any(new is not old for new, old in zip(newval, propval)):
                setattr(node, pname, newval)


def replace_properties(
    node: Any, symrepl: dict[symbolic.SymbolicType, symbolic.SymbolicType], name: str, new_name: str
):
    replace_properties_dict(node, {name: new_name}, symrepl)


def replace_datadesc_names(sdfg: "dace.SDFG", repl: dict[str, str]):
    """Reduced form of replace which only replaces data descriptor names."""
    if journal.open_journals:
        journal.touch(sdfg.arrays, sdfg.constants_prop)
    # Replace in descriptor repository
    for aname, aval in list(sdfg.arrays.items()):
        if aname in repl:
            del sdfg.arrays[aname]
            sdfg.arrays[repl[aname]] = aval
            if aname in sdfg.constants_prop:
                sdfg.constants_prop[repl[aname]] = sdfg.constants_prop[aname]
                del sdfg.constants_prop[aname]

    for cf in sdfg.all_control_flow_regions():
        # Replace in interstate edges
        for e in cf.edges():
            e.data.replace_dict(repl, replace_keys=False)

        for block in cf.nodes():
            if isinstance(block, dace.SDFGState):
                # Replace in access nodes
                for node in block.data_nodes():
                    if node.data in repl:
                        node.data = repl[node.data]
                    elif "." in node.data:
                        # Handle structure member accesses where the structure name is being replaced.
                        parts = node.data.split(".")
                        if parts[0] in repl:
                            node.data = repl[parts[0]] + "." + ".".join(parts[1:])

                # Replace in memlets
                for edge in block.edges():
                    if edge.data.data is None:
                        continue
                    if edge.data.data in repl:
                        edge.data.data = repl[edge.data.data]
                    elif "." in edge.data.data:
                        # Handle structure member accesses where the structure name is being replaced.
                        parts = edge.data.data.split(".")
                        if parts[0] in repl:
                            edge.data.data = repl[parts[0]] + "." + ".".join(parts[1:])

        # Replace in loop or branch conditions:
        cf.replace_meta_accesses(repl)
