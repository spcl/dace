# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contains functionality to perform find-and-replace of symbols in SDFGs."""

import ast
import re
import warnings
from collections.abc import Callable, Iterable
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import sympy as sp

import dace
from dace import data, dtypes, properties, symbolic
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

    return symbolic.subs_folded(sym, newrepl)


def symbol_names(exprs: Iterable[Any]) -> dict[str, None] | None:
    """Names of every Symbol node in ``exprs``, bound or free, including the container of a ``Subscript``.

    :param exprs: SymPy expressions, ``SymExpr`` pairs and plain numbers.
    :return: The names, or ``None`` when an expression is of a type whose symbols cannot be listed.
    """
    names: dict[str, None] = {}
    for expr in exprs:
        if isinstance(expr, symbolic.SymExpr):
            names.update(dict.fromkeys(atom.name for atom in expr.expr.atoms(sp.Symbol)))
            names.update(dict.fromkeys(atom.name for atom in expr.approx.atoms(sp.Symbol)))
        elif isinstance(expr, sp.Basic):
            names.update(dict.fromkeys(atom.name for atom in expr.atoms(sp.Symbol)))
        elif not isinstance(expr, (int, float)):
            return None
    return names


def replacements_for(exprs: Iterable[Any], symrepl: dict[Any, Any]) -> dict[Any, Any]:
    """The entries of ``symrepl`` that ``subs`` can apply to any of ``exprs``, in the order of ``symrepl``.

    ``subs`` applies the entries one after another, so an entry counts if its key names a symbol of an expression or
    of a value an earlier counted entry brings in. The dropped entries change nothing, so ``subs`` of the result
    equals ``subs(symrepl)``. A key that is not a Symbol, a value that is a string, or an expression whose symbols
    cannot be listed keeps the whole mapping.

    :param exprs: The expressions ``symrepl`` is about to be substituted into.
    :param symrepl: The symbolic replacement mapping.
    :return: The entries that can apply; empty when none can.
    """
    if any(not isinstance(key, sp.Symbol) or isinstance(value, str) for key, value in symrepl.items()):
        return symrepl
    names = symbol_names(exprs)
    if names is None:
        return symrepl
    chosen: dict[Any, None] = {}
    grew = True
    while grew:
        grew = False
        for key, value in symrepl.items():
            if key in chosen or key.name not in names:
                continue
            value_names = symbol_names((value,))
            if value_names is None:
                return symrepl
            names.update(value_names)
            chosen[key] = None
            grew = True
    return {key: value for key, value in symrepl.items() if key in chosen}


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


def symbolic_replacements(repl: dict[str, Any], symbols: dict[str, "dace.dtypes.typeclass"]) -> dict:
    """``repl`` as symbolic expressions, each name taking its dtype from ``symbols`` (its declaring SDFG)."""
    if not repl:
        # Nothing to parse: callers re-ask per node for an empty mapping, and the authority below is not free.
        return {}
    with symbolic.serialization_symbol_dtypes(symbols, inherit=True):
        return {
            symbolic.pystr_to_symbolic(k): symbolic.pystr_to_symbolic(v) if isinstance(v, str) else v
            for k, v in repl.items()
        }


class CastNarrowed(ast.NodeTransformer):
    """Keep the type of integer operands that are about to become literals. C++ types a small literal ``int``, so an
    operation between such a literal and a narrower variable would be computed in 32 bits.

    ``wide`` names the type wider than ``int`` of a leaf that becomes a literal (else ``None``), ``type_of`` the type
    of any other leaf (``None`` where unknown). The literal side of an operation is cast where the other side is
    neither as wide nor a float; arithmetic between literals alone is left to the code generator.
    """

    def __init__(
        self,
        wide: Callable[[ast.expr], dtypes.typeclass | None],
        type_of: Callable[[ast.expr], dtypes.typeclass | None],
    ) -> None:
        self.wide = wide
        self.type_of = type_of

    def literal_type(self, node: ast.expr) -> tuple[bool, dtypes.typeclass | None]:
        """Whether ``node`` is literals alone, and the widest type one of them had."""
        if self.wide(node) is not None:
            return True, self.wide(node)
        if isinstance(node, ast.Constant):
            return not isinstance(node.value, float), None
        parts = self.operands(node)
        if not parts:
            return False, None
        found = [self.literal_type(part) for part in parts]
        return all(literal for literal, _ in found), next((dtype for _, dtype in found if dtype is not None), None)

    @staticmethod
    def operands(node: ast.expr) -> list[ast.expr]:
        if isinstance(node, ast.BinOp):
            return [node.left, node.right]
        if isinstance(node, ast.UnaryOp):
            return [node.operand]
        if isinstance(node, ast.IfExp):
            return [node.body, node.orelse]
        return list(node.args) if isinstance(node, ast.Call) else []

    def holds(self, node: ast.expr) -> bool:
        """Whether an operation with ``node`` is computed in 64 bits or in floating point as written."""
        if isinstance(node, ast.Constant):
            return isinstance(node.value, float)
        if isinstance(node, ast.BinOp):
            return self.holds(node.left) or self.holds(node.right)
        if isinstance(node, ast.Call) and ast.unparse(node.func) in ("dace.int64", "dace.uint64"):
            return True
        dtype = self.type_of(node)
        return dtype is not None and (np.dtype(dtype.type).kind in "fc" or dtype.bytes >= 8)

    def cast_beside(self, operands: list[ast.expr]) -> list[ast.expr]:
        """``operands`` of one operation, the literal ones cast where the others do not keep their type."""
        operands = [self.visit(operand) for operand in operands]
        found = [self.literal_type(operand) for operand in operands]
        others = [operand for operand, (literal, _) in zip(operands, found) if not literal]
        if not others or any(self.holds(operand) for operand in others):
            return operands
        return [
            ast.Call(ast.parse(f"dace.{dtype.to_string()}", mode="eval").body, [operand], [])
            if literal and dtype is not None
            else operand
            for operand, (literal, dtype) in zip(operands, found)
        ]

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        node.left, node.right = self.cast_beside([node.left, node.right])
        return node

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        node.test = self.visit(node.test)
        node.body, node.orelse = self.cast_beside([node.body, node.orelse])
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        node.args = self.cast_beside(node.args)
        return node


def integer_literal_expression(text: str) -> bool:
    """Whether ``text`` is integer arithmetic between literals alone."""
    try:
        tree = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        return False
    return cppunparse.fold_integer_literals(tree) is not None


def keep_literal_types(
    state: "StateSubgraphView", node: nodes.Tasklet, repl: dict[str, Any], sdfg: "dace.SDFG"
) -> None:
    """Cast, ahead of :func:`replace_dict`, the names of Python ``node`` that become literals of a narrower type."""
    if node.code.language is not dtypes.Language.Python:
        return
    wide = {
        str(name): sdfg.symbols[str(name)]
        for name, value in repl.items()
        if str(name) in sdfg.symbols
        and np.dtype(sdfg.symbols[str(name)].type).kind in "iu"
        and not np.can_cast(sdfg.symbols[str(name)].type, np.int32)
        and str(name) not in node.in_connectors
        and integer_literal_expression(str(value))
    }
    if not wide:
        return
    read = {n.id for stmt in node.code.code for n in ast.walk(stmt) if isinstance(n, ast.Name)}
    if not read & wide.keys():
        return
    # A connector is typed as declared, else as the data its memlet reads
    connectors = {name: dtype for name, dtype in node.in_connectors.items() if dtype.type is not None}
    for edge in state.in_edges(node):
        if edge.dst_conn is not None and edge.data.data in sdfg.arrays:
            connectors.setdefault(edge.dst_conn, sdfg.arrays[edge.data.data].dtype)

    def type_of(expr: ast.expr) -> dtypes.typeclass | None:
        if isinstance(expr, ast.Subscript):
            expr = expr.value
        if not isinstance(expr, ast.Name):
            return None
        return connectors.get(expr.id) or sdfg.symbols.get(expr.id)

    caster = CastNarrowed(lambda expr: wide.get(expr.id) if isinstance(expr, ast.Name) else None, type_of)
    node.code.code = [ast.fix_missing_locations(caster.visit(stmt)) for stmt in node.code.code]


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
    symrepl = symrepl or symbolic_replacements(repl, subgraph.sdfg.symbols)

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
                        repl_val = symrepl[node_data_symbolic]
                        # Skip when the replacement is a sympy symbol / expression (representing
                        # another array name, not a literal constant) -- wrapping in a constant
                        # tasklet is the wrong transformation. The branch is for literal-constant
                        # scalar inputs only, which a sympy number (``pystr_to_symbolic('5')``) is too.
                        if isinstance(repl_val, dace.symbolic.SymExpr) or (
                            isinstance(repl_val, sp.Basic) and not repl_val.is_number
                        ):
                            continue
                        tasklet = state.add_tasklet(
                            name="constant",
                            inputs={},
                            outputs={f"{node.data}_value"},
                            code=f"{node.data}_value = {repl_val}",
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

    # A renamed scope parameter changes the names the SDFG binds
    if sdfg is not None and any(
        isinstance(node, nodes.MapEntry) and repl.keys() & set(node.map.params) for node in subgraph.nodes()
    ):
        sdfg.forget_bound_names()

    # Replace in node properties
    for node in subgraph.nodes():
        if isinstance(node, nodes.Tasklet) and sdfg is not None:
            keep_literal_types(subgraph, node, repl, sdfg)
        replace_properties_dict(node, repl, symrepl, sdfg)

    # Replace in memlets
    for edge in subgraph.edges():
        if edge.data.data in repl:
            edge.data.data = str(repl[edge.data.data])
        if edge.data.subset is not None and repl.keys() & edge.data.subset.free_symbols:
            edge.data.subset = _replsym(edge.data.subset, symrepl)
        if edge.data.other_subset is not None and repl.keys() & edge.data.other_subset.free_symbols:
            edge.data.other_subset = _replsym(edge.data.other_subset, symrepl)
        # By name, like the subsets above: symbol identity includes the dtype, and the keys are minted
        # from bare names, so an intersection of instances would miss the very symbols to replace.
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


def inferred_ctype(expression: Any, sdfg: Optional["dace.SDFG"]) -> str | None:
    """C type of ``expression`` from the types ``sdfg`` declares for the names in it; ``None`` when one of them
    is undeclared (a map parameter) or the expression has no inferable type."""
    if sdfg is None:
        return None
    from dace.sdfg.type_inference import infer_expr_type  # dace.sdfg.type_inference imports dace.sdfg

    expr = symbolic.pystr_to_symbolic(expression) if isinstance(expression, str) else expression
    if not all(str(free) in sdfg.symbols for free in getattr(expr, "free_symbols", ())):
        return None
    try:
        dtype = infer_expr_type(str(expression), sdfg.symbols)
    except (SyntaxError, TypeError, ValueError, KeyError):
        return None
    return dtype.ctype if isinstance(dtype, dtypes.typeclass) else None


def shadowed_names(code: str) -> set[str]:
    """The names that the declarations :func:`replace_in_codeblock` put ahead of C++ ``code`` define."""
    names: set[str] = set()
    for line in code.splitlines():
        declared = re.match(r"[A-Za-z_][\w:<>, ]* (\w+) = [^;]*;$", line)
        if declared is None:
            break
        names.add(declared[1])
    return names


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
            local = shadowed_names(code)
            active_replacements = set()
            for name, new_name in repl.items():
                # A name that an earlier replacement declares ahead of the code is a local variable now
                if name not in tokenized or name in local:
                    continue
                new_text = cppunparse.pyexpr2cpp(new_name)
                if new_text == name:
                    # A same-name rebind -- a symbol re-minted to carry new sympy assumptions keeps
                    # its spelling. The C++ already names the
                    # right thing, and shadowing it would emit ``int inc = inc;``: a local
                    # initialized from ITSELF, i.e. an uninitialized read.
                    continue
                if name in tokenize_cpp.findall(new_text):
                    # Self-referential (``i`` -> ``i + b``): a shadowing declaration would read the
                    # new name in its own initializer, so substitute the name textually instead.
                    codeblock.code = re.sub(rf"(?<![.>:])\b{name}\b", lambda m: f"({new_name})", code)
                    continue
                # Shadow with the declared type: ``auto`` deduces from the replacement expression,
                # so ``i = 2`` would narrow an int64 symbol to int. A name the SDFG does not declare
                # (a nested SDFG's symbol, replaced by its mapping as it is inlined: einsum's ``M``
                # by ``NQ * NR``) takes the type of the expression it becomes, spelled. A map
                # parameter has no declared type here, and ``auto`` then copies the index variable's own.
                ctype = declared_ctype(name, sdfg) or inferred_ctype(new_name, sdfg) or "auto"
                replacement = f"{ctype} {name} = {new_text};\n"
                prefix = replacement + prefix
                active_replacements.add(name)

            if prefix:
                codeblock.code = prefix + code
                if node and isinstance(node, dace.nodes.Tasklet):
                    # Ignore replaced symbols since they no longer exist as reads
                    node.ignored_symbols = node.ignored_symbols.union(active_replacements)

        else:
            warnings.warn(
                f"Replacement of {name} with {new_name} was not made for string tasklet code of language {lang}"
            )

    elif codeblock.code is not None:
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
            newitem = symbolic.pystr_to_symbolic(str(item))
            newitem = newitem.subs(replacements_for((newitem,), symrepl))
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
    symrepl = symrepl or symbolic_replacements(repl, sdfg.symbols if sdfg is not None else {})

    if isinstance(node, nodes.LibraryNode):
        node.rename_symbols(repl)

    for propclass, propval in node.properties():
        if propval is None:
            continue
        pname = propclass.attr_name
        if isinstance(propclass, properties.SymbolicProperty):
            # NOTE: `propval` can be a numeric constant instead of a symbolic expression.
            if not symbolic.issymbolic(propval):
                setattr(node, pname, _internal_replace(symbolic.pystr_to_symbolic(str(propval)), symrepl))
            else:
                setattr(node, pname, _internal_replace(propval, symrepl))
        elif isinstance(propclass, properties.DataProperty):
            if propval in repl:
                setattr(node, pname, repl[propval])
        elif isinstance(propclass, properties.RangeProperty):
            # A Range is mutable: substitute in place, which keeps its tile sizes.
            bounds = [
                b
                for (begin, end, step), tile in zip(propval.ranges, propval.tile_sizes)
                for b in (begin, end, step, tile)
            ]
            range_repl = replacements_for(bounds, symrepl)
            if range_repl:
                propval.replace(range_repl)
        elif isinstance(propclass, properties.ShapeProperty):
            setattr(node, pname, _replsym(list(propval), symrepl))
        elif isinstance(propclass, properties.CodeProperty):
            # Don't replace variables that appear as an input or an output
            # connector, as this should shadow the outer declaration.
            # C++ code declares the replaced names in front, in this order.
            reduced_repl = repl
            if isinstance(node, nodes.Node):
                shadowed = node.in_connectors.keys() | node.out_connectors.keys()
                reduced_repl = {k: v for k, v in repl.items() if k not in shadowed}
            replace_in_codeblock(propval, reduced_repl, node, sdfg)
        elif isinstance(propclass, properties.DictProperty) and pname == "symbol_mapping":
            # Symbol mappings for nested SDFGs
            for symname, sym_mapping in propval.items():
                # A string round trip re-mints every symbol in the value with the default dtype and no assumptions.
                if not isinstance(sym_mapping, sp.Basic):
                    sym_mapping = symbolic.pystr_to_symbolic(str(sym_mapping))
                propval[symname] = _internal_replace(sym_mapping, symrepl)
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
