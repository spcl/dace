# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``UniqueLoopIterators``: give every ``LoopRegion`` iterator a name no other loop uses.

Loops from independent sources can share an iterator name; merged into one SDFG, the shared name aliases them. A loop
whose source name is unique in its SDFG and nested SDFGs (including mapped symbols) keeps that name; any other
iterator gets a readable ``<name>_<N>``. Each renamed iterator is updated in the loop, the descriptors it sizes and
the symbol mappings of nested SDFGs. When a block after the loop reads the original name, that name is assigned the
iterator's exit value.
"""

import ast
import keyword
from collections import Counter
from collections.abc import Callable, Iterator

import dace
from dace import data, dtypes, nodes, symbolic
from dace.properties import CodeBlock
from dace.sdfg.replace import replace_properties_dict
from dace.sdfg.sdfg import memoize_facts
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    SymbolResolver,
)
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import ControlFlowBlockReachability, loop_analysis
from dace.transformation.passes.iteration_domain import executed_trip_count

#: Prefix of a wavefront skew's diagonal iterator, which stays: it tells the skew the loop is its own.
SKEW_T_PREFIX = "_skew_t_"
#: Label prefix of the state assigning an iterator its exit value.
POST_VALUE_STATE_PREFIX = "loop_iter_post_value"


def fresh_loop_name(base: str, taken: set[str]) -> str:
    """The first readable ``<base>_<N>`` free in ``taken``, which it joins; never a leading underscore."""
    stem = base.lstrip("_")
    if not stem or not stem.isidentifier() or keyword.iskeyword(stem):
        stem = f"loop_{stem}" if stem else "loop"
    n = 1
    while f"{stem}_{n}" in taken:
        n += 1
    name = f"{stem}_{n}"
    taken.add(name)
    return name


def scope_bound_names(sd: dace.SDFG) -> set[str]:
    """Names one SDFG binds: symbols, containers, constants, iterators, scope symbols and assignments."""
    names = set(sd.symbols.keys()) | set(sd.arrays.keys()) | set(sd.constants_prop.keys())
    names |= set(getattr(sd, "callback_mapping", {}).keys())
    for region in sd.all_control_flow_regions():
        if isinstance(region, LoopRegion) and region.loop_variable:
            names.add(region.loop_variable)
    for edge in sd.all_interstate_edges():
        names.update(edge.data.assignments.keys())
    for state in sd.states():
        for node in state.nodes():
            if isinstance(node, nodes.MapEntry):
                names.update(node.map.params)
                names.update(c for c in node.in_connectors if not c.startswith("IN_"))
            elif isinstance(node, nodes.ConsumeEntry):
                names.add(node.consume.pe_index)
                names.update(c for c in node.in_connectors if not c.startswith("IN_"))
            elif isinstance(node, nodes.Tasklet):
                names.update(node.in_connectors.keys())
                names.update(node.out_connectors.keys())
    return names


def tree_bound_names(sdfg: dace.SDFG) -> set[str]:
    """Every name bound in ``sdfg`` and its nested SDFGs, including mapped symbol names."""
    names: set[str] = set()
    for sd in sdfg.all_sdfgs_recursive():
        names |= scope_bound_names(sd)
        for state in sd.states():
            for node in state.nodes():
                if isinstance(node, nodes.NestedSDFG) and node.sdfg is not None:
                    names.update(node.symbol_mapping.keys())
                    for value in node.symbol_mapping.values():
                        names.update(str(s) for s in symbolic.free_symbols_and_functions(value))
    return names


def inside_loop_region(loop: LoopRegion, state: SDFGState) -> bool:
    """Whether ``state`` sits in ``loop``'s region tree, climbing out of nested SDFGs."""
    current = state
    while current is not None:
        if current is loop:
            return True
        if isinstance(current, SDFGState):
            current = current.parent_graph
        elif isinstance(current, dace.SDFG):
            current = current.parent if current.parent_nsdfg_node is not None else None
        else:
            if isinstance(current, LoopRegion) and current is loop:
                return True
            current = getattr(current, "parent_graph", None)
    return False


def sdfg_inside_loop(loop: LoopRegion, sd: dace.SDFG) -> bool:
    """Whether nested SDFG ``sd`` is in ``loop``'s body of its owning SDFG."""
    state = sd.parent
    return isinstance(state, SDFGState) and inside_loop_region(loop, state)


def symbol_aliases_loop(loop: LoopRegion, sd: dace.SDFG, name: str) -> bool:
    """Whether symbol ``name`` of nested SDFG ``sd`` is the identity-mapped alias of ``loop``'s iterator."""
    if sd is loop.sdfg or not sdfg_inside_loop(loop, sd):
        return False
    current = sd
    while current is not loop.sdfg:
        node = current.parent_nsdfg_node
        if node is None:
            return False
        if name not in node.symbol_mapping or str(node.symbol_mapping[name]) != name:
            return False
        current = current.parent_sdfg
        if current is None:
            return False
    return True


def scope_index(owner: dace.SDFG) -> tuple[set[str], dict[str, list[dace.SDFG]]]:
    """Names bound in ``owner`` and its nested SDFGs: non-symbol bindings and symbol-name sites."""
    non_symbol: set[str] = set()
    symbol_sites: dict[str, list[dace.SDFG]] = {}
    for sd in owner.all_sdfgs_recursive():
        non_symbol.update(sd.arrays.keys())
        non_symbol.update(sd.constants_prop.keys())
        non_symbol.update(getattr(sd, "callback_mapping", {}).keys())
        for name in sd.symbols.keys():
            symbol_sites.setdefault(name, []).append(sd)
        for edge in sd.all_interstate_edges():
            if (
                isinstance(edge.src, LoopRegion)
                and isinstance(edge.dst, SDFGState)
                and edge.dst.label.startswith(POST_VALUE_STATE_PREFIX)
            ):
                continue
            non_symbol.update(edge.data.assignments.keys())
        for state in sd.states():
            for node in state.nodes():
                if isinstance(node, nodes.MapEntry):
                    non_symbol.update(node.map.params)
                    non_symbol.update(c for c in node.in_connectors if not c.startswith("IN_"))
                elif isinstance(node, nodes.ConsumeEntry):
                    non_symbol.add(node.consume.pe_index)
                    non_symbol.update(c for c in node.in_connectors if not c.startswith("IN_"))
                elif isinstance(node, nodes.Tasklet):
                    non_symbol.update(node.in_connectors.keys())
                    non_symbol.update(node.out_connectors.keys())
                elif isinstance(node, nodes.NestedSDFG) and node.sdfg is not None:
                    for key in node.symbol_mapping:
                        if key not in node.sdfg.symbols:
                            symbol_sites.setdefault(key, []).append(node.sdfg)
    return non_symbol, symbol_sites


def loop_name_conflicts(
    loop: LoopRegion, old: str, counts: Counter, non_symbol: set[str], symbol_sites: dict[str, list[dace.SDFG]]
) -> bool:
    """Whether ``old`` is not unique for ``loop`` in its SDFG, its nested SDFGs and among all loops, or cannot name a
    variable of the generated code: a C or Python keyword or library name, or a name the code generator declares."""
    if (
        old in dtypes.C_RESERVED_NAMES
        or old in dtypes.PYTHON_RESERVED_NAMES
        or old == "__state"
        or old.startswith("__dace")
    ):
        return True
    if counts[old] > 1 or old in non_symbol:
        return True
    return any(not symbol_aliases_loop(loop, sd, old) for sd in symbol_sites.get(old, ()))


def rename_shadowing_maps(loop: LoopRegion, old: str, taken: set[str]) -> None:
    """Give every map in ``loop`` whose parameter shadows the iterator ``old`` a name of its own, so that renaming the
    iterator does not take the parameter along."""
    for state in loop.states():
        for entry in [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and old in n.map.params]:
            state.scope_subgraph(entry).replace_dict({old: fresh_loop_name(old, taken)})


#: Marks a subscripted container while the iterator of the same name is renamed.
CONTAINER_MARK = "__container_"


def subscripted(tree: ast.AST) -> list[ast.Name]:
    """The names of ``tree`` that are subscripted: each means a container."""
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)]


def mark_containers(code: str, containers: set[str]) -> str:
    """``code`` with every subscripted name of ``containers`` marked, so a rename passes it by."""
    tree = ast.parse(code)
    hits = [name for name in subscripted(tree) if name.id in containers]
    if not hits:
        return code
    for name in hits:
        name.id = CONTAINER_MARK + name.id
    return ast.unparse(tree)


def reads_bare(code: str, name: str) -> bool:
    """Whether ``code`` reads ``name`` without a subscript."""
    tree = ast.parse(code)
    values = {id(n) for n in subscripted(tree)}
    return any(isinstance(n, ast.Name) and n.id == name and id(n) not in values for n in ast.walk(tree))


def flow_code(region: ControlFlowRegion) -> Iterator[tuple[ControlFlowBlock, str]]:
    """Every piece of control-flow code in ``region``'s tree, with the block it runs in."""
    for edge in region.all_interstate_edges():
        for code in [*edge.data.assignments.values(), edge.data.condition.as_string]:
            yield edge.dst, code
    for block in [region, *region.all_control_flow_blocks()]:
        if isinstance(block, ConditionalBlock):
            for condition, _ in block.branches:
                if condition is not None:
                    yield block, condition.as_string
        elif isinstance(block, LoopRegion):
            for statement in (block.loop_condition, block.init_statement, block.update_statement):
                if statement is not None:
                    yield block, statement.as_string


def rewrite_flow_code(region: ControlFlowRegion, rewrite: Callable[[str], str]) -> None:
    """Replace every piece of :func:`flow_code` of ``region``'s tree by ``rewrite`` of it."""

    def rewritten(block: CodeBlock) -> CodeBlock:
        code = rewrite(block.as_string)
        return block if code == block.as_string else CodeBlock(code, block.language)

    for edge in region.all_interstate_edges():
        edge.data.assignments = {key: rewrite(value) for key, value in edge.data.assignments.items()}
        edge.data.condition = rewritten(edge.data.condition)
    for block in [region, *region.all_control_flow_blocks()]:
        if isinstance(block, ConditionalBlock):
            for index, (condition, branch) in enumerate(block.branches):
                if condition is not None:
                    block.branches[index] = (rewritten(condition), branch)
        elif isinstance(block, LoopRegion):
            for attribute in ("loop_condition", "init_statement", "update_statement"):
                statement = getattr(block, attribute)
                if statement is not None:
                    setattr(block, attribute, rewritten(statement))


def shares_a_container_ambiguously(loop: LoopRegion, name: str) -> bool:
    """Whether renaming ``loop``'s iterator ``name`` would have to guess: a container of that name is read without a
    subscript, where a scalar may mean either, or after the loop, where no symbol of that name can take its exit
    value."""
    desc = loop.sdfg.arrays.get(name)
    if desc is None:
        return False
    inside = {loop, *loop.all_control_flow_blocks()}
    return any(
        block is not loop and (isinstance(desc, data.Scalar) or block not in inside) and reads_bare(code, name)
        for block, code in flow_code(loop.sdfg)
    )


def rename_iterator(cfg: ControlFlowRegion, old: str, new: str) -> None:
    """Rename ``old`` to ``new`` in ``cfg``, the descriptors its states access and the nested SDFGs importing it."""
    rename_iterators(cfg, {old: new})


def rename_iterators(cfg: ControlFlowRegion, repl: dict[str, str]) -> None:
    """:func:`rename_iterator` for several names at once: one walk of ``cfg`` instead of one per name. The names must
    be distinct iterators of ``cfg``'s tree (no loop rebinding another's name), as after :class:`UniqueLoopIterators`.
    """
    # A container may share an iterator's name; ``replace_dict`` renames both, and only the iterator changes
    containers = set() if isinstance(cfg, dace.SDFG) else repl.keys() & cfg.sdfg.arrays.keys()
    uses = [
        (use, use.data)
        for state in (cfg.states() if containers else ())
        for use in [*state.data_nodes(), *(edge.data for edge in state.edges())]
        if use.data in containers
    ]
    if containers:
        rewrite_flow_code(cfg, lambda code: mark_containers(code, containers))
    cfg.replace_meta_accesses(repl)
    cfg.replace_dict(repl)
    for use, name in uses:
        use.data = name
    if containers:
        rewrite_flow_code(cfg, lambda code: code.replace(CONTAINER_MARK, ""))
    if not isinstance(cfg, dace.SDFG):  # ``SDFG.replace_dict`` renames its own descriptors and the repository's facts
        accessed = {n.data for state in cfg.states() for n in state.data_nodes()}
        for name in accessed:
            desc = cfg.sdfg.arrays[name]
            if not repl.keys().isdisjoint(str(s) for s in desc.free_symbols):
                replace_properties_dict(desc, repl)
    for state in cfg.states():
        for node in state.nodes():
            if not isinstance(node, nodes.NestedSDFG):
                continue
            # ``replace_dict`` renamed the mapped value. A nested SDFG that does not import the iterator under its own
            # name owns any ``old`` it declares (its own loop's iterator), so it is left alone.
            imported = {old: new for old, new in repl.items() if str(node.symbol_mapping.get(old)) == new}
            for old, new in imported.items():
                node.symbol_mapping[new] = node.symbol_mapping.pop(old)
            inner = {old: new for old, new in imported.items() if old in node.sdfg.symbols}
            if inner:
                rename_iterators(node.sdfg, inner)


def freshen_copied_loops(sdfg: dace.SDFG, copies: list[LoopRegion]) -> bool:
    """Give each of ``copies`` (copies of one loop whose original keeps its names) and every loop nested in them a
    fresh readable name, so :class:`UniqueLoopIterators` finds nothing to rename after the pass that copied them.

    Refused (``False``, nothing renamed) when an iterator is read outside its own loop within the loop: that read
    needs the exit value :class:`UniqueLoopIterators` assigns, so the copies are left for it. The copies differ only in
    their range, so the first answers for all.
    """
    if not copies:
        return True
    head = copies[0]
    read = head.free_symbols
    if any(
        r.loop_variable in read
        for r in head.all_control_flow_regions()
        if r is not head and isinstance(r, LoopRegion) and r.loop_variable
    ):
        return False
    if any(
        shares_a_container_ambiguously(r, r.loop_variable)
        for c in copies
        for r in c.all_control_flow_regions()
        if isinstance(r, LoopRegion) and r.loop_variable
    ):
        return False
    taken = tree_bound_names(sdfg)
    for copy in copies:
        loops = [r for r in copy.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable]
        for loop in reversed(loops):
            old = loop.loop_variable
            rename_iterator(loop, old, fresh_loop_name(old, taken))
    return True


def exit_value(loop: LoopRegion, resolver: SymbolResolver | None = None) -> symbolic.SymbolicType | None:
    """
    The iterator value after a counted loop: one step past the last value it takes, ``init`` if it runs no iteration.
    ``None`` if the header does not tell, as with a bound that is no integer or a loop a ``break`` may leave.
    """
    if any(isinstance(jump, BreakBlock) for jump in loop_analysis.loop_jumps(loop)):
        return None
    end = loop_analysis.get_loop_end(loop)
    if end is None:
        return None
    step = loop_analysis.get_loop_stride(loop)
    init = loop_analysis.get_init_assignment(loop)
    resolver = SymbolResolver() if resolver is None else resolver
    if (
        loop_analysis.iterator_range(loop, resolver.symbols_at_block(loop), resolver.facts_at(loop.parent_graph))
        is None
    ):
        return None
    if step is None:
        return end
    if init is None:
        return end + step
    return init + executed_trip_count(loop) * step


def symbol_readers(sdfg: dace.SDFG, names: set[str]) -> dict[str, set[ControlFlowBlock]]:
    """The blocks of the SDFG tree that read each of ``names``; an interstate edge reads in its destination."""
    readers: dict[str, set[ControlFlowBlock]] = {}
    for cfr in sdfg.all_control_flow_regions(recursive=True):
        for block in cfr.nodes():
            for name in block.free_symbols & names:
                readers.setdefault(name, set()).add(block)
        for edge in cfr.edges():
            for name in edge.data.read_symbols() & names:
                readers.setdefault(name, set()).add(edge.dst)
    return readers


def has_post_value(loop: LoopRegion, old: str, value: str) -> bool:
    """Whether the state right after ``loop`` already assigns ``old`` its exit value."""
    for edge in loop.parent_graph.out_edges(loop):
        sink = edge.dst
        if isinstance(sink, SDFGState) and sink.label.startswith(POST_VALUE_STATE_PREFIX):
            if old in edge.data.assignments and str(edge.data.assignments[old]) == value:
                return True
    return False


@dace.properties.make_properties
class UniqueLoopIterators(ppl.Pass):  # type: ignore[type-var]  # typed for instances, applied to classes
    """Keep a loop iterator's source name when it is unique, else rename it to a readable suffixed name.

    A container may share an iterator's name. A subscripted use means the container and keeps its name; the iterator
    keeps its own name where renaming would have to guess (:func:`shares_a_container_ambiguously`), and so does a
    loop read after it whose exit value the header does not tell (:func:`exit_value`).

    A source name is unique when no other loop, map parameter, symbol, container, constant, assignment or mapped
    symbol in its SDFG or nested SDFGs uses a distinct binding of that name. A C or Python keyword or library name and
    the names the code generator declares (``__state``,
    ``__dace*``) are suffixed too. Suffixed names count from 1 and never start
    with an underscore.

    Where a block after a loop reads the original iterator name, that name is assigned the iterator's exit value. We
    follow the DO rule: the exit value is one step past the last iteration, so after ``range(10)`` it is ``10``.
    """

    only: list[LoopRegion] | None = None

    def __init__(self, only: list[LoopRegion] | None = None) -> None:
        """:param only: Give names to these loops and the loops inside them; the other loops keep theirs."""
        super().__init__()
        self.only = only

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.AccessNodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def binds(self, block: ControlFlowBlock, name: str) -> bool:
        """Whether a loop around ``block`` has ``name`` as its own (original) iterator."""
        region = block.parent_graph
        while isinstance(region, ControlFlowRegion) and not isinstance(region, dace.SDFG):
            if isinstance(region, LoopRegion) and self.original.get(region, region.loop_variable) == name:
                return True
            region = region.parent_graph
        return False

    def read_in(self, sdfg: dace.SDFG, name: str) -> bool:
        """Whether a block of ``sdfg`` still reads ``name`` once every loop binding it has been renamed."""
        return any(block.sdfg is sdfg and not self.binds(block, name) for block in self.readers.get(name, ()))

    def read_after(self, loop: LoopRegion, name: str) -> bool:
        """Whether a block outside ``loop`` that may run after it reads ``name``."""
        inside: set[ControlFlowBlock] = {loop}
        for cfr in loop.all_control_flow_regions(recursive=True):
            inside.add(cfr)
            inside.update(cfr.nodes())
        outside = [block for block in self.readers.get(name, ()) if block not in inside and not self.binds(block, name)]
        if not outside:
            return False
        if self.reach is None:
            # Only on demand: the analysis resets the CFG list of the whole tree
            self.reach = ControlFlowBlockReachability().apply_pass(self.top, {})
        after = self.reach.get(loop.parent_graph.cfg_id, {}).get(loop)
        if not after:
            return False
        return any(block in after for block in outside)

    def apply_pass(self, sdfg: dace.SDFG, _) -> set[str] | None:
        """:returns: The new iterator names, or ``None`` if every iterator was unique already."""
        self.top = sdfg
        loops = [
            region
            for sd in sdfg.all_sdfgs_recursive()
            for region in sd.all_control_flow_regions()
            if isinstance(region, LoopRegion) and region.loop_variable
        ]
        if not loops:
            return None
        self.original = {loop: loop.loop_variable for loop in loops}
        self.readers = symbol_readers(sdfg, set(self.original.values()))
        self.reach = None
        counts = Counter(self.original.values())
        taken = tree_bound_names(sdfg)
        indexes: dict[int, tuple[set[str], dict[str, list[dace.SDFG]]]] = {}
        plan: list[tuple[LoopRegion, str, str]] = []
        renamed: set[str] = set()
        named = loops
        if self.only is not None:
            inside = {
                region
                for loop in self.only
                for region in (loop, *loop.all_control_flow_regions(recursive=True))
                if isinstance(region, LoopRegion)
            }
            named = [loop for loop in loops if loop in inside]
        # Planning edits nothing, so one resolver and one memo of the facts serve every loop of it
        resolver = SymbolResolver()
        with memoize_facts(sdfg):
            for loop in named:
                old = self.original[loop]
                owner = loop.sdfg
                if id(owner) not in indexes:
                    indexes[id(owner)] = scope_index(owner)
                non_symbol, symbol_sites = indexes[id(owner)]
                conflict = loop_name_conflicts(loop, old, counts, non_symbol, symbol_sites)
                conflict = conflict and not shares_a_container_ambiguously(loop, old)
                # A value the header does not tell is in the counter alone, and no other name can be read behind its
                # loop. Asked in this order: the value needs the SDFG's facts, few names are read behind their loop
                if conflict and old not in owner.arrays and self.read_after(loop, old):
                    conflict = exit_value(loop, resolver) is not None
                new = fresh_loop_name(old, taken) if conflict else old
                plan.append((loop, old, new))
                if new != old:
                    renamed.add(new)
        for loop, old, new in reversed(plan):
            if new != old:
                rename_shadowing_maps(loop, old, taken)
                rename_iterator(loop, old, new)
        done = bool(renamed)
        # The renames above changed the graph, so a new resolver. Every value is read before the first state is added
        resolver = SymbolResolver()
        with memoize_facts(sdfg):
            values = []
            for loop, old, new in plan:
                # A subscripted read of a container of that name is no read of the iterator
                clash = old in loop.sdfg.arrays
                value = None
                if not clash and self.read_after(loop, old):
                    value = exit_value(loop, resolver)
                values.append(
                    f"({symbolic.symstr(value, arrayexprs=frozenset(sdfg.arrays))})" if value is not None else None
                )
        for (loop, old, new), value in zip(plan, values):
            if value is not None:
                if not has_post_value(loop, old, value):
                    loop.parent_graph.add_state_after(
                        loop,
                        f"{POST_VALUE_STATE_PREFIX}_{new}",
                        assignments={old: value},
                    )
                    done = True
            elif old in loop.sdfg.symbols and not self.read_in(loop.sdfg, old):
                # Nothing reads the old name any more; its declaration would leak as a free symbol of the SDFG.
                loop.sdfg.remove_symbol(old)
                done = True
        return renamed if done else None
