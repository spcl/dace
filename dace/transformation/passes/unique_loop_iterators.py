# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``UniqueLoopIterators``: give every ``LoopRegion`` iterator a name no other loop uses.

Loops from independent sources can share an iterator name; merged into one SDFG, the shared name aliases them. A loop
whose source name is unique in its SDFG and nested SDFGs (including mapped symbols) keeps that name; any other
iterator gets a readable ``<name>_<N>``. Each renamed iterator is updated in the loop, the descriptors it sizes and
the symbol mappings of nested SDFGs. When a block after the loop reads the original name, that name is assigned the
iterator's exit value.
"""

import keyword
from collections import Counter

from ordered_set import OrderedSet

import dace
from dace import dtypes, nodes, properties, symbolic
from dace.sdfg.replace import (
    replace_in_codeblock,
    replace_memlet_symbols,
    replace_properties_dict,
    symbolic_replacements,
)
from dace.sdfg.sdfg import memoize_facts
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import ControlFlowBlockReachability, loop_analysis
from dace.transformation.passes.iteration_domain import executed_trip_count
from dace.transformation.transformation import explicit_cf_compatible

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
    variable of the generated code: a C or Python keyword or library name, or a name in the ``__`` space."""
    if old in dtypes.C_RESERVED_NAMES or old in dtypes.PYTHON_RESERVED_NAMES or old.startswith("__"):
        return True
    if counts[old] > 1 or old in non_symbol:
        return True
    return any(not symbol_aliases_loop(loop, sd, old) for sd in symbol_sites.get(old, ()))


def rename_iterator(cfg: ControlFlowRegion, old: str, new: str) -> None:
    """Rename ``old`` to ``new`` in ``cfg``, the descriptors its states access and the nested SDFGs importing it."""
    rename_iterators(cfg, {old: new})


def scope_entry_bindings(entry: nodes.EntryNode) -> set[str]:
    """The names a map or consume entry binds in its scope."""
    if isinstance(entry, nodes.MapEntry):
        return {*entry.map.params, *(c for c in entry.in_connectors if not c.startswith("IN_"))}
    if isinstance(entry, nodes.ConsumeEntry):
        return {entry.consume.pe_index, *(c for c in entry.in_connectors if not c.startswith("IN_"))}
    return set()


def replace_node_properties(node: nodes.Node, repl: dict[str, str], symrepl: dict, sdfg: dace.SDFG) -> None:
    """Replace symbolic uses in ``node`` without renaming a data container or a scope parameter it binds."""
    if not repl or isinstance(node, nodes.AccessNode):
        return
    saved_data = [
        (propclass.attr_name, propval)
        for propclass, propval in node.properties()
        if isinstance(propclass, properties.DataProperty)
    ]
    params = list(node.map.params) if isinstance(node, (nodes.MapEntry, nodes.MapExit)) else None
    replace_properties_dict(node, repl, symrepl, sdfg)
    for attr, val in saved_data:
        setattr(node, attr, val)
    if params is not None and list(node.map.params) != params:
        node.map.params = params


def replace_state(state: SDFGState, repl: dict[str, str], symrepl: dict, sdfg: dace.SDFG, shadowed: set[str]) -> None:
    """Replace symbolic uses in one state, skipping scopes that bind a replaced name themselves."""
    scope = state.scope_dict()
    hidden_by_node: dict[nodes.Node, set[str]] = {}

    def hidden(node: nodes.Node) -> set[str]:
        if node not in hidden_by_node:
            names = set(shadowed)
            parent = scope.get(node)
            while parent is not None:
                names.update(scope_entry_bindings(parent))
                parent = scope.get(parent)
            hidden_by_node[node] = names
        return hidden_by_node[node]

    for node in state.nodes():
        names = hidden(node)
        active = {old: new for old, new in repl.items() if old not in names}
        if active:
            active_sym = {key: value for key, value in symrepl.items() if str(key) not in names}
            replace_node_properties(node, active, active_sym, sdfg)
    for edge in state.edges():
        names = hidden(edge.src) | hidden(edge.dst)
        active = {old: new for old, new in repl.items() if old not in names}
        if active:
            active_sym = {key: value for key, value in symrepl.items() if str(key) not in names}
            replace_memlet_symbols(edge.data, active, active_sym)


def replace_region(
    region: ControlFlowRegion,
    repl: dict[str, str],
    symrepl: dict,
    sdfg: dace.SDFG,
    target: LoopRegion | None,
    shadowed: set[str],
) -> None:
    """Replace symbolic uses in ``region`` and below; the target loop's iterator is the binding being renamed."""
    active = {old: new for old, new in repl.items() if old not in shadowed}
    active_sym = {key: value for key, value in symrepl.items() if str(key) not in shadowed}
    if isinstance(region, LoopRegion):
        if region is target:
            if region.loop_variable in repl:
                region.loop_variable = str(repl[region.loop_variable])
            if active:
                replace_properties_dict(region, active, active_sym, sdfg)
        else:
            shadowed = shadowed | ({region.loop_variable} if region.loop_variable else set())
            active = {old: new for old, new in repl.items() if old not in shadowed}
            active_sym = {key: value for key, value in symrepl.items() if str(key) not in shadowed}
            if active:
                replace_properties_dict(region, active, active_sym, sdfg)
    elif isinstance(region, ConditionalBlock):
        for condition, _ in region.branches:
            if condition is not None and active:
                replace_in_codeblock(condition, active)
    for edge in region.edges():
        if active:
            edge.data.replace_dict(active, replace_keys=True)
    for block in region.nodes():
        if isinstance(block, SDFGState):
            replace_state(block, repl, symrepl, sdfg, shadowed)
        elif isinstance(block, ControlFlowRegion):
            replace_region(block, repl, symrepl, sdfg, target, shadowed)


def rename_iterators(cfg: ControlFlowRegion, repl: dict[str, str]) -> None:
    """:func:`rename_iterator` for several names at once: one walk of ``cfg`` instead of one per name. The names must
    be distinct iterators of ``cfg``'s tree (no loop rebinding another's name), as after :class:`UniqueLoopIterators`.
    """
    if not repl:
        return
    owner = cfg if isinstance(cfg, dace.SDFG) else cfg.sdfg
    symrepl = symbolic_replacements(repl, owner.symbols)
    target = cfg if isinstance(cfg, LoopRegion) else None
    if isinstance(cfg, dace.SDFG):
        renames = {old: new for old, new in repl.items() if old in cfg.symbols}
        if renames:
            sym_by_name = {str(key): value for key, value in symrepl.items()}
            cfg.symbol_repo.replace(renames, {old: sym_by_name[old] for old in renames}, set(cfg.arrays.keys()))
        for desc in cfg.arrays.values():
            if not repl.keys().isdisjoint(str(s) for s in desc.free_symbols):
                replace_properties_dict(desc, repl, symrepl)
    replace_region(cfg, repl, symrepl, owner, target, set())
    # A premise a region inside records (a checked arm's) may name an enclosing iterator
    scopes = owner.premise_repo.scopes
    mapping = {old: symbolic.pystr_to_symbolic(new) for old, new in repl.items()}
    for region in cfg.all_control_flow_regions():
        if not isinstance(region, (LoopRegion, ControlFlowRegion)):
            continue
        premises = scopes.get(region)
        if premises:
            scopes[region] = {name: OrderedSet(f.replaced(mapping) for f in facts) for name, facts in premises.items()}
    if not isinstance(cfg, dace.SDFG):
        accessed = {n.data for state in cfg.states() for n in state.data_nodes()}
        for name in accessed:
            desc = cfg.sdfg.arrays[name]
            if not repl.keys().isdisjoint(str(s) for s in desc.free_symbols):
                replace_properties_dict(desc, repl, symrepl)
    cfg.forget_bound_names()
    for state in cfg.states():
        for node in state.nodes():
            if not isinstance(node, nodes.NestedSDFG):
                continue
            # The walk renamed the mapped value. A nested SDFG that does not import the iterator under its own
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
    taken = tree_bound_names(sdfg)
    for copy in copies:
        loops = [r for r in copy.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable]
        for loop in reversed(loops):
            old = loop.loop_variable
            rename_iterator(loop, old, fresh_loop_name(old, taken))
    return True


def exit_value(loop: LoopRegion) -> symbolic.SymbolicType | None:
    """The iterator value after a counted loop: one step past the last value it takes, ``init`` if it runs no iteration."""
    end = loop_analysis.get_loop_end(loop)
    if end is None:
        return None
    step = loop_analysis.get_loop_stride(loop)
    init = loop_analysis.get_init_assignment(loop)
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
@explicit_cf_compatible
class UniqueLoopIterators(ppl.Pass):  # type: ignore[type-var]  # typed for instances, applied to classes
    """Keep a loop iterator's source name when it is unique, else rename it to a readable suffixed name.

    A source name is unique when no other loop, map parameter, symbol, container, constant, assignment or mapped
    symbol in its SDFG or nested SDFGs uses a distinct binding of that name. A C or Python keyword or library name and
    a ``__`` name are suffixed too: the generated code cannot declare them. Suffixed names count from 1 and never start
    with an underscore. A rename touches the iterator alone, never a container, connector or scope parameter that
    shares its spelling.

    Where a block after a loop reads the original iterator name, that name is assigned the iterator's exit value. We
    follow the DO rule: the exit value is one step past the last iteration, so after ``range(10)`` it is ``10``.
    """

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
        for loop in loops:
            old = self.original[loop]
            owner = loop.sdfg
            if id(owner) not in indexes:
                indexes[id(owner)] = scope_index(owner)
            non_symbol, symbol_sites = indexes[id(owner)]
            conflict = loop_name_conflicts(loop, old, counts, non_symbol, symbol_sites)
            new = fresh_loop_name(old, taken) if conflict else old
            plan.append((loop, old, new))
            if new != old:
                renamed.add(new)
        for loop, old, new in reversed(plan):
            if new != old:
                rename_iterator(loop, old, new)
        done = bool(renamed)
        with memoize_facts(sdfg):
            values = []
            for loop, old, _ in plan:
                value = exit_value(loop) if self.read_after(loop, old) else None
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
