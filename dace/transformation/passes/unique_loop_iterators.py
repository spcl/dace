# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``UniqueLoopIterators``: give every ``LoopRegion`` iterator a name no other loop uses.

Loops from independent sources can share an iterator name; merged into one SDFG, the shared name aliases them. Each
loop variable is renamed to ``_loop_it_<N>`` in the loop, the descriptors it sizes and the symbol mappings of nested
SDFGs. When a block after the loop reads the original name, that name is assigned the iterator's exit value.
"""

from ordered_set import OrderedSet

import dace
from dace import nodes, symbolic
from dace.sdfg.replace import replace_properties_dict
from dace.sdfg.sdfg import memoize_facts
from dace.sdfg.state import ControlFlowBlock, ControlFlowRegion, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import ControlFlowBlockReachability, loop_analysis
from dace.transformation.passes.iteration_domain import executed_trip_count
from dace.transformation.transformation import explicit_cf_compatible

#: Prefix of the renamed iterators.
LOOP_ITERATOR_PREFIX = "_loop_it_"
#: Prefix of a wavefront skew's diagonal iterator, which stays: it tells the skew the loop is its own.
SKEW_T_PREFIX = "_skew_t_"
#: Label prefix of the state assigning an iterator its exit value.
POST_VALUE_STATE_PREFIX = "loop_iter_post_value"


def iterator_id(name: str) -> int:
    """The ``<N>`` of ``_loop_it_<N>``, or -1 for any other name."""
    suffix = name[len(LOOP_ITERATOR_PREFIX) :]
    return int(suffix) if name.startswith(LOOP_ITERATOR_PREFIX) and suffix.isdigit() else -1


def is_settled(name: str) -> bool:
    """Whether a loop may keep the iterator ``name`` as long as no other loop shares it."""
    return iterator_id(name) >= 0 or name.startswith(SKEW_T_PREFIX)


def first_free_id(sdfg: dace.SDFG) -> int:
    """One past the largest ``<N>`` any loop iterator, map parameter or interstate assignment of the SDFG tree uses.

    Map parameters count because ``LoopToMap`` keeps a loop's iterator name as its map parameter, assignments because
    a removed loop's name lives on as its exit value, which a loop renamed onto it would overwrite each iteration.
    """
    used = [-1]
    for nested in sdfg.all_sdfgs_recursive():
        used += [iterator_id(sym) for edge in nested.all_interstate_edges() for sym in edge.data.assignments]
        used += [iterator_id(r.loop_variable) for r in nested.all_control_flow_regions() if isinstance(r, LoopRegion)]
        for state in nested.states():
            used += [iterator_id(p) for n in state.nodes() if isinstance(n, nodes.MapEntry) for p in n.map.params]
    return max(used) + 1


def rename_iterator(cfg: ControlFlowRegion, old: str, new: str) -> None:
    """Rename ``old`` to ``new`` in ``cfg``, the descriptors its states access and the nested SDFGs importing it."""
    rename_iterators(cfg, {old: new})


def rename_iterators(cfg: ControlFlowRegion, repl: dict[str, str]) -> None:
    """:func:`rename_iterator` for several names at once: one walk of ``cfg`` instead of one per name. The names must
    be distinct iterators of ``cfg``'s tree (no loop rebinding another's name), as after :class:`UniqueLoopIterators`.
    """
    cfg.replace_meta_accesses(repl)
    cfg.replace_dict(repl)
    if not isinstance(cfg, dace.SDFG):  # ``SDFG.replace_dict`` renames its own descriptors and the repository's facts
        # A premise a region inside records (a checked arm's) may name an enclosing iterator
        scopes = cfg.sdfg.premise_repo.scopes
        mapping = {old: symbolic.pystr_to_symbolic(new) for old, new in repl.items()}
        for region in cfg.all_control_flow_regions():
            if not isinstance(region, (LoopRegion, ControlFlowRegion)):
                continue
            premises = scopes.get(region)
            if premises:
                scopes[region] = {
                    name: OrderedSet(f.replaced(mapping) for f in facts) for name, facts in premises.items()
                }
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
    fresh ``_loop_it_<N>``, so :class:`UniqueLoopIterators` finds nothing to rename after the pass that copied them.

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
    next_id = first_free_id(sdfg)
    for copy in copies:
        loops = [r for r in copy.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable]
        repl = {loop.loop_variable: f"{LOOP_ITERATOR_PREFIX}{next_id + offset}" for offset, loop in enumerate(loops)}
        next_id += len(loops)
        rename_iterators(copy, repl)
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


def plans_a_rename(sdfg: dace.SDFG) -> bool:
    """Whether :meth:`UniqueLoopIterators.rename_loops` renames a loop of ``sdfg`` (not of its nested SDFGs): an
    iterator not named ``_loop_it_<N>`` yet, or one that two of its loops share."""
    iterators = [
        r.loop_variable for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable
    ]
    return len(set(iterators)) < len(iterators) or not all(map(is_settled, iterators))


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


@dace.properties.make_properties
@explicit_cf_compatible
class UniqueLoopIterators(ppl.Pass):  # type: ignore[type-var]  # typed for instances, applied to classes
    """Rename the iterator of every ``LoopRegion`` in the SDFG tree to a unique ``_loop_it_<N>``.

    ``<N>`` counts from past every ``_loop_it_<N>`` already in the tree, so the pass is idempotent and deterministic.

    Where a block after a loop reads the original iterator name, that name is assigned the iterator's exit value. We
    follow the DO rule: the exit value is one step past the last iteration, so after ``range(10)`` it is ``10``.
    """

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.AccessNodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: dace.SDFG, _) -> set[str] | None:
        """:returns: The new iterator names, or ``None`` if every iterator was unique already."""
        # Settled tree: no SDFG plans a rename, so skip the id scan and the reader index, two walks of the whole tree.
        if not any(plans_a_rename(sd) for sd in sdfg.all_sdfgs_recursive()):
            return None
        self.next_id = first_free_id(sdfg)
        self.top = sdfg
        self.readers: dict[str, set[ControlFlowBlock]] = {}
        self.reach: dict | None = None
        self.original: dict[LoopRegion, str] = {}
        names = {
            r.loop_variable
            for r in sdfg.all_control_flow_regions(recursive=True)
            if isinstance(r, LoopRegion) and r.loop_variable
        }
        if names:
            self.readers = symbol_readers(sdfg, names)
        return self.rename_loops(sdfg) or None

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

    def rename_loops(self, sdfg: dace.SDFG) -> set[str]:
        renamed: set[str] = set()
        iterators = [
            r.loop_variable for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable
        ]
        # Loop fission copies a loop with its already unique name, so a duplicate is renamed again.
        duplicated = {name for name in iterators if iterators.count(name) > 1}
        plan: list[tuple[LoopRegion, str, int]] = []
        for loop in sdfg.all_control_flow_regions():
            if not isinstance(loop, LoopRegion) or not loop.loop_variable:
                continue
            old = loop.loop_variable
            if is_settled(old) and old not in duplicated:
                continue
            plan.append((loop, old, self.next_id))
            self.original[loop] = old
            self.next_id += 1
        # Innermost first: a rename replaces ``old`` in the loop's whole subtree, so an inner loop that rebinds the
        # same name must already carry its own iterator when the enclosing loop is renamed.
        for loop, old, ident in reversed(plan):
            new = f"{LOOP_ITERATOR_PREFIX}{ident}"
            rename_iterator(loop, old, new)
            renamed.add(new)
        # After every rename, so no rename rewrites an exit-value assignment. All values before any state is added:
        # each added state invalidates the SDFG's facts, which every exit value reads (h_psi: 9.5% rebuilding them).
        with memoize_facts(sdfg):
            values = [exit_value(loop) if self.read_after(loop, old) else None for loop, old, ident in plan]
        # Add the exit-value state after each loop whose old iterator is read later
        for (loop, old, ident), value in zip(plan, values):
            if value is not None:
                loop.parent_graph.add_state_after(
                    loop,
                    f"{POST_VALUE_STATE_PREFIX}_{ident}",
                    assignments={old: f"({symbolic.symstr(value, arrayexprs=frozenset(sdfg.arrays))})"},
                )
            elif old in sdfg.symbols and not self.read_in(sdfg, old):
                # Nothing reads the old name any more; its declaration would leak as a free symbol of the SDFG.
                sdfg.remove_symbol(old)

        for state in sdfg.states():
            for node in state.nodes():
                if isinstance(node, nodes.NestedSDFG):
                    renamed |= self.rename_loops(node.sdfg)
        return renamed
