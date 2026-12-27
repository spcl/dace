# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Promotion of transients whose allocation size is fixed for a whole program run to Persistent."""

from typing import Any

from dace import data as dt
from dace import dtypes, properties, symbolic
from dace.libraries.standard.helper import get_parent_maps
from dace.sdfg import nodes
from dace.sdfg.sdfg import SDFG
from dace.sdfg.state import LoopRegion
from dace.transformation import helpers as xfh
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation

#: Storages a Persistent allocation can live in; the rest (registers, pinned, thread-local, shared) are scoped.
PERSISTENT_STORAGES = (dtypes.StorageType.CPU_Heap, dtypes.StorageType.GPU_Global, dtypes.StorageType.Default)

#: Lifetimes this pass may replace. Any other ``Scope`` or ``Region`` level is the caller's explicit request, Global
#: belongs to the program, and External to the caller.
WIDENABLE_LIFETIMES = (
    dtypes.AllocationLifetime.Automatic,
    dtypes.AllocationLifetime.State,
    dtypes.AllocationLifetime.SDFG,
)


def persistent_size_symbols(sdfg: SDFG) -> set[str]:
    """The symbol names an ``__dace_init``-time allocation may size itself by.

    A Persistent descriptor is allocated once, in the init function, from the top-level SDFG's
    arguments -- so only the root's own free symbols and compile-time constants have a value there.
    A name that any control flow region or interstate edge in the tree also ASSIGNS is excluded even
    when it is free at the root: its value changes between executions of the allocation site, so the
    single init-time size would be stale (:func:`~dace.sdfg.sdfg.SDFG.free_symbols` keeps a symbol
    free when it is read before it is written, as in ``i = i + 1``).

    :param sdfg: The top-level SDFG.
    :return: Names that hold one value for the whole run.
    """
    allowed = {str(s) for s in sdfg.free_symbols} | set(sdfg.constants_prop.keys())
    return allowed - reassigned_symbols(sdfg)


def reassigned_symbols(sdfg: SDFG) -> set[str]:
    """The symbol names an interstate edge assigns or a loop iterates over, anywhere in ``sdfg``'s tree.

    Such a name may still be free in ``sdfg`` (read before written, ``n = n + 1``), so being free does not
    make it one value for the whole run. Tree-wide, since a nested assignment to an outer name is
    indistinguishable from a rebinding.

    :param sdfg: The SDFG whose tree to scan.
    :return: The names assigned somewhere in the tree.
    """
    reassigned: set[str] = set()
    for nested in sdfg.all_sdfgs_recursive():
        for edge in nested.all_interstate_edges():
            reassigned |= set(edge.data.assignments.keys())
        for cfg in nested.all_control_flow_regions(recursive=True):
            if isinstance(cfg, LoopRegion) and cfg.loop_variable:
                reassigned.add(str(cfg.loop_variable))
    return reassigned


def size_symbols_at_root(nsdfg: SDFG, names: set[str]) -> set[str] | None:
    """Rewrite ``names`` from ``nsdfg``'s symbol namespace into the root SDFG's.

    Each nested SDFG renames what it is handed through ``symbol_mapping``, so a nested descriptor's
    size symbols say nothing on their own -- the same name may be bound to an enclosing map parameter
    or loop variable one level up. Walking the mapping chain out to the root is what makes the
    free-symbol test mean "constant for the whole program" rather than "free in this nest".

    :param nsdfg: The SDFG owning ``names``.
    :param names: Symbol names in that SDFG's namespace.
    :return: The equivalent root-namespace names, or None if any name is not bound on the way out.
    """
    current, resolved = nsdfg, set(names)
    while current.parent_nsdfg_node is not None:
        if current.parent_sdfg is None:
            return None
        mapping = current.parent_nsdfg_node.symbol_mapping
        outer: set[str] = set()
        for name in resolved:
            if name in current.constants_prop:
                continue
            if name not in mapping:
                return None
            outer |= {str(s) for s in symbolic.pystr_to_symbolic(str(mapping[name])).free_symbols}
        resolved, current = outer, current.parent_sdfg
    return resolved


def is_unit(extent, cache: dict[Any, bool]) -> bool:
    """Whether ``extent`` is provably one. Cached: few distinct extents recur across all transients (cloudsc: 5516
    queries, 6 distinct), and each query can reach sympy's SAT solver."""
    if extent not in cache:
        cache[extent] = symbolic.equal(extent, 1) is True
    return cache[extent]


def size_is_program_wide(nsdfg: SDFG, desc: dt.Data, allowed: set[str]) -> bool:
    """Whether ``desc``'s allocation size holds one value for the whole program run.

    :param nsdfg: The SDFG owning ``desc``.
    :param desc: The descriptor to test.
    :param allowed: Root-namespace names from :func:`persistent_size_symbols`.
    """
    try:
        names = {str(s) for s in desc.total_size.free_symbols}
    except AttributeError:  # total_size is an integer, so the size is a compile-time constant
        return True
    if not names:
        return True
    at_root = size_symbols_at_root(nsdfg, names)
    return at_root is not None and not (at_root - allowed)


def only_sequential_maps_around(state, node) -> bool:
    """Whether every map enclosing ``node``, out through nested SDFGs, is ``Sequential``: no two iterations run at once."""
    return all(
        isinstance(entry, nodes.MapEntry) and entry.map.schedule == dtypes.ScheduleType.Sequential
        for entry, _ in get_parent_maps(state, node)
    )


@properties.make_properties
@transformation.explicit_cf_compatible
class MakeTransientsPersistent(ppl.Pass):
    """
    Promotes every transient array whose allocation size is fixed for the whole run to
    :attr:`~dace.dtypes.AllocationLifetime.Persistent`.

    Such an array is otherwise malloc'd and freed on every execution of the state or scope holding
    it -- once per iteration of any enclosing loop. Persistent allocation moves the malloc into
    ``__dace_init`` and the free into ``__dace_exit``, so it runs once.

    A descriptor qualifies when its size reads only symbols that are free at the top level and are
    never reassigned (:func:`persistent_size_symbols`, resolved out through every nested SDFG's
    ``symbol_mapping``). Views, references, streams and scalars are skipped -- they are not heap
    allocations to begin with -- as are registers, compile-time constants, and lifetimes that
    already outlive a Persistent one.

    With the GPU as ``device``, the pass also resets the nonatomic WCR edges of the top-level states, for a pipeline
    that does not prove them conflict-free.
    """

    CATEGORY: str = "Optimization Preparation"

    device = properties.EnumProperty(
        dtype=dtypes.DeviceType,
        default=dtypes.DeviceType.CPU,
        desc="The GPU also resets nonatomic WCR edges. Leave the default to keep them.",
    )
    toplevel_only = properties.Property(
        dtype=bool,
        default=True,
        desc="Only promote access nodes that appear outside every map/consume scope. A descriptor "
        "used inside a scope is allocated per scope entry, which persistent allocation would "
        "serialize across the threads that share the state struct.",
    )

    def __init__(self, device: dtypes.DeviceType = dtypes.DeviceType.CPU, toplevel_only: bool = True):
        self.device = device
        self.toplevel_only = toplevel_only

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> dict[int, set[str]] | None:
        """
        :param sdfg: The SDFG to modify in-place.
        :return: cfg_id -> names promoted in it, or None if nothing was promoted or reset.
        """
        # The result is keyed by ``cfg_id``: a stale list can number a nested SDFG like its parent, and its empty entry
        # then overwrote the parent's promotions, which every caller reads back (finalize's register demotion missed them).
        sdfg.reset_cfg_list()
        allowed = persistent_size_symbols(sdfg)
        unit_extents: dict[Any, bool] = {}
        result: dict[int, set[str]] = {}
        for nsdfg in sdfg.all_sdfgs_recursive():
            promoted = self._promote_in(nsdfg, allowed, unit_extents)
            for name in promoted:
                nsdfg.arrays[name].lifetime = dtypes.AllocationLifetime.Persistent
            result[nsdfg.cfg_id] = promoted
        nonatomic = []
        if self.device == dtypes.DeviceType.GPU:
            nonatomic = [e for state in sdfg.states() for e in state.edges() if e.data.wcr_nonatomic]
        for edge in nonatomic:
            edge.data.wcr_nonatomic = False
        return result if nonatomic or any(result.values()) else None

    def _promote_in(self, nsdfg: SDFG, allowed: set[str], unit_extents: dict[Any, bool]) -> set[str]:
        """The names in ``nsdfg`` that every one of their access nodes allows promoting."""
        persistent: set[str] = set()
        refused: set[str] = set()
        # Device arrays accessed inside a parallel map, and those also accessed outside every map
        in_kernel: set[str] = set()
        unscoped: set[str] = set()
        for state in nsdfg.states():
            for dnode in state.data_nodes():
                if dnode.data in refused:
                    continue
                desc = dnode.desc(nsdfg)
                # A struct member follows its container.
                if (
                    dnode.root_data != dnode.data
                    and nsdfg.arrays[dnode.root_data].lifetime != dtypes.AllocationLifetime.Persistent
                ):
                    continue
                # A single host element gains nothing from the state struct, and a persistent scalar has no
                # state-struct form in the code generator. A single device element is a device allocation per
                # execution otherwise; one zeroed on allocation keeps it, the zeroing being per execution.
                if (
                    dnode.data in nsdfg.constants_prop
                    or not desc.transient
                    or type(desc) is not dt.Array
                    or desc.storage not in PERSISTENT_STORAGES
                    or desc.lifetime not in WIDENABLE_LIFETIMES
                    or (
                        all(is_unit(extent, unit_extents) for extent in desc.shape)
                        and (desc.storage != dtypes.StorageType.GPU_Global or dnode.setzero)
                    )
                ):
                    refused.add(dnode.data)
                    continue
                if not size_is_program_wide(nsdfg, desc, allowed):
                    refused.add(dnode.data)
                    continue
                if xfh.get_parent_map(state, dnode) is not None:
                    # Default storage inside a map resolves to a per-thread register or stack array. Under Sequential
                    # maps alone one buffer serves every iteration in turn, whatever its lifetime.
                    if desc.storage == dtypes.StorageType.Default or not (
                        only_sequential_maps_around(state, dnode)
                        or not (self.toplevel_only or desc.lifetime.is_automatic)
                    ):
                        if desc.storage != dtypes.StorageType.GPU_Global:
                            refused.add(dnode.data)
                            continue
                        in_kernel.add(dnode.data)
                else:
                    unscoped.add(dnode.data)
                persistent.add(dnode.data)
        # The host allocates a device array an access outside every map shares, once per execution of the SDFG, and
        # the kernels share that buffer; one only kernels access may be a buffer per thread.
        return persistent - refused - (in_kernel - unscoped)
