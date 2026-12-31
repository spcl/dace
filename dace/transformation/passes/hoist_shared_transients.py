# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Hoists the transients of nested SDFGs whose storage outlives a single call (Persistent, External and Global)."""

import copy
import warnings
from collections.abc import Mapping
from dataclasses import dataclass

from dace import SDFG, Memlet, data, dtypes, properties, symbolic
from dace.sdfg.replace import replace_properties_dict
from dace.sdfg.scope import scope_path
from dace.sdfg.utils import assigns_symbol
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation

#: Storage types whose allocation is private to a thread or a processing element. One root container passed by
#: pointer to every invocation would be shared among them, so such containers stay where they are.
_LOCAL_STORAGES = (
    dtypes.StorageType.Register,
    dtypes.StorageType.CPU_ThreadLocal,
    dtypes.StorageType.GPU_Shared,
    dtypes.StorageType.SVE_Register,
    dtypes.StorageType.Snitch_TCDM,
    dtypes.StorageType.Snitch_SSR,
)


def _is_fixed_symbol(sdfg: SDFG, name: str) -> bool:
    """
    Whether a symbol has the same value throughout a call of an SDFG, from its beginning. Only such symbols may be used
    in the size of a container that is allocated outside of the SDFG.

    This excludes symbols in ``sdfg.symbols`` that the SDFG assigns itself, even if they also have an initial value from
    the caller: with ``M = 2 * M`` on an interstate edge, a container of size ``M`` would be allocated with the wrong size.

    :param sdfg: The SDFG in which the symbol is used.
    :param name: The symbol name.
    :return: True for constants, and for symbols of the SDFG that are never assigned.
    """
    return name in sdfg.constants_prop or (name in sdfg.symbols and not assigns_symbol(sdfg, name))


def _substitute(desc: data.Data, values: Mapping[str, symbolic.SymbolicType]) -> None:
    """
    Substitutes symbols in the size and layout of a descriptor.

    :param desc: The descriptor (modified in place).
    :param values: Maps symbol names to their values.
    """
    names = {str(s) for s in desc.free_symbols}
    used = {name: value for name, value in values.items() if name in names}
    symbolic.safe_replace(used, lambda replacements: replace_properties_dict(desc, replacements))


def _descriptors_up_to(top: SDFG, sdfg: SDFG, name: str) -> list[data.Data] | None:
    """
    Computes the descriptor of a container at each SDFG level from its owner to the top-level SDFG, in the symbols of
    that level. The SDFGs are not modified.

    :param top: The top-level SDFG.
    :param sdfg: The nested SDFG that owns the container.
    :param name: The container name.
    :return: One new descriptor for each of ``sdfg``, its parent, ..., ``top`` (in that order), or None if the size
             depends on a symbol that is not fixed at one of the levels (see :func:`_is_fixed_symbol`), or that is
             defined by a scope around a nested SDFG node (e.g., a map parameter).
    """
    desc = copy.deepcopy(sdfg.arrays[name])
    result = [desc]
    while all(_is_fixed_symbol(sdfg, str(s)) for s in desc.free_symbols):
        if sdfg is top:
            return result
        # The descriptor of a connector may only use symbols of the symbol mapping, so constants become values
        _substitute(desc, sdfg.constants)
        desc = copy.deepcopy(desc)
        node, state, sdfg = sdfg.parent_nsdfg_node, sdfg.parent, sdfg.parent_sdfg
        _substitute(desc, node.symbol_mapping)
        result.append(desc)

        used_symbols = {str(s) for s in desc.free_symbols}
        scopes = state.scope_dict()
        if any(used_symbols & entry.new_symbols(sdfg, state, {}).keys() for entry in scope_path(scopes, scopes[node])):
            return None
    return None


def _connect_to_parent(sdfg: SDFG, name: str, outer_name: str, read: bool, written: bool) -> None:
    """
    Passes a whole container of the parent SDFG to a nested SDFG, through all scopes around the nested SDFG node.

    :param sdfg: The nested SDFG.
    :param name: The container name in the nested SDFG.
    :param outer_name: The container name in the parent SDFG.
    :param read: Whether to add an input connector.
    :param written: Whether to add an output connector.
    """
    state, node = sdfg.parent, sdfg.parent_nsdfg_node
    desc = sdfg.parent_sdfg.arrays[outer_name]
    scopes = state.scope_dict()
    entries = scope_path(scopes, scopes[node])
    if read:
        node.add_in_connector(name)
        path = [state.add_read(outer_name), *reversed(entries), node]
        state.add_memlet_path(*path, memlet=Memlet.from_array(outer_name, desc), dst_conn=name)
    if written:
        node.add_out_connector(name, force=True)
        path = [node, *(state.exit_node(entry) for entry in entries), state.add_write(outer_name)]
        state.add_memlet_path(*path, memlet=Memlet.from_array(outer_name, desc), src_conn=name)


@dataclass(unsafe_hash=True)
@properties.make_properties
@transformation.explicit_cf_compatible
class HoistSharedTransients(ppl.Pass):
    """
    Hoists every transient of a nested SDFG, at any depth, whose storage outlives a single call (lifetime
    ``Persistent``, ``External`` or ``Global``) to the top-level SDFG, so that afterwards nested SDFGs own only
    per-call transients (all other lifetimes).

    The code generator allocates such storage of a nested SDFG once per program (``Persistent``), once per run of the
    top-level SDFG (``Global``), or leaves it to the caller (``External``); in every case it is shared by all calls of
    the nested SDFG node (e.g., all iterations of an enclosing map). The pass preserves this: for each nested SDFG
    node and shared transient ``t`` of its SDFG, it adds one transient with the same descriptor and lifetime to
    the top-level SDFG, makes ``t`` a (``Automatic``-lifetime) non-transient of the nested SDFG, and threads the new
    container through every intermediate SDFG level as a non-transient argument. Each nested SDFG node on the way
    gets a connector with full-range memlets, routed through all enclosing scopes (every map iteration sees the whole
    container). The node gets an input connector if the nested SDFG reads ``t`` (or does not use it at all) and an
    output connector if it writes ``t``.

    Limitations: a container stays nested (with a warning) if its size depends on a symbol that is not defined, or that
    changes, during the whole run of some enclosing SDFG level (e.g., it is a map parameter or assigned on an interstate
    edge), or if its connector name is already taken on the nested SDFG node. Views and references (always
    ``Automatic``-lifetime), and containers in thread- or processing-element-local storage (registers, thread-local, GPU
    shared memory), are never hoisted. Neither are distributed descriptors (e.g., process grids), which do not have
    contents. The SDFG the pass is applied to is the top level: if it is itself nested, its own shared transients stay.
    """

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.AccessNodes | ppl.Modifies.NestedSDFGs | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Descriptors | ppl.Modifies.NestedSDFGs))

    def apply_pass(self, sdfg: SDFG, _) -> dict[tuple[int, str], str] | None:
        """
        Hoists the shared transients of all nested SDFGs to ``sdfg``.

        :param sdfg: The top-level SDFG.
        :param pipeline_results: If in the context of a ``Pipeline``, a dictionary that is populated with prior Pass
                                 results as ``{Pass subclass name: returned object from pass}``. If not run in a
                                 pipeline, an empty dictionary is expected.
        :return: A dictionary mapping ``(cfg_id of the nested SDFG, container name)`` to the name of the hoisted
                 container in ``sdfg``, or None if nothing was hoisted.
        """
        shared = [
            (owner, name)
            for owner, name, desc in sdfg.arrays_recursive()
            if owner is not sdfg and desc.transient and desc.lifetime.outlives_sdfg
        ]
        result: dict[tuple[int, str], str] = {}
        for owner, name in shared:
            hoisted = self._hoist(sdfg, owner, name)
            if hoisted is not None:
                result[(owner.cfg_id, name)] = hoisted
        return result or None

    def _hoist(self, top: SDFG, nsdfg: SDFG, name: str) -> str | None:
        """
        Hoists one shared transient of a nested SDFG to the top-level SDFG.

        :param top: The top-level SDFG.
        :param nsdfg: The nested SDFG that owns the container.
        :param name: The container name.
        :return: The name of the hoisted container in ``top``, or None if the container was left in place.
        """
        desc = nsdfg.arrays[name]
        if isinstance(desc, (data.View, data.Reference, data.DistributedDescriptor)) or desc.storage in _LOCAL_STORAGES:
            return None

        descriptors = None
        node = nsdfg.parent_nsdfg_node
        if not isinstance(desc, (data.Array, data.Scalar)) or isinstance(desc, data.ContainerArray):
            reason = f"containers of type {type(desc).__name__} are not supported"
        elif name in node.in_connectors or name in node.out_connectors:
            reason = f"nested SDFG node '{node.label}' already has a connector with this name"
        else:
            reason = "its size uses a symbol that is not defined for, or changes during, the whole program"
            descriptors = _descriptors_up_to(top, nsdfg, name)
        if descriptors is None:
            warnings.warn(f"HoistSharedTransients: '{name}' stays in nested SDFG '{nsdfg.name}': {reason}")
            return None

        # The container becomes an argument of all SDFGs but the top-level one
        for level_desc in descriptors:
            level_desc.transient = False
            level_desc.lifetime = dtypes.AllocationLifetime.Automatic
        descriptors[-1].transient = True
        descriptors[-1].lifetime = desc.lifetime

        # An unused container counts as read, so that it gets a connector
        read_set, write_set = nsdfg.read_and_write_sets()
        written = name in write_set
        read = name in read_set or not written

        nsdfg.arrays[name] = descriptors[0]
        base_name = f"{nsdfg.name}_{name}"
        for outer_desc in descriptors[1:]:
            outer_name = nsdfg.parent_sdfg.add_datadesc(base_name, outer_desc, find_new_name=True)
            _connect_to_parent(nsdfg, name, outer_name, read, written)
            nsdfg, name = nsdfg.parent_sdfg, outer_name
        return name
