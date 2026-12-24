# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Specialize an SDFG for every combination of finite configuration domains and dispatch to the variants.

A configuration variable (a namelist flag, a mode switch) takes few values in a deployment. Baking each
combination into its own SDFG lets constant propagation prune every branch the combination never takes; the
returned root SDFG keeps the original signature and calls the matching variant, stored as an external SDFG file.
"""

import copy
import itertools
import os
import re
from collections.abc import Sequence
from typing import Any

from dace import SDFG, data, nodes, properties, symbolic
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, SDFGState
from dace.sdfg.utils import nested_bindings, specialize_scalars, specialize_symbols
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.dead_state_elimination import DeadStateElimination
from dace.transformation.passes.length_one_array_scalar_conversion import ConvertLengthOneArraysToScalars

Value = int | float


def staged_copies(sdfg: SDFG, names: dict[str, Value]) -> dict[str, Value]:
    """Single-element transients of ``sdfg`` whose only writes copy one of ``names``, with that name's value.

    A frontend stages a length-1 argument into a scalar it reads instead; the copy carries the configuration value.
    """
    copied: dict[str, Value] = {}
    other_writes: set[str] = set()
    for state in sdfg.states():
        for node in state.data_nodes():
            for edge in state.in_edges(node):
                src = edge.src
                plain = isinstance(src, nodes.AccessNode) and src.data in names and edge.data.wcr is None
                if not plain or copied.setdefault(node.data, names[src.data]) != names[src.data]:
                    other_writes.add(node.data)
    return {
        name: val
        for name, val in copied.items()
        if name not in other_writes and sdfg.arrays[name].transient and sdfg.arrays[name].total_size == 1
    }


def check_specializable(sdfg: SDFG, values: dict[str, Value]) -> None:
    """Raise what :func:`specialize_config` would raise for ``values``, leaving ``sdfg`` untouched.

    :raises ValueError: If a value would be lost: the SDFG writes a container or assigns a symbol, or a container
                        holds more than one element.
    """
    containers = {name: val for name, val in values.items() if name in sdfg.arrays}
    written = sorted(containers.keys() & sdfg.read_and_write_sets()[1])
    if written:
        raise ValueError(f"Configuration containers are not constant, the SDFG writes {written}")
    too_big = sorted(name for name in containers if sdfg.arrays[name].total_size != 1)
    if too_big:
        raise ValueError(f"Configuration containers hold more than one element: {too_big}")
    rebound = sorted((values.keys() - containers.keys()) & nested_bindings(sdfg))
    if rebound:
        raise ValueError(f"Configuration symbols are not constant, the SDFG assigns {rebound}")


def specialize_config(sdfg: SDFG, values: dict[str, Value]) -> None:
    """Bake ``values`` into ``sdfg`` in place: symbols are substituted, data containers become constants.

    A scalar argument stops being an argument: it turns transient and every read folds to the constant. A length-1
    array argument stays on the signature, since callers pass its buffer; its reads go through a staged scalar, and
    that scalar -- like any transient a frontend already staged from a configuration container -- takes the value.

    :raises ValueError: As :func:`check_specializable`.
    """
    check_specializable(sdfg, values)
    containers = {name: val for name, val in values.items() if name in sdfg.arrays}
    specialize_symbols(sdfg, {name: val for name, val in values.items() if name not in containers})
    arrays = {name for name in containers if isinstance(sdfg.arrays[name], data.Array)}
    if arrays:
        ConvertLengthOneArraysToScalars(filter=arrays, preserve_abi=True, single_element=True).apply_pass(sdfg, {})
    scalars = {name: val for name, val in containers.items() if name not in arrays}
    for name in scalars:
        sdfg.arrays[name].transient = True
    scalars.update(staged_copies(sdfg, containers))
    specialize_scalars(sdfg, scalars)


def specialize_variant(sdfg: SDFG, values: dict[str, Value]) -> None:
    """Bake ``values`` into ``sdfg`` in place and drop the branches they decide."""
    specialize_config(sdfg, values)
    DeadStateElimination().apply_pass(sdfg, {})
    sdfg.simplify()


def config_condition(sdfg: SDFG, values: dict[str, Value]) -> str:
    """The condition selecting ``values``, read from the arguments of ``sdfg``."""

    def ref(name: str) -> str:
        desc = sdfg.arrays.get(name)
        return f"{name}[0]" if isinstance(desc, data.Array) else name

    return " and ".join(f"({ref(name)} == {val})" for name, val in values.items())


@properties.make_properties
class ConfigPropagation(ppl.Pass):
    """Specialize the SDFG for each combination of the configuration domains, saving every variant as an external
    SDFG file, and return a root SDFG with the original signature that dispatches to them.

    The input SDFG is left untouched. A singleton domain is baked into every variant; only the multi-valued domains
    select between variants. Values outside the domains run the unspecialized SDFG, saved next to the variants.
    """

    domains = properties.DictProperty(
        key_type=str, value_type=list, desc="Values each configuration symbol or container can take."
    )
    output_dir = properties.Property(dtype=str, default=".", desc="Directory the variant SDFG files are written to.")

    def __init__(self, domains: dict[str, Sequence[Value]] | None = None, output_dir: str = "."):
        super().__init__()
        self.domains = {name: list(vals) for name, vals in (domains or {}).items()}
        self.output_dir = output_dir

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def variant_values(self) -> list[dict[str, Value]]:
        """Every combination of the domains, singletons included."""
        names = list(self.domains)
        return [dict(zip(names, combo)) for combo in itertools.product(*(self.domains[n] for n in names))]

    def check_variants(self, sdfg: SDFG) -> None:
        """Raise the ``ValueError`` :meth:`apply_pass` would raise for ``sdfg``, before it builds or writes anything."""
        for values in self.variant_values():
            check_specializable(sdfg, values)

    def build_variant(self, sdfg: SDFG, values: dict[str, Value]) -> SDFG:
        variant = copy.deepcopy(sdfg)
        # Singletons too: two runs into one directory must not overwrite each other's variants
        variant.name = re.sub(r"\W", "_", "_".join([sdfg.name] + [f"{name}_{val}" for name, val in values.items()]))
        specialize_variant(variant, values)
        return variant

    def add_call(self, root: SDFG, state: SDFGState, variant: SDFG, path: str) -> None:
        """Call the external ``variant`` stored at ``path`` from ``state``, passing the arguments of ``root``."""
        args = {name for name, desc in variant.arrays.items() if not desc.transient}
        reads, writes = variant.read_and_write_sets()
        # Ordered, untyped: the connector types are taken from the variant once it is loaded
        # An argument the variant no longer touches stays connected: every non-transient needs a connector
        inputs = dict.fromkeys(sorted((args & reads) | (args - reads - writes)))
        outputs = dict.fromkeys(sorted(args & writes))
        # Only what the variant uses: a symbol baked away may still be declared there
        used = {str(s) for s in variant.used_symbols(all_symbols=True)}
        symbols = sorted(str(s) for s in variant.free_symbols if str(s) in used)
        node = state.add_nested_sdfg(
            None,
            inputs,
            outputs,
            name=variant.name,
            symbol_mapping={s: s for s in symbols},
            external_path=path,
        )
        for name in inputs:
            state.add_edge(state.add_read(name), None, node, name, root.make_array_memlet(name))
        for name in outputs:
            state.add_edge(node, name, state.add_write(name), None, root.make_array_memlet(name))

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> SDFG:
        """:return: The dispatcher SDFG; the variants are written to ``output_dir``."""
        root = SDFG(sdfg.name)
        # the program the caller had: its argument order, its constants and the codegen it opted into
        root.arg_names = list(sdfg.arg_names)
        root.constants_prop = copy.deepcopy(sdfg.constants_prop)
        root.openmp_sections = sdfg.openmp_sections
        # Symbols first: a descriptor added before the symbols its shape uses declares them with the default type
        # with what the program assumes of them, which the variants rely on
        assumed = sdfg.symbol_repo.params
        for name in sorted(str(s) for s in sdfg.free_symbols):
            scale = symbolic.Scale.SMALL if name in sdfg.symbol_repo.small else symbolic.Scale.DEFAULT
            root.add_symbol(name, sdfg.symbols[name], predicates=assumed.predicates.get(name, frozenset()), scale=scale)
        for relation in assumed.relations:
            if symbolic.relation_names(relation) <= root.symbols.keys():
                root.symbol_repo.add_relation(relation, source=assumed.source(relation))
        for name, desc in sdfg.arrays.items():
            if not desc.transient:
                root.add_datadesc(name, copy.deepcopy(desc))
                # The stored facts with their source, not premises stated anew
                root.premise_repo.set(name, sdfg.premises(name))
        os.makedirs(self.output_dir, exist_ok=True)
        cond = ConditionalBlock("config_dispatch")
        root.add_node(cond, is_start_block=True)
        # Every domain is tested, singletons too: a variant is only correct for the values baked into it
        calls = [(self.build_variant(sdfg, values), config_condition(sdfg, values)) for values in self.variant_values()]
        generic = copy.deepcopy(sdfg)
        generic.name = f"{sdfg.name}_generic"
        calls.append((generic, None))
        for callee, condition in calls:
            path = os.path.join(self.output_dir, f"{callee.name}.sdfgz")
            callee.save(path, compress=True)
            branch = ControlFlowRegion(f"call_{callee.name}", sdfg=root)
            cond.add_branch(CodeBlock(condition) if condition else None, branch)
            self.add_call(root, branch.add_state(callee.name, is_start_block=True), callee, path)
        return root
