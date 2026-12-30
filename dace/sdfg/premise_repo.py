# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The premise repository of an SDFG: the facts assumed of the contents of the containers it takes, on entry or inside
one region scope."""

from collections.abc import Iterable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ordered_set import OrderedSet

from dace import symbolic
from dace.sdfg.state import AbstractControlFlowRegion, ControlFlowRegion
from dace.sdfg.symbol_scopes import binding_elements
from dace.sdfg.validation import InvalidSDFGError
from dace.symbolic_facts import DistinctGroup, FactKind, Premise, PremiseSource

if TYPE_CHECKING:
    from dace.sdfg.sdfg import SDFG

Premises = dict[str, OrderedSet[Premise]]


def premise_scopes(sdfg: "SDFG") -> list[AbstractControlFlowRegion]:
    """The control-flow regions of an SDFG (not of its nested SDFGs), in a fixed order: a saved scope names its region by
    its index here."""
    return [region for region in sdfg.all_control_flow_regions() if region is not sdfg]


def move_premises(source: "SDFG", target: "SDFG") -> None:
    """Moves the premises that ``source`` records for regions that are now in ``target`` (not in its nested SDFGs)."""
    if source.premise_repo.scopes:
        for region in premise_scopes(target):
            if region in source.premise_repo.scopes:
                target.premise_repo.scopes[region] = source.premise_repo.scopes.pop(region)


def premise_to_json(fact: Premise) -> dict[str, Any]:
    result: dict[str, Any] = {"kind": fact.kind.name}
    for key, bound in (("lo", fact.lo), ("hi", fact.hi), ("width", fact.width)):
        if bound is not None:
            result[key] = symbolic.serialize_symbolic(bound)
    if fact.sentinel is not None:
        result["sentinel"] = fact.sentinel
    if fact.strict:
        result["strict"] = True
    if fact.group is not None:
        result["group"] = fact.group.name
    if fact.segments is not None:
        result["segments"] = fact.segments
    if fact.element is not None:
        result["element"] = fact.element
    if fact.partners is not None:
        result["partners"] = list(fact.partners)
    if fact.grid is not None:
        result["grid"] = [symbolic.serialize_symbolic(extent) for extent in fact.grid]
    if fact.source is not PremiseSource.DECLARED:
        result["source"] = fact.source.name
    if fact.origin:
        result["origin"] = fact.origin
    return result


def premise_from_json(obj: dict[str, Any]) -> Premise:
    lo, hi, width = (
        symbolic.as_expr(symbolic.deserialize_symbolic(obj[key])) if key in obj else None
        for key in ("lo", "hi", "width")
    )
    partners = tuple(obj["partners"]) if "partners" in obj else None
    grid = tuple(symbolic.as_expr(symbolic.deserialize_symbolic(e)) for e in obj["grid"]) if "grid" in obj else None
    return Premise(
        FactKind[obj["kind"]],
        lo,
        hi,
        obj.get("sentinel"),
        obj.get("segments"),
        width,
        partners,
        grid,
        obj.get("strict", False),
        DistinctGroup[obj["group"]] if "group" in obj else None,
        obj.get("element"),
        PremiseSource[obj["source"]] if "source" in obj else PremiseSource.DECLARED,
        obj.get("origin", ""),
    )


def premises_to_json(premises: Premises) -> dict[str, list[dict[str, Any]]]:
    # Only names with facts: an entry whose facts all went is what loading an absent key gives
    return {name: [premise_to_json(fact) for fact in facts] for name, facts in premises.items() if facts}


def premises_from_json(obj: dict[str, Any]) -> Premises:
    return {name: OrderedSet(premise_from_json(fact) for fact in facts) for name, facts in obj.items()}


def replace_premises(
    premises: Premises, replacements: Mapping[str, symbolic.SymbolicType], renames: dict[str, str]
) -> Premises:
    return {
        renames.get(name, name): OrderedSet(fact.replaced(replacements, renames) for fact in facts)
        for name, facts in premises.items()
    }


def validate_premise(
    sdfg: "SDFG", name: str, desc: Any, fact: Premise, visible: AbstractSet[str] | None = None
) -> None:
    """Raises ``InvalidSDFGError`` if ``fact`` cannot hold for container ``name`` with descriptor ``desc``.
    ``visible`` are the names a scoped fact may use (a scope's relations' rule); the parameters by default."""
    if fact.kind is FactKind.SYMMETRIC_LAST_TWO_AXES:
        if len(desc.shape) < 2:
            raise InvalidSDFGError(f'{fact.kind.name} of "{name}" needs rank two or more', sdfg, None)
    elif not fact.any_rank() and len(desc.shape) != 1:
        raise InvalidSDFGError(f'{fact.kind.name} of "{name}" needs a one-dimensional container', sdfg, None)
    missing = fact.missing_fields()
    if missing:
        raise InvalidSDFGError(f'{fact.kind.name} of "{name}" needs {", ".join(missing)}', sdfg, None)
    visible = sdfg.symbols.keys() if visible is None else visible
    if not fact.names() <= visible:
        raise InvalidSDFGError(
            f'Data facts of "{name}" name undeclared symbols {sorted(fact.names() - set(visible))}', sdfg, None
        )
    for other in fact.containers():
        if other not in sdfg.arrays:
            raise InvalidSDFGError(f'Data facts of "{name}" name no container "{other}"', sdfg, None)


@dataclass(slots=True)
class PremiseRepo:
    """
    The premises about the containers of one SDFG. ``data`` holds those assumed on entry, which hold until something
    writes the container (``SymbolResolver.data_facts_at`` decides where); ``scopes`` holds those that hold inside one
    region scope only (``CHECKED`` claims a run-time test established for one arm only). Which scopes enclose a point
    comes from the graph, not from the repository.
    """

    data: Premises = field(default_factory=dict)
    scopes: dict[ControlFlowRegion, Premises] = field(default_factory=dict)

    def add(self, name: str, fact: Premise, at: ControlFlowRegion | None = None) -> None:
        """Assumes ``fact`` of the contents of container ``name`` on entry (``at`` is None), or inside the region
        ``at`` opens; adding a known fact again does nothing."""
        self.premises(at).setdefault(name, OrderedSet([])).add(fact)

    def set(self, name: str, facts: Iterable[Premise], at: ControlFlowRegion | None = None) -> None:
        """Replaces the facts assumed of container ``name`` on entry, or inside the region ``at`` opens."""
        self.premises(at)[name] = OrderedSet(facts)

    def get(self, name: str, at: ControlFlowRegion | None = None) -> tuple[Premise, ...]:
        """The facts assumed of container ``name`` on entry, or inside the region ``at`` opens."""
        premises = self.data if at is None else self.scopes.get(at, {})
        return tuple(premises.get(name, ()))

    def remove(self, name: str) -> None:
        """Drops the facts of container ``name`` and those naming it as segments or partners, on entry and in every
        scope."""
        for premises in (self.data, *self.scopes.values()):
            premises.pop(name, None)
            for facts in premises.values():
                for fact in [f for f in facts if name in f.containers()]:
                    facts.discard(fact)

    def premises(self, at: ControlFlowRegion | None) -> Premises:
        """The premises of ``at`` (``None``: on entry), the scope's created empty on first use."""
        if at is None:
            return self.data
        if not isinstance(at, ControlFlowRegion):
            raise NotImplementedError("Data facts are recorded on entry or in a region scope only")
        return self.scopes.setdefault(at, {})

    def replace(
        self, replacements: Mapping[str, symbolic.SymbolicType], renames: dict[str, str], in_scopes: bool = True
    ) -> None:
        """Renames containers (``renames``) and substitutes symbols (``replacements``) in the premises on entry, and in
        those of every scope unless ``in_scopes`` is off (the walk over the regions reaches each scope itself)."""
        self.data = replace_premises(self.data, replacements, renames)
        for owner in self.scopes if in_scopes else ():
            self.replace_at(owner, replacements, renames)

    def replace_at(
        self, owner: ControlFlowRegion, replacements: Mapping[str, symbolic.SymbolicType], renames: dict[str, str]
    ) -> None:
        """Renames containers and substitutes symbols in the premises of the scope ``owner`` opens."""
        if premises := self.scopes.get(owner):
            self.scopes[owner] = replace_premises(premises, replacements, renames)

    def validate(self, sdfg: "SDFG") -> None:
        """Raises ``InvalidSDFGError`` if a premise names a container the SDFG does not take, or cannot hold for it."""
        owners = premise_scopes(sdfg)
        visible = sdfg.symbols.keys() | {name for element in binding_elements(sdfg) for name in element.bound_names()}
        for owner, premises in self.scopes.items():
            if owner not in owners:
                continue  # A transformation removed the owner; serialization drops the scope
            for name, facts in premises.items():
                desc = sdfg.arrays.get(name)
                derived = all(fact.source is not PremiseSource.DECLARED for fact in facts)
                if desc is None or (desc.transient and not derived):
                    raise InvalidSDFGError(
                        f'Data facts name "{name}", which is not a container the SDFG takes', sdfg, None
                    )
                for fact in facts:
                    validate_premise(sdfg, name, desc, fact, visible)
        for name, facts in self.data.items():
            desc = sdfg.arrays.get(name)
            inferred = all(fact.source.by_program for fact in facts)
            if desc is None or (desc.transient and not inferred):
                raise InvalidSDFGError(f'Data facts name "{name}", which is not a container the SDFG takes', sdfg, None)
            for fact in facts:
                validate_premise(sdfg, name, desc, fact)

    def to_json(self, sdfg: "SDFG") -> dict[str, Any]:
        """Serializes the repository, each scope with the number of its owner (``premise_scopes``). A scope whose
        owner is no longer in ``sdfg`` is left out; validation reports it."""
        result: dict[str, Any] = {}
        if data := premises_to_json(self.data):
            result["data"] = data
        numbers = {owner: index for index, owner in enumerate(premise_scopes(sdfg))} if self.scopes else {}
        live = [
            (numbers[owner], premises_to_json(premises)) for owner, premises in self.scopes.items() if owner in numbers
        ]
        if scopes := [{"owner": index, "data": data} for index, data in live if data]:
            result["scopes"] = scopes
        return result

    @classmethod
    def from_json(cls, obj: dict[str, Any], sdfg: "SDFG") -> "PremiseRepo":
        """Loads the repository of ``sdfg``, whose graph is already loaded."""
        scopes = obj.get("scopes", [])
        owners = premise_scopes(sdfg) if scopes else []
        return cls(
            premises_from_json(obj.get("data", {})),
            {owners[scope["owner"]]: premises_from_json(scope["data"]) for scope in scopes},
        )
