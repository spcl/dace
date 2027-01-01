# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Access to the members of structures. Only the :class:`~dace.data.Structure` itself is registered as a container. Its
members are addressed by paths (``outer.inner.data``), as in ``SDFG.arrays``.
"""

import copy
from collections.abc import Mapping
from dataclasses import dataclass

from dace import data


def structure_member_path(base_path: str, member_name: str) -> str:
    """Returns the path of a structure member."""
    return f"{base_path}.{member_name}"


@dataclass(frozen=True)
class StructureMemberAccess:
    data_name: str
    descriptor: data.Data


def descriptor_members(descriptor: data.Data) -> Mapping[str, data.Data] | None:
    """Returns the member descriptors of a structure or structure view, or None if the descriptor has no members."""
    if hasattr(descriptor, "members"):
        return descriptor.members
    stype = getattr(descriptor, "stype", None)
    if stype is not None and hasattr(stype, "members"):
        return stype.members
    return None


def supports_member_access(descriptor: data.Data) -> bool:
    return descriptor_members(descriptor) is not None


def member_descriptor(descriptor: data.Data, member_name: str) -> data.Data | None:
    """
    Returns a copy of a member's descriptor that is transient if the structure is, or None if there is no such member.
    """
    members = descriptor_members(descriptor)
    if members is None or member_name not in members:
        return None
    result = copy.deepcopy(members[member_name])
    result.transient = descriptor.transient
    return result


def resolve_member_access(base_name: str, descriptor: data.Data, member_name: str) -> StructureMemberAccess | None:
    member = member_descriptor(descriptor, member_name)
    if member is None:
        return None
    return StructureMemberAccess(data_name=structure_member_path(base_name, member_name), descriptor=member)
