# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Records which containers can refer to the same memory.

Names of the program refer to containers through the bindings of :class:`~.context.ProgramContext`, and several names can
have the same container. The registry describes how containers relate to each other:

- A **view** refers to a part of exactly one other container.
- A **reference** can refer to one of several containers, depending on the path that the program takes.
- An **escaped** container belongs to an object that Python code keeps.
- A **received** container was passed to a function in Python, which may keep it.

The *roots* of a container are the containers with memory of their own that it can refer to. Lowering only adds relations,
as code that is lowered earlier can run again after a later assignment (in loops). This makes them independent of the
point of the program, unlike the names, so that restoring a :class:`~.context.BindingSnapshot` does not affect them. What
they mean at a point of the program follows from the names that are bound there (see
:meth:`~.context.ProgramContext.is_captured`). Only discarding code with a
:class:`~dace.frontend.python.nextgen.lowering.registry.Transaction` removes the relations that it added, since the names
of its containers can be used again. A loop that is lowered again keeps those that one iteration leaves to the next one
(see :class:`~dace.frontend.python.nextgen.lowering.mechanisms.loop_carried.LoopAliases`).

Two arguments of a program can be the same array. Generated code cannot know this, so the registry does not either.
"""

from collections.abc import Iterable
from typing import Any, NamedTuple

from dace.frontend.python.nextgen.semantics.revisions import Observed, Revision
from dace.memlet import Memlet

#: A root of references that can refer to any memory
UNKNOWN = "*"


class Reuse(NamedTuple):
    """An assignment to a name that overwrote the array of its previous value instead of creating a new one."""

    name: str
    container: str
    function: int  #: The number of functions around the statement that are inlined
    live: frozenset[str] | None  #: The names that are live after the assignment, or None if they are not known


class AliasRegistry(Observed):
    """The relations between the containers of a program."""

    def __init__(self, revision: Revision | None = None) -> None:
        """
        :param revision: Records the changes, so that transactions can revert them.
        """
        self.revision = revision or Revision()
        #: The part of another container that each view refers to
        self.views: dict[str, Memlet] = {}
        #: The views that no memlet can describe, as they have the opposite direction (``b = a[::-1]``), and the
        #: ``DataAccess`` of the elements that they refer to. Generated code cannot contain them: accesses to their
        #: elements are translated to the other container (see ``lowering.access.translate``).
        self.reversed: dict[str, Any] = {}
        #: The containers that each reference was set to
        self.references: dict[str, frozenset[str]] = {}
        #: Views that only describe an array with another shape, but are the same object in Python
        self.same_object: dict[str, str] = {}
        #: Containers whose memory Python code keeps. A loop cannot create such an array in each iteration
        self.escaped: set[str] = set()
        #: Containers that callbacks received, whose memory the called functions may keep without the frontend knowing. A
        #: name must not overwrite them, and a loop cannot create such an array in each iteration either
        self.received: set[str] = set()
        #: The calls that may keep the memory of each of these containers (``mechanisms.kept_arrays.KeptArray``)
        self.receivers: dict[str, tuple[Any, ...]] = {}
        #: Containers that a name must not overwrite, since an iteration of a loop needs their previous value
        self.pinned: set[str] = set()
        #: The assignments that overwrote an array, in the order of lowering
        self.reuses: list[Reuse] = []
        #: References that never refer to the same memory at the current point of the program, as frozensets of two
        self.distinct: set[frozenset[str]] = set()
        self._sources: set[str] = set()

    def record_alias(self, container: str, source: str) -> None:
        """Records that a container has the same memory as another one, in a way that is not known."""
        self.record_reference(container, source)

    def record_view(self, view: str, memlet: Memlet) -> None:
        """
        Records what a view refers to.

        :param view: The view.
        :param memlet: The part of the other container.
        """
        self.views[view] = memlet
        self._sources.add(memlet.data)

    def record_reversed_view(self, view: str, memlet: Memlet, access: Any) -> None:
        """
        Records what a view refers to that only exists in the frontend.

        :param access: The access to the elements, see :attr:`reversed`.
        """
        self.record_view(view, memlet)
        self.reversed[view] = access

    def record_reference(self, reference: str, *sources: str) -> None:
        """Records that a reference may refer to other containers from now on."""
        known = self.references.get(reference, frozenset())
        self.references[reference] = known.union(source for source in sources if source != reference)
        self._sources.update(sources)
        self.distinct = {pair for pair in self.distinct if reference not in pair}

    def record_escape(self, container: str, receiver: Any = None) -> None:
        """
        Records that Python code may keep an object with the memory of a container, for example in a list.

        :param receiver: Describes the code, for warnings.
        """
        self.escaped |= self.roots(container) - {UNKNOWN}
        self._record_receiver(container, receiver)

    def record_received(self, container: str, receiver: Any = None) -> None:
        """
        Records that a function in Python received the memory of a container and may keep it.

        :param receiver: Describes the call, for warnings.
        """
        self.received |= self.roots(container) - {UNKNOWN}
        self._record_receiver(container, receiver)

    def _record_receiver(self, container: str, receiver: Any) -> None:
        for root in self.roots(container) - {UNKNOWN} if receiver is not None else ():
            known = self.receivers.get(root, ())
            if receiver not in known:
                self.receivers[root] = (*known, receiver)

    def record_distinct(self, references: Iterable[str]) -> None:
        """Records that references refer to different memory until one of them is set."""
        references = list(references)
        self.distinct = self.distinct | {
            frozenset((first, second)) for i, first in enumerate(references) for second in references[i + 1 :]
        }

    def has_aliases(self, container: str) -> bool:
        """Whether a container is itself a view or reference, or another one refers to it."""
        return container in self._sources or container in self.views or container in self.references

    def owns_memory(self, container: str) -> bool:
        """Whether a container is not a view or reference."""
        return container not in self.views and container not in self.references

    def roots(self, container: str) -> frozenset[str]:
        """The containers with memory of their own that a container can refer to."""
        if self.owns_memory(container):
            return frozenset((container,))
        result: set[str] = set()
        visited: set[str] = set()
        remaining = [container]
        while remaining:
            current = remaining.pop()
            if current in visited:
                continue
            visited.add(current)
            if current == UNKNOWN:
                return frozenset((UNKNOWN,))
            if current in self.views:
                remaining.append(self.views[current].data)
            elif current in self.references:
                remaining.extend(self.references[current])
                if not self.references[current]:
                    result.add(current)  # Not known, for example a reference in an argument
            else:
                result.add(current)
        return frozenset(result)

    def objects(self, container: str) -> frozenset[str]:
        """
        The containers that stand for the Python objects that a container can be. A view is an object of its own, whereas
        a reference is one of the objects that it was set to.
        """
        container = self.same_object.get(container, container)
        if container not in self.references:
            return frozenset((container,))
        result: set[str] = set()
        visited: set[str] = set()
        remaining = [container]
        while remaining:
            current = self.same_object.get(remaining[-1], remaining[-1])
            remaining.pop()
            if current in visited:
                continue
            visited.add(current)
            if self.references.get(current):
                remaining.extend(self.references[current])
            else:
                result.add(current)
        return frozenset(result)

    def base(self, container: str) -> str:
        """Follows views to the container that they refer to, which can be a reference."""
        while container in self.views:
            container = self.views[container].data
        return container

    def may_alias(self, first: str, second: str) -> bool:
        """Whether two containers can refer to the same memory."""
        if first == second:
            return True
        if UNKNOWN in self.roots(first) or UNKNOWN in self.roots(second):
            return True
        if not self.has_aliases(first) or not self.has_aliases(second):
            return False
        bases = frozenset((self.base(first), self.base(second)))
        if len(bases) == 1:
            return True
        if bases in self.distinct:
            return False
        return not self.roots(first).isdisjoint(self.roots(second))
