# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
The reason for which a transformation does not apply.

``can_be_applied`` methods return a :class:`Refusal` where they used to return ``False``. A refusal is false in a
boolean context, so code that only tests the result keeps working, and code that wants to know why a transformation
did not apply reads the refusal.
"""

from typing import Any, Optional

from dace import InterstateEdge, properties
from dace.sdfg import graph as gr


def describe(element: Any) -> str:
    """
    Names a part of a program in the text of a refusal.

    Edges and code blocks have no text of their own, so an edge is shown by the nodes it connects and what it
    carries, an interstate edge by its condition and assignments, and a code block by its code.

    :param element: A node, edge, block, name, expression or any other object that a refusal refers to.
    :return: A short text for the element.
    """
    if isinstance(element, gr.MultiConnectorEdge):
        source = str(element.src) if element.src_conn is None else f"{element.src}.{element.src_conn}"
        destination = str(element.dst) if element.dst_conn is None else f"{element.dst}.{element.dst_conn}"
        return f"{source} -> {destination} ({describe(element.data)})"
    if isinstance(element, gr.Edge):
        return f"{element.src} -> {element.dst} ({describe(element.data)})"
    if isinstance(element, InterstateEdge):
        parts = [] if element.is_unconditional() else [element.condition.as_string]
        parts.extend(f"{name} = {value}" for name, value in element.assignments.items())
        return "; ".join(parts) or "unconditional"
    if isinstance(element, properties.CodeBlock):
        return element.as_string
    return str(element)


class Refusal:
    """
    Says why a transformation does not apply to a match.

    A refusal is false in a boolean context and compares equal to ``False``. It is not the object ``False``, so
    ``result is False`` does not recognize it: test ``not result`` instead.

    :ivar reason: The condition that does not hold, as one sentence without a final period. It is a fixed text: what
                  it refers to goes into ``elements``, so that creating a refusal formats nothing.
    :ivar elements: The parts of the program that the reason refers to (nodes, edges, blocks, names of containers and
                    symbols, expressions), in the order in which the reason mentions them.
    :ivar cause: The refusal of a check that this one relies on, e.g., that of another transformation.
    """

    __slots__ = ("reason", "elements", "cause")

    def __init__(self, reason: str, *elements: Any, cause: Optional["Refusal"] = None) -> None:
        """
        Creates a refusal.

        :param reason: The condition that does not hold, as one sentence without a final period.
        :param elements: The parts of the program that the reason refers to.
        :param cause: The refusal of a check that this one relies on.
        """
        self.reason = reason
        self.elements = elements
        self.cause = cause

    def __bool__(self) -> bool:
        return False

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Refusal):
            return self.reason == other.reason and self.elements == other.elements and self.cause == other.cause
        if isinstance(other, bool):
            return not other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.reason)

    def __str__(self) -> str:
        text = self.reason
        if self.elements:
            text += ": " + ", ".join(describe(element) for element in self.elements)
        if self.cause is not None:
            text += f" ({self.cause})"
        return text

    def described(self) -> "Refusal":
        """
        Returns this refusal with its elements put into words now. A refusal keeps the parts of the program that it
        refers to and describes them when it is printed; one that refers to parts which are about to be undone
        (nodes that a transaction added, for example) has to describe them before.

        :return: A refusal with the same reason and cause, whose elements are texts.
        """
        cause = None if self.cause is None else self.cause.described()
        return Refusal(self.reason, *(describe(element) for element in self.elements), cause=cause)

    def __repr__(self) -> str:
        arguments = [repr(self.reason)] + [repr(element) for element in self.elements]
        if self.cause is not None:
            arguments.append(f"cause={self.cause!r}")
        return f"Refusal({', '.join(arguments)})"
