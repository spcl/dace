# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
The reason for which a transformation does not apply.

``can_be_applied`` methods return a :class:`Refusal` where they used to return ``False``. A refusal is false in a
boolean context, so code that only tests the result keeps working, and code that wants to know why a transformation
did not apply reads the refusal.
"""

from typing import Any, Optional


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
            text += ": " + ", ".join(str(element) for element in self.elements)
        if self.cause is not None:
            text += f" ({self.cause})"
        return text

    def __repr__(self) -> str:
        arguments = [repr(self.reason)] + [repr(element) for element in self.elements]
        if self.cause is not None:
            arguments.append(f"cause={self.cause!r}")
        return f"Refusal({', '.join(arguments)})"
