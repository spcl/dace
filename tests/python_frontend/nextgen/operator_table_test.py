# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Compares the types and values of all binary operators with NumPy 2, for all pairs of kinds of operands: literals, NumPy
scalars, symbols, and scalar arguments of each type. Powers of integers have a floating-point type if the sign of the
exponent is not known.
"""

import linecache

import numpy as np
import pytest

import dace

N = dace.symbol("N", dace.int64)

#: Operands by kind, as they appear in the program
OPERANDS = {
    "integer literal": "7",
    "float literal": "2.5",
    "complex literal": "3j",
    "boolean literal": "True",
    "symbol": "N",
    "int32 scalar": "np.int32(5)",
    "float32 scalar": "np.float32(1.5)",
    "complex64 scalar": "np.complex64(1 + 2j)",
    "int64 argument": "k",
    "float32 argument": "x",
    "complex128 argument": "z",
}
OPERATORS = ("+", "-", "*", "/", "//", "%", "**", "<", "<=", "==", "!=", "&", "|", "^", "<<", ">>")
#: Integers whose sign the frontend does not know, as opposed to the size of an array
UNKNOWN_SIGN = ("k", "np.int32(5)")
VALUES = {"N": np.int64(4), "k": np.int64(3), "x": np.float32(0.5), "z": np.complex128(1 - 1j)}


def _valid_operations(left: str) -> dict[str, np.generic]:
    """The expressions with a left operand that Python can evaluate, and their results."""
    results = {}
    for right in OPERANDS.values():
        for operator in OPERATORS:
            if operator in ("<", "<=") and np.iscomplexobj(eval(f"{left} + {right}", {"np": np}, dict(VALUES))):
                continue  # Python cannot order complex numbers
            expression = f"({left}) {operator} ({right})"
            try:
                result = np.asarray(eval(expression, {"np": np}, dict(VALUES)))[()]
            except TypeError:
                continue  # Not defined for these types
            if operator == "**" and right in UNKNOWN_SIGN and result.dtype.kind in "biu":
                result = np.float64(result)
            results[expression] = result
    return results


@pytest.mark.parametrize("left", OPERANDS)
def test_binary_operators(left):
    expected = _valid_operations(OPERANDS[left])
    name = f"operators_of_{left.replace(' ', '_')}"
    lines = [f"def {name}(result: dace.complex128[N, count], k: dace.int64, x: dace.float32, z: dace.complex128):"]
    for index, expression in enumerate(expected):
        lines += [f"    value{index} = {expression}", f"    result[0, {index}] = value{index}"]
    # The frontend reads the source code of the function
    filename = f"<operators of {left}>"
    source = "\n".join(lines) + "\n"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    scope = {"dace": dace, "np": np, "N": N, "count": len(expected)}
    exec(compile(source, filename, "exec"), scope)

    program = dace.program(scope[name])
    containers = program.to_schedule_tree().containers
    types = {expression: containers[f"value{index}"].dtype for index, expression in enumerate(expected)}
    wrong_types = {
        expression: f"{types[expression]} instead of {value.dtype}"
        for expression, value in expected.items()
        if types[expression].as_numpy_dtype() != value.dtype
    }
    assert not wrong_types

    result = np.zeros((4, len(expected)), np.complex128)
    program(result, **{name: value for name, value in VALUES.items() if name != "N"})
    wrong_values = {
        expression: f"{actual} instead of {value}"
        for actual, (expression, value) in zip(result[0], expected.items())
        if not np.isclose(actual, value, rtol=1e-6)
    }
    assert not wrong_values


if __name__ == "__main__":
    for operand in OPERANDS:
        test_binary_operators(operand)
