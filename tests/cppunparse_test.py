# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
from dace.codegen import cppunparse


def _test_py2cpp(func, expected_string):
    result = cppunparse.py2cpp(func)
    if result != expected_string:
        print(f"ERROR in py2cpp, expected:\n{expected_string}\n\ngot:\n{result}\n")
        return False
    return True


def _test_pyexpr2cpp(func, expected_string):
    result = cppunparse.pyexpr2cpp(func)
    if result != expected_string:
        print(f"ERROR in pyexpr2cpp, expected:\n{expected_string}\n\ngot:\n{result}\n")
        return False
    return True


def gfunc(woo):
    i = 0
    result = 0
    while i < woo and i > 0:
        for j in range(i):
            result += (2 // 1) ** j
    return result


def test():
    print("cppunparse unit test")
    success = True

    success &= _test_py2cpp(
        """def notype(a, b):
    a = a + 5
    c = a + b
    return c*b
""",
        """auto notype(auto a, auto b) {
    a = (a + 5);
    auto c = (a + b);
    return (c * b);
}""",
    )

    success &= _test_py2cpp(
        """def typed(a: int, b: float) -> float:
    c = a + b
    return c*b
""",
        """float typed(int a, float b) {
    auto c = (a + b);
    return (c * b);
}""",
    )

    # Ternary operators, strings
    success &= _test_py2cpp("""printf('%f\\n', a if b else c);""", """printf("%f\\n", (b ? a : c));""")

    # Global functions, operators
    success &= _test_py2cpp(
        gfunc,
        """auto gfunc(auto woo) {
    auto i = 0;
    auto result = 0;
    while (((i < woo) && (i > 0))) {
        for (auto j : range(i)) {
            result += dace::math::pow(py_floor(2, 1), j);
        }
    }
    return result;
}""",
    )

    def lfunc():
        exit(1 >> 3)

    # Local functions
    success &= _test_py2cpp(
        lfunc,
        """auto lfunc() {
    exit((1 >> 3));
}""",
    )

    # void return value
    success &= _test_py2cpp(
        """
def lfunc() -> None:
    exit(1 >> 3)
""",
        """void lfunc() {
    exit((1 >> 3));
}""",
    )

    # Local variable tracking
    success &= _test_py2cpp(
        "l = 1 + a; l = l + 8;",
        """auto l = (1 + a);
l = (l + 8);""",
    )

    # Operations (augmented assignment)
    success &= _test_py2cpp(
        "l *= 3; l //= 8",
        """l *= 3;
l = py_floor(l, 8);""",
    )

    success &= _test_pyexpr2cpp("a << 3", "(a << 3)")

    # Array assignment
    success &= _test_py2cpp("A[i] = b[j]", """A[i] = b[j];""")

    # Named constants
    success &= _test_py2cpp(
        """if x is not None:
    y = True if x else False
    """,
        """if ((x != nullptr)) {
    auto y = (x ? true : false);
}""",
    )

    print("Result: %s" % ("PASSED" if success else "FAILED"))
    assert success


def test_annotated_definition():
    success = _test_py2cpp(
        """a: dace.float32
if something:
    a = 5
    """,
        """dace::float32 a;
if (something) {
    a = 5;
}""",
    )
    assert success


def test_chained_assignment():
    # The value goes to the last target, and each target to the one before it
    assert _test_py2cpp("a = b = c + 1", "auto b = (c + 1);\nauto a = b;")
    assert _test_py2cpp("x = 0\nx = y[1] = 5", "auto x = 0;\ny[1] = 5;\nx = y[1];")
    # A tuple target is still unpacked
    assert _test_py2cpp("a, b = f()", "auto [a, b] = f();")


def test_large_integers():
    """Python integers do not overflow, so that values that need more than 32 bits have a 64-bit type in C++."""
    for expression, expected in (
        ("3000000000 * a", "(3000000000LL * a)"),
        ("2000000000 + 2000000000", "4000000000LL"),
        ("a - 65536 * 65536", "(a - 4294967296LL)"),
        ("-2147483648 - 1", "-2147483649LL"),
        ("2 * 3 + a", "((2 * 3) + a)"),
    ):
        assert cppunparse.pyexpr2cpp(expression).strip("()") == expected.strip("()")


if __name__ == "__main__":
    test()
    test_annotated_definition()
    test_chained_assignment()
    test_large_integers()
