"""Broad Python semantics probes. Each function is ordinary Python; the harness compares DaCe against CPython."""

import dataclasses
import functools
import itertools
import math
from collections import namedtuple

import numpy as np
from harness import probe

A10 = lambda: (np.arange(10, dtype=np.float64), 10)

# ----------------------------------------------------------------------------------------------- scalars


@probe("py.scalars", lambda: (7, 2))
def int_floor_div_mod_neg(a, b):
    return (-a) // b, (-a) % b, a // (-b), a % (-b), divmod(-a, b)


@probe("py.scalars", lambda: (7, 2))
def int_true_div(a, b):
    return a / b


@probe("py.scalars", lambda: (2, 3))
def int_pow_negative(a, b):
    return a ** (-b)


@probe("py.scalars", lambda: (3,))
def int_big_arithmetic(a):
    x = 2**62
    return x * 4 + a


@probe("py.scalars", lambda: (25,))
def int_factorial_overflow(n):
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r


@probe("py.scalars", lambda: (5,))
def bool_arithmetic(a):
    t = a > 3
    return t + t + 1, t * 10, -t


@probe("py.scalars", lambda: (1, 5, 3))
def chained_comparison(a, b, c):
    return a < b < c, a < c < b, a < b > c


@probe("py.scalars", lambda: (2.5, -2.5, 0.5, 1.5))
def round_half_even(a, b, c, d):
    return round(a), round(b), round(c), round(d), round(2.675, 2)


@probe("py.scalars", lambda: (-7.9, 7.9))
def int_truncation(a, b):
    return int(a), int(b), math.floor(a), math.ceil(a), math.trunc(a)


@probe("py.scalars", lambda: (6, 3))
def bit_operations(a, b):
    return a & b, a | b, a ^ b, ~a, a << b, a >> 1, -a >> 1


@probe("py.scalars", lambda: (0.1, 0.2))
def float_ops(a, b):
    return a + b, a * b, a**b, abs(-a), min(a, b), max(a, b), a // b, a % b, -a % b


@probe("py.scalars", lambda: (3, 4))
def complex_numbers(a, b):
    z = complex(a, b)
    return abs(z), z.real, z.imag, (z * z).real, z.conjugate().imag


@probe("py.scalars", lambda: (5, 0))
def int_div_by_zero(a, b):
    return a // b


@probe("py.scalars", lambda: (5.0, 0.0))
def float_div_by_zero(a, b):
    return a / b


@probe("py.scalars", lambda: (2.0,))
def math_module(x):
    return (
        math.sqrt(x),
        math.sin(x),
        math.exp(x),
        math.log(x),
        math.pi,
        math.atan2(x, 1.0),
        math.isnan(x),
        math.hypot(x, x),
    )


@probe("py.scalars", lambda: (3, 2.0))
def mixed_int_float_rebinding(n, x):
    s = 0
    for i in range(n):
        s = s + x  # int rebound to float in the loop
    return s


@probe("py.scalars", lambda: (4,))
def type_change_branch(n):
    if n > 3:
        v = 1
    else:
        v = 1.5
    return v / 2


@probe("py.scalars", lambda: (0, 5))
def truthiness(a, b):
    r = 0
    if a:
        r += 1
    if not a:
        r += 10
    if a or b:
        r += 100
    x = a or b
    y = b and a
    return r, x, y


# ------------------------------------------------------------------------------------------ control flow


@probe("py.control", A10)
def for_else_break(A, n):
    found = -1
    for i in range(n):
        if A[i] > 20:
            found = i
            break
    else:
        found = -2
    return found


@probe("py.control", A10)
def while_else(A, n):
    i = 0
    while i < n:
        if A[i] > 5:
            break
        i += 1
    else:
        i = -1
    return i


@probe("py.control", A10)
def loop_var_after_loop(A, n):
    for i in range(n):
        pass
    for j in range(2, n, 3):
        pass
    return i, j


@probe("py.control", A10)
def nested_break_continue(A, n):
    s = 0.0
    for i in range(n):
        if i % 2 == 0:
            continue
        for j in range(n):
            if j > i:
                break
            s += A[j]
        if s > 40:
            break
    return s, i, j


@probe("py.control", A10)
def early_return_nested(A, n):
    for i in range(n):
        for j in range(n):
            if A[i] * A[j] > 30:
                return i * 100 + j
    return -1


@probe("py.control", lambda: (10,))
def range_negative_step(n):
    s = 0
    for i in range(n, 0, -3):
        s = s * 10 + i
    return s


@probe("py.control", lambda: (5,))
def loop_bound_modified_in_body(n):
    c = 0
    for i in range(n):
        n += 1  # range() was evaluated once
        c += 1
    return c, n


@probe("py.control", lambda: (5,))
def loop_var_assigned_in_body(n):
    out = 0
    for i in range(n):
        out += i
        i = 100  # does not affect iteration
    return out, i


@probe("py.control", A10)
def while_data_dependent(A, n):
    x = 27
    steps = 0
    while x != 1:
        x = x // 2 if x % 2 == 0 else 3 * x + 1
        steps += 1
    return steps


@probe("py.control", lambda: (3,))
def return_none_paths(n):
    if n > 5:
        return 1


@probe("py.control", lambda: (3,))
def return_mixed_types(n):
    if n > 5:
        return 1
    return 2.5, n


@probe("py.control", lambda: (2,))
def match_statement(x):
    match x:
        case 1:
            return 10
        case 2 | 3:
            return 20
        case _:
            return 30


@probe("py.control", lambda: (2,))
def conditional_expression_chain(x):
    return "a" if x == 1 else "b" if x == 2 else "c"


@probe("py.control", A10)
def enumerate_zip_reversed(A, n):
    s = 0.0
    for i, a in enumerate(A):
        s += i * a
    for a, b in zip(A, reversed(A)):
        s += a - 2 * b
    for i in reversed(range(n)):
        s = s * 0.5 + i
    return s


@probe("py.control", A10)
def assert_pass_del(A, n):
    assert n == 10, "bad n"
    x = 5
    pass
    y = x + 1
    del x
    x = y * 2
    return x


@probe("py.control", A10)
def assert_fails(A, n):
    assert n == 11, "bad n"
    return 1


# ------------------------------------------------------------------------------------------- assignment


@probe("py.assign", lambda: (1, 2))
def swap_and_unpack(a, b):
    a, b = b, a
    (c, d), e = (a, b), a + b
    first, *rest = [c, d, e, 4]
    x = y = e
    return a, b, c, d, e, first, rest, x, y


@probe("py.assign", A10)
def array_swap_elements(A, n):
    A[0], A[1] = A[1], A[0]
    i = 2
    i, A[i] = 3, 99.0  # targets are assigned left to right: A[3] = 99
    return A[2], A[3]


@probe("py.assign", lambda: (5,))
def walrus(n):
    total = 0
    while (m := n - 1) > 0:
        total += m
        n = m
    return total, [y for x in range(4) if (y := x * x) > 1]


@probe("py.assign", A10)
def augassign_side_effect_index(A, n):
    calls = [0]

    def idx():
        calls[0] += 1
        return calls[0]

    A[idx()] += 10  # idx() must be evaluated exactly once
    return calls[0], A[1], A[2]


@probe("py.assign", lambda: (3,))
def rebinding_types(n):
    x = n
    x = float(x) + 0.5
    x = str(x)
    x = [x, x]
    return len(x), x[0]


# ------------------------------------------------------------------------------------------- containers


@probe("py.containers", lambda: (5,))
def list_ops(n):
    lst = []
    for i in range(n):
        lst.append(i * i)  # noqa: PERF401
    lst.insert(0, -1)
    lst.extend([7, 3])
    last = lst.pop()
    lst.sort(reverse=True)
    return lst, last, lst[1:4], lst[::-1][0], 16 in lst, lst.index(9), len(lst), sum(lst)


@probe("py.containers", lambda: (5,))
def dict_ops(n):
    d = {}
    for i in range(n):
        d[i % 3] = d.get(i % 3, 0) + i
    d.setdefault(9, []).append(1)
    keys = sorted(d)
    del d[0]
    return keys, d, list(d.items()), 9 in d, len(d)


@probe("py.containers", lambda: (6,))
def set_ops(n):
    s = set()
    for i in range(n):
        s.add(i % 4)
    t = {1, 2, 9}
    return sorted(s & t), sorted(s | t), sorted(s - t), len(s), 3 in s


@probe("py.containers", lambda: (4,))
def tuple_ops(n):
    t = (n, n + 1, "x")
    u = t + (2.5,)
    return u, u[1:], len(u), u.count(n), t < (n, n + 2, "a")


@probe("py.containers", lambda: ("Hello", 3))
def string_ops(s, n):
    t = s.upper() + "-" + s[::-1] + "!" * n
    return t, len(t), t.split("-"), f"{n:03d}|{s!r}|{n / 7:.3f}", ",".join(str(i) for i in range(n)), s.startswith("He")


@probe("py.containers", lambda: (6,))
def comprehensions(n):
    sq = [i * i for i in range(n) if i % 2]
    d = {i: str(i) for i in range(3)}
    st = {i % 3 for i in range(n)}
    nested = [[i * j for j in range(3)] for i in range(3)]
    flat = [x for row in nested for x in row if x]
    return (
        sq,
        d,
        sorted(st),
        nested,
        flat,
        sum(i for i in range(n)),
        any(i > 4 for i in range(n)),
        all(i < 3 for i in range(n)),
    )


@probe("py.containers", lambda: (4,))
def comprehension_scope(n):
    i = 100
    lst = [i for i in range(n)]  # noqa: C416
    return i, lst


@probe("py.containers", lambda: (5,))
def sorting_keys_lambdas(n):
    data = [(i, (i * 7) % 5) for i in range(n)]
    return (
        sorted(data, key=lambda t: (t[1], -t[0])),
        max(data, key=lambda t: t[1]),
        list(map(lambda t: t[0] + t[1], data)),  # noqa: C417
        list(filter(lambda t: t[1] > 2, data)),
    )


@probe("py.containers", lambda: (4,))
def list_aliasing(n):
    a = [1, 2, 3]
    b = a
    b.append(n)
    c = a[:]
    c.append(99)
    nested = [[0] * 2] * 2
    nested[0][0] = 5
    return a, b is a, c, nested


@probe("py.containers", lambda: ([3, 1, 2], {"k": 1}))
def mutate_container_arguments(lst, d):
    lst.append(10)
    lst.sort()
    d["new"] = len(lst)
    d["k"] += 5
    return len(lst)


@probe("py.containers", lambda: (5,))
def list_of_varying_length(n):
    out = []
    i = 0
    while len(out) < n:
        if i % 3 != 0:
            out.append(i)
        i += 1
    return out


@probe("py.containers", lambda: (4,))
def itertools_functools(n):
    pairs = list(itertools.combinations(range(n), 2))
    prod = functools.reduce(lambda a, b: a * b, range(1, n + 1))
    acc = list(itertools.accumulate(range(n)))
    return pairs, prod, acc, list(itertools.chain([1], [2, 3]))


@probe("py.containers", lambda: (4,))
def namedtuple_use(n):
    P = namedtuple("P", "x y")  # noqa: PYI024
    p = P(n, n * 2)
    q = p._replace(x=1)
    return p.x + p.y, q, tuple(p)


# -------------------------------------------------------------------------------------------- functions


def _helper_pure(x, y=10, *args, k=1, **kw):
    return x + y * k + sum(args) + sum(kw.values())


@probe("py.functions", lambda: (2,))
def call_binding(n):
    t = (1, 2, 3)
    d = {"a": 5, "b": 6}
    return (
        _helper_pure(n),
        _helper_pure(n, 1),
        _helper_pure(n, k=3),
        _helper_pure(n, 1, *t),
        _helper_pure(n, **d),
        _helper_pure(*t, **d, k=2),
    )


@probe("py.functions", lambda: (10,))
def recursion_fib(n):
    def fib(k):
        return k if k < 2 else fib(k - 1) + fib(k - 2)

    return fib(n)


def _is_even(n):
    return True if n == 0 else _is_odd(n - 1)


def _is_odd(n):
    return False if n == 0 else _is_even(n - 1)


@probe("py.functions", lambda: (9,))
def mutual_recursion(n):
    return _is_even(n), _is_odd(n)


@probe("py.functions", lambda: (3,))
def closures_and_nonlocal(n):
    count = 0

    def bump(by):
        nonlocal count
        count += by
        return count

    def make_adder(k):
        return lambda x: x + k

    add5 = make_adder(5)
    r = [bump(i) for i in range(n)]
    return count, r, add5(n)


@probe("py.functions", lambda: (3,))
def late_binding_closures(n):
    fs = [lambda: i for i in range(n)]
    gs = [lambda i=i: i for i in range(n)]
    return [f() for f in fs], [g() for g in gs]


def _mutable_default(x, acc=[]):
    acc.append(x)
    return len(acc)


@probe("py.functions", lambda: (3,), reset=lambda: _mutable_default.__defaults__[0].clear())
def mutable_default_argument(n):
    return _mutable_default(n), _mutable_default(n), _mutable_default(n)


@probe("py.functions", lambda: (4,))
def higher_order(n):
    def apply(f, x, times):
        for _ in range(times):
            x = f(x)
        return x

    return apply(lambda v: v * 2, n, 3), apply(abs, -n, 1), apply(str, n, 1)


def _decorator(fn):
    @functools.wraps(fn)
    def wrapper(*a, **k):
        return fn(*a, **k) + 1000

    return wrapper


@_decorator
def _decorated(x):
    return x * 2


@probe("py.functions", lambda: (4,))
def decorated_callee(n):
    return _decorated(n), functools.partial(_helper_pure, 1, k=2)(n)


def _gen(n):
    for i in range(n):
        yield i * i
    yield -1


@probe("py.functions", lambda: (4,))
def generators(n):
    g = _gen(n)
    first = next(g)
    rest = list(g)

    def inner():
        x = yield 1
        yield x * 2

    c = inner()
    a = next(c)
    b = c.send(21)
    return first, rest, a, b, sum(_gen(n))


@probe("py.functions", lambda: (5,))
def generator_laziness(n):
    log = []

    def src():
        for i in range(n):
            log.append(i)
            yield i

    g = (x * 2 for x in src())
    a = next(g)
    b = next(g)
    return a, b, log  # only two items were pulled


_GLOBAL_COUNTER = 0


def _reset_counter():
    global _GLOBAL_COUNTER
    _GLOBAL_COUNTER = 0


@probe("py.functions", lambda: (3,), reset=_reset_counter, state=lambda: _GLOBAL_COUNTER)
def global_statement(n):
    global _GLOBAL_COUNTER
    for i in range(n):
        _GLOBAL_COUNTER += i + 1
    return _GLOBAL_COUNTER


@probe("py.functions", lambda: (3,))
def import_inside_function(n):
    import fractions
    from decimal import Decimal

    f = fractions.Fraction(n, 6) + fractions.Fraction(1, 3)
    return f.numerator, f.denominator, str(Decimal("0.1") + Decimal("0.2"))


# ---------------------------------------------------------------------------------------------- classes


class Vec:
    scale = 2

    def __init__(self, x, y):
        self.x, self.y = x, y

    def __add__(self, o):
        return Vec(self.x + o.x, self.y + o.y)

    def norm2(self):
        return self.x * self.x + self.y * self.y

    @property
    def scaled(self):
        return self.x * Vec.scale

    @staticmethod
    def zero():
        return Vec(0, 0)

    @classmethod
    def unit(cls):
        return cls(1, 0)


class Vec3(Vec):
    def __init__(self, x, y, z):
        super().__init__(x, y)
        self.z = z

    def norm2(self):
        return super().norm2() + self.z * self.z


@probe("py.classes", lambda: (3, 4))
def class_instances(a, b):
    v = Vec(a, b) + Vec.unit() + Vec.zero()
    w = Vec3(a, b, 12)
    v.x += 1
    return v.x, v.y, v.norm2(), v.scaled, w.norm2(), isinstance(w, Vec), type(w).__name__


@probe("py.classes", lambda: (Vec(1.0, 2.0), 3))
def mutate_object_argument(v, n):
    for i in range(n):
        v.x += v.y
    v.extra = n
    return v.x


def _vec_state(v):
    return (v.x, v.y, getattr(v, "extra", None))


@dataclasses.dataclass
class Particle:
    pos: float
    vel: float
    tags: list = dataclasses.field(default_factory=list)


@probe("py.classes", lambda: (3,))
def dataclass_use(n):
    p = Particle(0.0, 1.5)
    for i in range(n):
        p.pos += p.vel
        p.tags.append(i)
    q = dataclasses.replace(p, vel=0.0)
    return p.pos, p.tags, q == p, dataclasses.asdict(q)["vel"]


@probe("py.classes", lambda: (3,))
def class_defined_inside(n):
    class Acc:
        def __init__(self):
            self.total = 0

        def add(self, v):
            self.total += v
            return self

    a = Acc()
    a.add(n).add(n * 2)
    return a.total


class Stepper:
    def __init__(self, dt):
        self.dt = dt
        self.t = 0.0
        self.hist = []

    def step(self, n):
        for i in range(n):
            self.t += self.dt
            self.hist.append(self.t)
        return self.t


@probe("py.classes", lambda: (Stepper(0.25), 4))
def call_method_on_argument(s, n):
    r = s.step(n)
    return r, len(s.hist), s.hist[-1]


@probe("py.classes", lambda: (3,))
def dunder_protocols(n):
    class Box:
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            return self.items[i] * 10

        def __iter__(self):
            return iter(self.items)

        def __contains__(self, v):
            return v in self.items

        def __bool__(self):
            return bool(self.items)

    b = Box(list(range(n)))
    return len(b), b[1], [x for x in b], 2 in b, bool(Box([])), bool(b)  # noqa: C416


# ------------------------------------------------------------------------------------------- exceptions


@probe("py.exceptions", A10)
def try_except_finally(A, n):
    log = []
    try:
        log.append("try")
        x = A[n + 5]  # IndexError
        log.append("unreachable")
    except IndexError:
        log.append("index")
    except Exception:
        log.append("other")
    else:
        log.append("else")
    finally:
        log.append("finally")
    return log


@probe("py.exceptions", lambda: (3,))
def raise_and_catch_custom(n):
    class MyErr(Exception):
        pass

    def risky(k):
        if k == 2:
            raise MyErr("k=%d" % k)
        return k

    out = []
    for i in range(n + 1):
        try:
            out.append(risky(i))
        except MyErr as e:
            out.append(str(e))
    return out


@probe("py.exceptions", lambda: (3,))
def raise_propagates(n):
    if n == 3:
        raise ValueError("n is three")
    return n


@probe("py.exceptions", A10)
def raise_after_mutation(A, n):
    for i in range(n):
        A[i] = -1.0
        if i == 4:
            raise RuntimeError("stop")  # A[0..4] must already be -1, A[5..] untouched
    return 0


@probe("py.exceptions", A10)
def index_error_out_of_bounds(A, n):
    return A[n + 3]


@probe("py.exceptions", lambda: ({"a": 1},))
def key_error(d):
    return d["missing"]


@probe("py.exceptions", lambda: (3,))
def finally_overrides_return(n):
    def f():
        try:
            return 1
        finally:
            n2 = n * 2
            if n2 > 0:
                return 2

    return f()


class _Ctx:
    def __init__(self, log):
        self.log = log

    def __enter__(self):
        self.log.append("enter")
        return 7

    def __exit__(self, et, ev, tb):
        self.log.append("exit:" + (et.__name__ if et else "none"))
        return et is KeyError  # swallow KeyError only


@probe("py.exceptions", lambda: (3,))
def with_statement(n):
    log = []
    with _Ctx(log) as v:
        log.append(v + n)
    with _Ctx(log):
        raise KeyError("x")
    log.append("after")
    return log


@probe("py.exceptions", lambda: (3,))
def exception_in_loop_else(n):
    total = 0
    for i in range(n * 2):
        try:
            if i % 2:
                raise ZeroDivisionError
            total += i
        except ZeroDivisionError:
            total -= 1
            continue
        finally:
            total += 100
    return total


# ------------------------------------------------------------------------------------------------- misc


@probe("py.misc", lambda: (3, "x", 2.5, None, [1], (1,)))
def isinstance_dispatch(a, b, c, d, e, f):
    def kind(v):
        if v is None:
            return "none"
        if isinstance(v, bool):
            return "bool"
        if isinstance(v, int):
            return "int"
        if isinstance(v, float):
            return "float"
        if isinstance(v, str):
            return "str"
        if isinstance(v, (list, tuple)):
            return type(v).__name__
        return "?"

    return [kind(v) for v in (a, b, c, d, e, f, True)]


@probe("py.misc", lambda: (None, 4))
def optional_argument(x, n):
    if x is None:
        x = n * 2
    return x + 1


@probe("py.misc", lambda: (4,))
def returns_dict_and_string(n):
    return {"n": n, "sq": [i * i for i in range(n)], "name": "p%d" % n}


@probe("py.misc", lambda: (4,))
def returns_function_result_object(n):
    return Vec(n, n + 1).norm2(), str(Vec3(1, 2, 3).z)


@probe("py.misc", lambda: (4,))
def star_expressions(n):
    a = [1, 2]
    b = (3,)
    c = [*a, *b, n]
    d = {**{"x": 1}, "y": n}
    print(*c, sep="-")
    return c, d


@probe("py.misc", lambda: (3,))
def print_formatting(n):
    for i in range(n):
        print("i =", i, end=";")
    print()
    print(f"{n=} {n * 1.5:8.3f}")
    return n


@probe("py.misc", lambda: (4,))
def lambda_in_expression(n):
    return (lambda a, b=2: a**b)(n), (lambda *a: len(a))(1, 2, 3)


@probe("py.misc", lambda: (4,))
def slices_and_objects(n):
    s = slice(1, n)
    data = list(range(10))
    e = ...
    return data[s], data[-2:], data[s.start : s.stop : 2], e is Ellipsis, type(s).__name__


@probe("py.misc", lambda: (3,))
def async_await(n):
    import asyncio

    async def work(k):
        await asyncio.sleep(0)
        return k * 2

    async def main():
        return await asyncio.gather(*(work(i) for i in range(n)))

    return asyncio.run(main())


@probe("py.misc", lambda: (3,))
def eval_exec_locals(n):
    ns = {}
    exec("y = n_ * 3", {"n_": n}, ns)
    return eval("y + 1", ns), sorted(k for k in locals() if k in ("n", "ns"))
