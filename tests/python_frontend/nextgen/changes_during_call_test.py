# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests for values that change during a call, because a function that the program calls assigns them.

The functions reach the object in ways that are hard to find in their source code, such as special methods and containers.
Each program must have the same results as in CPython, and leave the same values behind.
"""

import collections
import contextvars
import heapq
import json
import math
import operator
import random
import typing

import numpy as np
import pytest

import dace
from dace.frontend.python import call_analysis
from dace.sdfg.analysis.schedule_tree import treenodes as tn


class Part:
    def __init__(self, v):
        self.v = v


class Model:
    def __init__(self):
        self.scale = 2.0
        self.n = 1
        self.cur = np.full(4, 1.0)
        self.nxt = np.full(4, 5.0)
        self.part = Part(1.0)
        self.parts = [self.part, Part(2.0)]
        self.log = []

    def reset(self):
        self.scale = 2.0
        self.n = 1

    def __next__(self):
        self.scale += 1
        return 1

    def __iter__(self):
        return self

    def __len__(self):
        self.scale += 2
        return 3

    def __bool__(self):
        self.scale += 3
        return True

    def __add__(self, o):
        self.scale += 4
        return o

    def __eq__(self, o):
        self.scale += 5
        return True

    __hash__ = object.__hash__

    def __str__(self):
        self.scale += 6
        return "m"

    def __contains__(self, o):
        self.scale += 7
        return True

    def __call__(self, x):
        self.scale += 8
        return x

    def __enter__(self):
        self.scale += 10

    def __exit__(self, *a):
        self.scale += 11

    def __lt__(self, o):
        self.scale += 12
        return True

    def __neg__(self):
        self.scale += 13
        return 1.0

    def swap(self):
        self.cur, self.nxt = self.nxt, self.cur


class Enc(json.JSONEncoder):
    def default(self, o):
        MODEL.scale = 70.0
        return 1


class Mp(collections.UserDict):
    def __setitem__(self, k, v):
        MODEL.scale = 80.0


class GA:
    def __getattr__(self, n):
        if n != "foo":
            raise AttributeError(n)
        MODEL.scale += 9
        return 1.0


gg = GA()
MODEL = Model()
CONTEXT = contextvars.ContextVar("v")


def init():
    global MODEL
    MODEL = Model()
    CONTEXT.set(MODEL)


def cast(x):
    try:
        typing.cast(Model, MODEL).scale = x
    finally:
        pass


def choice(x):
    try:
        random.choice([MODEL]).scale = x
    finally:
        pass


def ctxvar(x):
    try:
        CONTEXT.get().scale = x
    finally:
        pass


def heap(x):
    try:
        l = []
        heapq.heappush(l, MODEL)
        l[0].scale = x
    finally:
        pass


def sdef(x):
    try:
        d = {}
        d.setdefault(1, []).append(MODEL)
        d[1][0].scale = x
    finally:
        pass


def dkw(x):
    try:
        dict(a=MODEL)["a"].scale = x
    finally:
        pass


def lapp(x):
    try:
        l = [1]
        list.append(l, MODEL)
        l[-1].scale = x
    finally:
        pass


def nxt(x):
    try:
        next(MODEL)
    finally:
        pass


def ln(x):
    try:
        len(MODEL)
    finally:
        pass


def boo(x):
    try:
        if MODEL:
            pass
    finally:
        pass


def add(x):
    try:
        MODEL + 1
    finally:
        pass


def eq(x):
    try:
        MODEL == 3
    finally:
        pass


def st(x):
    try:
        f"{MODEL}"
    finally:
        pass


def contains(x):
    try:
        3 in MODEL
    finally:
        pass


def cal(x):
    try:
        MODEL(3)
    finally:
        pass


def ga(x):
    try:
        gg.foo
    finally:
        pass


def wi(x):
    try:
        with MODEL:
            pass
    finally:
        pass


def so(x):
    try:
        sorted([MODEL, MODEL])
    finally:
        pass


def neg(x):
    try:
        -MODEL
    finally:
        pass


def opadd(x):
    try:
        operator.add(MODEL, 1)
    finally:
        pass


def enc(x):
    try:
        json.dumps(object(), cls=Enc)
    finally:
        pass


def upd(x):
    try:
        Mp().update(a=1)
    finally:
        pass


def forit(x):
    try:
        for i in MODEL:
            if i == 1:
                break
    finally:
        pass


def setitem(x):
    try:
        MODEL.__dict__["scale"] = x
    finally:
        pass


def replaced_part(x):
    try:
        MODEL.part = MODEL.parts[1]
        MODEL.part.v = x
    finally:
        pass


def p_swap(A, x):
    MODEL.swap()
    A += MODEL.cur
    MODEL.cur[0] = x
    MODEL.swap()
    A += MODEL.cur * 3


def p_swaploop(A, x):
    for i in range(3):
        A += MODEL.cur
        MODEL.swap()


def p_part(A, x):
    replaced_part(x)
    A += MODEL.parts[1].v


def p_direct(A, x):
    typing.cast(Model, MODEL).scale = x
    A *= MODEL.scale


def p_next(A, x):
    y = next(MODEL)
    A *= MODEL.scale


def p_addop(A, x):
    y = MODEL + 1
    A *= MODEL.scale


def p_if(A, x):
    if MODEL:
        A += 1
    A *= MODEL.scale


def two1(x):
    try:
        MODEL.part = MODEL.parts[1]
    finally:
        pass


def two2(x):
    try:
        MODEL.part.v = x
    finally:
        pass


def p_two(A, x):
    two1(x)
    two2(x)
    A += MODEL.parts[1].v


def p_typechange(A, x):
    settype(2.5)
    A *= MODEL.n


def settype(v):
    MODEL.n = v


def intoarr(v):
    try:
        MODEL.cur = np.full(4, 9.0)
    finally:
        pass


def p_newarr(A, x):
    intoarr(x)
    A[:] = MODEL.cur
    A += MODEL.cur.sum()


def objattr(v):
    try:
        MODEL.part = Part(v)
    finally:
        pass


def p_newobj(A, x):
    objattr(x)
    A += MODEL.part.v


def p_cast(A, x):
    cast(x)
    A *= MODEL.scale


def p_choice(A, x):
    choice(x)
    A *= MODEL.scale


def p_ctxvar(A, x):
    ctxvar(x)
    A *= MODEL.scale


def p_heap(A, x):
    heap(x)
    A *= MODEL.scale


def p_sdef(A, x):
    sdef(x)
    A *= MODEL.scale


def p_dkw(A, x):
    dkw(x)
    A *= MODEL.scale


def p_lapp(A, x):
    lapp(x)
    A *= MODEL.scale


def p_nxt(A, x):
    nxt(x)
    A *= MODEL.scale


def p_ln(A, x):
    ln(x)
    A *= MODEL.scale


def p_boo(A, x):
    boo(x)
    A *= MODEL.scale


def p_add(A, x):
    add(x)
    A *= MODEL.scale


def p_eq(A, x):
    eq(x)
    A *= MODEL.scale


def p_st(A, x):
    st(x)
    A *= MODEL.scale


def p_contains(A, x):
    contains(x)
    A *= MODEL.scale


def p_cal(A, x):
    cal(x)
    A *= MODEL.scale


def p_ga(A, x):
    ga(x)
    A *= MODEL.scale


def p_wi(A, x):
    wi(x)
    A *= MODEL.scale


def p_so(A, x):
    so(x)
    A *= MODEL.scale


def p_neg(A, x):
    neg(x)
    A *= MODEL.scale


def p_opadd(A, x):
    opadd(x)
    A *= MODEL.scale


def p_enc(A, x):
    enc(x)
    A *= MODEL.scale


def p_upd(A, x):
    upd(x)
    A *= MODEL.scale


def p_forit(A, x):
    forit(x)
    A *= MODEL.scale


def p_setitem(A, x):
    setitem(x)
    A *= MODEL.scale


PROGRAMS = [value for name, value in list(globals().items()) if name.startswith("p_")]


def _results(program):
    init()
    results = []
    for x in (5.0, 7.0):
        A = np.ones(4)
        program(A, x)
        results.append((A.tolist(), MODEL.scale, MODEL.cur.tolist()))
    return results


@pytest.mark.parametrize("function", PROGRAMS, ids=lambda function: function.__name__[2:])
def test_same_results_as_python(function):
    expected = _results(function)
    assert _results(dace.program(function)) == expected


class Keeper:
    def __init__(self):
        self.ref = np.zeros(4)

    def keep(self, A):
        self.ref = A

    def bump(self):
        self.ref += 1.0

    @dace.method
    def run(self, A: dace.float64[4], B: dace.float64[4]):
        self.keep(A)
        self.bump()
        B[:] = A * 2 + self.ref


def test_attribute_that_refers_to_an_argument():
    keeper = Keeper()
    keeper.ref = previous = np.full(4, 5.0)
    for value in (3.0, 4.0):
        A, B = np.full(4, value), np.zeros(4)
        keeper.run(A, B)
        assert np.all(A == value + 1) and np.all(B == 3 * (value + 1)) and np.all(previous == 5)
        assert keeper.ref is A


LIMIT = 2.0


def tasklet_statement(target, value):
    with dace.tasklet:
        x << value
        y >> target[0]
        y = math.sqrt(x) + x


def tasklet_map(target, value):
    @dace.map
    def scaled(i: _[0:4]):
        x << value
        y >> target[i]
        y = x * 2


def map_scope(target, value):
    @dace.mapscope
    def scaled(i: _[0:4]):
        target[i] = value * 2 + i


@pytest.mark.parametrize("function", [tasklet_statement, tasklet_map, map_scope])
def test_explicit_dataflow_changes_nothing(function):
    """Memlets such as ``x << value`` are not operators of Python objects, and tasklets do not run Python code."""

    @dace.program
    def program(A: dace.float64[4]):
        function(A, 4.0)
        A += LIMIT

    tree = program.to_schedule_tree()
    assert not any(isinstance(node, tn.PythonCallbackNode) for node in tree.preorder_traversal())
    A = np.zeros(4)
    program(A)
    expected = {tasklet_statement: [8, 2, 2, 2], tasklet_map: [10] * 4, map_scope: [10, 11, 12, 13]}
    assert A.tolist() == expected[function]


def test_error_in_analysis(monkeypatch):
    """If the analysis fails, all values are read again."""

    def fail(*args, **kwargs):
        raise RecursionError

    expected = _results(p_cast)
    monkeypatch.setattr(call_analysis.CallAnalysis, "_uses_of_function", fail)
    assert _results(dace.program(p_cast)) == expected


def test_installed_package():
    """The source code of packages that do not belong to the program is not analyzed."""
    pandas = pytest.importorskip("pandas")

    def report(A):
        print(pandas.DataFrame({"a": A}).describe().shape)

    @dace.program
    def program(A: dace.float64[4]):
        A += 1.0
        report(A)
        A += 1.0

    A = np.zeros(4)
    program(A)
    assert np.all(A == 2)


if __name__ == "__main__":
    pytest.main([__file__])
