"""Probe harness: run a Python function through DaCe's frontend and through CPython, compare everything
observable (return value, mutated arguments, stdout, declared global state, exception type).

A probe is a plain Python function registered with ``@probe``. It is *not* decorated with ``@dace.program``
in the source, so the same function object is run by CPython (the oracle) and compiled by DaCe.

    @probe('py.control', lambda: (np.arange(10.0), 10))
    def loop_else(A, n): ...

Options:
    calls=N            call the program N times (argument factory is called with the call index if it takes one)
    before=f(i)        run before call i (e.g. change a global between calls)
    reset=f()          reset module state; run before the CPython pass and again before the DaCe pass
    state=f()          return extra observable state (globals, logs) to compare after all calls
    requires='pkg'     skip the probe if this package is not installed; a function instead of a name returns the
                       reason for which the result of CPython cannot be compared, or None
    program=f()        build the callable to run on the DaCe side, instead of ``dace.program(probe)``. For programs
                       that CPython cannot run (explicit tasklets, legacy syntax, hand-written SDFGs): the probe
                       itself then states the expected behaviour in plain Python
"""

import contextlib
import copy
import importlib.util
import inspect
import io
import json
import math
import os
import re
import sys
import time
import traceback
import warnings

import numpy as np

REGISTRY = {}


class Probe:
    def __init__(self, func, category, args, calls, before, reset, state, note, requires=None, program=None):
        self.func, self.category, self.args = func, category, args
        self.calls, self.before, self.reset, self.state, self.note = calls, before, reset, state, note
        self.requires, self.program = requires, program
        self.name = func.__name__


def probe(
    category, args=lambda: (), calls=1, before=None, reset=None, state=None, note="", requires=None, program=None
):
    def deco(func):
        REGISTRY[func.__name__] = Probe(func, category, args, calls, before, reset, state, note, requires, program)
        return func

    return deco


def _make_args(p, i):
    try:
        if len(inspect.signature(p.args).parameters) >= 1:
            return p.args(i)
    except (TypeError, ValueError):
        pass
    return p.args()


def _norm(v):
    """Normalize a value for comparison: numpy scalars and 1-element arrays become Python scalars."""
    if isinstance(v, np.ndarray):
        if v.dtype == object:
            return [_norm(x) for x in v.tolist()]
        if v.size == 1 and v.ndim <= 1:
            return _norm(v.reshape(-1)[0])
        return v
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, tuple):
        return [_norm(x) for x in v]
    if isinstance(v, list):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    if isinstance(v, (set, frozenset)):
        return sorted(_norm(x) for x in v)
    return v


def same(a, b):
    a, b = _norm(a), _norm(b)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        try:
            a, b = np.asarray(a), np.asarray(b)
            if a.shape != b.shape:
                return False
            if a.dtype.kind in "fc" or b.dtype.kind in "fc":
                return bool(np.allclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True))
            return bool(np.array_equal(a, b))
        except Exception:
            return False
    if isinstance(a, bool) or isinstance(b, bool):  # C++ stores a truth value as 0 or 1
        return isinstance(a, (bool, int)) and isinstance(b, (bool, int)) and int(a) == int(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, float) or isinstance(b, float):
            if math.isnan(a) and math.isnan(b):
                return True
            return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
        return a == b
    if isinstance(a, complex) or isinstance(b, complex):
        try:
            return abs(complex(a) - complex(b)) < 1e-9
        except Exception:
            return False
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if type(a) is type(b) and hasattr(a, "__dict__") and type(a).__eq__ is object.__eq__:
        return same(vars(a), vars(b))  # plain objects: compare attributes
    try:
        return bool(a == b)
    except Exception:
        return False


def _short(v, n=160):
    try:
        s = repr(_norm(v))
    except Exception:
        s = "<unrepr %s>" % type(v).__name__
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n] + "..."


def _run(p, call):
    """Run all calls of a probe with ``call(*args)``; return list of per-call observations plus final state."""
    if p.reset:
        p.reset()
    obs = []
    for i in range(p.calls):
        if p.before:
            p.before(i)
        args = _make_args(p, i)
        out = io.StringIO()
        rec = {}
        try:
            with contextlib.redirect_stdout(out):
                rec["ret"] = call(*args)
        except BaseException as e:  # noqa
            if isinstance(e, KeyboardInterrupt):
                raise
            rec["exc"] = type(e).__name__
            rec["exc_msg"] = " ".join(str(e).split())[:300]
            rec["tb"] = traceback.format_exc()[-1500:]
        rec["args"] = args
        rec["stdout"] = out.getvalue()
        obs.append(rec)
    final = None
    if p.state:
        try:
            final = copy.deepcopy(p.state())
        except Exception as e:
            final = "state() failed: %r" % (e,)
    return obs, final


def run_probe(name, nextgen=True):
    # Without strict mode, a program that cannot be compiled runs in CPython, which would hide the failure
    os.environ.setdefault("DACE_frontend_strict_fallback", "1")
    # Slices out of range would access other memory, so that the result of a probe would differ between runs, and
    # probes expect the exceptions of Python for divisions by zero
    os.environ.setdefault("DACE_frontend_strict_python", "1")
    import dace

    dace.Config.set("frontend", "use_nextgen", value=nextgen)
    p = REGISTRY[name]
    res = {"name": name, "category": p.category, "note": p.note}

    if callable(p.requires):
        reason = p.requires()
    elif p.requires and importlib.util.find_spec(p.requires) is None:
        reason = "%s is not installed" % p.requires
    else:
        reason = None
    if reason is not None:
        res.update(status="skipped", problems=[reason], callbacks=0)
        return res

    py_obs, py_state = _run(p, p.func)

    t0 = time.time()
    prog = p.program() if p.program else dace.program(p.func)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        d_obs, d_state = _run(p, prog)
    res["seconds"] = round(time.time() - t0, 1)

    cb_msgs = [str(x.message) for x in w if "creating callback" in str(x.message)]
    res["callbacks"] = len(cb_msgs)
    reasons = []
    for m in cb_msgs:
        r = re.search(r"reason: \[([^\]]+)\]\s*(.*)", m)
        c = re.search(r"code: (.*)", m)
        reasons.append(
            "[%s] %s | %s" % (r.group(1) if r else "?", (r.group(2) if r else "")[:90], (c.group(1) if c else "")[:70])
        )
    res["callback_reasons"] = reasons
    res["interpreted"] = any(
        "Python interpreter runs the entire program" in " ".join(str(x.message).split()) for x in w
    )
    res["other_warnings"] = sorted(
        {" ".join(str(x.message).split())[:160] for x in w if "creating callback" not in str(x.message)}
    )[:5]

    problems = []
    status = "ok"
    for i, (a, b) in enumerate(zip(py_obs, d_obs)):
        tag = "call %d: " % i if p.calls > 1 else ""
        if "exc" in a and "exc" in b:
            if a["exc"] != b["exc"]:
                status = max_status(status, "exc-mismatch")
                problems.append(
                    "%sCPython raises %s, DaCe raises %s: %s" % (tag, a["exc"], b["exc"], b["exc_msg"][:160])
                )
        elif "exc" in a:
            status = max_status(status, "wrong")
            problems.append(
                "%sCPython raises %s(%s) but DaCe returned %s"
                % (tag, a["exc"], a["exc_msg"][:60], _short(b.get("ret")))
            )
            continue
        elif "exc" in b:
            status = max_status(status, "rejected")
            problems.append("%sDaCe raised %s: %s" % (tag, b["exc"], b["exc_msg"][:260]))
            res["traceback_tail"] = b["tb"][-900:]
            continue
        elif not same(a["ret"], b["ret"]):
            status = max_status(status, "wrong")
            problems.append("%sreturn: CPython %s, DaCe %s" % (tag, _short(a["ret"]), _short(b["ret"])))
        for k, (x, y) in enumerate(zip(a["args"], b["args"])):
            if not same(x, y):
                status = max_status(status, "wrong")
                problems.append("%sargument %d after call: CPython %s, DaCe %s" % (tag, k, _short(x), _short(y)))
        if a["stdout"] != b["stdout"]:
            status = max_status(status, "wrong")
            problems.append("%sstdout: CPython %r, DaCe %r" % (tag, a["stdout"][:120], b["stdout"][:120]))
    if p.state and status != "rejected" and not same(py_state, d_state):
        status = max_status(status, "wrong")
        problems.append("state: CPython %s, DaCe %s" % (_short(py_state), _short(d_state)))
    res["status"] = status
    res["problems"] = problems
    res["cpython"] = "; ".join((("raises " + o["exc"]) if "exc" in o else _short(o["ret"], 80)) for o in py_obs)[:200]
    return res


_ORDER = ["ok", "exc-mismatch", "rejected", "wrong"]


def max_status(a, b):
    return a if _ORDER.index(a) >= _ORDER.index(b) else b


if __name__ == "__main__":
    # child mode: python harness.py <module> <probe> [classic]
    import importlib

    mod, name = sys.argv[1], sys.argv[2]
    import harness as _h  # the probes register into the importable module, not into __main__

    importlib.import_module(mod)
    try:
        r = _h.run_probe(name, nextgen=(len(sys.argv) < 4 or sys.argv[3] != "classic"))
    except BaseException as e:  # harness-level failure (should not happen)
        r = {"name": name, "status": "harness-error", "problems": [repr(e)[:300], traceback.format_exc()[-800:]]}
    sys.stdout.flush()
    print("\n@@RESULT@@" + json.dumps(r, default=str))
