# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Which passes and transformations fire when canonicalize runs over a corpus.

Usage (from a DaCe checkout root, with hpcagent_bench installed for --bench):
    python doc/design/cleanup/tools/fire_profile.py <out.json> [--suites poly,tsvc] [--bench all@llr40,all@scicomp40 --shard 3/16]
    python doc/design/cleanup/tools/fire_profile.py --merge <out.json> <part.json> ...

Every ``Pass`` subclass's ``apply_pass`` and every ``PatternTransformation`` subclass's ``apply`` is wrapped for the
run: a pass counts a call and a fire (a result other than None); a transformation counts an apply. Classes defined
but never called show up as zero, so the report also names the passes canonicalize never reaches. Nothing in DaCe
changes; the wrappers live in this process only.
"""

import argparse
import functools
import importlib
import json
import os
import pkgutil
import signal
import sys
import time
import traceback
from collections import Counter

# Run from the checkout root: the script's own folder comes first on sys.path, so put the checkout before it, or the
# installed dace is profiled instead of the tree under test.
sys.path.insert(0, os.getcwd())

import dace  # noqa: E402
from dace.transformation import pass_pipeline as ppl  # noqa: E402
from dace.transformation.transformation import PatternTransformation  # noqa: E402

calls: Counter = Counter()
fires: Counter = Counter()
seconds: Counter = Counter()
kernels_firing: dict[str, set[str]] = {}
current = ["?"]


def subclasses(base: type) -> list[type]:
    found, stack = [], [base]
    while stack:
        cls = stack.pop()
        for sub in cls.__subclasses__():
            found.append(sub)
            stack.append(sub)
    return found


def wrap(cls: type, method: str, is_pass: bool) -> None:
    original = cls.__dict__.get(method)
    if original is None:
        return
    name = f"{cls.__module__}.{cls.__qualname__}"

    @functools.wraps(original)
    def wrapper(self, *args, **kwargs):
        start = time.perf_counter()
        result = original(self, *args, **kwargs)
        seconds[name] += time.perf_counter() - start
        calls[name] += 1
        if not is_pass or result is not None:
            fires[name] += 1
            kernels_firing.setdefault(name, set()).add(current[0])
        return result

    setattr(cls, method, wrapper)


def import_all() -> None:
    for module in pkgutil.walk_packages(dace.transformation.__path__, "dace.transformation."):
        try:
            importlib.import_module(module.name)
        except Exception:  # an optional dependency missing: that module cannot run anyway
            pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--suites", default="poly,tsvc,tsvc25,automata")
    parser.add_argument("--sdfg", nargs="*", default=[])
    parser.add_argument("--bench", default="", help="hpcagent_bench selectors, comma-separated")
    parser.add_argument("--shard", default="0/1", help="i/n: run every n-th case from i")
    parser.add_argument("--merge", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=1200, help="seconds per kernel")
    args = parser.parse_args()
    if args.merge is not None:
        merge(args.out, args.merge)
        return
    import_all()
    from dace.transformation.passes.canonicalize.pipeline import canonicalize
    from tests.corpus import corpus_suite

    every_pass = [c for c in subclasses(ppl.Pass) if not c.__module__.startswith("tests")]
    every_xf = [c for c in subclasses(PatternTransformation) if not c.__module__.startswith("tests")]
    for cls in every_pass:
        wrap(cls, "apply_pass", True)
    for cls in every_xf:
        wrap(cls, "apply", False)

    suites = set(args.suites.split(",")) if args.suites else set()
    failures = {}
    cases = [(s, n) for s, n in corpus_suite.kernels() if s in suites]
    if args.bench:
        from hpcagent_bench.spec import KERNELS

        keys = sorted({k for selector in args.bench.split(",") for k in KERNELS.select_keys(selector)})
        cases += [("bench", k) for k in keys]

    def too_long(signum, frame):
        raise TimeoutError(f"over {args.limit} s")

    signal.signal(signal.SIGALRM, too_long)
    index, count = map(int, args.shard.split("/"))
    cases = cases[index::count]
    for suite, name in cases:
        if suite == "bench":
            current[0] = name
            signal.alarm(args.limit)
            try:
                canonicalize(bench_sdfg(name))
            except Exception as error:
                failures[name] = repr(error)[:300]
            signal.alarm(0)
            print(name, flush=True)
            continue
        current[0] = f"{suite}:{name}"
        signal.alarm(args.limit)
        try:
            ctx = corpus_suite.make(suite, name)
            corpus_suite.build(ctx, lambda s: canonicalize(s), "fire")
        except Exception as error:
            failures[current[0]] = repr(error)[:300]
        signal.alarm(0)
        print(current[0], flush=True)
    for path in args.sdfg:
        current[0] = path
        try:
            canonicalize(dace.SDFG.from_file(path))
        except Exception as error:
            failures[path] = repr(error)[:300] + traceback.format_exc()[-500:]
        print(path, flush=True)

    def row(cls: type) -> dict:
        name = f"{cls.__module__}.{cls.__qualname__}"
        return {
            "name": name,
            "calls": calls[name],
            "fires": fires[name],
            "seconds": round(seconds[name], 3),
            "kernels": len(kernels_firing.get(name, ())),
        }

    report = {
        "cases": len(cases) + len(args.sdfg),
        "failures": failures,
        "passes": sorted((row(c) for c in every_pass), key=lambda r: (r["fires"], r["calls"])),
        "transformations": sorted((row(c) for c in every_xf), key=lambda r: r["fires"]),
        "firing_kernels": {name: sorted(kernels) for name, kernels in kernels_firing.items()},
    }
    with open(args.out, "w") as out:
        json.dump(report, out, indent=1)


def bench_sdfg(key: str) -> dace.SDFG:
    """The first DaCe implementation of bench kernel ``key``, simplified (as tests/corpus/measure_parallelization)."""
    from hpcagent_bench.frameworks import Benchmark, DaceFramework

    framework = DaceFramework("dace_cpu")
    framework.set_datatype(None)
    implementations = framework.implementations(Benchmark(key))
    if not implementations:
        raise ValueError(f"{key}: no DaCe implementation")
    return implementations[0][0].to_sdfg(simplify=True)


def merge(out: str, parts: list[str]) -> None:
    """One report from the shards: counts and seconds add, kernel sets unite."""
    merged: dict = {"cases": 0, "failures": {}, "firing_kernels": {}}
    tables: dict[str, dict[str, dict]] = {"passes": {}, "transformations": {}}
    for path in parts:
        with open(path) as part:
            report = json.load(part)
        merged["cases"] += report["cases"]
        merged["failures"].update(report["failures"])
        for name, kernels in report.get("firing_kernels", {}).items():
            merged["firing_kernels"].setdefault(name, set()).update(kernels)
        for table in tables:
            for row in report[table]:
                into = tables[table].setdefault(
                    row["name"], {"name": row["name"], "calls": 0, "fires": 0, "seconds": 0}
                )
                for field in ("calls", "fires", "seconds"):
                    into[field] += row[field]
    for table, rows in tables.items():
        for row in rows.values():
            row["kernels"] = len(merged["firing_kernels"].get(row["name"], ()))
            row["seconds"] = round(row["seconds"], 3)
        merged[table] = sorted(rows.values(), key=lambda r: (r["fires"], r["calls"]))
    merged["firing_kernels"] = {k: sorted(v) for k, v in merged["firing_kernels"].items()}
    with open(out, "w") as handle:
        json.dump(merged, handle, indent=1)


if __name__ == "__main__":
    main()
