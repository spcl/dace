"""Run probe modules, one subprocess per probe (so a crash or hang in generated code cannot take the suite down).

    python run_probes.py probes_python probes_numpy probes_callbacks      # all probes, new frontend
    python run_probes.py probes_python -k closure                         # name filter
    python run_probes.py probes_python --classic                          # classic frontend, for comparison
    python run_probes.py probes_python --fallback                         # as users run it (see below)
    python run_probes.py probes_python -j 2 -o results.jsonl
    python run_probes.py probes_numpy -k view --compare earlier.jsonl     # report changes since an earlier run

Probes run with ``frontend.strict_fallback``: a program that cannot be compiled is ``rejected``. With ``--fallback``, the
Python interpreter runs such a program instead, which is the default behavior of DaCe.

``--compare`` takes a result file that an earlier run has written with ``-o``. Every probe that ran and whose status or
number of callbacks differs from that file is printed. The exit code is 1 if a probe that is ``ok`` in the file is not
``ok`` anymore.
"""

import argparse
import concurrent.futures as cf
import importlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run_one(mod, name, classic, timeout, fallback=False):
    cmd = [sys.executable, os.path.join(HERE, "harness.py"), mod, name] + (["classic"] if classic else [])
    env = dict(
        os.environ,
        PYTHONPATH=HERE + os.pathsep + os.environ.get("PYTHONPATH", ""),
        OMP_NUM_THREADS="2",
        DACE_frontend_strict_fallback="0" if fallback else "1",
        DACE_frontend_strict_python="1",
    )
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return {"name": name, "status": "crash", "problems": ["timeout after %ds" % timeout]}
    marker = cp.stdout.rfind("@@RESULT@@")
    if marker < 0:
        tail = (cp.stderr or cp.stdout)[-500:]
        return {
            "name": name,
            "status": "crash",
            "problems": ["process exited with code %d" % cp.returncode, " ".join(tail.split())[-400:]],
        }
    return json.loads(cp.stdout[marker + len("@@RESULT@@") :])


def collect(modules):
    """Imports probe modules and returns (module, probe name) for the probes that each of them defines."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import harness

    jobs = []
    for module in modules:
        importlib.import_module(module)
        jobs += [(module, name) for name, p in harness.REGISTRY.items() if p.func.__module__ == module]
    return jobs


def load_results(path):
    """Reads a JSON-lines file of results into a dictionary by probe name. The last result of a probe counts."""
    with open(path) as f:
        return {r["name"]: r for r in map(json.loads, filter(str.strip, f))}


def compare(baseline, results):
    """Prints the differences between two dictionaries of results. Returns the names of the probes that regressed."""
    regressed, changed = [], 0
    for name, new in sorted(results.items()):
        old = baseline.get(name)
        if old is None:
            print("NEW        %-50s %s" % (name, new["status"]))
            continue
        if "skipped" in (old["status"], new["status"]):
            continue  # depends on the installed packages
        status = (old["status"], new["status"])
        callbacks = (old.get("callbacks"), new.get("callbacks"))
        if status[0] == status[1] and callbacks[0] == callbacks[1]:
            continue
        changed += 1
        if status[0] == "ok" and status[1] != "ok":
            regressed.append(name)
            label = "REGRESSED"
        else:
            label = "FIXED" if status[1] == "ok" and status[0] != "ok" else "CHANGED"
        print("%-10s %-50s status %s -> %s, callbacks %s -> %s" % ((label, name) + status + callbacks))
    print("COMPARED %d probes: %d changed, %d regressed" % (len(results), changed, len(regressed)))
    return regressed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modules", nargs="+")
    ap.add_argument("-k", default="")
    ap.add_argument("-j", type=int, default=2)
    ap.add_argument("-o", default="results.jsonl")
    ap.add_argument("--classic", action="store_true")
    ap.add_argument(
        "--fallback",
        action="store_true",
        help="let CPython run programs that cannot be compiled, instead of counting them as rejected",
    )
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--compare", metavar="BASELINE", help="JSON-lines file of an earlier run to compare with")
    a = ap.parse_args()

    baseline = load_results(a.compare) if a.compare else None
    jobs = [(m, n) for m, n in collect(a.modules) if a.k in n]
    import harness

    cats = {n: harness.REGISTRY[n].category for _, n in jobs}

    counts, results = {}, {}
    with open(a.o, "a") as out, cf.ThreadPoolExecutor(a.j) as ex:
        futs = {ex.submit(run_one, m, n, a.classic, a.timeout, a.fallback): (m, n) for m, n in jobs}
        for f in cf.as_completed(futs):
            m, n = futs[f]
            r = f.result()
            r.setdefault("category", cats[n])
            r["module"] = m
            r["frontend"] = "classic" if a.classic else "nextgen"
            out.write(json.dumps(r, default=str) + "\n")
            out.flush()
            results[n] = r
            counts[r["status"]] = counts.get(r["status"], 0) + 1
            print(
                "%-12s %-34s cb=%-2s %s"
                % (r["status"], n, r.get("callbacks", "?"), "; ".join(r.get("problems", []))[:170]),
                flush=True,
            )
    print("TOTAL", len(jobs), counts)
    if baseline is not None and compare(baseline, results):
        sys.exit(1)


if __name__ == "__main__":
    main()
