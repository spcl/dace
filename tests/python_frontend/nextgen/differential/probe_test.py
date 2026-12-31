"""pytest entry point for the probe suite: one test per probe, each run in its own subprocess so that a crash
or hang in generated code fails one test instead of the session.

    pytest probe_test.py                            # everything (about 11 minutes with two jobs of run_probes.py, longer here)
    pytest probe_test.py -k "rv_"                   # only the probes derived from code reading
    PROBE_FRONTEND=classic pytest probe_test.py     # same probes through the classic frontend

``expected_failures.txt`` lists the probes that are known to fail, with their status and the work package of
``doc/frontend/fix-plan.md`` that owns them. They are strict expected failures: a probe that starts to pass fails the
run until its line is deleted. Only the status ``flaky`` (a data race) allows both outcomes.
"""

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness  # noqa: E402
from run_probes import collect, run_one  # noqa: E402

MODULES = [
    "probes_python",
    "probes_numpy",
    "probes_callbacks",
    "probes_reviewers",
    "probes_findings",
    "probes_split_python",
    "probes_split_numpy",
    "probes_split_callbacks",
    "probes_integration",
]
CLASSIC = os.environ.get("PROBE_FRONTEND", "nextgen") == "classic"
TIMEOUT = 150


def read_expected_failures():
    """Returns {probe name: (status, owner)} from ``expected_failures.txt``."""
    result = {}
    with open(os.path.join(HERE, "expected_failures.txt")) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if line:
                name, status, owner = line.split()
                assert name not in result, 'duplicate line for probe "%s"' % name
                result[name] = (status, owner)
    return result


EXPECTED_FAILURES = read_expected_failures()
PROBES = collect(MODULES)


def _cases():
    for module, name in PROBES:
        marks = []
        if name in EXPECTED_FAILURES and not CLASSIC:
            status, owner = EXPECTED_FAILURES[name]
            marks.append(pytest.mark.xfail(strict=status != "flaky", reason="%s, owner: %s" % (status, owner)))
        category = harness.REGISTRY[name].category.replace(".", "_")
        yield pytest.param(module, name, marks=marks, id="%s.%s" % (category, name))


def test_expected_failures_exist():
    """A line for a probe that was renamed or removed would otherwise be ignored."""
    assert set(EXPECTED_FAILURES) <= {name for _, name in PROBES}


@pytest.mark.parametrize("module,name", list(_cases()))
def test_probe(module, name):
    r = run_one(module, name, CLASSIC, timeout=TIMEOUT)
    if r["status"] == "skipped":
        pytest.skip("; ".join(r["problems"]))
    assert r["status"] == "ok", "%s: %s" % (r["status"], "; ".join(r.get("problems", [])))
