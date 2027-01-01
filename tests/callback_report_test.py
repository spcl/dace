# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests of the report that compares the generated callbacks of both Python frontends."""

import importlib.util
import json
import os
import pathlib
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from typing import Any

import pytest

from tests import callback_report

ROOT = pathlib.Path(__file__).parent.parent

PROGRAMS = """
import os
import warnings

import numpy as np
import pytest

import dace

warnings.simplefilter("ignore")


def keep_undecorated(function):
    return function


@keep_undecorated
def unknown(value):
    print(value)


@dace.program
def nested(a: dace.float64[4]):
    unknown(a)
    a[0] = 1


@dace.program
def shared(a: dace.float64[4]):
    for _ in range(3):  # Runs several times, but is generated once
        unknown(a)


@dace.program
def two_calls(a: dace.float64[4]):
    unknown(a)
    unknown(a)
    nested(a)


@dace.program
def generator(a: dace.float64[4]):
    yield a[0]


@pytest.mark.parametrize("index", range(2))
def test_shared(index):
    shared(np.ones(4))


def test_two_calls():
    two_calls.to_sdfg()


def test_without_program():
    pass


def test_generator():
    try:
        generator(np.ones(4))
    except Exception:
        pass


@pytest.mark.xfail
def test_expected_failure():
    assert False


@pytest.mark.skip
def test_skipped():
    pass


def test_failure():
    assert os.environ["DACE_frontend_use_nextgen"] == "1"
"""


def record(folder: pathlib.Path, use_nextgen: int, *options: str) -> dict[str, dict[str, Any]]:
    """Runs the programs above with one frontend, and returns the records by the name of the test."""
    (folder / "programs_test.py").write_text(PROGRAMS)
    path = folder / f"{use_nextgen}.jsonl"
    path.write_text("results of a previous run")
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]),
        "DACE_frontend_use_nextgen": str(use_nextgen),
        "DACE_frontend_strict_fallback": "0",
        callback_report.VARIABLE: str(path),
    }
    command = [sys.executable, "-m", "pytest", "-p", "tests.conftest", "--rootdir=.", *options, "programs_test.py"]
    process = subprocess.run(command, cwd=folder, env=environment, capture_output=True, text=True)
    assert process.returncode == 1 - use_nextgen, process.stdout + process.stderr
    records = [json.loads(line) for line in path.read_text().splitlines()]
    return {each["test"].partition("::")[2]: each for each in records}


@pytest.mark.parametrize("options", [(), ("-n", "2")], ids=["serial", "xdist"])
def test_recording(tmp_path: pathlib.Path, options: tuple[str, ...]):
    if options and importlib.util.find_spec("xdist") is None:
        pytest.skip("pytest-xdist is not installed")
    classic, nextgen = (record(tmp_path, frontend, *options) for frontend in (0, 1))

    assert len(classic) == len(nextgen) == 8
    for name, count in {"test_shared[0]": 1, "test_shared[1]": 1, "test_without_program": 0}.items():
        assert classic[name]["callbacks"] == nextgen[name]["callbacks"] == count
    # The new frontend creates one callback for adjacent statements
    assert classic["test_two_calls"]["callbacks"] == 3
    assert nextgen["test_two_calls"]["callbacks"] == 2
    (program,) = nextgen["test_two_calls"]["programs"]
    assert program["program"].endswith("two_calls")
    assert all(reason.startswith("[detected-callback]") for reason in program["callbacks"])
    assert all(reason.startswith("call of unknown") for reason in classic["test_two_calls"]["programs"][0]["callbacks"])

    assert "error" in classic["test_generator"]["programs"][0]
    assert "interpreted" in nextgen["test_generator"]["programs"][0]
    assert [classic[name]["outcome"] for name in ("test_expected_failure", "test_skipped", "test_failure")] == [
        "xfailed",
        "skipped",
        "failed",
    ]
    assert nextgen["test_failure"]["outcome"] == "passed"
    assert {each["frontend"] for each in nextgen.values()} == {"nextgen"}


def _write_tests(path: str, worker: int) -> None:
    recorder = callback_report.CallbackRecorder(path)
    for index in range(100):
        recorder.pytest_runtest_logstart(f"{worker}")
        recorder._programs[0, 0] = {"program": "p", "callbacks": ["reason" * 2000]}
        recorder.pytest_runtest_logfinish(f"{worker}-{index}")


def test_processes_share_file(tmp_path: pathlib.Path):
    path = tmp_path / "results.jsonl"
    with ProcessPoolExecutor(4) as processes:
        list(processes.map(_write_tests, [str(path)] * 4, range(4)))
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len({each["test"] for each in records}) == len(records) == 400


def test_xdist_processes(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """The main process of pytest-xdist removes old results, and only its workers record new ones."""
    monkeypatch.setattr(callback_report.CallbackRecorder, "install", lambda self: None)
    path = tmp_path / "results.jsonl"
    path.write_text("old")
    registered = []
    process = {
        "option": SimpleNamespace(numprocesses=2),
        "pluginmanager": SimpleNamespace(register=lambda plugin, name: registered.append(plugin)),
    }
    monkeypatch.setenv(callback_report.VARIABLE, str(path))
    callback_report.configure(SimpleNamespace(**process))
    assert not registered and not path.exists()
    assert callback_report.VARIABLE in os.environ  # The workers inherit it

    path.write_text("result of another worker")
    callback_report.configure(SimpleNamespace(**process, workerinput={}))
    assert [recorder.path for recorder in registered] == [str(path)]
    assert path.exists()
    assert callback_report.VARIABLE not in os.environ


# The report


def _test(name: str, outcome: str = "passed", **programs: Any) -> dict[str, Any]:
    records = []
    for program, result in programs.items():
        details = result if isinstance(result, dict) else {"callbacks": result}
        records.append({"program": program, "callbacks": [], **details})
    return {"test": name, "outcome": outcome, "programs": records}


@pytest.fixture
def run(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> Callable[..., tuple[int, str]]:
    def run_report(classic: list[dict], nextgen: list[dict], *options: str) -> tuple[int, str]:
        paths = [tmp_path / "classic.jsonl", tmp_path / "nextgen.jsonl"]
        for path, records in zip(paths, (classic, nextgen)):
            path.write_text("".join(json.dumps(each) + "\n" for each in records))
        code = callback_report.main([*map(str, paths), *options])
        return code, "".join(capsys.readouterr())

    return run_report


def _sections(output: str) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for part in output.split("\n=== ")[1:]:
        title, _, content = part.partition(" ===\n")
        result[title.partition(":")[0]] = content.splitlines()
    return result


def _totals(output: str) -> dict[str, int]:
    lines = [line.rpartition(":") for line in _sections(output)["Totals"] if line]
    return {label: int(value) for label, _, value in lines}


CLASSIC = [
    _test("equal", p=["call of f"]),
    _test("more", p=["call of f"], q=[]),
    _test("fewer", p=["call of f", "call of f"]),
    _test("both", p=["call of f"], q=[]),
    _test("fallback", p=["call of f"] * 5),
    _test("rejected", p={"error": "DaceSyntaxError"}),
    _test("broken", "failed", p=[]),
    _test("skipped", "skipped"),
    _test("missing"),
]
NEXTGEN = [
    _test("equal", p=["[a] f"]),
    _test("more", p=["[a] f", "[b]\n g", "[b]\n g"], q=[]),
    _test("fewer", p=["[a] f"]),
    _test("both", p=[], q=["[c] h"]),
    _test("fallback", p={"interpreted": "SyntaxError: x"}),
    _test("rejected", p=["[a] f"]),
    _test("broken", p=["[a] f"]),
    _test("skipped", "skipped"),
]


def test_report(run: Callable[..., tuple[int, str]]):
    code, output = run(CLASSIC, NEXTGEN)
    assert code == 0
    sections = _sections(output)
    assert sections["Tests that pass with one frontend and fail with the other"] == [
        "broken",
        "    classic failed, new passed",
    ]
    assert sections["Tests with other differences between the outcomes"] == [
        "missing",
        "    classic passed, new not run",
    ]
    assert sections["Programs that only one frontend compiles"] == [
        "rejected",
        "    p: rejected by the classic frontend",
    ]
    assert sections["Programs with MORE callbacks in the new frontend, both frontends pass"] == [
        "fallback",
        "    p: classic 5 (passed), new entire program in Python (passed)",
        "        classic: 5 x call of f",
        "        new: runs in the Python interpreter: SyntaxError: x",
        "more",
        "    p: classic 1 (passed), new 3 (passed)",
        "        classic: call of f",
        "        new: [a] f",
        "        new: 2 x [b] g",
        "both",
        "    q: classic 0 (passed), new 1 (passed)",
        "        new: [c] h",
    ]
    fewer = sections["Programs with FEWER callbacks in the new frontend, both frontends pass"]
    assert [line for line in fewer if not line.startswith(" ")] == ["fewer", "both"]
    totals = _totals(output)
    assert totals["Tests compared"] == 6
    assert totals["Tests with equal numbers of callbacks"] == 2
    assert totals["Tests with MORE callbacks in the new frontend, both frontends pass"] == 3
    assert totals["Tests with FEWER callbacks in the new frontend, both frontends pass"] == 2
    assert totals["Tests that only one frontend can run (not compared)"] == 2
    assert totals["Callbacks of the classic frontend"] == 10
    assert totals["Callbacks of the new frontend"] == 6
    assert totals["Programs that run entirely in Python, new frontend"] == 1


def test_different_number_of_parses(run: Callable[..., tuple[int, str]]):
    """If a frontend parses a program again instead of using its cache, its callbacks do not count twice."""
    twice = _test("test", p=["[a] f"])
    twice["programs"] *= 2
    _, output = run([_test("test", p=["call of f"])], [twice])
    assert _totals(output)["Tests with equal numbers of callbacks"] == 1
    assert _totals(output)["Callbacks of the new frontend"] == 1


def test_options(run: Callable[..., tuple[int, str]], tmp_path: pathlib.Path):
    summary = tmp_path / "summary.md"
    summary.write_text("Existing\n")
    code, output = run(CLASSIC, NEXTGEN, "--fail-on-more", "--limit", "1", "--markdown", str(summary))
    assert code == 1
    assert sum(line == "... and 2 more" for line in output.splitlines()) == 1
    text = summary.read_text()
    assert text.startswith("Existing\n## Python callbacks")
    assert (
        r"| fallback | p | 5 (passed) | entire program in Python (passed) | runs in the Python interpreter: SyntaxError: x |"
        in text
    )
    assert "... and 2 more" in text

    assert run(CLASSIC, CLASSIC, "--fail-on-more")[0] == 0


def test_probes(run: Callable[..., tuple[int, str]]):
    def probe(name: str, status: str, *reasons: str) -> dict[str, Any]:
        return {"name": name, "status": status, "callbacks": len(reasons), "callback_reasons": list(reasons)}

    classic = [probe("a", "ok", "[?]  | "), probe("b", "wrong"), probe("c", "rejected")]
    nextgen = [probe("a", "ok"), probe("b", "ok", "[x] y | z"), {"name": "c", "status": "crash"}]
    code, output = run(classic, nextgen)
    assert code == 0
    sections = _sections(output)
    assert sections["Tests that pass with one frontend and fail with the other"] == ["b", "    classic wrong, new ok"]
    assert sections["Tests with other differences between the outcomes"] == ["c", "    classic rejected, new crash"]
    assert sections["Programs with MORE callbacks in the new frontend, both frontends pass"] == []
    assert sections["Programs with MORE callbacks in the new frontend, at least one does not pass"][:2] == [
        "b",
        "    b: classic 0 (wrong), new 1 (ok)",
    ]
    totals = _totals(output)
    assert totals["Tests with MORE callbacks in the new frontend, both frontends pass"] == 0
    assert totals["Tests with MORE callbacks in the new frontend, at least one does not pass"] == 1
    # The classic frontend can have fewer callbacks because its result is wrong
    assert run(classic, nextgen, "--fail-on-more")[0] == 0
    assert (
        "        classic: (no reason)"
        in sections["Programs with FEWER callbacks in the new frontend, both frontends pass"]
    )


@pytest.mark.parametrize(
    "classic, nextgen, message",
    [
        ([], [_test("a")], "contains no results"),
        ([{"unknown": 1}], [_test("a")], "line 1"),
        ([_test("a")], [_test("b")], "No test ran with both frontends"),
    ],
)
def test_invalid_files(run: Callable[..., tuple[int, str]], classic: list[dict], nextgen: list[dict], message: str):
    code, output = run(classic, nextgen)
    assert code == 2
    assert message in output


def test_missing_file(capsys: pytest.CaptureFixture[str]):
    assert callback_report.main(["does_not_exist.jsonl", "does_not_exist.jsonl"]) == 2
    assert "Cannot read" in capsys.readouterr().err


if __name__ == "__main__":
    pytest.main([__file__])
