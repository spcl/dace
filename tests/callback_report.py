# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Compares the results of tests, and the number of generated Python callbacks, between the two Python frontends.

Record the same tests with each frontend, then print the report::

    DACE_TESTING_CALLBACK_REPORT=classic.jsonl DACE_frontend_use_nextgen=0 pytest tests/numpy
    DACE_TESTING_CALLBACK_REPORT=nextgen.jsonl DACE_frontend_use_nextgen=1 pytest tests/numpy
    python tests/callback_report.py classic.jsonl nextgen.jsonl

The report also accepts two result files of ``tests/python_frontend/nextgen/differential/run_probes.py``.

The programs with more and with fewer callbacks are listed separately for tests that pass with both frontends, and for all
others, where a frontend can have fewer callbacks because its result is wrong.

The exit code is 2 if a file is missing or contains nothing to compare. Differences do not change it, unless
``--fail-on-more`` is given: it is then 1 if a program has more callbacks in a test that passes with both frontends.
"""

import argparse
import dataclasses
import functools
import itertools
import json
import os
import re
import sys
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TextIO

if TYPE_CHECKING:
    import dace

#: The environment variable with the path of the file to record to
VARIABLE = "DACE_TESTING_CALLBACK_REPORT"

# Recording


def generated_callbacks(sdfg: "dace.SDFG") -> list[str]:
    """
    Describes each tasklet that calls into the Python interpreter while the program runs. This is the same for both
    frontends. Exceptions that the program itself raises are not callbacks, as they run after the program returned.
    """
    from dace import dtypes, nodes

    result = []
    for node, state in sdfg.all_nodes_recursive():
        if not isinstance(node, nodes.Tasklet):
            continue
        for name in re.findall(r"[^\W\d]\w*", node.code.as_string):
            symbol_type = state.sdfg.symbols.get(name)
            if isinstance(symbol_type, dtypes.callback) and not symbol_type.deferred:
                function = state.sdfg.callback_mapping.get(name, name)
                result.append(getattr(node, "callback_reason", None) or f"call of {function}")
                break
    return result


class CallbackRecorder:
    """
    A pytest plugin that writes one line for each test, with the outcome and the programs that it parsed.

    Only the outermost programs are recorded, as their SDFGs contain those that they call. If a program was compiled in
    a previous test, the result of that test counts, so that it does not matter in which process and order tests run.
    """

    def __init__(self, path: str):
        self.path = path
        self._programs: dict[tuple[int, Any], dict[str, Any]] = {}  #: By program and result
        self._outcome = ""
        self._parsing = threading.local()
        self._numbers = itertools.count()

    # Results of tests

    def pytest_runtest_logstart(self, nodeid: str) -> None:
        self._programs, self._outcome = {}, ""

    def pytest_runtest_logreport(self, report: Any) -> None:
        outcome = report.outcome
        if hasattr(report, "wasxfail"):
            outcome = "xfailed" if report.skipped else "xpassed"
        elif report.failed and report.when != "call":
            outcome = "error"
        if self._outcome not in ("failed", "error") and (report.when == "call" or outcome != "passed"):
            self._outcome = outcome

    def pytest_runtest_logfinish(self, nodeid: str) -> None:
        programs = list(self._programs.values())
        record = {
            "test": nodeid,
            "outcome": self._outcome,
            "frontend": _current_frontend(),
            "callbacks": sum(len(program["callbacks"]) for program in programs),
            "programs": programs,
        }
        # A single write to the end of the file, as the processes of pytest-xdist share it
        descriptor = os.open(self.path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
        try:
            os.write(descriptor, (json.dumps(record) + "\n").encode())
        finally:
            os.close(descriptor)

    # Results of programs

    def install(self) -> None:
        """Observes all programs from now on."""
        from dace.frontend.python import parse_session
        from dace.frontend.python.parser import _RUNNING, DaceProgram

        parse, run = DaceProgram._generate_pdp, DaceProgram._run
        warn, call_in_python = DaceProgram._warn_about_fallback, DaceProgram._call_in_python

        @functools.wraps(parse)
        def recorded_parse(program, *args, **kwargs):
            if getattr(self._parsing, "active", False) or parse_session.current_session() is not None:
                return parse(program, *args, **kwargs)  # Another program calls this one
            if program._interpreted:  # The previous attempt failed after parsing
                self._discard_attempt(program)
            self._parsing.active = True
            try:
                sdfg, cached = parse(program, *args, **kwargs)
            except Exception as error:
                self._add(program, next(self._numbers), [], error=type(error).__name__)
                raise
            finally:
                self._parsing.active = False
            if not hasattr(sdfg, "_callback_report"):
                sdfg._callback_report = (next(self._numbers), generated_callbacks(sdfg))  # Copies keep the attribute
            self._add(program, *sdfg._callback_report)
            return sdfg, cached

        @functools.wraps(run)
        def recorded_run(program, compiled, *args, **kwargs):
            # Programs from the cache count as well. Reading an SDFG from a file loses the attribute.
            is_known = hasattr(compiled.sdfg, "_callback_report")
            if not is_known and all(number != self._number(program) for number, _ in self._programs):
                compiled.sdfg._callback_report = (next(self._numbers), generated_callbacks(compiled.sdfg))
                is_known = True
            if is_known:
                self._add(program, *compiled.sdfg._callback_report)
            return run(program, compiled, *args, **kwargs)

        @functools.wraps(warn)
        def recorded_warning(program, reason):
            self._discard_attempt(program)
            program._report_fallback = f"{type(reason).__name__}: {reason}"
            return warn(program, reason)

        @functools.wraps(call_in_python)
        def recorded_call_in_python(program, *args, **kwargs):
            if not any(running is program for running in _RUNNING.programs):  # Otherwise, the program calls itself
                self._add(program, "interpreted", [], interpreted=getattr(program, "_report_fallback", ""))
            return call_in_python(program, *args, **kwargs)

        DaceProgram._generate_pdp, DaceProgram._run = recorded_parse, recorded_run
        DaceProgram._warn_about_fallback, DaceProgram._call_in_python = recorded_warning, recorded_call_in_python

    def _add(self, program: Any, result: Any, callbacks: list[str], **details: str) -> None:
        """
        Records the result of parsing a program, once in each test.

        :param result: Identifies the result, as a program can be parsed several times.
        :param details: ``error`` if the program was rejected, or ``interpreted`` with the reason if the Python
                        interpreter runs the entire program.
        """
        record = {"program": program.name, "frontend": _current_frontend(), "callbacks": callbacks, **details}
        self._programs.setdefault((self._number(program), result), record)

    def _number(self, program: Any) -> int:
        """Identifies a program without keeping it in memory."""
        if not hasattr(program, "_report_number"):
            program._report_number = next(self._numbers)
        return program._report_number

    def _discard_attempt(self, program: Any) -> None:
        """Removes the latest result of a program, which it does not use."""
        number = self._number(program)
        latest = next((key for key in reversed(self._programs) if key[0] == number), None)
        self._programs.pop(latest, None)


def _current_frontend() -> str:
    from dace.config import Config

    return "nextgen" if Config.get_bool("frontend", "use_nextgen") else "classic"


def configure(config: Any) -> None:
    """Starts recording in the process of pytest that runs the tests, if the environment variable is set."""
    path = os.environ.get(VARIABLE)
    if not path:
        return
    is_worker = hasattr(config, "workerinput")
    path = os.path.abspath(path)
    if not is_worker and os.path.exists(path):
        os.remove(path)  # Results of a previous run
    if not is_worker and getattr(config.option, "numprocesses", None):
        return  # Only the workers of pytest-xdist run tests
    del os.environ[VARIABLE]  # Tests can run pytest
    recorder = CallbackRecorder(path)
    recorder.install()
    config.pluginmanager.register(recorder, "callback-recorder")


# Report

#: Outcomes of tests and probes that ran all of their programs
_COMPLETE = {"passed", "xpassed", "ok", "wrong", "exc-mismatch"}
#: Outcomes of tests that can stop early, which are only compared if they are the same
_INCOMPLETE = {"failed", "xfailed"}


#: Outcomes of tests and probes that show the expected behavior
_CORRECT = {"passed", "xpassed", "ok"}
#: Outcomes that show nothing about the frontend
_NOT_RUN = {"skipped", "not run"}


class ReportError(Exception):
    """The files do not contain results that can be compared."""


@dataclass
class Program:
    """All results of the programs with the same name in one test."""

    parsed: list[list[str]] = field(default_factory=list)  #: The callbacks for each time that it was parsed
    interpreted: str | None = None  #: Why the Python interpreter runs the entire program, if it does
    error: str | None = None  #: The error if the program was rejected

    @property
    def callbacks(self) -> list[str]:
        return [callback for callbacks in self.parsed for callback in callbacks]

    def __str__(self) -> str:
        if self.interpreted is None:
            return str(len(self.callbacks))
        return f"entire program in Python (+ {len(self.callbacks)})" if self.callbacks else "entire program in Python"

    @property
    def details(self) -> list[str]:
        """The reasons of the callbacks, each on one line."""
        result = [f"runs in the Python interpreter: {_short(self.interpreted)}"] if self.interpreted is not None else []
        reasons = Counter(map(_short, self.callbacks))
        return result + [reason if count == 1 else f"{count} x {reason}" for reason, count in reasons.items()]


@dataclass
class Result:
    """The result of one test or probe with one frontend."""

    outcome: str
    programs: dict[str, Program]


@dataclass
class Difference:
    """A program for which the frontends generate different numbers of callbacks."""

    test: str
    program: str
    classic: Program
    nextgen: Program
    outcomes: tuple[str, str]  #: Of the test, with the classic and the new frontend

    @property
    def both_pass(self) -> bool:
        return _CORRECT.issuperset(self.outcomes)

    @property
    def amount(self) -> tuple[int, int]:
        """The additional programs that run entirely in Python, and the additional callbacks, of the new frontend."""
        return (
            (self.nextgen.interpreted is not None) - (self.classic.interpreted is not None),
            len(self.nextgen.callbacks) - len(self.classic.callbacks),
        )


def load(path: str) -> dict[str, Result]:
    """Reads recorded tests, or the results of probes. The last result of a test counts."""
    results = {}
    try:
        with open(path, encoding="utf-8") as file:
            for number, line in enumerate(file, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if "test" in record:
                    results[record["test"]] = Result(record["outcome"], _programs(record["programs"]))
                else:
                    program = Program([record.get("callback_reasons") or [""] * record.get("callbacks", 0)])
                    if record.get("interpreted"):
                        program.interpreted = "see the warning of the probe"
                    results[record["name"]] = Result(record["status"], {record["name"]: program})
    except OSError as error:
        raise ReportError(f"Cannot read {path}: {error.strerror}") from error
    except (ValueError, KeyError, TypeError) as error:
        raise ReportError(f"{path}, line {number}: not a result of a test or probe ({error!r})") from error
    if not results:
        raise ReportError(f"{path} contains no results")
    return results


def _programs(records: list[dict[str, Any]]) -> dict[str, Program]:
    result: dict[str, Program] = {}
    for record in records:
        program = result.setdefault(record["program"], Program())
        program.parsed.append(record["callbacks"])
        program.interpreted = record.get("interpreted", program.interpreted)
        program.error = record.get("error", program.error)
    return result


class Report:
    """The comparison of the results of both frontends."""

    def __init__(self, classic: dict[str, Result], nextgen: dict[str, Result]):
        self.correctness: list[tuple[str, str, str]] = []  #: Tests that only pass with one frontend, and outcomes
        self.outcomes: list[tuple[str, str, str]] = []  #: Tests with other differences between their outcomes
        self.rejected: list[tuple[str, str, str]] = []  #: Test, program, and which frontend rejects it
        self.more: list[Difference] = []
        self.fewer: list[Difference] = []
        self.compared = self.equal = self.with_programs = self.one_frontend = 0
        self.callbacks = [0, 0]  #: In the compared programs, by frontend
        self.interpreted = [0, 0]

        for test in [*classic, *(test for test in nextgen if test not in classic)]:
            results = [frontend.get(test) for frontend in (classic, nextgen)]
            old, new = (result.outcome if result else "not run" for result in results)
            if old != new:
                one_correct = (old in _CORRECT) != (new in _CORRECT) and _NOT_RUN.isdisjoint((old, new))
                (self.correctness if one_correct else self.outcomes).append((test, old, new))
            complete = [outcome in _COMPLETE for outcome in (old, new)]
            if all(complete) or old == new and old in _INCOMPLETE:
                self._compare(test, *results)
            elif any(complete):
                self.one_frontend += 1
        if not self.compared:
            raise ReportError("No test ran with both frontends")
        # In a stable order, so that the reports of two runs can be compared
        self.more.sort(key=lambda difference: difference.amount, reverse=True)
        self.fewer.sort(key=lambda difference: difference.amount)

    def _compare(self, test: str, classic: Result, nextgen: Result) -> None:
        self.compared += 1
        self.with_programs += bool(classic.programs or nextgen.programs)
        equal = True
        for name in [*classic.programs, *(name for name in nextgen.programs if name not in classic.programs)]:
            programs = [result.programs.get(name, Program()) for result in (classic, nextgen)]
            if (programs[0].error is None) != (programs[1].error is None):
                self.rejected.append((test, name, "classic" if programs[0].error is not None else "new"))
                continue
            if programs[0].parsed and programs[1].parsed and len(programs[0].parsed) != len(programs[1].parsed):
                # The caches of the frontends differ, so the same calls can parse a program more often
                programs = [dataclasses.replace(each, parsed=[max(each.parsed, key=len)]) for each in programs]
            for index, program in enumerate(programs):
                self.callbacks[index] += len(program.callbacks)
                self.interpreted[index] += program.interpreted is not None
            difference = Difference(test, name, *programs, (classic.outcome, nextgen.outcome))
            if difference.amount != (0, 0):
                equal = False
                (self.more if difference.amount > (0, 0) else self.fewer).append(difference)
        self.equal += equal

    def differences(self) -> list[tuple[str, list[Difference]]]:
        """The programs with different numbers of callbacks, as lists with titles."""
        return [
            (f"{amount} callbacks in the new frontend, {outcome}", [each for each in found if each.both_pass is passes])
            for amount, found in (("MORE", self.more), ("FEWER", self.fewer))
            for outcome, passes in (("both frontends pass", True), ("at least one does not pass", False))
        ]

    def totals(self) -> list[tuple[str, Any]]:
        return [
            ("Tests compared", self.compared),
            ("... of which use a program", self.with_programs),
            ("Tests with equal numbers of callbacks", self.equal),
            *((f"Tests with {title}", _tests(found)) for title, found in self.differences()),
            ("Tests that pass with one frontend and fail with the other", len(self.correctness)),
            ("Tests that only one frontend can run (not compared)", self.one_frontend),
            ("Programs that only one frontend compiles (not compared)", len(self.rejected)),
            ("Callbacks of the classic frontend", self.callbacks[0]),
            ("Callbacks of the new frontend", self.callbacks[1]),
            ("Programs that run entirely in Python, classic frontend", self.interpreted[0]),
            ("Programs that run entirely in Python, new frontend", self.interpreted[1]),
        ]

    def print(self, limit: int | None = None, file: TextIO | None = None) -> None:
        """Prints the report as plain text."""
        write = functools.partial(print, file=file)

        def section(title: str, entries: list, show: Callable[[Any], None]) -> None:
            write(f"\n=== {title}: {len(entries) or 'none'} ===")
            for entry in entries[:limit]:
                show(entry)
            if len(entries[:limit]) < len(entries):
                write(f"... and {len(entries) - len(entries[:limit])} more")

        def show_difference(difference: Difference) -> None:
            write(f"{difference.test}")
            old, new = difference.outcomes
            write(f"    {difference.program}: classic {difference.classic} ({old}), new {difference.nextgen} ({new})")
            for label, program in (("classic", difference.classic), ("new", difference.nextgen)):
                for detail in program.details:
                    write(f"        {label}: {detail}")

        write("Python callbacks: classic frontend compared with the new frontend")

        def show_outcomes(entry: tuple[str, str, str]) -> None:
            write(f"{entry[0]}\n    classic {entry[1]}, new {entry[2]}")

        section("Tests that pass with one frontend and fail with the other", self.correctness, show_outcomes)
        section("Tests with other differences between the outcomes", self.outcomes, show_outcomes)
        section(
            "Programs that only one frontend compiles",
            self.rejected,
            lambda entry: write(f"{entry[0]}\n    {entry[1]}: rejected by the {entry[2]} frontend"),
        )
        for title, differences in self.differences():
            section(f"Programs with {title}", differences, show_difference)
        write("\n=== Totals ===")
        for label, value in self.totals():
            write(f"{label + ':':<82}{value:>8}")

    def markdown(self, limit: int | None = None) -> str:
        """The report as tables for the summary of a GitHub job."""
        lines = ["## Python callbacks: classic and new frontend", "", "| | |", "|---|---:|"]
        lines += [f"| {label} | {value} |" for label, value in self.totals()]

        def table(title: str, header: list[str], rows: list[list[Any]]) -> None:
            if not rows:
                return
            lines.extend(["", f"### {title} ({len(rows)})", "", _row(header), "|---" * len(header) + "|"])
            lines.extend(_row(row) for row in rows[:limit])
            if len(rows[:limit]) < len(rows):
                lines.extend(["", f"... and {len(rows) - len(rows[:limit])} more"])

        header = ["Test", "Classic", "New"]
        table("Tests that pass with one frontend and fail with the other", header, self.correctness)
        table("Tests with other differences between the outcomes", header, self.outcomes)
        table("Programs that only one frontend compiles", ["Test", "Program", "Rejected by"], self.rejected)
        for title, differences in self.differences():
            rows = [
                [
                    each.test,
                    each.program,
                    f"{each.classic} ({each.outcomes[0]})",
                    f"{each.nextgen} ({each.outcomes[1]})",
                    "; ".join(each.nextgen.details),
                ]
                for each in differences
            ]
            table(f"Programs with {title}", ["Test", "Program", "Classic", "New", "Reasons"], rows)
        return "\n".join(lines) + "\n"


def _tests(differences: list[Difference]) -> int:
    return len({difference.test for difference in differences})


def _short(reason: str, length: int = 200) -> str:
    """Prepares the reason of a callback for one line."""
    # The results of probes contain "[?]" for callbacks of the classic frontend
    reason = " ".join(reason.replace("[?]  |", "").split()) or "(no reason)"
    return reason if len(reason) <= length else reason[: length - 3] + "..."


def _row(cells: Any) -> str:
    escaped = (re.sub(r"([\\`*_|<>\[\]])", r"\\\1", str(cell)) for cell in cells)
    return "| " + " | ".join(escaped) + " |"


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("classic", help="results of the classic frontend")
    parser.add_argument("nextgen", help="results of the new frontend")
    parser.add_argument(
        "--fail-on-more", action="store_true", help="exit with 1 if a test that passes with both has more"
    )
    parser.add_argument("--markdown", metavar="PATH", help="append the report to a file as Markdown")
    parser.add_argument("--limit", type=int, help="the maximum length of each list (default: no limit)")
    options = parser.parse_args(arguments)
    try:
        report = Report(load(options.classic), load(options.nextgen))
    except ReportError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    report.print(options.limit)
    if options.markdown:
        with open(options.markdown, "a", encoding="utf-8") as file:
            file.write(report.markdown(options.limit))
    return 1 if options.fail_on_more and any(each.both_pass for each in report.more) else 0


if __name__ == "__main__":
    sys.exit(main())
