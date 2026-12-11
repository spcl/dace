# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The header that sums up a rendered unit's loop comments, read back from the comments themselves.

The loop comments are the audited facts; the header restates them per loop and adds no analysis of its own, so the
two cannot disagree. It names each loop by its counter in the rendered code.
"""

import functools
import re
from collections.abc import Sequence
from dataclasses import dataclass

import sympy

from dace import symbolic, tile_functions
from dace.cpf_lowering import INLINE_DEFINITIONS, KIND_EXTRAS, LoopClass, Reason, kind_line, reason_of
from dace.ordered import OrderedSet
from dace.transformation.passes.canonicalize.annotate_loop_kinds import PARALLEL

CLASSES = "|".join(cls.value for cls in LoopClass if cls is not LoopClass.LIBRARY)
CLASS_LINE = re.compile(rf"^\s*// ({CLASSES}) -- (.*)$")
#: The comment of a library lowering's loop: its construct and role in parentheses (:func:`library_comment`).
LIBRARY_LINE = re.compile(rf"^\s*// ({LoopClass.LIBRARY.value}) \((.*)\): not a tuning target$")
#: A class line of the kinds rendering (:func:`dace.cpf_lowering.kind_line`): the word, and a reason after ``: ``.
#: A class line anywhere in a unit, with its `` -- `` after the class.
CLASS_LINE_ANYWHERE = re.compile(rf"// ({CLASSES}) -- |// ({LoopClass.LIBRARY.value}) \(")
KIND_LINE = re.compile(
    rf"^\s*// ({LoopClass.PARALLEL.value}(?: {Reason.REDUCTION.value}| {Reason.SCAN.value})?|{LoopClass.SEQUENTIAL.value}|{LoopClass.UNKNOWN.value})(?:: (.*))?$"
)
#: The pragmas that belong to the loop under them; a barrier or a flush is a statement of its own.
LOOP_PRAGMA = re.compile(
    r"^\s*#pragma\s+(?:omp\s+(?:parallel\b|for\b|simd\b|distribute\b|taskloop\b|teams\b|target\b)|GCC\s+(?:ivdep|unroll)\b|unroll\b|clang\s+loop\b)"
)
LOOP_HEAD = re.compile(r"^\s*for \((?:[\w:<>]+\s+)*\**(\w+)\s*=")
WHILE_HEAD = re.compile(r"^\s*(?:while|do)\b")
CALL_HEAD = re.compile(r"^\s*(?:[\w:<>*]+\s+)*(\w+)\s*\(")
#: A function's head: its name is the last word before ``(``, past the attributes that take arguments
#: (``__launch_bounds__(512)``); a ``__global__`` one is a GPU kernel.
FUNCTION_HEAD = re.compile(
    r"^(?=[A-Za-z_])(__global__\b)?(?:[\w\s:<>*,&\"]|\b__\w+__\([^()]*\))*?\b(?!__\w+__\()(\w+)\s*\([^;]*$"
)
NESTED_LOOPS = re.compile(r"the (\d+) nested loops over .* are all parallel")
#: One ``<op> into <target>`` of a reduction comment, which lists one per accumulator.
FOLD = re.compile(r"(\S+) into (\w+)")
PRIVATE = re.compile(r"private per iteration: ([\w, ]+)")
EXAMPLE = re.compile(r" \(example[^)]*\)")
#: Lines codegen puts between a loop's comment and its head: an accumulator load, the bounds of a range read from
#: data, a step check, a lone brace.
#: A line between a loop's comment and its head: an opening brace, an assert, or the declaration of a reduction
#: accumulator or map buffer of a C or C++ type (``std::complex<double>``), spelled ``__acc_*`` / ``__map_*`` by the
#: generator and ``<container>_acc<n>`` once ``cpf_compact`` respells it (``__acc_1_0_out`` -> ``out_acc0``).
BEFORE_LOOP = re.compile(r"^(?:[\w\s:<>,]+ (?:__(?:acc|map)_\w*|\w+_acc\d+) = .*;|assert\(.*\);|\{)$")
#: A loop head: ``for (``, ``while (`` or ``do`` opening a statement; a ``} while (c);`` tail starts with ``}``.
ANY_LOOP_HEAD = re.compile(r"^\s*(?:for|while)\s*\(|^\s*do\b")
#: The counter a ``for`` head declares or steps: ``for (long i = 0; ...``, or ``for (; i < n; ...`` (first name in
#: the condition).
FOR_COUNTER = re.compile(r"^\s*for\s*\(\s*(?:(?:[\w:<>]+\s+)*\**(\w+)\s*=|;\s*(\w+))")
#: The reasons :func:`comment_every_loop` writes. They describe a loop's role, not a proof of its own, so the header
#: does not list them: a dimension belongs to the nest the comment above proves, the others to a lowering's
#: implementation (a scan's passes, a BLAS call's zero fill, a helper function).
ADDED_REASONS = (Reason.DIMENSION, Reason.TILE, Reason.INNER_TILE, Reason.IMPLEMENTATION)
#: Labels on a construct that is not a loop: a thread team, a one-trip block on thread 0.
NOT_A_LOOP = (Reason.THREAD_TEAM, Reason.NOT_A_LOOP)

CLOSING = (
    "// No reordering is left to prove: every loop is either parallel or a proven recurrence. Gains beyond this form "
    "come from memory traffic (layout, fusion, blocking) and from where the threads fork (once for a whole nest, or "
    "once per iteration of an enclosing sequential loop)."
)
#: :data:`CLOSING` for a unit whose sequential loops include the in-order arm of a guarded loop, which is no
#: recurrence: it keeps the order only for the inputs its guard rejects.
CLOSING_WITH_FALLBACKS = CLOSING.replace(
    "either parallel or a proven recurrence",
    "parallel, a proven recurrence, or the in-order fallback arm of a guarded loop (run only when its guard fails)",
)
#: :data:`CLOSING` for a unit without a loop: its work is in library calls (a BLAS call) or, for the host unit of a
#: GPU rendering, in the kernels it launches, with nothing to reorder here.
CLOSING_NO_LOOPS = (
    "// No loop in this unit: its work is in the calls it makes (library calls, or the kernels of the device unit it "
    "launches). Gains come from the callee's own threading and from memory traffic around it."
)


@dataclass(slots=True)
class Loop:
    name: str
    kind: LoopClass
    reason: str


def loops_of(code: str) -> list[Loop]:
    """Every loop of ``code`` outside the ``cpf_`` helpers, with the class its comment gives; an uncommented one is
    ``unknown``. Each is named by its counter, which ``ReadableNames`` makes unique in the unit. shortcut: an
    uncommented loop without an ``int64_t`` counter, or with one that starts with ``_``, is a library expansion's own
    loop (gemv, reduce, scan) and is left out; mark those loops apart if one needs a verdict."""
    found: list[Loop] = []
    label: tuple[LoopClass, str] | None = None
    covered, function = 0, ""
    names = Names()
    for line in code.splitlines():
        stripped = line.strip()
        head = FUNCTION_HEAD.match(line)
        if head is not None:
            function = function_of(head)
        classed = CLASS_LINE.match(line) or LIBRARY_LINE.match(line)
        if classed is not None:
            label = label or (LoopClass(classed.group(1)), classed.group(2))
            continue
        nested = NESTED_LOOPS.search(line)
        if nested is not None:
            covered = int(nested.group(1)) - 1
        if not stripped or stripped.startswith(("//", "#")) or BEFORE_LOOP.match(stripped):
            continue
        name = loop_name(stripped)
        if label is not None:
            if reason_of(label[1]) is Reason.SCAN and not name.startswith(LOOP_NAME_OF_HELPER) and name:
                found.append(Loop(names.unique(name), label[0], label[1]))
            elif reason_of(label[1]) is Reason.SCAN:
                # A scan's blocked code: its comment names the scan, and an arm its runtime check picks is part of it
                if Reason.CHECKED.value not in label[1]:
                    found.append(Loop(names.unique("scan"), label[0], label[1]))
            elif reason_of(label[1]) is Reason.DIMENSION and name:
                names.unique(name)
            elif label[0] is not LoopClass.LIBRARY and reason_of(label[1]) not in (*NOT_A_LOOP, *ADDED_REASONS):
                found.append(Loop(names.unique(name or call_name(stripped)), label[0], label[1]))
            label = None
        elif name and covered:
            covered -= 1
            names.unique(name)
        elif stripped.startswith("for (int64_t ") and not supplied(function) and not name.startswith("_"):
            found.append(Loop(names.unique(name), LoopClass.UNKNOWN, "no comment: not analyzed"))
    return found


def supplied(function: str) -> bool:
    """Whether ``function`` is code the renderer supplies, whose loops no pass classes: a ``cpf_`` helper, a function
    of a runtime definition it inlines (``find_first_index``, ``ttranspose_run``) or a tile function
    (``tile_binop_f64x8_add_scalar``)."""
    return (
        function.startswith("cpf_")
        or function in inlined_functions()
        or tile_functions.TileFunction.parse(function) is not None
    )


@functools.lru_cache(maxsize=1, typed=True)
def inlined_functions() -> frozenset[str]:
    """The functions the runtime definitions CPF inlines (:data:`INLINE_DEFINITIONS`) define."""
    heads = (FUNCTION_HEAD.match(line) for text in INLINE_DEFINITIONS.values() for line in text.splitlines())
    return frozenset(function_of(head) for head in heads if head is not None)


class Names:
    """The loop names given so far: a counter ``ReadableNames`` could not make unique (one read after its loop) gets
    ``#2``, ``#3`` on a repeat, so every name in the header is unique."""

    __slots__ = ("seen",)

    def __init__(self) -> None:
        self.seen: dict[str, int] = {}

    def unique(self, name: str) -> str:
        self.seen[name] = self.seen.get(name, 0) + 1
        return name if self.seen[name] == 1 else f"{name}#{self.seen[name]}"


def holds_label(stripped: str) -> bool:
    """Whether a line between a loop's comment and its head keeps the comment on that loop."""
    return not stripped or stripped.startswith(("//", "#")) or BEFORE_LOOP.match(stripped) is not None


def indent_of(line: str) -> int:
    return len(line) - len(line.lstrip())


def loop_counter(line: str) -> str:
    counter = FOR_COUNTER.match(line)
    return (counter.group(1) or counter.group(2)) if counter is not None else ""


def construct_of(lines: list[str], index: int, function: str) -> str:
    """What an implementation loop belongs to: the title of the nearest comment block above it at a smaller
    indentation, the text before the ``:`` of its first line (``// BLAS gemv: y = ...`` -> ``BLAS gemv``, ``// pass
    1: ...`` -> ``pass 1``), searched back to the enclosing function's head; else that function."""
    own = indent_of(lines[index])
    for n in range(index - 1, -1, -1):
        line = lines[n]
        stripped = line.strip()
        if stripped and not stripped.startswith(("//", "#")) and indent_of(line) == 0:
            break  # the enclosing function's head, or code before it
        if not stripped.startswith("// ") or indent_of(line) >= own:
            continue
        if CLASS_LINE.match(line) or LIBRARY_LINE.match(line) or KIND_LINE.match(line) or NESTED_LOOPS.search(line):
            continue
        above = lines[n - 1] if n > 0 else ""
        if above.strip().startswith("//") and indent_of(above) == indent_of(line):
            continue  # a continuation line of a longer comment
        title, colon, text = stripped[3:].partition(":")
        title = title.strip()
        # A comment on the block that holds the loop titles it even without a colon (``// discrete Fourier
        # transform``); without this, the search went on to the title of an earlier, closed block.
        opens_block = n + 1 < index and lines[n + 1].strip() == "{" and indent_of(lines[n + 1]) == indent_of(line)
        if (colon or opens_block) and title and ";" not in title and not title.startswith(("alt", "cpf")):
            return title
    if not function:
        return "the code above"
    if function.startswith("kernel "):
        return function
    return f"{'helper' if function.startswith('cpf_') else 'function'} {function}"


def function_of(head: re.Match) -> str:
    """The name of the function :data:`FUNCTION_HEAD` matched, ``kernel <name>`` for a GPU kernel."""
    return f"kernel {head.group(2)}" if head.group(1) else head.group(2)


def bounds_of(line: str) -> tuple[str, str]:
    """The start and the condition of a ``for`` head (``for (long i = a; i < b; ...)`` -> ``("long i = a", "i < b")``),
    empty for any other loop."""
    parts = line.split("(", 1)[1].split(";") if FOR_COUNTER.match(line) else []
    return (parts[0], parts[1]) if len(parts) >= 3 else ("", "")


def uses(name: str, text: str) -> bool:
    return bool(name) and re.search(rf"\b{re.escape(name)}\b", text) is not None


def tiles(inner: str, counter: str) -> bool:
    """Whether the ``for`` head ``inner`` walks one tile of loop ``counter``: both its start and its condition use
    ``counter`` (a triangular ``j = i; j < n`` uses only the start)."""
    start, condition = bounds_of(inner)
    return uses(counter, start.split("=", 1)[-1]) and uses(counter, condition)


def added_comment(lines: list[str], index: int, parent: str, function: str) -> str:
    """The class and role of the uncommented loop at ``lines[index]`` inside loop ``parent`` ("" at the top of a
    function; see :data:`ADDED_REASONS`)."""
    line = lines[index]
    child = next((lines[n] for n in range(index + 1, len(lines)) if ANY_LOOP_HEAD.match(lines[n])), "")
    if indent_of(child) > indent_of(line) and tiles(child, loop_counter(line)):
        return f"{LoopClass.SEQUENTIAL.prefix}{Reason.TILE.value}: its tiles run in order; the loops inside class the iterations of each tile"
    if tiles(line, parent):
        return f"{LoopClass.SEQUENTIAL.prefix}{Reason.INNER_TILE.value}{parent}: runs one tile of its range in order"
    if line.strip().startswith("for (int64_t ") and not supplied(function) and not loop_counter(line).startswith("_"):
        # A program loop no pass labelled: open, as the header has always counted it.
        return (
            f"{LoopClass.UNKNOWN.prefix}not analyzed for dependences: no pass classed this loop; parallel if no iteration writes an "
            "element another iteration reads or writes; otherwise keep the order"
        )
    construct = construct_of(lines, index, function)
    pragmas = " ".join(lines[n] for n in range(pragma_start(lines, index), index))
    if re.search(r"#pragma omp\b[^\n]*\bfor\b", pragmas):
        return f"{LoopClass.PARALLEL.prefix}{Reason.IMPLEMENTATION.value}{construct}: the team's threads split these iterations (omp for)"
    if re.search(r"#pragma omp\b[^\n]*\bsimd\b", pragmas):
        return f"{LoopClass.PARALLEL.prefix}{Reason.IMPLEMENTATION.value}{construct}: vectorized (omp simd)"
    return library_comment(lines, index, construct)


#: A store of zero, not a comparison with it (``__empty || __key[k] == 0;``).
ZERO_FILL = re.compile(r"(?<![=!<>])=\s*0(?:\.0*f?)?\s*;")


def library_comment(lines: list[str], index: int, construct: str) -> str:
    """The comment of a loop a library call's lowering writes without a pragma: it is no program loop and no tuning
    target, and its order is the lowering's own, so it carries no class word. A loop whose body stores zero is the
    zero fill."""
    head = lines[index]
    depth, end = 0, 0
    for end, char in enumerate(head):
        depth += {"(": 1, ")": -1}.get(char, 0)
        if char == ")" and depth == 0:
            break
    # The body, not the head's own ``q = 0``: what follows the head's closing parenthesis, and the next line
    body = f"{head[end + 1 :]} {lines[index + 1] if index + 1 < len(lines) else ''}"
    role = " zero fill" if ZERO_FILL.search(body) else ""
    return f"{LoopClass.LIBRARY.value} ({construct}{role}): not a tuning target"


def pragma_start(lines: list[str], index: int) -> int:
    """The first line of the run of ``#pragma`` lines right above ``lines[index]`` (``index`` when there is none)."""
    start = index
    while start > 0 and LOOP_PRAGMA.match(lines[start - 1]) is not None:
        start -= 1
    return start


def comment_every_loop(code: str, kinds: bool = False) -> str:
    """``code`` with a comment on every loop that has none. The CPU generator labels a map's or loop's first ``for``;
    the other dimensions of a multi-dimensional map, and the loops a lowering writes out by hand (a scan's passes, a
    BLAS call's zero fill, a helper function), had none, so a reader could not tell a proven loop from an unread
    one.

    ``kinds``: ``code`` is the kinds rendering, whose class lines carry the word alone (:data:`KIND_LINE`), and the
    added comments are written that way too. Its map comment does not count the nested loops, so a map's other
    dimensions are the unlabelled loops whose heads follow the labelled parallel head with only pragmas between."""
    lines = code.splitlines()
    out: list[str] = []
    labelled, nest, covered, dimension, total, first = False, 0, 0, 0, 0, ""
    # parallel: the last class line names a parallel loop; chain: the line above (pragmas aside) is the head of a
    # parallel loop, so in the kinds rendering an unlabelled head here is another dimension of its map.
    parallel, chain = False, False
    function = ""
    parents: list[tuple[int, str]] = []
    for index, line in enumerate(lines):
        stripped = line.strip()
        head = FUNCTION_HEAD.match(line)
        if head is not None:
            function, parents = function_of(head), []
        classed = CLASS_LINE.match(line) or LIBRARY_LINE.match(line) or (KIND_LINE.match(line) if kinds else None)
        if classed is not None:
            # A thread team's or a one-trip block's comment is not a loop's: the loop inside gets its own.
            labelled = reason_of(classed.group(2) or "") not in NOT_A_LOOP
            parallel = classed.group(1).startswith(LoopClass.PARALLEL.value)
        nested = NESTED_LOOPS.search(line)
        if nested is not None:
            nest = int(nested.group(1))
        if stripped and not stripped.startswith(("//", "#")):
            # A code line at or left of an open loop's head ends that loop's body.
            while parents and parents[-1][0] >= indent_of(line):
                parents.pop()
        if ANY_LOOP_HEAD.match(line):
            indent = line[: indent_of(line)]
            dimension_of_chain = kinds and chain and not labelled
            if labelled:
                covered, dimension, total, first = (
                    (nest - 1, 1, nest, loop_counter(line)) if nest > 1 else (0, 0, 0, "")
                )
            else:
                if covered:
                    dimension += 1
                    covered -= 1
                    comment = (
                        f"{LoopClass.PARALLEL.prefix}{Reason.DIMENSION.value}{dimension} of the {total} nested loops from {first}; the comment "
                        "above proves them all"
                    )
                elif dimension_of_chain:
                    comment = LoopClass.PARALLEL.value
                else:
                    comment = added_comment(lines, index, parents[-1][1] if parents else "", function)
                    comment = (kind_line(comment) or comment) if kinds else comment
                # Above the loop's pragmas, as every generated comment is, so each pragma stays next to its loop.
                pragmas = index - pragma_start(lines, index)
                out[len(out) - pragmas : len(out) - pragmas] = [f"{indent}// {comment}"]
            parents.append((indent_of(line), loop_counter(line)))
            chain = kinds and ((labelled and parallel) or dimension_of_chain)
            labelled, nest = False, 0
        else:
            if stripped and not stripped.startswith("#pragma"):
                chain = False
            if not holds_label(stripped):
                labelled, nest, covered = False, 0, 0
        out.append(line)
    return "\n".join(out) + ("\n" if code.endswith("\n") else "")


FORK_PRAGMA = re.compile(r"#pragma omp\b[^\n]*\bparallel\b")
TRIP_COUNT = re.compile(r"^\s*\w+\s*<\s*(.+?)\s*$")


def trip_count(line: str) -> str:
    """The iteration count of the ``for`` head ``line`` when it counts up to ``<`` a bound, else ``""``."""
    start, condition = bounds_of(line)
    bound = TRIP_COUNT.match(condition)
    if bound is None:
        return ""
    begin = start.split("=", 1)[-1].strip()
    return bound.group(1) if begin == "0" else f"{bound.group(1)} - {begin}"


def forks_inside(lines: list[str], head: int) -> list[str]:
    """``counter (N iterations)`` of each loop in the body of the loop at ``lines[head]`` that forks a thread team (an
    ``omp parallel`` pragma above it), outermost only: one inside a forking loop shares its team."""
    own = indent_of(lines[head])
    found: list[str] = []
    inside = -1
    for n in range(head + 1, len(lines)):
        line = lines[n]
        if line.strip() and not line.strip().startswith(("//", "#")) and indent_of(line) <= own:
            break
        if inside >= 0 and line.strip() and not line.strip().startswith(("//", "#")) and indent_of(line) <= inside:
            inside = -1
        if inside >= 0 or not ANY_LOOP_HEAD.match(line):
            continue
        pragmas = " ".join(lines[pragma_start(lines, n) : n])
        if FORK_PRAGMA.search(pragmas):
            trips = trip_count(line)
            count = readable_count(unwrapped(trips), loop_counter(lines[head])) if trips else ""
            found.append(f"{loop_counter(line)} ({count} iterations)" if trips else loop_counter(line))
            inside = indent_of(line)
    return found


#: The C spellings of a trip count's helpers, as sympy reads them.
C_HELPERS = (
    (re.compile(r"\bcpf_min_\w+\("), "Min("),
    (re.compile(r"\bcpf_max_\w+\("), "Max("),
    (re.compile(r"\bcpf_int_ceil_\w+\("), "int_ceil("),
)


def readable_count(trips: str, counter: str) -> str:
    """``trips``, a trip count in C, simplified (``(N - 1) - 1`` reads ``N - 2``), and when it moves with the enclosing
    loop's ``counter`` through a min or max, followed by the bound it never exceeds (``at most ceiling((N - 1)/64)``);
    as written when it does not parse."""
    text = trips
    for pattern, name in C_HELPERS:
        text = pattern.sub(name, text)
    try:
        expr = symbolic.pystr_to_symbolic(text)
    except Exception:  # pylint: disable=broad-exception-caught
        # A comment must not fail the rendering that writes it
        return trips
    bound = upper_bound(expr, counter) if expr.has(sympy.Min, sympy.Max) else None
    return f"{as_text(expr)}, at most {as_text(bound)}" if bound is not None else as_text(expr)


def as_text(expr: sympy.Expr) -> str:
    """``expr`` in a reader's spelling: ``min``, ``max`` and ``ceil((N - 1)/64)``."""
    expr = expr.replace(symbolic.int_ceil, lambda a, b: sympy.Symbol(f"ceil(({a})/{b})"))
    return str(expr).replace("Min(", "min(").replace("Max(", "max(")


def upper_bound(expr: sympy.Expr, counter: str) -> sympy.Expr | None:
    """An upper bound of ``expr`` free of ``counter``: each ``Min`` it adds and each ``Max`` it subtracts replaced by
    an argument free of ``counter``; ``None`` when a term moves with ``counter`` some other way."""
    total = sympy.Integer(0)
    for term in sympy.Add.make_args(expr):
        coefficient, core = term.as_coeff_Mul()
        if isinstance(core, (sympy.Min, sympy.Max)) and (coefficient > 0) == isinstance(core, sympy.Min):
            free = [arg for arg in core.args if counter not in {str(s) for s in arg.free_symbols}]
            if not free:
                return None
            core = free[0]
        elif counter in {str(s) for s in term.free_symbols}:
            return None
        total += coefficient * core
    return sympy.simplify(total)


def note_forks(code: str) -> str:
    """``code`` with, under the class line of each ``sequential`` or ``unknown`` loop that holds loops forking a thread
    team, the fact that those forks happen once per iteration of it, with their iteration counts: the cost of the order
    a reader sees only by walking the nest."""
    lines = code.splitlines()
    out: list[str] = []
    for index, line in enumerate(lines):
        out.append(line)
        classed = CLASS_LINE.match(line)
        if classed is None or LoopClass(classed.group(1)) is LoopClass.PARALLEL:
            continue
        head = next((n for n in range(index + 1, len(lines)) if not holds_label(lines[n].strip())), None)
        if head is None or not ANY_LOOP_HEAD.match(lines[head]):
            continue
        forks = forks_inside(lines, head)
        if forks:
            out.append(
                f"{line[: indent_of(line)]}// its parallel loops {', '.join(forks)} fork a thread team once per "
                "iteration of this loop"
            )
    return "\n".join(out) + ("\n" if code.endswith("\n") else "")


#: A device copy of the host unit: ``<vendor>MemcpyAsync(dst, src, bytes, <vendor>MemcpyDeviceToHost, stream)``.
DEVICE_COPY = re.compile(r"MemcpyAsync\(\(?([^,()]+)\)?, \(?([^,()]+)\)?, [^;]*Memcpy(DeviceToHost|HostToDevice)\b")
#: A line between a host loop's copies and its comment that keeps them together: a stream wait.
STREAM_WAIT = re.compile(r"StreamSynchronize\(")


def note_host_loops(code: str) -> str:
    """``code`` (a GPU rendering's host unit) with, under the class line of each loop the device copies of its arrays
    lead into, that the loop runs on the host after those device-to-host copies, and which arrays go back after it:
    the cost of a loop no kernel runs, which the copies around it show only to a reader who matches the names."""
    lines = code.splitlines()
    out: list[str] = []
    for index, line in enumerate(lines):
        out.append(line)
        if CLASS_LINE.match(line) is None:
            continue
        before, n = [], index - 1
        while n >= 0 and (DEVICE_COPY.search(lines[n]) or STREAM_WAIT.search(lines[n])):
            copy = DEVICE_COPY.search(lines[n])
            if copy is not None and copy.group(3) == "DeviceToHost":
                before.insert(0, copy.group(2).strip())
            n -= 1
        if not before:
            continue
        head = next((m for m in range(index + 1, len(lines)) if not holds_label(lines[m].strip())), None)
        after = []
        if head is not None and ANY_LOOP_HEAD.match(lines[head]):
            end = head + len(loop_body(lines, head).splitlines()) + 1
            for m in range(end, len(lines)):
                copy = DEVICE_COPY.search(lines[m])
                if copy is None or copy.group(3) != "HostToDevice":
                    break
                after.append(copy.group(1).strip())
        back = f"; then copies {', '.join(after)} back to the device" if after else ""
        out.append(
            f"{line[: indent_of(line)]}// runs on the host, after device-to-host copies of {', '.join(before)}{back}"
        )
    return "\n".join(out) + ("\n" if code.endswith("\n") else "")


BLAS_COMMENT = re.compile(r"^\s*// (?:BLAS|LAPACK)\b")
VENDOR_CALL = re.compile(r"\b(?:cblas|LAPACKE)_\w+\s*\(")
SINGLE_THREAD = (
    "// 1 thread: a pthreads OpenBLAS is pinned to one thread (openblas_set_num_threads(1) in "
    "cpf_defer_openblas_threads), so the call does not use the OpenMP team"
)


TEAM_SPLIT = (
    "// a pthreads OpenBLAS is pinned to one thread (cpf_defer_openblas_threads): outside a parallel region the "
    "result is split into tiles over the OpenMP team, one single-threaded call per tile"
)


def note_blas_threads(code: str) -> str:
    """``code`` with, above each BLAS or LAPACK call a library node's comment introduces, that a pthreads OpenBLAS runs
    it on 1 thread (or, for a call split over the team, one thread per tile); only in a unit that pins OpenBLAS."""
    if "cpf_defer_openblas_threads" not in code:
        return code
    lines = code.splitlines()
    out: list[str] = []
    waiting = False
    for line in lines:
        if BLAS_COMMENT.match(line):
            waiting = True
        elif waiting and "omp parallel for collapse(2) schedule(static) if(__pr * __pc > 1)" in line:
            out.append(f"{line[: indent_of(line)]}{TEAM_SPLIT}")
            waiting = False
        elif waiting and VENDOR_CALL.search(line):
            out.append(f"{line[: indent_of(line)]}{SINGLE_THREAD}")
            waiting = False
        out.append(line)
    return "\n".join(out) + ("\n" if code.endswith("\n") else "")


#: The counter prefix of the loops a ``cpf_`` helper or a scan's blocked code writes: no program loop's name.
LOOP_NAME_OF_HELPER = "cpf_"


def loop_name(line: str) -> str:
    counter = LOOP_HEAD.match(line)
    if counter is not None:
        return counter.group(1)
    return "while" if WHILE_HEAD.match(line) else ""


def call_name(line: str) -> str:
    call = CALL_HEAD.match(line)
    return f"{call.group(1)}()" if call is not None else "statement"


def reason_head(reason: str) -> str:
    """The reason up to its first ``;``, without the example and the alternative."""
    return KIND_EXTRAS.sub("", reason).split(";")[0].strip()


def summary_lines(loops: list[Loop]) -> list[str]:
    """The header: per class, the loops by name; the ``unknown`` loops with what failed and what would settle them;
    the closing line and ``cpf: proven: all`` only when every loop is proven parallel or a proven recurrence. A unit
    without a program loop (its loops are a lowering's, such as a find-first or argmax helper) has nothing open: just
    the closing line and ``cpf: proven: all``."""
    parallel = [loop for loop in loops if loop.kind is LoopClass.PARALLEL]
    folds = OrderedSet(
        f"{target} ({op})"
        for loop in parallel
        if reason_of(loop.reason) is Reason.REDUCTION
        for op, target in FOLD.findall(loop.reason.split(";")[0])
    )
    scans = [loop.name for loop in parallel if reason_of(loop.reason) is Reason.SCAN]
    private = [m.group(1) for loop in loops for m in [PRIVATE.search(loop.reason)] if m]
    lines = ["// Summary of the loop comments below."] if loops else []
    # A loop is named by its counter: a call (a scan helper, listed on the scans line) and a lowering's ``_``-counter
    # are no loop of the program
    named = [loop for loop in parallel if not loop.name.endswith("()") and not loop.name.startswith("_")]
    if named:
        names = ", ".join(dict.fromkeys(loop.name for loop in named))
        lines.append(f"//   parallel: {names}")
    if folds:
        lines.append(f"//     reductions into {', '.join(folds)}")
    if scans:
        lines.append(f"//     scans: {', '.join(dict.fromkeys(scans))}")
    if private:
        lines.append(f"//     private per iteration: {', '.join(dict.fromkeys(private))}")
    lines += [
        f"//   sequential: {loop.name}, {reason_head(loop.reason)}"
        for loop in loops
        if loop.kind is LoopClass.SEQUENTIAL
    ]
    lines += [
        f"//   unknown: {loop.name}, {EXAMPLE.sub('', loop.reason)}" for loop in loops if loop.kind is LoopClass.UNKNOWN
    ]
    # Every loop is analyzed (a short one too; its trip count only decides whether to fork): only unknown loops are open.
    open_loops = [loop for loop in loops if loop.kind is LoopClass.UNKNOWN]
    if not open_loops:
        fallbacks = any(
            loop.kind is LoopClass.SEQUENTIAL and reason_of(loop.reason) in (Reason.FALLBACK, Reason.CHECKED)
            for loop in loops
        )
        closing = CLOSING_WITH_FALLBACKS if fallbacks else CLOSING if loops else CLOSING_NO_LOOPS
        lines += [closing, "// cpf: proven: all"]
    else:
        lines.append(f"// cpf: proven: partial; open: {', '.join(dict.fromkeys(loop.name for loop in open_loops))}")
    # A versioned loop (``if (check) parallel else in order``) counts as proven; its parallel arms are listed apart
    guarded = [loop.name for loop in parallel if reason_of(loop.reason) in (Reason.GUARDED, Reason.CHECKED)]
    if guarded:
        lines.append(f"// cpf: guarded: {', '.join(dict.fromkeys(guarded))}")
    return lines


#: A declaration of ``{name}``: a type (no statement keyword), then the name, then ``[``, ``;`` or ``=``.
DECLARATION = r"^\s*(?!return\b|else\b|case\b|goto\b)[A-Za-z_][\w\s*]*?\s\**{name}\s*(\[|;|=)"
PRIVATE_NOTE = re.compile(r"; private per iteration: ([\w, ]+)")


def drop_inner_privates(code: str) -> str:
    """``code`` with each ``private per iteration`` name dropped from a loop comment when the loop body declares it:
    the note names a buffer declared before the loop that every iteration shares (cloudsc_solver_carry named ``arr60``,
    declared in an inner block); and when the code does not hold it, because a later pass or the code generator folded
    it away (a test's ``A_slice_div_A_slice``, inlined into its tasklet). A state buffer counts as held under its
    ``__state->__0_<name>`` spelling."""
    lines = code.splitlines()
    text = "\n".join(line for line in lines if not line.lstrip().startswith("//"))
    present = OrderedSet(re.sub(r"^__\d+_", "", name) for name in IDENTIFIER.findall(text))
    for number, line in enumerate(lines):
        note = PRIVATE_NOTE.search(line) if CLASS_LINE.match(line) else None
        if note is None:
            continue
        body = loop_body(lines, number + 1)
        names = [n.strip() for n in note.group(1).split(",")]
        kept = [n for n in names if n in present and not declared(n, body)]
        replacement = f"; private per iteration: {', '.join(kept)}" if kept else ""
        lines[number] = line[: note.start()] + replacement + line[note.end() :]
    return "\n".join(lines) + ("\n" if code.endswith("\n") else "")


REDUCTION_CLAUSE = re.compile(r"reduction: (.+?); the other accesses are independent")


def drop_inner_reductions(code: str) -> str:
    """``code`` with each ``reduction: <op> into <name>`` dropped from a loop comment when the loop body declares
    ``name``: every iteration then accumulates into its own copy, so the loop does not reduce into it
    (icon_aes_graupel's ``j`` loop named ``arr109``, declared inside it); a loop left with none is independent."""
    lines = code.splitlines()
    for number, line in enumerate(lines):
        clause = REDUCTION_CLAUSE.search(line) if CLASS_LINE.match(line) else None
        if clause is None:
            continue
        body = loop_body(lines, number + 1)
        kept = [part for part in clause.group(1).split(" and ") if not declared(part.split(" into ")[-1], body)]
        joined = " and ".join(kept)
        replacement = clause.group(0).replace(clause.group(1), joined) if kept else PARALLEL.split(" -- ", 1)[1]
        lines[number] = line[: clause.start()] + replacement + line[clause.end() :]
    return "\n".join(lines) + ("\n" if code.endswith("\n") else "")


def declared(name: str, body: str) -> bool:
    return re.search(DECLARATION.format(name=re.escape(name)), body, re.MULTILINE) is not None


def loop_body(lines: list[str], start: int) -> str:
    """The text from the first ``for``/``while`` head at or after line ``start`` to the brace that closes its body."""
    head = next((n for n in range(start, len(lines)) if loop_name(lines[n].strip())), None)
    if head is None:
        return ""
    depth, opened = 0, False
    for number in range(head, len(lines)):
        depth += lines[number].count("{") - lines[number].count("}")
        opened = opened or "{" in lines[number]
        if opened and depth <= 0:
            return "\n".join(lines[head + 1 : number + 1])
    return "\n".join(lines[head + 1 :])


FUSION_NOTE = re.compile(r"(loop that (?:writes|reads) )(.+?)(, at an inner axis.*?keep )(.+?)( per iteration)")
IDENTIFIER = re.compile(r"[A-Za-z_]\w*")


def drop_missing_fusion_names(code: str) -> str:
    """``code`` with each fusion note naming only intermediates the code still holds, and without a note none of
    whose intermediates is left: a later pass removed or folded it (qe_vexx_k's ``arange_nh``, folded into an index),
    so there is nothing left to fuse, and a comment must not name what the code does not show."""
    lines = code.splitlines()
    present = OrderedSet(IDENTIFIER.findall("\n".join(line for line in lines if not line.lstrip().startswith("//"))))
    kept_lines = []
    for line in lines:
        found = FUSION_NOTE.search(line) if line.lstrip().startswith("// fusion:") else None
        if found is None:
            kept_lines.append(line)
            continue
        kept = " and ".join(name for name in found.group(2).split(" and ") if name in present)
        if kept:
            head, gap, tail = found.group(1), found.group(3), found.group(5)
            kept_lines.append(line[: found.start()] + f"{head}{kept}{gap}{kept}{tail}" + line[found.end() :])
    return "\n".join(kept_lines) + ("\n" if code.endswith("\n") else "")


ABORT_GUARD = re.compile(r"^\s*if \((.*)\) \{$")


def entry_preconditions(code: str) -> list[str]:
    """The conditions under which the unit's entry function ``abort()``s, as the guards read in its code: ``if (N <= 0)
    { abort(); }``. The entry function is the last one of the unit, after its helpers."""
    lines = code.splitlines()
    heads = [n for n, line in enumerate(lines) if FUNCTION_HEAD.match(line)]
    if not heads:
        return []
    found: OrderedSet[str] = OrderedSet()
    for n in range(heads[-1], len(lines) - 2):
        guard = ABORT_GUARD.match(lines[n])
        if (
            guard is not None
            and lines[n + 1].strip() in ("abort();", "std::abort();", "cpf_abort();")
            and lines[n + 2].strip() == "}"
        ):
            found.add(unwrapped(guard.group(1)))
    return list(found)


def unwrapped(text: str) -> str:
    """``text`` without the parentheses that enclose all of it: ``(N <= 0)`` reads ``N <= 0``, ``(a) || (b)`` stays."""
    while text.startswith("(") and text.endswith(")"):
        depth = 0
        for char in text[1:-1]:
            depth += {"(": 1, ")": -1}.get(char, 0)
            if depth < 0:
                return text
        text = text[1:-1]
    return text


def with_summary(
    code: str, anchors: tuple[str, ...], float_flows: Sequence[str] = (), external_calls: Sequence[str] = ()
) -> str:
    """``code`` with the summary of its loops inserted after the first line of ``anchors`` it holds; unchanged when
    ``code`` has none of those lines. ``float_flows`` names each reassociated float result that reaches a discrete
    value (``FloatToDiscreteFlow``), which the caller asserts is stable. ``external_calls`` names each external
    call with side effects, declared or holding a side-effecting node in the nest it calls."""
    after = next((line for line in anchors if line in code), None)
    if after is None:
        return code
    head, tail = code.split(after, 1)
    preconditions = entry_preconditions(code)
    header = (
        [f"// Entry preconditions (the unit abort()s when one holds): {', '.join(preconditions)}"]
        if preconditions
        else []
    )
    if float_flows:
        header.append(
            "// Reassociated float results reaching an integer, a boolean or a branch (the caller asserts the outcome "
            f"does not depend on the summation order): {'; '.join(float_flows)}"
        )
    if external_calls:
        header.append(
            "// External calls with side effects (declared, or in the nest they call; their order is kept): "
            f"{'; '.join(external_calls)}"
        )
    return head + after + "\n" + "\n".join([*header, *summary_lines(loops_of(code))]) + tail
