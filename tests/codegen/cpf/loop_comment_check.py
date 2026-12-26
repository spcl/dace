# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Check that every loop comment of a CPF rendering agrees with the code under it.

The checker splits the rendering into functions, tracks the loops, OpenMP teams and GPU thread indices around every
line, and follows calls: a helper inherits the parallel context of its call sites, and a parameter that receives a
parallel loop counter is parallel inside it. Rules, each against the construct a class comment heads:

- omp for: a loop under ``#pragma omp [parallel] for`` is classed parallel and has no 'not parallelized' note.
- nesting: 'inside parallel loop X' names a parallel counter X this function has (a loop or a parameter); 'inside
  GPU kernel loop X' names a variable of this function in device code; 'inside a thread team' runs in a team.
- reduction: 'reduction: <op> into A' names an A the construct's code names.
- GPU: a 'kernel: one GPU thread / thread block per iteration' line heads a ``__global__`` function that reads
  blockIdx (and threadIdx); 'thread block: one iteration per thread' heads a thread-index declaration, not a loop;
  'trailing threads masked' needs an ``if`` on a thread index; 'BlockReduce' and 'atomic' need those in the code.
- summary: every loop the header's 'parallel:', 'sequential:' or 'unknown:' lines name has a comment of that class.

Run as a script on rendered files: ``python loop_comment_check.py <file>...``.
"""

import dataclasses
import re
import sys

FOR = re.compile(r"^\s*for \((?:(?:const )?[\w:]+(?: [\w:]+)* )?(\w+) = ")
CLASS = re.compile(r"^\s*// (parallel|sequential|unknown) --(.*)$")
THREAD_DECL = re.compile(r"^\s*(?:const )?[\w:]+ (\w+) = .*\b(?:threadIdx|blockIdx)\b")
SIGNATURE = re.compile(r"^(?![\s/#}])[^;=]*?\b(\w+)\s*\(([^()]*)\)\s*(\{)?\s*$")
IDENT = re.compile(r"\b[A-Za-z_]\w*\b")
OMP_FOR = re.compile(r"^\s*#pragma omp (?:parallel )?for\b")
OMP_TEAM = re.compile(r"^\s*#pragma omp parallel\b(?! for)")
#: A map counter a range-privatized chunk loop derives from its linear counter (``const int64_t i = 0 + 1 * __rp0_c0;``).
CHUNK_COUNTER = re.compile(r"^\s*const [\w:]+ (\w+) = .*\b__rp\d+_c\d")
DECLARATION = re.compile(r"^\s*(?:const )?[\w:<>]+[\s*&]+(\w+)\s*(?:=|;|\[)")
SUMMARY = re.compile(r"^//   (parallel|unknown|sequential): (.*)$")
#: The names the summary gives loop-free constructs: a scan (``scan``, ``scan2``) or a statement.
CONSTRUCT_NAME = re.compile(r"scan\d*|statement")
CALLER = " of the calling function"

#: A visible name's kind: a counter of an omp loop, a GPU thread or block index, or an ordinary name.
OMP, GPU, TEAM, PLAIN = "omp", "gpu", "team", "plain"
#: The key of a context that holds the kind of parallel work the function runs inside.
WORK = ""


@dataclasses.dataclass
class Scope:
    """An open loop, thread-index block or team: ``kind`` is ``loop``, ``omp``, ``thread`` or ``team``."""

    depth: int
    kind: str
    name: str


@dataclasses.dataclass
class Claim:
    """A class comment at ``line`` and the construct it heads, lines ``start`` to ``end``."""

    line: int
    kind: str
    text: str
    construct: str
    counter: str
    start: int
    end: int
    context: list[Scope]


@dataclasses.dataclass
class Function:
    name: str
    params: list[str]
    start: int
    end: int
    kernel: bool
    claims: list[Claim] = dataclasses.field(default_factory=list)
    calls: list[tuple[str, list[str], list[Scope]]] = dataclasses.field(default_factory=list)
    locals: set[str] = dataclasses.field(default_factory=set)


def split_top(text: str) -> list[str]:
    parts, depth, current = [], 0, ""
    for char in text:
        depth += (char in "(<[{") - (char in ")>]}")
        if char == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += char
    return parts + [current.strip()] if current.strip() else parts


def code_part(line: str) -> str:
    return line.split("//", 1)[0]


def braces(line: str) -> int:
    code = code_part(line)
    return code.count("{") - code.count("}")


def block_end(lines: list[str], start: int, stop: int) -> int:
    """The last line of the block that opens at ``start`` (``start`` when the construct is one statement)."""
    depth, seen = 0, False
    for k in range(start, stop + 1):
        depth += braces(lines[k])
        seen = seen or "{" in code_part(lines[k])
        if (seen and depth <= 0) or (not seen and code_part(lines[k]).strip().endswith(";")):
            return k
    return stop


def enclosing_end(lines: list[str], start: int, stop: int) -> int:
    """The last line of the block that holds line ``start``."""
    depth = 0
    for k in range(start, stop + 1):
        depth += braces(lines[k])
        if depth < 0:
            return k
    return stop


def find_functions(lines: list[str]) -> list[Function]:
    functions, no = [], 0
    while no < len(lines):
        match = SIGNATURE.match(re.sub(r"__launch_bounds__\(\d+(?:,1)?\)", "", lines[no]))
        follows = [line.strip() for line in lines[no + 1 : no + 3]]
        opens = match is not None and (match.group(3) or follows[:1] == ["{"] or follows == ["", "{"])
        if not opens or match.group(1) in ("if", "for", "while", "switch"):
            no += 1
            continue
        params = [IDENT.findall(p)[-1] for p in split_top(match.group(2)) if IDENT.findall(p)]
        end = block_end(lines, no, len(lines) - 1)
        functions.append(Function(match.group(1), params, no, end, "__global__" in lines[no]))
        no = end + 1
    return functions


def construct_of(line: str) -> tuple[str, str]:
    """The kind of construct ``line`` opens and its counter, ("", "") when it opens none a class comment heads."""
    loop = FOR.match(line)
    if loop:
        return "for", loop.group(1)
    thread = THREAD_DECL.match(line)
    if thread:
        return "thread", thread.group(1)
    if re.match(r"^\s*(if \(omp_get_thread_num|while \(|do \{)", line):
        return "if", ""
    return "", ""


def scan(lines: list[str], function: Function, names: set[str]) -> None:
    """Fill ``function``'s claims, calls and locals."""
    stack: list[Scope] = []
    depth, pragma, team_next = 0, "", False
    pending: tuple[int, str, str] | None = None
    for no in range(function.start + 1, function.end + 1):
        line, stripped, code = lines[no], lines[no].strip(), code_part(lines[no])
        comment = CLASS.match(line)
        if comment:
            pending = (no, comment.group(1), comment.group(2))
            continue
        if pending and stripped.startswith("//"):
            pending = (pending[0], pending[1], f"{pending[2]}\n{stripped}")
            continue
        if stripped.startswith("#pragma omp"):
            pragma = "omp" if OMP_FOR.match(line) else pragma
            if OMP_TEAM.match(line):
                team_next = True
                if pending:
                    end = block_end(lines, no + 1, function.end)
                    function.claims.append(Claim(*pending, "team", "", no, end, list(stack)))
                    pending = None
            continue
        construct, counter = construct_of(line)
        function.locals.update(DECLARATION.findall(code))
        chunk = CHUNK_COUNTER.match(line)
        if chunk:
            stack.append(Scope(depth, "omp", chunk.group(1)))
        if construct and pending:
            ends = enclosing_end if construct == "thread" else block_end
            function.claims.append(Claim(*pending, construct, counter, no, ends(lines, no, function.end), list(stack)))
            pending = None
        for call in re.finditer(r"\b(\w+)\(", code):
            if call.group(1) in names:
                k, level = call.end(), 1
                while k < len(code) and level:
                    level += (code[k] == "(") - (code[k] == ")")
                    k += 1
                function.calls.append((call.group(1), split_top(code[call.end() : k - 1]), list(stack)))
        opened = braces(line)
        if construct == "for":
            function.locals.add(counter)
            stack.append(Scope(depth + max(opened, 1), "omp" if pragma else "loop", counter))
        elif construct == "thread":
            function.locals.add(counter)
            stack.append(Scope(depth, "thread", counter))
        elif team_next and stripped == "{":
            stack.append(Scope(depth + 1, "team", ""))
            team_next = False
        if stripped:
            pragma = ""
        depth += opened
        while stack and depth < stack[-1].depth:
            stack.pop()
    if pending:
        function.claims.append(Claim(*pending, "other", "", pending[0], pending[0], list(stack)))


def visible_names(function: Function, scopes: list[Scope], base: dict[str, str]) -> dict[str, str]:
    """The names ``function`` has inside ``scopes`` and their kind, the call path's ``base`` first."""
    names = dict(base)
    if function.kernel:
        names[WORK] = GPU
    for scope in scopes:
        if scope.kind == "team":
            names[WORK] = TEAM
        elif scope.kind == "thread":
            names[scope.name] = names[WORK] = GPU
        elif scope.kind == "omp":
            names[scope.name] = OMP
            names.setdefault(WORK, OMP)
        else:
            names.setdefault(scope.name, PLAIN)
    for param in function.params:
        names.setdefault(param, PLAIN)
    return names


def call_contexts(functions: dict[str, Function]) -> dict[str, list[dict[str, str]]]:
    """Per function, one context per call path: the parallel names it receives through its parameters, and under
    :data:`WORK` the parallel work it runs inside."""
    callers: dict[str, list[tuple[Function, list[str], list[Scope]]]] = {name: [] for name in functions}
    for function in functions.values():
        for callee, args, scopes in function.calls:
            callers[callee].append((function, args, scopes))
    memo: dict[str, list[dict[str, str]]] = {}

    def paths(name: str, seen: frozenset[str]) -> list[dict[str, str]]:
        if name not in memo:
            sites = [site for site in callers[name] if site[0].name not in seen]
            result = [] if sites else [{}]
            for caller, args, scopes in sites:
                for base in paths(caller.name, seen | {name}):
                    outer = visible_names(caller, scopes, base)
                    inner = {WORK: outer[WORK]} if WORK in outer else {}
                    for param, arg in zip(functions[name].params, args):
                        if arg.lstrip("&").strip() in outer:
                            inner[param] = outer[arg.lstrip("&").strip()]
                    result.append(inner)
            memo[name] = result
        return memo[name]

    return {name: paths(name, frozenset({name})) for name in functions}


def nesting_issues(where: str, function: Function, claim: Claim, path: dict[str, str]) -> list[str]:
    issues = []
    names = visible_names(function, claim.context, path)
    loop = re.search(rf"inside parallel loop (\w+)\b(?!{CALLER})", claim.text)
    if loop and loop.group(1) not in names:
        issues.append(f"{where}: 'inside parallel loop {loop.group(1)}', a name {function.name} does not have")
    elif loop and names[loop.group(1)] not in (OMP, GPU):
        issues.append(f"{where}: 'inside parallel loop {loop.group(1)}', which is not parallel here")
    kernel = re.search(rf"inside GPU kernel loop (\w+)\b(?!{CALLER})", claim.text)
    if kernel and kernel.group(1) not in names and kernel.group(1) not in function.locals:
        issues.append(f"{where}: 'inside GPU kernel loop {kernel.group(1)}', a name {function.name} does not have")
    if "inside GPU kernel loop" in claim.text and names.get(WORK) != GPU:
        issues.append(f"{where}: 'inside GPU kernel loop' outside device code")
    if "inside a thread team" in claim.text and names.get(WORK) != TEAM:
        issues.append(f"{where}: 'inside a thread team' outside a team")
    return issues


def gpu_issues(where: str, claim: Claim, body: str) -> list[str]:
    issues = []
    kernel = re.search(r"kernel: one (GPU thread|thread block) per iteration of ", claim.text)
    if kernel and claim.construct != "kernel":
        issues.append(f"{where}: kernel mapping on a {claim.construct}, not a __global__ function")
    elif kernel and "blockIdx" not in body:
        issues.append(f"{where}: kernel claims a grid mapping, but reads no blockIdx")
    elif kernel and kernel.group(1) == "GPU thread" and "threadIdx" not in body:
        issues.append(f"{where}: one GPU thread per iteration, but the kernel reads no threadIdx")
    if "thread block: one iteration per thread" in claim.text and claim.construct != "thread":
        issues.append(f"{where}: 'one iteration per thread' heads a {claim.construct}, not a thread index")
    if "trailing threads masked" in claim.text:
        threads = set(re.findall(r"^\s*(?:const )?[\w:]+ (\w+) = .*\bthreadIdx\b", body, re.MULTILINE)) | {
            claim.counter
        }
        guards = [line for line in body.splitlines() if re.match(r"^\s*if \(", line)]
        if not any(set(IDENT.findall(guard)) & threads for guard in guards):
            issues.append(f"{where}: 'trailing threads masked', but no if tests a thread index")
    if "BlockReduce" in claim.text and "BlockReduce" not in body:
        issues.append(f"{where}: claims gpucub::BlockReduce, which the code does not call")
    if re.search(r"\bone atomic\b", claim.text) and "atomic" not in body.lower():
        issues.append(f"{where}: claims an atomic, which the code does not have")
    return issues


def with_callees(body: str, texts: dict[str, str]) -> str:
    """``body`` and the text of every function it calls, through their calls too."""
    seen: set[str] = set()
    pending = [body]
    while pending:
        text = pending.pop()
        for callee in re.findall(r"\b(\w+)\(", "\n".join(map(code_part, text.splitlines()))):
            if callee in texts and callee not in seen:
                seen.add(callee)
                pending.append(texts[callee])
    return "\n".join([body, *(texts[callee] for callee in seen)])


def claim_issues(
    name: str, lines: list[str], function: Function, claim: Claim, paths: list[dict[str, str]], texts: dict[str, str]
) -> list[str]:
    where = f"{name}:{claim.line + 1} ({function.name}: {claim.counter or claim.construct})"
    issues = []
    omp = claim.construct == "for" and any(OMP_FOR.match(lines[k]) for k in range(claim.line + 1, claim.start))
    if omp and (claim.kind != "parallel" or "not parallelized" in claim.text):
        issues.append(f"{where}: omp-for loop commented '{claim.kind} --{claim.text[:90]}'")
    # A register accumulator loads the target above the loop and stores it back below it.
    around = "\n".join(lines[claim.line : claim.end + 3])
    targets = re.findall(r"reduction: \S+ into (\w+)", claim.text)
    issues.extend(
        f"{where}: reduction into {target}, which the code never names"
        for target in targets
        if not re.search(rf"\b{re.escape(target)}\b", around)
    )
    for path in paths:
        issues += nesting_issues(where, function, claim, path)
    issues += shape_issues(where, lines, claim, texts)
    return issues + gpu_issues(where, claim, "\n".join(lines[claim.start : claim.end + 1]))


def shape_issues(where: str, lines: list[str], claim: Claim, texts: dict[str, str]) -> list[str]:
    """Notes about the construct's own shape: its pragmas, its nest, its privates, its fork and its atomics."""
    issues = []
    head = "\n".join(lines[claim.line + 1 : claim.start])
    body = "\n".join(lines[claim.start : claim.end + 1])
    reached = with_callees(body, texts)
    counters = [match.group(1) for match in map(FOR.match, body.splitlines()) if match]
    simd = "#pragma omp simd" in head or "#pragma omp parallel for simd" in head
    if "vectorized (omp simd)" in claim.text and not simd:
        issues.append(f"{where}: says vectorized (omp simd), but no simd pragma precedes the loop")
    if "not parallelized" in claim.text and "#pragma omp simd" in head:
        issues.append(f"{where}: says not parallelized over an omp simd loop (vectorized)")
    if claim.kind != "parallel" and re.search(r"#pragma omp (?:parallel for )?simd", head):
        issues.append(f"{where}: a {claim.kind} loop under an omp simd pragma")
    reduced = re.search(r"reduction: \S+ into (\w+)", claim.text)
    pragma = re.search(r"#pragma omp (?:parallel )?for\b.*", head)
    if (
        reduced
        and pragma
        and "reduction" not in pragma.group(0)
        and "atomic" not in reached
        and "private" not in claim.text
    ):
        issues.append(
            f"{where}: a reduction into {reduced.group(1)} under '{pragma.group(0)}', with no clause or atomic"
        )
    nest = re.search(r"the (\d+) nested loops over ([\w, ]+) are all parallel", claim.text)
    if nest and claim.construct == "for":
        names = [name.strip() for name in nest.group(2).split(",")]
        if len(names) != int(nest.group(1)) or names[0] != claim.counter or not set(names) <= set(counters):
            issues.append(f"{where}: names the nest {names}, but the loops are {counters[: len(names)]}")
    dimension = re.search(r"dimension \d+ of the \d+ nested loops from (\w+)", claim.text)
    if dimension and dimension.group(1) not in [scope.name for scope in claim.context]:
        issues.append(f"{where}: a dimension of the nest from {dimension.group(1)}, which does not enclose it")
    private = re.search(r"private per iteration: ([\w, ]+)", claim.text)
    # A state buffer is spelled ``__state->__0_<name>``.
    privates = [name.strip() for name in private.group(1).split(",")] if private else []
    issues.extend(
        f"{where}: private per iteration {name}, which the loop never names"
        for name in privates
        if not re.search(rf"\b(?:__\d+_)?{name}\b", body)
    )
    if "fork a thread team once per iteration" in claim.text and "#pragma omp parallel" not in body:
        issues.append(f"{where}: says its loops fork a team per iteration, but no omp parallel is inside it")
    atomic = re.search(r"atomic update: iterations may add into an element of (\w+)", claim.text)
    if atomic and "atomic" not in reached.lower():
        issues.append(f"{where}: an atomic update of {atomic.group(1)}, but the code has no atomic")
    lanes = re.search(r"lane t of the block's (\d+) takes iterations", claim.text)
    if lanes and claim.construct == "for" and f"+= {lanes.group(1)})" not in lines[claim.start]:
        if f"+= {lanes.group(1)}" not in lines[claim.start]:
            issues.append(f"{where}: lane-strided by {lanes.group(1)}, but the loop steps otherwise")
    if "runs on thread 0 of the team" in claim.text:
        after = "\n".join(lines[claim.end + 1 : claim.end + 3])
        barrier = "#pragma omp barrier" in after
        if ("wait at the barrier" in claim.text) != barrier:
            issues.append(
                f"{where}: says the other threads {'wait' if not barrier else 'do not wait'}, the code differs"
            )
    return issues


def summary_issues(name: str, lines: list[str], claims: list[Claim]) -> list[str]:
    issues = []
    code = "\n".join(code_part(line) for line in lines)
    classes: dict[str, set[str]] = {}
    for claim in claims:
        # A loop-free construct (a scan call) is listed by the word its reason opens with.
        classes.setdefault(claim.counter or claim.text.strip().split(":")[0], set()).add(claim.kind)
    for no, line in enumerate(lines[:300]):
        match = SUMMARY.match(line)
        if not match or line.startswith("//   parallel: proven"):
            continue
        listed = match.group(2).split(",") if match.group(1) == "parallel" else match.group(2).split(",")[:1]
        for loop in (item.strip() for item in listed):
            if not re.fullmatch(r"\w+", loop) or CONSTRUCT_NAME.fullmatch(loop) or re.search(rf"\b{loop}\(", code):
                continue
            if loop not in classes:
                issues.append(
                    f"{name}:{no + 1}: the summary lists {match.group(1)} loop {loop}, which no comment heads"
                )
            elif match.group(1) not in classes[loop]:
                issues.append(
                    f"{name}:{no + 1}: the summary says {loop} is {match.group(1)}; its comment {classes[loop]}"
                )
    return issues


def check(code: str, name: str = "rendering") -> list[str]:
    """Every loop comment of the CPF rendering ``code`` that disagrees with its code, as ``name:line: issue``."""
    lines = code.splitlines()
    functions = find_functions(lines)
    by_name = {function.name: function for function in functions}
    for function in functions:
        scan(lines, function, set(by_name))
        # A kernel's comment sits above its signature, outside the function.
        k = function.start - 1
        while k >= 0 and lines[k].startswith("//") and not CLASS.match(lines[k]):
            k -= 1
        comment = CLASS.match(lines[k]) if k >= 0 and function.kernel else None
        if comment:
            claim = Claim(k, comment.group(1), comment.group(2), "kernel", "", function.start, function.end, [])
            function.claims.append(claim)
    contexts = call_contexts(by_name)
    texts = {function.name: "\n".join(lines[function.start : function.end + 1]) for function in functions}
    issues = []
    for function in functions:
        for claim in function.claims:
            issues += claim_issues(name, lines, function, claim, contexts[function.name], texts)
    issues += summary_issues(name, lines, [claim for function in functions for claim in function.claims])
    return list(dict.fromkeys(issues))


if __name__ == "__main__":
    total = 0
    for file in sys.argv[1:]:
        with open(file) as handle:
            found = check(handle.read(), file)
        total += len(found)
        print("\n".join(found + [f"{file}: {len(found)} issues"]))
    print(f"total: {total} issues")
