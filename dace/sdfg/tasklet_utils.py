# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Utilities for manipulating and analyzing DaCe tasklets."""

import ast
import functools
import re
import typing

import sympy

import dace
from dace.properties import CodeBlock


def add_abort_guard(
    state: dace.SDFGState, name: str, condition: str, inputs: dict[str, typing.Any] | None = None
) -> dace.nodes.Tasklet:
    """Add a Python tasklet ``if <condition>: abort()`` to ``state``, marked side-effecting.

    Every runtime precondition guard is built here, so all of them share one shape: C and C++
    print ``abort()`` as ``std::abort()`` / ``abort()``, and a Python rendering raises.

    :param state: The state to add the guard to.
    :param name: The tasklet's label.
    :param condition: Python expression over symbols and ``inputs`` that is true when the
                      precondition is violated.
    :param inputs: Input connectors the condition reads, if any.
    :returns: The guard tasklet; ``side_effects`` keeps dead-code elimination from pruning it.
    """
    guard = state.add_tasklet(name, inputs or {}, {}, abort_guard_code(condition), language=dace.dtypes.Language.Python)
    guard.side_effects = True
    return guard


def abort_guard_code(condition: str) -> str:
    """The body :func:`add_abort_guard` gives a guard on ``condition``, normalized as stored."""
    return CodeBlock(f"if {condition}:\n    abort()").as_string


def is_abort_guard(node: dace.nodes.Node) -> bool:
    """Whether ``node`` is a guard tasklet built by :func:`add_abort_guard`."""
    return (
        isinstance(node, dace.nodes.Tasklet)
        and node.language == dace.dtypes.Language.Python
        and "abort()" in node.code.as_string
    )


def integer_division(state: "dace.SDFGState", tasklet: dace.nodes.Tasklet) -> bool:
    """Whether ``tasklet`` may divide integers: run for a lane its guard excludes, that divides by zero and traps.

    :param state: The state holding ``tasklet``.
    :param tasklet: The tasklet to inspect.
    :returns: ``True`` for a division or remainder next to an integer connector, whatever the language.
    """
    if not any(
        state.sdfg.arrays[edge.data.data].dtype in dace.dtypes.INTEGER_TYPES
        for edge in (*state.in_edges(tasklet), *state.out_edges(tasklet))
        if not edge.data.is_empty()
    ):
        return False
    if tasklet.code.language != dace.dtypes.Language.Python:
        return bool(re.search(r"[/%]", tasklet.code.as_string))
    return any(
        isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod))
        for statement in tasklet.code.code
        for node in ast.walk(statement)
    )


def token_replace_dict(code: str, repldict: dict[str, str]) -> str:
    """
    Replaces exact token matches in a code string using a replacement dictionary.
    A token is a maximal run of identifier characters and dots, so ``a.b`` stays one token and a name
    next to a comma or an operator is still matched.

    Parameters
    ----------
    code : str
        The code string in which to replace tokens.
    repldict : Dict[str, str]
        Mapping from token names to their replacement strings.

    Returns
    -------
    str
        The code string with replacements applied.
    """

    tokens = re.split(r"([^\w.]+)", code)
    return "".join(repldict.get(token, token) for token in tokens).strip()


def token_match(string_to_check: str, pattern_str: str) -> str:
    """
    Checks if a given pattern string exists as a token in the input string.
    The input string is split on empty space and brackets (` `, `(`, `)`, `[`, `]`).

    Parameters
    ----------
    string_to_check : str
        The string to search for the token.
    pattern_str : str
        The token to search for.

    Returns
    -------
    bool
        True if the token exists, False otherwise.
    """

    # Split while keeping delimiters
    tokens = re.split(r"(\s+|[()\[\]])", string_to_check)

    # Replace tokens that exactly match src
    tokens = {token.strip() for token in tokens}

    return pattern_str in tokens


def token_split_variable_names(string_to_check: str) -> set[str]:
    """
    Splits a string into variable name tokens, ignoring delimiters and non-identifiers.
    Uses `str.isidentifier` on individual tokens.

    The input string is split on empty space and brackets (` `, `(`, `)`, `[`, `]`).

    Parameters
    ----------
    string_to_check : str
        The string to split into tokens.

    Returns
    -------
    Set[str]
        The set of tokens extracted from the string.
    """
    # Split while keeping delimiters
    tokens = re.split(r"(\s+|[()\[\]])", string_to_check)

    # Replace tokens that exactly match src
    tokens = {token.strip() for token in tokens if token not in ["[", "]", "(", ")"] and token.isidentifier()}

    return tokens


#: A name being assigned in a non-Python body: ``x =``, ``x +=``, ``x <<=``, but not ``x ==`` /
#: ``x !=`` / ``x <=`` / ``x >=``. Used where the body cannot be parsed, so it is deliberately
#: over-eager: reporting an assignment that is not one only trips a sanity check.
_NON_PYTHON_ASSIGNMENT = r"(?<![\w.]){name}\s*(?:[+\-*/%&|^]|<<|>>)?=(?!=)"


def tasklet_assigns_name(tasklet: dace.nodes.Tasklet, name: str) -> bool:
    """Report whether ``tasklet``'s body assigns to ``name``.

    A tasklet body is not necessarily a single assignment -- it can hold several statements, or
    none at all (a guard tasklet is ``if s > 0: abort()``) -- so this reads the
    statements rather than splitting the source on ``" = "``.

    :param tasklet: The tasklet whose body to inspect.
    :param name: The name to look for on the left-hand side of an assignment.
    :returns: ``True`` if the body assigns ``name``.
    """
    code = tasklet.code.as_string
    if name not in code:
        return False

    if tasklet.code.language != dace.dtypes.Language.Python:
        return re.search(_NON_PYTHON_ASSIGNMENT.format(name=re.escape(name)), code) is not None

    try:
        tree = ast.parse(code)
    except SyntaxError:
        # Not parseable as Python despite the language tag: fall back to the textual rule rather
        # than claiming the body assigns nothing.
        return re.search(_NON_PYTHON_ASSIGNMENT.format(name=re.escape(name)), code) is not None

    for node in ast.walk(tree):
        targets = ()
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.For, ast.NamedExpr)):
            targets = (node.target,)
        for target in targets:
            if any(isinstance(sub, ast.Name) and sub.id == name for sub in ast.walk(target)):
                return True
    return False


def tasklet_has_symbol(tasklet: dace.nodes.Tasklet, symbol_str: str) -> bool:
    """
    Checks if a symbol is present in a tasklet's code. Uses symbolic analysis of sympy.
    Checks functions and function arguments too.

    Parameters
    ----------
    tasklet : dace.nodes.Tasklet
        The tasklet whose code to inspect.
    symbol_str : str
        The symbol name to search for.

    Returns
    -------
    bool
        True if the symbol exists in the tasklet's code, False otherwise.
    """
    code = tasklet.code.as_string

    # Python tasklet case
    if tasklet.code.language == dace.dtypes.Language.Python:
        lhs, found = python_assignment_names(code)
        # Direct match: symbol is LHS variable
        if lhs is not None and symbol_str == lhs:
            return True
        if found is None:
            # Fallback to token-based match if symbolic parsing fails
            return token_match(code, symbol_str)
        return symbol_str in found

    # Non-Python tasklet (e.g., C++)
    else:
        return token_match(code, symbol_str)


@functools.lru_cache(maxsize=4096, typed=True)
def python_assignment_names(code: str) -> tuple[str | None, frozenset[str] | None]:
    """The names :func:`tasklet_has_symbol` finds in the single assignment ``code``: its stripped LHS, and every free
    symbol, function name and function-argument symbol of its parsed RHS. ``None`` for a part that cannot be read
    (no ``=``, or an RHS SymPy cannot parse). A function of the text alone, so it is cached on it: a pass that asks
    about several symbols re-reads the same tasklets once per symbol."""
    try:
        # Split into LHS and RHS (single assignment inside Python tasklet)
        lhs, rhs = code.split("=", 1)
    except ValueError:
        return None, None
    lhs = lhs.strip()
    rhs = rhs.strip()
    try:
        # Parse symbolic expression
        sym_expr = as_basic(dace.symbolic.SymExpr(rhs))

        # Collect ALL symbols we find
        # 1. Free symbols (simple variables like a, b, i, N, etc.)
        found = {str(s) for s in sym_expr.free_symbols}

        # 2. Function names + symbols inside arguments
        for func in sym_expr.atoms(sympy.Function):
            # Add function name
            found.add(str(func.func))

            # Add all symbols appearing in function arguments
            for arg in func.args:
                # All symbols within this argument expression
                found |= {str(s) for s in arg.free_symbols}
    except Exception:
        return lhs, None
    return lhs, frozenset(found)


def single_assignment(code: str) -> ast.Assign | None:
    """The one statement ``target = value`` (a single target) of the Python source ``code``, parsed afresh, else
    ``None``."""
    try:
        body = ast.parse((code or "").strip()).body
    except SyntaxError:
        return None
    if len(body) != 1 or not isinstance(body[0], ast.Assign) or len(body[0].targets) != 1:
        return None
    return body[0]


def tasklet_assignment(tasklet: "dace.nodes.Tasklet") -> ast.Assign | None:
    """:func:`single_assignment` of a Python tasklet's code (a fresh tree the caller may change), else ``None``."""
    if tasklet.code.language != dace.dtypes.Language.Python:
        return None
    return single_assignment(tasklet.code.as_string)


def binary_operation_kind(tasklet: dace.nodes.Tasklet) -> str | None:
    """The SymPy class name of a binary tasklet operation over its two input connectors, else ``None``."""
    stmt = tasklet_assignment(tasklet)
    if stmt is None or not isinstance(stmt.targets[0], ast.Name) or stmt.targets[0].id != "__out":
        return None
    try:
        expr = dace.symbolic.pystr_to_symbolic(ast.unparse(stmt.value))
    except (TypeError, ValueError, AttributeError, SyntaxError, NotImplementedError, sympy.SympifyError):
        # ``pystr_to_symbolic`` parse/conversion failures (slices and chained comparisons included): not a binary op.
        return None
    conns = dict.fromkeys(tasklet.in_connectors)
    if len(conns) != 2 or dict.fromkeys(str(s) for s in expr.free_symbols) != conns:
        return None
    # Subtraction and division also become Add/Mul, but their second argument is not a bare symbol.
    if len(expr.args) != 2 or not all(arg.is_Symbol for arg in expr.args):
        return None
    return type(expr).__name__


def copy_input_connector(tasklet: "dace.nodes.Tasklet") -> str | None:
    """The input connector of the pure copy ``__out = __inp`` the tasklet is, else ``None``."""
    stmt = tasklet_assignment(tasklet)
    if stmt is None:
        return None
    if isinstance(stmt.value, ast.Name) and stmt.value.id in tasklet.in_connectors:
        return stmt.value.id
    return None


def replace_code(
    code_str: str,
    code_lang: dace.dtypes.Language,
    repldict: dict[str, str],
    py_only: bool = False,
    use_sym_expr: bool = True,
) -> str:
    """
    Replaces variables in a code string according to a replacement dictionary.
    Supports Python symbolic substitution and fallback string-based replacement.

    Parameters
    ----------
    code_str : str
        The code string to modify.
    code_lang : dace.dtypes.Language
        The programming language of the code.
    repldict : Dict[str, str]
        Mapping from variable names to their replacements.
    py_only: bool
        Replace only if python tasklet
    Returns
    -------
    str
        The modified code string with replacements applied.
    """

    def _str_replace(lhs: str, rhs: str) -> str:
        code_str = token_replace_dict(rhs, repldict)
        return f"{lhs.strip()} = {code_str.strip()}"

    def _str_replace_nsplit(code_str: str) -> str:
        new_code_str = token_replace_dict(code_str, repldict)
        return new_code_str

    if code_lang == dace.dtypes.Language.Python and use_sym_expr:
        try:
            lhs, rhs = code_str.split(" = ")
            lhs = lhs.strip()
            rhs = rhs.strip()
        except Exception as e:
            try:
                new_rhs_sym_expr = dace.symbolic.SymExpr(code_str).subs(repldict)
                cleaned_expr = dace.symbolic.symstr(new_rhs_sym_expr, cpp_mode=False).strip()
                return f"{cleaned_expr}"
            except Exception as e:
                return code_str
        try:
            new_rhs_sym_expr = dace.symbolic.SymExpr(rhs).subs(repldict)
            cleaned_expr = dace.symbolic.symstr(new_rhs_sym_expr, cpp_mode=False).strip()
            return f"{lhs.strip()} = {cleaned_expr}"
        except Exception as e:
            return _str_replace(lhs, rhs)
    else:
        if not py_only:
            try:
                lhs, rhs = code_str.split(" = ")
                lhs = lhs.strip()
                rhs = rhs.strip()
                return _str_replace(lhs, rhs)
            except Exception as e:
                try:
                    return _str_replace_nsplit(code_str)
                except Exception as e:
                    return code_str
        else:
            assert False


def tasklet_replace_code(
    tasklet: dace.nodes.Tasklet, repldict: dict[str, str], py_only: bool = True, use_sym_expr: bool = True
):
    """
    Replaces symbols in a tasklet's code according to a replacement dictionary.
    Updates the tasklet's code in place.

    Parameters
    ----------
    tasklet : dace.nodes.Tasklet
        The tasklet whose code to modify.
    repldict : Dict[str, str]
        Mapping from variable names to their replacements.

    Returns
    -------
    None
    """
    new_code = replace_code(
        tasklet.code.as_string, tasklet.code.language, repldict, py_only=py_only, use_sym_expr=use_sym_expr
    )
    tasklet.code = CodeBlock(code=new_code, language=tasklet.code.language)


from dace.sdfg.narrowing import as_basic
