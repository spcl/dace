# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
# This module is derived from astunparse: https://github.com/simonpercivall/astunparse
##########################################################################
### astunparse LICENSES
# LICENSE
# ==================
#
# Copyright (c) 2014, Simon Percivall
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
#
# * Neither the name of AST Unparser nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
#
# PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2
# --------------------------------------------
#
# 1. This LICENSE AGREEMENT is between the Python Software Foundation
# ("PSF"), and the Individual or Organization ("Licensee") accessing and
# otherwise using this software ("Python") in source or binary form and
# its associated documentation.
#
# 2. Subject to the terms and conditions of this License Agreement, PSF hereby
# grants Licensee a nonexclusive, royalty-free, world-wide license to reproduce,
# analyze, test, perform and/or display publicly, prepare derivative works,
# distribute, and otherwise use Python alone or in any derivative version,
# provided, however, that PSF's License Agreement and PSF's notice of copyright,
# i.e., "Copyright (c) 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010,
# 2011, 2012, 2013, 2014 Python Software Foundation; All Rights Reserved" are retained
# in Python alone or in any derivative version prepared by Licensee.
#
# 3. In the event Licensee prepares a derivative work that is based on
# or incorporates Python or any part thereof, and wants to make
# the derivative work available to others as provided herein, then
# Licensee hereby agrees to include in any such work a brief summary of
# the changes made to Python.
#
# 4. PSF is making Python available to Licensee on an "AS IS"
# basis.  PSF MAKES NO REPRESENTATIONS OR WARRANTIES, EXPRESS OR
# IMPLIED.  BY WAY OF EXAMPLE, BUT NOT LIMITATION, PSF MAKES NO AND
# DISCLAIMS ANY REPRESENTATION OR WARRANTY OF MERCHANTABILITY OR FITNESS
# FOR ANY PARTICULAR PURPOSE OR THAT THE USE OF PYTHON WILL NOT
# INFRINGE ANY THIRD PARTY RIGHTS.
#
# 5. PSF SHALL NOT BE LIABLE TO LICENSEE OR ANY OTHER USERS OF PYTHON
# FOR ANY INCIDENTAL, SPECIAL, OR CONSEQUENTIAL DAMAGES OR LOSS AS
# A RESULT OF MODIFYING, DISTRIBUTING, OR OTHERWISE USING PYTHON,
# OR ANY DERIVATIVE THEREOF, EVEN IF ADVISED OF THE POSSIBILITY THEREOF.
#
# 6. This License Agreement will automatically terminate upon a material
# breach of its terms and conditions.
#
# 7. Nothing in this License Agreement shall be deemed to create any
# relationship of agency, partnership, or joint venture between PSF and
# Licensee.  This License Agreement does not grant permission to use PSF
# trademarks or trade name in a trademark sense to endorse or promote
# products or services of Licensee, or any third party.
#
# 8. By copying, installing or otherwise using Python, Licensee
# agrees to be bound by the terms and conditions of this License
# Agreement.
##########################################################################
### END OF astunparse LICENSES

import ast
import contextvars
import inspect
import operator
import re
import sys
import warnings
from collections.abc import Mapping
from functools import lru_cache
from io import StringIO
from numbers import Number

import numpy as np
import sympy

import dace
from dace import cpf_lowering, dtypes
from dace.sdfg import type_inference

# Large float and imaginary literals get turned into infinities in the AST.
# We unparse those infinities to INFSTR.
INFSTR = "1e" + repr(sys.float_info.max_10_exp + 1)

#: Write-only conditional write: ``out = IT(cond, value)`` assigns ``value`` only where ``cond``
#: holds and leaves ``out`` untouched otherwise. Sibling of the ``ITE(c, t, e)`` blend, but with
#: NO else arm -- so it has no value to return when the predicate is false and cannot be a
#: function like ``ITE`` (see ``runtime/include/dace/ITE.h``). It is unparsed as a guarded
#: statement instead; see :meth:`CPPUnparser._conditional_write_parts`.
CONDITIONAL_WRITE_FUNC = "IT"

_py2c_nameconst = {True: "true", False: "false", None: "nullptr"}

_py2c_reserved = {"True": "true", "False": "false", "None": "nullptr", "inf": "INFINITY", "nan": "NAN"}

# DaCe typeclass names usable as cast "functions" in expressions (e.g. a
# ``float64(x)`` / ``int32(x)`` produced by sympy lowering or the Fortran
# bridge).  Each is a ``dace::``-namespaced typedef in the runtime headers,
# so a bare call must be namespaced to resolve -- exactly the way an explicit
# ``dace.float64(x)`` is lowered to ``dace::float64(x)``.  Built from the
# canonical typeclass->string map, which already carries the ``dace::``
# prefix and naturally excludes the plain C++ builtins (``int`` / ``float`` /
# ``bool`` / ``complex``), whose bare functional casts are valid as-is.
_typecast_func_to_cpp = {s.split("::")[-1]: s for s in dtypes.TYPECLASS_TO_STRING.values()}


def int_quotient(left: int, right: int) -> int:
    """``left / right`` as C++ divides integers: rounded toward zero."""
    return abs(left) // abs(right) * (1 if (left < 0) == (right < 0) else -1)


#: The integer operators :func:`fold_integer_literals` evaluates. ``%`` is C's in an SDFG, Python's is ``PyMod``.
LITERAL_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: lambda left, right: left - right * int_quotient(left, right),
    ast.Pow: operator.pow,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
}

#: Every C++ spelling a DaCe typeclass has. ``dace.float32(x)`` arrives at the printer as a CALL to
#: one of these, because ``cpp.DaCeKeywordRemover.visit_Attribute`` rewrites the attribute to the
#: typeclass's ``ctype`` before unparsing.
_CTYPE_NAMES = frozenset(typeclass.ctype for typeclass in dtypes.TYPECLASS_TO_STRING)

#: Class-typed floats (``dace::float16``, ...): a literal operand next to one is cast to its type.
_IMPLICITLY_CONVERTING_TYPES = frozenset(dtypes.FLOAT_TYPES - {dtypes.float32, dtypes.float64})


def _is_int_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is int


def _is_str_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def interleave(inter, f, seq, **kwargs):
    """
    Call f on each item in seq, calling inter() in between.
    f can accept optional arguments (kwargs)
    """
    seq = iter(seq)
    try:
        f(next(seq), **kwargs)
    except StopIteration:
        pass
    else:
        for x in seq:
            inter()
            f(x, **kwargs)


def numeric_literal_value(node: ast.AST):
    """The numeric value of a literal operand (``2``, ``2.5``, ``2.5j``) including a unary sign
    (``-1.5``), or ``None`` if ``node`` is not one.

    A negative literal reaches the unparser as ``UnaryOp(USub, Constant)`` rather than a signed
    ``Constant``, so a caller inspecting ``ast.Constant`` alone misses exactly the negative half of
    the cases. ``bool`` is excluded (an ``int`` subclass, but not a numeric literal here). Unlike
    :func:`numeric_power_value` -- which serves the ``**`` lowering and is therefore real-only and
    also folds ``abs`` / ``sqrt`` / dtype casts -- this recognizes COMPLEX literals and nothing but
    literals.
    """
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return None
        return node.value if isinstance(node.value, (int, float, complex)) else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = numeric_literal_value(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    return None


def numeric_power_value(node: ast.AST):
    """Constexpr-evaluate the ``**`` exponent to its numeric value, or ``None`` if it is not a
    compile-time constant.

    Used by the ``**`` code generator so a constant exponent lowers to an ``ipow`` product (integral
    result) or a ``sqrt`` (a +/-0.5 result) instead of a libm ``pow`` call. Each operand is evaluated
    recursively; the recognized forms are:

    * a bare numeric literal (``2`` / ``2.0``) and its unary negation (``-3``);
    * ``abs(...)`` and ``sqrt(...)`` of a constant (a perfect square folds to an integer, e.g.
      ``sqrt(4)`` -> ``2`` -> ``ipow(x, 2)``);
    * a dtype cast ``TYPE(...)``, applied with C ``static_cast`` semantics so the folded exponent
      MATCHES the runtime value: a float cast rounds to that precision (``float64(2)`` -> ``2``); an
      integer cast wraps two's-complement (``int8(300)`` -> ``44``, ``uint32(-1)`` -> ``4294967295``),
      which are valid ``ipow`` exponents.

    A ``bool`` literal, or any non-numeric / non-constant / unrecognized operand, returns ``None`` and
    stays on the general ``pow`` path.
    """
    if isinstance(node, ast.Constant):
        # ``bool`` is an ``int`` subclass; treat only real int/float literals as powers.
        if isinstance(node.value, bool):
            return None
        return node.value if isinstance(node.value, (int, float)) else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = numeric_power_value(node.operand)
        return None if inner is None else -inner
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        func = node.func
        if isinstance(func, ast.Attribute):
            leaf = func.attr
        elif isinstance(func, ast.Name):
            leaf = func.id
        else:
            return None
        inner = numeric_power_value(node.args[0])
        if inner is None:
            return None
        if leaf in ("abs", "fabs"):
            return abs(inner)
        if leaf in ("sqrt", "sqrtf") and inner >= 0:
            return inner**0.5  # a perfect square yields an exact integer-valued float (ipow); else pow
        # A dtype cast: apply C ``static_cast`` semantics so the folded exponent equals the runtime one.
        typeclass = vars(dtypes).get(leaf) if leaf in _typecast_func_to_cpp else None
        if typeclass is not None:
            if np.issubdtype(typeclass.type, np.floating):
                return float(typeclass.type(inner))  # round to the cast precision (exact for tiny exponents)
            if np.issubdtype(typeclass.type, np.integer):
                bits = typeclass.bytes * 8
                wrapped = int(inner) & ((1 << bits) - 1)  # two's-complement wrap (matches static_cast)
                if np.issubdtype(typeclass.type, np.signedinteger) and wrapped >= (1 << (bits - 1)):
                    wrapped -= 1 << bits
                return wrapped
        return None
    return None


#: The float exponents whose product (or reciprocal) rounds like libm ``pow``: ``x * x`` and ``1 / x`` round once,
#: as ``pow(x, 2.0)`` and ``pow(x, -1.0)`` do, but ``x * x * x`` rounds twice where ``pow(x, 3.0)`` rounds once.
EXACT_FLOAT_POWERS = (-1.0, 0.0, 1.0, 2.0)


def product_power(value: int | float | None, pow_rounding: bool) -> int | None:
    """The integer exponent when ``x ** value`` lowers to a product, else ``None`` (libm ``pow``).

    Every integral exponent is a product, except under ``pow_rounding`` (the CPF dialects, whose reference is
    Python, NumPy or Numba: all three compute ``x ** 3.0`` with ``pow``): there a float exponent is a product only
    in :data:`EXACT_FLOAT_POWERS`."""
    if value is None or int(value) != value:
        return None
    if pow_rounding and isinstance(value, float) and value not in EXACT_FLOAT_POWERS:
        return None
    return int(value)


class LocalScheme:
    def is_defined(self, local_name, current_depth):
        raise NotImplementedError("Abstract class")

    def define(self, local_name, lineno, depth):
        raise NotImplementedError("Abstract class")

    def clear_scope(self, from_indentation):
        raise NotImplementedError("Abstract class")


#: Set while a Python tasklet of a GPU kernel prints.
KERNEL_TASKLET = contextvars.ContextVar("kernel_tasklet", default=False)


class CPPLocals(LocalScheme):
    def __init__(self):
        # Maps local name to a 3-tuple of line number, scope (measured in indentation) and type
        self.locals = {}
        #: The C dialect's dace type name of each local a standalone printer declared, which every later
        #: statement of the tasklet reads through its own printer.
        self.c_types: dict[str, str] = {}

    def is_defined(self, local_name, current_depth):
        return local_name in self.locals

    def define(self, local_name, lineno, depth, dtype=None):
        self.locals[local_name] = (lineno, depth, dtype)

    def get_name_type_associations(self):
        # returns a dictionary containing "local_name" -> type associations
        locals_dict = {}
        for local_name, (lineno, depth, dtype) in self.locals.items():
            locals_dict[local_name] = dtype
        return locals_dict

    def clear_scope(self, from_indentation):
        """Clears all locals defined in indentation 'from_indentation' and deeper"""
        toremove = set()
        for local_name, (lineno, depth, dtype) in self.locals.items():
            if depth >= from_indentation:
                toremove.add(local_name)

        for var in toremove:
            del self.locals[var]
            self.c_types.pop(var, None)


def c_literal_type(value) -> str | None:
    """The dace type name of the C literal :meth:`CPPUnparser._Num` prints for ``value``, or ``None``.

    A Python integer carries the suffix ``_Num`` gives it; a NumPy integer is printed bare, and a bare
    decimal literal too wide for ``int`` is a ``long``.
    """
    if isinstance(value, (bool, np.bool_)):
        return "int32"
    if isinstance(value, (complex, np.complexfloating)):
        return dtypes.dtype_to_typeclass(type(value)).to_string()
    if isinstance(value, (float, np.floating)):
        return "float64"
    if isinstance(value, np.integer):
        return "int32" if int(value).bit_length() < 32 else "int64"
    if isinstance(value, int):
        bits = value.bit_length()
        if bits < 32:
            return "int32"
        if bits == 32:
            return "uint32" if value >= 0 else "int64"
        return "int64" if bits <= 63 else "uint64"
    return None


def fold_integer_literals(node: ast.expr) -> tuple[int, bool] | None:
    """The value of integer arithmetic between literals alone, and whether C++ computes another one because a value on
    the way leaves ``int``. ``None`` for any other expression."""
    if isinstance(node, ast.Constant):
        value = node.value
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
            return None
        return int(value), False
    if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.USub, ast.UAdd, ast.Invert):
        operands = [node.operand]
    elif isinstance(node, ast.BinOp) and type(node.op) in LITERAL_OPERATORS:
        operands = [node.left, node.right]
    else:
        return None
    folded = [fold_integer_literals(operand) for operand in operands]
    if any(item is None for item in folded):
        return None
    values = [value for value, _ in folded]
    differs = any(flag for _, flag in folded)
    if isinstance(node, ast.UnaryOp):
        value = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Invert: operator.invert}[type(node.op)](*values)
    else:
        left, right = values
        if isinstance(node.op, (ast.FloorDiv, ast.Mod)) and right == 0:
            return None
        if isinstance(node.op, (ast.Pow, ast.LShift, ast.RShift)) and not 0 <= right <= 64:
            return None
        value = LITERAL_OPERATORS[type(node.op)](left, right)
    return value, differs or not -(2**31) <= value < 2**31


def declared_width(node: ast.expr) -> str:
    """``"int64"`` if ``node`` names a symbol the SDFG being generated declares with 64 bits, else ``""``."""
    # Avoid import loop
    from dace import symbolic

    for name in ast.walk(node):
        if isinstance(name, ast.Name):
            declared = symbolic.declared_symbol_dtype(name.id)
            if declared in (dtypes.int64, dtypes.uint64):
                return "int64"
    return ""


def quotient_exponent(node: ast.expr) -> tuple[ast.expr, ast.expr, bool] | None:
    """``(p, q, negated)`` for a ``p/q`` or ``-(p/q)`` exponent, else ``None``."""
    negated = isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
    quotient = node.operand if negated else node
    if isinstance(quotient, ast.BinOp) and isinstance(quotient.op, ast.Div):
        return quotient.left, quotient.right, negated
    return None


def runtime_call(name: str, arguments: list[str], types: tuple[str | None, ...] | None = None) -> str:
    """A call to a DaCe runtime function, spelled for the ambient dialect.

    Under :attr:`~dace.cpf_lowering.Dialect.RUNTIME` this is the call the generators have always
    emitted. Under ``STANDALONE`` the name goes through :mod:`dace.cpf_lowering`, which either
    renames it to the standard library, rewrites the call into an expression, or names an inline
    definition CPF emits at the top of the unit.

    A ``dace::``-qualified name with no lowering RAISES rather than passing through: the header
    that declares it is not included, so passing it through would produce a translation unit that
    does not build, and the C++ error would name a symbol rather than the SDFG construct that
    asked for it.

    :param name: the function as the ordinary generators spell it, qualified or not.
    :param arguments: the already-printed argument expressions.
    :param types: the dace type name of each argument, which the C dialect names a typed helper after.
    :returns: the call (or the expression that replaces it).
    :raises NotImplementedError: if a runtime function has no standalone spelling.
    """
    if cpf_lowering.standalone():
        dialect = cpf_lowering.active_dialect()
        bare = name.rsplit("::", 1)[-1]
        lowered = cpf_lowering.lowering_for(bare, tuple(arguments), dialect, types)
        if lowered is not None:
            return lowered
        if cpf_lowering.needs_definition(bare, dialect):
            # CPF emits this one's definition at the top of the unit, under the SAME name -- so the
            # call keeps its shape and only loses the namespace it was qualified with.
            return "%s(%s)" % (bare, ", ".join(arguments))
        if name.startswith("dace::"):
            raise NotImplementedError(
                f"CPF has no standalone spelling for the DaCe runtime function {name!r}; "
                "it is declared by a header CPF does not include"
            )
    return "%s(%s)" % (name, ", ".join(arguments))


class CPPUnparser:
    """Methods in this class recursively traverse an AST and
    output C++ source code for the abstract syntax; original formatting
    is disregarded."""

    def __init__(
        self,
        tree,
        depth,
        locals,
        file=sys.stdout,
        indent_output=True,
        expr_semicolon=True,
        indent_offset=0,
        type_inference=False,
        defined_symbols=None,
        language=dace.dtypes.Language.CPP,
        data_names=None,
        c_operators=False,
    ):

        self.f = file
        #: The names among ``defined_symbols`` that are data, declared at exactly their dtype.
        self.data_names = frozenset(data_names or ())
        self.future_imports = []
        self._indent = depth
        self.indent_output = indent_output
        self.indent_offset = indent_offset
        self.expr_semicolon = expr_semicolon
        self.defined_symbols = defined_symbols or {}
        self.type_inference = type_inference
        self.dtype = None
        self.locals = locals
        self.firstfill = True
        self.language = language
        self.c_operators = c_operators

        self.dispatch(tree)
        print(file=self.f)
        self.f.flush()

    def fill(self, text=""):
        """Indent a piece of text, according to the current indentation level"""

        if self.firstfill:
            if self.indent_output:
                self.f.write("    " * (self._indent + self.indent_offset) + text)
            else:
                self.f.write(text)
            self.firstfill = False
        elif self.indent_output:
            self.f.write("\n" + "    " * (self._indent + self.indent_offset) + text)
        else:
            self.f.write("\n" + text)

    def write(self, text):
        """Append a piece of text to the current line"""
        self.f.write(str(text))

    def render(self, node) -> str:
        """The C++ text ``node`` unparses to, captured instead of written.

        Needed because a dialect lowering can be an EXPRESSION over its arguments
        (``reciprocal(x)`` becomes ``(1 / (x))``), and an expression template has to be filled in
        with argument text -- which the incremental ``dispatch``/``write`` path never materializes.
        """
        stream = StringIO()
        saved, self.f = self.f, stream
        try:
            self.dispatch(node)
        finally:
            self.f = saved
        return stream.getvalue()

    def emit_call(self, name: str, arguments) -> None:
        """Write a call to the runtime function ``name`` over the argument AST nodes."""
        types = self.c_argument_types(arguments)
        if types is None and cpf_lowering.standalone() and name.rsplit("::", 1)[-1] in ("conj", "conjugate"):
            # Typed in C++ too: a real argument makes the conjugate the identity, not a std::complex.
            types = tuple(self.c_type(node) for node in arguments)
        self.write(runtime_call(name, [self.render(node) for node in arguments], types))

    def c_float_mod(self, op: ast.operator, left: ast.AST, right: ast.AST) -> bool:
        """Whether C's ``left % right`` is printed as ``c_mod``: C has no ``%`` on floating point. Tasklet code does not
        know its operand types here, so it always calls ``c_mod``, which is ``%`` on integers; a symbolic expression
        has chosen its operators."""
        if isinstance(op, ast.Mod) and not self.c_operators:
            return True
        return (
            isinstance(op, ast.Mod)
            and cpf_lowering.standalone_c()
            and self.c_type(ast.BinOp(left=left, op=op, right=right)) in cpf_lowering.C_FLOATING_RANKS
        )

    def c_argument_types(self, arguments) -> tuple[str | None, ...] | None:
        """Each argument node's C type (:meth:`c_type`) when rendering the C dialect, else ``None``."""
        return tuple(self.c_type(node) for node in arguments) if cpf_lowering.standalone_c() else None

    def c_power_type(self, node: ast.BinOp) -> str | None:
        """The C type of a printed power: an integer literal exponent is a product, ``0.5`` a square root."""
        base = self.c_type(node.left)
        if base is None:
            return None
        power = numeric_power_value(node.right)
        if power is not None and int(power) == power:
            if power < 0 and self.c_integral(node.left):
                return "float64"
            return cpf_lowering.c_common_type((base,))
        if power is not None and float(power) in (0.5, -0.5):
            return cpf_lowering.c_math_result_type("sqrt", (base,))
        if quotient_exponent(node.right) is not None:
            return cpf_lowering.c_math_result_type("pow", (base, base))
        exponent = self.c_type(node.right)
        return None if exponent is None else cpf_lowering.c_math_result_type("pow", (base, exponent))

    def c_integral(self, node: ast.AST) -> bool:
        """Whether ``node`` prints as a C integer value."""
        dtype = self.c_type(node)
        return dtype is not None and cpf_lowering.c_common_type((dtype,)) in cpf_lowering.C_INTEGER_RANKS

    def c_name_dtype(self, name: str):
        """The type the caller declared ``name`` with, or ``None``."""
        return self.defined_symbols.get(name)

    def c_scalar_type(self, dtype) -> str | None:
        """The dace type name of an arithmetic ``dtype``, a typeclass or a C spelling, or ``None``."""
        if isinstance(dtype, str):
            return cpf_lowering.C_CTYPE_DTYPES.get(dtype)
        if not isinstance(dtype, dtypes.typeclass) or isinstance(dtype, (dtypes.pointer, dtypes.vector)):
            return None
        name = dtype.to_string()
        return name if cpf_lowering.c_arithmetic(name) else None

    def c_data_name(self, name: str) -> bool:
        """Whether ``name`` is data, which the unit declares at exactly its dtype, rather than a symbol."""
        return name in self.data_names

    def refuse_deduced_declaration(self, construct: str) -> None:
        """Refuse ``construct`` in a standalone unit, whose declarations spell their type: C++ spells it ``auto``."""
        if cpf_lowering.standalone():
            raise NotImplementedError(
                f"CPF cannot render {construct} in a tasklet: it declares a variable whose type the printer cannot name"
            )

    def standalone_local_ctype(self, name: str, value: ast.AST) -> str:
        """The type a standalone unit declares tasklet local ``name`` with: the type of the value it is bound to.

        C++ gives a comparison ``bool`` where C gives ``int``; every other value converts alike in both.

        :raises NotImplementedError: if the printer cannot tell the value's type.
        """
        dtype = self.c_type(value)
        if dtype is None:
            raise NotImplementedError(
                f"CPF cannot declare the tasklet local {name!r}: the printer resolved no type "
                f"for {cppunparse(value, expr_semicolon=False)}"
            )
        comparison = isinstance(value, (ast.Compare, ast.BoolOp)) or (
            isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.Not)
        )
        if comparison and not cpf_lowering.standalone_c():
            dtype = "bool"
        self.locals.c_types[name] = dtype
        return cpf_lowering.ctype_for(dtypes.dtype_to_typeclass(np.dtype(dtype).type).ctype)

    def c_type(self, node: ast.AST) -> str | None:
        """The dace type name of the C value ``node`` prints as, or ``None`` when it cannot be told.

        Follows C rather than NumPy: an integer literal is an ``int``, an integer operand beside a
        ``float`` makes a ``float``, and binary operands meet at the usual arithmetic conversions. Data
        has the type it was declared with; a symbol is taken as
        :func:`~dace.cpf_lowering.c_symbol_type` says, since its recorded width is not its declared one.
        """
        if isinstance(node, ast.Constant):
            return c_literal_type(node.value)
        if isinstance(node, ast.Name):
            if node.id in self.locals.c_types:
                return self.locals.c_types[node.id]
            dtype = self.c_scalar_type(self.c_name_dtype(node.id))
            if dtype is None or self.c_data_name(node.id):
                return dtype
            return cpf_lowering.c_symbol_type(dtype)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            pointer = self.c_name_dtype(node.value.id)
            return self.c_scalar_type(pointer.base_type) if isinstance(pointer, dtypes.pointer) else None
        if isinstance(node, (ast.Compare, ast.BoolOp)) or (
            isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)
        ):
            return "int32"
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "dace"
            and node.func.attr in _typecast_func_to_cpp
            and len(node.args) == 1
            and not node.keywords
        ):
            # ``dace.int64(x)`` prints as the C cast ``(int64_t)(x)`` (see ``_Call``), so it has the cast's type.
            return node.func.attr if cpf_lowering.c_arithmetic(node.func.attr) else None
        operands: list[ast.AST] = []
        if isinstance(node, ast.UnaryOp):
            operands = [node.operand]
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.LShift, ast.RShift)):
            operands = [node.left]
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            return self.c_power_type(node)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.FloorDiv, ast.Mod)):
            types = (self.c_type(node.left), self.c_type(node.right))
            if any(dtype is None for dtype in types):
                return None
            return cpf_lowering.c_helper_dispatch("py_floor" if isinstance(node.op, ast.FloorDiv) else "c_mod", types)
        elif isinstance(node, ast.BinOp) and not isinstance(node.op, ast.MatMult):
            operands = [node.left, node.right]
        elif isinstance(node, ast.IfExp):
            operands = [node.body, node.orelse]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            if node.func.id in self._typecast_funcs or node.func.id in _typecast_func_to_cpp:
                return node.func.id if cpf_lowering.c_arithmetic(node.func.id) else None
            if node.func.id in cpf_lowering.C_CTYPE_DTYPES:
                return cpf_lowering.C_CTYPE_DTYPES[node.func.id]
            bare = node.func.id.rsplit("::", 1)[-1]
            bare = self.modulo_calls.get(bare, bare)
            if bare in cpf_lowering.C_TYPED_MATH:
                types = tuple(self.c_type(argument) for argument in node.args)
                return None if any(dtype is None for dtype in types) else cpf_lowering.c_math_result_type(bare, types)
            if bare == "iround":
                return "int32"
            if node.func.id in cpf_lowering.C_TYPED_HELPER_RESULTS:
                return cpf_lowering.C_TYPED_HELPER_RESULTS[node.func.id]
            spec = cpf_lowering.c_helper_spec(bare, len(node.args))
            if spec is not None:
                return cpf_lowering.c_helper_result_type(spec, tuple(self.c_type(argument) for argument in node.args))
            # Instantiated at the type their arguments convert to, which is also what they return.
            if node.func.id in ("min", "max", "Min", "Max", "int_floor", "py_floor", "Mod"):
                operands = list(node.args)
        types = tuple(self.c_type(operand) for operand in operands)
        if not types or any(dtype is None for dtype in types):
            return None
        return cpf_lowering.c_common_type(types)

    def typecast(self, ctype: str, argument: str) -> str:
        """A numeric cast of ``argument`` to ``ctype``, spelled for the ambient dialect.

        A tasklet's ``float64(x)`` prints as a call to the ``dace::float64`` typedef, which is a
        name from ``types.h``. Standalone C++ spells the same type with the language's own
        (``double(x)``); C has no functional cast, so it needs the cast-expression form.
        """
        if not cpf_lowering.standalone():
            return "%s(%s)" % (ctype, argument)
        spelled = cpf_lowering.ctype_for(ctype, cpf_lowering.active_dialect())
        if cpf_lowering.standalone_c():
            return "((%s)(%s))" % (spelled, argument)
        return "%s(%s)" % (spelled, argument)

    def enter(self):
        """Print '{', and increase the indentation."""
        self.write(" {")
        self._indent += 1

    def leave(self):
        """Decrease the indentation and print '}'."""
        self._indent -= 1
        self.fill()
        self.write("}")
        # Clear locals defined inside scope
        self.locals.clear_scope(self._indent + 1)

    def dispatch(self, tree):
        """Dispatcher function, dispatching tree type T to method _T."""
        try:
            tree = iter(tree)
            for t in tree:
                self.dispatch(t)
        except TypeError:
            meth = getattr(self, "_" + tree.__class__.__name__)
            return meth(tree)

    ############### Unparsing methods ######################
    # There should be one method per concrete grammar type #
    # Constructors should be grouped by sum type. Ideally, #
    # this would follow the order in the grammar, but      #
    # currently doesn't.                                   #
    ########################################################

    def _Module(self, tree):
        for stmt in tree.body:
            self.dispatch(stmt)

    def _Interactive(self, tree):
        for stmt in tree.body:
            self.dispatch(stmt)

    def _Expression(self, tree):
        self.dispatch(tree.bod)

    # stmt
    def _Expr(self, tree):
        self.fill()
        self.dispatch(tree.value)
        if self.expr_semicolon:
            self.write(";")

    def _Import(self, t):
        raise NotImplementedError("Invalid C++")

    def _ImportFrom(self, t):
        raise NotImplementedError("Invalid C++")

    def dispatch_lhs_tuple(self, targets):
        # Decide whether to use the C++17 syntax for undefined variables or std::tie for defined variables
        if all(self.locals.is_defined(target.id, self._indent) for target in targets):
            defined = True
        elif any(self.locals.is_defined(target.id, self._indent) for target in targets):
            raise NotImplementedError("Invalid C++ (some variables in tuple were already defined)")
        else:
            defined = False

        if not defined:  # C++17 syntax: auto [a,b,...,z] = ...
            self.refuse_deduced_declaration("a tuple-unpacking assignment")
            self.write("auto [")
        else:  # C++14 syntax: std::tie(a,b,...,z) = ...
            self.write("std::tie(")

        first = True
        for target in targets:
            if not first:
                self.write(", ")
            self.locals.define(target.id, target.lineno, self._indent)
            self.dispatch(target)
            first = False

        if not defined:
            self.write("]")
        else:
            self.write(")")

    def _Assign(self, t):
        # A chained assignment (``a = b = value``) assigns the value to the last target, then each target to the
        # one before it. A target therefore passes on what it holds after its assignment, which is the old value
        # for a write-conflict resolution (an atomic read-modify-write).
        if len(t.targets) > 1:
            self._Assign(ast.copy_location(ast.Assign(targets=[t.targets[-1]], value=t.value), t))
            for target, source in zip(reversed(t.targets[:-1]), reversed(t.targets[1:])):
                self._Assign(ast.copy_location(ast.Assign(targets=[target], value=source), t))
            return

        self.fill()
        conditional_write = self._conditional_write_parts(t)
        if conditional_write is not None:
            target, cond, value = conditional_write
            self.write("if (")
            self.dispatch(cond)
            self.write(") { ")
            self.dispatch(target)
            self.write(" = ")
            self.dispatch(value)
            self.write("; }")
            return

        target = t.targets[0]
        if isinstance(target, ast.Tuple):
            if len(target.elts) > 1:
                self.dispatch_lhs_tuple(target.elts)
                target = None
            else:
                target = target.elts[0]

        if (
            target
            and not isinstance(target, (ast.Subscript, ast.Attribute))
            and not self.locals.is_defined(target.id, self._indent)
        ):
            # if the target is already defined, do not redefine it
            if self.defined_symbols is None or target.id not in self.defined_symbols:
                # we should try to infer the type
                if self.type_inference is True:
                    # Perform type inference
                    # Build dictionary with symbols
                    def_symbols = {}
                    def_symbols.update(self.locals.get_name_type_associations())
                    def_symbols.update(self.defined_symbols)
                    inferred_symbols = type_inference.infer_types(t, def_symbols)
                    inferred_type = inferred_symbols[target.id]
                    if inferred_type is None:
                        raise RuntimeError(f'Failed to infer type of "{target.id}".')

                    self.locals.define(target.id, t.lineno, self._indent, inferred_type)
                    self.write(dace.dtypes._CTYPES[inferred_type.type] + " ")
                else:
                    # The type is still recorded where it is known, for expressions that depend on it (e.g., the
                    # real part of a complex number)
                    self.locals.define(target.id, t.lineno, self._indent, self._expr_type(t.value))
                    if cpf_lowering.standalone():
                        self.write(self.standalone_local_ctype(target.id, t.value) + " ")
                    else:
                        self.write("auto ")

        # dispatch target
        if target:
            self.dispatch(target)

        self.write(" = ")
        self.dispatch(t.value)
        # self.dtype = inferred_type
        self.write(";")

    def _conditional_write_parts(self, t):
        """Match a lone ``<target> = IT(<cond>, <value>)`` assignment.

        The target is never declared here, only assigned: ``IT`` writes a destination that already
        exists -- a tasklet OUT connector declared by the tasklet preamble, or, once the write is a
        dynamic memlet, the destination the connector was substituted with (a scalar the codegen
        allocated at function scope). Declaring it under the guard (``if (c) { auto x = v; }``)
        would scope it to the branch and leave the false path referring to nothing.

        This deliberately does not verify that the target is declared. ``self.locals`` only tracks
        declarations this unparser emitted, so it cannot see the function-scope allocation behind a
        substituted connector -- and treating "unknown" as "do not lower" is not a safe fallback:
        ``IT`` is not a C++ function, so anything that reaches the ordinary assignment path fails to
        compile regardless. Lowering unconditionally turns a would-be ``'IT' was not declared``
        error into correct code where the destination exists, and into a plain undeclared-identifier
        error on the destination itself where it does not.

        :param t: The ``ast.Assign`` node being unparsed.
        :returns: ``(target, cond, value)`` AST nodes, or ``None`` if this is an ordinary assign.
        """
        value = t.value
        if not (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == CONDITIONAL_WRITE_FUNC
            and len(value.args) == 2
        ):
            return None
        if len(t.targets) != 1:
            return None
        target = t.targets[0]
        if not isinstance(target, (ast.Subscript, ast.Attribute, ast.Name)):
            return None
        return target, value.args[0], value.args[1]

    def _AugAssign(self, t):
        self.fill()
        self.dispatch(t.target)
        if self._is_floored(t.op):
            self.write(" = ")
            self._modulo_call(self.floored_functions[type(t.op)], t.target, t.value)
        # Operations that require a function call
        elif self.c_float_mod(t.op, t.target, t.value):
            operands = [t.target, t.value]
            self.write(
                " = " + runtime_call("c_mod", [self.render(node) for node in operands], self.c_argument_types(operands))
            )
        elif t.op.__class__.__name__ in self.funcops:
            separator, func = self.funcops[t.op.__class__.__name__]
            self.write(" = " + func + "(")
            self.dispatch(t.target)
            self.write(separator + " ")
            self.dispatch(t.value)
            self.write(")")
        else:
            self.write(" " + self.binop[t.op.__class__.__name__] + "= ")
            self.dispatch(t.value)
        self.write(";")

    def _AnnAssign(self, t):
        self.fill()

        if isinstance(t.target, ast.Tuple):
            if len(t.target.elts) > 1:
                self.dispatch_lhs_tuple(t.target.elts)
            else:
                target = t.target.elts[0]
        else:
            target = t.target

        # Assignment of the form x: int = 0 is converted to int x = (int)0;
        if not self.locals.is_defined(target.id, self._indent):
            if self.type_inference is True:
                # get the type indicated into the annotation
                def_symbols = self.defined_symbols.copy()
                def_symbols.update(self.locals.get_name_type_associations())
                inferred_symbols = type_inference.infer_types(t, def_symbols)
                inferred_type = inferred_symbols[target.id]

                self.locals.define(target.id, t.lineno, self._indent, inferred_type)
            else:
                self.locals.define(target.id, t.lineno, self._indent)

            self.dispatch(t.annotation)
            self.write(" ")
        if not t.simple:
            self.write("(")
        self.dispatch(t.target)
        if not t.simple:
            self.write(")")
        if t.value:
            self.write(" = (")
            self.dispatch(t.annotation)
            self.write(")")
            self.dispatch(t.value)
        self.write(";")

    def _Return(self, t):
        self.fill("return")
        if t.value:
            self.write(" ")
            self.dispatch(t.value)
        self.write(";")

    def _Pass(self, t):
        self.fill(";")

    def _Break(self, t):
        self.fill("break;")

    def _Continue(self, t):
        self.fill("continue;")

    def _Delete(self, t):
        raise NotImplementedError("Invalid C++")

    def _Assert(self, t):
        self.fill("assert(")
        self.dispatch(t.test)
        if t.msg:
            self.write(", ")
            self.dispatch(t.msg)
        self.write(");")

    def _Exec(self, t):
        raise NotImplementedError("Invalid C++")

    def _Print(self, t):
        do_comma = False
        if t.dest:
            self.fill("fprintf(")
            self.dispatch(t.dest)
            do_comma = True
        else:
            self.fill("printf(")

        for e in t.values:
            if do_comma:
                self.write(", ")
            else:
                do_comma = True
            self.dispatch(e)
        if not t.nl:
            self.write(",")

        self.write(");")

    def _Global(self, t):
        raise NotImplementedError("Invalid C++")

    def _Nonlocal(self, t):
        raise NotImplementedError("Invalid C++")

    def _Yield(self, t):
        raise NotImplementedError("Invalid C++")

    def _YieldFrom(self, t):
        raise NotImplementedError("Invalid C++")

    def _Raise(self, t):
        self.fill("throw")

        if not t.exc:
            assert not t.cause
            return
        self.write(" ")
        self.dispatch(t.exc)
        if t.cause:
            raise NotImplementedError("Invalid C++")

        self.write(";")

    def _Try(self, t):
        self.fill("try")
        self.enter()
        self.dispatch(t.body)
        self.leave()
        for ex in t.handlers:
            self.dispatch(ex)
        if t.orelse:
            raise NotImplementedError("Invalid C++")
        if t.finalbody:
            self.fill("finally")
            self.enter()
            self.dispatch(t.finalbody)
            self.leave()

    def _TryExcept(self, t):
        self.fill("try")
        self.enter()
        self.dispatch(t.body)
        self.leave()

        for ex in t.handlers:
            self.dispatch(ex)
        if t.orelse:
            raise NotImplementedError("Invalid C++")

    def _TryFinally(self, t):
        if len(t.body) == 1 and isinstance(t.body[0], ast.TryExcept):
            # try-except-finally
            self.dispatch(t.body)
        else:
            self.fill("try")
            self.enter()
            self.dispatch(t.body)
            self.leave()

        self.fill("finally")
        self.enter()
        self.dispatch(t.finalbody)
        self.leave()

    def _ExceptHandler(self, t):
        self.fill("catch (")
        if t.type:
            self.dispatch(t.type)
        if t.name:
            self.write(t.name)
        self.write(")")
        self.enter()
        self.dispatch(t.body)
        self.leave()

    def _write_constant(self, value):
        result = repr(value)
        if isinstance(value, (float, complex)):
            # Substitute overflowing decimal literal for AST infinities.
            self.write(result.replace("inf", INFSTR))
        # Special case for strings of containing byte literals (but are still strings).
        elif result.find("b'") >= 0:
            self.write(result)
        else:
            towrite = result
            if result.startswith("'"):
                towrite = result[1:-1].replace('"', '\\"')
                towrite = f'"{towrite}"'
            self.write(towrite)

    def _Constant(self, t):
        value = t.value
        if value is True or value is False or value is None:
            self.write(_py2c_nameconst[value])
        elif isinstance(value, (Number, np.bool_)):
            self._Num(t)
        elif isinstance(value, tuple):
            self.write("(")
            if len(value) == 1:
                self._write_constant(value[0])
                self.write(",")
            else:
                interleave(lambda: self.write(", "), self._write_constant, value)
            self.write(")")
        elif value is Ellipsis:  # instead of `...` for Py2 compatibility
            self.write("...")
        else:
            self._write_constant(t.value)

    def _ClassDef(self, t):
        raise NotImplementedError("Classes are unsupported")

    def _generic_FunctionDef(self, t, is_async=False):
        self.write("\n")
        for deco in t.decorator_list:
            self.fill("// Decorator: ")
            self.dispatch(deco)
        if is_async:
            self.write("/* async */ ")

        if getattr(t, "returns", False):
            if isinstance(t.returns, ast.Constant):
                if t.returns.value is None:
                    self.write("void")
                else:
                    self.dispatch(t.returns)
            else:
                self.dispatch(t.returns)

            self.fill(" " + t.name + "(")
        else:
            self.refuse_deduced_declaration(f"function {t.name!r} without a return annotation")
            self.fill("auto " + t.name + "(")

        self.dispatch(t.args)

        self.write(")")
        self.enter()
        self.dispatch(t.body)
        self.leave()

    def _FunctionDef(self, t):
        self._generic_FunctionDef(t)

    def _AsyncFunctionDef(self, t):
        self._generic_FunctionDef(t, is_async=True)

    def _generic_For(self, t, is_async=False):
        self.refuse_deduced_declaration("a for loop over an iterable")
        if is_async:
            self.fill("/* async */ for (")
        else:
            self.fill("for (")
        if isinstance(t.target, ast.Tuple):
            self.write("auto ")
            if len(t.target.elts) == 1:
                (elt,) = t.target.elts
                self.locals.define(elt.id, t.lineno, self._indent + 1)
                self.dispatch(elt)
            else:
                self.write("[")
                interleave(lambda: self.write(", "), self.dispatch, t.target.elts)
                for elt in t.target.elts:
                    self.locals.define(elt.id, t.lineno, self._indent + 1)
                self.write("]")

        else:
            if not self.locals.is_defined(t.target.id, self._indent):
                self.locals.define(t.target.id, t.lineno, self._indent + 1)
                self.write("auto ")
            self.dispatch(t.target)

        self.write(" : ")
        self.dispatch(t.iter)
        self.write(")")
        self.enter()
        self.dispatch(t.body)
        self.leave()
        if t.orelse:
            raise NotImplementedError("Invalid C++")

    def _For(self, t):
        self._generic_For(t)

    def _AsyncFor(self, t):
        self._generic_For(t, is_async=True)

    def _If(self, t):
        self.fill("if (")
        self.dispatch(t.test)
        self.write(")")
        self.enter()
        self.dispatch(t.body)
        self.leave()
        # collapse nested ifs into equivalent elifs.
        while t.orelse and len(t.orelse) == 1 and isinstance(t.orelse[0], ast.If):
            t = t.orelse[0]
            self.fill("else if (")
            self.dispatch(t.test)
            self.write(")")
            self.enter()
            self.dispatch(t.body)
            self.leave()
        # final else
        if t.orelse:
            self.fill("else")
            self.enter()
            self.dispatch(t.orelse)
            self.leave()

    def _While(self, t):
        self.fill("while (")
        self.dispatch(t.test)
        self.write(")")
        self.enter()
        self.dispatch(t.body)
        self.leave()
        if t.orelse:
            raise NotImplementedError("Invalid C++")

    def _generic_With(self, t, is_async=False):
        raise NotImplementedError("Invalid C++")

    def _With(self, t):
        self._generic_With(t)

    def _AsyncWith(self, t):
        self._generic_With(t, is_async=True)

    # expr
    def _Bytes(self, t):
        self._write_constant(t.s)

    def _Str(self, tree):
        result = tree.s
        self._write_constant(result)

    format_conversions = {97: "a", 114: "r", 115: "s"}

    def _FormattedValue(self, t):
        # FormattedValue(expr value, int? conversion, expr? format_spec)
        self.write("{")
        self.dispatch(t.value)
        if t.conversion is not None and t.conversion != -1:
            self.write("!")
            self.write(self.format_conversions[t.conversion])
            # raise NotImplementedError(ast.dump(t, True, True))
        if t.format_spec is not None:
            self.write(":")
            if _is_str_constant(t.format_spec):
                self.write(t.format_spec.value)
            else:
                self.dispatch(t.format_spec)
        self.write("}")

    def _JoinedStr(self, t):
        # JoinedStr(expr* values)
        self.write("f'''")
        for value in t.values:
            if _is_str_constant(value):
                self.write(value.value)
            else:
                self.dispatch(value)
        self.write("'''")

    def _Name(self, t):
        if t.id in _py2c_reserved:
            self.write(_py2c_reserved[t.id])
        else:
            self.write(t.id)

    def _Repr(self, t):
        raise NotImplementedError("Invalid C++")

    def _Num(self, t):
        t_n = t.value
        # numpy bools reach here (only Python True/False are caught in _Constant) and str() them
        # emits Python 'True'.
        if isinstance(t_n, (bool, np.bool_)):
            self.write("true" if t_n else "false")
            return

        repr_n = str(t_n)
        # For complex values, use ``dtype_to_typeclass`` -- of the value's OWN type, so a
        # complex64 literal does not widen to dace::complex128.
        if isinstance(t_n, (complex, np.complexfloating)):
            dtype = dtypes.dtype_to_typeclass(type(t_n))
            if cpf_lowering.standalone_c():
                repr_n = f"{cpf_lowering.C_COMPLEX_BUILDERS[str(dtype)]}({t_n.real}, {t_n.imag})"
            else:
                repr_n = f"{dtype}({t_n.real}, {t_n.imag})"

        # Handle large integer values
        if isinstance(t_n, int):
            bits = t_n.bit_length()
            if bits == 32:  # Integer, potentially unsigned
                if t_n >= 0:  # unsigned
                    repr_n += "U"
                else:  # signed, 64-bit
                    repr_n += "LL"
            elif 32 < bits <= 63:
                repr_n += "LL"
            elif bits == 64 and t_n >= 0:
                repr_n += "ULL"
            elif t_n == -(2**63):
                # INT64_MIN has no literal: 9223372036854775808 does not fit a signed 64-bit integer
                repr_n = "(-9223372036854775807LL - 1)"
            elif bits >= 64:
                warnings.warn(f"Value wider than 64 bits encountered in expression ({t_n}), emitting as-is")

        repr_n = repr_n.replace("inf", INFSTR)
        self.write(repr_n)

    def _List(self, t):
        raise NotImplementedError("Invalid C++")
        # self.write("[")
        # interleave(lambda: self.write(", "), self.dispatch, t.elts)
        # self.write("]")

    def _ListComp(self):
        raise NotImplementedError("Invalid C++")
        # self.write("[")
        # self.dispatch(t.elt)
        # for gen in t.generators:
        #    self.dispatch(gen)
        # self.write("]")

    def _GeneratorExp(self, t):
        raise NotImplementedError("Invalid C++")
        # self.write("(")
        # self.dispatch(t.elt)
        # for gen in t.generators:
        #    self.dispatch(gen)
        # self.write(")")

    def _SetComp(self, t):
        raise NotImplementedError("Invalid C++")
        # self.write("{")
        # self.dispatch(t.elt)
        # for gen in t.generators:
        #    self.dispatch(gen)
        # self.write("}")

    def _DictComp(self, t):
        raise NotImplementedError("Invalid C++")
        # self.write("{")
        # self.dispatch(t.key)
        # self.write(": ")
        # self.dispatch(t.value)
        # for gen in t.generators:
        #    self.dispatch(gen)
        # self.write("}")

    def _comprehension(self, t):
        raise NotImplementedError("Invalid C++")
        # if getattr(t, 'is_async', False):
        #    self.write(" async")
        # self.write(" for ")
        # self.dispatch(t.target)
        # self.write(" in ")
        # self.dispatch(t.iter)
        # for if_clause in t.ifs:
        #    self.write(" if ")
        #    self.dispatch(if_clause)

    def _IfExp(self, t):
        self.write("(")
        self.dispatch(t.test)
        self.write(" ? ")
        type_body = self.dispatch(t.body)
        self.write(" : ")
        type_orelse = self.dispatch(t.orelse)
        self.write(")")

    def _Set(self, t):
        raise NotImplementedError("Invalid C++")
        # assert(t.elts) # should be at least one element
        # self.write("{")
        # interleave(lambda: self.write(", "), self.dispatch, t.elts)
        # self.write("}")

    def _Dict(self, t):
        raise NotImplementedError("Invalid C++")
        # self.write("{")
        # def write_pair(pair):
        #    (k, v) = pair
        #    self.dispatch(k)
        #    self.write(": ")
        #    self.dispatch(v)
        # interleave(lambda: self.write(", "), write_pair, zip(t.keys, t.values))
        # self.write("}")

    def _Tuple(
        self,
        t,
    ):
        self.write("std::make_tuple(")
        if len(t.elts) == 1:
            (elt,) = t.elts
            self.dispatch(elt)
            self.write(",")
        else:
            interleave(lambda: self.write(", "), self.dispatch, t.elts)
        self.write(")")

    unop = {"Invert": "~", "Not": "!", "UAdd": "+", "USub": "-"}
    unop_lambda = {"Invert": (lambda x: ~x), "Not": (lambda x: not x), "UAdd": (lambda x: +x), "USub": (lambda x: -x)}

    def _UnaryOp(self, t):
        if self.write_integer_literals(t):
            return
        # Dispatch constants after applying the operation
        if isinstance(t.operand, ast.Constant):
            newval = self.unop_lambda[t.op.__class__.__name__](t.operand.value)
            newnode = ast.Constant(value=newval)
            self.dispatch(newnode)
            return

        self.write("(")
        # ``~`` is how sympy prints a logical NOT; C's bitwise ``~`` of a 0/1 value is never false.
        if isinstance(t.op, ast.Invert) and self.is_boolean(t.operand):
            self.write("!")
        else:
            self.write(self.unop[t.op.__class__.__name__])
        self.write(" ")
        self.dispatch(t.operand)
        self.write(")")

    def is_boolean(self, node: ast.AST) -> bool:
        """Whether ``node`` is a comparison or logical expression by its shape alone."""
        if isinstance(node, (ast.Compare, ast.BoolOp)):
            return True
        if isinstance(node, ast.UnaryOp):
            return isinstance(node.op, ast.Not) or (isinstance(node.op, ast.Invert) and self.is_boolean(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return (
                node.func.id in self.callcmps
                or node.func.id in self.callbools
                or self.callunaryops.get(node.func.id) is ast.Not
            )
        return isinstance(node, ast.Constant) and isinstance(node.value, bool)

    binop = {
        "Add": "+",
        "Sub": "-",
        "Mult": "*",
        "Div": "/",
        "LShift": "<<",
        "RShift": ">>",
        "BitOr": "|",
        "BitXor": "^",
        "BitAnd": "&",
        "Mod": "%",
    }
    funcops = {
        "MatMult": (",", "dace::gemm"),
    }
    #: Arithmetic ops folded over two complex literal operands (see _BinOp).
    binop_lambda = {
        "Add": (lambda a, b: a + b),
        "Sub": (lambda a, b: a - b),
        "Mult": (lambda a, b: a * b),
        "Div": (lambda a, b: a / b),
    }

    def _complex_literal_fold(self, t) -> bool:
        """Folds ``<num literal> op <num literal>`` into ONE constant when the result is complex,
        dispatches it, and returns True; returns False to leave ``t`` to the general path.

        A complex value round-trips through :func:`~dace.symbolic.symstr` as PYTHON source
        (``1.5-2.5j``, ``-0-6.283185307179586j``), which re-parses here as arithmetic between a real
        and an imaginary literal. Python's numeric tower promotes the real operand implicitly;
        ``std::complex<T>`` does NOT -- its operators take exactly ``T`` or ``complex<T>``, so an
        integer-valued real part emits ``0 - dace::complex128(0.0, 6.28)`` and fails to compile with
        "no match for 'operator-' (operand types are 'int' and 'dace::complex128')" (stockham_fft).
        Folding the pair back into the single complex it came from emits one well-typed
        ``dace::complex128(re, im)`` construction, so no mixed-type arithmetic is generated at all.

        Restricted to a complex RESULT: real literal arithmetic keeps its existing spelling.
        """
        op = t.op.__class__.__name__
        if op not in self.binop_lambda:
            return False
        lv = numeric_literal_value(t.left)
        rv = numeric_literal_value(t.right)
        if lv is None or rv is None:
            return False
        if not isinstance(lv, complex) and not isinstance(rv, complex):
            return False
        try:
            folded = self.binop_lambda[op](lv, rv)
        except (ArithmeticError, ValueError):  # e.g. division by zero -- leave it to the general path
            return False
        self.dispatch(ast.Constant(value=folded))
        return True

    def write_integer_literals(self, t: ast.expr) -> bool:
        """Writes ``t``, arithmetic between integer literals that C++ would get wrong, as its exact value."""
        folded = fold_integer_literals(t)
        if folded is None or not folded[1]:
            return False
        value = folded[0]
        if not -(2**63) <= value < 2**64:
            value = (value + 2**63) % 2**64 - 2**63  # as an ``int64`` holds it
        if -(2**32) < value < 2**32 and not -(2**31) <= value < 2**31:
            self.write(f"{value}LL")  # ``_Num`` would make it unsigned
        else:
            self.dispatch(ast.Constant(value))
        return True

    def widen_shifted_literal(self, t: ast.BinOp) -> bool:
        """Print ``1 << s`` with the literal in the type of a 64-bit ``s``, as NumPy computes it. A narrower count is
        left to the plain operator. ``sym2cpp`` text (``c_operators``) types only the symbols the generated SDFG
        declares."""
        if not isinstance(t.op, ast.LShift) or not _is_int_literal(t.left) or _is_int_literal(t.right):
            return False
        width = declared_width(t.right) if self.c_operators else self.count_width(t.right)
        if width == "":
            return False
        literal, count = self.render(t.left), self.render(t.right)
        if width is not None:
            literal = self.typecast(dtypes.dtype_to_typeclass(np.dtype(width).type).ctype, literal)
        elif cpf_lowering.standalone_c():
            literal = f"((__typeof__(1 + ({count})))({literal}))"
        else:
            literal = f"decltype(1 + ({count}))({literal})"
        self.write(f"({literal} << {count})")
        return True

    def count_width(self, node: ast.AST) -> str | None:
        """``"int64"``/``"uint64"`` for a 64-bit integer expression, ``""`` for a narrower one, None where a type is
        unknown. Reads the declared types, which :meth:`c_type` widens for symbols."""
        if isinstance(node, ast.Name):
            name = self.locals.c_types.get(node.id) or self.c_scalar_type(self.c_name_dtype(node.id))
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            pointer = self.c_name_dtype(node.value.id)
            name = self.c_scalar_type(pointer.base_type) if isinstance(pointer, dtypes.pointer) else None
        elif isinstance(node, (ast.BinOp, ast.UnaryOp, ast.IfExp)):
            if isinstance(node, ast.BinOp):
                parts = [node.left] if isinstance(node.op, (ast.LShift, ast.RShift)) else [node.left, node.right]
            else:
                parts = [node.operand] if isinstance(node, ast.UnaryOp) else [node.body, node.orelse]
            widths = [self.count_width(part) for part in parts]
            if None in widths:
                return None
            return "uint64" if "uint64" in widths else "int64" if "int64" in widths else ""
        else:
            name = self.c_type(node)
        if name is None:
            return None
        return name if name in ("int64", "uint64") else ""

    def _BinOp(self, t):
        if self.write_integer_literals(t) or self._complex_literal_fold(t):
            return
        if self.widen_shifted_literal(t):
            return
        if self._is_floored(t.op):
            self._modulo_call(self.floored_functions[type(t.op)], t.left, t.right)
        # Operations that require a function call
        elif self.c_float_mod(t.op, t.left, t.right):
            self.emit_call("c_mod", [t.left, t.right])
        elif t.op.__class__.__name__ in self.funcops:
            separator, func = self.funcops[t.op.__class__.__name__]
            self.write(func + "(")

            # get the type of left and right operands for type inference
            self.dispatch(t.left)
            self.write(separator + " ")
            self.dispatch(t.right)

            self.write(")")
        # Special cases for powers
        elif t.op.__class__.__name__ == "Pow":
            # A compile-time numeric exponent -- a plain literal, a float that is an exact integer
            # (``x ** 2.0``; in CPF only those of ``EXACT_FLOAT_POWERS``), or a dtype-cast-wrapped
            # constant (``x ** dace.float64(2)``) -- lowers to an ``ipow`` product or a ``sqrt``.
            # ``numeric_power_value`` unwraps those forms; any other exponent (``2.5``, a symbolic
            # one) falls through to the general ``pow`` path below.
            power = numeric_power_value(t.right)
            count = product_power(power, cpf_lowering.standalone())
            if count is not None:
                negative = count < 0
                power = -count if negative else count
                left = t.left
                if negative and self.c_integral(left):
                    # Python's ``int ** -k`` is a float: an integer reciprocal truncates to zero.
                    left = ast.Call(func=ast.Name(id="float64", ctx=ast.Load()), args=[left], keywords=[])
                if cpf_lowering.standalone_c() and not negative:
                    # A literal non-negative power is a product, which C spells without argument types.
                    operand = "(%s)" % self.render(left)
                    self.write("1" if power == 0 else operand if power == 1 else "(%s)" % " * ".join([operand] * power))
                    return
                base = (
                    "1"
                    if power == 0
                    else runtime_call(
                        "dace::math::ipow",
                        [self.render(left), str(power)],
                        self.c_argument_types([left, ast.Constant(value=power)]),
                    )
                )
                self.write(runtime_call("reciprocal", [base]) if negative else "(%s)" % base)
                return
            elif power is not None and (float(power) == 0.5 or float(power) == -0.5):
                root = runtime_call("dace::math::sqrt", [self.render(t.left)], self.c_argument_types([t.left]))
                self.write(runtime_call("reciprocal", [root]) if float(power) == -0.5 else root)
                return

            quotient = quotient_exponent(t.right)
            if quotient is not None:
                numerator, denominator, negated = quotient
                if not cpf_lowering.standalone():
                    self.write("dace::math::rational_pow(")
                    self.dispatch(t.left)
                    self.write(", -(" if negated else ", ")
                    self.dispatch(numerator)
                    self.write("), " if negated else ", ")
                    self.dispatch(denominator)
                    self.write(")")
                    return
                base_type = self.c_type(t.left)
                exponent_type = cpf_lowering.pow_exponent_type(base_type, "float64")
                ctype = "float" if exponent_type == "float32" else "double"
                exponent = "(%s / %s)" % (
                    self.typecast(ctype, self.render(numerator)),
                    self.typecast(ctype, self.render(denominator)),
                )
                if negated:
                    exponent = "(-%s)" % exponent
                types = (base_type, exponent_type) if cpf_lowering.standalone_c() else None
                self.write(runtime_call("dace::math::pow", [self.render(t.left), exponent], types))
                return

            # General pow operator
            self.emit_call("dace::math::pow", [t.left, t.right])
        else:
            self.write("(")

            # get left and right types for type inference
            self.dispatch_operand(t.left, t.right)
            self.write(" " + self.binop[t.op.__class__.__name__] + " ")
            self.dispatch_operand(t.right, t.left)

            self.write(")")

    def operand_class_type(self, node: ast.AST):
        """The class-typed (``dace::float16`` and friends) typeclass ``node`` evaluates to, else None.

        Only a name whose type the CALLER supplied is answered -- a tasklet connector under the
        classic generator, or an inlined array access spliced in as a name under the readable one --
        because that is the whole of what ``defined_symbols`` knows here.
        """
        if not isinstance(node, ast.Name):
            return None
        dtype = self.defined_symbols.get(node.id)
        if not isinstance(dtype, dtypes.typeclass):
            return None
        return dtype if dtype in _IMPLICITLY_CONVERTING_TYPES else None

    def dispatch_operand(self, node: ast.AST, other: ast.AST) -> None:
        """Prints a binary operand, casting a bare literal to the class type of the other operand."""
        if numeric_literal_value(node) is not None:
            dtype = self.operand_class_type(other)
            if dtype is not None:
                self.write(self.typecast(dtype.ctype, self.render(node)))
                return
        self.dispatch(node)

    cmpops = {
        "Eq": "==",
        "NotEq": "!=",
        "Lt": "<",
        "LtE": "<=",
        "Gt": ">",
        "GtE": ">=",
        "Is": "==",
        "IsNot": "!=",
        # "In":"in", "NotIn":"not in"
    }

    def _Compare(self, t):
        self.write("(")
        self.dispatch(t.left)
        for o, e in zip(t.ops, t.comparators):
            if o.__class__.__name__ not in self.cmpops:
                raise NotImplementedError("Invalid C++")

            self.write(" " + self.cmpops[o.__class__.__name__] + " ")
            self.dispatch(e)
        self.write(")")

    boolops = {ast.And: "&&", ast.Or: "||"}

    def _BoolOp(self, t):
        self.write("(")
        s = f" {self.boolops[t.op.__class__]} "
        interleave(lambda: self.write(s), self.dispatch, t.values)
        self.write(")")

    def _expr_type(self, expr: ast.expr) -> dace.dtypes.typeclass | None:
        """The inferred type of an expression of the code, or None if it is unknown."""
        symbols = {name: dtype for name, dtype in self.locals.get_name_type_associations().items() if dtype is not None}
        symbols.update(self.defined_symbols)
        return type_inference.infer_expr_type(expr, symbols)

    def complex_part(self, value: ast.expr, attr: str) -> None:
        """Write the real or imaginary part (``attr``) of the complex ``value``."""
        if cpf_lowering.standalone_c():
            # C has no members on ``double _Complex``: the ``re`` / ``im`` accessor is ``creal`` / ``cimag``
            self.emit_call("re" if attr == "real" else "im", [value])
            return
        self.dispatch(value)
        self.write(f".{attr}()")

    def _Attribute(self, t):
        if isinstance(t.ctx, ast.Load) and t.attr in ("real", "imag"):
            # In C++, the parts of a complex number are member functions
            dtype = self._expr_type(t.value)
            if isinstance(dtype, dace.dtypes.typeclass) and dtype.is_complex():
                self.complex_part(t.value, t.attr)
                return

        self.dispatch(t.value)
        # Special case: 3.__abs__() is a syntax error, so if t.value
        # is an integer literal then we need to either parenthesize
        # it or add an extra space to get 3 .__abs__().
        if isinstance(t.value, ast.Constant) and isinstance(t.value.value, int):
            self.write(" ")

        if isinstance(t.value, ast.Name) and t.value.id in ("dace", "dace::math", "dace::cmath"):
            self.write("::")
        else:
            self.write(".")
        self.write(t.attr)

    # Replace boolean ops from SymPy
    callcmps = {
        "Eq": ast.Eq,
        "NotEq": ast.NotEq,
        "Ne": ast.NotEq,
        "Lt": ast.Lt,
        "Le": ast.LtE,
        "LtE": ast.LtE,
        "Gt": ast.Gt,
        "Ge": ast.GtE,
        "GtE": ast.GtE,
    }
    # ``AND``/``OR`` are the names ``str()`` prints for ``dace.symbolic``'s logical functions.
    callbools = {
        "And": ast.And,
        "Or": ast.Or,
        "AND": ast.And,
        "OR": ast.Or,
    }

    # Bitwise and shift functions arriving as a CALL rather than an operator. ``dace.symbolic``
    # models every Python bitwise operator as a function (``a & b`` parses to ``__bitwise_and``),
    # and a producer that writes a tasklet body with ``str()`` instead of ``symstr`` keeps that
    # call spelling -- ``__bitwise_and(c, 1)``. Both spellings are listed: the ``__``-prefixed
    # variants come from a parsed operator, the bare ones from the frontend's own replacements.
    callbinops = {
        "bitwise_and": ast.BitAnd,
        "__bitwise_and": ast.BitAnd,
        "bitwise_or": ast.BitOr,
        "__bitwise_or": ast.BitOr,
        "bitwise_xor": ast.BitXor,
        "__bitwise_xor": ast.BitXor,
        "left_shift": ast.LShift,
        "__left_shift": ast.LShift,
        "right_shift": ast.RShift,
        "__right_shift": ast.RShift,
    }
    callunaryops = {
        "bitwise_invert": ast.Invert,
        "__bitwise_invert": ast.Invert,
        "Not": ast.Not,
    }

    # First-grade numeric typecast functions (``int32(x)`` / ``float64(x)``
    # ...) -- the canonical spelling the Fortran frontend emits for a kind
    # coercion, used uniformly in tasklet bodies AND symbolic expressions
    # (interstate edges / memlet subsets) so one form round-trips through
    # both printers.  Here (tasklet-body C++) they lower to the matching
    # ``dace::<type>(x)`` cast (truncating for int, widening for float).
    _typecast_funcs = {
        "int32": "dace::int32",
        "int64": "dace::int64",
        "float32": "dace::float32",
        "float64": "dace::float64",
    }

    # The math names come from ``cpf_lowering.RUNTIME_QUALIFIED_MATH``, which states why each one
    # must be qualified (a bare call binds to ``std::``, whose overloads are ambiguous for a 16-bit
    # float). It is shared with ``dace.symbolic``'s printer on purpose: the same expression reaches
    # C++ through a tasklet body here and through a memlet subset there, and a name qualified by
    # only one of the two builds in one place and fails in the other.
    renamed_calls = {
        "detect_all_positive": "dace::detect_all_positive",
        **cpf_lowering.RUNTIME_QUALIFIED_MATH,
    }
    modulo_calls = {
        "CMod": "c_mod",
        "FtnMod": "ftn_mod",
        "Mod": "py_mod",
        "PyMod": "py_mod",
        "FtnModulo": "ftn_modulo",
        "PyFloor": "py_floor",
    }

    floored_functions = {ast.Mod: "PyMod", ast.FloorDiv: "PyFloor"}

    def _is_floored(self, op: ast.operator) -> bool:
        """``//`` floors; ``%`` is C's everywhere in an SDFG (Python's is spelled ``PyMod``)."""
        return isinstance(op, ast.FloorDiv)

    def _is_nonnegative_integer(self, node: ast.AST) -> bool:
        """Whether ``node`` is an integer that is provably nonnegative: a literal or a variable of unsigned type."""
        if isinstance(node, ast.Constant):
            return isinstance(node.value, int) and not isinstance(node.value, bool) and node.value >= 0
        if isinstance(node, ast.Name):
            ctype = self.defined_symbols.get(node.id)
            if ctype is None and self.locals is not None:
                ctype = self.locals.get_name_type_associations().get(node.id)
            return isinstance(ctype, dtypes.typeclass) and np.issubdtype(ctype.type, np.unsignedinteger)
        return False

    def _modulo_call(self, function: str, left: ast.AST, right: ast.AST):
        """``function`` is a key of ``modulo_calls``: C's operators are used where they agree with a floored one, on a
        nonnegative dividend and a positive literal divisor."""
        if (
            function in ("PyMod", "Mod", "FtnModulo", "PyFloor")
            and self._is_nonnegative_integer(left)
            and isinstance(right, ast.Constant)
            and self._is_nonnegative_integer(right)
            and right.value > 0
        ):
            self.write("(")
            self.dispatch(left)
            self.write(" / " if function == "PyFloor" else " % ")
            self.dispatch(right)
            self.write(")")
        else:
            self.emit_call(self.modulo_calls[function], [left, right])

    def c_decltype_complex(self, t: ast.Call) -> bool:
        """Write ``decltype(z)(re, im)``, a C++ functional cast building a complex of ``z``'s type, as C's builder.

        :returns: whether ``t`` was that call over a complex ``z`` and was written.
        """
        callee = t.func
        if not (
            isinstance(callee, ast.Call)
            and isinstance(callee.func, ast.Name)
            and callee.func.id == "decltype"
            and len(callee.args) == 1
            and isinstance(callee.args[0], ast.Name)
            and len(t.args) == 2
        ):
            return False
        dtype = self.c_name_dtype(callee.args[0].id)
        builder = cpf_lowering.C_COMPLEX_BUILDERS.get(dtype.ctype if isinstance(dtype, dtypes.typeclass) else dtype)
        if builder is None:
            return False
        self.write("%s(%s)" % (builder, ", ".join(self.render(arg) for arg in t.args)))
        return True

    def _Call(self, t: ast.Call):
        if cpf_lowering.standalone_c() and self.c_decltype_complex(t):
            return
        # ``z.real()`` / ``z.imag()``, the ``std::complex`` member spelling a tasklet may carry (dace-fortran's
        # ``DBLE(z)``): ``_Attribute`` would add a second pair of parentheses
        if isinstance(t.func, ast.Attribute) and t.func.attr in ("real", "imag") and not t.args and not t.keywords:
            self.complex_part(t.func.value, t.func.attr)
            return
        # Special cases for sympy functions
        if isinstance(t.func, ast.Name):
            if t.func.id in self.modulo_calls and len(t.args) == 2 and not t.keywords:
                self._modulo_call(t.func.id, *t.args)
                return
            if t.func.id in self._typecast_funcs:
                self.write(self.typecast(self._typecast_funcs[t.func.id], ", ".join(self.render(e) for e in t.args)))
                return
            if t.func.id == "ITE" and len(t.args) == 3 and not t.keywords:
                # The ITE blend is the C conditional operator on every target; spelled as one, the
                # compiler sees a select it can vectorize rather than a call it first has to inline.
                for text, operand in zip(("((", ") ? (", ") : ("), t.args):
                    self.write(text)
                    self.dispatch(operand)
                self.write("))")
                return
            if t.func.id in self.renamed_calls:
                self.emit_call(self.renamed_calls[t.func.id], t.args)
                return
            if t.func.id == "abort" and not t.args:
                # C has no ``std::`` namespace; a standalone unit has the standard headers only. With the DaCe runtime
                # headers, ``DACE_ABORT`` also traps inside a kernel, where ``std::abort`` is a host function; a device
                # unit respells it as its own ``cpf_abort``, which does the same.
                if cpf_lowering.standalone() and not cpf_lowering.device():
                    self.write("abort()" if cpf_lowering.standalone_c() else "std::abort()")
                else:
                    self.write("DACE_ABORT()")
                return
            if t.func.id in self.callcmps:
                op = self.callcmps[t.func.id]()
                self.dispatch(
                    ast.Compare(
                        left=t.args[0],
                        ops=[op for _ in range(1, len(t.args))],
                        comparators=[t.args[i] for i in range(1, len(t.args))],
                    )
                )
                return
            elif t.func.id in self.callbools:
                op = self.callbools[t.func.id]()
                self.dispatch(ast.BoolOp(op=op, values=t.args))
                return
            elif t.func.id in self.callbinops and len(t.args) == 2:
                # Dispatched as the operator rather than written out here, so it picks up
                # everything ``_BinOp`` does -- the parentheses, and the literal typing that a
                # class-typed operand needs.
                self.dispatch(ast.BinOp(left=t.args[0], op=self.callbinops[t.func.id](), right=t.args[1]))
                return
            elif t.func.id in self.callunaryops and len(t.args) == 1:
                self.dispatch(ast.UnaryOp(op=self.callunaryops[t.func.id](), operand=t.args[0]))
                return
            elif t.func.id in _typecast_func_to_cpp:
                # A bare DaCe typeclass cast (``float64(x)`` / ``int32(x)``):
                # namespace it to the ``dace::`` typedef so it resolves the
                # same as an explicit ``dace.float64(x)``.
                self.write(self.typecast(_typecast_func_to_cpp[t.func.id], ", ".join(self.render(e) for e in t.args)))
                return

        # A tasklet body's ``dace.int64(x)`` is rewritten to the bare ctype by
        # ``cpp.DaCeKeywordRemover.visit_Attribute`` before any printer sees it; an interstate
        # edge's is not, and printed as ``dace::int64(x)`` the whole-unit type rename turns it into
        # the C++ functional cast ``int64_t(x)``, which is not C.
        if (
            isinstance(t.func, ast.Attribute)
            and isinstance(t.func.value, ast.Name)
            and t.func.value.id == "dace"
            and t.func.attr in _typecast_func_to_cpp
            and len(t.args) == 1
            and not t.keywords
        ):
            self.write(self.typecast(_typecast_func_to_cpp[t.func.attr], self.render(t.args[0])))
            return

        if isinstance(t.func, ast.Name) and cpf_lowering.standalone() and not t.keywords:
            # ``dace.float32(x)`` reaches here as a call to the TYPE (cpp.py's visit_Attribute
            # rewrites the attribute to the typeclass's ctype), which is a C++ functional cast. C
            # has none, and the ``dace::``-namespaced widths have no C spelling either.
            if t.func.id in _CTYPE_NAMES and len(t.args) == 1:
                self.write(self.typecast(t.func.id, self.render(t.args[0])))
                return
            # ``dace.complex128(re, im)`` (the pure DFT's twiddle) constructs a complex: C++ keeps the constructor for
            # the unit's type rename, C calls its builder
            if t.func.id in cpf_lowering.C_COMPLEX_BUILDERS and len(t.args) == 2:
                builder = cpf_lowering.C_COMPLEX_BUILDERS[t.func.id] if cpf_lowering.standalone_c() else t.func.id
                self.write("%s(%s)" % (builder, ", ".join(self.render(arg) for arg in t.args)))
                return
            # A runtime function the module rewrite already namespaced (``math.sqrt`` arrives here
            # as ``dace::math::sqrt``), or one of the unqualified runtime globals (``reciprocal``,
            # ``int_ceil``). A name with no lowering comes back as the same call this would have
            # printed, so nothing else changes.
            self.emit_call(self.modulo_calls.get(t.func.id, t.func.id), t.args)
            return

        if isinstance(t.func, ast.Name) and t.func.id in self.modulo_calls:
            self.write(self.modulo_calls[t.func.id])
        elif KERNEL_TASKLET.get() and isinstance(t.func, ast.Name) and t.func.id in ("min", "max"):
            # CUDA and HIP declare ``float max(float, float)``, which drops a NaN that the host keeps, and a plain call
            # picks it over the runtime's template. An empty argument list admits templates only.
            self.write(f"{t.func.id}<>")
        else:
            self.dispatch(t.func)
        self.write("(")
        comma = False
        for e in t.args:
            if comma:
                self.write(", ")
            else:
                comma = True
            self.dispatch(e)
        for e in t.keywords:
            if comma:
                self.write(", ")
            else:
                comma = True
            self.dispatch(e)

        self.write(")")

    def _Subscript(self, t):
        self.dispatch(t.value)
        self.write("[")
        self.dispatch(t.slice)
        self.write("]")

    def _Starred(self, t):
        raise NotImplementedError("Invalid C++")

    # slice
    def _Ellipsis(self, t):
        self.write("...")

    def _Index(self, t):
        self.dispatch(t.value)

    def _Slice(self, t):
        if t.lower:
            self.dispatch(t.lower)
        self.write(":")
        if t.upper:
            self.dispatch(t.upper)
        if t.step:
            self.write(":")
            self.dispatch(t.step)

    def _ExtSlice(self, t):
        interleave(lambda: self.write(", "), self.dispatch, t.dims)

    # argument
    def _arg(self, t):
        if t.annotation:
            self.dispatch(t.annotation)
            self.write(" ")
        else:
            self.refuse_deduced_declaration(f"parameter {t.arg!r} without an annotation")
            self.write("auto ")
        self.write(t.arg)
        if self.type_inference:
            # Build dictionary with symbols
            def_symbols = self.defined_symbols.copy()
            def_symbols.update(self.locals.get_name_type_associations())
            inferred_symbols = type_inference.infer_types(t, def_symbols)
            inferred_type = inferred_symbols[t.arg]
            self.locals.define(t.arg, t.lineno, self._indent, inferred_type)
        else:
            self.locals.define(t.arg, t.lineno, self._indent)

    # others
    def _arguments(self, t):
        first = True
        # normal arguments
        defaults = [None] * (len(t.args) - len(t.defaults)) + t.defaults
        for a, d in zip(t.args, defaults):
            if first:
                first = False
            else:
                self.write(", ")

            self.dispatch(a)
            if d:
                self.write("=")
                self.dispatch(d)

        # varargs, or bare '*' if no varargs but keyword-only arguments present
        if t.vararg or getattr(t, "kwonlyargs", False):
            raise NotImplementedError("Invalid C++")

        # keyword-only arguments
        if getattr(t, "kwonlyargs", False):
            raise NotImplementedError("Invalid C++")

        # kwargs
        if t.kwarg:
            raise NotImplementedError("Invalid C++")

    def _keyword(self, t):
        raise NotImplementedError("Invalid C++")

    def _Lambda(self, t):
        self.write("(")
        self.write("[] (")
        self.dispatch(t.args)
        self.write(") { return ")
        self.dispatch(t.body)
        self.write("; } )")

    def _alias(self, t):
        self.write("using ")
        self.write(t.name)
        if t.asname:
            self.write(" = " + t.asname)
        self.write(";")

    def _withitem(self, t):
        raise NotImplementedError("Invalid C++")

    def _Await(self, t):
        raise NotImplementedError("Invalid C++")


def cppunparse(node, expr_semicolon=True, locals=None, defined_symbols=None, data_names=None, c_operators=False):
    strio = StringIO()
    CPPUnparser(
        node,
        0,
        locals or CPPLocals(),
        strio,
        expr_semicolon=expr_semicolon,
        defined_symbols=defined_symbols,
        data_names=data_names,
        c_operators=c_operators,
    )
    return strio.getvalue().strip()


class ConnectorUnparser(CPPUnparser):
    """The C++ unparser, printing each name of ``accesses`` as the C++ text it maps to."""

    def __init__(self, tree, depth, locals, file, accesses: Mapping[str, str], **kwargs):
        self.accesses = accesses
        super().__init__(tree, depth, locals, file, **kwargs)

    def _Name(self, t):
        if t.id in self.accesses:
            self.write(self.accesses[t.id])
        else:
            super()._Name(t)


#: A string or character literal in C++: its text names no connector.
CPP_LITERAL = r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'"


def tasklet_connector_memlets(
    state: "dace.SDFGState", tasklet: "dace.nodes.Tasklet"
) -> tuple[dict[str, "dace.Memlet"], dict[str, "dace.Memlet"]]:
    """The memlets of ``tasklet`` by connector, ``(inputs, outputs)``; empty memlets and unconnected edges are left out."""
    reads = {e.dst_conn: e.data for e in state.in_edges(tasklet) if e.dst_conn is not None and not e.data.is_empty()}
    writes = {e.src_conn: e.data for e in state.out_edges(tasklet) if e.src_conn is not None and not e.data.is_empty()}
    return reads, writes


def unparse_tasklet_code(tasklet: "dace.nodes.Tasklet", accesses: Mapping[str, str]) -> list[str]:
    """The body of ``tasklet`` as C++ lines, each connector in ``accesses`` replaced by the C++ text it maps to.

    A Python body is unparsed with the connectors declared, so none is printed as a new local. A C++ body is
    already C++: its connectors are replaced outside string and character literals.

    :param tasklet: The tasklet to print.
    :param accesses: Connector name to the C++ access that stands for it. Other names print as they are.
    :returns: The non-empty lines of the body.
    """
    code = tasklet.code.as_string
    if tasklet.language is dtypes.Language.Python:
        connectors = {**tasklet.in_connectors, **tasklet.out_connectors}
        out = StringIO()
        ConnectorUnparser(ast.parse(code), 0, CPPLocals(), out, accesses, defined_symbols=connectors)
        text = out.getvalue()
    elif tasklet.language is dtypes.Language.CPP:
        names = "|".join(map(re.escape, sorted(accesses, key=len, reverse=True)))
        pattern = re.compile(CPP_LITERAL + (r"|\b(" + names + r")\b" if names else ""))
        text = pattern.sub(lambda m: m.group(0) if m.lastindex is None else accesses[m.group(1)], code)
    else:
        raise ValueError(
            f"Tasklet {tasklet.label} is {tasklet.language.name}: only Python and C++ bodies unparse to C++"
        )
    return [line for line in text.splitlines() if line.strip()]


def cpp_assignment(target: str, value, defined_symbols=None, data_names=None) -> str:
    """A C++ statement assigning ``value`` to the already-rendered ``target`` expression.

    For callers that cannot go through :meth:`CPPUnparser._Assign` because the assignment target is
    a C++ expression they built themselves (a pointer name, an array-interface subscript) rather
    than a Python AST node -- codegen's dynamic-memlet writes, chiefly. Unparsing only the value
    and gluing ``"%s = %s;"`` around it would lose every rewrite the assignment unparser performs,
    of which the conditional write is one: ``IT(cond, v)`` is not a C++ function and must become a
    guarded statement, so it has to be handled where the target is known.

    :param target: The assignment destination, already rendered as C++.
    :param value: The right-hand side, as a Python AST node.
    :param defined_symbols: Symbols with known types, forwarded to the unparser.
    :param data_names: Operand texts with known types, forwarded to the unparser.
    :returns: The C++ statement, terminated with a semicolon.
    """
    unparse_args = dict(expr_semicolon=False, defined_symbols=defined_symbols, data_names=data_names)
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id == CONDITIONAL_WRITE_FUNC
        and len(value.args) == 2
    ):
        cond, written = value.args
        return f"if ({cppunparse(cond, **unparse_args)}) {{ {target} = {cppunparse(written, **unparse_args)}; }}"
    return f"{target} = {cppunparse(value, **unparse_args)};"


# Code can either be a string or a function
def py2cpp(code, expr_semicolon=True, defined_symbols=None, c_operators=False):
    if isinstance(code, str):
        try:
            return cppunparse(ast.parse(code), expr_semicolon, defined_symbols=defined_symbols, c_operators=c_operators)
        except SyntaxError:
            return code
    elif isinstance(code, ast.AST):
        return cppunparse(code, expr_semicolon, defined_symbols=defined_symbols)
    elif isinstance(code, list):
        return "\n".join(py2cpp(stmt) for stmt in code)
    elif isinstance(code, sympy.Basic):
        from dace import symbolic

        text = symbolic.symstr(code, cpp_mode=True)
        try:
            tree = ast.parse(text)
        except SyntaxError:
            # Already C++ that Python cannot parse (``dace::math::ipow``), as the string branch hands it back
            return text
        return cppunparse(tree, expr_semicolon, defined_symbols=defined_symbols, c_operators=True)
    elif isinstance(code, int):
        return str(code)
    elif code.__class__.__name__ == "function":
        try:
            code_str = inspect.getsource(code)

            # Remove leading indentation
            lines = code_str.splitlines()
            leading_spaces = len(lines[0]) - len(lines[0].lstrip())
            code_str = ""
            for line in lines:
                code_str += line[leading_spaces:] + "\n"

        except:  # Can be different exceptions coming from Python's AST module
            raise NotImplementedError("Invalid function given")
        return cppunparse(ast.parse(code_str), expr_semicolon, defined_symbols=defined_symbols)

    else:
        raise NotImplementedError("Unsupported type for py2cpp")


@lru_cache(maxsize=16384, typed=True)
def pyexpr2cpp_cached(expr, dialect, c_operators, symbol_types):
    # ``dialect`` and ``symbol_types`` are unread here and are parameters only so that they reach this memoization key.
    # Without it the first spelling of an expression wins for the life of the process, and a
    # standalone-C rendering reads back the C++ text an earlier RUNTIME call cached.
    return py2cpp(expr, expr_semicolon=False, c_operators=c_operators)


def pyexpr2cpp(expr, c_operators=False):
    """The C++ (or standalone C) spelling of a Python expression, memoized per dialect. ``c_operators`` is set for
    the output of ``symstr(..., cpp_mode=True)``, where a ``%`` is already C's."""
    # Avoid import loop
    from dace import symbolic

    symbol_types = symbolic.printing_context()[0] if c_operators else None
    return pyexpr2cpp_cached(expr, cpf_lowering.active_dialect(), c_operators, symbol_types)
