# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Functionality relating to Memlet propagation (deducing external memlets
from internal memory accesses and scope ranges).
"""

import copy
import enum
import functools
import itertools
import math
import warnings
from collections import deque
from typing import TYPE_CHECKING, Any, Optional, cast

import sympy
from sympy.concrete.summations import Sum

from dace import data, dtypes, registry, subsets, symbolic
from dace.config import Config
from dace.memlet import Memlet
from dace.sdfg import graph as gr
from dace.sdfg import nodes
from dace.symbolic import issymbolic, pystr_to_symbolic, simplify

if TYPE_CHECKING:
    from dace.sdfg import SDFG
    from dace.sdfg.state import SDFGState, SymbolResolver


@registry.make_registry
class MemletPattern:
    """
    A pattern match on a memlet subset that can be used for propagation.
    """

    def can_be_applied(self, expressions, variable_context, node_range, orig_edges, facts: symbolic.Facts):
        raise NotImplementedError

    def propagate(self, array, expressions, node_range, facts: symbolic.Facts):
        raise NotImplementedError


@registry.make_registry
class SeparableMemletPattern:
    """Memlet pattern that can be applied to each of the dimensions
    separately."""

    def can_be_applied(
        self, dim_exprs, variable_context, node_range, orig_edges, dim_index, total_dims, facts: symbolic.Facts
    ):
        raise NotImplementedError

    def propagate(self, array, dim_exprs, node_range, facts: symbolic.Facts):
        raise NotImplementedError


@registry.autoregister
class SeparableMemlet(MemletPattern):
    """Meta-memlet pattern that applies all separable memlet patterns."""

    def can_be_applied(self, expressions, variable_context, node_range, orig_edges, facts: symbolic.Facts):
        # Assuming correct dimensionality in each of the expressions
        data_dims = len(expressions[0])
        self.patterns_per_dim = [None] * data_dims

        node_range = exact_range(node_range)

        for dim in range(data_dims):
            dexprs = []
            for expr in expressions:
                expr_dim = expr[dim]
                if isinstance(expr_dim, tuple):
                    dexprs.append(tuple(exact_part(bound) for bound in expr_dim[:3]))
                else:
                    dexprs.append(exact_part(expr_dim))

            for pattern_class in SeparableMemletPattern.extensions().keys():
                smpattern = pattern_class()
                if smpattern.can_be_applied(dexprs, variable_context, node_range, orig_edges, dim, data_dims, facts):
                    self.patterns_per_dim[dim] = smpattern
                    break

        return None not in self.patterns_per_dim

    def propagate(self, array, expressions, node_range, facts: symbolic.Facts):
        result = [(None, None, None)] * len(self.patterns_per_dim)

        node_range = exact_range(node_range)

        for i, smpattern in enumerate(self.patterns_per_dim):
            dexprs = []
            for expr in expressions:
                expr_i = expr[i]
                if isinstance(expr_i, tuple):
                    dexprs.append((*(exact_part(bound) for bound in expr_i[:3]), expr.tile_sizes[i]))
                else:
                    dexprs.append(exact_part(expr_i))

            result[i] = smpattern.propagate(array, dexprs, node_range, facts)

        # TODO(later): Not necessarily Range (general integer sets)
        return subsets.Range(result)


@registry.autoregister
class AffineSMemlet(SeparableMemletPattern):
    """Separable memlet pattern that matches affine expressions, i.e.,
    of the form `a * {index} + b`.
    """

    def can_be_applied(
        self, dim_exprs, variable_context, node_range, orig_edges, dim_index, total_dims, facts: symbolic.Facts
    ):

        params = variable_context[-1]
        defined_names = set(map(str, variable_context[-2]))
        # Create wildcards for multiplication and addition
        a = sympy.Wild("a", exclude=params)
        b = sympy.Wild("b", exclude=params)

        self.dim_index = dim_index
        self.param = None
        self.paramind = None
        self.multiplier = None
        self.add_min = None
        self.add_max = None
        self.constant_min = None
        self.constant_max = None

        # Special case: Get the total internal access range
        # If this range matches (0, rs), we say that the propagated skip is 1
        self.internal_range = set()

        for dexpr in dim_exprs:
            subexprs = None
            step = None
            if isinstance(dexpr, sympy.Basic):  # Affine index
                subexprs = [dexpr, dexpr]

            elif isinstance(dexpr, tuple) and len(dexpr) == 3:  # Affine range
                subexprs = [dexpr[0], dexpr[1]]
                step = dexpr[2]

            if subexprs is None:  # Something else
                return False

            for i, subexpr in enumerate(subexprs):
                if not issymbolic(subexpr):
                    subexpr = pystr_to_symbolic(subexpr)

                # Try to match an affine expression with a parameter
                param = None
                pind = -1
                for indp, p in enumerate(params):
                    if p not in subexpr.free_symbols:
                        continue
                    matches = subexpr.match(a * p + b)
                    if param is None and matches is None:
                        continue
                    elif param is not None and matches is not None:
                        return False  # Only one parameter may match
                    elif matches is not None:
                        multiplier = matches[a]
                        addition = matches[b]
                        param = p
                        pind = indp

                if param is None:
                    return False  # A parameter must match
                if self.param is not None and param != self.param:
                    return False  # There can only be one parameter
                if self.multiplier is not None and multiplier != self.multiplier:
                    return False  # Multiplier must be the same

                self.param = param
                self.paramind = pind
                self.multiplier = multiplier

                # If this is one expression
                if len(subexprs) == 1:
                    self.internal_range.add(addition)
                elif i == 0:  # Range begin
                    brb = addition
                elif i == 1:  # Range end
                    bre = addition

            if len(subexprs) > 1:
                self.internal_range.add((brb, bre))

            if step is not None:
                if symbolic.issymbolic(step) and self.param in step.free_symbols:
                    return False  # Step must be independent of parameter

            node_rb, node_re, node_rs = node_range[self.paramind]
            if node_re != node_re or node_rb != node_rb or node_rs != node_rs:
                # UndefinedSymbol hangs in SymPy's expand(), fail early
                return False
            result_begin = subexprs[0].subs(self.param, node_rb).expand()
            if node_rs != 1:
                # Special case: i:i+stride for a begin:end:stride range
                if node_rb == result_begin and bre + 1 == node_rs and step == 1:
                    pass
                # Special case: the same point in every edge, which strides with the map
                elif (
                    subexprs[0] == subexprs[1]
                    and (step is None or step == 1)
                    and len(set(dim_exprs)) == 1
                    and multiplier.is_Integer
                    and multiplier > 0
                ):
                    pass
                else:
                    # Map ranges where the last index is not known
                    # exactly are not supported by this pattern.
                    return False
            if any(str(s) not in defined_names for s in node_rb.free_symbols) or any(
                str(s) not in defined_names for s in node_re.free_symbols
            ):
                # Cannot propagate variables only defined in this scope (e.g.,
                # dynamic map ranges)
                return False

        if self.param is None:  # and self.constant_min is None:
            return False

        # Swaps the ends for a negative multiplier
        self.negative = is_negative(self.multiplier, facts)
        return self.negative is not symbolic.Truth.UNKNOWN

    def propagate(self, array, dim_exprs, node_range, facts: symbolic.Facts):
        # Compute last index in map according to range definition
        node_rb, node_re, node_rs = node_range[self.paramind]  # node_rs = 1
        node_rlen = node_re - node_rb + 1

        if isinstance(dim_exprs, list):
            dim_exprs = dim_exprs[0]

        if isinstance(dim_exprs, tuple):
            if len(dim_exprs) == 3:
                rb, re, rs = dim_exprs
                rt = "1"
            elif len(dim_exprs) == 4:
                rb, re, rs, rt = dim_exprs
            else:
                raise NotImplementedError

            rb = symbolic.pystr_to_symbolic(rb).expand()
            re = symbolic.pystr_to_symbolic(re).expand()
            rs = symbolic.pystr_to_symbolic(rs).expand()
            rt = symbolic.pystr_to_symbolic(rt).expand()
        else:
            rb, re = (dim_exprs.expand(), dim_exprs.expand())
            rs = 1
            rt = 1

        # The image runs from the range begin at the parameter that minimizes it to the range end at the one that
        # maximizes it: the first and last parameter for a positive multiplier, the last and first for a negative one
        low, high = (node_re, node_rb) if self.negative is symbolic.Truth.TRUE else (node_rb, node_re)
        result_begin = rb.subs(self.param, low).expand()
        result_end = re.subs(self.param, high).expand()

        # A map of one iteration (a wavefront's degenerate front) maps the access to itself; the stride below
        # would divide by its zero span
        if simplify(node_re - node_rb, facts) == 0:
            return (simplify(result_begin, facts), simplify(result_end, facts), rs, rt)

        # Special case: a point access in a strided map accesses every ``multiplier * stride``-th element
        if node_rs != 1 and rb == re and rs == 1 and rt == 1 and self.multiplier.is_Integer and self.multiplier > 0:
            return (result_begin, result_end, self.multiplier * node_rs, 1)

        # Special case: i:i+stride for a begin:end:stride range. The multiplier must be one:
        # for a single-element access ``(re - rb + 1)`` is 1, so with a unit map stride the length
        # test below is trivially true, and ``a*i`` starting at a zero map begin also passes the
        # ``result_begin`` test. Returning the map range verbatim then drops the multiplier, which
        # UNDER-approximates the write set (``C[2*i]`` over ``i=0:N`` became ``C[0:N]``).
        if self.multiplier == 1 and node_rb == result_begin and (re - rb + 1) == node_rs and rs == 1 and rt == 1:
            # The map's end is the last element if the windows divide the map or the array ends there. Else the last
            # window decides: over 1:6:2, A[i:i+2] reaches A[6]
            windows_divide_map = symbolic.Relation(symbolic.RelationKind.DIVIDES, node_rs, node_re - node_rb + 1)
            if not (
                node_rs == 1
                or symbolic.holds(windows_divide_map, facts)
                or symbolic.provably_le(sympy.sympify(array.shape[self.dim_index] - 1), node_re, facts)
            ):
                node_re = node_rb + (symbolic.py_floor(node_re - node_rb, node_rs) + 1) * node_rs - 1
            return (node_rb, node_re, 1, 1)

        # Experimental
        # This should be using sympy.floor
        memlet_start_pts = ((re - rt + 1 - rb) / rs) + 1
        memlet_rlen = memlet_start_pts.expand() * rt
        interval_len = result_end - result_begin + 1
        num_elements = node_rlen * memlet_rlen

        if interval_len == num_elements or interval_len.expand() == num_elements:
            # Continuous access
            result_skip = 1
            result_tile = 1
        else:
            if rt == 1:
                result_skip = (result_end - result_begin - re + rb) / (node_re - node_rb)
                try:
                    result_skip = max(result_skip, 1)
                except:
                    pass
                result_tile = result_end - result_begin + 1 - (node_rlen - 1) * result_skip
            else:
                candidate_skip = rs
                candidate_tile = rt * node_rlen
                candidate_lstart_pt = result_end - result_begin + 1 - candidate_tile
                if simplify(candidate_lstart_pt / (num_elements / candidate_tile - 1), facts) == candidate_skip:
                    result_skip = rs
                    result_tile = rt * node_rlen
                else:
                    # No single skip and tile describes the shifted tiles: every element between the ends
                    result_skip = 1
                    result_tile = 1

            if result_skip == result_tile or result_skip == 1:
                result_skip = 1
                result_tile = 1

        result_begin = simplify(result_begin, facts)
        result_end = simplify(result_end, facts)
        result_skip = simplify(result_skip, facts)
        result_tile = simplify(result_tile, facts)

        return (result_begin, result_end, result_skip, result_tile)


@registry.autoregister
class ModuloSMemlet(SeparableMemletPattern):
    """Separable memlet pattern that matches modulo expressions, i.e.,
    of the form `f(x) % N`.

    Acts as a meta-pattern: Finds the underlying pattern for `f(x)`.
    """

    def can_be_applied(
        self, dim_exprs, variable_context, node_range, orig_edges, dim_index, total_dims, facts: symbolic.Facts
    ):
        # Pattern does not support unions of expressions or ranges
        if len(dim_exprs) > 1:
            return False
        dexpr = dim_exprs[0]
        if isinstance(dexpr, tuple) and dexpr[0] == dexpr[1]:
            dexpr = dexpr[0]
        if not isinstance(dexpr, sympy.Mod):
            return False
        params = variable_context[-1]
        self.subexpr, self.modulo = cast(tuple[sympy.Expr, sympy.Expr], dexpr.args)
        # Requires a parameter-dependent dividend and a parameter-free modulo
        if self.modulo.has(*params) or not self.subexpr.has(*params):
            return False
        # Positive modulo: [0, modulo - 1]
        if not symbolic.holds(symbolic.Relation(symbolic.RelationKind.LT, sympy.Integer(0), self.modulo), facts):
            return False

        for pattern_class in SeparableMemletPattern.extensions():
            self.subpattern = pattern_class()
            if self.subpattern.can_be_applied(
                [self.subexpr], variable_context, node_range, orig_edges, dim_index, total_dims, facts
            ):
                return True
        return False

    def propagate(self, array, dim_exprs, node_range, facts: symbolic.Facts):
        se_range = self.subpattern.propagate(array, [self.subexpr], node_range, facts)
        last = self.modulo - 1
        # The image keeps its shape only if no index wraps
        if all(symbolic.provably_nonnegative(e, facts) and symbolic.provably_le(e, last, facts) for e in se_range[:2]):
            return se_range
        return (sympy.Integer(0), last, 1)


@registry.autoregister
class ConstantSMemlet(SeparableMemletPattern):
    """Separable memlet pattern that matches constant (i.e., unrelated to
    current scope) expressions.
    """

    def can_be_applied(
        self, dim_exprs, variable_context, node_range, orig_edges, dim_index, total_dims, facts: symbolic.Facts
    ):
        # Pattern does not support unions of expressions. TODO: Support
        if len(dim_exprs) > 1:
            return False
        dexpr = dim_exprs[0]

        # Create a wildcard that excludes current map's parameters
        cst = sympy.Wild("cst", exclude=variable_context[-1])

        # Range case
        if isinstance(dexpr, tuple) and len(dexpr) == 3:
            # Try to match a constant expression for the range
            for rngelem in dexpr:
                if dtypes.isconstant(rngelem):
                    continue

                matches = rngelem.match(cst)
                if matches is None or len(matches) != 1:
                    return False
                if matches[cst].free_symbols:
                    return False

        # Try to match a constant expression
        elif not dtypes.isconstant(dexpr):
            matches = dexpr.match(cst)
            if matches is None or len(matches) != 1:
                return False
            if matches[cst].free_symbols:
                return False

        return True

    def propagate(self, array, dim_exprs, node_range, facts: symbolic.Facts):
        if isinstance(dim_exprs[0], tuple):
            return dim_exprs[0]  # Already in range format
        # Convert index to range format
        return (dim_exprs[0], dim_exprs[0], 1)


@registry.autoregister
class GenericSMemlet(SeparableMemletPattern):
    """Separable memlet pattern that detects any expression, and propagates
    interval bounds. Used as a last resort."""

    def can_be_applied(
        self, dim_exprs, variable_context, node_range, orig_edges, dim_index, total_dims, facts: symbolic.Facts
    ):
        dims = []
        for dim in dim_exprs:
            if isinstance(dim, tuple):
                dims.extend(dim)
            else:
                dims.append(dim)

        self.params = variable_context[-1]
        defined_names = set(map(str, variable_context[-2]))

        used_symbols = set()
        for dim in dims:
            if symbolic.issymbolic(dim):
                used_symbols.update(dim.free_symbols)

        # By name: a memlet and a re-parsed parameter may carry one name at two dtypes.
        param_names = {str(p) for p in self.params}
        if any(str(s) in param_names for s in used_symbols) and any(
            s not in defined_names for s in node_range.free_symbols
        ):
            # Cannot propagate symbols that are undefined in the outer range
            # (e.g., dynamic map ranges).
            return False

        # Maps the range ends through a monotone expression
        if any(is_negative(r[2], facts) is symbolic.Truth.UNKNOWN for r in node_range):
            return False
        dexpr = dim_exprs[0]
        begin, end = (dexpr[0], dexpr[1]) if isinstance(dexpr, tuple) else (dexpr, dexpr)
        begin, end = symbolic.pystr_to_symbolic(begin), symbolic.pystr_to_symbolic(end)
        self.begin_trend = [trend_of(begin, param, facts) for param in self.params]
        self.end_trend = [trend_of(end, param, facts) for param in self.params]
        return Trend.UNKNOWN not in self.begin_trend + self.end_trend

    def propagate(self, array, dim_exprs, node_range, facts: symbolic.Facts):

        result_begin = None
        result_end = None

        # Iterate over the node dimensions
        for idx, node_r in enumerate(node_range):
            # Get dimension range
            if len(node_r) == 3:
                node_rb, node_re, node_rs = node_r
            elif len(node_r) == 4:
                node_rb, node_re, node_rs, _ = node_r
            else:
                raise NotImplementedError

            if is_negative(node_rs, facts) is symbolic.Truth.TRUE:
                node_rb, node_re, node_rs = ascending_range(node_rb, node_re, node_rs)

            # Get true range end
            pos_firstindex = node_rb
            neg_firstindex = node_re
            pos_lastindex = node_re
            neg_lastindex = node_rb
            if node_rs != 1:
                # Built on the symbols themselves: a string round trip re-parses them at the default dtype.
                rb_sym, re_sym, rs_sym = (symbolic.pystr_to_symbolic(x) for x in (node_rb, node_re, node_rs))
                # A span shorter than the step holds one iterate, the begin: a block's coarsened tiles
                # ``b:Min(N, b + 6):6``
                pos_lastindex = rb_sym
                if not symbolic.provably_le(re_sym - rb_sym, rs_sym - 1, facts):
                    pos_lastindex += symbolic.py_floor(re_sym - rb_sym, rs_sym) * rs_sym
                neg_firstindex = pos_lastindex

            if isinstance(dim_exprs, list):
                dim_exprs = dim_exprs[0]

            if isinstance(dim_exprs, tuple):
                if len(dim_exprs) == 3:
                    rb, re, rs = dim_exprs
                elif len(dim_exprs) == 4:
                    rb, re, rs, _ = dim_exprs
                else:
                    raise NotImplementedError

                rb = symbolic.pystr_to_symbolic(rb)
                re = symbolic.pystr_to_symbolic(re)
                rs = symbolic.pystr_to_symbolic(rs)

            else:
                rb, re = (dim_exprs, dim_exprs)

            # Swaps the ends for a decreasing expression
            firstindex = neg_firstindex if self.begin_trend[idx] is Trend.DECREASING else pos_firstindex
            lastindex = neg_lastindex if self.end_trend[idx] is Trend.DECREASING else pos_lastindex
            result_begin = (rb if result_begin is None else result_begin).subs(self.params[idx], firstindex)
            result_end = (re if result_end is None else result_end).subs(self.params[idx], lastindex)

        result_skip = 1
        result_tile = 1

        return (result_begin, result_end, result_skip, result_tile)


class Trend(enum.Enum):
    """How an expression changes as one parameter grows, the others fixed anywhere in their range."""

    CONSTANT = enum.auto()
    INCREASING = enum.auto()
    DECREASING = enum.auto()
    UNKNOWN = enum.auto()


FLIPPED_TREND = {Trend.INCREASING: Trend.DECREASING, Trend.DECREASING: Trend.INCREASING}


def combined_trend(trends: list[Trend]) -> Trend:
    """The trend of a sum or extremum of terms with the given trends."""
    varying = set(trends) - {Trend.CONSTANT}
    if not varying:
        return Trend.CONSTANT
    return varying.pop() if len(varying) == 1 else Trend.UNKNOWN


def trend_of(expr: sympy.Expr, param: sympy.Symbol, facts: symbolic.Facts) -> Trend:
    """The monotonicity of ``expr`` in ``param``, where ``facts`` hold; ``UNKNOWN`` unless proven."""
    if not expr.has(param):
        return Trend.CONSTANT
    if expr == param:
        return Trend.INCREASING
    if isinstance(expr, (sympy.Add, sympy.Min, sympy.Max)):
        return combined_trend([trend_of(arg, param, facts) for arg in expr.args])
    if isinstance(expr, (symbolic.py_floor, symbolic.int_floor, symbolic.int_ceil)):
        numerator, denominator = cast(tuple[sympy.Expr, sympy.Expr], expr.args)
        if denominator.has(param) or not symbolic.provably_le(sympy.Integer(1), denominator, facts):
            return Trend.UNKNOWN
        return trend_of(numerator, param, facts)
    if isinstance(expr, (sympy.floor, sympy.ceiling)):
        return trend_of(expr.args[0], param, facts)
    if isinstance(expr, sympy.Mul):
        varying = [arg for arg in expr.args if arg.has(param)]
        if len(varying) != 1:
            return Trend.UNKNOWN
        trend = trend_of(varying[0], param, facts)
        coefficient = sympy.Mul(*(arg for arg in expr.args if not arg.has(param)))
        sign = is_negative(coefficient, facts)
        if trend is Trend.UNKNOWN or sign is symbolic.Truth.UNKNOWN:
            return Trend.UNKNOWN
        return FLIPPED_TREND.get(trend, trend) if sign is symbolic.Truth.TRUE else trend
    if isinstance(expr, sympy.Pow) and expr.exp.is_Integer and expr.exp > 0:
        # Odd powers increase everywhere; even powers only over a nonnegative base
        if expr.exp % 2 == 1 or symbolic.provably_nonnegative(expr.base, facts):
            return trend_of(expr.base, param, facts)
    return Trend.UNKNOWN


def is_negative(expr: symbolic.SymbolicType, facts: symbolic.Facts) -> symbolic.Truth:
    """Whether ``expr`` is negative; ``FALSE`` when it is provably nonnegative."""
    return symbolic.ask(
        symbolic.Relation(symbolic.RelationKind.LT, cast(sympy.Expr, sympy.sympify(expr)), sympy.Integer(0)), facts
    )


def _subexpr(dexpr, repldict):
    if isinstance(dexpr, tuple):
        return tuple(_subexpr(d, repldict) for d in dexpr)
    elif isinstance(dexpr, symbolic.SymExpr):
        return dexpr.expr.subs(repldict)
    else:
        return dexpr.subs(repldict)


#: Beyond this many iterations ConstantRangeMemlet leaves a map to the full-array fallback.
CONSTANT_RANGE_POINTS = 4096


@registry.autoregister
class ConstantRangeMemlet(MemletPattern):
    """Memlet pattern that matches arbitrary expressions with constant range."""

    def can_be_applied(self, expressions, variable_context, node_range, orig_edges, facts: symbolic.Facts):
        constant_range = True
        for dim in node_range:
            for rngelem in dim:  # For (begin, end, skip)
                if not dtypes.isconstant(rngelem) and not isinstance(rngelem, sympy.Number):
                    constant_range = False
                    break
        if not constant_range:
            return False

        self.params = variable_context[-1]
        self.points = [range(int(b), int(e) + (1 if s > 0 else -1), int(s)) for b, e, s in node_range]
        if not 0 < math.prod(map(len, self.points)) <= CONSTANT_RANGE_POINTS:
            return False

        # Each point is compared by value: an expression that does not evaluate to a number at the first point (e.g.
        # an unknown function), or holds a symbol the first point may cancel (``c * i`` at 0), cannot be bounded
        first = {p: dim[0] for p, dim in zip(self.params, node_range)}
        return all(
            sympy.sympify(
                _subexpr(bound, first) if isinstance(bound, (sympy.Basic, symbolic.SymExpr)) else bound
            ).is_comparable
            and symbolic.free_symbol_names([bound]).keys() <= set(map(str, self.params))
            for expr in expressions
            for dexpr in expr
            for bound in (dexpr if isinstance(dexpr, tuple) else (dexpr,))
        )

    # TODO: An integer set library should shine here (unify indices)
    def propagate(self, array, expressions, node_range, facts: symbolic.Facts):
        rng = [(None, None, 1)] * len(array.shape)
        for ndind in itertools.product(*self.points):
            repldict = {p: ndind[i] for i, p in enumerate(self.params)}
            for expr in expressions:
                for dim, dexpr in enumerate(expr):
                    values = [_subexpr(b, repldict) for b in (dexpr[:2] if isinstance(dexpr, tuple) else (dexpr,))]
                    rb, re = rng[dim][:2]
                    rng[dim] = (
                        min(values if rb is None else (rb, *values)),
                        max(values if re is None else (re, *values)),
                        1,
                    )

        return subsets.Range(rng)


def _annotate_loop_ranges(sdfg: "SDFG", unannotated_cycle_states):
    """
    Annotate each valid for loop construct with its loop variable ranges.

    :param sdfg: The SDFG in which to look.
    :param unannotated_cycle_states: List of lists. Each sub-list contains the states of one unannotated cycle.
    :return: A dictionary mapping guard states to their condition edges, if applicable
    """

    # We import here to avoid cyclic imports.
    from dace.sdfg import utils as sdutils
    from dace.transformation.interstate.loop_detection import find_for_loop

    condition_edges = {}

    for cycle in sdfg.find_cycles():
        # In each cycle, try to identify a valid loop guard state.
        guard = None
        begin = None
        itvar = None
        for v in cycle:
            # Try to identify a valid for-loop guard.
            in_edges = sdfg.in_edges(v)
            out_edges = sdfg.out_edges(v)

            # A for-loop guard has two or more incoming edges (1 increment and
            # n init, all identical), and exactly two outgoing edges (loop and
            # exit loop).
            if len(in_edges) < 2 or len(out_edges) != 2:
                continue

            # All incoming guard edges must set exactly one variable and it must
            # be the same for all of them.
            itvars = set()
            for iedge in in_edges:
                if len(iedge.data.assignments) > 0:
                    if not itvars:
                        itvars = set(iedge.data.assignments.keys())
                    else:
                        itvars &= set(iedge.data.assignments.keys())
                else:
                    itvars = None
                    break
            if not itvars or len(itvars) > 1:
                continue
            itvar = next(iter(itvars))
            itvarsym = pystr_to_symbolic(itvar)

            # The outgoing edges must be negations of one another.
            if out_edges[0].data.condition_sympy() != (sympy.Not(out_edges[1].data.condition_sympy())):
                continue

            # Make sure the last state of the loop (i.e. the state leading back
            # to the guard via 'increment' edge) is part of this cycle. If not,
            # we're looking at the guard for a nested cycle, which we ignore for
            # this cycle.
            increment_edge = None
            for iedge in in_edges:
                if itvarsym in pystr_to_symbolic(iedge.data.assignments[itvar]).free_symbols:
                    increment_edge = iedge
                    break
            if increment_edge is None:
                continue
            if increment_edge.src not in cycle:
                continue

            # One of the child states must be in the loop (loop begin), and the
            # other one must be outside the cycle (loop exit).
            loop_state = None
            exit_state = None
            if out_edges[0].dst in cycle and out_edges[1].dst not in cycle:
                loop_state = out_edges[0].dst
                exit_state = out_edges[1].dst
            elif out_edges[1].dst in cycle and out_edges[0].dst not in cycle:
                loop_state = out_edges[1].dst
                exit_state = out_edges[0].dst
            if loop_state is None or exit_state is None:
                continue

            # This is a valid guard state candidate.
            guard = v
            begin = loop_state
            break

        if guard is not None and begin is not None and itvar is not None:
            # A guard state was identified, see if it has valid for-loop ranges
            # and annotate the loop as such.

            # Ensure that this guard's loop wasn't annotated yet.
            if itvar in begin.ranges:
                continue

            res = find_for_loop(sdfg, guard, begin, itervar=itvar)
            if res is None:
                # No range detected, mark as unbounded.
                unannotated_cycle_states.append(cycle)
            else:
                itervar, rng, _ = res

                # Make sure the range is flipped in a direction such that the
                # stride is positive (in order to match subsets.Range).
                start, stop, stride = rng
                # This inequality needs to be checked exactly like this due to
                # constraints in sympy/symbolic expressions, do not simplify!!!
                if (stride < 0) == True:
                    rng = (stop, start, -stride)

                loop_states = sdutils.dfs_conditional(sdfg, sources=[begin], condition=lambda _, child: child != guard)
                for v in loop_states:
                    v.ranges[str(itervar)] = subsets.Range([rng])
                guard.ranges[str(itervar)] = subsets.Range([rng])
                condition_edges[guard] = sdfg.edges_between(guard, begin)[0]
                guard.is_loop_guard = True
                guard.itvar = itervar
        else:
            # There's no guard state, so this cycle marks all states in it as
            # dynamically unbounded.
            unannotated_cycle_states.append(cycle)

    return condition_edges


def propagate_states(sdfg: "SDFG", concretize_dynamic_unbounded: bool = False) -> None:
    """
    Annotate the states of an SDFG with the number of executions.

    Algorithm:

        1. Clean up the state machine by splitting condition and assignment edges
           into separate edes with a dummy state in between.
        2. Detect and annotate any for-loop constructs with their corresponding loop
           variable ranges.
        3. Start traversing the state machine from the start state (start state
           gets executed once by default). At every state, check the following:

            a. The state was already visited -> in this case it can either be the
               guard of a loop we're returning to - in which case the number of
               executions is additively combined - or it is a state that can be
               reached through multiple paths (e.g. if/else branches), in which case
               the number of executions is equal to the maximum number of executions
               for each incoming path (in case this fully merges a previously
               branched out tree again, the number of executions isn't dynamic
               anymore). In both cases we override the calculated number of
               executions if we're propagating dynamic unbounded. This DFS traversal
               is complete and we continue with the next unvisited state.
            b. We're propagating dynamic unbounded -> this overrides every
               calculated number of executions, so this gets unconditionally
               propagated to all child states.
            c. None of the above, the next regular traversal step is executed:

                1. If there is no further outgoing edge, this DFS traversal is done and we continue with the next
                   unvisited state.
                2. If there is one outgoing edge, we continue propagating the
                   same number of executions to the child state. If the transition
                   to the child state is conditional, the current state might be
                   an implicit exit state, in which case we mark the next state as
                   dynamic to signal that it's an upper bound.
                3. If there is more than one outgoing edge we:

                    a. Check if it's an annotated loop guard with a range. If
                       so, we calculate the number of executions for the loop
                       and propagate this down the loop.
                    b. Check if it's a loop that hasn't been unannotated, which
                       means it's unbounded. In this case we propagate dynamic
                       unbounded down the loop.
                    c. Otherwise this must be a conditional branch, so this
                       state's number of executions is given to all child states
                       as an upper bound.

        4. The traversal ends when all reachable states have been visited at least
           once.

    :param sdfg: The SDFG to annotate.
    :param concretize_dynamic_unbounded: If True, we annotate dyncamic unbounded states with symbols of the
                                         form "num_execs_{cfg_id}_{loop_start_state_id}". Hence, for each
                                         unbounded loop its states will have the same number of symbolic executions.
    :note: This operates on the SDFG in-place.
    """

    if sdfg.using_explicit_control_flow:
        # Avoid cyclic imports
        from dace.transformation.pass_pipeline import Pipeline
        from dace.transformation.passes.analysis import StatePropagation

        state_prop_pipeline = Pipeline([StatePropagation()])
        state_prop_pipeline.apply_pass(sdfg, {})
        return

    # We import here to avoid cyclic imports.
    from dace.sdfg import InterstateEdge
    from dace.sdfg.analysis import cfg
    from dace.transformation.helpers import split_interstate_edges

    # Reset the state edge annotations (which may have changed due to transformations)
    reset_state_annotations(sdfg)

    # Clean up the state machine by separating combined condition and assignment
    # edges.
    split_interstate_edges(sdfg)

    # To enable branch annotation, we add a temporary exit state that connects
    # to all child-less states. With this, we can use the dominance frontier
    # to determine a full-merge state for branches.
    temp_exit_state = None
    for s in sdfg.nodes():
        if sdfg.out_degree(s) == 0:
            if temp_exit_state is None:
                temp_exit_state = sdfg.add_state("__dace_brannotate_exit")
            sdfg.add_edge(s, temp_exit_state, InterstateEdge())

    dom_frontier = cfg.acyclic_dominance_frontier(sdfg)

    # Find any valid for loop constructs and annotate the loop ranges. Any other
    # cycle should be marked as unannotated.
    unannotated_cycle_states = []
    condition_edges = _annotate_loop_ranges(sdfg, unannotated_cycle_states)
    if not concretize_dynamic_unbounded:
        # Flatten the list. This keeps the old behavior of propagate_states.
        unannotated_cycle_states = [state for cycle in unannotated_cycle_states for state in cycle]

    # Keep track of states that fully merge a previous conditional split. We do
    # this so we can remove the dynamic executions flag for those states.
    full_merge_states = set()

    visited_states = set()

    traversal_q = deque()
    traversal_q.append((sdfg.start_state, 1, False, []))
    while traversal_q:
        (state, proposed_executions, proposed_dynamic, itvar_stack) = traversal_q.pop()

        out_degree = sdfg.out_degree(state)
        out_edges = sdfg.out_edges(state)

        # Check if the traversal reached a state that's already been visited
        # (ends traversal), or if the number of executions being propagated is
        # dynamic unbounded. Otherwise, continue regular traversal.
        if state in visited_states:
            # This state has already been visited.
            if proposed_executions == 0 and proposed_dynamic:
                state.executions = proposed_executions
                state.dynamic_executions = proposed_dynamic
            elif getattr(state, "is_loop_guard", False):
                # If we encounter a loop guard that's already been visited,
                # we've finished traversing a loop and can remove that loop's
                # iteration variable from the stack. We additively merge the
                # number of executions.
                if not (state.executions == 0 and state.dynamic_executions):
                    state.executions += proposed_executions
            # If we have already visited this state, but it is NOT a loop
            # guard, this means that we can reach this state via multiple
            # different paths. If so, the number of executions for this
            # state is given by the maximum number of executions among each
            # of the paths reaching it. If the state additionally completely
            # merges a previously branched out state tree, we know that the
            # number of executions isn't dynamic anymore.
            # The only exception to this rule: If the state is in an
            # unannotated loop, i.e. should be annotated as dynamic
            # unbounded instead, we do that.
            elif (not concretize_dynamic_unbounded) and state in unannotated_cycle_states:
                state.executions = 0
                state.dynamic_executions = True
            else:
                state.executions = sympy.Max(state.executions, proposed_executions).doit()
                if state in full_merge_states:
                    state.dynamic_executions = False
                else:
                    state.dynamic_executions = state.dynamic_executions or proposed_dynamic
        elif proposed_dynamic and proposed_executions == 0:
            # We're propagating a dynamic unbounded number of executions, which
            # always gets propagated unconditionally. Propagate to all children.
            visited_states.add(state)
            state.executions = proposed_executions
            state.dynamic_executions = proposed_dynamic
            # This gets pushed through to all children unconditionally.
            if len(out_edges) > 0:
                for oedge in out_edges:
                    traversal_q.append((oedge.dst, proposed_executions, proposed_dynamic, itvar_stack))
        else:
            # If the state hasn't been visited yet and we're not propagating a
            # dynamic unbounded number of executions, we calculate the number of
            # executions for the next state(s) and continue propagating.
            visited_states.add(state)
            if state in full_merge_states:
                # If this state fully merges a conditional branch, this turns
                # dynamic executions back off.
                proposed_dynamic = False
            state.executions = proposed_executions
            state.dynamic_executions = proposed_dynamic

            if out_degree == 1:
                # Continue with the only child state.
                if not out_edges[0].data.is_unconditional():
                    # If the transition to the child state is based on a
                    # condition, this state could be an implicit exit state. The
                    # child state's number of executions is thus only given as
                    # an upper bound and marked as dynamic.
                    proposed_dynamic = True
                traversal_q.append((out_edges[0].dst, proposed_executions, proposed_dynamic, itvar_stack))
            elif out_degree > 1:
                if getattr(state, "is_loop_guard", False):
                    itvar = symbolic.symbol(state.itvar)
                    loop_range = state.ranges[state.itvar]
                    start = loop_range[0][0]
                    stop = loop_range[0][1]
                    stride = loop_range[0][2]

                    # Calculate the number of loop executions.
                    # This resolves ranges based on the order of iteration
                    # variables pushed on to the stack if we're in a nested
                    # loop.
                    loop_executions = symbolic.ceiling_div((stop + 1) - start, stride)
                    for outer_itvar_string in reversed(itvar_stack):
                        outer_range = state.ranges[outer_itvar_string]
                        outer_start = outer_range[0][0]
                        outer_stop = outer_range[0][1]
                        outer_stride = outer_range[0][2]
                        outer_itvar = symbolic.pystr_to_symbolic(outer_itvar_string)
                        exec_repl = loop_executions.subs({outer_itvar: (outer_itvar * outer_stride + outer_start)})
                        loop_executions = Sum(
                            exec_repl, (outer_itvar, 0, symbolic.ceiling_div(outer_stop - outer_start, outer_stride))
                        )
                    loop_executions = loop_executions.doit()

                    loop_state = condition_edges[state].dst
                    end_state = out_edges[0].dst if out_edges[1].dst == loop_state else out_edges[1].dst

                    traversal_q.append((end_state, state.executions, proposed_dynamic, itvar_stack))
                    traversal_q.append((loop_state, loop_executions, proposed_dynamic, itvar_stack + [state.itvar]))
                else:
                    # Conditional split or unannotated (dynamic unbounded) loop.
                    unannotated_loop_edge = None
                    if concretize_dynamic_unbounded:
                        to_remove = []
                        for oedge in out_edges:
                            for cycle in unannotated_cycle_states:
                                if oedge.dst in cycle:
                                    # This is an unannotated loop down this branch.
                                    unannotated_loop_edge = oedge
                                    # remove cycle, since it is now annotated with symbol
                                    to_remove.append(cycle)

                        for c in to_remove:
                            unannotated_cycle_states.remove(c)
                    else:
                        for oedge in out_edges:
                            if oedge.dst in unannotated_cycle_states:
                                # This is an unannotated loop down this branch.
                                unannotated_loop_edge = oedge

                    if unannotated_loop_edge is not None:
                        # Traverse as an unbounded loop.
                        out_edges.remove(unannotated_loop_edge)
                        for oedge in out_edges:
                            traversal_q.append((oedge.dst, state.executions, False, itvar_stack))
                        if concretize_dynamic_unbounded:
                            # Here we introduce the num_exec symbol and propagate it down the loop.
                            traversal_q.append(
                                (
                                    unannotated_loop_edge.dst,
                                    symbolic.symbol(
                                        f"num_execs_{sdfg.cfg_id}_{sdfg.node_id(unannotated_loop_edge.dst)}"
                                    ),
                                    False,
                                    itvar_stack,
                                )
                            )
                        else:
                            # Propagate dynamic unbounded.
                            traversal_q.append((unannotated_loop_edge.dst, 0, True, itvar_stack))
                    else:
                        # Traverse as a conditional split.
                        proposed_executions = state.executions
                        proposed_dynamic = True

                        # Get the dominance frontier for each child state and
                        # merge them into one common frontier, representing the
                        # branch's immediate post-dominator. If a state has no
                        # dominance frontier, add the state itself to the
                        # frontier. This takes care of the case where a branch
                        # is fully merged, but one branch contains no states.
                        common_frontier = set()
                        for oedge in out_edges:
                            frontier = dom_frontier[oedge.dst]
                            if not frontier:
                                frontier = {oedge.dst}
                            common_frontier |= frontier

                            # Continue traversal for each child.
                            traversal_q.append((oedge.dst, proposed_executions, proposed_dynamic, itvar_stack))

                        # If the whole branch is not dynamic, and the
                        # common frontier is exactly one state, we know that
                        # the branch merges again at that state.
                        if not state.dynamic_executions and len(common_frontier) == 1:
                            full_merge_states.add(list(common_frontier)[0])

    # If we had to create a temporary exit state, we remove it again here.
    if temp_exit_state is not None:
        sdfg.remove_node(temp_exit_state)


def _make_border_memlets(connectors, as_lists: bool = False):
    """
    Create the connector map used while aggregating nested border memlets.

    The returned structure mirrors the nested-SDFG connector layout,
    containing separate input and output connector dictionaries.

    :param connectors: A mapping with ``in`` and ``out`` entries whose
                       values are the connector collections to initialize.
    :param as_lists: If True, initializes each connector entry with an empty
                     list of candidate memlets. Otherwise, initializes each
                     entry with ``None`` for incremental merged results.
    :return: A dictionary of the form ``{'in': {...}, 'out': {...}}`` with
             initialized connector entries.
    """
    border_memlets = {
        "in": {},
        "out": {},
    }
    for direction in border_memlets:
        for connector in connectors[direction]:
            border_memlets[direction][connector] = [] if as_lists else None
    return border_memlets


def _collect_state_border_memlet_candidates(state: "SDFGState", border_memlets) -> None:
    """
    Collect state-local memlets attached to nested border (i.e., not internal) access nodes.

    For nested SDFG inputs this inspects outgoing edges of the corresponding
    access node, while for outputs it inspects incoming edges. The collected
    memlets are left unpropagated so that the caller can later apply the
    appropriate control-flow semantics.

    :param state: The state whose access-node edges should be inspected.
    :param border_memlets: A candidate memlet mapping, typically created with
                           ``_make_border_memlets(..., as_lists=True)``, which
                           is updated in place.
    :note: ``border_memlets`` mapping is updated in-place.
    """
    for node in state.data_nodes():
        for direction in border_memlets:
            if node.label not in border_memlets[direction]:
                continue

            edges = state.out_edges(node) if direction == "in" else state.in_edges(node)
            # An EMPTY memlet is an ordering edge: it sequences a WAR/WAW hazard and moves no data, so it contributes
            # nothing to what the connector transfers (folding it in widened a border write ``a[i]`` to the array).
            for edge in edges:
                if edge.data.is_empty():
                    continue
                border_memlets[direction][node.label].extend(_candidates_through_view(state, edge, direction))


def _at_container(state: "SDFGState", edge, container: nodes.AccessNode) -> Memlet:
    """``edge``'s memlet as an access to ``container``, one of its ends: a copy that carries the subset of its other end
    is restated at ``container``'s own, so the border memlet addresses the connector's data."""
    if edge.data.data == container.data and edge.data.other_subset is None:
        return edge.data
    side = edge.data.get_src_subset(edge, state) if edge.src is container else edge.data.get_dst_subset(edge, state)
    candidate = copy.deepcopy(edge.data)
    candidate.data = container.data
    candidate.subset = side if side is not None else subsets.Range.from_array(container.desc(state.sdfg))
    candidate.other_subset = None
    candidate._is_data_src = edge.src is container
    return candidate


def _candidates_through_view(state: "SDFGState", edge, direction: str) -> list[Memlet]:
    """
    Resolves a border candidate that reaches its container through a view.

    A ``views`` edge spans the whole window the view covers, so it reports more than the accesses
    behind it do. Look through the view and express each of them in the container's coordinates.

    :param state: The state the edge belongs to.
    :param edge: The edge adjacent to the container's access node.
    :param direction: ``'in'`` for a border input, ``'out'`` for a border output.
    :return: The memlets to use as border candidates for this edge.
    """
    # We import late to avoid cyclic imports here.
    from dace.sdfg import utils as sdutil  # Avoid import loop: dace.sdfg.utils imports this module

    if direction == "in":
        container, view_node, is_binding = edge.src, edge.dst, edge.dst_conn == "views"
    else:
        container, view_node, is_binding = edge.dst, edge.src, edge.src_conn == "views"
    if not is_binding or not isinstance(view_node, nodes.AccessNode):
        return [_at_container(state, edge, container)]
    view_desc = view_node.desc(state.sdfg)
    if not isinstance(view_desc, data.View):
        return [_at_container(state, edge, container)]

    container_desc = state.sdfg.arrays[container.data]
    subset = edge.data.subset if edge.data.data == container.data else edge.data.other_subset
    if subset is None:
        subset = subsets.Range.from_array(container_desc)
    # A view that reshapes or permutes has no dimension mapping to the container
    mapping = sdutil.map_view_to_array(view_desc, container_desc, subset)
    if mapping is None:
        return [_at_container(state, edge, container)]

    inner_edges = state.out_edges(view_node) if direction == "in" else state.in_edges(view_node)
    result: list[Memlet] = []
    for inner in inner_edges:
        if inner.data.is_empty() or inner.data.data != view_node.data:
            return [_at_container(state, edge, container)]
        candidate = copy.deepcopy(inner.data)
        candidate.data = container.data
        candidate.subset = sdutil.compose_view_subset(mapping[0], subset, inner.data.subset)
        result.append(candidate)
    return result or [_at_container(state, edge, container)]


def _collect_region_meta_read_candidates(region, candidates) -> None:
    """
    Collect reads performed by a control-flow region itself as border input candidates.

    This includes reads on the region's interstate edges (conditions and assignments) as
    well as meta-code reads such as loop or branch conditions.

    :param region: The control-flow region whose meta reads should be collected.
    :param candidates: A candidate memlet mapping, typically created with
                       ``_make_border_memlets(..., as_lists=True)``, which is updated in place.
    :note: ``candidates`` mapping is updated in-place.
    """
    arrays = region.sdfg.arrays
    memlets = []
    for edge in region.edges():
        memlets.extend(edge.data.get_read_memlets(arrays))
    memlets.extend(region.get_meta_read_memlets())
    for memlet in memlets:
        if memlet.data in candidates["in"]:
            candidates["in"][memlet.data].append(memlet)


def _merge_meta_read_candidates(region, border_memlets, arrays, symbols: "SymbolResolver") -> None:
    """
    Merge a region's own meta reads (interstate edges, conditions) into border input memlets.

    :param region: The control-flow region whose meta reads should be merged.
    :param border_memlets: The accumulated border memlet mapping to update in place.
    :param arrays: The array descriptor mapping of the containing SDFG.
    :param symbols: The ``SymbolResolver`` of the ongoing propagation.
    :note: ``border_memlets`` mapping is updated in-place.
    """
    candidates = _make_border_memlets(border_memlets, as_lists=True)
    _collect_region_meta_read_candidates(region, candidates)
    if not any(candidates["in"].values()):
        return  # Deriving the facts walks the enclosing SDFGs, once per nest and region
    facts = symbols.facts_at(region)
    for connector in border_memlets["in"]:
        propagated = _propagate_border_memlet_candidates(candidates, arrays, "in", connector, facts)
        if propagated is None:
            continue
        array_name = propagated.data if propagated.data is not None else connector
        border_memlets["in"][connector] = _merge_border_memlet(
            border_memlets["in"][connector], propagated, arrays[array_name], facts
        )


def _append_border_memlet_candidates(border_memlets, propagated_memlets) -> None:
    """
    Append propagated child-region memlets to a candidate memlet map.

    :param border_memlets: The candidate memlet mapping to append to. Each
                           connector entry is expected to hold a list.
    :param propagated_memlets: A propagated connector mapping whose non-None
                               memlets should be appended as candidates.
    :note: ``border_memlets`` mapping is updated in-place.
    """
    for direction in border_memlets:
        for connector in border_memlets[direction]:
            memlet = propagated_memlets[direction][connector]
            if memlet is not None:
                border_memlets[direction][connector].append(memlet)


def _merge_border_memlet(existing: Memlet, incoming: Memlet, array: data.Data, facts: symbolic.Facts) -> Memlet:
    """
    Merge two border memlets using union aggregation semantics.

    This merge rule sums volumes, unions subsets, and preserves dynamic
    unbounded behavior. It is the default aggregation mode for states and
    control-flow regions where all collected contributions conservatively count
    toward the same border memlet.

    :param existing: The accumulated border memlet so far, or None if no
                     memlet has been accumulated yet.
    :param incoming: The newly propagated memlet to merge into the result.
    :param array: The array descriptor used to fall back to a full-array subset
                  when subset unioning cannot preserve a more precise result.
    :param facts: The facts that hold where the memlets are merged.
    :return: The merged memlet.
    """
    if incoming is None:
        return existing
    if existing is None:
        return copy.deepcopy(incoming)

    result = copy.deepcopy(existing)

    # The border carries a WCR only if every write does: a plain write among them makes it a plain write
    if result.wcr != incoming.wcr:
        if result.wcr is not None and incoming.wcr is not None:
            warnings.warn("Memlet appears with more than one type of write-conflict resolution.")
        result.wcr = None

    if result.dynamic and result.volume == 0:
        pass
    elif incoming.dynamic and incoming.volume == 0:
        result.dynamic = True
        result.volume = 0
    else:
        result.volume = simplify(result.volume + incoming.volume, facts)
        result.dynamic = result.dynamic or incoming.dynamic

    if incoming.subset is not None:
        if result.subset is not None:
            if result.subset.dims() != incoming.subset.dims():
                raise ValueError("Cannot merge subset ranges of unequal dimension!")
            result.subset = subsets.union(result.subset, incoming.subset, facts)
            if result.subset is None:
                result.subset = subsets.Range.from_array(array)
        else:
            result.subset = copy.deepcopy(incoming.subset)

    return result


def _merge_border_memlet_upper_bound(
    existing: Memlet, incoming: Memlet, array: data.Data, facts: symbolic.Facts
) -> Memlet:
    """
    Merge two border memlets using upper-bound conditional semantics.

    Conditional regions may execute only one branch per traversal. Their
    propagated subset is therefore the union of all branch subsets, while the
    propagated volume is the maximum branch volume instead of the sum.

    :param existing: The accumulated border memlet so far, or None if no
                     memlet has been accumulated yet.
    :param incoming: The newly propagated branch memlet to merge into the
                     result.
    :param array: The array descriptor used to fall back to a full-array subset
                  when subset unioning cannot preserve a more precise result.
    :param facts: The facts that hold where the memlets are merged.
    :return: The merged memlet that conservatively upper-bounds the branches.
    """
    if incoming is None:
        return existing
    if existing is None:
        return copy.deepcopy(incoming)

    result = copy.deepcopy(existing)

    # The border carries a WCR only if every write does: a plain write among them makes it a plain write
    if result.wcr != incoming.wcr:
        if result.wcr is not None and incoming.wcr is not None:
            warnings.warn("Memlet appears with more than one type of write-conflict resolution.")
        result.wcr = None

    if result.dynamic and result.volume == 0:
        pass
    elif incoming.dynamic and incoming.volume == 0:
        result.dynamic = True
        result.volume = 0
    else:
        result.volume = simplify(sympy.Max(result.volume, incoming.volume), facts)
        result.dynamic = result.dynamic or incoming.dynamic

    if incoming.subset is not None:
        if result.subset is not None:
            if result.subset.dims() != incoming.subset.dims():
                raise ValueError("Cannot merge subset ranges of unequal dimension!")
            result.subset = subsets.union(result.subset, incoming.subset, facts)
            if result.subset is None:
                result.subset = subsets.Range.from_array(array)
        else:
            result.subset = copy.deepcopy(incoming.subset)

    return result


def _positive_step_range(start, stop, step):
    """
    Rewrites a decidably negative-step range dimension into its set-preserving
    positive-step form.

    A range dimension ``(start, stop, step)`` covers ``start, start + step, ...``
    down to and including ``stop``, so a negative-step dimension denotes the
    same index set as ``(stop + ((start - stop) % -step), start, -step)`` -- for
    a unit step this is simply ``(stop, start, 1)``. Negative-step subsets are
    non-canonical (``Range.covers()``, ``min_element()`` and ``max_element()``
    do not handle them consistently), so propagation emits the positive-step
    form. Dimensions whose step sign cannot be decided are returned unchanged,
    and empty dimensions remain empty under the rewrite.

    :param start: The dimension's first index.
    :param stop: The dimension's last index (inclusive), also under a negative step.
    :param step: The dimension's stride.
    :return: An equivalent ``(start, stop, step)`` triple with a positive (or undecidable) step.
    """
    # This inequality needs to be checked exactly like this due to
    # constraints in sympy/symbolic expressions, do not simplify!!!
    if (step < 0) == True:
        start, stop, step = ascending_range(start, stop, step)
    return start, stop, step


def ascending_range(start, stop, step):
    """The range of a negative ``step`` as a positive one, from the last index it reaches: 10:1:-4 is 2:10:4.

    :param start: First index.
    :param stop: Last bound (inclusive).
    :param step: The negative step.
    :return: The equivalent ``(start, stop, step)`` triple.
    """
    return stop + (0 if step == -1 else (start - stop) % -step), start, -step


def _propagate_border_memlet_candidates(
    candidates,
    arrays,
    direction: str,
    connector: str,
    facts: symbolic.Facts,
    params=None,
    rng=None,
    scale_by_range: bool = False,
) -> Memlet:
    """
    Propagate candidate memlets through a symbolic iteration range.

    The helper collects all candidate memlets for a single connector, applies
    subset propagation through the supplied symbolic range, and optionally keeps
    or removes the usual range-size volume scaling.

    :param candidates: A candidate memlet mapping whose connector entries hold
                       lists of memlets.
    :param arrays: The array descriptor mapping of the containing SDFG.
    :param direction: Either ``in`` or ``out``, indicating which connector
                      direction should be propagated.
    :param connector: The connector name whose candidate memlets should be
                      propagated.
    :param facts: The facts that hold where the candidates are, inside ``rng``.
    :param params: Optional iteration variable names for the propagation range.
                   If omitted together with ``rng``, a dummy singleton range is
                   used.
    :param rng: Optional symbolic iteration range to propagate through.
    :param scale_by_range: If True, preserves the default ``propagate_subset``
                           volume scaling by the size of ``rng``. If False,
                           keeps only the sum of the candidate memlet volumes.
    :return: The propagated memlet for the connector, or ``None`` if no candidate
             memlets exist.
    """
    memlets = candidates[direction][connector]
    if len(memlets) == 0:
        return None

    if params is None or rng is None:
        params = ["__dace_dummy"]
        rng = subsets.Range([(0, 0, 1)])

    array_name = next((memlet.data for memlet in memlets if memlet.data is not None), connector)
    array = arrays[array_name]
    propagated = propagate_subset(memlets, array, params, rng, facts, use_dst=(direction == "out"))
    # ``propagate_subset`` keeps the first memlet's WCR: the border has one only if every candidate shares it
    if any(memlet.wcr != memlets[0].wcr for memlet in memlets):
        propagated.wcr = None

    if any(memlet.dynamic and memlet.volume == 0 for memlet in memlets):
        propagated.dynamic = True
        propagated.volume = 0
    elif not scale_by_range:
        propagated.volume = simplify(sum(memlet.volume for memlet in memlets), facts)
        propagated.dynamic = any(memlet.dynamic for memlet in memlets)

    propagated.other_subset = None
    return propagated


def _propagate_state_border_memlets(state: "SDFGState", border_memlets, arrays, symbols: "SymbolResolver") -> None:
    """
    Propagate all connector-adjacent memlets contributed by one state.

    State-local subsets are propagated through the state's symbolic ranges, and
    the resulting memlets are then scaled according to the state's execution
    metadata before being merged into the nested-SDFG border memlets.

    :param state: The state whose connector-adjacent memlets should be
                  propagated.
    :param border_memlets: The accumulated border memlet mapping to update.
    :param arrays: The array descriptor mapping used for propagation and merge
                   fallback behavior.
    :param symbols: The ``SymbolResolver`` of the ongoing propagation.
    :note: The ``border_memlets`` mapping is updated in-place.
    """
    candidates = _make_border_memlets(border_memlets, as_lists=True)
    _collect_state_border_memlet_candidates(state, candidates)
    facts = symbols.facts_at(state)

    params = []
    ranges = []
    for symbol in state.ranges:
        params.append(symbol)
        ranges.append(state.ranges[symbol][0])

    if len(params) == 0 or len(ranges) == 0:
        params = None
        rng = None
    else:
        rng = subsets.Range(ranges)

    for direction in border_memlets:
        for connector in border_memlets[direction]:
            propagated = _propagate_border_memlet_candidates(
                candidates,
                arrays,
                direction,
                connector,
                facts,
                params=params,
                rng=rng,
                scale_by_range=False,
            )
            if propagated is None:
                continue

            if propagated.dynamic and propagated.volume == 0:
                pass
            elif state.dynamic_executions and state.executions == 0:
                propagated.dynamic = True
                propagated.volume = 0
            else:
                propagated.volume = simplify(
                    sum(memlet.volume for memlet in candidates[direction][connector]) * state.executions,
                    facts,
                )
                propagated.dynamic = propagated.dynamic or state.dynamic_executions

            array_name = propagated.data if propagated.data is not None else connector
            border_memlets[direction][connector] = _merge_border_memlet(
                border_memlets[direction][connector], propagated, arrays[array_name], facts
            )


def connector_offset_shift(
    inner_desc: data.Data, outer_desc: data.Data, symbol_mapping: dict[str, Any]
) -> list[symbolic.SymbolicType] | None:
    """What to add per axis to a nest's index of the connector ``inner_desc`` to get the index of the container
    ``outer_desc``: the difference of their ``offset``. ``None`` where the ranks differ and an offset is nonzero."""
    if len(inner_desc.shape) != len(outer_desc.shape):
        if any(off != 0 for off in (*inner_desc.offset, *outer_desc.offset)):
            return None
        return [0] * max(len(inner_desc.shape), len(outer_desc.shape))
    replacements = symbolic.symbol_replacements(symbol_mapping)
    inner = [symbolic.replace_symbols(pystr_to_symbolic(off), replacements) for off in inner_desc.offset]
    return [ioff - ooff for ioff, ooff in zip(inner, outer_desc.offset)]


def _propagate_nsdfg_border_edge(
    edge: gr.MultiConnectorEdge[Memlet], internal_memlet: Memlet, parent_sdfg: "SDFG", sdfg: "SDFG", connector: str
) -> Memlet:
    """
    Converts a propagated 'border' memlet of a nested SDFG into a memlet on the outer edge.

    :param edge: The outer edge of the nested SDFG node to propagate onto.
    :param internal_memlet: The propagated border memlet, expressed in the inner descriptor.
    :param parent_sdfg: The SDFG containing the nested SDFG node.
    :param sdfg: The nested SDFG.
    :param connector: The connector of the nested SDFG node that ``edge`` is attached to.
    :return: The memlet to place on ``edge``.
    """
    extname = edge.data.data
    outer_desc = parent_sdfg.arrays[extname]
    inner_desc = sdfg.arrays[connector]
    # The connector is written in the nested SDFG's symbols, which the symbol mapping binds to the parent's
    if not inner_desc.is_equivalent(outer_desc, symbol_mapping=sdfg.parent_nsdfg_node.symbol_mapping):
        raise ValueError(
            f'Connector "{connector}" of {sdfg.label} describes {inner_desc}, not the container '
            f'"{extname}" it is connected to. Restate the nested SDFG with '
            "dace.sdfg.dealias.convert_legacy_nested_sdfgs."
        )

    result = copy.deepcopy(internal_memlet)
    result.data = extname
    # The connector may keep an ``offset`` of its own -- the origin of the index space the memlets inside are written
    # in, e.g., to keep one-based indices -- so they are restated in the container's
    if isinstance(inner_desc, data.Array) and isinstance(outer_desc, data.Array) and result.subset is not None:
        shift = connector_offset_shift(inner_desc, outer_desc, sdfg.parent_nsdfg_node.symbol_mapping)
        if any(shift):
            result.subset.offset(shift, False)
    return result


def propagate_memlets_nested_sdfg(
    parent_sdfg: "SDFG",
    parent_state: "SDFGState",
    nsdfg_node: nodes.NestedSDFG,
    symbols: Optional["SymbolResolver"] = None,
):
    """
    Propagate memlets out of a nested sdfg.

    :param parent_sdfg: The parent SDFG this nested SDFG is in.
    :param parent_state: The state containing this nested SDFG.
    :param nsdfg_node: The NSDFG node containing this nested SDFG.
    :param symbols: The ``SymbolResolver`` of the ongoing propagation, one is made if not given.
    :note: This operates in-place on the parent SDFG.
    """
    # We import late to avoid cyclic imports here.
    from dace.sdfg.state import AbstractControlFlowRegion, SDFGState

    # Build a map of connectors to associated 'border' memlets inside
    # the nested SDFG. This map will be populated with memlets once they
    # get propagated in the SDFG.
    border_memlets = _make_border_memlets(
        {
            "in": nsdfg_node.in_connectors,
            "out": nsdfg_node.out_connectors,
        }
    )

    sdfg = nsdfg_node.sdfg
    # A nest no one annotated (LoopToMap's loop body, a loaded SDFG) reads as executing an unknown number of times,
    # which turns every write it makes into a dynamic one and blocks fusion through it (warpx's per-particle maps).
    # An annotated start block runs exactly once, so the default on it says the states were never annotated.
    start = sdfg.start_block
    if start.dynamic_executions and symbolic.equal_valued(0, start.executions):
        propagate_states(sdfg)
    if symbols is None:
        from dace.sdfg.state import SymbolResolver

        symbols = SymbolResolver()
    outer_symbols = symbols.defined_at(parent_state, nsdfg_node)
    # The nest sees an outer symbol through its mapping or an inherited constant; a same-named symbol it owns is its own
    visible = {
        str(s) for value in nsdfg_node.symbol_mapping.values() for s in symbolic.pystr_to_symbolic(value).free_symbols
    }
    visible |= parent_sdfg.constants.keys()
    visible.difference_update(sdfg.constants_prop)
    # A symbol the nest assigns is its own, though the parent declares one of that name (a sequential copy of the loop)
    owned = {name for edge in sdfg.all_interstate_edges() for name in edge.data.assignments} - visible

    # The nest's own interstate edges read too; a connector read only there would otherwise keep its outer memlet,
    # and one read in a state as well would lose these reads from it.
    _merge_meta_read_candidates(sdfg, border_memlets, sdfg.arrays, symbols)

    # Collect contributions from top-level CFG blocks. Plain states contribute
    # directly, while control-flow regions aggregate their child blocks via
    # their own propagate_memlets implementations.
    for block in sdfg.nodes():
        if isinstance(block, SDFGState):
            _propagate_state_border_memlets(block, border_memlets, sdfg.arrays, symbols)
        elif isinstance(block, AbstractControlFlowRegion):
            block.propagate_memlets(border_memlets, symbols)

    # Make sure any potential NSDFG symbol mapping is correctly reversed
    # when propagating out.
    for direction in border_memlets:
        for connector in border_memlets[direction]:
            border_memlet = border_memlets[direction][connector]
            if border_memlet is not None:
                border_memlet.replace(nsdfg_node.symbol_mapping)

                # Also make sure that there's no symbol in the border memlet's
                # range that only exists inside the nested SDFG. If that's the
                # case, use the entire range.
                if border_memlet.src_subset is not None or border_memlet.dst_subset is not None:
                    if border_memlet.data is None:
                        border_memlet.data = connector
                    for subset in (border_memlet.src_subset, border_memlet.dst_subset):
                        if subset is None:
                            continue
                        # A copy's two subsets address the two containers it connects, so the one to
                        # widen to is whichever of them has the subset's rank
                        fallback_desc = None
                        for candidate in (border_memlet.data, connector):
                            desc = sdfg.arrays.get(candidate, None)
                            if desc is not None and len(desc.shape) == subset.dims():
                                fallback_desc = desc
                                break
                        if fallback_desc is None:
                            continue
                        # The nest's descriptor is shaped by its own symbols; out here they read through the mapping
                        widened = Memlet(data=connector, subset=subsets.Range.from_array(fallback_desc))
                        widened.replace(nsdfg_node.symbol_mapping)
                        fallback_subset = widened.subset
                        for i, rng in enumerate(subset):
                            fall_back = False
                            for item in rng:
                                if any(
                                    str(s) not in outer_symbols.keys() or str(s) not in visible
                                    for s in item.free_symbols
                                ):
                                    fall_back = True
                                    break
                            if fall_back:
                                # The widened range bounds where the writes land, not that each element is written
                                subset[i] = fallback_subset[i]
                                border_memlet.dynamic = True

                # A volume counted in a symbol assigned inside the nested SDFG means nothing out here
                if any(str(s) not in outer_symbols or str(s) in owned for s in symbolic.symlist(border_memlet.volume)):
                    border_memlet.volume = (
                        border_memlet.subset.num_elements() if border_memlet.subset is not None else 0
                    )
                    border_memlet.dynamic = True

    # Propagate the inside 'border' memlets outside the SDFG. Connectors are the containers they are
    # connected to, so only the container name changes.
    for iedge in parent_state.in_edges(nsdfg_node):
        if iedge.dst_conn in border_memlets["in"]:
            internal_memlet = border_memlets["in"][iedge.dst_conn]
            if internal_memlet is None:
                continue
            iedge.data = _propagate_nsdfg_border_edge(iedge, internal_memlet, parent_sdfg, sdfg, iedge.dst_conn)
    for oedge in parent_state.out_edges(nsdfg_node):
        if oedge.src_conn in border_memlets["out"]:
            internal_memlet = border_memlets["out"][oedge.src_conn]
            if internal_memlet is None:
                continue
            oedge.data = _propagate_nsdfg_border_edge(oedge, internal_memlet, parent_sdfg, sdfg, oedge.src_conn)


def reset_state_annotations(sdfg: "SDFG"):
    """Resets the state (loop-related) annotations of an SDFG.

    :note: This operation is shallow (does not go into nested SDFGs).
    """
    for state in sdfg.states():
        state.executions = 0
        state.dynamic_executions = True
        state.ranges = {}


def propagate_memlets_sdfg(sdfg: "SDFG", symbols: Optional["SymbolResolver"] = None):
    """Propagates memlets throughout an entire given SDFG.

    :param symbols: The ``SymbolResolver`` of the ongoing propagation, one is made if not given.
    :note: This is an in-place operation on the SDFG.
    """
    # Reset previous annotations first
    reset_state_annotations(sdfg)

    if symbols is None:
        from dace.sdfg.state import SymbolResolver

        symbols = SymbolResolver()
    for state in sdfg.states():
        propagate_memlets_state(sdfg, state, symbols)

    propagate_states(sdfg)


def propagate_memlets_state(sdfg: "SDFG", state: "SDFGState", symbols: Optional["SymbolResolver"] = None):
    """Propagates memlets throughout one SDFG state.

    :param sdfg: The SDFG in which the state is situated.
    :param state: The state to propagate in.
    :param symbols: The ``SymbolResolver`` of the ongoing propagation, one is made if not given.
    :note: This is an in-place operation on the SDFG state.
    """
    # Algorithm:
    # 1. Start propagating information from tasklets outwards (their edges
    #    are hardcoded).
    #    NOTE: This process can be performed in parallel.
    # 2. Traverse the neighboring nodes (topological sort, first forward to
    #    outputs and then backward to inputs).
    #    There are four possibilities:
    #    a. If the neighboring node is a tasklet, skip (such edges are
    #       immutable)
    #    b. If the neighboring node is an array, make sure it is the correct
    #       array. Otherwise, throw a mismatch exception.
    #    c. If the neighboring node is a scope node, and its other edges are
    #       not set, set the results per-array, using the union of the
    #       obtained ranges in the previous depth.
    #    d. If the neighboring node is a scope node, and its other edges are
    #       already set, verify the results per-array, using the union of the
    #       obtained ranges in the previous depth.
    #    NOTE: The SDFG creation process ensures that all edges in the
    #          multigraph are tagged with the appropriate array. In any case
    #          of ambiguity, the function raises an exception.
    # 3. For each edge in the multigraph, collect results and group by array assigned to edge.
    #    Accumulate information about each array in the target node.

    if symbols is None:
        from dace.sdfg.state import SymbolResolver

        symbols = SymbolResolver()

    # First, propagate nested SDFGs in a bottom-up fashion
    for node in state.nodes():
        if isinstance(node, nodes.NestedSDFG):
            # Propagate memlets inside the nested SDFG.
            propagate_memlets_sdfg(node.sdfg, symbols)

            # Propagate memlets out of the nested SDFG.
            propagate_memlets_nested_sdfg(sdfg, state, node, symbols)

    # Process scopes from the leaves upwards
    propagate_memlets_scope(sdfg, state, state.scope_leaves(), symbols=symbols)


def propagate_memlets_scope(
    sdfg, state, scopes, propagate_entry=True, propagate_exit=True, symbols: Optional["SymbolResolver"] = None
):
    """
    Propagate memlets from the given scopes outwards.

    :param sdfg: The SDFG in which the scopes reside.
    :param state: The SDFG state in which the scopes reside.
    :param scopes: The ScopeTree object or a list thereof to start from.
    :param propagate_entry: If False, skips propagating out of the scope entry node.
    :param propagate_exit: If False, skips propagating out of the scope exit node.
    :param symbols: The ``SymbolResolver`` of the ongoing propagation, one is made if not given.
    :note: This operation is performed in-place on the given SDFG.
    """
    from dace.sdfg.scope import ScopeTree

    if symbols is None:
        from dace.sdfg.state import SymbolResolver

        symbols = SymbolResolver()

    if isinstance(scopes, ScopeTree):
        scopes_to_process = [scopes]
    else:
        scopes_to_process = scopes

    next_scopes = set()

    # Process scopes from the inputs upwards, propagating edges at the
    # entry and exit nodes
    while len(scopes_to_process) > 0:
        for scope in scopes_to_process:
            if scope.entry is None:
                continue

            # Propagate out of entry
            if propagate_entry:
                _propagate_node(state, scope.entry, symbols)

            # Propagate out of exit
            if propagate_exit:
                _propagate_node(state, scope.exit, symbols)

            # Add parent to next frontier
            next_scopes.add(scope.parent)
        scopes_to_process = next_scopes
        next_scopes = set()


def propagate_memlets_map_scope(
    sdfg: "SDFG", state: "SDFGState", map_entry: nodes.MapEntry, symbols: Optional["SymbolResolver"] = None
) -> None:
    """Propagate Memlets from the given Map outside.

    The main difference to ``propagate_memlets_scope()`` is that this function operates on Maps
    instead of `ScopeTree` it is thus much more accessible.
    The function will first propagate the Memlets of the nested SDFGs that are enclosed by the
    Map. Then the propagation will start bit only for those Melets that starts with `map_entry`.

    :param sdfg: The SDFG in which the scopes reside.
    :param state: The SDFG state in which the scopes reside.
    :param map_entry: Defining the Map scope to which propagation should be restricted.
    :param symbols: The ``SymbolResolver`` of the ongoing propagation, one is made if not given.
    """
    if not isinstance(map_entry, nodes.MapEntry):
        raise TypeError(
            f"A MapEntry node must be passed to the `propagate_memlets_map_scope()` function not a `{type(map_entry).__name__}`."
        )

    # This code is an adapted version of `propagate_memlet_state()` and as there we
    #  propagate the Memlets of nested SDFGs, but we restrict ourselves to the
    #  ones that are inside the scope we are in.
    if symbols is None:
        from dace.sdfg.state import SymbolResolver

        symbols = SymbolResolver()
    nodes_in_scope = list(state.scope_subgraph(map_entry).nodes())
    for node in nodes_in_scope:
        if isinstance(node, nodes.NestedSDFG):
            propagate_memlets_sdfg(node.sdfg, symbols)
            propagate_memlets_nested_sdfg(sdfg, state, node, symbols)

    # In `propagate_memlet_state()` we would start the propagation from all lowest scopes. Here,
    #  however, we restrict ourselves to the scopes that are enclosed by `map_entry`.
    contained_leaf_scopes = [scope_leaf for scope_leaf in state.scope_leaves() if scope_leaf.entry in nodes_in_scope]
    assert len(contained_leaf_scopes) > 0
    propagate_memlets_scope(
        sdfg,
        state,
        contained_leaf_scopes,
        symbols=symbols,
    )


def _propagate_node(dfg_state, node, symbols: Optional["SymbolResolver"] = None):
    if isinstance(node, nodes.EntryNode):
        entry_node = node
        internal_edges = [e for e in dfg_state.out_edges(node) if e.src_conn and e.src_conn.startswith("OUT_")]
        external_edges = [e for e in dfg_state.in_edges(node) if e.dst_conn and e.dst_conn.startswith("IN_")]
        geticonn = lambda e: e.src_conn[4:]
        geteconn = lambda e: e.dst_conn[3:]
        use_dst = False
    else:
        entry_node = dfg_state.entry_node(node)
        internal_edges = [e for e in dfg_state.in_edges(node) if e.dst_conn and e.dst_conn.startswith("IN_")]
        external_edges = [e for e in dfg_state.out_edges(node) if e.src_conn and e.src_conn.startswith("OUT_")]
        geticonn = lambda e: e.dst_conn[3:]
        geteconn = lambda e: e.src_conn[4:]
        use_dst = True

    # One table for every edge through this node -- it is one scope, and empty memlets need none.
    defined_variables = None

    for edge in external_edges:
        if edge.data.is_empty():
            edge.data = Memlet()
            continue
        if defined_variables is None:
            defined_variables = (
                symbols.defined_at(dfg_state, entry_node)
                if symbols is not None
                else dfg_state.symbols_defined_at(entry_node)
            ).keys() | dfg_state.parent.constants.keys()
        connector = geteconn(edge)
        # An empty internal edge is an ORDERING edge, and ``propagate_memlet`` answers Memlet()
        # for one. Taking it as the seed collapses the external DATA edge to a connector with no
        # array behind it, which later reads as a Code->Code connector of unknowable type. Seed
        # from a real data edge instead; when every internal edge on this connector only orders,
        # there is nothing to derive and the external memlet stands as it is.
        internal_edge = next((e for e in internal_edges if geticonn(e) == connector and not e.data.is_empty()), None)
        if internal_edge is None:
            continue
        aligned_memlet = align_memlet(dfg_state, internal_edge, dst=use_dst)
        edge.data = propagate_memlet(
            dfg_state,
            aligned_memlet,
            node,
            True,
            connector=connector,
            defined_variables=defined_variables,
            symbols=symbols,
        )


def align_memlet(state, e: gr.MultiConnectorEdge[Memlet], dst: bool) -> Memlet:
    is_src = e.data._is_data_src
    # Memlet is already aligned
    if is_src is None or (is_src and not dst) or (not is_src and dst):
        return e.data

    # Data<->Code memlets always have one data container
    mpath = state.memlet_path(e)
    if not isinstance(mpath[0].src, nodes.AccessNode) or not isinstance(mpath[-1].dst, nodes.AccessNode):
        return e.data

    # Otherwise, find other data container
    result = copy.deepcopy(e.data)
    if dst:
        node = mpath[-1].dst
    else:
        node = mpath[0].src

    # Fix memlet fields
    result.data = node.data
    result.subset = e.data.other_subset
    if result.subset is None:
        result.subset = subsets.Range.from_array(state.sdfg.arrays[result.data])
    result.other_subset = e.data.subset
    result._is_data_src = not is_src
    return result


# External API
def names_only_constant_params(entry: nodes.MapEntry, memlets: list[Memlet], arr: data.Data, sdfg: "SDFG") -> bool:
    """Whether the range of ``entry`` is constant and ``memlets`` and the shape of ``arr`` name nothing but its
    parameters, about which nothing is declared: then no fact from outside the map says anything about them."""
    if entry.map.range.free_symbols or entry in sdfg.symbol_repo.scopes or arr.free_symbols:
        return False
    names = set().union(*(memlet.free_symbols for memlet in memlets))
    return names <= set(entry.map.params)


def propagate_memlet(
    dfg_state,
    memlet: Memlet,
    scope_node: nodes.EntryNode,
    union_inner_edges: bool,
    arr=None,
    connector=None,
    defined_variables: set[str] | None = None,
    symbols: Optional["SymbolResolver"] = None,
):
    """Tries to propagate a memlet through a scope (computes the image of
    the memlet function applied on an integer set of, e.g., a map range)
    and returns a new memlet object.

    :param dfg_state: An SDFGState object representing the graph.
    :param memlet: The memlet adjacent to the scope node from the inside.
    :param scope_node: A scope entry or exit node.
    :param union_inner_edges: True if the propagation should take other
                              neighboring internal memlets within the same
                              scope into account.
    :param defined_variables: The symbols defined at ``scope_node`` plus the SDFG's constants,
                              when the caller already has them. Deriving them here walks every
                              descriptor in the SDFG, once per memlet.
    :param symbols: The ``SymbolResolver`` of the ongoing propagation, if there is one; without
                    it the state resolves the symbols itself.
    """
    if memlet.is_empty():
        return Memlet()

    use_dst = False
    if isinstance(scope_node, nodes.EntryNode):
        use_dst = False
        entry_node = scope_node
        neighboring_edges = dfg_state.out_edges(scope_node)
        if connector is not None:
            neighboring_edges = [e for e in neighboring_edges if e.src_conn and e.src_conn[4:] == connector]
    elif isinstance(scope_node, nodes.ExitNode):
        use_dst = True
        entry_node = dfg_state.entry_node(scope_node)
        neighboring_edges = dfg_state.in_edges(scope_node)
        if connector is not None:
            neighboring_edges = [e for e in neighboring_edges if e.dst_conn and e.dst_conn[3:] == connector]
    else:
        raise TypeError("Trying to propagate through a non-scope node")

    sdfg = dfg_state.parent

    # Find other adjacent edges within the connected to the scope node
    # and union their subsets
    if union_inner_edges:
        aggdata = [e.data for e in neighboring_edges if e.data.data == memlet.data and e.data != memlet]
    else:
        aggdata = []

    aggdata.append(memlet)

    if arr is None:
        if memlet.data not in sdfg.arrays:
            raise KeyError(f'Data descriptor (Array, Stream) "{memlet.data}" not defined in SDFG.')

        # FIXME: A memlet alone (without an edge) cannot figure out whether it is data<->data or data<->code
        #        so this test cannot be used
        # If the data container is not specified on the memlet, use other data
        # if memlet._is_data_src is not None:
        #     if use_dst and memlet._is_data_src:
        #         raise ValueError('Cannot propagate memlet - source data container given but destination is necessary')
        #     elif not use_dst and not memlet._is_data_src:
        #         raise ValueError('Cannot propagate memlet - destination data container given but source is necessary')

        arr = sdfg.arrays[memlet.data]

    # Without symbols from outside the map, neither what is defined there nor its facts matter: deriving them walks the
    # whole SDFG, for every map the frontend adds
    self_contained = (
        defined_variables is None
        and isinstance(entry_node, nodes.MapEntry)
        and names_only_constant_params(entry_node, aggdata, arr, sdfg)
    )
    if self_contained:
        defined_variables = set()
    elif defined_variables is None:
        defined_variables = (
            symbols.defined_at(dfg_state, entry_node)
            if symbols is not None
            else dfg_state.symbols_defined_at(entry_node)
        ).keys() | sdfg.constants.keys()
    defined_vars = set(defined_variables) - {conn for conn in entry_node.in_connectors if not conn.startswith("IN_")}

    # Propagate subset
    if isinstance(entry_node, nodes.MapEntry):
        from dace.sdfg.facts_analysis import FactsAnalysis
        from dace.sdfg.state import StateSubgraphView, SymbolResolver

        # Facts inside the map
        state = dfg_state.graph if isinstance(dfg_state, StateSubgraphView) else dfg_state
        mapnode = entry_node.map
        if self_contained:
            facts = FactsAnalysis.constant_range_facts(entry_node)
        else:
            facts = (symbols if symbols is not None else SymbolResolver()).facts_in_scope(state, entry_node)
        return propagate_subset(
            aggdata, arr, mapnode.params, mapnode.range, facts, defined_variables=defined_vars, use_dst=use_dst
        )

    elif isinstance(entry_node, nodes.ConsumeEntry):
        # Nothing to analyze/propagate in consume
        new_memlet = copy.copy(memlet)
        new_memlet.subset = subsets.Range.from_array(arr)
        new_memlet.other_subset = None
        new_memlet.volume = 0
        new_memlet.dynamic = True
        return new_memlet
    else:
        raise NotImplementedError(f"Unimplemented primitive: {type(entry_node)}")


# External API
def propagate_subset(
    memlets: list[Memlet],
    arr: data.Data,
    params: list[str],
    rng: subsets.Subset,
    facts: symbolic.Facts,
    *,
    defined_variables: set[symbolic.SymbolicType] = None,
    undefined_variables: set[symbolic.SymbolicType] = None,
    use_dst: bool = False,
) -> Memlet:
    """Tries to propagate a list of memlets through a range (computes the
    image of the memlet function applied on an integer set of, e.g., a
    map range) and returns a new memlet object.

    :param memlets: The memlets to propagate.
    :param arr: Array descriptor for memlet (used for obtaining extents).
    :param params: A list of variable names.
    :param rng: A subset with dimensionality len(params) that contains the
                range to propagate with.
    :param facts: The facts that hold where the memlets are, for some value of ``params`` in ``rng``: their images
                  are united, and are only accessed when the range is not empty.
    :param defined_variables: A set of symbols defined that will remain the
                              same throughout propagation. If None, assumes
                              that all symbols outside of ``params``, except
                              for ``undefined_variables``, have been defined.
    :param undefined_variables: A set of symbols that are explicitly considered
                                as not defined throughout propagation, such as
                                locals. Their existence will trigger propagating
                                the entire memlet.
    :param use_dst: Whether to propagate the memlets' dst subset or use the
                    src instead, depending on propagation direction.
    :return: Memlet with propagated subset and volume.
    """
    # Argument handling. Defined variables are only ever membership-tested, so keep them as bare names:
    # symbol identity includes the dtype, which a name reparsed out of its scope cannot know.
    if defined_variables is None:
        # Default defined variables is "everything but params"
        defined_variables = set()
        defined_variables |= rng.free_symbols
        for memlet in memlets:
            defined_variables |= memlet.free_symbols
        defined_variables -= set(params)
    # ``?`` carries no value, so a range over it stays unpropagatable; by name alone it would read as defined.
    defined_variables = set(map(str, defined_variables)) - {symbolic.UNDEFINED_NAME}

    undefined_names = set(map(str, undefined_variables)) if undefined_variables is not None else set()
    defined_variables -= undefined_names

    # Scope parameters are matched against the subsets, so they must be the very instances those carry.
    scope_symbols = symbolic.symbols_in([md.subset for md in memlets] + [md.other_subset for md in memlets] + [rng])

    # Propagate subset
    variable_context = [defined_variables, [symbolic.resolve_symbol(p, scope_symbols) for p in params]]

    new_subset = None
    for md in memlets:
        if md.is_empty():
            continue

        tmp_subset = None

        subset = None
        src, dst = md.subset, md.other_subset
        if md._is_data_src is not None:
            # Ideally, this should always be the case. In practice, it is not always so. So, if the memlet is uninitialized
            # for some reason, we just explicitly fallback to `subset` and `other_subset` to retain the prior behaviour.
            src, dst = md.src_subset, md.dst_subset
        if use_dst and dst is not None:
            subset = dst
        elif not use_dst and src is not None:
            subset = src
        else:
            subset = md.subset

        # A symbol undefined outside the scope is opaque there: no pattern may express the image in it, so such a
        # subset takes the conservative fallback below (#2293).
        opaque = bool(undefined_names) and not undefined_names.isdisjoint(map(str, subset.free_symbols))
        for pclass in () if opaque else MemletPattern.extensions():
            pattern = pclass()
            if pattern.can_be_applied([subset], variable_context, rng, [md], facts):
                tmp_subset = pattern.propagate(arr, [subset], rng, facts)
                break
        else:
            # No patterns found. Propagate the entire array whenever symbols are used.
            if Config.get_bool("debugprint"):
                print(f"Cannot find appropriate memlet pattern to propagate {subset} through {rng}")
            entire_array = subsets.Range.from_array(arr)
            paramset = set(map(str, params))
            # Fill in the entire array only if one of the parameters appears in the
            # free symbols list of the subset dimension or is undefined outside.
            tmp_subset_rng = []
            for s, ea in zip(subset, entire_array):
                contains_params = False
                contains_undefs = False
                for sdim in s:
                    fsyms = _freesyms(sdim)
                    fsyms_str = set(map(str, fsyms))
                    contains_params |= len(fsyms_str & paramset) != 0
                    contains_undefs |= len(fsyms_str & undefined_names) != 0
                if contains_params or contains_undefs:
                    tmp_subset_rng.append(ea)
                else:
                    tmp_subset_rng.append(s)
            tmp_subset = subsets.Range(tmp_subset_rng)
        tmp_subset = tighten_clipped_tiles(subset, tmp_subset, params, rng, facts)

        # Union edges as necessary
        if new_subset is None:
            new_subset = tmp_subset
        else:
            old_subset = new_subset
            new_subset = subsets.union(new_subset, tmp_subset, facts)
            if new_subset is None:
                warnings.warn(f"Subset union failed between {old_subset} and {tmp_subset} ")
                break

    # Some unions failed
    if new_subset is None:
        new_subset = subsets.Range.from_array(arr)
    ### End of subset propagation

    # Create new memlet
    new_memlet = copy.copy(memlets[0])
    new_memlet.subset = new_subset
    new_memlet.other_subset = None

    # Propagate volume:
    # Number of accesses in the propagated memlet is the sum of the internal
    # number of accesses times the size of the map range set (unbounded dynamic)
    # ``Range.size`` counts the over-approximation of a ``SymExpr`` bound, a full tile: the exact count of a clipped tile
    # names the tile's parameter, which nothing outside of its map can read. The memlet is not dynamic for that: a pass
    # takes a dynamic one for an access that may not happen.
    new_memlet.volume = simplify(
        sum(m.volume for m in memlets) * functools.reduce(lambda a, b: a * b, rng.size(), 1), facts
    )
    if any(m.dynamic for m in memlets):
        new_memlet.dynamic = True
    if symbolic.issymbolic(new_memlet.volume) and any(
        str(s) not in defined_variables for s in new_memlet.volume.free_symbols
    ):
        new_memlet.dynamic = True
        new_memlet.volume = 0

    return new_memlet


def _freesyms(expr) -> set:
    """
    Helper function that either returns free symbols for sympy expressions
    (both parts of a ``SymExpr``) or an empty set if constant.
    """
    if isinstance(expr, symbolic.SymExpr):
        return _freesyms(expr.expr) | _freesyms(expr.approx)
    if isinstance(expr, sympy.Basic):
        return expr.free_symbols
    return set()


def exact_part(expr: symbolic.SymbolicType | symbolic.SymExpr) -> symbolic.SymbolicType:
    """The exact part of a ``SymExpr``, any other expression as it is. The over-approximation may exceed the array:
    the full tile ``i + T - 1`` of the clipped end ``Min(N - 1, i + T - 1)``."""
    return expr.expr if isinstance(expr, symbolic.SymExpr) else expr


def exact_range(rng: subsets.Range) -> subsets.Range:
    """``rng`` with every bound its exact part."""
    dims = zip(rng.ranges, rng.tile_sizes)
    return subsets.Range([(*(exact_part(bound) for bound in dim), exact_part(tile)) for dim, tile in dims])


def clipped_tile_end(
    end: symbolic.SymbolicType, params: list[str], rng: subsets.Range, facts: symbolic.Facts
) -> sympy.Expr | None:
    """The last element all tiles ending at ``end`` reach together, or None if ``end`` is no clipped tile end.

    A clipped tile ends at ``Min(p + k, last) + offset`` for a map parameter ``p``, with nothing else depending on a
    parameter. The last ``p`` is above ``map end - step``, so where ``k + offset >= step - 1`` and ``last + offset`` is
    the end of the map, the last tile is clipped exactly there: ``A[i:min(i+T, N)]`` over ``0:N:T`` is ``A[0:N]``.
    """
    end = symbolic.pystr_to_symbolic(exact_part(end))
    clamps = end.atoms(sympy.Min)
    if len(clamps) != 1:
        return None
    clamp = clamps.pop()
    offset = sympy.expand(end - clamp)
    names = {str(p): dim for p, dim in zip(params, rng.ranges)}

    def varying(expr: sympy.Expr) -> list[str]:
        return [str(s) for s in _freesyms(expr) if str(s) in names]

    if len(clamp.args) != 2 or varying(offset):
        return None
    for moving, last in (clamp.args, clamp.args[::-1]):
        if len(varying(moving)) != 1 or varying(last):
            continue
        name = varying(moving)[0]
        param = next(s for s in moving.free_symbols if str(s) == name)
        reach = sympy.expand(moving - param + offset)
        _, map_end, step = (symbolic.pystr_to_symbolic(exact_part(bound)) for bound in names[name])
        if varying(reach) or not symbolic.provably_nonnegative(reach - step + 1, facts):
            continue
        # The map's own form of the end: where only the facts make both equal, it may hold the one constant bound
        # ``Min(299, b + 1023)``, a block's columns, is 299 for every ``b >= 0`` yet ``299 - b`` bounds no extent
        if simplify(last + offset - map_end, facts) == 0:
            return map_end
    return None


def tighten_clipped_tiles(
    accessed: subsets.Subset, propagated: subsets.Subset, params: list[str], rng: subsets.Subset, facts: symbolic.Facts
) -> subsets.Subset:
    """``propagated`` with the end of every dimension of ``accessed`` that is a clipped tile at its exact value."""
    if not all(isinstance(subset, subsets.Range) for subset in (accessed, propagated, rng)):
        return propagated
    ends = [clipped_tile_end(end, params, rng, facts) for _, end, _ in accessed.ranges]
    if all(end is None for end in ends):
        return propagated
    dims = zip(propagated.ranges, propagated.tile_sizes, ends)
    return subsets.Range([(b, e if end is None else end, s, tile) for (b, e, s), tile, end in dims])
