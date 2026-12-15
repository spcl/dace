# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import itertools
import warnings
from collections.abc import Sequence
from functools import reduce
from typing import Any

import sympy as sp

import dace.serialize
from dace import symbolic


def _names(expr) -> set[str]:
    if isinstance(expr, sp.Symbol):
        return {expr.name}
    if isinstance(expr, symbolic.SymExpr):
        return _names(expr.expr) | _names(expr.approx)
    return {str(sym) for sym in expr.free_symbols} if isinstance(expr, sp.Basic) else {str(expr)}


def _keys_by_name(repl_dict) -> dict[str, list]:
    """The keys of ``repl_dict`` under each name they mention."""
    keys_by_name: dict[str, list] = {}
    for key in repl_dict:
        for name in _names(key):
            keys_by_name.setdefault(name, []).append(key)
    return keys_by_name


def _subs(expr, repl_dict, keys_by_name: dict[str, list]):
    """``expr.subs(repl_dict)`` restricted to the entries that can reach ``expr``: its own names and, as SymPy may apply
    one entry to the result of another, the names those entries substitute in."""
    if not symbolic.issymbolic(expr):
        return expr
    # Handing SymPy the whole dictionary costs a walk of ``expr`` per entry, thousands for an SDFG specialized wholesale
    reachable, pending = set(), list(_names(expr))
    while pending:
        for key in keys_by_name.get(pending.pop(), ()):
            if key not in reachable:
                reachable.add(key)
                pending.extend(_names(repl_dict[key]))
    if not reachable:
        return expr
    return expr.subs({key: value for key, value in repl_dict.items() if key in reachable})


def bounding_box_covers(subset_a: "Subset", subset_b: "Subset", facts: symbolic.Facts, approximation: bool) -> bool:
    """Whether the bounding box of ``subset_a`` provably contains that of ``subset_b`` under ``facts``.

    :param approximation: Compare the approximated bounds (``{min,max}_element_approx()``) instead of the exact ones.
    """
    if approximation:
        bounds = zip(
            subset_a.min_element_approx(),
            subset_a.max_element_approx(),
            subset_b.min_element_approx(),
            subset_b.max_element_approx(),
        )
    else:
        bounds = zip(subset_a.min_element(), subset_a.max_element(), subset_b.min_element(), subset_b.max_element())
    return all(
        (rb == orb or symbolic.provably_le(rb, orb, facts)) and (re == ore or symbolic.provably_le(ore, re, facts))
        for rb, re, orb, ore in bounds
    )


def _hashable_bound(bound):
    """``bound`` with every symbol reduced to a bare same-named one, so instances of a name hash alike."""
    if not isinstance(bound, sp.Basic):
        return bound
    free = bound.free_symbols
    if not free:
        return bound
    return bound.xreplace({s: sp.Symbol(s.name) for s in free})


class Subset:
    """Defines a subset of a data descriptor."""

    def ndrange(self) -> list[tuple[symbolic.SymbolicType, symbolic.SymbolicType, symbolic.SymbolicType]]:
        """
        Implements an iterator over strided N-dimensional rectangular regions of the subset.
        Note that this may be an over-approximation of the actual subset, based on the subclass.

        :return: An iterator over N-dimensional ranges.
        """
        raise NotImplementedError

    def covers(self, other: "Subset", facts: symbolic.Facts) -> bool:
        """Returns True if the bounding box of this subset provably covers that of another under ``facts``."""
        # Subsets of different dimensionality never cover each other
        if self.dims() != other.dims():
            return False
        return bounding_box_covers(self, other, facts, approximation=True)

    def covers_precise(self, other: "Subset", facts: symbolic.Facts) -> bool:
        """Returns True if this subset provably contains every element of another under ``facts``."""
        # Subsets of different dimensionality never cover each other
        if self.dims() != other.dims():
            return False
        if not bounding_box_covers(self, other, facts, approximation=False):
            return False
        if not isinstance(self, Range):
            raise ValueError(f"Does not know how to compare a `{type(self).__name__}` with a `{type(other).__name__}`.")

        # Subset bounds are integers
        def divides(divisor: symbolic.SymbolicType, multiple: symbolic.SymbolicType) -> bool:
            if divisor == 1 or multiple == 0:
                return True
            relation = symbolic.Relation(symbolic.RelationKind.DIVIDES, sp.sympify(divisor), sp.sympify(multiple))
            return symbolic.holds(relation, facts)

        # Requires every element of ``other`` on this range's lattice
        return all(
            divides(_expr(step), _expr(ostep)) and divides(_expr(step), ostart - start)
            for (_, _, step), (_, _, ostep), start, ostart in zip(
                self.ranges, other.ranges, self.min_element(), other.min_element()
            )
        )

    def __repr__(self):
        return f"{type(self).__name__} ({self.__str__()})"

    def offset(self, other, negative, indices=None, offset_end=True):
        raise NotImplementedError

    def offset_new(self, other, negative, indices=None, offset_end=True):
        raise NotImplementedError

    def num_elements(self) -> symbolic.SymbolicType:
        """Returns the number of elements of this subset."""
        raise NotImplementedError

    def replace(self, repl_dict: dict[str, Any]) -> None:
        """Substitutes the symbols of this subset in place."""
        raise NotImplementedError

    def at(self, i, strides):
        """Returns the absolute index (1D memory layout) of this subset at
        the given index tuple.

        For example, the range [2:10:2] at index 2 would return 6 (2+2*2).

        :param i: A tuple of the same dimensionality as subset.dims() or
                  subset.data_dims().
        :param strides: The strides of the array we are subsetting.
        :return: Absolute 1D index at coordinate i.
        """
        raise NotImplementedError

    def coord_at(self, i):
        """Returns the offseted coordinates of this subset at
        the given index tuple.

        For example, the range [2:10:2] at index 2 would return 6 (2+2*2).

        :param i: A tuple of the same dimensionality as subset.dims() or
                  subset.data_dims().
        :return: Absolute coordinates for index i (length equal to
                 ``data_dims()``, may be larger than ``dims()``).
        """
        raise NotImplementedError

    @property
    def free_symbols(self) -> set[str]:
        """Returns a set of undefined symbols in this subset."""
        return set(self.symbols)

    @property
    def symbols(self) -> dict[str, "symbolic.symbol"]:
        """Returns the symbol instance this subset carries for each of its undefined symbol names."""
        raise NotImplementedError('symbols not implemented by "%s"' % type(self).__name__)


def is_one(val) -> bool:
    """Returns True if the given value is the integer one (as a Python or SymPy integer)."""
    return val is sp.S.One or (type(val) is int and val == 1)


def _cancels_exactly(val) -> bool:
    """
    Returns True if ``val + c - val`` evaluates to ``c``: an integer, or an expression over symbols and exact numbers
    (sums, products and functions of them, ``i*S + Max(0, k)``), as opposed to one holding an infinity, a NaN or a
    floating-point value.
    """
    if type(val) is int:
        return True
    if not isinstance(val, sp.Basic):
        return False
    return not val.has(sp.Float, sp.oo, sp.S.NegativeInfinity, sp.zoo, sp.nan)


def _simplified_str(val):
    val = _expr(val)
    try:
        return str(int(val))
    except TypeError:
        return str(val)


def _expr(val):
    if isinstance(val, symbolic.SymExpr):
        return val.expr
    return val


def _approx(val):
    if isinstance(val, symbolic.SymExpr):
        return val.approx
    elif isinstance(val, sp.Basic):
        return val
    return symbolic.pystr_to_symbolic(val)


def tuple_to_symexpr(val):
    """Coerce one range bound to a symbolic expression.

    A ``(main, approx)`` tuple becomes a ``SymExpr``; anything else -- a Python ``int``, a
    string, an already-symbolic value -- goes through ``pystr_to_symbolic``.
    """
    return symbolic.SymExpr(val[0], val[1]) if isinstance(val, tuple) else symbolic.pystr_to_symbolic(val)


def symbolic_range_tuple(value):
    """Coerce an assigned range entry so its bounds stay symbolic.

    ``Range`` promises symbolic bounds -- ``ndrange()`` is annotated ``SymbolicType`` and callers
    act on it, calling ``.match()``, ``.subs()`` or ``.free_symbols`` without checking. A raw
    Python ``int`` reaching a bound therefore does not fail where it was stored but much later,
    in an unrelated pass, as ``'int' object has no attribute 'match'``.

    A ``(start, end, step[, tile])`` tuple is coerced element-wise. A single expression is also
    accepted and coerced as-is: the indirection rewrite in the Python frontend assigns one index
    expression per dimension (``newsubset[dim] = r.subs(...)``), so rejecting that shape would
    break a legitimate caller rather than catch a mistake.
    """
    if isinstance(value, (tuple, list)):
        if len(value) not in (3, 4):
            raise ValueError("Expected 3-tuple or 4-tuple")
        return tuple(tuple_to_symexpr(v) for v in value)
    return tuple_to_symexpr(value)


def equalize_range_entry(
    bounds: tuple[symbolic.SymbolicType, ...] | symbolic.SymbolicType,
) -> tuple[symbolic.SymbolicType, ...] | symbolic.SymbolicType:
    """``symbolic.equalize_symbol`` on one range entry: a ``(begin, end, step)`` tuple or a single index."""
    if isinstance(bounds, tuple):
        return tuple(symbolic.equalize_symbol(entry) for entry in bounds)
    return symbolic.equalize_symbol(bounds)


def contiguous_run_length(
    sizes: Sequence[symbolic.SymbolicType], strides: Sequence[symbolic.SymbolicType]
) -> symbolic.SymbolicType | None:
    """
    The number of elements of a box with the given sizes, addressed with the given element strides (including any
    step), if the box covers one uninterrupted run of memory, otherwise ``None``.

    The run is contiguous exactly if the dimensions with more than one element can be ordered so that the first has
    stride 1 and each next one has the stride of the extent the previous ones cover (``stride_k == size_{k-1} *
    stride_{k-1}``), i.e., the box enumerates every address of its span once. This holds for any layout (C, Fortran,
    permuted or padded) and ignores dimensions with one element. Comparing the span ``last - first + 1`` with the
    volume alone is not enough: overlapping strides (e.g., sizes ``[2, 2, 2]`` and strides ``[1, 1, 5]``) match the
    volume without being contiguous. Symbolic sizes and strides are compared structurally, so the result is ``None``
    whenever contiguity cannot be shown that way.

    :param sizes: The number of elements in each dimension.
    :param strides: The distance in elements between consecutive elements of each dimension.
    :return: The number of elements of the run, or ``None`` if the box is not (provably) contiguous.
    """
    wide = []
    for size, stride in zip(sizes, strides):
        if (size == 1) == True:
            continue
        if (size == 0) == True:
            return None
        wide.append((size, stride))
    extent = sp.Integer(1)
    while wide:
        idx = next((i for i, (_, stride) in enumerate(wide) if (stride == extent) == True), None)
        if idx is None:
            return None
        size, _ = wide.pop(idx)
        extent = extent * size
    return extent


@dace.serialize.serializable
class Range(Subset):
    """Subset defined in terms of a fixed range."""

    def __init__(self, ranges):
        parsed_ranges = []
        parsed_tiles = []
        for r in ranges:
            if len(r) != 3 and len(r) != 4:
                raise ValueError("Expected 3-tuple or 4-tuple")
            parsed_ranges.append((tuple_to_symexpr(r[0]), tuple_to_symexpr(r[1]), tuple_to_symexpr(r[2])))
            parsed_tiles.append(symbolic.pystr_to_symbolic(1) if len(r) == 3 else tuple_to_symexpr(r[3]))
        self.ranges = parsed_ranges
        self.tile_sizes = parsed_tiles

    @staticmethod
    def from_indices(indices: Sequence[int | str | symbolic.SymbolicType]):
        indices = [symbolic.pystr_to_symbolic(i) for i in indices]
        return Range([(i, i, 1) for i in indices])

    def to_json(self):
        ret = []

        def a2s(obj):
            return symbolic.serialize_symbolic(obj)

        for (start, end, step), tile in zip(self.ranges, self.tile_sizes):
            ret.append({"start": a2s(start), "end": a2s(end), "step": a2s(step), "tile": a2s(tile)})

        return {"type": "Range", "ranges": ret}

    @staticmethod
    def from_json(obj, context=None):
        from dace.properties import _symbolic_deserializer  # Avoid circular import

        if not isinstance(obj, dict):
            raise TypeError(f"Expected dict, got {type(obj)}")
        if obj["type"] != "Range":
            raise TypeError(
                "from_json of class \"Range\" called on json with type {} (expected 'Range')".format(obj["type"])
            )

        ranges = obj["ranges"]

        tuples = [
            (
                _symbolic_deserializer(r["start"], context),
                _symbolic_deserializer(r["end"], context),
                _symbolic_deserializer(r["step"], context),
                _symbolic_deserializer(r["tile"], context),
            )
            for r in ranges
        ]

        return Range(tuples)

    @staticmethod
    def from_array(array: "dace.data.Data"):
        """Constructs a range that covers the full array given as input."""
        result = Range([(0, s - 1, 1) for s in array.shape])
        if hasattr(array, "offset") and any(o != 0 for o in array.offset):
            result.offset(array.offset, True)
        return result

    def __hash__(self):
        # Symbols reduced to bare names, matching __eq__: two Ranges that compare equal must hash
        # equal, or they miss each other in every dict and set they are keyed by. Equalizing inside
        # one expression is not enough -- the two instances live in DIFFERENT objects here.
        # The reduction rebuilds every bound, so the hash is kept while the bounds are the same objects (sympy
        # expressions are immutable; ``ranges`` is reassigned or edited in place): LoopToMap's read_before_written
        # copies sets of accesses per block, and rehashing them was 87% of CloudSC's optimize
        bounds = tuple(b for r in self.ranges for b in r)
        cached = self.__dict__.get("hash_cache")
        if cached is not None and len(cached[0]) == len(bounds) and all(a is b for a, b in zip(cached[0], bounds)):
            return cached[1]
        value = hash(tuple(tuple(_hashable_bound(b) for b in r) for r in self.ranges))
        self.hash_cache = (bounds, value)
        return value

    def __add__(self, other):
        return Range(
            ((*ranges, tile) for ranges, tile in zip(self.ranges + other.ranges, self.tile_sizes + other.tile_sizes))
        )

    def __deepcopy__(self, memo) -> "Range":
        """Performs a deepcopy of ``self``.

        For performance reasons only the mutable parts are copied.
        """
        # Because SymPy expression and numbers and tuple in Python are immutable, it is enough
        #  to shallow copy the list that stores them.
        node = object.__new__(Range)
        node.ranges = self.ranges.copy()
        node.tile_sizes = self.tile_sizes.copy()

        return node

    def num_elements(self):
        return reduce(sp.Mul, self.size(), 1)

    def num_elements_exact(self):
        return reduce(sp.Mul, self.bounding_box_size(), 1)

    def size(self, for_codegen=False):
        """Returns the number of elements in each dimension."""
        offset = [-1 if (s < 0) == True else 1 for _, _, s in self.ranges]

        if for_codegen:
            int_ceil = symbolic.int_ceil
            return [
                ts
                * int_ceil(
                    (
                        (iMax.approx if isinstance(iMax, symbolic.SymExpr) else iMax)
                        + off
                        - (iMin.approx if isinstance(iMin, symbolic.SymExpr) else iMin)
                    ),
                    (step.approx if isinstance(step, symbolic.SymExpr) else step),
                )
                for (iMin, iMax, step), off, ts in zip(self.ranges, offset, self.tile_sizes)
            ]
        else:
            result = []
            for (iMin, iMax, step), off, ts in zip(self.ranges, offset, self.tile_sizes):
                iMin = iMin.approx if isinstance(iMin, symbolic.SymExpr) else iMin
                iMax = iMax.approx if isinstance(iMax, symbolic.SymExpr) else iMax
                step = step.approx if isinstance(step, symbolic.SymExpr) else step
                if is_one(ts) and _cancels_exactly(iMin) and iMin == iMax:
                    # Single index (``i:i+1``, or ``i*S + k`` to itself by ``S``): an inclusive range whose ends meet
                    # holds that one element for any nonzero step. ``ceiling(1/S)`` folds to one only where the
                    # step's sign is known, which a registry symbol, a bare name, does not carry.
                    result.append(sp.S.One)
                else:
                    result.append(ts * symbolic.ceiling_div(iMax + off - iMin, step))
            return result

    def size_exact(self):
        """Returns the number of elements in each dimension."""
        return [
            ts
            * symbolic.ceiling_div(
                (
                    (iMax.expr if isinstance(iMax, symbolic.SymExpr) else iMax)
                    + 1
                    - (iMin.expr if isinstance(iMin, symbolic.SymExpr) else iMin)
                ),
                (step.expr if isinstance(step, symbolic.SymExpr) else step),
            )
            for (iMin, iMax, step), ts in zip(self.ranges, self.tile_sizes)
        ]

    def bounding_box_size(self):
        """Returns the size of a bounding box around this range."""
        return [
            # sp.floor((iMax - iMin) / step) - iMin
            ts
            * (
                (iMax.approx if isinstance(iMax, symbolic.SymExpr) else iMax)
                - (iMin.approx if isinstance(iMin, symbolic.SymExpr) else iMin)
                + 1
            )
            for (iMin, iMax, step), ts in zip(self.ranges, self.tile_sizes)
        ]

    def min_element(self):
        return [_expr(x[0]) for x in self.ranges]

    def max_element(self):
        return [_expr(x[1]) for x in self.ranges]

    def max_element_approx(self):
        return [_approx(x[1]) for x in self.ranges]

    def min_element_approx(self):
        return [_approx(x[0]) for x in self.ranges]

    def coord_at(self, i):
        """Returns the offseted coordinates of this subset at
        the given index tuple.

        For example, the range [2:10:2] at index 2 would return 6 (2+2*2).

        :param i: A tuple of the same dimensionality as subset.dims() or
                  subset.data_dims().
        :return: Absolute coordinates for index i (length equal to
                 ``data_dims()``, may be larger than ``dims()``).
        """
        tiles = sum(1 if ts != 1 else 0 for ts in self.tile_sizes)
        if len(i) != len(self.ranges) and len(i) != len(self.ranges) + tiles:
            raise ValueError("Invalid dimensionality of input tuple (expected %d, got %d)" % (len(self.ranges), len(i)))

        # Pad with zeros for tiles
        ts_len = len(i) - len(self.ranges)
        ti = i[len(self.ranges) :] + [0] * (tiles - ts_len)

        i = i[: len(self.ranges)]

        return tuple(_expr(rb) + k * _expr(rs) for k, (rb, _, rs) in zip(i, self.ranges)) + tuple(ti)

    def at(self, i, strides):
        """Returns the absolute index (1D memory layout) of this subset at
        the given index tuple.

        For example, the range [2:10:2] at index 2 would return 6 (2+2*2).

        :param i: A tuple of the same dimensionality as subset.dims() or
                  subset.data_dims().
        :param strides: The strides of the array we are subsetting.
        :return: Absolute 1D index at coordinate i.
        """
        coord = self.coord_at(i)

        # Return i0 + i1*size0 + i2*size1*size0 + ....
        # The array stride directly, rather than `absolute_strides` divided back down by the range
        # step: those are `rs * strides[i]` and `rs`, so the division only undoes the multiplication,
        # and it cancels only because `/` is modeled over the rationals.
        return sum(_expr(s) * _expr(stride) for s, _, stride in zip(coord, self.ranges, strides))

    def data_dims(self):
        return sum(1 if (re - rb + 1) != 1 else 0 for rb, re, _ in self.ranges) + sum(
            1 if ts != 1 else 0 for ts in self.tile_sizes
        )

    def offset(self, other, negative, indices=None, offset_end=True):
        if other is None:
            return
        if not isinstance(other, Subset):
            if isinstance(other, (list, tuple)):
                other = Range.from_indices(other)
            else:
                other = Range.from_indices([other for _ in self.ranges])
        mult = -1 if negative else 1
        if indices is None:
            indices = set(range(len(self.ranges)))
        off = other.min_element()
        for i in indices:
            rb, re, rs = self.ranges[i]
            if offset_end:
                re = symbolic.equalize_symbol(re + mult * off[i])
            self.ranges[i] = (symbolic.equalize_symbol(rb + mult * off[i]), re, rs)

    def offset_new(self, other, negative, indices=None, offset_end=True):
        if other is None:
            return Range(self.ranges)
        if not isinstance(other, Subset):
            if isinstance(other, (list, tuple)):
                other = Range.from_indices(other)
            else:
                other = Range.from_indices([other for _ in self.ranges])
        mult = -1 if negative else 1
        if indices is None:
            indices = set(range(len(self.ranges)))
        off = other.min_element()
        return Range(
            [
                (
                    symbolic.equalize_symbol(self.ranges[i][0] + mult * off[i]),
                    self.ranges[i][1]
                    if not offset_end
                    else symbolic.equalize_symbol(self.ranges[i][1] + mult * off[i]),
                    self.ranges[i][2],
                )
                for i in indices
            ]
        )

    def dims(self):
        return len(self.ranges)

    def absolute_strides(self, global_shape):
        """Returns a list of strides for advancing one element in each
        dimension. Size of the list is equal to ``data_dims()``, which may
        be larger than ``dims()`` depending on tile sizes."""
        # ..., stride2*size1*size0, stride1*size0, stride0, ..., tile strides
        return [rs * global_shape[i] for i, (_, _, rs) in enumerate(self.ranges)] + [
            global_shape[i] for i, ts in enumerate(self.tile_sizes) if ts != 1
        ]

    def strides(self):
        return [rs for _, _, rs in self.ranges]

    @staticmethod
    def _range_pystr(range):
        return "(" + ", ".join(map(str, range)) + ")"

    def pystr(self):
        return "[" + ", ".join(map(Range._range_pystr, self.ranges)) + "]"

    @property
    def free_symbols(self) -> set[str]:
        result = set()
        for dim in self.ranges:
            for d in dim:
                # Shortcuts for the most common cases, which ``symlist`` would return as-is
                if isinstance(d, symbolic.symbol):
                    result.add(d.name)
                elif type(d) is int or isinstance(d, sp.Number):
                    continue
                else:
                    result.update(symbolic.symlist(d).keys())
        return result

    @property
    def symbols(self) -> dict[str, "symbolic.symbol"]:
        result = {}
        for dim in self.ranges:
            for d in dim:
                result.update(symbolic.symlist(d))
        return result

    def get_free_symbols_by_indices(self, indices: list[int]) -> set[str]:
        """
        Get set of free symbols by only looking at the dimension given by the indices list

        :param indices: The indices of the dimensions to look at
        :type indices: List[int]
        :return: The set of free symbols
        :rtype: Set[str]
        """
        result = set()
        for i, dim in enumerate(self.ranges):
            if i in indices:
                for d in dim:
                    result |= symbolic.symlist(d).keys()
        return result

    def reorder(self, order: Sequence[int]) -> None:
        """Re-orders the dimensions in-place according to a permutation list.

        :param order: List or tuple of integers from 0 to self.dims() - 1,
                      indicating the desired order of the dimensions.
        """
        new_ranges = [self.ranges[o] for o in order]
        new_tile_sizes = [self.tile_sizes[o] for o in order]
        self.ranges = new_ranges
        self.tile_sizes = new_tile_sizes

    @staticmethod
    def dim_to_string(d, t=1):
        if isinstance(d, tuple):
            dres = _simplified_str(d[0])
            if d[1] is not None:
                if d[1] - d[0] != 0:
                    off = 1
                    if d[2] is not None and (d[2] < 0) == True:
                        off = -1
                    dres += ":" + _simplified_str(d[1] + off)
            if d[2] != 1:
                if d[1] is None:
                    dres += ":"
                dres += ":" + _simplified_str(d[2])
            if t != 1:
                if d[1] is None and d[2] == 1:
                    dres += "::"
                elif d[2] == 1:
                    dres += ":"
                dres += ":" + _simplified_str(t)
            return dres
        else:
            return _simplified_str(d)

    @staticmethod
    def from_string(string):

        # The following code uses regular expressions in order to support the
        # use of comma not only for separating range dimensions, but also
        # inside function calls.

        # Example (with 2 dimensions):
        # tile_i * ts_i : min(int_ceil(M, rs_i), tile_i * ts_i + ts_i),
        # regtile_j * rs_j : min(K, regtile_j * rs_j + rs_j)

        ranges = []

        # Split string to tokens separated by colons.
        # tokens = [
        #   'tile_i * ts_i ',
        #   'min(int_ceil(M, rs_i), tile_i * ts_i + ts_i), regtile_j * rs_j ',
        #   'min(K, regtile_j * rs_j + rs_j)'
        # ]
        tokens = string.split(":")

        # In the example, the second token must be split to 2 separate tokens.

        # List of list of tokens (one list per range dimension)
        multi_dim_tokens = []
        # List of tokens (single dimension)
        uni_dim_tokens = []

        for token in tokens:
            i = 0  # Character index in the token
            count = 0  # Number of open parenthesis

            while i < len(token):
                # Comma found while not in a function or any other expression
                # with parenthesis. This is a comma separating range dimensions.
                if token[i] == "," and count == 0:
                    # Split the token to token[:i] and token[i+1:]
                    # Append token[:i] to the current range dimension
                    uni_dim_tokens.append(token[0:i].strip())
                    # Append current range dimension to the list of lists
                    multi_dim_tokens.append(uni_dim_tokens)
                    # Start a new range dimension
                    uni_dim_tokens = []
                    # Adjust the token
                    token = token[i + 1 :]
                    i = 0
                    continue
                # Open parenthesis found, increase count by 1
                if token[i] == "(":
                    count += 1
                # Closing parenthesis found, decrease count by 1
                elif token[i] == ")":
                    count -= 1
                # Move to the next character
                i += 1

            # Strip here, once, rather than at each parse site below: splitting on ':' and ',' leaves
            # the separator whitespace on the tokens, so "i, j-1" yields " j-1". A leading space is
            # an indent to a real Python parser; sympy only tolerates it because it parses via eval().
            uni_dim_tokens.append(token.strip())

        # Append current range dimension to the list of lists
        multi_dim_tokens.append(uni_dim_tokens)

        # Generate ranges
        for uni_dim_tokens in multi_dim_tokens:
            # If dimension has only 1 token, then it is an index (not a range),
            # treat as range of size 1
            if len(uni_dim_tokens) < 2:
                value = symbolic.pystr_to_symbolic(uni_dim_tokens[0])
                ranges.append((value, value, 1))
                continue
                # return Range(ranges)
            # If dimension has more than 4 tokens, the range is invalid
            if len(uni_dim_tokens) > 4:
                raise SyntaxError(f"Invalid range: {multi_dim_tokens}")
            # Support for SymExpr
            tokens = []
            for token in uni_dim_tokens:
                expr = token.split("|")
                if len(expr) == 1:
                    tokens.append(expr[0])
                elif len(expr) == 2:
                    tokens.append((expr[0].strip(), expr[1].strip()))
                else:
                    raise SyntaxError(f"Invalid range: {multi_dim_tokens}")
            # Parse tokens
            try:
                if isinstance(tokens[0], tuple):
                    begin = symbolic.SymExpr(tokens[0][0], tokens[0][1])
                else:
                    begin = symbolic.pystr_to_symbolic(tokens[0])
                if len(tokens) >= 3:
                    if isinstance(tokens[2], tuple):
                        step = symbolic.SymExpr(tokens[2][0], tokens[2][1])
                    else:
                        step = symbolic.SymExpr(tokens[2])
                else:
                    step = 1
                eoff = -1
                if (step < 0) == True:
                    eoff = 1
                if isinstance(tokens[1], tuple):
                    end = symbolic.SymExpr(tokens[1][0], tokens[1][1]) + eoff
                else:
                    end = symbolic.pystr_to_symbolic(tokens[1]) + eoff
                if len(tokens) >= 4:
                    if isinstance(tokens[3], tuple):
                        tsize = tokens[3][0]
                    else:
                        tsize = tokens[3]
                else:
                    tsize = 1
            except sp.SympifyError:
                raise SyntaxError(f"Invalid range: {string}")
            # Append range
            ranges.append((begin, end, step, tsize))

        return Range(ranges)

    @staticmethod
    def ndslice_to_string(slice, tile_sizes=None):
        if tile_sizes is None:
            return ", ".join([Range.dim_to_string(s) for s in slice])
        return ", ".join(itertools.starmap(Range.dim_to_string, zip(slice, tile_sizes)))

    @staticmethod
    def ndslice_to_string_list(slice, tile_sizes=None):
        if tile_sizes is None:
            return [Range.dim_to_string(s) for s in slice]
        return list(itertools.starmap(Range.dim_to_string, zip(slice, tile_sizes)))

    def ndrange(self):
        return [(rb, re, rs) for rb, re, rs in self.ranges]

    def __str__(self):
        return Range.ndslice_to_string(self.ranges, self.tile_sizes)

    def __iter__(self):
        return iter(self.ranges)

    def __len__(self):
        return len(self.ranges)

    def __getitem__(self, key):
        return self.ranges.__getitem__(key)

    def __setitem__(self, key, value):
        # ``__init__`` coerces every bound; this path did not, so ``r[i] = (0, n - 1, 1)``
        # quietly put Python ints into a container whose contract says symbolic.
        # A 4-tuple carries the tile size, which lives in its own list rather than in ``ranges``.
        def coerce(idx, v):
            if isinstance(v, (tuple, list)):
                v = symbolic_range_tuple(v)
                if len(v) == 4:
                    self.tile_sizes[idx] = v[3]
                return v[:3]
            # Single-index write (e.g. the frontend replacing one dimension by an
            # expression): still coerce so no raw Python number slips in.
            return symbolic.pystr_to_symbolic(v)

        if isinstance(key, slice):
            indices = range(*key.indices(len(self.ranges)))
            return self.ranges.__setitem__(key, list(itertools.starmap(coerce, zip(indices, value))))
        return self.ranges.__setitem__(key, coerce(key, value))

    def __eq__(self, other):
        # By NAME, not by sympy identity. A name denotes one value in an SDFG, but a bound rebuilt
        # by a pass and one reparsed from a string are distinct sympy objects, so raw '==' called
        # two spellings of `0:N` different -- while covers() and intersects() called them the same.
        if not isinstance(other, Range):
            return False
        if len(self.ranges) != len(other.ranges):
            return False
        for mine, theirs in zip(self.ranges, other.ranges):
            for a, b in zip(mine, theirs):
                # Equalize, then compare STRUCTURALLY. A simplify-based test would call
                # structurally different bounds equal, and no structural __hash__ could agree.
                # Bounds are not always sympy: a raw int reaches here and equalizing would raise.
                if isinstance(a, sp.Basic) and isinstance(b, sp.Basic):
                    a, b = symbolic.equalize_symbols_across(a, b)
                if a != b:
                    return False
        return True

    def __ne__(self, other):
        return not self.__eq__(other)

    def compose(self, other):
        if not isinstance(other, Subset):
            raise TypeError("Cannot compose ranges with non-subsets")

        new_subset = []
        if self.data_dims() == other.dims():
            # case 1: subsets may differ in dimensions, but data_dims correspond
            #         to other dims -> all non-data dims are cut out
            idx = 0
            for (rb, re, rs), rt in zip(self.ranges, self.tile_sizes):
                if re - rb == 0:
                    new_subset.append((rb, re, rs, rt))
                else:
                    if isinstance(other[idx], tuple):
                        new_subset.append((rb + rs * other[idx][0], rb + rs * other[idx][1], rs * other[idx][2], rt))
                    else:
                        new_subset.append(rb + rs * other[idx])
                    idx += 1
        elif self.dims() == other.dims():
            # case 2: subsets have the same dimensions (but possibly different
            # data_dims) -> all non-data dims remain
            for idx, ((rb, re, rs), rt) in enumerate(zip(self.ranges, self.tile_sizes)):
                if re - rb == 0:
                    new_subset.append((rb, re, rs, rt))
                elif isinstance(other[idx], tuple):
                    new_subset.append((rb + rs * other[idx][0], rb + rs * other[idx][1], rs * other[idx][2], rt))
                else:
                    new_subset.append(rb + rs * other[idx])
        elif other.data_dims() == 0 and all(r == (0, 0, 1) if isinstance(other, Range) else r == 0 for r in other):
            # NOTE: This is a special case where the other subset is the
            # (potentially multidimensional) index zero.
            # For example, A[i, j] -> tmp[0]. The result of such a
            # composition should be equal to the first subset.
            if isinstance(other, Range):
                new_subset.extend(self.ranges)
            else:
                new_subset.extend([rb for rb, _, _ in self.ranges])
        else:
            raise ValueError(
                "Dimension mismatch in composition: "
                "Subset composed must be either completely "
                "stripped of all non-data dimensions "
                "or be not stripped of latter at all."
            )

        if isinstance(other, Range):
            # Through ``equalize_symbol`` for the same reason ``offset`` does: composition adds a
            # bound of this subset to one of ``other``, and the two can carry different mints of one
            # name -- a map parameter's and a string-parsed memlet's. SymPy compares assumptions, so
            # ``i + (M - i - 1)`` keeps both atoms instead of folding to ``M - 1``.
            return Range(list(map(equalize_range_entry, new_subset)))
        else:
            raise NotImplementedError

    def squeeze(self, ignore_indices: list[int] | None = None, offset: bool = True) -> list[int]:
        """
        Removes size-1 ranges from the subset and returns a list of dimensions that remain.

        For example, ``[i:i+10, j]`` will change the range to ``[i:i+10]`` and return ``[0]``.
        If ``offset`` is True, the subset will become ``[0:10]``.

        :param ignore_indices: An iterable of dimensions to not include in squeezing.
        :param offset: If True, will offset the non-ignored indices back so that they start with 0.
        :return: A list of dimension indices in the original subset, which remain in the squeezed result.
        """
        ignore_indices = ignore_indices or []
        shape = self.size()
        non_ones = []
        offset_indices = []
        sqz_idx = 0
        for i, d in enumerate(shape):
            if i in ignore_indices:
                non_ones.append(i)
                sqz_idx += 1
            elif d != 1:
                non_ones.append(i)
                offset_indices.append(sqz_idx)
                sqz_idx += 1
            else:
                pass
        squeezed_ranges = [self.ranges[i] for i in non_ones]
        squeezed_tsizes = [self.tile_sizes[i] for i in non_ones]
        if not squeezed_ranges:
            squeezed_ranges = [(0, 0, 1)]
            squeezed_tsizes = [1]
        self.ranges = squeezed_ranges
        self.tile_sizes = squeezed_tsizes
        if offset:
            self.offset(self, True, indices=offset_indices)
        return non_ones

    def unsqueeze(self, axes: Sequence[int]) -> list[int]:
        """Adds 0:1 ranges to the subset, in the indices contained in axes.

        The method is mostly used to restore subsets that had their length-1
        ranges removed (i.e., squeezed subsets). Hence, the method is
        called 'unsqueeze'.

        Examples (initial subset, axes -> result subset, output):
        - [i:i+10], [0] -> [0:1, i], [0]
        - [i:i+10], [0, 1] -> [0:1, 0:1, i:i+10], [0, 1]
        - [i:i+10], [0, 2] -> [0:1, i:i+10, 0:1], [0, 2]
        - [i:i+10], [0, 1, 2, 3] -> [0:1, 0:1, 0:1, 0:1, i:i+10], [0, 1, 2, 3]
        - [i:i+10], [0, 2, 3, 4] -> [0:1, i:i+10, 0:1, 0:1, 0:1], [0, 2, 3, 4]
        - [i:i+10], [0, 1, 1] -> [0:1, 0:1, 0:1, i:i+10], [0:1, 1, 2]

        :param axes: The axes where the 0:1 ranges should be added.
        :return: A list of the actual axes where the 0:1 ranges were added.
        """
        result = []
        for axis in sorted(axes):
            self.ranges.insert(axis, (0, 0, 1))
            self.tile_sizes.insert(axis, 1)

            if len(result) > 0 and result[-1] >= axis:
                result.append(result[-1] + 1)
            else:
                result.append(axis)
        return result

    def pop(self, dimensions):
        new_ranges = []
        new_tsizes = []
        for i in range(len(self.ranges)):
            if i not in dimensions:
                new_ranges.append(self.ranges[i])
                new_tsizes.append(self.tile_sizes[i])
        if not new_ranges:
            new_ranges = [(symbolic.pystr_to_symbolic(0), symbolic.pystr_to_symbolic(0), symbolic.pystr_to_symbolic(1))]
            new_tsizes = [symbolic.pystr_to_symbolic(1)]
        self.ranges = new_ranges
        self.tile_sizes = new_tsizes

    def string_list(self):
        return Range.ndslice_to_string_list(self.ranges, self.tile_sizes)

    def replace(self, repl_dict):
        keys_by_name = symbolic.keys_by_free_name(repl_dict)
        for i, ((rb, re, rs), ts) in enumerate(zip(self.ranges, self.tile_sizes)):
            self.ranges[i] = (
                symbolic.subs_reachable(rb, repl_dict, keys_by_name),
                symbolic.subs_reachable(re, repl_dict, keys_by_name),
                symbolic.subs_reachable(rs, repl_dict, keys_by_name),
            )
            self.tile_sizes[i] = symbolic.subs_reachable(ts, repl_dict, keys_by_name)

    def intersects(self, other: "Range", facts: symbolic.Facts) -> symbolic.Truth:
        """Whether this range and ``other`` overlap under ``facts``."""
        unknown = False
        for i, (rng, orng) in enumerate(zip(self.ranges, other.ranges)):
            if rng[2] != 1 or orng[2] != 1 or self.tile_sizes[i] != 1 or other.tile_sizes[i] != 1:
                # TODO: This function does not consider strides or tiles
                return symbolic.Truth.UNKNOWN

            # Special case: ranges match
            if rng[0] == orng[0] or rng[1] == orng[1]:
                continue

            # Disjoint approximations imply disjoint ranges
            truths = [
                symbolic.ask(symbolic.Relation(symbolic.RelationKind.LE, _approx(low), _approx(high)), facts)
                for low, high in ((rng[0], orng[1]), (orng[0], rng[1]))
            ]
            if symbolic.Truth.FALSE in truths:
                return symbolic.Truth.FALSE
            unknown = unknown or symbolic.Truth.UNKNOWN in truths
        return symbolic.Truth.UNKNOWN if unknown else symbolic.Truth.TRUE

    def contiguous_length(self, strides: Sequence[symbolic.SymbolicType]) -> symbolic.SymbolicType | None:
        """
        The number of elements of this subset if it addresses one uninterrupted run of memory of an array with the
        given strides, otherwise ``None`` (see :func:`contiguous_run_length`; steps are taken into account, tiled
        ranges are never contiguous).

        :param strides: The element strides of the array.
        :return: The number of elements of the run, or ``None`` if the subset is not (provably) contiguous.
        """
        if any((ts == 1) != True for ts in self.tile_sizes):
            return None
        return contiguous_run_length(self.size(), [step * stride for (_, _, step), stride in zip(self.ranges, strides)])

    def is_contiguous_subset(self, array: "dace.data.Array") -> bool:
        """
        Check if this subset addresses one uninterrupted run of memory of the array descriptor provided, in any
        layout (see :meth:`contiguous_length`).

        :param array: The array descriptor to check against.
        :return: True if the subset is (provably) contiguous in the array.
        """
        return self.contiguous_length(array.strides) is not None

    def union(self, other: "Range") -> "Range":
        new_subset_list = list()
        for (b, e, s), (ob, oe, os) in zip(self, other):
            new_b = sp.Min(b, ob).simplify()
            new_e = sp.Max(e, oe).simplify()
            new_subset_list.append((new_b, new_e, s))
            if s != os:
                raise Exception("For Range union strides of the two ranges need to be equal")
        return Range(new_subset_list)


class SubsetUnion(Subset):
    """
    Wrapper subset type that stores multiple Subsets in a list.
    """

    def __init__(self, subset):
        self.subset_list: list[Subset] = []
        if isinstance(subset, SubsetUnion):
            self.subset_list = subset.subset_list
        elif isinstance(subset, list):
            for subset in subset:
                if not subset:
                    break
                if isinstance(subset, Range):
                    self.subset_list.append(subset)
                else:
                    raise NotImplementedError
        elif isinstance(subset, Range):
            self.subset_list = [subset]

    def covers(self, other: Subset, facts: symbolic.Facts) -> bool:
        """
        Returns True if this SubsetUnion covers another subset (using a bounding box).
        If other is another SubsetUnion then self and other will
        only return true if self is other. If other is a different type of subset
        true is returned when one of the subsets in self is equal to other.
        """

        if isinstance(other, SubsetUnion):
            for subset in self.subset_list:
                # check if there is a subset in self that covers every subset in other
                if all(subset.covers(s, facts) for s in other.subset_list):
                    return True
            # return False if that's not the case for any of the subsets in self
            return False
        else:
            return any(s.covers(other, facts) for s in self.subset_list)

    def covers_precise(self, other: Subset, facts: symbolic.Facts) -> bool:
        """
        Returns True if this SubsetUnion covers another
        subset. If other is another SubsetUnion then self and other will
        only return true if self is other. If other is a different type of subset
        true is returned when one of the subsets in self is equal to other
        """

        if isinstance(other, SubsetUnion):
            for subset in self.subset_list:
                # check if there is a subset in self that covers every subset in other
                if all(subset.covers_precise(s, facts) for s in other.subset_list):
                    return True
            # return False if that's not the case for any of the subsets in self
            return False
        else:
            return any(s.covers_precise(other, facts) for s in self.subset_list)

    def __str__(self):
        string = ""
        for subset in self.subset_list:
            if not string == "":
                string += " "
            string += subset.__str__()
        return string

    def dims(self):
        if not self.subset_list:
            return 0
        return next(iter(self.subset_list)).dims()

    def union(self, other: Subset):
        """In place union of self with another Subset"""
        try:
            if isinstance(other, SubsetUnion):
                self.subset_list += other.subset_list
            elif isinstance(other, Range):
                self.subset_list.append(other)
            else:
                raise TypeError
        except TypeError:  # cannot determine truth value of Relational
            return None

    @property
    def symbols(self) -> dict[str, "symbolic.symbol"]:
        result = {}
        for subset in self.subset_list:
            result.update(subset.symbols)
        return result

    def replace(self, repl_dict):
        for subset in self.subset_list:
            subset.replace(repl_dict)

    def num_elements(self):
        # TODO: write something more meaningful here
        min = 0
        for subset in self.subset_list:
            try:
                if subset.num_elements() < min or min == 0:
                    min = subset.num_elements()
            except:
                continue

        return min


def bounding_box_union(subset_a: Subset, subset_b: Subset, facts: symbolic.Facts) -> Range:
    """Bounding-box union of two subsets. Drops ``Min``/``Max`` arguments ``facts`` prove are not the extremum."""
    if subset_a.dims() != subset_b.dims():
        raise ValueError(f"Dimension mismatch between {str(subset_a)} and {str(subset_b)}")

    result = []
    for arb, brb, are, bre in zip(
        subset_a.min_element_approx(),
        subset_b.min_element_approx(),
        subset_a.max_element_approx(),
        subset_b.max_element_approx(),
    ):
        result.append(
            (symbolic.extremum_union(sp.Min, arb, brb, facts), symbolic.extremum_union(sp.Max, are, bre, facts), 1)
        )

    return Range(result)


def union(subset_a: Subset, subset_b: Subset, facts: symbolic.Facts) -> Subset:
    """Compute the union of two Subset objects.
    If the subsets are not of the same type, degenerates to bounding-box
    union.

    :param subset_a: The first subset.
    :param subset_b: The second subset.
    :param facts: The facts that hold where the subsets are accessed.
    :return: A Subset object whose size is at least the union of the two
             inputs, or None if both are None or the union of subset lists failed.
    """
    if subset_a is None:
        return subset_b
    if subset_b is None:
        return subset_a
    if isinstance(subset_a, SubsetUnion) or isinstance(subset_b, SubsetUnion):
        return list_union(subset_a, subset_b)
    if not isinstance(subset_a, Range):
        warnings.warn("Unrecognized Subset type %s in union, degenerating to bounding box" % type(subset_a).__name__)
    return bounding_box_union(subset_a, subset_b, facts)


def list_union(subset_a: Subset, subset_b: Subset) -> Subset:
    """
    Returns the union of two Subset lists.

    :param subset_a: The first subset.
    :param subset_b: The second subset.
    :return: A SubsetUnion object that contains all elements of subset_a and subset_b.
    """
    # TODO(later): Merge subsets in both lists if possible
    try:
        if subset_a is not None and subset_b is None:
            return subset_a
        elif subset_b is not None and subset_a is None:
            return subset_b
        elif subset_a is None and subset_b is None:
            raise TypeError("Both subsets cannot be None")
        elif type(subset_a) != type(subset_b):
            if isinstance(subset_b, SubsetUnion):
                return SubsetUnion(subset_b.subset_list.append(subset_a))
            else:
                return SubsetUnion(subset_a.subset_list.append(subset_b))
        elif isinstance(subset_a, SubsetUnion):
            return SubsetUnion(subset_a.subset_list + subset_b.subset_list)
        else:
            return SubsetUnion([subset_a, subset_b])

    except TypeError:
        return None


def intersects(subset_a: Subset, subset_b: Subset, facts: symbolic.Facts) -> symbolic.Truth:
    """
    Whether two subsets intersect under ``facts``. A missing subset intersects nothing.

    :param subset_a: The first subset.
    :param subset_b: The second subset.
    :param facts: The facts that hold where the subsets are accessed.
    """
    if subset_a is None or subset_b is None:
        return symbolic.Truth.FALSE
    if type(subset_a) is type(subset_b):
        return subset_a.intersects(subset_b, facts)
    return symbolic.Truth.UNKNOWN


def as_range(subset: Subset | None) -> Range:
    """``subset`` as a :class:`~dace.Range`.

    :param subset: A memlet subset.
    :returns: The same object.
    :raises TypeError: If ``subset`` is ``None`` or a ``SubsetUnion``.
    """
    if not isinstance(subset, Range):
        raise TypeError(f"expected a Range subset, got {type(subset).__name__}")
    return subset


def ndrange_exprs(subset: Subset) -> list[tuple[sp.Expr, sp.Expr, sp.Expr]]:
    """``subset.ndrange()`` with every ``(begin, end, step)`` entry narrowed to a sympy ``Expr``."""
    return [
        (symbolic.as_expr(begin), symbolic.as_expr(end), symbolic.as_expr(step))
        for begin, end, step in subset.ndrange()
    ]
