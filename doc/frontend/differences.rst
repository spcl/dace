.. _frontend-differences:

Differences between the Python Frontends
========================================

DaCe programs have the results that Python and NumPy give them. The default Python frontend follows this rule, apart
from the exception for return type hints below. The classic frontend, which is used if the :ref:`configuration entry
<config>` ``frontend.use_nextgen`` is ``False``, does not in the cases on this page. If the results of a program change
when you move from the classic frontend to the default one, look for the reason here.

Each of the other cases is a program in ``tests/python_frontend/nextgen/classic_differences_test.py``. Run this file to print
what both frontends do with the programs.


Return type hints of functions that run in Python
-------------------------------------------------

Python ignores type hints. If a program calls a function that runs in the interpreter, the default frontend uses the
return type hint of the function to compile the code that uses the result, and checks the value:

.. code-block:: python

    def halve(x) -> int:  # Runs in Python
        return x / 2

    @dace.program
    def program(a: dace.float64):
        return halve(a) + 1

For ``a = 5``, Python returns 3.5. The program raises a ``TypeError``, because 2.5 is not an integer. An integer is
converted for the hint ``float``, but all other values must have the type in the hint. To avoid the error, correct the
hint or remove it. Type hints of local variables (``x: int = halve(a)``) do not have an effect on the result of the call.


Programs with other results
---------------------------

The classic frontend compiles the following programs without an error or a warning, but the results are wrong.

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * - Program
     - Python and default frontend
     - Classic frontend
   * - ``total = 0``, followed by ``total = total + a[i] / 4``
     - ``total`` becomes a floating-point number
     - ``total`` remains an integer, and the fraction is lost
   * - A variable or return value has another type in each branch
     - The type contains both values
     - The first type is used
   * - ``return i`` after ``for i in range(4)``
     - 3, the last value of the loop
     - 4, the first value that ends the loop. After an empty loop, the variable has changed as well.
   * - ``i = i + 2`` in ``for i in range(3)``
     - The next iteration continues with the next value of the range
     - The loop skips iterations
   * - ``n = 1`` in ``for i in range(n)``
     - The range does not change
     - The loop ends early
   * - ``range(3, -1, step)``, where the sign of ``step`` is not known
     - The loop runs in both directions
     - The loop is empty if ``step`` is negative
   * - ``b[i]``, where ``i`` is negative when the program runs
     - The index is relative to the end of the array
     - Reads or writes memory outside of the array
   * - ``t = m.T``, followed by a write to ``t`` or ``m``
     - Both change, because ``t`` is a view
     - Only one of them changes
   * - ``x = a + 1``, ``y = x[0:5]``, ``x = a * 2``
     - ``y`` keeps its values
     - ``y`` changes
   * - ``b = f(a)``, where ``f`` returns its argument, followed by a write to ``b``
     - Both change, because they are the same array
     - ``a`` keeps its values
   * - ``a = a + 1`` for an argument ``a``
     - ``a`` is a new array, and the argument keeps its values
     - The argument changes
   * - ``x = x + 1`` in a function that is called with the number ``x``
     - The variable of the caller keeps its value
     - The variable of the caller changes
   * - ``n[0] or 5``, ``n[0] and n[2]``
     - One of the operands
     - ``True`` or ``False``
   * - ``max(x, y)`` and ``min(x, y)``, where ``y`` is NaN
     - ``x``
     - NaN
   * - ``a == 0.7``, where ``a`` is an array of 32-bit floating-point numbers
     - Compares with the 32-bit number, as in NumPy
     - Compares with the 64-bit number, which is never equal
   * - ``np.invert(a > 2)``
     - The logical negation
     - The bitwise negation of 0 and 1, which is always true
   * - ``indices += 0.5`` for an array of integers
     - An error, as in NumPy
     - The fractions are lost
   * - ``a[indices] = b``, where ``indices`` contains an index twice
     - The last value remains
     - Any one of the values remains
   * - ``parts = np.split(a, 2)``, followed by a write to ``parts[0]``
     - ``a`` changes, because the parts are views
     - ``a`` keeps its values
   * - ``match`` statements
     - Run the case that matches
     - The result is the same for every value
   * - ``assert`` statements
     - Raise an error
     - Are ignored
   * - ``self.update()``, followed by a read of an attribute or global variable that ``update`` assigns
     - The new value
     - The value from before the program ran
   * - An exception in a Python function that the program calls
     - Ends the program with this exception
     - Is printed, and the program continues


Updates in maps
---------------

In the classic frontend, only augmented assignments (``a[0] += b[i]``) are atomic in a map. Other forms of the same
update, such as ``a[0] = a[0] + b[i]``, ``a[0] = max(a[0], b[i])``, or ``if b[i] > a[0]: a[0] = b[i]``, compile without a
warning, but lose updates if several iterations run at the same time. The default frontend makes them atomic. If this
is not possible, it runs the map sequentially and warns about it (see :ref:`updates-in-maps`). The programs are in
``tests/python_frontend/nextgen/accumulation_wcr_test.py``.


Programs that only the default frontend supports
------------------------------------------------

The classic frontend reports an error for the following features:

- Chained comparisons: ``0 < a[0] < a[1]``
- Comparisons of strings: ``mode == "add"``
- Generator expressions: ``sum(a[i] for i in range(4))``
- Formatted strings that contain values of the program: ``f"{a[0]:.2f}"``
- Slices with a negative step: ``a[::-1]``, ``m[:, 2:0:-1]``
- Tuples and ``slice`` objects as indices: ``position = (1, 2); m[position]``
- Index arrays with new dimensions: ``m[rows[:, None], columns]``
- Loops that use their own variable in the range: ``for i in range(i, i + 3)``
- Updates of an array with a part of itself: ``m -= m[0]``, ``a[:] = a[::-1]``
- ``np.dot`` of a matrix and a vector
- Writes of arrays to the elements that a mask selects: ``a[mask] = a[mask] ** 2``
- Variables with a different shape in each iteration of a loop: ``a = a[1:]``
- Assignments to the shape of an array: ``a.shape = (4, 3)``
- Python objects as arguments without a type hint, which callbacks can use
- Assignments to global and nonlocal variables, and to attributes of objects: ``self.count += 1``
- Nested generators and ``async`` functions, and calls with double-starred arguments: ``f(**options)``
- Programs that call themselves

If the default frontend cannot compile a statement, the Python interpreter runs it (see :doc:`daceprograms`). If it cannot
compile the program at all, the interpreter runs the entire program, with a warning.

A call to an ``async`` function returns a coroutine, as in Python. The classic frontend runs it until it ends.


What still differs from Python
------------------------------

- A result that is a number is returned as an array with one element. If a program does not return the same type and
  shape on every path, for example because one path returns None or the size is only known while the program runs
  (``return b[b > 0]``), it returns a Python object, which needs a callback. A number is then not an array. In a
  tuple, this applies to each element separately.
- Callbacks receive NumPy scalars where Python has them, such as elements of arrays. They receive Python numbers if the
  frontend does not know the type: for arguments of the program, results of other DaCe programs, and variables that had
  both kinds of values (``s = 0.0``, and ``s += a[i]`` in a loop).
- If the program has a type hint for its return value, every value must fit it. Numbers are only converted if they keep
  their value, except for the precision of floating-point numbers. Otherwise, there is a ``DaceUsageError`` when the
  program is parsed, or a ``TypeError`` when it runs. Python ignores such hints.
- Functions that a program calls may keep the arrays that they receive. DaCe assumes this if it does not know better, which
  can move entire loops to Python (see :ref:`kept-arrays`).
- Arrays in a returned Python object are copies if they use memory of the program. Arrays in the attributes of an object
  are not copied, so that they must not be used after the program returned.
- Indices in tasklets that are written in C++ are not changed: ``v[-1]`` is the element before the memory that ``v``
  points to. In Python tasklets, negative indices have the same meaning as elsewhere.
- Functions that a program calls can assign new numbers to attributes and global variables, but if they replace an array or
  another object that the program uses afterwards, there is an error (see :ref:`rebound-values`).
- Integers have a fixed size, so that large values overflow as they do in NumPy.
- An operation on an element of an integer array and a constant that does not fit into its type raises an
  ``OverflowError``, as in NumPy: ``a[0] + 200`` if ``a`` has the type ``int8``. A Python integer that is not a constant
  (``a[0] + n``) wraps around, unless ``frontend.strict_python`` is enabled. In contrast to NumPy, the assignment
  ``a[0] = 200`` wraps around, and an argument that is a NumPy scalar can behave like a Python number.
- Parallel sums of floating-point numbers can differ from the Python loop in the last bits, because the threads add the
  numbers in another order. Updates with ``-=`` and ``/=`` in parallel maps are reductions as well.
- ``argmin`` and ``argmax`` return ``int64``, as in NumPy. If you call the SDFG of such a program with an array for the
  result, the array must have this type: DaCe does not convert it, and writes beyond the end of a smaller type.
- Slices of ``a.flat`` are copies, as in NumPy: assigning to elements of ``b = a.flat[1:3]`` does not change ``a``.
- A tuple of numbers with different types becomes an array if it is an argument without a type hint (``(1, 2.5)``), but
  ``(1, 2)`` is a Python object. A later pull request on mixed types will unify this.
- The type of ``a ** b`` cannot depend on the value of ``b``. The power of two integers is a floating-point number, unless
  the frontend can prove that ``b`` is not negative: a literal, ``abs(n)``, a value with an unsigned type, the size of an
  array, the variable of a loop with a known range, a symbol with this assumption, or a value after ``assert b >= 0``. In
  Python, ``2 ** b`` is an integer for ``b = 3``. NumPy keeps the type of integer arrays and raises an error for negative
  exponents. This rule applies to both Python frontends. The default frontend warns about symbols without assumptions. Use
  ``dace.symbol("b", nonnegative=True)`` or ``positive=True`` to compute integers.
- Sizes, indices, and the bounds of slices and ranges must be integers. ``np.zeros(2 ** n)`` is a ``DaceUsageError`` if the
  sign of ``n`` is not known. Convert the value (``np.zeros(int(2 ** n))``, or ``dace.int64`` and ``np.int64``), or assign it
  to a variable with a type (``m: dace.int64 = 2 ** n``). ``np.zeros(N / 2)`` is an error as in Python; use ``N // 2``. The subsets of
  memlets in tasklets (``a << A[i / 2]``) and the ranges of ``@dace.map`` functions (``i: _[0:N / 2]``) are not Python code,
  so that they can contain divisions of symbols. For the same reason, ``a **= n`` is an error for an array of
  integers.
- An index that is outside of an array when the program runs does not raise an ``IndexError``.
- The bounds of slices must be in the array. Python shortens ``a[n:m]`` if ``m`` is larger than the size of ``a``, and
  ``a[-3:]`` if ``a`` has two elements. In DaCe programs, this is an error: a ``DaceUsageError`` if the frontend can prove
  it, such as for ``a[:20]`` of ten elements or ``a[:N + 1]`` of ``N`` elements. Other slices outside of the array access
  other memory when the program runs. For example, a loop over blocks (``for i in range(0, n, k): a[i:i + k] = 0``) writes
  after the end of the array if the last block is not complete. Use ``a[i:min(i + k, n)]`` in this case. Slices without
  elements, and negative bounds that count from the end, have the same meaning as in Python.

  To find such errors, set the ``frontend.strict_python`` configuration entry to ``True``. The program then checks
  the bounds each time before it uses a slice, unless they are known to be in the array, and raises an ``IndexError``. The
  checks cost time, and a loop that contains one is not converted to a map. To avoid a check, state the range
  (``assert 0 <= n`` and ``assert n <= a.shape[0]``).
- A division of Python numbers by zero (``/``, ``//`` and ``%``) does not raise a ``ZeroDivisionError``, unless the divisor
  is the constant zero: a floating-point division gives infinity or NaN, as for NumPy scalars and arrays, and the result of
  an integer division is undefined. With ``frontend.strict_python``, the program checks each divisor that is not known to
  be nonzero, and raises the exception. As for slices, a loop that contains such a check is not converted to a map.
- An update through an index array counts every occurrence of an index: ``a[indices] += 1`` adds 2 to an element that
  ``indices`` contains twice, as ``np.add.at(a, indices, 1)`` does. NumPy adds 1, because it computes all results before
  it writes them, so that only the last one remains. This rule applies to ``+=``, ``-=``, ``*=``, ``/=``, ``&=``, ``|=``
  and ``^=``, and to the same statements written out (``a[indices] = a[indices] + 1``). The right side is computed
  before the first update. The classic frontend follows the same rule. Other operators, such as ``//=`` and ``**=``,
  change each element once, as in NumPy.
- ``np.add.at(a, indices, b)`` and the same method of ``multiply``, ``minimum``, ``maximum``, ``bitwise_and``,
  ``bitwise_or``, ``bitwise_xor``, ``logical_and`` and ``logical_or`` update the array in any order, which can change
  rounding errors.
- Two arrays with different symbolic sizes can be broadcast if one of the sizes is 1 when the program runs. If the sizes do
  not fit, the program accesses memory outside of the smaller array, as for slices. With ``frontend.strict_python``,
  there is a ``ValueError``, also for an array without elements and one with a single element. The same applies to the
  number of values that is assigned through a mask (``a[mask] = b``), and to the number of elements of an array with a
  symbolic size that is unpacked (``x, y = b``). Sizes that do not fit and are known when the program is compiled are
  always errors.
- ``not a`` and ``a and b`` of arrays are computed for each element.
- ``np.maximum(x, y)`` and ``np.minimum(x, y)`` return ``y`` if one of the values is NaN, which avoids another
  comparison for each element. In NumPy, they return NaN. Updates of a minimum or maximum in a map ignore NaN.
- :ref:`npsupport_types` lists the differences in the types of results.
