Core Python Language Support
============================

.. note::

   This section is a work in progress.  It may not reflect the capabilities provided in the latest version of DaCe.


This document describes in detail which features of Python are supported by the Data-Centric Python-Frontend.
The comparison is made against the `Python Language Reference <https://docs.python.org/3/reference>`_.

Statements that DaCe cannot compile run in the Python interpreter, through a *callback*, and DaCe warns about them (see
:doc:`daceprograms`). They have the same result as in Python, but they are slower and cannot be optimized. In this
document, such features are marked with "callback". The classic frontend (see :doc:`pipeline`) reports an error for most
of them.

2 Lexical Analysis
------------------

2.1 Line Structure
^^^^^^^^^^^^^^^^^^
The DaCe Python-Frontend uses the Python AST module to parse code.
Therefore, full support of the line structure section is expected.
However, we explicitly test for the following subsections (see :mod:`~tests.python_frontend.line_structure_test`):

- 2.1.3 Comments
- 2.1.5 Explicit Line Joining
- 2.1.6 Implicit Line Joining
- 2.1.7 Blank Lines

2.3 Identifiers and Keywords
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The DaCe Python-Frontend uses exactly the same rules for identifiers as normal Python.
However, for a generated SDFG to compile to a target architecture, the identifiers used
must be valid in the output language (e.g., C/C++). We currently provide no automatic
transformation of identifiers used as variable names. Therefore, it is the responsibility
of the user to ensure that the variable names are compatible.

2.3.1 Keywords:

The following keywords are compiled (for at least a subset of their Python functionality):

- True, False, None
- or, and, not, is, in
- if, elif, else, match, case
- for, while, break, continue
- def, return, lambda, with, pass, del
- import, from, as

The following keywords use callbacks:

- assert, raise (see 7.3 and 7.8 below)
- try, except, finally
- class
- global and nonlocal, if the variable is assigned (see 7.12 and 7.13)
- yield, async, await, in nested functions. A program that contains them itself runs in the Python interpreter

2.3.2 Reserved classes of identifiers:

Reserved class of Python identifiers are not supported. Furthermore, identifiers
starting with double underscore (``__``) are reserved by the SDFG language.

2.4 Literals
^^^^^^^^^^^^

The DaCe Python-Frontend supports in general the same literals as Python.
However, there is currently limited support for strings and char/byte arrays.
Strings that are known at compile time can be concatenated and compared. Other uses of strings are callbacks.

2.5 Operators
^^^^^^^^^^^^^

The DaCe Python-Frontend supports all Python operators.
The operators are compiled for scalar values, DaCe (NumPy-compatible) arrays, and for lists, tuples and strings
that are known at compile time.
The ``:=`` operator (Named Expression) is parsed as an assignment statement.

2.6 Delimiters
^^^^^^^^^^^^^^

The DaCe Python-Frontend supports all Python delimiters. Sets and dictionaries, and lists that change, are callbacks.
A list changes if the program assigns or deletes its items, calls one of its methods (except ``index``, ``count`` and
``copy``), or passes it to a function that may do so. All names of such a list refer to one Python object, as in Python.
This includes lists that are arguments: The caller sees their changes, whereas other lists of numbers become arrays.

DaCe does not support sequences with mixed types. If the elements of an argument are numbers with different types
(``[1, 2.5]``), it becomes an array with their common type in NumPy. If a type hint defines the type of the elements
(``list[int]``, ``tuple[float, ...]``, ``dace.float64[N]``), the argument becomes an array of this type without any
check, so that the behavior is undefined if the elements do not match. All other sequences are Python objects, which
only callbacks can use: those with elements that are not numbers, and tuples of numbers with one type. The same applies
to arguments with a union as their type hint (``int | str``, ``list[int | float]``). Optional numbers and arrays
(``int | None``) have the type of the number or array, and an argument that is None is a compile-time value. Better
support for mixed types is left to a later pull request.

6 Expressions
-------------

6.1 Arithmetic Conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^

The arithmetic conversions for most binary operators are implemented with casting:

- If any of the operands is of complex type, but the other operand is a float, int or bool, then it is cast to the same complex type.
- If any of the operands is of float type, but the other operand is int or bool, the it is cast to the same float type.

Some binary operations are handled differently, as described in the sections below.

6.2 Atoms
^^^^^^^^^

- Identifiers: Supported
- Literals: Supported (see 2.4)
- Parenthesized forms, list displays: Supported
- Set and dictionary displays: Callback, except for tests such as ``x in {1, 2, 3}``
- Comprehensions: Callback, unless they are unrolled at compile time
- Generator expressions: Supported in reductions such as ``sum(A[i] for i in range(3))``, otherwise callback
- Yield expressions: See 7.7

6.3 Primaries
^^^^^^^^^^^^^

- Attribute references: Supported for a subset of the DaCe and NumPy modules
- Subscripts: Supported on DaCe/NumPy arrays, lists, and tuples
- Slicing: Supported on DaCe/NumPy arrays, lists, and tuples. Slices of an object that a callback returns are callbacks as well,
  unless the object has a type annotation
- Calls: Supported for other DaCe programs, Python functions whose source code is available, and a subset of the
  functions and methods from the DaCe and NumPy modules. Other calls are callbacks

Negative indices and slice bounds count from the end of the dimension, as in Python. If the frontend cannot find out
whether an index is negative, the generated code checks it with a conditional expression (``i + N if i < 0 else i``). A
performance warning reports the number of such indices in a program. There are three ways to avoid these checks:

- State that the index is not negative, for example with ``assert i >= 0`` or in the condition of a branch
- Use an unsigned type for the index
- Set the ``frontend.runtime_negative_indices`` configuration entry to ``False`` if the program has no indices that may be
  negative. Indices that are always negative, such as ``A[-1]``, still count from the end

This also applies to indices in the Python code of explicit tasklets, which count from the end of the memlet, but not to
tasklets in other languages. As opposed to Python, an index outside of the array does not raise an ``IndexError``,
but a slice outside of the array does (see :ref:`frontend-differences`).

6.4 Await expression
^^^^^^^^^^^^^^^^^^^^

Nested ``async`` functions run in a callback. As in Python, calling an ``async`` function returns a coroutine, so use
``asyncio.run(function(...))`` to obtain its result. An ``async`` program runs in the Python interpreter.

6.5 The power (**) operator
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Supported. The power of two integers has the type float64, unless the exponent is known to be nonnegative. See
:ref:`frontend-differences`.

6.6 Unary arithmetic and bitwise operations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Supported

6.7 Binary arithmetic operations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Supported. Notable differences compared to the expected Python result:

- The modulo operator follows Python's (floored) semantics; it is emitted as ``PyMod`` (see :ref:`division-modulo`)
- A division of Python numbers by the constant zero raises a ``ZeroDivisionError``. Other divisors are only checked if
  the ``frontend.strict_python`` configuration entry is enabled (see :ref:`frontend-differences`). NumPy scalars
  and arrays have the result of NumPy. There is no check in a ``dace.map``, and sizes of arrays (``1 / (N - 1)``) are
  assumed to be large enough.

6.8 Shifting operations
^^^^^^^^^^^^^^^^^^^^^^^

Only integral types supported.

6.9 Binary bitwise operations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Only integral types supported.

6.10 Comparisons
^^^^^^^^^^^^^^^^

Supported

6.11 Boolean operations
^^^^^^^^^^^^^^^^^^^^^^^

Supported

6.12 Assignment expressions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Experimental support

6.13 Conditional expressions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Supported

6.14 Lambdas
^^^^^^^^^^^^

Lambdas used as the WCR (write-conflict-resolution) argument of
``dace.reduce`` and similar reductions are supported as-is. Lambdas used
as regular callables are inlined at their call site by the preprocessor.
Returning a lambda from a ``@dace.program`` is not supported.

6.15 Expression lists
^^^^^^^^^^^^^^^^^^^^^

Supported only for (supported) method arguments that expect a list/tuple

6.16 Evaluation order
^^^^^^^^^^^^^^^^^^^^^

Supported. Expressions with side effects run exactly once, from left to right. The iterations of a map have no order, so
that ``a[k] += f(i)`` in a map adds to the value that ``a[k]`` has after the call of ``f``.

6.17 Operator precedence
^^^^^^^^^^^^^^^^^^^^^^^^

Evaluated exactly as in Python.

7 Simple Statements
-------------------

7.1 Expression statements
^^^^^^^^^^^^^^^^^^^^^^^^^

Partially supported, as described in the previous section. Python interactive mode is not supported.

7.2 Assignment statements
^^^^^^^^^^^^^^^^^^^^^^^^^

Assignment statements with single or multiple targets are supported, both with
and without parentheses, including starred targets.

7.2.1 Augmented assignment statements:

Supported with the same constraints for targets as in assignment statements.

7.2.2 Annotated assignment statements:

Supported. A DaCe type (``x: dace.float32 = 0``, ``x: dace.float64[20]``) determines the type of the underlying data
container, and the values that are assigned to the name are converted to it. Python ignores other annotations, such as
``x: int = 0``, and so do programs: the type of the name is the type of its value. This includes the results of
callbacks, whose type is defined by a DaCe type (``x: dace.float64 = f(a)``) or the return type hint of the function. If
such a result does not fit the type, the program raises a ``TypeError``.

Note that annotated assignments to *compile-time constants* in the closure are
rejected by ``DisallowedAssignmentChecker`` during preprocessing.

7.3 The assert statement
^^^^^^^^^^^^^^^^^^^^^^^^

If the condition is known at compile time, the ``assert`` is removed, or the DaCe program fails to compile with an
``AssertionError``. Otherwise, the condition is compiled and the program raises the error (see 7.8).

An assertion also states what is known about sizes and indices. After ``assert N > 7``, for example, ``A[N - 2]`` does
not need a check for negative indices (see 6.3).

7.4 The pass statement
^^^^^^^^^^^^^^^^^^^^^^

Supported

7.5 The del statement
^^^^^^^^^^^^^^^^^^^^^

Supported for names

7.6 The return statement
^^^^^^^^^^^^^^^^^^^^^^^^

Supported. Arrays and numbers with the same type and shape on every path are returned without a callback. Any other
value, including None on some paths, is returned as a Python object, which needs a callback.

If the function has a return type hint, such as ``-> dace.float64[20]`` or ``-> float``, a ``return`` statement whose value
has another shape or type is an error, also in functions that other programs call. Integers are converted to
floating-point numbers, but not the other way around. If the shape or type is only known while the program runs, a
callback checks the value and raises a ``TypeError``. Reaching the end of the function without a ``return`` statement is
an error as well.

7.7 The yield statement
^^^^^^^^^^^^^^^^^^^^^^^

Loops over simple generator functions are compiled. Other generators, including nested functions, run in callbacks. A
program that is a generator itself runs in the Python interpreter.

7.8 The raise statement
^^^^^^^^^^^^^^^^^^^^^^^

Supported. The program ends at this point, and the caller receives the exception. In a map, the iteration ends at this
point and no other iterations start, but iterations that run at the same time in other threads are completed. The same
applies to exceptions in Python functions that the program calls. Arrays contain everything that the program wrote before
the exception.

Raising an exception does not need a callback. The program stores the numbers, array elements, and sizes of arrays that
the exception contains, and Python creates the exception after the program returned. The exception can have any class, and
messages can use formatted strings and built-in functions. If an exception contains other values, such as an entire
array, a callback raises it. Programs that are called from other languages report the first exception with
``__dace_get_exception`` (see ``dace/runtime/include/dace/exception.h``).

7.9 The break statement
^^^^^^^^^^^^^^^^^^^^^^^

Supported for for/while loops, as long as the break statement is in the same
SDFG-level as the for/while statement.

7.10 The continue statement
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Supported for for/while loops, as long as the continue statement is in the same
SDFG-level as the for/while statement.

7.11 The import statement
^^^^^^^^^^^^^^^^^^^^^^^^^

Supported. An import at the top level of the function, whose names are not defined elsewhere in the function, runs when
the program is compiled. All others, such as those in a branch, are callbacks, as are the uses of the names that they define

7.12 The global statement
^^^^^^^^^^^^^^^^^^^^^^^^^

Supported. Assignments run in callbacks, which change the variable of the module. Afterwards, the program reads the
variable in callbacks as well, unless a type hint declares it as a number.

7.13 The nonlocal statement
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Supported. If a nested function assigns a variable of the program, all uses of the variable run in callbacks.

8 Compound Statements
---------------------

8.1 The if statement
^^^^^^^^^^^^^^^^^^^^

Supported. Note that if the type of some variable depends on the branch taken,
then the variable will always have the type of the first branch. E.g., in the
following code, variable b will be of type dace.int always, even if
``a[0] == np.float32(np.pi)``, unless it is explicitly declared as such:

.. code-block:: python

    @dace.program
    def single_target(a: dace.float32[1]):
        if (a[0] < 0):
            b = 0
        elif (a[0] < 1):
            b = 1
        else:
            b = a
        return b


8.2 The while statement
^^^^^^^^^^^^^^^^^^^^^^^

Supported

8.3 The for statement
^^^^^^^^^^^^^^^^^^^^^

Supported with ``range``, ``parrange`` (unless the program defines another function with this name), ``dace.map``, arrays, lists, tuples, generator functions, and combinations of them
with ``enumerate``, ``zip`` and ``reversed``. Loops over other Python objects are callbacks.

8.4 The try statement
^^^^^^^^^^^^^^^^^^^^^

Callback

8.5 The with statement
^^^^^^^^^^^^^^^^^^^^^^

``with dace.tasklet`` is the canonical form for explicit-dataflow tasklets
(see :ref:`explicit-dataflow-mode`). General ``with`` statements are supported through
the preprocessing-time :class:`~dace.frontend.python.preprocessing.ContextManagerInliner`,
which inlines the ``__enter__`` / ``__exit__`` calls of the context manager
at the appropriate program points. A context manager that the statement creates
(``with Timer(3.0):``) is created and entered by a callback whenever the program reaches the statement. ``with`` blocks
that depend on raised exceptions for control flow are not supported.

8.6 Function definitions
^^^^^^^^^^^^^^^^^^^^^^^^

The top-level callable must be decorated with ``@dace.program`` (or
``@dace.method`` when defined inside a class - see 8.7). Function arguments
must be type-annotated.

Calls from one ``@dace.program`` to another are supported and lower to
nested SDFGs. *Defining* a ``@dace.program`` inside the body of another
``@dace.program`` is not supported; nested ``def`` blocks without the
decorator are inlined by the Python preprocessor when called.

Lambdas defined as part of a reduction (``dace.reduce``) or other library
nodes that take a WCR are accepted as-is; other lambdas are inlined at their
call site by the preprocessor (see 6.14).

8.7 Class definitions
^^^^^^^^^^^^^^^^^^^^^

``class`` blocks inside a ``@dace.program`` are callbacks.
Methods of regular Python classes can however be turned into DaCe programs
by decorating them with ``@dace.method``: the preprocessor binds ``self`` as
part of the program's closure so that attribute accesses on ``self`` resolve
to data containers, scalars, or constants of the enclosing instance.

8.8 Coroutines
^^^^^^^^^^^^^^

Unsupported
