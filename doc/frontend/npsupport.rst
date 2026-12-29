NumPy Support
=============

.. note::

   This section is a work in progress.  It does not reflect the capabilities provided in the latest version of DaCe.


The Data-Centric Python-Frontend currently supports a limited subset of NumPy:

- Python unary and binary operations among NumPy arrays, constants, and symbols. Binary operations mainly work between arrays that have the same shape. Operations between arrays of size 1 and arrays of any size are also supported.
- Array creation routines ``ndarray``, ``eye``, ``linspace``, ``indices``, and ``mgrid[0:n, 0:m]`` with integer bounds
- Array manipulation routines ``transpose``, ``broadcast_to``, ``reshape``, ``repeat``, ``triu``, ``tril``. Assigning to the
  ``shape`` attribute of an array is possible if no other name refers to the array.
- Math routines ``eye``, ``exp``, ``sin``, ``cos``, ``sqrt``, ``log``, ``conj``, ``real``, ``imag`` (only the input positional argument supported)
- Products ``outer``, ``dot``, ``matmul``, ``einsum``
- Reduction routines ``sum``, ``mean``, ``var``, ``std``, ``amax``, ``amin``, ``any``, ``all`` (input positional, ``axis``, and ``keepdims`` keyword arguments supported), ``argmax``, ``argmin`` (input positional and ``axis`` keyword arguments supported)
- Type conversion routines, e.g., ``int32``, ``complex64``, etc.
- All built-in universal functions (ufunc):

  - Ufunc call with optional ``out``, ``where``, and ``dtype`` keyword arguments. Standard NumPy broadcasting rules are applied.
  - Ufunc ``reduce`` method with optional ``out``, ``keepdims``, ``axis``, and ``initial`` keyword arguments.
  - Ufunc ``accumulate`` method with optional ``out``, ``axis`` keyword arguments.
  - Ufunc ``outer`` method with optional ``out``, ``where``, and ``dtype`` keyword arguments.


.. _npsupport_types:

Types of Results
----------------

The types of results are the ones that **NumPy 2** defines (see `NEP 50 <https://numpy.org/neps/nep-0050-scalar-promotion.html>`_),
regardless of the installed version of NumPy. This applies to both Python frontends.

.. warning::

   Previous versions of DaCe used other types for several operations. A program that relies on them, for example by
   assigning a result to an array of a certain type or by reading a returned array in another language, may need an
   explicit conversion, such as ``result.astype(np.float64)``.

The following operations have changed:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Operation
     - Type before
     - Type now
   * - ``a * 2``, ``a // 2``, where ``a`` contains 32-bit integers
     - ``int64``
     - ``int32``
   * - ``a // 2``, where ``a`` contains ``float32`` values
     - ``float64``
     - ``float32``
   * - ``a * b`` of signed and unsigned integers
     - unsigned type of the larger size
     - signed type that contains both, e.g., ``int64`` for ``int32`` and ``uint32``
   * - ``a ** b`` of integers
     - ``float64``
     - type of the integers
   * - ``-a`` of unsigned integers
     - signed type of the same size
     - type of ``a``
   * - ``sum``, ``prod``, ``add.reduce``, ``add.accumulate`` and similar functions of integers with fewer than 64 bits,
       or Boolean values
     - type of the values
     - ``int64``, or ``uint64`` for unsigned integers
   * - ``any``, ``all``
     - type of the values
     - ``bool``
   * - ``argmax``, ``argmin``
     - ``int32``
     - ``int64``. Use ``np.argmax(a, result_type=dace.int32)`` for a smaller type.
   * - Functions such as ``exp`` and ``arctan2`` of 8-bit and 16-bit integers
     - ``float64``
     - ``float16`` and ``float32``, respectively

A Python number adopts the type of the other operand: if ``a`` contains ``float32`` values, so does ``a * 0.5``. In the
new Python frontend, the same applies to operators with variables that only refer to Python numbers, such as
``factor = 0.5; a * factor``, the variable of a loop, or ``a.shape[0]``. An argument without a type hint, or with the
hint ``int`` or ``float``, is a Python number if the program is called with one. Other arguments have the type of their
annotation or of the NumPy scalar that is passed.

In the classic frontend, there are two differences to NumPy, for which the new Python frontend raises the errors of NumPy:

- An integer literal that does not fit the type of the other operand, e.g., ``a + 300`` for 8-bit integers, is a 64-bit
  integer.
- A negative power of an integer is a ``float64`` value if the exponent is a literal, e.g., ``a ** -1``. The classic
  frontend does not check whether the exponent is negative if it is only known when the program runs, in which case the
  result is undefined.
