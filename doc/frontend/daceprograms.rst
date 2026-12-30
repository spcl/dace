Writing DaCe Programs in Python
===============================

The entry point to DaCe is ``dace.program`` (aliases ``dace``, ``dace.function``). It is a function that wraps around
an existing Python function or method for parsing.

We support a large subset of the Python language, geared towards scientific computing and high-performance applications.
This includes standard Python code (loops, functions, context managers, etc.), but also native support for NumPy arrays
and (most) functions.

.. note::
    For more examples, see the `Getting Started <https://nbviewer.org/github/spcl/dace/blob/main/tutorials/getting_started.ipynb>`_
    Jupyter Notebook tutorial.

Usage
-----

You can use :func:`~dace.frontend.python.interface.program` either as a decorator or a wrapper:

.. code-block:: python

    import dace

    @dace.program
    def myfunction(a, b):
        return a + b

    def other_function(c, d):
        return c * d + myfunction(c, d)

    dfunc = dace.program(other_function)

    # Calling ``myfunction`` or ``dfunc`` will trigger DaCe compilation


The Python frontend will then try to parse the entire function, including internal function calls, so you only need to
annotate the top-level function. The SDFG contains a function call region for each internal call, which simplification
inlines. Set the :ref:`configuration entry <config>` ``frontend.function_call_regions`` to ``False`` to create nested
SDFGs instead. What it can parse is converted to our :ref:`data-centric intermediate representation <sdfg>`,
and what it cannot parse will be encapsulated (best-effort) as callbacks to the Python interpreter. Callbacks are useful
because they allow programs to use the full power of the Python ecosystem. For example, if you wish to read a file,
compute something expensive and plot the result during computation, you can!

.. code-block:: python

    import dace
    import seaborn as sns  # For plotting
    import matplotlib.pyplot as plt

    @dace.program
    def expensive_computation(inputs: dace.float64[N, M, K]):
        ...
        for i in range(iterations):
            ...
            sns.histplot(intermediate_result)
            plt.show()
            ...
        ...


A warning is issued for any such unintended callback, just in case you wanted to compile that function too. It contains
the code that runs in Python, the reason, and what you can do to compile it. The following
:ref:`configuration entries <config>` control callbacks:

* ``frontend.force_callbacks``: A list of functions that run in Python even though DaCe can compile them, for example
  ``numpy.linalg.inv,numpy.fft.*``. The entry ``undecorated`` selects all functions that DaCe would otherwise parse
  automatically. This is useful to find out which function causes a problem.
* ``frontend.typed_callbacks_only``: Raises an error if the return type of a callback is not known.
* ``frontend.dont_fuse_callbacks``: Keeps every callback separate from the surrounding computations.
* ``frontend.conservative_callbacks``: Assumes that every callback may read and write all arguments and global arrays,
  and all arrays that any callback received or returned (enabled by default). If it is disabled, a callback only accesses
  the arrays that it uses, which allows more optimizations. Only disable this if your functions do not keep references to
  arrays, and if you do not use the arrays after an exception.
* ``frontend.callbacks_may_keep_arrays``: Assumes that functions keep references to the arrays that they receive (enabled
  by default), see :ref:`kept-arrays`.

A function that neither modifies nor keeps its arguments can be marked with ``@dace.readonly``, which allows more
optimizations around the callback. Without this decorator, this is only known of built-in functions, functions of
``math``, and most functions of NumPy.

If a function raises an exception, the program ends at this point.

The return type hint of the function (``-> float``) or an annotation with a DaCe type (``x: dace.float64 = f()``) defines
the type of a result, so that computations with it are compiled. If the value does not fit, the program raises a
``TypeError``. Annotations of variables with other types, such as ``int``, are ignored as in Python.

.. _kept-arrays:

Arrays that Python keeps
^^^^^^^^^^^^^^^^^^^^^^^^

The arrays that a function in a callback receives share the memory of the program. The function can keep them, for example
in a global list, and use them later. DaCe assumes this of every function about which it knows nothing, so that kept
arrays have the same contents as in Python:

- The program frees a local array only when no Python object uses it anymore (except on GPUs).
- A new value of the same variable uses other memory, and changes of the array in place are always computed, even if the
  program does not use them.
- **A loop that creates the array again in each iteration runs entirely in the Python interpreter**, because the compiled
  loop would use the same memory every time.

This can be slow, so each of these cases causes a ``KeptArrayWarning`` (in ``dace.frontend.python.common``), which names
the function, the array, and the consequences:

.. code-block:: python

    @dace.program
    def simulate(x: dace.float64[20], steps: dace.int64):
        for i in range(steps):
            y = x * i
            log(y)  # The function may keep ``y``, so the loop runs in Python

If the function neither modifies nor keeps its arguments, there are three ways to declare this, in this order of
preference:

1. Place the decorator ``@dace.readonly`` on the function.
2. If you cannot change the function, declare it where the program calls it: ``dace.readonly(log)(y)``. This only applies
   to this call. ``log = dace.readonly(library.log)`` outside of the program applies to all calls, and supports built-in
   functions as well.
3. Set the configuration entry ``frontend.callbacks_may_keep_arrays`` to ``False``, which applies to all functions.

DaCe does not check these declarations. If a function does keep an array, its contents may change later. Arrays that the
program itself stores in Python lists or other objects are not affected by them.

.. _no-callbacks:

Programs without callbacks
^^^^^^^^^^^^^^^^^^^^^^^^^^

To ensure that a program never uses the Python interpreter, create it with ``no_callbacks=True``. Everything that would
become a callback then raises a ``CallbackNotAllowedError`` during parsing, which lists the code and the reasons:

.. code-block:: python

    @dace.program(no_callbacks=True)
    def compiled_only(a: dace.float64[20]):
        a += 1
        print(a)  # Error: needs a callback

This also applies to the functions that the program calls, and to calls of the program from other programs that allow
callbacks. ``@dace.method`` supports the same argument. ``raise`` and ``assert`` statements are allowed, as they do not
need a callback unless the exception contains an entire array or a Python object. Functions that the program declares explicitly, as symbols with
the type :class:`~dace.dtypes.callback`, are still allowed.

If you are using classes, methods need to use the ``@dace.method`` decorator (due to how Python function binding works).
Fields and globals work directly in the Python frontend:

.. code-block:: python

    import numpy as np

    class MyClass:
        def __init__(self, x, y):
            self.x = x
            self.y = y

        @dace.method
        def method(self, z):
            return self.x * (self.y + z)

    a = np.random.rand(20)
    b = np.random.rand(20)
    obj = MyClass(2, a)
    c = obj.method(b)
    assert np.allclose(c, 2 * (a + b))

Parallelization Hints
---------------------

To ease performance programming and give users control over parallelism, we extend Python with additional iterators and
functions. Note that outside of a ``@dace.program``, these constructs will run sequentially with the Python interpreter
and can be directly debugged.

The first generator is the multidimensional :class:`~dace.frontend.python.interface.map` construct (see the
:ref:`IR <sdfg-map>` for a definition), which enables parallel iteration over arbitrary ranges::

    for i, j in dace.map[0:N, 0:M]:
        a[i, j] = b[j, i]


Another form of iteration is the dynamic producer/consumer construct :class:`~dace.frontend.python.interface.consume`:

.. code-block:: python

    for value, pe in dace.consume(S, 4):  # 4-threaded consumption of stream ``S``; ``pe`` is the thread
        print(value)


.. _jit_aot:

Ahead-Of-Time vs. Just-In-Time Compilation
------------------------------------------

As DaCe is designed to work with large-scale applications, or programs that take a long time to build (for example, FPGA),
we support two modes of operation: compiling Python code once (Ahead-Of-Time, or AOT), and compiling it every time it is
called with a new set of argument types (Just-In-Time, or JIT).

In general, AOT compilation is always preferable over JIT: the types are clear, there are no unexpected slowdowns due
to compilation, and the compiled library can be used outside of Python (for example, linked against a C or FORTRAN executable).
Since Python is a dynamically-typed language, to support AOT compilation we need to provide **type hints** on the function's
arguments.

As opposed to other frameworks, we can use AOT compilation *even if the sizes of the arrays are not known in advance*.
SDFGs are parametric, so you can use symbols to avoid recompilation for every size. DaCe has a powerful symbolic
engine (powered by `SymPy <https://www.sympy.org>`_) that can perform checks and analysis natively. For example,
it can raise issues if the wrong sizes are used in an operation:

.. code-block:: python

    @dace.program
    def func(A: dace.float64[N, K], B: dace.float64[M, K]):
        C = A @ B    # NOT OK - will raise "DaceSyntaxError: Matrix dimension mismatch K != M"
        C = A @ B.T  # OK
        ...


The type hint objects we use are called :ref:`Data Descriptors <descriptors>`, and they provide all the information
necessary to allocate and track the memory of a data container. You can create scalars by using typeclasses, for example
``dace.float32``, and use the shorthand ``typeclass[dimensions...]``, as
can be seen in the above example, for multidimensional arrays. As type hints are flexible, you can also construct them
in advance and use them:

.. code-block:: python

    from typing import Optional

    Aliased = dace.data.Array(dace.float64, [20, N], may_alias=True)
    # ...
    @dace
    def func(x: Aliased, y: Optional[Aliased] = None):
        ...


Only if all types are provided, programs can be compiled and/or transformed as an SDFG. Otherwise, example (or the actual)
inputs have to be provided in order for parsing to work:

.. code-block:: python

    import dace
    import numpy as np

    @dace.program
    def annotated(a: dace.float64[20, 10], b: dace.int32):
        ...

    sdfg = annotated.to_sdfg()  # OK

    @dace.program
    def partially_annotated(a, b: dace.int32):
        ...

    sdfg = partially_annotated.to_sdfg()  # NOT OK - SyntaxError exception "missing argument: 'a'"

    sample_input = np.random.rand(20, 10)
    sdfg = partially_annotated.to_sdfg(sample_input)  # OK

Annotating Storage and Schedule
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

It is also possible to annotate the storage location of an array or where a map will run directly using the ``@`` operator:

.. code-block:: python

    from dace.dtypes import StorageType, ScheduleType
    import cupy

    @dace
    def runs_on_gpu(a: dace.float64[20] @ StorageType.GPU_Global,
                    b: dace.float64[20] @ StorageType.GPU_Global):
        # This map will become a GPU kernel
        for i in dace.map[0:20] @ ScheduleType.GPU_Device:
            b[i] = a[i] + 1.0

    gpu_a = cupy.random.rand(20)
    gpu_b = cupy.random.rand(20)
    runs_on_gpu(gpu_a, gpu_b)


Symbols
~~~~~~~

Symbols are useful for many parametric analyses, for example, when creating size-independent programs as mentioned above.
Internally, DaCe uses symbolic expressions for sizes, ranges, data movement subsets, and more.

Defining a :class:`~dace.symbolic.symbol` in the Python frontend is straightforward:

.. code-block:: python

    # Declare N as positive so symbolic analysis can simplify bounds better
    N = dace.symbol('N', positive=True)


Symbols can then be used anywhere in DaCe programs:

.. code-block:: python

    @dace.program
    def func(x: dace.float32[N + 1, 2 * N]):
        x[:] = N
        return x[:N, N:]  # Return type will be inferred as dace.float32[N, N]


Symbol values can only be modified when a program is called, or upon an SDFG state transition. In the Python frontend,
the symbolic sizes of an array do not have to be specified --- the symbolic engine solves a system of equations to determine
that on its own. Calling ``func`` above with a 13x24 array would infer ``N = 12`` automatically. Symbols that do not
have hints have to be given explicitly, as keyword arguments. For example:

.. code-block:: python

    T = dace.symbol('T', positive=True)

    @dace.program
    def func2(x: dace.float64[20]):
        for i in range(T):
            x += i

    # Even though T is not an explicit parameter, it is implicitly required by DaCe
    func2(x, T=2)


Typeclasses
~~~~~~~~~~~

.. _typeclasses:

The typeclasses that can be used as element types for data containers are versatile, and can be used for performance
and compatibility with other codes:

    * Base types such as :pycode:`dace.uint8` (see :class:`~dace.dtypes.typeclass` for a full list)
    * Native :class:`~dace.dtypes.vector` types (vectors of vectors also supported)

        * Example: :pycode:`dace.vector(dtype, vector_length)`

    * Compound :class:`~dace.dtypes.struct` types

        * Example: :pycode:`dace.struct(x=dace.float64, y=dace.float64, mass=dace.float16)`

    * Callbacks to native code via :class:`~dace.dtypes.callback`

        * Example: :pycode:`dace.callback(return_type, *arg_types)`

    * Interoperability with libraries via the :class:`~dace.dtypes.pointer` and :class:`~dace.dtypes.opaque` types

        * Example: :pycode:`dace.pointer(dace.opaque('MPI_Request'))`


Closure (arguments, fields, and globals)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Python functions can also use variables defined out of their scope. Those (among other things) define the *closure* of the function.
DaCe natively supports closures, and works differently depending on the type of external variable used. Once the function
is compiled, **scalars and constants are assumed to be compile-time constants**, whereas arrays are given to the function
as implicit arguments. This emulates the natural behavior of Python functions and their interaction with globals (which
is read-only unless the ``global`` or ``nonlocal`` keywords are used).

The following example demonstrates how it all works together:

.. code-block:: python

    import dace
    import numpy as np

    a = np.zeros((20,))
    b = 5

    @dace.program
    def closures():
        a += b

    closures()  # Neither ``a`` nor ``b`` are given as arguments
    print(a)    # Prints [5., 5., ..., 5.]
    b = 10
    closures()
    print(a)    # Prints [15., 15., ..., 15.]


    # Check SDFG for data containers
    sdfg = closures.to_sdfg()
    print(sdfg.arrays)  # Prints {'__g_a': Array (dtype=double, shape=(20,))}

    a[:] = 1
    b = 100
    sdfg(__g_a=a)
    print(a)
    # Prints [11., 11., ..., 11.], because ``a`` is an array and
    # ``b`` is treated as a compile-time constant


.. _rebound-values:

Attributes that change while a program runs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A function that a program calls can assign attributes and global variables. The program then uses the new value of
numbers:

.. code-block:: python

    class Model:
        def __init__(self):
            self.scale: float = 1
            self.weights = np.ones(20)

        def update(self, value):
            self.scale = value * 10

        @dace.method
        def run(self, value, array):
            self.update(value)
            array[:] *= self.scale  # Uses value * 10

DaCe reads the source code of the called functions, including the functions that they call, to find out what they assign:

    * If nothing can assign a number before the program uses it, the number is a compile-time constant.
    * Otherwise, the program reads the number again after the call. Its type is the type hint in the class or constructor,
      as above, or the type of the value when the program is compiled. A value that does not fit this type is an error.
      If functions assign numbers of different types, statements that use the attribute run in the Python interpreter.
    * If a called function assigns another value, such as an array (``self.weights = np.zeros(20)``), an object or a
      string, the statements that use it afterwards run in the Python interpreter. Modifying the contents of an array
      instead (``self.weights[:] = 0``) keeps them compiled.
    * Attributes that the program does not use after the call, for example for debugging, have no effect.

Sometimes, the source code does not show what a function does: if it uses ``setattr``, ``globals()``, ``locals()``,
``vars()``, ``__dict__``, ``eval`` or ``exec``, if it calls or assigns an attribute of an object that is only known at run
time, if it calls an installed package other than NumPy and similar ones, or if there is no Python source code. DaCe then assumes that the function can change everything. The program reads numbers again after the
call, does not move computations with visible arrays across it, and raises an error if the call replaced one of the other
values that the program uses afterwards. Functions of the Python standard library, NumPy, and similar packages are assumed
not to assign attributes themselves, but they can call the methods of objects that they receive. Special methods, such as
those of overloaded operators, are taken into account. Type hints of parameters (``name: str``, ``field: np.ndarray``) help DaCe to understand a function.

Numbers that decide branches and sizes, such as those of a configuration, usually do not change. They remain compile-time
constants after such a call, and the program raises an error if the call changed one of them:

    * Attributes of frozen dataclasses and named tuples, and those with the type hint ``typing.Final``
    * Attributes that a class only assigns in its constructor, and global variables that are not named in a ``global``
      statement
    * Attributes with the type hint ``dace.compiletime``, and everything that is reached through them

.. code-block:: python

    class Model:
        def __init__(self, config):
            self.config: dace.compiletime = config  # Applies to self.config.size as well
            # Keeps the type for other tools
            self.grid: Annotated[Grid, dace.compiletime] = Grid()

To find conditions that remain in a program because a value could change, set the configuration entry ``debugprint``. DaCe
then prints each of them, with the function call that is the reason.

Values that change between two calls of a program do not need any declaration. The program is compiled again if a global
variable, an attribute, the length of a list, a condition, a called function, or anything else that was evaluated to
compile it has another value.


Compile-Time Arguments
~~~~~~~~~~~~~~~~~~~~~~

Certain arguments can be specified as compile-time constants using the ``dace.compiletime`` type annotation.
This is useful for two reasons:

    * Inlining a constant value into a function for compiler optimization
    * Telling the DaCe framework to not try to create a data container for an input argument, but to treat it
      as part of the closure of the function

In AOT mode, the annotation is necessary. In Just-In-Time (JIT) compilation, the types of numbers and arrays are taken
from the arguments. Other Python objects without an annotation can change between calls, so their contents are not part of
the compiled program: only callbacks to the Python interpreter can use them, and a warning is issued
when the program is parsed. Annotate the parameter with

    * ``dace.compiletime`` to compile the statements that use the object. The program is compiled again if the value of
      an attribute that it uses changes.
    * ``dace.pyobject()`` if callbacks are intended, which hides the warning.

The same type hint marks attributes as constant while a program runs (see :ref:`rebound-values`).

An example use of :class:`~dace.dtypes.compiletime` for the second aforementioned reason is carrying over a state object,
a pattern that is common in scientific computing applications:

.. code-block:: python

    class PhysicsState:
        """ A class that keeps many fields relating to some system state. """
        dt: float
        positions: dace.float64[N]
        # ...

    @dace.program
    def simulate(state: dace.compiletime):
        # State can be passed along to nested functions
        substep(state, other_arguments, ...)

        # Its fields are used as data containers
        state.positions += forces(state.dt)


A commonly recurring example of compile-time arguments is in object-oriented programming. ``self`` in DaCe methods is
always considered a compile-time argument, which allows the fields of the object to be given and used as part of the
closure.

.. _explicit-dataflow-mode:

Explicit Dataflow Mode
----------------------

.. warning::
    This mode provides a low-level syntax for fine-grained control of the generated SDFG, use sparingly as it can
    disrupt optimizations (e.g., if the tasklets are too large).


The DaCe Python frontend allows users to write SDFG tasklets and memlets directly in Python code.
For more example uses, see the `Explicit Dataflow <https://nbviewer.org/github/spcl/dace/blob/main/tutorials/explicit.ipynb>`_
tutorial.

Memlets
~~~~~~~

:ref:`sdfg-memlet` are a unit of data movement. We can explicitly define them in Python code using a shift operator
between a local variable of a tasklet (left-hand side) and an array. The full syntax is as follows (gray elements are
optional):

.. figure:: images/explicit-memlet.png
    :width: 500
    :align: center
    :alt: Syntax of a memlet definition in explicit dataflow mode.

Outside of tasklets, ``a << b`` and ``a >> b`` are the shift operators of Python: they shift integers, call the methods
of objects that define them (such as ``__lshift__``), and otherwise raise a ``TypeError``. To copy arrays, use an
assignment (``b[:] = a``), which can also update the values (``b[:] += a``). Streams have methods: ``stream.push(a[i])``
and ``stream.append(a[i])`` add elements, and ``b[:] = stream.pop()`` removes them.

Tasklets
~~~~~~~~

To create a :ref:`Tasklet <sdfg-lang>`, use the :class:`~dace.frontend.python.interface.tasklet` Python context manager::

    with dace.tasklet:
        # Input memlets
        a << A(1)[i, :]  # A is accessed once, but at an arbitrary column

        # Tasklet contents
        b = a[j]

        # Output memlets
        b >> B[i]


Tasklets can contain arbitrary (albeit limited) Python code, and must not access any memory outside the set of memlets
given to it.

The order of memlets in a tasklet does not matter, and they can be placed before or after the contents.
Tasklets accept an argument specifying their language, which means you can specify, e.g., C++ code directly, as follows::

    with dace.tasklet(dace.Language.CPP):
        inp_arr << A          # Will create a pointer
        inp_scal << B[i, j]   # Will create a scalar
        out >> C[i, :]        # Will create an offsetted pointer
        # Tasklet contents are written as a string
        """
        // Symbols can be used normally within the tasklet
        out[j] = *((float *)inp_arr) * inp_scal;
        """


Example
~~~~~~~

The below example combines the two above features to write the classical matrix multiplication, using a map, a tasklet,
and a write-conflicted memlet:

.. code-block:: python

    @dace.program
    def matmul_wcr(A: dace.float32[M, K], B: dace.float32[K, N], C: dace.float32[M, N]):
        # Iterate in a single map over all ranges
        for i, j, k in dace.map[0:M, 0:N, 0:K]:
            # Define a (Python) tasklet
            with dace.tasklet:
                a << A[i, k]
                b << B[k, j]

                c = a * b  # We store the multiplication in c, which triggers an
                           # addition due to conflict resolution

                # One output, at index "i,j", write-conflict resolution is summation
                c >> C(1, lambda a, b: a + b)[i, j]

.. _updates-in-maps:

Updates in Maps
~~~~~~~~~~~~~~~

The iterations of a map can run at the same time. If several of them update the same element, the update must be atomic.
The frontend turns the following forms into a write-conflict resolution, where ``T`` is an element or a slice of an
array, such as ``total[0]`` or ``histogram[bins[i]]``:

- Augmented assignments: ``T += x``, also with ``-``, ``*``, ``/``, ``|``, ``^``, and ``&``. The results of other
  operators, such as ``//`` and ``%``, depend on the order of the iterations.
- The same updates in other words: ``T = T + x``, ``T = x + T``, or ``T = x + y * z + T - w``. The element can be at any
  position in a sum, a product, or a chain of ``|``, ``^``, or ``&``.
- Minimum and maximum: ``T = max(T, x)``, ``T = min(x, T, y)``, ``T = np.maximum(T, x)``, as a branch
  ``if x > T: T = x``, or as an expression ``T = x if x > T else T``.

The iterations apply the updates in any order, so sums of floating-point numbers can have other rounding errors than in
Python.

.. code-block:: python

    @dace.program
    def statistics(values: dace.float64[N], bins: dace.int64[N], sums: dace.float64[K], largest: dace.float64[K]):
        for i in dace.map[0:N]:
            sums[bins[i]] += values[i]
            if values[i] > largest[bins[i]]:
                largest[bins[i]] = values[i]

In all other cases, the result depends on the order of the iterations: updates such as ``T = T * x + y``, different
updates of one element, an update of an element that the map also reads elsewhere, a branch that also stores the index of
the maximum, or an element that several iterations overwrite. The innermost map with such a conflict then runs
sequentially, like a ``for`` loop over a ``range``, and a warning ("Possible write conflict") tells which write is the
reason. To run such a map in parallel, use one of the functions in the next section.

Two cases are the responsibility of the program. There is no warning if an iteration only reads an element that another
one writes, as in ``a[i] = a[i + 1]``, or if it overwrites an element that depends on data, as in ``a[k[i]] = b[i]``.


Atomic Updates
~~~~~~~~~~~~~~

With a dynamic memlet (a volume of ``-1``), every assignment to a write-conflict resolved connector is an atomic update,
after which the connector holds the old value of the data. A tasklet can thus fetch and update a value in one step, for
example to append to a list from many threads:

.. code-block:: python

    @dace.program
    def append_positive(values: dace.float64[N], result: dace.float64[N], count: dace.int64[1]):
        for i in dace.map[0:N]:
            with dace.tasklet:
                v << values[i]
                c >> count(-1, lambda a, b: a + b)[0]  # Dynamic: zero or one update
                out >> result(-1)[:]

                if v > 0:
                    slot = c = 1  # Claims a unique slot: the old value of the counter
                    out[slot] = v

An update whose old value is read orders memory accesses around it (it is *acquire-release*): for example, the tasklet
that brings a counter down to zero sees everything the other tasklets wrote before decrementing it. See the
write-conflict resolution part of :ref:`sdfg-memlet` for the exact guarantee.

Outside of tasklets, ``dace.atomic`` makes the same updates as functions of one element, which return its old value
(as ``numba.cuda.atomic``): ``add``, ``sub``, ``prod``, ``min``, ``max``, the bitwise ``and_``, ``or_`` and ``xor``, and
``exch`` (exchange), as well as ``custom``, which updates with a lambda of the old and the new value. Each takes the
array, the index of the element and the value; the index and the value are scalars, constants or symbolic expressions:

.. code-block:: python

    @dace.program
    def append_positive(values: dace.float64[N], result: dace.float64[N], count: dace.int64[1]):
        for i in dace.map[0:N]:
            if values[i] > 0:
                slot = dace.atomic.add(count, 0, 1)
                result[slot] = values[i]

    @dace.program
    def last_arrivers(groups: dace.int32[N], left: dace.int32[G], last: dace.int32[N]):
        for i in dace.map[0:N]:
            if dace.atomic.add(left, groups[i], -1) == 1:  # The last update of its group
                last[i] = 1

    @dace.program
    def running_maximum(values: dace.float32[N], peak: dace.float32[1], before: dace.float32[N]):
        for i in dace.map[0:N]:
            before[i] = dace.atomic.max(peak, 0, values[i])

    @dace.program
    def scaled_sums(values: dace.float64[N], sums: dace.float64[2]):
        for i in dace.map[0:N]:
            dace.atomic.custom(lambda a, b: a + 2 * b, sums, i % 2, values[i])

These updates are acquire-release as well. Updates that the target has an atomic instruction for use it (on GPUs, for
example, integer minimum and maximum); others become compare-and-swap loops, as do lambdas that are not a known
reduction. Outside of programs, the functions update the array in plain Python.

.. _calling_sdfgs:

Calling SDFGs Directly
----------------------

If you want to call SDFGs from a ``@dace.program`` you can do so directly. This is useful when you have a custom implementation
or when you want to use another frontend (for example, in a domain-specific language). Example:

.. code-block:: python

    import dace

    mysdfg = dace.SDFG(...)
    # ...

    @dace.program
    def function(a, b, c):
        mysdfg(A=a, B=c)


Note that keyword arguments do not have to be used if the :attr:`~dace.sdfg.sdfg.SDFG.arg_names` property of the SDFG is
set correctly.
