.. _frontend-pipeline:

From Python Programs to Schedule Trees
======================================

Prerequisites
-------------

- :doc:`daceprograms`
- :ref:`python-frontend`
- :doc:`/sdfg/schedule_tree`

Scope
-----

This document describes how the Python frontend works internally, for developers who want to fix or extend it. The code
is in :mod:`dace.frontend.python.nextgen`. If the :ref:`configuration entry <config>` ``frontend.use_nextgen`` is set
to ``False``, the classic frontend is used instead (see :doc:`parsing` and :doc:`differences`).

After :doc:`preprocessing <preprocessing>`, which both frontends share, a program goes through four stages. Each of them
has one task and a result that can be checked:

1. **Canonicalization** (``canonical``) rewrites the Python AST until only a small set of statements is left.
2. **Semantics** (``semantics``) determines which containers and symbols the names refer to, and the types of expressions.
3. **Lowering** (``lowering``) creates the nodes of the schedule tree, with one rule for each kind of statement.
4. **Verification** (``verify.py``) checks the schedule tree.

:func:`~dace.frontend.python.nextgen.build_schedule_tree` runs the stages. The tree is then
:doc:`converted to an SDFG </sdfg/schedule_tree>`. Call ``program.to_schedule_tree()`` to inspect it.

An example
----------

.. code-block:: python

    @dace.program
    def program(A: dace.float64[20], limits: dace.int64[2]):
        B = np.sqrt(A) * 2
        for i, limit in enumerate(limits):
            if A[i] < limit:
                A[i] = B[limit]
        print(np.sum(B))

Canonicalization splits expressions such that each statement contains at most one operation, and stores intermediate
results in temporary names:

.. code-block:: python

    __anf0 = numpy.sqrt(A)
    B = __anf0 * 2
    for i, limit in enumerate(limits):
        if A[i] < limit:
            A[i] = B[limit]
    __anf1 = numpy.sum(B)
    print(__anf1)

The schedule tree contains the maps, loops and tasklets of the program. Only the call to ``print``, which has no native
form, runs in the Python interpreter:

.. code-block:: text

    map __i0 in [0:20]:
      __anf0[__i0] = tasklet(A[__i0])
    map __i0 in [0:20]:
      B[__i0] = tasklet(__anf0[__i0])
    for i = 0; (i < 2); i = (i + 1):
      limit[0] = tasklet(limits[i])
      if (A[i] < limit):
        A[i] = tasklet(B[0:20], limit[0])
    __anf1 = replacement numpy.sum(B)
    python_callback "[detected-callback] call to Python callback "print"" {
      print(__anf1)
    }

Canonicalization
----------------

The statements that remain are defined by the grammar in ``canonical/cpa.py``, the *Canonical Python AST*. The passes in
``canonical/passes.py`` run once each, in the order in which ``default_passes`` returns them. For example, they inline
lambda expressions, convert ``match`` statements to branches, and give each intermediate result a name.

Canonicalization accepts every program. A statement that does not fit the grammar becomes an ``OpaqueStmt``, which
contains the original code. Passes only know the syntax of a program, and must not make assumptions about types. For
example, ``a, b = x`` is canonical, and lowering reads two elements if ``x`` is an array or a tuple.

A pass must not repeat, drop, or reorder expressions that may have effects, such as function calls. ``canonical/effects.py``
decides which expressions these are, and which ones read values that such an expression could change.

Semantics
---------

``ProgramContext`` contains the containers, symbols and constants of the program, and the *binding* of each Python name:
what the name refers to at this point. An assignment can bind a name to a new container, as in Python, so that
``A = A * 2`` does not change the argument ``A``.

``InferenceService`` infers the type, shape or compile-time value of an expression when a lowering rule asks for it.
There is no separate pass over the program. Library functions have no type rules of their own: the frontend finds the
result of ``numpy.sum(A)`` through the function that is registered as its :ref:`replacement <replacements>`.

Lowering
--------

The modules in ``lowering/rules`` contain a function for each kind of canonical statement, with the ``@rule`` decorator:

.. code-block:: python

    @rule(ast.While)
    def lower_while(statement: ast.While, state: LoweringState) -> None:
        ...

A rule adds nodes through ``state.emitter``, which only accepts the types of nodes that a frontend may create. Rules
leave the choice of how to compute a value to three modules:

- ``dispatch.py`` selects a mechanism from the types of the operands. The mechanisms in ``lowering/mechanisms`` each
  implement one kind of computation, such as operations on each element or indexing with arrays.
- ``normalize.py`` first computes operands that the mechanisms cannot read directly, for example ``A.T`` or ``A[mask]``.
- ``call_dispatch.py`` handles calls. Functions of the program are inlined, and library functions use their replacement.

Aliasing
--------

Several names can refer to the same memory, directly or through views, references, and the elements of sequences. The
frontend records this in ``state.context.aliases`` (see ``semantics/aliases.py``). Rules ask two questions:

- ``context.is_captured(name)``: May an assignment to the name overwrite its array? Python creates a new array for
  ``a = a + 1``. The frontend writes to the previous one if no other name that is still used refers to it, and otherwise
  creates a new container. ``semantics/liveness.py`` finds out which names are still used.
- ``overlap.may_overlap(read, write, state)``: Does an operation read elements that it writes? It then has to read them
  from a copy.

Loops are lowered again if an iteration leaves a relation between names to the next one that was not known before.
Discarding code (see below) also discards the relations that it added, so ``loop_carried.py`` records these again first.

A reversed slice (``b = a[::-1]``) is a view that generated code cannot contain. It only exists in the frontend, which
translates accesses to its elements (``access.translate``). A statement that needs the view itself is a callback.

Callbacks
---------

If a mechanism does not support an expression, it raises an ``UnsupportedFeatureError``. ``fallback.py`` then runs the
statement in the Python interpreter, and warns about it. Consequently, a missing feature makes a program slower, but does
not change its result.

Each statement is lowered in a *transaction* (``LoweringState.attempt``). ``ProgramContext`` and ``TreeEmitter`` record
every change of their attributes and containers (see ``semantics/revisions.py``), so that a failed attempt leaves nothing
behind: no nodes, containers, symbols, or entries in other tables. ``LoweringState.speculate`` does the same without a
callback. Other objects that exist already, such as descriptors, must be registered with ``Revision.record_attributes``
before they change, and rules must not change the canonical statements, which may be lowered again.

Any other exception in a rule is a bug in the frontend. It also creates a callback, with the category
``internal-error``, unless the configuration entry ``frontend.strict_fallback`` is set, as in the tests of DaCe. Errors in
the program itself (``DaceSyntaxError``) are always raised. If an SDFG cannot be converted, validated or compiled because
of a statement, ``DaceProgram`` lowers the program again and creates a callback for it (``late_failures.py``).

Two rules follow:

- Raise ``UnsupportedFeatureError``, with a category, for a valid program that the frontend cannot compile. Raise
  ``DaceSyntaxError`` only if Python or NumPy would report an error as well, or if a callback would give a wrong result.
- Raise ``DaceUsageError`` if a program uses a construct or option of DaCe in a way that DaCe cannot honor, for example
  a ``return`` statement in a ``dace.map``. No fallback catches this error: the user has to correct the program.
- Keep callbacks small. Give a value of unknown type a name of its own, instead of running the statements around it in
  the interpreter.

If a statement is not enough, larger parts of the program run in the interpreter:

- A called program that cannot be parsed or inlined, or that calls itself, becomes a callback to its original function.
- If the program itself cannot be parsed or compiled, ``DaceProgram.__call__`` runs the original function, and warns
  about it once. This only happens before the compiled program starts to run. The configuration entry
  ``frontend.strict_fallback`` disables it. ``to_sdfg`` always raises the error, as there is no SDFG to return. There is
  also an error if the interpreter cannot run the program: if it contains explicit dataflow or symbols, or if callbacks
  are not allowed (``no_callbacks``, ``frontend.typed_callbacks_only``).

Generated functions have their own global and local variables. ``canonical/outer_variables.py`` replaces variables that a
``global`` or ``nonlocal`` statement names by objects that all callbacks share.

Parsing in parallel
-------------------

A large program mostly consists of calls to other programs and to objects that create SDFGs. If Python has no global
interpreter lock, they are parsed at the same time in threads, by default on all cores. Other versions of Python only do
this with ``DACE_frontend_parse_workers=fork``. ``DACE_frontend_parse_jobs=6`` limits it to six at a time, and ``1``
turns it off. The result does not depend on these settings.

``parallel_calls.py`` first lowers the program once without these calls, to find their arguments, unless it is so small
that this takes longer than it saves. ``parse_workers.py`` then runs the calls in workers: threads, or copies of the
process (``fork``).
Workers can start workers for the calls that they find, within the same limit. When the program is lowered, it takes the
SDFG of a call from the results. If there is none, for example because of an error in the worker, the frontend parses the
callee as usual, so that errors are the same as well.

A copy of the process only sends its results back, so changes to other Python objects are lost. Objects that depend on
such changes can set ``can_parse_in_worker`` (see :doc:`/extensions/sdfgconvertible`). Everything runs in one process if
the operating system does not support copies (Windows and macOS), or if other Python threads are running.

Extending the frontend
----------------------

.. list-table::
    :header-rows: 1
    :widths: 40 60

    * - To support
      - Change
    * - A library function
      - Register a :ref:`replacement <replacements>`. The frontend itself does not change.
    * - Syntax that other Python statements can express
      - Add a canonicalization pass, or extend one.
    * - A new kind of statement
      - Extend the grammar in ``canonical/cpa.py`` and add a rule in ``lowering/rules``.
    * - A new way to compute an expression
      - Add a mechanism in ``lowering/mechanisms`` and select it in ``dispatch.py`` or ``call_dispatch.py``.

Tests are in ``tests/python_frontend/nextgen``. A test should run the program and compare its result to Python, and check
that the schedule tree does not contain more callbacks than necessary.

Comparing the callbacks of both frontends
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If the environment variable ``DACE_TESTING_CALLBACK_REPORT`` contains the path of a file, every run of ``pytest`` writes
the outcome of each test to it, and the callbacks of each program that the test parsed. ``tests/callback_report.py``
prints all differences between two such files:

.. code-block:: sh

    DACE_TESTING_CALLBACK_REPORT=classic.jsonl DACE_frontend_use_nextgen=0 pytest tests/numpy
    DACE_TESTING_CALLBACK_REPORT=nextgen.jsonl DACE_frontend_use_nextgen=1 pytest tests/numpy
    python tests/callback_report.py classic.jsonl nextgen.jsonl

It lists the tests that only pass with one frontend, and the programs for which the new frontend generates more or fewer
callbacks, with the reasons. Tests that pass with both frontends are listed first, as the others can have fewer callbacks
because their result is wrong. With ``--fail-on-more``, the exit code is 1 if a test that passes with both frontends has
more callbacks. The script also compares two result files of ``tests/python_frontend/nextgen/differential/run_probes.py``, with and without ``--classic``. The job
``callback-report`` of the General Tests workflow prints both reports and adds them to its summary.

The report counts the tasklets that call Python in the SDFG before simplification. A callback in a loop counts once. The
new frontend combines adjacent statements into one callback, so that fewer callbacks do not always mean less work in
Python.

For probes, the counts are the numbers of warnings about callbacks, which are one per statement even if several statements
become one callback.
