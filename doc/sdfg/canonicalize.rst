.. Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
.. SPDX-License-Identifier: GPL-3.0-or-later

.. _canonicalize:

Canonicalization and the Canonical Parallel Form
================================================

Canonicalization rewrites an SDFG into the Canonical Parallel Form (CPF), a restricted shape of the SDFG IR that a
program reaches before any target-specific optimization runs. In the CPF, every axis whose iterations are proven
independent is a Map, every loop that stays a loop carries the reason it stays sequential, and every computation the
pipeline recognizes (a reduction, a scan, a contraction, a copy) is a library node. Normalization undoes the
spelling choices of the source (unrolled or tiled loops, reused scalars, statements sharing a loop), so that a later
pass, a code generator, or a person reading the result meets one shape per computation where the rewrites apply. The
form claims no maximality: a loop it leaves sequential or unknown may still be parallel.

Canonicalization is the first of two steps. It stops where the target begins: wherever the choice between a parallel
and a sequential form is open, it keeps the parallel form, because a CPU, a GPU, and a vectorizer can each still
specialize from it. The second step, :func:`~dace.transformation.passes.finalize.finalize.finalize_for_target`,
makes the target decisions (which maps become OpenMP regions or kernels, which library implementation runs, where
transients live).


Using Canonicalization
----------------------

The entry point is :func:`~dace.transformation.passes.canonicalize.pipeline.canonicalize`, which works in place and
returns the same SDFG. ``canonicalize`` followed by ``finalize_for_target`` is the counterpart of
:ref:`auto_optimize <opt_auto>`:

.. code-block:: python

    from dace.transformation.passes.canonicalize import canonicalize
    from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu

    sdfg = program.to_sdfg()

    # CPU
    canonicalize(sdfg, target='cpu')
    finalize_for_target(sdfg, 'cpu')

    # GPU: the device move is a separate step, so passes can run between the two
    canonicalize(sdfg, target='gpu')
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, 'gpu')

    sdfg.compile()

The GPU decisions can be steered with the ``gpu`` argument of ``finalize_for_target``, a
:class:`~dace.transformation.passes.gpu_specialization.gpu_specialization_pipeline.GPUSpecializationOptions`.

Every argument of ``canonicalize`` after the SDFG is keyword-only:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Argument
     - Effect
   * - ``target``
     - ``'cpu'`` (default) or ``'gpu'``. Decides the few choices that depend on the device (see property 6).
   * - ``stages``
     - Run only the listed stage labels (see below).
   * - ``wavefront``
     - Skew the loops refused on a dependence that spans two axes into wavefronts (on by default). Off, they stay
       sequential loops, for a caller that applies the skew itself.
   * - ``stats``
     - Record which stage settled each loop and the time spent in the solvers (see below).
   * - ``validate``, ``validate_all``
     - Validate the result, or the graph after every stage. Both are off by default, since validation is a
       whole-graph walk and the stage units do not validate themselves.

Recognized computations always become library nodes. To bake in the value of a symbol or a scalar argument, so that a
trip count or a matrix extent is concrete, call :func:`~dace.sdfg.utils.specialize_symbols` or
:func:`~dace.sdfg.utils.specialize_scalars` before ``canonicalize``.


What the Form Guarantees
------------------------

A canonicalized SDFG satisfies the following properties. A pass that consumes the CPF can rely on them, and a pass
inside the pipeline must preserve them.

1. **Structured control flow.** Every loop is a :class:`~dace.sdfg.state.LoopRegion` and every branch a
   :class:`~dace.sdfg.state.ConditionalBlock`. The ingest stage raises control flow with
   :class:`~dace.transformation.passes.simplification.control_flow_raising.ControlFlowRaising`, and
   ``RequireStructuredControlFlow`` refuses an SDFG that still has unstructured control flow afterwards.
2. **Parallel by default.** An axis whose iterations are independent is a Map. An axis stays a loop only when its
   carried dependence is proven, or when no analysis reached a verdict. Making a parallel map sequential again for its
   size or its nesting is a decision of the CPU specialization, not of canonicalization.
3. **Recognized computations are library nodes.** Reductions (argmax and argmin included), scans, tensor
   contractions, transposes, symmetric products, rank-k updates, unpivoted LU factorizations, copies, and zero
   fills become library nodes. Their ``implementation`` stays unset: ``finalize_for_target`` picks the fast
   implementation per target, and code generation expands each node once. Copies and fills are lifted after fusion, so
   one that fusion joined with a computation stays in that map.
4. **One reduction shape.** A write-conflict resolution (WCR) appears at a map boundary (a tasklet writes a private
   scalar and the map-exit edge carries the WCR) or at the write of a data-dependent scatter. A WCR that is not a
   reduction is reverted to a plain write.
5. **Guarded parallelism is explicit.** A loop that is parallel only under a runtime fact (no index conflicts in a
   scatter, a bound on a symbol) becomes a conditional block: the parallel map when the condition holds, the original
   loop otherwise. What the caller states as a premise (see below) needs no
   such version.
   A ``dace.map`` that stores ``X[idx[i]] = v`` declares that ``idx`` holds no value twice in the map's range. This is
   trusted: the map stays parallel with no check, and an ``idx`` that breaks it gives undefined results. Write such a
   store as a ``for`` loop when indices may repeat.
6. **Few target decisions.** The form contains no OpenMP or kernel-launch choices and no persistent kernels. The
   ``target`` argument changes a few choices between equally parallel forms: whether a carried loop is interchanged
   with an enclosing map, the chunk of a find-first search, and the tile a wavefront skew walks (64 by 64 on both
   targets, with a thread-block diagonal inside a GPU tile). Canonicalization does not tile any other nest.
7. **Guards are hoisted.** A guard that no iteration changes sits around its map, with one map per branch, and is not
   tested in every iteration. Hoisting it out of a loop is a step of the target specialization. The guards sink into
   the maps before fusion, so that they do not block it, and leave them afterwards.
8. **No shared temporaries.** Two map scopes, or two loops, that each write a temporary before they read it use two
   containers. A pass that copies a scope gives the copy its own temporaries.
9. **Deterministic.** The same input SDFG and the same DaCe commit produce the same form, node for node.


Premises
--------

A premise is an input contract: something the caller knows of a symbol or an input array and the program does not
show. Every proof can use it. Premises are stated per name, as members of ``dace.PremiseKind``
(:class:`~dace.premises.kinds.PremiseKind` describes each kind), called with
arguments where a kind takes any:

.. code-block:: python

    from dace import PremiseKind as P

    @dace.program(premises={
        'idx': [P.INJECTIVE, P.BOUNDED(low=0, high='N - 1')],
        'col': [P.SEGMENT_INJECTIVE(segments='row_ptr')],
        'K':   [P.SMALL, P.LESS_THAN('N')],
        'N':   [P.POSITIVE, P.DIVISIBLE_BY(64)],
    })
    def program(...): ...

A program that exists only as an SDFG states them with :meth:`SDFG.add_premise <dace.sdfg.sdfg.SDFG.add_premise>`,
one at a time: ``sdfg.add_premise('N', P.NONNEGATIVE)``. Canonicalization assumes nothing it was not told: a symbol
without a premise has an unknown sign.

The name decides where a premise goes, and whether it is checked:

* **A premise of a symbol is checked on every call.** The call raises a ``ValueError`` that names the premise and the
  values that break it. The bounds that accesses of the program imply, and what an optimization assumed of a symbol
  without a proof (a tile size that divides an extent), are checked the same way.
* **A premise of an array or a scalar argument is trusted.** Nothing checks it, and a wrong one gives wrong results:
  two iterations of a loop over an array falsely declared ``INJECTIVE`` race. ``dace.premises.check(premises, inputs)``
  tests the inputs of one call, for use in a test.

A premise of an array speaks of the values the array has when the program is called, and one a check established of
those it has when the checked branch starts. It ends at the first store into that array, or into another container the
premise names (the ``row_ptr`` of a ``SEGMENT_INJECTIVE``): no proof after the store uses it.

:class:`~dace.transformation.passes.analysis.infer_premises.InferPremises` adds the facts the program itself implies,
and a loop versioned on a runtime check assumes what the check found inside its parallel branch only. Each stored fact
names its source (:class:`~dace.symbolic_facts.PremiseSource`): the caller, a dtype, the program, or a check.


Pipeline Stages
---------------

:class:`~dace.transformation.passes.canonicalize.pipeline.CanonicalizationPipeline` runs a fixed recipe of passes,
each tagged with a stage label. :func:`~dace.transformation.passes.canonicalize.pipeline.stage_labels` returns the
labels in order:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Label
     - What the stage does
   * - ``ingest``
     - Raise structured control flow, simplify the parsed program, settle one spelling (integer division, no views,
       no trivial tasklets, ``while`` loops with a counter as ``for`` loops), lift carried counters, and symmetrize.
   * - ``normalize_statements``
     - Lower every map to a loop, reroll unrolled loops, undo tiling, settle one symbol spelling (unique loop
       iterators, SSA, closed forms, structural demotion), and run a fixpoint of induction-variable substitution,
       statement fission, privatization, and invariant motion. Distribute loops into perfect nests and permute them
       so the innermost loop walks the contiguous stride.
   * - ``lift_semantics``
     - Recognize library operators on the normalized nests (see property 3). Some lifts need a shape that a later
       stage creates; they run there and keep this label.
   * - ``cleanup``
     - The structural cleanup between stages: fold symbols, tidy the state machine, inline single-state nested
       SDFGs.
   * - ``derive_parallelism``
     - Convert loops to maps (:class:`~dace.transformation.interstate.loop_to_map.LoopToMap`), break anti-dependences
       by renaming, privatize scalars and arrays, peel loops to expose a parallel remainder, emit guarded maps
       (property 5), and skew a wavefront where a dependence spans two axes.
   * - ``recompose``
     - Collapse and fuse maps and states to a fixpoint, and lift what fusion exposes.
   * - ``fuse``
     - Maximal fusion alone, so a caller that wants to own the fusion decisions can stop before it.
   * - ``finish``
     - Final bookkeeping: drop dead fills and unreferenced transients, inline the remaining control-flow regions,
       emit the entry check of the declared symbol facts, spell floor division and modulo for the code
       generator, and lift the maps that only copy or zero-fill.
   * - ``hoist_guards``
     - Move map-invariant guards out of their maps, one clean map per branch
       (:class:`~dace.transformation.passes.canonicalize.guards.NormalizeGuards`). It runs inside ``finish``, after the
       dead-store and symbol bookkeeping, so a ``stages`` selection that wants it names it too.

No label before ``fuse`` recurs after it, so ``canonicalize(sdfg, stages=...)`` with a prefix or a suffix of the
labels runs exactly that part of the recipe. A caller can run the stages up to a label, apply its own passes, and run
the rest.


Dependence Tests
----------------

``LoopToMap`` decides whether a loop's iterations are independent with tests of increasing cost. A loop it converts is
settled at one of three levels:

* **Level 1**: subscript and range tests on the memlets. Most loops settle here.
* **Level 2**: a polyhedral wavefront skew (isl). The skew moves every dependence onto one axis and leaves the other
  axes parallel.
* **Level 3**: an SMT query (Z3) that proves a pair of accesses never conflicts.

``LoopToMap`` runs levels 1 and 3 on every loop; the skew of level 2 runs last, on the nests whose loops all still
carry a dependence.

A loop can also settle by lifting (it became a library node) or as a guarded loop (property 5). A loop that settles
nowhere stays a :class:`~dace.sdfg.state.LoopRegion`.


Reading the Result
------------------

:func:`dace.codegen.cpf.cpf` renders a canonicalized SDFG as self-contained source: C++ or C (``language='c'``) that a
bare host compiler accepts with OpenMP and no DaCe runtime, or a host and a device unit for ``'hip'`` and ``'cuda'``.
Before rendering, ``AnnotateLoopKinds`` names every loop with a comment, so a ``for`` loop in the output says why it is
there:

* **parallel**: a map; the iterations are independent, and the schedule is a separate decision;
* **sequential**: a carried dependence is proven, and the comment names the access that carries it;
* **unknown**: no test reached a verdict; the loop is kept sequential to be safe and may well be parallel.

Wavefront axes carry one of these words followed by their role (diagonal, front, tile). The comments are notes: no
pass dispatches on them, and they appear only in the standalone rendering.


Statistics and Debugging
------------------------

``canonicalize(sdfg, stats=...)`` records, for every loop, the stage and the pass that settled it, together with the
time spent in the whole pipeline, in Z3, and in isl (:mod:`~dace.transformation.passes.analysis.canon_stats`). A
settled loop's outcome is ``level1``, ``level2``, or ``level3`` (the dependence test above), ``guarded``,
``lift:<pass>`` (it became a library node), or ``restructured:<pass>`` (another rewrite removed it). A loop left in
the form gets the class its rendering comment states, for example ``sequential_witness`` (the carrying access is
known), ``guarded_fallback``, or ``never_examined``. A dict argument is filled with the record; a path gets the
record appended as one JSON line. Without ``stats``, the pipeline does the same work and records nothing.

To find the stage that broke a program, pass ``validate_all=True``: the SDFG is validated after every stage that
reported a modification, which names the stage that produced an invalid one.
