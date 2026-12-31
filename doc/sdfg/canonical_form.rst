.. _canonical_form:

SDFG Canonical Form
===================

The same program can be written as many different :ref:`SDFGs <sdfg>`. Some of these differences do not carry any
information, but every analysis and transformation has to handle them. The **canonical form** is a set of conditions that
rule out such variants. It simplifies passes, code generation, and formal reasoning about SDFGs, e.g., proving that two
SDFGs are equivalent.

The canonical form is different from two related concepts:

  * A **valid** SDFG follows the rules of the :ref:`SDFG language <sdfg-lang>` and passes ``sdfg.validate()``. An SDFG that is
    not canonical is still valid, and has well-defined behavior.
  * A **simplified** SDFG went through the :ref:`simplify` pipeline, which reduces the number of elements in the graph. An
    SDFG can be canonical without being simplified: the canonical form does not require, e.g., fused states or inlined nested
    SDFGs. Bringing an SDFG into canonical form is always possible without heuristics, and is not an optimization.


Conditions
----------

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Condition
     - Established by
   * - :ref:`Nested SDFGs only own data that is private to a call <canonical-shared-transients>`
     - :class:`~dace.transformation.passes.hoist_shared_transients.HoistSharedTransients`
   * - :ref:`Transient names are unique across nested SDFGs <canonical-transient-names>`
     - Not implemented yet
   * - :ref:`A view name always refers to the same container <canonical-view-names>`
     - Not implemented yet

.. warning::
    Passes must not rely on the conditions that are not implemented yet. They are listed because they are a part of the
    intended canonical form, so new passes and frontends should avoid creating SDFGs that violate them.


.. _canonical-shared-transients:

Nested SDFGs Only Own Private Data
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A nested SDFG behaves like a function: each call has its own transients, which do not exist before or after the call.
Transients with some :ref:`allocation lifetimes <descriptors>` are an exception, as their storage outlives the call:

  * ``Persistent`` transients are allocated once when the program is initialized,
  * ``Global`` transients are allocated once per run of the top-level SDFG, and
  * ``External`` transients are allocated by the user.

All calls of the nested SDFG share this storage. If the node is in a map, this includes all iterations of the map, which may
run in parallel. An analysis of the SDFG around the nested SDFG node cannot see this dependency, as the container does not
appear in any memlet there.

In the canonical form, **only the top-level SDFG owns transients whose storage outlives a call**. Nested SDFGs receive
them as arguments, like any other container that they share with their surroundings:

.. code-block:: text

    Before                                    After

    top-level SDFG                            top-level SDFG
      map i = 0:N                               transient: inner_buffer (Persistent)
        nested SDFG "inner"                     map i = 0:N
          transient: buffer (Persistent)          nested SDFG "inner"
                                                    argument: buffer, connected to inner_buffer

The memlets of the new arguments cover the whole container in every iteration, so potential conflicts between iterations are
now visible. The lifetime does not change, and neither does the behavior of the program.

To test this condition, use the ``outlives_sdfg`` property of a lifetime:

.. code-block:: python

    is_canonical = not any(
        owner is not sdfg and desc.transient and desc.lifetime.outlives_sdfg
        for owner, name, desc in sdfg.arrays_recursive()
    )

Some containers cannot be passed as an argument, and stay in the nested SDFG:

  * The size of the container is not known for the whole program. For example, it depends on a parameter of a map around the
    nested SDFG, or on a symbol that is assigned on an inter-state edge.
  * The nested SDFG node already has a connector with the name of the container.
  * The container is a stream, a structure, or an array of containers.
  * The container is in storage that belongs to a thread or a processing element, such as registers, thread-local memory, or
    shared memory of a GPU kernel. Passing one container to all threads would change the behavior.
  * Distributed descriptors, such as process grids, do not have any contents that could be shared.

In the first three cases, :class:`~dace.transformation.passes.hoist_shared_transients.HoistSharedTransients` raises a
warning. Code that depends on this condition thus has to check it.


.. _canonical-transient-names:

Unique Transient Names
~~~~~~~~~~~~~~~~~~~~~~

*Not implemented yet.* Every nested SDFG has its own namespace, so a transient ``tmp`` in a nested SDFG is unrelated to a
transient ``tmp`` in the SDFG that contains it. In the canonical form, **no two transients in the hierarchy of nested SDFGs
have the same name**. A name then identifies a container in the whole program, which allows inlining without renaming, and
comparing two SDFGs with one mapping between their transients.

The condition does not define which names are used. Two equivalent SDFGs in canonical form may use different names for the
same transient, so compare transients by their descriptors and dataflow rather than by name.


.. _canonical-view-names:

One Container per View Name
~~~~~~~~~~~~~~~~~~~~~~~~~~~

*Not implemented yet.* What a :ref:`view <viewref-lang>` refers to is defined by the edge between its access node and the viewed
container. Therefore, one name can view different containers in different states:

.. code-block:: text

    state 1:  A[0:10] --> v --> ...
    state 2:  B[0:10] --> v --> ...

In the canonical form, **all access nodes of a view in an SDFG view the same container**. The states above would use two
views with different names. The viewed subset may still differ between access nodes, e.g., if ``v`` views ``A[0:10]`` in one
state and ``A[10:20]`` in another. An analysis can then determine the container behind a view from its name, without
considering the order in which states run.

This condition only applies to views. A reference can be set to different containers by design.


Canonicalizing an SDFG
----------------------

The :class:`~dace.transformation.passes.canonicalize.CanonicalizationPipeline` establishes the conditions above that are
implemented. It runs automatically:

  * after the Python frontend parses a program, and before it is simplified,
  * after library nodes are expanded, since expansions may create nested SDFGs that violate the conditions, and
  * before code generation, as transformations can also violate them (e.g., by making the transients of all nested SDFGs
    persistent).

To run it on an SDFG that was created or modified in another way, call:

.. code-block:: python

    from dace.transformation.passes import CanonicalizationPipeline

    CanonicalizationPipeline().apply_pass(sdfg, {})

The pipeline is idempotent, and returns ``None`` if there was nothing to change. Apply it to the top-level SDFG: a nested SDFG
is treated as if it were the top level, and its own shared transients would stay where they are.


Extending the Canonical Form
----------------------------

A new condition requires a :ref:`pass <pass>` that establishes it. Add the pass to ``CANONICALIZATION_PASSES`` in
``dace/transformation/passes/canonicalize.py``, and describe the condition on this page. The pass must:

  * preserve the behavior of the program,
  * keep all other conditions intact,
  * return ``None`` and not modify the SDFG if the condition already holds, and
  * be fast in that case, since the pipeline runs several times for each program.

A condition should make other passes simpler or enable them to find more opportunities. Changes that only improve performance
or reduce the size of the graph belong in an optimization pass or in :ref:`simplify` instead.
