.. _transformations:

Pattern-Matching and Subgraph Transformations
=============================================

In DaCe, the easiest way to locally modify an SDFG is by data-centric transformations. Transformations are a powerful
tool to optimize applications in DaCe. You can go from naive code to state-of-the-art performance using only transformations.

All transformations extend the :class:`~dace.transformation.transformation.TransformationBase` class. There are three built-in types of transformations in DaCe:

  * **Pattern-matching Transformations** (extending :class:`~dace.transformation.transformation.PatternTransformation`): Transformations that require a certain
    subgraph structure to match. Within this abstract class, there are two sub-classes:

      * :class:`~dace.transformation.transformation.SingleStateTransformation`: Patterns are limited to a single SDFG state.
      * :class:`~dace.transformation.transformation.MultiStateTransformation`: Patterns are given on a subgraph of an SDFG state machine.

    A pattern-matching must extend at least one of those two classes.
  * **Subgraph Transformations** (extending :class:`~dace.transformation.transformation.SubgraphTransformation`): Transformations that can operate on arbitrary
    subgraphs.
  * Another form of (implicit) transformation is a Library node expansion (extending :class:`~dace.transformation.transformation.ExpandTransformation`). It is
    a class used for tracking when library nodes are expanded, and creating a library node implementation involves
    extending this class.

Transformations can have properties and those can be used when applying them: for example, tile sizes in :class:`~dace.transformation.dataflow.tiling.MapTiling`.

For more information on how to use and author data-centric transformations, see the `Using and Creating Transformations <https://nbviewer.jupyter.org/github/spcl/dace/blob/main/tutorials/transformations.ipynb>`_
tutorial.


Pattern-Matching Transformations
--------------------------------

A pattern-matching transformation works on a specific subgraph pattern, and, using the API, can be used to find all
instances of that pattern and apply it anywhere.
Authoring such a transformation requires extending one of the two subclasses mentioned above
(:class:`~dace.transformation.transformation.SingleStateTransformation` or :class:`~dace.transformation.transformation.MultiStateTransformation`), add static :class:`~dace.transformation.transformation.PatternNode` fields to the class to
represent the pattern, and implement at least three methods:

  * ``expressions``: A method that returns a list of graph patterns that match this transformation.
  * ``can_be_applied``: A method that, given a subgraph candidate, checks for additional conditions whether it can be transformed.
  * ``apply``: A method that applies the transformation on the given SDFG.

An instance of the transformation class is associated with a specific match, so using the fields in the class relate
to a specific subgraph.

For example, the following sample transformation matches an access node connected to a map entry, and changes the map's
label to match the name of that access node:

.. code-block:: python

    from dace.sdfg import nodes, SDFG, SDFGState
    from dace.sdfg.utils import node_path_graph
    from dace.transformation import transformation as xf

    class MyTransformation(xf.SingleStateTransformation):
        # Pattern nodes are defined here and can be used in the class
        access = xf.PatternNode(nodes.AccessNode)
        map_node = xf.PatternNode(nodes.MapEntry)

        @classmethod
        def expressions(cls):
            # The pattern to match is ``access -> map_node``. Since this is a
            # class method, accessing ``cls.access`` gets the pattern node.
            return [node_path_graph(cls.access, cls.map_node)]

        # Because this is a Single-State Transformation, the first argument here
        # is ``state``
        def can_be_applied(self, state: SDFGState, expr_index: int, sdfg: SDFG,
                        permissive=False) -> bool:
            # We can now use ``self.access``, which refers to a specific subgraph
            # pattern match
            if self.access.data == 'mydata':
                return True

            # We only match patterns in which the access node is accessing 'mydata'
            return False


        def apply(self, state: SDFGState, sdfg: SDFG) -> nodes.MapEntry:
            # Here we apply the transformation, and can return any object. This
            # is sometimes used when transformations are composed together and
            # need to pass information to each other.
            self.map_node.label = 'mymap'
            return self.map_node



.. _transactional_transformations:

Transactional and Certified Transformations
-------------------------------------------

The recommended way to write a new pattern-matching transformation is as one method. Extend
:class:`~dace.transformation.transformation.TransactionalSingleStateTransformation` or
:class:`~dace.transformation.transformation.TransactionalMultiStateTransformation` and implement ``expressions`` and
``apply``. There is no ``can_be_applied`` to write, and so no second copy of the conditions that can disagree with the
first:

  * ``apply`` checks its conditions as it goes. Where it cannot proceed, it returns a
    :class:`~dace.transformation.refusal.Refusal` with the reason and the graph elements that it concerns.
  * ``apply`` runs in a transaction. If it returns a refusal or raises an exception, everything that it had changed by
    then is undone: a transformation either applies as a whole or leaves the SDFG as it was.
  * ``can_be_applied`` is derived: it applies the transformation and undoes it. Pattern matching, ``apply_to``,
    ``can_be_applied_to`` and ``apply_transformations`` work as for any other transformation.

Changes can be undone because the methods of SDFGs, states, control flow regions, nodes and properties report what they
change to a journal (:mod:`dace.journal`). A value that is changed in place, such as an item of a list that a property
holds, must be reported with :func:`dace.journal.touch` before the change.

Wherever possible, ``apply`` should change the program by calling the *safe changes* of
:mod:`dace.transformation.safe`: small functions such as
:func:`~dace.transformation.safe.maps.split_map`,
:func:`~dace.transformation.safe.containers.eliminate_container` or
:func:`~dace.transformation.safe.states.move_to_prior_state`, each of which either changes the program without
changing what it computes, or refuses. A transformation that changes the program through safe changes only cannot
change what a program computes either. Attributes that are not part of what a program computes may be set directly: labels and schedules of nodes and
scopes, what serves diagnostics (such as ``debuginfo`` and ``instrument``) and what only says how code is run (such as
``unroll``, ``no_inline`` and ``alignment``). The schedule of a scope and the storage type of a container may be set
as well, but must fit where they are used: a certified transformation that sets a schedule which cannot be nested in
the schedules around it (:func:`dace.dtypes.can_nest_schedule`, which validation checks for every scope of an
SDFG, through nested SDFGs), or a storage type that the code which uses the
container cannot access or allocate, refuses and leaves the SDFG as it was. Such a transformation sets ``certified = True``:

.. code-block:: python

    from dace.sdfg import nodes, SDFG, SDFGState
    from dace.sdfg.utils import node_path_graph
    from dace.transformation import transformation as xf
    from dace.transformation.refusal import Refusal
    from dace.transformation.safe import maps as safe_maps

    class PeelOuterDimension(xf.TransactionalSingleStateTransformation):
        # Every change goes through a safe change, which is checked whenever
        # the transformation is applied
        certified = True

        map_entry = xf.PatternNode(nodes.MapEntry)

        @classmethod
        def expressions(cls):
            return [node_path_graph(cls.map_entry)]

        def apply(self, state: SDFGState, sdfg: SDFG):
            # A condition that is a matter of choice is an ordinary check
            if self.map_entry.map.label.startswith('keep_'):
                return Refusal('The map is marked to be kept as it is', self.map_entry)

            # The safe change checks everything that correctness depends on,
            # and returns a refusal if the map cannot be split
            return safe_maps.split_map(state, self.map_entry, 1)

A certified transformation that changes the program in any other way raises
:class:`~dace.transformation.safe.composition.UncertifiedChangeError` when it is applied, and the change is undone.
A transformation without the claim may mix safe changes with direct ones; it is transactional, but *uncertified*, like
every transformation that defines its own ``can_be_applied``. To see which direct changes keep a transformation from
being certified, apply it inside :func:`~dace.transformation.safe.composition.checking_direct_changes`:

.. code-block:: python

    from dace.transformation import safe

    with safe.checking_direct_changes() as direct_changes:
        MyTransformation.apply_to(sdfg, map_entry=some_map_entry)
    for transformation_name, changed_object in direct_changes:
        print(transformation_name, 'changed', changed_object, 'directly')

Two more tools help while writing a transformation. ``safe.Transaction(sdfg, check_rollback=True)`` raises an error if
a rollback does not restore the SDFG, which finds changes that were not reported to the journal.
:func:`~dace.transformation.safe.composition.checking_intermediate_validity` validates the SDFG after every safe change
and lists the ones that left it invalid.

Other code composes a transactional transformation with ``apply_or_refuse``, which returns the refusal instead of
raising :class:`~dace.transformation.safe.composition.RefusedError`. Passes have the same option:
:class:`~dace.transformation.pass_pipeline.TransactionalPass` runs ``apply_pass`` in a transaction and checks the
``certified`` claim in the same way.


Subgraph Transformations
------------------------

Subgraph transformations can be applied to any subgraph that returns True for the ``can_be_applied`` method. It is used
when arbitrary local regions need to be modified, e.g., in :class:`~dace.transformation.subgraph.subgraph_fusion.SubgraphFusion`. The implementation is very similar to
pattern-matching transformations, but without the pattern. A simple example with a property would be:

.. code-block:: python

    from dace.sdfg import nodes, SDFG
    from dace.sdfg.utils import node_path_graph
    from dace.transformation import transformation as xf
    from dace.sdfg.graph import SubgraphView
    from dace.properties import make_properties, Property

    @make_properties
    class ExampleSubgraphXform(xf.SubgraphTransformation):
        """
        This string describes the transformation and will be shown in the Visual Studio Code plugin.
        """

        # Properties can be defined on Transformation classes as with other objects
        simplify = Property(desc="Simplify SDFG after applying transformation.", dtype=bool, default=False)

        def can_be_applied(self, sdfg: SDFG, subgraph: SubgraphView) -> bool:
            return True

        def apply(self, sdfg: SDFG) -> None:
            # First we obtain the subgraph view from the SDFG we matched in
            subgraph = self.subgraph_view(sdfg)

            # Then we can work on the graph normally
            for node in subgraph.nodes():
                # Do something complex...
                pass

            if self.simplify:
                sdfg.simplify()
