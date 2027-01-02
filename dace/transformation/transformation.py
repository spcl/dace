# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
This file contains classes that describe data-centric transformations.

All transformations extend the ``TransformationBase`` class. There are three built-in types of transformations in DaCe:

  * Pattern-matching Transformations (extending ``PatternTransformation``): Transformations
    that require a certain subgraph structure to match. Within this abstract class, there are two sub-classes:

    * ``SingleStateTransformation``: Patterns are limited to a single SDFG state.
    * ``MultiStateTransformation``: Patterns are given on a subgraph of an SDFG state machine.

    A pattern-matching must extend at least one of those two classes.

  * Subgraph Transformations (extending SubgraphTransformation): Transformations that can operate on arbitrary
    subgraphs.
  * Library node expansions (extending ExpandTransformation): An internal class used for tracking how library nodes
    are expanded.
"""

import abc
import copy
import functools
import inspect
import pydoc
import warnings
from typing import Any, Generic, TypeVar

from dace import serialize
from dace.dtypes import ScheduleType
from dace.properties import DictProperty, Property, SetProperty, make_properties
from dace.sdfg import SDFG, SDFGState, dealias, infer_types, propagation
from dace.sdfg import graph as gr
from dace.sdfg import nodes as nd
from dace.sdfg import state as st
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ControlFlowBlock, ControlFlowRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.refusal import Refusal
from dace.transformation.safe import composition
from dace.transformation.safe import expansion as expansion_contract

PassT = TypeVar("PassT", bound=ppl.Pass)


def explicit_cf_compatible(cls: PassT) -> PassT:
    """
    Deprecated no-op class decorator. Control flow regions are always used since DaCe 2.0, so every pass and
    transformation must support them, and this marker is no longer needed.

    :param cls: The pass or transformation class.
    :return: The class, unchanged.
    """
    warnings.warn(
        "`dace.transformation.explicit_cf_compatible` is deprecated and has no effect: every pass and transformation "
        "must support control flow regions. Remove the decorator from " + cls.__name__ + ".",
        DeprecationWarning,
        stacklevel=2,
    )
    return cls


class TransformationBase(ppl.Pass):
    """
    Base class for graph rewriting transformations. An instance of a TransformationBase object represents a match
    of the transformation (i.e., including a specific subgraph candidate to apply the transformation to), as well
    as properties of the transformation, which may affect if it can apply or not.

    A Transformation can also be seen as a Pass that, when applied, operates on the given subgraph.

    :see: PatternTransformation
    :see: SubgraphTransformation
    :see: ExpandTransformation
    """

    def modifies(self):
        # Unless otherwise mentioned, a transformation modifies everything
        return ppl.Modifies.Everything

    def should_reapply(self, _: ppl.Modifies) -> bool:
        return True


@make_properties
class PatternTransformation(TransformationBase):
    """
    Abstract class for pattern-matching transformations.
    Please extend either ``SingleStateTransformation`` or ``MultiStateTransformation``.

    :see: SingleStateTransformation
    :see: MultiStateTransformation
    :seealso: PatternNode
    """

    # Properties
    cfg_id = Property(dtype=int, category="(Debug)")
    state_id = Property(dtype=int, category="(Debug)")
    _subgraph = DictProperty(key_type=int, value_type=int, category="(Debug)")
    expr_index = Property(dtype=int, category="(Debug)")

    @classmethod
    def subclasses_recursive(cls, all_subclasses: bool = False) -> set[type["PatternTransformation"]]:
        """
        Returns all subclasses of this class, including subclasses of subclasses.

        :param all_subclasses: Include all subclasses (e.g., including ``ExpandTransformation``).
        """
        if not all_subclasses and cls is PatternTransformation:
            subclasses = set(SingleStateTransformation.__subclasses__()) | set(
                MultiStateTransformation.__subclasses__()
            )
        else:
            subclasses = set(cls.__subclasses__())
        subsubclasses = set()
        for sc in subclasses:
            subsubclasses.update(sc.subclasses_recursive())

        # Ignore abstract classes
        result = subclasses | subsubclasses
        result = {sc for sc in result if not inspect.isabstract(sc)}

        return result

    def annotates_memlets(self) -> bool:
        """Indicates whether the transformation annotates the edges it creates
        or modifies with the appropriate memlets. This determines
        whether to apply memlet propagation after the transformation.
        """
        return False

    @classmethod
    def expressions(cls) -> list[gr.SubgraphView]:
        """Returns a list of Graph objects that will be matched in the
        subgraph isomorphism phase. Used as a pre-pass before calling
        `can_be_applied`.

        :see: PatternTransformation.can_be_applied
        """
        raise NotImplementedError

    def can_be_applied(
        self, graph: ControlFlowRegion | SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False
    ) -> bool | Refusal:
        """Returns True if this transformation can be applied on the candidate
        matched subgraph.

        :param graph: SDFGState object if this transformation is single-state, or ControlFlowRegion object
                      otherwise.
        :param expr_index: The list index from `PatternTransformation.expressions`
                           that was matched.
        :param sdfg: If `graph` is an SDFGState, its parent SDFG. Otherwise
                     should be equal to `graph`.
        :param permissive: Whether transformation should run in permissive mode.
        :return: True if the transformation can be applied, otherwise a :class:`Refusal` that says why not.
        """
        raise NotImplementedError

    def apply(self, graph: ControlFlowRegion | SDFGState, sdfg: SDFG) -> Any | None:
        """
        Applies this transformation instance on the matched pattern graph.

        :param sdfg: The SDFG to apply the transformation to.
        :return: A transformation-defined return value, which could be used
                 to pass analysis data out, or nothing.
        """
        raise NotImplementedError

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> Any | None:
        # It is assumed that at the time of calling the transformation, all fields (e.g., subgraph) are already set
        self._sdfg = sdfg
        self._pipeline_results = pipeline_results
        return self.apply_pattern()

    def match_to_str(self, graph: ControlFlowRegion | SDFGState) -> str:
        """Returns a string representation of the pattern match on the
        candidate subgraph. Used when identifying matches in the console
        UI.
        """
        candidate = []
        node_to_name = {v: k for k, v in self._get_pattern_nodes().items()}
        for cnode in self.subgraph.keys():
            cname = node_to_name[cnode]
            candidate.append(getattr(self, cname))
        return str(candidate)

    def setup_match(
        self,
        sdfg: SDFG,
        cfg_id: int,
        state_id: int,
        subgraph: dict["PatternNode", int],
        expr_index: int,
        override: bool = False,
        options: dict[str, Any] | None = None,
    ) -> None:
        """
        Sets the transformation to a given subgraph pattern.

        :param cfg_id: A unique ID of the SDFG.
        :param state_id: The node ID of the SDFG state, if applicable. If
                            transformation does not operate on a single state,
                            the value should be -1.
        :param subgraph: A mapping between node IDs returned from
                            `PatternTransformation.expressions` and the nodes in
                            `graph`.
        :param expr_index: The list index from `PatternTransformation.expressions`
                            that was matched.
        :param override: If True, accepts the subgraph dictionary as-is
                            (mostly for internal use).
        :param options: An optional dictionary of transformation properties
        :raise TypeError: When transformation is not subclass of
                            PatternTransformation.
        :raise TypeError: When state_id is not instance of int.
        :raise TypeError: When subgraph is not a dict of {PatternNode: int}.
        """

        self._sdfg = sdfg
        self.cfg_id = cfg_id
        self.state_id = state_id
        if not override:
            expr = self.expressions()[expr_index]
            for value in subgraph.values():
                if not isinstance(value, int):
                    raise TypeError("All values of subgraph dictionary must be instances of int.")
            self._subgraph = {expr.node_id(k): v for k, v in subgraph.items()}
        else:
            self._subgraph = {-1: -1}
        # Serializable subgraph with node IDs as keys
        self._subgraph_user = copy.copy(subgraph)
        self.expr_index = expr_index

        # Set properties
        if options is not None:
            for optname, optval in options.items():
                setattr(self, optname, optval)

        self._pipeline_results = None

    @property
    def subgraph(self):
        return self._subgraph_user

    def apply_pattern(self, append: bool = True, annotate: bool = True) -> Any | None:
        """
        Applies this transformation on the given SDFG, using the transformation instance to find the right control flow
        graph object (based on control flow graph ID), and applying memlet propagation as necessary.

        :param append: If True, appends the transformation to the SDFG transformation history.
        :param annotate: If True, applies memlet propagation as necessary.
        :return: A transformation-defined return value, which could be used to pass analysis data out, or nothing.
        """
        if append:
            self._sdfg.append_transformation(self)
        tcfg = self._sdfg.cfg_list[self.cfg_id]
        tsdfg = tcfg.sdfg if not isinstance(tcfg, SDFG) else tcfg
        tgraph = tcfg.node(self.state_id) if self.state_id >= 0 else tcfg
        retval = self.apply(tgraph, tsdfg)
        if isinstance(retval, Refusal):
            raise composition.RefusedError(retval)
        if annotate and not self.annotates_memlets():
            propagation.propagate_memlets_sdfg(tsdfg)
        return retval

    def __lt__(self, other: "PatternTransformation") -> bool:
        """
        Comparing two transformations by their class name and node IDs
        in match. Used for ordering transformations consistently.
        """
        if type(self) != type(other):
            return type(self).__name__ < type(other).__name__

        self_ids = iter(self.subgraph.values())
        other_ids = iter(self.subgraph.values())

        try:
            self_id = next(self_ids)
        except StopIteration:
            return True
        try:
            other_id = next(other_ids)
        except StopIteration:
            return False

        self_end = False

        while self_id is not None and other_id is not None:
            if self_id != other_id:
                return self_id < other_id
            try:
                self_id = next(self_ids)
            except StopIteration:
                self_end = True
            try:
                other_id = next(other_ids)
            except StopIteration:
                if self_end:  # Transformations are equal
                    return False
                return False
            if self_end:
                return True

    @classmethod
    def _get_pattern_nodes(cls) -> dict[str, "PatternNode"]:
        """
        Returns a dictionary of pattern-matching node in this transformation
        subclass. Used internally for pattern-matching.

        :return: A dictionary mapping between pattern-node name and its type.
        """
        return {
            k: getattr(cls, k)
            for k in dir(cls)
            if isinstance(getattr(cls, k), PatternNode)
            or (k.startswith("_") and isinstance(getattr(cls, k), (nd.Node, SDFGState)))
        }

    @classmethod
    def _can_be_applied_and_apply(
        cls,
        verify: bool,
        apply: bool,
        sdfg: SDFG,
        options: dict[str, Any] | None = None,
        expr_index: int = 0,
        annotate: bool = True,
        permissive: bool = False,
        save: bool = True,
        **where: nd.Node | SDFGState,
    ):
        """
        Applies `can_be_applied()` and/or `apply()` to a given subgraph, defined by
        a set of nodes.

        The subgraph is defined by the `where` dictionary, where each key is
        taken from the `PatternNode` fields of the transformation. For example,
        applying `MapCollapse` on two maps can pe performed as follows:

        If `apply` is `True` then the function will apply the transformation, if `verify`
        is also `True` the function will first call `can_be_applied()` to ensure the
        transformation can be applied. If not, an error is generated.
        If `apply` is `False` the function will only call `can_be_applied()` and
        returns its result.

        :param sdfg: The SDFG to apply the transformation to.
        :param verify: Check that `can_be_applied` returns True before applying.
        :param apply: Also apply the transformation.
        :param options: A set of parameters to use for applying the
                        transformation.
        :param expr_index: The pattern expression index to try to match with.
        :param annotate: Run memlet propagation after application if necessary.
        :param permissive: Apply transformation in permissive mode.
        :param save: Save transformation as part of the SDFG file. Set to
                     False if composing transformations.
        :param where: A dictionary of node names (from the transformation) to
                      nodes in the SDFG or a single state.
        """

        if not (apply or verify):
            raise ValueError('Neither "apply" or "verify" must be specialized.')

        if len(where) == 0:
            raise ValueError("At least one node is required")
        options = options or {}

        # Check that all keyword arguments are nodes and if interstate or not
        sample_node = next(iter(where.values()))

        if isinstance(sample_node, ControlFlowBlock):
            graph = sample_node.parent_graph
            state_id = -1
            cfg_id = graph.cfg_id
        elif isinstance(sample_node, nd.Node):
            graph = next(s for s in sdfg.states() if sample_node in s.nodes())
            state_id = graph.block_id
            cfg_id = graph.parent_graph.cfg_id
        else:
            raise TypeError(f'Invalid node type "{type(sample_node).__name__}"')

        # Check that all nodes in the pattern are set
        required_nodes = cls.expressions()[expr_index].nodes()
        required_node_names = {
            pname: pval for pname, pval in cls._get_pattern_nodes().items() if pval in required_nodes
        }
        required = set(required_node_names.keys())
        intersection = required & set(where.keys())
        if len(required - intersection) > 0:
            raise ValueError("Missing nodes for transformation subgraph: %s" % (required - intersection))

        # Construct subgraph and instantiate transformation
        subgraph = {required_node_names[k]: graph.node_id(where[k]) for k in required}
        instance = cls()
        instance.setup_match(sdfg, cfg_id, state_id, subgraph, expr_index)

        # Construct transformation parameters
        for optname, optval in options.items():
            if not optname in cls.__properties__:
                raise ValueError(f'Property "{optname}" not found in transformation')
            setattr(instance, optname, optval)

        if verify:
            can_be_applied = instance.can_be_applied(graph, expr_index, sdfg, permissive=permissive)
            if apply and (not can_be_applied):
                if isinstance(can_be_applied, Refusal):
                    raise ValueError(f"Transformation cannot be applied on the given subgraph: {can_be_applied}")
                raise ValueError('Transformation cannot be applied on the given subgraph ("can_be_applied" failed)')
            elif not apply:
                return can_be_applied

        # Apply to SDFG
        return instance.apply_pattern(annotate=annotate, append=save)

    @classmethod
    def apply_to(
        cls,
        sdfg: SDFG,
        options: dict[str, Any] | None = None,
        expr_index: int = 0,
        verify: bool = True,
        annotate: bool = True,
        permissive: bool = False,
        save: bool = True,
        **where: nd.Node | SDFGState,
    ):
        """
        Applies this transformation to a given subgraph, defined by a set of
        nodes. Raises an error if arguments are invalid or transformation is
        not applicable.

        The subgraph is defined by the `where` dictionary, where each key is
        taken from the `PatternNode` fields of the transformation. For example,
        applying `MapCollapse` on two maps can pe performed as follows:

        ```
        MapCollapse.apply_to(sdfg, outer_map_entry=map_a, inner_map_entry=map_b)
        ```

        :param sdfg: The SDFG to apply the transformation to.
        :param options: A set of parameters to use for applying the
                        transformation.
        :param expr_index: The pattern expression index to try to match with.
        :param verify: Check that `can_be_applied` returns True before applying.
        :param annotate: Run memlet propagation after application if necessary.
        :param permissive: Apply transformation in permissive mode.
        :param save: Save transformation as part of the SDFG file. Set to
                     False if composing transformations.
        :param where: A dictionary of node names (from the transformation) to
                      nodes in the SDFG or a single state.
        """
        return cls._can_be_applied_and_apply(
            verify=verify,
            apply=True,
            sdfg=sdfg,
            options=options,
            expr_index=expr_index,
            annotate=annotate,
            permissive=permissive,
            save=save,
            **where,
        )

    @classmethod
    def can_be_applied_to(
        cls,
        sdfg: SDFG,
        options: dict[str, Any] | None = None,
        expr_index: int = 0,
        permissive: bool = False,
        **where: nd.Node | SDFGState,
    ) -> bool | Refusal:
        """
        Checks if the given transformation can be applied to a subgraph, defined by
        a set of nodes.

        :param sdfg: The SDFG to apply the transformation to.
        :param options: A set of parameters to use for applying the
                        transformation.
        :param expr_index: The pattern expression index to try to match with.
        :param verify: Check that `can_be_applied` returns True before applying.
        :param annotate: Run memlet propagation after application if necessary.
        :param permissive: Apply transformation in permissive mode.
        :param save: Save transformation as part of the SDFG file. Set to
                     False if composing transformations.
        :param where: A dictionary of node names (from the transformation) to
                      nodes in the SDFG or a single state.
        """
        return cls._can_be_applied_and_apply(
            verify=True,
            apply=False,
            sdfg=sdfg,
            options=options,
            expr_index=expr_index,
            annotate=False,
            permissive=permissive,
            save=False,
            **where,
        )

    def __str__(self) -> str:
        return type(self).__name__

    def print_match(self, cfg: ControlFlowRegion) -> str:
        """Returns a string representation of the pattern match on the
        given Control Flow Region. Used for printing matches in the console UI.
        """
        if not isinstance(cfg, ControlFlowRegion):
            raise TypeError(f"Expected ControlFlowRegion, got: {type(cfg).__name__}")
        if self.state_id == -1:
            graph = cfg
        else:
            graph = cfg.nodes()[self.state_id]
        string = type(self).__name__ + " in "
        string += self.match_to_str(graph)
        return string

    def to_json(self, parent=None) -> dict[str, Any]:
        props = serialize.all_properties_to_json(self)
        return {"type": "PatternTransformation", "transformation": type(self).__name__, **props}

    @staticmethod
    def from_json(json_obj: dict[str, Any], context: dict[str, Any] = None) -> "PatternTransformation":
        xform = next(
            ext
            for ext in PatternTransformation.subclasses_recursive(all_subclasses=True)
            if ext.__name__ == json_obj["transformation"]
        )

        # Recreate subgraph
        expr = xform.expressions()[json_obj.get("expr_index", 0)]
        subgraph = {expr.node(int(k)): int(v) for k, v in json_obj.get("_subgraph", {}).items()}

        # Reconstruct transformation
        ret = xform()
        ret.setup_match(
            None, json_obj.get("cfg_id", 0), json_obj.get("state_id", 0), subgraph, json_obj.get("expr_index", 0)
        )
        context = context or {}
        context["transformation"] = ret
        serialize.set_properties_from_json(ret, json_obj, context=context, ignore_properties={"transformation", "type"})
        return ret


@make_properties
class SingleStateTransformation(PatternTransformation, abc.ABC):
    """
    Base class for pattern-matching transformations that find matches within a single SDFG state.
    New transformations that extend this class must contain static ``PatternNode`` fields that represent the
    nodes in the pattern graph, and use them to implement at least three methods:

        * ``expressions``: A method that returns a list of graph patterns (SDFGState objects) that match this transformation.
        * ``can_be_applied``: A method that, given a subgraph candidate, checks for additional conditions whether it can be transformed.
        * ``apply``: A method that applies the transformation on the given SDFG.

    For example:

    .. code-block:: python

        class MyTransformation(SingleStateTransformation):
            node_a = PatternNode(nodes.AccessNode)
            node_b = PatternNode(nodes.MapEntry)

            @classmethod
            def expressions(cls):
                return [node_path_graph(cls.node_a, cls.node_b)]


    For more information and optimization opportunities, see the respective
    methods' documentation.

    :see: PatternNode
    """

    @classmethod
    @abc.abstractmethod
    def expressions(cls) -> list[st.StateSubgraphView]:
        """Returns a list of SDFG state subgraphs that will be matched in the
        subgraph isomorphism phase. Used as a pre-pass before calling
        ``can_be_applied``.
        """
        pass

    @abc.abstractmethod
    def can_be_applied(self, graph: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False) -> bool | Refusal:
        """Returns True if this transformation can be applied on the candidate matched subgraph.

        :param graph: SDFGState object in which the match was found.
        :param candidate: A mapping between node IDs returned from
                          ``PatternTransformation.expressions`` and the nodes in
                          ``graph``.
        :param expr_index: The list index from ``PatternTransformation.expressions``
                           that was matched.
        :param sdfg: The parent SDFG of the matched state.
        :param permissive: Whether transformation should run in permissive mode.
        :return: True if the transformation can be applied, otherwise a :class:`Refusal` that says why not.
        """
        pass


@make_properties
class MultiStateTransformation(PatternTransformation, abc.ABC):
    """
    Base class for pattern-matching transformations that find matches within an SDFG state machine.
    New transformations that extend this class must contain static ``PatternNode``-annotated fields that represent the
    nodes in the pattern graph, and use them to implement at least three methods:

        * ``expressions``: A method that returns a list of graph patterns (SDFG objects) that match this transformation.
        * ``can_be_applied``: A method that, given a subgraph candidate, checks for additional conditions whether it can be transformed.
        * ``apply``: A method that applies the transformation on the given SDFG.

    For example:

    .. code-block:: python

        class MyTransformation(MultiStateTransformation):
            state_a = PatternNode(SDFGState)
            state_b = PatternNode(SDFGState)

            @classmethod
            def expressions(cls):
                return [node_path_graph(cls.state_a, cls.state_b)]


    For more information and optimization opportunities, see the respective
    methods' documentation.

    :see: PatternNode
    """

    @classmethod
    @abc.abstractmethod
    def expressions(cls) -> list[gr.SubgraphView]:
        """Returns a list of SDFG subgraphs that will be matched in the
        subgraph isomorphism phase. Used as a pre-pass before calling
        ``can_be_applied``.
        """
        pass

    @abc.abstractmethod
    def can_be_applied(
        self, graph: ControlFlowRegion, expr_index: int, sdfg: SDFG, permissive: bool = False
    ) -> bool | Refusal:
        """Returns True if this transformation can be applied on the candidate matched subgraph.

        :param graph: SDFG object in which the match was found.
        :param candidate: A mapping between node IDs returned from
                          ``PatternTransformation.expressions`` and the nodes in
                          ``graph``.
        :param expr_index: The list index from ``PatternTransformation.expressions``
                           that was matched.
        :param sdfg: The SDFG in which the match was found (equal to ``graph``).
        :param permissive: Whether transformation should run in permissive mode.
        :return: True if the transformation can be applied, otherwise a :class:`Refusal` that says why not.
        """
        pass


T = TypeVar("T")


class TransactionalTransformation:
    """
    A pattern transformation that is written as one method, ``apply``.

    ``apply`` checks its conditions as it goes: where it cannot proceed, it returns a
    :class:`~dace.transformation.refusal.Refusal` that says why. It runs in a transaction, so whatever it had changed
    by then is undone, and so is everything if it raises an exception. There is no second method that has to
    repeat the conditions:

    * ``can_be_applied`` applies the transformation and undoes it. Where a transformation is applied as soon as it
      matches (``apply_transformations``, ``apply_transformations_repeated``,
      ``apply_transformations_once_everywhere``), there is no such second run: ``apply`` runs once, and a refusal
      means that the match is not one.
    * A condition that is a matter of choice rather than of correctness is a condition of ``apply`` like any other.
      ``self.permissive`` tells whether the caller waives such conditions.
    * ``apply_or_refuse`` is ``apply`` as it was written: it returns the refusal. Use it to compose
      transformations.
    * ``apply``, as others call it, raises :class:`~dace.transformation.safe.composition.RefusedError` instead of
      returning a refusal, so that no caller mistakes one for a result.

    To be undone, a change must be reported to the journal. The methods of SDFGs, states, control flow regions,
    nodes and properties do so themselves; a value that is changed in place needs :func:`dace.journal.touch` first.
    The safe changes of :mod:`dace.transformation.safe` are reported, and cannot change what a program computes:
    write ``apply`` from them wherever one exists. A class whose ``apply`` uses nothing else, apart from setting
    attributes that are not part of what a program computes (labels, schedules, diagnostics), sets ``certified = True``; this is checked every time the transformation is applied, and
    :func:`~dace.transformation.safe.composition.checking_direct_changes` shows what stands in the way.
    ``apply`` must not keep results on the transformation object, which a transaction does not undo.

    Use :class:`TransactionalSingleStateTransformation` or :class:`TransactionalMultiStateTransformation`. For
    example:

    .. code-block:: python

        class SwapMaps(TransactionalSingleStateTransformation):
            certified = True

            outer_map_entry = PatternNode(nodes.MapEntry)
            inner_map_entry = PatternNode(nodes.MapEntry)

            @classmethod
            def expressions(cls):
                return [node_path_graph(cls.outer_map_entry, cls.inner_map_entry)]

            def apply(self, graph, sdfg):
                return safe.maps.interchange_maps(graph, self.outer_map_entry, self.inner_map_entry)
    """

    #: True if the caller waives the conditions of ``apply`` that are a matter of choice. Set before ``apply`` runs.
    permissive = False

    #: True if matching has applied the transformation already (see :meth:`apply_while_matching`).
    applied_while_matching = False

    #: The result of ``apply``, if matching has applied the transformation.
    result_of_matching: Any = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        own_apply = cls.__dict__.get("apply")
        if own_apply is None:
            return
        apply_or_refuse = composition.transactional_method(own_apply)

        @functools.wraps(own_apply)
        def apply(self: "TransactionalTransformation", graph: ControlFlowRegion | SDFGState, sdfg: SDFG) -> Any | None:
            result = apply_or_refuse(self, graph, sdfg)
            if isinstance(result, Refusal):
                raise composition.RefusedError(result)
            return result

        cls.apply_or_refuse = apply_or_refuse
        cls.apply = apply

    def apply_or_refuse(self, graph: ControlFlowRegion | SDFGState, sdfg: SDFG) -> Any | Refusal:
        """
        Applies the transformation, or leaves the program as it was and returns the reason for which the
        transformation does not apply. This is the ``apply`` method as the class defines it, in a transaction.

        :param graph: The graph object of the match: a state or a control flow region.
        :param sdfg: The SDFG that contains the graph.
        :return: The result of the transformation, or a refusal.
        """
        raise NotImplementedError("A transactional transformation must define the method `apply`")

    def can_be_applied(
        self, graph: ControlFlowRegion | SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False
    ) -> bool | Refusal:
        """
        Tells whether the transformation applies to the match, by applying it and undoing it.

        :param graph: The graph object of the match: a state or a control flow region.
        :param expr_index: The index of the pattern expression that matched.
        :param sdfg: The SDFG that contains the graph.
        :param permissive: Whether ``apply`` shall waive its conditions that are a matter of choice.
        :return: True, or the refusal of ``apply``.
        """
        self.permissive = permissive
        return composition.can_be_applied(self.apply_or_refuse, graph, sdfg)

    def apply_while_matching(
        self, graph: ControlFlowRegion | SDFGState, sdfg: SDFG, permissive: bool, pipeline_results: dict[str, Any]
    ) -> bool | None:
        """
        Applies the transformation to its match right away, for callers that apply every match that they find.
        This saves applying the transformation, undoing it and applying it again.

        :param graph: The graph object of the match: a state or a control flow region.
        :param sdfg: The SDFG that contains the graph.
        :param permissive: Whether ``apply`` shall waive its conditions that are a matter of choice.
        :param pipeline_results: The results of the passes that ran before, for ``apply``.
        :return: True if the transformation was applied: ``applied_while_matching`` is set, and the result is in
                 ``result_of_matching``. False if ``apply`` refused. None if the class defines ``can_be_applied``
                 itself, so that the answer does not follow from ``apply`` alone; nothing was done then.
        """
        if type(self).can_be_applied is not TransactionalTransformation.can_be_applied:
            return None
        self._pipeline_results = pipeline_results
        self.permissive = permissive
        result = self.apply_or_refuse(graph, sdfg)
        if isinstance(result, Refusal):
            return False
        self.applied_while_matching = True
        self.result_of_matching = result
        return True


class TransactionalSingleStateTransformation(TransactionalTransformation, SingleStateTransformation, abc.ABC):
    """
    Base class for transactional pattern-matching transformations that find matches within a single SDFG state.
    A transformation defines its ``PatternNode`` fields, ``expressions`` and ``apply``.

    :see: TransactionalTransformation
    """


class TransactionalMultiStateTransformation(TransactionalTransformation, MultiStateTransformation, abc.ABC):
    """
    Base class for transactional pattern-matching transformations that find matches within a control flow region.
    A transformation defines its ``PatternNode`` fields, ``expressions`` and ``apply``.

    :see: TransactionalTransformation
    """


class PatternNode(Generic[T]):
    """
    Static field wrapper of a node or an SDFG state that designates it as part
    of a subgraph pattern. These objects are used in subclasses of
    ``PatternTransformation`` to represent the subgraph patterns.

    Example use:

    .. code-block:: python

        class MyTransformation(SingleStateTransformation):
            some_map_node = PatternNode(nodes.MapEntry)
            array = PatternNode(nodes.AccessNode)


    The two nodes can then be used in the transformation static methods (e.g.,
    ``expressions``, ``can_be_applied``) to represent the nodes, and in the instance
    methods to point to the nodes in the parent SDFG.
    """

    def __init__(self, nodeclass: type[T]) -> None:
        """
        Initializes a pattern-matching node.

        :param nodeclass: The class of the node to match (can either be a state
                          or a node type in a state).
        """
        self.node = nodeclass

    def __get__(self, instance: PatternTransformation | None, owner) -> T:
        if instance is None:
            # Static methods (e.g., expressions()) get the pattern node itself
            return self

        # If an instance is used, we return the matched node
        node_id: int = instance.subgraph[self]
        state_id: int = instance.state_id
        t_graph: ControlFlowRegion = instance._sdfg.cfg_list[instance.cfg_id]

        if not isinstance(node_id, int):  # Node ID is already an object
            return node_id

        # Inter-state transformation
        if state_id == -1:
            return t_graph.node(node_id)

        # Single-state transformation
        state: SDFGState = t_graph.node(state_id)
        return state.node(node_id)


def carry_over_connectors(state: SDFGState, node: nd.LibraryNode, expansion: nd.CodeNode) -> None:
    """Add to ``expansion`` the wired connectors a pass added to ``node`` (e.g., a GPU stream).

    Connectors without edges stay behind, since an expansion may rename its edges in place.
    """
    wired_in = {e.dst_conn for e in state.in_edges(node)}
    wired_out = {e.src_conn for e in state.out_edges(node)}
    for conn, ctype in node.in_connectors.items():
        if conn in wired_in and conn not in expansion.in_connectors and conn not in expansion.out_connectors:
            expansion.add_in_connector(conn, dtype=ctype)
    for conn, ctype in node.out_connectors.items():
        if conn in wired_out and conn not in expansion.out_connectors and conn not in expansion.in_connectors:
            expansion.add_out_connector(conn, dtype=ctype)


@make_properties
class ExpandTransformation(PatternTransformation):
    """
    Base class for transformations that simply expand a node into a
    subgraph, and thus needs only simple matching and replacement
    functionality. Subclasses only need to implement the method
    "expansion".

    This is an internal interface used to track the expansion of library nodes.
    """

    @classmethod
    def expressions(clc):
        return [sdutil.node_path_graph(clc._match_node)]

    def can_be_applied(self, graph: gr.OrderedMultiDiConnectorGraph, expr_index: int, sdfg, permissive: bool = False):
        # All we need is the correct node
        return True

    def match_to_str(self, graph: gr.OrderedMultiDiConnectorGraph):
        return str(self._match_node)

    @staticmethod
    def expansion(node: nd.LibraryNode, parent_state: SDFGState, parent_sdfg: SDFG, *args, **kwargs):
        raise NotImplementedError("Must be implemented by subclass")

    @staticmethod
    def postprocessing(sdfg, state, expansion):
        pass

    def apply(self, state, sdfg, *args, **kwargs):
        node = state.node(self.subgraph[type(self)._match_node])
        contract = expansion_contract.begin(sdfg, state, node)
        expansion = type(self).expansion(node, state, sdfg, *args, **kwargs)
        if isinstance(expansion, SDFG):
            # Connector names only: a type inferred for the library node (a scalar for a one-element
            # memlet) no longer holds once the connector stands for the whole container it is connected to
            expansion = state.add_nested_sdfg(
                expansion,
                dict.fromkeys(node.in_connectors),
                dict.fromkeys(node.out_connectors),
                name=node.name,
                debuginfo=node.debuginfo,
            )
        elif isinstance(expansion, nd.CodeNode):
            expansion.debuginfo = node.debuginfo
            # A node with no edges only enters the state here; the edge moves below add the rest
            if expansion not in state.nodes():
                state.add_node(expansion)
            if isinstance(expansion, nd.NestedSDFG):
                # Fix parent references
                nsdfg = expansion.sdfg
                nsdfg.parent = state
                nsdfg.parent_sdfg = sdfg
                nsdfg.update_cfg_list([])
                nsdfg.parent_nsdfg_node = expansion
            elif isinstance(expansion, (nd.EntryNode, nd.LibraryNode)):
                if expansion.schedule is ScheduleType.Default:
                    expansion.schedule = node.schedule

            carry_over_connectors(state, node, expansion)
        else:
            raise TypeError("Node expansion must be a CodeNode or an SDFG")

        # The node the expansion replaces is the one the user asked to measure.
        expansion.instrument = node.instrument

        expansion.environments = copy.copy({a.full_class_path() for a in type(self).environments})
        sdutil.change_edge_dest(state, node, expansion)
        sdutil.change_edge_src(state, node, expansion)
        state.remove_node(node)

        # Fix nested schedules and aliasing
        if isinstance(expansion, nd.NestedSDFG):
            dealias.integrate_nested_sdfg(expansion.sdfg)
            infer_types.set_default_schedule_and_storage_types(expansion.sdfg, [node.schedule], True)

        type(self).postprocessing(sdfg, state, expansion)
        expansion_contract.finish(type(self).__name__, contract)

    def to_json(self, parent=None) -> dict[str, Any]:
        props = serialize.all_properties_to_json(self)
        return {
            "type": "ExpandTransformation",
            "transformation": type(self).__name__,
            "classpath": nd.full_class_path(self),
            **props,
        }

    @staticmethod
    def from_json(json_obj: dict[str, Any], context: dict[str, Any] = None) -> "ExpandTransformation":
        xform = pydoc.locate(json_obj["classpath"])

        # Recreate subgraph
        expr = xform.expressions()[json_obj.get("expr_index", 0)]
        subgraph = {expr.node(int(k)): int(v) for k, v in json_obj.get("_subgraph", {}).items()}

        # Reconstruct transformation
        ret = xform()
        ret.setup_match(
            None, json_obj.get("cfg_id", 0), json_obj.get("state_id", 0), subgraph, json_obj.get("expr_index", 0)
        )
        context = context or {}
        context["transformation"] = ret
        serialize.set_properties_from_json(
            ret, json_obj, context=context, ignore_properties={"transformation", "type", "classpath"}
        )
        return ret


@make_properties
class SubgraphTransformation(TransformationBase):
    """
    Base class for transformations that apply on arbitrary subgraphs, rather
    than matching a specific pattern.

    Subclasses need to implement the ``can_be_applied`` and ``apply`` operations,
    as well as registered with the subclass registry. See the ``PatternTransformation``
    class docstring for more information.
    """

    cfg_id = Property(dtype=int, category="(Debug)", desc="ID of CFG to transform")
    state_id = Property(
        dtype=int, category="(Debug)", desc="ID of state to transform subgraph within, or -1 to transform the SDFG"
    )
    subgraph = SetProperty(element_type=int, category="(Debug)", desc="Subgraph in transformation instance")

    def setup_match(self, subgraph: set[int] | gr.SubgraphView, cfg_id: int = None, state_id: int = None):
        """
        Sets the transformation to a given subgraph.

        :param subgraph: A set of node (or state) IDs or a subgraph view object.
        :param cfg_id: A unique ID of the CFG.
        :param state_id: The node ID of the SDFG state, if applicable. If transformation does not operate on a single
                         state, the value should be -1.
        """
        if not isinstance(subgraph, (gr.SubgraphView, SDFG, SDFGState)) and (cfg_id is None or state_id is None):
            raise TypeError(
                "Subgraph transformation either expects a SubgraphView or a "
                "set of node IDs, control flow graph ID and state ID (or -1)."
            )

        self._pipeline_results = None

        # An entire graph is given as a subgraph
        if isinstance(subgraph, (SDFG, SDFGState)):
            subgraph = gr.SubgraphView(subgraph, subgraph.nodes())

        if isinstance(subgraph, gr.SubgraphView):
            self.subgraph = {subgraph.graph.node_id(n) for n in subgraph.nodes()}

            if isinstance(subgraph.graph, SDFGState):
                self.cfg_id = subgraph.graph.parent_graph.cfg_id
                self.state_id = subgraph.graph.block_id
            elif isinstance(subgraph.graph, SDFG):
                self.cfg_id = subgraph.graph.cfg_id
                self.state_id = -1
            else:
                raise TypeError(f'Unrecognized graph type "{type(subgraph.graph).__name__}"')
        else:
            self.subgraph = subgraph
            self.cfg_id = cfg_id
            self.state_id = state_id

    @classmethod
    def subclasses_recursive(cls) -> set[type["PatternTransformation"]]:
        """
        Returns all subclasses of this class, including subclasses of subclasses.

        :param all_subclasses: Include all subclasses (e.g., including ``ExpandTransformation``).
        """
        subclasses = set(cls.__subclasses__())
        subsubclasses = set()
        for sc in subclasses:
            subsubclasses.update(sc.subclasses_recursive())

        # Ignore abstract classes
        result = subclasses | subsubclasses
        result = {sc for sc in result if not inspect.isabstract(sc)}

        return result

    def subgraph_view(self, sdfg: SDFG) -> gr.SubgraphView:
        graph = sdfg.cfg_list[self.cfg_id]
        if self.state_id != -1:
            graph = graph.node(self.state_id)
        return gr.SubgraphView(graph, [graph.node(idx) for idx in self.subgraph])

    def can_be_applied(self, sdfg: SDFG, subgraph: gr.SubgraphView) -> bool | Refusal:
        """
        Tries to match the transformation on a given subgraph, returning
        ``True`` if this transformation can be applied.

        :param sdfg: The SDFG that includes the subgraph.
        :param subgraph: The SDFG or state subgraph to try to apply the
                         transformation on.
        :return: True if the subgraph can be transformed, otherwise a :class:`Refusal` that says why not.
        """
        pass

    def apply(self, sdfg: SDFG):
        """
        Applies the transformation on the given subgraph.

        :param sdfg: The SDFG that includes the subgraph.
        """
        pass

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> Any | None:
        self._pipeline_results = pipeline_results
        return self.apply(sdfg)

    @classmethod
    def _can_be_applied_and_apply(
        cls, *where: nd.Node | SDFGState | gr.SubgraphView, verify: bool, apply: bool, sdfg: SDFG, **options: Any
    ):
        """

        Applies `can_be_applied()` and/or `apply()` to a given subgraph, defined by
        a set of nodes.

        The subgraph is defined by the `where` dictionary, where each key is
        taken from the `PatternNode` fields of the transformation. For example,
        applying `MapCollapse` on two maps can pe performed as follows:

        The subgraph is defined by the ``where`` parameter can be used either
        on a subgraph object (``SubgraphView``), or on directly on a list of
        subgraph nodes, given as ``Node`` or ``SDFGState`` objects. Transformation
        properties can then be given as keyword arguments.

        If `apply` is `True` then the function will apply the transformation, if `verify`
        is also `True` the function will first call `can_be_applied()` to ensure the
        transformation can be applied. If not an error is genrated.
        If `apply` is `False` the function will only call `can_be_applied()` and
        returns its result.

        :param sdfg: The SDFG to apply the transformation to.
        :param verify: Check that ``can_be_applied`` returns True before applying.
        :param apply: Apply the transformation to the subgraph.
        :param where: A set of nodes in the SDFG/state, or a subgraph thereof.
        :param options: A set of parameters to use for applying the transformation.
        """
        subgraph = None
        if len(where) == 1:
            if isinstance(where[0], (list, tuple)):
                where = where[0]
            elif isinstance(where[0], gr.SubgraphView):
                subgraph = where[0]
        if len(where) == 0:
            raise ValueError("At least one node is required")

        # Check that all keyword arguments are nodes and if interstate or not
        if subgraph is None:
            sample_node = where[0]

            if isinstance(sample_node, SDFGState):
                graph = sdfg
                state_id = -1
            elif isinstance(sample_node, nd.Node):
                graph = next(s for s in sdfg.nodes() if sample_node in s.nodes())
                state_id = sdfg.node_id(graph)
            else:
                raise TypeError(f'Invalid node type "{type(sample_node).__name__}"')

            # Construct subgraph and instantiate transformation
            subgraph = gr.SubgraphView(graph, where)
            instance = cls()
            instance.setup_match(subgraph, sdfg.cfg_id, state_id)
        else:
            # Construct instance from subgraph directly
            instance = cls()
            instance.setup_match(subgraph)

        # Construct transformation parameters
        for optname, optval in options.items():
            if not optname in cls.__properties__:
                raise ValueError(f'Property "{optname}" not found in transformation')
            setattr(instance, optname, optval)

        if verify:
            can_be_applied = instance.can_be_applied(sdfg, subgraph)
            if apply and (not can_be_applied):
                if isinstance(can_be_applied, Refusal):
                    raise ValueError(f"Transformation cannot be applied on the given subgraph: {can_be_applied}")
                raise ValueError('Transformation cannot be applied on the given subgraph ("can_be_applied" failed)')
            elif not apply:
                return can_be_applied

        # Apply to SDFG
        return instance.apply(sdfg)

    @classmethod
    def apply_to(cls, sdfg: SDFG, *where: nd.Node | SDFGState | gr.SubgraphView, verify: bool = True, **options: Any):
        """
        Applies this transformation to a given subgraph, defined by a set of
        nodes. Raises an error if arguments are invalid or transformation is
        not applicable.

        To apply the transformation on a specific subgraph, the ``where``
        parameter can be used either on a subgraph object (``SubgraphView``), or
        on directly on a list of subgraph nodes, given as ``Node`` or ``SDFGState``
        objects. Transformation properties can then be given as keyword
        arguments. For example, applying ``SubgraphFusion`` on a subgraph of three
        nodes can be called in one of two ways:

        .. code-block:: python

            # Subgraph
            SubgraphFusion.apply_to(
                sdfg, SubgraphView(state, [node_a, node_b, node_c]))

            # Simplified API: list of nodes
            SubgraphFusion.apply_to(sdfg, node_a, node_b, node_c)


        :param sdfg: The SDFG to apply the transformation to.
        :param where: A set of nodes in the SDFG/state, or a subgraph thereof.
        :param verify: Check that ``can_be_applied`` returns True before applying.
        :param options: A set of parameters to use for applying the transformation.
        """
        return cls._can_be_applied_and_apply(
            verify=verify,
            apply=True,
            sdfg=sdfg,
            *where,
            **options,
        )

    @classmethod
    def can_be_applied_to(
        cls, sdfg: SDFG, *where: nd.Node | SDFGState | gr.SubgraphView, **options: Any
    ) -> bool | Refusal:
        """
        Checks if the transformation can be applied to a given subgraph, defined
        by a set of nodes.

        To apply the transformation on a specific subgraph, the ``where``
        parameter can be used either on a subgraph object (``SubgraphView``), or
        on directly on a list of subgraph nodes, given as ``Node`` or ``SDFGState``
        objects. Transformation properties can then be given as keyword arguments.
        For example, to check if ``SubgraphFusion`` can be applied on a subgraph
        of three nodes can be done either:

        .. code-block:: python

            # Subgraph
            SubgraphFusion.can_be_applied_to(
                sdfg, SubgraphView(state, [node_a, node_b, node_c]))

            # Simplified API: list of nodes
            SubgraphFusion.can_be_applied_to(sdfg, node_a, node_b, node_c)


        :param sdfg: The SDFG to apply the transformation to.
        :param where: A set of nodes in the SDFG/state, or a subgraph thereof.
        :param options: A set of parameters to use for applying the transformation.
        """
        return cls._can_be_applied_and_apply(
            verify=True,
            apply=False,
            sdfg=sdfg,
            *where,
            **options,
        )

    def to_json(self, parent=None):
        props = serialize.all_properties_to_json(self)
        return {"type": "SubgraphTransformation", "transformation": type(self).__name__, **props}

    @staticmethod
    def from_json(json_obj: dict[str, Any], context: dict[str, Any] = None) -> "SubgraphTransformation":
        xform = next(
            ext for ext in SubgraphTransformation.subclasses_recursive() if ext.__name__ == json_obj["transformation"]
        )

        # Reconstruct transformation
        ret = xform()
        ret.setup_match(json_obj.get("subgraph", {}), json_obj.get("cfg_id", 0), json_obj.get("state_id", 0))
        context = context or {}
        context["transformation"] = ret
        serialize.set_properties_from_json(ret, json_obj, context=context, ignore_properties={"transformation", "type"})
        return ret
