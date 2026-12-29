# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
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
import contextvars
import copy
import importlib
import inspect
import pydoc
import warnings
from collections.abc import Callable
from typing import Any, Generic, TypeVar

from dace import data as dt
from dace import serialize, symbolic
from dace.dtypes import Language, ScheduleType, StorageType
from dace.memlet import Memlet
from dace.properties import DictProperty, Property, SetProperty, make_properties
from dace.sdfg import SDFG, SDFGState, dealias, infer_types, propagation
from dace.sdfg import graph as gr
from dace.sdfg import nodes as nd
from dace.sdfg import state as st
from dace.sdfg import utils as sdutil
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import ControlFlowBlock, ControlFlowRegion
from dace.sdfg.symbol_scopes import take_types_of_parent
from dace.transformation import pass_pipeline as ppl
from dace.transformation.helpers import share_out_past_leading_small_axes

PassT = TypeVar("PassT", bound=ppl.Pass)


def explicit_cf_compatible(cls: PassT) -> PassT:
    cls.__explicit_cf_compatible__ = True
    return cls


#: Packages holding the built-in transformations. Subclass discovery only sees classes whose defining
#: module was imported, so name-based deserialization has to load these first.
BUILTIN_TRANSFORMATION_PACKAGES = (
    "dace.transformation.dataflow",
    "dace.transformation.interstate",
    "dace.transformation.subgraph",
)


def load_builtin_transformations() -> None:
    """Import the packages holding the built-in transformations.

    Both the ``dace.serialize`` type registry and ``PatternTransformation`` subclass discovery are
    import-driven, so reading a saved transformation history needs these loaded -- after a bare
    ``import dace`` they are not, and the names in the history resolve to nothing. Imported here
    rather than at module level: every one of those packages imports this module.
    """
    for package in BUILTIN_TRANSFORMATION_PACKAGES:
        importlib.import_module(package)


def transformation_by_name(name: str, root: type["TransformationBase"]) -> type["TransformationBase"]:
    """Resolve the transformation class called ``name`` below ``root``, for JSON deserialization.

    An unresolved name used to surface as a bare ``StopIteration``, which the JSON reader swallowed
    into a silently dropped element; it now raises.
    """
    load_builtin_transformations()
    if root is PatternTransformation:
        candidates = root.subclasses_recursive(all_subclasses=True)
    else:
        candidates = root.subclasses_recursive()
    for cls in candidates:
        if cls.__name__ == name:
            return cls
    raise TypeError(f"Unknown {root.__name__} {name!r}: no such class in any imported module")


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

    def record(self, applied: "TransformationBase") -> None:
        """Makes this history entry state ``applied``, of its class: its properties and its match, which is what a saved
        history holds. Whatever else ``applied`` has (the SDFG, analyses its checks share) refers to graph objects,
        some of which leave the graph later, and would live as long as the history."""
        names = [prop.private_name for prop in type(applied).__properties__.values()]
        self.__dict__.update({name: applied.__dict__[name] for name in names if name in applied.__dict__})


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
    ) -> bool:
        """Returns True if this transformation can be applied on the candidate
        matched subgraph.

        :param graph: SDFGState object if this transformation is single-state, or ControlFlowRegion object
                      otherwise.
        :param expr_index: The list index from `PatternTransformation.expressions`
                           that was matched.
        :param sdfg: If `graph` is an SDFGState, its parent SDFG. Otherwise
                     should be equal to `graph`.
        :param permissive: Whether transformation should run in permissive mode.
        :return: True if the transformation can be applied.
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

    def record(self, applied: "PatternTransformation") -> None:
        super().record(applied)
        if "_subgraph_user" not in self.__dict__:  # ``apply`` may take matched nodes out: their numbers are of before
            self._subgraph_user = applied.matched_ids()
        self._sdfg = self._pipeline_results = None

    def matched_ids(self) -> dict["PatternNode", int]:
        """The match by node number, also where :meth:`setup_match` was given the nodes (``override``)."""
        if all(isinstance(matched, int) for matched in self._subgraph_user.values()):
            return dict(self._subgraph_user)
        graph = self._sdfg.cfg_list[self.cfg_id]
        if self.state_id >= 0:
            graph = graph.node(self.state_id)
        return {
            pattern: matched if isinstance(matched, int) else graph.node_id(matched)
            for pattern, matched in self._subgraph_user.items()
        }

    def apply_pattern(self, append: bool = True, annotate: bool = True) -> Any | None:
        """
        Applies this transformation on the given SDFG, using the transformation instance to find the right control flow
        graph object (based on control flow graph ID), and applying memlet propagation as necessary.

        :param append: If True, appends the transformation to the SDFG transformation history.
        :param annotate: If True, applies memlet propagation as necessary.
        :return: A transformation-defined return value, which could be used to pass analysis data out, or nothing.
        """
        entry = self._sdfg.append_transformation(self) if append else None
        tcfg = self._sdfg.cfg_list[self.cfg_id]
        tsdfg = tcfg.sdfg if not isinstance(tcfg, SDFG) else tcfg
        tgraph = tcfg.node(self.state_id) if self.state_id >= 0 else tcfg
        retval = self.apply(tgraph, tsdfg)
        if entry is not None:
            entry.record(self)  # ``apply`` may settle a property (the array ``InLocalStorage`` picks)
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
        other_ids = iter(other.subgraph.values())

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
        **where: nd.Node | ControlFlowBlock,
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
        **where: nd.Node | ControlFlowBlock,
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
        **where: nd.Node | ControlFlowBlock,
    ) -> bool:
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
        xform = transformation_by_name(json_obj["transformation"], PatternTransformation)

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
@explicit_cf_compatible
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
    def can_be_applied(self, graph: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False) -> bool:
        """Returns True if this transformation can be applied on the candidate matched subgraph.

        :param graph: SDFGState object in which the match was found.
        :param candidate: A mapping between node IDs returned from
                          ``PatternTransformation.expressions`` and the nodes in
                          ``graph``.
        :param expr_index: The list index from ``PatternTransformation.expressions``
                           that was matched.
        :param sdfg: The parent SDFG of the matched state.
        :param permissive: Whether transformation should run in permissive mode.
        :return: True if the transformation can be applied.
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
    def can_be_applied(self, graph: ControlFlowRegion, expr_index: int, sdfg: SDFG, permissive: bool = False) -> bool:
        """Returns True if this transformation can be applied on the candidate matched subgraph.

        :param graph: SDFG object in which the match was found.
        :param candidate: A mapping between node IDs returned from
                          ``PatternTransformation.expressions`` and the nodes in
                          ``graph``.
        :param expr_index: The list index from ``PatternTransformation.expressions``
                           that was matched.
        :param sdfg: The SDFG in which the match was found (equal to ``graph``).
        :param permissive: Whether transformation should run in permissive mode.
        :return: True if the transformation can be applied.
        """
        pass


T = TypeVar("T")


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


def adopt_top_level_schedule(expansion: SDFG, schedule: ScheduleType) -> None:
    """Give the ``Default`` top-level maps and library nodes of an expansion, through top-level nested SDFGs, the
    expanded node's ``schedule``: they ARE the node, not scopes nested under it. Inferred as nested, a top-level
    Einsum's BatchedMatMul was ``Sequential`` and ran its batch on one thread.

    :param expansion: the nested SDFG of an expansion.
    :param schedule: the schedule of the library node it replaces.
    """
    for block in expansion.nodes():
        if not isinstance(block, SDFGState):
            continue
        scopes = block.scope_dict()
        for inner in block.nodes():
            if scopes[inner] is not None:
                continue
            if isinstance(inner, (nd.EntryNode, nd.LibraryNode)) and inner.schedule is ScheduleType.Default:
                inner.schedule = schedule
            elif isinstance(inner, nd.NestedSDFG):
                adopt_top_level_schedule(inner.sdfg, schedule)


def share_out_no_small_axis(expansion: SDFG) -> None:
    """Give expanded ``CPU_Multicore`` maps the runtime work guard and share out their leading ``SMALL`` axes with
    the first larger one, as
    :class:`~dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes.DecideCpuParallelAxes` does
    for the maps that exist before code generation. A library node expands at code generation, after that
    pass: velocity_tendencies at one block filled each ``(nblks, nlev, nproma)`` temporary in a map shared out
    over ``nblks``, on one thread. A literal extent below ``SMALL_CONSTANT_EXTENT`` is ``SMALL`` too.

    :param expansion: the nested SDFG of an expansion, already in its parent and with its schedules inferred.
    """
    # Avoid import loop
    from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import (
        nested_loop_work,
        pinned_inner_trips,
        set_parallel_work_guard,
        small_count,
    )

    def calls_over_runs(state: SDFGState, entry: nd.MapEntry, facts: symbolic.Facts) -> bool:
        """Whether a C++ tasklet in the body of ``entry`` gets an operand of not provably few elements: a runtime call
        that walks it (``dace::reduce::seq::sum`` over a row)."""
        body = [(node, state) for node in children[state][entry]]
        for node, _ in body.copy():
            if isinstance(node, nd.NestedSDFG):
                body.extend(node.sdfg.all_nodes_recursive())
        return any(
            not small_count(edge.data.num_elements(), facts)
            for node, graph in body
            if isinstance(node, nd.Tasklet) and node.language is Language.CPP
            for edge in graph.in_edges(node)
            if not edge.data.is_empty()
        )

    resolver = st.SymbolResolver()
    children = {state: state.scope_children() for state in expansion.states()}
    candidates = [
        (node, state)
        for state in expansion.states()
        for node in state.nodes()
        if isinstance(node, nd.MapEntry) and node.map.schedule == ScheduleType.CPU_Multicore
    ]
    for entry, state in candidates:
        count = entry.map.range.num_elements() * pinned_inner_trips(entry, children[state])
        facts = resolver.facts_at(state, entry)
        # Loops the count cannot see pay for the fork at any trip count: a state scan's 32 blocks hold all iterations
        unseen = nested_loop_work(state, entry, facts) or calls_over_runs(state, entry, facts)
        if not set_parallel_work_guard(state, entry, None if unseen else count, facts):
            entry.map.schedule = ScheduleType.Sequential
            continue
        share_out_past_leading_small_axes(state, entry, resolver)


#: The expansion class that built the graph of the expansion running now, when ``expansion`` delegated to another
#: (:meth:`ExpandTransformation.delegate`); ``None`` while it builds its own.
delegated_expansion: contextvars.ContextVar = contextvars.ContextVar("delegated_expansion", default=None)


@make_properties
class ExpandTransformation(PatternTransformation):
    """
    Base class for transformations that simply expand a node into a
    subgraph, and thus needs only simple matching and replacement
    functionality. Subclasses only need to implement the method
    "expansion".

    This is an internal interface used to track the expansion of library nodes.
    """

    #: The expansion emits device code and must therefore sit INSIDE a kernel, rather than being a
    #: call host code issues. Only the expansion knows: a cub block reduce refuses to expand outside
    #: a kernel, while the device-wide reduce next to it in the same library is a host-issued call.
    #: Offloading reads this to decide whether a map around the node is a kernel or a host loop.
    runs_inside_kernel = False

    #: The expansion builds further library nodes, which ``set_fast_implementations`` must then pick
    #: implementations for too (TensorDot's TTGT emits transposes and a Gemm).
    composite = False

    #: The expansion reads ``LibraryNode.prior_operand`` from the edge it is on, so the value needs no copy into the
    #: output first.
    reads_prior_operand = False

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

    @classmethod
    def unsupported(cls, node: nd.LibraryNode, state: SDFGState, sdfg: SDFG) -> str | None:
        """Why this expansion cannot expand ``node``, or ``None``. The expansion raises on it through
        :meth:`require_supported` and the passes choosing an implementation skip an expansion that reports one."""
        return None

    @classmethod
    def require_supported(cls, node: nd.LibraryNode, state: SDFGState, sdfg: SDFG) -> None:
        reason = cls.unsupported(node, state, sdfg)
        if reason is not None:
            raise NotImplementedError(
                f"{type(node).__name__} {node.label}: {reason}; set another implementation "
                f"(available: {', '.join(type(node).implementations)})"
            )

    @classmethod
    def delegate(cls, node: nd.LibraryNode, state: SDFGState, sdfg: SDFG, *args: Any, **kwargs: Any) -> Any:
        """Expand ``node`` with this expansion from inside another expansion's ``expansion``. The result carries this
        class's environments, not the caller's: a vendor expansion falling back to its pure one links no vendor
        library, so it still builds where that library is missing."""
        result = cls.expansion(node, state, sdfg, *args, **kwargs)
        if delegated_expansion.get() is None:  # an inner delegation already named the class that built the result
            delegated_expansion.set(cls)
        return result

    def apply(self, state, sdfg, *args, **kwargs):
        node = state.node(self.subgraph[type(self)._match_node])
        before, after = list(state.predecessors(node)), list(state.successors(node))
        if isinstance(node, nd.LibraryNode):
            if node.expansions_overwrite_outputs:
                fold_outputs_through_scratch(state, sdfg, node, type(self))
            if node.prior_operand in node.in_connectors:
                from dace.libraries.blas.blas_helpers import place_prior_operand  # Avoid import loop

                place_prior_operand(node, state, in_output=not self.reads_prior_operand)
            if node.promoted_operands:
                from dace.libraries.blas.blas_helpers import promote_for_call  # Avoid import loop

                promote_for_call(node, state, type(self))
        # Read while the node is still in place: the expansion is inferred as the nested SDFG it becomes.
        enclosing = infer_types.enclosing_schedules(state, node)
        # Expansions build their graphs from strings and descriptors over the node's symbols: parse and declare those
        # at the dtypes they have at the node, scope symbols included.
        token = delegated_expansion.set(None)
        try:
            expansion = type(self).expansion(node, state, sdfg, *args, **kwargs)
            builder = delegated_expansion.get() or type(self)
        finally:
            delegated_expansion.reset(token)
        if isinstance(expansion, SDFG):
            types = state.symbols_defined_at(node)
            take_types_of_parent(expansion, types)
            # Connector names only: a type inferred for the library node (a scalar for a one-element
            # memlet) no longer holds once the connector stands for the whole container it is connected to
            # The node's symbolic properties (a BLAS alpha) may reach the expansion only through C++ code, which
            # free-symbol detection does not read: map them, so a rename of the parent's symbol reaches them too.
            expansion = state.add_nested_sdfg(
                expansion,
                dict.fromkeys(node.in_connectors),
                dict.fromkeys(node.out_connectors),
                symbol_mapping={s: s for s in sorted(node.free_symbols)},
                name=node.name,
                debuginfo=node.debuginfo,
                defined_symbols=types,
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

        expansion.environments = copy.copy({a.full_class_path() for a in builder.environments})
        # A node without edges (e.g., a standalone barrier) would otherwise only be added by the edges moved below
        if expansion not in state.nodes():
            state.add_node(expansion)
        sdutil.change_edge_dest(state, node, expansion)
        sdutil.change_edge_src(state, node, expansion)
        state.remove_node(node)
        # Copies of operands and results that were put around the node keep its order
        sdutil.order_inserted_nodes(state, expansion, before, after)

        # Fix nested schedules and aliasing
        if isinstance(expansion, nd.NestedSDFG):
            dealias.integrate_nested_sdfg(expansion.sdfg)
            adopt_top_level_schedule(expansion.sdfg, node.schedule)
            infer_types.set_default_schedule_and_storage_types(expansion.sdfg, [*enclosing, node.schedule], True)
            share_out_no_small_axis(expansion.sdfg)

        if isinstance(expansion, nd.NestedSDFG) and isinstance(node, nd.LibraryNode):
            if not is_devicelevel_gpu(sdfg, state, expansion):
                load_kernel_operands(expansion.sdfg, node.host_or_device_connectors)

        type(self).postprocessing(sdfg, state, expansion)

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


def runs_on_each_thread(state: SDFGState, node: nd.LibraryNode) -> bool:
    """Whether every thread runs ``node``, which is in a GPU kernel, for itself: under a thread-block map, in a kernel
    with a grid barrier, with an output in the thread's registers, or as a ``Sequential`` node of a kernel without
    thread-block maps."""
    from dace.libraries.standard.block_reduce import THREAD_LEVEL_SCHEDULES, enclosing_maps  # Avoid import loops
    from dace.libraries.standard.nodes.sync import in_grid_synchronized_kernel

    if any(entry.map.schedule in THREAD_LEVEL_SCHEDULES for entry in enclosing_maps(node, state)):
        return True
    if in_grid_synchronized_kernel(state.sdfg, state, node):
        return True
    outputs = [state.sdfg.arrays[edge.data.data] for edge in state.out_edges(node) if not edge.data.is_empty()]
    if any(desc.storage == StorageType.Register for desc in outputs):
        return True
    levels = infer_types.enclosing_schedules(state, node)
    return node.schedule is ScheduleType.Sequential and ScheduleType.GPU_ThreadBlock in levels


def kernel_scratch_storage(sdfg: SDFG, scratch: dt.Data, on_each_thread: bool) -> StorageType:
    """The storage of ``scratch`` that a node in a GPU kernel fills: registers for a thread's own result, and memory
    that the block shares for one its threads fill together. Shared memory is bounded, so a larger scratch is
    ``GPU_Global``, of which ``MoveArrayOutOfKernel`` gives each block its slice."""
    from dace.codegen.common import gpu_max_static_shared_memory  # Avoid import loop

    if on_each_thread:
        return StorageType.Register
    size = scratch.total_size_in_bytes
    if symbolic.issymbolic(size, sdfg.constants):
        return StorageType.GPU_Global
    fits = symbolic.evaluate(size, sdfg.constants) <= gpu_max_static_shared_memory()
    return StorageType.GPU_Shared if fits else StorageType.GPU_Global


def fold_outputs_through_scratch(
    state: SDFGState, sdfg: SDFG, node: nd.LibraryNode, expansion: type[ExpandTransformation]
) -> None:
    """Lets ``node`` write a scratch container for each output that has a write-conflict resolution, and folds it into
    the output with a map: ``C = C (+) (alpha * A @ B + beta * D)``, with ``D`` the value on ``node.prior_operand``.
    In a GPU kernel, ``node`` and the map either run on each thread or are both split over the threads of the block. If
    ``expansion``, which is about to replace ``node``, is a block collective, the map takes the collective's lanes.

    :raises ValueError: If ``beta`` scales the old value of the output itself, with no edge that gives it. The resolution
                        folds that value too, and nothing says whether it counts once or twice.
    :raises NotImplementedError: If a block collective would run on each thread for itself.
    """
    folded = [e for e in state.out_edges(node) if e.data.wcr is not None]
    scales_output = "_beta" in node.in_connectors or not symbolic.equal_valued(0, getattr(node, "beta", 0))
    if folded and scales_output and node.prior_operand not in node.in_connectors:
        raise ValueError(
            f"{node.label}: beta scales the output {folded[0].data.data}, whose write-conflict resolution "
            f"{folded[0].data.wcr} folds the same old value; use one of the two"
        )
    from dace.libraries.standard import block_reduce  # Avoid import loop

    in_kernel = bool(folded) and is_devicelevel_gpu(sdfg, state, node)
    # Read before the first map enters the kernel, which makes thread blocks of it
    collective = in_kernel and any(
        node.implementations.get(key) is expansion for key in block_reduce.GPU_BLOCK_IMPLEMENTATIONS
    )
    on_each_thread = in_kernel and runs_on_each_thread(state, node)
    if collective and on_each_thread:
        raise NotImplementedError(
            f"{node.label}: a block collective cannot run on each thread for itself; use the pure implementation"
        )
    if in_kernel:
        node.schedule = ScheduleType.Sequential if on_each_thread else ScheduleType.GPU_ThreadBlock
    for edge in folded:
        desc = sdfg.arrays[edge.data.data]
        shape = edge.data.subset.size()
        on_device = desc.storage == StorageType.GPU_Global
        schedule = ScheduleType.GPU_Device if on_device else ScheduleType.Default
        name, scratch = sdfg.add_transient(
            f"{edge.data.data}_unfolded", shape, desc.dtype, storage=desc.storage, find_new_name=True
        )
        if in_kernel:
            scratch.storage, schedule = kernel_scratch_storage(sdfg, scratch, on_each_thread), node.schedule
        held = state.add_access(name)
        state.add_edge(node, edge.src_conn, held, None, Memlet.from_array(name, scratch))
        params = [f"__fold{i}" for i in range(len(shape))]
        ranges = {p: f"0:{symbolic.symstr(size)}" for p, size in zip(params, shape)}
        entries, exits = [], []
        if collective:
            lanes, lanes_exit = block_reduce.add_block_lane_map(state, f"{node.label}_fold_lanes")
            entries, exits, schedule = [lanes], [lanes_exit], ScheduleType.Sequential
            (lane,), width = lanes.map.params, lanes.map.range.num_elements()
            ranges[params[-1]] = f"{lane}:{symbolic.symstr(shape[-1])}:{width}"
        entry, exit_node = state.add_map(f"{node.label}_fold", ranges, schedule=schedule)
        entries, exits = [*entries, entry], [exit_node, *exits]
        tasklet = state.add_tasklet(f"{node.label}_fold", {"inp"}, {"out"}, "out = inp")
        state.add_memlet_path(held, *entries, tasklet, dst_conn="inp", memlet=Memlet(f"{name}[{', '.join(params)}]"))
        position = ", ".join(
            f"{symbolic.symstr(begin)} + {p} * {symbolic.symstr(step)}"
            for p, (begin, _, step) in zip(params, edge.data.subset.ndrange())
        )
        written = Memlet(f"{edge.data.data}[{position}]", wcr=edge.data.wcr, wcr_nonatomic=edge.data.wcr_nonatomic)
        state.add_memlet_path(tasklet, *exits, edge.dst, src_conn="out", dst_conn=edge.dst_conn, memlet=written)
        state.remove_edge(edge)


def load_kernel_operands(nsdfg: SDFG, connectors: frozenset[str]) -> None:
    """Loads each host array on ``connectors`` (``LibraryNode.host_or_device_connectors``) that a GPU kernel of the
    expansion ``nsdfg`` reads into a host scalar first: a kernel dereferences an array, and takes a scalar by value."""
    for name in sorted(connectors):
        desc = nsdfg.arrays.get(name)
        if not isinstance(desc, dt.Array) or desc.storage == StorageType.GPU_Global:
            continue
        reads = [(state, node) for state in nsdfg.states() for node in state.data_nodes() if node.data == name]
        if not any(
            is_devicelevel_gpu(nsdfg, state, leaf.dst)
            for state, node in reads
            for edge in state.out_edges(node)
            for leaf in state.memlet_tree(edge).leaves()
        ):
            continue
        value, _ = nsdfg.add_scalar(f"{name}_value", desc.dtype, transient=True, find_new_name=True)
        states = list(nsdfg.states())
        load = nsdfg.add_state_before(nsdfg.start_block, f"{name}_load", is_start_block=True)
        load.add_nedge(load.add_read(name), load.add_write(value), Memlet(f"{name}[0]"))
        for state in states:
            for edge in state.edges():
                if edge.data.data == name:
                    edge.data.data = value
        for _, node in reads:
            node.data = value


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

    def can_be_applied(self, sdfg: SDFG, subgraph: gr.SubgraphView) -> bool:
        """
        Tries to match the transformation on a given subgraph, returning
        ``True`` if this transformation can be applied.

        :param sdfg: The SDFG that includes the subgraph.
        :param subgraph: The SDFG or state subgraph to try to apply the
                         transformation on.
        :return: True if the subgraph can be transformed, or False otherwise.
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
    def can_be_applied_to(cls, sdfg: SDFG, *where: nd.Node | SDFGState | gr.SubgraphView, **options: Any) -> bool:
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
        xform = transformation_by_name(json_obj["transformation"], SubgraphTransformation)

        # Reconstruct transformation
        ret = xform()
        ret.setup_match(json_obj.get("subgraph", {}), json_obj.get("cfg_id", 0), json_obj.get("state_id", 0))
        context = context or {}
        context["transformation"] = ret
        serialize.set_properties_from_json(ret, json_obj, context=context, ignore_properties={"transformation", "type"})
        return ret


def _make_function_blocksafe(cls: ppl.Pass, function_name: str, get_sdfg_arg: Callable[[Any], SDFG | None]):
    if hasattr(cls, function_name):
        vanilla_method = getattr(cls, function_name)

        def blocksafe_wrapper(tgt, *args, **kwargs):
            if isinstance(tgt, SDFG):
                sdfg = tgt
            elif kwargs and "sdfg" in kwargs:
                sdfg = kwargs["sdfg"]
            else:
                sdfg = get_sdfg_arg(tgt, *args)
            if sdfg and isinstance(sdfg, SDFG):
                root_sdfg: SDFG = sdfg.cfg_list[0]
                if not root_sdfg.using_explicit_control_flow:
                    return vanilla_method(tgt, *args, **kwargs)
                else:
                    warnings.warn(
                        "Skipping "
                        + function_name
                        + " from "
                        + cls.__name__
                        + " due to incompatibility with experimental control flow blocks"
                    )

        setattr(cls, function_name, blocksafe_wrapper)


def _subgraph_transformation_extract_sdfg_arg(*args) -> SDFG:
    subgraph = args[1]
    if isinstance(subgraph, SDFG):
        return subgraph
    elif isinstance(subgraph, SDFGState):
        return subgraph.sdfg
    elif isinstance(subgraph, gr.SubgraphView):
        if isinstance(subgraph.graph, SDFGState):
            return subgraph.graph.sdfg
        elif isinstance(subgraph.graph, SDFG):
            return subgraph.graph
        raise TypeError(f'Unrecognized graph type "{type(subgraph.graph).__name__}"')
    raise TypeError(f'Unrecognized graph type "{type(subgraph).__name__}"')


def single_level_sdfg_only(cls: PassT) -> PassT:

    for function_name in ["apply_pass", "apply_to"]:
        _make_function_blocksafe(cls, function_name, lambda *args: args[1])

    if issubclass(cls, SubgraphTransformation):
        _make_function_blocksafe(cls, "apply", lambda *args: args[1])
        _make_function_blocksafe(cls, "can_be_applied", lambda *args: args[1])
        _make_function_blocksafe(cls, "setup_match", _subgraph_transformation_extract_sdfg_arg)
    elif issubclass(cls, ppl.StatePass):
        _make_function_blocksafe(cls, "apply", lambda *args: args[1].sdfg)
    elif issubclass(cls, ppl.ScopePass):
        _make_function_blocksafe(cls, "apply", lambda *args: args[2].sdfg)
    else:
        _make_function_blocksafe(cls, "apply", lambda *args: args[2])
        _make_function_blocksafe(cls, "can_be_applied", lambda *args: args[3])
        _make_function_blocksafe(cls, "setup_match", lambda *args: args[1])

    if issubclass(cls, PatternTransformation):
        _make_function_blocksafe(cls, "apply_pattern", lambda *args: args[0]._sdfg)

    return cls
