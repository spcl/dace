# Copyright 2019-2022 ETH Zurich and the DaCe authors. All rights reserved.
"""
API for SDFG analysis and manipulation Passes, as well as Pipelines that contain multiple dependent passes.
"""

import inspect
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import Flag, auto
from typing import Any, Union

from dace import properties, serialize
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import graph as gr
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion


def unique_dependencies(passes: Iterable["Pass"]) -> list[Union[type["Pass"], "Pass"]]:
    """
    Collects the dependencies of the given passes, preserving their listed order and removing duplicates.

    :param passes: An iterable of passes whose ``depends_on`` results should be combined.
    :return: A list of the combined dependencies, in order and without duplicates.
    """
    deps = []
    for p in passes:
        deps.extend(p.depends_on())
    return list(dict.fromkeys(deps))  # Remove duplicates while preserving order


class Modifies(Flag):
    """
    Specifies which elements of an SDFG have been modified by a Pass/Transformation.
    This is used when deciding whether to rerun certain Passes for SDFG analysis.
    Note that this is a Python ``Flag``, which means values such as ``Memlets | Symbols`` are allowed.
    """

    Nothing = 0  #: Nothing was modified
    Descriptors = auto()  #: Data descriptors (e.g., arrays, streams) and their properties were modified
    Symbols = auto()  #: Symbols were modified
    States = auto()  #: The number of SDFG states and their connectivity (not their contents) were modified
    InterstateEdges = auto()  #: Contents (conditions/assignments) or existence of inter-state edges were modified
    AccessNodes = auto()  #: Access nodes' existence or properties were modified
    Scopes = auto()  #: Scopes (e.g., Map, Consume, Pipeline) or associated properties were created/removed/modified
    Tasklets = auto()  #: Tasklets were created/removed or their contents were modified
    NestedSDFGs = auto()  #: SDFG nesting structure or properties of NestedSDFG nodes were modified
    Memlets = auto()  #: Memlets' existence, contents, or properties were modified
    RegionCode = auto()  #: Conditions of branches, or conditions and ranges of loops, were modified
    Nodes = (
        AccessNodes | Scopes | Tasklets | NestedSDFGs
    )  #: Modification of any dataflow node (contained in an SDFG state) was made
    Edges = InterstateEdges | Memlets  #: Any edge (memlet or inter-state) was modified
    CFG = (
        States | InterstateEdges | RegionCode
    )  #: A CFG (any level) was modified (connectivity or number of control flow blocks, but not their contents)
    Everything = (
        Descriptors | Symbols | CFG | Nodes | Memlets
    )  #: Modification to arbitrary parts of SDFGs (nodes, edges, or properties)


@properties.make_properties
class Pass:
    """
    An SDFG analysis or manipulation that registers as part of the SDFG history. Classes that extend ``Pass`` can be
    used for optimization purposes, to collect data on an entire SDFG, for cleanup, or other uses. Pattern-matching
    transformations, as well as the SDFG simplification process, extend Pass.
    Passes may depend on each other through a ``Pipeline`` object, which will ensure dependencies are met and that
    passes do not run redundantly.

    A Pass is defined by one main method: ``apply_pass``. This method receives the SDFG to manipulate/analyze, as well
    as the previous ``Pipeline`` results, if run in the context of a pipeline. The other three, pipeline-related
    methods are:
    * ``depends_on``: Which other passes this pass requires
    * ``modifies``: Which elements of the SDFG does this Pass modify (used to avoid re-applying when unnecessary)
    * ``should_reapply``: Given the modified elements of the SDFG, should this pass be rerun?

    A pass may also override ``modified_elements``, if its return value tells which elements it modified this time.

    :seealso: Pipeline
    """

    CATEGORY: str = "Helper"

    #: Set to True by the ``dace.transformation.explicit_cf_compatible`` decorator
    __explicit_cf_compatible__: bool = False

    def depends_on(self) -> list[Union[type["Pass"], "Pass"]]:
        """
        If in the context of a ``Pipeline``, which other Passes need to run first.

        :return: A list of Pass subclasses or objects that need to run prior to this Pass.
        """
        return []

    def modifies(self) -> Modifies:
        """
        Which elements of the SDFG (e.g., memlets, state structure) are modified by this pass, if run successfully.

        :return: A ``Modifies`` set of flags of modified elements.
        """
        raise NotImplementedError

    def modified_elements(self, pass_retval: Any) -> Modifies:
        """
        Which elements of the SDFG were modified by the last application of this pass. While ``modifies`` returns
        everything that the pass may modify, this method can be more precise, so that a ``Pipeline`` reapplies fewer
        passes. It is called directly after the pass was applied, and only if the pass did not return None.

        :param pass_retval: The return value from applying this pass.
        :return: A ``Modifies`` set of flags of modified elements, by default everything that the pass may modify.
        """
        return self.modifies()

    def should_reapply(self, modified: Modifies) -> bool:
        """
        In the context of a ``Pipeline``, queries whether this Pass should be rerun after other passes have run
        and modified the SDFG. If this method returns False, applying the pass again must not have an effect (or, if
        the pass is an analysis, must return the same result).

        :param modified: Flags specifying which elements of the SDFG were modified.
        :return: True if this Pass should be rerun when the given elements are modified.
        """
        raise NotImplementedError

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> Any | None:
        """
        Applies the pass to the given SDFG.

        :param sdfg: The SDFG to apply the pass to.
        :param pipeline_results: If in the context of a ``Pipeline``, a dictionary that is populated with prior Pass
                                 results as ``{Pass subclass name: returned object from pass}``. If not run in a
                                 pipeline, an empty dictionary is expected.
        :return: Some object if pass was applied, or None if nothing changed.
        """
        raise NotImplementedError

    def report(self, pass_retval: Any) -> str | None:
        """
        Returns a user-readable string report based on the results of this pass.

        :param pass_retval: The return value from applying this pass.
        :return: A string with the user-readable report, or None if nothing to report.
        """
        return None

    def to_json(self, parent=None) -> dict[str, Any]:
        props = serialize.all_properties_to_json(self)
        return {"type": "Pass", "transformation": type(self).__name__, "CATEGORY": type(self).CATEGORY, **props}

    @staticmethod
    def from_json(json_obj: dict[str, Any], context: dict[str, Any] = None) -> "Pass":
        pss = next(ext for ext in Pass.subclasses_recursive() if ext.__name__ == json_obj["transformation"])

        # Reconstruct the pass.
        ret = pss()
        context = context or {}
        context["transformation"] = ret
        serialize.set_properties_from_json(ret, json_obj, context=context, ignore_properties={"transformation", "type"})
        return ret

    @classmethod
    def subclasses_recursive(cls) -> set[type["Pass"]]:
        """
        Returns all subclasses of this class, including subclasses of subclasses.
        """
        subclasses = set(cls.__subclasses__())
        subsubclasses = set()
        for sc in subclasses:
            subsubclasses.update(sc.subclasses_recursive())

        # Ignore abstract classes.
        result = subclasses | subsubclasses
        result = {sc for sc in result if not inspect.isabstract(sc)}

        return result

    def set_opts(self, opts: dict[str, Any]) -> None:
        pass_pattern = self.__class__.__name__ + "."
        for opt_name in opts:
            if not opt_name.startswith(pass_pattern):
                continue
            attr_name = opt_name[len(pass_pattern) :]
            assert hasattr(self, attr_name), (
                f"Tried to set attribute '{attr_name}' on a '{self.__class__.__name__}' instance, but that option is unknown."
            )
            setattr(self, attr_name, opts[opt_name])


@properties.make_properties
class VisitorPass(Pass):
    """
    A simple type of Pass that provides a Python visitor object on an SDFG. Used for either analyzing an SDFG or
    modifying properties of existing elements (rather than their graph structure). Applying a visitor pass on an
    SDFG would call ``visit_<ElementType>`` methods on the SDFG elements with the element, its parent, and previous
    pipeline results, if in the context of a ``Pipeline``.

    For example:

    .. code-block:: python

        class HasWriteConflicts(VisitorPass):
            def __init__(self):
                self.found_wcr = False

            def visit_Memlet(self, memlet: dace.Memlet, parent: dace.SDFGState, pipeline_results: Dict[str, Any]):
                if memlet.wcr:
                    self.found_wcr = True

                    # If a value is returned, a dictionary key will be filled with the visited object and the value
                    return memlet.wcr

        wcr_checker = HasWriteConflicts()
        memlets_with_wcr = wcr_checker.apply_pass(sdfg, {})
        print('SDFG has write-conflicted memlets:', wcr_checker.found_wcr)
        print('Memlets:', memlets_with_wcr)
    """

    CATEGORY: str = "Helper"

    def generic_visit(self, element: Any, parent: Any, pipeline_results: dict[str, Any]) -> Any:
        """
        A default method that is called for elements that do not have a special visitor.

        :param element: The element to visit.
        :param parent: The parent of the visited element (e.g., SDFGState for dataflow elements, SDFG for SDFGStates).
        :param pipeline_results: If in the context of a ``Pipeline``, a dictionary that is populated with prior Pass
                            results as ``{Pass subclass name: returned object from pass}``. If not run in a
                            pipeline, an empty dictionary is expected.
        """
        return None

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[Any, Any] | None:
        """
        Visits the given SDFG recursively, calling defined ``visit_*`` methods for each element.

        :param sdfg: The SDFG to recursively visit.
        :param pipeline_results: If in the context of a ``Pipeline``, a dictionary that is populated with prior Pass
                                 results as ``{Pass subclass name: returned object from pass}``. If not run in a
                                 pipeline, an empty dictionary is expected.
        :return: A dictionary of ``{element: return value}`` for visited elements with a non-None return value, or None
                 if nothing was returned.
        """
        results = {}
        for node, parent in sdfg.all_nodes_recursive():
            # Visit node (SDFGState, AccessNode, ...)
            f = getattr(self, f"visit_{type(node).__name__}", self.generic_visit)
            res = f(node, parent, pipeline_results)
            if res is not None:
                results[node] = res
        for edge, parent in sdfg.all_edges_recursive():
            # Visit edge (Edge, MultiConnectorEdge)
            f = getattr(self, f"visit_{type(edge).__name__}", self.generic_visit)
            res = f(edge, parent, pipeline_results)
            if res is not None:
                results[edge] = res

            # Visit edge data (Memlet, InterstateEdge)
            f = getattr(self, f"visit_{type(edge.data).__name__}", self.generic_visit)
            res = f(edge.data, parent, pipeline_results)
            if res is not None:
                results[edge.data] = res

        if not results:
            return None
        return results


@properties.make_properties
class StatePass(Pass):
    """
    A specialized Pass type that applies to each SDFG state separately. Such a pass is realized by implementing the
    ``apply`` method, which accepts a single state.

    :see: Pass
    """

    CATEGORY: str = "Helper"

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[SDFGState, Any | None] | None:
        """
        Applies the pass to states of the given SDFG by calling ``apply`` on each state.

        :param sdfg: The SDFG to apply the pass to.
        :param pipeline_results: If in the context of a ``Pipeline``, a dictionary that is populated with prior Pass
                                 results as ``{Pass subclass name: returned object from pass}``. If not run in a
                                 pipeline, an empty dictionary is expected.
        :return: A dictionary of ``{state: return value}`` for visited states with a non-None return value, or None
                 if nothing was returned.
        """
        result = {}
        for sd in sdfg.all_sdfgs_recursive():
            for state in sd.nodes():
                retval = self.apply(state, pipeline_results)
                if retval is not None:
                    result[state] = retval

        if not result:
            return None
        return result

    def apply(self, state: SDFGState, pipeline_results: dict[str, Any]) -> Any | None:
        """
        Applies this pass on the given state.

        :param state: The SDFG state to apply the pass to.
        :param pipeline_results: If in the context of a ``Pipeline``, a dictionary that is populated with prior Pass
                                 results as ``{Pass subclass name: returned object from pass}``. If not run in a
                                 pipeline, an empty dictionary is expected.
        :return: Some object if pass was applied, or None if nothing changed.
        """
        raise NotImplementedError


@properties.make_properties
class ControlFlowRegionPass(Pass):
    """
    A specialized Pass type that applies to each control flow region separately, buttom up. Such a pass is realized by
    implementing the ``apply`` method, which accepts a single control flow region, and assumes the pass was already
    applied to each control flow region nested inside of that.

    :see: Pass
    """

    CATEGORY: str = "Helper"

    apply_to_conditionals = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="Whether or not to apply to conditional blocks. If false, do "
        "not apply to conditional blocks, but only their children.",
    )
    top_down = properties.Property(
        dtype=bool,
        default=False,
        category="Parameters",
        desc="Whether or not to apply top down (i.e., parents before children)",
    )

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[int, Any | None] | None:
        """
        Applies the pass to control flow regions of the given SDFG by calling ``apply`` on each region.

        :param sdfg: The SDFG to apply the pass to.
        :param pipeline_results: If in the context of a ``Pipeline``, a dictionary that is populated with prior Pass
                                 results as ``{Pass subclass name: returned object from pass}``. If not run in a
                                 pipeline, an empty dictionary is expected.
        :return: A dictionary of ``{cfg_id: return value}`` for visited regions with a non-None return value, or None
                 if nothing was returned.
        """
        results: list[tuple[ControlFlowRegion, Any]] = []
        for region in sdfg.all_control_flow_regions(recursive=True, parent_first=self.top_down):
            if isinstance(region, ConditionalBlock) and not self.apply_to_conditionals:
                continue
            retval = self.apply(region, pipeline_results)
            if retval is not None:
                results.append((region, retval))

        if not results:
            return None
        # The pass may add and remove regions, so the IDs are only known at the end
        return {region.cfg_id: retval for region, retval in results}

    def apply(self, region: ControlFlowRegion, pipeline_results: dict[str, Any]) -> Any | None:
        """
        Applies this pass on the given control flow region.

        :param state: The control flow region to apply the pass to.
        :param pipeline_results: If in the context of a ``Pipeline``, a dictionary that is populated with prior Pass
                                 results as ``{Pass subclass name: returned object from pass}``. If not run in a
                                 pipeline, an empty dictionary is expected.
        :return: Some object if pass was applied, or None if nothing changed.
        """
        raise NotImplementedError


@properties.make_properties
class ScopePass(Pass):
    """
    A specialized Pass type that applies to each scope (e.g., Map, Consume, Pipeline) separately. Such a pass is
    realized by implementing the ``apply`` method, which accepts a scope entry node and its parent SDFG state.

    :see: Pass
    """

    CATEGORY: str = "Helper"

    def apply_pass(
        self,
        sdfg: SDFG,
        pipeline_results: dict[str, Any],
    ) -> dict[nodes.EntryNode, Any | None] | None:
        """
        Applies the pass to the scopes of the given SDFG by calling ``apply`` on each scope entry node.

        :param sdfg: The SDFG to apply the pass to.
        :param pipeline_results: If in the context of a ``Pipeline``, a dictionary that is populated with prior Pass
                                 results as ``{Pass subclass name: returned object from pass}``. If not run in a
                                 pipeline, an empty dictionary is expected.
        :return: A dictionary of ``{entry node: return value}`` for visited scopes with a non-None return value, or None
                 if nothing was returned.
        """
        result = {}
        for node, state in sdfg.all_nodes_recursive():
            if not isinstance(node, nodes.EntryNode):
                continue
            retval = self.apply(node, state, pipeline_results)
            if retval is not None:
                result[node] = retval

        if not result:
            return None
        return result

    def apply(self, scope: nodes.EntryNode, state: SDFGState, pipeline_results: dict[str, Any]) -> Any | None:
        """
        Applies this pass on the given scope.

        :param scope: The entry node of the scope to apply the pass to.
        :param state: The parent SDFG state of the given scope.
        :param pipeline_results: If in the context of a ``Pipeline``, a dictionary that is populated with prior Pass
                                 results as ``{Pass subclass name: returned object from pass}``. If not run in a
                                 pipeline, an empty dictionary is expected.
        :return: Some object if pass was applied, or None if nothing changed.
        """
        raise NotImplementedError


@dataclass
@properties.make_properties
class Pipeline(Pass):
    """
    A pass pipeline contains multiple, potentially dependent Pass objects, and applies them in order. Each contained
    pass may depend on other (e.g., analysis) passes, which the Pipeline avoids rerunning depending on which elements
    were modified by applied passes. An example of a built-in pipeline is the SimplifyPass, which runs multiple
    complexity reduction passes and may reuse data across them. Prior results of applied passes are contained in
    the ``pipeline_results`` argument to ``apply_pass``, which can be used to access previous return values of Passes.

    A Pipeline in itself is a type of a Pass, so it can be arbitrarily nested in another Pipelines. Its dependencies
    and modified elements are unions of the contained Pass objects.

    Creating a Pipeline can be performed by instantiating the object with a list of Pass objects, or by extending the
    pipeline class (e.g., if pipeline order should be modified). The return value of applying a pipeline is a
    dictionary whose keys are the Pass subclass names and values are the return values of each pass. Example use:

    .. code-block:: python

        my_simplify = Pipeline([ScalarToSymbolPromotion(integers_only=False), ConstantPropagation()])
        results = my_simplify.apply_pass(sdfg, {})
        print('Promoted scalars:', results['ScalarToSymbolPromotion'])

    """

    CATEGORY: str = "Helper"

    passes = properties.ListProperty(
        element_type=Pass, default=[], category="(Debug)", desc="List of passes that this pipeline contains"
    )

    def __init__(self, passes: list[Pass]):
        self.passes = []
        self._pass_names = {type(p).__name__ for p in passes}
        self.passes.extend(passes)

        # Add missing Pass dependencies
        self._add_dependencies(passes)

        self._depgraph: gr.OrderedDiGraph[Pass, None] | None = None

        # Keep track of what is modified as the pipeline is executing
        self._modified: Modifies = Modifies.Nothing  # By the pass that is currently applied
        self._total_modified: Modifies = Modifies.Nothing  # By all passes, since the pipeline was applied

        # What was modified since each pass was last applied:
        # * Whenever a pass is applied, it is set to Nothing (as nothing was modified yet)
        # * As other passes apply, all existing passes union with what the current pass modified
        # This allows us to check, for each pass, whether it (and its dependencies) should reapply since it was last
        # applied.
        self._applied_passes: dict[Pass, Modifies] = {}

    def _add_dependencies(self, passes: list[Pass]):
        """
        Verifies pass uniqueness in pipeline and adds missing dependencies from ``depends_on`` of each pass.

        :param passes: The passes to add dependencies for.
        """
        unique_pass_types = {type(p) for p in passes}
        check_if_unique: set[type[Pass]] = unique_pass_types

        if len(check_if_unique) != len(passes):
            pass_types = [type(p) for p in passes]
            dups = {x for x in pass_types if pass_types.count(x) > 1}
            raise NameError(
                "Duplicate pass types found in pipeline. Please use unique Pass type objects within one "
                f"Pipeline. Duplicates: {dups}"
            )

        # Traverse pass dependencies until there is nothing to visit
        passes_to_check = passes
        while len(passes_to_check) > 0:
            new_passes = []
            for p in passes_to_check:
                deps = p.depends_on()
                for dep in deps:
                    # If an object dependency is given, make sure it is unique so that dictionary works
                    if isinstance(dep, Pass):
                        if type(dep) in check_if_unique:
                            raise NameError(
                                f'Duplicate dependency passes given: "{type(dep).__name__}" is a Pass object dependency '
                                "that is already a dependency of a pass or used directly in the pipeline. Please use a "
                                "class instead of an object in the `depends_on` method."
                            )

                        check_if_unique.add(type(dep))
                        self.passes.append(dep)
                        new_passes.append(dep)
                    elif isinstance(dep, type):
                        if dep not in check_if_unique:
                            check_if_unique.add(dep)
                            dep_obj = dep()  # Construct Pass object from type
                            self.passes.append(dep_obj)
                            new_passes.append(dep_obj)
                    else:
                        raise TypeError(f"Invalid pass type {type(dep).__name__} given to pipeline")
            passes_to_check = new_passes

    def modifies(self) -> Modifies:
        """
        Which elements of the SDFG (e.g., memlets, state structure) are modified by this pipeline, if run successfully.
        Computed as the union of all modified elements of each pass in the pipeline.

        :return: A ``Modifies`` set of flags of modified elements.
        """
        result = Modifies.Nothing
        for p in self.passes:
            result |= p.modifies()

        return result

    def modified_elements(self, pass_retval: Any) -> Modifies:
        """
        Which elements of the SDFG were modified by the last application of this pipeline, i.e., by the passes that
        were applied. Pipelines that modify the SDFG outside of their passes must add those elements.
        """
        return self._total_modified

    def should_reapply(self, modified: Modifies) -> bool:
        return any(p.should_reapply(modified) for p in self.passes)

    def depends_on(self) -> list[type[Pass] | Pass]:
        """
        Which other passes need to run before this pipeline. Dependencies that the pipeline contains (by default, all
        of them) are not included: it applies those itself.

        :return: A list of Pass subclasses or objects that need to run prior to this pipeline.
        """
        contained = {type(p) for p in self.passes}
        return [
            dep
            for dep in unique_dependencies(self.passes)
            if (type(dep) if isinstance(dep, Pass) else dep) not in contained
        ]

    def _make_dependency_graph(self) -> gr.OrderedDiGraph:
        """
        Makes an ordered dependency graph out of the passes in the pipeline to traverse when applying.
        """
        result = gr.OrderedDiGraph()
        ptype_to_pass = {type(p): p for p in self.passes}

        for p in self.passes:
            if p not in result._nodes:
                result.add_node(p)
            for dep in p.depends_on():
                # If a type, find it in self._passes
                if isinstance(dep, type):
                    dep = ptype_to_pass[dep]
                result.add_edge(dep, p)

        return result

    def pass_order(self) -> Iterable[Pass]:
        """
        The order in which the pipeline applies its passes. The dependencies of a pass are applied before it if they
        have not been applied yet or need to be reapplied, regardless of their own place in this order.
        Note that this method may be overridden by subclasses to modify pass order.

        :return: The passes to apply, by default in a topological order of the dependency graph.
        """
        return sdutil.dfs_topological_sort(self._depgraph)

    def iterate_over_passes(self, sdfg: SDFG) -> Iterator[Pass]:
        """
        Iterates over passes in the pipeline, potentially multiple times based on which elements were modified
        in the pass.
        Note that this method may be overridden by subclasses to modify pass order.

        :param sdfg: The SDFG on which the pipeline is currently being applied
        """
        # Lazily create dependency graph
        if self._depgraph is None:
            self._depgraph = self._make_dependency_graph()

        applied_passes = self._applied_passes

        def reapply_recursive(p: Pass):
            """Reapply pass dependencies in a recursive fashion."""
            # If pass should not reapply, skip
            if p in applied_passes and not p.should_reapply(applied_passes[p]):
                return

            # Check dependencies first
            for dep in self._depgraph.predecessors(p):
                yield from reapply_recursive(dep)

            yield p

        # Traverse passes in order and for every pass, check if modified elements require reapplying dependencies
        for p in self.pass_order():
            p: Pass

            # If pass was visited (applied) and it (or any of its dependencies) needs reapplication
            for pass_to_apply in reapply_recursive(p):
                # Reset modified elements, yield pass, update the other applied passes with what changed
                self._modified = Modifies.Nothing

                yield pass_to_apply

                if self._modified != Modifies.Nothing:
                    self._total_modified |= self._modified
                    for old_pass in applied_passes.keys():
                        applied_passes[old_pass] |= self._modified
                applied_passes[pass_to_apply] = Modifies.Nothing

    def apply_subpass(self, sdfg: SDFG, p: Pass, state: dict[str, Any]) -> Any | None:
        """
        Apply a pass from the pipeline. This method is meant to be overridden by subclasses.

        :param sdfg: The SDFG to apply the pass to.
        :param p: The pass to apply.
        :param state: The pipeline results state.
        :return: The pass return value.
        """
        return p.apply_pass(sdfg, state)

    def subpass_modified_elements(self, p: Pass, pass_retval: Any) -> Modifies:
        """
        Which elements were modified by a pass of the pipeline. Pipelines that change the return value of passes in
        ``apply_subpass`` also need to override this method.

        :param p: The pass that was applied.
        :param pass_retval: The return value of ``apply_subpass``, which is not None.
        :return: A ``Modifies`` set of flags of modified elements.
        """
        return p.modified_elements(pass_retval)

    def _reset_modified(self) -> None:
        """Forgets which passes were applied, as the SDFG may have been modified by others since then."""
        self._modified = Modifies.Nothing
        self._total_modified = Modifies.Nothing
        self._applied_passes = {}

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, Any] | None:
        self._reset_modified()
        return self._apply_passes(sdfg, pipeline_results)

    def _apply_passes(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, Any] | None:
        """Applies the passes in the pipeline that were not applied yet or need to be reapplied."""
        state = pipeline_results
        retval = {}
        self._modified = Modifies.Nothing
        for p in self.iterate_over_passes(sdfg):
            r = self.apply_subpass(sdfg, p, state)
            if r is not None:
                state[type(p).__name__] = r
                retval[type(p).__name__] = r
                self._modified = self.subpass_modified_elements(p, r)

        if retval:
            return retval
        return None

    def to_json(self, parent=None) -> dict[str, Any]:
        props = serialize.all_properties_to_json(self)
        return {"type": "Pipeline", "transformation": type(self).__name__, "CATEGORY": type(self).CATEGORY, **props}


@properties.make_properties
class FixedPointPipeline(Pipeline):
    """
    A special type of Pipeline that applies its ``Pass`` objects in repeated succession until they all stop modifying
    the SDFG (i.e., by returning None).

    A pass is applied again if it modified the SDFG in the last succession, or if other passes modified elements that
    affect it (see ``Pass.should_reapply``) since it was last applied. The same holds for analyses the passes depend on.

    :see: Pipeline
    """

    CATEGORY: str = "Helper"

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, Any] | None:
        """
        Applies the pipeline to the SDFG in repeated succession until the SDFG is no longer modified.

        :param sdfg: The SDFG to apply the pass to.
        :param pipeline_results: If in the context of a ``Pipeline``, a dictionary that is populated with prior Pass
                                 results as ``{Pass subclass name: returned object from pass}``. If not run in a
                                 pipeline, an empty dictionary is expected.
        :return: A dictionary of ``{Pass subclass name: return value}`` for applied passes, or None if no Passes
                 were applied in the context of this pipeline.
        """
        state = pipeline_results
        retval = {}
        self._reset_modified()
        while True:
            newret = self._apply_passes(sdfg, state)

            # A pass that modified the SDFG may not be done, even if its own modifications do not affect it otherwise
            for p in self.passes:
                if newret and type(p).__name__ in newret and p.modifies() != Modifies.Nothing:
                    self._applied_passes.pop(p, None)

            # Remove dependencies from pipeline
            if newret:
                newret = {k: v for k, v in newret.items() if k in self._pass_names}

            if not newret:
                if retval:
                    return retval
                return None
            state.update(newret)
            retval.update(newret)
