# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
import copy
import sys
import traceback
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from io import StringIO
from typing import Any

from dace import serialize
from dace.sdfg import SDFG, nodes
from dace.sdfg.state import AbstractControlFlowRegion, ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.optimizer import Optimizer


class PassDeclarationError(Exception):
    """A pass in a pipeline modifies elements, or depends on elements, that it does not declare."""


def _elements(sdfg: SDFG) -> dict[ppl.Modifies, dict[Any, Any]]:
    """The contents of an SDFG and its nested SDFGs, separated by the flag that a modification would have."""
    result: dict[ppl.Modifies, dict[Any, Any]] = {
        flag: {} for flag in ppl.Modifies if flag is not ppl.Modifies.Nothing and flag.value.bit_count() == 1
    }

    def dump(obj: Any) -> str:
        return serialize.dumps(serialize.all_properties_to_json(obj))

    def code(block: Any) -> str | None:
        return None if block is None else block.as_string

    for sd in sdfg.all_sdfgs_recursive():
        for name, desc in sd.arrays.items():
            result[ppl.Modifies.Descriptors][sd, name] = dump(desc)
        for name, dtype in sd.symbols.items():
            result[ppl.Modifies.Symbols][sd, name] = str(dtype)
        for region in sd.all_control_flow_regions():
            if isinstance(region, ConditionalBlock):
                result[ppl.Modifies.RegionCode][region] = [code(cond) for cond, _ in region.branches]
            elif isinstance(region, LoopRegion):
                result[ppl.Modifies.RegionCode][region] = [code(c) for c in region.get_meta_codeblocks()]
            for block in region.nodes():
                result[ppl.Modifies.States][block] = region
            if isinstance(region, AbstractControlFlowRegion) and not isinstance(region, ConditionalBlock):
                for e in region.edges():
                    result[ppl.Modifies.States][e.src, e.dst] = region
                    result[ppl.Modifies.InterstateEdges][e.src, e.dst] = (
                        code(e.data.condition),
                        e.data.assignments.copy(),
                    )
        for state in sd.states():
            for node in state.nodes():
                if isinstance(node, nodes.AccessNode):
                    result[ppl.Modifies.AccessNodes][node] = node.data
                elif isinstance(node, nodes.NestedSDFG):
                    mapping = {str(k): str(v) for k, v in node.symbol_mapping.items()}
                    result[ppl.Modifies.NestedSDFGs][node] = (
                        mapping,
                        set(node.in_connectors),
                        set(node.out_connectors),
                    )
                elif isinstance(node, (nodes.EntryNode, nodes.ExitNode)):
                    result[ppl.Modifies.Scopes][node] = dump(node)
                else:  # Tasklets and library nodes
                    result[ppl.Modifies.Tasklets][node] = dump(node)
            for e in state.edges():
                result[ppl.Modifies.Memlets][e.src, e.src_conn, e.dst, e.dst_conn, str(e.data)] = None
    return result


def _normalized(result: Any) -> Any:
    """An analysis result as standard dictionaries and sets without empty entries, which mean the same as no entry."""
    if isinstance(result, Mapping):
        values = {k: _normalized(v) for k, v in result.items()}
        return {k: v for k, v in values.items() if not isinstance(v, (dict, frozenset)) or v}
    if isinstance(result, AbstractSet):
        return frozenset(result)
    if isinstance(result, (list, tuple)):
        return tuple(_normalized(v) for v in result)
    return result


def check_pass_declarations(pipeline: ppl.Pipeline, sdfg: SDFG) -> dict[str, Any] | None:
    """
    Applies a pipeline and tests what its passes declare. This is slow and only meant for testing. It tests that:

    * passes only modify the elements that ``modifies`` and ``modified_elements`` return, and nothing if they return None;
    * passes that report a modification made one, as a fixed-point pipeline may otherwise not terminate;
    * if a pass is not reapplied because of ``should_reapply``, applying it would not have changed the SDFG; and
    * if an analysis is not reapplied, its previous result is the same as a new one.

    :param pipeline: The pipeline to apply. It cannot be used afterwards.
    :param sdfg: The SDFG to modify.
    :return: The return value of the pipeline.
    :raise PassDeclarationError: If one of the tests fails.
    """
    results: dict[str, Any] = {}
    apply_subpass = pipeline.apply_subpass

    def checked_apply(sd: SDFG, p: ppl.Pass, state: dict[str, Any]) -> Any | None:
        before = _elements(sd)
        retval = apply_subpass(sd, p, state)
        after = _elements(sd)
        declared = ppl.Modifies.Nothing if retval is None else pipeline.subpass_modified_elements(p, retval)
        for flag in before:
            if before[flag] != after[flag] and not flag & declared:
                changed = [k for k in before[flag] if k not in after[flag] or after[flag][k] != before[flag][k]]
                changed += [k for k in after[flag] if k not in before[flag]]
                raise PassDeclarationError(
                    f"{type(p).__name__} returned {str(retval)[:200]} and declares that it modified {declared}, but it "
                    f"also modified {flag}: {changed[:5]}"
                )
        if declared != ppl.Modifies.Nothing and before == after:
            raise PassDeclarationError(
                f"{type(p).__name__} returned {str(retval)[:200]}, but it did not modify the SDFG. A fixed-point "
                "pipeline would not terminate"
            )
        return retval

    def check_skipped(p: ppl.Pass, modified: ppl.Modifies) -> None:
        name = type(p).__name__
        if p.modifies() == ppl.Modifies.Nothing:
            fresh = ppl.Pipeline([type(p)()]).apply_pass(sdfg, {}) or {}
            if _normalized(fresh.get(name)) != _normalized(results.get(name)):
                raise PassDeclarationError(f"{name} is not reapplied after {modified}, but its result has changed")
            return
        # The SDFG is not copied, as the pass must not modify it
        dependencies = [dep if isinstance(dep, type) else type(dep) for dep in p.depends_on()]
        fresh = ppl.Pipeline([dep() for dep in dependencies]).apply_pass(sdfg, {}) or {}
        retval = apply_subpass(sdfg, p, fresh)
        if retval is not None:
            raise PassDeclarationError(
                f"{name} is not reapplied after {modified}, but it would modify the SDFG: {str(retval)[:200]}"
            )

    def checked(p: ppl.Pass):
        should_reapply = p.should_reapply

        def checked_should_reapply(modified: ppl.Modifies) -> bool:
            result = should_reapply(modified)
            if not result:
                check_skipped(p, modified)
            return result

        return checked_should_reapply

    pipeline.apply_subpass = checked_apply
    for each in pipeline.passes:
        each.should_reapply = checked(each)
    return pipeline.apply_pass(sdfg, results)


class TransformationTester(Optimizer):
    """An SDFG optimizer that consecutively applies available transformations
    up to a fixed depth."""

    def __init__(
        self,
        sdfg: SDFG,
        depth=1,
        validate=True,
        generate_code=True,
        compile=False,
        print_exception=True,
        halt_on_exception=False,
    ):
        """Creates a new Transformation tester, which brute-forces applying the
        available transformations up to a certain level.

        :param sdfg: The SDFG to transform.
        :param depth: The number of levels to run transformations. For
                      instance, depth=1 means to only run immediate
                      transformations, whereas depth=2 would run
                      transformations resulting from those transformations.
        :param validate: If True, the SDFG is validated after applying.
        :param generate_code: If True, the SDFG will generate code after
                              transformation.
        :param compile: If True, the SDFG will be compiled after applying.
        :param print_exception: If True, prints exception when it is raised.
        :param halt_on_exception: If True, stops when a transformation
                                  raises an exception.
        """
        super().__init__(sdfg)
        self.depth = depth
        self.validate = validate
        self.generate_code = generate_code
        self.compile = compile
        self.print_exception = print_exception
        self.halt_on_exception = halt_on_exception
        self.passed_tests = 0
        self.failed_tests = 0
        self.stdout = sys.stdout
        self.stderr = sys.stderr

    def _optimize_recursive(self, sdfg: SDFG, depth: int):
        if depth == self.depth:
            return

        matches = list(self.get_pattern_matches(sdfg=sdfg))

        # Apply each transformation
        for match in matches:
            # Copy the SDFG
            new_sdfg: SDFG = copy.deepcopy(sdfg)

            # Try to apply, handle any exception
            try:
                # Redirect outputs
                output = StringIO()
                sys.stdout = output
                sys.stderr = output

                print("    " * depth, type(match).__name__, "- ", end="", file=self.stdout)

                tcfg: ControlFlowRegion = new_sdfg.cfg_list[match.cfg_id]
                tsdfg = tcfg.sdfg if not isinstance(tcfg, SDFG) else tcfg
                tgraph = tcfg.node(match.state_id) if match.state_id >= 0 else tcfg
                match._sdfg = tsdfg
                match.apply(tgraph, tsdfg)

                # Validate
                if self.validate:
                    new_sdfg.validate()

                # Expand library nodes
                new_sdfg.expand_library_nodes()

                # Generate code
                if self.generate_code:
                    new_sdfg.generate_code()

                if self.compile:
                    compiled = new_sdfg.compile()
                    del compiled

                print("PASS", file=self.stdout)
                self.passed_tests += 1

                # Recursively optimize as necessary
                self._optimize_recursive(new_sdfg, depth + 1)

            except:  # Literally anything can happen here
                print("FAIL", file=self.stdout)
                self.failed_tests += 1
                if self.halt_on_exception:
                    print(output.getvalue(), file=self.stderr)
                    raise
                if self.print_exception:
                    print(output.getvalue(), file=self.stderr)
                    traceback.print_exc(file=self.stderr)
                continue
            finally:
                # Restore redirected outputs
                sys.stdout = self.stdout
                sys.stderr = self.stderr

    def optimize(self):
        self._optimize_recursive(self.sdfg, 0)

        if self.failed_tests > 0:
            raise RuntimeError(
                "%d / %d transformations passed" % (self.passed_tests, self.passed_tests + self.failed_tests)
            )

        return self.sdfg


def test_transformations_hook(sdfg: "SDFG"):
    """
    Calls a command-line interface for interactive SDFG transformations
    on every DaCe program call.

    :param sdfg: The current SDFG to optimize.
    """

    opt = TransformationTester(sdfg)
    return opt.optimize()


if __name__ == "__main__":
    import dace

    @dace.program
    def example(A: dace.float32[2]):
        A *= 2

    sdfg = example.to_sdfg()

    tt = TransformationTester(sdfg, 2, halt_on_exception=True)
    tt.optimize()

    print("SUMMARY: %d / %d tests passed" % (tt.passed_tests, tt.passed_tests + tt.failed_tests))
