# Copyright 2019-2022 ETH Zurich and the DaCe authors. All rights reserved.

import pytest

import dace
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow import MapCollapse, MapFusionVertical
from dace.transformation.passes.analysis import FindSingleUseData, SymbolAccessSets, SymbolWriteScopes
from dace.transformation.passes.pattern_matching import PatternMatchAndApplyRepeated


@dace.program
def empty():
    pass


class MyPass(ppl.Pass):
    def __init__(self):
        self.applied = 0

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, _) -> bool:
        return True

    def apply_pass(self, sdfg, _):
        self.applied += 1
        return 1


def test_simple_pipeline():
    p = MyPass()
    pipe = ppl.Pipeline([p])
    sdfg = empty.to_sdfg()

    pipe.apply_pass(sdfg, {})
    assert p.applied == 1
    result = pipe.apply_pass(sdfg, {})
    assert p.applied == 2
    assert result == {"MyPass": 1}


def test_pipeline_with_dependencies():

    class PassA(MyPass):
        def depends_on(self):
            return [MyPass]

        def apply_pass(self, sdfg, pipeline_results):
            res = super().apply_pass(sdfg, pipeline_results)
            return pipeline_results["MyPass"] + res

    p = PassA()
    pipe = ppl.Pipeline([p])
    sdfg = empty.to_sdfg()

    result = pipe.apply_pass(sdfg, {})
    assert p.applied == 1
    assert result == {"MyPass": 1, "PassA": 2}


def test_pipeline_modification_rerun():

    class MyAnalysis(MyPass):
        def should_reapply(self, modified: ppl.Modifies) -> bool:
            return modified & ppl.Modifies.Symbols

        def modifies(self) -> ppl.Modifies:
            return ppl.Modifies.Nothing

    class PassA(MyPass):
        def depends_on(self):
            return [MyAnalysis]

        def modifies(self) -> ppl.Modifies:
            return ppl.Modifies.Descriptors

    class PassB(MyPass):
        def depends_on(self):
            return [MyAnalysis]

        def modifies(self) -> ppl.Modifies:
            return ppl.Modifies.Symbols

    class PassC(MyPass):
        def depends_on(self):
            return [MyAnalysis]

        def modifies(self) -> ppl.Modifies:
            return ppl.Modifies.Everything

    an, pa, pb, pc = MyAnalysis(), PassA(), PassB(), PassC()

    pipe = ppl.Pipeline([an, pa, pb, pc])
    sdfg = empty.to_sdfg()

    result = pipe.apply_pass(sdfg, {})
    assert an.applied == 2  # Three dependencies but only need to rerun once
    assert pa.applied == 1
    assert pb.applied == 1
    assert pc.applied == 1
    assert result == {"MyAnalysis": 1, "PassA": 1, "PassB": 1, "PassC": 1}


def test_pipeline_dependency_order():
    # Regression test for deterministic dependency ordering: when a pass returns multiple
    # independent dependencies, they must be applied in the exact order they are listed.
    order = []

    class RecordingPass(ppl.Pass):
        def modifies(self) -> ppl.Modifies:
            return ppl.Modifies.Nothing

        def should_reapply(self, _) -> bool:
            return False

        def apply_pass(self, sdfg, _):
            order.append(type(self).__name__)
            return 1

    class DepA(RecordingPass):
        pass

    class DepB(RecordingPass):
        pass

    class DepC(RecordingPass):
        pass

    class Dependent(RecordingPass):
        def depends_on(self):
            return [DepB, DepC, DepA]

    pipe = ppl.Pipeline([Dependent()])
    sdfg = empty.to_sdfg()

    pipe.apply_pass(sdfg, {})

    # Dependencies run in the listed order, before the dependent pass itself.
    assert order == ["DepB", "DepC", "DepA", "Dependent"]


class _RecordingPass(ppl.Pass):
    """Records its name in ``log`` when applied."""

    log: list[str] = []

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg, _):
        self.log.append(type(self).__name__)
        return 1


class SharedAnalysis(_RecordingPass):
    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified)


class FirstUser(_RecordingPass):
    def depends_on(self):
        return [SharedAnalysis]


class Independent(_RecordingPass):
    pass


class SecondUser(_RecordingPass):
    def depends_on(self):
        return [SharedAnalysis]


def test_pipeline_pass_order_override():
    """A subclass can fix the order of its passes; dependencies are still reapplied right before their users."""

    class ListedOrder(ppl.Pipeline):
        def pass_order(self):
            return [p for p in self.passes if type(p) is not SharedAnalysis]

    _RecordingPass.log.clear()
    ListedOrder([FirstUser(), Independent(), SecondUser()]).apply_pass(empty.to_sdfg(), {})
    assert _RecordingPass.log == ["SharedAnalysis", "FirstUser", "Independent", "SharedAnalysis", "SecondUser"]


def test_pipeline_does_not_export_contained_dependencies():
    """A pipeline applies the dependencies it contains, so an outer pipeline must not apply them as well."""
    inner = ppl.Pipeline([FirstUser()])
    assert SharedAnalysis in {type(p) for p in inner.passes}
    assert inner.depends_on() == []


class _Countdown(_RecordingPass):
    """Modifies memlets a number of times."""

    def __init__(self, times: int):
        super().__init__()
        self.times = times

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Memlets | ppl.Modifies.Symbols

    def modified_elements(self, pass_retval) -> ppl.Modifies:
        return ppl.Modifies.Memlets

    def apply_pass(self, sdfg, _):
        self.log.append(type(self).__name__)
        self.times -= 1
        return 1 if self.times >= 0 else None


class _MemletAnalysis(_RecordingPass):
    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.Memlets)


class _SymbolUser(_RecordingPass):
    def depends_on(self):
        return [_MemletAnalysis]

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.Symbols)

    def apply_pass(self, sdfg, _):
        self.log.append(type(self).__name__)


class _MemletUser(_SymbolUser):
    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.Memlets)


def test_fixed_point_skips_unaffected_passes():
    """Later rounds only apply passes that modified the SDFG, or that are affected by what was modified."""
    _RecordingPass.log.clear()
    pipeline = ppl.FixedPointPipeline([_Countdown(2), _SymbolUser(), _MemletUser()])
    assert pipeline.apply_pass(empty.to_sdfg(), {}) == {"_Countdown": 1}
    first = ["_Countdown", "_MemletAnalysis", "_SymbolUser", "_MemletUser"]
    assert _RecordingPass.log == [*first, "_Countdown", "_MemletAnalysis", "_MemletUser", "_Countdown"]
    assert pipeline.modified_elements(None) == ppl.Modifies.Memlets

    # The SDFG may have been modified in between, so every pass is applied again
    _RecordingPass.log.clear()
    assert pipeline.apply_pass(empty.to_sdfg(), {}) is None
    assert _RecordingPass.log == first
    assert pipeline.modified_elements(None) == ppl.Modifies.Nothing


def test_pattern_matching_modified_elements():
    """Only transformations that were applied count as modifications."""

    class Descriptors(MapFusionVertical):
        def modifies(self) -> ppl.Modifies:
            return ppl.Modifies.Descriptors

    class Scopes(MapCollapse):
        def modifies(self) -> ppl.Modifies:
            return ppl.Modifies.Scopes

    pass_ = PatternMatchAndApplyRepeated([Descriptors(), Scopes()])
    assert pass_.modifies() == ppl.Modifies.Descriptors | ppl.Modifies.Scopes
    assert pass_.modified_elements({"Scopes": [None]}) == ppl.Modifies.Scopes


@pytest.mark.parametrize(
    "analysis, relevant, irrelevant",
    [
        (FindSingleUseData, ppl.Modifies.AccessNodes, ppl.Modifies.Memlets),
        (FindSingleUseData, ppl.Modifies.InterstateEdges, ppl.Modifies.Descriptors),
        (SymbolAccessSets, ppl.Modifies.Symbols, ppl.Modifies.Descriptors),
        (SymbolWriteScopes, ppl.Modifies.States, ppl.Modifies.Descriptors),
    ],
)
def test_analysis_reapplication(analysis, relevant, irrelevant):
    """Analyses are reapplied if and only if something they read was modified."""
    assert analysis().should_reapply(relevant)
    assert not analysis().should_reapply(irrelevant)
    assert not analysis().should_reapply(ppl.Modifies.Nothing)


if __name__ == "__main__":
    test_simple_pipeline()
    test_pipeline_with_dependencies()
    test_pipeline_modification_rerun()
    test_pipeline_dependency_order()
    test_pipeline_pass_order_override()
    test_pipeline_does_not_export_contained_dependencies()
    test_fixed_point_skips_unaffected_passes()
    test_pattern_matching_modified_elements()
    test_analysis_reapplication(FindSingleUseData, ppl.Modifies.AccessNodes, ppl.Modifies.Memlets)
