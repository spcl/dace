# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests for replacements that use other parts of the program than their arguments (``op_repository.infers_result``).

The frontend runs other replacements on a temporary SDFG to find out what they return. The automatic differentiation
functions, such as ``torch.autograd.backward``, cannot run on their own. The functions that are registered here behave in
the same way, but do not require PyTorch.
"""

import contextlib
import copy
import sys
import types

import numpy as np

import dace
from dace import properties
from dace.autodiff.analysis import dependency_analysis
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python import nextgen
from dace.memlet import Memlet
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.analysis.schedule_tree.tree_to_sdfg import from_schedule_tree


@properties.make_properties
class TrackedArray(dace.data.Array):
    """An array with a companion snapshot buffer, mirroring the shape of
    :class:`dace.data.ml.ParameterArray` and its gradient buffer."""

    buffer = properties.Property(dtype=str, desc="The companion buffer", default=None, allow_none=True)


def _make_tracked(sdfg: dace.SDFG, name: str) -> None:
    """Convert an array into a :class:`TrackedArray` in place."""
    descriptor = sdfg.arrays[name]
    if isinstance(descriptor, TrackedArray):
        return
    tracked = copy.deepcopy(descriptor)
    tracked.__class__ = TrackedArray
    tracked.buffer = None
    sdfg.arrays[name] = tracked


def _add_buffer(sdfg: dace.SDFG, name: str) -> str:
    """Find or create the companion buffer of a tracked array."""
    descriptor: TrackedArray = sdfg.arrays[name]
    if descriptor.buffer:
        return descriptor.buffer
    buffer_descriptor = copy.deepcopy(descriptor)
    buffer_descriptor.__class__ = dace.data.Array
    buffer_descriptor.transient = True
    descriptor.buffer = sdfg.add_datadesc("snapshot_" + name, buffer_descriptor, find_new_name=True)
    return descriptor.buffer


# A module rather than a namespace object, so the call site spells a qualified
# name the registry is keyed on the way ``torch.autograd.backward`` is.
trackops = types.ModuleType("nextgen_test_trackops")
trackops.snapshot = lambda tensor: None
sys.modules["nextgen_test_trackops"] = trackops


def _track(pv, sdfg: dace.SDFG, state: dace.SDFGState, self: str) -> None:
    _make_tracked(sdfg, self)


@oprepo.infers_result(lambda descriptors, tensor: ())
def _snapshot(pv, sdfg: dace.SDFG, state: dace.SDFGState, tensor: str) -> None:
    """
    Copy ``tensor`` into the companion buffer of every tracked array it was
    computed from.

    Program-dependent through and through: the dependency analysis reads the
    dataflow parsed so far, and on a scratch SDFG holding only ``tensor``
    itself it does not even have an entry for it (which is exactly how
    ``torch.autograd.backward`` fails there).
    """
    for source in dependency_analysis(sdfg)[tensor]:
        if not isinstance(sdfg.arrays[source], TrackedArray):
            continue
        buffer = _add_buffer(sdfg, source)
        state.add_nedge(state.add_read(tensor), state.add_write(buffer), Memlet.from_array(tensor, sdfg.arrays[tensor]))


def _infer_snapshot_attribute(descriptors, arr: str) -> dace.data.Data:
    return dace.data.Array(descriptors[arr].dtype, descriptors[arr].shape, transient=True)


@oprepo.infers_result(_infer_snapshot_attribute)
def _snapshot_attribute(pv, sdfg: dace.SDFG, state: dace.SDFGState, arr: str) -> str:
    """The companion buffer's name -- which exists only once ``_snapshot`` has
    run, so it cannot run on a temporary SDFG."""
    return sdfg.arrays[arr].buffer


@contextlib.contextmanager
def _registered():
    """Registers the functions for the duration of one test."""
    oprepo.replaces_method("Array", "track_")(_track)
    oprepo.replaces("nextgen_test_trackops.snapshot")(_snapshot)
    oprepo.replaces_attribute("TrackedArray", "snapshot")(_snapshot_attribute)
    try:
        yield
    finally:
        del oprepo.Replacements._method_rep[("Array", "track_")]
        del oprepo.Replacements._rep["nextgen_test_trackops.snapshot"]
        del oprepo.Replacements._attr_rep[("TrackedArray", "snapshot")]


def _nodes_of_type(tree, node_type):
    return [node for node in tree.preorder_traversal() if isinstance(node, node_type)]


def test_program_dependent_call_defers_instead_of_falling_back():
    """The whole family lowers with no interpreter fallback, even though every
    one of its functions fails on a temporary SDFG."""

    @dace.program
    def snapshot_program(x: dace.float64[6]):
        x.track_()
        y = x + 1.0
        trackops.snapshot(y)
        return x.snapshot

    with _registered():
        tree = nextgen.parse_program(snapshot_program, np.zeros(6))

    reasons = [node.reason for node in _nodes_of_type(tree, tn.PythonCallbackNode)]
    assert not reasons, f"unexpected interpreter fallbacks: {reasons}"
    qualnames = [node.qualname for node in _nodes_of_type(tree, tn.ReplacementCallNode)]
    assert qualnames == ["track_", "nextgen_test_trackops.snapshot", "TrackedArray.@snapshot"]


def test_program_dependent_family_executes():
    """And the deferred expansions produce the right values: the attribute
    resolves to the buffer the earlier call created."""

    @dace.program
    def snapshot_program(x: dace.float64[6]):
        x.track_()
        y = x + 1.0
        trackops.snapshot(y)
        return x.snapshot

    with _registered():
        tree = nextgen.parse_program(snapshot_program, np.zeros(6))
        sdfg = from_schedule_tree(tree)
        sdfg.validate()
        x = np.random.rand(6)
        assert np.allclose(sdfg(x=x.copy()), x + 1.0)


def test_self_descriptor_side_effect_retypes_the_receiver():
    """``x.track_()`` changes the class of ``x``, which has the attribute ``x.snapshot`` only from there on."""

    @dace.program
    def snapshot_program(x: dace.float64[6]):
        x.track_()
        y = x + 1.0
        trackops.snapshot(y)
        return x.snapshot

    with _registered():
        tree = nextgen.parse_program(snapshot_program, np.zeros(6))

    assert isinstance(tree.containers["x"], TrackedArray)
    assert "x" in tree.arg_names
    assert not tree.containers["x"].transient


def test_untracked_receiver_still_falls_back():
    """The exemption is scoped to the marked implementation: the same attribute
    read on a plain array has no registry entry for its class, so it degrades to
    a callback rather than being deferred on faith."""

    @dace.program
    def untracked(x: dace.float64[6]):
        return x.snapshot

    with _registered():
        tree = nextgen.parse_program(untracked, np.zeros(6))

    assert _nodes_of_type(tree, tn.PythonCallbackNode)
    assert not _nodes_of_type(tree, tn.ReplacementCallNode)


if __name__ == "__main__":
    test_program_dependent_call_defers_instead_of_falling_back()
    test_program_dependent_family_executes()
    test_self_descriptor_side_effect_retypes_the_receiver()
    test_untracked_receiver_still_falls_back()
