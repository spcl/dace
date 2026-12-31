# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Places the data of an SDFG on the host and on the device and inserts the copies between them."""

from typing import Any

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import data, dtypes, properties
from dace.sdfg import SDFG
from dace.sdfg import utils as sdutil
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.offloading.locations import Locations
from dace.transformation.passes.offloading.placement import Placement
from dace.transformation.passes.offloading.prepare_for_offloading import PrepareForOffloading
from dace.transformation.passes.offloading.single_element import stage_kernel_ranges_on_host


@properties.make_properties
class OffloadToGPU(ppl.Pass):
    """Offloads a whole SDFG to the GPU. Run it in a pipeline.

    The pipeline first runs ``PrepareForOffloading``, which creates the kernels and has the options. This pass then
    places the data and inserts the copies. It supports loops, conditionals, ``break``, ``continue`` and ``return``.
    ``PrepareForOffloading`` raises ``NotImplementedError`` for other control flow.
    """

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False  # Offloading cannot be repeated

    def depends_on(self) -> list[type[ppl.Pass]]:
        return [PrepareForOffloading]

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> OrderedSet[str] | None:
        """
        :return: The containers that are stored on the GPU, or None if there are none. Each name starts with the
            ``cfg_id`` of its SDFG, as in ``0.gpu_A``.
        """
        # Host code and kernels each declare the constants they use, so constants need no copies.
        for name in sdfg.constants:
            if name in sdfg.arrays:
                sdfg.arrays[name].storage = dtypes.StorageType.Register
        wants = Locations(sdfg).of_states()
        on_device = OrderedSet(name for state_wants in wants.values() for name in state_wants.gpu)
        refuse_references(sdfg, on_device)
        refuse_structures(sdfg)
        refuse_none_tests_beside_reads(sdfg)
        refuse_views_in_control_flow(sdfg, on_device)
        Placement(sdfg, wants).apply()
        stage_kernel_ranges_on_host(sdfg)
        return (
            OrderedSet(
                f"{level.cfg_id}.{name}"
                for level in sdfg.all_sdfgs_recursive()
                for name in level.arrays
                if helpers.is_array_stored_on_GPU(level, name)
            )
            or None
        )


def refuse_references(sdfg: SDFG, on_device: OrderedSet[str]) -> None:
    """Raises if a kernel uses a reference or a container that a reference points to. The pass cannot redirect a
    reference to a twin."""
    for state in sdfg.states():
        for node in state.data_nodes():
            if not isinstance(node.desc(sdfg), data.Reference):
                continue
            if node.data in on_device or any(
                helpers.with_views(state, OrderedSet([edge.data.data])) & on_device
                for edge in state.in_edges_by_connector(node, "set")
            ):
                raise NotImplementedError(
                    f"kernels cannot access the reference {node.data!r} or what it is set to: use the container instead"
                )


def refuse_none_tests_beside_reads(sdfg: SDFG) -> None:
    """Raises if a condition tests an array on the device for None and also reads it. The test needs the original
    pointer, but the read needs the twin on the host. Also raises for any such test on an interstate edge, because
    validation treats the test as a read."""
    for region in sdfg.all_control_flow_regions():
        code = [part for block in region.get_meta_codeblocks() for part in block.code]
        both = OrderedSet(helpers.none_tests(code)) & helpers.header_reads(sdfg, region)
        for edge in region.edges():
            both |= OrderedSet(helpers.none_tests(helpers.interstate_code(edge))) & sdfg.arrays.keys()
        if both := [name for name in both if helpers.is_array_stored_on_GPU(sdfg, name)]:
            raise NotImplementedError(
                f"{region} tests {both}, which is on the device, against None on an interstate edge or together with a "
                "read of the data: use a condition that only tests"
            )


def refuse_views_in_control_flow(sdfg: SDFG, on_device: OrderedSet[str]) -> None:
    """Raises if a condition or an interstate edge reads a view of data that a kernel uses."""
    reads: OrderedSet[str] = OrderedSet()
    for region in sdfg.all_control_flow_regions():
        reads |= helpers.interstate_reads(sdfg, region.edges()) | helpers.header_reads(sdfg, region)
    for state in sdfg.states():
        for node in state.data_nodes():
            if (
                node.data in reads
                and isinstance(node.desc(sdfg), data.View)
                and helpers.with_views(state, OrderedSet([node.data])) & on_device
            ):
                raise NotImplementedError(
                    f"control flow reads the view {node.data!r} of data that a kernel uses: copy the value to a scalar"
                )


def refuse_structures(sdfg: SDFG) -> None:
    """Raises if a kernel uses a structure or a container of containers in host memory. The pass only copies arrays."""
    for state in sdfg.states():
        for node in state.data_nodes():
            origin = sdutil.get_last_view_node(state, node)
            if (
                origin is not None
                and isinstance(origin.desc(sdfg), (data.Structure, data.ContainerArray))
                and not helpers.is_array_stored_on_GPU(sdfg, origin.data)
                and any(helpers.is_kernel(neighbor) for neighbor in state.neighbors(node))
            ):
                raise NotImplementedError(f"kernels cannot access {origin.data!r}, a structure in host memory")
