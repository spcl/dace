# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import os
import shutil  # which
import warnings
from typing import TYPE_CHECKING, Optional

from dace import data as dt
from dace import dtypes
from dace import memlet as mm
from dace.codegen.codeobject import CodeObject
from dace.codegen.prettycode import CodeIOStream
from dace.registry import make_registry
from dace.sdfg import SDFG, ScopeSubgraphView, SDFGState, nodes
from dace.sdfg import graph as gr
from dace.sdfg.state import ControlFlowRegion, StateSubgraphView

if TYPE_CHECKING:
    from dace.codegen.targets.framecode import DaCeCodeGenerator


@make_registry
class TargetCodeGenerator:
    """
    Interface dictating functions that generate code for:

        * Array allocation/deallocation/initialization/copying
        * Scope (map, consume) code generation
    """

    #: The frame-code generator associated with this target, or None if there is none (e.g., ``IllegalCopy``).
    #: Targets set it in their constructor; use ``get_framecode_generator`` to access it.
    _frame: Optional["DaCeCodeGenerator"] = None

    def runs_on_whole_warps(self, scope_entry: nodes.EntryNode) -> bool:
        """
        Returns whether every thread of every warp (or SIMD group) runs the body of a scope that this target
        generates, without conditions that only some of them meet (e.g., for updates combined across a warp).

        :param scope_entry: The entry node of the scope.
        :return: False unless the target knows so.
        """
        return False

    def get_generated_codeobjects(self) -> list[CodeObject]:
        """
        Returns a list of generated ``CodeObject`` classes corresponding
        to files with generated code. If an empty list is returned
        (default) then this code generator does not create new files.

        :see: CodeObject
        """
        return []

    @staticmethod
    def cmake_options() -> list[str]:
        """
        Returns a list of CMake options that this target needs
        to be passed into the ``cmake`` command during configuration.
        """
        return []

    @staticmethod
    def cmake_files() -> list[str]:
        """
        Returns a list of CMake file paths that should be included
        during the CMake configuration step.
        """
        return []

    def preprocess(self, sdfg: SDFG) -> None:
        """
        Called before code generation on any target that will be dispatched.
        Used for making modifications on the SDFG prior to code generation.

        :note: Post-conditions assume that the SDFG will NOT be changed after
               this point.
        :param sdfg: The SDFG to modify in-place.
        """
        pass

    def get_framecode_generator(self) -> Optional["DaCeCodeGenerator"]:
        """
        Returns the frame-code generator associated with this target.

        :return: The frame-code generator, or None if this target is not associated with one.
        """
        return self._frame

    def get_includes(self) -> dict[str, list[str]]:
        """
        Returns a dictionary mapping backends to lists of include files
        required by this target.

        :return: A dictionary of backend names to lists of include files.
        """
        return {}

    @property
    def has_initializer(self) -> bool:
        """Returns True if the target generates a `__dace_init_<TARGET>`
        function that should be called on initialization."""
        return False

    @property
    def has_finalizer(self) -> bool:
        """Returns True if the target generates a `__dace_exit_<TARGET>`
        function that should be called on finalization."""
        return False

    def generate_state(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        state: SDFGState,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
        generate_state_footer: bool,
    ) -> None:
        """Generates code for an SDFG state, outputting it to the given
        code streams.

        :param sdfg: The SDFG to generate code from.
        :param state: The SDFGState to generate code from.
        :param function_stream: A `CodeIOStream` object that will be
                                generated outside the calling code, for
                                use when generating global functions.
        :param callsite_stream: A `CodeIOStream` object that points
                                to the current location (call-site)
                                in the code.
        """
        pass

    def generate_scope(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: ScopeSubgraphView,
        state_id: int,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        """Generates code for an SDFG state scope (from a scope-entry node
        to its corresponding scope-exit node), outputting it to the given
        code streams.

        :param sdfg: The SDFG to generate code from.
        :param dfg_scope: The `ScopeSubgraphView` to generate code from.
        :param state_id: The node ID of the state in the given SDFG.
        :param function_stream: A `CodeIOStream` object that will be
                                generated outside the calling code, for
                                use when generating global functions.
        :param callsite_stream: A `CodeIOStream` object that points
                                to the current location (call-site)
                                in the code.
        """
        raise NotImplementedError("Abstract class")

    def generate_node(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.Node,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        """Generates code for a single node, outputting it to the given
        code streams.

        :param sdfg: The SDFG to generate code from.
        :param dfg: The SDFG state to generate code from.
        :param state_id: The node ID of the state in the given SDFG.
        :param node: The node to generate code from.
        :param function_stream: A `CodeIOStream` object that will be
                                generated outside the calling code, for
                                use when generating global functions.
        :param callsite_stream: A `CodeIOStream` object that points
                                to the current location (call-site)
                                in the code.
        """
        raise NotImplementedError("Abstract class")

    def declare_array(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.Node,
        nodedesc: dt.Data,
        global_stream: CodeIOStream,
        declaration_stream: CodeIOStream,
    ) -> None:
        """Generates code for declaring an array without allocating it,
        outputting to the given code streams.

        :param sdfg: The SDFG to generate code from.
        :param dfg: The SDFG state to generate code from.
        :param state_id: The node ID of the state in the given SDFG.
        :param node: The data node to generate allocation for.
        :param nodedesc: The data descriptor to allocate.
        :param global_stream: A `CodeIOStream` object that will be
                                generated outside the calling code, for
                                use when generating global functions.
        :param declaration_stream: A `CodeIOStream` object that points
                                   to the point of array declaration.
        """
        raise NotImplementedError("Abstract class")

    def allocate_array(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.Node,
        nodedesc: dt.Data,
        global_stream: CodeIOStream,
        declaration_stream: CodeIOStream,
        allocation_stream: CodeIOStream,
    ) -> None:
        """Generates code for allocating an array, outputting to the given
        code streams.

        :param sdfg: The SDFG to generate code from.
        :param dfg: The SDFG state to generate code from.
        :param state_id: The node ID of the state in the given SDFG.
        :param node: The data node to generate allocation for.
        :param nodedesc: The data descriptor to allocate.
        :param global_stream: A `CodeIOStream` object that will be
                                generated outside the calling code, for
                                use when generating global functions.
        :param declaration_stream: A `CodeIOStream` object that points
                                   to the point of array declaration.
        :param allocation_stream: A `CodeIOStream` object that points
                                   to the call-site of array allocation.
        """
        raise NotImplementedError("Abstract class")

    def deallocate_array(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.Node,
        nodedesc: dt.Data,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        """Generates code for deallocating an array, outputting to the given
        code streams.

        :param sdfg: The SDFG to generate code from.
        :param dfg: The SDFG state to generate code from.
        :param state_id: The node ID of the state in the given SDFG.
        :param node: The data node to generate deallocation for.
        :param nodedesc: The data descriptor to deallocate.
        :param function_stream: A `CodeIOStream` object that will be
                                generated outside the calling code, for
                                use when generating global functions.
        :param callsite_stream: A `CodeIOStream` object that points
                                to the current location (call-site)
                                in the code.
        """
        raise NotImplementedError("Abstract class")

    def copy_memory(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        src_node: nodes.Node,
        dst_node: nodes.Node,
        edge: gr.MultiConnectorEdge[mm.Memlet],
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        """Generates code for copying memory, either from a data access
        node (array/stream) to another, a code node (tasklet/nested
        SDFG) to another, or a combination of the two.

        :param sdfg: The SDFG to generate code from.
        :param dfg: The SDFG state to generate code from.
        :param state_id: The node ID of the state in the given SDFG.
        :param src_node: The source node to generate copy code for.
        :param dst_node: The destination node to generate copy code for.
        :param edge: The edge representing the copy (in the innermost
                     scope, adjacent to either the source or destination
                     node).
        :param function_stream: A `CodeIOStream` object that will be
                                generated outside the calling code, for
                                use when generating global functions.
        :param callsite_stream: A `CodeIOStream` object that points
                                to the current location (call-site)
                                in the code.
        """
        raise NotImplementedError("Abstract class")

    def emit_interstate_variable_declaration(
        self, name: str, dtype: dtypes.typeclass, callsite_stream: CodeIOStream, sdfg: SDFG
    ):
        """Emits the declaration of an interstate variable at the given
        call-site.

        :param name: The name of the variable.
        :param dtype: The data type of the variable.
        :param callsite_stream: A ``CodeIOStream`` object that points
                                to the current location (call-site)
                                in the code.
        :param sdfg: The SDFG in which the variable is declared.
        """
        raise NotImplementedError("Abstract class")


class IllegalCopy(TargetCodeGenerator):
    """A code generator that is triggered when invalid copies are specified
    by the SDFG. Only raises an exception on failure."""

    def copy_memory(self, sdfg, cfg, dfg, state_id, src_node, dst_node, edge, function_stream, callsite_stream):
        raise TypeError("Illegal copy! (from " + str(src_node) + " to " + str(dst_node) + ")")

    def define_out_memlet(
        self, sdfg, cfg, dfg, state_id, src_node, dst_node, edge, function_stream, callsite_stream
    ) -> None:
        raise TypeError(
            f"Illegal copy! (from {src_node} to {dst_node}): the memory of {dst_node}, or of the array that a stream is "
            "popped into, is on the other side. A stream that only kernels fill needs GPU_Global storage"
        )


def make_absolute(path: str) -> str:
    """
    Finds an executable and returns an absolute path out of it. Used when
    finding compiler executables.

    :param path: Executable name, relative path, or absolute path.
    :return: Absolute path pointing to the same file as ``path``.
    """
    if os.path.isfile(path):
        if os.path.isabs(path):
            # Path is absolute, we're happy
            return path
        else:
            # Path is relative: make it absolute
            return os.path.abspath(path)
    else:
        # This is not a path, probably just an executable name, such
        # as "g++". Try to find it on the PATH
        executable = shutil.which(path)
        if not executable:
            executable = path
            warnings.warn(f'Could not find executable "{path}"')
        return executable.replace("\\", "/")
