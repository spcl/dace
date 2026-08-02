# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import functools
import itertools
import warnings
from collections.abc import Sequence
from copy import deepcopy
from typing import TYPE_CHECKING, Optional

from dace import Config, data, dtypes, registry, subsets, symbolic
from dace import memlet as mmlt
from dace.codegen import compiler_family, cppunparse
from dace.codegen import exceptions as cgx
from dace.codegen.common import codeblock_to_cpp, sym2cpp, update_persistent_desc
from dace.codegen.dispatcher import DefinedType, TargetDispatcher
from dace.codegen.prettycode import CodeIOStream
from dace.codegen.target import TargetCodeGenerator, make_absolute
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.scope import is_devicelevel_gpu, is_in_scope
from dace.sdfg.state import ControlFlowRegion, SDFGState, StateSubgraphView
from dace.sdfg.validation import validate_memlet_data

from dace import Config, data, dtypes, registry, subsets, symbolic
from dace import memlet as mmlt
from dace.codegen import cppunparse
from dace.codegen import exceptions as cgx
from dace.codegen.targets import cpp
from dace.frontend import operations
from dace.sdfg import (
    SDFG,
    NodeNotExpandedError,
    ScopeSubgraphView,
    dynamic_map_inputs,
    is_array_stream_view,
    nodes,
    scope_contains_scope,
)
from dace.sdfg import utils as sdutils

if TYPE_CHECKING:
    from dace.codegen.targets.framecode import DaCeCodeGenerator


def register_array_on_stack(sdfg: SDFG, nodedesc: data.Data, arrsize, lifetime, declared: bool) -> bool:
    """Whether a register array is declared on the stack rather than allocated on the heap. Under
    ``StorageType.Register(force=True)`` every size is, a symbolic one as a variable-length array; otherwise a
    constant size is up to ``compiler.max_stack_array_size`` bytes and a symbolic one never is. A VLA dies with
    its block, so a lifetime that outlives the block keeps the heap, and so does a split declare/allocate:
    ``declare_array`` has already emitted the pointer at SDFG scope, and a VLA would shadow it. Allocation and
    deallocation both ask here so they cannot disagree.
    """
    if nodedesc.storage != dtypes.StorageType.Register:
        return False
    force = nodedesc.storage.force
    if symbolic.issymbolic(arrsize, sdfg.constants):
        return (
            force
            and not declared
            and lifetime
            in (dtypes.AllocationLifetime.Scope, dtypes.AllocationLifetime.State, dtypes.AllocationLifetime.SDFG)
        )
    if force or isinstance(nodedesc.dtype, dtypes.opaque):
        return True
    if isinstance(arrsize, symbolic.sympy.Basic):
        # By name: the constant's symbol may have another dtype than the one in the shape.
        arrsize = arrsize.subs({sym: sdfg.constants[sym.name] for sym in arrsize.free_symbols})
    return int(arrsize) * nodedesc.dtype.bytes <= Config.get("compiler", "max_stack_array_size")


def _use_aligned_operator_new(desc: data.Data) -> bool:
    """Whether heap arrays are allocated with aligned ``operator new``.

    The function considers the selected C++ standard and the `alignment` property
    of the data descriptor.
    """
    try:
        if int(Config.get("compiler", "cpp_standard")) < 17:
            return False  # Aligned `new` not supported by the standard.
        if desc.alignment >= 0:
            return True  # Alignment requested either default (0) or concrete value
        return False
    except ValueError:
        return False


@registry.autoregister_params(name="cpu")
class CPUCodeGen(TargetCodeGenerator):
    """SDFG CPU code generator."""

    title = "CPU"
    target_name = "cpu"
    language = "cpp"

    def _define_sdfg_arguments(self, sdfg, arglist):
        # NOTE: Multi-nesting with container arrays must be further investigated.
        def _visit_structure(struct: data.Structure, args: dict, prefix: str = ""):
            for k, v in struct.members.items():
                if isinstance(v, data.Structure):
                    _visit_structure(v, args, f"{prefix}->{k}")
                elif isinstance(v, data.ContainerArray):
                    _visit_structure(v.stype, args, f"{prefix}->{k}")
                if isinstance(v, data.Data):
                    args[f"{prefix}->{k}"] = v

        def _visit_pythonclass_members(struct: data.Structure, args: dict, root_name: str, prefix: str = ""):
            for k, v in struct.members.items():
                member_path = f"{prefix}.{k}" if prefix else k
                if isinstance(v, data.Structure):
                    _visit_pythonclass_members(v, args, root_name, member_path)
                elif isinstance(v, data.ContainerArray):
                    _visit_pythonclass_members(v.stype, args, root_name, member_path)

                if isinstance(v, (data.Array, data.Scalar)):
                    args[cpp.pyobject_member_expr(root_name, member_path, v)] = v

        # Keeps track of generated connectors, so we know how to access them in nested scopes
        args = dict(arglist)
        for name, arg_type in arglist.items():
            if isinstance(arg_type, data.PythonClass):
                _visit_pythonclass_members(arg_type, args, name)
            elif isinstance(arg_type, data.Structure):
                desc = sdfg.arrays[name]
                _visit_structure(arg_type, args, name)
            elif isinstance(arg_type, data.ContainerArray):
                desc = sdfg.arrays[name]
                desc = desc.stype
                if isinstance(desc, data.Structure):
                    _visit_structure(desc, args, name)

        for name in sdfg.arrays.keys():
            desc = sdfg.arrays[name]
            if "." not in name or not isinstance(desc, (data.Array, data.Scalar)):
                continue
            root_name, member_path = name.split(".", 1)
            root_desc = sdfg.arrays.get(root_name)
            if isinstance(root_desc, data.PythonClass):
                args[cpp.pyobject_member_expr(root_name, member_path, desc)] = desc

        for name, arg_type in args.items():
            if isinstance(arg_type, data.Scalar):
                # GPU global memory is only accessed via pointers
                # TODO(later): Fix workaround somehow
                if arg_type.storage is dtypes.StorageType.GPU_Global:
                    self._dispatcher.defined_vars.add(name, DefinedType.Pointer, dtypes.pointer(arg_type.dtype).ctype)
                    continue

                self._dispatcher.defined_vars.add(name, DefinedType.Scalar, arg_type.dtype.ctype)
            elif isinstance(arg_type, data.Array):
                self._dispatcher.defined_vars.add(name, DefinedType.Pointer, dtypes.pointer(arg_type.dtype).ctype)
            elif isinstance(arg_type, data.Stream):
                if arg_type.is_stream_array():
                    self._dispatcher.defined_vars.add(name, DefinedType.StreamArray, arg_type.as_arg(name=""))
                else:
                    self._dispatcher.defined_vars.add(name, DefinedType.Stream, arg_type.as_arg(name=""))
            elif isinstance(arg_type, data.PythonClass):
                self._dispatcher.defined_vars.add(name, DefinedType.Object, arg_type.dtype.ctype)
            elif isinstance(arg_type, data.Structure):
                self._dispatcher.defined_vars.add(name, DefinedType.Pointer, arg_type.dtype.ctype)
            else:
                raise TypeError(f"Unrecognized argument type: {type(arg_type).__name__} (value {str(arg_type)})")

    def __init__(self, frame_codegen: "DaCeCodeGenerator", sdfg: SDFG):
        self._frame = frame_codegen
        self._dispatcher: TargetDispatcher = frame_codegen.dispatcher
        self.calling_codegen = self
        # Containers the calling code generator passes to nested SDFGs in addition to their connectors
        self.extra_nsdfg_args = []
        dispatcher = self._dispatcher

        self._locals = cppunparse.CPPLocals()
        # Scope depth (for defining locals)
        self._ldepth = 0

        # Keep nested SDFG schedule when descending into it
        self._toplevel_schedule = None

        # Keep track of traversed nodes
        self._generated_nodes = set()

        # Keep track of generated NestedSDG, and the name of the assigned function
        self._generated_nested_sdfg = dict()

        # Keeps track of generated connectors, so we know how to access them in nested scopes
        arglist = dict(self._frame.arglist)
        self._define_sdfg_arguments(sdfg, arglist)

        # Register dispatchers
        dispatcher.register_node_dispatcher(self)
        dispatcher.register_map_dispatcher(
            [dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.CPU_Persistent, dtypes.ScheduleType.Sequential],
            self,
        )

        cpu_storage = [dtypes.StorageType.CPU_Heap, dtypes.StorageType.CPU_ThreadLocal, dtypes.StorageType.Register]
        dispatcher.register_array_dispatcher(cpu_storage, self)

        # Register CPU copies (all internal pairs)
        for src_storage, dst_storage in itertools.product(cpu_storage, cpu_storage):
            dispatcher.register_copy_dispatcher(src_storage, dst_storage, None, self)

    @staticmethod
    def cmake_options():
        options = []

        # Always pinned, so the compiler the flags were chosen for is the one CMake uses. This wins
        # over a CMAKE_CXX_COMPILER set in a toolchain file passed through extra_cmake_args.
        options.append(f'-DCMAKE_CXX_COMPILER="{make_absolute(compiler_family.host_compiler())}"')

        flags = compiler_family.cpu_args()
        if flags:
            options.append(f'-DCMAKE_CXX_FLAGS="{flags}"')

        return options

    def get_generated_codeobjects(self):
        # CPU target generates inline code
        return []

    @property
    def has_initializer(self):
        return False

    @property
    def has_finalizer(self):
        return False

    def generate_scope(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: ScopeSubgraphView,
        state_id: int,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        entry_node = dfg_scope.source_nodes()[0]
        cpp.presynchronize_streams(sdfg, cfg, dfg_scope, state_id, entry_node, callsite_stream)

        self.generate_node(sdfg, cfg, dfg_scope, state_id, entry_node, function_stream, callsite_stream)
        self._dispatcher.dispatch_subgraph(
            sdfg, cfg, dfg_scope, state_id, function_stream, callsite_stream, skip_entry_node=True
        )

    def generate_node(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: ScopeSubgraphView,
        state_id: int,
        node: nodes.Node,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        # Dynamically obtain node generator according to class name
        try:
            gen = getattr(self, "_generate_" + type(node).__name__)
        except AttributeError:
            if isinstance(node, nodes.LibraryNode):
                raise NodeNotExpandedError(sdfg, state_id, dfg.node_id(node))
            raise

        gen(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream)

        # Mark node as "generated"
        self._generated_nodes.add(node)
        self._locals.clear_scope(self._ldepth + 1)

    def _viewed_data_is_const(self, sdfg: SDFG, viewed_dnode: nodes.AccessNode) -> bool:
        """Whether the viewed data is already declared ``const``. It is allocated before the view,
        so its registered ctype is available.

        :param sdfg: The SDFG owning the descriptors.
        :param viewed_dnode: The access node the view aliases.
        :return: True if the viewed data is emitted as pointer-to-const.
        """
        for key in (self.ptr(viewed_dnode.data, viewed_dnode.desc(sdfg), sdfg), viewed_dnode.data):
            try:
                _, ctype = self._dispatcher.defined_vars.get(key)
            except KeyError:
                continue
            return ctype.strip().startswith("const ")
        return False

    def allocate_view(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: SDFGState,
        state_id: int,
        node: nodes.AccessNode,
        global_stream: CodeIOStream,
        declaration_stream: CodeIOStream,
        allocation_stream: CodeIOStream,
        decouple_array_interfaces: bool = False,
    ) -> None:
        """
        Allocates (creates pointer and refers to original) a view of an
        existing array, scalar, or view.
        """

        name = node.data
        nodedesc = node.desc(sdfg)
        ptrname = self.ptr(name, nodedesc, sdfg)

        # Check if array is already declared
        declared = self._dispatcher.declared_arrays.has(ptrname)

        # Check directionality of view (referencing dst or src)
        edge = sdutils.get_view_edge(dfg, node)

        # We need to know if this is a read or a write variation
        is_write = edge.src is node

        # Allocate the viewed data before the view, if necessary
        mpath = dfg.memlet_path(edge)
        viewed_dnode: nodes.AccessNode = mpath[-1].dst if is_write else mpath[0].src
        viewed_desc = viewed_dnode.desc(sdfg)
        # A declared array is allocated by the state the frame generator chose; a view in a later state must not
        # allocate it again, or it reads a fresh buffer instead of what the earlier state wrote.
        if not self._dispatcher.declared_arrays.has(self.ptr(viewed_dnode.data, viewed_desc, sdfg)):
            self._dispatcher.dispatch_allocate(
                sdfg, cfg, dfg, state_id, viewed_dnode, viewed_desc, global_stream, allocation_stream
            )

        # Memlet points to view, construct mirror memlet
        memlet = edge.data
        if memlet.data == node.data:
            memlet = deepcopy(memlet)
            memlet.data = viewed_dnode.data
            memlet.subset = memlet.dst_subset if is_write else memlet.src_subset
            if memlet.subset is None:
                memlet.subset = subsets.Range.from_array(viewed_dnode.desc(sdfg))

        # A view mirrors its parent's const qualifier: a non-const view of const data is an illegal
        # ``const T* -> T*`` conversion. Keyed off the parent, not the view edge's direction.
        const_view = not isinstance(
            sdfg.arrays[viewed_dnode.data], (data.Structure, data.ContainerArray, data.ContainerView)
        ) and self._viewed_data_is_const(sdfg, viewed_dnode)
        atype, aname, value = cpp.emit_memlet_reference(
            self._dispatcher,
            sdfg,
            memlet,
            name,
            dtypes.pointer(nodedesc.dtype),
            codegen=self,
            ancestor=0,
            is_write=is_write,
            use_offset=True,
            const_read_only_array=const_view,
        )

        # Test for views of container arrays and structs
        if isinstance(sdfg.arrays[viewed_dnode.data], (data.Structure, data.ContainerArray, data.ContainerView)):
            vdesc = sdfg.arrays[viewed_dnode.data]
            ptrname = self.ptr(memlet.data, vdesc, sdfg)
            field_name = None
            if is_write and mpath[-1].dst_conn:
                field_name = mpath[-1].dst_conn
            elif not is_write and mpath[0].src_conn:
                field_name = mpath[0].src_conn

            # Plain view into a container array
            if isinstance(vdesc, data.ContainerArray) and not isinstance(vdesc.stype, data.Structure):
                offset = cpp.cpp_offset_expr(vdesc, memlet.subset)
                value = f"{ptrname}[{offset}]"
            elif field_name is not None:
                if isinstance(vdesc, data.ContainerArray):
                    offset = cpp.cpp_offset_expr(vdesc, memlet.subset)
                    arrexpr = f"{ptrname}[{offset}]"
                    stype = vdesc.stype
                else:
                    arrexpr = f"{ptrname}"
                    stype = vdesc

                value = f"{arrexpr}->{field_name}"
                if isinstance(stype.members[field_name], data.Scalar):
                    value = "&" + value

        if not declared:
            ctypedef = dtypes.pointer(nodedesc.dtype).ctype
            if const_view:
                ctypedef = "const " + ctypedef
            self._dispatcher.declared_arrays.add(aname, DefinedType.Pointer, ctypedef)
            if isinstance(nodedesc, data.StructureView):
                for k, v in nodedesc.members.items():
                    if isinstance(v, data.Data):
                        ctypedef = dtypes.pointer(v.dtype).ctype if isinstance(v, data.Array) else v.dtype.ctype
                        defined_type = DefinedType.Scalar if isinstance(v, data.Scalar) else DefinedType.Pointer
                        self._dispatcher.declared_arrays.add(f"{name}->{k}", defined_type, ctypedef)
                        self._dispatcher.defined_vars.add(f"{name}->{k}", defined_type, ctypedef)
                # TODO: Find a better way to do this (the issue is with pointers of pointers)
                atype = atype.removesuffix("*")
                value = value.removeprefix("&")
            declaration_stream.write(f"{atype} {aname};", cfg, state_id, node)
        allocation_stream.write(f"{aname} = {value};", cfg, state_id, node)

    def allocate_reference(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: SDFGState,
        state_id: int,
        node: nodes.AccessNode,
        global_stream: CodeIOStream,
        declaration_stream: CodeIOStream,
        allocation_stream: CodeIOStream,
    ) -> None:
        name = node.data
        nodedesc = node.desc(sdfg)
        ptrname = self.ptr(name, nodedesc, sdfg)

        # Check if reference is already declared
        declared = self._dispatcher.declared_arrays.has(ptrname)

        if not declared:
            declaration_stream.write(f"{nodedesc.dtype.ctype} *{ptrname};", cfg, state_id, node)
            ctypedef = dtypes.pointer(nodedesc.dtype).ctype
            self._dispatcher.declared_arrays.add(ptrname, DefinedType.Pointer, ctypedef)
            self._dispatcher.defined_vars.add(ptrname, DefinedType.Pointer, ctypedef)

    def declare_array(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.Node,
        nodedesc: data.Data,
        function_stream: CodeIOStream,
        declaration_stream: CodeIOStream,
    ) -> None:
        fsymbols = self._frame.symbols_and_constants(sdfg)
        # NOTE: `dfg` (state) will be None iff `nodedesc` is non-free symbol dependent
        # (see `DaCeCodeGenerator.determine_allocation_lifetime` in `dace.codegen.targets.framecode`).
        # We add the `dfg is not None` check because the `sdutils.is_nonfree_sym_dependent` check will fail if
        # `nodedesc` is a View and `dfg` is None.
        if dfg and not sdutils.is_nonfree_sym_dependent(node, nodedesc, dfg, fsymbols):
            raise NotImplementedError(
                "The declare_array method should only be used for variables "
                "that must have their declaration and allocation separate."
            )

        name = node.root_data
        ptrname = self.ptr(name, nodedesc, sdfg)

        if nodedesc.transient is False:
            return

        # Check if array is already declared
        if self._dispatcher.declared_arrays.has(ptrname):
            return

        # Compute array size
        arrsize = nodedesc.total_size

        if nodedesc.storage == dtypes.StorageType.CPU_Heap or nodedesc.storage == dtypes.StorageType.Register:
            ctypedef = dtypes.pointer(nodedesc.dtype).ctype

            declaration_stream.write(f"{nodedesc.dtype.ctype} *{name} = nullptr;\n", cfg, state_id, node)
            self._dispatcher.declared_arrays.add(name, DefinedType.Pointer, ctypedef)
            return
        elif nodedesc.storage is dtypes.StorageType.CPU_ThreadLocal:
            # Define pointer once
            # NOTE: OpenMP threadprivate storage MUST be declared globally.
            function_stream.write(
                f"{nodedesc.dtype.ctype} *{name} = nullptr;\n#pragma omp threadprivate({name})",
                cfg,
                state_id,
                node,
            )
            self._dispatcher.declared_arrays.add_global(name, DefinedType.Pointer, f"{nodedesc.dtype.ctype} *")
        else:
            raise NotImplementedError("Unimplemented storage type " + str(nodedesc.storage))

    def allocate_array(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.AccessNode,
        nodedesc: data.Data,
        function_stream: CodeIOStream,
        declaration_stream: CodeIOStream,
        allocation_stream: CodeIOStream,
        allocate_nested_data: bool = True,
    ) -> None:
        alloc_name = self.ptr(node.data, nodedesc, sdfg)
        name = alloc_name

        tokens = node.data.split(".")
        top_desc = sdfg.arrays[tokens[0]]
        # NOTE: Assuming here that all Structure members share transient/storage/lifetime properties.
        # TODO: Study what is needed in the DaCe stack to ensure this assumption is correct.
        top_transient = top_desc.transient
        top_storage = top_desc.storage
        top_lifetime = top_desc.lifetime

        if top_transient is False:
            return

        # Check if array is already allocated
        if self._dispatcher.defined_vars.has(name):
            return

        if len(tokens) > 1:
            for i in range(len(tokens) - 1):
                tmp_name = ".".join(tokens[: i + 1])
                tmp_alloc_name = self.ptr(tmp_name, sdfg.arrays[tmp_name], sdfg)
                if not self._dispatcher.defined_vars.has(tmp_alloc_name):
                    self.allocate_array(
                        sdfg,
                        cfg,
                        dfg,
                        state_id,
                        nodes.AccessNode(tmp_name),
                        sdfg.arrays[tmp_name],
                        function_stream,
                        declaration_stream,
                        allocation_stream,
                        allocate_nested_data=False,
                    )
            declared = True
        else:
            # Check if array is already declared
            declared = self._dispatcher.declared_arrays.has(name)

        define_var = self._dispatcher.defined_vars.add
        if top_lifetime in (dtypes.AllocationLifetime.Persistent, dtypes.AllocationLifetime.External):
            define_var = self._dispatcher.defined_vars.add_global
            nodedesc = update_persistent_desc(nodedesc, sdfg)

        # Compute array size
        arrsize = nodedesc.total_size

        on_stack = register_array_on_stack(sdfg, nodedesc, arrsize, top_lifetime, declared)

        if isinstance(nodedesc, data.Structure) and not isinstance(nodedesc, data.StructureView):
            declaration_stream.write(f"{nodedesc.ctype} {name} = new {nodedesc.dtype.base_type};\n")
            define_var(name, DefinedType.Pointer, nodedesc.ctype)
            if allocate_nested_data:
                for k, v in nodedesc.members.items():
                    if isinstance(v, data.Data):
                        ctypedef = dtypes.pointer(v.dtype).ctype if isinstance(v, data.Array) else v.dtype.ctype
                        defined_type = DefinedType.Scalar if isinstance(v, data.Scalar) else DefinedType.Pointer
                        self._dispatcher.declared_arrays.add(f"{name}->{k}", defined_type, ctypedef)
                        if isinstance(v, data.Scalar):
                            # NOTE: Scalar members are already defined in the struct definition.
                            self._dispatcher.defined_vars.add(f"{name}->{k}", defined_type, ctypedef)
                        else:
                            self.allocate_array(
                                sdfg,
                                cfg,
                                dfg,
                                state_id,
                                nodes.AccessNode(f"{name}.{k}"),
                                v,
                                function_stream,
                                declaration_stream,
                                allocation_stream,
                            )
            return
        if isinstance(nodedesc, data.View):
            return self.allocate_view(
                sdfg, cfg, dfg, state_id, node, function_stream, declaration_stream, allocation_stream
            )
        if isinstance(nodedesc, data.Reference):
            return self.allocate_reference(
                sdfg, cfg, dfg, state_id, node, function_stream, declaration_stream, allocation_stream
            )
        if isinstance(nodedesc, data.Scalar):
            if node.setzero:
                declaration_stream.write(f"{nodedesc.dtype.ctype} {name} = 0;\n", cfg, state_id, node)
            else:
                declaration_stream.write(f"{nodedesc.dtype.ctype} {name};\n", cfg, state_id, node)
            define_var(name, DefinedType.Scalar, nodedesc.dtype.ctype)
        elif isinstance(nodedesc, data.Stream):
            ###################################################################
            # Stream directly connected to an array

            if is_array_stream_view(sdfg, dfg, node):
                if state_id is None:
                    raise SyntaxError("Stream-view of array may not be defined in more than one state")

                arrnode = sdfg.arrays[nodedesc.sink]
                state: SDFGState = cfg.nodes()[state_id]
                edges = state.out_edges(node)
                if len(edges) > 1:
                    raise NotImplementedError("Cannot handle streams writing to multiple arrays.")

                memlet_path = state.memlet_path(edges[0])
                # Allocate the array before its stream view, if necessary
                self.allocate_array(
                    sdfg,
                    cfg,
                    dfg,
                    state_id,
                    memlet_path[-1].dst,
                    memlet_path[-1].dst.desc(sdfg),
                    function_stream,
                    declaration_stream,
                    allocation_stream,
                )

                array_expr = cpp.copy_expr(self._dispatcher, sdfg, nodedesc.sink, edges[0].data)
                threadlocal = ""
                threadlocal_stores = [dtypes.StorageType.CPU_ThreadLocal, dtypes.StorageType.Register]
                if sdfg.arrays[nodedesc.sink].storage in threadlocal_stores or nodedesc.storage in threadlocal_stores:
                    threadlocal = "Threadlocal"
                ctype = f"dace::ArrayStreamView{threadlocal}<{arrnode.dtype.ctype}>"
                declaration_stream.write(
                    f"{ctype} {name} ({array_expr});\n",
                    cfg,
                    state_id,
                    node,
                )
                define_var(name, DefinedType.Stream, ctype)
                return

            ###################################################################
            # Regular stream

            dtype = nodedesc.dtype.ctype
            ctypedef = f"dace::Stream<{dtype}>"
            if nodedesc.buffer_size != 0:
                definition = f"{ctypedef} {name}({nodedesc.buffer_size});"
            else:
                definition = f"{ctypedef} {name};"

            declaration_stream.write(definition, cfg, state_id, node)
            define_var(name, DefinedType.Stream, ctypedef)

        elif nodedesc.storage == dtypes.StorageType.CPU_Heap or (
            nodedesc.storage == dtypes.StorageType.Register and not on_stack
        ):
            if nodedesc.storage == dtypes.StorageType.Register:
                if symbolic.issymbolic(arrsize, sdfg.constants):
                    warnings.warn(
                        f"Variable-length array {name} with size {cpp.sym2cpp(arrsize)} "
                        "detected and was allocated on the heap instead of "
                        f"{nodedesc.storage}. To force allocation on the stack, set the "
                        "storage type to Register with force=True."
                    )
                else:
                    warnings.warn(
                        f"Register array {name} with {cpp.sym2cpp(arrsize)} elements was allocated on the "
                        "heap instead of the stack"
                    )

            ctypedef = dtypes.pointer(nodedesc.dtype).ctype

            if not declared:
                declaration_stream.write(f"{nodedesc.dtype.ctype} *{name};\n", cfg, state_id, node)
            allocation = f"new {nodedesc.dtype.ctype} [{cpp.sym2cpp(arrsize)}]"
            if _use_aligned_operator_new(nodedesc):
                align_value = 64 if nodedesc.alignment == 0 else nodedesc.alignment
                allocation = f"dace::aligned_new_array<{nodedesc.dtype.ctype}>({cpp.sym2cpp(arrsize)}, {align_value})"
            allocation_stream.write(f"{alloc_name} = {allocation};\n", cfg, state_id, node)
            define_var(name, DefinedType.Pointer, ctypedef)

            if node.setzero:
                allocation_stream.write(
                    f"memset({alloc_name}, 0, sizeof({nodedesc.dtype.ctype})*{cpp.sym2cpp(arrsize)});"
                )
            if nodedesc.start_offset != 0:
                allocation_stream.write(f"{alloc_name} += {cpp.sym2cpp(nodedesc.start_offset)};\n", cfg, state_id, node)

            return
        elif nodedesc.storage == dtypes.StorageType.Register:
            ctypedef = dtypes.pointer(nodedesc.dtype).ctype
            if nodedesc.start_offset != 0:
                raise NotImplementedError("Start offset unsupported for registers")
            # A VLA is neither alignable nor brace-initializable, so it zeroes by assignment. Its bound
            # must be positive, while a symbolic extent may evaluate to zero.
            variable_length_array = symbolic.issymbolic(arrsize, sdfg.constants)
            bound = cpp.sym2cpp(symbolic.sympy.Max(1, arrsize) if variable_length_array else arrsize)
            alignment = "" if variable_length_array else "  DACE_ALIGN(64)"
            if node.setzero and not variable_length_array:
                declaration_stream.write(
                    f"{nodedesc.dtype.ctype} {name}[{bound}]{alignment} = {{0}};\n",
                    cfg,
                    state_id,
                    node,
                )
                define_var(name, DefinedType.Pointer, ctypedef)
                return
            declaration_stream.write(
                f"{nodedesc.dtype.ctype} {name}[{bound}]{alignment};\n",
                cfg,
                state_id,
                node,
            )
            if node.setzero:
                allocation_stream.write(
                    "memset(%s, 0, sizeof(%s)*(%s));\n" % (name, nodedesc.dtype.ctype, bound), cfg, state_id, node
                )
            define_var(name, DefinedType.Pointer, ctypedef)
            return
        elif nodedesc.storage is dtypes.StorageType.CPU_ThreadLocal:
            # Define pointer once
            # NOTE: OpenMP threadprivate storage MUST be declared globally.
            if not declared:
                function_stream.write(
                    f"{nodedesc.dtype.ctype} *{name};\n#pragma omp threadprivate({name})",
                    cfg,
                    state_id,
                    node,
                )
                self._dispatcher.declared_arrays.add_global(name, DefinedType.Pointer, f"{nodedesc.dtype.ctype} *")

            # Allocate in each OpenMP thread
            allocation = f"new {nodedesc.dtype.ctype} [{cpp.sym2cpp(arrsize)}]"
            if _use_aligned_operator_new(nodedesc):
                align_value = 64 if nodedesc.alignment == 0 else nodedesc.alignment
                allocation = f"dace::aligned_new_array<{nodedesc.dtype.ctype}>({cpp.sym2cpp(arrsize)}, {align_value})"

            allocation_stream.write(
                f"""
                #pragma omp parallel
                {{
                    {alloc_name} = {allocation};""",
                cfg,
                state_id,
                node,
            )
            if node.setzero:
                allocation_stream.write(
                    f"memset({alloc_name}, 0, sizeof({nodedesc.dtype.ctype})*{cpp.sym2cpp(arrsize)});"
                )
            if nodedesc.start_offset != 0:
                allocation_stream.write(f"{alloc_name} += {cpp.sym2cpp(nodedesc.start_offset)};\n", cfg, state_id, node)

            # Close OpenMP parallel section
            allocation_stream.write("}")
            self._dispatcher.defined_vars.add_global(name, DefinedType.Pointer, f"{nodedesc.dtype.ctype} *")
        else:
            raise NotImplementedError("Unimplemented storage type " + str(nodedesc.storage))

    def deallocate_array(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.AccessNode,
        nodedesc: data.Data,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        arrsize = nodedesc.total_size

        alloc_name = self.ptr(node.data, nodedesc, sdfg)
        if isinstance(nodedesc, data.Array) and nodedesc.start_offset != 0:
            alloc_name = f"({alloc_name} - {cpp.sym2cpp(nodedesc.start_offset)})"

        declared = self._dispatcher.declared_arrays.has(alloc_name)
        if declared:
            is_global = nodedesc.lifetime in (
                dtypes.AllocationLifetime.Global,
                dtypes.AllocationLifetime.Persistent,
                dtypes.AllocationLifetime.External,
            )
            self._dispatcher.declared_arrays.remove(alloc_name, is_global=is_global)

        if isinstance(nodedesc, (data.Scalar, data.View, data.Stream, data.Reference)):
            return
        elif nodedesc.storage == dtypes.StorageType.CPU_Heap or (
            nodedesc.storage == dtypes.StorageType.Register
            and not register_array_on_stack(sdfg, nodedesc, arrsize, nodedesc.lifetime, declared)
        ):
            if isinstance(nodedesc, data.Array):
                if _use_aligned_operator_new(nodedesc):
                    align_value = 64 if nodedesc.alignment == 0 else nodedesc.alignment
                    callsite_stream.write(
                        f"dace::aligned_delete_array({alloc_name}, {align_value});\n", cfg, state_id, node
                    )
                else:
                    callsite_stream.write(f"delete[] {alloc_name};\n", cfg, state_id, node)
            else:
                callsite_stream.write(f"delete {alloc_name};\n", cfg, state_id, node)
        elif nodedesc.storage is dtypes.StorageType.CPU_ThreadLocal:
            # Deallocate in each OpenMP thread
            if isinstance(nodedesc, data.Array):
                if _use_aligned_operator_new(nodedesc):
                    align_value = 64 if nodedesc.alignment == 0 else nodedesc.alignment
                    delete_stmt = f"dace::aligned_delete_array({alloc_name}, {align_value});"
                else:
                    delete_stmt = f"delete[] {alloc_name};"
            else:
                delete_stmt = f"delete {alloc_name};"
            callsite_stream.write(
                f"""#pragma omp parallel
                {{
                    {delete_stmt}
                }}""",
                cfg,
                state_id,
                node,
            )
        else:
            return

    def copy_memory(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        src_node: nodes.Tasklet | nodes.AccessNode,
        dst_node: nodes.Tasklet | nodes.AccessNode,
        edge: tuple[nodes.Node, str | None, nodes.Node, str | None, mmlt.Memlet],
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        if isinstance(src_node, nodes.Tasklet):
            src_storage = dtypes.StorageType.Register
            try:
                src_parent = dfg.entry_node(src_node)
            except KeyError:
                src_parent = None
            dst_schedule = None if src_parent is None else src_parent.map.schedule
        else:
            src_storage = src_node.desc(sdfg).storage

        if isinstance(dst_node, nodes.Tasklet):
            dst_storage = dtypes.StorageType.Register
        else:
            dst_storage = dst_node.desc(sdfg).storage

        try:
            dst_parent = dfg.entry_node(dst_node)
        except KeyError:
            dst_parent = None
        dst_schedule = None if dst_parent is None else dst_parent.map.schedule

        state_dfg = cfg.node(state_id)

        # Emit actual copy
        self._emit_copy(
            sdfg,
            cfg,
            state_id,
            src_node,
            src_storage,
            dst_node,
            dst_storage,
            dst_schedule,
            edge,
            state_dfg,
            callsite_stream,
        )

    def _emit_copy(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        state_id: int,
        src_node: nodes.Node,
        src_storage: dtypes.StorageType,
        dst_node: nodes.Node,
        dst_storage: dtypes.StorageType,
        dst_schedule: dtypes.ScheduleType,
        edge: tuple[nodes.Node, str | None, nodes.Node, str | None, mmlt.Memlet],
        dfg: StateSubgraphView,
        stream: CodeIOStream,
    ) -> None:
        u, uconn, v, vconn, memlet = edge
        orig_vconn = vconn

        # Determine memlet directionality
        if isinstance(src_node, nodes.AccessNode) and validate_memlet_data(memlet.data, src_node.data):
            write = True
        elif isinstance(dst_node, nodes.AccessNode) and validate_memlet_data(memlet.data, dst_node.data):
            write = False
        elif uconn is None and vconn is None and memlet.data is None and dst_schedule == dtypes.ScheduleType.Sequential:
            # Sequential dependency edge
            return
        else:
            raise LookupError("Memlet does not point to any of the nodes")

        if isinstance(dst_node, nodes.Tasklet):
            # Copy into tasklet
            stream.write(
                "    " + self.memlet_definition(sdfg, memlet, False, vconn, dst_node.in_connectors[vconn]),
                cfg,
                state_id,
                [src_node, dst_node],
            )
            return
        elif isinstance(src_node, nodes.Tasklet):
            # Copy out of tasklet
            stream.write(
                "    " + self.memlet_definition(sdfg, memlet, True, uconn, src_node.out_connectors[uconn]),
                cfg,
                state_id,
                [src_node, dst_node],
            )
            return
        else:  # Copy array-to-array
            src_nodedesc = src_node.desc(sdfg)
            dst_nodedesc = dst_node.desc(sdfg)

            if (
                write
                and isinstance(dst_nodedesc, data.Scalar)
                and "." in dst_node.data
                and isinstance(sdfg.arrays[dst_node.data.split(".")[0]], data.PythonClass)
            ):
                self._emit_pythonclass_scalar_setter(
                    dst_node.data,
                    dst_nodedesc.dtype.ctype,
                    self._pythonclass_scalar_source_expr(sdfg, cfg.nodes()[state_id], edge, src_node, dst_node),
                    stream,
                    cfg,
                    state_id,
                    [src_node, dst_node],
                )
                return

            if write:
                vconn = self.ptr(dst_node.data, dst_nodedesc, sdfg)
            ctype = dst_nodedesc.dtype.ctype

            #############################################
            # Corner cases

            # Setting a reference
            if isinstance(dst_nodedesc, data.Reference) and orig_vconn == "set":
                if "." in dst_node.data and isinstance(sdfg.arrays[dst_node.data.split(".")[0]], data.PythonClass):
                    self._emit_pythonclass_array_reference_set(
                        sdfg, cfg.nodes()[state_id], edge, src_node, dst_node, src_nodedesc, stream, cfg, state_id
                    )
                    return
                srcptr = self.ptr(src_node.data, src_nodedesc, sdfg)
                defined_type, _ = self._dispatcher.defined_vars.get(srcptr)
                # A reference is a plain pointer, but it may be set from a read-only (const-qualified) argument,
                # e.g. an input array of a nested SDFG; cast to the reference's own pointer type.
                stream.write(
                    "%s = (%s)(%s);"
                    % (
                        vconn,
                        dtypes.pointer(dst_nodedesc.dtype).ctype,
                        cpp.cpp_ptr_expr(sdfg, memlet, defined_type, codegen=self),
                    ),
                    cfg,
                    state_id,
                    [src_node, dst_node],
                )
                return

            # Writing from/to a stream. The memlet may be anchored at either
            # end, so the descriptors of both access nodes decide, not just
            # the one the memlet happens to name: a source-anchored
            # array-to-stream copy (what ``sdfg_to_tree`` normalizes every
            # such copy to) reaches the array-copy path below otherwise, which
            # cannot compute strides for a stream.
            if (
                isinstance(sdfg.arrays[memlet.data], data.Stream)
                or (isinstance(src_node, nodes.AccessNode) and isinstance(src_nodedesc, data.Stream))
                or (isinstance(dst_node, nodes.AccessNode) and isinstance(dst_nodedesc, data.Stream))
            ):
                # Identify whether a stream is writing to an array
                if isinstance(dst_nodedesc, (data.Scalar, data.Array)) and isinstance(src_nodedesc, data.Stream):
                    # Stream -> Array - pop bulk
                    if getattr(src_nodedesc, "sink", None) == dst_node.data:
                        # Do nothing: the pushes wrote the array directly
                        # through the view ``allocate_array`` declared. That
                        # decision is the one that counts, so this reads its
                        # record (``sink``, set by ``is_array_stream_view``)
                        # rather than re-deciding: the check is per access
                        # NODE, and a stream that is also an input of the
                        # scope writing it has two of them, so asking again
                        # here could skip a copy no view was ever emitted for.
                        return

                    array_subset = memlet.subset if memlet.data == dst_node.data else memlet.other_subset
                    if array_subset is None:  # Need to use entire array
                        array_subset = subsets.Range.from_array(dst_nodedesc)

                    # stream_subset = (memlet.subset
                    #                  if memlet.data == src_node.data else
                    #                  memlet.other_subset)
                    stream_subset = memlet.subset
                    if memlet.data != src_node.data and memlet.other_subset:
                        stream_subset = memlet.other_subset

                    stream_expr = cpp.cpp_offset_expr(src_nodedesc, stream_subset)
                    array_expr = cpp.cpp_offset_expr(dst_nodedesc, array_subset)
                    assert functools.reduce(lambda a, b: a * b, src_nodedesc.shape, 1) == 1
                    if memlet.dynamic:
                        stream.write(
                            self._stream_try_pop(
                                sdfg, dfg, src_node, src_nodedesc, dst_node, dst_nodedesc, array_subset
                            ),
                            cfg,
                            state_id,
                            [src_node, dst_node],
                        )
                        return
                    stream.write(
                        f"{self.ptr(src_node.data, src_nodedesc, sdfg)}.pop(&{self.ptr(dst_node.data, dst_nodedesc, sdfg)}[{array_expr}], {cpp.sym2cpp(array_subset.num_elements())});",
                        cfg,
                        state_id,
                        [src_node, dst_node],
                    )
                    return
                # Array -> Stream - push bulk
                if isinstance(src_nodedesc, (data.Scalar, data.Array)) and isinstance(dst_nodedesc, data.Stream):
                    if isinstance(src_nodedesc, data.Scalar):
                        stream.write(
                            f"{self.ptr(dst_node.data, dst_nodedesc, sdfg)}.push({self.ptr(src_node.data, src_nodedesc, sdfg)});",
                            cfg,
                            state_id,
                            [src_node, dst_node],
                        )
                    elif hasattr(src_nodedesc, "src"):  # Array-stream view, ``src`` set by is_array_stream_view
                        stream.write(
                            f"{self.ptr(dst_node.data, dst_nodedesc, sdfg)}.push({self.ptr(src_nodedesc.src, sdfg.arrays[src_nodedesc.src], sdfg)});",
                            cfg,
                            state_id,
                            [src_node, dst_node],
                        )
                    else:
                        # The memlet narrows the connector's container to the element being pushed
                        push_subset = memlet.subset
                        if memlet.data != src_node.data and memlet.other_subset:
                            push_subset = memlet.other_subset
                        if push_subset is None:
                            push_subset = subsets.Range.from_array(src_nodedesc)
                        copysize = " * ".join([cpp.sym2cpp(s) for s in push_subset.size()])
                        stream.write(
                            f"{self.ptr(dst_node.data, dst_nodedesc, sdfg)}.push(&{self.ptr(src_node.data, src_nodedesc, sdfg)}[{cpp.cpp_offset_expr(src_nodedesc, push_subset)}], {copysize});",
                            cfg,
                            state_id,
                            [src_node, dst_node],
                        )
                    return
                else:
                    # Unknown case
                    raise NotImplementedError

            #############################################

            state_dfg: SDFGState = cfg.nodes()[state_id]

            if (
                isinstance(dst_nodedesc, data.Reference)
                and edge.dst_conn == "set"
                and "." in dst_node.data
                and isinstance(sdfg.arrays[dst_node.data.split(".")[0]], data.PythonClass)
            ):
                return

            copy_shape, src_strides, dst_strides, src_expr, dst_expr = cpp.memlet_copy_to_absolute_strides(
                self._dispatcher, sdfg, state_dfg, edge, src_node, dst_node
            )

            # Which numbers to include in the variable argument part
            dynshape, dynsrc, dyndst = 1, 1, 1

            # Dynamic copy dimensions
            if any(symbolic.issymbolic(s, sdfg.constants) for s in copy_shape):
                copy_tmpl = "Dynamic<{type}, {veclen}, {aligned}, {dims}>".format(
                    type=ctype,
                    veclen=1,  # Taken care of in "type"
                    aligned="false",
                    dims=len(copy_shape),
                )
            else:  # Static copy dimensions
                copy_tmpl = "<{type}, {veclen}, {aligned}, {dims}>".format(
                    type=ctype,
                    veclen=1,  # Taken care of in "type"
                    aligned="false",
                    dims=", ".join(cpp.sym2cpp(copy_shape)),
                )
                dynshape = 0

            # Constant src/dst dimensions
            if not any(symbolic.issymbolic(s, sdfg.constants) for s in dst_strides):
                # Constant destination
                shape_tmpl = "template ConstDst<{}>".format(", ".join(cpp.sym2cpp(dst_strides)))
                dyndst = 0
            elif not any(symbolic.issymbolic(s, sdfg.constants) for s in src_strides):
                # Constant source
                shape_tmpl = "template ConstSrc<{}>".format(", ".join(cpp.sym2cpp(src_strides)))
                dynsrc = 0
            else:
                # Both dynamic
                shape_tmpl = "Dynamic"

            # Parameter pack handling
            stride_tmpl_args = [0] * (dynshape + dynsrc + dyndst) * len(copy_shape)
            j = 0
            for shape, src, dst in zip(copy_shape, src_strides, dst_strides):
                if dynshape > 0:
                    stride_tmpl_args[j] = shape
                    j += 1
                if dynsrc > 0:
                    stride_tmpl_args[j] = src
                    j += 1
                if dyndst > 0:
                    stride_tmpl_args[j] = dst
                    j += 1

            copy_args = (
                [src_expr, dst_expr]
                + ([] if memlet.wcr is None else [cpp.unparse_cr(sdfg, memlet.wcr, dst_nodedesc.dtype)])
                + cpp.sym2cpp(stride_tmpl_args)
            )

            # Instrumentation: Pre-copy
            for instr in self._dispatcher.instrumentation.values():
                if instr is not None:
                    instr.on_copy_begin(
                        sdfg,
                        cfg,
                        state_dfg,
                        src_node,
                        dst_node,
                        edge,
                        stream,
                        None,
                        copy_shape,
                        src_strides,
                        dst_strides,
                    )

            nc = True
            if memlet.wcr is not None:
                nc = not cpp.is_write_conflicted(dfg, edge, sdfg_schedule=self._toplevel_schedule)
            if nc:
                stream.write(
                    """
                    dace::CopyND{copy_tmpl}::{shape_tmpl}::{copy_func}(
                        {copy_args});""".format(
                        copy_tmpl=copy_tmpl,
                        shape_tmpl=shape_tmpl,
                        copy_func="Copy" if memlet.wcr is None else "Accumulate",
                        copy_args=", ".join(copy_args),
                    ),
                    cfg,
                    state_id,
                    [src_node, dst_node],
                )
            elif dynshape == 1:
                warnings.warn(
                    "Performance warning: Emitting dynamically-shaped atomic write-conflict resolution of an array."
                )
                stream.write(
                    """
                        dace::CopyND{copy_tmpl}::{shape_tmpl}::Accumulate_atomic(
                        {copy_args});""".format(
                        copy_tmpl=copy_tmpl,
                        shape_tmpl=shape_tmpl,
                        copy_args=", ".join(copy_args),
                    ),
                    cfg,
                    state_id,
                    [src_node, dst_node],
                )
            elif copy_shape == [1]:  # Special case: accumulating one element
                dst_expr = self.memlet_view_ctor(sdfg, memlet, dst_nodedesc.dtype, True)
                stream.write(
                    self.write_and_resolve_expr(
                        sdfg, memlet, nc, dst_expr, "*(" + src_expr + ")", dtype=dst_nodedesc.dtype
                    )
                    + ";",
                    cfg,
                    state_id,
                    [src_node, dst_node],
                )
            else:
                warnings.warn(
                    "Minor performance warning: Emitting statically-"
                    "shaped atomic write-conflict resolution of an array."
                )
                stream.write(
                    """
                        dace::CopyND{copy_tmpl}::{shape_tmpl}::Accumulate_atomic(
                        {copy_args});""".format(
                        copy_tmpl=copy_tmpl,
                        shape_tmpl=shape_tmpl,
                        copy_args=", ".join(copy_args),
                    ),
                    cfg,
                    state_id,
                    [src_node, dst_node],
                )

        #############################################################
        # Instrumentation: Post-copy
        for instr in self._dispatcher.instrumentation.values():
            if instr is not None:
                instr.on_copy_end(sdfg, cfg, state_dfg, src_node, dst_node, edge, stream, None)
        #############################################################

    ###########################################################################
    # Memlet handling

    def write_and_resolve_expr(
        self,
        sdfg: SDFG,
        memlet: mmlt.Memlet,
        nc: bool,
        outname: str,
        inname: str,
        indices=None,
        dtype=None,
        acq_rel: bool = False,
    ):
        """
        Emits a conflict resolution call from a memlet.

        :param acq_rel: Whether the program reads the old value that the update returns, which makes the atomic
                        update acquire-release (see ``dace::wcr_acq_rel``). Otherwise, it is relaxed.
        """
        redtype = operations.detect_reduction_type(memlet.wcr)
        atomic = "_atomic" if not nc else ""
        ptrname = self.ptr(memlet.data, sdfg.arrays[memlet.data], sdfg)
        defined_type, _ = self._dispatcher.defined_vars.get(ptrname)
        if isinstance(indices, str):
            ptr = f"{cpp.cpp_ptr_expr(sdfg, memlet, defined_type, codegen=self)} + {indices}"
        else:
            ptr = cpp.cpp_ptr_expr(sdfg, memlet, defined_type, indices=indices, codegen=self)

        if isinstance(dtype, dtypes.pointer):
            dtype = dtype.base_type

        # If there is a type mismatch and more than one element is used, cast
        # pointer (vector->vector WCR). Otherwise, generate vector->scalar
        # (horizontal) reduction.
        vec_prefix = ""
        vec_suffix = ""
        dst_dtype = sdfg.arrays[memlet.data].dtype
        if isinstance(dtype, dtypes.vector) and not isinstance(dst_dtype, dtypes.vector):
            if memlet.subset.num_elements() != 1:
                ptr = f"({dtype.ctype} *)({ptr})"
            else:
                vec_prefix = "v"
                vec_suffix = f"<{dtype.veclen}>"
                dtype = dtype.base_type
        func = f"{vec_prefix}reduce{atomic}{vec_suffix}"

        # An atomic update whose old value is read is acquire-release
        acq_rel = acq_rel and not nc
        if acq_rel:
            block = sdfg.arrays[memlet.data].storage == dtypes.StorageType.GPU_Shared
            ordered = f"dace::wcr_acq_rel<{'true' if block else 'false'}>"

        # Special call for detected reduction types
        if redtype != dtypes.ReductionType.Custom:
            credtype = "dace::ReductionType::" + str(redtype)[str(redtype).find(".") + 1 :]
            if acq_rel and not vec_prefix:
                return f"{ordered}::fixed<{credtype}, {dtype.ctype}>({ptr}, {inname})"
            update = f"dace::wcr_fixed<{credtype}, {dtype.ctype}>::{func}({ptr}, {inname})"
            return f"{ordered}::fenced([&] {{ return {update}; }})" if acq_rel else update

        # General reduction
        custom_reduction = cpp.unparse_cr(sdfg, memlet.wcr, dtype)
        update = f"dace::wcr_custom<{dtype.ctype}>::{func}<decltype(__dace__reduction_lambda)>(__dace__reduction_lambda, {ptr}, {inname})"
        if acq_rel:
            update = f"{ordered}::fenced([&] {{ return {update}; }})"
        return f"const auto __dace__reduction_lambda = {custom_reduction};\n{update}"

    def process_out_memlets(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        state_id: int,
        node: nodes.Node,
        dfg: StateSubgraphView,
        dispatcher: TargetDispatcher,
        result: CodeIOStream,
        locals_defined: bool,
        function_stream: CodeIOStream,
        skip_wcr: bool = False,
        codegen: TargetCodeGenerator | None = None,
    ):
        codegen = codegen if codegen is not None else self
        state: SDFGState = cfg.nodes()[state_id]
        scope_dict = state.scope_dict()

        # Every thread of every warp of the enclosing thread-block map writes back the results of this node: threads
        # that update the same location may combine their values first (see ``_write_warp_updates``). The map may
        # enclose the nested SDFG of this node, or loops; whether the warp's threads arrive together is checked when
        # they run.
        # Sequential maps (e.g., the loop of a block-strided map) are loops of each thread.
        scope = scope_dict[node]
        scope_state = state
        while True:
            if isinstance(scope, nodes.MapEntry) and scope.map.schedule == dtypes.ScheduleType.Sequential:
                scope = scope_state.entry_node(scope)
            elif scope is None and scope_state.sdfg.parent_nsdfg_node is not None:
                nsdfg_node = scope_state.sdfg.parent_nsdfg_node
                scope_state = scope_state.sdfg.parent
                scope = scope_state.scope_dict()[nsdfg_node]
            else:
                break
        whole_warps = (
            isinstance(node, nodes.CodeNode)
            and isinstance(scope, nodes.MapEntry)
            and scope.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock
            and self._dispatcher.get_scope_dispatcher(scope.map.schedule).runs_on_whole_warps(scope)
        )
        warp_updates: list[tuple[str, str, str, str]] = []

        for edge in dfg.out_edges(node):
            _, uconn, v, _, memlet = edge
            if skip_wcr and memlet.wcr is not None:
                continue
            dst_edge = dfg.memlet_path(edge)[-1]
            dst_node = dst_edge.dst

            # Target is neither a data nor a tasklet node
            if isinstance(node, nodes.AccessNode) and (
                not isinstance(dst_node, nodes.AccessNode) and not isinstance(dst_node, nodes.CodeNode)
            ):
                continue

            # Skip array->code (will be handled as a tasklet input)
            if isinstance(node, nodes.AccessNode) and isinstance(v, nodes.CodeNode):
                continue

            # If the memlet is not pointing to a data node (e.g. tasklet), then
            # the tasklet will take care of the copy
            if not isinstance(dst_node, nodes.AccessNode):
                continue
            # If the memlet is pointing into an array in an inner scope, then
            # the inner scope (i.e., the output array) must handle it
            if scope_dict[node] != scope_dict[dst_node] and scope_contains_scope(scope_dict, node, dst_node):
                continue

            # Array to tasklet (path longer than 1, handled at tasklet entry)
            if node == dst_node:
                continue

            # Tasklet -> array with a memlet. Writing to array is emitted only if the memlet is not empty
            if isinstance(node, nodes.CodeNode) and not edge.data.is_empty():
                if not uconn:
                    raise SyntaxError(
                        f"Cannot copy memlet without a local connector: {str(edge.src)} to {str(edge.dst)}"
                    )

                conntype = node.out_connectors[uconn]
                is_scalar = not isinstance(conntype, dtypes.pointer)
                if isinstance(conntype, dtypes.pointer) and sdfg.arrays[memlet.data].dtype == conntype:
                    is_scalar = True  # Pointer to pointer assignment
                is_stream = isinstance(sdfg.arrays[memlet.data], data.Stream)
                is_refset = isinstance(sdfg.arrays[memlet.data], data.Reference) and dst_edge.dst_conn == "set"
                is_pythonclass_scalar = (
                    is_scalar
                    and "." in memlet.data
                    and isinstance(sdfg.arrays[memlet.data], data.Scalar)
                    and isinstance(sdfg.arrays[memlet.data.split(".")[0]], data.PythonClass)
                )

                if (is_scalar and not memlet.dynamic and not is_stream) or is_refset:
                    if (
                        is_refset
                        and "." in memlet.data
                        and isinstance(sdfg.arrays[memlet.data.split(".")[0]], data.PythonClass)
                    ):
                        continue
                    out_local_name = "    __" + uconn
                    in_local_name = uconn
                    if not locals_defined:
                        out_local_name = codegen.memlet_ctor(sdfg, memlet, node.out_connectors[uconn], True)
                        in_memlets = [d for _, _, _, _, d in dfg.in_edges(node)]
                        assert len(in_memlets) == 1
                        in_local_name = codegen.memlet_ctor(sdfg, in_memlets[0], node.out_connectors[uconn], False)

                    if memlet.wcr is not None:
                        nc = not cpp.is_write_conflicted(dfg, edge, sdfg_schedule=self._toplevel_schedule)
                        combinable = (
                            self._warp_combinable_update(sdfg, memlet, nc, node.out_connectors[uconn])
                            if locals_defined and whole_warps
                            else None
                        )
                        if combinable is not None:
                            warp_updates.append((*combinable, in_local_name))
                            continue
                        write_expr = (
                            codegen.write_and_resolve_expr(
                                sdfg, memlet, nc, out_local_name, in_local_name, dtype=node.out_connectors[uconn]
                            )
                            + ";"
                        )
                    else:
                        if isinstance(node, nodes.NestedSDFG):
                            # This case happens with nested SDFG outputs,
                            # which we skip since the memlets are references
                            continue
                        desc = sdfg.arrays[memlet.data]
                        if is_pythonclass_scalar:
                            write_expr = self._emit_pythonclass_scalar_setter_expr(
                                memlet.data, desc.dtype.ctype, in_local_name
                            )
                            result.write(write_expr, cfg, state_id, node)
                            continue
                        ptrname = codegen.ptr(memlet.data, desc, sdfg)
                        is_global = desc.lifetime in (
                            dtypes.AllocationLifetime.Global,
                            dtypes.AllocationLifetime.Persistent,
                            dtypes.AllocationLifetime.External,
                        )
                        try:
                            defined_type, _ = self._dispatcher.declared_arrays.get(ptrname, is_global=is_global)
                        except KeyError:
                            defined_type, _ = self._dispatcher.defined_vars.get(ptrname, is_global=is_global)

                        if defined_type == DefinedType.Scalar:
                            mname = codegen.ptr(memlet.data, desc, sdfg)
                            write_expr = f"{mname} = {in_local_name};"
                        elif defined_type == DefinedType.Pointer and is_refset:
                            mname = codegen.ptr(memlet.data, desc, sdfg)
                            write_expr = f"{mname} = {in_local_name};"
                        else:
                            desc_dtype = desc.dtype
                            expr = cpp.cpp_array_expr(sdfg, memlet, codegen=codegen)
                            write_expr = codegen.make_ptr_assignment(in_local_name, conntype, expr, desc_dtype)

                    # Write out
                    result.write(write_expr, cfg, state_id, node)

            # Dispatch array-to-array outgoing copies here
            elif isinstance(node, nodes.AccessNode):
                if dst_node != node and not isinstance(dst_node, nodes.Tasklet):
                    dispatcher.dispatch_copy(
                        node,
                        dst_node,
                        edge,
                        sdfg,
                        cfg,
                        dfg,
                        state_id,
                        function_stream,
                        result,
                    )

        if warp_updates:
            result.write(self._write_warp_updates(warp_updates), cfg, state_id, node)

    def _warp_combinable_update(
        self, sdfg: SDFG, memlet: mmlt.Memlet, nc: bool, dtype: dtypes.typeclass
    ) -> tuple[str, str, str] | None:
        """
        Returns the location, reduction type and value type (in C++) of an atomic update of GPU memory that the
        threads of a warp may combine before one of them applies it: a built-in, commutative reduction of
        floating-point values. Contending atomic floating-point updates are slow (in shared memory, they are
        compare-and-swap loops); the compiler already combines integer ones. Returns None for any other update.
        """
        storage = sdfg.arrays[memlet.data].storage
        if nc or storage not in (dtypes.StorageType.GPU_Shared, dtypes.StorageType.GPU_Global):
            return None
        if isinstance(dtype, dtypes.pointer):
            dtype = dtype.base_type
        if dtype not in (dtypes.float32, dtypes.float64):
            return None
        redtype = operations.detect_reduction_type(memlet.wcr)
        if redtype in (
            dtypes.ReductionType.Custom,
            dtypes.ReductionType.Exchange,
            dtypes.ReductionType.Min_Location,
            dtypes.ReductionType.Max_Location,
        ):
            return None
        ptrname = self.ptr(memlet.data, sdfg.arrays[memlet.data], sdfg)
        defined_type, _ = self._dispatcher.defined_vars.get(ptrname)
        ptr = cpp.cpp_ptr_expr(sdfg, memlet, defined_type, codegen=self)
        return ptr, "dace::ReductionType::" + redtype.name, dtype.ctype

    @staticmethod
    def _write_warp_updates(updates: list[tuple[str, str, str, str]]) -> str:
        """
        Returns the code of atomic updates (location, reduction type, value type, value) that the threads of a warp
        combine first if they all update the same locations, in one branch for all of them (with a branch per
        update, the compiler cannot tell that the warp is whole at the next update's shuffles, and adds calls to
        out-of-line fallbacks).
        """
        locations = " & ".join(f"dace::warp_same_location({ptr})" for ptr, _, _, _ in updates)
        combine = "\n".join(
            f"{value} = dace::wcr_fixed<{red}, {ctype}>::warp_combine({value});" for _, red, ctype, value in updates
        )
        apply = "\n".join(
            f"dace::wcr_fixed<{red}, {ctype}>::reduce_atomic({ptr}, {value});" for ptr, red, ctype, value in updates
        )
        return (
            f"if (dace::warp_whole() && ({locations})) {{\n{combine}\nif (dace::warp_leader()) {{\n{apply}\n}}\n"
            f"}} else {{\n{apply}\n}}\n"
        )

    def make_ptr_assignment(self, src_expr, src_dtype, dst_expr, dst_dtype, codegen=None):
        """
        Write source to destination, where the source is a scalar, and the
        destination is a pointer.

        :return: String of C++ performing the write.
        """
        codegen = codegen or self
        # If there is a type mismatch, cast pointer
        dst_expr = codegen.make_ptr_vector_cast(dst_expr, dst_dtype, src_dtype, True, DefinedType.Pointer)
        return f"{dst_expr} = {src_expr};"

    def _emit_pythonclass_array_reference_set(
        self,
        sdfg: SDFG,
        state_dfg: SDFGState,
        edge: MultiConnectorEdge[mmlt.Memlet],
        src_node: nodes.AccessNode,
        dst_node: nodes.AccessNode,
        src_nodedesc: data.Data,
        stream: CodeIOStream,
        cfg: ControlFlowRegion,
        state_id: int,
    ) -> None:
        copy_shape, src_strides, _, src_expr, _ = cpp.memlet_copy_to_absolute_strides(
            self._dispatcher, sdfg, state_dfg, edge, src_node, dst_node
        )
        attr_path = dst_node.data.split(".", 1)[1]
        root_name = dst_node.data.split(".", 1)[0]
        shape = ", ".join(cpp.sym2cpp(s) for s in copy_shape)
        strides = ", ".join(cpp.sym2cpp(s * src_nodedesc.dtype.bytes) for s in src_strides)
        stream.write(
            f"""{{
            Py_ssize_t __shape[{len(copy_shape)}] = {{{shape}}};
            Py_ssize_t __strides[{len(copy_shape)}] = {{{strides}}};
            dace_set_pyobject_attr_array<{src_nodedesc.dtype.ctype}>({root_name}, "{attr_path}", {src_expr}, __shape,
                                                                      __strides, {len(copy_shape)});
        }}""",
            cfg,
            state_id,
            [src_node, dst_node],
        )

    def _pythonclass_scalar_source_expr(
        self,
        sdfg: SDFG,
        state_dfg: SDFGState,
        edge: MultiConnectorEdge[mmlt.Memlet],
        src_node: nodes.AccessNode,
        dst_node: nodes.AccessNode,
    ) -> str:
        _, _, _, src_expr, _ = cpp.memlet_copy_to_absolute_strides(
            self._dispatcher, sdfg, state_dfg, edge, src_node, dst_node
        )
        return f"*({src_expr})"

    def _emit_pythonclass_scalar_setter(
        self,
        dst_data: str,
        ctype: str,
        value_expr: str,
        stream: CodeIOStream,
        cfg: ControlFlowRegion,
        state_id: int,
        nodes_to_track: Sequence[nodes.Node],
    ) -> None:
        stream.write(
            self._emit_pythonclass_scalar_setter_expr(dst_data, ctype, value_expr), cfg, state_id, nodes_to_track
        )

    def _emit_pythonclass_scalar_setter_expr(self, dst_data: str, ctype: str, value_expr: str) -> str:
        attr_path = dst_data.split(".", 1)[1]
        root_name = dst_data.split(".", 1)[0]
        return f'dace_set_pyobject_attr<{ctype}>({root_name}, "{attr_path}", static_cast<{ctype}>({value_expr}));'

    def memlet_view_ctor(self, sdfg: SDFG, memlet: mmlt.Memlet, dtype, is_output: bool) -> str:
        memlet_params = []

        memlet_name = self.ptr(memlet.data, sdfg.arrays[memlet.data], sdfg)
        def_type, _ = self._dispatcher.defined_vars.get(memlet_name)

        if def_type == DefinedType.Pointer:
            memlet_expr = memlet_name  # Common case
        elif def_type == DefinedType.Scalar:
            memlet_expr = "&" + memlet_name
        else:
            raise TypeError(f"Unsupported connector type {def_type}")

        if isinstance(memlet.subset, subsets.Range):
            dims = len(memlet.subset.ranges)
            offset = cpp.cpp_offset_expr(sdfg.arrays[memlet.data], memlet.subset)
            if offset == "0":
                memlet_params.append(memlet_expr)
            else:
                if def_type != DefinedType.Pointer:
                    raise cgx.CodegenError(f"Cannot offset address of connector {memlet_name} of type {def_type}")
                memlet_params.append(memlet_expr + " + " + offset)

            # Dimensions to remove from view (due to having one value)
            indexdims = []
            strides = sdfg.arrays[memlet.data].strides

            # Figure out dimensions for scalar version
            dimlen = dtype.veclen if isinstance(dtype, dtypes.vector) else 1
            for dim, (rb, re, rs) in enumerate(memlet.subset.ranges):
                try:
                    # Check for number of elements in contiguous dimension
                    # (with respect to vector length)
                    if strides[dim] == 1 and (re - rb) == dimlen - 1:
                        indexdims.append(dim)
                    elif (re - rb) == 0:  # Elements in other dimensions
                        indexdims.append(dim)
                except TypeError:
                    # Cannot determine truth value of Relational
                    pass

            # Remove index (one scalar) dimensions
            dims -= len(indexdims)

            if dims > 0:
                strides = memlet.subset.absolute_strides(strides)
                # Filter out index dims
                strides = [s for i, s in enumerate(strides) if i not in indexdims]
                # Use vector length to adapt strides
                for i in range(len(strides) - 1):
                    strides[i] /= dimlen
                memlet_params.extend(sym2cpp(strides))
                dims = memlet.subset.data_dims()

        else:
            raise RuntimeError(f'Memlet type "{memlet.subset}" not implemented')

        # If there is a type mismatch, cast pointer (used in vector
        # packing/unpacking)
        if dtype != sdfg.arrays[memlet.data].dtype:
            memlet_params[0] = f"({dtype.ctype} *)({memlet_params[0]})"

        return "dace::ArrayView%s<%s, %d, 1, 1> (%s)" % (
            "Out" if is_output else "In",
            dtype.ctype,
            dims,
            ", ".join(memlet_params),
        )

    def defined_type(self, sdfg: SDFG, ptr: str, desc: data.Data, is_global: bool) -> tuple[DefinedType, str]:
        """Defined type and C type of ``ptr``. A View, or an array sized by a non-free symbol, is allocated in a scope
        that may have ended, so its declaration is asked first."""
        dependent_shape = (
            isinstance(desc, data.Array)
            and not isinstance(desc, data.View)
            and any(str(s) not in self._frame.symbols_and_constants(sdfg) for s in self._frame.free_symbols(desc))
        )
        if (dependent_shape or isinstance(desc, data.View)) and self._dispatcher.declared_arrays.has(ptr):
            return self._dispatcher.declared_arrays.get(ptr)
        return self._dispatcher.defined_vars.get(ptr, is_global=is_global)

    def memlet_definition(
        self,
        sdfg: SDFG,
        memlet: mmlt.Memlet,
        output: bool,
        local_name: str,
        conntype: data.Data | dtypes.typeclass = None,
        allow_shadowing: bool = False,
        codegen: Optional["CPUCodeGen"] = None,
    ):
        # TODO: Robust rule set
        if conntype is None:
            raise ValueError(f'Cannot define memlet for "{local_name}" without connector type')
        codegen = codegen or self
        # Convert from Data to typeclass
        if isinstance(conntype, data.Data):
            if isinstance(conntype, data.Array):
                conntype = dtypes.pointer(conntype.dtype)
            else:
                conntype = conntype.dtype

        desc = sdfg.arrays[memlet.data]

        is_scalar = not isinstance(conntype, dtypes.pointer) or desc.dtype == conntype
        is_pointer = isinstance(conntype, dtypes.pointer)

        # Allocate variable type
        memlet_type = conntype.dtype.ctype

        ptr = codegen.ptr(memlet.data, desc, sdfg)
        var_type, ctypedef = self.defined_type(sdfg, ptr, desc, is_global=True)

        result = ""
        expr = (
            cpp.cpp_array_expr(sdfg, memlet, with_brackets=False, codegen=self)
            if var_type in (DefinedType.Pointer, DefinedType.StreamArray)
            else ptr
        )

        if expr != ptr:
            expr = f"{ptr}[{expr}]"
        # If there is a type mismatch, cast pointer
        expr = codegen.make_ptr_vector_cast(expr, desc.dtype, conntype, is_scalar, var_type)

        defined = None

        if var_type in (DefinedType.Scalar, DefinedType.Pointer):
            if output:
                if not memlet.dynamic or (memlet.dynamic and memlet.wcr is not None):
                    # Dynamic WCR memlets start uninitialized
                    result += f"{memlet_type} {local_name};"
                    defined = DefinedType.Scalar

            else:
                if not memlet.dynamic:
                    if is_scalar:
                        # We can pre-read the value
                        result += f"{memlet_type} {local_name} = {expr};"
                    # constexpr arrays
                    elif memlet.data in self._frame.symbols_and_constants(sdfg):
                        result += f"const {memlet_type} {local_name} = {expr};"
                    elif (
                        var_type == DefinedType.Scalar
                        and isinstance(conntype, dtypes.pointer)
                        and not isinstance(desc.dtype, dtypes.opaque)
                    ):
                        # Scalar source feeding a pointer-typed connector (e.g. CopyLibraryNode
                        # -> cudaMemcpyAsync from a host scalar argument). The connector's
                        # pointer type wins over the source's scalar ctypedef, and the address
                        # of the variable is what the callee wants; `define_out_memlet` already
                        # does this on the write side. Skip opaque dtypes (MPI_Comm /
                        # MPI_Request / GPU handles) -- the value is already a pointer-like
                        # handle, so address-of adds an indirection the callee rejects
                        # (``MPI_Bcast`` expects ``MPI_Comm``, not ``MPI_Comm *``).
                        result += f"{ctypedef}* {local_name} = &{expr};"
                    else:
                        # Pointer reference
                        result += f"{ctypedef} {local_name} = {expr};"
                else:
                    # Variable number of reads: get a const reference that can
                    # be read if necessary
                    memlet_type = f"const {memlet_type}"
                    if is_pointer:
                        result += f"{memlet_type} {local_name} = {expr};"
                    else:
                        result += f"{memlet_type} &{local_name} = {expr};"
                defined = DefinedType.Scalar if is_scalar else DefinedType.Pointer
        elif var_type in [DefinedType.Stream, DefinedType.StreamArray]:
            if not memlet.dynamic and memlet.num_accesses == 1:
                if not output:
                    if isinstance(desc, data.Stream) and desc.is_stream_array():
                        index = cpp.cpp_offset_expr(desc, memlet.subset)
                        expr = f"{memlet.data}[{index}]"
                    result += f"{memlet_type} {local_name} = ({expr}).pop();"
                    defined = DefinedType.Scalar
            else:
                # Just forward actions to the underlying object
                memlet_type = ctypedef
                result += f"{memlet_type} &{local_name} = {expr};"
                defined = DefinedType.Stream
        elif var_type == DefinedType.Object:
            if output:
                result += f"{ctypedef} {local_name};"
            else:
                result += f"{ctypedef} &{local_name} = {expr};"
            defined = DefinedType.Object
        else:
            raise TypeError(f"Unknown variable type: {var_type}")

        if defined is not None:
            self._dispatcher.defined_vars.add(local_name, defined, memlet_type, allow_shadowing=allow_shadowing)

        return result

    def _stream_try_pop(
        self,
        sdfg: SDFG,
        dfg: StateSubgraphView,
        src_node: nodes.AccessNode,
        src_desc: data.Stream,
        dst_node: nodes.AccessNode,
        dst_desc: data.Data,
        array_subset: subsets.Subset,
    ) -> str:
        """The code of a dynamic (non-blocking) copy from a stream into ``dst_node``.

        It pops up to ``array_subset`` elements and leaves them pending in the stream until
        ``task_done``, the protocol consume termination relies on. The count is assigned to the
        target of the ``num_popped`` edge out of ``src_node``, if there is one.
        """
        if src_desc.storage in (dtypes.StorageType.GPU_Global, dtypes.StorageType.GPU_Shared) and not (
            src_desc._use_gpu_queue
        ):
            raise ValueError(
                f'Cannot pop GPU stream "{src_node.data}" dynamically in "{sdfg.name}": '
                "it must be backed by a transient GPU stream allocation"
            )
        stream_ptr = self.ptr(src_node.data, src_desc, sdfg)
        dst_ptr = self.ptr(dst_node.data, dst_desc, sdfg)
        num_elements = array_subset.num_elements()
        if isinstance(dst_desc, data.Scalar):
            target = dst_ptr
        else:
            target = f"{dst_ptr}[{cpp.cpp_offset_expr(dst_desc, array_subset)}]"
        if dst_desc.storage == dtypes.StorageType.GPU_Shared:
            # Into memory the thread block shares: the block pops once, and every thread sees the count
            pop = f"{stream_ptr}.block_pop_try(&{target}, {cpp.sym2cpp(num_elements)}, true)"
        elif num_elements == 1:
            pop = f"{stream_ptr}.pop_try({target}, true)"
        else:
            pop = f"{stream_ptr}.pop_try(&{target}, {cpp.sym2cpp(num_elements)}, true)"
        count_edge = next((e for e in dfg.out_edges(src_node) if e.src_conn == data.Stream.NUM_POPPED_CONNECTOR), None)
        if count_edge is None:
            return f"{pop};"
        count_desc = sdfg.arrays[count_edge.data.data]
        count_ptr = self.ptr(count_edge.data.data, count_desc, sdfg)
        if not isinstance(count_desc, data.Scalar):
            count_ptr = f"{count_ptr}[{cpp.cpp_offset_expr(count_desc, count_edge.data.subset)}]"
        return f"{count_ptr} = {pop};"

    def memlet_stream_ctor(self, sdfg: SDFG, memlet: mmlt.Memlet) -> str:
        stream = sdfg.arrays[memlet.data]
        return memlet.data + (
            f"[{cpp.cpp_offset_expr(stream, memlet.subset)}]"
            if isinstance(stream, data.Stream) and stream.is_stream_array()
            else ""
        )

    def memlet_ctor(self, sdfg: SDFG, memlet: mmlt.Memlet, dtype, is_output: bool) -> str:
        ptrname = self.ptr(memlet.data, sdfg.arrays[memlet.data], sdfg)
        def_type, _ = self._dispatcher.defined_vars.get(ptrname)

        if def_type in [DefinedType.Stream, DefinedType.Object, DefinedType.StreamArray]:
            return self.memlet_stream_ctor(sdfg, memlet)

        elif def_type in [DefinedType.Pointer, DefinedType.Scalar]:
            return self.memlet_view_ctor(sdfg, memlet, dtype, is_output)

        else:
            raise NotImplementedError(f"Connector type {def_type} not yet implemented")

    #########################################################################
    # Dynamically-called node dispatchers

    def _generate_Tasklet(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.Tasklet,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
        codegen=None,
    ):

        # Allow other code generators to call this with a callback
        codegen = codegen or self

        outer_stream_begin = CodeIOStream()
        outer_stream_end = CodeIOStream()
        inner_stream = CodeIOStream()

        # Add code to init and exit functions
        self._frame._initcode.write(codeblock_to_cpp(node.code_init), sdfg)
        self._frame._exitcode.write(codeblock_to_cpp(node.code_exit), sdfg)

        state_dfg: SDFGState = cfg.nodes()[state_id]

        # Free tasklets need to be presynchronized (e.g., CPU tasklet after
        # GPU->CPU copy)
        if state_dfg.entry_node(node) is None:
            cpp.presynchronize_streams(sdfg, cfg, state_dfg, state_id, node, callsite_stream)

        # Prepare preamble and code for after memlets
        after_memlets_stream = CodeIOStream()
        codegen.generate_tasklet_preamble(
            sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream, after_memlets_stream
        )

        self._dispatcher.defined_vars.enter_scope(node)

        arrays = set()
        for edge in state_dfg.in_edges(node):
            u = edge.src
            memlet = edge.data
            src_node = state_dfg.memlet_path(edge)[0].src

            if edge.dst_conn:  # Not (None or "")
                if edge.dst_conn in arrays:  # Disallow duplicates
                    raise SyntaxError("Duplicates found in memlets")
                ctype = node.in_connectors[edge.dst_conn].ctype
                self._dispatcher.dispatch_copy(
                    src_node,
                    node,
                    edge,
                    sdfg,
                    cfg,
                    dfg,
                    state_id,
                    function_stream,
                    inner_stream,
                )

                # Also define variables in the C++ unparser scope
                self._locals.define(edge.dst_conn, -1, self._ldepth + 1, ctype)
                arrays.add(edge.dst_conn)

        # Use outgoing edges to preallocate output local vars
        tasklet_out_connectors = set()
        for edge in state_dfg.out_edges(node):
            dst_node = state_dfg.memlet_path(edge)[-1].dst

            if edge.src_conn:
                if edge.src_conn in tasklet_out_connectors:  # Disallow duplicates
                    continue

                self._dispatcher.dispatch_output_definition(
                    node, dst_node, edge, sdfg, cfg, dfg, state_id, function_stream, inner_stream
                )

                # Also define variables in the C++ unparser scope
                self._locals.define(edge.src_conn, -1, self._ldepth + 1, node.out_connectors[edge.src_conn].ctype)
                tasklet_out_connectors.add(edge.src_conn)

        # Emit post-memlet tasklet preamble code
        callsite_stream.write(after_memlets_stream.getvalue())

        # Instrumentation: Pre-tasklet
        instr = self._dispatcher.instrumentation[node.instrument]
        if instr is not None:
            instr.on_node_begin(sdfg, cfg, state_dfg, node, outer_stream_begin, inner_stream, function_stream)

        inner_stream.write("\n    ///////////////////\n", cfg, state_id, node)

        codegen.unparse_tasklet(
            sdfg,
            cfg,
            state_id,
            dfg,
            node,
            function_stream,
            inner_stream,
            self._locals,
            self._ldepth,
            self._toplevel_schedule,
        )

        inner_stream.write("    ///////////////////\n\n", cfg, state_id, node)

        # Generate pre-memlet tasklet postamble
        after_memlets_stream = CodeIOStream()
        codegen.generate_tasklet_postamble(
            sdfg, cfg, dfg, state_id, node, function_stream, inner_stream, after_memlets_stream
        )

        # Process outgoing memlets
        codegen.process_out_memlets(
            sdfg,
            cfg,
            state_id,
            node,
            dfg,
            self._dispatcher,
            inner_stream,
            True,
            function_stream,
        )

        # Instrumentation: Post-tasklet
        if instr is not None:
            instr.on_node_end(sdfg, cfg, state_dfg, node, outer_stream_end, inner_stream, function_stream)

        callsite_stream.write(outer_stream_begin.getvalue(), cfg, state_id, node)
        callsite_stream.write("{", cfg, state_id, node)
        callsite_stream.write(inner_stream.getvalue(), cfg, state_id, node)
        callsite_stream.write(after_memlets_stream.getvalue())
        callsite_stream.write("}", cfg, state_id, node)
        callsite_stream.write(outer_stream_end.getvalue(), cfg, state_id, node)

        self._locals.clear_scope(self._ldepth + 1)
        self._dispatcher.defined_vars.exit_scope(node)

    #: ``generate_node`` dispatches on the exact class name; an AI-generated tasklet is generated as a tasklet
    _generate_AITasklet = _generate_Tasklet

    def unparse_tasklet(
        self, sdfg, cfg, state_id, dfg, node, function_stream, inner_stream, locals, ldepth, toplevel_schedule
    ):
        # Call the generic CPP unparse_tasklet method
        cpp.unparse_tasklet(
            sdfg, cfg, state_id, dfg, node, function_stream, inner_stream, locals, ldepth, toplevel_schedule, self
        )

    def define_out_memlet(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        state_dfg: StateSubgraphView,
        state_id: int,
        src_node: nodes.Node,
        dst_node: nodes.Node,
        edge: MultiConnectorEdge[mmlt.Memlet],
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        cdtype = src_node.out_connectors[edge.src_conn]
        if isinstance(sdfg.arrays[edge.data.data], data.Stream):
            # A dynamic memlet hands the connector the stream object. Python tasklets do not need it,
            # since their writes become pushes on the stream itself.
            if (
                edge.data.dynamic
                and isinstance(src_node, nodes.Tasklet)
                and src_node.language != dtypes.Language.Python
            ):
                callsite_stream.write(
                    f"auto &{edge.src_conn} = {self.memlet_stream_ctor(sdfg, edge.data)};", cfg, state_id, src_node
                )
        elif isinstance(cdtype, dtypes.pointer):  # If pointer, also point to output
            desc = sdfg.arrays[edge.data.data]

            # If reference set, do not emit initial assignment
            is_refset = isinstance(desc, data.Reference) and state_dfg.memlet_path(edge)[-1].dst_conn == "set"

            if not is_refset and not isinstance(desc.dtype, dtypes.pointer):
                ptrname = self.ptr(edge.data.data, desc, sdfg)
                is_global = desc.lifetime in (
                    dtypes.AllocationLifetime.Global,
                    dtypes.AllocationLifetime.Persistent,
                    dtypes.AllocationLifetime.External,
                )
                try:
                    defined_type, _ = self._dispatcher.defined_vars.get(ptrname, is_global=is_global)
                except KeyError:
                    # A transient whose SHAPE depends on a symbol the program
                    # itself assigns has its declaration separated from its
                    # allocation (see `determine_allocation_lifetime`): it is
                    # declared at SDFG scope and allocated in the state that
                    # first uses it, so any later state sees the declaration
                    # alone. Same lookup order as `cpp.cpp_ptr_expr`.
                    defined_type, _ = self._dispatcher.declared_arrays.get(ptrname, is_global=is_global)
                base_ptr = cpp.cpp_ptr_expr(sdfg, edge.data, defined_type, codegen=self)
                callsite_stream.write(f"{cdtype.ctype} {edge.src_conn} = {base_ptr};", cfg, state_id, src_node)
            else:
                callsite_stream.write(f"{cdtype.as_arg(edge.src_conn)};", cfg, state_id, src_node)
        else:
            callsite_stream.write(f"{cdtype.ctype} {edge.src_conn};", cfg, state_id, src_node)

    def generate_nsdfg_header(
        self,
        sdfg,
        cfg,
        state,
        state_id,
        node,
        memlet_references,
        sdfg_label,
        state_struct=True,
        may_alias: Collection[str] = (),
    ):
        """
        Returns the signature of the function of a nested SDFG.

        :param may_alias: Arguments that are not ``__restrict__``, in addition to the data marked ``may_alias``.
        """
        arguments = []

        if state_struct:
            toplevel_sdfg: SDFG = sdfg.cfg_list[0]
            arguments.append(f"{cpp.mangle_dace_state_struct_name(toplevel_sdfg)} *__state")

        # Add "__restrict__" keywords to arguments that do not alias with others in the context of this SDFG
        restrict_args = []
        for atype, aname, _ in memlet_references:

            def make_restrict(expr: str) -> str:
                # Check whether "restrict" has already been added before and can be added
                if expr.strip().endswith("*"):
                    return "__restrict__"
                else:
                    return ""

            if aname in node.sdfg.arrays and not node.sdfg.arrays[aname].may_alias and aname not in may_alias:
                restrict_args.append(make_restrict(atype))
            else:
                restrict_args.append("")

        arguments += [
            f"{atype} {restrict} {aname}" for (atype, aname, _), restrict in zip(memlet_references, restrict_args)
        ]
        fsyms = self._frame.free_symbols(node.sdfg, keep_defined_in_mapping=True)
        arguments += [
            f"{node.sdfg.symbols[aname].as_arg(aname)}"
            for aname in sorted(node.symbol_mapping.keys())
            if aname in fsyms and aname not in sdfg.constants
        ]
        arguments = ", ".join(arguments)
        return f"void {sdfg_label}({arguments}) {{"

    def generate_nsdfg_call(self, sdfg, cfg, state, node, memlet_references, sdfg_label, state_struct=True):
        prepend = []
        if state_struct:
            prepend = ["__state"]
        fsyms = self._frame.free_symbols(node.sdfg, keep_defined_in_mapping=True)
        args = ", ".join(
            prepend
            + [argval for _, _, argval in memlet_references]
            + [
                cpp.sym2cpp(symval)
                for symname, symval in sorted(node.symbol_mapping.items())
                if symname in fsyms and symname not in sdfg.constants
            ]
        )
        return f"{sdfg_label}({args});"

    @staticmethod
    def _mutated_descriptors(nsdfg: SDFG) -> set[str]:
        """Descriptor names that may be mutated, i.e. must not become ``const`` arguments.

        ``read_and_write_sets`` records a write through a ``View`` against the view's own name, so a
        write-direction view also taints the parent it aliases.

        :param nsdfg: The nested SDFG to scan.
        :return: The names that are written.
        """
        mutated: set[str] = set()
        view_parents: set[str] = set()
        for nstate in nsdfg.states():
            mutated |= nstate.read_and_write_sets()[1]
            for vn in nstate.nodes():
                if not (isinstance(vn, nodes.AccessNode) and isinstance(nsdfg.arrays[vn.data], data.View)):
                    continue
                view_edge = sdutils.get_view_edge(nstate, vn)
                if view_edge is None or view_edge.src is not vn:
                    continue
                if isinstance(view_edge.dst, nodes.AccessNode):
                    view_parents.add(view_edge.dst.data)
        return mutated | view_parents

    def generate_nsdfg_arguments(self, sdfg, cfg, dfg, state, node):
        # Connectors that are both input and output share the same name
        inout = set(node.in_connectors.keys() & node.out_connectors.keys())

        written_inside = self._mutated_descriptors(node.sdfg)

        memlet_references = []
        for _, _, _, vconn, in_memlet in sorted(state.in_edges(node), key=lambda e: e.dst_conn or ""):
            if vconn in inout or in_memlet.data is None:
                continue
            memlet_references.append(
                cpp.emit_memlet_reference(
                    self._dispatcher,
                    sdfg,
                    in_memlet,
                    vconn,
                    codegen=self,
                    is_write=vconn in node.out_connectors,
                    const_read_only_array=vconn not in written_inside,
                    conntype=node.in_connectors[vconn],
                )
            )

        for _, uconn, _, _, out_memlet in sorted(state.out_edges(node), key=lambda e: e.src_conn or ""):
            if out_memlet.data is not None:
                memlet_references.append(
                    cpp.emit_memlet_reference(
                        self._dispatcher, sdfg, out_memlet, uconn, codegen=self, conntype=node.out_connectors[uconn]
                    )
                )

        # Transients of the nested SDFG that the frame allocated in an ancestor scope must be passed in
        for aname, adesc in node.sdfg.arrays.items():
            if not adesc.transient or adesc.lifetime in (
                dtypes.AllocationLifetime.Persistent,
                dtypes.AllocationLifetime.External,
            ):
                continue
            allocated_in = self._frame.where_allocated.get((node.sdfg, aname))
            if allocated_in is None or allocated_in is node.sdfg:
                continue
            ptrname = cpp.ptr(aname, adesc, node.sdfg, self._frame)
            if self._dispatcher.defined_vars.has(ptrname):
                continue
            # Already passed in by the calling code generator (e.g., in a GPU kernel)
            if any(ptrname == extra for _, extra, _ in self.calling_codegen.extra_nsdfg_args):
                continue
            try:
                defined_type, ctype = self._dispatcher.defined_vars.get(ptrname, ancestor=1)
            except KeyError:
                continue
            self._dispatcher.defined_vars.add(ptrname, defined_type, ctype, allow_shadowing=True)
            memlet_references.append((ctype, ptrname, ptrname))

        return memlet_references

    def _generate_NestedSDFG(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: ScopeSubgraphView,
        state_id: int,
        node: nodes.NestedSDFG,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):
        inline = Config.get_bool("compiler", "inline_sdfgs")
        self._dispatcher.defined_vars.enter_scope(sdfg, can_access_parent=inline)
        self._dispatcher.declared_arrays.enter_scope(sdfg, can_access_parent=inline)
        state_dfg = cfg.nodes()[state_id]

        fsyms = self._frame.free_symbols(node.sdfg)
        arglist = node.sdfg.arglist(scalars_only=False, free_symbols=fsyms)
        self._define_sdfg_arguments(node.sdfg, arglist)

        # Quick sanity check.
        # TODO(later): Is this necessary or "can_access_parent" should always be False?
        if inline:
            for nestedarr, ndesc in node.sdfg.arrays.items():
                if self._dispatcher.defined_vars.has(nestedarr) and ndesc.transient:
                    raise NameError(
                        f'Data name "{nestedarr}" in SDFG "{node.sdfg.name}" '
                        "already defined in higher scopes and will be shadowed. "
                        "Please rename or disable inline_sdfgs in the DaCe "
                        "configuration to compile."
                    )

        # Emit nested SDFG as a separate function
        nested_stream = CodeIOStream()
        nested_global_stream = CodeIOStream()

        unique_functions_conf = Config.get("compiler", "unique_functions")

        # Backwards compatibility
        if unique_functions_conf is True:
            unique_functions_conf = "hash"
        elif unique_functions_conf is False:
            unique_functions_conf = "none"

        if unique_functions_conf == "hash":
            unique_functions = True
            unique_functions_hash = True
        elif unique_functions_conf == "unique_name":
            unique_functions = True
            unique_functions_hash = False
        elif unique_functions_conf == "none":
            unique_functions = False
        else:
            raise ValueError(f"Unknown unique_functions configuration: {unique_functions_conf}")

        if unique_functions and not unique_functions_hash and node.unique_name != "":
            # If the SDFG has a unique name, use it
            sdfg_label = node.unique_name
        else:
            sdfg_label = "%s_%d_%d_%d" % (node.sdfg.name, cfg.cfg_id, state_id, dfg.node_id(node))

        code_already_generated = False
        if unique_functions and not inline:
            hash = node.sdfg.hash_sdfg()
            if unique_functions_hash:
                # Use hashing to check whether this Nested SDFG has been already generated. If that is the case,
                # use the saved name to call it, otherwise save the hash and the associated name
                if hash in self._generated_nested_sdfg:
                    code_already_generated = True
                    sdfg_label = self._generated_nested_sdfg[hash]
                else:
                    self._generated_nested_sdfg[hash] = sdfg_label
            # Use the SDFG label to check if this has been already code generated.
            # Check the hash of the formerly generated SDFG to check that we are not
            # generating different SDFGs with the same name
            elif sdfg_label in self._generated_nested_sdfg:
                code_already_generated = True
                if hash != self._generated_nested_sdfg[sdfg_label]:
                    raise ValueError(f"Different Nested SDFGs have the same unique name: {sdfg_label}")
            else:
                self._generated_nested_sdfg[sdfg_label] = hash

        #########################################
        # Take care of nested SDFG I/O (arguments)
        # Arguments are input connectors, output connectors, and symbols
        codegen = self.calling_codegen
        memlet_references = codegen.generate_nsdfg_arguments(sdfg, cfg, dfg, state_dfg, node)

        if not inline and (not unique_functions or not code_already_generated):
            nested_stream.write(
                ("inline " if codegen is self else "")
                + codegen.generate_nsdfg_header(sdfg, cfg, state_dfg, state_id, node, memlet_references, sdfg_label),
                cfg,
                state_id,
                node,
            )

        #############################
        # Generate function contents

        if inline:
            callsite_stream.write("{", cfg, state_id, node)
            for ref in memlet_references:
                callsite_stream.write("{} {} = {};".format(*ref), cfg, state_id, node)
            # Emit symbol mappings
            # We first emit variables of the form __dacesym_X = Y to avoid
            # overriding symbolic expressions when the symbol names match
            for symname, symval in sorted(node.symbol_mapping.items()):
                if symname in sdfg.constants:
                    continue
                callsite_stream.write(
                    f"{node.sdfg.symbols[symname]} __dacesym_{symname} = {cpp.sym2cpp(symval)};\n",
                    cfg,
                    state_id,
                    node,
                )
            for symname in sorted(node.symbol_mapping.keys()):
                if symname in sdfg.constants:
                    continue
                callsite_stream.write(
                    f"{node.sdfg.symbols[symname]} {symname} = __dacesym_{symname};\n",
                    cfg,
                    state_id,
                    node,
                )
            ## End of symbol mappings
            #############################
            nested_stream = callsite_stream
            nested_global_stream = function_stream

        if not unique_functions or not code_already_generated:
            if not inline:
                self._frame.generate_constants(node.sdfg, nested_stream)

            old_schedule = self._toplevel_schedule

            # Generate code for internal SDFG
            global_code, local_code, used_targets, used_environments = self._frame.generate_code(
                node.sdfg, old_schedule, sdfg_label
            )
            self._dispatcher._used_environments |= used_environments

            self._toplevel_schedule = old_schedule

            nested_stream.write(local_code)

            # Process outgoing memlets with the internal SDFG
            codegen.process_out_memlets(
                sdfg,
                cfg,
                state_id,
                node,
                state_dfg,
                self._dispatcher,
                nested_stream,
                True,
                nested_global_stream,
                skip_wcr=True,
            )

            nested_stream.write("}\n\n", cfg, state_id, node)

        ########################
        if not inline:
            # Generate function call
            callsite_stream.write(
                codegen.generate_nsdfg_call(sdfg, cfg, state_dfg, node, memlet_references, sdfg_label),
                cfg,
                state_id,
                node,
            )

            ###############################################################
            # Write generated code in the proper places (nested SDFG writes
            # location info)
            if not unique_functions or not code_already_generated:
                function_stream.write(global_code)
            function_stream.write(nested_global_stream.getvalue())
            function_stream.write(nested_stream.getvalue())

        self._dispatcher.declared_arrays.exit_scope(sdfg)
        self._dispatcher.defined_vars.exit_scope(sdfg)

    def _generate_MapEntry(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.MapEntry,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):
        state_dfg = cfg.state(state_id)
        map_params = node.map.params

        result = callsite_stream
        map_header = ""

        # Encapsulate map with a C scope
        # TODO: Refactor out of MapEntry generation (generate_scope_header?)
        callsite_stream.write("{", cfg, state_id, node)

        # Define all input connectors of this map entry
        for e in dynamic_map_inputs(state_dfg, node):
            if self.ptr(e.data.data, sdfg.arrays[e.data.data], sdfg) != e.dst_conn:
                callsite_stream.write(
                    self.memlet_definition(sdfg, e.data, False, e.dst_conn, e.dst.in_connectors[e.dst_conn]),
                    cfg,
                    state_id,
                    node,
                )

        inner_stream = CodeIOStream()
        self.generate_scope_preamble(sdfg, dfg, state_id, function_stream, callsite_stream, inner_stream)

        # Instrumentation: Pre-scope
        instr = self._dispatcher.instrumentation[node.map.instrument]
        if instr is not None:
            instr.on_scope_entry(sdfg, cfg, state_dfg, node, callsite_stream, inner_stream, function_stream)

        # TODO: Refactor to generate_scope_preamble once a general code
        #  generator (that CPU inherits from) is implemented
        if node.map.schedule in (dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.CPU_Persistent):
            # OpenMP header
            in_persistent = False
            if node.map.schedule == dtypes.ScheduleType.CPU_Multicore:
                in_persistent = is_in_scope(sdfg, state_dfg, node, [dtypes.ScheduleType.CPU_Persistent])
                if in_persistent:
                    # If already in a #pragma omp parallel, no need to use it twice
                    map_header += "#pragma omp for"
                    # TODO(later): barriers and map_header += " nowait"
                else:
                    map_header += "#pragma omp parallel for"

            elif node.map.schedule == dtypes.ScheduleType.CPU_Persistent:
                map_header += "#pragma omp parallel"

            # OpenMP schedule properties
            if not in_persistent:
                if node.map.omp_schedule != dtypes.OMPScheduleType.Default:
                    schedule = " schedule("
                    if node.map.omp_schedule == dtypes.OMPScheduleType.Static:
                        schedule += "static"
                    elif node.map.omp_schedule == dtypes.OMPScheduleType.Dynamic:
                        schedule += "dynamic"
                    elif node.map.omp_schedule == dtypes.OMPScheduleType.Guided:
                        schedule += "guided"
                    else:
                        raise ValueError("Unknown OpenMP schedule type")
                    if node.map.omp_chunk_size > 0:
                        schedule += f", {node.map.omp_chunk_size}"
                    schedule += ")"
                    map_header += schedule

                if node.map.omp_num_threads > 0:
                    map_header += f" num_threads({node.map.omp_num_threads})"

            # OpenMP nested loop properties
            if node.map.schedule == dtypes.ScheduleType.CPU_Multicore and node.map.collapse > 1:
                map_header += " collapse(%d)" % node.map.collapse

        if node.map.unroll:
            if node.map.schedule in (dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.CPU_Persistent):
                raise ValueError("An OpenMP map cannot be unrolled (" + node.map.label + ")")

        # A symbolic step whose sign is not statically known is guarded by
        # an assert() (a statically-negative step is already rejected by
        # SDFG validation). Placed before the OpenMP pragma, which must be
        # immediately followed by its loop.
        for _, _, _skip in node.map.range:
            if (_skip > 0) != True:
                result.write(
                    f'assert(({cpp.sym2cpp(_skip)}) > 0 && "Map {node.map.label} requires a positive step");\n',
                    cfg,
                    state_id,
                    node,
                )

        result.write(map_header, cfg, state_id, node)

        # Declare each map parameter with its inferred type rather than ``auto``, which would take the type of
        # the range start alone (e.g., ``int`` for a literal ``0`` even when the end is a 64-bit symbol)
        param_types = node.new_symbols(sdfg, state_dfg, self._frame.symbols_defined_at(state_dfg, node))

        def param_ctype(param: str) -> str:
            dtype = param_types.get(param)
            return dtype.ctype if dtype is not None else "auto"

        if node.map.schedule == dtypes.ScheduleType.CPU_Persistent:
            result.write("{\n", cfg, state_id, node)

            # Find if bounds are used within the scope
            scope = state_dfg.scope_subgraph(node, False, False)
            fsyms = self._frame.free_symbols(scope)
            # Include external edges
            for n in scope.nodes():
                for e in state_dfg.all_edges(n):
                    fsyms |= e.data.used_symbols(False, e)
            fsyms = set(map(str, fsyms))

            ntid_is_used = "__omp_num_threads" in fsyms
            tid_is_used = node.map.params[0] in fsyms
            if tid_is_used or ntid_is_used:
                function_stream.write("#include <omp.h>", cfg, state_id, node)
            if tid_is_used:
                result.write(
                    f"{param_ctype(node.map.params[0])} {node.map.params[0]} = omp_get_thread_num();",
                    cfg,
                    state_id,
                    node,
                )
            if ntid_is_used:
                result.write("auto __omp_num_threads = omp_get_num_threads();", cfg, state_id, node)
        else:
            # Emit nested loops
            for i, r in enumerate(node.map.range):
                var = map_params[i]
                begin, end, skip = r

                if node.map.unroll:
                    unroll_pragma = "#pragma unroll"
                    if node.map.unroll_factor:
                        unroll_pragma += f" {node.map.unroll_factor}"
                    result.write(unroll_pragma, cfg, state_id, node)

                result.write(
                    f"for ({param_ctype(var)} {var} = {cpp.sym2cpp(begin)}; {var} < {cpp.sym2cpp(end + 1)}; {var} += {cpp.sym2cpp(skip)}) {{\n",
                    cfg,
                    state_id,
                    node,
                )

        callsite_stream.write(inner_stream.getvalue())

        # Emit internal transient array allocation
        self._frame.allocate_arrays_in_scope(sdfg, cfg, node, function_stream, result)

    def _generate_MapExit(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.MapExit,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        result = callsite_stream

        # Obtain start of map
        scope_dict = dfg.scope_dict()
        map_node = scope_dict[node]
        state_dfg = cfg.state(state_id)

        if map_node is None:
            raise ValueError("Exit node " + str(node.map.label) + " is not dominated by a scope entry node")

        # Emit internal transient array deallocation
        self._frame.deallocate_arrays_in_scope(sdfg, cfg, map_node, function_stream, result)

        outer_stream = CodeIOStream()

        # Instrumentation: Post-scope
        instr = self._dispatcher.instrumentation[node.map.instrument]
        if instr is not None and not is_devicelevel_gpu(sdfg, state_dfg, node):
            instr.on_scope_exit(sdfg, cfg, state_dfg, node, outer_stream, callsite_stream, function_stream)

        self.generate_scope_postamble(sdfg, dfg, state_id, function_stream, outer_stream, callsite_stream)

        if map_node.map.schedule == dtypes.ScheduleType.CPU_Persistent:
            result.write("}", cfg, state_id, node)
        else:
            for _ in map_node.map.range:
                result.write("}", cfg, state_id, node)

        result.write(outer_stream.getvalue())

        callsite_stream.write("}", cfg, state_id, node)

    def _generate_AccessNode(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.Node,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        state_dfg: SDFGState = cfg.nodes()[state_id]

        if node not in state_dfg.sink_nodes():
            # NOTE: sink nodes are synchronized at the end of a state
            cpp.presynchronize_streams(sdfg, cfg, state_dfg, state_id, node, callsite_stream)

        # Instrumentation: Pre-node
        instr = self._dispatcher.instrumentation[node.instrument]
        if instr is not None:
            instr.on_node_begin(sdfg, cfg, state_dfg, node, callsite_stream, callsite_stream, function_stream)

        sdict = state_dfg.scope_dict()
        for edge in state_dfg.in_edges(node):
            predecessor, _, _, _, memlet = edge
            if memlet.data is None:
                continue  # If the edge has to be skipped

            # Determines if this path ends here or has a definite source (array) node
            memlet_path = state_dfg.memlet_path(edge)
            if memlet_path[-1].dst == node:
                src_node = memlet_path[0].src
                # Only generate code in case this is the innermost scope
                # (copies are generated at the inner scope, where both arrays exist)
                if scope_contains_scope(sdict, src_node, node) and sdict[src_node] != sdict[node]:
                    self._dispatcher.dispatch_copy(
                        src_node,
                        node,
                        edge,
                        sdfg,
                        cfg,
                        dfg,
                        state_id,
                        function_stream,
                        callsite_stream,
                    )

        # Process outgoing memlets (array-to-array write should be emitted
        # from the first leading edge out of the array)
        self.process_out_memlets(
            sdfg,
            cfg,
            state_id,
            node,
            dfg,
            self._dispatcher,
            callsite_stream,
            False,
            function_stream,
        )

        # Instrumentation: Post-node
        if instr is not None:
            instr.on_node_end(sdfg, cfg, state_dfg, node, callsite_stream, callsite_stream, function_stream)

    # Methods for subclasses to override

    def generate_scope_preamble(self, sdfg, dfg_scope, state_id, function_stream, outer_stream, inner_stream):
        """
        Generates code for the beginning of an SDFG scope, outputting it to
        the given code streams.

        :param sdfg: The SDFG to generate code from.
        :param dfg_scope: The `ScopeSubgraphView` to generate code from.
        :param state_id: The node ID of the state in the given SDFG.
        :param function_stream: A `CodeIOStream` object that will be
                                generated outside the calling code, for
                                use when generating global functions.
        :param outer_stream: A `CodeIOStream` object that points
                             to the code before the scope generation (e.g.,
                             before for-loops or kernel invocations).
        :param inner_stream: A `CodeIOStream` object that points
                             to the beginning of the scope code (e.g.,
                             inside for-loops or beginning of kernel).
        """
        pass

    def generate_scope_postamble(self, sdfg, dfg_scope, state_id, function_stream, outer_stream, inner_stream):
        """
        Generates code for the end of an SDFG scope, outputting it to
        the given code streams.

        :param sdfg: The SDFG to generate code from.
        :param dfg_scope: The `ScopeSubgraphView` to generate code from.
        :param state_id: The node ID of the state in the given SDFG.
        :param function_stream: A `CodeIOStream` object that will be
                                generated outside the calling code, for
                                use when generating global functions.
        :param outer_stream: A `CodeIOStream` object that points
                             to the code after the scope (e.g., after
                             for-loop closing braces or kernel invocations).
        :param inner_stream: A `CodeIOStream` object that points
                             to the end of the inner scope code (e.g.,
                             before for-loop closing braces or end of
                             kernel).
        """
        pass

    def generate_tasklet_preamble(
        self, sdfg, cfg, dfg_scope, state_id, node, function_stream, before_memlets_stream, after_memlets_stream
    ):
        """
        Generates code for the beginning of a tasklet. This method is
        intended to be overloaded by subclasses.

        :param sdfg: The SDFG to generate code from.
        :param dfg_scope: The `ScopeSubgraphView` to generate code from.
        :param state_id: The node ID of the state in the given SDFG.
        :param node: The tasklet node in the state.
        :param function_stream: A `CodeIOStream` object that will be
                                generated outside the calling code, for
                                use when generating global functions.
        :param before_memlets_stream: A `CodeIOStream` object that will emit
                                      code before input memlets are generated.
        :param after_memlets_stream: A `CodeIOStream` object that will emit code
                                     after input memlets are generated.
        """
        pass

    def generate_tasklet_postamble(
        self, sdfg, cfg, dfg_scope, state_id, node, function_stream, before_memlets_stream, after_memlets_stream
    ):
        """
        Generates code for the end of a tasklet. This method is intended to be
        overloaded by subclasses.

        :param sdfg: The SDFG to generate code from.
        :param dfg_scope: The `ScopeSubgraphView` to generate code from.
        :param state_id: The node ID of the state in the given SDFG.
        :param node: The tasklet node in the state.
        :param function_stream: A `CodeIOStream` object that will be
                                generated outside the calling code, for
                                use when generating global functions.
        :param before_memlets_stream: A `CodeIOStream` object that will emit
                                      code before output memlets are generated.
        :param after_memlets_stream: A `CodeIOStream` object that will emit code
                                     after output memlets are generated.
        """
        pass

    def make_ptr_vector_cast(self, *args, **kwargs):
        return cpp.make_ptr_vector_cast(*args, **kwargs)

    def ptr(
        self,
        name: str,
        desc: data.Data,
        sdfg: SDFG = None,
        subset: subsets.Subset | None = None,
        is_write: bool | None = None,
        ancestor: int = 0,
    ) -> str:
        """
        Returns a string that points to the data based on its name and descriptor.

        :param name: Data name.
        :param desc: Data descriptor.
        :param sdfg: SDFG in which the data resides.
        :param subset: Optional subset associated with the data.
        :param is_write: Whether the access is a write access.
        :param ancestor: Scope ancestor level.
        :return: C-compatible name that can be used to access the data.
        """
        return cpp.ptr(name, desc, sdfg, self._frame)

    def emit_interstate_variable_declaration(
        self, name: str, dtype: dtypes.typeclass, callsite_stream: CodeIOStream, sdfg: SDFG
    ):
        isvar = data.Scalar(dtype)
        callsite_stream.write(f"{isvar.as_arg(with_types=True, name=name)};\n", sdfg)
        self._frame.dispatcher.defined_vars.add(name, DefinedType.Scalar, dtype.ctype)
