# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``ExternalCall``: a nest that is either expanded from its own SDFG or called in a separately compiled library.

Expansions:

``DaceReference``  Default. A copy of the nest's SDFG (``standalone_sdfg``), so the program runs unchanged.
``ExternCall``     A C++ tasklet calling ``extern "C" void <symbol>(<signature>)``, whose forward declaration
                   is the tasklet's global code. ``lib_path`` (a ``.a`` or ``.so``), then ``link_flags``, go on
                   the program's link line in that order; a shared dependency's ``-Wl,-rpath,<dir>`` belongs in
                   ``link_flags``.

Connectors are the nest's data names behind a prefix: ``_in_<name>`` for an input, ``_out_<name>`` for an
output; data read and written has both. ``signature`` follows DaCe's nested-SDFG convention: read-only inputs
by name, then outputs by name (data read and written once), then symbols by name; a read-only array is
``const T* __restrict__``, a written one ``T* __restrict__``, a read-only scalar ``T`` by value.
"""

import copy
import hashlib
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import dace
from dace import cpf_lowering, data, dtypes, library, properties, subsets
from dace.codegen import common
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.sdfg import nodes
from dace.transformation.transformation import ExpandTransformation

IN_PREFIX = "_in_"
OUT_PREFIX = "_out_"

#: Hex digits of a link environment's name digest.
DIGEST_DIGITS = 16

__all__ = [
    "IN_PREFIX",
    "OUT_PREFIX",
    "DIGEST_DIGITS",
    "CallSite",
    "ExpandDaceReference",
    "ExpandExternCall",
    "ExternalCall",
    "call_site",
    "data_name",
    "data_param",
    "declared_call_args",
    "derive_signature",
    "external_calls",
    "in_conn",
    "kernel_bodies",
    "link_environment",
    "nested_sdfg_order",
    "one_element",
    "out_conn",
    "parameters",
    "params_and_args",
    "declared_call_args",
    "symbol_param",
]


def in_conn(name: str) -> str:
    return IN_PREFIX + name


def out_conn(name: str) -> str:
    return OUT_PREFIX + name


def data_name(conn: str) -> str:
    return conn.removeprefix(IN_PREFIX) if conn.startswith(IN_PREFIX) else conn.removeprefix(OUT_PREFIX)


def one_element(memlet: dace.Memlet) -> bool:
    subset = memlet.subset
    return isinstance(subset, subsets.Range) and bool(subset) and subset.num_elements() == 1


@dataclass(slots=True)
class CallSite:
    """What the parent state says about the connectors of one ``ExternalCall``."""

    outputs: dict[str, None]
    descriptors: dict[str, data.Data]
    by_value: dict[str, None]
    scalars: dict[str, None]


def call_site(node: "ExternalCall", state: dace.SDFGState) -> CallSite:
    site = CallSite({}, {}, {}, {})
    for edge in state.in_edges(node):
        if edge.dst_conn is None or edge.data.data is None:
            continue
        desc = state.sdfg.arrays[edge.data.data]
        site.descriptors[edge.dst_conn] = desc
        if isinstance(desc, data.Scalar):
            site.scalars[edge.dst_conn] = None
        # device memory reaches the library as the device pointer, never as a host copy of its element
        if one_element(edge.data) and desc.storage not in GPU_RESIDENT_STORAGES:
            site.by_value[edge.dst_conn] = None
    read = {data_name(conn) for conn in site.descriptors}
    for edge in state.out_edges(node):
        if edge.src_conn is None or edge.data.data is None:
            continue
        site.outputs[data_name(edge.src_conn)] = None
        site.descriptors[edge.src_conn] = state.sdfg.arrays[edge.data.data]
        # By value only for a certain plain write: an output the call also reads, accumulates into or may leave
        # alone needs the container's own element
        if (
            one_element(edge.data)
            and data_name(edge.src_conn) not in read
            and edge.data.wcr is None
            and not edge.data.dynamic
            and site.descriptors[edge.src_conn].storage not in GPU_RESIDENT_STORAGES
        ):
            site.by_value[edge.src_conn] = None
    return site


def nested_sdfg_order(
    node: "ExternalCall", state: dace.SDFGState, symbols: Sequence[str], site: CallSite | None = None
) -> list[str]:
    """DaCe's nested-SDFG argument order: read-only inputs, then outputs, each by name, then ``symbols`` by name."""
    if site is None:
        site = call_site(node, state)
    names = dict.fromkeys(data_name(conn) for conn in site.descriptors)
    inputs = sorted(name for name in names if name not in site.outputs)
    return inputs + sorted(site.outputs) + sorted(s for s in symbols if s not in names)


def data_param(node: "ExternalCall", arg: str, site: CallSite) -> tuple[str, str]:
    """``(parameter, call argument)`` of one data argument: a read-only Scalar by value, the rest by pointer."""
    conn = out_conn(arg) if arg in site.outputs else in_conn(arg)
    if conn not in site.descriptors:
        raise ValueError(
            f"ExternalCall {node.name!r}: abi_order names {arg!r}, but no edge reaches connector "
            f"{conn!r}; keep the DaceReference implementation"
        )
    ctype = site.descriptors[conn].dtype.ctype
    if conn in site.scalars:
        return f"{ctype} {arg}", conn
    const = "" if arg in site.outputs else "const "
    return f"{const}{ctype}* __restrict__ {arg}", f"&{conn}" if conn in site.by_value else conn


def symbol_param(arg: str, defined: dict[str, dtypes.typeclass], sdfg: dace.SDFG) -> str:
    """A symbol argument, typed where it is defined at the call: an SDFG symbol, an inter-state assignment, the
    iterator of a loop or map around the call, or a scalar container the nest reads as a symbol (a C variable in
    scope at the call, passed by value)."""
    scalar = sdfg.arrays.get(arg)
    if arg not in defined and isinstance(scalar, data.Scalar):
        return f"{scalar.dtype.ctype} {arg}"
    if arg not in defined:
        raise ValueError(
            f"ExternalCall argument {arg!r} is neither a connected container nor a symbol defined at the call in "
            f"{sdfg.name!r}"
        )
    return f"{defined[arg].ctype} {arg}"


def params_and_args(
    node: "ExternalCall", state: dace.SDFGState, site: CallSite | None = None
) -> tuple[list[str], list[str]]:
    """The C parameters and the call arguments, in ``node.abi_order``. C linkage matches the name alone, so a
    wrong order links cleanly and swaps buffers."""
    order = list(node.abi_order)
    if not order:
        raise ValueError(
            f"ExternalCall {node.name!r} has no abi_order; ExternCall must call the linked symbol "
            "in the order it was compiled with"
        )
    if site is None:
        site = call_site(node, state)
    connected = {data_name(conn) for conn in site.descriptors}
    defined = state.symbols_defined_at(node) if any(arg not in connected for arg in order) else {}
    params: list[str] = []
    call_args: list[str] = []
    for arg in order:
        if arg in connected:
            param, call_arg = data_param(node, arg, site)
        else:
            param, call_arg = symbol_param(arg, defined, state.sdfg), arg
        params.append(param)
        call_args.append(call_arg)
    return params, call_args


def derive_signature(node: "ExternalCall", state: dace.SDFGState, site: CallSite | None = None) -> str:
    """The parameter list of ``node``'s entry in ``abi_order``, typed by the parent state's descriptors."""
    return ", ".join(params_and_args(node, state, site)[0])


def parameters(signature: str) -> list[str]:
    """The parameters of a C parameter list, split at its top-level commas."""
    if not signature.strip():
        return []
    depth, start, found = 0, 0, []
    for at, ch in enumerate(signature):
        depth += ch in "(<"
        depth -= ch in ")>"
        if ch == "," and depth == 0:
            found.append(signature[start:at].strip())
            start = at + 1
    return found + [signature[start:].strip()]


def declared_call_args(declared: list[str], call_args: list[str], site: CallSite) -> list[str]:
    """``call_args`` passed as ``declared`` parameters describe them. A built library keeps the ABI it was compiled
    with while the parent's descriptors may change afterwards (a read-only Scalar the library takes by value becomes
    a length-one Array before a GPU copy), so a by-value parameter takes the element's value and a pointer parameter
    a Scalar's address, whichever form the parent now has."""
    rewritten: list[str] = []
    for param, call_arg in zip(declared, call_args, strict=True):
        by_value = "*" not in param
        if by_value and call_arg.startswith("&"):
            call_arg = call_arg[1:]
        elif not by_value and call_arg in site.scalars:
            call_arg = f"&{call_arg}"
        rewritten.append(call_arg)
    return rewritten


def link_environment(lib_path: str, link_flags: Sequence[str]) -> type:
    """The environment linking one library, then ``link_flags``; one per distinct pair. A ``.so`` adds its own
    directory as an rpath, a ``.a`` needs none: it is copied into the program."""
    lib = os.path.abspath(lib_path)
    rpath = [] if lib.endswith(".a") else [f"-Wl,-rpath,{os.path.dirname(lib)}"]
    key = "\0".join([lib, *link_flags])
    name = "ExternalCallLink_" + hashlib.sha256(key.encode()).hexdigest()[:DIGEST_DIGITS]
    registered = library._DACE_REGISTERED_ENVIRONMENTS.get(f"{__name__}.{name}")
    if registered is not None:
        return registered
    fields = dict(
        cmake_minimum_version=None,
        cmake_packages=[],
        cmake_variables={},
        cmake_includes=[],
        cmake_libraries=[lib, *link_flags, *rpath],
        cmake_compile_flags=[],
        cmake_link_flags=[],
        cmake_files=[],
        headers=[],
        state_fields=[],
        init_code="",
        finalize_code="",
        dependencies=[],
        __module__=__name__,
    )
    return library.environment(type(name, (), fields))


@library.expansion
class ExpandDaceReference(ExpandTransformation):
    """Expand to a copy of the nest's SDFG."""

    environments = []

    @staticmethod
    def expansion(node: "ExternalCall", parent_state: dace.SDFGState, parent_sdfg: dace.SDFG) -> dace.SDFG:
        node.validate(parent_sdfg, parent_state)
        if node.standalone_sdfg is None:
            raise ValueError(
                f"ExternalCall {node.name!r} has no standalone SDFG to expand (it is not serialized; "
                "a node loaded from disk can only use ExternCall)"
            )
        return copy.deepcopy(node.standalone_sdfg)


@library.expansion
class ExpandExternCall(ExpandTransformation):
    """Expand to a C++ tasklet calling the linked library's entry, declared in the tasklet's global code."""

    environments = []

    @staticmethod
    def expansion(node: "ExternalCall", parent_state: dace.SDFGState, parent_sdfg: dace.SDFG) -> nodes.Tasklet:
        node.validate(parent_sdfg, parent_state)
        if not node.lib_path or not node.symbol:
            raise ValueError(f"ExternalCall {node.name!r} needs lib_path and symbol for ExternCall")
        site = call_site(node, parent_state)
        params, call_args = params_and_args(node, parent_state, site)
        signature = node.signature or ", ".join(params)
        declared = parameters(signature)
        if len(declared) != len(call_args):
            raise ValueError(
                f"ExternalCall {node.name!r}: signature ({signature}) has {len(declared)} "
                f"parameters, abi_order {len(call_args)}"
            )
        call_args = declared_call_args(declared, call_args, site)
        # ``extern "C"`` is a C++ construct; a CPF C unit already has C's linkage.
        linkage = "" if cpf_lowering.standalone_c() else 'extern "C" '
        call = f"{node.symbol}({', '.join(call_args)});"
        if node.schedule in dtypes.GPU_SCHEDULES:
            # The library launches on a stream of its own: it starts once the SDFG's stream wrote its inputs, and
            # its successors start once every stream is done
            backend = common.get_gpu_backend()
            call = (
                f"DACE_GPU_CHECK({backend}StreamSynchronize(__dace_current_stream));\n{call}\n"
                f"DACE_GPU_CHECK({backend}DeviceSynchronize());"
            )
        # a container the call takes by pointer is a pointer connector, so no one-element memlet reads it by value
        pointers = {
            conn: dtypes.pointer(desc.dtype)
            for conn, desc in site.descriptors.items()
            if conn not in site.by_value and conn not in site.scalars
        }
        return nodes.Tasklet(
            node.name,
            {conn: pointers.get(conn, ctype) for conn, ctype in node.in_connectors.items()},
            {conn: pointers.get(conn, ctype) for conn, ctype in node.out_connectors.items()},
            call,
            language=dtypes.Language.CPP,
            code_global=f"{linkage}void {node.symbol}({signature});",
            side_effects=True,
        )

    def apply(self, state: dace.SDFGState, sdfg: dace.SDFG, *args: Any, **kwargs: Any) -> None:
        node = state.node(self.subgraph[type(self)._match_node])
        env = link_environment(node.lib_path, list(node.link_flags))
        before = dict.fromkeys(state.nodes())
        super().apply(state, sdfg, *args, **kwargs)
        for added in state.nodes():
            if added not in before:
                added.environments = {*added.environments, env.full_class_path()}


@library.node
class ExternalCall(nodes.LibraryNode):
    """A nest lowered to a call of a separately compiled kernel. See the module docstring."""

    implementations = {"DaceReference": ExpandDaceReference, "ExternCall": ExpandExternCall}
    default_implementation = "DaceReference"
    #: a deserialized node is built without __init__
    _standalone_sdfg: dace.SDFG | None = None

    numpy_source = properties.Property(dtype=str, default="", desc="NumPy reference source of the nest")
    symbol = properties.Property(dtype=str, default="", desc="extern-C symbol to call")
    abi_order = properties.ListProperty(element_type=str, default=[], desc="parameter order of the linked entry")
    signature = properties.Property(
        dtype=str, default="", desc="C parameter list of the linked entry; derived from the parent when empty"
    )
    lib_path = properties.Property(dtype=str, default="", desc="kernel library, .a or .so")
    side_effects = properties.Property(
        dtype=bool, default=False, desc="the linked kernel does I/O or touches state its connectors do not carry"
    )
    link_flags = properties.ListProperty(
        element_type=str,
        default=[],
        desc="link items after the library, in order: -L directories, the "
        "runtimes it needs (-lomp, -lcudart), -Wl,-rpath for shared ones",
    )

    def __init__(
        self,
        name: str,
        inputs: Sequence[str] | None = None,
        outputs: Sequence[str] | None = None,
        standalone_sdfg: dace.SDFG | None = None,
        numpy_source: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(name, inputs=list(inputs or []), outputs=list(outputs or []), **kwargs)
        self.standalone_sdfg = standalone_sdfg
        self.numpy_source = numpy_source

    @property
    def free_symbols(self) -> set[str]:
        """The symbols the call passes by value: every ``abi_order`` argument no connector carries."""
        connected = self.connector_names()
        return super().free_symbols | {arg for arg in self.abi_order if arg not in connected}

    def validate(self, sdfg: dace.SDFG, state: dace.SDFGState) -> None:
        """An ``abi_order`` entry is a bare data or symbol name; one spelled as a connector (``_in_a``) would pass the
        connector's container as a symbol, and expanding the call collides with the nest's own ``_in_a``."""
        super().validate(sdfg, state)
        connectors = {*self.in_connectors, *self.out_connectors}
        spelled = [arg for arg in self.abi_order if arg in connectors and data_name(arg) in self.connector_names()]
        if spelled:
            raise ValueError(
                f"ExternalCall {self.name!r}: abi_order names connectors {spelled}; it takes the bare data names "
                f"{[data_name(arg) for arg in spelled]}"
            )

    def connector_names(self) -> set[str]:
        """The data names the call's connectors carry, without their ``_in_``/``_out_`` prefix: ``abi_order`` entries
        are bare data or symbol names, and ``free_symbols`` and ``rename_symbols`` compare against them."""
        return {data_name(conn) for conn in (*self.in_connectors, *self.out_connectors)}

    def rename_symbols(self, repl: dict[str, str]) -> None:
        """A symbol argument has one name on both sides of the call, so the nest follows ``abi_order``, which
        ``repl`` renames next; only a name can replace an argument."""
        if self.standalone_sdfg is None:
            return
        connected = self.connector_names()
        renames = {
            arg: str(repl[arg])
            for arg in self.abi_order
            if arg not in connected and arg in repl and str(repl[arg]).isidentifier()
        }
        if renames:
            self.standalone_sdfg.replace_dict(renames)

    def has_side_effects(self, sdfg: dace.SDFG) -> bool:
        """Whether the call was declared to have side effects, or its reference nest holds a node with them. A linked
        kernel computes what its nest computes, so by default it has none."""
        return self.side_effects or self.nest_has(lambda node, nest: node.has_side_effects(nest))

    def nest_has(self, effect: Callable[[nodes.CodeNode, dace.SDFG], bool]) -> bool:
        """Whether a code node of the reference nest has ``effect``; False without a nest."""
        if self.standalone_sdfg is None:
            return False
        return any(
            isinstance(node, nodes.CodeNode) and effect(node, parent.sdfg)
            for node, parent in self.standalone_sdfg.all_nodes_recursive()
        )

    @property
    def standalone_sdfg(self) -> dace.SDFG | None:
        """The nest the ``DaceReference`` expansion copies; kept in memory only, never serialized."""
        return self._standalone_sdfg

    @standalone_sdfg.setter
    def standalone_sdfg(self, value: dace.SDFG | None) -> None:
        self._standalone_sdfg = value


def kernel_bodies(sdfg: dace.SDFG) -> list[dace.SDFG]:
    """The nests the ``ExternalCall`` nodes of ``sdfg`` hold, those of their own kernels included."""
    found = [call.standalone_sdfg for call in external_calls(sdfg) if call.standalone_sdfg is not None]
    return found + [inner for body in found for inner in kernel_bodies(body)]


def external_calls(sdfg: dace.SDFG) -> list[ExternalCall]:
    """Every ``ExternalCall`` of ``sdfg``, nested SDFGs included."""
    return [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, ExternalCall)]
