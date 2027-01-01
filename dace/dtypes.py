# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A module that contains various DaCe type definitions."""

import ast
import builtins
import copy
import ctypes
import inspect
import json
import numbers
import re
import threading
import warnings
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from functools import wraps
from typing import TYPE_CHECKING, Any, Union

import ml_dtypes
import numpy
from sympy import Float, Integer

from dace.attr_enum import ExtensibleAttributeEnum
from dace.config import Config
from dace.registry import undefined_safe_enum
from dace.version import __version__


@undefined_safe_enum
class DeviceType(ExtensibleAttributeEnum):
    CPU = auto()  #: Multi-core CPU
    GPU = auto()  #: GPU (AMD or NVIDIA)
    Snitch = auto()  #: Compute Cluster (RISC-V)


@undefined_safe_enum
class StorageType(ExtensibleAttributeEnum):
    """Available data storage types in the SDFG."""

    Default = auto()  #: Scope-default storage location

    @dataclass(frozen=True)
    class Register:
        """
        Local data on registers, stack, or equivalent memory.

        ``StorageType.Register`` is a template that compares equal to every instance, so it can be used as before;
        instantiate it to force stack allocation, e.g., ``StorageType.Register(force=True)``.
        """

        #: Whether the array is always on the stack (``True``), a symbolically-sized one as a variable-length array.
        #: Otherwise (``False``, also for the template) only constant sizes up to the stack size limit are.
        force: bool = False

    CPU_Pinned = auto()  #: Host memory that can be DMA-accessed from accelerators
    CPU_Heap = auto()  #: Host memory allocated on heap
    CPU_ThreadLocal = auto()  #: Thread-local host memory

    @dataclass(frozen=True)
    class GPU_Global:
        """
        GPU global memory.

        ``StorageType.GPU_Global`` is a template that compares equal to every instance, so it can be used as before;
        instantiate it to choose how the memory is allocated, e.g., ``StorageType.GPU_Global(pool=True)``.
        """

        #: Allocate transient data asynchronously from the memory pool of the device, and release it to the pool as soon
        #: as it is no longer used, instead of keeping it allocated for its whole lifetime.
        pool: bool = False

    @dataclass(frozen=True)
    class GPU_Shared:
        """
        On-GPU shared memory.

        ``StorageType.GPU_Shared`` is a template that compares equal to every instance, so it can be used as before;
        instantiate it to choose how the memory is allocated, e.g., ``StorageType.GPU_Shared(dynamic=True)``.
        """

        #: Whether the data is placed in dynamic shared memory (``True``), in static shared memory (``False``), or where
        #: the code generator decides (``None``), based on its size and the static shared memory the kernel uses.
        dynamic: bool | None = None

    SVE_Register = auto()  #: SVE register
    Snitch_TCDM = auto()  #: Cluster-private memory
    Snitch_L2 = auto()  #: External memory
    Snitch_SSR = auto()  #: Memory accessed by SSR streamer


class OMPScheduleType(Enum):
    """Available OpenMP shedule types for Maps with CPU-Multicore schedule."""

    Default = auto()  #: OpenMP library default
    Static = auto()  #: Static schedule
    Dynamic = auto()  #: Dynamic schedule
    Guided = auto()  #: Guided schedule


@dataclass(frozen=True)
class GPUKernelAttributes:
    """
    The attributes of a GPU kernel launch, which every kernel schedule (``GPU_Device`` and ``GPU_Persistent``) has.
    Use :func:`kernel_attributes` to carry them from one kernel schedule to another.
    """

    #: Thread-block size ``(x, y, z)``. If None, the size of the thread-block maps of the kernel, or else the
    #: ``compiler.cuda.default_block_size`` configuration entry.
    block_size: tuple[int, ...] | None = None
    #: Launch bounds of the kernel: -1 disables the statement, 0 enables it if the block size is not symbolic, and any
    #: other value (including tuples) sets it explicitly.
    launch_bounds: str = "0"
    #: Minimum number of warps per execution unit, given in the launch bounds (0 to omit).
    min_warps_per_eu: int = 0
    #: Maximum number of registers per thread (0 for no limit). Replaces the launch bounds if set.
    maxnreg: int = 0

    def __post_init__(self):
        # A frozen dataclass sets its fields through ``object.__setattr__``. JSON stores a tuple as a list.
        if self.block_size is not None:
            object.__setattr__(self, "block_size", tuple(int(size) for size in self.block_size))
        object.__setattr__(self, "launch_bounds", str(self.launch_bounds))


@undefined_safe_enum
class ScheduleType(ExtensibleAttributeEnum):
    """Available map schedule types in the SDFG."""

    Default = auto()  #: Scope-default parallel schedule
    Sequential = auto()  #: Sequential code (single-thread)
    MPI = auto()  #: MPI processes

    @dataclass(frozen=True)
    class CPU_Multicore:
        """
        OpenMP parallel for loop.

        ``ScheduleType.CPU_Multicore`` is a template that compares equal to every instance, so it can be used as
        before; instantiate it to configure the loop, e.g., ``ScheduleType.CPU_Multicore(num_threads=4)``. Inside a
        ``CPU_Persistent`` region, the loop is shared among the threads of that region, and only ``collapse`` applies.
        """

        #: Number of OpenMP threads executing the map, or 0 for the OpenMP default.
        num_threads: int = 0
        #: OpenMP schedule of the iterations (``static``, ``dynamic`` or ``guided``).
        schedule: OMPScheduleType = OMPScheduleType.Default
        #: OpenMP schedule chunk size, or 0 for the OpenMP default.
        chunk_size: int = 0
        #: Number of (outermost) map dimensions to collapse into the parallel range.
        collapse: int = 1
        #: Give each thread its own copy of the array pointers and symbols that the map uses (the arrays themselves
        #: remain shared). Otherwise, threads read them through the shared variables. A compiler then has to assume that
        #: some stores in the map change them, e.g., all stores to 8-bit types, which prevents vectorization.
        firstprivate: bool = True

    @dataclass(frozen=True)
    class CPU_Persistent:
        """
        OpenMP parallel region.

        ``ScheduleType.CPU_Persistent`` is a template that compares equal to every instance, so it can be used as
        before; instantiate it to configure the region, e.g., ``ScheduleType.CPU_Persistent(num_threads=4)``.
        """

        #: Number of OpenMP threads executing the region, or 0 for the OpenMP default.
        num_threads: int = 0

    SVE_Map = auto()  #: Arm SVE

    @dataclass(frozen=True)
    class GPU_Device(GPUKernelAttributes):
        """
        GPU kernel, whose grid spans the iterations of the map.

        ``ScheduleType.GPU_Device`` is a template that compares equal to every instance, so it can be used as before;
        instantiate it to configure the kernel, e.g., ``ScheduleType.GPU_Device(block_size=(128, 1, 1))``.
        """

        #: Run the map in strides of the grid: as many thread blocks as fit on the device at once loop over the
        #: iterations, so that the range is independent of the grid size (it may be larger, or depend on data). Lowered
        #: before code generation into a ``GPU_Persistent`` map (see ``LowerStridedGPUMaps``).
        grid_strided: bool = False
        #: Allow the thread blocks of this kernel to be distributed over the chiplets of the GPU (see the
        #: ``compiler.cuda.chiplet_number`` configuration entry).
        chiplet_distribution: bool = True

    @dataclass(frozen=True)
    class GPU_ThreadBlock:
        """
        Thread-block code.

        ``ScheduleType.GPU_ThreadBlock`` is a template that compares equal to every instance, so it can be used as
        before; instantiate it to configure the map, e.g., ``ScheduleType.GPU_ThreadBlock(strided=True)``. Since the
        template also equals a dynamic map, use :func:`is_static_thread_block` and :func:`is_dynamic_thread_block` to
        tell the two apart.
        """

        #: Run the map in strides of the thread block: each thread loops over the iterations ``thread, thread + block
        #: size, ...``, so that the range is independent of the block size (it may be larger, or depend on data).
        #: Lowered before code generation (see ``LowerStridedGPUMaps``).
        strided: bool = False
        #: Schedule the iterations dynamically, load-balanced among the threads of the block (e.g., for a varying amount
        #: of work per iteration, as in graph traversal and sparse computation). One-dimensional maps only.
        dynamic: bool = False
        #: Redistribute the combined work of the threads of a warp equally across the warp (fine-grained), rather than
        #: each warp working only on its own iterations (which may be imbalanced). Dynamic maps only.
        dynamic_fine_grained: bool = True
        #: Synchronize the threads of the block (``__syncthreads()``) after the map.
        force_syncthreads: bool = False

        def __post_init__(self):
            if self.strided and self.dynamic:
                raise ValueError("A thread-block map cannot be both strided and dynamic")

    @dataclass(frozen=True)
    class GPU_Persistent(GPUKernelAttributes):
        """
        Persistent GPU kernel, whose grid is sized by the device rather than by the map, and which may synchronize it.

        ``ScheduleType.GPU_Persistent`` is a template that compares equal to every instance, so it can be used as
        before; instantiate it to configure the kernel, e.g., ``ScheduleType.GPU_Persistent(blocks_per_sm=4)``.
        """

        #: Fraction of the multiprocessors (SMs) of the device that the grid uses, ``0 < sm_fraction <= 1``. Rounded
        #: up to a whole number of multiprocessors.
        sm_fraction: float = 1.0
        #: Thread blocks per multiprocessor used. If None, as many as fit at once (by the occupancy of the kernel). It
        #: is up to the user to check that a given number of thread blocks fits, which a grid barrier requires.
        blocks_per_sm: int | None = 2

    Snitch = auto()
    Snitch_Multicore = auto()

    # No code generation yet
    GPU_Chiplet = auto()  #: AMD XCD
    GPU_ThreadBlockCluster = auto()
    GPU_Warp = auto()


ScheduleType.deprecate_member(
    "GPU_ThreadBlock_Dynamic",
    lambda: ScheduleType.GPU_ThreadBlock(dynamic=True),
    "ScheduleType.GPU_ThreadBlock(dynamic=True)",
)

GPU_KERNEL_SCHEDULES = [
    ScheduleType.GPU_Device,
    ScheduleType.GPU_Persistent,
]


def kernel_attributes(schedule: ScheduleType) -> dict[str, Any]:
    """
    The kernel launch attributes (:class:`GPUKernelAttributes`) of a GPU kernel schedule, by name, to carry them over
    to another kernel schedule, e.g., ``ScheduleType.GPU_Persistent(**kernel_attributes(device_schedule))``.

    :param schedule: A kernel schedule (one of ``GPU_KERNEL_SCHEDULES``).
    :return: A new dictionary of the attributes that every kernel schedule has.
    :raises ValueError: If ``schedule`` is not a GPU kernel schedule.
    """
    if schedule not in GPU_KERNEL_SCHEDULES:
        raise ValueError(f"{schedule} is not a GPU kernel schedule")
    names = GPUKernelAttributes.__dataclass_fields__.keys()
    return {name: value for name, value in schedule.attributes().items() if name in names}


# Coarsest first
GPU_THREAD_SCHEDULES = [
    ScheduleType.GPU_ThreadBlockCluster,
    ScheduleType.GPU_ThreadBlock,
    ScheduleType.GPU_Warp,
]


def is_dynamic_thread_block(schedule: ScheduleType | None) -> bool:
    """Whether ``schedule`` is a dynamically scheduled thread-block map (``GPU_ThreadBlock(dynamic=True)``)."""
    return schedule == ScheduleType.GPU_ThreadBlock and schedule.dynamic


def is_static_thread_block(schedule: ScheduleType | None) -> bool:
    """Whether ``schedule`` is a thread-block map that is not dynamically scheduled, whose iterations map to threads."""
    return schedule == ScheduleType.GPU_ThreadBlock and not schedule.dynamic


GPU_SCHEDULES_WITHOUT_CODEGEN = [
    ScheduleType.GPU_Chiplet,
    ScheduleType.GPU_ThreadBlockCluster,
    ScheduleType.GPU_Warp,
]

GPU_SCHEDULES = GPU_KERNEL_SCHEDULES + [ScheduleType.GPU_Chiplet] + GPU_THREAD_SCHEDULES

# Storages a GPU kernel can address. Register is deliberately absent: outside a kernel it is a CPU
# stack array. A list, like GPU_SCHEDULES above, because the codegen dispatchers register per list.
GPU_KERNEL_ACCESSIBLE_STORAGES = [
    StorageType.GPU_Global,
    StorageType.GPU_Shared,
    StorageType.CPU_Pinned,
]

# A subset of CPU schedule types
CPU_SCHEDULES = [
    ScheduleType.CPU_Multicore,
    ScheduleType.CPU_Persistent,
]

# A subset of on-GPU storage types
GPU_STORAGES = [
    StorageType.GPU_Shared,
]


class ReductionType(Enum):
    """Reduction types natively supported by the SDFG compiler."""

    Custom = auto()  #: Defined by an arbitrary lambda function
    Min = auto()  #: Minimum value
    Max = auto()  #: Maximum value
    Sum = auto()  #: Sum
    Product = auto()  #: Product
    Logical_And = auto()  #: Logical AND (&&)
    Bitwise_And = auto()  #: Bitwise AND (&)
    Logical_Or = auto()  #: Logical OR (||)
    Bitwise_Or = auto()  #: Bitwise OR (|)
    Logical_Xor = auto()  #: Logical XOR (!=)
    Bitwise_Xor = auto()  #: Bitwise XOR (^)
    Min_Location = auto()  #: Minimum value and its location
    Max_Location = auto()  #: Maximum value and its location
    Exchange = auto()  #: Set new value, return old value

    # Only supported in OpenMP
    Sub = auto()  #: Subtraction (only supported in OpenMP)
    Div = auto()  #: Division (only supported in OpenMP)


class AllocationLifetime(ExtensibleAttributeEnum):
    """
    Options for the time span in which transient data is allocated.

    ``Scope`` and ``Region`` choose one of the nested scopes or regions around all uses of a data container. They count
    from the innermost one (0, 1, ...) or, as indices of Python lists do, from the outermost one (-1, -2, ...). Counting
    from the outside keeps the meaning if a transformation adds scopes or regions around the uses, and counting from the
    inside if it adds them further out.

    The lifetime is a request: data is allocated in the closest scope or region in which it can be allocated, i.e., that
    exists, supports the storage type, and does not change the size of the data. Code generation warns if this is not the
    requested one. The contents are lost with every allocation, so the user must ensure that no iteration or execution needs contents of
    a previous one.
    """

    #: Data that is used in one dataflow scope is allocated in every iteration of the scope (as ``Scope(levels_up=0)``).
    #: Other data is allocated as rarely as possible, such that loops can carry its contents.
    Automatic = auto()

    @dataclass(frozen=True)
    class Scope:
        """
        Allocated in every iteration of a dataflow scope (e.g., map or consume) around all uses in a state.
        ``Scope(levels_up=-1)`` allocates in every execution of the state. Without ``levels_up``, data descriptors use
        ``Automatic``. Data that is used in several states is allocated as with ``Automatic``.
        """

        levels_up: int  #: The dataflow scope, from the innermost scope (0) to the state (-1)

    @dataclass(frozen=True)
    class Region:
        """
        Allocated in every execution of a control flow region (e.g., loop body, branch, named region, or function call)
        around all uses. ``Region(levels_up=-1)`` allocates once in every execution of the SDFG. If the size of the data
        changes within the region, it is allocated in the closest region around the uses in which it does not.
        """

        levels_up: int  #: The region, from the innermost region (0) to the SDFG (-1)

    State = Scope(levels_up=-1)  #: Alias of ``Scope(levels_up=-1)``
    SDFG = Region(levels_up=-1)  #: Alias of ``Region(levels_up=-1)``
    Global = auto()  #: Allocated throughout the entire program (outer SDFG)
    Persistent = auto()  #: Allocated throughout multiple invocations (init/exit)
    External = auto()  #: Allocated and managed outside the generated code

    # Use the following properties instead of comparisons, as several members can have the same meaning

    @property
    def is_automatic(self) -> bool:
        """Whether code generation chooses where to allocate. ``Scope`` without a level is the same as ``Automatic``."""
        return self is AllocationLifetime.Automatic or self is AllocationLifetime.Scope

    @property
    def is_scope(self) -> bool:
        """Whether the lifetime chooses a dataflow scope or the state, i.e., is ``Scope(levels_up=...)``."""
        return self == AllocationLifetime.Scope and not self.is_template

    @property
    def is_region(self) -> bool:
        """Whether the lifetime chooses a control flow region or the SDFG, i.e., is ``Region(levels_up=...)``."""
        return self == AllocationLifetime.Region and not self.is_template

    @property
    def levels_up(self) -> int:
        """
        The level of a lifetime for which ``is_scope`` or ``is_region`` is True.

        :raises AttributeError: If the lifetime has no level.
        """
        if not self.is_scope and not self.is_region:
            raise AttributeError(f"The lifetime {self} has no level")
        return self.value.levels_up

    @property
    def outlives_sdfg(self) -> bool:
        """Whether data exists before and after the SDFG that contains it runs (``Global``, ``Persistent``, ``External``)."""
        return self is AllocationLifetime.Global or self.outlives_call

    @property
    def outlives_call(self) -> bool:
        """Whether data keeps its contents between calls of the compiled program (``Persistent``, ``External``)."""
        return self is AllocationLifetime.Persistent or self is AllocationLifetime.External


@undefined_safe_enum
class Language(ExtensibleAttributeEnum):
    """Available programming languages for SDFG tasklets."""

    Python = auto()
    CPP = auto()
    OpenCL = auto()
    SystemVerilog = auto()
    MLIR = auto()


@undefined_safe_enum
class InstrumentationType(ExtensibleAttributeEnum):
    """Types of instrumentation providers."""

    No_Instrumentation = auto()
    Timer = auto()
    PAPI_Counters = auto()
    LIKWID_CPU = auto()
    LIKWID_GPU = auto()
    GPU_Events = auto()
    GPU_TX_MARKERS = auto()


@undefined_safe_enum
class DataInstrumentationType(ExtensibleAttributeEnum):
    """Types of data container instrumentation providers."""

    No_Instrumentation = auto()
    Save = auto()
    Restore = auto()


class TilingType(Enum):
    """Available tiling types in a `StripMining` transformation."""

    Normal = auto()
    CeilRange = auto()
    NumberOfTiles = auto()


# Maps from ScheduleType to default StorageType
SCOPEDEFAULT_STORAGE = {
    ScheduleType.Default: StorageType.Default,
    None: StorageType.CPU_Heap,
    ScheduleType.Sequential: StorageType.Register,
    ScheduleType.MPI: StorageType.CPU_Heap,
    ScheduleType.CPU_Multicore: StorageType.Register,
    ScheduleType.CPU_Persistent: StorageType.CPU_Heap,
    ScheduleType.GPU_Persistent: StorageType.GPU_Global,
    ScheduleType.GPU_Device: StorageType.GPU_Shared,
    ScheduleType.GPU_Chiplet: StorageType.GPU_Global,
    ScheduleType.GPU_ThreadBlockCluster: StorageType.GPU_Shared,
    ScheduleType.GPU_ThreadBlock: StorageType.Register,
    ScheduleType.GPU_Warp: StorageType.Register,
    ScheduleType.SVE_Map: StorageType.CPU_Heap,
    ScheduleType.Snitch: StorageType.Snitch_TCDM,
}

# Maps from ScheduleType to default ScheduleType for sub-scopes
SCOPEDEFAULT_SCHEDULE = {
    ScheduleType.Default: ScheduleType.Default,
    None: ScheduleType.CPU_Multicore,
    ScheduleType.Sequential: ScheduleType.Sequential,
    ScheduleType.MPI: ScheduleType.CPU_Multicore,
    ScheduleType.CPU_Multicore: ScheduleType.Sequential,
    ScheduleType.CPU_Persistent: ScheduleType.CPU_Multicore,
    ScheduleType.GPU_Persistent: ScheduleType.GPU_Device,
    ScheduleType.GPU_Device: ScheduleType.GPU_ThreadBlock,
    ScheduleType.GPU_ThreadBlock: ScheduleType.Sequential,
    ScheduleType.GPU_Chiplet: ScheduleType.GPU_ThreadBlock,
    ScheduleType.GPU_ThreadBlockCluster: ScheduleType.GPU_ThreadBlock,
    ScheduleType.GPU_Warp: ScheduleType.Sequential,
    ScheduleType.SVE_Map: ScheduleType.Sequential,
    ScheduleType.Snitch: ScheduleType.Snitch,
    ScheduleType.Snitch_Multicore: ScheduleType.Snitch_Multicore,
}

# Maps from StorageType to a preferred ScheduleType for helping determine schedules.
# If mapped to None or does not exist in this dictionary, does not affect decision.
# Scalar data containers also do not affect this decision.
STORAGEDEFAULT_SCHEDULE = {
    StorageType.CPU_Heap: ScheduleType.CPU_Multicore,
    StorageType.CPU_ThreadLocal: ScheduleType.CPU_Multicore,
    StorageType.GPU_Global: ScheduleType.GPU_Device,
    StorageType.GPU_Shared: ScheduleType.GPU_ThreadBlock,
    StorageType.SVE_Register: ScheduleType.SVE_Map,
}

# Translation of types to C types
_CTYPES = {
    None: "void",
    int: "int",
    float: "float",
    complex: "dace::complex64",
    bool: "bool",
    numpy.bool_: "bool",
    numpy.int8: "int8_t",
    numpy.int16: "int16_t",
    numpy.int32: "int32_t",
    numpy.intc: "int",
    numpy.int64: "int64_t",
    numpy.uint8: "uint8_t",
    numpy.uint16: "uint16_t",
    numpy.uint32: "uint32_t",
    numpy.uintc: "dace::uint",
    numpy.uint64: "uint64_t",
    numpy.float16: "dace::float16",
    ml_dtypes.bfloat16: "dace::bfloat16",
    ml_dtypes.float8_e4m3fn: "dace::float8_e4m3fn",
    ml_dtypes.float8_e5m2: "dace::float8_e5m2",
    numpy.float32: "float",
    numpy.float64: "double",
    numpy.complex64: "dace::complex64",
    numpy.complex128: "dace::complex128",
}


class _ComplexStructure(ctypes.Structure):
    """
    A complex number as an argument of a C function, which is passed as a structure of its real and imaginary part. The
    complex types of ``ctypes`` need Python 3.14.
    """

    def __init__(self, value: complex = 0) -> None:
        super().__init__(value.real, value.imag)

    def __complex__(self) -> complex:
        return complex(self.real, self.imag)


class _Complex64(_ComplexStructure):
    _fields_ = [("real", ctypes.c_float), ("imag", ctypes.c_float)]


class _Complex128(_ComplexStructure):
    _fields_ = [("real", ctypes.c_double), ("imag", ctypes.c_double)]


# Translation of types to ctypes types
_FFI_CTYPES = {
    None: ctypes.c_void_p,
    int: ctypes.c_int,
    float: ctypes.c_float,
    complex: _Complex64,
    bool: ctypes.c_bool,
    numpy.bool_: ctypes.c_bool,
    numpy.int8: ctypes.c_int8,
    numpy.int16: ctypes.c_int16,
    numpy.int32: ctypes.c_int32,
    numpy.int64: ctypes.c_int64,
    numpy.intc: ctypes.c_int,
    numpy.uint8: ctypes.c_uint8,
    numpy.uint16: ctypes.c_uint16,
    numpy.uint32: ctypes.c_uint32,
    numpy.uint64: ctypes.c_uint64,
    numpy.uintc: ctypes.c_uint,
    numpy.float16: ctypes.c_uint16,
    numpy.float32: ctypes.c_float,
    numpy.float64: ctypes.c_double,
    numpy.complex64: _Complex64,
    numpy.complex128: _Complex128,
    # Low-precision types: marshalled as their raw integer storage.
    ml_dtypes.bfloat16: ctypes.c_uint16,
    ml_dtypes.float8_e4m3fn: ctypes.c_uint8,
    ml_dtypes.float8_e5m2: ctypes.c_uint8,
}

# Number of bytes per data type
_BYTES = {
    None: 0,
    int: 4,
    float: 4,
    complex: 8,
    bool: 1,
    numpy.bool_: 1,
    numpy.int8: 1,
    numpy.int16: 2,
    numpy.int32: 4,
    numpy.int64: 8,
    numpy.intc: 4,
    numpy.uint8: 1,
    numpy.uint16: 2,
    numpy.uint32: 4,
    numpy.uint64: 8,
    numpy.uintc: 4,
    numpy.float16: 2,
    numpy.float32: 4,
    numpy.float64: 8,
    numpy.complex64: 8,
    numpy.complex128: 16,
    ml_dtypes.bfloat16: 2,
    ml_dtypes.float8_e4m3fn: 1,
    ml_dtypes.float8_e5m2: 1,
}

#: Width of Python's scalar types, per ``compiler.default_data_types``.
_DEFAULT_DATA_TYPES = {
    "python": {int: numpy.int64, float: numpy.float64, complex: numpy.complex128},
    "c": {int: numpy.int32, float: numpy.float32, complex: numpy.complex64},
}


def prepend_to_declarator(prefix: str, declarator: str) -> str:
    """
    Adds a type or an operator in front of a C declarator, which is a name that may already have operators
    (e.g., ``* x``).

    :param prefix: The code to add.
    :param declarator: The declarator, or an empty string to name a type without declaring a variable.
    :return: The code of both parts, with a space between them only if it is necessary.
    """
    separator = " " if declarator and not declarator.startswith(("*", "&", " ")) else ""
    return prefix + separator + declarator


class typeclass:
    """An extension of types that enables their use in DaCe.

    These types are defined for three reasons:
        1. Controlling DaCe types
        2. Enabling declaration syntax: `dace.float32[M,N]`
        3. Enabling extensions such as `dace.struct` and `dace.vector`
    """

    def __init__(self, wrapped_type, typename=None):
        # Convert python basic types
        if isinstance(wrapped_type, str):
            try:
                if wrapped_type == "bool":
                    wrapped_type = numpy.bool_
                elif wrapped_type == "object":
                    wrapped_type = numpy.object_
                else:
                    wrapped_type = getattr(numpy, wrapped_type)
            except AttributeError:
                raise ValueError(f"Unknown type: {wrapped_type}")

        # Only Python's scalar types consult the configuration; every other type paid the lookup.
        if wrapped_type is int or wrapped_type is float or wrapped_type is complex:
            config_data_types = Config.get("compiler", "default_data_types")
            widths = _DEFAULT_DATA_TYPES.get(config_data_types.lower())
            if widths is None:
                raise NameError(f"Unknown configuration for default_data_types: {config_data_types}")
            wrapped_type = widths[wrapped_type]
        elif wrapped_type is builtins.bool:
            # This module rebinds ``bool`` to a typeclass below, so name the builtin explicitly.
            wrapped_type = numpy.bool_
        elif getattr(wrapped_type, "__name__", "") == "bool_" and typename is None:
            typename = "bool"
        elif wrapped_type is type(None):
            wrapped_type = None
        elif isinstance(wrapped_type, type) and issubclass(wrapped_type, Float):
            wrapped_type = float
        elif isinstance(wrapped_type, type) and issubclass(wrapped_type, Integer):
            # Subclasses, not just the class itself: sympy gives the small
            # integers classes of their own (``Integer(1)`` is a ``One``,
            # ``Integer(0)`` a ``Zero``), so an exact-identity test missed
            # exactly the constants a folded expression most often produces.
            wrapped_type = int

        self.type = wrapped_type  # Type in Python
        self.ctype = _CTYPES[wrapped_type]  # Type in C
        self.ctype_unaligned = self.ctype  # Type in C (without alignment)
        self.dtype = self  # For compatibility support with numpy
        self.bytes = _BYTES[wrapped_type]  # Number of bytes for this type
        self.typename = typename

    def __hash__(self):
        return hash((self.type, self.ctype))

    def __deepcopy__(self, memo: dict[int, Any]) -> "typeclass":
        if type(self) is typeclass:  # Basic types do not change
            return self
        result = type(self).__new__(type(self))
        memo[id(self)] = result
        result.__dict__.update({name: copy.deepcopy(value, memo) for name, value in self.__dict__.items()})
        return result

    def to_string(self):
        """A Numpy-like string-representation of the underlying data type."""
        return self.typename or self.type.__name__

    def as_ctypes(self):
        """Returns the ctypes version of the typeclass."""
        return _FFI_CTYPES[self.type]

    def as_numpy_dtype(self):
        return numpy.dtype(self.type)

    def is_complex(self):
        if self.type == numpy.complex64 or self.type == numpy.complex128:
            return True
        return False

    def to_json(self):
        if self.type is None:
            return None
        return self.typename or self.type.__name__

    @staticmethod
    def from_json(json_obj, context=None):
        if json_obj is None:
            return typeclass(None)
        return json_to_typeclass(json_obj, context)

    # Create a new type
    def __call__(self, *args, **kwargs):
        return self.type(*args, **kwargs)

    def __eq__(self, other):
        return other is not None and self.ctype == getattr(other, "ctype", False)

    def __ne__(self, other):
        return other is not None and self.ctype != getattr(other, "ctype", False)

    def __or__(self, other):
        """Enables PEP 604 union type hints, e.g., ``dace.float64 | None``."""
        # NOTE: ``self | other`` would recurse into this method
        return Union[self, other]  # noqa: UP007

    def __ror__(self, other):
        return Union[other, self]  # noqa: UP007

    def __getitem__(self, s):
        """This is syntactic sugar that allows us to define an array type
        with the following syntax: ``dace.uint32[N,M]``

        :return: A ``data.Array`` data descriptor.
        """
        from dace import data

        if isinstance(s, list) or isinstance(s, tuple):
            return data.Array(self, tuple(s))
        return data.Array(self, (s,))

    def __repr__(self):
        return self.ctype

    @property
    def base_type(self):
        return self

    @property
    def veclen(self):
        return 1

    def as_arg(self, name: str) -> str:
        """
        Returns the C declaration of a variable of this type. In C, the name is not always at the end of a declaration
        (e.g., ``double (*name)(int)``), so the C type must not be used as a prefix of a name.

        :param name: The name of the variable, which may have operators in front (e.g., ``* const* name``). An empty
                     string returns the C type.
        :return: The declaration, without an initial value.
        """
        return prepend_to_declarator(self.ctype, name)


def max_value(dtype: typeclass):
    """Get a max value literal for `dtype`."""
    nptype = dtype.as_numpy_dtype()
    if nptype == numpy.bool_:
        return True
    elif numpy.issubdtype(nptype, numpy.integer):
        return numpy.iinfo(nptype).max
    elif numpy.issubdtype(nptype, numpy.floating):
        return numpy.finfo(nptype).max

    raise TypeError(f'Unsupported type "{dtype}" for maximum')


def min_value(dtype: typeclass):
    """Get a min value literal for `dtype`."""
    nptype = dtype.as_numpy_dtype()
    if nptype == numpy.bool_:
        return False
    elif numpy.issubdtype(nptype, numpy.integer):
        return numpy.iinfo(nptype).min
    elif numpy.issubdtype(nptype, numpy.floating):
        return numpy.finfo(nptype).min

    raise TypeError(f'Unsupported type "{dtype}" for minimum')


def reduction_identity(dtype: typeclass, red: ReductionType) -> Any:
    """
    Returns known identity values (which we can safely reset transients to)
    for built-in reduction types.

    :param dtype: Input type.
    :param red: Reduction type.
    :return: Identity value in input type, or None if not found.
    """
    _VALUE_GENERATORS = {
        ReductionType.Custom: lambda x: None,
        ReductionType.Min: max_value,
        ReductionType.Max: min_value,
        ReductionType.Sum: lambda x: x(0),
        ReductionType.Product: lambda x: x(1),
        ReductionType.Logical_And: lambda x: x(True),
        ReductionType.Logical_Or: lambda x: x(False),
        ReductionType.Bitwise_And: lambda x: ~x(0),
        ReductionType.Bitwise_Or: lambda x: x(0),
    }
    if red not in _VALUE_GENERATORS:
        return None
    return _VALUE_GENERATORS[red](dtype)


def result_type_of(lhs, *rhs):
    """
    Returns the largest between two or more types (dace.types.typeclass)
    according to C semantics.
    """
    if len(rhs) == 0:
        rhs = (lhs,)
    elif len(rhs) > 1:
        result = lhs
        for r in rhs:
            result = result_type_of(result, r)
        return result

    rhs = rhs[0]

    # Extract the type if symbolic or data
    from dace.data import Data

    lhs = lhs.dtype if (type(lhs).__name__ == "symbol" or isinstance(lhs, Data)) else lhs
    rhs = rhs.dtype if (type(rhs).__name__ == "symbol" or isinstance(rhs, Data)) else rhs

    if lhs == rhs:
        return lhs  # Types are the same, return either
    if lhs is None or lhs.type is None:
        return rhs  # Use RHS even if it's None
    if rhs is None or rhs.type is None:
        return lhs  # Use LHS

    # Vector types take precedence, largest vector size first
    if isinstance(lhs, vector) and not isinstance(rhs, vector):
        return lhs
    elif not isinstance(lhs, vector) and isinstance(rhs, vector):
        return rhs
    elif isinstance(lhs, vector) and isinstance(rhs, vector):
        if lhs.veclen == rhs.veclen:
            return vector(result_type_of(lhs.vtype, rhs.vtype), lhs.veclen)
        return lhs if lhs.veclen > rhs.veclen else rhs

    # Extract the numpy type so we can call issubdtype on them
    lhs_ = lhs.type if isinstance(lhs, typeclass) else lhs
    rhs_ = rhs.type if isinstance(rhs, typeclass) else rhs
    # Boolean values are converted to the other type
    if numpy.issubdtype(lhs_, numpy.bool_):
        return rhs
    if numpy.issubdtype(rhs_, numpy.bool_):
        return lhs
    # Extract data sizes (seems the type itself doesn't expose this)
    size_lhs = lhs_(0).itemsize
    size_rhs = rhs_(0).itemsize
    # Both are integers
    if numpy.issubdtype(lhs_, numpy.integer) and numpy.issubdtype(rhs_, numpy.integer):
        # If one byte width is larger, use it
        if size_lhs > size_rhs:
            return lhs
        elif size_lhs < size_rhs:
            return rhs
        # Sizes are the same
        if numpy.issubdtype(lhs_, numpy.unsignedinteger):
            # No matter if right is signed or not, we must return unsigned
            return lhs
        else:
            # Left is signed, so either right is unsigned and we return that,
            # or both are signed
            return rhs
    # At least one side is a floating point number
    if numpy.issubdtype(lhs_, numpy.integer):
        return rhs
    if numpy.issubdtype(rhs_, numpy.integer):
        return lhs
    # Both sides are floating point numbers
    # A complex type is not simply a wider float: half its width is the imaginary part, so its real
    # component is only ``itemsize // 2``. Comparing byte widths alone therefore ties complex64 with
    # float64 and lets argument order settle it -- ``result_type_of(complex64, double)`` answered
    # ``double`` and dropped the imaginary part, while the same two the other way round answered
    # ``complex64`` and dropped half the real precision. Where exactly one side is complex, take
    # numpy's rule: the result is complex and wide enough for the other side's precision.
    if numpy.issubdtype(lhs_, numpy.complexfloating) != numpy.issubdtype(rhs_, numpy.complexfloating):
        return typeclass(numpy.promote_types(lhs_, rhs_).type)
    if size_lhs > size_rhs:
        return lhs
    return rhs  # RHS is bigger


class opaque(typeclass):
    """A data type for an opaque object, useful for C bindings/libnodes, i.e., MPI_Request."""

    def __init__(self, typename):
        self.type = typename
        self.ctype = typename
        self.ctype_unaligned = typename
        self.dtype = self

    def to_json(self):
        return {"type": "opaque", "ctype": self.ctype}

    @staticmethod
    def from_json(json_obj, context=None):
        if json_obj["type"] != "opaque":
            raise TypeError("Invalid type for opaque object")

        try:
            typeclass = json_to_typeclass(json_obj["ctype"], context)
            return typeclass()
        except KeyError:
            typeclass = json_obj["ctype"]

        return opaque(typeclass)

    def to_string(self) -> str:
        return self.ctype

    def as_ctypes(self):
        """Returns the ctypes version of the typeclass."""
        return self

    def as_numpy_dtype(self):
        raise NotImplementedError("Not sure how to make a numpy type from an opaque C type.")


class pointer(typeclass):
    """A data type for a pointer to an existing typeclass.

    Example use:
        `dace.pointer(dace.struct(x=dace.float32, y=dace.float32))`."""

    def __init__(self, wrapped_typeclass):
        self._typeclass = wrapped_typeclass
        self.type = wrapped_typeclass.type
        self.bytes = ctypes.sizeof(ctypes.c_void_p)
        self.ctype = self.as_arg("")
        self.ctype_unaligned = self.ctype
        self.dtype = self
        # Not set by typeclass.__init__ (this class doesn't call it), but
        # to_string() unconditionally reads it -- without this, any code
        # path that stringifies a pointer typeclass (e.g. dead-code
        # elimination's connector-removal hint injection) hits a raw
        # AttributeError instead of falling through to to_string()'s
        # documented `self.typename or self.type.__name__` fallback.
        self.typename = None

    def as_arg(self, name: str) -> str:
        # The base type decides where the name is: a pointer to a function pointer is ``double (**name)(int)``
        return self._typeclass.as_arg(prepend_to_declarator("*", name))

    def to_json(self):
        return {"type": "pointer", "dtype": self._typeclass.to_json()}

    @staticmethod
    def from_json(json_obj, context=None):
        if json_obj["type"] != "pointer":
            raise TypeError("Invalid type for pointer")

        if json_obj["dtype"] is None:
            return pointer(typeclass(None))

        return pointer(json_to_typeclass(json_obj["dtype"], context))

    def as_ctypes(self):
        """Returns the ctypes version of the typeclass."""
        if isinstance(self._typeclass, struct):
            return ctypes.POINTER(self._typeclass.as_ctypes())
        if isinstance(self._typeclass, pyobject):
            # A PyObject* out-parameter slot (no FFI equivalent for the
            # object itself)
            return ctypes.POINTER(ctypes.py_object)
        return ctypes.POINTER(_FFI_CTYPES[self.type])

    def as_numpy_dtype(self):
        return numpy.dtype(self.as_ctypes())

    @property
    def base_type(self):
        return self._typeclass


class vector(typeclass):
    """
    A data type for a vector-type of an existing typeclass.

    Example use: `dace.vector(dace.float32, 4)` becomes float4.
    """

    def __init__(self, dtype: typeclass, vector_length: int):
        self.vtype = dtype
        self.type = dtype.type
        self._veclen = vector_length
        self.bytes = dtype.bytes * vector_length
        self.dtype = self

    def to_json(self):
        return {"type": "vector", "dtype": self.vtype.to_json(), "elements": str(self.veclen)}

    @staticmethod
    def from_json(json_obj, context=None):
        from dace.symbolic import pystr_to_symbolic

        return vector(json_to_typeclass(json_obj["dtype"], context), pystr_to_symbolic(json_obj["elements"]))

    @property
    def ctype(self):
        return f"dace::vec<{self.vtype.ctype}, {self.veclen}>"

    @property
    def ctype_unaligned(self):
        return self.ctype

    def to_string(self) -> str:
        return f"vector({self.vtype.to_string()}, {self.veclen})"

    def as_ctypes(self):
        """Returns the ctypes version of the typeclass."""
        return _FFI_CTYPES[self.type] * self.veclen

    def as_numpy_dtype(self):
        return numpy.dtype(self.as_ctypes())

    @property
    def base_type(self):
        return self.vtype

    @property
    def veclen(self):
        return self._veclen

    @veclen.setter
    def veclen(self, val):
        self._veclen = val


class stringtype(pointer):
    """
    A specialization of the string data type to improve
    Python/generated code marshalling.
    Used internally when `str` types are given
    """

    def __init__(self):
        super().__init__(int8)

    def __call__(self, *args, **kwargs):
        return str(*args, **kwargs)

    def to_json(self):
        return {"type": "string"}

    @staticmethod
    def from_json(json_obj, context=None):
        return stringtype()


class struct(typeclass):
    """A data type for a struct of existing typeclasses.

    Example use: `dace.struct(a=dace.int32, b=dace.float64)`.
    """

    STRUCT_CTYPES: dict[str, ctypes.Structure] = {}

    def __init__(self, name, **fields_and_types):
        # self._data = fields_and_types
        self.type = ctypes.Structure
        self.name = name
        # TODO: Assuming no alignment! Get from ctypes
        # self.bytes = sum(t.bytes for t in fields_and_types.values())
        self.ctype = name
        self.ctype_unaligned = name
        self.dtype = self
        self._parse_field_and_types(**fields_and_types)

    @classmethod
    def __class_getitem__(cls, args):
        if not isinstance(args, tuple) or len(args) != 2:
            raise ValueError("struct type must be subscripted with (name, {field: type, ...})")
        name, fields_and_types = args
        if not isinstance(fields_and_types, dict):
            raise ValueError("struct type must be subscripted with (name, {field: type, ...})")
        return struct(name, **fields_and_types)

    @property
    def fields(self):
        return self._data

    def to_json(self):
        return {
            "type": "struct",
            "name": self.name,
            "data": [(k, v.to_json()) for k, v in self._data.items()],
            "length": [(k, v) for k, v in self._length.items()],
            "bytes": self.bytes,
        }

    @staticmethod
    def from_json(json_obj, context=None):
        if json_obj["type"] != "struct":
            raise TypeError("Invalid type for struct")

        ret = struct(json_obj["name"])
        ret._data = {k: json_to_typeclass(v, context) for k, v in json_obj["data"]}
        ret._length = dict(json_obj["length"])
        ret.bytes = json_obj["bytes"]

        return ret

    def _parse_field_and_types(self, **fields_and_types):
        # from dace.symbolic import pystr_to_symbolic
        self._data = OrderedDict()
        self._length = OrderedDict()
        self.bytes = 0
        for k, v in fields_and_types.items():
            if isinstance(v, tuple):
                t, l = v
                if not isinstance(t, pointer):
                    raise TypeError("Only pointer types may have a length.")
                # TODO: Do we need the free symbols of the length in the struct?
                # NOTE: It is needed for the old use of dtype.struct. Are we deprecating that?
                # sym_tokens = pystr_to_symbolic(l).free_symbols
                # for sym in sym_tokens:
                #     if str(sym) not in fields_and_types.keys():
                #         raise ValueError(f"Symbol {sym} in {k}'s length {l} is not a field of struct {self.name}")
                self._data[k] = t
                self._length[k] = l
                self.bytes += t.bytes
            else:
                if isinstance(v, pointer):
                    raise TypeError("Pointer types must have a length.")
                self._data[k] = v
                self.bytes += v.bytes

    def to_string(self) -> str:
        return self.name

    def as_ctypes(self):
        """Returns the ctypes version of the typeclass."""
        self_as_json = json.dumps(self.to_json(), sort_keys=True, separators=(",", ":"))
        if self_as_json in struct.STRUCT_CTYPES:
            return struct.STRUCT_CTYPES[self_as_json]
        # Populate the ctype fields for the struct class.
        fields = []
        for k, v in self._data.items():
            if isinstance(v, pointer):
                if isinstance(v._typeclass, struct):
                    fields.append((k, ctypes.POINTER(v._typeclass.as_ctypes())))
                else:
                    fields.append((k, ctypes.c_void_p))
            elif isinstance(v, struct):
                fields.append((k, v.as_ctypes()))
            else:
                fields.append((k, _FFI_CTYPES[v.type]))
        # Create new struct class.
        struct_class = type(self.name or "NewStructClass", (ctypes.Structure,), {"_fields_": fields})
        # NOTE: Each call to `type` returns a different class, so we need to cache it to ensure uniqueness.
        struct.STRUCT_CTYPES[self_as_json] = struct_class

        if hasattr(self, "__descriptor__"):
            struct_class.__descriptor__ = self.__descriptor__

        return struct_class

    def as_numpy_dtype(self):
        return numpy.dtype(self.as_ctypes())

    def emit_definition(self):
        return """struct {name} {{
{typ}
}};""".format(
            name=self.name,
            typ="\n".join([f"    {t.as_arg(tname)};" for tname, t in self._data.items()]),
        )


class pyobject(opaque):
    """
    A generic data type for Python objects in un-annotated callbacks.
    It cannot be used inside a DaCe program, but can be passed back to other Python callbacks.
    Use with caution, and ensure the value is not removed by the garbage collector or the program will crash.
    """

    def __init__(self):
        super().__init__("pyobject")
        self.bytes = ctypes.sizeof(ctypes.c_void_p)
        self.type = numpy.object_

    def as_ctypes(self):
        return ctypes.py_object

    def as_numpy_dtype(self):
        return numpy.dtype(numpy.object_)

    def to_python(self, obj_id: int):
        return ctypes.cast(obj_id, ctypes.py_object).value


class compiletime:
    """
    Data descriptor type hint signalling that argument evaluation is
    deferred to call time.

    Example usage::

        @dace.program
        def example(A: dace.float64[20], constant: dace.compiletime):
            if constant == 0:
                return A + 1
            else:
                return A + 2


    In the above code, ``constant`` will be replaced with its value at call time
    during parsing.

    As the type hint of an attribute (``self.config: dace.compiletime = config``), it states that the attribute, and
    everything that is reached through it, does not change while a program runs.
    """

    @staticmethod
    def __descriptor__():
        raise ValueError("All compile-time arguments must be provided in order to compile the SDFG ahead-of-time.")


####### Utility function ##############
def ptrtonumpy(ptr, inner_ctype, shape):
    import ctypes

    return numpy.ctypeslib.as_array(ctypes.cast(ctypes.c_void_p(ptr), ctypes.POINTER(inner_ctype)), shape)


def ptrtocupy(ptr, inner_ctype, shape):
    import cupy as cp

    umem = cp.cuda.UnownedMemory(ptr, 0, None)
    return cp.ndarray(shape=shape, dtype=inner_ctype, memptr=cp.cuda.MemoryPointer(umem, 0))


class ArrayHandle:
    """
    Python's reference to an array that a program allocated. Every view of the array refers to the handle, and so does the
    program until it is done with the array. The memory is freed when nothing refers to the handle anymore.
    """

    __slots__ = ("__weakref__", "_free", "address", "alignment")

    def __init__(self, address: int, alignment: int, free: Callable[[int, int], None]) -> None:
        """
        :param address: The address of the array.
        :param alignment: The alignment that the program requested.
        :param free: The function that frees the memory. It must be usable after the program was deleted.
        """
        self.address, self.alignment, self._free = address, alignment, free

    def __del__(self) -> None:
        self._free(self.address, self.alignment)


class ArgumentObjects(dict):
    """
    Maps pointers in the arguments of a program to the original Python objects and their descriptors, and creates the arrays
    that callbacks receive. An array keeps its memory alive, which belongs to an argument or to the program.
    """

    def __init__(self) -> None:
        super().__init__()
        #: Finds the array of the program that contains an address (see ``CompiledSDFG``)
        self.find_allocation: Callable[[int], tuple[int, int] | None] | None = None
        #: Creates a function that frees an array of the program, given its address and alignment
        self.create_deleter: Callable[[], Callable[[int, int], None]] | None = None
        #: The handles that the program itself refers to, and the existing views of each
        self._shared: dict[int, tuple[ArrayHandle, dict[tuple, numpy.ndarray]]] = {}
        self._lock = threading.RLock()  # Several threads can call callbacks, but an array must only have one handle

    def view(self, descriptor: "data.Data", address: int, symbols: dict[str, Any] | None) -> numpy.ndarray:
        """
        Returns an array that shares the memory at an address. Later callbacks receive the same object.

        :param descriptor: The descriptor of the array.
        :param address: The address of the array.
        :param symbols: The values of the symbols in the descriptor.
        """
        from dace import data

        allocation = self.find_allocation(address) if self.find_allocation is not None else None
        if allocation is None:
            return data.make_reference_from_descriptor(descriptor, address, symbols, self._argument_at(address))
        begin, alignment = allocation
        with self._lock:
            if begin not in self._shared:
                self._shared[begin] = ArrayHandle(begin, alignment, self.create_deleter()), {}
            handle, views = self._shared[begin]
            result = data.make_reference_from_descriptor(descriptor, address, symbols, handle)
            return views.setdefault((address, result.dtype, result.shape, result.strides), result)

    def release(self, begin: int) -> None:
        """Drops the reference of the program to one of its arrays."""
        with self._lock:
            del self._shared[begin]

    def _argument_at(self, address: int) -> numpy.ndarray | None:
        """Returns the argument that contains an address, if it is an array."""
        for array, _ in list(self.values()):  # A copy, as callbacks can run in several threads
            if not isinstance(array, numpy.ndarray) or not array.size:
                continue
            extents = [(size - 1) * stride for size, stride in zip(array.shape, array.strides)]
            offset = address - array.ctypes.data
            if sum(min(0, e) for e in extents) <= offset < sum(max(0, e) for e in extents) + array.itemsize:
                return array
        return None


class _PyObjectOutParameter:
    """
    A length-1 assignable view over a ``PyObject*`` callback out-parameter
    slot. The trampoline's write-back (``v[:] = r``) stores the returned
    object's pointer into the slot; the caller's ``refs`` keepalive list owns
    the object's lifetime.
    """

    def __init__(self, slot):
        self._slot = ctypes.cast(slot, ctypes.POINTER(ctypes.py_object))

    def __setitem__(self, _, value):
        self._slot[0] = value


def _result_error(value: object, dtype: object, hint: tuple[str, str] | None = None) -> TypeError:
    if hint is not None:
        return TypeError(
            f'The Python function "{hint[0]}" has the return type hint "{hint[1]}", but returned a value of type '
            f"{type(value).__name__}: {value!r}. The program was compiled for the type in the hint. Change the hint, or "
            "remove it to use the result as a Python object."
        )
    return TypeError(
        f"A Python callback returned {value!r} ({type(value).__name__}), but the program declares the type of the result "
        f"as {dtype}. Change the type annotation of the variable, or the return type hint of the function."
    )


def _checked_result(
    value: object, dtype: typeclass, hint: tuple[str, str] | None = None
) -> bool | int | float | complex:
    """
    Converts the result of a callback to a declared type. Numbers of other types are only converted if this keeps their
    value, except that floating-point numbers can lose precision.

    :param value: The result.
    :param dtype: The declared type, one of ``_CHECKED_RESULT_TYPES``.
    :param hint: The function and its return type hint, if the hint is not a DaCe type. In this case, arrays with one
                 element are not numbers.
    :return: A value that ``ctypes`` can convert without loss.
    :raises TypeError: If the value does not fit.
    """
    result = value
    if hint is None and isinstance(value, numpy.ndarray) and value.size == 1:
        value = value.item()
    if issubclass(dtype.type, numpy.floating):
        if hasattr(type(value), "__float__") or hasattr(type(value), "__index__"):
            if not isinstance(value, (numpy.complexfloating, numpy.ndarray)):
                is_integer = isinstance(value, builtins.int)
                if not is_integer or (abs(value) < 2**1023 and int(float(value)) == value):
                    return float(value)
    elif issubclass(dtype.type, numpy.complexfloating):
        if isinstance(value, numbers.Number):  # NumPy registers its types as well
            return complex(value)
    elif isinstance(value, numpy.bool_) or (hasattr(type(value), "__index__") and not isinstance(value, numpy.ndarray)):
        number = int(value)
        if dtype == bool_:
            if number in (0, 1):
                return builtins.bool(number)
        elif numpy.iinfo(dtype.type).min <= number <= numpy.iinfo(dtype.type).max:
            return number
    raise _result_error(result, dtype, hint)


def _checked_elements(value: object, target: numpy.ndarray) -> object:
    """
    Checks that the elements of an array that a callback returned keep their value in an array of the declared type, except
    that floating-point numbers can lose precision.

    :param value: The array, or anything that NumPy can convert to one.
    :param target: The array that will contain the result.
    :return: The value to assign to the elements of the target.
    :raises TypeError: If an element does not fit.
    """
    if target.dtype.kind not in "biufc":
        return value
    array = numpy.asarray(value)
    if numpy.can_cast(array.dtype, target.dtype, casting="safe"):
        return array
    if target.dtype.kind in "fc" and numpy.can_cast(array.dtype, target.dtype, casting="same_kind"):
        return array
    if array.dtype.kind in "biufc":
        with numpy.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")  # A complex number can lose its imaginary part
            converted = array.astype(target.dtype)
        if numpy.array_equal(converted, array):
            return converted
    raise _result_error(value, target.dtype)


class callback(typeclass):
    """
    Looks like ``dace.callback([None, <some_native_type>], *types)``
    """

    #: A function with a documentation that starts with this text defines the function and type hint of each result, as a
    #: list of tuples or None
    RESULT_HINTS = "Type hints of the results: "

    def __init__(
        self,
        return_types,
        *variadic_args,
        size_symbols: Sequence[str] = (),
        deferred: bool = False,
        repeats_numbers: bool = False,
    ):
        """
        :param return_types: The type(s) that the callback returns.
        :param variadic_args: The types of the arguments.
        :param size_symbols: Names of the symbols that the last arguments contain. They are not passed on to the Python
                             function, but define the sizes of its array arguments. Not necessary for symbols that are
                             arguments of the program.
        :param deferred: If True, a call only records the function and its arguments, which must be scalars, and
                         ``CompiledSDFG`` calls the function after the program returns. The program only records the
                         first call. The function raises an exception, and is not an argument of the generated code,
                         which does not need Python to raise exceptions this way.
        :param repeats_numbers: If True, a number can be the result for an array, and becomes the value of all elements
                                (``A[:] = f()``). Otherwise, the result must have the size of the array.
        """
        from dace import data

        self.size_symbols = list(size_symbols)
        self.deferred = deferred
        self.repeats_numbers = repeats_numbers
        if return_types is None:
            return_types = []
        elif not isinstance(return_types, (list, tuple, set)):
            return_types = [return_types]
        self.dtype = self
        self.return_types = return_types
        self.input_types = []
        for arg in variadic_args:
            if isinstance(arg, typeclass):
                pass
            elif isinstance(arg, data.Data):
                pass
            elif isinstance(arg, str):
                arg = json_to_typeclass(arg, {"version": __version__})
            else:
                raise TypeError(f"Cannot resolve type from: {arg}")
            self.input_types.append(arg)
        self.bytes = int64.bytes
        self.type = self

    def to_string(self) -> str:
        return "callback"

    @property
    def ctype(self) -> str:
        return self.as_arg("")

    @property
    def ctype_unaligned(self) -> str:
        return self.ctype

    def as_ctypes(self):
        """Returns the ctypes version of the typeclass."""
        from dace import data

        return_ctype = self.cfunc_return_type().as_ctypes() if len(self.return_types) > 0 else None
        input_ctypes = []

        for some_arg in self.input_types:
            if isinstance(some_arg, data.Array):
                input_ctypes.append(ctypes.c_void_p)
            else:
                input_ctypes.append(some_arg.dtype.as_ctypes() if some_arg is not None else None)

        if not self.is_scalar_function():
            for some_arg in self.return_types:
                if isinstance(some_arg, data.Array):
                    input_ctypes.append(ctypes.c_void_p)
                else:
                    input_ctypes.append(pointer(some_arg.dtype).as_ctypes() if some_arg is not None else None)

        if input_ctypes == [None]:
            input_ctypes = []
        cf_object = ctypes.CFUNCTYPE(return_ctype, *input_ctypes)
        return cf_object

    def is_scalar_function(self) -> bool:
        """
        Returns True if the callback is a function that returns a scalar
        value (or nothing). Scalar functions are the only ones that can be
        used within a `dace.tasklet` explicitly. Functions that ``ctypes``
        creates cannot return complex numbers.
        """
        from dace import data

        if len(self.return_types) == 0 or self.return_types == [None]:
            return True
        if len(self.return_types) == 1 and self.return_types[0].dtype.is_complex():
            return False
        return len(self.return_types) == 1 and isinstance(self.return_types[0], (typeclass, data.Scalar))

    def cfunc_return_type(self) -> typeclass:
        """
        Returns the typeclass of the return value of the function call.
        """
        if len(self.return_types) == 0 or self.return_types == [None]:
            return typeclass(None)
        if not self.is_scalar_function():
            return typeclass(None)

        return self.return_types[0].dtype

    def as_numpy_dtype(self):
        return numpy.dtype(self.as_ctypes())

    def as_arg(self, name: str) -> str:
        from dace import data

        input_type_cstring = []

        for arg in self.input_types:
            if arg is None:
                continue
            if isinstance(arg, data.Array):
                # const hack needed to prevent error in casting const int* to int*
                input_type_cstring.append(arg.dtype.ctype + " const *")
            else:
                input_type_cstring.append(arg.ctype)

        if not self.is_scalar_function():
            for arg in self.return_types:
                if arg is None:
                    continue
                if isinstance(arg, data.Array):
                    # const hack needed to prevent error in casting const int* to int*
                    input_type_cstring.append(arg.dtype.ctype + " const *")
                else:
                    input_type_cstring.append(pointer(arg.dtype).ctype)

        retval = self.cfunc_return_type()
        return f"{retval} (*{name})({', '.join(input_type_cstring)})"

    def get_trampoline(self, pyfunc, other_arguments, refs, argument_to_pyobject, errors=None):
        """
        Wraps a Python function so that it can be called from generated code.

        :param pyfunc: The function to call.
        :param other_arguments: The values of the arguments and symbols of the calling program.
        :param refs: An optional list that keeps returned objects alive.
        :param argument_to_pyobject: An optional mapping from pointers to the original objects of the program arguments.
                                     If it is an :class:`ArgumentObjects` mapping, the arrays that the function receives
                                     keep their memory alive.
        :param errors: An optional list that receives an exception raised by the function. Exceptions cannot pass
                       through generated code, so that the caller has to raise it after the program returns. As long
                       as the list is not empty, the function is not called and default values are returned instead.
        :return: A function that takes and returns ``ctypes`` values.
        """
        from functools import partial

        from dace import data

        def _string_converter(a: str, *args):
            tmp = ctypes.cast(a, ctypes.c_char_p).value.decode("utf-8")
            if tmp.startswith(chr(0xFFFF)):
                return bytes(tmp[1:], "utf-8")
            return tmp

        def _pyobject_converter(arg: data.Data, a: int, *args):
            try:
                if argument_to_pyobject is not None and a in argument_to_pyobject:
                    # Avoid views of the same object from using the original one
                    if arg.is_equivalent(argument_to_pyobject[a][1]):
                        return argument_to_pyobject[a][0]
            except TypeError:  # Unhashable type
                pass
            symbols = args[0] if args else None
            if isinstance(argument_to_pyobject, ArgumentObjects) and isinstance(a, builtins.int):
                return argument_to_pyobject.view(arg, a, symbols)
            return data.make_reference_from_descriptor(arg, a, symbols)

        def _object_array_converter(arg: data.Data, a: int, *args):
            """
            NumPy releases the previous elements of an array of objects that it assigns. The array of the program is
            uninitialized memory in the beginning, so that this must not happen.
            """
            pointers = copy.copy(arg)
            pointers.dtype = uint64
            symbols = args[0] if args else None
            data.make_reference_from_descriptor(pointers, a, symbols)[...] = 0
            return data.make_reference_from_descriptor(arg, a, symbols)

        def _identity(a, *args):
            return a

        def _pointer_converter(a, *args):
            return ctypes.cast(a, ctypes.c_void_p).value

        inp_converters = []
        for arg in self.input_types:
            if isinstance(arg, data.Array):
                inp_converters.append(partial(_pyobject_converter, arg))
            elif isinstance(arg, data.Scalar) and arg.dtype == string:
                inp_converters.append(_string_converter)
            elif isinstance(arg, data.Scalar) and isinstance(arg.dtype, pointer):
                inp_converters.append(_pointer_converter)
            elif isinstance(arg, data.Scalar) and issubclass(arg.dtype.as_ctypes(), _ComplexStructure):
                inp_converters.append(lambda a, *args, dtype=arg.dtype: dtype.type(complex(a)))
            else:
                inp_converters.append(_identity)

        returns_value = self.is_scalar_function()
        ret_converters = []
        for arg in self.return_types:
            if isinstance(arg, data.Array) and isinstance(arg.dtype, pyobject):
                ret_converters.append(partial(_object_array_converter, arg))
            elif isinstance(arg, data.Array):
                ret_converters.append(partial(_pyobject_converter, arg))
            elif isinstance(arg, data.Scalar) and arg.dtype == string:
                ret_converters.append(lambda a, *args: ctypes.cast(a, ctypes.c_char_p).value.decode("utf-8"))
            elif isinstance(arg, data.Scalar) and isinstance(arg.dtype, pointer):
                ret_converters.append(_pointer_converter)
            elif returns_value:
                ret_converters.append(_identity)
            elif isinstance(arg, data.Scalar) and isinstance(arg.dtype, pyobject):
                # The object is written back through a PyObject* out-parameter slot
                ret_converters.append(lambda a, *args: _PyObjectOutParameter(a))
            else:
                ret_converters.append(partial(_pyobject_converter, arg))

        first_output = len(self.input_types)
        first_size = first_output - len(self.size_symbols)
        converts_value = returns_value and ret_converters and ret_converters[0] is not _identity
        returns_object = returns_value and ret_converters and isinstance(self.cfunc_return_type(), pyobject)
        returned_type = self.cfunc_return_type() if returns_value else None
        hints: list[tuple[str, str] | None] = [None] * len(self.return_types)
        documentation = getattr(pyfunc, "__doc__", None)
        if isinstance(documentation, str) and documentation.startswith(self.RESULT_HINTS):
            hints = ast.literal_eval(documentation.removeprefix(self.RESULT_HINTS))

        def trampoline(*arguments):
            symbols = {**other_arguments, **dict(zip(self.size_symbols, arguments[first_size:first_output]))}
            inputs = [convert(a, symbols) for convert, a in zip(inp_converters, arguments[:first_size])]
            if returns_value:
                result = pyfunc(*inputs)
                if refs is not None and (converts_value or returns_object):
                    refs.append(result)  # Keep reference so that garbage collection does not free object
                if returned_type in _CHECKED_RESULT_TYPES:
                    return _checked_result(result, returned_type, hints[0])
                return ret_converters[0](result, symbols) if converts_value else result

            outputs = [convert(a, symbols) for convert, a in zip(ret_converters, arguments[first_output:])]
            result = pyfunc(*inputs)
            values = [result] if len(outputs) == 1 else result
            for output, value, arg, hint in zip(outputs, values, self.return_types, hints):
                if isinstance(arg, data.Scalar) and (arg.dtype in _CHECKED_RESULT_TYPES or arg.dtype.is_complex()):
                    value = _checked_result(value, arg.dtype, hint)
                is_repeated = self.repeats_numbers and numpy.ndim(value) == 0
                if isinstance(output, numpy.ndarray) and output.size != numpy.size(value) and not is_repeated:
                    # NumPy would repeat values if the shape permits it
                    raise ValueError(
                        f"A Python callback returned a value of shape {numpy.shape(value)}, but the program stores it "
                        f"in an array of shape {output.shape}. Assign the result to a new variable instead."
                    )
                output[:] = _checked_elements(value, output) if isinstance(output, numpy.ndarray) else value
                if refs is not None and not (isinstance(output, numpy.ndarray) and output.dtype.kind in "biufc"):
                    refs.append(value)  # The program has a copy of numbers, but only a pointer to objects

        if errors is None:
            return trampoline

        return_ctype = self.cfunc_return_type().as_ctypes() if returns_value and self.return_types else None
        if return_ctype is None or return_ctype is ctypes.py_object:
            default = None
        else:
            default = return_ctype().value

        def guarded_trampoline(*arguments):
            if not errors:
                try:
                    return trampoline(*arguments)
                except BaseException as error:  # Includes KeyboardInterrupt, which would be lost as well
                    errors.append(error)
            if not returns_value:
                for argument, arg in zip(arguments[first_output:], self.return_types):
                    if isinstance(arg.dtype, pyobject):
                        _PyObjectOutParameter(argument)[:] = None  # Later uses need a valid object
            return default

        return guarded_trampoline

    def __hash__(self):
        return hash((*self.return_types, *self.input_types, *self.size_symbols, self.deferred, self.repeats_numbers))

    def to_json(self):
        result = {
            "type": "callback",
            "arguments": [i.to_json() for i in self.input_types],
            "returntypes": [r.to_json() for r in self.return_types or []],
        }
        if self.size_symbols:
            result["size_symbols"] = self.size_symbols
        if self.deferred:
            result["deferred"] = True
        if self.repeats_numbers:
            result["repeats_numbers"] = True
        return result

    @staticmethod
    def from_json(json_obj, context=None):
        if json_obj["type"] != "callback":
            raise TypeError("Invalid type for callback")

        rettypes = json_obj["returntypes"]

        import dace.serialize  # Avoid import loop

        return callback(
            [json_to_typeclass(rettype, context) if rettype else None for rettype in rettypes],
            *(dace.serialize.from_json(arg, context) for arg in json_obj["arguments"]),
            size_symbols=json_obj.get("size_symbols", ()),
            deferred=json_obj.get("deferred", False),
            repeats_numbers=json_obj.get("repeats_numbers", False),
        )

    def __str__(self):
        return "dace.callback"

    def __repr__(self):
        return "dace.callback"

    def __eq__(self, other):
        if not isinstance(other, callback):
            return False
        return (
            self.input_types == other.input_types
            and self.return_types == other.return_types
            and self.size_symbols == other.size_symbols
            and self.deferred == other.deferred
            and self.repeats_numbers == other.repeats_numbers
        )

    def __ne__(self, other):
        return not self.__eq__(other)


# Helper function to determine whether a global variable is a constant
_CONSTANT_TYPES = [
    type(None),
    int,
    float,
    complex,
    str,
    bool,
    slice,
    numpy.bool_,
    numpy.intc,
    numpy.intp,
    numpy.int8,
    numpy.int16,
    numpy.int32,
    numpy.int64,
    numpy.uint8,
    numpy.uint16,
    numpy.uint32,
    numpy.uint64,
    numpy.float16,
    numpy.float32,
    numpy.float64,
    numpy.complex64,
    numpy.complex128,
    typeclass,  # , type
]


def isconstant(var):
    """Returns True if a variable is designated a constant (i.e., that can be
    directly generated in code).
    """
    return type(var) in _CONSTANT_TYPES


if TYPE_CHECKING:
    # Type stubs for type checkers
    import numpy.typing as npt
    from typing_extensions import Self

    # fmt: off
    # Type stub base: NDArray that accepts symbolic shape subscripts like [M, N].
    class _DaCeArray(npt.NDArray):
        def __class_getitem__(cls, item: object) -> type[Self]: ...

    # DaCe scalar types: when subscripted, behave as typed NDArrays
    class bool_(_DaCeArray, npt.NDArray[numpy.bool_]): ...
    class int8(_DaCeArray, npt.NDArray[numpy.int8]): ...
    class int16(_DaCeArray, npt.NDArray[numpy.int16]): ...
    class int32(_DaCeArray, npt.NDArray[numpy.int32]): ...
    class int64(_DaCeArray, npt.NDArray[numpy.int64]): ...
    class uintp(_DaCeArray, npt.NDArray[numpy.uintp]): ...
    class uint8(_DaCeArray, npt.NDArray[numpy.uint8]): ...
    class uint16(_DaCeArray, npt.NDArray[numpy.uint16]): ...
    class uint32(_DaCeArray, npt.NDArray[numpy.uint32]): ...
    class uint64(_DaCeArray, npt.NDArray[numpy.uint64]): ...
    class float16(_DaCeArray, npt.NDArray[numpy.float16]): ...
    class bfloat16(_DaCeArray, npt.NDArray): ...
    class float8_e4m3fn(_DaCeArray, npt.NDArray): ...
    class float8_e5m2(_DaCeArray, npt.NDArray): ...
    class float32(_DaCeArray, npt.NDArray[numpy.float32]): ...
    class float64(_DaCeArray, npt.NDArray[numpy.float64]): ...
    class complex64(_DaCeArray, npt.NDArray[numpy.complex64]): ...
    class complex128(_DaCeArray, npt.NDArray[numpy.complex128]): ...
    class string(_DaCeArray, npt.NDArray[numpy.str_]): ...
    class vector(_DaCeArray, npt.NDArray[numpy.void]): ...
    class MPI_Request(_DaCeArray, npt.NDArray[numpy.void]): ...
    class gpuStream_t(_DaCeArray, npt.NDArray[numpy.void]): ...
    # fmt: on
else:
    # Runtime definitions
    bool_ = typeclass(numpy.bool_, "bool")
    int8 = typeclass(numpy.int8)
    int16 = typeclass(numpy.int16)
    int32 = typeclass(numpy.int32)
    int64 = typeclass(numpy.int64)
    uintp = typeclass(numpy.uintp)
    uint8 = typeclass(numpy.uint8)
    uint16 = typeclass(numpy.uint16)
    uint32 = typeclass(numpy.uint32)
    uint64 = typeclass(numpy.uint64)
    float16 = typeclass(numpy.float16)
    # Low-precision types backed by ml_dtypes scalars (numpy-registered), named
    # verbatim as ml_dtypes names them. E4M3 is the finite ``fn`` variant
    # (max +-448, no inf) -- the hardware E4M3 of NVIDIA __nv_fp8_e4m3 / AMD /
    # OCP training. Backed by dace::bfloat16 / dace::float8_e4m3fn / dace::float8_e5m2 in
    # runtime/include/dace/types.h -- bit-identical to the CUDA/HIP native types.
    bfloat16 = typeclass(ml_dtypes.bfloat16)
    float8_e4m3fn = typeclass(ml_dtypes.float8_e4m3fn)
    float8_e5m2 = typeclass(ml_dtypes.float8_e5m2)
    float32 = typeclass(numpy.float32)
    float64 = typeclass(numpy.float64)
    complex64 = typeclass(numpy.complex64)
    complex128 = typeclass(numpy.complex128)
    string = stringtype()
    MPI_Request = opaque("MPI_Request")
    gpuStream_t = opaque("gpuStream_t")

_bool = bool


def dtype_to_typeclass(dtype=None):
    DTYPE_TO_TYPECLASS = {
        _bool: typeclass(_bool),
        int: typeclass(int),
        float: typeclass(float),
        complex: typeclass(complex),
        numpy.bool_: bool_,
        numpy.int8: int8,
        numpy.int16: int16,
        numpy.int32: int32,
        numpy.int64: int64,
        numpy.intc: int32,
        numpy.uint8: uint8,
        numpy.uint16: uint16,
        numpy.uint32: uint32,
        numpy.uint64: uint64,
        numpy.uintc: uint32,
        numpy.float16: float16,
        ml_dtypes.bfloat16: bfloat16,
        ml_dtypes.float8_e4m3fn: float8_e4m3fn,
        ml_dtypes.float8_e5m2: float8_e5m2,
        numpy.float32: float32,
        numpy.float64: float64,
        numpy.complex64: complex64,
        numpy.complex128: complex128,
        # FIXME
        numpy.longlong: int64,
        numpy.ulonglong: uint64,
    }
    if dtype is None:
        return DTYPE_TO_TYPECLASS
    return DTYPE_TO_TYPECLASS[dtype]


FLOAT_TYPES = {float64, float32, float16, bfloat16, float8_e4m3fn, float8_e5m2}

INT_TYPES = {int8, int16, int32, int64, uintp, uint8, uint16, uint32, uint64}

# Since this overrides the builtin bool, this should be after the
# DTYPE_TO_TYPECLASS dictionary
bool = bool_

#: Declared types of callback results that are checked before the program receives the value
_CHECKED_RESULT_TYPES = (bool_, int8, int16, int32, int64, uint8, uint16, uint32, uint64, float32, float64)

TYPECLASS_TO_STRING = {
    bool: "dace::bool_",
    bool_: "dace::bool_",
    uint8: "dace::uint8",
    uint16: "dace::uint16",
    uint32: "dace::uint32",
    uint64: "dace::uint64",
    int8: "dace::int8",
    int16: "dace::int16",
    int32: "dace::int32",
    int64: "dace::int64",
    float16: "dace::float16",
    bfloat16: "dace::bfloat16",
    float8_e4m3fn: "dace::float8_e4m3fn",
    float8_e5m2: "dace::float8_e5m2",
    float32: "dace::float32",
    float64: "dace::float64",
    complex64: "dace::complex64",
    complex128: "dace::complex128",
}

TYPECLASS_TO_LITERAL_SUFFIX = {
    int8: "i8",
    int16: "i16",
    int32: "i32",
    int64: "i64",
    uint8: "u8",
    uint16: "u16",
    uint32: "u32",
    uint64: "u64",
    float16: "f16",
    bfloat16: "bf16",
    float8_e4m3fn: "e4m3fn",
    float8_e5m2: "e5m2",
    float32: "f32",
    float64: "f64",
}

LITERAL_SUFFIX_TO_TYPECLASS = {v: k for k, v in TYPECLASS_TO_LITERAL_SUFFIX.items()}

# Inverse of _CTYPES for numeric types, to parse C++ cast fallbacks.
CTYPE_TO_TYPECLASS = {
    ctype: dtype_to_typeclass(nptype)
    for nptype, ctype in _CTYPES.items()
    if nptype is not None and (numpy.issubdtype(nptype, numpy.integer) or numpy.issubdtype(nptype, numpy.floating))
}

TYPECLASS_TO_CPP_LITERAL_SUFFIX = {
    float32: "f",
    uint32: "U",
    int64: "LL",
    uint64: "ULL",
}

TYPECLASS_STRINGS = [
    "int",
    "float",
    "complex",
    "bool",
    "bool_",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "bfloat16",
    "float8_e4m3fn",
    "float8_e5m2",
    "float32",
    "float64",
    "complex64",
    "complex128",
]

INTEGER_TYPES = [bool, bool_, int8, int16, int32, int64, uint8, uint16, uint32, uint64]


def typeclass_to_literal_suffix(dtype):
    return TYPECLASS_TO_LITERAL_SUFFIX[dtype]


def literal_suffix_to_typeclass(suffix):
    return LITERAL_SUFFIX_TO_TYPECLASS[suffix]


def cpp_typed_literal(value, dtype):
    """Format a typed constant as a native C++ literal when possible.

    :param value: Constant value to emit.
    :param dtype: DaCe typeclass of the constant.
    :return: C++ literal string such as ``'1ULL'`` or ``'1.5f'``, or
             ``None`` if the dtype should be emitted via an explicit cast.
    """
    suffix = TYPECLASS_TO_CPP_LITERAL_SUFFIX.get(dtype, "")
    if not suffix:
        return None
    if dtype == float32:
        return f"{float(value)}{suffix}"
    return f"{int(value)}{suffix}"


#######################################################
# Allowed types

# Lists allowed modules and maps them to C++ namespaces for code generation
_ALLOWED_MODULES = {
    "builtins": "",
    "dace": "dace::",
    "math": "dace::math::",
    "cmath": "dace::cmath::",
}


def ismodule(var):
    """Returns True if a given object is a module."""
    return inspect.ismodule(var)


def ismoduleallowed(var):
    """Helper function to determine the source module of an object, and
    whether it is allowed in DaCe programs."""
    mod = inspect.getmodule(var)
    try:
        for m in _ALLOWED_MODULES:
            if mod.__name__ == m or mod.__name__.startswith(m + "."):
                return True
    except AttributeError:
        return False
    return False


def ismodule_and_allowed(var):
    """Returns True if a given object is a module and is one of the allowed
    modules in DaCe programs."""
    if inspect.ismodule(var):
        if var.__name__ in _ALLOWED_MODULES:
            return True
    return False


def isallowed(var, allow_recursive=False):
    """Returns True if a given object is allowed in a DaCe program.

    :param allow_recursive: whether to allow dicts or lists containing constants.
    """
    from dace.symbolic import issymbolic

    if allow_recursive:
        if isinstance(var, (list, tuple)):
            return all(isallowed(v, allow_recursive=False) for v in var)

    return isconstant(var) or ismodule(var) or issymbolic(var) or isinstance(var, typeclass)


class DebugInfo:
    """Source code location identifier of a node/edge in an SDFG. Used for
    IDE and debugging purposes."""

    def __init__(self, start_line, start_column=0, end_line=-1, end_column=0, filename=None, file_index=None):
        self.start_line = start_line
        self.end_line = end_line if end_line >= 0 else start_line
        self.start_column = start_column
        self.end_column = end_column

        if filename is not None and file_index is not None:
            raise ValueError("Cannot specify both filename and file_index in DebugInfo")

        self.filename = filename
        self.file_index = file_index

    # NOTE: Manually marking as serializable to avoid an import loop
    # The data structure is a property on its own (pointing to a range of code),
    # so it is serialized as a dictionary directly.
    def to_json(self):
        result = {"type": "DebugInfo"}
        if self.start_line is not None:
            result["start_line"] = self.start_line
        if self.end_line is not None and self.end_line != self.start_line:
            result["end_line"] = self.end_line
        if self.start_column:
            result["start_column"] = self.start_column
        if self.end_column and self.end_column != self.start_column:
            result["end_column"] = self.end_column
        if self.file_index is not None:
            result["file_index"] = self.file_index
        elif self.filename:
            result["filename"] = self.filename

        return result

    @staticmethod
    def from_json(json_obj: dict[str, int | str], context=None):
        return DebugInfo(
            json_obj.get("start_line"),
            json_obj.get("start_column", 0),
            json_obj.get("end_line", -1),
            json_obj.get("end_column", 0),
            json_obj.get("filename"),
            json_obj.get("file_index"),
        )

    def __deepcopy__(self, memo) -> "DebugInfo":
        """Performs a `deepcopy` of `self`.

        Because all members of `self` are immutable this function is essentially a shallow copy.
        """
        new = object.__new__(DebugInfo)
        new.__dict__.update(self.__dict__)
        return new


######################################################
# Static (utility) functions


def json_to_typeclass(obj, context=None):
    # TODO: this does two different things at the same time. Should be split
    # into two separate functions.
    from dace.serialize import get_serializer

    if isinstance(obj, str):
        return get_serializer(obj)
    elif isinstance(obj, dict) and "type" in obj:
        return get_serializer(obj["type"]).from_json(obj, context)
    else:
        raise ValueError(f"Cannot resolve: {obj}")


def paramdec(dec):
    """Parameterized decorator meta-decorator. Enables using `@decorator`,
    `@decorator()`, and `@decorator(...)` with the same function."""

    @wraps(dec)
    def layer(*args, **kwargs):
        from dace import data

        # Allows the use of @decorator, @decorator(), and @decorator(...)
        if (
            len(kwargs) == 0
            and len(args) == 1
            and callable(args[0])
            and not isinstance(args[0], (typeclass, data.Data))
        ):
            return dec(*args, **kwargs)

        @wraps(dec)
        def repl(f):
            return dec(f, *args, **kwargs)

        return repl

    return layer


#############################################


def deduplicate(iterable):
    """Removes duplicates in the passed iterable."""
    return type(iterable)(dict.fromkeys(iterable))


namere = re.compile(r"^[a-zA-Z_][a-zA-Z_0-9]*$")


def validate_name(name):
    if not isinstance(name, str) or len(name) == 0:
        return False
    if name in {"True", "False", "None"}:
        return False
    tokens = name.split(".")
    for token in tokens:
        if namere.match(token) is None:
            return False
    return True


def sanitize_name(name: str, fallback: str = "unnamed") -> str:
    """
    Coerce a string into a name :func:`validate_name` accepts, for the places
    where a freely chosen label becomes part of a generated name -- a
    :class:`~dace.sdfg.state.NamedRegion`'s label is user text
    (``with dace.named("phase 1"):``), and inlining the region prefixes it onto
    every block name inside.

    :param fallback: Returned when the string has nothing usable left in it.
    """
    candidate = re.sub(r"[^a-zA-Z0-9_.]", "_", name or "")
    if candidate and candidate[0].isdigit():
        candidate = "_" + candidate
    return candidate if validate_name(candidate) else fallback


def can_access(schedule: ScheduleType, storage: StorageType):
    """
    Identifies whether a container of a storage type can be accessed in a specific schedule.
    """
    if storage == StorageType.Register:
        return True

    if schedule in GPU_SCHEDULES:
        return storage in GPU_KERNEL_ACCESSIBLE_STORAGES
    elif schedule in [ScheduleType.Default, ScheduleType.CPU_Multicore, ScheduleType.CPU_Persistent]:
        return storage in [
            StorageType.Default,
            StorageType.CPU_Heap,
            StorageType.CPU_Pinned,
            StorageType.CPU_ThreadLocal,
        ]
    elif schedule == ScheduleType.Sequential:
        raise ValueError("Not well defined")


def can_allocate(storage: StorageType, schedule: ScheduleType):
    """
    Identifies whether a container of a storage type can be allocated in a
    specific schedule. Used to determine arguments to subgraphs by the
    innermost scope that a container can be allocated in. For example,
    GPU shared memory cannot be allocated outside of device-level code.

    :param storage: The storage type of the data container to allocate.
    :param schedule: The scope schedule to query.
    :return: True if the container can be allocated, False otherwise.
    """
    # Host-only allocation
    if storage in [StorageType.CPU_Heap, StorageType.CPU_Pinned, StorageType.CPU_ThreadLocal]:
        return schedule in [
            ScheduleType.CPU_Multicore,
            ScheduleType.CPU_Persistent,
            ScheduleType.Sequential,
            ScheduleType.MPI,
        ]

    # GPU-global memory
    if storage == StorageType.GPU_Global:
        return schedule in [
            ScheduleType.CPU_Multicore,
            ScheduleType.CPU_Persistent,
            ScheduleType.Sequential,
            ScheduleType.MPI,
        ]

    # GPU-local memory
    if storage == StorageType.GPU_Shared:
        return schedule in GPU_KERNEL_SCHEDULES + [
            ScheduleType.GPU_ThreadBlockCluster,
            ScheduleType.GPU_ThreadBlock,
        ]

    # The rest (Registers) can be allocated everywhere
    return True


def is_array(obj: Any) -> bool:
    """
    Returns True if an object implements the ``data_ptr()``,
    ``__array_interface__`` or ``__cuda_array_interface__`` standards
    (supported by NumPy, Numba, CuPy, PyTorch, etc.). If the interface is
    supported, pointers can be directly obtained using the
    ``array_interface_ptr`` function.

    :param obj: The given object.
    :return: True iff the object implements the array interface.
    """
    if isinstance(obj, type):
        return False
    try:
        if hasattr(obj, "__cuda_array_interface__"):
            return True
    except (KeyError, RuntimeError):
        # In PyTorch, accessing this attribute throws a runtime error for
        # variables that require grad, or KeyError when a boolean array is used
        return True
    if isinstance(obj, ctypes.Array):
        return True
    if hasattr(obj, "__array_interface__"):
        return len(obj.__array_interface__["shape"]) > 0  # NumPy scalars contain an empty shape tuple
    if hasattr(obj, "data_ptr"):
        try:
            return hasattr(obj, "shape") and len(obj.shape) > 0
        except TypeError:  # PyTorch scalar objects define an attribute called shape that cannot be used
            return False
    if hasattr(obj, "data") and hasattr(obj.data, "ptr"):  # CuPy special case with HIP
        return True
    return False


def is_gpu_array(obj: Any) -> bool:
    """
    Returns True if an object is a GPU array, i.e., implements the
    ``__cuda_array_interface__`` standard (supported by Numba, CuPy, PyTorch,
    etc.). If the interface is supported, pointers can be directly obtained using the
    ``array_interface_ptr`` function.

    :param obj: The given object.
    :return: True iff the object implements the CUDA array interface.
    """
    try:
        if hasattr(obj, "__cuda_array_interface__"):
            return True
    except (KeyError, RuntimeError):
        # In PyTorch, accessing this attribute throws a runtime error for
        # variables that require grad, or KeyError when a boolean array is used
        return False

    try:
        if (
            hasattr(obj, "data")
            and hasattr(obj.data, "ptr")
            and hasattr(obj, "device")
            and getattr(obj.device, "id", -1) >= 0
        ):  # CuPy special case with HIP
            return True
    except (ValueError, TypeError):
        # numpy arrays of extension dtypes (ml_dtypes bf16/fp8) raise when building a
        # buffer for .data; they are host arrays, so fall through to the False below.
        pass

    return False


def array_interface_ptr(array: Any, storage: StorageType) -> int:
    """
    If the given array implements ``__array_interface__`` (see
    ``dtypes.is_array``), returns the base host or device pointer to the
    array's allocated memory.

    :param array: Array object that implements NumPy's array interface.
    :param array_type: Storage location of the array, used to determine whether
                       it is a host or device pointer (e.g. GPU).
    :return: A pointer to the base location of the allocated buffer.
    """
    if hasattr(array, "data_ptr"):
        return array.data_ptr()
    if isinstance(array, ctypes.Array):
        return ctypes.addressof(array)

    if storage == StorageType.GPU_Global:
        try:
            return array.__cuda_array_interface__["data"][0]
        except AttributeError:
            # Special case for CuPy with HIP
            if hasattr(array, "data") and hasattr(array.data, "ptr"):
                return array.data.ptr
            raise

    return array.__array_interface__["data"][0]
