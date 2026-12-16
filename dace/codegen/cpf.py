# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""CPF: rendering an SDFG as self-contained source.

``cpf(sdfg)`` returns C++ that a bare host compiler accepts -- ``g++ -std=c++20 -fopenmp`` with no
``-I``, no ``libdace``, no BLAS -- and that computes what the SDFG computes. ``cpf(sdfg,
language='c')`` returns C23 under the same terms; the two are one semantics in two spellings, held
together by ``tests/codegen/cpf/test_lowering_table.py``. The point is not portability for its own
sake: it is that the result can be read, diffed and edited on its own, so the parallel
rendering of a program can be compared against the original the way Pluto's output is.

Nothing here re-implements code generation. The readable CPU generator
(``compiler.cpu.implementation = experimental_readable``) already emits the shape CPF wants --
flat offsets at each access (``<array>_idx`` helpers on request), connector-free tasklets, ``#pragma omp parallel
for`` on parallel maps. CPF is that generator run under :attr:`~dace.cpf_lowering.Dialect.STANDALONE`, which changes
three things and no more:

* the printers spell runtime functions with the standard library or CPF's own inline definitions
  (:mod:`dace.cpf_lowering`),
* the frame emits ``extern "C" void <name>(<arglist>)`` instead of the state-carrying
  ``__program_<name>_internal`` plus its ``__dace_init`` / ``__dace_exit`` pair
  (``framecode.generate_standalone_footer``),
* this module prepends the preamble -- system headers, then exactly the inline definitions the
  finished text calls.

The preamble is assembled LAST, from the emitted text, because that is the only point that knows
which helpers were used. Deriving it from the SDFG instead would mean predicting the printers'
output, and a helper reached through a tasklet body (not a memlet subset) would be missed.

A device dialect (``'hip'``, ``'cuda'``) renders the SDFG the way DaCe builds it: TWO units, the host
unit (``.cpp``, the ``extern "C"`` entry, which only launches) and the device unit (``.hip`` / ``.cu``,
the ``__global__`` kernels and the launchers the host unit calls), both compiled by the device compiler.

What CPF refuses, it refuses loudly -- see :func:`prepare`, and the standalone paths in
``framecode``. A rendering that quietly dropped an initializer, a caller-supplied buffer or a GPU
kernel would still compile and still produce numbers, just not the SDFG's.
"""

import ast
import contextlib
import copy
import dataclasses
import functools
import os
import pathlib
import platform
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from typing import NamedTuple

from dace import cpf_lowering, dtypes, subsets, symbolic, tile_functions
from dace import data as dt
from dace.codegen import codegen, cpf_compact, cpf_summary
from dace.codegen.codeobject import CodeObject
from dace.config import Config, set_temporary
from dace.cpf_lowering import LoopClass
from dace.frontend.operations import detect_reduction_type
from dace.libraries.blas.environments import libxsmm, openblas
from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.fft.environments import fftw3
from dace.libraries.linalg.environments import hptt, tblis
from dace.libraries.standard import block_reduce
from dace.libraries.standard.nodes import external_call
from dace.libraries.standard.nodes.reduce import Reduce
from dace.libraries.tileops.dispatch import FUNCTION_ISAS, ISA, isa_implementation, widest_function_isa
from dace.libraries.tileops.nodes.tile_op import TileOp
from dace.library import get_environment
from dace.memlet import Memlet
from dace.optionals import required
from dace.ordered import OrderedSet
from dace.properties import CodeBlock
from dace.sdfg import SDFG, SDFGState, memlet_utils, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.replace import replace_properties_dict
from dace.sdfg.scope import is_devicelevel_gpu, is_in_scope
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.fuse_identical_connectors import FuseIdenticalConnectors
from dace.transformation.dataflow.prune_connectors import PruneConnectors
from dace.transformation.dataflow.tasklet_fusion import TaskletFusion
from dace.transformation.dataflow.trivial_map_elimination import TrivialMapElimination
from dace.transformation.passes.analysis.analysis import has_wcr_in_edge
from dace.transformation.passes.analysis.float_to_discrete import FloatToDiscreteFlow
from dace.transformation.passes.canonicalize.annotate_loop_kinds import (
    REDUCTION_SYMBOLS,
    AnnotateLoopKinds,
    require_classes,
)
from dace.transformation.passes.canonicalize.finalize import blas_addresses, libnode_is_device_code
from dace.transformation.passes.canonicalize.privatize_reduction_accumulator import FoldSequentialPrivateAccumulators
from dace.transformation.passes.readable_names import ReadableNames
from dace.transformation.passes.returns_to_output_buffers import is_return_name
from dace.transformation.passes.scalar_fission import AccessIndex, MustDefinition, SubsetAccesses, edge_subset
from dace.transformation.passes.scalar_promotion import PromoteScalarOutputsToArrays
from dace.transformation.passes.scatter_conflict_guard import names_are_free_symbols
from dace.transformation.passes.specialize_small_gemms import SMALL_MATMUL_DIM, matmul_extents_small
from dace.transformation.passes.workspace_carving import CarveTransientsFromWorkspace

#: The storage types CPF can render, as an ALLOWLIST. Ordinary host memory, plain locals and Arm SVE
#: registers (``arm_sve.h`` is a system header of every aarch64 compiler), and nothing else:
#: ``CPU_Pinned`` is host memory but is allocated through the CUDA API, and the accelerator storages
#: (GPU, Snitch) each need a compiler CPF does not invoke. An allowlist
#: rather than a list of the refused ones because ``StorageType`` is extensible -- a storage
#: registered by a backend CPF has never heard of must refuse, not slip through.
HOST_STORAGE = frozenset(
    {
        dtypes.StorageType.Default,
        dtypes.StorageType.Register,
        dtypes.StorageType.CPU_Heap,
        dtypes.StorageType.CPU_ThreadLocal,
        dtypes.StorageType.SVE_Register,
    }
)

#: The schedules CPF can render, likewise an allowlist. ``CPU_Multicore`` is the OpenMP loop that
#: makes the rendering parallel in the first place; ``SVE_Map`` is the predicated Arm SVE loop
#: (:class:`~dace.transformation.dataflow.sve.vectorization.SVEVectorization`); the rest are the
#: sequential and unspecified forms. Anything else (GPU device/thread-block, FPGA) needs another compiler.
HOST_SCHEDULES = frozenset(
    {
        dtypes.ScheduleType.Default,
        dtypes.ScheduleType.Sequential,
        dtypes.ScheduleType.CPU_Multicore,
        dtypes.ScheduleType.CPU_Persistent,
        dtypes.ScheduleType.SVE_Map,
    }
)

#: Lifetimes whose buffer the ordinary generators park in the state struct, and what CPF turns each
#: into. ``Persistent`` and ``Global`` outlive one call only so a repeated invocation can reuse the
#: allocation; a single self-contained entry point has no second invocation to reuse it, so SDFG
#: lifetime -- allocate on entry, free on return -- computes the same values. ``External`` is NOT
#: here: its buffer comes from the caller through an init handshake, so demoting it would allocate
#: a private buffer and silently discard what the caller passed. framecode refuses it instead.
#: What each library node computes, as one line CPF writes above the code its expansion produced.
#:
#: A pure expansion is loops and tasklets; nothing in it says the loops were a Cholesky
#: factorization. The comment is what keeps the rendering readable as the program it came from --
#: which is the point of CPF, since the output exists to be read and edited rather than linked.
#:
#: Keyed by class name. Every library node registered in the process must appear here (the suite
#: asserts it), so a new node arrives with a description instead of rendering as anonymous loops.
LIBRARY_NODE_DESCRIPTIONS: dict[str, str] = {
    "AINode": "AI-implemented node: the operation its natural-language description states",
    "Abort": "MPI_Abort: terminate the communicator",
    "AllNode": "all: true where every element along the reduced axes is true",
    "Allgather": "MPI_Allgather: gather from every rank to every rank",
    "Allreduce": "MPI_Allreduce: reduce across ranks, result on every rank",
    "Alltoall": "MPI_Alltoall: every rank exchanges a block with every rank",
    "Alltoallv": "MPI_Alltoallv: exchange variable-sized blocks between all ranks",
    "AnyNode": "any: true where any element along the reduced axes is true",
    "ArgMax": "argmax: index (and value) of the largest element along the reduced axis",
    "ArgMin": "argmin: index (and value) of the smallest element along the reduced axis",
    "ArgReduce": "argument reduction: index of the element the reduction selected",
    "Asum": "BLAS asum: sum of absolute values of a vector",
    "Axpy": "BLAS axpy: y = alpha * x + y",
    "BackwardPass": "autodiff backward pass: the reverse-mode derivative of the forward subgraph",
    "Barrier": "MPI_Barrier: synchronize the communicator",
    "BatchedMatMul": "batched matrix product: one gemm per batch index",
    "Bcast": "MPI_Bcast: broadcast from the root rank",
    "BlacsGridInit": "Cblacs_gridinit: build a BLACS process grid on a communicator",
    "BlockCyclicGather": "gather block-cyclic (ScaLAPACK) distributed data",
    "BlockCyclicScatter": "scatter data in the block-cyclic (ScaLAPACK) distribution",
    "BlockGather": "gather block-distributed data onto one rank",
    "BlockScatter": "scatter data to ranks in blocks",
    "Broadcast": "broadcast: expand operands to a common shape",
    "CSRMM": "sparse CSR matrix times dense matrix",
    "CSRMV": "sparse CSR matrix times dense vector",
    "CShift": "circular shift along an axis",
    "Cholesky": "Cholesky factorization: A = L @ L^T",
    "CodeLibraryNode": "verbatim code supplied by the SDFG author",
    "CommF2c": "MPI_Comm_f2c: convert a Fortran communicator handle",
    "CommFree": "MPI_Comm_free: release the communicator",
    "CommNode": "communication operation (MPI or NCCL)",
    "LU": "LU factorization with partial pivoting: P @ A = L @ U, scipy lu_factor's (lu, piv)",
    "LUSolve": "LU solve: solve A @ x = b from lu_factor's (lu, piv)",
    "NonblockingCommNode": "communication operation (MPI or NCCL) that can start and complete separately",
    "CommRank": "MPI_Comm_rank: this rank in the communicator",
    "CommSize": "MPI_Comm_size: number of ranks in the communicator",
    "CommSplit": "MPI_Comm_split: split the communicator",
    "ComputePersistentKernelRange": "persistent kernel range: the host computes how many blocks of a cooperative kernel fit on the device at once",
    "Copy": "BLAS copy: y = x",
    "CopyLibraryNode": "copy: write one buffer into another",
    "CountLibraryNode": "count: number of elements satisfying the predicate",
    "Dot": "BLAS dot: inner product of two vectors",
    "Dummy": "MPI placeholder node carrying an ordering dependency",
    "Eigh": "eigh: eigenvalues and eigenvectors of a Hermitian matrix",
    "Einsum": "einsum: a contraction over the index expression",
    "ExternalCall": "external call: a nest run from its own SDFG or called in a separately compiled library",
    "ExtremeIndex": "extreme index: position of the smallest or largest element along the reduced axis",
    "FFT": "discrete Fourier transform",
    "FFTInterpolate": "Fourier interpolation: resample through the frequency domain",
    "FillLibraryNode": "fill: set every element to a constant",
    "FindFirst": "find-first: index of the first element satisfying the predicate",
    "FortranIONode": "Fortran I/O statement",
    "FourierTransform": "discrete Fourier transform, forward or inverse",
    "Gather": "MPI_Gather: collect from every rank onto the root",
    "Gatherv": "MPI_Gatherv: collect variable-sized blocks onto the root",
    "Gearbox": "gearbox: change the element width of a stream",
    "Gemm": "BLAS gemm: C = alpha * A @ B + beta * C",
    "Gemv": "BLAS gemv: y = alpha * A @ x + beta * y",
    "Ger": "BLAS ger: A = alpha * x @ y^T + A (rank-1 update)",
    "Getrf": "LAPACK getrf: LU factorization with partial pivoting",
    "GetrfNoPivot": "LU factorization without pivoting, in place: A = L @ U, L unit lower triangular",
    "Getri": "LAPACK getri: matrix inverse from an LU factorization",
    "Getrs": "LAPACK getrs: solve A @ X = B from an LU factorization",
    "IFFT": "inverse discrete Fourier transform",
    "Iamax": "BLAS iamax: index of the largest absolute value in a vector",
    "IntegerSort": "integer sort: counting/radix sort of an integer key array",
    "Inv": "matrix inverse",
    "Irecv": "MPI_Irecv: non-blocking receive",
    "Isend": "MPI_Isend: non-blocking send",
    "MaskReduction": "mask reduction: fold of a mask along the reduced axes",
    "MaskedCopyLibraryNode": "masked tile copy: load or store a tile under a per-lane mask",
    "MatMul": "matrix product, dispatched to gemm / gemv / batched gemm by operand rank",
    "MergeLibraryNode": "merge: select elementwise between operands by a condition",
    "NamelistRead": "Fortran namelist read",
    "Norm2": "norm2: Euclidean norm",
    "Nrm2": "BLAS nrm2: Euclidean norm of a vector",
    "ONNXOp": "ONNX operator",
    "Pgemm": "PBLAS pgemm: distributed matrix product",
    "Pgemv": "PBLAS pgemv: distributed matrix-vector product",
    "Potrf": "LAPACK potrf: Cholesky factorization of a positive-definite matrix",
    "Read": "Fortran read statement",
    "Recv": "MPI_Recv: blocking receive",
    "Redistribute": "redistribute an array between two process grids",
    "ReduceScatter": "MPI_Reduce_scatter: reduce across ranks, scatter the result blocks",
    "Scal": "BLAS scal: x = alpha * x",
    "Scan": "scan: running (prefix) fold along an axis",
    "MemoryEngineWait": "memory engine wait: every thread waits on an mbarrier until the TMA copies it tracks are done",
    "Sync": "sync: barrier among the threads of a warp, block or grid, or a host wait for a stream or the device",
    "Scatter": "MPI_Scatter: distribute from the root to every rank",
    "ScatterConflictCheck": (
        "scatter conflict check: detect indices written more than once.\n"
        "The check reads the index array twice and writes and reads one tag per element,\n"
        "which costs more than a scatter that only copies. When the inputs guarantee unique\n"
        "indices, the parallel branch alone is correct and the check can be removed."
    ),
    "Send": "MPI_Send: blocking send",
    "Sort": "sort: stable ascending sort (or argsort) of every row along an axis, NaN last",
    "Solve": "solve the linear system A @ X = B",
    "StateScan": "state scan: a finite-state or linear recurrence run as a parallel prefix over blocks",
    "Stencil": "stencil: apply the given neighbourhood expression at every point",
    "Swap": "BLAS swap: exchange two vectors",
    "Syevd": "LAPACK syevd: eigendecomposition of a Hermitian matrix, divide and conquer",
    "Symm": "BLAS symm: C = alpha * A @ B + beta * C with A symmetric",
    "Symmetrize": "symmetrize: average a matrix with its transpose",
    "Symv": "BLAS symv: y = alpha * A @ x + beta * y with A symmetric",
    "Syr2k": "BLAS syr2k: C = alpha * (A @ B^T + B @ A^T) + beta * C (symmetric rank-2k update)",
    "Syrk": "BLAS syrk: C = alpha * A @ A^T + beta * C (symmetric rank-k update)",
    "TensorDot": "tensor contraction over the given axis pairs",
    "TensorTranspose": "tensor transpose: permute the axes",
    "TileBinop": "tile binary operation, elementwise over a tile",
    "TileFMA": "tile fused multiply-add",
    "TileGather": "tile gather: read a tile through index tiles, replicated, transposed or broadcast",
    "TileITE": "tile select: elementwise choice between two tiles",
    "TileIota": "tile iota: fill a tile with its own indices",
    "TileMMA": "tile matrix multiply-accumulate",
    "TileMaskGen": "tile mask: the predicate for a partial tile",
    "TileOp": "tile operation: a loop over the lanes of a tile",
    "TileReduce": "tile reduction",
    "TileScan": "tile scan: running (prefix) fold over the lanes of a tile",
    "TileScatter": "tile scatter: write a tile through index tiles, transposed or broadcast",
    "TileUnop": "tile unary operation, elementwise over a tile",
    "Transpose": "matrix transpose",
    "TriangularSolve": "triangular solve: x = solve(T, b) for a lower or upper triangular T",
    "Trmm": "BLAS trmm: B = alpha * op(A) @ B with A triangular",
    "Trmv": "BLAS trmv: x = op(A) @ x with A triangular",
    "Trsm": "BLAS trsm: solve op(A) @ X = alpha * B with A triangular",
    "Trsv": "BLAS trsv: solve op(A) @ x = b with A triangular",
    "UnregisteredLibraryNode": "a library node whose implementing module is not installed",
    "Wait": "MPI_Wait: complete one non-blocking request",
    "Waitall": "MPI_Waitall: complete every non-blocking request",
    "Write": "Fortran write statement",
}

#: Descriptions for the one class name two libraries share. Looked up as ``<module>.<class>``,
#: before :data:`LIBRARY_NODE_DESCRIPTIONS` -- which deliberately has NO ``Reduce`` entry, so
#: neither meaning can be served to the other by a bare-name lookup.
QUALIFIED_DESCRIPTIONS: dict[str, str] = {
    "dace.libraries.comm.nodes.reduce.Reduce": "MPI_Reduce: reduce across ranks onto the root",
    "dace.libraries.standard.nodes.reduce.Reduce": "reduction over the given axes with the given operator",
}

#: Library-node implementations CPF selects, best first. The criterion is NOT the name ``pure`` and
#: NOT an empty ``environments`` list -- it is "expands to something a standalone unit can compile",
#: which means SDFG content (maps and tasklets) or a call into the C++ standard library.
#:
#: ``pure`` is an SDFG made of maps and tasklets -- which is the whole point: it renders as loops,
#: and it is the PARALLEL form. ``pure-seq`` is the sequential fallback for a node with no parallel
#: pure expansion, ``MappedTasklet`` the spelling used by a copy node that has no ``Auto``, ``rowwise`` the loop
#: nest finalize pins on a batch of small products.
#:
#: DELIBERATELY ABSENT, and the reason this list is a checked allowlist rather than a filter on
#: ``environments``: DaCe's faster-sounding implementations declare no environment and still name a
#: symbol nothing here defines. ``Reduce``'s ``vectorized`` lowers onto ``horizontal_reduce_*`` from
#: ``dace/horizontal_reduce.h`` (its ``CPU`` is re-spelled, see :data:`RENDERABLE_BY_NODE`). ``Auto`` is a
#: per-node dispatcher that can land on those, so it is listed only for the nodes whose ``Auto``
#: always renders (:data:`RENDERABLE_BY_NODE`).
RENDERABLE_IMPLEMENTATIONS = ("pure", "pure-seq", "MappedTasklet", "rowwise")

#: Per-node-type implementations that ARE renderable, tried ahead of the global list. The criterion
#: is unchanged -- "expands to something a standalone unit can compile" -- but it is a property of
#: the expansion, not of the name, so a name absent from the global list can still qualify for one
#: node and not for another.
#:
#: CPF is a parallel form, so a node renders through its OpenMP ``CPU`` lowering whenever CPF can
#: spell what that lowering reaches. ``ArgReduce``'s emits a self-contained ``omp declare
#: reduction`` over a (value, index) pair; ``Reduce``'s ``dace::reduce`` entry points, ``FindFirst``'s
#: ``dace::find_first_index``, ``Scan``'s
#: ``dace::scan`` entry points and ``ScatterConflictCheck``'s ``dace::detect_collision`` are
#: re-spelled by :mod:`dace.cpf_lowering` as the OpenMP ``reduction`` loop, the cancelling search, the
#: ``inscan`` scan and the tagged-write check. ``StateScan``'s ``CPU`` lowering reaches no runtime at
#: all -- it is its ``pure`` SDFG with the two block maps on ``CPU_Multicore`` instead of ``Sequential`` --
#: and ``pure`` would run the scan's extra work (``(count + 1) * N`` steps for a finite scan) on one
#: thread, slower than the loop the scan replaced. ``Reduce``'s ``pure`` would be a parallel loop with a
#: ``critical`` section per element (argmax_value under canonicalize: ~0.5 s for 6M doubles). Without them a node falls to ``pure``, a SEQUENTIAL loop, and the rendered
#: unit hands its reader a serial loop for work the canonicalize pipeline itself parallelizes --
#: ``argmax_with_index``, ``tsvc_2_s318`` and ``tsvc_2_s3110`` all measured 9-11x over numpy in the
#: parallel form and rendered with no ``omp`` at all.
#:
#: ``Auto`` is the copy and fill nodes' own selector, preferred over any fixed spelling because it
#: picks BY SIZE AND LAYOUT: one ``std::memcpy``/``memset`` for a contiguous copy that runs once, a
#: parallel mapped tasklet past the threshold where the map is worth its overhead. Its
#: ``dace::CopyND`` branch needs a ``GPU_Shared`` endpoint, which :func:`prepare` has already
#: refused by the time this runs.
RENDERABLE_BY_NODE: dict[str, tuple[str, ...]] = {
    "ArgReduce": ("CPU",),
    "CopyLibraryNode": ("Auto",),
    "FillLibraryNode": ("Auto",),
    "FindFirst": ("CPU",),
    "IntegerSort": ("isocpp",),
    "Reduce": ("CPU",),
    "Scan": ("CPU",),
    "ScatterConflictCheck": ("CPU",),
    "StateScan": ("CPU",),
    # Where a C unit cannot include the tensor library (:func:`c_unit_includes`): transposes and one BLAS GEMM
    "TensorDot": ("TTGT",),
    # DaCe's own tiled transpose (``dace::ttranspose``), threaded only past a size where a team pays off
    "TensorTranspose": ("CPU",),
    "Transpose": ("CPU",),
}

#: Per-node-type block collectives (one thread block runs the node) a kernel renders standalone: their expansions are
#: thread-block maps, CUB block primitives and shape-specialized loops, no DaCe runtime. Kept when finalize chose them
#: for a node inside a kernel (:func:`~dace.libraries.standard.block_reduce.in_kernel_block_implementation`). A family
#: joins once its block expansion renders standalone in both device dialects
#: (``tests/codegen/cpf/test_block_collectives_in_kernels.py``).
RENDERABLE_BLOCK_BY_NODE: dict[str, tuple[str, ...]] = dict.fromkeys(
    ("Reduce", "Scan", "FillLibraryNode", "CopyLibraryNode", "Gemm"), block_reduce.GPU_BLOCK_IMPLEMENTATIONS
)

#: Per-node-type implementations tried ahead of everything else when a DEVICE dialect renders a
#: node that READS OR WRITES DEVICE MEMORY from host level. The criterion is the same one the two
#: tables above use -- "expands to something this unit can compile" -- with the machine added: a
#: host expansion over device pointers compiles and then reads the wrong memory.
#:
#: Only the node types whose host expansion is a FREE TASKLET are here. That is the shape that
#: cannot survive: a tasklet holding ``scan_incl_sum(...)`` or the cancelling OpenMP search stays
#: host code and dereferences a device pointer, and ``FindFirst`` refuses outright rather than let
#: it. A ``pure`` expansion made of MAPS (``Reduce``, ``ArgReduce``, the copy and fill nodes) is not
#: in that shape: the maps inherit the library node's GPU schedule and become a kernel, which is
#: both correct and the rendering CPF wants -- so ``Reduce`` takes ``pure`` here, ahead of its host
#: ``CPU`` lowering, its ``GPUAuto`` being a ``dace::`` cub call where its ``pure`` is loops.
#:
#: So are the node types whose ``pure`` expansion is maps that do NOT take the node's schedule.
#: ``StateScan``'s ``pure`` pins every map ``Sequential`` (it is the form for readers of the SDFG), so
#: at host level over device memory its step runs as host code and its loop headers read the device
#: tables (crc16's ``data``, dfa's ``__symbols``). Its ``CUDA`` expansion is the same SDFG with the
#: maps on ``GPU_Device`` -- kernels the device unit holds, no library call -- and it is the
#: implementation canonicalize already chose for the node.
#:
#: The device expansions named here reach the runtime the same way the host ones do, and CPF spells
#: what they reach: ``get_scratch``, ``find_first_index_device``, ``arg_reduce`` and ``inclusive_affine`` are
#: inline definitions in :mod:`dace.cpf_lowering`, exactly as ``find_first_index`` and the scans are
#: for the host.
RENDERABLE_BY_NODE_DEVICE: dict[str, tuple[str, ...]] = {
    # Its host ``CPU`` lowering is the OpenMP loop over the operand: over device memory, a host read of a device pointer.
    "ArgReduce": ("CUDA",),
    "FindFirst": ("CUDA",),
    "Reduce": ("pure",),
    "Scan": ("CUDA",),
    # Its host lowering sorts the device keys on the host; the CUDA one is CUB's radix sort.
    "IntegerSort": ("CUDA",),
    # Its host lowering runs the OpenMP check over the index array, a device pointer here.
    "ScatterConflictCheck": ("CUDA",),
    "StateScan": ("CUDA",),
    # A host that has the tensor library makes it canonicalize's pick (``find_fast_library`` lists cuTENSOR /
    # hipTENSOR ahead of TTGT), and CPF renders no tensor library: TTGT's transposes and GEMM are what reach the
    # vendor BLAS, where the forced ``pure`` would be one kernel of loops (doitgen on the MI300A judge image).
    "TensorDot": ("TTGT",),
}

#: The one vendor library family each architecture renders through, best first. A BLAS, LAPACK, linear-algebra or
#: FFT node with one of these implementations becomes that library call rather than CPF loops: the libraries ship
#: with the toolkit (CUDA, ROCm) or are the one CPU BLAS the environment provides (OpenBLAS with its CBLAS and
#: LAPACKE interfaces, FFTW3 for transforms), so the unit only adds them to its link line (:attr:`Rendering.link`).
#: Tensor contractions (``Einsum`` past what BLAS serves, ``TensorDot``) go to TBLIS on the host, natively strided,
#: in place of a loop nest; transposes to DaCe's own kernel (``dace::ttranspose``, :data:`RENDERABLE_BY_NODE`), HPTT
#: only when a node names it; the small products finalize gives LIBXSMM (or inlines as ``rowwise``)
#: to LIBXSMM. MKL is not offered. A host-level node over device memory takes its device
#: dialect's family; every other node, the host one.
VENDOR_IMPLEMENTATIONS_HOST: tuple[str, ...] = ("OpenBLAS", "FFTW3", "TBLIS", "HPTT", "LIBXSMM")
#: Node -> vendors it does not take although it has their expansion. A host transpose goes to ``dace::ttranspose``,
#: not to HPTT (each call a threaded library region: 1.1-1.6x the loops at L on chebyshev_filter_subspace,
#: max_filter and quatrex_rgf), ``cblas_domatcopy`` (an OpenBLAS extension) or the BLAS ``geam``.
VENDOR_EXCLUDED_NODES: dict[str, frozenset[str]] = {
    "Transpose": frozenset({"OpenBLAS", "cuBLAS", "hipBLAS", "HPTT"}),
    "TensorTranspose": frozenset({"HPTT"}),
}
VENDOR_IMPLEMENTATIONS_DEVICE: dict[cpf_lowering.Dialect, tuple[str, ...]] = {
    cpf_lowering.Dialect.STANDALONE_CUDA: ("cuBLAS", "cuSolverDn", "cuFFT", "cuTENSOR", "cuSPARSE"),
    cpf_lowering.Dialect.STANDALONE_HIP: ("hipBLAS", "hipSolverDn", "hipFFT", "hipTENSOR", "hipSPARSE"),
}
#: Every implementation above that is a vendor library call, host and device.
VENDOR_LIBRARY_NAMES: frozenset[str] = frozenset(VENDOR_IMPLEMENTATIONS_HOST).union(
    *VENDOR_IMPLEMENTATIONS_DEVICE.values()
)


#: Consecutive rounds of :func:`force_renderable_expansions` that may leave the library-node census
#: unchanged before it refuses. NOT a bound on total rounds: a state needs one round per node.
MAX_EXPANSION_STALLED_ROUNDS = 16

LIFETIME_DEMOTIONS = {
    dtypes.AllocationLifetime.Persistent: dtypes.AllocationLifetime.SDFG,
    dtypes.AllocationLifetime.Global: dtypes.AllocationLifetime.SDFG,
}

#: What a DEVICE dialect admits ON TOP of the host allowlists. One unit still, but one the device
#: compiler builds, so a kernel and its global memory belong in it. ``GPU_Shared`` is here because
#: a thread-block map's scratch is part of the kernel it lives in, not a separate allocation.
DEVICE_STORAGE = frozenset({dtypes.StorageType.GPU_Global, dtypes.StorageType.GPU_Shared})

#: Likewise for schedules: the device map, its thread-block map, and the persistent form.
DEVICE_SCHEDULES = frozenset(
    {
        dtypes.ScheduleType.GPU_Device,
        dtypes.ScheduleType.GPU_ThreadBlock,
        dtypes.ScheduleType.GPU_ThreadBlock_Dynamic,
        dtypes.ScheduleType.GPU_Persistent,
    }
)


def uses_device_code(sdfg: SDFG) -> list[str]:
    """Names of the constructs in ``sdfg`` that the ambient dialect cannot render.

    Under a host dialect that is every device construct, because CPF would have to invoke a
    compiler it does not have. Under a device dialect the kernels are the POINT, so the allowlists
    widen by :data:`DEVICE_STORAGE` and :data:`DEVICE_SCHEDULES` -- and what is left refused is
    what no single unit can hold whichever compiler builds it (FPGA, SVE, Snitch).

    :param sdfg: the SDFG to inspect (recursively).
    :returns: a description per offending construct, empty when the SDFG fits the dialect.
    :seealso: :data:`HOST_STORAGE`, :data:`HOST_SCHEDULES`.
    """
    on_device = cpf_lowering.device()
    storages = HOST_STORAGE | DEVICE_STORAGE if on_device else HOST_STORAGE
    schedules = HOST_SCHEDULES | DEVICE_SCHEDULES if on_device else HOST_SCHEDULES
    # Device tasklets are written in CPP -- there is no separate device language in the enum -- so
    # the language allowlist does not widen; what widens is where the CPP runs.
    languages = (dtypes.Language.Python, dtypes.Language.CPP)

    found: list[str] = []
    for subsdfg, name, desc in sdfg.arrays_recursive():
        if desc.storage not in storages:
            found.append(f"{subsdfg.name}.{name} is in {desc.storage.name} storage")
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.EntryNode) and node.schedule not in schedules:
                found.append(f"{state.label}/{node.label} has the {node.schedule.name} schedule")
            elif isinstance(node, nodes.Tasklet) and node.language not in languages:
                found.append(f"{state.label}/{node.label} is a {node.language.name} tasklet")
    return found


def description_of(node: nodes.LibraryNode | type[nodes.LibraryNode]) -> str | None:
    """The one-line description of what library node ``node`` computes.

    :param node: the library node, or its class. Both are accepted because the emitter has a node
                 and the coverage test has a class, and they must agree on the lookup -- a second
                 spelling of it is a second thing to keep in step.
    :returns: the description, or ``None`` if the node's class has none recorded.
    """
    cls = node if isinstance(node, type) else type(node)
    qualified = f"{cls.__module__}.{cls.__name__}"
    return QUALIFIED_DESCRIPTIONS.get(qualified) or LIBRARY_NODE_DESCRIPTIONS.get(cls.__name__)


def instance_description(node: nodes.LibraryNode, state: SDFGState) -> str | None:
    """What this one library node computes, naming its containers, where the class's line would leave them out: a
    copy's source and destination, a reduction's operator, input, axes and output. ``None`` for any other node."""
    inputs = [e.data for e in state.in_edges(node) if not e.data.is_empty()]
    outputs = [e.data for e in state.out_edges(node) if not e.data.is_empty()]
    if len(inputs) != 1 or len(outputs) != 1:
        return None
    if type(node).__name__ == "CopyLibraryNode":
        return f"copy: {inputs[0]} into {outputs[0]}"
    if isinstance(node, Reduce) and node.wcr is not None:
        kind = detect_reduction_type(node.wcr)
        operator = REDUCTION_SYMBOLS.get(kind, kind.name.lower())
        names = ", ".join(str(axis) for axis in node.axes or ())
        axes = "every axis" if node.axes is None else ("axes " if len(node.axes) > 1 else "axis ") + names
        return f"reduction: {operator} of {inputs[0]} over {axes} into {outputs[0]}"
    return None


def subtree_guids(node: nodes.Node, state: SDFGState) -> set[str]:
    """GUIDs of ``node`` and, if it is a nested SDFG, of every node inside it.

    An expansion usually lands as a single nested SDFG, and the code the reader sees comes from the
    tasklets and maps INSIDE it -- so those are the GUIDs the comment has to be able to attach to.
    """
    guids = {node.guid}
    if isinstance(node, nodes.NestedSDFG):
        guids.update(inner.guid for inner, _ in node.sdfg.all_nodes_recursive())
    return guids


def on_device_at_host_level(node: nodes.LibraryNode, state: SDFGState) -> bool:
    """Whether ``node`` issues a DEVICE library call: device operands, host level.

    Both halves matter. Device operands are what makes a host expansion wrong -- it would
    dereference a device pointer -- and host level is what makes a device call POSSIBLE: a node
    already inside a kernel has no launch to issue and must lower to device code instead, which is
    the split :func:`~dace.transformation.passes.canonicalize.finalize.libnode_is_device_code`
    makes for the GPU pipeline and this reuses so the two cannot drift apart.
    """
    owner = state.sdfg
    touches = any(
        owner.arrays[edge.data.data].storage in DEVICE_STORAGE
        for edge in state.all_edges(node)
        if edge.data is not None and edge.data.data in owner.arrays
    )
    return touches and not libnode_is_device_code(node, state, owner)


#: Floating types no vendor library CPF calls takes: BLAS, LAPACK and the FFTs come in single and double
#: precision, real and complex, and their bfloat16 / half entry points (``cublasGemmEx``) are not what the
#: expansions call. A node over one of these takes the loops (HB's bf16 ML kernels).
VENDOR_UNTYPED_FLOATS: frozenset = frozenset(dtypes.FLOAT_TYPES) - {dtypes.float32, dtypes.float64}


def narrow_float_operands(node: nodes.LibraryNode, state: SDFGState) -> bool:
    """Whether ``node`` reads or writes a floating type no vendor library takes (:data:`VENDOR_UNTYPED_FLOATS`)."""
    if state.sdfg is None:  # A detached state carries no operands
        return False
    arrays = state.sdfg.arrays
    return any(
        arrays[edge.data.data].dtype in VENDOR_UNTYPED_FLOATS
        for edge in state.all_edges(node)
        if edge.data is not None and edge.data.data in arrays
    )


#: The DaCe environment of each :data:`VENDOR_IMPLEMENTATIONS_HOST` entry: whether it is installed, where its headers are.
HOST_VENDOR_ENVIRONMENTS: dict[str, type] = {
    "OpenBLAS": openblas.OpenBLAS,
    "FFTW3": fftw3.FFTW3,
    "TBLIS": tblis.TBLIS,
    "HPTT": hptt.HPTT,
    "LIBXSMM": libxsmm.LIBXSMM,
}


@functools.cache
def host_vendor_implementations() -> tuple[str, ...]:
    """:data:`VENDOR_IMPLEMENTATIONS_HOST` whose library this machine has: :func:`compile_check` compiles the unit
    against this machine's headers, so a call into a library it lacks (``fftw3.h`` on a host without FFTW3) fails the
    check every time, where the node's own loop expansion would have rendered."""
    return tuple(impl for impl in VENDOR_IMPLEMENTATIONS_HOST if HOST_VENDOR_ENVIRONMENTS[impl].is_installed())


def library_equivalent(node: nodes.LibraryNode, state: SDFGState) -> str | None:
    """The vendor call ``node`` stands for when it renders as loops (:func:`~dace.cpf_lowering.library_calls` off):
    the call statements its first vendor expansion emits, taken from that expansion on a copy of ``node``'s SDFG.
    ``None`` when no vendor library covers the node."""
    with cpf_lowering.library_calls_scope(True):
        vendors = [impl for impl in renderable_implementations(node, state) if impl in VENDOR_LIBRARY_NAMES]
    implementation = next((impl for impl in vendors if impl in type(node).implementations), None)
    if implementation is None:
        return None
    scratch = copy.deepcopy(state.sdfg)
    earlier = {n.guid for n, owner in scratch.all_nodes_recursive() if isinstance(n, nodes.LibraryNode)} - {node.guid}
    # The expansion may yield further library nodes (Cholesky -> Potrf): each is expanded through its vendor call too
    for round_index in range(MAX_EXPANSION_STALLED_ROUNDS):
        pending = [
            (n, s)
            for n, s in scratch.all_nodes_recursive()
            if isinstance(n, nodes.LibraryNode) and n.guid not in earlier
        ]
        if not pending:
            break
        twin, twin_state = pending[0]
        with cpf_lowering.library_calls_scope(True):
            choices = [impl for impl in renderable_implementations(twin, twin_state) if impl in VENDOR_LIBRARY_NAMES]
        chosen = next((impl for impl in choices if impl in type(twin).implementations), implementation)
        if chosen in VENDOR_IMPLEMENTATIONS_HOST:
            # A host call shared over the team is one call per result tile; the comment names the whole call
            twin.schedule = dtypes.ScheduleType.Sequential
        try:
            twin.expand(twin_state, chosen)
        except (NotImplementedError, ValueError, KeyError):  # a comment only: a refusal leaves the plain description
            return None
    calls: list[str] = []
    for inner, owner in scratch.all_nodes_recursive():
        if isinstance(inner, nodes.Tasklet):
            for statement in inner.code.as_string.split(";"):
                statement = " ".join(statement.split())
                if cpf_lowering.vendor_families(statement) and statement not in calls:
                    calls.append(statement)
    return "; ".join(calls) or None


@functools.lru_cache(maxsize=None, typed=True)
def c_unit_includes(vendor: str) -> bool:
    """Whether a C unit on this machine compiles with ``vendor``'s headers: HPTT's are C++ only, and a TBLIS whose
    threading runtime locks with a ``pthread_spinlock_t`` needs a POSIX level ``-std=c23`` does not give (a unit may
    not define the macro, :data:`BANNED`). Where it does not, C units keep the node's own lowering."""
    environment = HOST_VENDOR_ENVIRONMENTS[vendor]
    includes = environment.cmake_includes() if callable(environment.cmake_includes) else environment.cmake_includes
    code = "".join(f"#include {header}\n" for header in cpf_lowering.VENDOR_LIBRARIES[vendor].headers)
    try:
        compile_check(code, f"cpf_probe_{vendor}", cpf_lowering.Dialect.STANDALONE_C, [f"-I{i}" for i in includes])
    except RuntimeError:
        return False
    return True


def dialect_vendor_implementations(node: nodes.LibraryNode, state: SDFGState) -> tuple[str, ...]:
    """:func:`host_vendor_implementations` the active dialect's unit can include, TBLIS only over the types it
    contracts (a complex ``TensorDot`` keeps its own lowering)."""
    in_c = cpf_lowering.active_dialect() is cpf_lowering.Dialect.STANDALONE_C
    excluded = {impl for impl in host_vendor_implementations() if in_c and not c_unit_includes(impl)}
    excluded |= VENDOR_EXCLUDED_NODES.get(type(node).__name__, frozenset())
    if not real_operands(node, state):
        excluded = {*excluded, "TBLIS"}
    return tuple(impl for impl in host_vendor_implementations() if impl not in excluded)


#: The element types BLAS multiplies.
BLAS_TYPES: tuple[dtypes.typeclass, ...] = (dtypes.float32, dtypes.float64, dtypes.complex64, dtypes.complex128)


def operands_of_types(node: nodes.LibraryNode, state: SDFGState, types: tuple[dtypes.typeclass, ...]) -> bool:
    """Whether every operand of ``node`` has one of ``types``; a node outside ``state`` has none to refuse."""
    if node not in state.nodes():
        return True
    return all(
        state.sdfg.arrays[edge.data.data].dtype.base_type in types
        for edge in state.all_edges(node)
        if not edge.data.is_empty()
    )


def real_operands(node: nodes.LibraryNode, state: SDFGState) -> bool:
    """Whether every operand of ``node`` is ``float32`` or ``float64``."""
    return operands_of_types(node, state, (dtypes.float32, dtypes.float64))


def renderable_implementations(node: nodes.LibraryNode, state: SDFGState) -> tuple[str, ...]:
    """The implementations to try for ``node``, best first.

    :seealso: :data:`RENDERABLE_BY_NODE_DEVICE`, :data:`RENDERABLE_BY_NODE`, :data:`RENDERABLE_BLOCK_BY_NODE`,
              :data:`RENDERABLE_IMPLEMENTATIONS`.
    """
    if isinstance(node, TileOp) and node.implementation in tile_functions.ISAS:
        # Its tile functions are inline definitions of the unit, as :func:`target_tile_functions` chose them.
        return (node.implementation,)
    if is_devicelevel_gpu(state.sdfg, state, node):
        # Inside a kernel: the tabled lowerings are host runtime (OpenMP reductions and scans, the
        # cancelling search, ``std::sort``) and a vendor call is host code, so a ``__global__`` function
        # cannot call any of them (cp2k_grid_integrate's per-thread ``Scan`` reached ``scan_incl_product``).
        # Every tabled node has a loop expansion among the global ones, and loops are device code.
        # Finalize gave a node at block level its block collective and the kernel one iteration per block
        # (``release_kernel_block_size``): a per-thread loop there would run the whole node on every lane.
        block = node.implementation in RENDERABLE_BLOCK_BY_NODE.get(type(node).__name__, ())
        return ((node.implementation,) if block else ()) + RENDERABLE_IMPLEMENTATIONS
    preferred = RENDERABLE_BY_NODE.get(type(node).__name__, ())
    # TTGT's GEMM is BLAS, which has no integer or boolean product (comet_int4_gemm, dist_moe_router)
    if not operands_of_types(node, state, BLAS_TYPES):
        preferred = tuple(impl for impl in preferred if impl != "TTGT")
    # A GEMM whose operands no leading dimension names (a view strided on both matrix axes) is one finalize already
    # gave the loop expansion; a vendor call in front of it would raise ``sAM or sAK should be 1`` on expansion.
    vendored = (
        cpf_lowering.library_calls()
        and not (isinstance(node, Gemm) and not blas_addresses(node, state))
        and not narrow_float_operands(node, state)
    )
    if cpf_lowering.device() and on_device_at_host_level(node, state):
        excluded = VENDOR_EXCLUDED_NODES.get(type(node).__name__, frozenset())
        vendor = VENDOR_IMPLEMENTATIONS_DEVICE[cpf_lowering.active_dialect()] if vendored else ()
        vendor = tuple(impl for impl in vendor if impl not in excluded)
        preferred = vendor + RENDERABLE_BY_NODE_DEVICE.get(type(node).__name__, ()) + preferred
    elif vendored and not is_devicelevel_gpu(state.sdfg, state, node):
        preferred = dialect_vendor_implementations(node, state) + preferred
    return preferred + RENDERABLE_IMPLEMENTATIONS


def target_tile_functions(sdfg: SDFG, isa: ISA) -> None:
    """Lower every host tile node through the tile functions of ONE ISA, in place.

    ``AUTO`` is the widest ISA with tile functions the host executes (AVX-512, AVX2, NEON), else the
    scalar ``omp simd`` lane loop. A node those functions cannot express lowers ``pure``; a node in a
    GPU kernel keeps its device lowering.

    :raises ValueError: if ``isa`` has no tile functions (SVE, CUDA).
    """
    resolved = widest_function_isa() if isa is ISA.AUTO else isa
    if resolved not in FUNCTION_ISAS:
        raise ValueError(f"CPF renders tile nodes for {[isa.name for isa in FUNCTION_ISAS]} or AUTO, not {isa.name}")
    for node, state in sdfg.all_nodes_recursive():
        if (
            isinstance(node, TileOp)
            and node.target_isa is not ISA.CUDA
            and not is_devicelevel_gpu(state.sdfg, state, node)
        ):
            node.target_isa = resolved
            node.implementation = isa_implementation(node, state, resolved)


def schedule_host_level_device_node(node: nodes.LibraryNode, state: SDFGState) -> None:
    """Make a host-level node over device memory expand into a KERNEL rather than a host map.

    A library node whose operands live in device memory and which sits at host level
    (:func:`on_device_at_host_level`) is left ``Sequential`` by
    :func:`~dace.transformation.passes.canonicalize.finalize.canonicalize_set_fast_implementations`,
    because it was pointed at a device LIBRARY CALL (cuBLAS/cuSolverDn/CUB) and a call needs no
    schedule of its own. CPF cannot render that call, so :func:`renderable_implementations` re-points
    the node at ``pure``/``Auto``, whose expansion is MAPS -- and those maps inherit ``node.schedule``.
    Left ``Sequential`` they are host code indexing ``GPU_Global`` operands, which validation rejects
    outright ("stored as StorageType.GPU_Global but accessed on host"): measured on the
    scientific_computing Gemm/Dot/Reduce/TensorDot nodes (lulesh, cholesky, minife, channel_flow,
    ls3df_scf), every one of which refused to render as ``hip``.

    Setting the schedule here is the same correction
    :func:`~dace.transformation.passes.canonicalize.finalize.canonicalize_set_fast_implementations`
    already makes for a node with NO device expansion; CPF reaches the same state by a different
    route -- a device expansion exists, but not one a standalone unit can compile.

    A node already ``GPU_Device``, a host-dialect rendering and a node inside a kernel are all left
    alone: only the host-level device-memory case is wrong, and only in a device dialect. So is a
    node whose implementation CPF did not choose -- its caller leaves that one's expansion alone. Any
    other device schedule at host level is corrected too: an offloaded node's expansion hands the
    nodes it produces the thread-block schedule of the scope they would be in (doitgen's matmul).
    """
    if not cpf_lowering.device() or node.schedule == dtypes.ScheduleType.GPU_Device:
        return
    if on_device_at_host_level(node, state):
        node.schedule = dtypes.ScheduleType.GPU_Device


def force_renderable_expansions(sdfg: SDFG, provenance: dict[str, tuple[str, str]] | None = None) -> None:
    """Expand every library node in ``sdfg`` through a renderable implementation, in place.

    Done here rather than left to code generation because the choice has to be made GENERATION BY
    GENERATION: a node's expansion can introduce further library nodes, and those arrive carrying
    their own default implementation (a BLAS call, the reduction runtime) which nothing would
    re-point afterwards.

    At most ONE node per state is expanded per round. Expansion leaves no trace of which node
    produced what, so the nodes an expansion added are found by diffing the state -- and a diff can
    only be attributed when a single expansion happened in that state. Expanding two at once would
    hand every new node to whichever origin was recorded first, and a program with two matrix
    products would render with one of them commented and the other anonymous. States expand in
    parallel with each other, so the number of rounds is the deepest single state's library-node
    count, not the SDFG's.

    A node with no renderable implementation at all is left alone: it may still expand to something
    renderable, and if it does not, the ``dace::`` symbol it emits is reported against its name by
    :func:`verify`, which says more than a refusal from here could.

    :param sdfg: the SDFG to expand. Call on a COPY.
    :param provenance: filled in with ``node GUID -> (origin GUID, description)`` for the code each
                       expansion produced, so the rendering can say what the loops used to be.
                       Descriptions come from :data:`LIBRARY_NODE_DESCRIPTIONS`.
    :raises NotImplementedError: if expansion has stalled (see :data:`MAX_EXPANSION_STALLED_ROUNDS`).
    """
    census: Counter | None = None
    stalled = 0
    while True:
        pending: dict[int, list] = {}
        for node, state in sdfg.all_nodes_recursive():
            if isinstance(node, nodes.LibraryNode):
                pending.setdefault(id(state), []).append((node, state))
        if not pending:
            return
        # A budget taken from the CURRENT population shrinks as the round number grows, so the
        # two cross part way through any long drain. Progress is what can actually be observed.
        current = Counter(type(node).__name__ for group in pending.values() for node, _ in group)
        stalled = stalled + 1 if current == census else 0
        census = current
        if stalled > MAX_EXPANSION_STALLED_ROUNDS:
            # Observations only: naming a cause sent readers after a cycle that did not exist.
            counted = ", ".join(f"{name} x{count}" for name, count in sorted(census.items()))
            raise NotImplementedError(
                f"CPF stopped expanding library nodes: {stalled} consecutive rounds left "
                f"the same nodes pending ({counted}). Expansion is making no progress; "
                f"check whether one of these expands into a node of its own type."
            )

        # One per state, by graph insertion order -- GUIDs are fresh uuid4() per node
        # (dace/sdfg/graph.py) so sorting by them reorders randomly run to run.
        chosen = []
        for group in pending.values():
            state = group[0][1]
            order = {id(node): index for index, node in enumerate(state.nodes())}
            chosen.append(min(group, key=lambda pair: order[id(pair[0])]))
        described: dict[int, tuple[nodes.LibraryNode, str, set]] = {}
        for node, state in chosen:
            available = type(node).implementations
            renderable = renderable_implementations(node, state)
            # A node whose implementation was chosen deliberately keeps it, when the unit can render it
            pinned = not node.auto_select_implementation and node.implementation in renderable
            # Only finalize picks ``rowwise`` and ``Planned`` (split-K), deliberately; the pin flag is not serialized,
            # so a reloaded SDFG loses it
            pinned = pinned or node.implementation in ("rowwise", "Planned")
            # Finalize gives a small product inside a parallel region LIBXSMM: a BLAS call per iteration is slower
            # there (its in-thread transpose is ``dace::ttranspose``, which stays on its thread there)
            pinned = pinned or node.implementation == "LIBXSMM" and "LIBXSMM" in renderable
            # A small batch finalize gave LIBXSMM in a unit that cannot call it: inline, not a BLAS call per element
            if (
                isinstance(node, BatchedMatMul)
                and node.implementation == "LIBXSMM"
                and "LIBXSMM" not in renderable
                and matmul_extents_small(state, node, SMALL_MATMUL_DIM, per_matrix=True)
            ):
                node.implementation, pinned = "rowwise", True
            # A small real product finalize inlines takes LIBXSMM's generated kernel where the unit can call it
            if node.implementation == "rowwise" and "LIBXSMM" in renderable and "LIBXSMM" in available:
                node.implementation = "LIBXSMM" if real_operands(node, state) else node.implementation
            selected = (
                node.implementation
                if pinned
                else next(
                    (
                        c
                        for c in renderable
                        if c in available and available[c].unsupported(node, state, state.sdfg) is None
                    ),
                    None,
                )
            )
            if selected is not None:
                node.implementation = selected
                # A device expansion (``CUDA``) is a host call that launches its own kernel. Every
                # other one, ``Reduce``'s device ``pure`` included, is maps that take the node's schedule.
                if selected != "CUDA":
                    schedule_host_level_device_node(node, state)
            if provenance is not None:
                description = instance_description(node, state) or description_of(node)
                equivalent = None if cpf_lowering.library_calls() else library_equivalent(node, state)
                if description is not None and equivalent is not None:
                    description = f"{description}; library equivalent: {equivalent}"
                if description is not None:
                    # Recorded BEFORE the expansion: afterwards the node is gone from the graph, and
                    # with it any way to ask what it was.
                    described[id(state)] = (node, description, {existing.guid for existing in state.nodes()})

        expanded = {id(node) for node, _ in chosen}
        sdfg.expand_library_nodes(recursive=False, predicate=lambda node: id(node) in expanded)

        for _, state in chosen:
            record = described.get(id(state))
            if record is None:
                continue
            node, description, before = record
            origin = node.guid
            # The specialization hint is read AFTER the expansion, which may have corrected it (a
            # sequential Scan expansion says so). Folded into the description so the emitter's
            # once-per-origin dedupe covers both: a Scan expands into several maps, one trade.
            if node.specialization_hint:
                description = f"{description}\n{node.specialization_hint}"
            for produced in state.nodes():
                if produced.guid in before:
                    continue
                for guid in subtree_guids(produced, state):
                    required(provenance).setdefault(guid, (origin, description))


def return_containers(sdfg: SDFG) -> list[tuple[SDFG, str]]:
    """Every return container in ``sdfg``'s whole tree, as ``(owning SDFG, name)``.

    Both the DECLARATIONS and the ACCESS NODES are walked, because they answer different questions
    and CPF needs both. ``arrays_recursive`` finds a container that exists, including one a nested
    SDFG declared and never wired out; the access nodes are where a name is actually read or
    written, which is what lets a refusal name the state a reader can go and look at.

    Nested SDFGs are included on purpose. A nested ``__return`` is ordinary -- it is the nested
    SDFG's out-connector, and the value leaves through a memlet rather than through the entry
    signature -- but a nested one that is TRANSIENT leaves nowhere, and checking only the top level
    would not see it.

    :param sdfg: the outermost SDFG.
    :returns: ``(owner, name)`` pairs, deduplicated, in a deterministic order.
    """
    found: dict[tuple[int, str], tuple[SDFG, str]] = {}
    for owner, name, _ in sdfg.arrays_recursive():
        if is_return_name(name):
            found.setdefault((owner.cfg_id, name), (owner, name))
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.AccessNode) and is_return_name(node.data):
            owner = parent.sdfg
            found.setdefault((owner.cfg_id, node.data), (owner, node.data))
    return [found[key] for key in sorted(found)]


def refuse_by_value_returns(sdfg: SDFG) -> None:
    """Refuse a return container whose value could not reach the caller.

    At the TOP LEVEL the container is an entry-point parameter, and the descriptor decides whether
    the caller can read it. An ``Array`` is spelled ``T * __restrict__`` -- an out-parameter, which
    works. A ``Scalar`` is spelled ``T``, a BY-VALUE parameter, so the rendering would compute the
    result into the callee's own copy and the caller would read back whatever it passed in. That is
    a wrong answer rather than a compile error, which is why it is refused here and not left to the
    host compiler. The Python frontend widens a scalar return to ``Array(dtype, [1])`` before it
    gets this far, so the case is reachable only from a hand-built or non-Python-frontend SDFG --
    exactly where nothing else would catch it.

    Inside a NESTED SDFG the same name means something else: it is the nested SDFG's out-connector,
    and the value leaves through a memlet, so a scalar one is fine. What is not fine is a transient
    one, which is written into a buffer local to that nested SDFG and read by nobody.

    The fix in every case is a promotion pass -- rewrite the descriptor to a one-element array and
    re-subscript its accesses -- which is not written yet. Until it is, refuse: a rendering that
    silently discards the program's result is worse than no rendering.

    :param sdfg: the outermost SDFG.
    :raises NotImplementedError: naming the container and the SDFG that declares it.
    """
    for owner, name in return_containers(sdfg):
        desc = owner.arrays[name]
        where = f"{sdfg.name}: the return container {name!r}"
        if owner is not sdfg:
            where = f"{sdfg.name}: the return container {name!r} of the nested SDFG {owner.name!r}"
        if desc.transient:
            raise NotImplementedError(
                f"CPF cannot render {where} is transient, so nothing outside the SDFG that "
                "declares it can read the value it holds."
            )
        if owner is not sdfg:
            continue
        if isinstance(desc, dt.Scalar):
            raise NotImplementedError(
                f"CPF cannot render {where} is a Scalar, which the entry signature passes BY "
                "VALUE, so the result would be computed into the callee's copy and discarded. "
                f"Promote {name!r} to a one-element array before rendering."
            )
        if not isinstance(desc, dt.Array):
            raise NotImplementedError(
                f"CPF cannot render {where} is a {type(desc).__name__}, which has no "
                "plain-pointer spelling in the entry signature."
            )


def refuse_return_containers(sdfg: SDFG) -> None:
    """Refuse a return container left in the generated SDFG: the entry passes every result as an output buffer.

    :raises NotImplementedError: naming the container and the SDFG that declares it.
    """
    left = [f"{name!r} of {owner.name!r}" for owner, name in return_containers(sdfg)]
    if left:
        raise NotImplementedError(
            f"CPF cannot render {sdfg.name}: the return containers {', '.join(left)} reached the renderer "
            "unconverted. ReturnsToOutputBuffers must turn them into output buffers before code generation."
        )


def refuse_runtime_scopes(sdfg: SDFG) -> None:
    """Refuse the constructs whose only implementation is a DaCe runtime class.

    A ``Stream`` descriptor is emitted as ``dace::Stream<T>`` and a consume scope drives it through
    ``dace::Consume``: both are runtime templates carrying a lock-free queue, and neither has a
    standalone spelling that CPF could inline. Without this check a stream still fails, but as the
    self-containment assertion on the finished text, which names ``dace::Stream`` rather than the
    container it came from.

    The consume scope is checked FIRST because one always reads a stream, so the other order would
    report the stream it happens to drain and never the scope itself.

    :param sdfg: the outermost SDFG.
    :raises NotImplementedError: naming the consume scope or the stream, and the SDFG holding it.
    """
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.ConsumeEntry):
                raise NotImplementedError(
                    f"CPF cannot render {state.label}/{node.label}: a consume scope is driven "
                    "by the runtime class dace::Consume, whose queue and quiescence detection "
                    "CPF does not provide. Express the work as a map before rendering."
                )
    for subsdfg, name, desc in sdfg.arrays_recursive():
        if isinstance(desc, dt.Stream):
            raise NotImplementedError(
                f"CPF cannot render {subsdfg.name}.{name}: a Stream is the runtime class "
                "dace::Stream, a lock-free queue with no standalone spelling. Rewrite the "
                "producer and consumer around an array before rendering."
            )


#: The 16-bit floats an entry takes by value as ``float`` (:func:`widen_narrow_scalar_arguments`).
NARROW_SCALAR_TYPES = frozenset({dtypes.bfloat16, dtypes.float16})


def widen_narrow_scalar_arguments(sdfg: SDFG) -> list[str]:
    """Take every read-only 16-bit float scalar argument (bfloat16, float16) as ``float``, converted on entry.

    Pointers to a 16-bit float cross the C ABI as the caller's ``uint16_t`` storage does, but a VALUE does not:
    x86-64 passes ``__bf16`` / ``_Float16`` in a vector register and a ``uint16_t`` in an integer one, so a
    ctypes caller's ``c_uint16`` would arrive as garbage. ``float`` is passed alike everywhere and holds every
    16-bit float exactly. The argument keeps its name; the narrow value becomes a transient the program reads,
    filled by a new first state. A written scalar is an output, which no caller passes by value, and is left alone.

    :param sdfg: the SDFG to rewrite in place. Call on a COPY -- :func:`prepare` does.
    :returns: the arguments taken as ``float``.
    """
    written = {node.data for state in sdfg.states() for node in state.data_nodes() if state.in_degree(node) > 0}
    widened = []
    for name, desc in list(sdfg.arrays.items()):
        if desc.transient or not isinstance(desc, dt.Scalar) or desc.dtype not in NARROW_SCALAR_TYPES:
            continue
        if name in written:
            continue
        narrow = sdutil.find_new_name_avoiding_connectors(sdfg, f"{name}_narrow")
        sdfg.replace(name, narrow)
        sdfg.arrays[narrow].transient = True
        sdfg.add_scalar(name, dtypes.float32)
        entry = sdfg.add_state_before(sdfg.start_block, f"narrow_{name}", is_start_block=True)
        convert = entry.add_tasklet(f"narrow_{name}", {"__wide"}, {"__narrow"}, "__narrow = __wide")
        entry.add_edge(entry.add_read(name), None, convert, "__wide", Memlet(f"{name}[0]"))
        entry.add_edge(convert, "__narrow", entry.add_write(narrow), None, Memlet(f"{narrow}[0]"))
        widened.append(name)
    return widened


def explicit_accumulating_copies(sdfg: SDFG) -> None:
    """Turn every accumulating copy out of an access node into a tasklet or a map, in place.

    ``InsertExplicitCopies`` leaves an accumulating copy implicit, since it is a reduction rather than a copy,
    and the generator then emits ``dace::CopyND::Accumulate``, which a standalone unit cannot name (icon_scatter,
    seissol_tensor_contraction, spmm). One element becomes one accumulating tasklet; more become a map over the
    copied elements, each iteration accumulating into its own element, which the generator lowers like any WCR.
    The copy may also leave its access node into a scope exit, as a register accumulator resolved into its output
    once per outer iteration does (examinimd); the memlet path then ends at the access node accumulated into.
    An omitted side of the memlet is the whole array on that side, as in copy-edge codegen.

    :param sdfg: the SDFG to rewrite, nested SDFGs included.
    """
    for nested in sdfg.all_sdfgs_recursive():
        for state in nested.states():
            for edge in list(state.edges()):
                wcr, nonatomic = edge.data.wcr, edge.data.wcr_nonatomic
                if (
                    wcr is None
                    or not isinstance(edge.src, nodes.AccessNode)
                    or not isinstance(edge.dst, (nodes.AccessNode, nodes.ExitNode))
                ):
                    continue
                destination = state.memlet_path(edge)[-1].dst
                if not isinstance(destination, nodes.AccessNode):
                    continue
                source = edge.data.get_src_subset(edge, state) or subsets.Range.from_array(edge.src.desc(nested))
                target = edge.data.get_dst_subset(edge, state) or subsets.Range.from_array(destination.desc(nested))
                if source.num_elements_exact() == 1 and target.num_elements_exact() == 1:
                    # A Scalar end has no index a map could use.
                    tasklet = state.add_tasklet("accumulate", {"__inp": None}, {"__out": None}, "__out = __inp")
                    state.add_edge(edge.src, edge.src_conn, tasklet, "__inp", Memlet(data=edge.src.data, subset=source))
                    state.add_edge(
                        tasklet,
                        "__out",
                        edge.dst,
                        edge.dst_conn,
                        Memlet(data=destination.data, subset=target, wcr=wcr, wcr_nonatomic=nonatomic),
                    )
                    state.remove_edge(edge)
                elif isinstance(edge.dst, nodes.ExitNode):
                    accumulate_into_scope_exit(state, edge, source, target, destination.data)
                elif memlet_utils.can_memlet_be_turned_into_a_map(edge, state, nested):
                    map_exit = memlet_utils.memlet_to_map(edge, state, nested)[1]
                    for written in state.in_edges(map_exit) + state.out_edges(map_exit):
                        written.data.wcr = wcr
                        written.data.wcr_nonatomic = nonatomic


def accumulate_into_scope_exit(
    state: SDFGState, edge, source: subsets.Range, target: subsets.Range, destination: str
) -> None:
    """Replace the accumulating copy ``edge`` from an access node into a scope exit by a sequential map whose
    tasklets each accumulate one element of ``source`` into its element of ``destination``'s ``target``; left as it
    is when the two subsets do not agree on their non-unit extents."""
    sizes = [size for size in source.size() if size != 1]
    if not memlet_utils.same_size(sizes, [size for size in target.size() if size != 1]):
        return
    ranges = {f"__j{d}": subsets.Range([(0, size - 1, 1)]) for d, size in enumerate(sizes)}
    entry, exit_node = state.add_map("accumulate", ranges, schedule=dtypes.ScheduleType.Sequential)
    tasklet = state.add_tasklet("accumulate", {"__inp": None}, {"__out": None}, "__out = __inp")
    read = subsets.Range.from_indices(memlet_utils.squeezed_coordinates(source, source.size()))
    state.add_memlet_path(edge.src, entry, tasklet, dst_conn="__inp", memlet=Memlet(data=edge.src.data, subset=read))
    written = subsets.Range.from_indices(memlet_utils.squeezed_coordinates(target, target.size()))
    state.add_memlet_path(
        tasklet,
        exit_node,
        edge.dst,
        src_conn="__out",
        dst_conn=edge.dst_conn,
        memlet=Memlet(data=destination, subset=written, wcr=edge.data.wcr, wcr_nonatomic=edge.data.wcr_nonatomic),
    )
    state.remove_edge(edge)


class RealTaskletFusion(TaskletFusion):
    """:class:`TaskletFusion` over a ``float64`` intermediate only. A narrower one rounds or truncates its value
    (``float``: an fp32 kernel's ``x * 2.0`` is computed in double, then rounded; ``int`` truncates), so folding it
    into its reader would change the result; a complex one leaves a call such as ``exp`` whose argument the C printer
    can no longer type, so it cannot choose ``cexp`` (fft_1d). A narrower producer stored into the ``float64`` is
    folded under a ``double`` cast, the conversion the store did."""

    def can_be_applied(self, graph: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False) -> bool:
        if self.data.desc(sdfg).dtype != dtypes.float64:
            return False
        # The C printer cannot type a subscript of a pointer connector, so a folded indirect read inside a call
        # such as ``exp(__arr[i])`` leaves no type to pick the C function by (lavamd, ls3df_scf); the guard reads the memlets, since connector types are not inferred yet.
        for tasklet in (self.t1, self.t2):
            for edge in graph.in_edges(tasklet):
                if not edge.data.is_empty() and edge.data.subset.num_elements() != 1:
                    return False
        return super().can_be_applied(graph, expr_index, sdfg, permissive)

    def apply(self, graph: SDFGState, sdfg: SDFG) -> None:
        # The store into the float64 scalar converted the producer's value: an int64 ``n`` folded into ``t1 / t2``
        # divides as integers. Keep that conversion as a cast unless the expression is already double.
        t1 = self.t1
        doubles = OrderedSet(
            e.dst_conn
            for e in graph.in_edges(t1)
            if not e.data.is_empty() and sdfg.arrays[e.data.data].dtype == dtypes.float64
        )
        if t1.language == dtypes.Language.Python:
            target, value = t1.code.code[0].targets[0], t1.code.code[0].value
            if not is_double_expression(value, doubles):
                t1.code = CodeBlock(f"{ast.unparse(target)} = dace.float64({ast.unparse(value)})")
        else:
            lhs, rhs = t1.code.as_string.strip().rstrip(";").split("=", 1)
            t1.code = CodeBlock(f"{lhs.strip()} = (double)({rhs.strip()});", dtypes.Language.CPP)
        super().apply(graph, sdfg)


#: C math functions that return ``double`` for a ``double`` argument.
DOUBLE_MATH_FUNCTIONS = ("exp", "log", "log2", "log10", "sqrt", "sin", "cos", "tan", "tanh", "sinh", "cosh", "pow")


def is_double_expression(node: ast.AST, doubles: OrderedSet[str]) -> bool:
    """Whether C evaluates ``node`` in ``double``, given the names in ``doubles`` are ``double``."""
    if isinstance(node, ast.Name):
        return node.id in doubles
    if isinstance(node, ast.Constant):
        return isinstance(node.value, float)
    if isinstance(node, ast.UnaryOp):
        return isinstance(node.op, (ast.USub, ast.UAdd)) and is_double_expression(node.operand, doubles)
    if isinstance(node, ast.BinOp):
        return isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)) and (
            is_double_expression(node.left, doubles) or is_double_expression(node.right, doubles)
        )
    if isinstance(node, ast.Call):
        name = ast.unparse(node.func)
        if name in ("dace.float64", "float64"):
            return True
        return name.rsplit(".", 1)[-1] in DOUBLE_MATH_FUNCTIONS and any(
            is_double_expression(arg, doubles) for arg in node.args
        )
    return False


class TeamSafeTrivialMapElimination(TrivialMapElimination):
    """:class:`TrivialMapElimination` that keeps a thread team intact: a team map itself is never removed, and inside
    a team a one-trip map is removed only in part, since its ``omp for`` is what runs the body on one thread."""

    def can_be_applied(self, graph: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False) -> bool:
        entry = self.map_entry
        if entry.map.schedule == dtypes.ScheduleType.CPU_Persistent:
            return False
        whole = all(begin == end for begin, end, step in entry.map.range)
        if whole and is_in_scope(sdfg, graph, entry, [dtypes.ScheduleType.CPU_Persistent]):
            return False
        return super().can_be_applied(graph, expr_index, sdfg, permissive)


class EliminateTrivialMaps(ppl.Pass):
    """:class:`TeamSafeTrivialMapElimination` on every map of the SDFG and its nested SDFGs, in one sweep per state.

    ``apply_transformations_repeated`` matches the whole SDFG again after each application, so its cost grows with the
    square of the maps (CloudSC: over 1,100 applications). A sweep visits each map once, in program order. The sweeps
    repeat until one applies nothing: removing a top-level map inlines the nested SDFGs it frees, whose maps the next
    sweep sees."""

    CATEGORY: str = "Simplification"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Scopes | ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Scopes | ppl.Modifies.Nodes))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict) -> int | None:
        """Eliminate every trivial map the transformation accepts.

        :param sdfg: the outermost SDFG, modified in place.
        :param pipeline_results: unused.
        :returns: how many maps were changed or removed, or ``None`` if none were."""
        total = 0
        while True:
            applied = sum(sweep_trivial_maps(owner) for owner in list(sdfg.all_sdfgs_recursive()) if live(sdfg, owner))
            if applied == 0:
                return total or None
            total += applied


def live(top: SDFG, owner: SDFG) -> bool:
    """Whether ``owner`` is still ``top`` or nested in it: an earlier elimination may have inlined it."""
    while owner is not top:
        nest, parent = owner.parent_nsdfg_node, owner.parent
        if nest is None or parent is None or nest not in parent.nodes():
            return False
        owner = parent.sdfg
    return True


def sweep_trivial_maps(owner: SDFG) -> int:
    """One sweep of :class:`TeamSafeTrivialMapElimination` over the maps of ``owner``'s own states, each map once."""
    applied = 0
    for state in list(owner.states()):
        if state.parent_graph is None or state not in state.parent_graph.nodes():
            continue  # an inlined nest replaced it; the next sweep sees what took its place
        for entry in [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]:
            if entry not in state.nodes():
                continue  # removed with an enclosing map's scope
            xform = TeamSafeTrivialMapElimination()
            xform.setup_match(
                owner,
                state.parent_graph.cfg_id,
                state.block_id,
                {TrivialMapElimination.map_entry: state.node_id(entry)},
                0,
            )
            if not xform.can_be_applied(state, 0, owner):
                continue
            with symbolic.serialization_symbol_dtypes(owner.symbols, inherit=True):
                xform.apply(state, owner)
            applied += 1
            if state.parent_graph is None or state not in state.parent_graph.nodes():
                break
    return applied


def prepare(sdfg: SDFG, provenance: dict[str, tuple[str, str]] | None = None) -> tuple[str, ...]:
    """Make ``sdfg`` renderable as one host translation unit, in place.

    Six things happen: every library node is pointed at the best implementation a standalone unit
    can compile and expanded (:func:`force_renderable_expansions`), every accumulating copy becomes a
    tasklet or a map (:func:`explicit_accumulating_copies`), every written signature scalar,
    the expansions' included, is promoted to a length-1 array so it is addressable
    (:class:`~dace.transformation.passes.scalar_promotion.PromoteScalarOutputsToArrays`), what that
    could not make renderable is refused (:func:`refuse_by_value_returns`), every loop still
    unlabelled is given its kind (``AnnotateLoopKinds``), and lifetimes that would need a state struct are
    demoted (see :data:`LIFETIME_DEMOTIONS`). Anything CPF cannot express raises here rather than
    at compile time, where the message would be a C++ diagnostic about a name this module chose.

    The promotion runs in BOTH dialects, not only C. A by-value scalar out-parameter discards the
    result just as silently in C++; the C rendering merely also fails to compile, because a written
    scalar connector on a nested SDFG binds as ``T &`` there.

    :param sdfg: the SDFG to prepare. Call on a COPY -- :func:`cpf` does.
    :param provenance: filled in with the library-node descriptions the rendering will comment
                       with (see :func:`force_renderable_expansions`).
    :returns: the entry's transients that were ``Persistent`` or ``Global``, its own and the ones lifted to it
              (:func:`lift_persistent_transients`), which outlive a call (:func:`plan_persistent`).
    :raises NotImplementedError: if the SDFG needs a device compiler, holds a stream or a consume
                                 scope (:func:`refuse_runtime_scopes`), or carries a return container
                                 the entry signature cannot pass back (:func:`refuse_by_value_returns`).
    """
    cpf_lowering.refuse_unspellable_containers(sdfg)
    widen_narrow_scalar_arguments(sdfg)
    device = uses_device_code(sdfg)
    if device:
        raise NotImplementedError(
            "CPF renders one translation unit, but "
            + "; ".join(device)
            + ". Render the CPU form of this SDFG, or the 'cuda' or 'hip' language for a device one."
        )
    refuse_runtime_scopes(sdfg)
    force_renderable_expansions(sdfg, provenance)
    # After the expansions, which make accumulating copies of their own.
    explicit_accumulating_copies(sdfg)
    # After the expansions: a Dot's or a pure Reduce's nested function writes its result through a
    # scalar connector the promotion has to see (gramschmidt, durbin, trmm, addusxx_g).
    PromoteScalarOutputsToArrays().apply_pass(sdfg, {})
    refuse_by_value_returns(sdfg)
    # A scalar one tasklet writes and one other reads is an expression an agent reads twice (a declaration and an
    # assignment): fold it into its reader. Same operations in the same order.
    sdfg.apply_transformations_repeated(RealTaskletFusion, validate=False)
    # A one-trip loop outside a thread team is straight-line code.
    EliminateTrivialMaps().apply_pass(sdfg, {})
    # Before the demotion: a buffer every call shares must reach the entry first.
    lift_persistent_transients(sdfg)
    # A private accumulator no OpenMP clause takes is two staging copies an agent reads: before the kinds name it.
    FoldSequentialPrivateAccumulators().apply_pass(sdfg, {})
    # Only here, once canonicalization and specialization are over: the kinds and their proofs are CPF facts, and
    # no pass before rendering reads them. After the lift, which can make a loop's iterations share a buffer.
    AnnotateLoopKinds().apply_pass(sdfg, {})
    # After the proofs, which must see each subset as precise as it is: a helper takes each array once (two
    # pointers to one array alias). Merging renames connectors only, so no loop kind changes.
    sdfg.apply_transformations_repeated([PruneConnectors, FuseIdenticalConnectors], validate=False)
    # Last change to the graph, after every pass that matches a name and before the persistent set is named.
    ReadableNames().apply_pass(sdfg, {})
    # Every pass that adds or rewrites a scope has run: each loop and map must carry the class its comment opens with.
    require_classes(sdfg)
    persistent = tuple(
        name for name, desc in sdfg.arrays.items() if desc.transient and desc.lifetime in LIFETIME_DEMOTIONS
    )
    for _, _, desc in sdfg.arrays_recursive():
        demoted = LIFETIME_DEMOTIONS.get(desc.lifetime)
        if demoted is not None:
            desc.lifetime = demoted
    return persistent


def lift_persistent_transients(sdfg: SDFG) -> int:
    """Move every ``Persistent`` and ``Global`` transient of a nested SDFG into the SDFG that calls it, wired
    through the nested node's connectors, innermost first so a buffer climbs to the entry.

    The ordinary generators allocate such a buffer ONCE, in the state struct, shared by every call of the
    nested function. :data:`LIFETIME_DEMOTIONS` turns it into an allocation on entry of the function that
    declares it, which is right for the entry and wrong for a nested function a map or a team calls: every
    call allocated, and freed, a private copy. Under a team each thread then filled only its own ``omp for``
    share and read the rest uninitialized (bfs's ``frontier``); under a parallel map over tiles each tile
    allocated full-size buffers it used one tile of (cloudsc: 29 per tile). At the entry the buffer is one
    allocation again (:class:`~dace.transformation.passes.workspace_carving.CarveTransientsFromWorkspace`,
    :func:`dace.cpf_lowering.persistent_static`). A buffer whose
    extent names a symbol the caller sets (a map parameter, a loop iterator, an interstate assignment) stays where
    it is: at the caller's entry that symbol has no value yet.

    :param sdfg: the SDFG to rewrite in place.
    :returns: how many buffers were lifted, counting each level of a climb.
    """
    lifted = 0
    # Walked, not read off ``parent_nsdfg_node``: an outlining re-homes nested SDFGs without refreshing every
    # back pointer. Pre-order lists a caller before its callees; reversed, a callee is lifted first.
    calls = [(node, state) for node, state in sdfg.all_nodes_recursive() if isinstance(node, nodes.NestedSDFG)]
    for node, state in reversed(calls):
        inner = node.sdfg
        # Inside a kernel a buffer is the device's to place (``MoveArrayOutOfKernel``), not a host allocation.
        if inner is None or is_devicelevel_gpu(state.sdfg, state, node):
            continue
        outer = state.sdfg
        scopes = []
        scope = state.entry_node(node)
        while scope is not None:
            scopes.append(scope)
            scope = state.entry_node(scope)
        symrepl = {
            symbolic.symbol(name): symbolic.pystr_to_symbolic(value)
            for name, value in node.symbol_mapping.items()
            if name != str(value)
        }
        for name, desc in list(inner.arrays.items()):
            if (
                not desc.transient
                or desc.lifetime not in LIFETIME_DEMOTIONS
                or type(desc) is not dt.Array
                or name in node.in_connectors
                or name in node.out_connectors
            ):
                continue
            outer_desc = copy.deepcopy(desc)
            if symrepl:
                replace_properties_dict(outer_desc, {}, symrepl)
            # At the caller's entry the extent's symbols must hold their value: none a map, a loop or an
            # interstate edge of the caller sets.
            if not names_are_free_symbols(outer, {str(s) for s in outer_desc.free_symbols}):
                continue
            accesses = [(st, n) for st in inner.states() for n in st.data_nodes() if n.data == name]
            read = MustDefinition(DefiniteWrites(name, inner.facts()), AccessIndex(inner)).exposed(inner)
            written = any(st.in_degree(n) > 0 for st, n in accesses)
            outer_name = outer.add_datadesc(name, outer_desc, find_new_name=True)
            desc.transient = False
            memlet = Memlet.from_array(outer_name, outer_desc)
            if read:
                node.add_in_connector(name)
                state.add_memlet_path(
                    state.add_read(outer_name), *reversed(scopes), node, dst_conn=name, memlet=copy.deepcopy(memlet)
                )
            if written:
                node.add_out_connector(name, force=True)
                exits = [state.exit_node(entry) for entry in scopes]
                state.add_memlet_path(
                    node, *exits, state.add_write(outer_name), src_conn=name, memlet=copy.deepcopy(memlet)
                )
            lifted += 1
    return lifted


class DefiniteWrites(SubsetAccesses):
    """Subset accesses where a write counts only if it surely happens in full: no conflict resolution (which reads
    its destination), no dynamic memlet, and no nested SDFG or library node behind it, whose memlet only bounds it."""

    def writes(self, state: SDFGState, node: nodes.AccessNode) -> list:
        return [
            edge_subset(state, e, node)
            for e in state.in_edges(node)
            if not e.data.is_empty()
            and all(
                leaf.data.wcr is None
                and not leaf.data.dynamic
                and isinstance(leaf.src, (nodes.Tasklet, nodes.AccessNode))
                for leaf in state.memlet_tree(e).leaves()
            )
        ]

    def reads(self, state: SDFGState, node: nodes.AccessNode) -> list:
        if not has_wcr_in_edge(state, node):
            return super().reads(state, node)
        return super().reads(state, node) + [
            edge_subset(state, e, node) for e in state.in_edges(node) if not e.data.is_empty()
        ]


#: Source languages a GPU target emits its own translation unit in. CUDA emits ``cu``; HIP emits
#: plain ``cpp``, because hipcc compiles ``.cpp`` -- the SAME language the frame carries. So the
#: language alone cannot tell the two apart there, and :data:`DEVICE_TARGET_TYPES` is what does.
DEVICE_LANGUAGES = ("cu", "hip", "hip.cpp")

#: Build subdirectories a GPU target emits into. MEASURED on gfx942: generate_code returns the
#: frame at ``target_type=''`` and the device object at ``target_type='hip'``, both carrying
#: ``language='cpp'``.
DEVICE_TARGET_TYPES = ("cuda", "hip")


def is_device_object(obj: CodeObject) -> bool:
    """Whether ``obj`` is the unit a GPU target emitted, rather than the frame that calls it.

    Either label is enough, and neither is enough alone: a HIP device object shares the frame's
    ``language``, while a target that leaves ``target_type`` at its default is separated only by
    the language. Answering to EITHER covers both backends; the frame answers to neither.
    """
    return obj.target_type in DEVICE_TARGET_TYPES or obj.language in DEVICE_LANGUAGES


def split_units(objects: list[CodeObject], name: str) -> tuple[CodeObject, CodeObject | None]:
    """The units CPF renders, out of what code generation produced: the frame, and under a device dialect
    the one device object.

    The frame holds the entry and, on a device dialect, calls ``__cpf_runkernel_*``; the device object
    defines those launchers and the kernels. Any other split -- a device object under a host dialect,
    a second device object -- means a unit CPF does not render would hold part of the computation. Non-linkable objects (the call header, the sample ``main``) are
    generated for every SDFG and are not part of the build, so they do not count.

    :param objects: what :func:`dace.codegen.codegen.generate_code` returned.
    :param name: the SDFG's name, for the message.
    :returns: the frame object, and the device object (``None`` under a host dialect).
    :raises NotImplementedError: if the code was split any other way.
    """
    linkable = [obj for obj in objects if obj.linkable]
    # Neither label separates the two on every backend, so is_device_object takes either: hipcc
    # compiles .cpp, so both HIP objects come back ``language='cpp'``.
    frame = [obj for obj in linkable if not is_device_object(obj)]
    device = [obj for obj in linkable if is_device_object(obj)]
    if len(frame) == 1 and len(device) <= (1 if cpf_lowering.device() else 0):
        return frame[0], (device[0] if device else None)
    extra = ", ".join(f"{obj.name}.{obj.language}" for obj in linkable)
    raise NotImplementedError(
        f"CPF renders the frame and at most one device unit, but {name} generated {len(linkable)}: "
        f"{extra}. Host code generates as one translation unit; a second host unit, or a device "
        "unit under a host dialect, cannot be rendered."
    )


def state_struct(frame: str, name: str) -> str:
    """The frame's ``<name>_state_t`` definition, which the device unit's launchers take a pointer to.

    The frame defines it (it carries the stream context); the device object only names it. Repeating
    the identical definition in the device unit is what separate compilation needs, and the one
    definition rule allows. Empty when the frame defines no state.
    """
    match = re.search(rf"^struct {re.escape(name)}_state_t \{{.*?^\}};\n", frame, re.MULTILINE | re.DOTALL)
    return match.group(0) + "\n" if match else ""


def written_containers(sdfg: SDFG) -> OrderedSet[str]:
    """The container names some state WRITES, at any nesting depth.

    An ``AccessNode`` with a data-carrying incoming edge is a write; an empty-memlet edge only orders
    the node after its source (an inlined callee leaves one into every later read). Nested SDFGs are walked too: a nested
    transient that happens to share an outer name is then reported as written, which is the SAFE
    direction -- it only ever withholds a ``const``, never grants one wrongly.

    :param sdfg: the SDFG to scan.
    :returns: the written names.
    """
    written: OrderedSet[str] = OrderedSet()
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.AccessNode) and any(not edge.data.is_empty() for edge in state.in_edges(node)):
                written.add(node.data)
            elif isinstance(node, nodes.NestedSDFG):
                written |= written_containers(node.sdfg)
    return written


def readonly_entry_arrays(sdfg: SDFG, arglist: dict[str, dt.Data] | None = None) -> OrderedSet[str]:
    """The entry point's ARRAY parameters that nothing writes -- the ones whose pointee is const.

    Read off the same SDFG the signature is generated from, so the qualifier and the argument list
    cannot disagree. Callers that publish a binding for the rendering (the ABI ``const`` flag)
    should derive it from HERE rather than recomputing it, which is what let a binding say
    ``const: true`` while the rendered signature said otherwise.

    :param sdfg: the PREPARED SDFG -- the one whose ``arglist()`` is the signature.
    :param arglist: ``sdfg.arglist()`` when the caller already holds it.
    :returns: the names to qualify.
    """
    written = written_containers(sdfg)
    entry_arguments = sdfg.arglist() if arglist is None else arglist
    return OrderedSet(
        name for name, desc in entry_arguments.items() if isinstance(desc, dt.Array) and name not in written
    )


def entry_parameter_name(param: str) -> str:
    """The declared name in one entry-signature parameter (``float * __restrict__ a`` -> ``a``)."""
    return param.strip().split()[-1].lstrip("*")


def qualify_readonly_pointers(
    code: str,
    sdfg: SDFG,
    entry: str,
    arglist: dict[str, dt.Data] | None = None,
    writable: Sequence[str] = (),
) -> str:
    """Add ``const`` to the entry point's read-only pointer parameters.

    The signature is built by ``Data.as_arg``, which is shared with every other DaCe backend and
    has no notion of a read-only parameter, so the qualifier is applied here instead -- the same
    place the ctype names are re-spelled, and for the same reason. Without it a rendering hands a
    non-const pointer to a buffer it only reads: every C and C++ linter reports it
    (cppcheck ``constParameterPointer``), and a published binding that derived ``const`` from the
    written-set disagreed with the signature it was supposed to describe.

    Adding ``const`` cannot break a caller: a ``T *`` converts to ``const T *`` implicitly in both
    languages, and the parameter is still passed as one pointer, so the ABI is unchanged.

    :param code: the rendered unit.
    :param sdfg: the PREPARED SDFG.
    :param entry: the entry point's name.
    :param arglist: ``sdfg.arglist()`` when the caller already holds it.
    :param writable: parameters the caller's own declaration spells writable, kept so even when nothing writes them.
    :returns: the unit with the read-only parameters qualified.
    """
    readonly = readonly_entry_arrays(sdfg, arglist) - OrderedSet(writable)
    if not readonly:
        return code
    return rewrite_entry_parameters(
        code, entry, lambda params: [f"const {p}" if entry_parameter_name(p) in readonly else p for p in params]
    )


def rewrite_entry_parameters(code: str, entry: str, rewrite: Callable[[list[str]], list[str]]) -> str:
    """Apply ``rewrite`` to the entry point's parameter list wherever the unit declares it.

    One splitter for every signature rewrite, so the qualifier pass and the ordering pass can never
    disagree about where a parameter begins or which declarations they reach.

    The list is split on commas and terminated at the first ``)``, which is exact for pointers and
    by-value scalars and wrong for anything nested (a function-pointer parameter). CPF emits
    neither today; a nested list is refused rather than mangled.

    :param code: the rendered unit.
    :param entry: the entry point's name.
    :param rewrite: takes the stripped parameter declarations in order, returns the new ones.
    :returns: the unit with every declaration of ``entry`` rewritten.
    :raises NotImplementedError: if a parameter carries a nested parameter list.
    """
    pattern = re.compile(r"\bvoid\s+%s\s*\(" % re.escape(entry))
    out, cursor = [], 0
    for match in pattern.finditer(code):
        opened = match.end() - 1
        closed = code.index(")", opened)
        if "(" in code[opened + 1 : closed]:
            raise NotImplementedError(
                f"CPF cannot rewrite the entry signature of {entry}: a parameter carries a "
                "nested parameter list, which this rewrite cannot split."
            )
        params = [p.strip() for p in code[opened + 1 : closed].split(",")]
        out.append(code[cursor : opened + 1] + ", ".join(rewrite(params)))
        cursor = closed
    out.append(code[cursor:])
    return "".join(out)


def reorder_entry_parameters(code: str, entry: str, order: Sequence[str]) -> str:
    """Rewrite the entry point's parameter list into ``order``, matching declarations by name.

    CPF's own order is ``SDFG.arglist()``: every array sorted by name, then every scalar sorted by
    name. A caller whose calling convention is fixed elsewhere needs the same body under a
    different parameter order -- an ABI that reserves a trailing scratch pair puts a pointer behind
    the scalars, which no name sort reaches. Nothing in the body depends on the order, and the unit
    is self-contained (no prototype, no header), so the entry is declared here and nowhere else.

    Only the ORDER moves. Each declaration keeps the type and the qualifiers CPF gave it, including
    the ``const`` :func:`qualify_readonly_pointers` added: C linkage ignores qualifiers, so
    re-spelling them to match a caller's own declaration would change nothing a compiler can see.

    ``order`` must name each parameter the entry takes exactly once. A disagreement is refused
    rather than resolved by dropping, duplicating or inventing one: the result would link and be called with its
    arguments shifted, which no compiler catches across a rename.

    :param code: the rendered unit.
    :param entry: the entry point's name.
    :param order: the parameter names, in the order the caller will pass them.
    :returns: the unit with every declaration of ``entry`` reordered.
    :raises ValueError: if ``order`` does not name each of the entry's parameters exactly once.
    """
    wanted = list(order)

    def to_order(params: list[str]) -> list[str]:
        by_name = {entry_parameter_name(p): p for p in params}
        if sorted(by_name) != sorted(wanted):
            raise ValueError(
                f"CPF cannot render {entry} in the requested order: the entry takes "
                f"{sorted(by_name)} but the order names {sorted(wanted)}."
            )
        return [by_name[name] for name in wanted]

    return rewrite_entry_parameters(code, entry, to_order)


@dataclasses.dataclass(frozen=True)
class EntrySignature:
    """The parameter list a caller requires of the entry point, when CPF's own will not do.

    ``order`` names every parameter exactly once, in the order the caller passes them; it is
    applied by :func:`reorder_entry_parameters`, so each parameter keeps CPF's type and qualifiers.
    ``workspace`` / ``workspace_size`` add a caller-owned scratch buffer: a non-transient ``uint8_t``
    array of ``workspace_size`` (``int64_t``) bytes, which ``order`` must name too, a writable
    ``uint8_t *`` as the caller declares it. The entry places the transients it allocates once per call in it
    (:class:`~dace.transformation.passes.workspace_carving.CarveTransientsFromWorkspace`): a host unit its heap
    arrays, a device unit without boilerplate its device arrays. It needs :attr:`Rendering.workspace_bytes` bytes,
    64-byte aligned.
    """

    order: Sequence[str]
    workspace: str | None = None
    workspace_size: str | None = None

    def __post_init__(self) -> None:
        if (self.workspace is None) != (self.workspace_size is None):
            raise ValueError("EntrySignature takes workspace and workspace_size together or neither")


def add_workspace(sdfg: SDFG, workspace: str, size: str) -> None:
    """Add the caller-owned scratch pair to ``sdfg``'s entry, device-resident when any argument is.

    :raises ValueError: if a name of the pair is already one of ``sdfg``'s data or symbols.
    """
    names = (workspace, size)
    taken = [name for name in names if name in sdfg.arrays or name in sdfg.symbols]
    if taken:
        raise ValueError(f"CPF cannot add the workspace pair to {sdfg.name}: {taken} already name something in it")
    on_device = any(
        not desc.transient and desc.storage is dtypes.StorageType.GPU_Global for desc in sdfg.arrays.values()
    )
    sdfg.add_symbol(size, dtypes.int64)
    sdfg.add_array(
        workspace,
        [symbolic.symbol(size, dtypes.int64)],
        dtypes.uint8,
        storage=dtypes.StorageType.GPU_Global if on_device else dtypes.StorageType.Default,
    )


#: ``language`` argument -> the dialect that renders it. ``'c++'`` is the default and stays the
#: historical behaviour exactly.
LANGUAGES: dict[str, cpf_lowering.Dialect] = {
    "c++": cpf_lowering.Dialect.STANDALONE,
    "c": cpf_lowering.Dialect.STANDALONE_C,
    "hip": cpf_lowering.Dialect.STANDALONE_HIP,
    "cuda": cpf_lowering.Dialect.STANDALONE_CUDA,
}


def dialect_for(language: str) -> cpf_lowering.Dialect:
    """The dialect ``language`` names.

    :param language: a key of :data:`LANGUAGES`.
    :raises ValueError: for any other value, naming what is available.
    """
    try:
        return LANGUAGES[language]
    except KeyError:
        raise ValueError(f"CPF renders {sorted(LANGUAGES)}, not {language!r}") from None


#: Headers a unit without boilerplate includes only when it names what they declare, by header.
NAMED_HEADERS: dict[str, re.Pattern[str]] = {
    "<hip/hip_bf16.h>": re.compile(r"\b(?:__hip_bfloat16|hip_bfloat16)\b"),
    "<cuda_bf16.h>": re.compile(r"\b(?:__nv_bfloat16|nv_bfloat16)\b"),
    "<hipcub/hipcub.hpp>": re.compile(r"\b(?:gpucub|hipcub)\b"),
    "<cub/cub.cuh>": re.compile(r"\b(?:gpucub|cub)\b"),
    "<hip/hip_cooperative_groups.h>": re.compile(r"\bcooperative_groups\b"),
    "<cooperative_groups.h>": re.compile(r"\bcooperative_groups\b"),
    "<complex>": re.compile(r"\bstd::complex\b"),
    "<cassert>": re.compile(r"\bassert\s*\("),
}

CUB_HEADER = "<cub/cub.cuh>"

#: A call into the OpenMP runtime API in emitted code.
OPENMP_CALL = re.compile(r"\bomp_[a-z_]+\s*\(")


def preamble(
    code: str,
    dialect: cpf_lowering.Dialect = cpf_lowering.Dialect.STANDALONE,
    environments: Iterable[str] = (),
) -> str:
    """The include block and inline definitions ``code`` needs, in the order they must appear.

    Derived from the finished text (:func:`~dace.cpf_lowering.helpers_used`) rather than from the
    SDFG: helpers arrive from two printers -- symbolic expressions and tasklet bodies -- and only
    the emitted unit has seen both.

    :param code: the emitted translation unit, without its preamble.
    :param dialect: which standalone dialect emitted it.
    :param environments: the DaCe environments the unit's code generator used; a vendor library among them
                         (:data:`~dace.cpf_lowering.VENDOR_LIBRARIES`) adds its headers and definitions.
    :returns: the preamble, ending in a blank line.
    """
    used = cpf_lowering.helpers_used(code, dialect)
    definitions = cpf_lowering.definitions_for(used, dialect)
    headers = cpf_lowering.headers_for(used, dialect)
    # Code that calls the OpenMP runtime itself (a fused scan asks for its team) needs the declarations; a pragma
    # alone does not, and the inline helpers that call it include the header in their own text.
    if OPENMP_CALL.search(code) and "<omp.h>" not in headers:
        headers = headers + ("<omp.h>",)
    # code PLUS the definitions: a scan expansion's inline helper is emitted BELOW the device block
    # and calls ``gpucub::DeviceScan`` itself, so gating on ``code`` alone dropped the namespace
    # alias out from under it and the unit failed to compile on an undeclared ``gpucub``.
    device_block = (
        cpf_lowering.device_preamble(code + "\n".join(definitions), dialect)
        if dialect in cpf_lowering.DEVICE_DIALECTS
        else ""
    )
    named = "\n".join([code, device_block, *definitions])
    if cpf_lowering.no_boilerplate_in_force and device_block:
        # One unit without boilerplate, which the agent reads whole: a toolkit header only when the unit names it.
        headers = tuple(
            header for header in headers if header not in NAMED_HEADERS or NAMED_HEADERS[header].search(named)
        )
    elif dialect is cpf_lowering.Dialect.STANDALONE_CUDA:
        # cub is the heaviest CUDA header (nvcc spends about half of a unit's time in it): only a unit that names it.
        headers = tuple(header for header in headers if header != CUB_HEADER or NAMED_HEADERS[CUB_HEADER].search(named))
    vendors = cpf_lowering.vendor_libraries(environments, code, dialect)
    # The legend follows once every loop carries its comment (:func:`with_legend`).
    lines = [RENDERED_BY]
    lines += [f"#include {header}" for header in headers]
    vendor_headers = [
        header
        for vendor in vendors
        for header in vendor.headers + (vendor.cxx_headers if dialect is not cpf_lowering.Dialect.STANDALONE_C else ())
    ]
    seen_wrappers: set[str] = set()
    wrappers: list[str] = []
    for vendor in vendors:
        # The wrappers are C++; a C unit's expansions call the vendor directly.
        if vendor.wrapper and dialect is not cpf_lowering.Dialect.STANDALONE_C:
            wrapper_headers, wrapper = cpf_lowering.vendor_wrapper(
                vendor.wrapper, seen_wrappers, hip=dialect is cpf_lowering.Dialect.STANDALONE_HIP
            )
            vendor_headers += wrapper_headers
            wrappers.append(wrapper)
    lines += [f"#include {header}" for header in dict.fromkeys(vendor_headers) if header not in headers]
    if dialect is cpf_lowering.Dialect.STANDALONE_C:
        lines.append(cpf_lowering.C_UNDEF_LINE)
    if dialect in cpf_lowering.DEVICE_DIALECTS:
        lines.append("")
        lines.append("// What dace/dace.h would define for the device side.")
        lines.append(device_block)
    if definitions:
        lines.append("")
        lines.append("// Functions the DaCe runtime headers would otherwise provide.")
        lines.extend(definitions)
    for vendor in vendors:
        definitions = vendor.definitions
        if dialect is cpf_lowering.Dialect.STANDALONE_C and vendor.c_definitions:
            definitions = f"{definitions}\n{vendor.c_definitions}".strip("\n")
        if definitions:
            lines.append("")
            lines.append(definitions.rstrip("\n"))
    for wrapper in filter(None, wrappers):
        lines.append("")
        lines.append("// DaCe's wrapper of the vendor library, which the library calls below go through.")
        lines.append(wrapper)
    lines.append("")
    return "\n".join(lines)


#: Where the work queue of a lowered dynamic thread-block map is defined, and the namespace a unit gives it.
DYNAMIC_MAP_HEADER = pathlib.Path(__file__).parent.parent / "runtime" / "include" / "dace" / "cuda" / "dynmap.cuh"
DYNAMIC_MAP_NAMESPACE = "cpf_dynmap"


def dynamic_map_runtime(code: str) -> tuple[str, str]:
    """``code`` with the ``dace::DynamicMap`` work queue of a lowered dynamic thread-block map renamed into
    :data:`DYNAMIC_MAP_NAMESPACE`, and the queue's definition (the runtime header's text, its namespace renamed the
    same way) for the unit to carry; ``(code, "")`` when it has no such queue."""
    if not re.search(r"\bdace::DynamicMap\b", code):
        return code, ""
    header = DYNAMIC_MAP_HEADER.read_text(encoding="utf-8")
    body = header[header.index("namespace dace {") : header.rindex("}  // namespace dace") + 1]
    body = body.replace("namespace dace {", f"namespace {DYNAMIC_MAP_NAMESPACE} {{", 1)
    definition = f"// The work queue a dynamic thread-block map runs on (DaCe's dynmap.cuh).\n{body}\n\n"
    return re.sub(r"\bdace::(DynamicMap|dynmap_warp)\b", rf"{DYNAMIC_MAP_NAMESPACE}::\1", code), definition


#: The first line of every unit.
RENDERED_BY = "// Rendered by DaCe CPF (canonical parallel form): self-contained, no DaCe runtime."

#: What the rendering already did and what is left, ahead of the per-loop verdicts it explains.
CONTRACT_LINES = [
    "// Each loop comment gives the loop's class, then the reason.",
    "//   parallel: proven; no iteration writes an element another one reads or writes. A reduction or scan",
    "//     line names how iterations combine (a reduction clause, per-thread copies, or the scan's two passes); a",
    "//     'not parallelized' note says why a proven loop has no thread pragma or kernel.",
    "//   sequential: keep the order; names the dependence (with an example) or why the order is kept.",
    "//   unknown: not proven; runs in order; names what failed and what would make it parallel.",
    "//   library loop: a loop a library call's lowering writes (a zero fill, a helper's pass); no verdict, not a tuning target.",
    "// A proof covers one loop as written: fusing or reordering loops needs its own dependence check.",
]

#: The lines of :data:`CONTRACT_LINES` that explain each class, by class; the first and the last explain all.
CONTRACT_KINDS = {
    LoopClass.PARALLEL: CONTRACT_LINES[1:4],
    LoopClass.SEQUENTIAL: CONTRACT_LINES[4:5],
    LoopClass.UNKNOWN: CONTRACT_LINES[5:6],
    LoopClass.LIBRARY: CONTRACT_LINES[6:7],
}


#: The head of the reason table :func:`reason_table` prints under :data:`CONTRACT_LINES`.
REASON_COLUMNS = ("class", "reason (opening words)", "meaning", "what would make it parallel / what to do")
#: The line that explains the ``// cpf:`` lines of the summary, the last line of the legend.
CPF_LINES_LEGEND = (
    "// cpf: lines -- 'proven: all': no loop needs a run-time check beyond the entry preconditions listed; "
    "'proven: partial; open: L': the unknown loops L are unproven; 'guarded: L': loops L run in parallel only "
    "when their run-time check passes."
)
REASON_LINE = re.compile(rf"// ({'|'.join(cls.value for cls in LoopClass)}) -- (.*)")


def reason_table(code: str) -> list[str]:
    """One aligned row of :data:`cpf_lowering.REASON_LEGEND` per (class, reason) ``code``'s loop comments use, and one
    of :data:`cpf_lowering.SPREAD_LEGEND` per way they spread a loop over the GPU threads, under a head row; none when
    no comment names a reason with a legend."""
    used = OrderedSet()
    for found in REASON_LINE.finditer(code):
        cls, text = found.groups()
        reason = cpf_lowering.reason_of(text)
        if reason is not None:
            used.add((cls, reason.value.strip(), *cpf_lowering.REASON_LEGEND[reason]))
        spread = text.partition(cpf_lowering.SPREAD_OVER_THREADS)[2]
        for opening, legend in cpf_lowering.SPREAD_LEGEND.items():
            if spread.startswith(opening):
                used.add((cls, f"{cpf_lowering.SPREAD_OVER_THREADS.strip('; ')} {opening}", *legend))
    if not used:
        return []
    rows = [REASON_COLUMNS, *used]
    widths = [max(len(row[column]) for row in rows) for column in range(len(REASON_COLUMNS) - 1)]
    return ["//   " + " | ".join([*(c.ljust(w) for c, w in zip(row, widths)), row[-1]]).rstrip() for row in rows]


def with_legend(unit: str, legend: list[str]) -> str:
    """``unit`` with ``legend`` under its :data:`RENDERED_BY` line."""
    return unit.replace(RENDERED_BY, "\n".join([RENDERED_BY, *legend]), 1)


def contract_lines(code: str, summary: bool = True) -> list[str]:
    """:data:`CONTRACT_LINES` for the classes ``code``'s loop comments use: a legend line for a class no loop has
    would explain nothing in the unit; none without a classed comment. Then :func:`reason_table` for the reasons they
    use, and :data:`CPF_LINES_LEGEND` for a unit with a ``summary``, which prints a ``cpf:`` line even without a loop."""
    used = OrderedSet(
        LoopClass(found.group(1) or found.group(2)) for found in re.finditer(cpf_summary.CLASS_LINE_ANYWHERE, code)
    )
    if not used:
        return [CPF_LINES_LEGEND] if summary else []
    return [
        CONTRACT_LINES[0],
        *(line for kind in CONTRACT_KINDS if kind in used for line in CONTRACT_KINDS[kind]),
        CONTRACT_LINES[-1],
        *reason_table(code),
        *([CPF_LINES_LEGEND] if summary else []),
    ]


#: What a finished rendering must not contain, and what each one means. CPF's own gate, checked on
#: the emitted text before it is handed back: every one of these is a construct that BUILDS inside
#: the DaCe tree (where the runtime headers are on the include path) and fails only once the output
#: is used the way CPF promises it can be. Failing here names the SDFG construct that caused it,
#: which a link error against ``libdace`` never would.
#:
#: The test harness (``tests/codegen/cpf/conftest.py``) states the same contract independently and
#: on purpose -- it is the acceptance spec, written from outside, and it also compiles the result
#: with no include path at all, which is the only check that cannot be fooled by a table that
#: forgot an entry.
BANNED: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r'#\s*include\s*[<"][^>"]*dace/'), "a DaCe runtime header"),
    (re.compile(r'#\s*include\s*"'), "a quoted (build-tree-relative) include"),
    (re.compile(r"CopyND"), "a dace::CopyND copy -- insert explicit copies before rendering"),
    (re.compile(r"__dace_(init|exit)\w*"), "a DaCe init/exit entry point"),
    (re.compile(r"\bdace\s*::"), "a DaCe runtime symbol"),
    (re.compile(r"\bDACE_[A-Z]"), "a DaCe preprocessor macro"),
    (re.compile(r"^[ \t]*#[ \t]*define\b", re.MULTILINE), "a preprocessor macro definition"),
    (re.compile(r"__state\b"), "a state-struct dereference"),
)

#: The scalar type spellings a code generator writes a declarator with. Used to anchor the
#: reference-parameter pattern below: a bare ``\w+\s*&\s*\w+`` would also match the bitwise
#: ``exponent & 1)`` in CPF's own ``ipow``, and a gate with a false positive gets disabled.
_C_DECLARED_TYPES = (
    r"(?:const\s+)?(?:unsigned\s+|signed\s+)?"
    r"(?:long\s+double|long\s+long|u?int(?:8|16|32|64)_t|double|float|bool|char|short|int|long)"
    r"(?:\s+_Complex)?"
)

#: What a finished C rendering must not contain, on top of :data:`BANNED`. Every one of these is
#: valid C++ that the C++ dialect emits on purpose, so a leak is a dialect branch that was missed
#: rather than a construct that should never exist.
#: What a finished DEVICE rendering must not contain. The state-struct entry is dropped from
#: :data:`BANNED` because the unit DECLARES that struct, which carries the stream, rather than
#: borrowing it (:func:`~dace.cpf_lowering.device_entry_prologue`). Every ``DACE_*`` spelling is
#: written out by :func:`~dace.cpf_lowering.device_spell_out`, so one surviving is a leak here too.
BANNED_DEVICE: tuple[tuple[re.Pattern, str], ...] = tuple(
    entry for entry in BANNED if entry[1] != "a state-struct dereference"
)

BANNED_C: tuple[tuple[re.Pattern, str], ...] = BANNED + (
    (re.compile(r"\bstd\s*::"), "a C++ standard-library symbol"),
    (re.compile(r"\btemplate\s*<"), "a C++ template"),
    (re.compile(r'extern\s*"C"'), "a C++ language linkage specifier"),
    (re.compile(r"\bstatic_cast\s*<"), "a C++ static_cast"),
    (re.compile(r"\bnew\s"), "a C++ new-expression"),
    (re.compile(r"\bdelete\b"), "a C++ delete-expression"),
    # ``constexpr`` on an OBJECT is C23 and is how CPF emits an SDFG constant, so only the FUNCTION
    # form is banned: a qualifier run ending in a declarator with a parameter list.
    (re.compile(r"\b(?:constexpr|consteval)\b[^;=\n]*\b\w+\s*\([^;]*\)\s*\{"), "a constexpr/consteval function"),
    (re.compile(_C_DECLARED_TYPES + r"\s*&\s*\w+\s*[,)]"), "a C++ reference parameter"),
)


#: A statement line at a block's own level that declares nothing: a comment, a preprocessor line, a brace, a
#: control or jump statement, or an expression statement (an assignment, a call, an increment, a kernel launch).
#: Anything else is taken to declare -- ``double x;``, ``const int64_t n = ...``, a label, a wrapped line -- and keeps
#: its block.
NON_DECLARING_LINE = re.compile(
    r"^(?:$|//|/\*|#|[{}]|(?:if|for|while|do|switch|return|break|continue|goto|else)\b"
    r"|[*(]|\+\+|--|[A-Za-z_]\w*\s*(?:\[|\(|\.|->|\+\+|--|<<<|(?:[-+*/%&|^]|<<|>>)?=(?!=)))"
)


#: The name a one-line declaration declares: ``int k = ...``, ``double * __restrict__ t;``, ``const T x[4] = ...``.
DECLARED_NAME = re.compile(r"^(?:[\w:<>,]+[\s*&]+)+(\w+)\s*(?:=|;|\[)")


def line_braces(line: str, in_comment: bool) -> tuple[list[str], bool]:
    """The braces of one line outside comments and literals, and whether a block comment is open at its end."""
    braces: list[str] = []
    position = 0
    while position < len(line):
        two = line[position : position + 2]
        if in_comment or two == "/*":
            closes = line.find("*/", position + (0 if in_comment else 2))
            if closes < 0:
                return braces, True
            in_comment, position = False, closes + 2
            continue
        if two == "//":
            break
        if line[position] in "\"'":
            position = closing_quote(line, position)
        elif line[position] in "{}":
            braces.append(line[position])
        position += 1
    return braces, in_comment


def brace_structure(lines: list[str]) -> tuple[list[int], dict[int, int]]:
    """``(depth, pairs)`` of a C or C++ unit: the brace depth at the start of each line, and each line holding
    only ``{`` -> the line holding only the ``}`` that closes it. Braces in comments, string and character literals
    and preprocessor lines are not counted."""
    depth: list[int] = []
    pairs: dict[int, int] = {}
    stack: list[int] = []
    in_comment = False
    for number, line in enumerate(lines):
        depth.append(len(stack))
        if not in_comment and line.lstrip().startswith("#"):
            continue
        braces, in_comment = line_braces(line, in_comment)
        for brace in braces:
            if brace == "{":
                stack.append(number)
            elif stack:
                opened = stack.pop()
                if lines[opened].strip() == "{" and line.strip() == "}":
                    pairs[opened] = number
    return depth, pairs


def closing_quote(line: str, start: int) -> int:
    """The position of the quote that closes the literal opening at ``start`` (the line's end if none does)."""
    position = start + 1
    while position < len(line) and line[position] != line[start]:
        position += 2 if line[position] == "\\" else 1
    return position


def code_line(lines: list[str], number: int, step: int) -> str:
    """The first line from ``number`` on in direction ``step`` that is neither blank nor a ``//`` comment."""
    while 0 <= number < len(lines):
        text = lines[number].strip()
        if text and not text.startswith("//"):
            return text
        number += step
    return ""


def is_bare_block(lines: list[str], depth: list[int], opened: int, closed: int) -> bool:
    """Whether the ``{`` on line ``opened`` and its ``}`` on line ``closed`` enclose a block that only groups: it
    follows a complete statement (not a ``for``/``if``/``else`` header, a function head or a ``#pragma``, whose
    body it is), and nothing directly inside it declares, so removing the braces cannot change a name's scope."""
    before = code_line(lines, opened - 1, -1)
    if before.startswith("#") or not before.endswith((";", "{", "}")):
        return False
    if re.match(r"(?:else|while)\b", code_line(lines, closed + 1, 1)):
        return False
    return declares_nothing([lines[n].strip() for n in range(opened + 1, closed) if depth[n] == depth[opened] + 1])


def enclosing_opener(depth: list[int], opened: int) -> int:
    """The line that opens the block enclosing the one opening at ``opened``."""
    head = opened - 1
    while head > 0 and depth[head] >= depth[opened]:
        head -= 1
    return head


def ends_its_block(lines: list[str], depth: list[int], opened: int, closed: int) -> bool:
    """Whether the block from ``opened`` to ``closed`` is the last statement of its enclosing block and every name
    it declares at its own level is new there (the enclosing head and its lines before the block), so its braces
    end nothing the enclosing ``}`` does not end one line later."""
    before = code_line(lines, opened - 1, -1)
    if before.startswith("#") or not before.endswith((";", "{", "}")) or code_line(lines, closed + 1, 1) != "}":
        return False
    names: list[str] = []
    for text in (lines[n].strip() for n in range(opened + 1, closed) if depth[n] == depth[opened] + 1):
        if NON_DECLARING_LINE.match(text):
            continue
        match = DECLARED_NAME.match(text)
        if match is None:
            return False
        names.append(match.group(1))
    scope = "\n".join(lines[max(enclosing_opener(depth, opened) - 1, 0) : opened])
    return not any(re.search(rf"\b{name}\b", scope) for name in names)


def declares_nothing(own: list[str]) -> bool:
    """Whether the lines at a block's own level declare nothing and end in no directive, which would bind to
    whatever follows the block once its braces are gone."""
    if not all(NON_DECLARING_LINE.match(text) for text in own):
        return False
    statements = [text for text in own if text and not text.startswith("//")]
    return not (statements and statements[-1].startswith("#pragma"))


#: A line that is only an ``if`` head opening its block.
IF_HEAD = re.compile(r"^(\s*)if \((.*)\) \{$")


def block_end(lines: list[str], depth: list[int], opened: int) -> int:
    """The line holding only the ``}`` that closes the block the line ``opened`` ends by opening; -1 when the line
    that closes it holds more (``} else {``)."""
    for number in range(opened + 1, len(lines)):
        if depth[number] == depth[opened] + 1 and lines[number].lstrip().startswith("}"):
            return number if lines[number].strip() == "}" else -1
    return -1


def merge_nested_ifs(lines: list[str], indent: str) -> list[str]:
    """``lines`` with each ``if (a) { if (b) { ... } }`` whose outer body is the inner ``if`` alone, neither with an
    ``else``, written ``if (a && b) { ... }``: one block less, the same short-circuit order."""
    outer = 0
    while outer < len(lines) - 1:
        head, inner = IF_HEAD.match(lines[outer]), IF_HEAD.match(lines[outer + 1])
        conditions = head.group(2) + inner.group(2) if head is not None and inner is not None else "||"
        if "||" in conditions or "?" in conditions:
            outer += 1
            continue
        depth, pairs = brace_structure(lines)
        depth.append(0)
        outer_end, inner_end = block_end(lines, depth, outer), block_end(lines, depth, outer + 1)
        if inner_end < 0 or outer_end != inner_end + 1 or code_line(lines, outer_end + 1, 1).startswith("else"):
            outer += 1
            continue
        body = [line.removeprefix(indent) for line in lines[outer + 2 : inner_end]]
        lines = [
            *lines[:outer],
            f"{head.group(1)}if ({head.group(2)} && {inner.group(2)}) {{",
            *body,
            *lines[outer_end:],
        ]
    return lines


def compact_blocks(code: str, indent: str = "    ") -> str:
    """``code`` without the brace pairs that only group (:func:`is_bare_block`), their contents dedented one level,
    with nested ``if`` heads merged (:func:`merge_nested_ifs`) and without blank lines inside braces; runs of blank
    lines between top-level definitions become one."""
    lines = merge_nested_ifs(code.split("\n"), indent)
    depth, pairs = brace_structure(lines)
    dropped, levels = unwrap_plan(lines, depth, pairs)
    kept: list[str] = []
    for number, line in enumerate(lines):
        blank = not line.strip()
        # A blank line stays only between top-level definitions, one of a run
        if number in dropped or (blank and (depth[number] > 0 or not kept or not kept[-1])):
            continue
        removed = 0
        while removed < levels[number] and line.startswith(indent):
            line, removed = line[len(indent) :], removed + 1
        kept.append("" if blank else line)
    return "\n".join(kept)


def unwrap_plan(lines: list[str], depth: list[int], pairs: dict[int, int]) -> tuple[OrderedSet[int], list[int]]:
    """The brace lines :func:`compact_blocks` removes, and per line how many removed blocks enclose it."""
    dropped: OrderedSet[int] = OrderedSet()
    change = [0] * (len(lines) + 1)
    grouping = [(o, c) for o, c in pairs.items() if is_bare_block(lines, depth, o, c)]
    dropped.update(line for pair in grouping for line in pair)
    # A declaring block that ends its block, unless that block's braces go too and widen the scope it lands in
    ending = [
        (o, c)
        for o, c in pairs.items()
        if o not in dropped and ends_its_block(lines, depth, o, c) and enclosing_opener(depth, o) not in dropped
    ]
    dropped.update(line for pair in ending for line in pair)
    for opened, closed in grouping + ending:
        change[opened + 1] += 1
        change[closed] -= 1
    levels: list[int] = []
    level = 0
    for delta in change[: len(lines)]:
        level += delta
        levels.append(level)
    return dropped, levels


def verify(code: str, name: str, dialect: cpf_lowering.Dialect = cpf_lowering.Dialect.STANDALONE) -> None:
    """Assert ``code`` is self-contained, or raise naming what leaked.

    :param code: the rendered translation unit.
    :param name: the SDFG's name, for the message.
    :param dialect: which standalone dialect rendered it, choosing the table to check against.
    :raises RuntimeError: on the first banned construct found.
    """
    if dialect is cpf_lowering.Dialect.STANDALONE_C:
        banned = BANNED_C
    elif dialect in cpf_lowering.DEVICE_DIALECTS:
        banned = BANNED_DEVICE
    else:
        banned = BANNED
    for pattern, meaning in banned:
        match = pattern.search(code)
        if match is None:
            continue
        start = code.rfind("\n", 0, match.start()) + 1
        end = code.find("\n", match.end())
        line = code[start : end if end != -1 else len(code)].strip()
        raise RuntimeError(
            f"CPF rendered {name} with {meaning} ({match.group(0)!r}), so the result is not self-contained:\n    {line}"
        )


#: Per HOST dialect: the language standard its output is defined against, the source suffix, the
#: environment variable naming its compiler, and the compilers to try when that is unset.
#:
#: The DEVICE dialects are deliberately absent. Their compiler is not the host compiler and is not
#: installed on every box a host render runs on, so gating them here would turn "hipcc is not
#: installed" into "this SDFG cannot be rendered" -- and a gate that quietly skips instead would be
#: the very shape this one exists to close.
COMPILE_CHECK_TOOLCHAINS: dict[cpf_lowering.Dialect, tuple[str, str, str, tuple[str, ...]]] = {
    cpf_lowering.Dialect.STANDALONE: ("c++20", ".cpp", "CXX", ("g++", "c++")),
    cpf_lowering.Dialect.STANDALONE_C: ("c23", ".c", "CC", ("gcc", "cc")),
}

#: The draft name a compiler older than a standard's final name accepts for it.
STANDARD_DRAFT_NAMES: dict[str, str] = {"c23": "c2x", "c++20": "c++2a"}

#: What a ``'cuda'`` unit is built with besides the output flags. No ``--expt-relaxed-constexpr``, which
#: DaCe's own CUDA build adds (``dace/codegen/CMakeLists.txt``): a judge builds the units without it, so
#: the device unit declares the index and runtime helpers its kernels call ``__host__ __device__``.
CUDA_BUILD_FLAGS: tuple[str, ...] = ("-std=c++20",)

#: What the gate compiles with. ``-fsyntax-only`` because the question is whether the TEXT is a
#: valid translation unit, not how fast its object code is: it parses, resolves every name and
#: type-checks, and skips optimization and object emission, which is where the time goes. NO
#: ``-I``: a header the unit names must be a system header, which is half of what self-contained
#: means. ``-fopenmp`` because the parallel form is OpenMP and its pragmas must parse.
COMPILE_CHECK_FLAGS: tuple[str, ...] = ("-fsyntax-only", "-fopenmp")


#: What makes a compiler accept the Arm SVE intrinsics an ``SVE_Map`` renders to.
SVE_CHECK_FLAGS: tuple[str, ...] = ("-march=armv8.2-a+sve",)

#: The aarch64 cross compilers that check an SVE unit on a host of another architecture, per dialect.
SVE_CROSS_COMPILERS: dict[cpf_lowering.Dialect, tuple[str, ...]] = {
    cpf_lowering.Dialect.STANDALONE: ("aarch64-linux-gnu-g++",),
    cpf_lowering.Dialect.STANDALONE_C: ("aarch64-linux-gnu-gcc",),
}


def uses_sve(sdfg: SDFG) -> bool:
    """Whether ``sdfg`` (nested SDFGs included) has an Arm SVE map, so its unit needs an SVE compiler."""
    return any(
        isinstance(node, nodes.MapEntry) and node.schedule == dtypes.ScheduleType.SVE_Map
        for node, _ in sdfg.all_nodes_recursive()
    )


def sve_check_compiler(dialect: cpf_lowering.Dialect) -> str | None:
    """The compiler that checks an SVE unit: the host's own on aarch64, else an aarch64 cross compiler."""
    if platform.machine() in ("aarch64", "arm64"):
        return compile_check_compiler(dialect)
    return next(filter(None, map(shutil.which, SVE_CROSS_COMPILERS.get(dialect, ()))), None)


def compile_check_compiler(dialect: cpf_lowering.Dialect) -> str | None:
    """The compiler the gate builds ``dialect``'s output with, or ``None`` if none is installed.

    :param dialect: which standalone dialect rendered the unit.
    :returns: an executable path, or ``None``.
    """
    _standard, _suffix, variable, fallbacks = COMPILE_CHECK_TOOLCHAINS[dialect]
    candidate = os.environ.get(variable)
    if not candidate and dialect is cpf_lowering.Dialect.STANDALONE:
        candidate = Config.get("compiler", "cpu", "executable")
    resolved = shutil.which(candidate) if candidate else None
    for fallback in fallbacks:
        if resolved is not None:
            break
        resolved = shutil.which(fallback)
    return resolved


def vendor_include_flags(environments: Iterable[str]) -> tuple[str, ...]:
    """``-I`` flags for the headers of the vendor libraries among ``environments``, where the environment finds
    them off the default search path (a spack or conda OpenBLAS, FFTW3): what :func:`compile_check` checks the units
    with, and :attr:`Rendering.includes`. The rendered unit names system headers; these flags tell the compiler of
    this machine where they are."""
    flags: list[str] = []
    for env in cpf_lowering.vendor_environments(environments):
        includes = getattr(env, "cmake_includes", None)
        flags += [f"-I{path}" for path in (includes() if callable(includes) else includes or ())]
    return tuple(dict.fromkeys(flags))


def compile_check(
    code: str, name: str, dialect: cpf_lowering.Dialect, extra_flags: Sequence[str] = (), sve: bool = False
) -> None:
    """Assert the rendered unit is one a bare host compiler accepts, or raise with its first error.

    :func:`verify` answers "does this text name anything CPF may not name", which is a different
    question from "is this text a translation unit". A form that passes the first and fails the
    second is the worst outcome CPF has: it is written to disk, served as the canonical parallel
    form, and read as good by whoever gets it -- and nothing between here and the compiler that
    never runs says otherwise. So the render does not return text it has not compiled.

    A no-op for the device dialect, which has no entry in :data:`COMPILE_CHECK_TOOLCHAINS`.

    :param code: the rendered translation unit.
    :param name: the SDFG's name, for the message.
    :param dialect: which standalone dialect rendered it, choosing the compiler and the standard.
    :param extra_flags: further compiler flags, the include paths of the vendor libraries it calls.
    :param sve: the unit has Arm SVE loops; it is checked by an SVE compiler (:func:`sve_check_compiler`).
    :raises RuntimeError: if the unit does not compile, or if its compiler is not installed --
                          "could not be checked" must not read the same as "was checked".
    """
    toolchain = COMPILE_CHECK_TOOLCHAINS.get(dialect)
    if toolchain is None:
        return
    standard, suffix, variable, fallbacks = toolchain
    compiler = sve_check_compiler(dialect) if sve else compile_check_compiler(dialect)
    if sve:
        fallbacks = SVE_CROSS_COMPILERS.get(dialect, ())
        extra_flags = (*SVE_CHECK_FLAGS, *extra_flags)
    if compiler is None:
        raise RuntimeError(
            f"CPF cannot check that {name} compiles: no {suffix[1:]} compiler found (tried "
            f"${variable} and {fallbacks}). A form that was never compiled must not be served as "
            "one that was, so the render refuses rather than hand back unchecked text."
        )
    workdir = tempfile.mkdtemp(prefix=f"cpf_check_{name}_")
    try:
        source = os.path.join(workdir, name + suffix)
        with open(source, "w") as handle:
            handle.write(code)
        command = [compiler, "-std=" + standard, *COMPILE_CHECK_FLAGS, *extra_flags, source]
        proc = subprocess.run(command, cwd=workdir, capture_output=True, text=True)
        if proc.returncode != 0 and standard in STANDARD_DRAFT_NAMES and f"-std={standard}" in proc.stderr:
            # A compiler older than the standard's name knows it by its draft name (gcc 13: ``-std=c2x``)
            command[1] = "-std=" + STANDARD_DRAFT_NAMES[standard]
            proc = subprocess.run(command, cwd=workdir, capture_output=True, text=True)
        if proc.returncode == 0:
            return
        first = next((line for line in proc.stderr.splitlines() if " error" in line), proc.stderr.strip())
        raise RuntimeError(
            f"CPF rendered {name} as text that does not compile, so the form would have been "
            f"served as good and found broken by whoever built it:\n    {first.strip()}"
        )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def device_backend(dialect: cpf_lowering.Dialect) -> contextlib.AbstractContextManager[None]:
    """Generate for ``dialect``'s own GPU backend (:data:`~dace.cpf_lowering.DEVICE_BACKENDS`), not the machine's.

    :param dialect: the dialect being rendered.
    :returns: a context pinning ``compiler.cuda.backend`` for a device dialect; a no-op for a host one.
    """
    backend = cpf_lowering.DEVICE_BACKENDS.get(dialect)
    if backend is None:
        return contextlib.nullcontext()
    return set_temporary("compiler", "cuda", "backend", value=backend)


class Rendering(NamedTuple):
    """A rendered SDFG: its source, and the SDFG that source was generated from.

    The second field is not a convenience. CPF renders a PREPARED COPY -- library nodes expanded
    through renderable implementations, lifetimes demoted -- and preparation can change the
    ARGUMENT LIST: expanding a ``Reduce`` into a map introduces the extent symbol the library node
    had kept to itself, so the entry point takes an argument the original SDFG's ``arglist()``
    never mentions. Calling the rendered code means calling it with THIS SDFG's arglist; the
    original's would silently drop that symbol and run the kernel on an uninitialized extent.

    ``arguments`` is the second half of that: it says what ORDER the rendered signature takes those
    parameters in, which is the arglist's order unless the caller supplied an :class:`EntrySignature`.
    """

    #: The self-contained translation unit; under a device dialect the HOST unit (``<name>.cpp``):
    #: the ``extern "C"`` entry, which only launches.
    code: str
    #: The prepared copy that was rendered. Its ``arglist()`` names the entry point's parameters
    #: and gives their types; ``arguments`` is the ORDER the rendered text declares them in.
    sdfg: SDFG
    #: The entry point's parameter names, in the order the rendered signature takes them. Equal to
    #: ``tuple(sdfg.arglist())`` unless the caller asked for an order of its own, which is exactly
    #: when a consumer that read the arglist instead would call with its arguments shifted.
    arguments: tuple[str, ...]
    #: Under a device dialect, the DEVICE unit (``<name>.hip`` / ``<name>.cu``): the ``__global__``
    #: kernels and the launchers ``code`` calls. Empty under a host dialect.
    device_code: str = ""
    #: What the caller links the units against, in order: the libraries of every environment that only links
    #: (an ``ExternCall``'s archive and its link flags) and of every vendor library the units call
    #: (:data:`~dace.cpf_lowering.VENDOR_LIBRARIES`). Empty when the units need nothing beyond the system's.
    link: tuple[str, ...] = ()
    #: The vendor libraries the units call, by family name (``blas``, ``lapack``, ``fftw``, ``cublas``,
    #: ``cusolver``, ``cufft``, ``hipblas``, ``hipsolver``, ``hipfft``): what a caller that loads libraries by
    #: name has to load for :attr:`link` to resolve (:func:`~dace.cpf_lowering.vendor_families`).
    libraries: tuple[str, ...] = ()
    #: The bytes the unit needs in its workspace, as an arithmetic expression over the entry's scalar
    #: arguments (:class:`~dace.transformation.passes.workspace_carving.CarveTransientsFromWorkspace`); ``'0'``
    #: without a workspace or with nothing placed in it.
    workspace_bytes: str = "0"
    #: Under ``llm_friendly``, short name -> the generated name it stands for (:mod:`dace.codegen.cpf_compact`);
    #: empty otherwise.
    names: tuple[tuple[str, str], ...] = ()
    #: The ``-I`` flags of the vendor libraries the units call whose headers sit off the default search path (a
    #: spack, module or conda OpenBLAS, FFTW3; :func:`vendor_include_flags`): what the caller compiles the units
    #: with. Empty when every header the units name is a system header.
    includes: tuple[str, ...] = ()


def render(
    sdfg: SDFG,
    validate: bool = True,
    language: str = "c++",
    signature: EntrySignature | None = None,
    check_compiles: bool = True,
    isa: ISA = ISA.AUTO,
    hints: str = cpf_lowering.HintDetail.PROOFS.value,
    llm_friendly: bool = False,
    tasklet_labels: bool = False,
    no_boilerplate: bool = False,
    index_helpers: bool = False,
    library_calls: bool = True,
) -> Rendering:
    """Render ``sdfg`` and return the text together with the SDFG it describes.

    :param sdfg: the SDFG to render. Not modified -- a copy is prepared and rendered.
    :param validate: validate the SDFG during code generation.
    :param language: ``'c++'`` (the default, C++20) or ``'c'`` (C23), which build with a bare host
                     compiler, no ``-I``, no libdace, no BLAS; or a device dialect, ``'cuda'`` (nvcc) or
                     ``'hip'`` (hipcc), which renders a host unit and a device unit and adds only the
                     toolkit's own headers. A device entry has the ``'c++'`` prototype, takes device
                     pointers for ``GPU_Global`` arrays (the caller copies to and from the device) and
                     synchronizes the device before it returns.
    :param signature: the entry point's parameter order, and optionally a workspace pair, for a
                      caller whose calling convention is fixed elsewhere (:class:`EntrySignature`).
                      ``None`` keeps CPF's own order (``arglist()``: arrays by name, then scalars by
                      name). The order must name each parameter of the prepared SDFG exactly once.
    :param check_compiles: compile the finished unit before returning it (:func:`compile_check`).
                           Default on: a form that renders clean text and does not compile is
                           served as good and read as good, which is the one failure CPF has no
                           other gate for. Pass ``False`` only where the caller compiles the
                           result itself.
    :param isa: the ISA whose tile functions the tile nodes call (:func:`target_tile_functions`);
                ``AUTO`` is the widest one the host executes.
    :param hints: ``'proofs'`` (the default) comments every loop and map with its whole hint -- class, reason,
                  proof or witness, advice -- and every expansion with the library node it came from;
                  ``'kinds'`` writes one ``// parallel``, ``// sequential`` or ``// unknown`` per loop and map
                  (``// parallel reduction`` and ``// parallel scan`` for those) and nothing else;
                  ``'none'`` writes no loop comment at all (same code).
    :param llm_friendly: respell the host unit under short generated names (:mod:`dace.codegen.cpf_compact`)
                         before it is verified and compiled; the entry point, its parameters and every export keep
                         their names, and :attr:`Rendering.names` maps each short name back. Host dialects only.
    :param tasklet_labels: end each tasklet statement with ``// <tasklet label>``, for a tool that maps the unit's
                           lines (a compiler's line table) back to the SDFG's tasklets. Comments only: same code.
    :param no_boilerplate: render ONE unit the agent edits, without the DaCe runtime scaffolding
                           (:func:`dace.cpf_lowering.no_boilerplate_scope`): no "do not modify" banner and no
                           persistent buffer that outlives a call (what the workspace does not hold, the entry
                           allocates per call). Under a device dialect also no GPU context or stream variables (the
                           default stream, ``nullptr``), no state struct, no ``__cpf_runkernel_*`` launchers,
                           ``device_code`` empty, and every device array the entry allocates placed in the workspace.
    :param index_helpers: reach each array through an ``<array>_idx(...)`` helper and size each allocation through
                          an ``<array>_size(...)`` one, instead of the flat offset written at the access
                          (``x[i * M + j]``) and the size written at the allocation.
    :param library_calls: lower each library node to the vendor library call it has (BLAS, LAPACK, FFT; the
                          default). ``False`` renders every node as loops and comments each with the call it stands
                          for (``library equivalent: cblas_dgemm(...)``); reductions and scans keep their OpenMP
                          lowerings either way.
    :returns: the :class:`Rendering`.
    :raises NotImplementedError: if the SDFG needs anything the dialect's units cannot hold; the
                                 message names the construct.
    :raises RuntimeError: if a finished unit is not self-contained, or does not compile.
    :raises ValueError: if ``language`` is neither, if ``hints`` is not ``'proofs'``, ``'kinds'`` or ``'none'``, or if
                        ``signature`` does not fit the entry
                        (see :class:`EntrySignature`).
    """
    with (
        cpf_lowering.hint_detail_scope(cpf_lowering.HintDetail(hints)),
        cpf_lowering.tasklet_labels_scope(tasklet_labels),
        cpf_lowering.no_boilerplate_scope(no_boilerplate),
        cpf_lowering.index_helpers_scope(index_helpers),
        cpf_lowering.library_calls_scope(library_calls),
    ):
        return render_unit(sdfg, validate, language, signature, check_compiles, isa, llm_friendly)


#: The ISA test CPF writes around its target-specific code paths (the scan rescan, :mod:`dace.cpf_lowering`).
X86_GUARD = "#if defined(__x86_64__) || defined(_M_X64)"
#: One such guarded block: the x86 branch, then the other.
X86_BLOCK = re.compile(re.escape(X86_GUARD) + r"\n(.*?)^#else\n(.*?)^#endif\n", re.DOTALL | re.MULTILINE)


def renders_for_x86(isa: ISA) -> bool:
    """Whether a unit rendered for ``isa`` runs on x86-64: the tile ISA when it names one, else the host."""
    resolved = widest_function_isa() if isa is ISA.AUTO else isa
    if resolved in (ISA.AVX2, ISA.AVX512):
        return True
    if resolved in (ISA.ARM_NEON, ISA.ARM_SVE):
        return False
    return platform.machine().lower() in ("x86_64", "amd64")


def keep_target_path(code: str, x86: bool) -> str:
    """``code`` with each block CPF guards by :data:`X86_GUARD` reduced to the branch of its target: a served
    form runs on one machine, and the other branch is text an agent reads for nothing."""
    return X86_BLOCK.sub(lambda m: m.group(1) if x86 else m.group(2), code)


#: A generator connector local of a tasklet block (``__in1``, ``__inp``, ``__out``, the pointer view ``__arr``):
#: ``T __in1 = v;`` or ``T __out;``, and the assignment ``__out = v;``. The name starts a word: ``priv_out_0 = v;``
#: stores into ``priv_out_0`` and declares no ``_out_0``.
CONNECTOR_DECL = re.compile(
    r"(?P<type>(?:const )?[A-Za-z_][\w:<>, ]*?(?:\*+ ?(?:restrict |__restrict__ )?)?) ?"
    r"(?<!\w)(?P<name>__(?:in|out|arr)\w*|_(?:in|out)_\w+)(?: = (?P<value>.+))?;"
)
CONNECTOR_SET = re.compile(r"(?P<name>__(?:in|out|arr)\w*|_(?:in|out)_\w+) = (?P<value>.+);")
#: A literal or one access to a container (``x``, ``x[e]``, ``*x``, ``*(x)``, ``*(&x)``, ``*(x + e)``).
FLOAT_LITERAL = re.compile(r"\d+\.\d*(?:[eE][-+]?\d+)?")
INT_LITERAL = re.compile(r"\d+")
ACCESS = re.compile(r"\*(?:\(&?(?P<pointer>\w+)(?: \+ .+)?\)|(?P<deref>\w+))|(?P<name>\w+)(?P<index>\[.+\])?")


def closing_bracket(text: str, start: int) -> int | None:
    """The position of the bracket closing the one at ``start`` of ``text``, ``(`` and ``[`` alike."""
    depth = 0
    for position in range(start, len(text)):
        depth += {"(": 1, "[": 1, ")": -1, "]": -1}.get(text[position], 0)
        if depth == 0:
            return position
    return None


def one_group(expression: str) -> bool:
    """Whether ``expression`` is one parenthesized group, ``(a * b)`` but not ``(a) * (b)``."""
    return expression.startswith("(") and closing_bracket(expression, 0) == len(expression) - 1


def grouped(expression: str) -> str:
    """``expression`` as one operand: parenthesized unless it already is one group or one word."""
    return expression if one_group(expression) or re.fullmatch(r"\w+", expression) else f"({expression})"


def known_type(expression: str, types: dict[str, str]) -> str | None:
    """The C type of ``expression`` when it is a literal or one access to a container of ``types``, else ``None``."""
    if FLOAT_LITERAL.fullmatch(expression):
        return "double"
    if INT_LITERAL.fullmatch(expression):
        return "int"
    access = ACCESS.fullmatch(expression)
    if access is None:
        return None
    if access["deref"] is not None:
        return types.get(access["deref"])
    if access["pointer"] is not None:
        return types.get(access["pointer"]) if closing_bracket(expression, 1) == len(expression) - 1 else None
    if access["index"] is not None and closing_bracket(expression, len(access["name"])) != len(expression) - 1:
        return None
    return types.get(access["name"])


def index_view(line: str, name: str, base: str, offset: str) -> str | None:
    """``line`` with each ``name[e]`` of the view ``name = &base[offset]`` written ``base[offset + (e)]``, or
    ``None`` when ``line`` uses ``name`` other than indexed."""
    pieces: list[str] = []
    position = 0
    for found in re.finditer(rf"\b{name}\b", line):
        closed = closing_bracket(line, found.end()) if line[found.end() : found.end() + 1] == "[" else None
        if found.start() < position or closed is None:
            return None
        index = line[found.end() + 1 : closed]
        index = offset if index == "0" else index if offset == "0" else f"{offset} + {grouped(index)}"
        pieces += [line[position : found.start()], f"{base}[{index}]"]
        position = closed + 1
    return "".join(pieces) + line[position:]


def substituted(line: str, name: str, ctype: str, value: str, types: dict[str, str]) -> str | None:
    """``line`` with the connector local ``ctype name = value`` replaced by ``value``, or ``None`` when that could
    change a result: the local converts ``value`` to its type, so the two must have one type, or the line must
    store the local into a destination of that type (a ``double`` one may also accumulate it)."""
    base = " ".join(re.sub(r"\bconst\b|\brestrict\b|\b__restrict__\b|\*", " ", ctype).split())
    if "*" in ctype:
        view = re.fullmatch(r"&(\w+)\[(.+)\]|(\w+)(?: \+ (.+))?", value)
        if view is None or (view[1] is not None and closing_bracket(value, len(view[1]) + 1) != len(value) - 1):
            return None
        array, offset = (view[1], view[2]) if view[1] is not None else (view[3], view[4] or "0")
        return index_view(line, name, array, offset) if types.get(array) == base else None
    value_type = known_type(value, types)
    word = re.compile(rf"\b{name}\b")
    # Only a literal or a plain read may be repeated: anything else is evaluated once.
    if len(word.findall(line)) != 1 and value_type is None:
        return None
    if value_type != base:
        statement = line.strip()
        stored = re.fullmatch(rf"(.+?) = {name};", statement)
        updated = re.fullmatch(
            rf"(.+?) = (?:\1 (?P<op>[-+*&|^]|&&|\|\|) \({name}\)|cpf_m(?:ax|in)_float64\(\1, {name}\));", statement
        )
        # A logical update reads only whether the value is zero, which no conversion changes.
        integral = base != "double" and (
            INT_LITERAL.fullmatch(value) is not None or (updated is not None and updated["op"] in ("&&", "||"))
        )
        if stored is not None:
            if known_type(stored[1], types) != base:
                return None
        elif updated is None or known_type(updated[1], types) != base or not (base == "double" or integral):
            return None
    stored = re.fullmatch(rf"(\s*.+? = ){name};", line)
    if stored is not None:
        return f"{stored[1]}{value};"
    operand = value if value_type is not None else grouped(value)
    # A group of the local alone (not a call's or a cast's parentheses) takes the value's own.
    line = re.sub(rf"(?<![\w)\]])\({name}\)", lambda found: operand, line)
    return word.sub(lambda found: operand, line)


def fold_local(lines: list[str], live: list[int], declared: int, types: dict[str, str], dead: OrderedSet[int]) -> bool:
    """Fold the connector local declared on line ``declared`` into its one using line of the block ``live``."""
    decl = CONNECTOR_DECL.fullmatch(lines[declared].strip())
    if decl is None:
        return False
    name, value = decl["name"], decl["value"]
    word = re.compile(rf"\b{name}\b")
    mentions = [n for n in live if n != declared and word.search(lines[n])]
    sets = [n for n in mentions if CONNECTOR_SET.fullmatch(lines[n].strip()) and lines[n].strip().startswith(name)]
    if (value is None and len(sets) != 1) or (value is not None and sets):
        return False
    source = declared if value is not None else sets[0]
    value = value if value is not None else CONNECTOR_SET.fullmatch(lines[source].strip())["value"]
    uses = [n for n in mentions if n not in sets]
    # A local nothing reads, of a value without a call, computes nothing.
    if not uses and not re.search(r"\w\s*\(", value):
        dead.update((declared, source))
        return True
    if len(uses) != 1 or uses[0] < source or word.search(value):
        return False
    use = uses[0]
    read = OrderedSet(re.findall(r"\b\w+\b", value))
    for n in live:
        if not source < n < use:
            continue
        text = lines[n].strip()
        local = CONNECTOR_DECL.fullmatch(text) or CONNECTOR_SET.fullmatch(text)
        # Only comments, directives and other connector locals the value does not read stand between.
        if not (text.startswith(("//", "#")) or (local is not None and local["name"] not in read)):
            return False
        # An atomic update must not read its own target in the folded value.
        target = re.match(r"[*(&\s]*(\w+)", lines[use])
        if "omp atomic" in text and target is not None and target[1] in read:
            return False
    folded = substituted(lines[use], name, decl["type"], value, types)
    if folded is None:
        return False
    lines[use] = folded
    dead.update((declared, source))
    return True


def collapse_connector_blocks(code: str, types: dict[str, str]) -> str:
    """``code`` with each connector local of a tasklet block (:data:`CONNECTOR_DECL`) replaced by its value in the
    one line that uses it, where :func:`substituted` finds that computes the same, and a block left declaring
    nothing written without its braces: the same expressions in the same order, without lines an agent reads for
    nothing.

    :param types: the C type of each container and accumulator the block names, as the generator spells it.
    """
    lines = code.split("\n")
    depth, pairs = brace_structure(lines)
    dead: OrderedSet[int] = OrderedSet()
    dedent: OrderedSet[int] = OrderedSet()
    for opened, closed in pairs.items():
        inner = list(range(opened + 1, closed))
        flat = all(depth[n] == depth[opened] + 1 and not re.search(r"[{}]", lines[n]) for n in inner)
        if not flat or not any(CONNECTOR_DECL.fullmatch(lines[n].strip()) for n in inner):
            continue
        changed = True
        while changed:
            live = [n for n in inner if n not in dead]
            changed = any(fold_local(lines, live, n, types, dead) for n in live)
        own = [lines[n].strip() for n in inner if n not in dead]
        before = code_line(lines, opened - 1, -1)
        if declares_nothing(own) and not before.startswith("#") and not before.endswith(")"):
            dead.update((opened, closed))
            dedent.update(inner)
    return "\n".join(
        line[4:] if n in dedent and line.startswith("    ") else line for n, line in enumerate(lines) if n not in dead
    )


#: Headers a repeat of which does nothing, under any ``#if``: the include guard of ``<omp.h>`` is part of every
#: implementation. A header like ``<assert.h>`` means something new on each inclusion, so only these qualify.
IDEMPOTENT_INCLUDES = frozenset({"#include <omp.h>"})


def drop_repeated_includes(code: str) -> str:
    """``code`` without an ``#include`` line that repeats one made earlier outside any ``#if`` block: the frame
    includes ``<omp.h>`` again below the preamble's, and a repeat is text an agent reads for nothing. Inside an
    ``#if`` block only a repeat of :data:`IDEMPOTENT_INCLUDES` goes (with the block, when that leaves it empty); a
    header first included inside an ``#if`` block is conditional, so a later one is kept."""
    seen: set[str] = set()
    depth = 0
    kept: list[str] = []
    for line in code.split("\n"):
        stripped = line.strip()
        if stripped.startswith("#if"):
            depth += 1
        elif stripped.startswith("#endif"):
            depth -= 1
            # The block opened on the line kept last holds nothing now
            if kept and kept[-1].strip().startswith("#if"):
                kept.pop()
                continue
        elif stripped.startswith("#include") and stripped in seen and (depth == 0 or stripped in IDEMPOTENT_INCLUDES):
            continue
        elif depth == 0 and stripped.startswith("#include"):
            seen.add(stripped)
        kept.append(line)
    return "\n".join(kept)


#: The top-level lines the frame's and the device unit's file headers both write: constants and size helpers.
FILEHEADER_DEFINITIONS = ("constexpr ", "[[maybe_unused]] static __host__ __device__ consteval ")


def render_unit(
    sdfg: SDFG,
    validate: bool,
    language: str,
    signature: EntrySignature | None,
    check_compiles: bool,
    isa: ISA,
    llm_friendly: bool,
) -> Rendering:
    """:func:`render` under the hint detail already in force."""
    dialect = dialect_for(language)
    if llm_friendly and dialect in cpf_lowering.DEVICE_DIALECTS:
        raise ValueError("llm_friendly respells a host unit; a device dialect's two units are not supported")
    # Before ``prepare`` expands the lifted Reduce and Scan nodes the analysis starts from
    float_flows = [str(flow) for flow in FloatToDiscreteFlow().apply_pass(sdfg, {})]
    # Before ``prepare`` expands an ExternalCall into its nest: what it calls is only visible on the node
    effectful_calls = list(
        dict.fromkeys(
            call.name if not call.symbol or call.symbol == call.name else f"{call.name} ({call.symbol})"
            for call in external_call.external_calls(sdfg)
            if call.has_side_effects(sdfg)
        )
    )
    prepared = copy.deepcopy(sdfg)
    if signature is not None and signature.workspace is not None and signature.workspace_size is not None:
        add_workspace(prepared, signature.workspace, signature.workspace_size)
    target_tile_functions(prepared, isa)
    provenance: dict[str, tuple[str, str]] = {}
    # Under the dialect, because ``prepare`` EXPANDS library nodes and an expansion bakes its
    # tasklet text once and for good. A node that spells its own element transform -- ArgReduce
    # writes ``std::abs`` -- had no way to know which dialect was being rendered and always chose
    # the C++ one, so every argmax over a transformed element failed the C rendering at the
    # self-containment check rather than at anything a caller could act on.
    with cpf_lowering.dialect_scope(dialect), device_backend(dialect):
        # ``prepare`` expands library nodes into loops and tasklets on this throwaway copy; nothing
        # CPF emits reads node.debuginfo, so the inspect.stack() walk behind it is pure overhead. No
        # history either: the first recorded expansion deep-copies the whole copy into ``orig_sdfg``.
        with (
            set_temporary("compiler", "lineinfo", value="none"),
            set_temporary("store_history", value=False),
        ):
            persistent = prepare(prepared, provenance)
    # DACE_* environment variables outrank set_temporary, so a shell that pins the CPU generator to
    # ``legacy`` would silently render through the wrong one -- and the legacy generator emits
    # ``dace::CopyND`` and state-struct accesses that no dialect switch can take back. Refuse.
    with set_temporary("compiler", "cpu", "implementation", value="experimental_readable"), device_backend(dialect):
        selected = Config.get("compiler", "cpu", "implementation")
        if selected != "experimental_readable":
            raise RuntimeError(
                "CPF builds on the readable CPU code generator, but "
                f"compiler.cpu.implementation is pinned to {selected!r} (a DACE_* environment "
                "variable outranks the in-process setting). Unset it to render."
            )
        with cpf_lowering.dialect_scope(dialect):
            with cpf_lowering.provenance_scope(provenance):
                # Same reasoning as the prepare() call above: codegen's own lowering passes (copy
                # lifting, library expansion) add nodes whose debuginfo nothing here reads.
                # The caller's workspace: a host one is laid out now, a device one by the GPU generator after its
                # pipeline, which still adds device buffers (``place_device_transients``).
                request = None
                if signature is not None and signature.workspace is not None and signature.workspace_size is not None:
                    request = cpf_lowering.WorkspaceRequest(signature.workspace, signature.workspace_size)
                    if prepared.arrays[signature.workspace].storage is not dtypes.StorageType.GPU_Global:
                        carving = CarveTransientsFromWorkspace(signature.workspace, signature.workspace_size)
                        request.layout = carving.apply_pass(prepared, {})
                # What the workspace does not hold of the persistent buffers stays allocated across calls; without
                # boilerplate nothing does: a host buffer is the entry's per-call allocation, a device one is carved.
                held: dict[str, dt.Data] = {}
                if not cpf_lowering.no_boilerplate():
                    placed = request.layout.descriptors if request is not None and request.layout is not None else {}
                    held = {name: prepared.arrays[name] for name in persistent if name not in placed}
                # ``ReadableNames`` gave every nested SDFG its function name; ``hash`` would add id suffixes.
                with (
                    set_temporary("compiler", "lineinfo", value="none"),
                    set_temporary("compiler", "unique_functions", value="unique_name"),
                    cpf_lowering.workspace_scope(request),
                    cpf_lowering.persistent_static_scope(held),
                ):
                    objects = codegen.generate_code(prepared, validate=validate)
                refuse_return_containers(prepared)
                workspace_bytes = "0"
                if request is not None and request.layout is not None and request.layout.offsets:
                    workspace_bytes = str(request.layout.size_bytes)
                frame, device = split_units(objects, sdfg.name)
                body = frame.clean_code
                # Type names reach the text from the entry signature and from declarations, neither
                # of which goes through an expression printer, so the rename runs over the whole unit.
                body = cpf_lowering.rewrite_ctypes(body, dialect)
                if dialect in cpf_lowering.DEVICE_DIALECTS:
                    # before the device unit copies the state struct, so both units declare it alike
                    body = cpf_lowering.share_library_handles(body)
                device_body = ""
                if device is not None:
                    # One unit without boilerplate: the kernels sit above the entry and take no state.
                    shared = "" if cpf_lowering.no_boilerplate() else state_struct(body, sdfg.name)
                    device_body = shared + cpf_lowering.rewrite_ctypes(device.clean_code, dialect)
                # Nothing below changes the prepared SDFG, so one argument list serves both uses.
                entry_arglist = prepared.arglist()
                caller_writable = (signature.workspace,) if signature is not None and signature.workspace else ()
                body = qualify_readonly_pointers(body, prepared, sdfg.name, entry_arglist, caller_writable)
                # After the qualifier pass, so each declaration carries the ``const`` CPF decided
                # on before it moves; only the order changes here.
                if signature is not None:
                    body = reorder_entry_parameters(body, sdfg.name, signature.order)
                if dialect is cpf_lowering.Dialect.STANDALONE_C:
                    # ``__restrict__`` is the GNU spelling ``Data.as_arg`` emits because C++ has no
                    # ``restrict`` keyword. C does, and it is the one a C23 unit should carry.
                    body = re.sub(r"\b__restrict__\b", "restrict", body)
                # Last, because the passes above match the DaCe spellings the generator wrote.
                body = cpf_lowering.loop_pragmas_spell_out(body, dialect)
                if dialect in cpf_lowering.DEVICE_DIALECTS:
                    device_body = cpf_lowering.loop_pragmas_spell_out(device_body, dialect)
                    body = cpf_lowering.device_spell_out(body, dialect)
                    device_body = cpf_lowering.respell_vendor_namespaces(
                        cpf_lowering.device_spell_out(device_body, dialect)
                    )
                body = cpf_lowering.respell_vendor_namespaces(body)
                if cpf_lowering.no_boilerplate() and dialect in cpf_lowering.DEVICE_DIALECTS:
                    if dialect is cpf_lowering.Dialect.STANDALONE_CUDA:
                        # nvcc refuses std::complex in a kernel; the entry keeps the caller's std::complex.
                        device_body = cpf_lowering.cuda_std_spell_out(device_body, "")
                    # Both units' file headers define the constants and size helpers; the device part comes first
                    defined = {line for line in device_body.splitlines() if line.startswith(FILEHEADER_DEFINITIONS)}
                    body = "\n".join(line for line in body.splitlines() if line not in defined)
                    body = f"{device_body}\n{body}" if device_body else body
                    device_body = ""
                # Last of all: a pure layout change, so every pass above still sees the generator's text.
                body = compact_blocks(body)
                device_body = compact_blocks(device_body) if device_body else ""
    unit_environments = set(frame.environments)
    if cpf_lowering.no_boilerplate_in_force and device is not None:
        unit_environments |= set(device.environments)
    body, queue_runtime = dynamic_map_runtime(body)
    code = drop_repeated_includes(
        keep_target_path(preamble(body, dialect, unit_environments) + queue_runtime + body, renders_for_x86(isa))
    )
    names: tuple[tuple[str, str], ...] = ()
    if llm_friendly:
        entry_names = tuple(signature.order) if signature is not None else tuple(entry_arglist)
        compacted = cpf_compact.compact(code, prepared, {prepared.name, sdfg.name, *entry_names})
        code, names = compacted.code, tuple(sorted(compacted.names.items()))
    proofs = cpf_lowering.hint_detail() is cpf_lowering.HintDetail.PROOFS
    if proofs:
        commented = cpf_summary.comment_every_loop(code)
        code = cpf_summary.with_summary(
            cpf_summary.note_blas_threads(
                cpf_summary.note_host_loops(
                    cpf_summary.note_forks(
                        cpf_summary.drop_missing_fusion_names(
                            cpf_summary.drop_inner_reductions(cpf_summary.drop_inner_privates(commented))
                        )
                    )
                )
            ),
            (RENDERED_BY,),
            float_flows,
            effectful_calls,
        )
    # The device unit repeats the frame's state struct, whose vendor handles and plans need their declarations.
    device_environments = (set(device.environments) | set(frame.environments)) if device is not None else set()
    device_body, device_queue_runtime = dynamic_map_runtime(device_body)
    device_code = (
        preamble(device_body, dialect, device_environments) + device_queue_runtime + device_body if device_body else ""
    )
    if dialect is cpf_lowering.Dialect.STANDALONE_CUDA:
        # nvcc refuses std::complex in a kernel; the host unit and the lines it shares keep it.
        device_code = cpf_lowering.cuda_std_spell_out(device_code, state_struct(device_code, sdfg.name))
    kinds = cpf_lowering.hint_detail() is cpf_lowering.HintDetail.KINDS
    if kinds:
        code = cpf_summary.comment_every_loop(code, kinds=True)
    if (proofs or kinds) and device_code:
        device_code = cpf_summary.comment_every_loop(device_code, kinds=kinds)
    if proofs:
        # The host legend explains the device unit's loop comments too; only the host unit carries a summary.
        code = with_legend(code, contract_lines(f"{code}\n{device_code}"))
        device_code = with_legend(device_code, contract_lines(device_code, summary=False))
    for unit in filter(None, (code, device_code)):
        verify(unit, sdfg.name, dialect)
        if check_compiles:
            compile_check(
                unit,
                sdfg.name,
                dialect,
                vendor_include_flags(set(frame.environments) | device_environments),
                sve=uses_sve(prepared),
            )
    arguments = tuple(signature.order) if signature is not None else tuple(entry_arglist)
    families = cpf_lowering.vendor_families(code + device_code)
    return Rendering(
        code,
        prepared,
        arguments,
        device_code,
        link_libraries(frame, dialect, code + device_code),
        families,
        workspace_bytes,
        names,
        # only for a library the units call: a node that fell back to loops still names its environment
        vendor_include_flags(set(frame.environments) | device_environments) if families else (),
    )


def link_libraries(frame: CodeObject, dialect: cpf_lowering.Dialect, code: str) -> tuple[str, ...]:
    """The libraries of the frame's environments, by environment name, without those CPF supplies itself. Only
    link-only environments carry any here: the standalone footer refuses every other kind."""
    libraries: list[str] = []
    for vendor in cpf_lowering.vendor_libraries(frame.environments, code, dialect):
        libraries += vendor.link_tokens(code)
    for name in sorted(frame.environments):
        env = get_environment(name)
        if env.__name__ in cpf_lowering.VENDOR_LIBRARIES:
            continue
        provided = cpf_lowering.PROVIDED_ENVIRONMENTS
        if dialect in cpf_lowering.DEVICE_DIALECTS:
            provided = provided | cpf_lowering.DEVICE_PROVIDED_ENVIRONMENTS
        if env.__name__ not in provided:
            libraries += env.cmake_libraries
    return tuple(libraries)


def cpf(
    sdfg: SDFG,
    validate: bool = True,
    language: str = "c++",
    signature: EntrySignature | None = None,
    check_compiles: bool = True,
    isa: ISA = ISA.AUTO,
) -> str:
    """Render ``sdfg`` as one self-contained host translation unit.

    The SDFG is copied first, so neither the lifetime demotions nor the code generator's own
    in-place lowering (library expansion, inlining, explicit copies) is visible to the caller.

    Use :func:`render` instead where the code will actually be CALLED: preparation can add an
    argument, and :class:`Rendering` carries the SDFG that says which.

    :param sdfg: the SDFG to render.
    :param validate: validate the SDFG during code generation.
    :param language: ``'c++'`` (the default) or ``'c'``. A device dialect renders two units, which
                     :func:`render` returns.
    :param signature: the entry point's parameter order and workspace pair; ``None`` keeps CPF's
                      (see :func:`render`).
    :param check_compiles: compile the finished unit before returning it (see :func:`render`).
    :param isa: the ISA of the tile functions (see :func:`render`).
    :returns: the translation unit, defining ``extern "C" void <sdfg.name>(<arglist>)`` in C++ and
              ``void <sdfg.name>(<arglist>)`` in C, whose ABI is the same.
    :raises NotImplementedError: if the SDFG needs anything a single host unit cannot hold; the
                                 message names the construct.
    :raises ValueError: if ``language`` is neither, if ``hints`` is not ``'proofs'``, ``'kinds'`` or ``'none'``, or if
                        ``signature`` does not fit the entry
                        (see :class:`EntrySignature`).
    """
    if dialect_for(language) in cpf_lowering.DEVICE_DIALECTS:
        raise ValueError(f"CPF renders {language!r} as a host and a device unit: call render(), not cpf()")
    rendering = render(
        sdfg, validate=validate, language=language, signature=signature, check_compiles=check_compiles, isa=isa
    )
    return rendering.code
