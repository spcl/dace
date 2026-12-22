.. _torch_dynamo:

PyTorch (TorchDynamo) Frontend
==============================

The TorchDynamo frontend compiles PyTorch modules and functions with DaCe through ``torch.compile``. It captures the
program with TorchDynamo and AOTAutograd, lowers the resulting ATen graph into a DaCe schedule tree, converts that
tree into an SDFG, and compiles the SDFG **once** per set of Dynamo guards. Tensor sizes and strides become DaCe
symbols, so the compiled program is reused for every input shape and layout that satisfies the guards.

.. note::

    Install the frontend with ``pip install dace[ml]``. It requires PyTorch 2.13 or newer.

Usage
-----

.. code-block:: python

    import torch
    import dace.ml

    model = MyModule().eval()
    compiled = dace.ml.compile(model)          # same as torch.compile(model, backend='dace', dynamic=True)

    with torch.no_grad():
        y = compiled(torch.randn(8, 128))       # compiles the SDFG
        y = compiled(torch.randn(13, 128))      # reuses it: the batch size is a symbol

``dace.ml.compile`` can also be used as a decorator on functions. The installed backend is discoverable as
``torch.compile(fn, backend='dace', dynamic=True)``. Options (simplification,
auto-optimization, activation fusion, decomposition overrides, saving the generated SDFGs) are keyword arguments of
:func:`dace.frontend.ml.torch.dynamo.compile`; the backend instance used for a compiled object is available as
``compiled._dace_backend`` and exposes ``last_sdfg`` and ``compile_count``. :func:`dace.ml.sdfg_of` returns the most
recent SDFG of any object compiled with the ``dace`` backend (a ``torch.compile`` result or the one below), so its
``build_folder`` (the generated C++) can be inspected without reaching into the backend.

Inference SDFGs from descriptors
--------------------------------

To build an inference SDFG without running the model first, pass DaCe data descriptors instead of example tensors.
:func:`dace.ml.to_sdfg` captures the module (or function) for those descriptors and returns the SDFG, simplified and
validated but not compiled:

.. code-block:: python

    import dace, dace.ml

    model = MyModule().eval()
    N = dace.symbol('N')
    sdfg = dace.ml.to_sdfg(model, dace.float32[N, 3, 224, 224])   # symbolic batch N

The SDFG's arguments are the ``forward`` parameter names for the inputs, the qualified names of the module's parameters
and buffers (``features_0_weight``, ...), and the user's DaCe symbols (which keep their names) — the same convention a
``@dace.program`` that calls the module uses. Arguments may be DaCe data descriptors (with symbolic sizes), DaCe
symbols or ints for scalar arguments, or torch tensors (metadata only).

``dace.ml.compile`` compiles this SDFG ahead of time when descriptor arguments follow the model, returning a small
callable that runs on torch tensors (binding the module's current parameters at call time) and exposes ``.sdfg``,
``.compiled_sdfg``, and ``.save(path)``:

.. code-block:: python

    compiled = dace.ml.compile(model, dace.float32[N, 3, 224, 224])
    y = compiled(torch.randn(8, 3, 224, 224))     # one compiled SDFG serves every batch size
    compiled.save('model.sdfgz')

Descriptor callables check the captured shapes, strides and symbol relationships before execution, and preserve
the callable's Python arguments and results. Standalone SDFG export rejects shape specializations that require
that callable to enforce them.

``dace.ml.compile`` also accepts a ``torch.export.ExportedProgram``, including one loaded with ``torch.export.load``.
The exported program supplies its parameters, buffers, input constraints and Python call signature.

``dace.ml.DaceModule(module)`` and ``@dace.ml.module`` use the same backend. They retain the original parameters
and buffers, and accept ``inputs_to_skip`` as a list of names in the module's forward signature. Pass
``backward=False`` to run the wrapped module without recording gradients. The earlier wrapper is available from
``dace.frontend.ml.torch.module`` for callers still using its format-specific options.
Use ``append_post_import_hook`` to transform an imported graph and ``append_post_compile_hook`` to inspect the
compiled graph. The same hooks receive forward and backward graphs as AOTAutograd compiles them.

Random operators (training-mode dropout) seed themselves from the symbol ``dace_random_seed``, which every route draws
from torch's generator on each call, so ``torch.manual_seed`` reproduces a run and nothing has to be configured. For a
deterministic SDFG pass ``random_seed=`` to ``to_sdfg``/``compile``, or specialize the symbol yourself; a single node
can be pinned through the ``seed`` property of its library node.

Choosing what is symbolic
-------------------------

With ``dynamic=True`` alone, Dynamo decides which sizes become symbols: sizes that are equal in the first call share
one symbol ("duck shaping"), sizes 0 and 1 are specialized, and the symbols are named ``s0``, ``s1``, .... The
``dynamic_shapes`` argument gives this control to the user, in the vocabulary of ``torch.export``:

.. code-block:: python

    # Everything but the weights is symbolic: each dimension of each argument gets its own symbol (x_dim0, x_dim1, ...)
    compiled = dace.ml.compile(model, dynamic_shapes='all')

    # Named dimensions; strings or torch.export.Dim objects (whose bounds are honored)
    batch = torch.export.Dim('batch', min=2)
    compiled = dace.ml.compile(model, dynamic_shapes={'x': {0: batch, 1: 'seq'}, 'cache': {0: batch, 1: 'cache_len'}})

The specification mirrors the arguments (a dict keyed by argument name or a tuple in positional order; nested lists
and dicts of tensors are mirrored; an integer argument takes a single name). The names become the names of the DaCe
symbols, which matters when the SDFG is used from a ``@dace.program`` or inspected. Dimensions of size 0 or 1 in the
first call stay static under ``'all'`` (PyTorch specializes them and treats size-1 operands as broadcasting), and two
dimensions only share a symbol if the program constrains them to be equal.

Modules inside DaCe programs
----------------------------

A ``torch.nn.Module`` can be called from a ``@dace.program`` directly. The module is captured with TorchDynamo for
the argument types of the call (including symbolic sizes, which keep their names) and nested into the program's SDFG,
so DaCe optimizes across the boundary:

.. code-block:: python

    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3)).eval()
    N = dace.symbol('N')

    @dace.program
    def prog(x: dace.float32[N, 4]):
        return model(x) * 2

Parameters and buffers are passed by reference, so updating them does not require parsing the program again. The
assumptions TorchDynamo made about the module (attribute values such as ``training``, submodule types, global state)
are part of the program's cache: if one changes, the program is parsed and compiled again. The module must be
captured as a single graph (graph breaks raise an error), and the captured graph is an inference graph.

To obtain the captured graph without compiling it, use :func:`dace.frontend.ml.torch.dynamo.capture`, which returns
the ATen graph, the source of every input (argument, parameter, buffer, ...), and TorchDynamo's guards.

When a module is used inside a ``@dace.program`` (or ``capture`` is given a per-argument ``dynamic_shapes``
specification), only the sizes that are symbolic in DaCe are symbolic while tracing: every other dimension is marked
static, so it appears as a plain integer in the captured graph, in the shape guards, and in error messages, while
integer arguments stay symbolic. If TorchDynamo or AOTAutograd cannot trace the module, a
:class:`~dace.frontend.ml.torch.dynamo.CaptureError` is raised whose message states the failing condition with
concrete sizes and your symbol names, followed by the lines of the model's code that led to it; the original exception
is chained as the cause. Set ``TORCHDYNAMO_VERBOSE=1`` to keep PyTorch's full internal stack trace.

How programs are lowered
------------------------

* **Operators.** Composite ATen operators are decomposed (Inductor-style) into a small primitive set. Pointwise
  operators become maps with broadcasting, reductions use the standard-library ``Reduce`` node, matrix products use
  the BLAS ``MatMul`` node, pooling becomes maps, and ``view``/``permute``/``slice``/``expand`` become DaCe views that
  reuse the FakeTensor's strides. Type promotion follows ATen.
  Inference nearest-neighbor upsampling in 1D, 2D and 3D (``aten.upsample_nearest{N}d``, both ``.default`` and ``.vec``)
  is kept intact and lowered to one output-element map, without temporary index tensors or gathers. It honors explicit
  scales, symbolic output sizes and tensor strides. Training uses the autograd decomposition.
* **Library nodes.** Every other ATen operator becomes a library node of :mod:`dace.libraries.torch` (an ``ATenOp``
  whose connectors are named after the operator schema and whose remaining arguments are node properties), so the
  SDFG shows the operator itself and the decision how to implement it is taken when the SDFG is expanded. Convolution
  and dropout have dedicated nodes (``Convolution``, ``NativeDropout``) that offer the implementations of the
  :mod:`dace.libraries.ml` nodes (``pure``, ``cuDNN`` and ``MIOpen`` for convolution; a counter-based Philox generator
  for dropout, seeded per call through the ``dace_random_seed`` symbol). On GPU programs the frontend selects the
  vendor implementations automatically (cuBLAS/cuDNN or rocBLAS/MIOpen, through ``set_fast_implementations``; nothing
  to configure); a specific implementation can still be forced by setting ``implementation`` on a node of the SDFG
  returned by :func:`dace.ml.to_sdfg` before compiling. Operators without any implementation stay in
  the SDFG and raise an error naming the operator when it is expanded; an implementation is added by registering an
  expansion for the node (``dace.library.register_expansion``), without touching the frontend.
* **Batch normalization.** Native, cuDNN and MIOpen ATen batch-normalization variants lower to the same
  ``BatchNormalization`` library node. Its ``pure`` and ``MIOpen`` implementations support inference and training,
  including saved statistics and running-average updates.
* **Fusion.** With ``fuse_activations=True`` on ``dace.ml.compile``/:func:`dace.ml.to_sdfg` (off by default),
  exclusively used convolution results followed by inference batch normalization become a single node. ReLU maps
  following convolution or batch normalization are folded into the preceding node's ``activation`` property.
  MIOpen attempts its fusion API for convolution + optional bias + batch normalization + optional ReLU, and for
  standalone batch normalization + ReLU, falling back to separate calls for unsupported configurations.
  Plan construction does not guarantee a vendor fusion kernel; MIOpen must also compile the plan successfully.
  Softplus is not fused, and activations are never reordered across batch normalization.
  Shared convolution results and observable saved statistics prevent fusion; training batch normalization remains
  separate. Convolution + ReLU continues to use cuDNN/MIOpen fused kernels where supported. Fusion is off by default
  because vendor fusion kernels are not faster in every configuration.
* **Dynamic shapes.** Every symbolic size and stride produced by Dynamo (``s0``, ``s1``, ...) is a DaCe symbol with
  the same name. Non-contiguous inputs therefore do not trigger recompilation either.
* **Control flow.** The higher-order operators ``torch.cond``, ``torch.while_loop``, ``torch._higher_order_ops.scan``
  and ``map`` are lowered to native DaCe control flow (``ConditionalBlock`` and ``LoopRegion``), including loops with
  symbolic trip counts and nested control flow. Plain Python ``if``/``for``/``while`` on tensor values is handled by
  Dynamo itself (a graph break, or an error with ``fullgraph=True``), and a Python ``for`` over a symbolic range is
  unrolled and specialized to the size seen. With ``control_flow=True`` (``dace.ml.compile``, :func:`dace.ml.to_sdfg`,
  :func:`~dace.frontend.ml.torch.dynamo.capture`, or ``DaceBackend(control_flow=True)``; experimental), such control
  flow is captured instead: data-dependent ``if``/``while`` (with ``break``, ``continue``, ``else`` clauses, early
  returns, and branches on ``.item()`` values), ``for`` loops over symbolic ranges and tensors (including strided
  chunk loops such as ``for i in range(0, n, chunk)`` with a ragged last chunk, written into a preallocated buffer
  in place), and, with ``capture_loops='all'``, loops over constant ranges and tensors that Dynamo would unroll
  (e.g., a fixed number of recycling iterations: the SDFG then holds one iteration instead of all of them). The rest
  of the frame is traced as a control-flow graph of blocks, each traced once per combination of the Python values
  it sees; the lowering compiles it into the SDFG with one container per variable, so values passed on unchanged
  cost nothing. Lists, tuples and dicts of tensors, Python constants, cell variables (locals captured by lambdas and
  comprehensions) and module objects may be live across blocks; a ``None`` that becomes a tensor in the second
  iteration (recycling embeddings) is handled by tracing the first iteration separately. ``symbolic_branches=True``
  also turns branches on sizes (``if x.shape[0] > 4``) into control flow instead of guards. Not captured (Dynamo's
  stock behaviour applies, i.e., a graph break or unrolling, and the capture reports the reason in
  ``backend.control_flow.events``): control flow inside ``with`` and ``try`` blocks, loops that grow Python lists or
  dicts per iteration (``chunks.append(...)`` + ``torch.cat``), loops over lists of modules (``nn.ModuleList``;
  layer stacking is a separate feature), data-dependent control flow inside a function called from a captured block,
  generators, conditional expressions whose value stays on the stack (``a if t else b`` as an operand),
  ``nonlocal`` writes, in-place mutation of tensors reached through objects, and tensors whose shape depends on the
  loop counter flowing between iterations. When gradients are required, captured graphs are differentiated by DaCe's
  automatic differentiation into one SDFG with a forward and a backward phase (the forward phase records the branches
  taken and the values the backward phase needs, which PyTorch keeps between the calls). It reverses branches and
  counting loops; loops that exit depending on tensor values cannot be differentiated yet.
* **Outputs.** Output tensors are allocated by torch with the strides torch expects, and the SDFG writes into them
  directly; inputs are passed by pointer without copies.
* **Training.** AOTAutograd separates the forward and backward graphs, and DaCe compiles each to an SDFG.
  PyTorch retains the saved values between calls, so several forward calls may precede their backward calls.
  ``DaceBackend(joint=True)`` can combine compatible partitions into one SDFG with two phases.

  .. code-block:: python

      model = torch.compile(model, backend='dace', dynamic=True)
      loss = criterion(model(x), y)
      loss.backward()

* **Training inside programs.** A ``@dace.program`` that uses modules and returns a scalar loss can be differentiated
  with DaCe's automatic differentiation instead (``dace.autodiff``, which also differentiates control flow such as
  loops in the program). ``dace.ml.training_step(program)`` returns a callable that computes the loss and the
  gradients of the parameters (and of tensor arguments that require gradients) in one SDFG call and accumulates them
  into ``.grad``:

  .. code-block:: python

      @dace.program
      def loss_program(x: dace.float32[N, 8], y: dace.float32[N, 1]):
          difference = model(x) - y
          return np.sum(difference * difference)

      step = dace.ml.training_step(loss_program)
      for x, y in batches:
          optimizer.zero_grad()
          loss = step(x, y)
          optimizer.step()

  ``dace.ml.differentiable(program)`` instead makes a program a differentiable PyTorch function with a forward and a
  backward SDFG (``dace.autodiff.make_backward_pass``): its outputs can feed further PyTorch operations, and
  ``backward()`` runs the backward SDFG, accumulating gradients into the parameters of the modules it uses.

  .. code-block:: python

      block = dace.ml.differentiable(block_program)
      loss = torch.nn.functional.mse_loss(head(block(x)), y)
      loss.backward()

  See ``samples/ml`` for complete examples of both ways of training.

Distributed programs
--------------------

Collectives and point-to-point operations of ``torch.distributed`` become :mod:`dace.libraries.comm` nodes.
TorchDynamo rewrites ``dist.all_reduce``, ``dist.all_gather_into_tensor``, ``dist.reduce_scatter_tensor``,
``dist.all_to_all_single`` and the functional collectives (``torch.distributed._functional_collectives``) into
functional operators, which the frontend lowers to ``Allreduce``, ``Allgather``, ``ReduceScatter``, ``Bcast``,
``Alltoall`` and ``Alltoallv`` nodes; their autograd-aware variants appear in backward graphs. Point-to-point operations
(``isend``, ``irecv``, ``batch_isend_irecv``) are traced when ``TORCHDYNAMO_ENABLE_P2P_COMPILATION=1`` and become
``Isend``/``Irecv``/``Wait`` nodes. ``dist.broadcast``, ``reduce``, ``gather``, ``scatter`` and ``barrier`` cause graph
breaks in TorchDynamo (use the functional ``broadcast`` instead).

The program communicates over the communicators of the PyTorch process groups, which it takes as arguments
(``dace_comm_<group>_<backend>``) and the runtime supplies on every call:

* **GPU tensors** use NCCL (RCCL on ROCm). The NCCL communicator of a group is bootstrapped over the group itself the
  first time a program uses it, so programs run under ``torchrun`` without MPI.
* **CPU tensors** use MPI. The processes must be MPI processes whose ranks equal their ``torch.distributed`` ranks
  (e.g., ``mpirun`` with a ``gloo`` process group initialized from the MPI ranks).

Communication is asynchronous, so independent work runs while it is in flight (``torch.compile`` only overlaps where
the program places its waits, or where Inductor reorders them):

* With MPI, a collective or point-to-point operation starts it, and its ``wait_tensor`` completes it.
  :func:`dace.libraries.comm.schedule.overlap_communication` moves every start, with the work it depends on, ahead of
  other work, and every wait behind the work that does not depend on it. ``DaceBackend(overlap_communication=False)``
  lowers blocking collectives instead.
* With NCCL or RCCL, operations run on the GPU stream of their node: code generation orders their readers after them
  on the device and runs independent work on other streams, as for any other GPU library call. Collectives need no
  wait, and nothing makes the host wait for a stream until the end of the state.

Programs captured with
``capture()`` or exported with ``to_sdfg`` expose the communicator arguments; pass them the handles that
:mod:`dace.libraries.comm.communicators` creates.

Every rank compiles its own program by default. With ``DaceBackend(distributed_compilation=True)``, rank 0 of the
default process group compiles and the other ranks load its build through :func:`dace.sdfg.utils.distributed_compile`
(the same mechanism as ``@dace.program(distributed_compilation=True)``); the ranks must share a file system. A failure on
any rank then raises on every rank, instead of leaving the others waiting in the program's first collective, and a rank
whose program differs from rank 0's (see below) raises as well.

Limitations
-----------

* Dynamo specializes sizes equal to 0 or 1 and unifies equal sizes on the first call ("duck shaping"); a later call
  with a different pattern recompiles. ``dynamic_shapes`` (above) avoids the duck shaping; sizes 0 and 1 remain
  special.
* Data-dependent shapes (``nonzero``, ``.item()``) are not captured.
* TorchDynamo folds ``dist.get_rank()`` into the graph, and the peers of point-to-point operations are constants even
  when the rank is a symbolic argument, so programs whose communication depends on the rank (e.g., ring neighbors)
  compile one SDFG per rank and cannot use distributed compilation.
* ATen operators without an implementation are imported as library nodes and raise an error naming the operator when
  the SDFG is expanded (at compile time); ``extra_decompositions`` and ``native_ops`` can be used to steer the
  decomposition table instead.
