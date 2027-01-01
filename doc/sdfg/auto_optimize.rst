.. _opt_auto:

Auto-Optimization Pass (Experimental)
=====================================

Like :ref:`simplify`, auto-optimization is a set of passes applied on an SDFG in a specific order. The goal of this pass
is to provide automatic optimization heuristics. This includes finding parallelism in programs, optimizing common
performance pitfalls (such as excessive allocation/deallocation), finding fast library implementations (e.g., BLAS-optimized
routines for linear algebra operations), and more.

.. warning::
    Auto-optimization depends on the graph and the target platform. As it is still an experimental feature, it is **not** applied
    automatically on every graph and *may break correctness of certain programs*, so use it with caution.


How to trigger auto-optimization
--------------------------------

There are several ways to invoke auto-optimization. First, you can configure it to run on any program in ``.dace.conf``
under :envvar:`optimizer.autooptimize` (or setting the ``DACE_optimizer_autooptimize`` environment variable to ``1``).
Another way to do so is on the ``@dace`` decorator, as shown below:

.. code-block:: python

    import dace

    @dace.program(auto_optimize=True, device=dace.DeviceType.GPU)
    def hello_world(A, B):
        return A @ B


Lastly, it can be triggered on arbitrary SDFGs by calling the auto-optimization pass:

.. code-block:: python

    import dace
    from dace.transformation.auto import auto_optimize as aopt

    opt_sdfg = aopt.auto_optimize(sdfg, dace.DeviceType.CPU)


How to configure auto-optimization
----------------------------------

Auto-optimization is implemented as a :ref:`pass pipeline <pass_pipeline>`: :class:`~dace.transformation.auto.pipeline.AutoOptimizePass`.
Its properties contain the parameters of the optimization, such as the target device, the tile size, or which library
implementations to prefer. Parts of the pipeline can be left out with ``skip``, and every other property of a pass can be
set with ``pass_options``:

.. code-block:: python

    import dace
    from dace.transformation.auto.pipeline import AutoOptimizePass

    pipeline = AutoOptimizePass(
        device=dace.DeviceType.CPU,
        tile_size=64,
        library_blocklist=['MKL'],
        skip={'MoveLoopsIntoMaps'},
        pass_options={'GreedySubgraphFusion.permutations_only': False},
    )
    results = pipeline.apply_pass(sdfg, {})
    print('Tiled maps:', results.get('TileWCRs', 0))

The SDFG is validated once at the end of the pipeline. To find out which pass creates an invalid SDFG, set
``validate_all=True`` to validate it after every pass.

What does the pass contain?
---------------------------

The auto-optimization pipeline includes the following passes, applied in this order:

  * Loop-to-map conversion (auto-parallelization), alternating with :ref:`simplify`:
    :class:`~dace.transformation.auto.parallelization.AutoParallelize`
  * Multi-dimensional map collapse to parallelize across multiple dimensions: :class:`~dace.transformation.auto.parallelization.CollapseMaps`
  * If the device is a GPU, offloading: :class:`~dace.transformation.passes.offloading.offload_to_gpu.OffloadToGPU`.
    Its options, such as ``PrepareForOffloading.host_data``, belong to
    :class:`~dace.transformation.passes.offloading.prepare_for_offloading.PrepareForOffloading`.
  * Greedy subgraph and stencil fusion (fusing contents of maps with common dimensions to reduce data movement):
    :class:`~dace.transformation.auto.fusion.GreedySubgraphFusion` and :class:`~dace.transformation.auto.fusion.StencilFusion`. Both depend on
    :class:`~dace.transformation.auto.fusion.SimplifyAndFuseMaps`, which is applied again whenever the SDFG was modified.
  * Move loops into maps (when memory access pattern permits) in order to increase the granularity of work threads
    perform: :class:`~dace.transformation.auto.parallelization.MoveLoopsIntoMaps`
  * Tiling of maps with write-conflict resolution to reduce atomic operations: :class:`~dace.transformation.auto.wcr_tiling.TileWCRs` (tile
    sizes are configurable via
    :envvar:`optimizer.autotile_size`). Partial parallelism (non-conflicting dimensions) can also be extracted to convert
    atomics to simple updates (configurable in :envvar:`optimizer.autotile_partial_parallelism`, True by default).
  * Set all library nodes to expand to fast implementations
    (:class:`~dace.transformation.auto.library_nodes.SetFastImplementations`): first using the ``fast`` expansion if exists, and then via
    heuristics for choosing the fastest library for the target device (e.g., MKL on CPU if available, CUBLAS on GPU).
  * Disable OpenMP sections (usually increases performance at the expense of reducing parallelism within a state).
  * Move small arrays from heap to stack (threshold is also configurable in :envvar:`optimizer.autotile_size`).
  * Make transient data containers' allocation lifetime :class:`dace.dtypes.AllocationLifetime.Persistent`, if possible. This moves
    allocation and deallocation out of the critical code path and into the SDFG init/exit functions.
  * Specialize known symbolic values to the known constants.
