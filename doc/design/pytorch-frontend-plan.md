# Making Dynamo the default PyTorch frontend

The integration reference is `dynamo-frontend` at `c1bbf3c8cd`. The audited merge base with `origin/main` was `e6a067b23a`. Use the current target branch as the merge target and the audited commit as the source of behavior and reproducers.

The public frontend should accept PyTorch programs, produce inspectable SDFGs, and train wherever the corresponding PyTorch AOTAutograd capture works. An operator may be representable before it has a DaCe expansion. Existing DaCe AD use cases have a parity requirement. New differentiation rules, tape designs, and support for additional loop classes in DaCe AD are outside this project. PyTorch is the sole model input and reference implementation. Exclude ONNX and ORT from conversion, execution, fallback, dependencies of the new frontend, fixtures, and comparisons.

## How to build the stack

| Review unit | Base | Independently reviewable result |
| --- | --- | --- |
| PR 1. Basic frontend | Target branch | Opt-in backend, guarded capture, symbol inference, correct tensor layouts, separate AOT forward/backward |
| PR 2. Operator and control-flow coverage | PR 1 | Faithful opaque nodes and explicit effects, broader execution, structured control flow, existing DaCe AD parity |
| PR 3. Public frontend replacement | PR 2 | PyTorch-only install and public API, nested module integration, migration and default switch |

For the extraction, map the audited diff to these units with `git diff --name-status <merge-base>..c1bbf3c8cd`. Start each unit from its parent and bring over implementations **with their tests**, selecting hunks in shared files such as `backend.py`, `importer.py` and `pyproject.toml`. Run each unit in a fresh environment against its parent. This catches accidental dependencies on files that only exist at the top of the original branch. Split an individual numbered task below into its own stacked PR when it needs a different reviewer. Keep vendor kernels, fusion, distributed scheduling, and general DaCe optimizer changes in follow-ups unless a named correctness test needs one. Move such a prerequisite below the first consumer with a minimal core regression.

Across the stack, prefer a direct call to existing DaCe or PyTorch functionality. Add an abstraction when it removes actual duplication or isolates a tested semantic difference. In the PR description, point reviewers to the reused implementation and the regression that accounts for new logic. Keep unrelated refactoring in a separate diff.

The audit baseline was 275 passing and four failing frontend tests, plus 13 passing core DaCe AD tests. The four failures produced correct eager-comparable outputs through fallback and failed the graph-structure assertions. Commit the small new reproducers described below in the PR that fixes each issue. The plan is executable without the audit's temporary files.

## PR 1. Basic frontend

**1. Establish the smallest working backend.** Extract the Dynamo backend entry point, functional FX import, schedule-tree to SDFG conversion, runtime binding, and a small vertical slice of pointwise, view, reduction and matrix operations. Exercise a module with a parameter and buffer through both capture and `torch.compile(fullgraph=True)`. Add a PyTorch-only install path for this backend now so every PR can test in isolation. Port the decomposition configuration without the inert `onnx_fallback` option. Keep the public default switch for PR 3.

**2. Reuse Python frontend symbol inference.** Start with `infer_symbols_from_datadescriptor` in `dace/frontend/python/parser.py`. The Python frontend uses it for call-time binding and for mapping nested SDFG symbols to outer descriptor expressions in `newast.py`. Dynamo training already calls it with `create_datadescriptor` in `training.py`. Use these paths as the implementation examples.

- At capture, preserve user descriptor expressions and shared symbol identities. Use the existing Dynamo symbol translator for ShapeEnv expressions and keep PyTorch ranges, guards and their origins in the existing capture metadata. Equal trace hints alone establish no equality. Preserve the documented meaning of plain string dimension labels.
- Once descriptors are available, use the Python frontend helper to infer bindings. Keep symbol reduction separately testable. Extract the smallest shared operation only if a failing case needs it before an SDFG exists or reveals a gap common to both frontends. A dedicated pass class or a second equation solver needs a concrete use case.
- Inference produces candidate bindings. Check integrality, consistency and residual guards at the boundaries in task 3. An extent of 7 cannot bind an integer `N` in `2*N`. An extent `N+M` needs enough independent information to bind both symbols. Preserve the scope of data-dependent symbols and bindings read only by strides, guards, nested mappings or node properties.
- Extend `tests/symbol_inference_test.py` for shared inference changes. Use the same small table of descriptor cases through the Python and PyTorch entry points to compare bindings and exercise ambiguity, conflicting inputs, zero and singleton dimensions. Keep derived `Dim`, guard enforcement and serialization cases in the Dynamo tests.

**3. Enforce the contract at each boundary.** Lazy Dynamo can recompile a guard miss. A descriptor callable must check applicability before allocating outputs or executing native code. For a nested or serialized raw SDFG, materialize the applicable preconditions in an enforceable form at that boundary, or reject export when they cannot be enforced. Python-only checks disappear on serialization. Cover static axes, ranges, derived equalities, layouts and capture assumptions. Guard relevant module/global specializations, invalidate on change, or reject unsupported standalone specializations. Keep origin information in errors.

**4. Correct input and output layout handling.** Start with `context.py:add_tensor_like`, `dense_strides`, view lowering and `runtime.py:CompiledGraph`. Input layout describes existing storage. Allocation policy for a new output serves a different purpose. Preserve zero and symbolic strides, model the storage offset exactly once, and retain observable view aliasing and legal mutation at the Python boundary. Exercise overlapping reads and reject writes PyTorch rejects.

**5. Make AOTAutograd the training baseline.** Compile its forward and backward partitions separately first. Scope compiler callbacks and saved metadata to the originating AOT compilation. If retaining joint mode, bind both phases to the same compilation identity, including lazy backward compilation. The audited backend indexes queues by generated FX source text. Two different specializations can have identical text and request backward in either order. Ship separate mode as the default until joint mode meets the same tests. Keep joint optimization independently removable.

**PR 1 acceptance**

| Reproducer | Required observation |
| --- | --- |
| Capture `x+1 if x.shape[0] <= 4 else x-1` at batch 3, then call at 5 | Lazy gives eager results for both. Fixed captures either select valid code or fail before execution. Repeat on a saved/reloaded SDFG and, when wired in PR 3, inside a parent program. |
| `N` shared across independent inputs, `[2*N,3]`, bounded root `Dim`, symbolic integer argument | Inspect shapes, free symbols and runtime bindings. Try both bounds, just outside each, an odd extent, conflicting shared sizes, and two valid sizes served by one generic graph. |
| Add one to a `(4,3)` tensor with strides `(0,1)` | All four rows match eager. Use an oversized backing allocation containing distinct values to expose a mistaken contiguous read deterministically. Repeat static and dynamic, transposed, sliced/nonzero-offset, empty and scalar cases. |
| Run `sin` forwards on `(3,4)` and `(5,4)`, then backward on the larger first | Both gradient shapes and values match eager. Parameterize forward/backward order, separate/joint modes offered, interleaved instances and saved-value lifetime. |
| Compile an ordinary trainable block | Compare outputs, input and parameter gradients, buffer updates and two optimizer steps with eager. Verify AOT forward and backward compiler invocations. |

## PR 2. Operator coverage, control flow and AD parity

**6. Make the generic call round-trip faithfully.** Begin in `ops/generic.py`, `importer.py` and `dace/libraries/torch/nodes/aten.py`. Store the qualified overload, bound schema argument and result trees, typed constants/symbolic expressions, and references to tensor connectors. Retain optional positions, list length/order, kwargs/defaults, repeated inputs and output arity. Expose symbol uses to DaCe replacement and free-symbol analysis. Preserve alias/write effects via supported functionalization or explicit ordered dependencies. A native handler that declines an overload variant should be able to request generic import before mutating the graph.

Track three outcomes independently. Did PyTorch capture the call? Did the SDFG validate and round-trip? Did the operator expand and execute? A faithful opaque op succeeds at the second stage and can name its overload on a strict compile failure. In particular, exercise a scalar return, mixed tuple, absent result with an observable effect, a custom mutator wrapped by `auto_functionalized_v2`, and a tensor with a runtime-produced size. For `nonzero`, represent the output extent and its producer explicitly. A fixed-output ABI must reject execution before allocation or use a runtime-sized result path. Preserve a precise capture diagnostic for operators for which PyTorch cannot supply fake metadata.

**7. Grow execution coverage from evidence.** Enumerate installed ATen schemas by overload for a coverage inventory. Run a representative PyTorch OpInfo/sample-input corpus and project custom-op fixtures through the three stages. Report the PyTorch version, sample denominator, first failing stage and reason. Schema enumeration alone cannot establish numerical correctness. Cover forward and AOT-generated backward overloads. Prioritize missing operators that block training and the migration models. Prefer a tested PyTorch decomposition or a native DaCe lowering. For executable PyTorch mode, partition residual supported calls back to the PyTorch dispatcher at a boundary that preserves mutation, RNG, autograd and stream ordering. Report these partitions. Strict single-SDFG export must expose any remaining opaque calls and their execution requirements. Keep standalone export usable without an implicit Python process.

**8. Separate explicit higher-order ops from experimental bytecode capture.** First fix reverse `scan` with the default simplify pipeline. Minimize the faulty graph, identify the pass invalidating the descriptor, and add a pass-level regression alongside the PyTorch test. Exercise `cond`, `while_loop`, `scan`, and `map` with nested bodies, multiple outputs, symbolic trip counts and non-contiguous inputs. For Python CFG capture, isolate version-sensitive code in the existing `cfg/` package. Repair the `ConstDictVariable.user_cls` assumption in the recycling loops and the live-stack handling in the chunking/list-slicer cases. Keep this feature opt-in. Assert graph structure, compile count and fallback events alongside eager numerics.

**9. Choose the gradient route before capture commits to an opaque CFG.** Use ordinary Dynamo/AOTAutograd for PyTorch training. Preserve the existing DaCe AD behavior for explicitly differentiated DaCe programs and the captured CFG subset it already differentiates. Inventory the audited branch's core AD changes against the target and port only the prerequisites for those use cases, with their tests. A missing DaCe AD rule is a routing issue for this frontend.

The current `dace::cfg` transport has a fake implementation and a runtime stub. Passing that same opaque call to the AOT backward compiler cannot recover gradients. For grad-enabled code outside existing DaCe AD coverage, choose an AOT-visible representation before emitting the stub. Use PyTorch-differentiable higher-order ops where supported, or recapture the original callable under stock Dynamo and compile the resulting differentiable regions with AOTAutograd. Preserve `fullgraph` semantics. If stock PyTorch AOT itself rejects the strict graph, expose that limitation. Test the routing choice and both gradients on a case supported by stock PyTorch AOT but outside current DaCe AD. A whole-model eager fallback is insufficient evidence.

**PR 2 acceptance**

- Round-trip the schema fixtures through SDFG JSON, validate, simplify, rename a symbol and reload. Verify `[x]` and `[x,None]` remain distinguishable and a symbol used only in a node property stays bound. Check observable effects by reading a mutated value afterwards. Test pure custom ops with fake kernels and custom ops with registered PyTorch backward formulas.
- For executable operators compare values, dtypes, result structure and observable aliasing against eager over representative shapes, promotion rules, broadcast patterns and devices. Include `rand_like`, dropout and an operator that stays opaque in strict mode. Test seed reproducibility and generator advancement under the documented RNG semantics.
- Run the four existing `tests/torch_dynamo/test_cfg_loops.py` regressions without weakening their structure assertions. A reverse scan must match both carry and stacked output with simplification on and off. Test zero, one and several iterations wherever the upstream operator permits them. Include a deliberately unsupported bytecode case with observable fallback in permissive mode.
- Compare first-order gradients to eager using non-unit upstream gradients, frozen/unused inputs, shared parameters, interleaved forwards and mutation of buffers. Use double-precision `gradcheck` on small smooth examples. For a missing DaCe AD case, compare with stock `torch.compile(backend="aot_eager")` and verify the DaCe backend's AOT backward actually ran. Run the existing DaCe AD tests, including bounded early exits and interleaved tapes.

## PR 3. Replace the public PyTorch entry points

**10. Give the wrappers one Python call contract.** Bind arguments with the original signature and PyTorch pytree utilities. Reconstruct nested results, keyword-only arguments, defaults, singleton tuples, dictionaries, and repeated/aliased outputs. Reuse this binding for descriptor compilation. Preserve updated parameters/buffers by reference and respect mode changes, state dicts, optimizer identity and guards for modules called from `@dace.program`. Raw SDFGs can keep a flat ABI with an explicit mapping. For saved PyTorch exports, add a public `torch.export.ExportedProgram` input path using its graph signature, state, constants, call spec and range constraints. Test a `.pt2` save/load round trip.

**11. Switch the public surface and packaging together.** Make `dace.ml.compile`, `to_sdfg`, and plain nested PyTorch modules use the verified backend. Inventory `DaceModule`, `@dace.ml.module`, selective gradients, transient outputs, and post-import/AD/compile hooks. Map supported public behavior onto the PyTorch implementation. Give retired format-specific options a migration diagnostic. Replace eager legacy imports and broad `ImportError` handling that turns public functions into `None`. Make the default ML install PyTorch-only and update the lockfile, examples, entry point, docs and CI commands together. Core DaCe must still import without PyTorch. Repository-wide removal of independent file-format code is a separate decision.

**PR 3 acceptance**

- Install from the built wheel into a clean environment with the PyTorch frontend extra. Verify named backend discovery in a fresh interpreter, lazy inference/training, descriptor and nested calls, and export reload. Check the resolved dependency set and imports. Repeat a base DaCe import without ML extras.
- Differentially test an MLP, a CNN with batch norm/dropout, an attention or transformer block, and a control-flow model. Use self-contained models without downloads. Compare eager PyTorch forward values, buffers, input/parameter gradients and optimizer updates. Exercise every route that advertises that operation.
- Run frontend tests on the declared minimum PyTorch version and the current supported version. Exercise the Python versions claimed for bytecode capture. Verify non-default PyTorch stream producer → compiled call → consumer with events, views and backward, with event-based synchronization. Run multi-rank checks for distributed features included in the release.
- Promote the default when the audit's wrong-result reproducers, existing capture failures, AOT routing tests, and public API/device tests pass. Record remaining capture-only overloads and upstream limits with a reason. A missing native expansion is compatible with the import goal.

## Running one task

Start a fresh implementation session on the appropriate stack parent with this prompt, replacing the two placeholders. If using a separate worktree, pass the absolute path to this plan from the planning checkout. For larger tasks, run one acceptance case or operator family per session and record the remaining cases in the PR description.

> Implement task **<number>** in **<PR>** from `doc/design/pytorch-frontend-plan.md`. Use `c1bbf3c8cd` as the integration reference. Find the existing implementation and its tests first. Prefer the smallest readable diff that passes the contract tests. Explain any shared helper change or new abstraction in the handoff. Start with the named failing case or contract test, implement through the real entry point, and run the owning PR's relevant acceptance tests plus its parent smoke tests. Keep the PyTorch-only dependency boundary and existing DaCe AD parity. Report changed files, commands, failures or unverified devices, and the next task. Keep fixes for independent tasks in their owning PR.

Use these commands for the baseline on the audited checkout.

```sh
python -m pytest -q tests/torch_dynamo -m 'not gpu and not mpi'
python -m pytest -q tests/autodiff/test_loop_backward.py tests/autodiff/test_two_phase_backward.py tests/autodiff/test_separate_backward.py
```

On a partially extracted stack, run the tests present at that tip. On the complete stack, run both baseline commands, the broader AD parity suite, and the release matrix above.
