<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# 14: contractions, one einsum recognizer

## Normal form

A loop or map nest computing `C[out] (+)= prod(A_k[idx_k])` over a set of summed indices becomes ONE `Einsum` node
(beta 0 or 1 from the zero-prior analysis). Everything else is a PROPERTY of that einsum that library expansion
(`SpecializeEinsum`, `dace/libraries/blas/nodes/einsum.py`) reads to pick Gemm, Gemv, Dot, Symm, Syrk/Syr2k,
Transpose, TensorTranspose or BatchedMatMul. Solves and factorizations are not contractions and stay a small separate
linear-algebra recognizer.

## Members today

| Pass | File (lines) | Where | Case |
|---|---|---|---|
| LoopToEinsum | `idiom_recognition/loop_to_einsum.py` (1,240) | `recognize.py:67`, `:74` (gathered, GPU) | scalar contraction nest; transpose nest; gathered guarded products to BatchedMatMul |
| NestToContraction | `idiom_recognition/nest_to_contraction.py` (719) | `recognize.py:67` | a nest AROUND a contraction library node (map of gemms, loop of dots) |
| LiftEinsum | `dace/transformation/dataflow/lift_einsum.py` (430 before 14-M) | `pipeline.py:970` | a map+WCR dataflow pattern to Einsum (absorbed and deleted by 14-M) |
| LoopToTranspose | `idiom_recognition/loop_to_transpose.py` (351) | `recognize.py:67` | pure permutation nest |
| LoopToSymm | `idiom_recognition/loop_to_symm.py` (258) | `recognize.py:62` | symmetric matrix multiply |
| LoopToRankKUpdate | `idiom_recognition/loop_to_rank_k_update.py` (241) | `recognize.py:62` | Syrk / Syr2k |
| LoopToSymmetrize | `idiom_recognition/loop_to_symmetrize.py` (1,131) | `pipeline.py:664`, `recognize.py:63` | in-place triangular symmetrization |
| FuseElementwiseIntoGemv | `idiom_recognition/fuse_elementwise_into_gemv.py` (161) | `pipeline.py:997` | gemv over an elementwise map's private matrix |
| LoopToTriangularSolve | `idiom_recognition/loop_to_triangular_solve.py` (174) | `recognize.py:62` | forward/back substitution (linear algebra, not einsum) |
| LoopToGetrfNoPivot | `idiom_recognition/loop_to_getrf_nopivot.py` (132) | `recognize.py:62` | no-pivot LU (linear algebra) |
| LiftInv | `idiom_recognition/lift_inv.py` (265) | `pipeline.py:680` | deleted by task 01 |

About 4,800 lines.

## Design

**Analysis** `contraction_of(nest) -> Contraction | None`: the output access, the input accesses with their index
functions (affine in the nest variables), the summed indices (those not in the output), the zero-prior state of the
output (`zero_prior.py`), and the guard if any. `nest_to_contraction.py` already has the dataclasses (`Axis`,
`Point`, `Operand`, `Contraction`, `BodyMatcher`): promote them to the shared analysis. A nest around a library node
is the same analysis with the node's own contraction as the body (NestToContraction's case): compose the two
index maps.

**Properties instead of passes** (read by `SpecializeEinsum`, each a predicate on `Contraction` plus a premise
or a run-time check where needed):

| Property | Today's pass | Expansion picks |
|---|---|---|
| pure permutation, no sum | LoopToTranspose | Transpose / TensorTranspose |
| one operand symmetric (declared, or read through `A[i,j]` and `A[j,i]` with equal results) | LoopToSymm | Symm |
| `C += A A^T` or `A B^T + B A^T` into a triangle | LoopToRankKUpdate | Syrk / Syr2k |
| batch index shared by all operands and the output | BatchGatheredProducts (deleted), gathered LoopToEinsum | BatchedMatMul |
| elementwise producer feeding one operand | FuseElementwiseIntoGemv | fuse at expansion or keep as a fusion case of task 19 |

LoopToSymmetrize writes `A[j,i] = A[i,j]` over a triangle: that is a copy with a permuted index (Transpose into the
other triangle), not a product. Express it as the transpose row restricted to a triangle, or keep it as a node and
move it out of this family.

**Linear algebra** (TriangularSolve, GetrfNoPivot): one `idiom_recognition/linear_algebra.py` with two rows. They run
BEFORE the einsum lift (the comment in `recognize.recognizers()`: the einsum would take the inner product out of the nest).

## Tickets

Tickets follow the templates in [02-how-to-fuse-passes.md](02-how-to-fuse-passes.md#ticket-templates-families-10-19-refer-to-these); commands are in [00-agent-guide.md](00-agent-guide.md). One ticket = one commit. Line numbers are at extended 93f218374c: search for the quoted call if they moved.

**14-A** (template A): move the dataclasses `Axis`, `Point`, `Operand`, `Contraction`, `BodyMatcher` from
`idiom_recognition/nest_to_contraction.py` into new `idiom_recognition/contraction.py`; `nest_to_contraction.py`
imports them. Add `def contraction_of(nest: LoopRegion | nodes.MapEntry) -> Contraction | None` covering scalar bodies
(LoopToEinsum's matcher) and library-node bodies (NestToContraction's). Tests: the programs of
`tests/canonicalize/*einsum*_test.py` and the NestToContraction tests (`grep -rln NestToContraction tests`).

**14-B**: predicates on `Contraction`: `is_permutation`, `symmetric_operand`, `rank_k_update`, `shared_batch_axis`.
`SpecializeEinsum` reads them to pick Transpose / Symm / Syrk / Syr2k / BatchedMatMul. One test per predicate: the
einsum built from the member's test program expands to the node the member produced.

**14-S1 .. 14-S6** (template S), each removes one lift pass from `recognize.py`:
LoopToTranspose (`:67`), LoopToRankKUpdate (`:62`), LoopToSymm (`:62`), FuseElementwiseIntoGemv (`pipeline.py:997`,
becomes a fusion case: coordinate with task 19), NestToContraction (`:67`), LoopToEinsum last (`:67`, `:74`).
Same positional-index warning as task 12.

**14-L**: `idiom_recognition/linear_algebra.py` with LoopToTriangularSolve and LoopToGetrfNoPivot as two rows,
still BEFORE the einsum lift. **14-Y**: DONE (b): `LoopToSymmetrize` is not a contraction row; it moved out of this family to
`canonicalize/symmetrize.py` as `LiftSymmetrize` (same two call sites, same behavior). A triangular in-place
`X[j,i] = X[i,j]` never yields a `Contraction` (`contraction_of` refuses the triangular bound and the self-feed, the
single non-accumulating operand is no product), and a whole-array `ij->ji` transpose is a different computation from
mirroring one triangle (they agree only on already-symmetric input), so the transpose row cannot cover it. The
`pairs=True` pair-sum fold is a sum reassociation with run-time symmetry checks, likewise no contraction property.
**14-M**: owner-approved absorption moved the fused-map `LiftEinsum` behavior into `LiftContractions(after_fusion=...)`
and deleted the old transformation and public export. Free symbolic alpha, outer products, CPU `per_slice`, zero-fill
folding, and ordering behavior are covered by the original numerical and structural tests.

## Done when

One `LiftContractions` recognizer plus `linear_algebra.py`, members deleted, every member test passes through
`canonicalize` and still finds the BLAS node after expansion, sweep: same library nodes after expansion per kernel,
equal outputs.
