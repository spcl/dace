# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Premises in canonicalization: how an input contract enters the SDFG, what canonicalization infers, what it rewrites
on the strength of a premise, and how a run checks the premises it relied on.

1. **Declare.** A caller states input contracts (:mod:`dace.premises`: ``assume``, the builtin kinds such as
   ``NONNEGATIVE``, ``BOUNDED``, ``INJECTIVE``) and the symbols it promises nonnegative
   (:func:`~.assume_symbol_constraints.declare_nonnegative_symbols`). Both land as facts in the root SDFG's symbol
   repository; nothing else ever adds a property of input VALUES.
2. **Infer.** :class:`~dace.transformation.passes.analysis.infer_premises.InferPremises` adds the facts the program
   itself implies (extent lower bounds from always-executed accesses, unsigned dtypes). Canonicalization runs it at
   ingest and again at recomposition, once normalization has exposed accesses the frontend form hid. Facts only grow.
3. **Use.** Dependence, bounds and lift analyses read the facts throughout the pipeline. After the pipeline,
   :class:`PremiseRewrites` rewrites code a premise decides: :class:`~.sign_premises.SignPremises` folds sign tests
   and clips, then :class:`~.narrow_index_arrays.NarrowIndexArrays` reads a bounded ``int64`` index array through an
   ``int32`` copy. They run last because the copy hides the original's facts from every pass before.
4. **Check.** :class:`~.assume_symbol_constraints.AssumeSymbolConstraints` (the finish stage) leads the program with
   a guard that aborts when the values passed at the SDFG boundary violate an assumption canonicalization relied on.
"""

from typing import Any

from dace import SDFG
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.canonicalize.premises.narrow_index_arrays import NarrowIndexArrays
from dace.transformation.passes.canonicalize.premises.sign_premises import SignPremises


@transformation.explicit_cf_compatible
class PremiseRewrites(ppl.Pass):
    """The rewrites of the final form a premise decides: sign folding, then index-array narrowing."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        folded = SignPremises().apply_pass(sdfg, {})
        narrowed = NarrowIndexArrays().apply_pass(sdfg, {})
        return int(folded is not None) + int(narrowed is not None) or None


__all__ = ["PremiseRewrites"]
