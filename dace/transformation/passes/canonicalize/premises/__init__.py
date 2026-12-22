# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Premises in canonicalization: how an input contract enters the SDFG, what canonicalization infers, what it rewrites
on the strength of a premise, and how a run checks the premises it relied on.

1. **Declare.** A caller states input contracts (:mod:`dace.premises`: ``assume``, the builtin kinds such as
   ``NONNEGATIVE``, ``BOUNDED``, ``INJECTIVE``) and the symbols it promises nonnegative
   (:func:`~.assume_symbol_constraints.declare_nonnegative_symbols`). Both land as facts in the root SDFG's symbol
   repository. A parallel map declares too: :class:`~.declare_map_premises.DeclareMapPremises` records that the index
   array of a plain store ``X[idx[i]] = v`` is injective over the map's range. Nothing else adds a property of input
   VALUES.
2. **Infer.** :class:`~dace.transformation.passes.analysis.infer_premises.InferPremises` adds the facts the program
   itself implies (extent lower bounds from always-executed accesses, unsigned dtypes). Canonicalization runs it at
   ingest and again at recomposition, once normalization has exposed accesses the frontend form hid. Facts only grow.
3. **Use.** Dependence, bounds and lift analyses read the facts throughout the pipeline. Swept index arrays are
   narrowed in CPU specialization
   (:class:`~dace.transformation.passes.cpu_specialization.narrow_index_arrays.NarrowIndexArrays`).
4. **Check.** :class:`~.assume_symbol_constraints.AssumeSymbolConstraints` (the finish stage) leads the program with
   a guard that aborts when the values passed at the SDFG boundary violate an assumption canonicalization relied on.
"""
