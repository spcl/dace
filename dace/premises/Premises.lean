-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
-- The mathematical definitions of DaCe's built-in premise kinds (dace/premises/builtin.py), over finite arrays
-- (lists of integers) and naturals. Every definition is decidable, so `decide` evaluates it on concrete inputs:
-- tests/premises/golden.py uses that to check each kind's Python `holds` against its definition.
-- Core Lean 4 only (no Mathlib): `lean Premises.lean`.

namespace Premise

/-- `small`: `1 <= s < bound`. -/
def Small (bound s : Nat) : Prop := 1 ≤ s ∧ s < bound

/-- `s << n` between a small and a normal-size symbol: `s < bound <= n`. -/
def MuchLess (bound s n : Nat) : Prop := s < bound ∧ bound ≤ n

/-- `positive`: every entry (or the one value of a symbol) is `> 0`. -/
def Positive (a : List Int) : Prop := ∀ x ∈ a, 0 < x

/-- `nonnegative`: every entry is `>= 0`. -/
def Nonnegative (a : List Int) : Prop := ∀ x ∈ a, 0 ≤ x

/-- `nondecreasing` (one row; a higher-rank array satisfies it row by row along its last axis). -/
def Nondecreasing (a : List Int) : Prop := a.Pairwise (· ≤ ·)

/-- `injective`: the entries are pairwise distinct. -/
def Injective (a : List Int) : Prop := a.Nodup

/-- `permutation`: each of `0, ..., n - 1` once, `n` the length. -/
def Permutation (a : List Int) : Prop := a.Nodup ∧ ∀ x ∈ a, 0 ≤ x ∧ x < a.length

/-- `bounded lo hi`: every entry lies in `[lo, hi]`. -/
def Bounded (lo hi : Int) (a : List Int) : Prop := ∀ x ∈ a, lo ≤ x ∧ x ≤ hi

/-- Segment `r` of `idx` cut by the pointers `seg`: `idx[seg[r] .. seg[r + 1])`. -/
def segment (idx seg : List Int) (r : Nat) : List Int :=
  (idx.drop (seg.getD r 0).toNat).take ((seg.getD (r + 1) 0) - (seg.getD r 0)).toNat

/-- `segment_injective`: the entries of `idx` are pairwise distinct within each segment of `seg`. -/
def SegmentInjective (idx seg : List Int) : Prop := ∀ r, r < seg.length - 1 → (segment idx seg r).Nodup

/-- `csr`: row pointers start at 0 and do not decrease; column indices are distinct within each row. -/
def Csr (ptr idx : List Int) : Prop := ptr.head? = some 0 ∧ Nondecreasing ptr ∧ SegmentInjective idx ptr

/-- `relation`: the stated comparison itself, a decidable proposition over the symbols' values. -/
def Relation (p : Prop) [Decidable p] : Prop := p

instance (bound s : Nat) : Decidable (Small bound s) := by unfold Small; infer_instance
instance (bound s n : Nat) : Decidable (MuchLess bound s n) := by unfold MuchLess; infer_instance
instance (a : List Int) : Decidable (Positive a) := by unfold Positive; infer_instance
instance (a : List Int) : Decidable (Nonnegative a) := by unfold Nonnegative; infer_instance
instance (a : List Int) : Decidable (Nondecreasing a) := by unfold Nondecreasing; infer_instance
instance (a : List Int) : Decidable (Injective a) := by unfold Injective; infer_instance
instance (a : List Int) : Decidable (Permutation a) := by unfold Permutation; infer_instance
instance (lo hi : Int) (a : List Int) : Decidable (Bounded lo hi a) := by unfold Bounded; infer_instance
instance (idx seg : List Int) : Decidable (SegmentInjective idx seg) := by unfold SegmentInjective; infer_instance
instance (ptr idx : List Int) : Decidable (Csr ptr idx) := by unfold Csr; infer_instance

example : Small 64 3 := by decide
example : ¬ Small 64 64 := by decide
example : MuchLess 64 3 128 := by decide
example : Permutation [2, 0, 1] := by decide
example : ¬ Injective [1, 2, 1] := by decide
example : Csr [0, 2, 3] [4, 1, 4] := by decide
example : ¬ Csr [0, 2, 3] [4, 4, 1] := by decide

end Premise
