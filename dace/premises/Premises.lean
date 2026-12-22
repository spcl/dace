-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
-- The mathematical definitions of DaCe's premise kinds (dace/premises/kinds.py), over finite arrays
-- (lists of integers) and naturals. Every definition is decidable, so `decide` evaluates it on concrete inputs:
-- tests/premises/golden.py uses that to check each kind's Python `holds` against its definition.
-- Core Lean 4 only (no Mathlib): `lean Premises.lean`.

namespace Premise

/-- `small`: `1 <= s < bound`. -/
def Small (bound s : Nat) : Prop := 1 ≤ s ∧ s < bound

/-- `positive`: every entry (or the one value of a symbol) is `> 0`. -/
def Positive (a : List Int) : Prop := ∀ x ∈ a, 0 < x

/-- `nonnegative`: every entry is `>= 0`. -/
def Nonnegative (a : List Int) : Prop := ∀ x ∈ a, 0 ≤ x

/-- `x` lies in `[lo, hi]`, a side that is `none` open. -/
def Within (lo hi : Option Int) (x : Int) : Prop := (∀ l ∈ lo, l ≤ x) ∧ (∀ h ∈ hi, x ≤ h)

/-- `bounded`: every entry (or the one value of a symbol) lies in `[lo, hi]`. -/
def Bounded (lo hi : Option Int) (a : List Int) : Prop := ∀ x ∈ a, Within lo hi x

/-- `less_than`. -/
def LessThan (bound s : Int) : Prop := s < bound

/-- `much_less_than` between a small and a normal-size value: `s < bound <= n`. -/
def MuchLess (bound s n : Nat) : Prop := s < bound ∧ bound ≤ n

/-- `equal_to`. -/
def EqualTo (value s : Int) : Prop := s = value

/-- `not_equal_to`. -/
def NotEqualTo (value s : Int) : Prop := s ≠ value

/-- `divisible_by`, by a divisor that is not zero. -/
def DivisibleBy (divisor s : Int) : Prop := divisor ≠ 0 ∧ s % divisor = 0

/-- `nondecreasing`: a one-dimensional array in order. -/
def Nondecreasing (a : List Int) : Prop := a.Pairwise (· ≤ ·)

/-- `nondecreasing_last_axis`: every row (the last axis) of an array in order. -/
def NondecreasingRows (rows : List (List Int)) : Prop := ∀ r ∈ rows, Nondecreasing r

/-- The entries other than `sentinel`. -/
def kept (sentinel : Option Int) (a : List Int) : List Int := a.filter (fun x => some x != sentinel)

/-- `injective`: the entries other than `sentinel` are pairwise distinct and lie in `[lo, hi]`. -/
def Injective (lo hi sentinel : Option Int) (a : List Int) : Prop :=
  (kept sentinel a).Nodup ∧ Bounded lo hi (kept sentinel a)

/-- Column `c` of a matrix given by its rows. -/
def column (rows : List (List Int)) (c : Nat) : List Int := rows.map (fun r => r.getD c 0)

/-- `injective_first_axis`: the entries of every column are pairwise distinct. -/
def InjectiveColumns (rows : List (List Int)) : Prop := ∀ c, c < (rows.headD []).length → (column rows c).Nodup

/-- `injective_last_axis`: the entries of every row are pairwise distinct. -/
def InjectiveRows (rows : List (List Int)) : Prop := ∀ r ∈ rows, r.Nodup

/-- `permutation`: each of `0, ..., n - 1` once, `n` the length. -/
def Permutation (a : List Int) : Prop := a.Nodup ∧ ∀ x ∈ a, 0 ≤ x ∧ x < a.length

/-- Segment `r` of `idx` cut by the pointers `seg`: `idx[seg[r] .. seg[r + 1])`. -/
def segment (idx seg : List Int) (r : Nat) : List Int :=
  (idx.drop (seg.getD r 0).toNat).take ((seg.getD (r + 1) 0) - (seg.getD r 0)).toNat

/-- `segment_injective`: the entries of `idx` are pairwise distinct within each segment of `seg`. -/
def SegmentInjective (idx seg : List Int) : Prop := ∀ r, r < seg.length - 1 → (segment idx seg r).Nodup

/-- `unique_pairs`: no pair of entries at one position occurs twice. `color_injective` is the same fact: an entry
repeats only at positions of different colors. -/
def UniquePairs (a b : List Int) : Prop := (a.zip b).Nodup

/-- `disjoint_segments`: the segments `[a[x], a[x] + width x)` ascend without overlap. -/
def DisjointSegments (width : Nat → Int) (a : List Int) : Prop :=
  ∀ y, y < a.length → ∀ x, x < y → a.getD x 0 + width x ≤ a.getD y 0

/-- The level of row `r`: how many levels end at or before its position in `order`. -/
def level (order levels : List Int) (r : Int) : Nat :=
  (levels.drop 1).countP (fun p => p ≤ Int.ofNat (order.findIdx (· == r)))

/-- `level_schedule`: `order` cut at `levels` lists each row of the CSR pattern once, every off-diagonal column of a
row in an earlier level. -/
def LevelSchedule (order levels indptr indices : List Int) : Prop :=
  Permutation order ∧ order.length + 1 = indptr.length ∧ Nondecreasing levels ∧ levels.head? = some 0 ∧
  levels.getLast? = some (Int.ofNat order.length) ∧
  ∀ r, r < order.length → ∀ c ∈ segment indices indptr r,
    0 ≤ c ∧ c < order.length ∧ (c = Int.ofNat r ∨ level order levels c < level order levels (Int.ofNat r))

/-- `symmetric_adjacency`: `table` has one row per slot and one column per entity, and `e` lists `f` as often as `f`
lists `e`. A blocked set numbers the entity `p` of block `b` as `b * nproma + p`. -/
def SymmetricAdjacency (table : List (List Int)) : Prop :=
  (∀ r ∈ table, ∀ x ∈ r, 0 ≤ x ∧ x < (table.headD []).length) ∧
  ∀ e, e < (table.headD []).length → ∀ f, f < (table.headD []).length →
    (column table e).count (Int.ofNat f) = (column table f).count (Int.ofNat e)

/-- `symmetric_last_two_axes`, of one matrix: every one along the axes before is symmetric. -/
def SymmetricMatrix (m : List (List Int)) : Prop :=
  ∀ p, p < m.length → ∀ q, q < m.length → (m.getD p []).getD q 0 = (m.getD q []).getD p 0

/-- The C-order index of the grid point `-p`, every axis negated modulo its extent. -/
def negated : List Nat → Nat → Nat
  | [], _ => 0
  | n :: rest, p =>
    let size := rest.foldl (· * ·) 1
    ((n - p / size % n) % n) * size + negated rest (p % size)

/-- `hermitian`, of one row of values with imaginary parts `imag`: `minus` holds the negated points of `plus`, the two
meet only where a point is its own negative, and the value there is real. -/
def Hermitian (grid : List Nat) (plus minus : List Nat) (imag : List Int) : Prop :=
  plus ≠ [] ∧ (∀ p ∈ plus, p < grid.foldl (· * ·) 1) ∧ minus = plus.map (negated grid) ∧
  (plus ++ ((plus.zip minus).filter (fun g => g.1 != g.2)).map (·.2)).Nodup ∧
  ∀ g ∈ (plus.zip minus).zip imag, g.1.1 = g.1.2 → g.2 = 0

/-- `zero_tail`: in every row, every entry after a zero is zero. -/
def ZeroTail (rows : List (List Int)) : Prop := ∀ r ∈ rows, r.Pairwise (fun x y => x = 0 → y = 0)

instance (bound s : Nat) : Decidable (Small bound s) := by unfold Small; infer_instance
instance (a : List Int) : Decidable (Positive a) := by unfold Positive; infer_instance
instance (a : List Int) : Decidable (Nonnegative a) := by unfold Nonnegative; infer_instance
instance (lo hi : Option Int) (x : Int) : Decidable (Within lo hi x) := by unfold Within; infer_instance
instance (lo hi : Option Int) (a : List Int) : Decidable (Bounded lo hi a) := by unfold Bounded; infer_instance
instance (bound s : Int) : Decidable (LessThan bound s) := by unfold LessThan; infer_instance
instance (bound s n : Nat) : Decidable (MuchLess bound s n) := by unfold MuchLess; infer_instance
instance (value s : Int) : Decidable (EqualTo value s) := by unfold EqualTo; infer_instance
instance (value s : Int) : Decidable (NotEqualTo value s) := by unfold NotEqualTo; infer_instance
instance (divisor s : Int) : Decidable (DivisibleBy divisor s) := by unfold DivisibleBy; infer_instance
instance (a : List Int) : Decidable (Nondecreasing a) := by unfold Nondecreasing; infer_instance
instance (rows : List (List Int)) : Decidable (NondecreasingRows rows) := by unfold NondecreasingRows; infer_instance
instance (lo hi sentinel : Option Int) (a : List Int) : Decidable (Injective lo hi sentinel a) := by unfold Injective; infer_instance
instance (rows : List (List Int)) : Decidable (InjectiveColumns rows) := by unfold InjectiveColumns; infer_instance
instance (rows : List (List Int)) : Decidable (InjectiveRows rows) := by unfold InjectiveRows; infer_instance
instance (a : List Int) : Decidable (Permutation a) := by unfold Permutation; infer_instance
instance (idx seg : List Int) : Decidable (SegmentInjective idx seg) := by unfold SegmentInjective; infer_instance
instance (a b : List Int) : Decidable (UniquePairs a b) := by unfold UniquePairs; infer_instance
instance (width : Nat → Int) (a : List Int) : Decidable (DisjointSegments width a) := by unfold DisjointSegments; infer_instance
instance (order levels indptr indices : List Int) : Decidable (LevelSchedule order levels indptr indices) := by unfold LevelSchedule; infer_instance
instance (table : List (List Int)) : Decidable (SymmetricAdjacency table) := by unfold SymmetricAdjacency; infer_instance
instance (m : List (List Int)) : Decidable (SymmetricMatrix m) := by unfold SymmetricMatrix; infer_instance
instance (grid plus minus : List Nat) (imag : List Int) : Decidable (Hermitian grid plus minus imag) := by unfold Hermitian; infer_instance
instance (rows : List (List Int)) : Decidable (ZeroTail rows) := by unfold ZeroTail; infer_instance

example : Small 64 3 := by decide
example : ¬ Small 64 64 := by decide
example : MuchLess 64 3 128 := by decide
example : Permutation [2, 0, 1] := by decide
example : ¬ Injective none none none [1, 2, 1] := by decide

end Premise
