-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
-- SPDX-License-Identifier: GPL-3.0-or-later
-- Each premise kind of Premises.lean implies the facts that DaCe gives the solver for it. A fact about a symbol is
-- recorded by dace/premises/kinds.py. A fact about a container is stated by `fact_axioms`
-- (dace/transformation/passes/analysis/array_facts.py) and `declared_element_terms` (smt_dependence.py).
--
-- The theorems about containers assume that every index is inside the container: the solver instantiates a fact at
-- the indices the program reads, and the program reads inside its containers.
--
-- Not in CI. Check it by hand after a change of the premises or of the facts, in this folder:
--   lean -o Premises.olean Premises.lean && LEAN_PATH=. lean SolverFacts.lean && rm Premises.olean
-- No output means that every theorem holds.

import Premises

namespace Premise

/-! Symbols -/

theorem small_fact {bound s : Nat} (h : Small bound s) : s < bound := h.2

theorem much_less_facts {bound s n : Nat} (h : MuchLess bound s n) : s < bound ∧ bound ≤ n := h

theorem positive_symbol {s : Int} (h : Positive [s]) : 0 < s := h s (by simp)

theorem nonnegative_symbol {s : Int} (h : Nonnegative [s]) : 0 ≤ s := h s (by simp)

theorem bounded_symbol_low {l s : Int} {hi : Option Int} (h : Bounded (some l) hi [s]) : l ≤ s :=
  (h s (by simp)).1 l rfl

theorem bounded_symbol_high {u s : Int} {lo : Option Int} (h : Bounded lo (some u) [s]) : s ≤ u :=
  (h s (by simp)).2 u rfl

theorem less_than_fact {bound s : Int} (h : LessThan bound s) : s < bound := h

theorem equal_to_fact {value s : Int} (h : EqualTo value s) : s = value := h

theorem not_equal_to_fact {value s : Int} (h : NotEqualTo value s) : s ≠ value := h

/-- The solver gets `divides` and a name for the quotient (`Translator.assumption`). Its remainder is that of `Int`. -/
theorem divisible_by_facts {divisor s : Int} (h : DivisibleBy divisor s) :
    (if divisor = 0 then s = 0 else s % divisor = 0) ∧ ∃ q, s = divisor * q := by
  refine ⟨by simpa [h.1] using h.2, ?_⟩
  exact Int.dvd_of_emod_eq_zero h.2

/-! Containers. `a.getD x 0` is the read `a[x]`. -/

theorem getD_mem {a : List Int} {x : Nat} (hx : x < a.length) : a.getD x 0 ∈ a := by
  simp [List.getD_eq_getElem?_getD, hx]

theorem nodup_getElem {α : Type} {l : List α} (h : l.Nodup) {x y : Nat} (hx : x < l.length) (hy : y < l.length)
    (hne : x ≠ y) : l[x] ≠ l[y] := by
  rcases Nat.lt_or_gt_of_ne hne with hlt | hlt
  · exact List.pairwise_iff_getElem.1 h x y hx hy hlt
  · exact (List.pairwise_iff_getElem.1 h y x hy hx hlt).symm

theorem nodup_reads {a : List Int} (h : a.Nodup) {x y : Nat} (hx : x < a.length) (hy : y < a.length)
    (hne : x ≠ y) : a.getD x 0 ≠ a.getD y 0 := by
  simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hx, List.getElem?_eq_getElem hy, Option.getD_some]
  exact nodup_getElem h hx hy hne

theorem positive_fact {a : List Int} (h : Positive a) {x : Nat} (hx : x < a.length) : 0 < a.getD x 0 :=
  h _ (getD_mem hx)

theorem nonnegative_fact {a : List Int} (h : Nonnegative a) {x : Nat} (hx : x < a.length) : 0 ≤ a.getD x 0 :=
  h _ (getD_mem hx)

theorem bounded_fact_low {l : Int} {hi : Option Int} {a : List Int} (h : Bounded (some l) hi a) {x : Nat}
    (hx : x < a.length) : l ≤ a.getD x 0 := (h _ (getD_mem hx)).1 l rfl

theorem bounded_fact_high {u : Int} {lo : Option Int} {a : List Int} (h : Bounded lo (some u) a) {x : Nat}
    (hx : x < a.length) : a.getD x 0 ≤ u := (h _ (getD_mem hx)).2 u rfl

/-- An `ORDER` fact of width 0. -/
theorem nondecreasing_fact {a : List Int} (h : Nondecreasing a) {x y : Nat} (hxy : x < y) (hy : y < a.length) :
    a.getD x 0 + 0 ≤ a.getD y 0 := by
  have hx : x < a.length := Nat.lt_trans hxy hy
  simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hx, List.getElem?_eq_getElem hy, Option.getD_some,
    Int.add_zero]
  exact List.pairwise_iff_getElem.1 h x y hx hy hxy

/-- `width` is a constant function for a fixed width. -/
theorem disjoint_segments_fact {width : Nat → Int} {a : List Int} (h : DisjointSegments width a) {x y : Nat}
    (hxy : x < y) (hy : y < a.length) : a.getD x 0 + width x ≤ a.getD y 0 := h y hy x hxy

theorem injective_range_fact {l u : Int} {sentinel : Option Int} {a : List Int}
    (h : Injective (some l) (some u) sentinel a) {x : Nat} (hx : x < a.length) :
    some (a.getD x 0) = sentinel ∨ (l ≤ a.getD x 0 ∧ a.getD x 0 ≤ u) := by
  by_cases hs : some (a.getD x 0) = sentinel
  · exact .inl hs
  · have hm : a.getD x 0 ∈ kept sentinel a := by simp only [kept, List.mem_filter]; exact ⟨getD_mem hx, by simpa using hs⟩
    exact .inr ⟨(h.2 _ hm).1 l rfl, (h.2 _ hm).2 u rfl⟩

/-- Two positions of a list that hold one value which the filter keeps give the value twice in the filtered list. -/
theorem filter_nodup_reads (p : Int → Bool) {a : List Int} (h : (a.filter p).Nodup) {x y : Nat} (hxy : x < y)
    (hy : y < a.length) (hp : p (a.getD x 0) = true) : a.getD x 0 ≠ a.getD y 0 := by
  induction a generalizing x y with
  | nil => simp at hy
  | cons z rest ih =>
    obtain ⟨y, rfl⟩ : ∃ k, y = k + 1 := ⟨y - 1, by omega⟩
    have hy' : y < rest.length := by simpa using hy
    cases x with
    | zero =>
      have hz : p z = true := by simpa using hp
      rw [List.filter_cons_of_pos hz, List.nodup_cons] at h
      intro e
      have e' : z = rest.getD y 0 := by simpa using e
      exact h.1 (List.mem_filter.2 ⟨e' ▸ getD_mem hy', hz⟩)
    | succ x =>
      have ht : (rest.filter p).Nodup := by
        by_cases hz : p z = true
        · rw [List.filter_cons_of_pos hz, List.nodup_cons] at h; exact h.2
        · rw [List.filter_cons_of_neg hz] at h; exact h
      simpa using ih ht (Nat.lt_of_succ_lt_succ hxy) hy' (by simpa using hp)

theorem injective_fact {lo hi sentinel : Option Int} {a : List Int} (h : Injective lo hi sentinel a) {x y : Nat}
    (hx : x < a.length) (hy : y < a.length) (hne : x ≠ y) (hs : some (a.getD x 0) ≠ sentinel) :
    a.getD x 0 ≠ a.getD y 0 := by
  intro e
  rcases Nat.lt_or_gt_of_ne hne with hlt | hlt
  · exact filter_nodup_reads _ h.1 hlt hy (by simpa using hs) e
  · exact filter_nodup_reads _ h.1 hlt hx (by rw [← e]; simpa using hs) e.symm

/-- `symbolic.permutation(0, n - 1)`, without a sentinel. -/
theorem permutation_range_fact {a : List Int} (h : Permutation a) {x : Nat} (hx : x < a.length) :
    0 ≤ a.getD x 0 ∧ a.getD x 0 ≤ (a.length : Int) - 1 := by
  have := h.2 _ (getD_mem hx)
  omega

theorem permutation_fact {a : List Int} (h : Permutation a) {x y : Nat} (hx : x < a.length) (hy : y < a.length)
    (hne : x ≠ y) : a.getD x 0 ≠ a.getD y 0 := nodup_reads h.1 hx hy hne

/-- The read `A[r][x]`. In a container of more dimensions, `r` counts the rows along all axes but the last. -/
theorem injective_rows_fact {rows : List (List Int)} (h : InjectiveRows rows) {r s x y : Nat} (hr : r < rows.length)
    (hx : x < (rows.getD r []).length) (hy : y < (rows.getD r []).length) (hrs : r = s) (hne : x ≠ y) :
    (rows.getD r []).getD x 0 ≠ (rows.getD s []).getD y 0 := by
  subst hrs
  exact nodup_reads (h _ (by simp [List.getD_eq_getElem?_getD, hr])) hx hy hne

theorem column_read (rows : List (List Int)) (c : Nat) {x : Nat} (hx : x < rows.length) :
    (column rows c).getD x 0 = (rows.getD x []).getD c 0 := by
  simp [column, List.getD_eq_getElem?_getD, hx]

theorem injective_columns_fact {rows : List (List Int)} (h : InjectiveColumns rows) {x y c d : Nat}
    (hc : c < (rows.headD []).length) (hx : x < rows.length) (hy : y < rows.length) (hcd : c = d) (hne : x ≠ y) :
    (rows.getD x []).getD c 0 ≠ (rows.getD y []).getD d 0 := by
  subst hcd
  rw [← column_read rows c hx, ← column_read rows c hy]
  exact nodup_reads (h c hc) (by simpa [column] using hx) (by simpa [column] using hy) hne

/-- `next` is the solver's `seg[r + 1]`. The program may read `seg[r]` alone at the last `r`: the value past the end is
no value of the program, and `seg[r]` is a choice for which the fact holds too. -/
theorem segment_injective_fact {idx seg : List Int} (h : SegmentInjective idx seg) {r x y : Nat} {next : Int}
    (hr : (r + 1 < seg.length ∧ next = seg.getD (r + 1) 0) ∨ next = seg.getD r 0)
    (hx : x < idx.length) (hy : y < idx.length) (hne : x ≠ y)
    (hx0 : seg.getD r 0 ≤ x) (hx1 : (x : Int) < next) (hy0 : seg.getD r 0 ≤ y) (hy1 : (y : Int) < next) :
    idx.getD x 0 ≠ idx.getD y 0 := by
  rcases hr with ⟨hr, rfl⟩ | rfl
  · have hn := h r (by omega)
    have read : ∀ z : Nat, z < idx.length → seg.getD r 0 ≤ z → (z : Int) < seg.getD (r + 1) 0 →
        z - (seg.getD r 0).toNat < (segment idx seg r).length ∧
        (segment idx seg r).getD (z - (seg.getD r 0).toNat) 0 = idx.getD z 0 := by
      intro z hz h0 h1
      have hlen : z - (seg.getD r 0).toNat < (segment idx seg r).length := by
        simp only [segment, List.length_take, List.length_drop]; omega
      refine ⟨hlen, ?_⟩
      have e : (seg.getD r 0).toNat + (z - (seg.getD r 0).toNat) = z := by omega
      have ht : z - (seg.getD r 0).toNat < (seg.getD (r + 1) 0 - seg.getD r 0).toNat := by omega
      have same : (segment idx seg r)[z - (seg.getD r 0).toNat]? = idx[z]? := by
        rw [segment, List.getElem?_take_of_lt ht, List.getElem?_drop, e]
      rw [List.getD_eq_getElem?_getD (l := segment idx seg r), same, ← List.getD_eq_getElem?_getD]
    obtain ⟨lx, ex⟩ := read x hx hx0 hx1
    obtain ⟨ly, ey⟩ := read y hy hy0 hy1
    rw [← ex, ← ey]
    exact nodup_reads hn lx ly (by omega)
  · omega

/-- Also the fact of a coloring `b`. -/
theorem unique_pairs_fact {a b : List Int} (h : UniquePairs a b) {x y : Nat} (hxa : x < a.length) (hya : y < a.length)
    (hxb : x < b.length) (hyb : y < b.length) (hne : x ≠ y) : a.getD x 0 ≠ a.getD y 0 ∨ b.getD x 0 ≠ b.getD y 0 := by
  by_cases ha : a.getD x 0 = a.getD y 0
  · refine .inr fun hb => ?_
    have hx : x < (a.zip b).length := by simp; omega
    have hy : y < (a.zip b).length := by simp; omega
    simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem, hxa, hya, hxb, hyb, Option.getD_some] at ha hb
    exact nodup_getElem h hx hy hne (by simp [ha, hb])
  · exact .inl ha

end Premise
