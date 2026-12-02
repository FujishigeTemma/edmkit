import Mathlib

/-!
# Finite probability spaces and fibre-wise conditional expectation

Everything in `DESIGN.md` §4 is stated on a finite probability space:
a finite sample space `Ω` with weights `p ω ≥ 0`, `∑ ω, p ω = 1`.

Conditional expectation of `f` given a "conditioning variable" `w : Ω → W`
is the `p`-weighted average of `f` over the fibre `{ω' | w ω' = w ω}`.
On a fibre of mass zero the formula divides by `0`, which Lean evaluates to `0`;
this choice is harmless, because every hypothesis below is required only on the
support (`0 < p ω`), and every conclusion is an expectation, which ignores
null points.
-/

open Finset

namespace Response

/-- A finite probability space: nonnegative weights summing to one. -/
structure FinProb (Ω : Type*) [Fintype Ω] where
  p : Ω → ℝ
  nonneg : ∀ ω, 0 ≤ p ω
  sum_one : ∑ ω, p ω = 1

variable {Ω : Type*} [Fintype Ω] (P : FinProb Ω)

/-- Expectation `E[f] = ∑ ω, p ω * f ω`. -/
def E (f : Ω → ℝ) : ℝ := ∑ ω, P.p ω * f ω

variable {W : Type*} [DecidableEq W]

/-- Mass of the fibre `{w = a}`. -/
def mass (w : Ω → W) (a : W) : ℝ := ∑ ω ∈ univ.filter (fun ω => w ω = a), P.p ω

/-- `E[f | w = a]`: weighted average of `f` over the fibre `{w = a}` (`0` on a null fibre). -/
noncomputable def cmean (f : Ω → ℝ) (w : Ω → W) (a : W) : ℝ :=
  (∑ ω ∈ univ.filter (fun ω => w ω = a), P.p ω * f ω) / mass P w a

/-- The conditional expectation `E[f | w]`, as a random variable. -/
noncomputable def condExp (f : Ω → ℝ) (w : Ω → W) : Ω → ℝ := fun ω => cmean P f w (w ω)

/-- The residual `v = x − E[x | w]`. -/
noncomputable def resid (x : Ω → ℝ) (w : Ω → W) : Ω → ℝ := fun ω => x ω - condExp P x w ω

/-- The conditional variance `Var(x | w) = E[(x − E[x|w])² | w]`. -/
noncomputable def condVar (x : Ω → ℝ) (w : Ω → W) : Ω → ℝ :=
  condExp P (fun ω => resid P x w ω ^ 2) w

/-- The estimand `θ = E[v·y] / E[v²]` with `v = x − E[x|w]` (DESIGN.md §1). -/
noncomputable def theta (x y : Ω → ℝ) (w : Ω → W) : ℝ :=
  E P (fun ω => resid P x w ω * y ω) / E P (fun ω => resid P x w ω ^ 2)

/-! ### Elementary facts about `E` -/

lemma E_add (f g : Ω → ℝ) : E P (fun ω => f ω + g ω) = E P f + E P g := by
  simp [E, mul_add, sum_add_distrib]

lemma E_sub (f g : Ω → ℝ) : E P (fun ω => f ω - g ω) = E P f - E P g := by
  simp [E, mul_sub, sum_sub_distrib]

lemma E_const_mul (c : ℝ) (f : Ω → ℝ) : E P (fun ω => c * f ω) = c * E P f := by
  unfold E
  rw [mul_sum]
  exact sum_congr rfl (fun _ _ => by ring)

lemma E_zero : E P (fun _ => (0 : ℝ)) = 0 := by simp [E]

lemma E_const (c : ℝ) : E P (fun _ => c) = c := by
  unfold E
  rw [← sum_mul, P.sum_one, one_mul]

/-- Expectations only see the support of `p`. -/
lemma E_congr_ae {f g : Ω → ℝ} (h : ∀ ω, 0 < P.p ω → f ω = g ω) : E P f = E P g := by
  unfold E
  refine sum_congr rfl (fun ω _ => ?_)
  rcases (P.nonneg ω).lt_or_eq with hp | hp
  · rw [h ω hp]
  · rw [← hp, zero_mul, zero_mul]

/-- Split an expectation into the fibres of `w`. -/
lemma E_eq_sum_fibres (w : Ω → W) (F : Ω → ℝ) :
    E P F = ∑ a ∈ univ.image w, ∑ ω ∈ univ.filter (fun ω => w ω = a), P.p ω * F ω :=
  (sum_fiberwise_of_maps_to (fun ω _ => mem_image_of_mem w (mem_univ ω)) _).symm

/-- `mass · cmean` recovers the fibre sum, including on null fibres. -/
lemma mass_mul_cmean (f : Ω → ℝ) (w : Ω → W) (a : W) :
    mass P w a * cmean P f w a = ∑ ω ∈ univ.filter (fun ω => w ω = a), P.p ω * f ω := by
  unfold cmean
  by_cases h : mass P w a = 0
  · have hz : ∀ ω ∈ univ.filter (fun ω => w ω = a), P.p ω = 0 :=
      (sum_eq_zero_iff_of_nonneg (fun ω _ => P.nonneg ω)).1 h
    rw [h, zero_mul]
    symm
    exact sum_eq_zero (fun ω hω => by rw [hz ω hω, zero_mul])
  · exact mul_div_cancel₀ _ h

/-- **Defining property of conditional expectation** (no positivity assumption needed):
for every test function `φ` of `w`, `E[φ(w) · E[f|w]] = E[φ(w) · f]`. -/
theorem E_mul_condExp (φ : W → ℝ) (f : Ω → ℝ) (w : Ω → W) :
    E P (fun ω => φ (w ω) * condExp P f w ω) = E P (fun ω => φ (w ω) * f ω) := by
  rw [E_eq_sum_fibres P w, E_eq_sum_fibres P w]
  refine sum_congr rfl (fun a _ => ?_)
  calc ∑ ω ∈ univ.filter (fun ω => w ω = a), P.p ω * (φ (w ω) * condExp P f w ω)
      = ∑ ω ∈ univ.filter (fun ω => w ω = a), P.p ω * (φ a * cmean P f w a) := by
        refine sum_congr rfl (fun ω hω => ?_)
        rw [condExp, (mem_filter.1 hω).2]
    _ = φ a * (mass P w a * cmean P f w a) := by
        rw [← sum_mul, mass]; ring
    _ = ∑ ω ∈ univ.filter (fun ω => w ω = a), P.p ω * (φ (w ω) * f ω) := by
        rw [mass_mul_cmean, mul_sum]
        refine sum_congr rfl (fun ω hω => ?_)
        rw [(mem_filter.1 hω).2]; ring

/-- The residual `x − E[x|w]` is orthogonal to every function of `w`. -/
theorem E_mul_resid (φ : W → ℝ) (x : Ω → ℝ) (w : Ω → W) :
    E P (fun ω => φ (w ω) * resid P x w ω) = 0 := by
  have h : E P (fun ω => φ (w ω) * resid P x w ω) =
      E P (fun ω => φ (w ω) * x ω) - E P (fun ω => φ (w ω) * condExp P x w ω) := by
    rw [← E_sub]; congr 1; funext ω; simp only [resid]; ring
  rw [h, E_mul_condExp, sub_self]

/-- `E[ε | z] = 0` on the support implies `E[φ(z) · ε] = 0` for every test function `φ`. -/
theorem E_mul_eq_zero_of_condExp_eq_zero {Z : Type*} [DecidableEq Z] (ε : Ω → ℝ) (z : Ω → Z)
    (hε : ∀ ω, 0 < P.p ω → condExp P ε z ω = 0) (φ : Z → ℝ) :
    E P (fun ω => φ (z ω) * ε ω) = 0 := by
  rw [← E_mul_condExp, E_congr_ae P (g := fun _ => 0) (fun ω hω => by rw [hε ω hω, mul_zero]),
    E_zero]

/-- `E[Var(x|w)] = E[v²]`. -/
lemma E_condVar (x : Ω → ℝ) (w : Ω → W) :
    E P (condVar P x w) = E P (fun ω => resid P x w ω ^ 2) := by
  have := E_mul_condExp P (fun _ => (1 : ℝ)) (fun ω => resid P x w ω ^ 2) w
  simp only [one_mul] at this
  exact this

end Response
