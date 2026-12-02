import ResponseProofs.Basic

/-!
# The estimand θ: null property and weighted-slope representation (DESIGN.md §1, §4.1–4.2)

`z = (x, w)` is the reconstructed state; `v = x − E[x|w]` is the residual.
-/

open Finset

namespace Response

variable {Ω : Type*} [Fintype Ω] (P : FinProb Ω) {W : Type*} [DecidableEq W]

/-- `E[v · y] = E[v · E[y | x, w]]`: `v` is a function of `(x, w)`. -/
lemma E_resid_mul_eq_condExp (x y : Ω → ℝ) (w : Ω → W) :
    E P (fun ω => resid P x w ω * y ω) =
      E P (fun ω => resid P x w ω * condExp P y (fun ω => (x ω, w ω)) ω) :=
  (E_mul_condExp P (fun a : ℝ × W => a.1 - cmean P x w a.2) y (fun ω => (x ω, w ω))).symm

/-- **Null property (DESIGN.md §4.1).** If the conditional mean of `y` given `(x, w)`
depends on `w` only — `E[y | x, w] = g(w)` on the support, with `g` arbitrary
(in particular arbitrarily nonlinear) — then `E[(x − E[x|w]) · y] = 0`, hence `θ = 0`. -/
theorem theta_zero_of_null (x y : Ω → ℝ) (w : Ω → W) (g : W → ℝ)
    (hnull : ∀ ω, 0 < P.p ω → condExp P y (fun ω => (x ω, w ω)) ω = g (w ω)) :
    E P (fun ω => resid P x w ω * y ω) = 0 := by
  rw [E_resid_mul_eq_condExp,
    E_congr_ae P (g := fun ω => g (w ω) * resid P x w ω)
      (fun ω hω => by rw [hnull ω hω, mul_comm]),
    E_mul_resid]

/-- Corollary: under the null, `θ = 0`. -/
theorem theta_eq_zero_of_null (x y : Ω → ℝ) (w : Ω → W) (g : W → ℝ)
    (hnull : ∀ ω, 0 < P.p ω → condExp P y (fun ω => (x ω, w ω)) ω = g (w ω)) :
    theta P x y w = 0 := by
  rw [theta, theta_zero_of_null P x y w g hnull, zero_div]

/-- **Weighted-slope representation (DESIGN.md §4.2).** If `E[y | x, w] = β(w)·x + g(w)`
on the support, then `E[v · y] = E[β(w) · Var(x | w)]`. -/
theorem theta_eq_weighted_slope (x y : Ω → ℝ) (w : Ω → W) (β g : W → ℝ)
    (hlin : ∀ ω, 0 < P.p ω →
      condExp P y (fun ω => (x ω, w ω)) ω = β (w ω) * x ω + g (w ω)) :
    E P (fun ω => resid P x w ω * y ω) = E P (fun ω => β (w ω) * condVar P x w ω) := by
  rw [E_resid_mul_eq_condExp,
    E_congr_ae P (g := fun ω => resid P x w ω * (β (w ω) * x ω + g (w ω)))
      (fun ω hω => by rw [hlin ω hω])]
  have h : E P (fun ω => resid P x w ω * (β (w ω) * x ω + g (w ω))) =
      E P (fun ω => β (w ω) * resid P x w ω ^ 2) +
        E P (fun ω => (fun a => β a * cmean P x w a + g a) (w ω) * resid P x w ω) := by
    rw [← E_add]; congr 1; funext ω; simp only [resid, condExp]; ring
  rw [h, E_mul_resid P (fun a => β a * cmean P x w a + g a), add_zero, condVar, E_mul_condExp]

/-- `θ` is the `Var(x|w)`-weighted average of the slope:
`θ = E[β(w)·Var(x|w)] / E[Var(x|w)]` (the formula of DESIGN.md §1). -/
theorem theta_eq_weighted_average (x y : Ω → ℝ) (w : Ω → W) (β g : W → ℝ)
    (hlin : ∀ ω, 0 < P.p ω →
      condExp P y (fun ω => (x ω, w ω)) ω = β (w ω) * x ω + g (w ω)) :
    theta P x y w = E P (fun ω => β (w ω) * condVar P x w ω) / E P (condVar P x w) := by
  rw [theta, theta_eq_weighted_slope P x y w β g hlin, E_condVar]

/-- Constant slope: `E[v · y] = β · E[v²]`. -/
theorem E_resid_mul_of_const_slope (x y : Ω → ℝ) (w : Ω → W) (β : ℝ) (g : W → ℝ)
    (hlin : ∀ ω, 0 < P.p ω →
      condExp P y (fun ω => (x ω, w ω)) ω = β * x ω + g (w ω)) :
    E P (fun ω => resid P x w ω * y ω) = β * E P (fun ω => resid P x w ω ^ 2) := by
  rw [theta_eq_weighted_slope P x y w (fun _ => β) g hlin, E_const_mul, E_condVar]

/-- Constant slope: `θ = β` provided `E[v²] ≠ 0` (overlap). -/
theorem theta_eq_of_const_slope (x y : Ω → ℝ) (w : Ω → W) (β : ℝ) (g : W → ℝ)
    (hlin : ∀ ω, 0 < P.p ω →
      condExp P y (fun ω => (x ω, w ω)) ω = β * x ω + g (w ω))
    (hov : E P (fun ω => resid P x w ω ^ 2) ≠ 0) :
    theta P x y w = β := by
  rw [theta, E_resid_mul_of_const_slope P x y w β g hlin, mul_div_cancel_right₀ _ hov]

end Response
