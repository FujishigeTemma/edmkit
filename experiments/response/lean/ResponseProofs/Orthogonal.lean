import ResponseProofs.Theta

/-!
# Neyman orthogonality of the partialling-out score (DESIGN.md §2.5, §4.3)

Score with plug-in nuisances `l̂, m̂ : W → ℝ`:
`ψ(l̂, m̂) = (y − l̂(w) − β(x − m̂(w))) · (x − m̂(w))`.
True nuisances: `ℓ = E[y|w]`, `m = E[x|w]`.
-/

open Finset

namespace Response

variable {Ω : Type*} [Fintype Ω] (P : FinProb Ω) {W : Type*} [DecidableEq W]

/-- The expected partialling-out score at slope `β` and nuisances `lhat`, `mhat`. -/
def scoreMean (x y : Ω → ℝ) (w : Ω → W) (β : ℝ) (lhat mhat : W → ℝ) : ℝ :=
  E P (fun ω => (y ω - lhat (w ω) - β * (x ω - mhat (w ω))) * (x ω - mhat (w ω)))

/-- The nuisance-error product `E[(ℓ − l̂ − β(m − m̂)) · (m − m̂)]`, with `ℓ = E[y|w]`, `m = E[x|w]`. -/
noncomputable def nuisanceProduct (x y : Ω → ℝ) (w : Ω → W) (β : ℝ) (lhat mhat : W → ℝ) : ℝ :=
  E P (fun ω => (condExp P y w ω - lhat (w ω) - β * (condExp P x w ω - mhat (w ω))) *
    (condExp P x w ω - mhat (w ω)))

/-- **Model-free score decomposition.** For *any* `x, y, w, β, l̂, m̂`:
`E[ψ(l̂, m̂)] = (E[v·y] − β·E[v²]) + E[(ℓ − l̂ − β(m − m̂)) · (m − m̂)]`.
The first bracket is the score at the true nuisances; it vanishes iff `β = θ`
(when `E[v²] ≠ 0`). The second is the nuisance-error product. -/
theorem score_decomposition (x y : Ω → ℝ) (w : Ω → W) (β : ℝ) (lhat mhat : W → ℝ) :
    scoreMean P x y w β lhat mhat =
      (E P (fun ω => resid P x w ω * y ω) - β * E P (fun ω => resid P x w ω ^ 2)) +
        nuisanceProduct P x y w β lhat mhat := by
  -- `d = m − m̂`, `r = ℓ − l̂ − β d`, both functions of `w`
  set d : W → ℝ := fun a => cmean P x w a - mhat a with hd
  set r : W → ℝ := fun a => cmean P y w a - lhat a - β * d a with hr
  have h1 := E_mul_resid P (fun a => r a - cmean P y w a - β * d a) x w
  have h2 := E_mul_resid P d y w
  have hpt : scoreMean P x y w β lhat mhat =
      E P (fun ω => ((resid P x w ω * y ω - β * resid P x w ω ^ 2) +
        (r (w ω) - cmean P y w (w ω) - β * d (w ω)) * resid P x w ω) +
        (d (w ω) * resid P y w ω + r (w ω) * d (w ω))) := by
    unfold scoreMean
    congr 1; funext ω; simp only [hd, hr, resid, condExp]; ring
  rw [hpt, E_add, E_add, E_add, h1, h2, E_sub, E_const_mul]
  unfold nuisanceProduct
  simp only [add_zero, zero_add, hr, hd, condExp]

/-- **Orthogonal score bias (DESIGN.md §4.3).** In the partially linear model
`y = β x + g(w) + ε` with `E[ε | x, w] = 0` on the support, for *arbitrary*
nuisance functions `l̂, m̂ : W → ℝ` the expected score equals the nuisance-error product:
`E[(y − l̂ − β(x − m̂)) (x − m̂)] = E[(ℓ − l̂ − β(m − m̂)) (m − m̂)]`. -/
theorem orthogonal_score_bias (x y ε : Ω → ℝ) (w : Ω → W) (β : ℝ) (g : W → ℝ)
    (lhat mhat : W → ℝ)
    (hmodel : ∀ ω, y ω = β * x ω + g (w ω) + ε ω)
    (hε : ∀ ω, 0 < P.p ω → condExp P ε (fun ω => (x ω, w ω)) ω = 0) :
    scoreMean P x y w β lhat mhat = nuisanceProduct P x y w β lhat mhat := by
  rw [score_decomposition]
  -- E[v y] = β E[v²]
  have hvx : E P (fun ω => resid P x w ω * x ω) = E P (fun ω => resid P x w ω ^ 2) := by
    have h := E_mul_resid P (fun a => cmean P x w a) x w
    have : E P (fun ω => resid P x w ω * x ω) =
        E P (fun ω => resid P x w ω ^ 2) + E P (fun ω => cmean P x w (w ω) * resid P x w ω) := by
      rw [← E_add]; congr 1; funext ω; simp only [resid, condExp]; ring
    rw [this, h, add_zero]
  have hvε : E P (fun ω => resid P x w ω * ε ω) = 0 :=
    E_mul_eq_zero_of_condExp_eq_zero P ε (fun ω => (x ω, w ω)) hε
      (fun a : ℝ × W => a.1 - cmean P x w a.2)
  have hvy : E P (fun ω => resid P x w ω * y ω) =
      β * E P (fun ω => resid P x w ω * x ω) + E P (fun ω => g (w ω) * resid P x w ω) +
        E P (fun ω => resid P x w ω * ε ω) := by
    rw [← E_const_mul, ← E_add, ← E_add]; congr 1; funext ω; rw [hmodel ω]; ring
  rw [hvy, hvx, hvε, E_mul_resid]
  ring

/-- Corollary: with the correct treatment nuisance `m̂ = E[x|w]` (on the support),
the score is unbiased whatever `l̂` is. -/
theorem orthogonal_score_bias_eq_zero_of_mhat (x y ε : Ω → ℝ) (w : Ω → W) (β : ℝ)
    (g : W → ℝ) (lhat mhat : W → ℝ)
    (hmodel : ∀ ω, y ω = β * x ω + g (w ω) + ε ω)
    (hε : ∀ ω, 0 < P.p ω → condExp P ε (fun ω => (x ω, w ω)) ω = 0)
    (hm : ∀ ω, 0 < P.p ω → mhat (w ω) = condExp P x w ω) :
    scoreMean P x y w β lhat mhat = 0 := by
  rw [orthogonal_score_bias P x y ε w β g lhat mhat hmodel hε, nuisanceProduct,
    E_congr_ae P (g := fun _ => 0) (fun ω hω => by rw [hm ω hω, sub_self, mul_zero]), E_zero]

/-- Corollary (second order): perturbing the true nuisances along directions `a, b`
by a step `t` changes the expected score only at order `t²`:
`E[ψ(ℓ + t a, m + t b)] = t² · E[(a(w) − β b(w)) · b(w)]`. -/
theorem score_bias_second_order (x y ε : Ω → ℝ) (w : Ω → W) (β : ℝ) (g : W → ℝ)
    (a b : W → ℝ) (t : ℝ)
    (hmodel : ∀ ω, y ω = β * x ω + g (w ω) + ε ω)
    (hε : ∀ ω, 0 < P.p ω → condExp P ε (fun ω => (x ω, w ω)) ω = 0) :
    scoreMean P x y w β (fun c => cmean P y w c + t * a c) (fun c => cmean P x w c + t * b c) =
      t ^ 2 * E P (fun ω => (a (w ω) - β * b (w ω)) * b (w ω)) := by
  rw [orthogonal_score_bias P x y ε w β g _ _ hmodel hε, nuisanceProduct, ← E_const_mul]
  congr 1; funext ω; simp only [condExp]; ring

end Response
