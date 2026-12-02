import ResponseProofs.Basic

/-!
# Non-identifiability without overlap (DESIGN.md §1 "識別条件", §4.4)

If `x = m(w)` on the support (κ = 0), two outcome models whose structural slopes in `x`
differ by an arbitrary constant `c` induce exactly the same joint law of `(x, w, y)`.
-/

open Finset

namespace Response

variable {Ω : Type*} [Fintype Ω] (P : FinProb Ω) {W : Type*}

/-- Outcome model 1: `y₁ = f(x, w) + ε`. -/
def outcome₁ (f : ℝ → W → ℝ) (x ε : Ω → ℝ) (w : Ω → W) : Ω → ℝ :=
  fun ω => f (x ω) (w ω) + ε ω

/-- Outcome model 2: `y₂ = f(x, w) + c · (x − m(w)) + ε`. -/
def outcome₂ (f : ℝ → W → ℝ) (m : W → ℝ) (c : ℝ) (x ε : Ω → ℝ) (w : Ω → W) : Ω → ℝ :=
  fun ω => f (x ω) (w ω) + c * (x ω - m (w ω)) + ε ω

/-- Without overlap the two outcomes coincide on the support. -/
lemma outcome_eq_of_no_overlap (f : ℝ → W → ℝ) (m : W → ℝ) (c : ℝ) (x ε : Ω → ℝ)
    (w : Ω → W) (hno : ∀ ω, 0 < P.p ω → x ω = m (w ω)) :
    ∀ ω, 0 < P.p ω → outcome₁ f x ε w ω = outcome₂ f m c x ε w ω := by
  intro ω hω
  simp [outcome₁, outcome₂, hno ω hω]

lemma slope_shift (m : W → ℝ) (c : ℝ) (a : W) (x₀ : ℝ) :
    HasDerivAt (fun ξ => c * (ξ - m a)) c x₀ := by
  simpa using ((hasDerivAt_id' x₀).sub_const (m a)).const_mul c

/-- **Non-identifiability (DESIGN.md §4.4).** If `x = m(w)` on the support, then
(1) for every test function `φ`, `E[φ(x, w, y₁)] = E[φ(x, w, y₂)]`;
(2) every event of `(x, w, y)` has the same probability under both models;
(3) at every `(x₀, a)` where `f(·, a)` has derivative `d`, the slope of model 2 is `d + c`.
So the observed joint law cannot determine the response in `x`. -/
theorem nonidentifiable_of_no_overlap (f : ℝ → W → ℝ) (m : W → ℝ) (c : ℝ) (x ε : Ω → ℝ)
    (w : Ω → W) (hno : ∀ ω, 0 < P.p ω → x ω = m (w ω)) :
    (∀ φ : ℝ → W → ℝ → ℝ,
        E P (fun ω => φ (x ω) (w ω) (outcome₁ f x ε w ω)) =
          E P (fun ω => φ (x ω) (w ω) (outcome₂ f m c x ε w ω))) ∧
      (∀ S : Set (ℝ × W × ℝ), ∀ [DecidablePred (· ∈ S)],
        ∑ ω ∈ univ.filter (fun ω => (x ω, w ω, outcome₁ f x ε w ω) ∈ S), P.p ω =
          ∑ ω ∈ univ.filter (fun ω => (x ω, w ω, outcome₂ f m c x ε w ω) ∈ S), P.p ω) ∧
      (∀ (a : W) (x₀ d : ℝ), HasDerivAt (fun ξ => f ξ a) d x₀ →
        HasDerivAt (fun ξ => f ξ a + c * (ξ - m a)) (d + c) x₀) := by
  have hy := outcome_eq_of_no_overlap P f m c x ε w hno
  refine ⟨fun φ => E_congr_ae P (fun ω hω => by rw [hy ω hω]), fun S _ => ?_, fun a x₀ d hf => ?_⟩
  · rw [sum_filter, sum_filter]
    refine sum_congr rfl (fun ω _ => ?_)
    rcases (P.nonneg ω).lt_or_eq with hp | hp
    · rw [hy ω hp]
    · rw [← hp]; simp
  · exact hf.fun_add (slope_shift m c a x₀)

/-- The same with `deriv`: wherever `f(·, a)` is differentiable, the slopes differ by `c`. -/
theorem deriv_outcome₂ (f : ℝ → W → ℝ) (m : W → ℝ) (c : ℝ) (a : W) (x₀ : ℝ)
    (hf : DifferentiableAt ℝ (fun ξ => f ξ a) x₀) :
    deriv (fun ξ => f ξ a + c * (ξ - m a)) x₀ = deriv (fun ξ => f ξ a) x₀ + c :=
  (hf.hasDerivAt.fun_add (slope_shift m c a x₀)).deriv

/-- Consequently the average responses `R = E[∂ₓ f(x, w)]` of the two models
differ by exactly `c`, although the observed laws agree. -/
theorem response_differs_of_no_overlap (f : ℝ → W → ℝ) (m : W → ℝ) (c : ℝ) (x : Ω → ℝ)
    (w : Ω → W) (hdiff : ∀ ω, DifferentiableAt ℝ (fun ξ => f ξ (w ω)) (x ω)) :
    E P (fun ω => deriv (fun ξ => f ξ (w ω) + c * (ξ - m (w ω))) (x ω)) =
      E P (fun ω => deriv (fun ξ => f ξ (w ω)) (x ω)) + c := by
  rw [show (fun ω => deriv (fun ξ => f ξ (w ω) + c * (ξ - m (w ω))) (x ω)) =
      (fun ω => deriv (fun ξ => f ξ (w ω)) (x ω) + c) from
    funext fun ω => deriv_outcome₂ f m c (w ω) (x ω) (hdiff ω), E_add, E_const]

end Response
