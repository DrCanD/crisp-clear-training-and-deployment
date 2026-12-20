import VariableScan
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
An ordinary real derivative along a simultaneous variation of the shared rate,
mix, every input and the initial state. The duration at a step is exogenous.
-/
namespace ScheduleReal
noncomputable section
open VariableScan

local instance : Scalar ℝ where
  add := (· + ·)
  mul := (· * ·)
  zero := 0
  addAssoc := add_assoc
  addComm := add_comm
  mulAssoc := mul_assoc
  mulComm := mul_comm
  addZero := add_zero
  mulZero := mul_zero
  zeroAdd := zero_add
  zeroMul := zero_mul
  mulAdd := mul_add
  addMul := add_mul

def retention (δ r : ℝ) := Real.exp (-Real.exp r * δ)
def response (δ r : ℝ) := (1 - retention δ r) / Real.exp r

theorem retention_derivative (δ r : ℝ) :
    HasDerivAt (retention δ) (-Real.exp r * δ * retention δ r) r := by
  have h := ((Real.hasDerivAt_exp r).neg.mul_const δ).exp
  rw [mul_comm] at h
  exact h

theorem response_derivative (δ r : ℝ) :
    HasDerivAt (response δ) (δ * retention δ r - response δ r) r := by
  have h := ((retention_derivative δ r).const_sub (1 : ℝ)).div
    (Real.hasDerivAt_exp r) (Real.exp_ne_zero r)
  change HasDerivAt (fun u => (1 - retention δ u) / Real.exp u)
    (δ * retention δ r - (1 - retention δ r) / Real.exp r) r
  convert h using 1
  have hn := Real.exp_ne_zero r
  field_simp
  ring

/-- Graph of a real differentiable curve at the origin. -/
def Tracks (f : ℝ → ℝ) (x : Jet ℝ) : Prop :=
  f 0 = x.val ∧ HasDerivAt f x.diff 0

theorem tracks_const (q : ℝ) : Tracks (fun _ => q) (fixed q) :=
  ⟨rfl, hasDerivAt_const _ _⟩

theorem tracks_line (x v : ℝ) : Tracks (fun u => x + u*v) ⟨x,v⟩ := by
  exact ⟨by simp, (hasDerivAt_mul_const v).const_add x⟩

theorem Tracks.mul {f g : ℝ → ℝ} {x y : Jet ℝ} (hf : Tracks f x) (hg : Tracks g y) :
    Tracks (fun u => f u * g u) (x*y) := by
  have h := hf.2.mul hg.2
  rw [hf.1, hg.1] at h
  exact ⟨congrArg₂ (· * ·) hf.1 hg.1, h⟩

theorem Tracks.add {f g : ℝ → ℝ} {x y : Jet ℝ} (hf : Tracks f x) (hg : Tracks g y) :
    Tracks (fun u => f u + g u) (x+y) :=
  ⟨congrArg₂ (· + ·) hf.1 hg.1, hf.2.add hg.2⟩

theorem tracks_coeff (f : ℝ → ℝ) (r dr c : ℝ) (hf : HasDerivAt f c r) :
    Tracks (fun u => f (r + u*dr)) ⟨f r, c * dr⟩ := by
  have h := tracks_line r dr
  have he : HasDerivAt f c (r + 0 * dr) := by simpa using hf
  exact ⟨by simp, he.comp 0 h.2⟩

/-- Each position may specify unrelated coefficient functions.
The two derivative fields provide witnesses for the shared scalar rate. -/
structure Step where
  a : ℝ → ℝ
  d : ℝ → ℝ
  ar : ℝ → ℝ
  dr : ℝ → ℝ
  x : ℝ
  g : ℝ
  da : ∀ r, HasDerivAt a (ar r) r
  dd : ∀ r, HasDerivAt d (dr r) r

/-- An exact fixed-duration step, including a duration of zero. -/
def timed (δ x g : ℝ) : Step :=
  ⟨retention δ, response δ,
    fun r => -Real.exp r * δ * retention δ r,
    fun r => δ * retention δ r - response δ r, x, g,
    retention_derivative δ, response_derivative δ⟩

def freeze (r : ℝ) (s : Step) : Sample ℝ :=
  ⟨s.a r, s.d r, s.ar r, s.dr r, s.x, s.g⟩

theorem timed_freeze (r δ x g : ℝ) :
    freeze r (timed δ x g) =
    interval (Real.exp r) δ (retention δ r) (response δ r) x g := rfl

/-- The forward loss along a line. At u = 0 this is the unperturbed loss. -/
def curve (r m q : ℝ) (v : Move ℝ) :
    List Step → List ℝ → (ℝ → ℝ) → ℝ → ℝ
  | [], _, H, u => q * H u
  | s :: ss, dx, H, u =>
    let Z := fun w => s.a (r + w*v.rate) * H w +
      s.d (r + w*v.rate) * (s.x + w*dx.headD 0)
    s.g * ((m + u*v.mix) * Z u) + curve r m q v ss dx.tail Z u

theorem track_forward (r m q : ℝ) (v : Move ℝ) (ss : List Step)
    (dx : List ℝ) {H : ℝ → ℝ} {h : Jet ℝ} (hH : Tracks H h) :
    Tracks (curve r m q v ss dx H) (forward m v q (ss.map (freeze r)) dx h) := by
  induction ss generalizing dx H h with
  | nil => exact (tracks_const q).mul hH
  | cons s ss ih =>
    have ha := tracks_coeff s.a r v.rate (s.ar r) (s.da r)
    have hd := tracks_coeff s.d r v.rate (s.dr r) (s.dd r)
    have hz := (ha.mul hH).add (hd.mul (tracks_line s.x (dx.headD 0)))
    have hl := (tracks_const s.g).mul ((tracks_line m v.mix).mul hz)
    exact hl.add (ih dx.tail hz)

theorem curve_origin (r m q h₀ dh₀ : ℝ) (v : Move ℝ)
    (ss : List Step) (dx : List ℝ) :
    curve r m q v ss dx (fun u => h₀ + u * dh₀) 0 =
      objective m q (ss.map (freeze r)) h₀ := by
  have h := (track_forward r m q v ss dx (tracks_line h₀ dh₀)).1
  rw [scheduled_value] at h
  exact h

/-- An ordinary real derivative, for every direction of every input, the
entry state and both parameters. The loss weights g and q remain fixed. -/
theorem scheduled_derivative (r m q h₀ dh₀ : ℝ) (v : Move ℝ)
    (ss : List Step) (dx : List ℝ) :
    let t := scan m q (ss.map (freeze r))
    HasDerivAt (curve r m q v ss dx (fun u => h₀ + u * dh₀))
      (t.Q * dh₀ + (t.rateSum + h₀ * t.U) * v.rate +
        (t.mixSum + h₀ * t.V) * v.mix + pair t.inputBars dx) 0 := by
  have h := (track_forward r m q v ss dx (tracks_line h₀ dh₀)).2
  rw [scheduled_block] at h
  exact h

theorem scheduled_derivative_cut (r m q h₀ dh₀ : ℝ) (v : Move ℝ)
    (left right : List Step) (dx : List ℝ) :
    let l := left.map (freeze r)
    let t := scan m q (right.map (freeze r))
    HasDerivAt (curve r m q v (left ++ right) dx (fun u => h₀ + u * dh₀))
      (contract (scan m t.Q l) v dx ⟨h₀,dh₀⟩ +
       contract t v (dx.drop l.length) ⟨endState m l h₀,0⟩) 0 := by
  have h := (track_forward r m q v (left ++ right) dx (tracks_line h₀ dh₀)).2
  rw [List.map_append, scheduled_cut] at h
  exact h

end
end ScheduleReal

#print axioms ScheduleReal.retention_derivative
#print axioms ScheduleReal.response_derivative
#print axioms ScheduleReal.timed_freeze
#print axioms ScheduleReal.track_forward
#print axioms ScheduleReal.curve_origin
#print axioms ScheduleReal.scheduled_derivative
#print axioms ScheduleReal.scheduled_derivative_cut
