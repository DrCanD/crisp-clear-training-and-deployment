import Std

/-!
A generalization of the accompanying SingleScan.lean argument.
Every sample carries its own two coefficients and their local rate derivatives.
The scalar mixing parameter m and the direction (δr, δm) are shared.
No equation links one sample's coefficient tuple to any other tuple.
-/

namespace VariableScan

/-- Only the laws needed for sums and products of tangent terms.
No division or analytic hypothesis is needed for this part. -/
class Scalar (R : Type) extends Add R, Mul R, Zero R where
  addAssoc : ∀ a b c : R, (a + b) + c = a + (b + c)
  addComm : ∀ a b : R, a + b = b + a
  mulAssoc : ∀ a b c : R, (a * b) * c = a * (b * c)
  mulComm : ∀ a b : R, a * b = b * a
  addZero : ∀ a : R, a + 0 = a
  mulZero : ∀ a : R, a * 0 = 0
  zeroAdd : ∀ a : R, 0 + a = a
  zeroMul : ∀ a : R, 0 * a = 0
  mulAdd : ∀ a b c : R, a * (b + c) = a * b + a * c
  addMul : ∀ a b c : R, (a + b) * c = a * c + b * c

variable {R : Type} [Scalar R]

instance addA : Std.Associative (α := R) (· + ·) := ⟨Scalar.addAssoc⟩
instance addC : Std.Commutative (α := R) (· + ·) := ⟨Scalar.addComm⟩
instance mulA : Std.Associative (α := R) (· * ·) := ⟨Scalar.mulAssoc⟩
instance mulC : Std.Commutative (α := R) (· * ·) := ⟨Scalar.mulComm⟩
open Scalar

/-- The two components of a first-order jet: value and formal variation.
The product rule here is multiplication modulo the square of the perturbation. -/
structure Jet (R : Type) where
  val : R
  diff : R

instance jetAdd : Add (Jet R) :=
  ⟨fun u v => ⟨u.val + v.val, u.diff + v.diff⟩⟩
instance jetMul : Mul (Jet R) :=
  ⟨fun u v => ⟨u.val * v.val, u.diff * v.val + u.val * v.diff⟩⟩

def fixed (x : R) : Jet R := ⟨x, 0⟩

structure Move (R : Type) where
  rate : R
  mix : R

/-- A single step. The coefficients may vary independently from step to step.
The fields ar and dr denote the local derivatives along the shared scalar rate. -/
structure Sample (R : Type) where
  a : R
  d : R
  ar : R
  dr : R
  x : R
  g : R

/-- A chronological sample list. The objective includes the terminal loss q*h.
No reverse computation is used on this side of the equality. -/
def objective (m : R) (q : R) : List (Sample R) → R → R
  | [], h => q * h
  | s :: ss, h =>
    let z := s.a * h + s.d * s.x
    s.g * (m * z) + objective m q ss z

def decayJet (s : Sample R) (v : Move R) : Jet R := ⟨s.a, s.ar * v.rate⟩
def gainJet (s : Sample R) (v : Move R) : Jet R := ⟨s.d, s.dr * v.rate⟩
def mixJet (m : R) (v : Move R) : Jet R := ⟨m, v.mix⟩

/-- Evaluate the forward recurrence in jets, holding q and the g's fixed.
The list dx specifies perturbations to inputs in chronological order. -/
def forward (m : R) (v : Move R) (q : R) :
    List (Sample R) → List R → Jet R → Jet R
  | [], _, h => fixed q * h
  | s :: ss, dx, h =>
    let z := decayJet s v * h + gainJet s v * ⟨s.x, dx.headD 0⟩
    fixed s.g * (mixJet m v * z) + forward m v q ss dx.tail z

/-- Only Q, U and V propagate as the three sensitivities. The other fields
accumulate parameter contributions and emit the input derivatives. -/
structure Back (R : Type) where
  Q : R
  U : R
  V : R
  rateSum : R
  mixSum : R
  inputBars : List R

/-- One reverse step. The right-hand sides use the same incoming tuple t. -/
def pull (m : R) (s : Sample R) (t : Back R) : Back R :=
  let w := t.Q + m * s.g
  let b := t.V + s.g
  ⟨s.a * w, s.a * t.U + s.ar * w, s.a * b,
   t.rateSum + s.x * (s.dr * w + s.d * t.U),
   t.mixSum + s.d * s.x * b, (s.d * w) :: t.inputBars⟩

/-- Recurse to the terminal boundary first. One pull per sample on return.
The computation does not receive a state trace or any perturbation. -/
def scan (m : R) (q : R) : List (Sample R) → Back R
  | [] => ⟨q, 0, 0, 0, 0, []⟩
  | s :: ss => pull m s (scan m q ss)

def pair : List R → List R → R
  | [], _ => 0
  | b :: bs, dx => b * dx.headD 0 + pair bs dx.tail

/-- The incoming-state term and the two boundary corrections are explicit. -/
def contract (t : Back R) (v : Move R) (dx : List R) (h : Jet R) : R :=
  t.Q * h.diff + (t.rateSum + h.val * t.U) * v.rate +
  (t.mixSum + h.val * t.V) * v.mix + pair t.inputBars dx

/-- Pull back the affine coefficient of the incoming state in jet arithmetic. -/
def coefficient (m : R) (v : Move R) (q : R) :
    List (Sample R) → Jet R
  | [] => fixed q
  | s :: ss => decayJet s v * (coefficient m v q ss + mixJet m v * fixed s.g)

theorem scheduled_value (m : R) (v : Move R) (q : R)
    (ss : List (Sample R)) (dx : List R) (h : Jet R) :
    (forward m v q ss dx h).val = objective m q ss h.val := by
  induction ss generalizing dx h with
  | nil => rfl
  | cons s ss ih =>
    let z := decayJet s v * h + gainJet s v * ⟨s.x, dx.headD 0⟩
    change s.g * (m * z.val) + (forward m v q ss dx.tail z).val =
      s.g * (m * z.val) + objective m q ss z.val
    rw [ih]

theorem scheduled_input_count (m : R) (q : R) (ss : List (Sample R)) :
    (scan m q ss).inputBars.length = ss.length := by
  induction ss with
  | nil => rfl
  | cons s ss ih => exact congrArg Nat.succ ih

theorem scheduled_carry (m : R) (v : Move R) (q : R) (ss : List (Sample R)) :
    coefficient m v q ss =
      ⟨(scan m q ss).Q, (scan m q ss).U * v.rate + (scan m q ss).V * v.mix⟩ := by
  induction ss with
  | nil => simp only [coefficient, fixed, scan, zeroMul, zeroAdd]
  | cons s ss ih =>
    rw [coefficient, ih, scan]
    let t := scan m q ss
    change Jet.mk (s.a * (t.Q + m * s.g))
      (s.ar * v.rate * (t.Q + m * s.g) +
        s.a * (t.U * v.rate + t.V * v.mix + (v.mix * s.g + m * 0))) =
      Jet.mk (s.a * (t.Q + m * s.g))
        ((s.a * t.U + s.ar * (t.Q + m * s.g)) * v.rate + s.a * (t.V + s.g) * v.mix)
    apply congrArg (Jet.mk (s.a * (t.Q + m * s.g)))
    simp only [mulZero, addZero, mulAdd, addMul]
    ac_rfl

set_option maxHeartbeats 1200000 in
theorem scheduled_step (m : R) (v : Move R) (s : Sample R)
    (t : Back R) (dx : List R) (h : Jet R) :
    let z := decayJet s v * h + gainJet s v * ⟨s.x, dx.headD 0⟩
    (fixed s.g * (mixJet m v * z)).diff + contract t v dx.tail z =
      contract (pull m s t) v dx h := by
  let x := dx.headD 0
  let z := s.a * h.val + s.d * s.x
  let dz := (s.ar * v.rate * h.val + s.a * h.diff) + (s.dr * v.rate * s.x + s.d * x)
  change 0 * (m * z) + s.g * (v.mix * z + m * dz) +
    (t.Q * dz + (t.rateSum + z * t.U) * v.rate +
      (t.mixSum + z * t.V) * v.mix + pair t.inputBars dx.tail) = contract (pull m s t) v dx h
  dsimp only [contract, pull, pair, dz, z, x]
  simp only [zeroMul, zeroAdd, mulAdd, addMul]
  ac_rfl

/-- Finite-block derivative identity. The empty block and arbitrary incoming
and outgoing boundary terms are included, for every perturbation direction. -/
theorem scheduled_block (m : R) (v : Move R) (q : R)
    (ss : List (Sample R)) (dx : List R) (h : Jet R) :
    (forward m v q ss dx h).diff = contract (scan m q ss) v dx h := by
  induction ss generalizing dx h with
  | nil =>
    change 0 * h.val + q * h.diff = _
    simp only [scan, contract, pair, zeroMul, mulZero, zeroAdd, addZero]
  | cons s ss ih =>
    let z := decayJet s v * h + gainJet s v * ⟨s.x, dx.headD 0⟩
    change (fixed s.g * (mixJet m v * z)).diff + (forward m v q ss dx.tail z).diff =
      contract (pull m s (scan m q ss)) v dx h
    rw [ih]
    exact scheduled_step m v s (scan m q ss) dx h

/-- Fixed external durations. The values a,d are supplied per step.
Their analytic derivatives for an exponential filter are proved separately. -/
def interval [Neg R] [Sub R] (lam duration a d x g : R) : Sample R :=
  ⟨a, d, -lam * duration * a, duration * a - d, x, g⟩

/-- All four groups of derivatives in one equality for any coefficient list. -/
theorem scan_all_variables (m q h₀ dh₀ : R)
    (v : Move R) (ss : List (Sample R)) (dx : List R) :
    let t := scan m q ss
    (forward m v q ss dx ⟨h₀, dh₀⟩).diff =
      t.Q * dh₀ + (t.rateSum + h₀ * t.U) * v.rate +
      (t.mixSum + h₀ * t.V) * v.mix + pair t.inputBars dx :=
  scheduled_block m v q ss dx ⟨h₀, dh₀⟩

/-- A single constant independent of the entering state exists
for each suffix. Its linear coefficient is exactly the Q returned by scan. -/
theorem scheduled_affine (m : R) (q : R) (ss : List (Sample R)) :
    ∃ c : R, ∀ h : R, objective m q ss h = (scan m q ss).Q * h + c := by
  induction ss with
  | nil =>
    refine ⟨0, fun h => ?_⟩
    simp only [scan, objective, addZero]
  | cons s ss ih =>
    obtain ⟨c, hc⟩ := ih
    refine ⟨c + s.d * s.x * ((scan m q ss).Q + m * s.g), fun h => ?_⟩
    simp only [objective, hc, scan, pull, mulAdd, addMul]
    ac_rfl

/-- The primal state passed from the first block to the second. -/
def endState (m : R) : List (Sample R) → R → R
  | [], h => h
  | s :: ss, h => endState m ss (s.a * h + s.d * s.x)

/-- At a cut, pass just the right block's Q to the left block. Its scan
starts with zero U and V. Account for the sensitivity of the boundary
state in the left block, holding that state fixed for the right block. -/
theorem scheduled_cut (m : R) (v : Move R) (q : R)
    (left right : List (Sample R)) (dx : List R) (h : Jet R) :
    let t := scan m q right
    (forward m v q (left ++ right) dx h).diff =
      contract (scan m t.Q left) v dx h +
      contract t v (dx.drop left.length) ⟨endState m left h.val, 0⟩ := by
  induction left generalizing dx h with
  | nil =>
    simp only [List.nil_append, List.length_nil, List.drop_zero, endState, scheduled_block]
    simp only [contract, scan, pair, zeroMul, mulZero, zeroAdd, addZero]
    ac_rfl
  | cons s ss ih =>
    let t := scan m q right
    let z := decayJet s v * h + gainJet s v * ⟨s.x, dx.headD 0⟩
    have cut : dx.drop (s :: ss).length = dx.tail.drop ss.length := by
      cases dx <;> simp
    simp only [List.cons_append, cut]
    change (fixed s.g * (mixJet m v * z)).diff + (forward m v q (ss ++ right) dx.tail z).diff =
      contract (pull m s (scan m t.Q ss)) v dx h +
        contract t v (dx.tail.drop ss.length) ⟨endState m ss z.val, 0⟩
    rw [ih, ← addAssoc, scheduled_step]

end VariableScan

#print axioms VariableScan.scheduled_value
#print axioms VariableScan.scheduled_input_count
#print axioms VariableScan.scheduled_carry
#print axioms VariableScan.scheduled_step
#print axioms VariableScan.scheduled_block
#print axioms VariableScan.scan_all_variables
#print axioms VariableScan.scheduled_affine
#print axioms VariableScan.scheduled_cut
