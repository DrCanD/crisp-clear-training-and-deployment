import Std

namespace ClearScan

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

/-- A scalar filter and the two coefficient derivatives with respect to r. -/
structure Filter (R : Type) where
  a : R
  d : R
  m : R
  ar : R
  dr : R

structure Move (R : Type) where
  rate : R
  mix : R

structure Sample (R : Type) where
  x : R
  g : R

/-- A chronological sample list. The objective includes the terminal loss q*h.
No reverse computation is used on this side of the equality. -/
def objective (p : Filter R) (q : R) : List (Sample R) → R → R
  | [], h => q * h
  | s :: ss, h =>
    let z := p.a * h + p.d * s.x
    s.g * (p.m * z) + objective p q ss z

def decayJet (p : Filter R) (v : Move R) : Jet R := ⟨p.a, p.ar * v.rate⟩
def gainJet (p : Filter R) (v : Move R) : Jet R := ⟨p.d, p.dr * v.rate⟩
def mixJet (p : Filter R) (v : Move R) : Jet R := ⟨p.m, v.mix⟩

/-- Evaluate the forward recurrence in jets, holding q and the g's fixed.
The list dx specifies perturbations to inputs in chronological order. -/
def forward (p : Filter R) (v : Move R) (q : R) :
    List (Sample R) → List R → Jet R → Jet R
  | [], _, h => fixed q * h
  | s :: ss, dx, h =>
    let z := decayJet p v * h + gainJet p v * ⟨s.x, dx.headD 0⟩
    fixed s.g * (mixJet p v * z) + forward p v q ss dx.tail z

/-- Only Q, U and V propagate as the three sensitivities. The other fields
accumulate parameter contributions and emit the input derivatives. -/
structure Back (R : Type) where
  Q : R
  U : R
  V : R
  rateSum : R
  mixSum : R
  inputBars : List R

/-- One step of (5) and (6). Every expression uses the old values in t. -/
def pull (p : Filter R) (s : Sample R) (t : Back R) : Back R :=
  let w := t.Q + p.m * s.g
  let b := t.V + s.g
  ⟨p.a * w, p.a * t.U + p.ar * w, p.a * b,
   t.rateSum + s.x * (p.dr * w + p.d * t.U),
   t.mixSum + p.d * s.x * b, (p.d * w) :: t.inputBars⟩

/-- Recurse to the terminal boundary first. One pull per sample on return.
The computation does not receive a state trace or any perturbation. -/
def scan (p : Filter R) (q : R) : List (Sample R) → Back R
  | [] => ⟨q, 0, 0, 0, 0, []⟩
  | s :: ss => pull p s (scan p q ss)

def pair : List R → List R → R
  | [], _ => 0
  | b :: bs, dx => b * dx.headD 0 + pair bs dx.tail

/-- The incoming-state term and the two boundary corrections are explicit. -/
def contract (t : Back R) (v : Move R) (dx : List R) (h : Jet R) : R :=
  t.Q * h.diff + (t.rateSum + h.val * t.U) * v.rate +
  (t.mixSum + h.val * t.V) * v.mix + pair t.inputBars dx

/-- Pull back the affine coefficient of the incoming state in jet arithmetic. -/
def coefficient (p : Filter R) (v : Move R) (q : R) :
    List (Sample R) → Jet R
  | [] => fixed q
  | s :: ss => decayJet p v * (coefficient p v q ss + mixJet p v * fixed s.g)

theorem forward_value (p : Filter R) (v : Move R) (q : R)
    (ss : List (Sample R)) (dx : List R) (h : Jet R) :
    (forward p v q ss dx h).val = objective p q ss h.val := by
  induction ss generalizing dx h with
  | nil => rfl
  | cons s ss ih =>
    let z := decayJet p v * h + gainJet p v * ⟨s.x, dx.headD 0⟩
    change s.g * (p.m * z.val) + (forward p v q ss dx.tail z).val =
      s.g * (p.m * z.val) + objective p q ss z.val
    rw [ih]

theorem input_count (p : Filter R) (q : R) (ss : List (Sample R)) :
    (scan p q ss).inputBars.length = ss.length := by
  induction ss with
  | nil => rfl
  | cons s ss ih => exact congrArg Nat.succ ih

theorem carry_identity (p : Filter R) (v : Move R) (q : R) (ss : List (Sample R)) :
    coefficient p v q ss =
      ⟨(scan p q ss).Q, (scan p q ss).U * v.rate + (scan p q ss).V * v.mix⟩ := by
  induction ss with
  | nil => simp only [coefficient, fixed, scan, zeroMul, zeroAdd]
  | cons s ss ih =>
    rw [coefficient, ih, scan]
    let t := scan p q ss
    change Jet.mk (p.a * (t.Q + p.m * s.g))
      (p.ar * v.rate * (t.Q + p.m * s.g) +
        p.a * (t.U * v.rate + t.V * v.mix + (v.mix * s.g + p.m * 0))) =
      Jet.mk (p.a * (t.Q + p.m * s.g))
        ((p.a * t.U + p.ar * (t.Q + p.m * s.g)) * v.rate + p.a * (t.V + s.g) * v.mix)
    apply congrArg (Jet.mk (p.a * (t.Q + p.m * s.g)))
    simp only [mulZero, addZero, mulAdd, addMul]
    ac_rfl

set_option maxHeartbeats 1200000 in
theorem one_step (p : Filter R) (v : Move R) (s : Sample R)
    (t : Back R) (dx : List R) (h : Jet R) :
    let z := decayJet p v * h + gainJet p v * ⟨s.x, dx.headD 0⟩
    (fixed s.g * (mixJet p v * z)).diff + contract t v dx.tail z =
      contract (pull p s t) v dx h := by
  let x := dx.headD 0
  let z := p.a * h.val + p.d * s.x
  let dz := (p.ar * v.rate * h.val + p.a * h.diff) + (p.dr * v.rate * s.x + p.d * x)
  change 0 * (p.m * z) + s.g * (v.mix * z + p.m * dz) +
    (t.Q * dz + (t.rateSum + z * t.U) * v.rate +
      (t.mixSum + z * t.V) * v.mix + pair t.inputBars dx.tail) = contract (pull p s t) v dx h
  dsimp only [contract, pull, pair, dz, z, x]
  simp only [zeroMul, zeroAdd, mulAdd, addMul]
  ac_rfl

/-- Finite-block derivative identity. The empty block and arbitrary incoming
and outgoing boundary terms are included, for every perturbation direction. -/
theorem block_identity (p : Filter R) (v : Move R) (q : R)
    (ss : List (Sample R)) (dx : List R) (h : Jet R) :
    (forward p v q ss dx h).diff = contract (scan p q ss) v dx h := by
  induction ss generalizing dx h with
  | nil =>
    change 0 * h.val + q * h.diff = _
    simp only [scan, contract, pair, zeroMul, mulZero, zeroAdd, addZero]
  | cons s ss ih =>
    let z := decayJet p v * h + gainJet p v * ⟨s.x, dx.headD 0⟩
    change (fixed s.g * (mixJet p v * z)).diff + (forward p v q ss dx.tail z).diff =
      contract (pull p s (scan p q ss)) v dx h
    rw [ih]
    exact one_step p v s (scan p q ss) dx h

/-- Coefficient substitutions for a unit duration in the manuscript.
The formulas for the two coefficient derivatives are supplied explicitly. -/
def unitStep [Neg R] [Sub R] (lam a d m : R) : Filter R :=
  ⟨a, d, m, -lam * a, a - d⟩

theorem clear_unit_step [Neg R] [Sub R] (lam a d m q h₀ dh₀ : R)
    (v : Move R) (ss : List (Sample R)) (dx : List R) :
    let p := unitStep lam a d m
    let t := scan p q ss
    (forward p v q ss dx ⟨h₀, dh₀⟩).diff =
      t.Q * dh₀ + (t.rateSum + h₀ * t.U) * v.rate +
      (t.mixSum + h₀ * t.V) * v.mix + pair t.inputBars dx :=
  block_identity (unitStep lam a d m) v q ss dx ⟨h₀, dh₀⟩

/-- Equation (4). A single constant independent of the entering state exists
for each suffix. Its linear coefficient is exactly the Q returned by scan. -/
theorem affine (p : Filter R) (q : R) (ss : List (Sample R)) :
    ∃ c : R, ∀ h : R, objective p q ss h = (scan p q ss).Q * h + c := by
  induction ss with
  | nil =>
    refine ⟨0, fun h => ?_⟩
    simp only [scan, objective, addZero]
  | cons s ss ih =>
    obtain ⟨c, hc⟩ := ih
    refine ⟨c + p.d * s.x * ((scan p q ss).Q + p.m * s.g), fun h => ?_⟩
    simp only [objective, hc, scan, pull, mulAdd, addMul]
    ac_rfl

/-- The primal state passed from the first block to the second. -/
def endState (p : Filter R) : List (Sample R) → R → R
  | [], h => h
  | s :: ss, h => endState p ss (p.a * h + p.d * s.x)

/-- At a cut, pass just the right block's Q to the left block. Its scan
starts with zero U and V. Account for the sensitivity of the boundary
state in the left block, holding that state fixed for the right block. -/
theorem two_blocks (p : Filter R) (v : Move R) (q : R)
    (left right : List (Sample R)) (dx : List R) (h : Jet R) :
    let t := scan p q right
    (forward p v q (left ++ right) dx h).diff =
      contract (scan p t.Q left) v dx h +
      contract t v (dx.drop left.length) ⟨endState p left h.val, 0⟩ := by
  induction left generalizing dx h with
  | nil =>
    simp only [List.nil_append, List.length_nil, List.drop_zero, endState, block_identity]
    simp only [contract, scan, pair, zeroMul, mulZero, zeroAdd, addZero]
    ac_rfl
  | cons s ss ih =>
    let t := scan p q right
    let z := decayJet p v * h + gainJet p v * ⟨s.x, dx.headD 0⟩
    have cut : dx.drop (s :: ss).length = dx.tail.drop ss.length := by
      cases dx <;> simp
    simp only [List.cons_append, cut]
    change (fixed s.g * (mixJet p v * z)).diff + (forward p v q (ss ++ right) dx.tail z).diff =
      contract (pull p s (scan p t.Q ss)) v dx h +
        contract t v (dx.tail.drop ss.length) ⟨endState p ss z.val, 0⟩
    rw [ih, ← addAssoc, one_step]

end ClearScan

#print axioms ClearScan.forward_value
#print axioms ClearScan.input_count
#print axioms ClearScan.carry_identity
#print axioms ClearScan.one_step
#print axioms ClearScan.block_identity
#print axioms ClearScan.clear_unit_step
#print axioms ClearScan.affine
#print axioms ClearScan.two_blocks
