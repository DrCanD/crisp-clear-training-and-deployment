# One reverse scan with time-varying coefficients

The input to this proof is a finite chronological list of steps. Each step can carry different differentiable functions of the same scalar parameter r. The mixing weight m is shared. The scalar recurrence and the local loss are

    h_t = a_t(r) h_(t−1) + d_t(r) x_t
    Φ   = Σ_t m g_t h_t + q h_C.

The arriving derivatives g_t and q stay fixed during local differentiation. The two functions at a step are independent of the states, inputs and mixing parameter. The list can be empty. The entering state and terminal derivative can be nonzero. A zero mixing weight and a zero transition coefficient are allowed.

## Scope of the proofs

* `VariableScan.lean` generalizes the algebra in the original `SingleScan.lean`. It imports only Std and accepts a separate tuple (a, d, ∂a/∂r, ∂d/∂r) at every position. The local derivatives are supplied at this level. The reverse calculation reads the tuple, input and loss weight at the current step. It has no argument for the interior forward states.
* `VariableScan.scan_all_variables` matches the forward first variation to the reverse scalar product for every direction in the initial state, shared rate, shared mixing weight and list of inputs. For a block of length C the scan returns C input derivatives. The direction list uses chronological order, with missing variations set to zero and excess entries ignored.
* `VariableScan.scheduled_cut` splits a list at any boundary. The right block uses the physical state reached by the left block. The left receives the right block's Q as a fixed terminal derivative and starts U and V at zero. Both blocks retain their parameter contributions.
* `ScheduleReal.lean` uses mathlib's real `HasDerivAt`. Its `Step` accepts any two real functions of r with derivative witnesses at every r. Theorems `curve_origin`, `scheduled_derivative` and `scheduled_derivative_cut` identify the unperturbed objective and its derivative along every simultaneous straight-line perturbation, for a single list and across a cut. The derivative is evaluated at perturbation zero. Each partial derivative follows by taking the corresponding coordinate direction.

In the exponential special case choose an externally fixed duration δ_t at each step and λ = exp(r). The theorems `retention_derivative` and `response_derivative` prove

    a_t = exp(−λ δ_t)           ∂a_t/∂r = −λ δ_t a_t
    d_t = (1−a_t)/λ            ∂d_t/∂r = δ_t a_t − d_t.

The constructor `ScheduleReal.timed` supplies these proofs for each step. Theorem `timed_freeze` identifies the corresponding tuple used by the algebraic scan. Durations can differ at all positions. At δ_t = 1 the formulas reduce to the unit-step rule.

The scope excludes derivatives with respect to the schedule, a separate learned rate for each step, feedback from outputs into coefficients, nonlinear state transitions and verification of device arithmetic. It covers one scalar filter. Computational speed, peak memory, recursion stack size and the cost of supplying coefficients require separate analysis.

## Verification

Lean 4.19.0 checked both sources with warnings treated as errors. `check.json` lists dependencies of the 15 principal results and SHA-256 fingerprints of the sources and the mathlib dependency manifest. The check used an existing local mathlib build. A compatible Lake configuration is included, pinned to mathlib commit `c44e0c8ee63ca166450922a373c7409c5d26b00b`.

From this directory with Lean 4.19.0, the algebra alone can be checked with

```sh
lean -DwarningAsError=true -o VariableScan.olean VariableScan.lean
```

In a new checkout, first provision mathlib with `lake update` and `lake exe cache get` if necessary. In a POSIX shell, check the real derivative proof with

```sh
lake env sh -c 'export LEAN_PATH=".:$LEAN_PATH" && lean -DwarningAsError=true ScheduleReal.lean'
```

In PowerShell the current directory can be prepended to the Lean search path as follows.

```powershell
lake env powershell -NoProfile -Command '$env:LEAN_PATH = ".;" + $env:LEAN_PATH; lean -DwarningAsError=true ScheduleReal.lean; exit $LASTEXITCODE'
```
