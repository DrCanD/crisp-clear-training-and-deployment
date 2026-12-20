# D43 | Do the gradients still agree at observed event times?

A shared log rate can generate a different transition at every step. This experiment checks the gradients of that recurrence at fixed, irregular SHD event times. It uses the archived one-scan network for the first seed (51001), a true label for every recording and no optimization. The archived model was originally trained on 100 time bins. Here the same parameters drive an irregularly sampled model. The test concerns numerical differentiation only. It measures neither classification quality nor execution speed.

## Numerical result

Grouping 266,295 events at simultaneous times gave 86,294 steps across the 32 recordings, with a median of 2,840 steps per recording. The 86,262 observed gaps ranged from 30.5 microseconds to 22.95 milliseconds. The largest relative L2 error across the 2,560 derivative comparisons was 1.11 × 10⁻¹³. Replacing each recording's gaps and final hold with their mean changed the log-rate gradient by a median of 1.62 times its original norm. The latter contrast compares two input timing conventions. The derivative errors compare two calculations on the same timing convention.

## Signal and network

Take the first 32 rows of the official test file in their original order. At each distinct timestamp, add up the number of events in each of 700 auditory channels. Hold that vector until the next distinct timestamp. Simultaneous events share one vector. There is no division by the interval length, interpolation or resampling. The signal starts at the first event, and a terminal hold of one nominal time unit lets the last observation contribute. The original unit is 1.0927734375 s divided by 100, or 10.927734375 ms. The final hold is a convention. The other durations come from the recorded gaps. For the control, use each recording's mean interval at every step. This preserves the input vectors, total duration, number of inputs and label. The hold convention describes a piecewise constant input. It does not treat the events as instantaneous jumps in the state.

The four hidden layers each contain 256 neurons with eight filters. The readout has 20 outputs and one filter per output. Each filter integrates the projected input over its own interval. The calculation uses slope 5, no dropout and normalization per channel across the steps of one recording, with the population variance and epsilon 10⁻⁵. All means and variances in that operation are differentiable. Every model parameter is the archived value. The loss uses the official 20-class label, cross entropy on the time-averaged class scores and the original penalty of 0.02 times the squared deviation of the mean hidden probability from 0.1. No test record is used to fit any weight, threshold or normalization constant for other records.

## What the comparison checks

The duration Δₜ is fixed. For the shared log rate r and λ = exp(r), use

    aₜ = exp(−λ Δₜ)                 dₜ = −expm1(−λ Δₜ) / λ
    ∂aₜ/∂r = −λ Δₜ aₜ              ∂dₜ/∂r = Δₜ aₜ − dₜ.

The reference uses PyTorch automatic differentiation through all five banks, normalization and the loss in float64. It evaluates a separate closed form over short stretches of 32 steps. Within a stretch it constructs the homogeneous response Aₜ from cumulative elapsed time and computes hₜ = Aₜ(h₀ + Σⱼ≤ₜ dⱼxⱼ/Aⱼ). Its computational graph remains connected across the entire sequence. This reference calculation is independent of the manual reverse equations. Only the reference uses this division.

The two manual derivatives use NumPy float64 and 25-step blocks. The common forward recurrence saves entering states for the blocks. It also compares filter outputs with the reference. Each manual derivative receives the derivative at the output of the bank from the full reference loss. The one-scan and two-scan derivatives both propagate their own boundary derivatives backward across blocks. They use the same fixed intervals, including the final partial block. Each bank starts at zero. Interior entering states arise from the recording. The one-scan rule includes the two corrections from the entering state. The two-scan rule recomputes states and log-rate sensitivities during the forward visit to each block. For convenience, the checking code caches coefficient values by distinct interval. This choice gives no performance or memory estimate for an optimized implementation.

Compare derivatives of the projected input sequence x, log rate r, mixing weight m and initial filter state h₀. Errors are measured for a whole derivative tensor within a bank and a recording. The relative error divides the L2 norm of the difference by the reference norm with floor 10⁻³⁰. The absolute error is the largest absolute component difference. The control also compares the concatenated reference log-rate gradients of all five banks. That comparison divides the L2 norm of the grid difference by the norm on observed intervals, with the same floor.

## Reproduce the numbers

The summary and arithmetic checks need only Python 3. Run in this folder.

```
python -B check.py
```

To regenerate the private event arrays and rerun the gradient experiment, supply the separate local input directory and a new private work directory. Run on a copy to preserve the released tables. INPUTS must contain the original Raw/shd_test.h5 and Models/Paper2_Models.zip. The latter archive contains the frozen network and is excluded here. The extraction requires NumPy and h5py. The later steps require NumPy and PyTorch and can run in a different Python environment.

```
python -B prepare.py INPUTS PRIVATE
python -B gradients.py INPUTS PRIVATE 0 32
python -B report.py PRIVATE
python -B check.py
```

The last two arguments to gradients.py are zero-based start and exclusive end indices. Two independent processes may handle 0 through 15 and 16 through 31. Wait for both before building the report. The input directory must contain Raw/shd_test.h5 and Models/Paper2_Models.zip. Their validated hashes, the archive member identity and the software versions appear in run.json. The model and event arrays remain separate from this release.

The original specification is [protocol.md](protocol.md). Each row in [records.csv](records.csv) gives one recording with total duration and interval statistics in nominal time units. The interval statistics in [run.json](run.json) additionally give raw observed gaps in seconds, excluding the appended hold. The table in [checks.csv](checks.csv) covers 32 records × 2 grids × 5 banks × 2 derivative methods × 4 gradient families. The two methods are named one and two. Banks 1 to 4 are hidden layers and bank 5 is the readout. The table in [summary.csv](summary.csv) aggregates each combination of method, grid and derivative family. Counts describe numerical checks on shared data. They are not independent statistical trials.
