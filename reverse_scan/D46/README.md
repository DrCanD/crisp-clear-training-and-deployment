# D46 | A whole update with row-by-row derivative delivery

Can the single reverse scan reduce the arrays needed for a full update after counting the rest of the network? On 32 SHD recordings it removed a median of 209.5 KiB of buffered derivatives and saved boundary states from the blocked two-scan implementation. The same byte difference accounts for 5.28% of all explicit arrays when both layers keep their activations in memory and 18.57% when both write them to a temporary file. These are medians of paired percentages computed within each recording. The experiment measures the allocations in two concrete programs. It makes no claim about hardware memory capacity, speed or recognition performance.

## Results

Each recording contributes the same training problem to both schedules under both storage policies. T ranges from 1,164 to 3,779, with a median of 2,840.

| Explicit arrays (KiB) | One reverse scan, median | Two scans, median | Paired reduction, median (quartiles) |
|---|---:|---:|---:|
| Reverse workspace | 27.5 | 237.0 | 88.40% (86.68–89.12) |
| All arrays, activations in memory | 3,758.30 | 3,967.80 | 5.28% (5.08–5.63) |
| All arrays, activations on file | 919.04 | 1,127.80 | 18.57% (16.45–19.53) |

The file case retains 895.15–938.08 KiB of explicit numerical arrays with one scan and 1,030.43–1,180.08 KiB with the blocked implementation. Each writes T KiB of activations. The one-scan implementation reads T KiB, and the blocked implementation reads 1.5 T KiB because its forward sensitivity sweep uses the first hidden layer's activation a second time. These are logical file operations. The operating system may cache some or all of the contents. Neither scan stores a full-length array of derivatives passed between layers.

Independent PyTorch backpropagation through the complete sequence gave the reference loss, 12 parameter gradients and plain SGD update for each of the 32 inputs. Across all 128 checks, the largest absolute loss discrepancy was 8.89 × 10⁻¹⁶ or less. The largest relative L2 errors of the concatenated full gradient and of the actual change in parameters were 1.78 × 10⁻¹⁵ and 1.34 × 10⁻¹⁴, respectively. These are separate from comparing the full updated weights, which include the larger initial values. For a given schedule the two activation stores produced identical gradient and updated-weight hashes on each record.

## What is trained

D46 uses the exact ordering and event representation of D43. Simultaneous events are counted by channel. A vector is held until the next distinct timestamp, with a final hold of 10.927734375 ms. The inputs comprise 266,295 events at 86,294 steps across SHD test rows 0–31. The times are fixed. Each record starts from a fresh copy of one initialization and uses its true class to check a single update. The updated weights are discarded. This use of test labels serves only to verify algebra and implementation. There is no test accuracy estimate or model selection.

The compact model here has a different purpose from the archived classifier in D43. D46 tests an entire step from a fixed initialization. It has 51,860 trainable scalars. The 700 input channels are projected to 64, followed by a bank of four filters per channel and tanh of the mixed response. A 64-to-64 projection, another bank and another tanh follow. A 20-class linear readout uses the temporal mean of the second activation. Cross entropy and SGD with step size 0.01 complete the update. All projections and biases, log rates, mixing weights and the two nonzero initial state arrays are trainable. The initialization, acceptance criteria and policy choices were recorded before running D46 in [protocol.md](protocol.md).

The reference materializes a 700-channel count matrix and differentiates a chronological stored-state recurrence in float64. In the two implementations under test, each input projection sums the relevant weight rows with multiplicity. The backward pass reconstructs only one projected input at a time. Each upper-bank input derivative passes immediately through the projection and lower tanh before producing the lower-bank input derivative. The derivative for each event updates its input projection gradient. The final step overwrites the gradient buffers with their scaled values and updates all parameters in place.

## Array accounting

The two programs register the byte size of each distinct owned numerical array in the step. Both keep the same arrays throughout. An in-memory tape stores both tanh outputs, or the same two rows are written and read through an unbuffered temporary file. In both cases the derivative buffers and filter checkpoints, if present, stay in memory. The reference and validation harness sit outside the measured step.

| Component | Bytes |
|---|---:|
| Sparse inputs for E events and T steps | 8T + 4(T + 1) + 2E |
| Model parameters | 414,880 |
| All parameter gradients | 414,880 |
| Common projection, activation, pooling, classifier and outer-product work arrays | 34,976 |
| Fixed reverse arrays | 28,160 |
| RAM tape, if selected | 1,024 T |
| Waiting derivatives in the two-scan schedule | 1,024 C |
| Saved noninitial states in the two-scan schedule | 4,096 (ceil(T/C) − 1) |

Common work arrays include the two 64-element rows used to read and write activations, one projection row, one pooled row, 20 logits and a 64 × 64 matrix for the projection gradient. The fixed reverse arrays comprise three 64-element derivative rows and thirteen 64 × 4 arrays. Two of the thirteen hold positive rates, five hold the current interval coefficients and scratch, two hold forward states and then adjoints, and four hold reverse coefficient derivatives or the two terminal adjoints and a shared state/sensitivity pair. Both methods generate coefficients from the current interval. This fixed-array definition differs from D45, whose synthetic access test used a coefficient table and included certain parameter arrays inside its workspace.

For each recording the two-scan implementation tests every integer C from 1 through T for the sum of the last two rows and runs the smallest minimizer. The optimum capacities ranged from 65 to 122. Alternative algorithms may use different checkpoint placement, overwrite activations, trade recomputation for storage or move more arrays to disk. This count excludes temporary setup expressions, Python objects, array views without their own storage, library workspaces, allocator overhead, file caches, disk storage and the independent test harness. Device or process peak memory cannot be inferred from it.

## Reproduction

Run the standard-library checker in this directory. It independently verifies all capacity optima, event and step totals, the accounting formulas, logical file reads and writes, matched hashes, gradient and update errors, quartiles and medians.

```
python -B check.py
```

For a full rerun use a copy of this directory. INPUTS contains the original Raw/shd_test.h5. PRIVATE is a work directory outside the release. Alternatively use D43's private events.npz as the input to the second command. The input arrays and validation targets are never placed in the release folder.

```
python -B prepare.py INPUTS PRIVATE
python -B reference.py PRIVATE
python -B run.py PRIVATE 0 32
python -B report.py PRIVATE
python -B check.py
```

Preparation requires NumPy and h5py. The reference requires NumPy and PyTorch. The two streamed methods and aggregation need only NumPy. The packaged [summary.json](summary.json) identifies the environment, seed, source and protocol hashes. [pairs.csv](pairs.csv) gives within-record comparisons. [steps.csv](steps.csv) gives individual array bytes and numerical results. [errors.csv](errors.csv) separates parameter-gradient errors, the errors of the increments after subtraction from initial values, and updated-weight errors. Hashes test agreement within one execution environment. Different numerical libraries may change last-bit results.
