# Scientific traceability

## Proof and numerical checks

Proof/SingleScan.lean treats the scalar finite-block identity, the derivative terms at the entry state and the transfer across two consecutive blocks. Proof/check.json lists eight checked results and the axioms they depend on. The proof takes the coefficient derivatives as inputs. Floating point kernels have separate checks.

Methods/verify_reverse.js gives the independent scalar calculation. SourceData/boundary_gradients.csv has eight lengths, two parameter and boundary settings and three seeds per precision. At a block size of 25, six lengths cross at least one boundary. This gives 36 linked cases out of 48 per precision. The two precisions give 96 rows. The blocked and cut columns distinguish passing and detaching the incoming derivative. SourceData/operator_checks.csv, network_checks.csv, tpu_operators.csv and tpu_checks.csv treat network and device agreement.

## Earlier training

The following paths are relative to SourceData unless noted otherwise.

| Quantity | Records | Interpretation |
| --- | --- | --- |
| Sustained validation target | epochs.csv, tpu_epochs.csv, l4_epochs.csv, training_times.csv, target_summary.csv | The third consecutive epoch at or above target confirms the hit. SHD uses 85%, SSC 50% and DVS Gesture 60%. |
| Timing sensitivity | l4_targets.csv, l4_summary.csv | The 90% SHD and 70% SSC targets reuse the same L4 runs. |
| Test accuracy | official_runs.csv, official_summary.csv, official_paired.csv | Five seeds per method. A saved and recomputed path with equal final digests shares one evaluation. Test and restricted test counts have different denominators on SHD. |
| Speaker uncertainty | ssc_cluster_counts.csv, ssc_speakers.json | One anonymous row per test speaker. Correct counts sum over five seeds. The same 498 speaker rows are resampled jointly, 10,000 times. |
| Allocation and fixed batches | gpu_update_memory.csv, block_times.csv, block_grid.csv, memory_caps.csv, budget_pairs.csv | The warmed incremental allocation in training differs from the total peak in the block grid. Selection and evaluation use separate timing groups. |
| Execution order | order_check.csv, order_summary.csv | The later order check covers the two speech tasks and gesture using the calibrated blocks. |
| Activity recognition | long_runs.csv, long_summary.csv, movement_runs.csv, movement_summary.csv | The first two tables contain the training clock and validation results on two participants. The last two report the four other test participants. The three lengths are nested windows. |

Training time on the RTX and TPU is cumulative update time. L4 time starts after input staging and includes setup, warmup and validation. The original architecture controls remain in the matched histories so the run accounting is intact. Their different loss or dynamics do not support an isolated comparison of gradient rules.

For the RTX implementation see Methods/core.py, kernels.py, train.py, device.py, confirm_speed.py and long_tasks.py. Methods/Paper2_TPU_VM.py is the portable TPU driver. Methods/L4 contains the timing harness and its protocol. Reference contains the earlier project modules used by that harness.

## D35 through D37 on the A100

All following data files are under A100/results. Source code is under A100/src. The device, software versions and stage states are in run.json. This section covers three questions.

### D35. Cost of a complete training update

d35.py compares recomputation, two scans, one scan, grouped Conv1d and FFT convolution. Initial states are zero and the terminal state has no separate loss. The convolution kernel and its derivative are part of the update. d35_operator.csv records the small independent FP64 comparisons. d35_updates.csv gives 99 configurations in nine task, length and filter settings. Each row in d35_timings.csv measures one group on a fixed batch. Each configuration has three warmups, five calibration groups and 22 evaluation groups.

Filter chosen = 1 for calibration-selected comparisons. Filter full_block = 1 for the complete sequence. The evaluation groups are matched by group index within a task, T and K. The peak column takes the larger of the warmed and captured tensor allocations with the common inputs included. A percentage of another method's peak is 100 times the ratio of the peaks. The percentage saved is its complement.

### D36. Filter count on SHD

d36.py uses K of 1, 2, 4 and 8, with seeds 51001 through 51005. d36_runs.csv and d36_summary.csv give 20 trained models. The five d36_epochs files contain 480 epoch rows. The five d36_timings files contain 27,840 updates. d36_sweep.csv includes K of 16 only for the fixed batch cost comparison. d36_checks.csv contains the derivative checks. The reported memory increase here is relative to the live allocation before a warmed update.

The full test contains 2,264 recordings. The restricted subset contains 1,840 recordings from two speakers absent from training. Compare K using each seed as its own pair. A difference between percentages is in percentage points. To find the fraction of the gain retained by four filters, compute 100 times (A4 minus A1) divided by (A8 minus A1) using the unrounded mean restricted accuracies. Width remains fixed and parameter count changes with K.

### D37. One JAX operator

d37.py evaluates a synthetic scalar objective and its four derivatives. d37_operators.csv records the joint and component errors and executable buffer estimates. d37_times.csv contains 24 synchronized calls for each of 32 shape and method pairs after warmup. Match by shape and repetition. The four methods are native differentiation, a manual reverse scan, a Jacobian vector product through the whole reverse recurrence and a stepwise version. Compiled buffer estimates describe static requirements. The allocator peak in d37_summary.json covers the process as a whole.

### Paired results

Time savings equal 100 times (1 minus the candidate time divided by the reference time) within each pair. Report the median of those percentages. A negative result means the candidate took longer. The median times printed for two methods can come from different pairs. Training seeds, fixed batch timing groups and repeated synthetic calls are separate units.

## Release preparation

The earlier archive has been reduced to the data and software relevant to this manuscript. The published boundary table uses descriptive column names. Long sequence tables contain only activity recognition. Unrelated cue analyses, superseded notebooks and old plotting material were omitted. Full historical protocol files can mention those additional controls. The input readers use portable relative defaults and activity is the default long task. The original release checker was adapted to the selected tables. Shared modules occur once under Methods. Application code for the revision is the measured version, with the unused local directory default in core.py replaced by a relative development path.

A100/verify_tables.py compares all public calculation results to the archived paired summaries. No classifier is run by the check. Original full audit counts are distinct from verification on these shared tables.

## Article map

The six plotting tables are under FigureData. Each table contains the numerical inputs used by the corresponding MATLAB function in the companion project. The offline audit checks the six tables against the records below.

| Article item | Evidence | What is checked |
|---|---|---|
| Figure 1a | Proof/SingleScan.lean and Methods/core.py | A four-step sketch illustrates the direction of computation and the state histories kept by each schedule. |
| Figure 1b | FigureData/fig1.csv and A100/D38/results/d38_fixed.csv | The live allocation of stored BPTT minus one scan at B = 128 and C = T = 100 on SHD. The hidden trajectories occupy 4 × 128 × 100 × 256 × 4 × K bytes, or 50 K MiB. The measured difference exceeds this term by 1 MiB at K = 1 and matches it at the other four counts. |
| Figure 2 | FigureData/fig2.csv | A constructed pulse sequence and the two filter recurrences. The probabilities are computed from their mixture. |
| Figure 3 | A100/results/d36_runs.csv | Twenty trained models. Five seeds at each filter count. Accuracy uses the 1,840 disjoint examples. |
| Figure 4 | A100/D38/results/brackets.csv | The 50 memory-selected confirmations. The one-scan and two-scan batches agree in every task and filter-count pair. |
| Figure 5 | A100/D39/results/d39_times.csv and arm_times.csv | Six methods and execution modes per task. Each of the twelve bars or points is a median with the first and third quartiles from 36 groups. |
| Figure 6 | SourceData/training_times.csv | Eight device and task pairs, each with five matched training seeds. |
| Table 1 | Proof/SingleScan.lean, Methods/core.py and A100/extended_sources/kernels.py | Storage and traversal accounting. |
| Table 2 | A100/results/run.json, A100/D38/results/d38_setup.json, A100/D39/results/d39_setup.json and SourceData/tpu_environment.json | Device, clock and unit of measurement for each comparison. |
| Table 3 | Methods/results/split_audit.json and the data protocols in INPUTS.md | Dataset splits, windows and model settings. |
| Table 4 | A100/table4.csv, A100/results/d35_updates.csv and d35_timings.csv | Five calibrated implementations and five task and length pairs at K = 8. Recompute each time median, peak and the paired quartiles for one scan against two scans. |
| Table 5 | SourceData/official_runs.csv, official_summary.csv, official_paired.csv and ssc_cluster_counts.csv | Accuracy and paired comparisons. |
| Table 6 | A100/D38/results/shd_k4_matched_blocks.csv and fixed_pairs.csv, A100/table4.csv, A100/D39/results/paired_groups.csv and SourceData/training_times.csv | Measured choices by workload. The FFT saving on the long movement batch uses the reciprocal of each group ratio before taking the median. |

The synthetic D37 operator results appear in the article text. The earlier boundary derivative comparisons are numerical verification records. Neither is plotted as a separate figure.

## D38. A common memory budget

A100/D38/d38.py compares stored and replayed BPTT, two scans, one scan and FFT convolution at K = 1, 4, 8, 16 and 32. The fixed-batch study contains 130 configurations, three warm-up groups, five calibration groups and 26 evaluation groups per configuration. The 4,420 rows in d38_times.csv include those three stages. Each group times one eager AdamW update. Repetitions use the same initial state. The script verifies the losses, outputs and gradients before timing.

For the four filters on SHD, shd_k4_matched_blocks.csv uses the same block length for both methods, the same batch of 128 recordings and a sequence length of 100. The time calibration selected C = 100 for all four recurrent methods. C = 25 is a secondary comparison at the block length used in the filter count training experiment. These two comparisons concern a fixed batch on the 80 GB A100 and do not measure recognition accuracy.

Each row compares one scan with stored BPTT (bptt), replay BPTT (remat) or two scans (two). Within each block length, the audit matches the 26 evaluation groups in d38_times.csv by group number. A positive percentage means the single scan took less time. The quartiles are linearly interpolated at 25%, 50% and 75% of the interval between the first and last ordered percentages. The audit also checks the individual timing quartiles and the maximum live allocation for each method against d38_fixed.csv. Warmup and calibration groups do not contribute to the reported times.

The common allocator limit on the 80 GB A100 is 74,155 MiB. It reserves 6,493 MiB from the initial free memory. For each method the lowest peak allocation in calibration selects the primary block size. Ties favour the faster calibration median. In ten cases the fastest block is different and receives its own search. Capacity is the largest batch confirmed on the specified grid, with cyclic repetition of training examples if needed. The next unsuccessful size bounds the grid search. It does not establish a device-wide maximum.

The first pass tracked 868 attempts. A single successful update at a large batch did not always survive a warm-up and five subsequent updates. The original d38_done.json records 38 confirmed batches and 22 incomplete confirmations. The additional pass in recover.py retested only the missing keys under the same allocator limit. Its 73 attempts retain the failed confirmations as upper bounds and refine the range at smaller batch sizes. The two tables contain 60 confirmed batches in total. Every accepted batch survived one warm-up followed by five measured updates. All final upper bounds have an allocator failure. The label upper_protocol in brackets.csv distinguishes an unsuccessful single step from a failed repeated-update check. The two raw passes remain separate.

## D39. Execution mode on the same device

A100/D39/d39.py places one scan, two scans and FFT in eager and captured CUDA graph execution on one 40 GB A100. All six arms start each timed update from the same model and optimizer state. Each arm uses the same batch, dropout masks, loss and gradient clipping. One synchronized interval covers forward computation, the backward pass, clipping and the AdamW update. Restoring state, graph capture, warm-ups and numerical checks occur outside the interval.

The design uses six randomized Williams squares per task. Each arm occupies every slot six times and each ordered pair of adjacent arms occurs six times. The numerical audit checks 12 initial and 432 timed comparisons. It checks relative logits, clipped gradients and final parameters and the absolute loss difference. The pre-clipping gradient check is separate. Relative changes in the parameter increment are available as diagnostics. The paired summary reports time saved as a percentage within each group. Each reported interquartile range comes from the paired percentages. Repeated groups do not represent independent training fits.

The initial model and batch hashes match the corresponding D35 and D38 workloads at K = 8. The D38 and D39 times come from different sessions and GPU capacities. All six-way execution comparisons are computed inside D39.

## Record handling

The original D38, its recovery and the D39 archive digests are in A100/extended_history.json. The setup records retain digests of the original computations. SOURCE_MAP.csv compares this distribution to the corresponding v3.5 research bundle members. Training arrays, weights, predictions, private paths and session logs are excluded. The failure records preserve the cases and errors with local traceback paths removed. The portable core has a relative fallback for the input directory. The common modules for the two new experiments are stored once. The D38 recovery source documents the guard checks for the recorded session and its original manifest. The new numerical checks run independently of all measurement programs.


## Fixed sampling times and reverse delivery

D43 uses the first 32 official SHD test recordings and one frozen network. See records.csv for each length and the effect of equal spacing, checks.csv for each derivative, and summary.csv for maxima. A step represents a zero order hold of an auditory count vector. The reference supplies each bank's incoming derivative. Neither accuracy nor time on irregular events is estimated.

D44 contains VariableScan.lean for the finite algebraic calculation and ScheduleReal.lean for the real derivative and the rate coefficients. The extension uses the same log rate across all steps of a filter. The local calculation fixes the times, the output derivatives and the terminal derivative. See check.json for the checked declarations and dependencies.

D45 uses two banks with a pointwise link. The original test uses a unit step. The irregular directory repeats the comparison at one or four interval values. Its paired.csv records bytes, input derivative lag and gradient discrepancies. The second execution path reads the two common input rows from a file. The optimum directory checks the two buffers plus saved block entries over all integral block lengths. At lengths 100, 1600 and 25600 the minimizing lengths are 20, 80 and 320. The extra working space is 36, 156 and 636 KiB for this particular blocked schedule. At each length both schedules use the same external inputs and both return an input derivative before the next output derivative arrives. No statement about total CPU or GPU peak allocation follows from this comparison.

## Complete updates on recorded events

D46/summary.json, pairs.csv and steps.csv describe 32 recordings from the same SHD subset as D43. Each comparison uses both schedules with activations in memory and again with activations written to a file. Entering states are trainable. Each check starts from common parameters and discards the resulting weights. The 128 comparisons are numerical tests. The comparator chooses the smallest buffer plus checkpoint cost over every integer block length. The percentage denominator is the corresponding total of explicit numerical arrays for that comparator. File bytes, runtime overhead and processor caches are outside that total. The A100 experiments in the paper use their own directly measured memory definitions.

## Parallel order

D47/summary.csv and paired.csv describe a bank with nonzero boundary terms. The parallel baseline evaluates a tree in each direction and multiplies forward states by derivatives. The alternative evaluates a single tree of reverse maps with parameter sensitivities. The full gradient outputs are counted for all three implementations. Input tensors are listed separately. This test compares numerical agreement, dependency levels and the explicit tensor storage of the programs supplied. The timings of the GPU applications do not include these CPU trees.
