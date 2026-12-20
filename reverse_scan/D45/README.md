# D45 | Gradients when output derivatives arrive in reverse order

This CPU experiment tests an access pattern. At each time step a source supplies one row of 64 output derivatives. It waits for the corresponding input gradient before supplying the next row. The same interface works for all tested schedules. The question is what each implementation must keep for **parameter gradients** while meeting that interface.

## Main comparison

Two banks of 64 channels have four filters per channel, with tanh between the banks. Each filter has its own log rate and signed mixing weight. The entering states and terminal state derivatives are nonzero in both banks. The first bank receives the second bank's input gradient through the tanh derivative at the same time step.

| Steps | Best tested checkpoint block | Single reverse, unit clock | Blocked sensitivities, unit clock | Single reverse, irregular clock | Blocked sensitivities, irregular clock |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 20 | 57.5 | 93.5 | 105.5 | 141.5 |
| 1,600 | 80 | 57.5 | 213.5 | 105.5 | 261.5 |
| 25,600 | 320 | 57.5 | 693.5 | 105.5 | 741.5 |

All entries are KiB of explicitly owned binary64 numerical arrays during differentiation. The gradients, decoder coefficients, state supplied to each block, layer-to-layer derivative row, external input derivative row and fixed scratch are included. At T = 25,600 the best block stores 320 KiB of waiting derivatives and 316 KiB of internal checkpoints. The single reverse sweep has neither of these histories. It reads each projected input once during differentiation and reconstructs no intermediate state.

The block results minimize storage for **one specified implementation**. This implementation uses equal block capacities in both banks, one output-derivative buffer per bank, direct storage of all noninitial block-entry states and one forward replay inside each block. A schedule with a different traversal, storage policy or recomputation tradeoff can use a different amount of memory. There is no comparison of execution time or measurement of total GPU or process allocation here.

## Accounting

Two 64 by 4 arrays of doubles, one per bank, use 4 KiB. Two rows of 64 doubles use 1 KiB. For block capacity C, the extra storage over the single reverse code in KiB is

    C + 4 (ceil(T/C) - 1) >= C + 4 T/C - 4 >= 4 sqrt(T) - 4.

For these three lengths C = 2 sqrt(T) is an integer divisor of T. It is the only equality case. The optimum run enumerates all integer capacities from 1 to T and then executes the selected schedule. No optimization on gradient error enters this choice.

- Each bank owns four coefficient arrays per distinct interval (a, d and their two log-rate derivatives). The constant clock uses 16 KiB across both banks. The four-interval lookup uses 64 KiB. The irregular clock is a fixed 13-position cycle, indexed on demand. There is no time tape or gradient with respect to the interval law.
- The remaining single-scan workspace is 41.5 KiB. This includes 28 KiB for mixtures, entering states, running adjoints, parameter gradients and reverse sensitivities, 1 KiB for two derivative rows, and 12.5 KiB scratch. The buffered implementation has the same fixed total with 8.5 KiB scratch. The stored-trace implementation uses 4 KiB less fixed space.
- For both clocks the external input and intervening tanh activation each occupy T by 64 doubles. Together they use 100 KiB, 1,600 KiB and 25 MiB respectively, common to every schedule. The one-row external source uses 512 bytes. The output sink retains no gradient sequence.
- The file-backed run reads one row per step from each of the two external tapes and uses no in-memory reference trajectory. These two readers plus the source occupy 1.5 KiB, separately recorded. Their use raises explicit scan-plus-row storage to 59 or 107 KiB. The resulting byte digest includes all emitted input gradients and both banks' parameter and entering-state derivatives. It matches the corresponding in-memory test in all six cases.
- Workspace excludes external model arguments (two sets of log rates, mixtures, initial states and terminal cotangents totalling 16 KiB), the shared tapes, test oracles, generator state, scalar metadata, setup expressions, library-internal buffers, file-system caches and allocator overhead. Arrays copied into a bank count there. The table concerns the buffers in the differentiation loop. It is not a bound on an entire network's training memory.

## Schedules and numerical checks

1. `one_reverse` differentiates the reverse coefficient during a single visit. No past g rows are kept.
2. `two_buffer` sends input gradients immediately but retains g at each bank for a forward sensitivity sweep over the whole block.
3. `two_traces` stores the forward states and sensitivities for both banks first. It contracts them as g arrives and needs no g buffer.
4. `two_block*` saves noninitial block entries and waits for a block of g per bank. It then replays states and sensitivities in ascending time, using the incoming terminal adjoint for that block.

The reference differentiates the stored forward states. A separate complex-step perturbation checks its directional derivative jointly in all inputs, log rates, mixing weights and entering states. Each method is compared with every input derivative and both banks' full parameter and initial-state gradients. Joint relative error means the Euclidean norm of the concatenated discrepancy divided by the reference norm. Among the six single-scan tests the maximum was 7.13e-15 or less. The irregular-clock test uses a_t = exp(-lambda Delta_t), d_t = -expm1(-lambda Delta_t)/lambda and log-rate derivatives -lambda Delta_t a_t and Delta_t a_t - d_t. The rate and mixture remain shared across time.

## Files and reproduction

The initial unit-clock study is recorded in protocol.md, stream_test.py and results.csv. The irregular/ directory holds the follow-up clock protocol, comparisons and file replay. The optimum/ directory holds a third, explicitly identified follow-up on the best block size. The 12 initial settings recur in the larger matrix and should not be counted as independent repetitions.

The archived check uses only the Python standard library. From this directory run

    python -B check.py

For a CPU rerun use Python 3.12 and NumPy 2.4.4. The first script is optional if only reproducing the expanded study. Use a fresh working folder.

    python -B stream_test.py initial_rerun.csv
    python -B irregular/paired.py work
    python -B irregular/no_history.py work
    python -B optimum/optimal.py optimal_rerun.csv
    python -B check.py work

The last command checks the newly generated paired and file-replay records with the archived optimum and initial tables. The optimum script verifies its own replay. Byte digests are compared within an environment. Floating-point libraries can change their values across machines.

In the CSV files, history includes g buffers or stored h and e, while checkpoints counts the noninitial incoming states. The workspace column is fixed_incl_scratch + history + checkpoints. Scratch is a subset of fixed_incl_scratch. full_history_arrays includes only time arrays of length T held by the schedule. g_rows_per_bank is the peak buffered g rows beyond the current source or derivative vectors, and g_max_lag counts subsequent rows received before contraction. dx_lag is always zero. state_rebuilds_per_bank and x_reads_per_bank count the differentiation loop, excluding the traces or checkpoint setup. A bank step is one vector update of all channels and filters.
