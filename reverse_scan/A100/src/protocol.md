# Paper 2 revision, D35 through D37

Do not publish the input package. It contains locally prepared research inputs. The output ZIP contains code, raw observations, model weights, predictions and logs. No upload, sharing or submission is performed by the scripts. All three stages run in order in separate processes on the current A100. A failed stage retains its logs and does not prevent an independent stage from running.

## D35. Equivalent filter bank implementations

Measure one complete fixed-batch training update on the first SHD and SSC development minibatches at T=100 and on separately standardized MHEALTH training windows of T=100,400,1600. Use K=8. At T=1600 also use K=1,2,4,16 on MHEALTH. Keep readout K=1, hidden projections, masks, batch normalization, weights, optimizer and loss identical within each comparison. Initial state is zero and final state has no loss. Compare rematerialized BPTT, two-scan CLEAR, one-scan CLEAR, grouped Conv1d and linear causal FFT convolution. Include kernel generation, gradient and parameter update. The convolution backend selects its own implementation. No elapsed training or accuracy claim follows from these repetitions.

All three recurrent paths have a full-length setting and two shorter blocks. Choose the minimum median on five calibration groups after three warmups and separately report the full-length comparison. The 22 subsequent groups per configuration use balanced order and its reverse. Each method occupies every slot twice. Report all rows and attempted configurations. Compare to FP64 autograd for operator checks and to the reference full-network gradient before timing. Use a 1e-4 relative L2 tolerance. Memory records are peak live PyTorch tensor allocations measured over the warmed step and graph capture plus common inputs, excluding context, allocator cache and other models.

## D36. SHD filter count

Use K=1,2,4,8, seeds 51001 through 51005. Keep width 256, depth 4, single-mode readout, T=100, C=25, batch 128. Use 24 epochs per model, AdamW and the archived schedule. Within each seed keep all non-filter tensors, sampling order and dropout shared. Use log-spaced rates from 0.05 to 2.5, with the geometric center for a single filter. Keep the same first K noise columns and scale the mixing coefficients by the reciprocal square root of K. K=8 recovers the original initialization. Width stays fixed and parameter counts are reported.

Balance the order of four training updates every step. Report CUDA update time, warmed incremental tensor peak, validation accuracy, time to three consecutive 85% validation hits when attained, final official test score on all 2,264 examples and the separate 1,840-example test on two speakers absent from training. No test selection or early stopping. Calibration uses the same 512 training examples within each seed. The time-only sweep includes K=16. It uses two balanced warmup cycles, two evaluation cycles with reverse order, and three graph replays per timing group. These repetitions are separate from the 20 training runs.

## D37. Differentiation of the reverse filter

JAX synthetic operator study with common forward recurrence, nonzero incoming state and fixed output and terminal derivatives. Compare native AD, whole-recurrence reverse-filter JVP, stepwise reverse-filter JVP and the manual reverse scan on eight matched shapes. Require output and gradient agreement, 4 warmups and 24 balanced measurements per method. Compiler buffer estimates are separate from measured allocator peaks. No wall-clock training inference is intended.

## Audit

Results include software versions, UTC timestamps, device type, raw timing repetitions, gradient checks, per-stage logs, configuration and checksums. The runner writes cumulative recovery archives after each stage. If stopped intentionally, no automatic resume is scheduled.
