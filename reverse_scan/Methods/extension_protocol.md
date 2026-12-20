# Paper 2, exploratory tests decided before fitting the extensions

8 December 2026. These analyses are separate from the three main development comparisons. The same numbered initializations are reused to make within-task pairs. They do not provide independent replications across tasks. No official test file is needed.

## Delayed equality using actual digit recordings

Recover all examples of the original SHD training file in recording order from the two binned development files. Fit with speakers 0, 1, 2, 3, 6, 7, 8 and 9. Evaluate on speakers 10 and 11. Hold out no example by label. This split is independent across speakers within this experiment only. It uses recordings previously seen in the main development experiment. Use a new model with no parameter transfer.

Fixed design seed 52008. For each speaker use 16 groups per language. Choose two different digit classes A and B within the same language. Choose two distinct recordings of each. Produce AA, AB, BA and BB by crossing early and late recordings. Every first and last recording has both targets, as does every distractor sequence. Zero, two or six intervening utterances are drawn without replacement per group, excluding all its endpoints. The same intervening utterances are used in all four rows. Use nested prefixes of that distractor list across delays. Reuse across groups is allowed. Pool adjacent sets of 10 channels by summation. Keep all 100 time points per recording. Evaluate the unchanged final model on last-only inputs with earlier samples replaced by zeros and on a permutation of the first recordings that keeps the first waveform marginal but makes the inputs exactly paired across opposite labels. Both controls are 50% by construction under deterministic inference. Accuracy on the unmodified task is the empirical result. As a data check only, fit a fixed digit-supervised ridge classifier on the training speakers and compare its two endpoint predictions. This privileged control knows the endpoints and receives auxiliary labels.

## Continuous input

Use the archived MHEALTH participant split. Fit with 1, 3, 6, 8 and evaluate on 2, 7. Do not open any other participant's log. Use the 21 movement channels, excluding ECG. A duration audit before training identifies 10 classes with at least 1,600 consecutive samples per participant (1 to 4 and 6 to 11). One window per subject and class. Take the first 100, 400 or 1,600 native samples from the first qualifying uninterrupted span. No resampling, padding inside sequences, joining or repeating. Channel centring and scaling use each length's training set only. Classification is over the full window, hence success alone cannot establish long-range memory. This small, two-participant validation is exploratory.

## Training and analysis

Run the same four CRISP implementations, hard-reset LIF and the in-house causal parallel control, H=64, depth 2, eight CRISP modes, block length 100, five seeds 51001 to 51005. Use 16 epochs of 32 updates on groups of 32 for equality and 32 epochs of five updates on groups of eight for activity. AdamW, masks and schedules as in the main training. Final accuracy and per-participant accuracy are the endpoints, with no selection on validation. Validation statistics come from 64 training inputs balanced over each speaker and language (the first quartet from each stratum), or all 40 inputs in the activity experiment. Report grouped paired uncertainty, with the distinct number of speakers or people always visible.

## Device controls

Use a single warmed model and optimizer for a separate end-to-end wall-time and allocated-memory audit. For a fixed batch, select the fastest feasible sequence block length using independent calibration timings and then report held-out timing repetitions, keeping all methods below the same measured allocation cap for that task. Exclude graph compilation from warm times. Measure native temporal autograd with and without checkpointing separately on reduced cases where feasible. Always label time under a shared interleaved schedule separately from the isolated wall-time measurements. No TPU timing may be inferred from these experiments.
