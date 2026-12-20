# Exact gradients for linear filter banks in one reverse scan

**Research release v3.5 · 20 December 2026**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25461882.svg)](https://doi.org/10.5281/zenodo.25461882) · [Citation file](CITATION.cff) · [Archived GitHub release](https://github.com/DrCanD/crisp-clear-training-and-deployment/releases/tag/reverse-scan-v3.5)

To cite the software and source data, use Dikmen, İ. C. (2026). *Exact gradients for linear filter banks in one reverse scan* (Version 3.5). Zenodo. [10.5281/zenodo.25461882](https://doi.org/10.5281/zenodo.25461882).

This directory accompanies the linear filter training study by İsmail Can Dikmen.
It includes the derivations checked in Lean, the programs used to measure training,
the numerical tables and six MATLAB plotting functions.

## Check the results on a CPU

Use Python 3.11 or 3.12 with NumPy. The offline checks were tested with Python
3.12.3 and NumPy 2.4.4. An environment that already has NumPy needs no installation.
In a fresh environment, install it with `python -m pip install numpy`.

From the repository root, run

```sh
python -B reverse_scan/check.py
python -B reverse_scan/check_extensions.py
python -B reverse_scan/check_scans.py
```

Each command ends with `PASS` on success. Keep Python assertions enabled.
The three checks read local files and require no GPU, training, recordings
or network access. They verify the stored evidence, including proof source
digests and recorded axiom dependencies. Rechecking the proofs themselves
requires Lean, as described below.

| Command | What it checks |
| --- | --- |
| [check.py](check.py) | Gradient errors, learning curves, test percentages, paired timing, 10,000 paired speaker resamples per comparison, A100 studies D35–D39 and figure data |
| [check_extensions.py](check_extensions.py) | D43 irregular timing, D44 theorem records and D45 working memory including exhaustive block-size minima |
| [check_scans.py](check_scans.py) | D46 whole parameter updates, agreement with the D43 inputs and D47 serial and tree calculations |

For a fresh numerical example with Node.js, run
`node reverse_scan/Methods/verify_reverse.js`. It computes 96 synthetic
cases and prints one JSON object per case. Compare `blocked` with `cut` to see
the effect of dropping a derivative at a block boundary. [The recorded
table](SourceData/boundary_gradients.csv) uses descriptive column names.

## What the result covers

One scalar filter updates its state according to

$$
h_t=a_t(r)h_{t-1}+d_t(r)x_t, \qquad y_t=m h_t.
$$

With the incoming output derivatives and the terminal state derivative fixed,
a single reverse pass computes derivatives for the inputs, entering state and
shared parameters. The coefficients may depend on a known time interval that
varies at each step. They are independent of the evolving state and the inputs.
The derivation applies separately to each filter in a bank.

This avoids storing or reconstructing the intermediate **filter states**.
The input sequence, other network activations and block boundaries can still
require storage. The identity is exact over the reals. Floating-point accuracy,
memory use and speed are measured separately. The scope excludes learning
event times and nonlinear state feedback.

## Find a result

| Study | Evidence and scope |
| --- | --- |
| [D35–D37](A100/src/protocol.md) | Matched training updates, filter counts and automatic differentiation checks. [Recorded results](A100/results/) |
| [D38](A100/D38/results/) | Fixed batches and capacity under a common allocation limit. The audit distinguishes 38 original confirmations from 22 repeated searches following allocation failures. |
| [D39](A100/D39/results/) | Eager and captured CUDA graph execution on the same GPU. [Paired comparisons](A100/D39/results/paired_summary.csv) |
| [D43](D43/) and [D44](D44/) | Gradients at observed and regular intervals on 32 recordings, plus the theorem for time-varying coefficients |
| [D45](D45/) | Two successive banks receiving one row of derivatives at a time |
| [D46](D46/) | Numerical arrays in 128 complete single-step updates checked against independent differentiation |
| [D47](D47/) | Storage used by three scan implementations on a CPU, with 54 derivative checks |

For example, in [D38 with four filters](A100/D38/results/shd_k4_matched_blocks.csv),
a batch of 128 spoken digits and one 100-step block, both CLEAR methods used
333 MiB of peak allocated GPU memory, compared with 533 MiB when the forward
states were stored. Across 26 paired groups the median time saving for one
reverse scan against recomputing those states was 6.06%. The preferred method
can change with workload and execution mode.

D45–D47 count specific numerical arrays. These counts cannot be read as
total device memory or timing measurements. D43 tests gradient agreement
at fixed weights. It makes no claim about accuracy after training at irregular
intervals. [TRACEABILITY.md](TRACEABILITY.md) links each comparison to its
tables and describes the clocks and denominators used.

## Proofs, figures and new experiments

- **Lean 4.19.0.** In [Proof](Proof/), run
  `lean -DwarningAsError=true SingleScan.lean`. [D44](D44/README.md)
  gives the algebra and the real derivative check with pinned mathlib
  dependencies. Use a working copy for optional builds.
- **MATLAB.** In a copy of [FigureData](FigureData/), run
  `make_fig1; make_fig2; make_fig3; make_fig4; make_fig5; make_fig6`
  in MATLAB. Each function reads its matching CSV table and writes its
  own figure files beside it. The source tables also pass the Python checks.
- **Fresh runs.** [INPUTS.md](INPUTS.md) describes separate input preparation
  and accelerator environments. Use private working copies for these runs.
  D43 needs the original frozen model. D46 needs the speech data and uses
  its own initialization. D45 and D47 include synthetic replay instructions.
  Historical harnesses in [Methods](Methods/) and [Reference](Reference/)
  document earlier measurements. Some require the original experiment tree.
  D38 deliberately tests allocation limits and requires a dedicated device.

## Provenance and reuse

[SHA256SUMS.txt](SHA256SUMS.txt) covers every supplied file except itself.
[SOURCE_MAP.csv](SOURCE_MAP.csv) records input and distributed digests for
the other files. The source archive was `Research_bundle.zip` v3.5 with SHA-256
`c68926ea8450d5ae7191b9a3c54da25b52f68783efda66212cab7007e0bc92f6`.
The six MATLAB functions come from the same release. Their input tables
match the archive byte for byte.

The distribution omits recordings, input arrays, individual predictions,
speaker identifiers, model weights, device traces and runtime logs.
The SSC bootstrap uses a table of group sizes and correct-count totals.
D44 records theorem names and dependencies in JSON. The allocation tables
keep failure categories and omit diagnostic messages. The offline audit
cannot repeat the private prediction or checkpoint comparisons.

Original code and documentation use the repository's [MIT license](../LICENSE).
The [reference notice](LICENSE_reference.txt) is retained. Study-authored
numerical tables are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Please credit İsmail Can Dikmen, *Exact gradients for linear filter banks in
one reverse scan*, v3.5, link to the license and indicate any changes.
External datasets, libraries and optional comparison implementations remain
subject to their own terms.
