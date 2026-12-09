# Training changes where spike sampling disrupts decisions

This directory contains the analysis of aggregate results for the nine experiments in Extended Data Table 1. The main question is whether changing the site targeted by a training penalty alters the relative cost of sampling, and how the resulting models perform when each selects its own site on calibration data.

## Reproduce the comparisons

From the repository root, use a Python environment with NumPy and pandas. The checks were tested with Python 3.12, NumPy 2.4.4 and pandas 2.3.3.

```sh
python -m pip install numpy pandas
python sampling_sites/analyze.py
```

The script reads local tables, writes its results to the terminal and exits with a nonzero status on a failed check. It runs on a CPU without downloading data, fitting models or importing the training package. Relative paths in the script are resolved from its own location.

| Experiment | Aggregate inputs in `tables/` | Main calculation |
|---|---|---|
| 1 | `historical_sites.csv` | Original SHD and SSC correct counts and sampling costs |
| 2 | `intervention.csv` | Paired rankings at two penalty strengths, variance changes and deterministic tolerance |
| 3 | `deployment.csv`, `controls.csv`, `readouts.csv`, `selected_contrasts.json`, `reference_seeds.csv`, `reference_contrasts.csv` | Selected and fixed-site effects, active controls and all entries of Supplementary Table S7 |
| 4 | `ranking_by_seed.csv` | N-CARS ranking, excluding development rows for SHD and SSC |
| 5 | `held_out_rankings.csv` | Two-site and four-site rankings on smartphone activities and DVS Gesture |
| 6 | `signed_risk.csv` | Signed risk and margin rule on sports activities and speaker identity |
| 7 | `induced_errors.csv` | Induced-error and margin rules on pen and Arabic digits |
| 8 | `six_pairs_by_seed.csv`, `six_pairs_effects.csv` | Selection among six pairs on wrist activities and the reused Arabic digit test set |
| 9 | `audiomnist.csv`, `audiomnist_contrasts.csv` | Fixed-pair interaction and independently selected accuracy on AudioMNIST |

## Interpret the records

- Accuracy changes and costs are in percentage points. In experiment 1, `probability_accuracy` and `sampled_accuracy` are fractions. Figure 1 plots sampled minus deterministic accuracy, so the plotted difference is the negative of the cost.
- In experiment 2, `D` is early minus late sampled accuracy. Trajectories, training seeds and sampling draws are different units. The bootstrap resamples each training seed jointly across both tasks. The reversal criterion uses the two saved Monte Carlo interval limits for each fit.
- In experiment 3, `audio` denotes N-TIDIGITS18. The label `wearable` in the contrast file denotes the equal-weight mean of EMG gestures and body activity. The `mf` fields give deterministic accuracy. Arms A and B are conventional training and the unit late penalty. C and D are the two continuation controls.
- For Table S7, the selection indicators in `reference_seeds.csv` are 0 for early and 1 for late. Each of the two paths from conventional to penalized training sums to the same change before rounding. In `reference_contrasts.csv`, `fixed_interaction` is the difference between the training effects at fixed sites. The older label `interaction` describes the change in attribution when the order of the two steps is exchanged.
- In experiment 8, `adl` denotes wrist activities. Experiment 7 used the same Arabic test recordings, so the experiment 8 result is exploratory. The two rows correspond to one dataset in the total of 16.
- For experiment 9 the columns `g01` through `g23` index pairs of the four sites in execution order, starting at zero. The clean and noisy views share utterances. The analysis reports the clean comparison with the unit late penalty.

The released tables contain aggregate or model-level results. They exclude recordings, participant records, recording identifiers, individual predictions and the separate Turkish keyword pilot. The script recomputes seed-level estimates and checks saved interval limits. Rebuilding crossed bootstrap intervals over people and training seeds requires participant-level inputs that are outside this public directory. The original CRISP and CLEAR Zenodo versions predate these comparisons.

## Rebuild the figures

The MATLAB source contains all plotting inputs. With MATLAB R2025b, run the following from the repository root.

```matlab
addpath(fullfile(pwd, 'sampling_sites', 'figures'))
make_nmi_figures('all', fullfile(pwd, 'outputs', 'sampling_figures'))
```

The command produces five main figures and six supplementary figures as vector PDFs, editable FIG files and PNG previews. The sixteen CSV files next to the MATLAB source contain the numeric matrices used in those figures. The Python check compares every matrix with its CSV counterpart. Supplementary figures S1 to S6 cover N-CARS ranking, N-CARS losses, held-out participants, signed risk, induced errors and voting, respectively.
