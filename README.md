# Exact gradients for linear filter banks in one reverse scan

**Research software and source tables · v3.5 · İsmail Can Dikmen, İstinye University**

This release isolates the reverse scan study from the wider CRISP and CLEAR repository. It preserves every file in the [verified research directory](https://github.com/DrCanD/crisp-clear-training-and-deployment/tree/b50bee1d1d66f02bb8c849298b0699fa80d916bc/reverse_scan). The [study guide](reverse_scan/README.md) describes the assumptions, the numerical comparisons and the limits of the measurements.

## Verify the results

Use Python 3.12 in an isolated environment. From the directory containing this README, run

```sh
python -m pip install numpy==2.4.4
python -B reverse_scan/check.py
python -B reverse_scan/check_extensions.py
python -B reverse_scan/check_scans.py
```

Each check ends with `PASS`. These checks use the supplied data on a CPU. Repeating training requires the original inputs and hardware. The [file manifest](reverse_scan/SHA256SUMS.txt) covers the research files. The [MATLAB directory](reverse_scan/FigureData/) provides six plotting functions and their input tables.

## Citation and reuse

Cite this release for the single scan experiments. The [earlier software release](https://doi.org/10.5281/zenodo.24469694) documents the original training and deployment framework.

The author's code is under the [MIT license](LICENSE). The author's generated tables are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit İsmail Can Dikmen, the study title and version, link the license and indicate changes. Third-party materials remain subject to their original terms.
