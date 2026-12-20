# Reconstructing the inputs

This directory contains scientific source code and numerical summaries. Obtain the original recordings separately from the dataset providers under their terms. No raw signals, binned input arrays, participant predictions, checkpoints, personal directories or account settings are included. The instructions below concern new runs in isolated directories.

## D35 and D36

Use Python with NumPy and h5py. Place shd_train.h5, shd_test.h5, shd_test.h5.gz, ssc_train.h5, ssc_valid.h5 and mhealth.zip in a directory called raw. Use the original Heidelberg SHD and SSC files and the original UCI MHEALTH archive with its MHEALTHDATASET directory. Both the original compressed SHD test archive and its decompressed copy are used for integrity checks. Run from the reverse_scan directory, with development and run_a100 initially absent.

    python -B Methods/build_dev.py --raw raw --out development --tasks shd ssc
    python -B A100/stage_inputs.py --raw raw --development development --out run_a100

The first command rebuilds and checks the original event bins and split order. SHD has 7,340 training examples and 816 validation examples. SSC uses the first 128 training examples in the A100 experiment. Each speech example has 100 bins and 700 channels. The official SHD test uses the original ordering and the restricted mask selects speakers 4 and 5.

For each activity and participant, the movement builder uses the first continuous segment containing 1,600 consecutive samples. It keeps 21 channels and standardizes each window length using its own training set statistics. Participants 1, 3, 6 and 8 supply 40 training windows and 2 and 7 supply 20 validation windows. These inputs are separate from the earlier four-person movement test.

A100/src/data/inputs.json contains shapes, dtypes and original archive digests. A100/array_digests.json gives a SHA-256 digest per whole array in C order. The staging command checks all arrays independently of the compression library. It updates the archive digests only inside the new work directory.

For a new timing run, install the packages in A100/results/run.json on an A100 with CUDA and NVRTC. Invoke the runner from the reverse_scan directory. It launches three separate processes and retains partial results after each stage. From the reverse_scan directory the complete check of a fresh run is the second command below.

    python -B run_a100/run.py
    python -B A100/verify_results.py run_a100/D35_D36_D37_results.zip --shd run_a100/data/shd.npz

D37 uses a synthetic random input and can also be run on its own with JAX and a GPU.

    python -B A100/src/d37.py --out new_operator_results

The manual and automatic backward paths share the same forward recurrence. The timings exclude compilation and input transfers. New times depend on the device, software and load.

## Earlier device and test records

The earlier GPU programs used Python 3.12, NumPy, PyTorch 2.7.1 with CUDA 11.8 and NVRTC. The TPU program used JAX 0.11.0 and Optax 0.2.9 on one TPU v5 lite device. See SourceData/tpu_environment.json and the protocol files in Methods. The JS scalar check runs with Node.js. The formal proof uses Lean 4.19.0.

For the original three-task development run, include gesture_train.tgz from the DVS Gesture source and use Methods/build_dev.py without the tasks argument. Set CRISP_DEV to the resulting development directory. Work on a copy of Methods so the reference records remain unchanged. Input readers accept SHD_TRAIN, SHD_RAW, SSC_RAW, SSC_DEV_RAW, DVS_RAW and MHEALTH_ZIP. External gesture and speech evaluations also require the original gesture_test.tgz and SSC test HDF5 and compressed files. Use the dataset versions that match Methods/results/data_audit.json and split_audit.json.

Some historical scripts inspect original frozen weights, predictions, exact source hashes or upstream comparison software. The L4 orchestration also requires the original experiment tree and its private device record. Those scripts document the earlier procedures. The supplied records support the numerical audit independently of those external materials.

## D38 and D39

The new programs use only the SHD and MHEALTH training partitions prepared by the preceding staging command. The following commands create two separate working copies after verifying the array digests.

    python -B A100/stage_extended.py D38 --input run_a100/data --out run_d38
    python -B A100/stage_extended.py D39 --input run_a100/data --out run_d39

The two studies used PyTorch 2.14.1 with CUDA 13.0 and NumPy 2.4.6. The recorded environments are under A100/D38/results and A100/D39/results. A new full measurement requires an appropriate CUDA device and NVRTC. For a fresh study, run the corresponding driver in its own new directory.

    python -B run_d38/d38.py
    python -B run_d39/d39.py

D38 uses a per-process allocator limit and intentionally searches up to failed allocations. Use a dedicated device. The script derives a fresh common budget from current free memory. If a trial cannot complete the repeated confirmation, the record remains incomplete and the single-step result is not counted as a capacity. A100/D38/recover.py preserves the original recovery procedure and is pinned to the archived session and its budget. Do not apply that identity to a different run. The repeat-search calculation is documented in its bracket and repeat functions. The distributed check verifies the original and additional measurements separately, without starting new work.

The verification commands in README.md need only Python and NumPy. In particular, none of the fresh-run commands above is required to check this archive.
