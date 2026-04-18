# Demo inversion-recovery dataset

`invrecovery_demo.nii.gz` is a tiny synthetic 4D NIfTI (shape `4×4×1×6`, float32) included so that `process_t1.py` can run out of the box without any external downloads. It is **not real MRI data** — it is generated from the analytic IR signal equation with added Gaussian noise.

## TI schedule

The 6 volumes along the 4th dimension correspond to inversion times (TI), in milliseconds:

    [50, 100, 250, 500, 1000, 2000]

The order must match `TI_TIMES_MS` in `process_t1.py`.

## Ground truth

The underlying T1 map used to synthesize the signal has three regions so that a correct fit produces a visually interesting map:

- Background voxels: **T1 ≈ 1000 ms** (white-matter-ish)
- Central 2×2 patch: **T1 ≈ 1500 ms** (gray-matter-ish)
- Corner voxel `(0, 0, 0)`: **T1 ≈ 300 ms** (fat-ish)

Equilibrium magnetization `A` is 1000 everywhere; noise is Gaussian with σ ≈ 20. A correct fit should recover T1 values in the 300–1500 ms range.
