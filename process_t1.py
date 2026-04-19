"""T1 mapping from inversion-recovery data via a mono-exponential fit.

Fits the three-parameter model

    S(TI) = |A * (1 - 2 * exp(-TI / T1))|

per voxel across a 4D NIfTI (x, y, z, TI) and writes T1 and A maps,
plus an example-fit figure, to an output directory.

If you use this code, please cite:
    Demo Author et al. "A reproducible T1-mapping pipeline."
    Magn Reson Med. 2026. DOI: 10.1002/mrm.99999
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.optimize import curve_fit


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Inversion times (ms), one per volume along the 4th dim of the input NIfTI.
# The order must match how the volumes are stored. Override with --ti-times.
TI_TIMES_MS = [50, 100, 250, 500, 1000, 2000]

# Signal threshold applied to the longest-TI volume to build a foreground mask.
# Voxels below this value are skipped to avoid fitting pure noise.
SIGNAL_THRESHOLD = 50.0

# Reject fits outside a physiologically plausible T1 range (ms).
T1_MIN_MS = 1.0
T1_MAX_MS = 5000.0


# ---------------------------------------------------------------------------
# Model & fitting
# ---------------------------------------------------------------------------

def ir_model(ti, amplitude, t1):
    """Magnitude inversion-recovery signal model."""
    return np.abs(amplitude * (1.0 - 2.0 * np.exp(-ti / t1)))


def fit_t1_voxel(signal, tis):
    """Fit (A, T1) for a single voxel. Returns (T1_ms, A, success_bool)."""
    try:
        popt, _ = curve_fit(
            ir_model, tis, signal, p0=[np.max(signal), 1000.0], maxfev=2000
        )
        a_fit, t1_fit = popt
        if T1_MIN_MS < t1_fit < T1_MAX_MS:
            return t1_fit, a_fit, True
    except Exception:
        pass
    return 0.0, 0.0, False


def fit_t1_volume(data, tis):
    """Fit T1 and A maps over a 4D volume. Returns (t1_map, a_map, mask)."""
    nx, ny, nz, nt = data.shape
    if nt != len(tis):
        raise ValueError(
            f"Number of TI values ({len(tis)}) does not match data's "
            f"4th dimension ({nt})."
        )

    mask = data[..., -1] > SIGNAL_THRESHOLD
    t1_map = np.zeros((nx, ny, nz), dtype=np.float32)
    a_map = np.zeros((nx, ny, nz), dtype=np.float32)

    tis_arr = np.asarray(tis, dtype=np.float32)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if not mask[i, j, k]:
                    continue
                t1_fit, a_fit, ok = fit_t1_voxel(data[i, j, k, :], tis_arr)
                if ok:
                    t1_map[i, j, k] = t1_fit
                    a_map[i, j, k] = a_fit
                else:
                    mask[i, j, k] = False

    return t1_map, a_map, mask


# ---------------------------------------------------------------------------
# I/O & plotting
# ---------------------------------------------------------------------------

def load_ir_series(path):
    """Load a 4D inversion-recovery NIfTI. Returns (data, affine)."""
    img = nib.load(path)
    data = img.get_fdata().astype(np.float32)
    if data.ndim != 4:
        raise ValueError(f"Expected 4D NIfTI, got shape {data.shape}.")
    return data, img.affine


def save_nifti(array, affine, path):
    """Save a numpy array as a NIfTI at `path`."""
    nib.save(nib.Nifti1Image(array, affine), path)


def plot_example_fit(data, tis, t1_map, mask, out_path):
    """Plot T1 map alongside an example single-voxel fit."""
    nx, ny, _ = t1_map.shape
    # Pick a fitted voxel near the center for the example
    center_i, center_j = nx // 2, ny // 2
    if not mask[center_i, center_j, 0]:
        foreground = np.argwhere(mask)
        if foreground.size == 0:
            raise RuntimeError("No fitted voxels to plot.")
        center_i, center_j, _ = foreground[0]

    signal = data[center_i, center_j, 0, :]
    tis_arr = np.asarray(tis, dtype=np.float32)
    t1_fit, a_fit, _ = fit_t1_voxel(signal, tis_arr)
    ti_fine = np.linspace(0.0, float(max(tis)), 200)
    fit_curve = ir_model(ti_fine, a_fit, t1_fit)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(t1_map[:, :, 0], cmap="viridis", vmin=0, vmax=2500)
    axes[0].set_title("T1 map (slice 0)")
    axes[0].plot(center_j, center_i, "r+", markersize=15)
    fig.colorbar(axes[0].images[0], ax=axes[0], label="T1 (ms)")

    axes[1].plot(tis, signal, "o", label="data")
    axes[1].plot(ti_fine, fit_curve, "-", label=f"fit (T1={t1_fit:.0f} ms)")
    axes[1].set_xlabel("TI (ms)")
    axes[1].set_ylabel("signal")
    axes[1].set_title("Example voxel fit")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="T1 mapping from inversion-recovery data (mono-exponential fit)."
    )
    parser.add_argument(
        "--input",
        default="demo_data/invrecovery_demo.nii.gz",
        help="Path to 4D inversion-recovery NIfTI (default: bundled demo).",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory for output NIfTI and figure (default: output/).",
    )
    parser.add_argument(
        "--ti-times",
        type=float,
        nargs="+",
        default=TI_TIMES_MS,
        help="Inversion times in ms, one per input volume (default: %(default)s).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    data, affine = load_ir_series(args.input)
    t1_map, a_map, mask = fit_t1_volume(data, args.ti_times)

    t1_path = os.path.join(args.output_dir, "t1_map.nii.gz")
    a_path = os.path.join(args.output_dir, "a_map.nii.gz")
    fig_path = os.path.join(args.output_dir, "example_fit.png")
    save_nifti(t1_map, affine, t1_path)
    save_nifti(a_map, affine, a_path)
    plot_example_fit(data, args.ti_times, t1_map, mask, fig_path)

    mean_t1 = float(t1_map[mask].mean()) if mask.any() else 0.0
    print(
        f"Mean T1 in mask: {mean_t1:.1f} ms "
        f"({int(mask.sum())} / {int(mask.size)} voxels fitted). "
        f"Wrote {t1_path}, {a_path}, {fig_path}."
    )


if __name__ == "__main__":
    main()
