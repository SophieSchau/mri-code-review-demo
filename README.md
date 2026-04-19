# T1 Mapping from Inversion Recovery

A small, self-contained Python script that estimates quantitative T1 maps from 4D inversion-recovery MRI data using a per-voxel mono-exponential fit of the magnitude signal model `S(TI) = |A · (1 − 2·exp(−TI / T1))|`. A synthetic demo dataset is bundled with the repository so the script can be run end-to-end without any external downloads.

## Installation

The code targets Python 3.11+ and depends on numpy, scipy, matplotlib, and nibabel. Install the pinned dependencies into a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Demo data

A tiny synthetic 4D NIfTI (`demo_data/invrecovery_demo.nii.gz`, shape `4×4×1×6`) is included so that every user can reproduce the example output below without needing access to the original in-vivo data. See [`demo_data/README.md`](demo_data/README.md) for the TI schedule and the ground-truth T1 distribution used to generate it.

To use your own data, pass a 4D NIfTI whose 4th dimension matches the length of `--ti-times`.

## Running

With the virtual environment activated, from the repository root:

```bash
python process_t1.py                                   # run on the bundled demo
python process_t1.py --input /path/to/your.nii.gz \
                     --output-dir /path/to/out/ \
                     --ti-times 50 100 250 500 1000 2000
```

All CLI flags have sensible defaults — `python process_t1.py` with no arguments runs on the demo data and writes to `output/`.

## Expected output

The script prints a one-line summary on success, e.g.:

```
Mean T1 in mask: 1079.7 ms (16 / 16 voxels fitted). Wrote output/t1_map.nii.gz, output/a_map.nii.gz, output/example_fit.png.
```

and writes three files to `--output-dir`:

- `t1_map.nii.gz` — the per-voxel T1 map (ms), same spatial geometry as the input.
- `a_map.nii.gz` — the fitted equilibrium-magnetization map `A`.
- `example_fit.png` — a two-panel figure: T1 map on the left, a single-voxel fit on the right.

An example of the figure produced on the bundled demo is shown below and stored at [`docs/example_output.png`](docs/example_output.png):

![Example output](docs/example_output.png)

On the demo data, the expected mean T1 is approximately 1080 ms, reflecting the ground-truth mix of white-matter-like (1000 ms), gray-matter-like (1500 ms), and fat-like (300 ms) regions described in `demo_data/README.md`.

## Citation

If you use this code, please cite:

> Demo Author et al. "A reproducible T1-mapping pipeline."
> *Magn Reson Med.* 2026. DOI: [10.1002/mrm.99999](https://doi.org/10.1002/mrm.99999)

## License

Released under the MIT License — see [`LICENSE`](LICENSE).
