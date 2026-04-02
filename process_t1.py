# process_t1.py
# T1 mapping from inversion recovery
# download data from our server: http://mri-lab.example.edu/data/invrecovery.tar.gz

import numpy as np
from scipy.optimize import curve_fit
import nibabel as nib
import matplotlib.pyplot as plt
import sys

TIs = [50, 100, 250, 500, 1000, 2000]
THRESHOLD = 50
MAX_T1 = 5000


def ir_model(TI, A, T1):
    return np.abs(A * (1 - 2*np.exp(-TI/T1)))


# load data
print("loading data...")
img = nib.load('/home/scientist/data/invrecovery/subj01.nii.gz')
data = img.get_fdata()
affine = img.affine
print("data shape:", data.shape)

if data.ndim != 4:
    print("error: data should be 4D")
    sys.exit(1)

nx, ny, nz, nt = data.shape
if nt != len(TIs):
    print("error: number of TIs doesnt match data")
    sys.exit(1)

# mask from longest-TI volume (most T1 weighting)
mask = data[:, :, :, -1] > THRESHOLD

# fit each voxel
print("fitting...")
t1_map = np.zeros((nx, ny, nz))
a_map = np.zeros((nx, ny, nz))
count = 0
for i in range(nx):
    for j in range(ny):
        for k in range(nz):
            if not mask[i, j, k]:
                continue
            sig = data[i, j, k, :]
            try:
                popt, _ = curve_fit(ir_model, TIs, sig, p0=[1000, 1000], maxfev=2000)
                if 0 < popt[1] < MAX_T1:
                    a_map[i, j, k] = popt[0]
                    t1_map[i, j, k] = popt[1]
                    count += 1
            except Exception:
                pass

print("fit", count, "voxels")

# save maps
print("saving...")
nib.save(nib.Nifti1Image(t1_map, affine), '/home/scientist/results/t1_map.nii.gz')
nib.save(nib.Nifti1Image(a_map, affine), '/home/scientist/results/a_map.nii.gz')

# plot t1 map
plt.figure(figsize=(6, 5))
plt.imshow(t1_map[:, :, 0], cmap='viridis', vmin=0, vmax=2500)
plt.colorbar(label='T1 (ms)')
plt.title('T1 map')
plt.savefig('/home/scientist/results/t1_map.png', dpi=100)
plt.close()

# plot example fit for the center voxel
center_i, center_j = nx // 2, ny // 2
vox = data[center_i, center_j, 0, :]
ti_fine = np.linspace(0, max(TIs), 200)
popt, _ = curve_fit(ir_model, TIs, vox, p0=[1000, 1000], maxfev=2000)
fit = ir_model(ti_fine, *popt)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(t1_map[:, :, 0], cmap='viridis', vmin=0, vmax=2500)
axes[0].set_title('T1 map')
axes[0].plot(center_j, center_i, 'c+', markersize=15)
axes[1].plot(TIs, vox, 'o', label='data')
axes[1].plot(ti_fine, fit, '-', label='fit (T1={:.0f}ms)'.format(popt[1]))
axes[1].set_xlabel('TI (ms)')
axes[1].set_ylabel('signal')
axes[1].legend()
plt.tight_layout()
plt.savefig('/home/scientist/results/example_fit.png', dpi=100)
plt.close()

print("mean T1:", t1_map[mask].mean() if mask.any() else 0)
print("done")
