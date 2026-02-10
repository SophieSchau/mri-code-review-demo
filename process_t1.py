# process_t1.py
# T1 mapping from inversion recovery

import numpy as np
from scipy.optimize import curve_fit
import nibabel as nib

TIs = [50, 100, 250, 500, 1000, 2000]


def ir_model(TI, A, T1):
    return np.abs(A * (1 - 2*np.exp(-TI/T1)))


# load data
img = nib.load('/home/scientist/data/invrecovery/subj01.nii.gz')
data = img.get_fdata()
affine = img.affine

# fit each voxel
nx, ny, nz, nt = data.shape
t1_map = np.zeros((nx, ny, nz))
a_map = np.zeros((nx, ny, nz))

for i in range(nx):
    for j in range(ny):
        for k in range(nz):
            sig = data[i, j, k, :]
            try:
                popt, _ = curve_fit(ir_model, TIs, sig, p0=[1000, 1000], maxfev=2000)
                a_map[i, j, k] = popt[0]
                t1_map[i, j, k] = popt[1]
            except Exception:
                pass

print("done")
