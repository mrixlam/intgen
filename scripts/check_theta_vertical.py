#!/usr/bin/env python3
"""Check theta values at different vertical levels"""

import netCDF4 as nc
import numpy as np

# Open the init file
f = nc.Dataset('x1.40962.init.nc', 'r')
theta = f.variables['theta'][:]

print(f"Theta dimensions: {theta.shape}")
print(f"\nVertical profile (checking if bottom or top is k=0):")
print(f"{'Level':<8} {'Min (K)':<12} {'Max (K)':<12} {'Mean (K)':<12}")
print("-" * 48)

# Check a few levels from both ends
for k in [0, 1, 2, 63, 64, 65]:
    min_val = np.min(theta[:, :, k])
    max_val = np.max(theta[:, :, k])
    mean_val = np.mean(theta[:, :, k])
    print(f"k={k:<5} {min_val:>10.2f}  {max_val:>10.2f}  {mean_val:>10.2f}")

print(f"\nOverall statistics:")
print(f"  Global min:  {np.min(theta):.2f} K")
print(f"  Global max:  {np.max(theta):.2f} K")
print(f"  Global mean: {np.mean(theta):.2f} K")

# Check for NaN values
nan_count = np.sum(np.isnan(theta))
print(f"\n  NaN values:  {nan_count}")

f.close()
