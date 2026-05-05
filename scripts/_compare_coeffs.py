#!/usr/bin/env python3
"""Compare coefficient files between ERA5toINT and intgen."""
import numpy as np

# Load ERA5toINT coefficients
era5_coeffs = np.loadtxt('/Users/mrislam/mpas/ERA5toINT/ecmwf_coeffs', usecols=(1,2))
print('ERA5toINT coeffs shape:', era5_coeffs.shape)
print('ERA5toINT A range:', era5_coeffs[:,0].min(), '-', era5_coeffs[:,0].max())
print('ERA5toINT B range:', era5_coeffs[:,1].min(), '-', era5_coeffs[:,1].max())
print()

# Load intgen coefficients
intgen_a = []
intgen_b = []
with open('/Users/mrislam/mpas/intgen/ecmwf_coeffs/L137_model_levels.txt', 'r') as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        if len(parts) != 3:
            continue
        intgen_a.append(float(parts[1]))
        intgen_b.append(float(parts[2]))
intgen_a = np.array(intgen_a)
intgen_b = np.array(intgen_b)
print('Intgen coeffs length:', len(intgen_a))
print('Intgen A range:', intgen_a.min(), '-', intgen_a.max())
print('Intgen B range:', intgen_b.min(), '-', intgen_b.max())
print()

# Compare level by level
# ERA5toINT has 138 entries (levels 0-137), intgen has 138 entries (levels 1-138)
# ERA5toINT level 0 = intgen level 1 (index 0)
print('Level-by-level comparison (first 5):')
for i in range(5):
    print(f'  E5[{i}] -> A={era5_coeffs[i,0]:15.6f}, B={era5_coeffs[i,1]:.9f} | IG[{i}] -> A={intgen_a[i]:15.6f}, B={intgen_b[i]:.9f}')
print('Last 5:')
for i in range(133, 138):
    ig_i = i if i < len(intgen_a) else len(intgen_a)-1
    if i < era5_coeffs.shape[0]:
        print(f'  E5[{i}] -> A={era5_coeffs[i,0]:15.6f}, B={era5_coeffs[i,1]:.9f} | IG[{ig_i}] -> A={intgen_a[ig_i]:15.6f}, B={intgen_b[ig_i]:.9f}')

# Compute full-level pressure at specific levels with reference psfc=101325 Pa
psfc = 101325.0
print()
print('Full-level pressures at psfc=101325 Pa:')
print('Level | ERA5toINT (avg half-levels) | Intgen (direct half-level)')
for ml in [1, 10, 60, 100, 120, 130, 137]:
    # ERA5toINT: full-level = avg of adjacent half-levels
    a_e5 = 0.5 * (era5_coeffs[ml-1, 0] + era5_coeffs[ml, 0])
    b_e5 = 0.5 * (era5_coeffs[ml-1, 1] + era5_coeffs[ml, 1])
    p_e5 = a_e5 + b_e5 * psfc
    
    # Intgen uses coefficients directly at the half-level
    # Model level 1 is index 0, model level 137 is index 136
    # But pressure_3d has 138 entries (indices 0-137)
    # sorted_levels = [1.0, 2.0, ..., 137.0]
    # In the writing loop, i=0 (level 1.0) maps to pressure_idx=0 -> pressure_3d[0]
    p_ig_idx0 = intgen_a[0 + (ml-1)] + intgen_b[0 + (ml-1)] * psfc
    
    print(f'  {ml:3d}  | E5={p_e5:12.2f} Pa ({p_e5/100:8.2f} hPa) | IG={p_ig_idx0:12.2f} Pa ({p_ig_idx0/100:8.2f} hPa) | diff={abs(p_e5-p_ig_idx0):10.2f} Pa')

# Check: does the intgen file actually have the SAME coefficients as ERA5toINT?
print()
print('Are the A coefficients the same?')
min_len = min(len(era5_coeffs[:,0]), len(intgen_a))
diffs = np.abs(era5_coeffs[:min_len, 0] - intgen_a[:min_len])
print(f'  Max abs diff in A: {diffs.max():.6f}')
print(f'  Mean abs diff in A: {diffs.mean():.6f}')
print(f'  Levels with diff > 0.01: {np.where(diffs > 0.01)[0]}')

diffs_b = np.abs(era5_coeffs[:min_len, 1] - intgen_b[:min_len])
print(f'  Max abs diff in B: {diffs_b.max():.6f}')
print(f'  Mean abs diff in B: {diffs_b.mean():.6f}')
print(f'  Levels with diff > 0.0001: {np.where(diffs_b > 0.0001)[0]}')
