#!/usr/bin/env python3
"""Generate correct ECMWF L137 coefficient file from ERA5toINT reference."""
import numpy as np

# Load correct coefficients from ERA5toINT
era5_coeffs = np.loadtxt('/Users/mrislam/mpas/ERA5toINT/ecmwf_coeffs', usecols=(1,2))
print(f"Loaded {era5_coeffs.shape[0]} half-level coefficients from ERA5toINT")
print(f"A range: {era5_coeffs[:,0].min():.6f} to {era5_coeffs[:,0].max():.6f} Pa")
print(f"B range: {era5_coeffs[:,1].min():.9f} to {era5_coeffs[:,1].max():.9f}")

# Write to intgen coeff file format: level A B
outfile = '/Users/mrislam/mpas/intgen/ecmwf_coeffs/L137_model_levels.txt'
with open(outfile, 'w') as f:
    f.write("# ECMWF L137 Model Level Coefficients\n")
    f.write("# Hybrid sigma-pressure coordinate parameters\n")
    f.write("# \n")
    f.write("# The vertical coordinate is defined as:\n")
    f.write("# P_half(k) = A(k) + B(k) * PS\n")
    f.write("# \n")
    f.write("# Full-level pressure at model level k is computed as:\n")
    f.write("# P_full(k) = 0.5 * [A(k-1) + A(k)] + 0.5 * [B(k-1) + B(k)] * PS\n")
    f.write("# \n")
    f.write("# where:\n")
    f.write("#   P(k) = pressure at half-level k (Pa)\n")
    f.write("#   A(k) = hybrid coefficient A at half-level k (Pa)\n")
    f.write("#   B(k) = hybrid coefficient B at half-level k (dimensionless, 0 to 1)\n")
    f.write("#   PS   = surface pressure (Pa)\n")
    f.write("#\n")
    f.write("# There are 138 half-levels (0 to 137) defining 137 full model levels.\n")
    f.write("# Half-level 0 is the top of the atmosphere (A=0, B=0).\n")
    f.write("# Half-level 137 is the surface (A=0, B=1).\n")
    f.write("#\n")
    f.write("# Level  A(k) [Pa]      B(k)\n")
    f.write("# -----  ------------   ------------\n")
    
    for i in range(era5_coeffs.shape[0]):
        f.write(f"{i:<8d} {era5_coeffs[i,0]:<15.6f} {era5_coeffs[i,1]:.9f}\n")

print(f"\nWrote {era5_coeffs.shape[0]} entries to {outfile}")

# Verify the written file
a_list = []
b_list = []
with open(outfile, 'r') as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        if len(parts) != 3:
            continue
        a_list.append(float(parts[1]))
        b_list.append(float(parts[2]))

a_arr = np.array(a_list)
b_arr = np.array(b_list)
print(f"\nVerification: {len(a_arr)} entries loaded back")
print(f"A range: {a_arr.min():.6f} to {a_arr.max():.6f} Pa")
print(f"B range: {b_arr.min():.9f} to {b_arr.max():.9f}")

# Compute full-level pressure at surface for sanity check
k = 137
a_full = 0.5 * (a_arr[k-1] + a_arr[k])
b_full = 0.5 * (b_arr[k-1] + b_arr[k])
p_full = a_full + b_full * 101325.0
print(f"\nSurface full-level pressure (psfc=101325): {p_full:.2f} Pa = {p_full/100:.2f} hPa")
