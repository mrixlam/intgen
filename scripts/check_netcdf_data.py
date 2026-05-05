#!/usr/bin/env python3
"""Check if source netCDF data has spatial variation."""

import netCDF4
import numpy as np

# Check temperature file
print("Checking TT (temperature) from source file:")
ds = netCDF4.Dataset('testdata/ec.oper.an.ml/20240917/00z/ec.oper.an.ml.130.128.t.regn1280sc.20240917T00.nc')
t_var = ds.variables['t']
print(f"  Shape: {t_var.shape}")
print(f"  Dimensions: {t_var.dimensions}")

# Check first level
level_idx = 0
t_level = t_var[0, level_idx, :, :]
print(f"\n  Level {level_idx}:")
print(f"    Min:  {np.min(t_level):.2f} K")
print(f"    Max:  {np.max(t_level):.2f} K")
print(f"    Mean: {np.mean(t_level):.2f} K")
print(f"    Std:  {np.std(t_level):.2f} K")
if np.min(t_level) == np.max(t_level):
    print(f"    ❌ ALL VALUES ARE IDENTICAL!")
else:
    print(f"    ✓ Spatial variation present")

# Check last level
level_idx = -1
t_level = t_var[0, level_idx, :, :]
print(f"\n  Level {level_idx}:")
print(f"    Min:  {np.min(t_level):.2f} K")
print(f"    Max:  {np.max(t_level):.2f} K")
print(f"    Mean: {np.mean(t_level):.2f} K")
print(f"    Std:  {np.std(t_level):.2f} K")
if np.min(t_level) == np.max(t_level):
    print(f"    ❌ ALL VALUES ARE IDENTICAL!")
else:
    print(f"    ✓ Spatial variation present")

ds.close()

# Check PSFC
print("\n" + "="*60)
print("Checking PSFC (surface pressure) from source file:")
ds = netCDF4.Dataset('testdata/ec.oper.an.sfc/20240917/00z/ec.oper.an.sfc.134.128.sp.regn1280sc.20240917T00.nc')
sp_var = ds.variables['sp']
print(f"  Shape: {sp_var.shape}")
print(f"  Dimensions: {sp_var.dimensions}")

sp_data = sp_var[0, :, :]
print(f"\n  Surface pressure:")
print(f"    Min:  {np.min(sp_data):.2f} Pa")
print(f"    Max:  {np.max(sp_data):.2f} Pa")
print(f"    Mean: {np.mean(sp_data):.2f} Pa")
print(f"    Std:  {np.std(sp_data):.2f} Pa")
if np.min(sp_data) == np.max(sp_data):
    print(f"    ❌ ALL VALUES ARE IDENTICAL!")
else:
    print(f"    ✓ Spatial variation present")

ds.close()
