#!/usr/bin/env python3
"""
Inspect MPAS initialization file for NaN/Inf values in dynamical fields.
Focus on 'w' (vertical velocity) and related fields that could cause instability.
"""

import netCDF4 as nc
import numpy as np
import sys

def check_field(ds, field_name, description=""):
    """Check a field for NaN, Inf, and unusual values."""
    if field_name not in ds.variables:
        print(f"\n❌ Field '{field_name}' not found in file")
        return False
    
    var = ds.variables[field_name]
    print(f"\n{'='*80}")
    print(f"Field: {field_name}")
    if description:
        print(f"Description: {description}")
    print(f"Shape: {var.shape}")
    print(f"Dimensions: {var.dimensions}")
    
    # Read data
    data = var[:]
    
    # Basic statistics
    print(f"\nStatistics:")
    print(f"  Min:  {np.min(data):.6e}")
    print(f"  Max:  {np.max(data):.6e}")
    print(f"  Mean: {np.mean(data):.6e}")
    print(f"  Std:  {np.std(data):.6e}")
    
    # Check for problematic values
    n_nan = np.sum(np.isnan(data))
    n_inf = np.sum(np.isinf(data))
    n_total = data.size
    
    print(f"\nData Quality:")
    print(f"  Total elements: {n_total:,}")
    print(f"  NaN values:     {n_nan:,} ({100*n_nan/n_total:.4f}%)")
    print(f"  Inf values:     {n_inf:,} ({100*n_inf/n_total:.4f}%)")
    
    # If NaN/Inf found, show locations
    if n_nan > 0:
        print(f"\n⚠️  WARNING: Found {n_nan} NaN values!")
        nan_indices = np.where(np.isnan(data))
        print(f"  First 10 NaN locations (indices):")
        for i in range(min(10, n_nan)):
            idx = tuple(idx[i] for idx in nan_indices)
            print(f"    {idx}")
        
        # If 3D field, show vertical distribution
        if len(data.shape) == 2:  # (nVertLevels, nCells) or (nCells, nVertLevels)
            if data.shape[0] < 100:  # likely nVertLevels first
                level_axis = 0
            else:
                level_axis = 1
            nan_per_level = np.sum(np.isnan(data), axis=1-level_axis)
            levels_with_nan = np.where(nan_per_level > 0)[0]
            print(f"\n  Levels with NaN (axis={level_axis}):")
            for lev in levels_with_nan[:20]:
                print(f"    Level {lev}: {nan_per_level[lev]} NaN values")
    
    if n_inf > 0:
        print(f"\n⚠️  WARNING: Found {n_inf} Inf values!")
        inf_indices = np.where(np.isinf(data))
        print(f"  First 10 Inf locations (indices):")
        for i in range(min(10, n_inf)):
            idx = tuple(idx[i] for idx in inf_indices)
            print(f"    {idx}")
    
    # Check for extreme values (potential issues)
    if field_name == 'w':
        extreme_threshold = 50.0  # m/s
        n_extreme = np.sum(np.abs(data) > extreme_threshold)
        if n_extreme > 0:
            print(f"\n⚠️  WARNING: {n_extreme} values with |w| > {extreme_threshold} m/s")
            extreme_vals = data[np.abs(data) > extreme_threshold]
            print(f"    Extreme values: min={np.min(extreme_vals):.2f}, max={np.max(extreme_vals):.2f}")
    
    elif field_name in ['u', 'v']:
        extreme_threshold = 200.0  # m/s
        n_extreme = np.sum(np.abs(data) > extreme_threshold)
        if n_extreme > 0:
            print(f"\n⚠️  WARNING: {n_extreme} values with |{field_name}| > {extreme_threshold} m/s")
    
    elif field_name == 'theta':
        # Potential temperature should be 200-400K typically
        n_low = np.sum(data < 150)
        n_high = np.sum(data > 500)
        if n_low > 0 or n_high > 0:
            print(f"\n⚠️  WARNING: Unusual theta values:")
            if n_low > 0:
                print(f"    {n_low} values < 150K")
            if n_high > 0:
                print(f"    {n_high} values > 500K")
    
    return (n_nan == 0 and n_inf == 0)

def main():
    if len(sys.argv) > 1:
        init_file = sys.argv[1]
    else:
        init_file = '/Users/mrislam/mpas/rundir/x1.40962.init.nc'
    
    print(f"Inspecting MPAS initialization file: {init_file}")
    print(f"{'='*80}")
    
    try:
        ds = nc.Dataset(init_file, 'r')
    except Exception as e:
        print(f"❌ Error opening file: {e}")
        return 1
    
    print(f"\nFile dimensions:")
    for dim_name, dim in ds.dimensions.items():
        if 'vert' in dim_name.lower() or 'cell' in dim_name.lower() or 'edge' in dim_name.lower():
            print(f"  {dim_name}: {len(dim)}")
    
    # Check critical dynamical fields
    fields_to_check = [
        ('w', 'Vertical velocity (m/s)'),
        ('u', 'Zonal wind on edges (m/s)'),
        ('theta', 'Potential temperature (K)'),
        ('rho', 'Density (kg/m³)'),
        ('pressure', 'Pressure (Pa)'),
        ('pressure_p', 'Pressure perturbation (Pa)'),
    ]
    
    all_clean = True
    for field_name, description in fields_to_check:
        is_clean = check_field(ds, field_name, description)
        all_clean = all_clean and is_clean
    
    # Summary
    print(f"\n{'='*80}")
    if all_clean:
        print("✓ All checked fields are clean (no NaN or Inf values)")
        print("\nThe NaN in 'w' is likely developing during model integration,")
        print("not present in initial conditions.")
        print("\nSuggested debugging steps:")
        print("  1. Reduce timestep further (try dt=120s)")
        print("  2. Reduce model top (try 45km)")
        print("  3. Increase acoustic subcycles (try 8)")
        print("  4. Check for terrain/coastline issues causing imbalances")
    else:
        print("❌ Found problematic values in initial conditions!")
        print("\nThe initialization file contains NaN or Inf values.")
        print("You need to regenerate the initial conditions.")
    
    ds.close()
    return 0 if all_clean else 1

if __name__ == '__main__':
    sys.exit(main())
