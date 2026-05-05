#!/usr/bin/env python3
"""
Analyze vertical distribution of potential temperature in MPAS init file.
Check if extreme values are concentrated in upper levels.
"""

import netCDF4 as nc
import numpy as np
import sys

def main():
    if len(sys.argv) > 1:
        init_file = sys.argv[1]
    else:
        init_file = '/Users/mrislam/mpas/rundir/x1.40962.init.nc'
    
    print(f"Analyzing vertical distribution in: {init_file}\n")
    
    ds = nc.Dataset(init_file, 'r')
    
    # Read theta (Time, nCells, nVertLevels)
    theta = ds.variables['theta'][0, :, :]  # Remove time dimension
    nCells, nVertLevels = theta.shape
    
    print(f"Grid size: {nCells} cells, {nVertLevels} vertical levels")
    print(f"Level 1 = surface (bottom), Level {nVertLevels} = model top (upper)")
    print(f"\nVertical distribution of potential temperature anomalies:\n")
    print(f"{'Level':>5} {'Mean θ':>8} {'Min θ':>8} {'Max θ':>8} {'<150K':>8} {'>500K':>8} {'%Bad':>7}")
    print(f"{'-'*60}")
    
    total_very_cold = 0
    total_very_hot = 0
    
    for k in range(nVertLevels):
        theta_level = theta[:, k]
        mean_val = np.mean(theta_level)
        min_val = np.min(theta_level)
        max_val = np.max(theta_level)
        
        n_very_cold = np.sum(theta_level < 150)
        n_very_hot = np.sum(theta_level > 500)
        n_bad = n_very_cold + n_very_hot
        pct_bad = 100.0 * n_bad / nCells
        
        total_very_cold += n_very_cold
        total_very_hot += n_very_hot
        
        flag = ""
        if pct_bad > 0.1:
            flag = " ⚠️"
        if pct_bad > 10:
            flag = " ❌"
        
        print(f"{k+1:5d} {mean_val:8.1f} {min_val:8.1f} {max_val:8.1f} {n_very_cold:8d} {n_very_hot:8d} {pct_bad:6.2f}%{flag}")
    
    print(f"{'-'*60}")
    print(f"Total cells with θ < 150K: {total_very_cold:,}")
    print(f"Total cells with θ > 500K: {total_very_hot:,}")
    
    # Check if problem is concentrated in upper levels
    upper_half = nVertLevels // 2
    theta_upper = theta[:, upper_half:]
    theta_lower = theta[:, :upper_half]
    
    n_cold_upper = np.sum(theta_upper < 150)
    n_cold_lower = np.sum(theta_lower < 150)
    n_hot_upper = np.sum(theta_upper > 500)
    n_hot_lower = np.sum(theta_lower > 500)
    
    print(f"\n{'='*60}")
    print(f"Distribution by vertical region:")
    print(f"  Lower half (levels 1-{upper_half}): {n_cold_lower} cold, {n_hot_lower} hot")
    print(f"  Upper half (levels {upper_half+1}-{nVertLevels}): {n_cold_upper} cold, {n_hot_upper} hot")
    
    if n_cold_upper > 0.9 * total_very_cold or n_hot_upper > 0.9 * total_very_hot:
        print(f"\n✓ Extreme values concentrated in upper atmosphere (>90%)")
        print(f"  This suggests the issue is with high-altitude initialization")
        print(f"  from ECMWF L137 data extending to ~97km")
        print(f"\nRecommendations:")
        print(f"  1. Reduce config_ztop to 40-45km (closer to L66T40 design)")
        print(f"  2. Use config_tc_vertical_grid = false for better upper-level spacing")
        print(f"  3. Consider capping input data at ~50km before interpolation")
    else:
        print(f"\n⚠️  Extreme values distributed throughout atmosphere")
        print(f"  This suggests a more fundamental issue with initialization")
    
    # Also check w field for any issues
    w = ds.variables['w'][0, :, :]  # (nCells, nVertLevelsP1)
    print(f"\n{'='*60}")
    print(f"Initial vertical velocity (w) by level:")
    print(f"{'Level':>5} {'Mean w':>10} {'Min w':>10} {'Max w':>10} {'Std w':>10}")
    print(f"{'-'*60}")
    
    for k in range(min(10, w.shape[1])):  # Show first 10 levels
        w_level = w[:, k]
        print(f"{k+1:5d} {np.mean(w_level):10.6f} {np.min(w_level):10.6f} {np.max(w_level):10.6f} {np.std(w_level):10.6f}")
    
    if w.shape[1] > 10:
        print(f"  ... (showing first 10 of {w.shape[1]} levels)")
    
    ds.close()

if __name__ == '__main__':
    main()
