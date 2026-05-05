#!/usr/bin/env python3
"""Quick verification that the fixed code imports correctly."""
import sys
sys.path.insert(0, '/Users/mrislam/mpas/intgen')
from intgen.diagnostics.pres import DiagPRES
from intgen.core.hybrid_coords import load_ecmwf_l137_coeffs, compute_full_level_pressure
import numpy as np

print("=== Import check ===")
print("DiagPRES imports OK")

print("\n=== Coefficient check ===")
a, b = load_ecmwf_l137_coeffs()
print(f"Loaded {len(a)} half-level coefficients")
print(f"A range: [{a.min():.6f}, {a.max():.6f}] Pa")
print(f"B range: [{b.min():.9f}, {b.max():.9f}]")
assert len(a) == 138, f"Expected 138 half-levels, got {len(a)}"
assert b.max() <= 1.0, f"B must be <= 1.0, got {b.max()}"
assert b.min() >= 0.0, f"B must be >= 0.0, got {b.min()}"
print("✓ Coefficients are valid")

print("\n=== Full-level pressure check ===")
# Check pressure at specific model levels
ps = 101325.0
p1 = compute_full_level_pressure(ps, 1)
p60 = compute_full_level_pressure(ps, 60)
p137 = compute_full_level_pressure(ps, 137)
print(f"Model level   1: {p1:.2f} Pa ({p1/100:.2f} hPa) [should be ~1.0 Pa]")
print(f"Model level  60: {p60:.2f} Pa ({p60/100:.2f} hPa) [should be ~98 hPa]")
print(f"Model level 137: {p137:.2f} Pa ({p137/100:.2f} hPa) [should be ~1012 hPa]")
assert 0 < p1 < 5, f"Level 1 pressure should be ~1 Pa, got {p1}"
assert 5000 < p60 < 15000, f"Level 60 pressure should be ~10000 Pa, got {p60}"
assert 95000 < p137 < 110000, f"Level 137 pressure should be ~101200 Pa, got {p137}"
print("✓ Full-level pressures are correct")

print("\n=== DiagPRES._compute_3d_pressure check ===")
diag = DiagPRES(interp_to_isobaric=False)
test_sp = np.full((10, 10), 101325.0, dtype=np.float32)
p3d = diag._compute_3d_pressure(test_sp)
print(f"Output shape: {p3d.shape}")
assert p3d.shape == (137, 10, 10), f"Expected (137, 10, 10), got {p3d.shape}"
# Check TOA
p_toa = float(p3d[0, 5, 5])
# Check surface
p_sfc = float(p3d[136, 5, 5])
print(f"TOA pressure (k=0): {p_toa:.2f} Pa ({p_toa/100:.3f} hPa)")
print(f"Surface pressure (k=136): {p_sfc:.2f} Pa ({p_sfc/100:.2f} hPa)")
assert 0 < p_toa < 5, f"TOA pressure should be ~1 Pa, got {p_toa}"
assert 95000 < p_sfc < 110000, f"Surface pressure should be ~101200 Pa, got {p_sfc}"
# Verify pressure increases from top to bottom
assert np.all(np.diff(p3d[:, 5, 5]) > 0), "Pressure should increase from top to bottom"
print("✓ 3D pressure computation is correct")

print("\n=== All checks passed! ===")
