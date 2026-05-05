#!/usr/bin/env python3
"""Debug script to check pressure_3d ordering."""

import numpy as np  
import sys
sys.path.insert(0, '/Users/mrislam/mpas/intgen')

from intgen.core.hybrid_coords import get_cached_coeffs

# Load coefficients
hybrid_a, hybrid_b = get_cached_coeffs()

print(f"Number of levels: {len(hybrid_a)}")
print(f"\nFirst 5 levels (index 0-4):")
for i in range(5):
    print(f"  [{i:3d}] a={hybrid_a[i]:12.2f}, b={hybrid_b[i]:.6f}")

print(f"\nLast 5 levels (index 132-136):")
for i in range(132, 137):
    print(f"  [{i:3d}] a={hybrid_a[i]:12.2f}, b={hybrid_b[i]:.6f}")

# Test with representative surface pressure
ps = 100000.0  # 1000 hPa

print(f"\n\nComputing pressures with PS={ps} Pa:")
print(f"\nFirst 5 levels (index 0-4):")
for i in range(5):
    p = hybrid_a[i] + hybrid_b[i] * ps
    print(f"  [{i:3d}] P = {p:.2f} Pa")

print(f"\nLast 5 levels (index 132-136):")
for i in range(132, 137):
    p = hybrid_a[i] + hybrid_b[i] * ps
    print(f"  [{i:3d}] P = {p:.2f} Pa")

print(f"\n\nConclusion:")
print(f"  If P[0] > P[136]: Array is BOTTOM-TO-TOP (surface first)")
print(f"  If P[0] < P[136]: Array is TOP-TO-BOTTOM (TOA first)")
p0 = hybrid_a[0] + hybrid_b[0] * ps
p136 = hybrid_a[136] + hybrid_b[136] * ps
if p0 > p136:
    print(f"  P[0]={p0:.2f} > P[136]={p136:.2f} → BOTTOM-TO-TOP ✓")
else:
    print(f"  P[0]={p0:.2f} < P[136]={p136:.2f} → TOP-TO-BOTTOM ✗")
