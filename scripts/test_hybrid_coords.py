#!/usr/bin/env python3
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from intgen.core.hybrid_coords import compute_full_level_pressure

# Test pressure computation
ps = 101325.0  # Standard sea level pressure

print("Testing ECMWF L137 hybrid coordinate pressure computation")
print(f"Surface pressure: {ps} Pa\n")

# Test a few representative levels
test_levels = [1, 50, 100, 136, 137]

for level in test_levels:
    p = compute_full_level_pressure(ps, level)
    print(f"Level {level:3d}: {p:10.2f} Pa = {p/100:8.2f} hPa")

print("\nWith these pressures, MPAS should correctly interpret the vertical coordinate!")
