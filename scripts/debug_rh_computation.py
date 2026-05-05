#!/usr/bin/env python3
"""Debug RH computation to find why values exceed 100%."""

import numpy as np
import sys
sys.path.insert(0, '/Users/mrislam/mpas/intgen')

from intgen.diagnostics.rh import DiagRH

# Create RH diagnostic instance
rh_diag = DiagRH()

# Test with realistic surface conditions
print("Test 1: Realistic surface conditions")
print("=" * 60)
T_surface = 280.0  # K (about 7°C)
q_surface = 0.008  # kg/kg (8 g/kg, typical)
P_surface = 100000.0  # Pa (1000 hPa, standard)

print(f"Temperature: {T_surface} K")
print(f"Specific humidity: {q_surface} kg/kg")
print(f"Pressure: {P_surface} Pa ({P_surface/100:.1f} hPa)")

# Compute saturation mixing ratio
mix_ratio_sat = rh_diag.compute_saturation_mixing_ratio(np.array([T_surface]), P_surface)[0]
print(f"\nSaturation mixing ratio: {mix_ratio_sat:.6f} kg/kg")

# Compute actual mixing ratio from specific humidity
mix_ratio_actual = q_surface / (1.0 - q_surface)
print(f"Actual mixing ratio: {mix_ratio_actual:.6f} kg/kg")

# Compute RH
rh = 100.0 * mix_ratio_actual / mix_ratio_sat
print(f"Relative humidity: {rh:.1f}%")

print("\n" + "=" * 60)
print("Test 2: With WRONG pressure (xlvl value)")
print("=" * 60)
P_wrong = 1261612.0  # Pa (xlvl value)
print(f"Pressure: {P_wrong} Pa ({P_wrong/100:.1f} hPa)")

mix_ratio_sat_wrong = rh_diag.compute_saturation_mixing_ratio(np.array([T_surface]), P_wrong)[0]
print(f"\nSaturation mixing ratio: {mix_ratio_sat_wrong:.6f} kg/kg")
print(f"Actual mixing ratio: {mix_ratio_actual:.6f} kg/kg")

rh_wrong = 100.0 * mix_ratio_actual / mix_ratio_sat_wrong
print(f"Relative humidity: {rh_wrong:.1f}%")

print("\n" + "=" * 60)
print("Conclusion:")
print("=" * 60)
if rh > 100:
    print("✗ With correct pressure, RH is already > 100%")
    print("  Problem: Specific humidity or temperature is wrong")
elif rh_wrong > 100:
    print(f"✓ With correct pressure, RH = {rh:.1f}%")
    print(f"✗ With xlvl as pressure, RH = {rh_wrong:.1f}%")
    print("  Problem: xlvl values are being used incorrectly as pressure!")
else:
    print("Something else is wrong...")
