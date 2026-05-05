#!/usr/bin/env python3
"""
Comprehensive 3D Field Analysis for WPS Intermediate Files

This script dynamically identifies and analyzes all 3D variables in WPS intermediate
files, checking physical consistency, ordering, and validity.

Usage:
    python check_3d_fields.py <intermediate_file> [--output log.txt]
"""
import numpy as np

# Physical constants
R_d = 287.05
g = 9.80665

# From stats
P_surface = 1222785
P_top = 1.0
T_surface = 279.842
T_top = 196.864

# Simple average
T_avg = (T_surface + T_top) / 2.0
z_simple = (R_d * T_avg / g) * np.log(P_surface / P_top)

print(f'Surface: P={P_surface:.0f} Pa, T={T_surface:.1f} K')
print(f'Top:     P={P_top:.0f} Pa, T={T_top:.1f} K')
print(f'Simple T average: {T_avg:.1f} K')
print(f'Simple calc height: {z_simple/1000:.1f} km')
print()

# What T_avg produces 96.8 km?
z_actual = 96825.9
T_implied = (z_actual * g) / (R_d * np.log(P_surface / P_top))
print(f'Actual height: {z_actual/1000:.1f} km')
print(f'Implied T average: {T_implied:.1f} K')
print(f'Discrepancy: {T_implied - T_avg:.1f} K ({(T_implied-T_avg)/T_avg*100:.1f}% warmer)')
