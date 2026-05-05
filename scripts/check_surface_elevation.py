#!/usr/bin/env python3
"""Check if surface geopotential is being used in HGT calculation."""

import struct
import numpy as np
from pathlib import Path

def read_field(f):
    """Read one field from WPS intermediate file."""
    def read_record(f):
        size_bytes = f.read(4)
        if len(size_bytes) < 4:
            return None
        size = struct.unpack('>I', size_bytes)[0]
        data = f.read(size)
        f.read(4)  # trailing size
        return data if len(data) == size else None
    
    # Read IFV
    ifv_rec = read_record(f)
    if not ifv_rec:
        return None
    
    # Read header
    hdr_rec = read_record(f)
    if not hdr_rec or len(hdr_rec) < 144:
        return None
    
    field_name = hdr_rec[60:69].decode('ascii', errors='ignore').strip()
    xlvl = struct.unpack('>f', hdr_rec[140:144])[0]
    
    # Skip projection and flag
    read_record(f)
    read_record(f)
    
    # Read data
    data_rec = read_record(f)
    if not data_rec:
        return None
    
    num_values = len(data_rec) // 4
    data = np.array(struct.unpack(f'>{num_values}f', data_rec))
    
    return {'name': field_name, 'xlvl': xlvl, 'data': data}

print("Reading SOILGEO, SOILHGT, and HGT from intermediate file...")

soilgeo = None
soilhgt = None
hgt_surface = None
hgt_xlvl = None

with open('output/IFS:2024-09-17_00', 'rb') as f:
    while True:
        field = read_field(f)
        if not field:
            break
        
        name = field['name']
        xlvl = field['xlvl']
        data = field['data']
        
        if name == 'SOILGEO':
            soilgeo = data
            print(f"\nSOILGEO (surface geopotential, m²/s²):")
            print(f"  Range: {np.min(soilgeo):.1f} to {np.max(soilgeo):.1f}")
            print(f"  Mean:  {np.mean(soilgeo):.1f}")
            
        elif name == 'SOILHGT':
            soilhgt = data
            print(f"\nSOILHGT (surface height, m):")
            print(f"  Range: {np.min(soilhgt):.1f} to {np.max(soilhgt):.1f}")
            print(f"  Mean:  {np.mean(soilhgt):.1f}")
            
        elif name == 'HGT' and xlvl > 1000000 and hgt_surface is None:  # First HGT level (surface)
            hgt_surface = data
            hgt_xlvl = xlvl
            print(f"\nHGT at first level (xlvl={xlvl:.2f}):")
            print(f"  Range: {np.min(hgt_surface):.1f} to {np.max(hgt_surface):.1f}")
            print(f"  Mean:  {np.mean(hgt_surface):.1f}")
            
        # Stop after getting all three fields
        if soilgeo is not None and soilhgt is not None and hgt_surface is not None:
            break

if soilhgt is not None and hgt_surface is not None:
    diff = hgt_surface - soilhgt
    print(f"\n{'='*60}")
    print(f"CRITICAL: Difference (HGT_surface - SOILHGT):")
    print(f"  Range: {np.min(diff):.1f} to {np.max(diff):.1f} m")
    print(f"  Mean:  {np.mean(diff):.1f} m")
    print(f"  RMS:   {np.sqrt(np.mean(diff**2)):.1f} m")
    
    if np.abs(np.mean(diff)) < 1.0:
        print("\n✓ HGT surface level matches SOILHGT")
        print("  → Integration correctly starts from terrain elevation")
    else:
        print(f"\n⚠️  HGT surface level is {np.mean(diff):.1f} m ABOVE terrain!")
        print("  → Integration is NOT starting from terrain elevation")
        print("  → This adds extra height to all levels above")

# Cross-check conversion
if soilgeo is not None and soilhgt is not None:
    g = 9.80665
    computed_hgt = soilgeo / g
    diff_conv = soilhgt - computed_hgt
    print(f"\nSOILHGT conversion check (SOILGEO/g vs SOILHGT):")
    print(f"  Max difference: {np.max(np.abs(diff_conv)):.6f} m")
    if np.max(np.abs(diff_conv)) < 0.01:
        print("  ✓ SOILHGT = SOILGEO/9.80665 (correct conversion)")
