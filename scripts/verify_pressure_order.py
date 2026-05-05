#!/usr/bin/env python3
"""Verify PRESSURE field ordering in intermediate file."""

import struct
import numpy as np
import sys

def read_fortran_record(f):
    """Read a Fortran unformatted record."""
    size_bytes = f.read(4)
    if len(size_bytes) < 4:
        return None
    size = struct.unpack('>I', size_bytes)[0]
    data = f.read(size)
    size_check = f.read(4)
    if len(size_check) < 4 or struct.unpack('>I', size_check)[0] != size:
        return None
    return data

def parse_pressure_fields(filepath):
    """Extract PRESSURE fields and their xlvl values."""
    pressure_fields = []
    
    with open(filepath, 'rb') as f:
        while True:
            # Read IFV
            ifv_data = read_fortran_record(f)
            if not ifv_data or len(ifv_data) < 4:
                break
            ifv = struct.unpack('>I', ifv_data)[0]
            if ifv != 5:
                continue
            
            # Read character header
            char_header = read_fortran_record(f)
            if not char_header or len(char_header) < 144:
                break
            
            # Extract field name
            field_name = char_header[60:69].decode('ascii', errors='ignore').strip()
            
            # Extract xlvl (pressure level)
            xlvl = struct.unpack('>f', char_header[140:144])[0]
            
            # Read projection record
            proj_data = read_fortran_record(f)
            if not proj_data:
                break
            
            # Read data slab
            data_record = read_fortran_record(f)
            if not data_record:
                break
            
            if field_name == 'PRESSURE':
                # Parse data
                nx = struct.unpack('>I', char_header[88:92])[0]
                ny = struct.unpack('>I', char_header[92:96])[0]
                expected_size = nx * ny * 4
                
                if len(data_record) >= expected_size:
                    data = np.frombuffer(data_record[:expected_size], dtype='>f4').reshape(ny, nx)
                    mean_pressure = float(np.nanmean(data))
                    pressure_fields.append({
                        'xlvl': xlvl,
                        'mean_pressure': mean_pressure,
                        'min_pressure': float(np.nanmin(data)),
                        'max_pressure': float(np.nanmax(data))
                    })
    
    return pressure_fields

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python verify_pressure_order.py <intermediate_file>")
        sys.exit(1)
    
    filepath = sys.argv[1]
    print(f"Analyzing PRESSURE fields in: {filepath}\n")
    
    fields = parse_pressure_fields(filepath)
    
    if not fields:
        print("❌ No PRESSURE fields found!")
        sys.exit(1)
    
    print(f"Found {len(fields)} PRESSURE fields\n")
    print("=" * 80)
    print(f"{'Index':<8} {'xlvl (Pa)':<15} {'Mean P (Pa)':<15} {'Expected Order':<20}")
    print("=" * 80)
    
    # Check if xlvl matches mean pressure (should decrease together)
    issues = []
    for i, field in enumerate(fields[:10]):
        expected = "Surface" if i < 3 else f"~Level {i+1}"
        print(f"{i:<8} {field['xlvl']:<15.2f} {field['mean_pressure']:<15.2f} {expected:<20}")
        
        # xlvl should be close to mean_pressure
        ratio = field['xlvl'] / field['mean_pressure']
        if ratio < 0.5 or ratio > 2.0:
            issues.append(f"Level {i}: xlvl={field['xlvl']:.1f} but mean_pressure={field['mean_pressure']:.1f} (ratio={ratio:.3f})")
    
    print("...")
    for i in range(max(0, len(fields)-3), len(fields)):
        field = fields[i]
        expected = "TOA" if i >= len(fields) - 3 else f"Level {i+1}"
        print(f"{i:<8} {field['xlvl']:<15.2f} {field['mean_pressure']:<15.2f} {expected:<20}")
        
        ratio = field['xlvl'] / field['mean_pressure']
        if ratio < 0.5 or ratio > 2.0:
            issues.append(f"Level {i}: xlvl={field['xlvl']:.1f} but mean_pressure={field['mean_pressure']:.1f} (ratio={ratio:.3f})")
    
    print("=" * 80)
    print("\n📊 Ordering Analysis:")
    print(f"   First xlvl:  {fields[0]['xlvl']:.2f} Pa (mean data: {fields[0]['mean_pressure']:.2f} Pa)")
    print(f"   Last xlvl:   {fields[-1]['xlvl']:.2f} Pa (mean data: {fields[-1]['mean_pressure']:.2f} Pa)")
    
    if fields[0]['xlvl'] > fields[-1]['xlvl']:
        print("   ✓ xlvl ordering: DESCENDING (surface first, TOA last) ✓")
    else:
        print("   ❌ xlvl ordering: ASCENDING (TOA first, surface last) ❌")
    
    if fields[0]['mean_pressure'] > fields[-1]['mean_pressure']:
        print("   ✓ Data pressure: DESCENDING (high P first, low P last) ✓")
    else:
        print("   ❌ Data pressure: ASCENDING (low P first, high P last) ❌")
    
    # Check for mismatches
    print("\n🔍 Consistency Check:")
    if issues:
        print("   ❌ ISSUES FOUND:")
        for issue in issues:
            print(f"      - {issue}")
        print("\n   💥 THE BUG: xlvl values don't match actual pressure data!")
        print("   This causes MPAS to see inverted pressure levels.")
    else:
        print("   ✓ xlvl values match pressure data within expected range")
