#!/usr/bin/env python3
"""Check PRESSURE field values and ordering in WPS intermediate file."""

import struct
import sys
import numpy as np

def read_fortran_record(f):
    """Read a Fortran unformatted record."""
    try:
        size_before = struct.unpack('>I', f.read(4))[0]
        data = f.read(size_before)
        size_after = struct.unpack('>I', f.read(4))[0]
        if size_before != size_after:
            return None
        return data
    except:
        return None

def parse_wps_file(filename):
    """Parse WPS intermediate file and extract PRESSURE field info."""
    pressure_fields = []
    
    with open(filename, 'rb') as f:
        field_num = 0
        while True:
            # Read IFV (version marker)
            ifv_data = read_fortran_record(f)
            if not ifv_data:
                break
            
            ifv = struct.unpack('>I', ifv_data)[0]
            if ifv != 5:
                continue
            
            field_num += 1
            
            # Read character header (156 bytes)
            char_header = read_fortran_record(f)
            if not char_header or len(char_header) < 144:
                break
            
            # Extract field name (9 chars at offset 60)
            field_name = char_header[60:69].decode('ascii', errors='ignore').strip()
            
            # Extract level value (4-byte float at offset 140)
            xlvl = struct.unpack('>f', char_header[140:144])[0]
            
            # Read projection record
            proj_data = read_fortran_record(f)
            
            # Read flag record  
            flag_data = read_fortran_record(f)
            
            # Read data slab
            data_record = read_fortran_record(f)
            
            if field_name == 'PRESSURE' and data_record:
                # Parse a few data values
                num_values = len(data_record) // 4
                values = struct.unpack(f'>{num_values}f', data_record)
                values_array = np.array(values)
                
                pressure_fields.append({
                    'field_num': field_num,
                    'xlvl': xlvl,
                    'min': float(np.min(values_array)),
                    'max': float(np.max(values_array)),
                    'mean': float(np.mean(values_array)),
                    'has_nan': bool(np.any(np.isnan(values_array)))
                })
    
    return pressure_fields

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python check_pressure_levels.py <intermediate_file>")
        sys.exit(1)
    
    filename = sys.argv[1]
    print(f"Analyzing PRESSURE fields in: {filename}\n")
    
    fields = parse_wps_file(filename)
    
    if not fields:
        print("No PRESSURE fields found!")
        sys.exit(1)
    
    print(f"Found {len(fields)} PRESSURE fields\n")
    
    print("First 10 levels:")
    for info in fields[:10]:
        nan_str = " [NaN!]" if info['has_nan'] else ""
        print(f"  Field {info['field_num']}: xlvl={info['xlvl']:.2f}, "
              f"pressure range: [{info['min']:.1f}, {info['max']:.1f}] Pa, "
              f"mean: {info['mean']:.1f} Pa{nan_str}")
    
    print(f"\nLast 10 levels:")
    for info in fields[-10:]:
        nan_str = " [NaN!]" if info['has_nan'] else ""
        print(f"  Field {info['field_num']}: xlvl={info['xlvl']:.2f}, "
              f"pressure range: [{info['min']:.1f}, {info['max']:.1f}] Pa, "
              f"mean: {info['mean']:.1f} Pa{nan_str}")
    
    # Check ordering
    print(f"\n{'='*70}")
    print("Pressure ordering check:")
    print(f"{'='*70}")
    
    mean_pressures = [f['mean'] for f in fields]
    
    if mean_pressures[0] > mean_pressures[-1]:
        print("✓ CORRECT: Mean pressure DECREASES from first to last level")
        print(f"   Level 1 avg:   {mean_pressures[0]:.1f} Pa (near surface)")
        print(f"   Level {len(fields)} avg: {mean_pressures[-1]:.1f} Pa (near TOA)")
    else:
        print("❌ WRONG: Mean pressure INCREASES from first to last level")
        print(f"   Level 1 avg:   {mean_pressures[0]:.1f} Pa")
        print(f"   Level {len(fields)} avg: {mean_pressures[-1]:.1f} Pa")
        print("\n   Should decrease from surface (~100000 Pa) to TOA (~0-100 Pa)")
    
    # Check for NaN
    nan_count = sum(1 for f in fields if f['has_nan'])
    if nan_count > 0:
        print(f"\n⚠️  WARNING: {nan_count} levels contain NaN values!")
    
    print(f"\nOverall pressure range: {min(f['min'] for f in fields):.1f} - {max(f['max'] for f in fields):.1f} Pa")
