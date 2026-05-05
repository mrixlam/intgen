#!/usr/bin/env python3
"""
Check U and V fields in intermediate file for spatial variation.
"""
import sys
import struct
import numpy as np

def read_fortran_record(f):
    """Read a Fortran unformatted record (4-byte length markers)."""
    start_marker_bytes = f.read(4)
    if len(start_marker_bytes) < 4:
        return None
    start_marker = struct.unpack('>I', start_marker_bytes)[0]
    data = f.read(start_marker)
    end_marker = struct.unpack('>I', f.read(4))[0]
    if start_marker != end_marker:
        raise ValueError(f"Record length mismatch: {start_marker} != {end_marker}")
    return data

def parse_intermediate_file(filepath, target_vars=['UU', 'VV']):
    """Parse WPS intermediate format V5 and extract target variable fields."""
    results = {var: [] for var in target_vars}
    
    with open(filepath, 'rb') as f:
        field_count = 0
        while True:
            # Read IFV (record 1)
            ifv_data = read_fortran_record(f)
            if ifv_data is None:
                break
            ifv = struct.unpack('>I', ifv_data)[0]
            if ifv != 5:
                print(f"Warning: Expected IFV=5, got {ifv}")
                break
            
            # Read character header (record 2)
            char_header_data = read_fortran_record(f)
            if len(char_header_data) < 156:
                break
            
            # Extract field info (WPS V5 format: field_code at bytes 60-68)
            field_name = char_header_data[60:69].decode('ascii', errors='ignore').strip()
            xlvl_bytes = char_header_data[140:144]
            xlvl = struct.unpack('>f', xlvl_bytes)[0]
            
            # Read projection (record 3)
            proj_data = read_fortran_record(f)
            
            # Read flag (record 4)
            flag_data = read_fortran_record(f)
            
            # Read data slab (record 5)
            data_slab_data = read_fortran_record(f)
            
            field_count += 1
            
            # Parse data slab if it's a target variable
            if field_name in target_vars:
                num_floats = len(data_slab_data) // 4
                data_values = struct.unpack(f'>{num_floats}f', data_slab_data)
                data_array = np.array(data_values, dtype=np.float32)
                
                # Compute statistics
                min_val = np.min(data_array)
                max_val = np.max(data_array)
                mean_val = np.mean(data_array)
                
                results[field_name].append({
                    'field_idx': field_count,
                    'xlvl': xlvl,
                    'min': min_val,
                    'max': max_val,
                    'mean': mean_val,
                    'shape': len(data_array)
                })
    
    return results

def main():
    if len(sys.argv) < 2:
        print("Usage: python check_uv_levels.py <intermediate_file>")
        sys.exit(1)
    
    filepath = sys.argv[1]
    print(f"Analyzing U/V fields in: {filepath}\n")
    
    results = parse_intermediate_file(filepath, target_vars=['UU', 'VV'])
    
    for var_name in ['UU', 'VV']:
        fields = results[var_name]
        if not fields:
            print(f"No {var_name} fields found\n")
            continue
        
        print(f"\nFound {len(fields)} {var_name} fields")
        print(f"\nFirst 10 levels:")
        for field in fields[:10]:
            print(f"  Field {field['field_idx']}: xlvl={field['xlvl']:.2f}, "
                  f"range: [{field['min']:.2f}, {field['max']:.2f}], "
                  f"mean: {field['mean']:.2f}")
        
        print(f"\nLast 10 levels:")
        for field in fields[-10:]:
            print(f"  Field {field['field_idx']}: xlvl={field['xlvl']:.2f}, "
                  f"range: [{field['min']:.2f}, {field['max']:.2f}], "
                  f"mean: {field['mean']:.2f}")
        
        # Check for spatial variation
        print(f"\n{'='*70}")
        print(f"Spatial variation check for {var_name}:")
        print(f"{'='*70}")
        has_variation = any((f['max'] - f['min']) > 0.01 for f in fields[:20])
        if has_variation:
            print(f"✓ GOOD: {var_name} has spatial variation in surface levels")
        else:
            print(f"✗ BAD: {var_name} appears to have uniform values (spatial collapse)")
        
        overall_min = min(f['min'] for f in fields)
        overall_max = max(f['max'] for f in fields)
        print(f"Overall {var_name} range: {overall_min:.2f} - {overall_max:.2f}")
        print()

if __name__ == '__main__':
    main()
