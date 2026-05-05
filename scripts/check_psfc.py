#!/usr/bin/env python3
"""
Check PSFC field in intermediate file for spatial variation and values.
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

def parse_intermediate_file(filepath, target_var='PSFC'):
    """Parse WPS intermediate format V5 and extract PSFC field."""
    results = []
    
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
            
            # Parse data slab if it's PSFC
            if field_name == target_var:
                num_floats = len(data_slab_data) // 4
                data_values = struct.unpack(f'>{num_floats}f', data_slab_data)
                data_array = np.array(data_values, dtype=np.float32)
                
                # Compute statistics
                min_val = np.min(data_array)
                max_val = np.max(data_array)
                mean_val = np.mean(data_array)
                std_val = np.std(data_array)
                
                results.append({
                    'field_idx': field_count,
                    'xlvl': xlvl,
                    'min': min_val,
                    'max': max_val,
                    'mean': mean_val,
                    'std': std_val,
                    'shape': len(data_array),
                    'data': data_array
                })
    
    return results

def main():
    if len(sys.argv) < 2:
        print("Usage: python check_psfc.py <intermediate_file>")
        sys.exit(1)
    
    filepath = sys.argv[1]
    print(f"Analyzing PSFC field in: {filepath}\n")
    
    results = parse_intermediate_file(filepath, target_var='PSFC')
    
    if not results:
        print("No PSFC fields found\n")
        return
    
    print(f"Found {len(results)} PSFC field(s)\n")
    
    for field in results:
        print(f"Field {field['field_idx']}: xlvl={field['xlvl']:.2f}")
        print(f"  Min:  {field['min']:.2f} Pa ({field['min']/100:.2f} hPa)")
        print(f"  Max:  {field['max']:.2f} Pa ({field['max']/100:.2f} hPa)")
        print(f"  Mean: {field['mean']:.2f} Pa ({field['mean']/100:.2f} hPa)")
        print(f"  Std:  {field['std']:.2f} Pa")
        print(f"  Grid points: {field['shape']}")
        
        # Check for spatial variation
        variation = field['max'] - field['min']
        print(f"\n{'='*70}")
        print(f"Spatial variation check:")
        print(f"{'='*70}")
        if variation > 1000:  # At least 10 hPa variation
            print(f"✓ GOOD: PSFC has spatial variation (range: {variation:.2f} Pa)")
        else:
            print(f"✗ BAD: PSFC appears to have uniform values (range: {variation:.2f} Pa)")
        
        # Check if values are reasonable
        expected_min = 50000  # 500 hPa (high altitude)
        expected_max = 110000  # 1100 hPa (sea level max)
        
        if field['mean'] < expected_min:
            print(f"✗ CRITICAL: Mean pressure ({field['mean']:.2f} Pa = {field['mean']/100:.2f} hPa) is TOO LOW!")
            print(f"   Expected range: {expected_min/100}-{expected_max/100} hPa")
            print(f"   This will cause MPAS initialization to fail!")
        elif field['mean'] > expected_max:
            print(f"⚠️  WARNING: Mean pressure ({field['mean']:.2f} Pa = {field['mean']/100:.2f} hPa) is unusually high")
        else:
            print(f"✓ GOOD: Mean pressure is within expected range ({expected_min/100}-{expected_max/100} hPa)")
        
        # Sample a few values
        print(f"\nSample of first 10 values (Pa):")
        print(f"  {field['data'][:10]}")
        print(f"\nSample of last 10 values (Pa):")
        print(f"  {field['data'][-10:]}")

if __name__ == '__main__':
    main()
