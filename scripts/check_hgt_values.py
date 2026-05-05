#!/usr/bin/env python3
"""
Check actual HGT values and their relationship to xlvl.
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
    if len(data) < start_marker:
        return None
    end_marker_bytes = f.read(4)
    if len(end_marker_bytes) < 4:
        return None
    end_marker = struct.unpack('>I', end_marker_bytes)[0]
    if start_marker != end_marker:
        return None
    return data

def parse_intermediate_file(filepath):
    """Parse WPS intermediate format V5 and extract HGT fields with values."""
    results = []
    
    with open(filepath, 'rb') as f:
        field_count = 0
        while True:
            # Read IFV (record 1)
            ifv_data = read_fortran_record(f)
            if ifv_data is None or len(ifv_data) < 4:
                break
            ifv = struct.unpack('>I', ifv_data)[0]
            if ifv != 5:
                break
            
            # Read character header (record 2)
            char_header_data = read_fortran_record(f)
            if len(char_header_data) < 156:
                break
            
            # Extract field info
            field_name = char_header_data[60:69].decode('ascii', errors='ignore').strip()
            xlvl_bytes = char_header_data[140:144]
            xlvl = struct.unpack('>f', xlvl_bytes)[0]
            
            # Read projection (record 3)            proj_data = read_fortran_record(f)
            
            # Read flag (record 4)
            flag_data = read_fortran_record(f)
            
            # Read data slab (record 5)
            data_slab_data = read_fortran_record(f)
            
            field_count += 1
            
            # Parse data slab if it's HGT
            if field_name in ('HGT', 'GHT'):
                num_floats = len(data_slab_data) // 4
                data_values = struct.unpack(f'>{num_floats}f', data_slab_data)
                data_array = np.array(data_values, dtype=np.float32)
                
                # Compute statistics
                min_val = np.min(data_array)
                max_val = np.max(data_array)
                mean_val = np.mean(data_array)
                
                results.append({
                    'field_idx': field_count,
                    'xlvl': xlvl,
                    'min': min_val,
                    'max': max_val,
                    'mean': mean_val,
                })
    
    return results

def main():
    if len(sys.argv) < 2:
        print("Usage: python check_hgt_values.py <intermediate_file>")
        sys.exit(1)
    
    filepath = sys.argv[1]
    print(f"Analyzing HGT values in: {filepath}\n")
    
    results = parse_intermediate_file(filepath)
    
    if not results:
        print("No HGT fields found\n")
        return
    
    print(f"Found {len(results)} HGT fields\n")
    
    print("First 10 levels (as written in file):")
    for field in results[:10]:
        print(f"  xlvl={field['xlvl']:12.2f}, mean HGT={field['mean']:10.1f} m, "
              f"range=[{field['min']:8.1f}, {field['max']:8.1f}] m")
    
    print(f"\nLast 10 levels (as written in file):")
    for field in results[-10:]:
        print(f"  xlvl={field['xlvl']:12.2f}, mean HGT={field['mean']:10.1f} m, "
              f"range=[{field['min']:8.1f}, {field['max']:8.1f}] m")
    
    print(f"\n{'='*70}")
    print("Analysis:")
    print(f"{'='*70}")
    
    first_mean = results[0]['mean']
    last_mean = results[-1]['mean']
    
    print(f"First level: xlvl={results[0]['xlvl']:.2f}, mean HGT={first_mean:.1f} m")
    print(f"Last level:  xlvl={results[-1]['xlvl']:.2f}, mean HGT={last_mean:.1f} m")
    
    if first_mean < last_mean:
        print(f"\n✗ WRONG: HGT INCREASES from first to last")
        print(f"  This means first level is LOWER altitude (surface)")
        print(f"  and last level is HIGHER altitude (TOA)")
        print(f"  But xlvl also increases, which is inconsistent!")
        print(f"\n  For MPAS: We need surface (low altitude) FIRST")
        print(f"  But we're writing TOA (high altitude) FIRST!")
        print(f"\n  Solution: Reverse the order of HGT fields when writing")
    else:
        print(f"\n✓ CORRECT: HGT DECREASES from first to last")
        print(f"  First level is surface (high altitude)")
        print(f"  Last level is TOA (low altitude)")
    
    # Check maximum altitude
    max_hgt = max(f['mean'] for f in results)
    min_hgt = min(f['mean'] for f in results)
    print(f"\nAltitude range: {min_hgt:.1f} m to {max_hgt:.1f} m")
    print(f"Maximum altitude: {max_hgt:.1f} m ({max_hgt/1000:.1f} km)")
    
    if max_hgt < 20000:
        print(f"⚠️  WARNING: Max altitude only {max_hgt/1000:.1f} km")
        print(f"   MPAS may need data up to 50-80 km for upper levels")
    elif max_hgt > 50000:
        print(f"✓ GOOD: Max altitude {max_hgt/1000:.1f} km covers stratosphere/mesosphere")

if __name__ == '__main__':
    main()
