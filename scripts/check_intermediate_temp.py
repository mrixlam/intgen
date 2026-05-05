#!/usr/bin/env python3
"""
Check temperature values in intermediate file before init_atmosphere processing.
"""

import struct
import numpy as np

def read_fortran_record(f):
    """Read a Fortran unformatted record."""
    try:
        size_bytes = f.read(4)
        if len(size_bytes) < 4:
            return None
        size = struct.unpack('>i', size_bytes)[0]
        data = f.read(size)
        end_size_bytes = f.read(4)
        if struct.unpack('>i', end_size_bytes)[0] != size:
            print("Warning: record size mismatch")
        return data
    except:
        return None

def parse_intermediate_file(filepath):
    """Parse WPS intermediate format V5 file."""
    results = {}
    
    with open(filepath, 'rb') as f:
        field_count = 0
        while True:
            # Read IFV
            ifv_data = read_fortran_record(f)
            if ifv_data is None:
                break
            ifv = struct.unpack('>I', ifv_data)[0]
            if ifv != 5:
                break
            
            # Read character header
            char_header = read_fortran_record(f)
            if len(char_header) < 156:
                break
            
            # Extract field info
            field_name = char_header[60:69].decode('ascii', errors='ignore').strip()
            hdate = char_header[0:24].decode('ascii', errors='ignore').strip()
            xlvl_bytes = char_header[140:144]
            xlvl = struct.unpack('>f', xlvl_bytes)[0]
            
            # Read projection record (record 3) - skip
            proj_record = read_fortran_record(f)
            if proj_record is None:
                break
            
            # Read flag record (record 4) - skip
            flag_record = read_fortran_record(f)
            if flag_record is None:
                break
            
            # Read data slab (record 5)
            data_record = read_fortran_record(f)
            if data_record is None:
                break
            
            # Parse data - infer grid size from byte count
            nelements = len(data_record) // 4
            data = np.array(struct.unpack(f'>{nelements}f', data_record[:nelements*4]))
            
            field_count += 1
            
            # Store TT (temperature) fields
            if field_name == 'TT':
                if field_name not in results:
                    results[field_name] = []
                results[field_name].append({
                    'xlvl': xlvl,
                    'data': data,
                    'hdate': hdate
                })
                
                # Print first few temperature fields
                if len(results[field_name]) <= 5:
                    print(f"\nField {field_count}: {field_name}")
                    print(f"  xlvl: {xlvl:.1f}")
                    print(f"  Elements: {len(data)}")
                    print(f"  Min: {np.min(data):.2f} K")
                    print(f"  Max: {np.max(data):.2f} K")
                    print(f"  Mean: {np.mean(data):.2f} K")
                    
                    # Check for physical reasonableness
                    if xlvl > 200000:  # Surface sentinel
                        if np.mean(data) < 200 or np.mean(data) > 350:
                            print(f"  ⚠️  WARNING: Unusual surface temperature!")
                    elif xlvl > 50000:  # Surface pressure levels
                        if np.mean(data) < 200 or np.mean(data) > 350:
                            print(f"  ⚠️  WARNING: Unusual near-surface temperature!")
    
    return results

intfile = 'output/IFS:2024-09-17_00'
print(f"Checking temperature in intermediate file: {intfile}\n")
print("=" * 70)

results = parse_intermediate_file(intfile)

if 'TT' in results:
    print(f"\n{'=' * 70}")
    print(f"Summary: Found {len(results['TT'])} TT (temperature) fields")
    print(f"\nFirst 10 levels:")
    for i, field in enumerate(results['TT'][:10]):
        xlvl = field['xlvl']
        data = field['data']
        level_type = "SURFACE" if xlvl > 200000 else f"{xlvl:.0f} Pa"
        print(f"  Level {i+1}: xlvl={level_type:>12s}  T: {np.min(data):6.1f} - {np.max(data):6.1f} K (mean {np.mean(data):6.1f} K)")
else:
    print("\n❌ No TT fields found in intermediate file!")
