#!/usr/bin/env python3
"""
Check if TT, UU, VV, SPECHUMD, RH have matching xlvl values with PRESSURE field.
"""

import struct
import sys

def read_fortran_record(f):
    """Read a Fortran-style record with leading/trailing size markers."""
    size_bytes = f.read(4)
    if len(size_bytes) < 4:
        return None
    size = struct.unpack('>I', size_bytes)[0]
    data = f.read(size)
    trailing = f.read(4)
    # Validate: data must be complete and trailing size must match
    if len(data) != size:
        return None
    if len(trailing) < 4:
        return None
    if struct.unpack('>I', trailing)[0] != size:
        return None
    return data

def extract_xlvl_values(filepath):
    """Extract xlvl values for each field type (excluding surface fields)."""
    fields = {}
    
    with open(filepath, 'rb') as f:
        while True:
            ifv_data = read_fortran_record(f)
            if ifv_data is None:
                break
            if len(ifv_data) < 4:
                break
            
            ifv = struct.unpack('>I', ifv_data)[0]
            if ifv != 5:
                # Skip non-version-5 records but continue reading
                continue
            
            char_header = read_fortran_record(f)
            if char_header is None or len(char_header) < 144:
                break
            
            field_name = char_header[60:69].decode('ascii', errors='ignore').strip()
            xlvl = struct.unpack('>f', char_header[140:144])[0]
            
            # Read projection record (skip but need to consume it)
            proj_data = read_fortran_record(f)
            if proj_data is None:
                break
            
            # Read flag record (skip but need to consume it)
            flag_data = read_fortran_record(f)
            if flag_data is None:
                break
            
            # Read data record
            data_record = read_fortran_record(f)
            if data_record is None:
                break
            if not data_record:
                break
            
            # Skip surface fields (xlvl >= 200000)
            if xlvl >= 200000:
                continue
            
            if field_name not in fields:
                fields[field_name] = []
            fields[field_name].append(xlvl)
    
    return fields

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python check_xlvl_consistency.py <intermediate_file>")
        sys.exit(1)
    
    filepath = sys.argv[1]
    print(f"Checking xlvl consistency in: {filepath}\n")
    
    fields = extract_xlvl_values(filepath)
    
    if 'PRESSURE' not in fields:
        print("❌ No PRESSURE field found!")
        sys.exit(1)
    
    pressure_xlvls = set(fields['PRESSURE'])
    print(f"PRESSURE field has {len(fields['PRESSURE'])} levels")
    print(f"First 5 xlvl values: {sorted(fields['PRESSURE'])[:5]}")
    print(f"Last 5 xlvl values:  {sorted(fields['PRESSURE'])[-5:]}")
    print()
    
    # Check other 3D fields
    check_fields = ['TT', 'UU', 'VV', 'SPECHUMD', 'RH', 'HGT']
    
    print("=" * 80)
    print(f"{'Field':<15} {'Levels':<10} {'Matches PRESSURE?':<20} {'Status'}")
    print("=" * 80)
    
    all_match = True
    for name in check_fields:
        if name not in fields:
            print(f"{name:<15} {'N/A':<10} {'Field not found':<20} {'⚠️ '}")
            continue
        
        field_xlvls = set(fields[name])
        num_levels = len(fields[name])
        
        if field_xlvls == pressure_xlvls:
            match_str = "Yes, perfect match"
            status = "✓"
        else:
            missing = pressure_xlvls - field_xlvls
            extra = field_xlvls - pressure_xlvls
            if missing and extra:
                match_str = f"No: {len(missing)} missing, {len(extra)} extra"
            elif missing:
                match_str = f"No: {len(missing)} levels missing"
            elif extra:
                match_str = f"No: {len(extra)} extra levels"
            else:
                match_str = "Different levels"
            status = "✗"
            all_match = False
            
            print(f"{name:<15} {num_levels:<10} {match_str:<20} {status}")
            
            if len(missing) <= 5:
                print(f"  Missing xlvl values: {sorted(missing)}")
            if len(extra) <= 5:
                print(f"  Extra xlvl values: {sorted(extra)}")
            continue
        
        print(f"{name:<15} {num_levels:<10} {match_str:<20} {status}")
    
    print("=" * 80)
    
    if all_match:
        print("\n✅ ALL FIELDS HAVE MATCHING xlvl VALUES")
        print("   This should not cause MPAS interpolation issues.")
    else:
        print("\n❌ XLVL MISMATCH DETECTED!")
        print("   Some fields have different xlvl values than PRESSURE.")
        print("   This will cause MPAS interpolation to fail!")
