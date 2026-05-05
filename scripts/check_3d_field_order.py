#!/usr/bin/env python3
"""Check ordering of TT, RH, and other 3D fields."""

import struct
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

def parse_fields(filepath, field_names):
    """Extract specified fields and their xlvl values."""
    fields = {name: [] for name in field_names}
    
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
            
            # Extract xlvl
            xlvl = struct.unpack('>f', char_header[140:144])[0]
            
            # Read projection and data records
            proj_data = read_fortran_record(f)
            if not proj_data:
                break
            data_record = read_fortran_record(f)
            if not data_record:
                break
            
            # Store if it's one of the fields we're looking for
            if field_name in field_names:
                fields[field_name].append(xlvl)
    
    return fields

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python check_3d_field_order.py <intermediate_file>")
        sys.exit(1)
    
    filepath = sys.argv[1]
    field_names = ['TT', 'RH', 'SPECHUMD', 'UU', 'VV', 'PRESSURE']
    
    print(f"Checking 3D field ordering in: {filepath}\n")
    fields = parse_fields(filepath, field_names)
    
    print("=" * 80)
    for name in field_names:
        if not fields[name]:
            print(f"{name:<12} NOT FOUND")
            continue
        
        count = len(fields[name])
        first = fields[name][0]
        last = fields[name][-1]
        
        if first < last:
            order = "ASCENDING ✓ (TOA first, correct)"
        else:
            order = "DESCENDING ✗ (surface first, WRONG!)"
        
        print(f"{name:<12} {count:>3} levels: {first:>12.2f} → {last:>12.2f} Pa  [{order}]")
    
    print("=" * 80)
    print("\nExpected: ALL fields should be ASCENDING (low xlvl first, high xlvl last)")
