#!/usr/bin/env python3
"""Dump first few fields from intermediate file to see exact format."""
import struct

def read_fortran_record(f):
    try:
        size_bytes = f.read(4)
        if len(size_bytes) < 4:
            return None
        size = struct.unpack('>I', size_bytes)[0]
        data = f.read(size)
        f.read(4)  # trailing
        return data
    except:
        return None

with open('output/IFS:2024-09-17_00', 'rb') as f:
    for field_num in range(1,  6):
        # Read IFV
        ifv_data = read_fortran_record(f)
        if not ifv_data:
            break
        ifv = struct.unpack('>I', ifv_data)[0]
        
        # Read character header
        char_header = read_fortran_record(f)
        if len(char_header) < 156:
            break
        
        hdate = char_header[0:24].decode('ascii', errors='ignore').strip()
        xfcst_bytes = char_header[24:28]
        xfcst = struct.unpack('>f', xfcst_bytes)[0]
        map_source = char_header[28:60].decode('ascii', errors='ignore').strip()
        field_name = char_header[60:69].decode('ascii', errors='ignore').strip()
        units = char_header[69:94].decode('ascii', errors='ignore').strip()
        desc = char_header[94:140].decode('ascii', errors='ignore').strip()
        xlvl_bytes = char_header[140:144]
        xlvl = struct.unpack('>f', xlvl_bytes)[0]
        nx_bytes = char_header[144:148]
        nx = struct.unpack('>i', nx_bytes)[0]
        ny_bytes = char_header[148:152]
        ny = struct.unpack('>i', ny_bytes)[0]
        iproj_bytes = char_header[152:156]
        iproj = struct.unpack('>i', iproj_bytes)[0]
        
        # Skip projection, flag, data
        read_fortran_record(f)
        read_fortran_record(f)
        read_fortran_record(f)
        
        print(f"\nField {field_num}:")
        print(f"  IFV: {ifv}")
        print(f"  Field name: '{field_name}'")
        print(f"  Units: '{units}'")  
        print(f"  Description: '{desc}'")
        print(f"  Date: '{hdate}'")
        print(f"  xlvl: {xlvl:.1f}")
        print(f"  Grid: {nx} x {ny}")
        print(f"  Projection: {iproj}")
