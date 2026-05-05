#!/usr/bin/env python3
"""Find TT fields in intermediate file."""
import struct

def read_fortran_record(f):
    try:
        size_bytes = f.read(4)
        if len(size_bytes) < 4:
            return None
        size = struct.unpack('>I', size_bytes)[0]
        data = f.read(size)
        f.read(4)
        return data
    except:
        return None

with open('output/IFS:2024-09-17_00', 'rb') as f:
    field_num = 0
    for _ in range(1000):
        ifv_data = read_fortran_record(f)
        if not ifv_data:
            break
        
        char_header = read_fortran_record(f)
        if len(char_header) < 156:
            break
        
        field_name = char_header[60:69].decode('ascii', errors='ignore').strip()
        xlvl = struct.unpack('>f', char_header[140:144])[0]
        
        # Skip projection, flag, data
        read_fortran_record(f)
        read_fortran_record(f)
        read_fortran_record(f)
        
        field_num += 1
        
        if field_name == 'TT' and field_num <= 170:
            units = char_header[69:94].decode('ascii', errors='ignore').strip()
            desc = char_header[94:140].decode('ascii', errors='ignore').strip()
            print(f'Field {field_num}: TT xlvl={xlvl:.1f} units="{units}" desc="{desc}"')
