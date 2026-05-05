#!/usr/bin/env python3
"""Find and verify PSFC field."""
import struct

def read_fortran_record(f):
    start = struct.unpack('>I', f.read(4))[0]
    data = f.read(start)
    end = struct.unpack('>I', f.read(4))[0]
    return data if start == end else None

with open('output/IFS:2024-09-17_00', 'rb') as f:
    i = 0
    psfc_found = False
    while not psfc_found and i < 1000:
        i += 1
        try:
            ifv = read_fortran_record(f)
            if not ifv: break
            char_header = read_fortran_record(f)
            field_name = char_header[60:69].decode('ascii', errors='ignore').strip()
            xlvl = struct.unpack('>f', char_header[140:144])[0]
            read_fortran_record(f)  # projection
            read_fortran_record(f)  # flag
            data_rec = read_fortran_record(f)  # data
            
            if field_name == 'PSFC':
                psfc_found = True
                num_floats = len(data_rec) // 4
                values = struct.unpack(f'>{num_floats}f', data_rec)
                print(f'Field {i}: {field_name} level={xlvl:.2f}')
                print(f'  Num values: {num_floats}')
                print(f'  Min: {min(values):.2f} Pa')
                print(f'  Max: {max(values):.2f} Pa')
                print(f'  First 20: {values[:20]}')
        except Exception as e:
            print(f'Error at field {i}: {e}')
            break

if not psfc_found:
    print(f"PSFC not found in first {i} fields")
