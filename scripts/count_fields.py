#!/usr/bin/env python3
import struct

def read_fortran_record(f):
    try:
        size_bytes = f.read(4)
        if len(size_bytes) < 4:
            return None
        size = struct.unpack('>i', size_bytes)[0]
        data = f.read(size)
        end_size = f.read(4)
        return data
    except:
        return None

field_counts = {}
total_fields = 0

with open('output/IFS:2024-09-17_00', 'rb') as f:
    while True:
        ifv_data = read_fortran_record(f)
        if not ifv_data: 
            break
        
        ifv = struct.unpack('>I', ifv_data)[0]
        if ifv != 5:
            break
        
        char_header = read_fortran_record(f)
        if len(char_header) < 156: 
            break
        
        field_name = char_header[60:69].decode('ascii', errors='ignore').strip()
        xlvl_bytes = char_header[140:144]
        xlvl = struct.unpack('>f', xlvl_bytes)[0]
        
        # Read and skip projection record
        proj_record = read_fortran_record(f)
        if not proj_record:
            break
        
        # Read and skip flag record  
        flag_record = read_fortran_record(f)
        if not flag_record:
            break
        
        # Read data slab
        data_record = read_fortran_record(f)
        if not data_record:
            break
        
        if field_name not in field_counts:
            field_counts[field_name] = 0
        field_counts[field_name] += 1
        total_fields += 1

print(f'Total fields in intermediate file: {total_fields}\n')
print(f'Field breakdown:')
for fname in sorted(field_counts.keys()):
    print(f'  {fname:15s}: {field_counts[fname]:5d} slabs')
