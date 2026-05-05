#!/usr/bin/env python3
import struct

with open('output/IFS:2024-09-17_00', 'rb') as f:
    for i in range(200):
        try:
            len_bytes = f.read(4)
            if len(len_bytes) < 4:
                break
            rec_len = struct.unpack('>I', len_bytes)[0]
            data = f.read(rec_len)
            trailer = f.read(4)
            
            if rec_len == 52:  # Header record
                parts = struct.unpack('>I I f h 24s 9s 25s 46s', data)
                field = parts[6].decode('utf-8', errors='ignore').strip()
                level = parts[2]
                date = parts[5].decode('utf-8', errors='ignore').strip()
                print(f'{i:3d}: FIELD={field[:15]:15s} LEVEL={level:12.2f} DATE={date}')
        except Exception as e:
            print(f"Error at record {i}: {e}")
            break
