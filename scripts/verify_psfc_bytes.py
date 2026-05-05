#!/usr/bin/env python3
"""
Extract and verify the exact bytes of PSFC data slab.
"""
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
    return data, start_marker

def main():
    filepath = 'output/IFS:2024-09-17_00'
    
    with open(filepath, 'rb') as f:
        # Skip to field 708 (PSFC)
        for i in range(708):
            read_fortran_record(f)  # IFV
            read_fortran_record(f)  # char_header
            read_fortran_record(f)  # projection
            read_fortran_record(f)  # flag
            read_fortran_record(f)  # data
        
        # Now read field 708
        ifv_data, _ = read_fortran_record(f)
        ifv = struct.unpack('>I', ifv_data)[0]
        print(f"IFV = {ifv}")
        
        char_header_data, _ = read_fortran_record(f)
        field_name = char_header_data[60:69].decode('ascii', errors='ignore').strip()
        xlvl = struct.unpack('>f', char_header_data[140:144])[0]
        print(f"Field name: {field_name}")
        print(f"Level: {xlvl}")
        
        proj_data, _ = read_fortran_record(f)
        print(f"Projection record size: {len(proj_data)} bytes")
        
        flag_data, _ = read_fortran_record(f)
        print(f"Flag record size: {len(flag_data)} bytes")
        
        data_slab_data, data_size = read_fortran_record(f)
        print(f"Data slab size: {data_size} bytes ({data_size//4} floats)")
        
        # Parse as big-endian floats
        num_floats = len(data_slab_data) // 4
        values_be = struct.unpack(f'>{num_floats}f', data_slab_data)
        arr_be = np.array(values_be, dtype=np.float32)
        
        print(f"\nBig-endian interpretation:")
        print(f"  Min:  {np.min(arr_be):.2f} Pa")
        print(f"  Max:  {np.max(arr_be):.2f} Pa")
        print(f"  Mean: {np.mean(arr_be):.2f} Pa")
        print(f"  First 20 values: {arr_be[:20]}")
        
        # Also try little-endian just to check
        values_le = struct.unpack(f'<{num_floats}f', data_slab_data)
        arr_le = np.array(values_le, dtype=np.float32)
        
        print(f"\nLittle-endian interpretation (for comparison):")
        print(f"  Min:  {np.min(arr_le):.2f} Pa")
        print(f"  Max:  {np.max(arr_le):.2f} Pa")
        print(f"  Mean: {np.mean(arr_le):.2f} Pa")
        print(f"  First 20 values: {arr_le[:20]}")
        
        # Check first few bytes directly
        print(f"\nFirst 40 bytes (hex): {data_slab_data[:40].hex()}")
        print(f"First 10 values as 4-byte chunks:")
        for i in range(10):
            chunk = data_slab_data[i*4:(i+1)*4]
            be_val = struct.unpack('>f', chunk)[0]
            le_val = struct.unpack('<f', chunk)[0]
            print(f"  Bytes {i*4:4d}-{i*4+3:4d}: {chunk.hex():8s} -> BE: {be_val:12.2f}  LE: {le_val:12.2f}")

if __name__ == '__main__':
    main()
