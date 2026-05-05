#!/usr/bin/env python3
"""
List all unique field names in intermediate file.
"""
import sys
import struct
from collections import defaultdict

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
    return data

def list_fields(filepath):
    """List all unique field names and count occurrences."""
    field_counts = defaultdict(int)
    
    with open(filepath, 'rb') as f:
        while True:
            # Read IFV (record 1)
            ifv_data = read_fortran_record(f)
            if ifv_data is None:
                break
            
            # Read character header (record 2)
            char_header_data = read_fortran_record(f)
            if len(char_header_data) < 156:
                break
            
            # Extract field name (9 bytes starting at position 60 in WPS V5 format)
            # Char header structure:
            #   0-23: date (24 bytes)
            #  24-27: forecast_lead (4 bytes)
            #  28-59: map_source (32 bytes)
            #  60-68: field_code (9 bytes) <-- THIS
            field_name = char_header_data[60:69].decode('ascii', errors='ignore').strip()
            field_counts[field_name] += 1
            
            # Skip remaining records (projection, flag, data)
            read_fortran_record(f)  # projection
            read_fortran_record(f)  # flag
            read_fortran_record(f)  # data slab
    
    return field_counts

def main():
    if len(sys.argv) < 2:
        print("Usage: python list_fields.py <intermediate_file>")
        sys.exit(1)
    
    filepath = sys.argv[1]
    print(f"Listing fields in: {filepath}\n")
    
    field_counts = list_fields(filepath)
    
    print(f"Found {len(field_counts)} unique field names:\n")
    for field_name in sorted(field_counts.keys()):
        print(f"  {field_name:15s} : {field_counts[field_name]:4d} occurrences")
    
    print(f"\nTotal fields: {sum(field_counts.values())}")

if __name__ == '__main__':
    main()
