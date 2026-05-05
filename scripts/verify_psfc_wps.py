#!/usr/bin/env python3
"""
Verify that PSFC is present in the WPS intermediate file.
WPS format stores each field as a 5-record group:
  1. IFV=5 (version)
  2. Character header (field name, date, etc.)
  3. Projection parameters
  4. Flag
  5. Data slab
"""

import sys
import struct
from pathlib import Path

def read_fortran_record(f):
    """Read a Fortran unformatted record."""
    lead_bytes = f.read(4)
    if len(lead_bytes) < 4:
        return None
    lead_len = struct.unpack('>I', lead_bytes)[0]
    data = f.read(lead_len)
    if len(data) < lead_len:
        return None
    trail_bytes = f.read(4)
    return data

def parse_intermediate_file(filepath):
    """Parse WPS intermediate file and check for PSFC."""
    print(f"\n{'='*80}")
    print(f"Analyzing WPS intermediate file: {filepath}")
    print(f"File size: {filepath.stat().st_size:,} bytes")
    print(f"{'='*80}\n")
    
    with open(filepath, 'rb') as f:
        record_num = 0
        psfc_found = False
        field_count = {}
        field_num = 0
        
        while True:
            # Read IFV=5 version marker
            record_num += 1
            ifv_data = read_fortran_record(f)
            if ifv_data is None:
                break
            
            if len(ifv_data) < 4:
                continue
                
            ifv = struct.unpack('>i', ifv_data[0:4])[0]
            
            if ifv != 5:
                continue  # Not a field start
            
            # Read character header
            record_num += 1
            char_header = read_fortran_record(f)
            if char_header is None:
                break
            
            # Parse field name from character header
            # Format: hdate(24) + xfcst(4) + map_source(32) + field(9) + units(25) + desc(46) + ...
            if len(char_header) >= 24:
                hdate = char_header[0:24].decode('ascii', errors='ignore').strip()
                
                # Field name starts after: hdate(24) + xfcst(4) + map_source(32) = 60 bytes
                if len(char_header) >= 69:
                    field_name_start = 60
                    field_name = char_header[field_name_start:field_name_start+9].decode('ascii', errors='ignore').strip()
                    
                    field_num += 1
                    field_count[field_name] = field_count.get(field_name, 0) + 1
                    
                    if field_num <= 10 or field_name == 'PSFC':
                        print(f"  Field {field_num}: '{field_name}' at record {record_num-1}")
                    
                    if field_name == 'PSFC':
                        psfc_found = True
                        print(f"\n{'='*80}")
                        print(f"✓ FOUND PSFC")
                        print(f"{'='*80}")
                        print(f"  Field number: {field_num}")
                        print(f"  Record number: {record_num - 1}")
                        print(f"  Date: {hdate}")
                        print(f"{'='*80}\n")
            
            # Read remaining 3 records (projection, flag, data)
            for _ in range(3):
                record_num += 1
                data = read_fortran_record(f)
                if data is None:
                    break
    
    print(f"\n{'='*80}")
    print(f"Summary:")
    print(f"{'='*80}")
    print(f"Total fields found: {field_num}")
    print(f"\nField occurrences:")
    if field_count:
        for field in sorted(field_count.keys()):
            marker = "✓" if field == "PSFC" else " "
            print(f"  {marker} {field:15s}: {field_count[field]:3d} occurrence(s)")
    else:
        print("  (none)")
    
    print(f"\n{'='*80}")
    if psfc_found:
        print("✓ SUCCESS: PSFC is present in the intermediate file")
    else:
        print("✗ PROBLEM: PSFC is NOT in the intermediate file")
    print(f"{'='*80}\n")
    
    return psfc_found

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python verify_psfc_wps.py <intermediate_file>")
        print("\nExample:")
        print("  python verify_psfc_wps.py output/IFS:2024-09-17_00")
        sys.exit(1)
    
    filepath = Path(sys.argv[1])
    
    if not filepath.exists():
        print(f"ERROR: File not found: {filepath}")
        sys.exit(1)
    
    psfc_found = parse_intermediate_file(filepath)
    sys.exit(0 if psfc_found else 1)
