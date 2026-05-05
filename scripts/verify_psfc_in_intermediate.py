#!/usr/bin/env python3
"""
Verify that PSFC is present in the intermediate file.
This script reads the intermediate file and checks for PSFC.
"""

import sys
import struct
from pathlib import Path

def read_fortran_record(f):
    """Read a Fortran unformatted record (with leading/trailing length markers)."""
    # Read leading length
    lead_bytes = f.read(4)
    if len(lead_bytes) < 4:
        return None
    lead_len = struct.unpack('>i', lead_bytes)[0]
    
    # Read data
    data = f.read(lead_len)
    
    # Read trailing length
    trail_bytes = f.read(4)
    if len(trail_bytes) < 4:
        return None
    trail_len = struct.unpack('>i', trail_bytes)[0]
    
    if lead_len != trail_len:
        raise ValueError(f"Fortran record length mismatch: {lead_len} != {trail_len}")
    
    return data

def parse_intermediate_file(filepath):
    """Parse intermediate file and report on fields found."""
    print(f"\n{'='*80}")
    print(f"Analyzing intermediate file: {filepath}")
    print(f"{'='*80}\n")
    
    with open(filepath, 'rb') as f:
        record_num = 0
        psfc_found = False
        field_count = {}
        ifv_types = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        
        while True:
            record_num += 1
            data = read_fortran_record(f)
            
            if data is None:
                break
            
            # Parse record type from first 4 bytes
            if len(data) < 4:
                print(f"  Record {record_num}: Too short ({len(data)} bytes)")
                continue
            
            rec_type = struct.unpack('>i', data[0:4])[0]
            
            if rec_type not in ifv_types:
                print(f"  Record {record_num}: Unknown IFV type {rec_type}")
                continue
            
            ifv_types[rec_type] += 1
            
            if rec_type == 0:
                # IFV=0: integer header
                if record_num <= 5:
                    print(f"  Record {record_num}: IFV=0 (integer header)")
                continue
            elif rec_type == 1:
                # IFV=1: real header
                if record_num <= 5:
                    print(f"  Record {record_num}: IFV=1 (real header)")
                continue
            elif rec_type == 2:
                # IFV=2: character header
                if record_num <= 5:
                    print(f"  Record {record_num}: IFV=2 (character header)")
                continue
            elif rec_type == 3:
                # IFV=3: field data (character header + data)
                # Character header: field name and metadata
                char_data = data[4:]
                
                # Field name is in first 9 characters (padded with spaces)
                if len(char_data) >= 9:
                    field_name = char_data[0:9].decode('ascii', errors='ignore').strip()
                    
                    if record_num <= 10 or field_name == 'PSFC':
                        print(f"  Record {record_num}: IFV=3 field '{field_name}' ({len(char_data)} bytes)")
                    
                    # Count occurrences
                    field_count[field_name] = field_count.get(field_name, 0) + 1
                    
                    if field_name == 'PSFC':
                        psfc_found = True
                        print(f"\n✓ FOUND PSFC at record #{record_num}")
                        print(f"  Character header length: {len(char_data)} bytes")
                        
                        # Parse more details from character header (32-bit integers)
                        if len(char_data) >= 46*4:
                            # Extract key metadata
                            nx = struct.unpack('>i', char_data[10*4:11*4])[0]
                            ny = struct.unpack('>i', char_data[11*4:12*4])[0]
                            print(f"  Grid dimensions: {nx} x {ny}")
                            
                            # Extract xlvl
                            xlvl_bytes = char_data[12*4:13*4]
                            xlvl = struct.unpack('>f', xlvl_bytes)[0]
                            print(f"  Level value (xlvl): {xlvl:.1f}")
                            
                            if abs(xlvl - 200100.0) < 0.1:
                                print(f"  ✓ Correct surface sentinel (200100.0)")
                            else:
                                print(f"  ⚠️  WARNING: xlvl is not 200100.0!")
            elif rec_type == 4:
                # IFV=4: field data (integer header + data)
                if record_num <= 5:
                    print(f"  Record {record_num}: IFV=4 (integer header + data)")
                continue
            elif rec_type == 5:
                # IFV=5: field data (real header + data)
                if record_num <= 5:
                    print(f"  Record {record_num}: IFV=5 (real header + data)")
                continue
        
        print(f"\nRecord type distribution:")
        for ifv, count in sorted(ifv_types.items()):
            print(f"  IFV={ifv}: {count} records")
    
    print(f"\n{'='*80}")
    print(f"Summary:")
    print(f"{'='*80}")
    print(f"Total records: {record_num - 1}")
    print(f"\nField occurrences:")
    for field in sorted(field_count.keys()):
        marker = "✓" if field == "PSFC" else " "
        print(f"  {marker} {field:15s}: {field_count[field]:3d} occurrence(s)")
    
    print(f"\n{'='*80}")
    if psfc_found:
        print("✓ SUCCESS: PSFC is present in the intermediate file")
    else:
        print("✗ PROBLEM: PSFC is NOT in the intermediate file")
    print(f"{'='*80}\n")
    
    return psfc_found

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python verify_psfc_in_intermediate.py <intermediate_file>")
        print("\nExample:")
        print("  python verify_psfc_in_intermediate.py output/FILE:2024-09-17_00")
        sys.exit(1)
    
    filepath = Path(sys.argv[1])
    
    if not filepath.exists():
        print(f"ERROR: File not found: {filepath}")
        sys.exit(1)
    
    psfc_found = parse_intermediate_file(filepath)
    sys.exit(0 if psfc_found else 1)
