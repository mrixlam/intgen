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
    lead_len = struct.unpack('>I', lead_bytes)[0]  # unsigned big-endian
    
    # Read data
    data = f.read(lead_len)
    if len(data) < lead_len:
        return None
    
    # Read trailing length
    trail_bytes = f.read(4)
    if len(trail_bytes) < 4:
        return None
    trail_len = struct.unpack('>I', trail_bytes)[0]
    
    if lead_len != trail_len:
        print(f"  WARNING: Length mismatch: lead={lead_len}, trail={trail_len}")
    
    return data, lead_len

def dump_hex(data, max_bytes=64):
    """Dump first N bytes as hex."""
    preview = data[:max_bytes]
    hex_str = ' '.join(f'{b:02x}' for b in preview)
    return hex_str

def parse_intermediate_file(filepath):
    """Parse intermediate file and report on fields found."""
    print(f"\n{'='*80}")
    print(f"Analyzing intermediate file: {filepath}")
    print(f"File size: {filepath.stat().st_size:,} bytes")
    print(f"{'='*80}\n")
    
    with open(filepath, 'rb') as f:
        record_num = 0
        psfc_found = False
        field_count = {}
        ifv_types = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        unknown_ifv = []
        
        while True:
            record_num += 1
            result = read_fortran_record(f)
            
            if result is None:
                break
                
            data, lead_len = result
            
            # Parse record type from first 4 bytes
            if len(data) < 4:
                print(f"  Record {record_num}: Too short ({len(data)} bytes)")
                continue
            
            rec_type = struct.unpack('>i', data[0:4])[0]  # signed big-endian
            
            if record_num <= 10:
                print(f"  Record {record_num}: Length={lead_len}, IFV={rec_type}")
                print(f"    First 32 bytes: {dump_hex(data, 32)}")
            
            if rec_type not in range(0, 6):
                unknown_ifv.append((record_num, rec_type))
                if len(unknown_ifv) <= 3:
                    print(f"\n  Record {record_num}: Unknown IFV type {rec_type} (0x{rec_type:08x})")
                    print(f"    First 64 bytes: {dump_hex(data, 64)}")
                    # Try to interpret first bytes as ASCII
                    try:
                        ascii_preview = data[0:64].decode('ascii', errors='ignore')
                        if ascii_preview.strip():
                            print(f"    ASCII: '{ascii_preview}'")
                    except:
                        pass
                continue
            
            ifv_types[rec_type] += 1
            
            if rec_type == 5:
                # IFV=5: This is the standard format for WPS intermediate files
                # Data layout: [IFV=5][field_name(9)][hdate(24)][xfcst(4)][map_source(32)]
                #              [field(9)][units(25)][desc(46)][xlvl(4)][nx(4)][ny(4)]
                #              [iproj(4)][...projection params...][data...]
                
                if len(data) >= 13:  # At least IFV + field name
                    field_name_bytes = data[4:13]
                    field_name = field_name_bytes.decode('ascii', errors='ignore').strip()
                    
                    if record_num <= 20 or field_name == 'PSFC':
                        print(f"  Record {record_num}: IFV=5 field '{field_name}'")
                    
                    # Count occurrences
                    field_count[field_name] = field_count.get(field_name, 0) + 1
                    
                    if field_name == 'PSFC':
                        psfc_found = True
                        print(f"\n{'='*80}")
                        print(f"✓ FOUND PSFC at record #{record_num}")
                        print(f"{'='*80}")
                        print(f"  Record length: {lead_len} bytes")
                        
                        # Parse header details
                        if len(data) >= 46*4:
                            hdate_bytes = data[13:37]
                            hdate = hdate_bytes.decode('ascii', errors='ignore').strip()
                            print(f"  Date: {hdate}")
                            
                            # xlvl is at a specific position in the header
                            # Let me search for it - it should be 200100.0
                            for offset in range(40, min(200, len(data)-4), 4):
                                val = struct.unpack('>f', data[offset:offset+4])[0]
                                if abs(val - 200100.0) < 0.1:
                                    print(f"  Level value (xlvl): {val:.1f} at offset {offset}")
                                    print(f"  ✓ Correct surface sentinel (200100.0)")
                                    break
                        print(f"{'='*80}\n")
        
        print(f"\nRecord type distribution:")
        for ifv, count in sorted(ifv_types.items()):
            if count > 0:
                print(f"  IFV={ifv}: {count} records")
        
        if unknown_ifv:
            print(f"\n⚠️  Unknown IFV types: {len(unknown_ifv)} records")
            if len(unknown_ifv) <= 10:
                for rec_num, ifv_val in unknown_ifv:
                    print(f"    Record {rec_num}: IFV={ifv_val} (0x{ifv_val:08x})")
    
    print(f"\n{'='*80}")
    print(f"Summary:")
    print(f"{'='*80}")
    print(f"Total valid records: {sum(ifv_types.values())}")
    print(f"Total unknown records: {len(unknown_ifv)}")
    print(f"\nFields found:")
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
        print("Usage: python verify_psfc_v2.py <intermediate_file>")
        print("\nExample:")
        print("  python verify_psfc_v2.py output/IFS:2024-09-17_00")
        sys.exit(1)
    
    filepath = Path(sys.argv[1])
    
    if not filepath.exists():
        print(f"ERROR: File not found: {filepath}")
        sys.exit(1)
    
    psfc_found = parse_intermediate_file(filepath)
    sys.exit(0 if psfc_found else 1)
