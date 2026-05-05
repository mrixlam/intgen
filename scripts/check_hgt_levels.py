#!/usr/bin/env python3
"""Check HGT level ordering in WPS intermediate file."""

import struct
import sys

def read_fortran_record(f):
    """Read a Fortran unformatted record."""
    try:
        size_before = struct.unpack('>I', f.read(4))[0]
        data = f.read(size_before)
        size_after = struct.unpack('>I', f.read(4))[0]
        if size_before != size_after:
            return None
        return data
    except:
        return None

def parse_wps_file(filename):
    """Parse WPS intermediate file and extract HGT levels."""
    hgt_levels = []
    
    with open(filename, 'rb') as f:
        field_num = 0
        while True:
            # Read IFV (version marker)
            ifv_data = read_fortran_record(f)
            if not ifv_data:
                break
            
            ifv = struct.unpack('>I', ifv_data)[0]
            if ifv != 5:
                continue
            
            field_num += 1
            
            # Read character header (156 bytes)
            char_header = read_fortran_record(f)
            if not char_header or len(char_header) < 69:
                break
            
            # Extract field name (9 chars at offset 60)
            field_name = char_header[60:69].decode('ascii', errors='ignore').strip()
            
            # Extract level value from header
            # Character header structure (from spec_output.py):
            # HDATE[24] + XFCST[4] + MAP_SOURCE[32] + FIELD[9] + UNITS[25] + DESC[46] + XLVL[4]
            # Byte offsets: 0-23, 24-27, 28-59, 60-68, 69-93, 94-139, 140-143
            
            hdate = char_header[0:24].decode('ascii', errors='ignore').strip()
            
            # XLVL is at offset 140 (4-byte float)
            if len(char_header) >= 144:
                xlvl_str = char_header[140:144]
                xlvl = struct.unpack('>f', xlvl_str)[0]
            else:
                xlvl = 0.0
            
            if field_name in ('HGT', 'GHT'):
                hgt_levels.append((field_num, xlvl, hdate))
            
            # Skip projection, flag, and data records
            read_fortran_record(f)  # projection
            read_fortran_record(f)  # flag
            read_fortran_record(f)  # data
    
    return hgt_levels

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python check_hgt_levels.py <intermediate_file>")
        sys.exit(1)
    
    filename = sys.argv[1]
    print(f"Analyzing HGT levels in: {filename}\n")
    
    levels = parse_wps_file(filename)
    
    if not levels:
        print("No HGT fields found!")
        sys.exit(1)
    
    print(f"Found {len(levels)} HGT fields\n")
    print("First 10 levels:")
    for i, (field_num, level, date) in enumerate(levels[:10]):
        print(f"  Field {field_num}: level = {level:.2f} Pa")
    
    print(f"\nLast 10 levels:")
    for i, (field_num, level, date) in enumerate(levels[-10:]):
        print(f"  Field {field_num}: level = {level:.2f} Pa")
    
    # Check ordering
    print(f"\n{'='*60}")
    print("Level ordering check:")
    print(f"{'='*60}")
    
    level_values = [lv for _, lv, _ in levels]
    
    # For WPS/MPAS: levels should go from HIGH pressure (surface) to LOW pressure (TOA)
    # i.e., DECREASING pressure = CORRECT (bottom-to-top)
    if level_values[0] < level_values[-1]:
        print("❌ WRONG ORDER: Levels increase (TOP-TO-BOTTOM)")  
        print(f"   First level: {level_values[0]:.2f} Pa (TOA - should be last!)")
        print(f"   Last level:  {level_values[-1]:.2f} Pa (surface - should be first!)")
        print("\n   MPAS/WPS expects BOTTOM-TO-TOP ordering!")
        print("   Levels should DECREASE: ~100000 Pa (surface) → ~1 Pa (TOA)")
    else:
        print("✓ CORRECT ORDER: Levels decrease (BOTTOM-TO-TOP)")
        print(f"   First level: {level_values[0]:.2f} Pa (surface)")
        print(f"   Last level:  {level_values[-1]:.2f} Pa (top of atmosphere)")
    
    print(f"\nLevel range: {min(level_values):.2f} - {max(level_values):.2f} Pa")
