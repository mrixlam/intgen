#!/usr/bin/env python3
"""
Verify that 3D atmospheric fields (excluding surface variables) are in ascending order.
"""

import struct
import sys

def read_fortran_record(f):
    size_bytes = f.read(4)
    if len(size_bytes) < 4:
        return None
    size = struct.unpack('>I', size_bytes)[0]
    data = f.read(size)
    size_check = f.read(4)
    if len(size_check) < 4 or struct.unpack('>I', size_check)[0] != size:
        return None
    return data

def parse_3d_fields(filepath):
    """Extract 3D atmospheric fields (xlvl < 200000) vs surface fields (xlvl >= 200000)."""
    fields = {}
    
    with open(filepath, 'rb') as f:
        while True:
            ifv_data = read_fortran_record(f)
            if not ifv_data or len(ifv_data) < 4:
                break
            ifv = struct.unpack('>I', ifv_data)[0]
            if ifv != 5:
                continue
            
            char_header = read_fortran_record(f)
            if not char_header or len(char_header) < 144:
                break
            
            field_name = char_header[60:69].decode('ascii', errors='ignore').strip()
            xlvl = struct.unpack('>f', char_header[140:144])[0]
            
            proj_data = read_fortran_record(f)
            if not proj_data:
                break
            data_record = read_fortran_record(f)
            if not data_record:
                break
            
            if field_name not in fields:
                fields[field_name] = {'3d': [], 'surface': []}
            
            if xlvl >= 200000:
                fields[field_name]['surface'].append(xlvl)
            else:
                fields[field_name]['3d'].append(xlvl)
    
    return fields

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python verify_3d_ordering.py <intermediate_file>")
        sys.exit(1)
    
    filepath = sys.argv[1]
    print(f"Analyzing 3D atmospheric fields in: {filepath}\n")
    
    fields = parse_3d_fields(filepath)
    
    print("=" * 80)
    print(f"{'Field':<15} {'3D Levels':<12} {'Surface':<10} {'3D Ordering':<20} {'Status'}")
    print("=" * 80)
    
    all_correct = True
    for name in sorted(fields.keys()):
        levels_3d = fields[name]['3d']
        levels_surf = fields[name]['surface']
        
        if not levels_3d:
            continue
        
        first = levels_3d[0]
        last = levels_3d[-1]
        
        if first < last:
            order_str = f"{first:.1f} → {last:.1f}"
            status = "✓"
        else:
            order_str = f"{first:.1f} → {last:.1f}"  
            status = "✗ WRONG!"
            all_correct = False
        
        surf_str = f"{len(levels_surf)} fields" if levels_surf else "-"
        
        print(f"{name:<15} {len(levels_3d):<12} {surf_str:<10} {order_str:<20} {status}")
    
    print("=" * 80)
    
    if all_correct:
        print("\n✅ ALL 3D FIELDS ARE CORRECTLY ORDERED (ascending xlvl)")
        print("   MPAS should now work without pressure inversion errors!")
    else:
        print("\n❌ SOME 3D FIELDS ARE INCORRECTLY ORDERED")
        print("   This will cause MPAS pressure inversion errors!")
        print("\n   ACTION REQUIRED: Regenerate intermediate file with fixed intgen code")
    
    # Detailed analysis for TT
    if 'TT' in fields:
        print(f"\nDetailed TT analysis:")
        print(f"  3D atmospheric TT: {len(fields['TT']['3d'])} levels (xlvl < 200000)")
        print(f"  Surface T2M:       {len(fields['TT']['surface'])} fields (xlvl >= 200000)")  
        if fields['TT']['3d']:
            print(f"  First 3D level:    {fields['TT']['3d'][0]:.2f} Pa")
            print(f"  Last 3D level:     {fields['TT']['3d'][-1]:.2f} Pa")
        if fields['TT']['surface']:
            print(f"  Surface xlvl:      {fields['TT']['surface'][0]:.2f} (T2M sentinel)")
