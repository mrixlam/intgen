#!/usr/bin/env python3
"""Compare intermediate files between working (ERA5toINT) and broken (intgen) runs."""
import sys
sys.path.insert(0, '/Users/mrislam/mpas/intgen')
sys.path.insert(0, '/Users/mrislam/mpas/ERA5toINT')

import struct
import numpy as np

def read_intermediate_file(filepath):
    """Read all records from a WPS intermediate file."""
    records = []
    try:
        with open(filepath, 'rb') as f:
            while True:
                try:
                    # Read IFV (integer format version) record
                    rec_len = struct.unpack('>i', f.read(4))[0]
                    ifv = struct.unpack('>i', f.read(4))[0]
                    f.read(4)  # end record marker
                    
                    # Read metadata record
                    rec_len = struct.unpack('>i', f.read(4))[0]
                    hdate = f.read(24).decode('ascii').strip()
                    xfcst = struct.unpack('>f', f.read(4))[0]
                    map_source = f.read(32).decode('ascii').strip()
                    field = f.read(9).decode('ascii').strip()
                    units = f.read(25).decode('ascii').strip()
                    desc = f.read(46).decode('ascii').strip()
                    xlvl = struct.unpack('>f', f.read(4))[0]
                    nx = struct.unpack('>i', f.read(4))[0]
                    ny = struct.unpack('>i', f.read(4))[0]
                    iproj = struct.unpack('>i', f.read(4))[0]
                    f.read(4)  # end record marker
                    
                    # Read projection record
                    rec_len = struct.unpack('>i', f.read(4))[0]
                    proj_data = f.read(rec_len)
                    f.read(4)  # end record marker
                    
                    # Read data record
                    rec_len = struct.unpack('>i', f.read(4))[0]
                    nfloats = rec_len // 4
                    data = np.array(struct.unpack(f'>{nfloats}f', f.read(rec_len)))
                    f.read(4)  # end record marker
                    
                    records.append({
                        'field': field,
                        'xlvl': xlvl,
                        'nx': nx,
                        'ny': ny,
                        'data': data,
                        'hdate': hdate,
                        'units': units,
                        'desc': desc,
                        'iproj': iproj,
                        'map_source': map_source,
                    })
                except struct.error:
                    break
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
    return records

# Read both files
working_file = '/Users/mrislam/mpas/working/ERA5:2024-09-17_00'
broken_file = '/Users/mrislam/mpas/broken/IFS:2024-09-17_00'

print("Reading working file (ERA5toINT)...")
working_records = read_intermediate_file(working_file)
print(f"  Found {len(working_records)} records")

print("Reading broken file (intgen)...")
broken_records = read_intermediate_file(broken_file)
print(f"  Found {len(broken_records)} records")

# List unique field names in each
working_fields = set((r['field'], r['xlvl']) for r in working_records)
broken_fields = set((r['field'], r['xlvl']) for r in broken_records)

print("\n=== Field inventory ===")
working_field_names = sorted(set(r['field'] for r in working_records))
broken_field_names = sorted(set(r['field'] for r in broken_records))
print(f"Working fields: {working_field_names}")
print(f"Broken fields:  {broken_field_names}")

# Compare fields that exist in both
print("\n=== Field-by-field comparison ===")
for fname in sorted(set(working_field_names) | set(broken_field_names)):
    w_recs = [r for r in working_records if r['field'] == fname]
    b_recs = [r for r in broken_records if r['field'] == fname]
    w_levels = sorted(set(r['xlvl'] for r in w_recs))
    b_levels = sorted(set(r['xlvl'] for r in b_recs))
    
    print(f"\n{fname}:")
    print(f"  Working: {len(w_recs)} records, levels: {w_levels[:5]}{'...' if len(w_levels) > 5 else ''} (total {len(w_levels)})")
    print(f"  Broken:  {len(b_recs)} records, levels: {b_levels[:5]}{'...' if len(b_levels) > 5 else ''} (total {len(b_levels)})")
    
    # For PRESSURE and GHT, compare values at specific levels
    if fname in ('PRESSURE', 'GHT', 'TT', 'SPECHUMD', 'PSFC', 'UU', 'VV'):
        # Compare at common levels
        common_levels = sorted(set(w_levels) & set(b_levels))
        if common_levels:
            for lev in [common_levels[0], common_levels[len(common_levels)//2], common_levels[-1]] if len(common_levels) >= 3 else common_levels:
                w_data = [r for r in w_recs if abs(r['xlvl'] - lev) < 0.1]
                b_data = [r for r in b_recs if abs(r['xlvl'] - lev) < 0.1]
                if w_data and b_data:
                    w = w_data[0]['data']
                    b = b_data[0]['data']
                    valid_w = w[np.isfinite(w) & (w > -1e29)]
                    valid_b = b[np.isfinite(b) & (b > -1e29)]
                    if len(valid_w) > 0 and len(valid_b) > 0:
                        print(f"  Level {lev}: W[min={valid_w.min():.4f}, max={valid_w.max():.4f}, mean={valid_w.mean():.4f}]  B[min={valid_b.min():.4f}, max={valid_b.max():.4f}, mean={valid_b.mean():.4f}]")
                        if fname == 'PRESSURE':
                            print(f"    Ratio B/W: min={valid_b.min()/max(valid_w.min(),1e-10):.4f}, max={valid_b.max()/max(valid_w.max(),1e-10):.4f}")
        
        # Show level ranges
        if w_levels and b_levels:
            if fname == 'PRESSURE':
                # Show pressure values at a few levels
                print(f"\n  PRESSURE comparison at surface (200100.0 or max level):")
                w_surf = [r for r in w_recs if r['xlvl'] == 200100.0]
                b_surf = [r for r in b_recs if r['xlvl'] == 200100.0]
                if w_surf and b_surf:
                    wv = w_surf[0]['data'][w_surf[0]['data'] > -1e29]
                    bv = b_surf[0]['data'][b_surf[0]['data'] > -1e29]
                    print(f"    Working: min={wv.min():.2f}, max={wv.max():.2f}, mean={wv.mean():.2f}")
                    print(f"    Broken:  min={bv.min():.2f}, max={bv.max():.2f}, mean={bv.mean():.2f}")
