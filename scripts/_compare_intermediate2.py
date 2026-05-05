#!/usr/bin/env python3
"""Compare intermediate files between working (ERA5toINT) and broken (intgen) runs."""
import struct
import numpy as np

def read_intermediate_file(filepath):
    """Read all records from a WPS intermediate file (Fortran sequential binary)."""
    records = []
    try:
        with open(filepath, 'rb') as f:
            while True:
                try:
                    # Read IFV record
                    rec_len_bytes = f.read(4)
                    if len(rec_len_bytes) < 4:
                        break
                    rec_len = struct.unpack('>i', rec_len_bytes)[0]
                    ifv = struct.unpack('>i', f.read(4))[0]
                    f.read(4)  # end marker
                    
                    # Read metadata record
                    rec_len = struct.unpack('>i', f.read(4))[0]
                    hdate = f.read(24).decode('latin-1').strip()
                    xfcst = struct.unpack('>f', f.read(4))[0]
                    map_source = f.read(32).decode('latin-1').strip()
                    field = f.read(9).decode('latin-1').strip()
                    units = f.read(25).decode('latin-1').strip()
                    desc = f.read(46).decode('latin-1').strip()
                    xlvl = struct.unpack('>f', f.read(4))[0]
                    nx = struct.unpack('>i', f.read(4))[0]
                    ny = struct.unpack('>i', f.read(4))[0]
                    iproj = struct.unpack('>i', f.read(4))[0]
                    f.read(4)  # end marker
                    
                    # Read projection record (variable length based on iproj)
                    rec_len = struct.unpack('>i', f.read(4))[0]
                    proj_data = f.read(rec_len)
                    f.read(4)  # end marker
                    
                    # Read data record
                    rec_len = struct.unpack('>i', f.read(4))[0]
                    nfloats = rec_len // 4
                    data = np.array(struct.unpack(f'>{nfloats}f', f.read(rec_len)))
                    f.read(4)  # end marker
                    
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
                except (struct.error, Exception) as e:
                    # Try to read past bad record
                    break
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
    return records

# Read both files 
import os
working_file = '/Users/mrislam/mpas/working/ERA5:2024-09-17_00'
broken_file = '/Users/mrislam/mpas/broken/IFS:2024-09-17_00'

print(f"Working file exists: {os.path.exists(working_file)}, size: {os.path.getsize(working_file) if os.path.exists(working_file) else 'N/A'}")
print(f"Broken file exists: {os.path.exists(broken_file)}, size: {os.path.getsize(broken_file) if os.path.exists(broken_file) else 'N/A'}")

print("\nReading working file (ERA5toINT)...")
working_records = read_intermediate_file(working_file)
print(f"  Found {len(working_records)} records")

print("Reading broken file (intgen)...")
broken_records = read_intermediate_file(broken_file)
print(f"  Found {len(broken_records)} records")

# Compare fields
working_field_names = sorted(set(r['field'] for r in working_records))
broken_field_names = sorted(set(r['field'] for r in broken_records))
print(f"\nWorking field names: {working_field_names}")
print(f"Broken field names:  {broken_field_names}")

# Count records by field
print("\nRecord counts by field:")
for fname in sorted(set(working_field_names) | set(broken_field_names)):
    w_count = len([r for r in working_records if r['field'] == fname])
    b_count = len([r for r in broken_records if r['field'] == fname])
    print(f"  {fname:12s}: Working={w_count:4d}, Broken={b_count:4d}")

# Detailed comparison for key fields
for fname in ['PRESSURE', 'GHT', 'TT', 'SPECHUMD', 'PSFC']:
    w_recs = sorted([r for r in working_records if r['field'] == fname], key=lambda r: r['xlvl'])
    b_recs = sorted([r for r in broken_records if r['field'] == fname], key=lambda r: r['xlvl'])
    
    if not w_recs and not b_recs:
        continue
    
    print(f"\n=== {fname} ===")
    
    if w_recs:
        w_levels = [r['xlvl'] for r in w_recs]
        print(f"  Working: {len(w_recs)} records")
        print(f"    First 5 levels: {w_levels[:5]}")
        print(f"    Last 5 levels:  {w_levels[-5:]}")
        # Stats at first, middle, last
        for idx in [0, len(w_recs)//2, -1]:
            r = w_recs[idx]
            d = r['data']
            valid = d[(d > -1e29) & np.isfinite(d)]
            if len(valid) > 0:
                print(f"    Level {r['xlvl']:12.1f}: min={valid.min():15.4f}, max={valid.max():15.4f}, mean={valid.mean():15.4f}")
    
    if b_recs:
        b_levels = [r['xlvl'] for r in b_recs]
        print(f"  Broken:  {len(b_recs)} records")
        print(f"    First 5 levels: {b_levels[:5]}")
        print(f"    Last 5 levels:  {b_levels[-5:]}")
        for idx in [0, len(b_recs)//2, -1]:
            r = b_recs[idx]
            d = r['data']
            valid = d[(d > -1e29) & np.isfinite(d)]
            if len(valid) > 0:
                print(f"    Level {r['xlvl']:12.1f}: min={valid.min():15.4f}, max={valid.max():15.4f}, mean={valid.mean():15.4f}")
    
    # Compare values at matching levels
    if w_recs and b_recs:
        w_level_map = {r['xlvl']: r for r in w_recs}
        b_level_map = {r['xlvl']: r for r in b_recs}
        common = sorted(set(w_level_map.keys()) & set(b_level_map.keys()))
        if common:
            print(f"  Common levels: {len(common)}")
            for lev in [common[0], common[len(common)//2], common[-1]]:
                wd = w_level_map[lev]['data']
                bd = b_level_map[lev]['data']
                wv = wd[(wd > -1e29) & np.isfinite(wd)]
                bv = bd[(bd > -1e29) & np.isfinite(bd)]
                if len(wv) > 0 and len(bv) > 0:
                    print(f"    Level {lev:12.1f}: W_mean={wv.mean():12.4f}, B_mean={bv.mean():12.4f}, ratio={bv.mean()/wv.mean() if wv.mean() != 0 else float('inf'):.4f}")
