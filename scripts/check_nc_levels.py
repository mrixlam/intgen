#!/usr/bin/env python3
"""Check number of vertical levels in IFS NetCDF files."""

import netCDF4 as nc
import sys
from pathlib import Path
import glob

def check_netcdf_levels(filepath):
    """Check dimensions in a NetCDF file."""
    try:
        with nc.Dataset(filepath, 'r') as ds:
            print(f"\nFile: {Path(filepath).name}")
            print(f"  Dimensions:")
            for dim_name, dim in ds.dimensions.items():
                print(f"    {dim_name}: {len(dim)}")
            
            if 'level' in ds.dimensions:
                level_count = len(ds.dimensions['level'])
                print(f"\n  ✓ Found {level_count} vertical levels")
                
                # Show first and last few level values
                if 'level' in ds.variables:
                    levels = ds.variables['level'][:]
                    print(f"  First 5 levels: {levels[:5]}")
                    print(f"  Last 5 levels:  {levels[-5:]}")
                
                return level_count
            else:
                print(f"  ⚠️  No 'level' dimension found")
                return None
    except Exception as e:
        print(f"  ❌ Error reading file: {e}")
        return None

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python check_nc_levels.py <directory_or_file>")
        print("\nSearching for IFS NetCDF files in common locations...")
        
        search_paths = [
            '/Users/mrislam/mpas/intgen/testdata/ec.oper.an.ml',
            '/Users/mrislam/mpas/data',
            './testdata'
        ]
        
        found_files = []
        for search_path in search_paths:
            pattern = f"{search_path}/**/*.nc"
            files = glob.glob(pattern, recursive=True)
            found_files.extend(files)
        
        if not found_files:
            print("No NetCDF files found. Please specify a path.")
            sys.exit(1)
        
        print(f"\nFound {len(found_files)} NetCDF files\n")
        found_files = found_files[:5]  # Limit to first 5
        
    else:
        path = Path(sys.argv[1])
        if path.is_dir():
            found_files = list(path.glob('**/*.nc'))
            print(f"Found {len(found_files)} NetCDF files in {path}\n")
            found_files = found_files[:5]
        elif path.is_file():
            found_files = [str(path)]
        else:
            print(f"Path not found: {path}")
            sys.exit(1)
    
    print("=" * 80)
    level_counts = {}
    for filepath in found_files:
        count = check_netcdf_levels(str(filepath))
        if count:
            level_counts[count] = level_counts.get(count, 0) + 1
    
    print("\n" + "=" * 80)
    print("SUMMARY:")
    for count, num_files in sorted(level_counts.items()):
        print(f"  {num_files} file(s) with {count} levels")
    
    if level_counts:
        max_levels = max(level_counts.keys())
        if max_levels == 137:
            print("\n✓ Found files with 137 ECMWF L137 levels")
        elif max_levels < 137:
            print(f"\n⚠️  WARNING: Maximum levels found is {max_levels}, expected 137 for ECMWF L137")
            print(f"    This explains why intermediate file only has {max_levels} levels!")
