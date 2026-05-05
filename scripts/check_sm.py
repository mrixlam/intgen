#!/usr/bin/env python3
import netCDF4 as nc
import numpy as np

files = [
    ('SM000007 (0-7cm)', 'swvl1', 'testdata/ec.oper.an.sfc/20240917/00z/ec.oper.an.sfc.39.128.swvl1.regn1280sc.20240917T00.nc'),
    ('SM007028 (7-28cm)', 'swvl2', 'testdata/ec.oper.an.sfc/20240917/00z/ec.oper.an.sfc.40.128.swvl2.regn1280sc.20240917T00.nc'),
    ('SM028100 (28-100cm)', 'swvl3', 'testdata/ec.oper.an.sfc/20240917/00z/ec.oper.an.sfc.41.128.swvl3.regn1280sc.20240917T00.nc'),
    ('SM100289 (100-289cm)', 'swvl4', 'testdata/ec.oper.an.sfc/20240917/00z/ec.oper.an.sfc.42.128.swvl4.regn1280sc.20240917T00.nc'),
]

for name, varname, file in files:
    try:
        ds = nc.Dataset(file)
        var = ds.variables[varname][0,:,:]
        print(f'\n{name}:')
        print(f'  Min: {np.min(var):.6e} m³/m³')
        print(f'  Max: {np.max(var):.6e} m³/m³')
        print(f'  Mean: {np.mean(var):.6e} m³/m³')
        print(f'  Std: {np.std(var):.6e} m³/m³')  
        print(f'  Values <= 0: {np.sum(var <= 0)} ({100*np.sum(var <= 0)/var.size:.2f}%)')
        print(f'  Values < 0: {np.sum(var < 0)}')
        print(f'  Values == 0: {np.sum(var == 0)}')
        
        # Show a few actual negative values if any
        if np.sum(var < 0) > 0:
            neg_vals = var[var < 0]
            print(f'  Sample negative values: {neg_vals[:5]}')
        
        ds.close()
    except Exception as e:
        print(f'\nError reading {name}: {e}')
