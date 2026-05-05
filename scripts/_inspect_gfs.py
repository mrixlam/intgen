#!/usr/bin/env python3
"""Quick script to inspect GFS GRIB2 file structure."""
import pygrib

gfs_file = '/Users/mrislam/intgenData/input/gfs/gfs.0p25.2024091700.f000.grib2'
g = pygrib.open(gfs_file)

# Grid info from first isobaric T message
m = g.select(shortName='t', typeOfLevel='isobaricInhPa')[0]
lats, lons = m.latlons()
print(f'Grid shape: {lats.shape}')
print(f'Lat: {lats[:,0].min():.2f} to {lats[:,0].max():.2f}')
print(f'Lon: {lons[0,:].min():.2f} to {lons[0,:].max():.2f}')
print(f'dlat: {lats[1,0]-lats[0,0]:.4f}, dlon: {lons[0,1]-lons[0,0]:.4f}')
print(f'dataDate: {m.dataDate}, dataTime: {m.dataTime}')
print(f'validDate: {m.validDate}')

# Pressure levels for key vars
for sn in ['t', 'gh', 'r', 'q', 'u', 'v']:
    try:
        lvls = sorted(set(mm.level for mm in g.select(shortName=sn, typeOfLevel='isobaricInhPa')))
        print(f'{sn:4s} isobaricInhPa ({len(lvls)} levels): {lvls}')
    except Exception as e:
        print(f'{sn:4s} isobaricInhPa: ERROR - {e}')

# Soil layers
print('\n--- Soil layers ---')
for sn in ['soilw', 'st']:
    try:
        for mm in g.select(shortName=sn, typeOfLevel='depthBelowLandLayer'):
            sv1 = mm.scaledValueOfFirstFixedSurface
            sf1 = mm.scaleFactorOfFirstFixedSurface
            sv2 = mm.scaledValueOfSecondFixedSurface
            sf2 = mm.scaleFactorOfSecondFixedSurface
            d1 = sv1 / 10**sf1
            d2 = sv2 / 10**sf2
            print(f'  {sn:6s} depth={d1:.2f}-{d2:.2f}m')
    except Exception as e:
        print(f'  {sn}: {e}')

# Key surface fields
print('\n--- Surface fields ---')
for sn, tol in [('sp','surface'), ('prmsl','meanSea'), ('orog','surface'),
                ('t','surface'), ('lsm','surface'), ('ci','surface'),
                ('sde','surface'), ('sdwe','surface'),
                ('2t','heightAboveGround'), ('2d','heightAboveGround'),
                ('2r','heightAboveGround'), ('10u','heightAboveGround'),
                ('10v','heightAboveGround')]:
    try:
        ms = g.select(shortName=sn, typeOfLevel=tol)
        mm = ms[0]
        print(f'  {sn:6s} {tol:24s} units={mm.units:12s} name={mm.name[:50]}')
    except Exception as e:
        print(f'  {sn:6s} {tol:24s} NOT FOUND')

g.close()
