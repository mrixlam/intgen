#!/usr/bin/env python3
"""
Plot differences between an ERA5 NetCDF and an intermediate WPS binary file.

Usage (examples):

    # Match automatically and plot a field
    python scripts/plot_diff.py --nc /path/to/era5.nc --int output/ERA5:2025-01-01_00 --field VV --outdir ./output/diffs

    # Force a specific intermediate level
    python scripts/plot_diff.py --nc /path/to/era5.nc --int output/ERA5:2025-01-01_00 --field SST --level 200100 --outdir ./output/diffs

    # Show which NetCDF variable would be matched (no plot)
    python scripts/plot_diff.py --nc /path/to/era5.nc --int output/ERA5:2025-01-01_00 --field SST --show-match

The script finds the requested field/level in the intermediate file and
attempts to find the corresponding variable in the NetCDF file. You can
provide `--ncvar` explicitly when automatic name mapping fails.

Notes:
- Assumes both datasets are on the same grid (same ny,nx and extent). If
    they differ, the script can attempt automatic regridding (SciPy) unless
    `--no-regrid` is supplied.
- Masks sentinel values > 1e10 by default.
"""

import argparse
import os
import struct
import numpy as np
import matplotlib.pyplot as plt
from typing import Any, List
from intgen.visualization.process_int import IntermediateProcessor
from intgen.visualization import convert_to_float
try:
    import cartopy.crs as ccrs
except Exception:
    ccrs = None
from netCDF4 import Dataset

ENDIAN = '>'
SENTINEL_THRESHOLD = 1e10


# use shared parse_proj from intgen.visualization.base


from intgen.utils import VarNameMatcher
from intgen.core.regrid import SciPyRegridder


def load_intermediate_field(int_path, target_field, target_level=None, prefer_group=None):
    proc = IntermediateProcessor()
    matches = []
    for arr, primary in proc.iterate_fields(int_path, mask_sentinel=True):
        field = primary.get('field')
        lvl = primary.get('xlvl')
        if field != target_field:
            continue

        if target_level is not None:
            try:
                if lvl is not None and abs(float(lvl) - float(target_level)) < 1e-6:
                    return arr, primary
            except Exception:
                continue

        matches.append((arr, primary))

    if not matches:
        return None, None

    # choose according to prefer_group or legacy surface preference
    if prefer_group == 'surface':
        for arr, prim in matches:
            try:
                if float(prim.get('xlvl', 0)) >= 200000:
                    return arr, prim
            except Exception:
                pass
        for arr, prim in matches:
            try:
                if int(float(prim.get('xlvl', 0))) in (2, 10):
                    return arr, prim
            except Exception:
                pass
        return matches[0]

    if prefer_group == 'modlevel':
        for arr, prim in matches:
            try:
                lvlv = float(prim.get('xlvl', 0))
                if 0 < lvlv < 200000:
                    return arr, prim
            except Exception:
                pass
        for arr, prim in matches:
            try:
                if int(float(prim.get('xlvl', 0))) in (2, 10):
                    return arr, prim
            except Exception:
                pass
        return matches[0]

    # default: prefer surface
    for arr, prim in matches:
        try:
            if float(prim.get('xlvl', 0)) >= 200000:
                return arr, prim
        except Exception:
            pass
    for arr, prim in matches:
        try:
            if int(float(prim.get('xlvl', 0))) in (2, 10):
                return arr, prim
        except Exception:
            pass
    return matches[0]


def list_intermediate_levels(int_path, target_field):
    """
    Return a sorted list of unique xlvl values found in the intermediate
    file for the given field name.
    """
    levels = []
    proc = IntermediateProcessor()
    try:
        for arr, primary in proc.iterate_fields(int_path, mask_sentinel=True):
            if primary.get('field') == target_field:
                try:
                    lv = convert_to_float(primary.get('xlvl'))
                    levels.append(lv)
                except Exception:
                    pass
    except Exception:
        return []
    # unique sorted
    uniq = sorted(set(levels))
    return uniq


def get_netcdf_level_coords(nc_path, ncvar):
    """Return (level_axis, coords) for the given NetCDF variable if present.

    coords is a 1-D array of level coordinate values when available,
    otherwise a 1-based integer index array is returned. If no level
    axis is detected, returns (None, None).
    """
    try:
        nc = Dataset(nc_path)
    except Exception:
        return None, None
    try:
        if ncvar not in nc.variables:
            nc.close()
            return None, None
        var = nc.variables[ncvar]
        dims = tuple(var.dimensions)
        shape = tuple(var.shape)
        level_axis = None
        level_names = ('level', 'model_level_number', 'ml', 'lev', 'plev', 'level_number')
        for i, d in enumerate(dims):
            if d.lower() in level_names:
                level_axis = i
                break
        if level_axis is None:
            for i, s in enumerate(shape):
                if s is not None and 1 < s < 200:
                    level_axis = i
                    break
        if level_axis is None:
            nc.close()
            return None, None
        # try to fetch coordinate values
        dim_name = dims[level_axis]
        if dim_name in nc.variables:
            coords = np.array(nc.variables[dim_name][:])
            nc.close()
            return level_axis, coords
        # fallback to integer indices
        nlev = int(shape[level_axis])
        coords = np.arange(1, nlev + 1)
        nc.close()
        return level_axis, coords
    except Exception:
        try:
            nc.close()
        except Exception:
            pass
        return None, None


def load_nc_variable(nc_path, ncvar, level=None):
    nc = Dataset(nc_path)
    if ncvar not in nc.variables:
        nc.close()
        raise KeyError(f"NetCDF variable {ncvar} not found")
    var = nc.variables[ncvar]
    dims = var.dimensions
    try:
        var_shape = tuple(var.shape)
    except Exception:
        var_shape = None

    # Read full variable and then select time/level slices as appropriate.
    raw = np.array(var[:])
    # Attempt to extract 1-D coordinate arrays for latitude and longitude
    coord_lats = None
    coord_lons = None
    try:
        # Look for common coordinate names among the variable's dimensions
        for d in dims:
            dn = d.lower()
            if dn in ('latitude', 'lat') and d in nc.variables:
                try:
                    coord_lats = np.array(nc.variables[d][:])
                except Exception:
                    coord_lats = None
            if dn in ('longitude', 'lon') and d in nc.variables:
                try:
                    coord_lons = np.array(nc.variables[d][:])
                except Exception:
                    coord_lons = None
        # Fallback: try direct variable names
        if coord_lats is None:
            for cand in ('latitude', 'lat'):
                if cand in nc.variables:
                    try:
                        coord_lats = np.array(nc.variables[cand][:])
                        break
                    except Exception:
                        coord_lats = None
        if coord_lons is None:
            for cand in ('longitude', 'lon'):
                if cand in nc.variables:
                    try:
                        coord_lons = np.array(nc.variables[cand][:])
                        break
                    except Exception:
                        coord_lons = None
    except Exception:
        coord_lats = None
        coord_lons = None

    # If ndim == 4 assume (time, level, lat, lon) or similar; pick
    # the first time index and select the requested level when provided.
    if raw.ndim == 4:
        dims = var.dimensions
        # find time and level axis indices
        time_axis = None
        level_axis = None
        level_names = ('level', 'model_level_number', 'ml', 'lev', 'plev', 'level_number')
        for i, d in enumerate(dims):
            dn = d.lower()
            if dn == 'time' or dn.startswith('time'):
                time_axis = i
            if dn in level_names:
                level_axis = i

        # take first time if present
        if time_axis is not None:
            # select first time slice
            slicer: List[Any] = [slice(None)] * raw.ndim
            slicer[time_axis] = 0
            raw = raw[tuple(slicer)]
        else:
            # no time axis; try simply selecting first index along axis 0
            raw = raw[0, ...]

        # now raw should be 3-D (level, lat, lon) or similar
        if level_axis is None:
            # Try common convention: assume axis 0 is level now
            level_axis = 0

        # Determine level index from provided `level` argument when possible
        level_idx = None
        if level is not None:
            # If the dataset has a coordinate variable for the level axis, try to match against it
            try:
                lvl_dim_name = dims[level_axis]
                if lvl_dim_name in nc.variables:
                    coords = np.array(nc.variables[lvl_dim_name][:])
                    # find exact or nearest match
                    diffs = np.abs(coords - float(level))
                    level_idx = int(np.argmin(diffs))
                else:
                    # if level looks like a small integer, interpret as 1-based index
                    if float(level) < 200000:
                        level_idx = int(max(0, int(float(level)) - 1))
            except Exception:
                level_idx = None

        if level_idx is None:
            # default to first level
            level_idx = 0

        # select the requested level axis in the 3-D array; find axis index in raw
        # Map original level_axis to axis in raw after time slicing
        # If time_axis was 0, and original level_axis was 1, after taking time slice
        # the level axis becomes 0. Compute adjustment:
        if time_axis is not None and level_axis > time_axis:
            raw_level_axis = level_axis - 1
        else:
            raw_level_axis = level_axis

        # select level
        slicer: List[Any] = [slice(None)] * raw.ndim
        slicer[raw_level_axis] = level_idx
        arr = raw[tuple(slicer)]
        nc.close()
        meta = {'dimensions': dims, 'var_shape': var_shape, 'lats': coord_lats, 'lons': coord_lons}
        return np.array(arr), meta

    if raw.ndim == 3:
        # could be (time, lat, lon) or (level, lat, lon)
        dims = var.dimensions
        if 'time' in [d.lower() for d in dims]:
            # take first time slice
            arr = raw[0, ...]
        else:
            arr = raw
        nc.close()
        meta = {'dimensions': dims, 'var_shape': var_shape, 'lats': coord_lats, 'lons': coord_lons}
        return np.array(arr), meta

    if raw.ndim == 2:
        nc.close()
        meta = {'dimensions': dims, 'var_shape': var_shape, 'lats': coord_lats, 'lons': coord_lons}
        return np.array(raw), meta

    # fallback: squeeze any singleton dimensions
    arr = np.squeeze(raw)
    nc.close()
    meta = {'dimensions': dims, 'var_shape': var_shape, 'lats': coord_lats, 'lons': coord_lons}
    return np.array(arr), meta


def plot_diff(arr_int, arr_nc, header, outdir, fname, nc_meta=None):
    os.makedirs(outdir, exist_ok=True)
    # ensure same shape
    if arr_int.shape != arr_nc.shape:
        msg = f"Shape mismatch: intermediate {arr_int.shape} vs nc {arr_nc.shape}"
        if nc_meta:
            try:
                dims = nc_meta.get('dimensions')
                var_shape = nc_meta.get('var_shape')
                msg = msg + f"\nNetCDF variable dimensions: {dims}\nNetCDF variable full shape: {var_shape}"
            except Exception:
                pass
        raise ValueError(msg)
    diff = arr_int - arr_nc
    # mask sentinels
    if SENTINEL_THRESHOLD is not None:
        diff = diff.copy()
        diff[np.abs(arr_int) > SENTINEL_THRESHOLD] = np.nan
        diff[np.abs(arr_nc) > SENTINEL_THRESHOLD] = np.nan

    # Summary statistics for intermediate, NetCDF, and difference
    def summarize(name, data, sentinel_thresh=SENTINEL_THRESHOLD):
        # mask sentinel and NaNs
        if sentinel_thresh is not None:
            mask = np.isfinite(data) & (np.abs(data) <= sentinel_thresh)
        else:
            mask = np.isfinite(data)
        vals = data[mask]
        total = data.size
        valid = vals.size
        if valid:
            return {
                'total': int(total),
                'count': int(valid),
                'min': float(np.nanmin(vals)),
                'max': float(np.nanmax(vals)),
                'mean': float(np.nanmean(vals)),
                'median': float(np.nanmedian(vals)),
                'std': float(np.nanstd(vals)),
            }
        else:
            return {'total': int(total), 'count': 0, 'min': None, 'max': None, 'mean': None, 'median': None, 'std': None}

    stats_int = summarize('intermediate', arr_int)
    stats_nc = summarize('netcdf', arr_nc)
    stats_diff = summarize('diff', diff)

    print('Data summary:')
    def print_stats(label, s):
        print(f"  {label}: count={s['count']}/{s['total']}", end='')
        if s['count']:
            print(f" min={s['min']:.6g} max={s['max']:.6g} mean={s['mean']:.6g} median={s['median']:.6g} std={s['std']:.6g}")
        else:
            print(' (no valid values)')

    print_stats('intermediate', stats_int)
    print_stats('netcdf', stats_nc)
    print_stats('diff', stats_diff)

    plt.figure(figsize=(10, 6))
    extent = None
    if 'startlat' in header and 'delta_latitude' in header and 'startlon' in header and 'delta_longitude' in header:
        nx = header.get('nx') or diff.shape[1]
        ny = header.get('ny') or diff.shape[0]
        startloc = header.get('startloc')
        if startloc and startloc.upper().startswith('SW'):
            lon0 = float(header['startlon'])
            lon1 = float(header['startlon']) + float(header['delta_longitude']) * float(nx)
            lat0 = float(header['startlat'])
            lat1 = float(header['startlat']) + float(header['delta_latitude']) * float(ny)
        else:
            lon0 = float(header['startlon']) - 0.5 * float(header['delta_longitude'])
            lon1 = float(header['startlon']) + (float(nx) - 0.5) * float(header['delta_longitude'])
            lat0 = float(header['startlat']) - 0.5 * float(header['delta_latitude'])
            lat1 = float(header['startlat']) + (float(ny) - 0.5) * float(header['delta_latitude'])
        # Ensure extent follows (xmin, xmax, ymin, ymax) where ymin < ymax.
        lat_min, lat_max = (lat0, lat1) if lat0 <= lat1 else (lat1, lat0)
        extent = (lon0, lon1, lat_min, lat_max)

    # Determine correct origin for imshow. If the header's delta_latitude is
    # negative then array row 0 corresponds to a northern latitude, so
    # use 'upper' to place row 0 at the top of the image. Otherwise use
    # 'lower' so row 0 is at the bottom.
    origin = 'lower'
    try:
        dlat = convert_to_float(header.get('delta_latitude'))
        if dlat is not None and dlat < 0:
            origin = 'upper'
    except Exception:
        pass

    # If cartopy is available use a PlateCarree projection and pcolormesh
    if extent is not None and ccrs is not None:
        lon0, lon1, lat_min, lat_max = extent
        nticks = 12
        nx = header.get('nx') or diff.shape[1]
        ny = header.get('ny') or diff.shape[0]
        startloc = header.get('startloc')
        dlon = convert_to_float(header.get('delta_longitude'))
        dlat = convert_to_float(header.get('delta_latitude'))
        slon = convert_to_float(header.get('startlon'))
        slat = convert_to_float(header.get('startlat'))

        if dlon is None or dlat is None or slon is None or slat is None:
            raise ValueError('Missing projection parameters in header')

        # compute cell-edge arrays
        if startloc and startloc.upper().startswith('SW'):
            lon_edges = slon + dlon * np.arange(0, int(nx) + 1)
            lat_edges = slat + dlat * np.arange(0, int(ny) + 1)
        else:
            lon_edges = (slon - 0.5 * dlon) + dlon * np.arange(0, int(nx) + 1)
            lat_edges = (slat - 0.5 * dlat) + dlat * np.arange(0, int(ny) + 1)

        # Convert longitude centres to -180..180 and reorder columns so
        # longitudes are monotonically increasing (required by pcolormesh).
        lon_centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])
        lon_centers_mod = ((lon_centers + 180.0) % 360.0) - 180.0
        order = np.argsort(lon_centers_mod)
        lon_centers_sorted = lon_centers_mod[order]
        # rebuild edges from sorted centres (uniform dlon assumed)
        lon_edges_sorted = np.concatenate([lon_centers_sorted - 0.5 * dlon, [lon_centers_sorted[-1] + 0.5 * dlon]])

        # Ensure lat edges are increasing; if not, flip data vertically
        if lat_edges[0] > lat_edges[-1]:
            lat_edges_sorted = lat_edges[::-1]
            diff_reoriented = diff[::-1, :]
        else:
            lat_edges_sorted = lat_edges
            diff_reoriented = diff

        # Reorder columns of data to match sorted longitudes
        diff_reoriented = diff_reoriented[:, order]

        fig, ax = plt.subplots(figsize=(10, 6), subplot_kw={'projection': ccrs.PlateCarree()})
        mesh = ax.pcolormesh(lon_edges_sorted, lat_edges_sorted, diff_reoriented, cmap='RdBu_r', vmin=-np.nanmax(np.abs(diff)), vmax=np.nanmax(np.abs(diff)), shading='auto', transform=ccrs.PlateCarree())
        ax.set_title(fname)
        # Call cartopy-specific methods only when available on the Axes
        coast_fn = getattr(ax, 'coastlines', None)
        if callable(coast_fn):
            try:
                coast_fn(resolution='110m')
            except TypeError:
                try:
                    coast_fn()
                except Exception:
                    pass
            except Exception:
                pass

        set_ext = getattr(ax, 'set_extent', None)
        if callable(set_ext):
            try:
                # Build extent values and guard against degenerate (identical)
                # min/max values which cause cartopy to warn and expand
                # the limits automatically. Expand by a small epsilon when
                # the range is effectively zero.
                xmin = float(lon_edges_sorted[0])
                xmax = float(lon_edges_sorted[-1])
                ymin = float(lat_edges_sorted[0])
                ymax = float(lat_edges_sorted[-1])
                # Compute a reasonable expansion epsilon. Prefer grid spacing
                # when available; otherwise fall back to a small but realistic
                # geographic epsilon (0.01 degrees) to avoid singular transforms.
                try:
                    grid_eps_lon = float(abs(dlon)) if (dlon is not None and not np.isnan(dlon) and abs(dlon) > 0) else 0.01
                except Exception:
                    grid_eps_lon = 0.01
                try:
                    grid_eps_lat = float(abs(dlat)) if (dlat is not None and not np.isnan(dlat) and abs(dlat) > 0) else 0.01
                except Exception:
                    grid_eps_lat = 0.01

                # If the computed range is effectively zero, expand by a
                # fraction of the grid spacing (or the fallback 0.01deg).
                lon_range = abs(xmax - xmin)
                lat_range = abs(ymax - ymin)
                if lon_range < 1e-9:
                    expand = max(grid_eps_lon * 0.5, 0.005)
                    xmin -= expand
                    xmax += expand
                if lat_range < 1e-9:
                    expand = max(grid_eps_lat * 0.5, 0.005)
                    ymin -= expand
                    ymax += expand

                extent_vals = [xmin, xmax, ymin, ymax]

                # Prefer to pass a CRS when cartopy is installed; fallback
                # to calling without `crs=` if the Axes implementation
                # doesn't accept that keyword.
                if ccrs is not None:
                    try:
                        set_ext(extent_vals, crs=ccrs.PlateCarree())
                    except TypeError:
                        set_ext(extent_vals)
                else:
                    set_ext(extent_vals)
            except Exception:
                pass

        xticks = list(np.linspace(lon_edges_sorted[0], lon_edges_sorted[-1], nticks))
        yticks = list(np.linspace(lat_edges_sorted[0], lat_edges_sorted[-1], nticks))
        def fmt_val(v):
            if abs(v - round(v)) < 1e-6:
                return f"{int(round(v))}°"
            return f"{v:.1f}°"
        xticks_display_vals = [((x % 360) + 360) % 360 for x in xticks]
        xticks_display_vals = [v if v <= 180 else v - 360 for v in xticks_display_vals]
        xtick_labels = [fmt_val(xd) for xd in xticks_display_vals]
        try:
            ax.set_xticks(xticks, crs=ccrs.PlateCarree())
        except Exception:
            ax.set_xticks(xticks)
        ax.set_xticklabels(xtick_labels)
        ax.set_yticks(yticks)
        ax.set_yticklabels([fmt_val(y) for y in yticks])
        cbar = fig.colorbar(mesh, orientation='horizontal', fraction=0.046, pad=0.06, ax=ax)
        cbar.set_label(header.get('units', ''))
        try:
            fig.tight_layout(rect=(0, 0, 1, 0.92))
        except Exception:
            try:
                fig = plt.gcf()
                fig.tight_layout(rect=(0, 0, 1, 0.92))
            except Exception:
                try:
                    plt.tight_layout()
                except Exception:
                    pass
        try:
            fig.subplots_adjust(top=0.92)
        except Exception:
            pass
        outpath = os.path.join(outdir, fname.replace(' ', '_') + '_diff.png')
        plt.savefig(outpath, dpi=150)
        plt.close()
        print('Wrote', outpath)
        return
    # fallback: imshow
    im = plt.imshow(diff, origin=origin, cmap='RdBu_r', vmin=-np.nanmax(np.abs(diff)), vmax=np.nanmax(np.abs(diff)), extent=extent)
    plt.title(fname)
    # horizontal colorbar
    cbar = plt.colorbar(im, orientation='horizontal', fraction=0.046, pad=0.06)
    cbar.set_label(header.get('units', ''))
    # ticks/grid if extent
    if extent is not None:
        lon0, lon1, lat_min, lat_max = extent
        nticks = 6
        xticks = list(np.linspace(lon0, lon1, nticks))
        yticks = list(np.linspace(lat_min, lat_max, nticks))
        def fmt_val(v):
            if abs(v - round(v)) < 1e-6:
                return f"{int(round(v))}°"
            return f"{v:.1f}°"
        xticks_display_vals = [((x % 360) + 360) % 360 for x in xticks]
        xticks_display_vals = [v if v <= 180 else v - 360 for v in xticks_display_vals]
        xtick_labels = [fmt_val(xd) for xd in xticks_display_vals]
        plt.xticks(xticks, xtick_labels)
        plt.yticks(yticks, [fmt_val(y) for y in yticks])
        plt.grid(True, linestyle='--', color='gray', linewidth=0.5)

    outpath = os.path.join(outdir, fname.replace(' ', '_') + '_diff.png')
    try:
        fig = plt.gcf()
        fig.tight_layout(rect=(0, 0, 1, 0.92))
    except Exception:
        try:
            plt.tight_layout()
        except Exception:
            pass
    try:
        plt.subplots_adjust(top=0.92)
    except Exception:
        pass
    plt.savefig(outpath, dpi=150)
    plt.close()
    print('Wrote', outpath)


def main():
    p = argparse.ArgumentParser(description='Plot difference between NetCDF and intermediate binary')
    p.add_argument('--nc', required=True, help='ERA5 NetCDF file path')
    p.add_argument('--int', required=True, help='Intermediate binary file path')
    p.add_argument('--field', required=True, help='Field name in intermediate file (e.g., TT, UU, VV)')
    p.add_argument('--level', type=float, default=None, help='Level in intermediate header (xlvl) to match')
    p.add_argument('--ncvar', default=None, help='NetCDF variable name (optional)')
    p.add_argument('--show-match', action='store_true', help='Print the matched NetCDF variable and exit (no plot)')
    p.add_argument('--outdir', default='./output/diffs', help='Output directory')
    p.add_argument('--allow-regrid', action='store_true', help='(deprecated) kept for compatibility; regridding is now attempted by default')
    p.add_argument('--no-regrid', action='store_true', help='Do not attempt automatic regridding when shapes differ')
    args = p.parse_args()

    # Infer whether the provided NetCDF looks like a surface or model-level
    # file from its basename, and pass a preference to the intermediate
    # reader so we select a matching intermediate record.
    nc_basename = os.path.basename(args.nc)
    prefer_group = None
    if '.sfc.' in nc_basename or '.sfc' in nc_basename:
        prefer_group = 'surface'
    elif '.ml.' in nc_basename or '.ml' in nc_basename or '.modlevel.' in nc_basename:
        prefer_group = 'modlevel'
    elif '.pl.' in nc_basename or '.pl' in nc_basename:
        prefer_group = 'modlevel'

    arr_int, header = load_intermediate_field(args.int, args.field, args.level, prefer_group)
    if arr_int is None:
        print('Field not found in intermediate file')
        return

    nc = Dataset(args.nc)
    matcher = VarNameMatcher(nc)
    # Prefer using the xlvl from the intermediate header when available
    int_level_for_match = None
    try:
        int_level_for_match = header.get('xlvl') if header is not None else args.level
    except Exception:
        int_level_for_match = args.level
    ncvar = matcher.match(args.field, int_level_for_match, preferred=args.ncvar)
    if ncvar is None:
        nc.close()
        print('Could not find matching NetCDF variable; try --ncvar explicitly')
        return
    if args.show_match:
        nc.close()
        print(f"Matched NetCDF variable: {ncvar}")
        return

    # If this variable appears to be multi-level (4-D/level axis), print
    # the NetCDF level coordinates and the intermediate file's available
    # xlvl values up-front for diagnostics before any plotting/resampling.
    nc_level_axis, nc_level_coords = get_netcdf_level_coords(args.nc, ncvar)
    if nc_level_coords is not None and len(nc_level_coords) > 0:
        try:
            nlev = len(nc_level_coords)
            print(f'NetCDF variable {ncvar} exposes {nlev} vertical levels:')
            if nlev > 50:
                print('  ' + ', '.join([str(x) for x in nc_level_coords[:50]]) + ', ...')
            else:
                print('  ' + ', '.join([str(x) for x in nc_level_coords]))
        except Exception:
            pass

    int_levels = list_intermediate_levels(args.int, args.field)
    if int_levels:
        try:
            print(f'Intermediate file has {len(int_levels)} levels for field {args.field}:')
            if len(int_levels) > 50:
                print('  ' + ', '.join([str(x) for x in int_levels[:50]]) + ', ...')
            else:
                print('  ' + ', '.join([str(x) for x in int_levels]))
        except Exception:
            pass

    # Inspect the matched NetCDF variable to determine whether it has a
    # level axis. If it does and the user did not explicitly request a
    # single level via --level, iterate over all available levels and
    # produce one plot per level, matching each level to the
    # intermediate record using its `xlvl`.
    var = nc.variables.get(ncvar)
    var_dims = tuple(var.dimensions) if var is not None else ()
    var_shape = tuple(var.shape) if var is not None else ()

    # Helper to discover level axis and coordinate values
    def _discover_levels(nc_dataset, dims, shape):
        level_axis = None
        level_names = ('level', 'model_level_number', 'ml', 'lev', 'plev', 'level_number')
        for i, d in enumerate(dims):
            dn = d.lower()
            if dn in level_names:
                level_axis = i
                break
        if level_axis is None:
            # Heuristic: if var is 3-D (time/level/latlon) or 2-D (level,lat,lon)
            # and one axis length is small (< 200), treat it as level axis
            for i, s in enumerate(shape):
                if s is not None and 1 < s < 200:
                    # avoid mistaking lat/lon by looking at typical sizes
                    level_axis = i
                    break
        if level_axis is None:
            return None, None

        # Try to obtain coordinate values for the level axis
        try:
            dim_name = dims[level_axis]
            if dim_name in nc_dataset.variables:
                coords = np.array(nc_dataset.variables[dim_name][:])
                return level_axis, coords
        except Exception:
            pass

        # Fallback: return integer 1-based indices
        try:
            nlev = int(shape[level_axis])
            coords = np.arange(1, nlev + 1)
            return level_axis, coords
        except Exception:
            return level_axis, None

    level_axis, level_coords = _discover_levels(nc, var_dims, var_shape)

    # If we found multiple levels and the user didn't request a single
    # level, loop over all levels. Otherwise keep previous single-level
    # behavior.
    if level_axis is not None and (args.level is None) and (level_coords is not None and len(level_coords) > 1):
        print(f'NetCDF variable {ncvar} appears to have {len(level_coords)} levels; generating plots for each level')
        # iterate levels
        for lvl in level_coords:
            # For matching and intermediate lookup, prefer numeric xlvl
            level_val = float(lvl)
            # Load intermediate record for this specific level
            arr_int_lvl, header_lvl = load_intermediate_field(args.int, args.field, target_level=level_val, prefer_group=prefer_group)
            if arr_int_lvl is None:
                print(f'No intermediate record found for field {args.field} level {level_val}; skipping')
                continue

            # Re-run matcher for this particular level to allow level-aware
            # variable name heuristics to apply (rarely necessary but safe).
            ncvar_lvl = matcher.match(args.field, level_val, preferred=args.ncvar)
            if ncvar_lvl is None:
                print(f'No NetCDF variable match for level {level_val}; skipping')
                continue

            # Load the NetCDF slice for this level
            try:
                arr_nc_lvl, nc_meta = load_nc_variable(args.nc, ncvar_lvl, level=level_val)
            except Exception as e:
                print(f'Failed to load NetCDF variable {ncvar_lvl} for level {level_val}:', e)
                continue

            # Prepare filename using the intermediate header's xlvl when available
            hdate = header_lvl.get('hdate', '') if header_lvl else ''
            xlvl_val = header_lvl.get('xlvl', level_val) if header_lvl else level_val
            try:
                xlvl_i = int(xlvl_val)
            except Exception:
                xlvl_i = int(level_val) if level_val is not None else 0
            fname = f"{args.field}_{hdate}_lvl{xlvl_i}"

            # If shapes differ, attempt automatic regridding unless disabled
            if arr_int_lvl.shape != arr_nc_lvl.shape and not args.no_regrid:
                try:
                    src_lats = nc_meta.get('lats')
                    src_lons = nc_meta.get('lons')
                    if src_lats is None or src_lons is None:
                        print('Cannot regrid: source NetCDF does not expose 1-D lat/lon coordinates in metadata')
                    else:
                        nx = header_lvl.get('nx') or arr_int_lvl.shape[1]
                        ny = header_lvl.get('ny') or arr_int_lvl.shape[0]
                        dlon = float(header_lvl.get('delta_longitude'))
                        dlat = float(header_lvl.get('delta_latitude'))
                        slon = float(header_lvl.get('startlon'))
                        slat = float(header_lvl.get('startlat'))
                        startloc = header_lvl.get('startloc')
                        if startloc and startloc.upper().startswith('SW'):
                            tgt_lons = slon + dlon * (0.5 + np.arange(0, int(nx)))
                            tgt_lats = slat + dlat * (0.5 + np.arange(0, int(ny)))
                        else:
                            tgt_lons = (slon - 0.5 * dlon) + dlon * (0.5 + np.arange(0, int(nx)))
                            tgt_lats = (slat - 0.5 * dlat) + dlat * (0.5 + np.arange(0, int(ny)))

                        regridder = SciPyRegridder(src_lons, src_lats, method='linear')
                        print(f'Regridding NetCDF ({arr_nc_lvl.shape}) -> intermediate ({arr_int_lvl.shape}) using SciPy')
                        arr_nc_regridded = regridder.regrid(arr_nc_lvl, tgt_lons, tgt_lats)
                        if arr_nc_regridded.shape == arr_int_lvl.shape:
                            arr_nc_lvl = arr_nc_regridded
                            print('Regridding successful; continuing to plot diff')
                        else:
                            print(f'Regridding result shape {arr_nc_regridded.shape} did not match intermediate {arr_int_lvl.shape}')
                except Exception as e:
                    print('Regridding failed:', e)

            plot_diff(arr_int_lvl, arr_nc_lvl, header_lvl, args.outdir, fname, nc_meta=nc_meta)

        nc.close()
        return

    # Single-level fallback (existing behavior)
    nc.close()
    # Determine level to use for loading the NetCDF variable: prefer the
    # explicitly supplied `--level`, otherwise use the intermediate header's xlvl.
    level_for_loading = args.level
    try:
        if level_for_loading is None and header is not None:
            level_for_loading = header.get('xlvl')
    except Exception:
        level_for_loading = args.level

    arr_nc, nc_meta = load_nc_variable(args.nc, ncvar, level=level_for_loading)

    hdate = header.get('hdate', '') if header else ''
    xlvl_val = header.get('xlvl', 0) if header else 0
    try:
        xlvl_i = int(xlvl_val)
    except Exception:
        xlvl_i = 0
    fname = f"{args.field}_{hdate}_lvl{xlvl_i}"
    # If shapes differ, attempt to resample the NetCDF data onto the
    # intermediate grid using SciPy by default. Users can opt-out with
    # `--no-regrid`.
    if arr_int.shape != arr_nc.shape and not args.no_regrid:
        try:
            src_lats = nc_meta.get('lats')
            src_lons = nc_meta.get('lons')
            if src_lats is None or src_lons is None:
                print('Cannot regrid: source NetCDF does not expose 1-D lat/lon coordinates in metadata')
            else:
                # build target centers from intermediate header
                nx = header.get('nx') or arr_int.shape[1]
                ny = header.get('ny') or arr_int.shape[0]
                dlon = convert_to_float(header.get('delta_longitude'))
                dlat = convert_to_float(header.get('delta_latitude'))
                slon = convert_to_float(header.get('startlon'))
                slat = convert_to_float(header.get('startlat'))

                if dlon is None or dlat is None or slon is None or slat is None:
                    print('Cannot regrid: missing projection parameters in intermediate header')
                    raise RuntimeError('missing projection parameters')
                startloc = header.get('startloc')
                if startloc and startloc.upper().startswith('SW'):
                    tgt_lons = slon + dlon * (0.5 + np.arange(0, int(nx)))
                    tgt_lats = slat + dlat * (0.5 + np.arange(0, int(ny)))
                else:
                    tgt_lons = (slon - 0.5 * dlon) + dlon * (0.5 + np.arange(0, int(nx)))
                    tgt_lats = (slat - 0.5 * dlat) + dlat * (0.5 + np.arange(0, int(ny)))

                regridder = SciPyRegridder(src_lons, src_lats, method='linear')
                print(f'Regridding NetCDF ({arr_nc.shape}) -> intermediate ({arr_int.shape}) using SciPy')
                arr_nc_regridded = regridder.regrid(arr_nc, tgt_lons, tgt_lats)
                if arr_nc_regridded.shape == arr_int.shape:
                    arr_nc = arr_nc_regridded
                    print('Regridding successful; continuing to plot diff')
                else:
                    print(f'Regridding result shape {arr_nc_regridded.shape} did not match intermediate {arr_int.shape}')
        except Exception as e:
            print('Regridding failed:', e)

    plot_diff(arr_int, arr_nc, header, args.outdir, fname, nc_meta=nc_meta)

if __name__ == '__main__':
    main()
