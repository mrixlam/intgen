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
import math
import os
import struct
import numpy as np
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
from typing import Any, List

ENDIAN = '>'
SENTINEL_THRESHOLD = 1e10

from intgen.visualization.process_int import IntermediateProcessor, load_intermediate_field, NetCDFProcessor
from intgen.visualization import convert_to_float

from intgen.utils import VarNameMatcher
from intgen.core.regrid import SciPyRegridder
import matplotlib.ticker as mticker

from intgen.visualization import format_latitude, format_longitude, format_timestamp_yyyymmddThh


def _compute_extent(header, diff_shape):
    """Compute geographic extent (lon0, lon1, lat_min, lat_max) from header.

    Returns None when header lacks necessary projection info.
    """
    if not header:
        return None

    if 'startlat' in header and 'delta_latitude' in header and 'startlon' in header and 'delta_longitude' in header:
        nx = header.get('nx') or diff_shape[1]
        ny = header.get('ny') or diff_shape[0]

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

        lat_min, lat_max = (lat0, lat1) if lat0 <= lat1 else (lat1, lat0)

        return (lon0, lon1, lat_min, lat_max)
    return None


def _compute_edges(header, diff_shape):
    """Return (lon_edges, lat_edges, dlon, dlat, slon, slat, startloc) or raise if missing."""
    nx = header.get('nx') or diff_shape[1]
    ny = header.get('ny') or diff_shape[0]

    startloc = header.get('startloc')

    dlon = convert_to_float(header.get('delta_longitude'))
    dlat = convert_to_float(header.get('delta_latitude'))
    slon = convert_to_float(header.get('startlon'))
    slat = convert_to_float(header.get('startlat'))

    if dlon is None or dlat is None or slon is None or slat is None:
        raise ValueError('Missing projection parameters in header')

    if startloc and startloc.upper().startswith('SW'):
        lon_edges = slon + dlon * np.arange(0, int(nx) + 1)
        lat_edges = slat + dlat * np.arange(0, int(ny) + 1)
    else:
        lon_edges = (slon - 0.5 * dlon) + dlon * np.arange(0, int(nx) + 1)
        lat_edges = (slat - 0.5 * dlat) + dlat * np.arange(0, int(ny) + 1)

    return lon_edges, lat_edges, dlon, dlat, slon, slat, startloc


def _normalize_and_sort_longitudes(lon_edges, dlon):
    """Normalize centres to -180..180, sort, and rebuild uniform edges."""
    lon_centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])
    lon_centers_mod = ((lon_centers + 180.0) % 360.0) - 180.0
    order = np.argsort(lon_centers_mod)
    lon_centers_sorted = lon_centers_mod[order]
    lon_edges_sorted = np.concatenate([lon_centers_sorted - 0.5 * dlon, [lon_centers_sorted[-1] + 0.5 * dlon]])
    return lon_edges_sorted, order


def _reorient_lat_and_data(lat_edges, diff, order):
    """Ensure lat-edges increasing and reorder data columns by `order`."""
    if lat_edges[0] > lat_edges[-1]:
        lat_edges_sorted = lat_edges[::-1]
        diff_reoriented = diff[::-1, :]
    else:
        lat_edges_sorted = lat_edges
        diff_reoriented = diff
    diff_reoriented = diff_reoriented[:, order]
    return lat_edges_sorted, diff_reoriented


def _compute_ticks(lon_edges_sorted, lat_edges_sorted, dlon, dlat, nticks=12):
    lon_step = 60.0
    lat_step = 30.0

    lon_min = float(lon_edges_sorted[0])
    lon_max = float(lon_edges_sorted[-1])
    lat_min_e = float(lat_edges_sorted[0])
    lat_max_e = float(lat_edges_sorted[-1])

    try:
        start_lon = math.ceil(lon_min / lon_step) * lon_step
        end_lon = math.floor(lon_max / lon_step) * lon_step

        if start_lon <= end_lon:
            xticks = list(np.arange(start_lon, end_lon + 0.1, lon_step))
        else:
            xticks = list(np.linspace(lon_min, lon_max, nticks))

        start_lat = math.ceil(lat_min_e / lat_step) * lat_step
        end_lat = math.floor(lat_max_e / lat_step) * lat_step

        if start_lat <= end_lat:
            yticks = list(np.arange(start_lat, end_lat + 0.1, lat_step))
        else:
            yticks = list(np.linspace(lat_min_e, lat_max_e, nticks))
    except Exception:
        xticks = list(np.linspace(lon_edges_sorted[0], lon_edges_sorted[-1], nticks))
        yticks = list(np.linspace(lat_edges_sorted[0], lat_edges_sorted[-1], nticks))
    return xticks, yticks


def _safe_set_extent(ax, lon_edges_sorted, lat_edges_sorted, dlon, dlat):
    set_ext = getattr(ax, 'set_extent', None)

    if not callable(set_ext):
        return

    try:
        xmin = float(lon_edges_sorted[0])
        xmax = float(lon_edges_sorted[-1])
        ymin = float(lat_edges_sorted[0])
        ymax = float(lat_edges_sorted[-1])

        try:
            grid_eps_lon = float(abs(dlon)) if (dlon is not None and not np.isnan(dlon) and abs(dlon) > 0) else 0.01
        except Exception:
            grid_eps_lon = 0.01

        try:
            grid_eps_lat = float(abs(dlat)) if (dlat is not None and not np.isnan(dlat) and abs(dlat) > 0) else 0.01
        except Exception:
            grid_eps_lat = 0.01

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

        if ccrs is not None:
            try:
                set_ext(extent_vals, crs=ccrs.PlateCarree())
            except TypeError:
                set_ext(extent_vals)
        else:
            set_ext(extent_vals)
    except Exception:
        pass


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
    uniq = sorted(set(levels))
    return uniq


def _match_netcdf_levels(int_levels_arr, nc_levels_arr):
    """Match intermediate levels to NetCDF levels with simple scaling heuristic.

    Returns a list of tuples (int_level, nc_level_unscaled, nc_level_scaled)
    for pairs considered a match under the heuristic used previously in
    `main()`.
    """
    matched_pairs = []

    if int_levels_arr is None or nc_levels_arr is None:
        return matched_pairs

    try:
        if int_levels_arr.size == 0 or nc_levels_arr.size == 0:
            return matched_pairs
    except Exception:
        return matched_pairs

    try:
        ratio = float(np.median(int_levels_arr)) / float(np.median(nc_levels_arr)) if np.median(nc_levels_arr) != 0 else 1.0
    except Exception:
        ratio = 1.0

    if abs(ratio - 100.0) < 20.0:
        scale = 100.0
    elif abs(ratio - 0.01) < 1e-4:
        scale = 0.01
    else:
        scale = 1.0

    nc_scaled = nc_levels_arr * scale

    for ival in int_levels_arr:
        diffs = np.abs(nc_scaled - ival)
        idx = int(np.argmin(diffs))
        tol = max(1.0, 0.02 * float(ival))

        if float(diffs[idx]) <= tol:
            matched_pairs.append((float(ival), float(nc_levels_arr[idx]), float(nc_scaled[idx])))

    return matched_pairs


def summarize(data, sentinel_thresh=SENTINEL_THRESHOLD):
    """Return statistics dict for numeric `data` masking sentinels.

    Mirrors the previous nested helper inside `plot_diff`.
    """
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


def print_stats(label, s):
    """Pretty-print a stats dict produced by `summarize`.

    Kept as a module-level helper to allow reuse and testing.
    """
    print(f"  {label}: count={s['count']}/{s['total']}", end='')
    if s['count']:
        print(f" min={s['min']:.6g} max={s['max']:.6g} mean={s['mean']:.6g} median={s['median']:.6g} std={s['std']:.6g}")
    else:
        print(' (no valid values)')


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
    stats_int = summarize(arr_int)
    stats_nc = summarize(arr_nc)
    stats_diff = summarize(diff)

    print('Data summary:')
    print_stats('intermediate', stats_int)
    print_stats('netcdf', stats_nc)
    print_stats('diff', stats_diff)

    extent = _compute_extent(header, diff.shape)

    # Determine correct origin for imshow-like logic (kept for metadata only)
    origin = 'lower'

    try:
        dlat = convert_to_float(header.get('delta_latitude'))
        if dlat is not None and dlat < 0:
            origin = 'upper'
    except Exception:
        pass

    if extent is not None and ccrs is not None:
        lon0, lon1, lat_min, lat_max = extent
        nticks = 12

        # compute edges and spacing
        lon_edges, lat_edges, dlon, dlat, slon, slat, startloc = _compute_edges(header, diff.shape)

        lon_edges_sorted, order = _normalize_and_sort_longitudes(lon_edges, dlon)
        lat_edges_sorted, diff_reoriented = _reorient_lat_and_data(lat_edges, diff, order)

        fig, ax = plt.subplots(figsize=(10, 6), subplot_kw={'projection': ccrs.PlateCarree()})
        mesh = ax.pcolormesh(lon_edges_sorted, lat_edges_sorted, diff_reoriented, cmap='RdBu_r', vmin=-np.nanmax(np.abs(diff)), vmax=np.nanmax(np.abs(diff)), shading='auto', transform=ccrs.PlateCarree())
        ax.set_title(fname)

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

        # set extent safely
        _safe_set_extent(ax, lon_edges_sorted, lat_edges_sorted, dlon, dlat)

        # compute ticks and apply
        xticks, yticks = _compute_ticks(lon_edges_sorted, lat_edges_sorted, dlon, dlat, nticks=nticks)

        try:
            ax.set_xticks(xticks, crs=ccrs.PlateCarree())
        except Exception:
            ax.set_xticks(xticks)

        ax.set_yticks(yticks)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(format_longitude))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_latitude))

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

        outpath = os.path.join(outdir, fname.replace(' ', '_') + '.png')
        plt.savefig(outpath, dpi=150)
        plt.close()
        print('Wrote', outpath)
        return


def infer_prefer_group_from_basename(nc_basename: str):
    prefer_group = None
    if '.sfc.' in nc_basename or '.sfc' in nc_basename:
        prefer_group = 'surface'
    elif '.ml.' in nc_basename or '.ml' in nc_basename or '.modlevel.' in nc_basename:
        prefer_group = 'modlevel'
    elif '.pl.' in nc_basename or '.pl' in nc_basename:
        prefer_group = 'modlevel'
    return prefer_group


def _regrid_if_needed(arr_int_lvl, arr_nc_lvl, header_lvl, nc_meta, no_regrid=False):

    if arr_int_lvl.shape == arr_nc_lvl.shape or no_regrid:
        return arr_nc_lvl

    try:
        src_lats = nc_meta.get('lats')
        src_lons = nc_meta.get('lons')

        if src_lats is None or src_lons is None:
            print('Cannot regrid: source NetCDF does not expose 1-D lat/lon coordinates in metadata')
            return arr_nc_lvl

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
            print('Regridding successful; continuing to plot diff')
            return arr_nc_regridded
        else:
            print(f'Regridding result shape {arr_nc_regridded.shape} did not match intermediate {arr_int_lvl.shape}')
            return arr_nc_lvl
    except Exception as e:
        print('Regridding failed:', e)
        return arr_nc_lvl


def _process_and_plot_pair(args, field, int_lvl, ncvar, prefer_group, matcher, ncproc, nc_level=None):
    arr_int_lvl, header_lvl = load_intermediate_field(args.int, field, target_level=int_lvl, prefer_group=prefer_group)

    if arr_int_lvl is None:
        print(f'No intermediate record found for field {field} level {int_lvl}; skipping')
        return

    try:
        level_arg = nc_level if nc_level is not None else (int(float(int_lvl)) if isinstance(int_lvl, (int, float)) else int_lvl)
        level_index = None

        try:
            coords = ncproc.extract_coord_vars(ncvar)
            lvl_coords = coords.get('level')

            if lvl_coords is not None and level_arg is not None:
                diffs = np.abs(lvl_coords - float(level_arg))
                level_index = int(np.argmin(diffs))
            else:
                if level_arg is not None and float(level_arg) < 200000:
                    level_index = int(max(0, int(float(level_arg)) - 1))
        except Exception:
            level_index = None

        arr_nc_lvl, nc_meta = ncproc.read_variable(ncvar, time_index=0, level_index=level_index)
    except Exception as e:
        print(f'Failed to load NetCDF variable {ncvar} for matched level {int_lvl}:', e)
        return

    arr_nc_lvl = _regrid_if_needed(arr_int_lvl, arr_nc_lvl, header_lvl, nc_meta, no_regrid=args.no_regrid)

    hdate = format_timestamp_yyyymmddThh(header_lvl.get('hdate', '')) if header_lvl else ''
    xlvl_val = header_lvl.get('xlvl', int_lvl) if header_lvl else int_lvl

    try:
        xlvl_i = int(xlvl_val)
    except Exception:
        xlvl_i = int(int_lvl) if int_lvl is not None else 0

    fname = f"PLOT_DIFF_VAR_{field}_VALID_{hdate}_LEV_{xlvl_i}"

    plot_diff(arr_int_lvl, arr_nc_lvl, header_lvl, args.outdir, fname, nc_meta=nc_meta)


def _iterate_and_plot_nclevels(level_coords, args, matcher, nc, ncvar, prefer_group, field):
    for lvl in level_coords:
        level_val = float(lvl)
        ncvar_lvl = matcher.match(field, level_val, preferred=args.ncvar)

        if ncvar_lvl is None:
            print(f'No NetCDF variable match for level {level_val}; skipping')
            continue

        try:
            # use nc (NetCDFProcessor instance) when available
            if hasattr(nc, 'read_variable'):
                try:
                    coords = nc.extract_coord_vars(ncvar_lvl)
                    lvl_coords = coords.get('level')
                    if lvl_coords is not None:
                        diffs = np.abs(lvl_coords - float(level_val))
                        level_index = int(np.argmin(diffs))
                    else:
                        level_index = int(max(0, int(float(level_val)) - 1))
                except Exception:
                    level_index = None
                arr_nc_lvl, nc_meta = nc.read_variable(ncvar_lvl, time_index=0, level_index=level_index)
            else:
                # fallback: open a temporary NetCDFProcessor
                with NetCDFProcessor(args.nc) as _ncproc_tmp:
                    try:
                        coords = _ncproc_tmp.extract_coord_vars(ncvar_lvl)
                        lvl_coords = coords.get('level')
                        if lvl_coords is not None:
                            diffs = np.abs(lvl_coords - float(level_val))
                            level_index = int(np.argmin(diffs))
                        else:
                            level_index = int(max(0, int(float(level_val)) - 1))
                    except Exception:
                        level_index = None
                    arr_nc_lvl, nc_meta = _ncproc_tmp.read_variable(ncvar_lvl, time_index=0, level_index=level_index)
        except Exception as e:
            print(f'Failed to load NetCDF variable {ncvar_lvl} for level {level_val}:', e)
            continue

        arr_int_lvl, header_lvl = load_intermediate_field(args.int, field, target_level=level_val, prefer_group=prefer_group)

        if arr_int_lvl is None:
            print(f'No intermediate record found for field {field} level {level_val}; skipping')
            continue

        arr_nc_lvl = _regrid_if_needed(arr_int_lvl, arr_nc_lvl, header_lvl, nc_meta, no_regrid=args.no_regrid)

        hdate = format_timestamp_yyyymmddThh(header_lvl.get('hdate', '')) if header_lvl else ''
        xlvl_val = header_lvl.get('xlvl', level_val) if header_lvl else level_val

        try:
            xlvl_i = int(xlvl_val)
        except Exception:
            xlvl_i = int(level_val) if level_val is not None else 0

        fname = f"PLOT_DIFF_VAR_{field}_VALID_{hdate}_LEV_{xlvl_i}"


        plot_diff(arr_int_lvl, arr_nc_lvl, header_lvl, args.outdir, fname, nc_meta=nc_meta)
    return


def plot_for_field(args, ncproc, matcher, ncvar, arr_int, header, prefer_group):
    """Orchestrate matching, optional regridding, and plotting for one field.

    This replaces the long inline logic previously in `main()` so that
    `main()` becomes a thin orchestrator.
    """
    var = ncproc.ds.variables.get(ncvar)
    var_dims = tuple(var.dimensions) if var is not None else ()
    var_shape = tuple(var.shape) if var is not None else ()
    coords = ncproc.extract_coord_vars(ncvar)

    level_coords = coords.get('level')
    level_axis = None
    level_name = coords.get('level_name')

    if level_name and level_name in var_dims:
        level_axis = var_dims.index(level_name)
    else:
        for i, s in enumerate(var_shape):
            try:
                if s is not None and 1 < int(s) < 200:
                    level_axis = i
                    break
            except Exception:
                continue

    if level_axis is not None and (args.level is None) and (level_coords is not None and len(level_coords) > 1):
        print(f'NetCDF variable {ncvar} appears to have {len(level_coords)} levels; attempting to match to intermediate levels')

        int_levels_arr = None

        try:
            int_levels = list_intermediate_levels(args.int, args.field)
            int_levels_arr = np.array(int_levels, dtype=float) if int_levels else None
        except Exception:
            int_levels_arr = None

        nc_levels_arr = None

        try:
            nc_levels_arr = np.array(level_coords, dtype=float)
        except Exception:
            nc_levels_arr = None

        matched_pairs = _match_netcdf_levels(int_levels_arr, nc_levels_arr)

        if not matched_pairs:
            print('No automatic level matches found; falling back to iterating NetCDF levels')
            _iterate_and_plot_nclevels(level_coords, args, matcher, ncproc, ncvar, prefer_group, args.field)
            return

        process_all = bool(getattr(args, 'all_levels', False))

        if (not process_all) and int_levels_arr is not None and nc_levels_arr is not None:
            try:
                if len(matched_pairs) == len(int_levels_arr) == len(nc_levels_arr) and len(matched_pairs) > 1:
                    process_all = True
            except Exception:
                pass

        if process_all:
            print(f'Processing all {len(matched_pairs)} matched levels')
            for int_lvl, nc_lvl_unscaled, nc_lvl_scaled in matched_pairs:
                print(f"  matched: intermediate={int_lvl}  netcdf={nc_lvl_unscaled} (scaled {nc_lvl_scaled})")
                _process_and_plot_pair(args, args.field, int_lvl, ncvar, prefer_group, matcher, ncproc, nc_level=nc_lvl_unscaled)
            return

        best = min(matched_pairs, key=lambda t: abs(float(t[2]) - float(t[0])))
        int_lvl, nc_lvl_unscaled, nc_lvl_scaled = best
        print(f"Selected matched level: intermediate={int_lvl}  netcdf={nc_lvl_unscaled} (scaled {nc_lvl_scaled})")
        _process_and_plot_pair(args, args.field, int_lvl, ncvar, prefer_group, matcher, ncproc, nc_level=nc_lvl_unscaled)
        return

    level_for_loading = args.level

    try:
        if level_for_loading is None and header is not None:
            level_for_loading = header.get('xlvl')
    except Exception:
        level_for_loading = args.level

    _process_and_plot_pair(args, args.field, level_for_loading, ncvar, prefer_group, matcher, ncproc)


def main():
    p = argparse.ArgumentParser(description='Plot difference between NetCDF and intermediate binary')
    p.add_argument('--nc', required=True, help='ERA5 NetCDF file path')
    p.add_argument('--int', required=True, help='Intermediate binary file path')
    p.add_argument('--field', required=True, help='Field name in intermediate file (e.g., TT, UU, VV)')
    p.add_argument('--level', type=float, default=None, help='Level in intermediate header (xlvl) to match')
    p.add_argument('--ncvar', default=None, help='NetCDF variable name (optional)')
    p.add_argument('--show-match', action='store_true', help='Print the matched NetCDF variable and exit (no plot)')
    p.add_argument('--outdir', default='./output/diffs', help='Output directory')
    p.add_argument('--all-levels', action='store_true', help='Process all matched levels instead of only the single best match')
    p.add_argument('--allow-regrid', action='store_true', help='(deprecated) kept for compatibility; regridding is now attempted by default')
    p.add_argument('--no-regrid', action='store_true', help='Do not attempt automatic regridding when shapes differ')
    args = p.parse_args()

    nc_basename = os.path.basename(args.nc)
    prefer_group = infer_prefer_group_from_basename(nc_basename)
    arr_int, header = load_intermediate_field(args.int, args.field, args.level, prefer_group)

    if arr_int is None:
        print('Field not found in intermediate file')
        return

    with NetCDFProcessor(args.nc) as ncproc:
        matcher = VarNameMatcher(ncproc.ds)
        int_level_for_match = None

        try:
            int_level_for_match = header.get('xlvl') if header is not None else args.level
        except Exception:
            int_level_for_match = args.level

        ncvar = matcher.match(args.field, int_level_for_match, preferred=args.ncvar)

        if ncvar is None:
            print('Could not find matching NetCDF variable; try --ncvar explicitly')
            return

        if args.show_match:
            print(f"Matched NetCDF variable: {ncvar}")
            return

        plot_for_field(args, ncproc, matcher, ncvar, arr_int, header, prefer_group)


if __name__ == '__main__':
    main()
