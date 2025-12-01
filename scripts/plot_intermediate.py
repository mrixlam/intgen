#!/usr/bin/env python3
"""
Plot maps from WPS-style intermediate binary files.

This script scans an intermediate file and generates PNG maps for each
field encountered. It writes one image per field using the header
metadata for the filename and includes a colorbar and title.

Usage:
  python scripts/plot_intermediate.py <file> [--outdir OUTDIR] [--cmap CMAP] [--show]

Notes:
- If `cartopy` is installed, the script will attempt a PlateCarree plot
  and draw coastlines. Otherwise it falls back to `imshow`.
- The script only plots the slab payload for each field; projection
  parameters are parsed but may be ignored if Cartopy cannot reproduce
  the original projection exactly.
"""

import argparse
import os
import struct
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
import re

from intgen.visualization import IntermediateProcessor, format_latitude, format_longitude, convert_to_float, format_timestamp_yyyymmddThh

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "text.usetex": False})


def compute_map_extent(metadata, data_array):
    """Compute plot extent (lon0, lon1, lat0, lat1) or return None."""
    try:
        startlat = metadata.get('startlat')
        startlon = metadata.get('startlon')
        delta_latitude = metadata.get('delta_latitude')
        delta_longitude = metadata.get('delta_longitude')
        startloc = metadata.get('startloc')

        if startlat is None or startlon is None or delta_latitude is None or delta_longitude is None:
            return None

        nx = metadata.get('nx') or data_array.shape[1]
        ny = metadata.get('ny') or data_array.shape[0]

        if startloc and str(startloc).upper().startswith('SW'):
            lon0 = float(startlon)
            lon1 = float(startlon) + float(delta_longitude) * float(nx)
            lat0 = float(startlat)
            lat1 = float(startlat) + float(delta_latitude) * float(ny)
        else:
            lon0 = float(startlon) - 0.5 * float(delta_longitude)
            lon1 = float(startlon) + (float(nx) - 0.5) * float(delta_longitude)
            lat0 = float(startlat) - 0.5 * float(delta_latitude)
            lat1 = float(startlat) + (float(ny) - 0.5) * float(delta_latitude)

        lat_min, lat_max = (lat0, lat1) if lat0 <= lat1 else (lat1, lat0)
        extent = (lon0, lon1, lat_min, lat_max)
        lon0_e, lon1_e, lat0_e, lat1_e = extent

        if abs(lon1_e - lon0_e) < 1e-12 or abs(lat1_e - lat0_e) < 1e-12:
            dlon = convert_to_float(metadata.get('delta_longitude') or metadata.get('grid_spacing_x'))
            dlat = convert_to_float(metadata.get('delta_latitude') or metadata.get('grid_spacing_y'))
            eps_lon = abs(dlon) if dlon and dlon != 0 else 1e-3
            eps_lat = abs(dlat) if dlat and dlat != 0 else 1e-3
            lon0_e -= eps_lon
            lon1_e += eps_lon
            lat0_e -= eps_lat
            lat1_e += eps_lat
            extent = (lon0_e, lon1_e, lat0_e, lat1_e)
        return extent
    except Exception:
        return None


def save_field_plot(data_array, metadata, output_directory, cmap='viridis', show=False):
    field_name = metadata.get('field', 'FIELD') or 'FIELD'
    timestamp = metadata.get('hdate', '')
    level = metadata.get('xlvl', 0)
    units = metadata.get('units', '')
    source = metadata.get('map_source', '')

    safe_field = str(field_name).replace(' ', '_')
    safe_timestamp = format_timestamp_yyyymmddThh(timestamp)
    filename = f"PLOT_INT_VAR_{safe_field}_VALID_{safe_timestamp}_LEV_{int(level)}.png"
    output_path = os.path.join(output_directory, filename)

    plt.figure(figsize=(16, 10))

    extent = compute_map_extent(metadata, data_array)
    origin = 'lower'

    try:
        _dlat = convert_to_float(metadata.get('delta_latitude'))
        if _dlat is not None and _dlat < 0:
            origin = 'upper'
    except Exception:
        pass

    ax = plt.axes(projection=ccrs.PlateCarree())

    if extent is not None:
        im = ax.imshow(data_array, origin=origin, cmap=cmap, extent=extent, transform=ccrs.PlateCarree())
    else:
        im = ax.imshow(data_array, origin=origin, cmap=cmap)

    coast = getattr(ax, 'coastlines', None)

    if callable(coast):
        try:
            coast(resolution='50m')
        except Exception:
            try:
                coast()
            except Exception:
                pass

    ax.set_title(f"{field_name} {timestamp} lvl={level} ({(source or '').strip()})", fontsize=16, pad=20)
    gridlines_fn = getattr(ax, 'gridlines', None)

    if callable(gridlines_fn):
            try:
                gl = gridlines_fn(draw_labels=True, linestyle='--', color='gray', linewidth=0.5)
                try:
                    if hasattr(gl, 'top_labels'):
                        setattr(gl, 'top_labels', False)  
                except Exception:
                    pass
                try:
                    if hasattr(gl, 'right_labels'):
                        setattr(gl, 'right_labels', False) 
                except Exception:
                    pass
            except Exception:
                pass

    try:
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(format_longitude))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_latitude))
    except Exception:
        pass

    cbar = plt.colorbar(im, orientation='horizontal', fraction=0.07, pad=0.06)
    cbar.set_label(units or '')

    try:
        fig = plt.gcf()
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
        fig = plt.gcf()
        fig.subplots_adjust(bottom=0.18, top=0.92)
    except Exception:
        try:
            plt.subplots_adjust(bottom=0.18)
        except Exception:
            pass

    plt.savefig(output_path, dpi=150)
    print('Wrote', output_path)

    if show:
        plt.show()
    plt.close()


def generate_plots_from_intermediate(input_path, output_directory, cmap='viridis', show=False, mask_sentinel=True):
    os.makedirs(output_directory, exist_ok=True)
    plotted_count = 0
    try:
        for data_array, metadata in IntermediateProcessor.iterate_fields(input_path, mask_sentinel=mask_sentinel):
            try:
                save_field_plot(data_array, metadata, output_directory, cmap=cmap, show=show)
                plotted_count += 1
            except Exception as e:
                print('failed plotting field:', e)
                continue
    except Exception as e:
        print('failed reading intermediate file:', e)

    print(f'Plotted {plotted_count} field(s)')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Plot intermediate WPS binary file fields')
    p.add_argument('file', help='Intermediate binary filename')
    p.add_argument('--outdir', default='plots', help='Output directory for PNGs')
    p.add_argument('--cmap', default='viridis', help='Matplotlib colormap')
    p.add_argument('--show', action='store_true', help='Show plots interactively')
    p.add_argument('--no-mask-sentinel', dest='mask_sentinel', action='store_false',
                   help='Disable automatic masking of sentinel values (default: mask)')
    args = p.parse_args()
    generate_plots_from_intermediate(args.file, args.outdir, cmap=args.cmap, show=args.show, mask_sentinel=args.mask_sentinel)
