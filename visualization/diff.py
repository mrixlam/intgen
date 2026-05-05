#!/usr/bin/env python3

"""
IntGen Data Visualization Module: Difference plotting convenience class.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from __future__ import annotations

import os
import numpy as np
from typing import Dict, Any

from .base import BaseVisualizer, SENTINEL_THRESHOLD

try:
    import cartopy.crs as ccrs
except Exception:
    ccrs = None


class DiffPlotter(BaseVisualizer):
    """ A class for generating difference plots between intermediate 2-D arrays and NetCDF 2-D arrays. """

    def plot(self: "DiffPlotter", 
             arr_int: np.ndarray, 
             arr_nc: np.ndarray, 
             header: Dict[str, Any], 
             outdir: str, 
             fname: str) -> str:
        """
        This method generates a difference plot between the intermediate 2-D array (`arr_int`) and the NetCDF 2-D array (`arr_nc`). It first computes the difference by subtracting `arr_nc` from `arr_int`. If a `SENTINEL_THRESHOLD` is defined, it masks out any values in the difference array where either `arr_int` or `arr_nc` exceeds this threshold by setting those values to NaN. The method then extracts grid parameters from the provided header to determine the spatial extent and resolution of the data. Depending on whether valid geographic information is available, it creates a plot using either Cartopy for geospatial plotting or a simple imshow for non-geospatial data. The resulting plot is saved as a PNG file in the specified output directory with a filename derived from the provided base filename. Finally, the method returns the filesystem path to the saved diff PNG file.  

        Parameters:
            arr_int (np.ndarray): The intermediate 2-D array containing the data to be compared.
            arr_nc (np.ndarray): The NetCDF 2-D array containing the reference data for comparison.
            header (Dict[str, Any]): A dictionary containing metadata and grid information necessary for plotting, such as starting longitude and latitude, grid spacing, and dimensions.
            outdir (str): The directory path where the generated diff PNG file should be saved. The method will create this directory if it does not already exist.
            fname (str): The base filename to use for the saved diff PNG file. The method will append "_diff.png" to this base name when saving the file.

        Returns:
            str: The filesystem path to the saved diff PNG file, which is constructed by combining the output directory and the modified filename. 
        """
        os.makedirs(outdir, exist_ok=True)
        difference_array = arr_int - arr_nc
        if SENTINEL_THRESHOLD is not None:
            difference_array = difference_array.copy()
            difference_array[np.abs(arr_int) > SENTINEL_THRESHOLD] = np.nan
            difference_array[np.abs(arr_nc) > SENTINEL_THRESHOLD] = np.nan

        start_lon, start_lat, dlon, dlat, nx, ny, extent = self._extract_grid_params(header, difference_array)
        use_cartopy = extent is not None and ccrs is not None
        fig, ax = self._create_figure(use_cartopy=use_cartopy)

        if use_cartopy:
            try:
                assert start_lon is not None and start_lat is not None and dlon is not None and dlat is not None and ccrs is not None
                startloc = header.get("startloc") or ""
                lon_edges, lat_edges = self._build_grid_edges(float(start_lon), float(start_lat), float(dlon), float(dlat), nx, ny, startloc)

                # reorder longitudes to be monotonic
                centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])
                centers_norm = ((centers + 180.0) % 360.0) - 180.0
                sort_idx = np.argsort(centers_norm)
                centers_sorted = centers_norm[sort_idx]
                lon_edges_sorted = np.concatenate([centers_sorted - 0.5 * float(dlon), [centers_sorted[-1] + 0.5 * float(dlon)]])

                if lat_edges[0] > lat_edges[-1]:
                    lat_edges_sorted = lat_edges[::-1]
                    diff_reoriented = difference_array[::-1, :]
                else:
                    lat_edges_sorted = lat_edges
                    diff_reoriented = difference_array
                diff_reoriented = diff_reoriented[:, sort_idx]

                artist = ax.pcolormesh(lon_edges_sorted, lat_edges_sorted, diff_reoriented, cmap="RdBu_r", shading="auto", transform=ccrs.PlateCarree())
                self._safe_coastlines(ax)
                self._safe_set_extent(ax, [lon_edges_sorted[0], lon_edges_sorted[-1], lat_edges_sorted[0], lat_edges_sorted[-1]], dlon=dlon, dlat=dlat)
                self._add_colorbar(fig, ax, artist, header.get("units", ""))
            except Exception:
                artist = ax.imshow(difference_array, origin="lower", cmap="RdBu_r", extent=extent)
                self._add_colorbar(fig, ax, artist, header.get("units", ""))
        else:
            artist = ax.imshow(difference_array, origin="lower", cmap="RdBu_r", extent=extent)
            self._add_colorbar(fig, ax, artist, header.get("units", ""))

        ax.set_title(fname)
        output_file_path = os.path.join(outdir, fname.replace(" ", "_") + "_diff.png")
        self._save_figure(fig, output_file_path)
        return output_file_path
