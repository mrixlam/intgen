#!/usr/bin/env python3

"""
IntGen Data Visualization Module: Intermediate field plotting convenience class.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from __future__ import annotations

import os
import numpy as np
from typing import Optional, Dict, Any

from .base import BaseVisualizer
from .process_int import IntermediateProcessor

try:
    import cartopy.crs as ccrs
except Exception:
    ccrs = None


class IntermediatePlotter(BaseVisualizer):
    """ A class for plotting intermediate 2-D arrays to PNG images. """

    def plot(self: "IntermediatePlotter", 
             arr: np.ndarray, 
             header: Dict[str, Any], 
             outdir: str, 
             fname: str, 
             cmap: str = "RdBu_r", 
             vmin: Optional[float] = None, 
             vmax: Optional[float] = None) -> str:
        """
        This method generates a plot from a 2-D array of field values and saves it as a PNG image. It first extracts grid parameters from the provided header to determine the spatial extent and resolution of the data. Depending on whether valid geographic information is available, it creates a plot using either Cartopy for geospatial plotting or a simple imshow for non-geospatial data. The method applies the specified colormap and color scaling limits, adds coastlines and extent safeguards when using Cartopy, and includes a colorbar with appropriate units. Finally, it saves the resulting plot as a PNG file in the specified output directory with a filename derived from the provided base filename, and returns the filesystem path to the saved image. 

        Parameters:
            arr (np.ndarray): The 2-D array containing the field values to be plotted.
            header (Dict[str, Any]): A dictionary containing metadata and grid information necessary for plotting, such as starting longitude and latitude, grid spacing, and dimensions.
            outdir (str): The directory path where the generated PNG file should be saved. The method will create this directory if it does not already exist.
            fname (str): The base filename to use for the saved PNG file. The method will append ".png" to this base name when saving the file.
            cmap (str): The name of the Matplotlib colormap to use for rendering the plot. Defaults to "RdBu_r".
            vmin (Optional[float]): The minimum data value for colormap scaling. If None, it will be determined automatically from the data.
            vmax (Optional[float]): The maximum data value for colormap scaling. If None, it will be determined automatically from the data. 

        Returns:
            str: The filesystem path to the saved PNG file, which is constructed by combining the output directory and the modified filename.  
        """
        os.makedirs(outdir, exist_ok=True)
        start_lon, start_lat, dlon, dlat, nx, ny, extent = self._extract_grid_params(header, arr)
        use_cartopy = extent is not None and ccrs is not None
        fig, ax = self._create_figure(use_cartopy=use_cartopy)

        if use_cartopy:
            try:
                assert start_lon is not None and start_lat is not None and dlon is not None and dlat is not None and ccrs is not None
                startloc = header.get("startloc") or ""
                lon_edges, lat_edges = self._build_grid_edges(float(start_lon), float(start_lat), float(dlon), float(dlat), nx, ny, startloc)
                artist = ax.pcolormesh(lon_edges, lat_edges, arr, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", transform=ccrs.PlateCarree())
                self._safe_coastlines(ax)
                self._safe_set_extent(ax, [lon_edges[0], lon_edges[-1], lat_edges[0], lat_edges[-1]], dlon=dlon, dlat=dlat)
                self._add_colorbar(fig, ax, artist, header.get("units", ""))
            except Exception:
                artist = ax.imshow(arr, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, extent=extent)
                self._add_colorbar(fig, ax, artist, header.get("units", ""))
        else:
            artist = ax.imshow(arr, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, extent=extent)
            self._add_colorbar(fig, ax, artist, header.get("units", ""))

        ax.set_title(fname)
        output_file_path = os.path.join(outdir, fname.replace(" ", "_") + ".png")
        self._save_figure(fig, output_file_path)
        return output_file_path

    def process_file(self: "IntermediatePlotter", 
                     path: str, 
                     outdir: str, 
                     cmap: str = 'viridis', 
                     show: bool = False, 
                     mask_sentinel: bool = True) -> int:
        """
        This method processes an intermediate binary file containing one or more fields, generates plots for each field using the `plot` method, and saves the resulting PNG images to the specified output directory. It iterates through each field in the intermediate file using the `IntermediateProcessor`, applies optional masking of sentinel values, and constructs output filenames based on field metadata. The method returns the total number of fields that were processed and plotted. 

        Parameters:
            path (str): The filesystem path to the intermediate binary file to be processed.
            outdir (str): The directory path where the generated PNG files should be saved. The method will create this directory if it does not already exist.
            cmap (str): The name of the Matplotlib colormap to use for rendering the plots. Defaults to 'viridis'.
            show (bool): If True, displays each generated plot interactively. Defaults to False.
            mask_sentinel (bool): If True, applies masking to sentinel values in the data before plotting. Defaults to True. 

        Returns:
            int: The total number of fields that were processed and plotted from the intermediate file.  
        """
        processed_field_count = 0
        intermediate_processor = IntermediateProcessor()
        for field_array, header in intermediate_processor.iterate_fields(path, mask_sentinel=mask_sentinel):
            sanitized_field_name = str(header.get('field', 'FIELD')).replace(' ', '_')
            sanitized_date_string = str(header.get('hdate', '')).replace(':', '_')
            output_filename = f"{sanitized_field_name}_{sanitized_date_string}_lvl{int(header.get('xlvl', 0))}"
            self.plot(field_array, header, outdir, output_filename, cmap=cmap)
            processed_field_count += 1
        return processed_field_count
