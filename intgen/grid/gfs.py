#!/usr/bin/env python3

"""
IntGen Grid Management Module: GFS Grid Detection Logic

This module implements the grid detection logic specific to GFS datasets, particularly those in GRIB2 format. The `detect_grid_gfs` function inspects an opened dataset (preferred) or uses the provided filename for heuristic checks to determine whether the field is on an isobaric (3-D) vertical coordinate or a surface grid. When the dataset exposes an `isobaricInhPa` dimension, an `IsobaricGrid` instance is returned; otherwise, a `SurfaceGrid` is returned. Callers are encouraged to pass an opened dataset when available for reliable detection, as filename heuristics may not always be sufficient. This module relies on the base grid classes defined in `intgen.grid.base`.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from __future__ import annotations
from typing import Any, Optional

from intgen.grid.base import Grid, IsobaricGrid, SurfaceGrid


def detect_grid_gfs(filename: Optional[str] = None, 
                    dataset: Optional[Any] = None) -> Grid:
    """
    This function implements GFS-specific grid detection logic. It primarily relies on inspecting the provided dataset for the presence of an `isobaricInhPa` dimension, which is a strong indicator that the data is on an isobaric vertical coordinate. If this dimension is found, an `IsobaricGrid` instance is returned. If the dimension is not found or if no dataset is provided, the function defaults to returning a `SurfaceGrid`. While filename heuristics could be added for additional cues, this implementation focuses on dataset inspection for more reliable detection. Callers are encouraged to provide an opened dataset when possible to ensure accurate grid type identification. 

    Parameters:
        filename (Optional[str]): The name of the file being processed, which may contain cues about the grid type. This parameter is currently not used for detection but is included for potential future enhancements. 
        dataset (Optional[Any]): An open netCDF4 `Dataset` or any object that exposes a `variables` mapping, which can be used to inspect for the presence of the `isobaricInhPa` dimension to determine the grid type.

    Returns:
        Grid: An instance of :class:`IsobaricGrid` when the dataset has an ``isobaricInhPa`` dimension, otherwise an instance of :class:`SurfaceGrid`.
    """
    if dataset is not None:
        dims = getattr(dataset, 'dimensions', {})
        if 'isobaricInhPa' in dims:
            return IsobaricGrid()
    return SurfaceGrid()
