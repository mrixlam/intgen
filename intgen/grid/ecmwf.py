#!/usr/bin/env python3

"""
IntGen Grid Management Module: ECMWF Grid Detection Logic

This module implements the grid detection logic specific to ECMWF datasets, including ERA5 and IFS products. The `detect_grid_ecmwf` function uses a combination of filename heuristics and dataset inspection to determine whether the data corresponds to model levels, isobaric levels, or surface fields. It also includes logic to identify the N320 Gaussian grid based on latitude and longitude dimension sizes, and to annotate the resulting `ModelLevelGrid` instance with metadata about the source grid and whether it retains Gaussian node spacing. This module relies on the base grid classes defined in `intgen.grid.base` and uses netCDF4 for dataset handling. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from __future__ import annotations

from typing import Optional, Any
import netCDF4

from .base import Grid, ModelLevelGrid, IsobaricGrid, SurfaceGrid
import numpy as np
from intgen.utils import debug


def detect_grid_ecmwf(filename: Optional[str] = None, 
                      dataset: Optional[Any] = None) -> Grid:
    """
    This function implements ECMWF-specific grid detection logic. It first checks for filename-based cues that are commonly found in ECMWF datasets (for example, substrings like `.ml.`, `.pl.`, or `.sfc.`). If a filename is provided and contains these cues, it returns the corresponding grid type immediately. If no filename cues are found, it attempts to inspect the provided dataset (or opens the file if a filename is given but no dataset is provided) to look for variables and dimensions that can indicate the grid type. For example, it checks for the presence of a `half_level` variable to identify model-level grids, and it uses the number of levels or the sizes of latitude and longitude dimensions as heuristics to distinguish between model-level and isobaric grids. If all detection methods fail, it defaults to returning a `SurfaceGrid`. 

    Parameters:
        filename (Optional[str]): The name of the file being processed, which may contain cues about the grid type. 
        dataset (Optional[Any]): An open netCDF4 `Dataset` or any object that exposes a `variables` mapping, which can be used to inspect for grid-related variables and dimensions. 

    Returns:
        Grid: An instance of a `Grid` subclass that best matches the detected grid type based on the provided inputs. 
    """
    if filename:
        base = filename.lower()
        if ".ml." in base or ".oper.an.ml" in base:
            return ModelLevelGrid()
        if ".pl." in base or ".oper.an.pl" in base:
            return IsobaricGrid()
        if ".sfc." in base or ".oper.an.sfc" in base:
            return SurfaceGrid()
    # If a filename was provided but no opened dataset, try opening it
    opened_here = None
    if dataset is None and filename:
        try:
            dataset = netCDF4.Dataset(filename)
            opened_here = dataset
        except Exception:
            dataset = None

    if dataset is not None:
        try:
            # Prefer explicit half_level -> model-level
            if "half_level" in dataset.variables:
                debug("detect_grid_ecmwf: detected 'half_level' -> ModelLevelGrid")
                # If lat/lon sizes indicate the NCAR DSS-transformed
                # N320 Gaussian grid (640 x 1280), annotate the
                # ModelLevelGrid instance with Gaussian metadata.
                model_grid = ModelLevelGrid()
                # try to detect lat/lon dims
                latitude_count = None
                longitude_count = None
                for lat_name in ("latitude", "lat", "latitudes"):
                    if lat_name in dataset.variables:
                        try:
                            latitude_count = int(np.asarray(dataset.variables[lat_name].shape[0]))
                        except Exception:
                            latitude_count = None
                        break
                for lon_name in ("longitude", "lon", "longitudes", "longitude0"):
                    if lon_name in dataset.variables:
                        try:
                            longitude_count = int(np.asarray(dataset.variables[lon_name].shape[0]))
                        except Exception:
                            longitude_count = None
                        break
                if latitude_count == 640 and longitude_count == 1280:
                    # Mark provenance: source grid was N320
                    model_grid.source_grid_name = "N320"
                    model_grid.native_shape = (latitude_count, longitude_count)

                    # Attempt to determine whether the dataset still
                    # contains native Gaussian node spacing. If the
                    # latitude coordinates are non-uniform (typical of
                    # Gaussian node clustering) mark `is_gaussian=True`.
                    try:
                        latitudes, _ = model_grid.get_lat_lon(dataset)
                        if latitudes is not None and getattr(latitudes, "ndim", 0) == 1:
                            diffs = np.diff(latitudes)
                            # non-uniform diffs indicate Gaussian nodes
                            if not np.allclose(diffs, diffs[0], atol=1e-8):
                                model_grid.is_gaussian = True
                            else:
                                # regular spacing -> regridded to lat/lon
                                model_grid.is_gaussian = False
                        else:
                            # Unable to inspect coords: leave default False
                            model_grid.is_gaussian = False
                    except Exception:
                        model_grid.is_gaussian = False
                # close dataset if we opened it here
                if opened_here is not None:
                    try:
                        opened_here.close()
                    except Exception:
                        pass
                return model_grid

            # Use the number of levels as a heuristic
            if "level" in dataset.variables:
                try:
                    # get length of level dimension
                    num_levels = int(np.asarray(dataset.variables["level"].shape[0]))
                    debug("detect_grid_ecmwf: level count = {}", num_levels)
                    if num_levels >= 100:
                        if opened_here is not None:
                            try:
                                opened_here.close()
                            except Exception:
                                pass
                        return ModelLevelGrid()
                    if num_levels <= 60:
                        if opened_here is not None:
                            try:
                                opened_here.close()
                            except Exception:
                                pass
                        return IsobaricGrid()
                    # ambiguous counts fall through to lat/lon heuristics
                except Exception:
                    pass

            # Check lat/lon dimension sizes as a fallback cue
            latitude_count = None
            longitude_count = None
            # Try typical coordinate variable names
            for lat_name in ("latitude", "lat", "latitudes"):
                if lat_name in dataset.variables:
                    try:
                        latitude_count = int(np.asarray(dataset.variables[lat_name].shape[0]))
                    except Exception:
                        latitude_count = None
                    break
            for lon_name in ("longitude", "lon", "longitudes", "longitude0"):
                if lon_name in dataset.variables:
                    try:
                        longitude_count = int(np.asarray(dataset.variables[lon_name].shape[0]))
                    except Exception:
                        longitude_count = None
                    break
            debug("detect_grid_ecmwf: lat_len={}, lon_len={}", latitude_count, longitude_count)

            # Heuristic mapping observed in ECMWF archives (ERA5 and IFS)
            if latitude_count == 640 or longitude_count == 1280:
                if opened_here is not None:
                    try:
                        opened_here.close()
                    except Exception:
                        pass
                return ModelLevelGrid()
            if latitude_count == 721 or longitude_count == 1440:
                if opened_here is not None:
                    try:
                        opened_here.close()
                    except Exception:
                        pass
                return IsobaricGrid()
        except Exception:
            pass

    # ensure we close any dataset we opened before returning
    if opened_here is not None:
        try:
            opened_here.close()
        except Exception:
            pass

    return SurfaceGrid()

