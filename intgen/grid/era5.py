"""
ERA5-specific grid detection helpers.

This module contains heuristics tailored to ERA5 naming conventions and
file layouts. It exposes `detect_grid_era5` which returns one of the
Grid subclasses defined in `intgen.grid.base`.
"""
from __future__ import annotations

from typing import Optional, Any
import netCDF4

from .base import ModelLevelGrid, IsobaricGrid, SurfaceGrid
import numpy as np
from intgen.utils import debug


def detect_grid_era5(filename: Optional[str] = None, dataset: Optional[Any] = None):
    """
    ERA5-specific detector: prefer filename cues ('.ml.','.pl.','.sfc.','invariant')
    and fall back to dataset inspection. Detection rules:

    - If filename contains '.ml.' -> ModelLevelGrid
    - If filename contains '.pl.' -> IsobaricGrid
    - If 'half_level' variable present -> ModelLevelGrid
    - If 'level' present: use level count heuristic (>=100 -> model-level,
      <=60 -> isobaric)
    - Otherwise, inspect latitude/longitude dimension sizes as a final cue
      (historical ERA5 layouts: model-level lat=640 lon=1280, isobaric
      lat=721 lon=1440).
    """
    if filename:
        base = filename.lower()
        if ".ml." in base or ".oper.an.ml" in base:
            return ModelLevelGrid()
        if ".pl." in base or ".oper.an.pl" in base:
            return IsobaricGrid()
        if ".sfc." in base or ".oper.an.sfc" in base:
            return SurfaceGrid()
        if ".invariant." in base:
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
                debug("detect_grid_era5: detected 'half_level' -> ModelLevelGrid")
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
                    debug("detect_grid_era5: level count = {}", num_levels)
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
            debug("detect_grid_era5: lat_len={}, lon_len={}", latitude_count, longitude_count)

            # Heuristic mapping observed in ERA5 archives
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
