#!/usr/bin/env python3

"""
IntGen Grid Management Module: Base Classes and Grid Detection Logic

This module defines the foundational classes for grid management in the IntGen framework, including the base `Grid` class and specific grid types such as `ModelLevelGrid`, `IsobaricGrid`, and `SurfaceGrid`. It also includes a utility function for detecting the type of grid based on input data. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Any

import numpy as np


@dataclass
class Grid:
    """ Base class for grid descriptors. This class provides common interfaces for grid types and serves as a parent for specific grid flavors. """
    name: str = "base"

    def has_levels(self: "Grid") -> bool:
        """
        This method indicates whether the grid supports vertical levels. By default, the base grid does not support levels, and specific grid types should override this method to indicate their capabilities. 

        Parameters:
            None

        Returns:
            bool: `True` if the grid supports vertical levels, `False` otherwise. 
        """
        return False

    def get_levels(self: "Grid", 
                   dataset: Any) -> Optional[np.ndarray]:
        """
        This method attempts to extract vertical level coordinates from the provided dataset. The base implementation returns `None`, indicating that no levels are available. Specific grid types that support levels should override this method to implement the logic for extracting level information from the dataset. 

        Parameters:
            dataset (Any): An open netCDF4 `Dataset` or any object that exposes a `variables` mapping from which level information can be extracted.

        Returns:
            Optional[np.ndarray]: 1-D levels array or `None`.
        """
        return None

    def get_lat_lon(self: "Grid", 
                    dataset: Any) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        This method attempts to extract latitude and longitude coordinates from the provided dataset. It looks for common variable names associated with latitude and longitude (for example, `latitude`, `lat`, `longitude`, `lon`) and returns 1-D numpy arrays if found. If the coordinates are not found or are not 1-D, the method returns `None` for that coordinate. This method provides a generic way to access spatial coordinates across different grid types. 

        Parameters:
            dataset (Any): An open netCDF4 `Dataset` or any object that exposes a `variables` mapping from which latitude and longitude information can be extracted. 

        Returns:
            Tuple[Optional[np.ndarray], Optional[np.ndarray]]: A tuple containing the latitude and longitude arrays, or `None` for each if not found or not 1-D. 
        """
        lat_names = ["latitude", "lat", "latitudes"]
        lon_names = ["longitude", "lon", "longitudes", "longitude0"]

        latitude_var = None
        longitude_var = None

        for n in lat_names:
            if n in getattr(dataset, "variables", {}):
                latitude_var = dataset.variables[n]
                break

        for n in lon_names:
            if n in getattr(dataset, "variables", {}):
                longitude_var = dataset.variables[n]
                break

        try:
            if latitude_var is not None:
                latitudes = np.asarray(latitude_var[:])
            else:
                latitudes = None
        except Exception:
            latitudes = None

        try:
            if longitude_var is not None:
                longitudes = np.asarray(longitude_var[:])
            else:
                longitudes = None
        except Exception:
            longitudes = None

        # Prefer 1-D coordinates; if 2-D (curvilinear) return Nones
        if latitudes is not None and getattr(latitudes, "ndim", 0) != 1:
            latitudes = None
        if longitudes is not None and getattr(longitudes, "ndim", 0) != 1:
            longitudes = None

        return latitudes, longitudes


@dataclass
class ModelLevelGrid(Grid):
    """Generate a grid descriptor for model-level data."""

    name: str = "model_level"
    # Additional metadata for model-level grids. `is_gaussian` indicates
    # the source model used a Gaussian grid that was transformed by NCAR
    # DSS into a regular lat/lon array (for example N320 -> 1280x640).
    is_gaussian: bool = False
    source_grid_name: Optional[str] = None
    native_shape: Optional[Tuple[int, int]] = None

    def has_levels(self: "ModelLevelGrid") -> bool:
        """
        This method indicates that model-level grids support vertical levels, which are typically represented by the `half_level` or `level` variables in the dataset. 

        Parameters:
            None 

        Returns:
            bool: Always `True` for model-level grids.
        """
        return True

    def get_levels(self: "ModelLevelGrid", 
                   dataset: Any) -> Optional[np.ndarray]:
        """
        This method attempts to extract model-level coordinates from the provided dataset. It looks for common variable names associated with model levels, such as `half_level` or `level`, and returns a 1-D numpy array if found. If neither variable is found or if an error occurs during extraction, the method returns `None`. This allows callers to access model-level vertical coordinates when available. 

        Parameters:
            dataset (Any): An open netCDF4 `Dataset` or any object that exposes a `variables` mapping from which model-level information can be extracted. 

        Returns:
            Optional[np.ndarray]: 1-D array of model levels or `None`. 
        """
        for key in ("half_level", "level"):
            if key in getattr(dataset, "variables", {}):
                try:
                    return np.asarray(dataset.variables[key][:])
                except Exception:
                    continue
        return None


@dataclass
class IsobaricGrid(Grid):
    name: str = "isobaric"

    def has_levels(self: "IsobaricGrid") -> bool:
        """
        This method indicates that isobaric grids support vertical levels, which are typically represented by the `level` variable in the dataset. Isobaric grids are designed to represent data on constant pressure surfaces, so the presence of vertical levels is a fundamental characteristic. 

        Parameters:
            None

        Returns:
            bool: Always `True` for isobaric grids. 
        """
        return True

    def get_levels(self: "IsobaricGrid", 
                   dataset: Any) -> Optional[np.ndarray]:
        """
        This method attempts to extract isobaric level coordinates from the provided dataset. It looks for the `level` variable, which is commonly used to represent pressure levels in isobaric grids. If the `level` variable is found and can be successfully extracted as a 1-D numpy array, it is returned. If the variable is not found or if an error occurs during extraction, the method returns `None`. This allows callers to access pressure level coordinates when available in isobaric datasets. 

        Parameters:
            dataset (Any): An open netCDF4 `Dataset` or any object that exposes a `variables` mapping from which isobaric level information can be extracted. 

        Returns:
            Optional[np.ndarray]: 1-D array of isobaric levels or `None`. 
        """
        if "level" in getattr(dataset, "variables", {}):
            try:
                return np.asarray(dataset.variables["level"][:])
            except Exception:
                return None
        return None


@dataclass
class SurfaceGrid(Grid):
    """ Generate a grid descriptor for surface data. """

    name: str = "surface"

    def has_levels(self: "SurfaceGrid") -> bool:
        """
        This method indicates that surface grids do not support vertical levels, as they are designed to represent data at the Earth's surface. Surface grids typically lack vertical coordinate information, and any attempt to access levels should return `None`. 

        Parameters:
            None

        Returns:
            bool: Always `False` for surface grids. 
        """
        return False


def detect_grid(filename: Optional[str] = None, 
                dataset: Optional[Any] = None, 
                product: Optional[str] = None) -> Grid:
    """
    This function attempts to detect the appropriate grid type based on the provided inputs. It first tries to use product-specific detection logic if a product hint is available (either from the filename or explicitly provided). If a product-specific detector is found and returns a valid `Grid` instance, that instance is returned. If no product-specific detector is available or if it fails to return a valid grid, the function falls back to generic heuristics based on filename cues (for example, looking for substrings like `.ml.`, `.pl.`, or `.sfc.`). If no specific cues are found, it defaults to returning a conservative `SurfaceGrid` instance. This approach allows for flexible and extensible grid detection while providing reasonable defaults when specific information is not available. 

    Parameters:
        filename (Optional[str]): The name of the file being processed, which may contain cues about the grid type. 
        dataset (Optional[Any]): An open netCDF4 `Dataset` or any object that exposes a `variables` mapping, which can be used by product-specific detectors to extract grid information. 
        product (Optional[str]): An explicit hint about the data product (for example, 'ecmwf', 'gfs', 'era5'), which can trigger product-specific detection logic. 

    Returns:
        Grid: An instance of a `Grid` subclass that best matches the detected grid type based on the provided inputs. 
    """
    # Try product-specific detector when available
    if product is None and filename:
        low = filename.lower()
        if 'e5.' in low or 'e5.oper' in low or 'era5' in low or 'ifs' in low:
            product = 'ecmwf'
        elif 'gfs.' in low or 'gfs.0p25' in low:
            product = 'gfs'

    if product is not None:
        # Normalize legacy product name 'era5' to the generic 'ecmwf' detector
        if product == 'era5' or product == 'ifs':
            product = 'ecmwf'
        try:
            module = __import__(f"intgen.grid.{product}", fromlist=["*"])
            detect = getattr(module, f"detect_grid_{product}", None)
            if callable(detect):
                # Call the product-specific detector and validate the result
                maybe = detect(filename, dataset)  # type: ignore[misc]
                if isinstance(maybe, Grid):
                    return maybe
                # If the detector returned something unexpected, fall
                # through to the generic heuristics below rather than
                # returning an incompatible object.
        except Exception:
            # Fall through to the generic heuristics below
            pass

    # Generic fallback heuristics (product-agnostic)
    if filename:
        base = filename.lower()
        if ".ml." in base or ".oper.an.ml" in base:
            return ModelLevelGrid()
        if ".pl." in base or ".oper.an.pl" in base:
            return IsobaricGrid()
        if ".sfc." in base or ".oper.an.sfc" in base:
            return SurfaceGrid()
    # When no product-specific detector is available and filename cues
    # did not match, fall back to a conservative surface grid. Product
    # specific detectors (for example `intgen.grid.ecmwf`) should inspect
    # dataset variables such as `half_level` or `level` to distinguish
    # model-level vs isobaric layouts.
    return SurfaceGrid()
