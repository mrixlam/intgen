"""
Grid detection and helpers for ERA5/IFS input files.

This module provides lightweight classes representing common input
grid flavors (model-level, isobaric/pressure-level, surface/invariant)
and a `detect_grid` helper that inspects filenames and opened
`netCDF4.Dataset` objects to return the best matching `Grid` instance.

The goal is to centralize dataset inspection logic so consumers (such
as the processor) can request coordinates and level arrays in a
consistent way regardless of file layout differences.
"""
from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import Optional, Tuple, Sequence, Any

import numpy as np


@dataclass
class Grid:
    """
    Base class for grid descriptors.

    Attributes:
        name: short name for the grid flavor
    """
    name: str = "base"

    def has_levels(self) -> bool:
        return False

    def get_levels(self, dataset: Any) -> Optional[np.ndarray]:
        return None

    def get_lat_lon(self, dataset: Any) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Attempt to extract 1-D latitude and longitude coordinate arrays
        from the provided netCDF `ds`. Implementations should prefer
        common variable names but fall back to searching available
        variables when necessary. Return a tuple `(lats, lons)` where
        each element is either a 1-D numpy array or `None`.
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
    name: str = "model_level"
    # Additional metadata for model-level grids. `is_gaussian` indicates
    # the source model used a Gaussian grid that was transformed by NCAR
    # DSS into a regular lat/lon array (for example N320 -> 1280x640).
    is_gaussian: bool = False
    source_grid_name: Optional[str] = None
    native_shape: Optional[Tuple[int, int]] = None

    def has_levels(self) -> bool:
        return True

    def get_levels(self, dataset: Any) -> Optional[np.ndarray]:
        # Model-level files often have 'half_level' or 'level' variables;
        # prefer 'half_level' if present, otherwise 'level'. Return as
        # numpy array (no unit conversion performed here).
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

    def has_levels(self) -> bool:
        return True

    def get_levels(self, dataset: Any) -> Optional[np.ndarray]:
        # Pressure-level files typically expose 'level' with pressure
        # values; return the numeric array. Caller is responsible for
        # converting to Pa if needed.
        if "level" in getattr(dataset, "variables", {}):
            try:
                return np.asarray(dataset.variables["level"][:])
            except Exception:
                return None
        return None


@dataclass
class SurfaceGrid(Grid):
    name: str = "surface"

    def has_levels(self) -> bool:
        return False


def detect_grid(filename: Optional[str] = None, dataset: Optional[Any] = None, product: Optional[str] = None) -> Grid:
    """
    Generic grid detection entrypoint. This function is deliberately
    product-agnostic: when a `product` hint is provided (for example
    `'era5'`) the function will delegate to a product-specific
    detector implemented in `intgen.grid.<product>`. If no product is
    supplied the routine will attempt a best-effort inference using
    filename cues and dataset inspection.

    Parameters:
        filename: optional filename string used for filename-based cues.
        ds: optional opened netCDF dataset used for inspecting variables.
        product: optional product hint (e.g. 'era5').

    Returns a `Grid` instance appropriate for the input.
    """
    # Try product-specific detector when available
    if product is None and filename:
        low = filename.lower()
        if 'e5.' in low or 'e5.oper' in low or 'era5' in low:
            product = 'era5'

    if product is not None:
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
        if ".invariant." in base:
            return SurfaceGrid()

    # When no product-specific detector is available and filename cues
    # did not match, fall back to a conservative surface grid. Product
    # specific detectors (for example `intgen.grid.era5`) should inspect
    # dataset variables such as `half_level` or `level` to distinguish
    # model-level vs isobaric layouts.
    return SurfaceGrid()
