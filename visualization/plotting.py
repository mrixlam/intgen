#!/usr/bin/env python3

"""Simple class-based plotting helpers for intgen.

This module provides a lightweight plotting API used by the existing
`scripts/plot_intermediate.py` and `scripts/plot_diff.py` scripts. The
implementation is intentionally small and defensive: cartopy is used when
available, numeric header values are handled safely, and plotting falls back
to `matplotlib.pyplot.imshow` when needed.

Classes
- BaseVisualizer: utility methods for axes handling, extent calculation,
  and safe cartopy calls.
- IntermediatePlotter: high-level plotting for a single intermediate field.
- DiffPlotter: plotting differences between intermediate and NetCDF arrays.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple
import os
import numpy as np
import matplotlib.pyplot as plt

try:
    import cartopy.crs as ccrs
except Exception:
    ccrs = None


SENTINEL_THRESHOLD = 1e10


def _to_float(input_value: Any) -> Optional[float]:
    """
    Safely convert a value to float, returning None on failure.

    Attempts to coerce the input to a Python `float`. If the value is
    `None` or cannot be converted, the function returns `None`. This helper
    centralizes tolerant numeric conversion used by plotting helpers.

    Parameters:
        input_value (Any): Input value to convert to float.

    Returns:
        Optional[float]: Converted float value, or `None` if conversion failed.
    """
    try:
        if input_value is None:
            return None
        return float(input_value)
    except Exception:
        return None


class BaseVisualizer:
    """Base helper with safe axes and extent operations.

    Subclasses can call `self._safe_set_extent(ax, extent, dlon=None, dlat=None)`
    and `self._safe_coastlines(ax)` to perform cartopy-aware operations.
    """

    def __init__(self: "BaseVisualizer", 
                 figsize: Tuple[int, int] = (10, 6)) -> None:
        self.figsize = figsize

    def _create_figure(self: "BaseVisualizer", 
                       use_cartopy: bool = True) -> Tuple[Any, Any]:
        """
        Create a matplotlib figure and axes, optionally using Cartopy projection.

        This helper creates a new `matplotlib` figure sized from the
        visualizer and returns the figure and axes pair. When `use_cartopy`
        is True and Cartopy is available, the axes will be created with a
        PlateCarree projection to enable geographic plotting. Callers should
        treat the returned axes as the primary plotting target.

        Parameters:
            use_cartopy (bool): Whether to create axes with a Cartopy projection when available.

        Returns:
            Tuple[Any, Any]: `(fig, ax)` pair where `fig` is the Figure and `ax` is the Axes object.
        """
        if use_cartopy and ccrs is not None:
            fig, ax = plt.subplots(figsize=self.figsize, subplot_kw={"projection": ccrs.PlateCarree()})
        else:
            fig, ax = plt.subplots(figsize=self.figsize)
        return fig, ax

    def _safe_coastlines(self: "BaseVisualizer", 
                         ax: Any) -> None:
        """
        Safely draw coastlines on an axes if supported by the projection.

        Attempts to call `ax.coastlines()` and tolerates the different
        signatures that Cartopy may provide. Any exceptions raised while
        drawing coastlines are caught and suppressed to avoid breaking the
        main plotting flow in environments without Cartopy support.

        Parameters:
            ax (Any): The axes object to draw coastlines on.

        Returns:
            None
        """
        coastlines_method = getattr(ax, "coastlines", None)
        if callable(coastlines_method):
            try:
                coastlines_method(resolution="110m")
            except TypeError:
                try:
                    coastlines_method()
                except Exception:
                    pass
            except Exception:
                pass

    def _safe_set_extent(self: "BaseVisualizer", 
                         ax: Any, 
                         extent: Sequence[float], 
                         dlon: Optional[float] = None, 
                         dlat: Optional[float] = None) -> None:
        """
        Safely set the map extent on an axes, expanding degenerate ranges.

        Ensures `ax.set_extent` is only called when available, and expands
        zero-width longitude/latitude ranges using the provided grid spacing
        (`dlon`, `dlat`) or a small fallback epsilon. This avoids errors when
        plotting single-column/row grids and produces a visible area for display.

        Parameters:
            ax (Any): The axes object to set extent on.
            extent (Sequence[float]): Tuple (xmin, xmax, ymin, ymax) describing the geographic extent.
            dlon (Optional[float]): Grid spacing in longitude degrees, if known.
            dlat (Optional[float]): Grid spacing in latitude degrees, if known.

        Returns:
            None
        """
        set_extent_fn = getattr(ax, "set_extent", None)
        if not callable(set_extent_fn):
            return
        try:
            west_bound, east_bound, south_bound, north_bound = map(float, extent)
        except Exception:
            return

        try:
            longitude_expansion_epsilon = float(abs(dlon)) if (dlon is not None and not np.isnan(dlon) and abs(dlon) > 0) else 0.01
        except Exception:
            longitude_expansion_epsilon = 0.01
        try:
            latitude_expansion_epsilon = float(abs(dlat)) if (dlat is not None and not np.isnan(dlat) and abs(dlat) > 0) else 0.01
        except Exception:
            latitude_expansion_epsilon = 0.01

        if abs(east_bound - west_bound) < 1e-9:
            expansion_amount = max(longitude_expansion_epsilon * 0.5, 0.005)
            west_bound -= expansion_amount
            east_bound += expansion_amount
        if abs(north_bound - south_bound) < 1e-9:
            expansion_amount = max(latitude_expansion_epsilon * 0.5, 0.005)
            south_bound -= expansion_amount
            north_bound += expansion_amount

        try:
            if ccrs is not None:
                try:
                    set_extent_fn([west_bound, east_bound, south_bound, north_bound], crs=ccrs.PlateCarree())
                except TypeError:
                    set_extent_fn([west_bound, east_bound, south_bound, north_bound])
            else:
                set_extent_fn([west_bound, east_bound, south_bound, north_bound])
        except Exception:
            pass


class IntermediatePlotter(BaseVisualizer):
    """Plot a single intermediate field using a consistent API.

    Methods
    - plot(arr, header, outdir, fname, cmap=None, vmin=None, vmax=None)
    """

    def plot(self: "IntermediatePlotter", 
             arr: np.ndarray, 
             header: dict, 
             outdir: str, 
             fname: str, 
             cmap: str = "RdBu_r", 
             vmin: Optional[float] = None, 
             vmax: Optional[float] = None) -> str:
        """
        Render a single intermediate field to a PNG file.

        This method creates a figure and draws the provided 2D array using
        either Cartopy (with pcolormesh) when geographic extent information
        is available, or `imshow` as a fallback. It writes a colorbar labeled
        with the variable units, performs layout adjustments and saves the
        resulting image into `outdir` under a safe filename derived from `fname`.

        Parameters:
            arr (np.ndarray): 2-D array of field values (ny x nx).
            header (dict): Parsed intermediate header containing grid and metadata keys.
            outdir (str): Directory to write the output PNG file.
            fname (str): Base filename (title) to use for the output image.
            cmap (str): Matplotlib colormap name to use for rendering.
            vmin (Optional[float]): Lower bound for color scaling.
            vmax (Optional[float]): Upper bound for color scaling.

        Returns:
            str: Path to the saved PNG file.
        """
        os.makedirs(outdir, exist_ok=True)
        extent = None
        delta_longitude_degrees = _to_float(header.get("delta_longitude"))
        delta_latitude_degrees = _to_float(header.get("delta_latitude"))
        start_longitude = _to_float(header.get("startlon"))
        start_latitude = _to_float(header.get("startlat"))
        nx = int(header.get("nx") or arr.shape[1])
        ny = int(header.get("ny") or arr.shape[0])

        if start_longitude is not None and start_latitude is not None and delta_longitude_degrees is not None and delta_latitude_degrees is not None:
            startloc = header.get("startloc")
            if startloc and startloc.upper().startswith("SW"):
                west_edge = start_longitude
                east_edge = start_longitude + delta_longitude_degrees * nx
                south_edge = start_latitude
                north_edge = start_latitude + delta_latitude_degrees * ny
            else:
                west_edge = start_longitude - 0.5 * delta_longitude_degrees
                east_edge = start_longitude + (nx - 0.5) * delta_longitude_degrees
                south_edge = start_latitude - 0.5 * delta_latitude_degrees
                north_edge = start_latitude + (ny - 0.5) * delta_latitude_degrees
            lat_min, lat_max = (south_edge, north_edge) if south_edge <= north_edge else (north_edge, south_edge)
            extent = (west_edge, east_edge, lat_min, lat_max)

        use_cartopy = (extent is not None and ccrs is not None)
        fig, ax = self._create_figure(use_cartopy=use_cartopy)

        if use_cartopy:
            # cell-edge arrays and reordering handled by caller when needed; here we
            # simply use pcolormesh if we have extent and cartopy.
            try:
                # build simple edges
                if header.get("startloc") and header.get("startloc").upper().startswith("SW"):
                    lon_edges = start_longitude + delta_longitude_degrees * np.arange(0, nx + 1)
                    lat_edges = start_latitude + delta_latitude_degrees * np.arange(0, ny + 1)
                else:
                    lon_edges = (start_longitude - 0.5 * delta_longitude_degrees) + delta_longitude_degrees * np.arange(0, nx + 1)
                    lat_edges = (start_latitude - 0.5 * delta_latitude_degrees) + delta_latitude_degrees * np.arange(0, ny + 1)
                pcolormesh_artist = ax.pcolormesh(lon_edges, lat_edges, arr, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", transform=ccrs.PlateCarree())
                self._safe_coastlines(ax)
                self._safe_set_extent(ax, [lon_edges[0], lon_edges[-1], lat_edges[0], lat_edges[-1]], dlon=delta_longitude_degrees, dlat=delta_latitude_degrees)
                colorbar = fig.colorbar(pcolormesh_artist, orientation="horizontal", fraction=0.046, pad=0.06, ax=ax)
                colorbar.set_label(header.get("units", ""))
            except Exception:
                # fallback to imshow
                imshow_artist = ax.imshow(arr, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, extent=extent)
                colorbar = fig.colorbar(imshow_artist, orientation="horizontal", fraction=0.046, pad=0.06, ax=ax)
                colorbar.set_label(header.get("units", ""))
        else:
            imshow_artist = ax.imshow(arr, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, extent=extent)
            colorbar = fig.colorbar(imshow_artist, orientation="horizontal", fraction=0.046, pad=0.06, ax=ax)
            colorbar.set_label(header.get("units", ""))

        ax.set_title(fname)
        output_file_path = os.path.join(outdir, fname.replace(" ", "_") + ".png")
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
        plt.savefig(output_file_path, dpi=150)
        plt.close()
        return output_file_path


class DiffPlotter(BaseVisualizer):
    """Plot the difference between intermediate and NetCDF arrays.

    Methods
    - plot(arr_int, arr_nc, header, outdir, fname)
    """

    def plot(self: "DiffPlotter", 
             arr_int: np.ndarray, 
             arr_nc: np.ndarray, 
             header: dict, 
             outdir: str, 
             fname: str, ) -> str:
        """
        Plot the difference between an intermediate array and a NetCDF array.

        Computes `arr_int - arr_nc`, masks sentinel values, and renders the
        difference using either Cartopy-aware `pcolormesh` (with latitude/longitude
        edges) or `imshow` as a fallback. The generated image is saved to
        `outdir` with `_diff` appended to the filename.

        Parameters:
            arr_int (np.ndarray): Intermediate-file 2-D array (ny x nx).
            arr_nc (np.ndarray): NetCDF 2-D array aligned to `arr_int`.
            header (dict): Parsed intermediate header for extent/units.
            outdir (str): Directory where the diff image will be saved.
            fname (str): Base filename (title) for the output image.

        Returns:
            str: Path to the saved diff PNG file.
        """
        os.makedirs(outdir, exist_ok=True)
        difference_array = arr_int - arr_nc
        if SENTINEL_THRESHOLD is not None:
            difference_array = difference_array.copy()
            difference_array[np.abs(arr_int) > SENTINEL_THRESHOLD] = np.nan
            difference_array[np.abs(arr_nc) > SENTINEL_THRESHOLD] = np.nan

        # Determine extent similar to IntermediatePlotter
        delta_longitude_degrees = _to_float(header.get("delta_longitude"))
        delta_latitude_degrees = _to_float(header.get("delta_latitude"))
        start_longitude = _to_float(header.get("startlon"))
        start_latitude = _to_float(header.get("startlat"))
        nx = int(header.get("nx") or difference_array.shape[1])
        ny = int(header.get("ny") or difference_array.shape[0])

        extent = None
        if start_longitude is not None and start_latitude is not None and delta_longitude_degrees is not None and delta_latitude_degrees is not None:
            startloc = header.get("startloc")
            if startloc and startloc.upper().startswith("SW"):
                west_edge = start_longitude
                east_edge = start_longitude + delta_longitude_degrees * nx
                south_edge = start_latitude
                north_edge = start_latitude + delta_latitude_degrees * ny
            else:
                west_edge = start_longitude - 0.5 * delta_longitude_degrees
                east_edge = start_longitude + (nx - 0.5) * delta_longitude_degrees
                south_edge = start_latitude - 0.5 * delta_latitude_degrees
                north_edge = start_latitude + (ny - 0.5) * delta_latitude_degrees
            lat_min, lat_max = (south_edge, north_edge) if south_edge <= north_edge else (north_edge, south_edge)
            extent = (west_edge, east_edge, lat_min, lat_max)

        use_cartopy = (extent is not None and ccrs is not None)
        fig, ax = self._create_figure(use_cartopy=use_cartopy)

        if use_cartopy:
            try:
                if header.get("startloc") and header.get("startloc").upper().startswith("SW"):
                    lon_edges = start_longitude + delta_longitude_degrees * np.arange(0, nx + 1)
                    lat_edges = start_latitude + delta_latitude_degrees * np.arange(0, ny + 1)
                else:
                    lon_edges = (start_longitude - 0.5 * delta_longitude_degrees) + delta_longitude_degrees * np.arange(0, nx + 1)
                    lat_edges = (start_latitude - 0.5 * delta_latitude_degrees) + delta_latitude_degrees * np.arange(0, ny + 1)

                # reorder longitudes to be monotonic if needed
                longitude_cell_centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])
                longitude_centers_normalized = ((longitude_cell_centers + 180.0) % 360.0) - 180.0
                sorted_longitude_indices = np.argsort(longitude_centers_normalized)
                longitude_centers_sorted = longitude_centers_normalized[sorted_longitude_indices]
                longitude_edges_sorted = np.concatenate([longitude_centers_sorted - 0.5 * delta_longitude_degrees, [longitude_centers_sorted[-1] + 0.5 * delta_longitude_degrees]])

                if lat_edges[0] > lat_edges[-1]:
                    latitude_edges_sorted = lat_edges[::-1]
                    diff_reoriented = difference_array[::-1, :]
                else:
                    latitude_edges_sorted = lat_edges
                    diff_reoriented = difference_array

                diff_reoriented = diff_reoriented[:, sorted_longitude_indices]
                pcolormesh_artist = ax.pcolormesh(longitude_edges_sorted, latitude_edges_sorted, diff_reoriented, cmap="RdBu_r", shading="auto", transform=ccrs.PlateCarree())
                self._safe_coastlines(ax)
                self._safe_set_extent(ax, [longitude_edges_sorted[0], longitude_edges_sorted[-1], latitude_edges_sorted[0], latitude_edges_sorted[-1]], dlon=delta_longitude_degrees, dlat=delta_latitude_degrees)
                colorbar = fig.colorbar(pcolormesh_artist, orientation="horizontal", fraction=0.046, pad=0.06, ax=ax)
                colorbar.set_label(header.get("units", ""))
            except Exception:
                imshow_artist = ax.imshow(difference_array, origin="lower", cmap="RdBu_r", extent=extent)
                colorbar = fig.colorbar(imshow_artist, orientation="horizontal", fraction=0.046, pad=0.06, ax=ax)
                colorbar.set_label(header.get("units", ""))
        else:
            imshow_artist = ax.imshow(difference_array, origin="lower", cmap="RdBu_r", extent=extent)
            colorbar = fig.colorbar(imshow_artist, orientation="horizontal", fraction=0.046, pad=0.06, ax=ax)
            colorbar.set_label(header.get("units", ""))

        ax.set_title(fname)
        output_file_path = os.path.join(outdir, fname.replace(" ", "_") + "_diff.png")
        try:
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
        plt.savefig(output_file_path, dpi=150)
        plt.close()
        return output_file_path
