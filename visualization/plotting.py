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

from intgen.core.regrid import SciPyRegridder

SENTINEL_THRESHOLD = 1e10


def _to_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


class BaseVisualizer:
    """Base helper with safe axes and extent operations.

    Subclasses can call `self._safe_set_extent(ax, extent, dlon=None, dlat=None)`
    and `self._safe_coastlines(ax)` to perform cartopy-aware operations.
    """

    def __init__(self, figsize: Tuple[int, int] = (10, 6)) -> None:
        self.figsize = figsize

    def _create_figure(self, use_cartopy: bool = True):
        if use_cartopy and ccrs is not None:
            fig, ax = plt.subplots(figsize=self.figsize, subplot_kw={"projection": ccrs.PlateCarree()})
        else:
            fig, ax = plt.subplots(figsize=self.figsize)
        return fig, ax

    def _safe_coastlines(self, ax: Any) -> None:
        fn = getattr(ax, "coastlines", None)
        if callable(fn):
            try:
                fn(resolution="110m")
            except TypeError:
                try:
                    fn()
                except Exception:
                    pass
            except Exception:
                pass

    def _safe_set_extent(self, ax: Any, extent: Sequence[float], dlon: Optional[float] = None, dlat: Optional[float] = None) -> None:
        """Safely call `ax.set_extent`, expanding degenerate extents.

        extent is (xmin, xmax, ymin, ymax). If ranges are degenerate expand
        them slightly using grid spacing when available or a small fallback.
        """
        set_ext = getattr(ax, "set_extent", None)
        if not callable(set_ext):
            return
        try:
            xmin, xmax, ymin, ymax = map(float, extent)
        except Exception:
            return

        try:
            grid_eps_lon = float(abs(dlon)) if (dlon is not None and not np.isnan(dlon) and abs(dlon) > 0) else 0.01
        except Exception:
            grid_eps_lon = 0.01
        try:
            grid_eps_lat = float(abs(dlat)) if (dlat is not None and not np.isnan(dlat) and abs(dlat) > 0) else 0.01
        except Exception:
            grid_eps_lat = 0.01

        if abs(xmax - xmin) < 1e-9:
            expand = max(grid_eps_lon * 0.5, 0.005)
            xmin -= expand
            xmax += expand
        if abs(ymax - ymin) < 1e-9:
            expand = max(grid_eps_lat * 0.5, 0.005)
            ymin -= expand
            ymax += expand

        try:
            if ccrs is not None:
                try:
                    set_ext([xmin, xmax, ymin, ymax], crs=ccrs.PlateCarree())
                except TypeError:
                    set_ext([xmin, xmax, ymin, ymax])
            else:
                set_ext([xmin, xmax, ymin, ymax])
        except Exception:
            pass


class IntermediatePlotter(BaseVisualizer):
    """Plot a single intermediate field using a consistent API.

    Methods
    - plot(arr, header, outdir, fname, cmap=None, vmin=None, vmax=None)
    """

    def plot(self, arr: np.ndarray, header: dict, outdir: str, fname: str, cmap: str = "RdBu_r", vmin: Optional[float] = None, vmax: Optional[float] = None) -> str:
        os.makedirs(outdir, exist_ok=True)
        extent = None
        dlon = _to_float(header.get("delta_longitude"))
        dlat = _to_float(header.get("delta_latitude"))
        slon = _to_float(header.get("startlon"))
        slat = _to_float(header.get("startlat"))
        nx = int(header.get("nx") or arr.shape[1])
        ny = int(header.get("ny") or arr.shape[0])

        if slon is not None and slat is not None and dlon is not None and dlat is not None:
            startloc = header.get("startloc")
            if startloc and startloc.upper().startswith("SW"):
                lon0 = slon
                lon1 = slon + dlon * nx
                lat0 = slat
                lat1 = slat + dlat * ny
            else:
                lon0 = slon - 0.5 * dlon
                lon1 = slon + (nx - 0.5) * dlon
                lat0 = slat - 0.5 * dlat
                lat1 = slat + (ny - 0.5) * dlat
            lat_min, lat_max = (lat0, lat1) if lat0 <= lat1 else (lat1, lat0)
            extent = (lon0, lon1, lat_min, lat_max)

        use_cartopy = (extent is not None and ccrs is not None)
        fig, ax = self._create_figure(use_cartopy=use_cartopy)

        if use_cartopy:
            # cell-edge arrays and reordering handled by caller when needed; here we
            # simply use pcolormesh if we have extent and cartopy.
            try:
                # build simple edges
                if header.get("startloc") and header.get("startloc").upper().startswith("SW"):
                    lon_edges = slon + dlon * np.arange(0, nx + 1)
                    lat_edges = slat + dlat * np.arange(0, ny + 1)
                else:
                    lon_edges = (slon - 0.5 * dlon) + dlon * np.arange(0, nx + 1)
                    lat_edges = (slat - 0.5 * dlat) + dlat * np.arange(0, ny + 1)
                mesh = ax.pcolormesh(lon_edges, lat_edges, arr, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", transform=ccrs.PlateCarree())
                self._safe_coastlines(ax)
                self._safe_set_extent(ax, [lon_edges[0], lon_edges[-1], lat_edges[0], lat_edges[-1]], dlon=dlon, dlat=dlat)
                cbar = fig.colorbar(mesh, orientation="horizontal", fraction=0.046, pad=0.06, ax=ax)
                cbar.set_label(header.get("units", ""))
            except Exception:
                # fallback to imshow
                im = ax.imshow(arr, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, extent=extent)
                cbar = fig.colorbar(im, orientation="horizontal", fraction=0.046, pad=0.06, ax=ax)
                cbar.set_label(header.get("units", ""))
        else:
            im = ax.imshow(arr, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, extent=extent)
            cbar = fig.colorbar(im, orientation="horizontal", fraction=0.046, pad=0.06, ax=ax)
            cbar.set_label(header.get("units", ""))

        ax.set_title(fname)
        outpath = os.path.join(outdir, fname.replace(" ", "_") + ".png")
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
        plt.savefig(outpath, dpi=150)
        plt.close()
        return outpath


class DiffPlotter(BaseVisualizer):
    """Plot the difference between intermediate and NetCDF arrays.

    Methods
    - plot(arr_int, arr_nc, header, outdir, fname)
    """

    def plot(self, arr_int: np.ndarray, arr_nc: np.ndarray, header: dict, outdir: str, fname: str) -> str:
        os.makedirs(outdir, exist_ok=True)
        diff = arr_int - arr_nc
        if SENTINEL_THRESHOLD is not None:
            diff = diff.copy()
            diff[np.abs(arr_int) > SENTINEL_THRESHOLD] = np.nan
            diff[np.abs(arr_nc) > SENTINEL_THRESHOLD] = np.nan

        # Determine extent similar to IntermediatePlotter
        dlon = _to_float(header.get("delta_longitude"))
        dlat = _to_float(header.get("delta_latitude"))
        slon = _to_float(header.get("startlon"))
        slat = _to_float(header.get("startlat"))
        nx = int(header.get("nx") or diff.shape[1])
        ny = int(header.get("ny") or diff.shape[0])

        extent = None
        if slon is not None and slat is not None and dlon is not None and dlat is not None:
            startloc = header.get("startloc")
            if startloc and startloc.upper().startswith("SW"):
                lon0 = slon
                lon1 = slon + dlon * nx
                lat0 = slat
                lat1 = slat + dlat * ny
            else:
                lon0 = slon - 0.5 * dlon
                lon1 = slon + (nx - 0.5) * dlon
                lat0 = slat - 0.5 * dlat
                lat1 = slat + (ny - 0.5) * dlat
            lat_min, lat_max = (lat0, lat1) if lat0 <= lat1 else (lat1, lat0)
            extent = (lon0, lon1, lat_min, lat_max)

        use_cartopy = (extent is not None and ccrs is not None)
        fig, ax = self._create_figure(use_cartopy=use_cartopy)

        if use_cartopy:
            try:
                if header.get("startloc") and header.get("startloc").upper().startswith("SW"):
                    lon_edges = slon + dlon * np.arange(0, nx + 1)
                    lat_edges = slat + dlat * np.arange(0, ny + 1)
                else:
                    lon_edges = (slon - 0.5 * dlon) + dlon * np.arange(0, nx + 1)
                    lat_edges = (slat - 0.5 * dlat) + dlat * np.arange(0, ny + 1)

                # reorder longitudes to be monotonic if needed
                lon_centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])
                lon_centers_mod = ((lon_centers + 180.0) % 360.0) - 180.0
                order = np.argsort(lon_centers_mod)
                lon_centers_sorted = lon_centers_mod[order]
                lon_edges_sorted = np.concatenate([lon_centers_sorted - 0.5 * dlon, [lon_centers_sorted[-1] + 0.5 * dlon]])

                if lat_edges[0] > lat_edges[-1]:
                    lat_edges_sorted = lat_edges[::-1]
                    diff_reoriented = diff[::-1, :]
                else:
                    lat_edges_sorted = lat_edges
                    diff_reoriented = diff

                diff_reoriented = diff_reoriented[:, order]
                mesh = ax.pcolormesh(lon_edges_sorted, lat_edges_sorted, diff_reoriented, cmap="RdBu_r", shading="auto", transform=ccrs.PlateCarree())
                self._safe_coastlines(ax)
                self._safe_set_extent(ax, [lon_edges_sorted[0], lon_edges_sorted[-1], lat_edges_sorted[0], lat_edges_sorted[-1]], dlon=dlon, dlat=dlat)
                cbar = fig.colorbar(mesh, orientation="horizontal", fraction=0.046, pad=0.06, ax=ax)
                cbar.set_label(header.get("units", ""))
            except Exception:
                im = ax.imshow(diff, origin="lower", cmap="RdBu_r", extent=extent)
                cbar = fig.colorbar(im, orientation="horizontal", fraction=0.046, pad=0.06, ax=ax)
                cbar.set_label(header.get("units", ""))
        else:
            im = ax.imshow(diff, origin="lower", cmap="RdBu_r", extent=extent)
            cbar = fig.colorbar(im, orientation="horizontal", fraction=0.046, pad=0.06, ax=ax)
            cbar.set_label(header.get("units", ""))

        ax.set_title(fname)
        outpath = os.path.join(outdir, fname.replace(" ", "_") + "_diff.png")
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
        plt.savefig(outpath, dpi=150)
        plt.close()
        return outpath
