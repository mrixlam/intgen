"""Difference plotting convenience class."""
from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional

from .base import BaseVisualizer, convert_to_float, SENTINEL_THRESHOLD

try:
    import cartopy.crs as ccrs
except Exception:
    ccrs = None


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
        dlon = convert_to_float(header.get("delta_longitude"))
        dlat = convert_to_float(header.get("delta_latitude"))
        slon = convert_to_float(header.get("startlon"))
        slat = convert_to_float(header.get("startlat"))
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
                # static type-checkers may not infer that dlon/dlat/slon/slat are
                # non-None here because we entered the `use_cartopy` branch only
                # when extent was computed. Make that explicit for the checker
                # and convert to plain floats for arithmetic.
                assert slon is not None and dlon is not None and slat is not None and dlat is not None and ccrs is not None
                slon_f = float(slon)
                slat_f = float(slat)
                dlon_f = float(dlon)
                dlat_f = float(dlat)

                startloc = header.get("startloc") or ""
                if startloc.upper().startswith("SW"):
                    lon_edges = slon_f + dlon_f * np.arange(0, nx + 1)
                    lat_edges = slat_f + dlat_f * np.arange(0, ny + 1)
                else:
                    lon_edges = (slon_f - 0.5 * dlon_f) + dlon_f * np.arange(0, nx + 1)
                    lat_edges = (slat_f - 0.5 * dlat_f) + dlat_f * np.arange(0, ny + 1)

                # reorder longitudes to be monotonic if needed
                lon_centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])
                lon_centers_mod = ((lon_centers + 180.0) % 360.0) - 180.0
                order = np.argsort(lon_centers_mod)
                lon_centers_sorted = lon_centers_mod[order]
                lon_edges_sorted = np.concatenate([lon_centers_sorted - 0.5 * dlon_f, [lon_centers_sorted[-1] + 0.5 * dlon_f]])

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
