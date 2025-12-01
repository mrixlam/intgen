"""Intermediate field plotting convenience class."""
from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional

from .base import BaseVisualizer, convert_to_float, SENTINEL_THRESHOLD
from .process_int import IntermediateProcessor

try:
    import cartopy.crs as ccrs
except Exception:
    ccrs = None


class IntermediatePlotter(BaseVisualizer):
    """Plot a single intermediate field using a consistent API.

    Methods
    - plot(arr, header, outdir, fname, cmap=None, vmin=None, vmax=None)
    """

    def plot(self, arr: np.ndarray, header: dict, outdir: str, fname: str, cmap: str = "RdBu_r", vmin: Optional[float] = None, vmax: Optional[float] = None) -> str:
        os.makedirs(outdir, exist_ok=True)
        extent = None
        dlon = convert_to_float(header.get("delta_longitude"))
        dlat = convert_to_float(header.get("delta_latitude"))
        slon = convert_to_float(header.get("startlon"))
        slat = convert_to_float(header.get("startlat"))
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
            try:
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

                mesh = ax.pcolormesh(lon_edges, lat_edges, arr, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", transform=ccrs.PlateCarree())
                self._safe_coastlines(ax)
                self._safe_set_extent(ax, [lon_edges[0], lon_edges[-1], lat_edges[0], lat_edges[-1]], dlon=dlon, dlat=dlat)
                cbar = fig.colorbar(mesh, orientation="horizontal", fraction=0.046, pad=0.06, ax=ax)
                cbar.set_label(header.get("units", ""))
            except Exception:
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

    def process_file(self, path: str, outdir: str, cmap: str = 'viridis', show: bool = False, mask_sentinel: bool = True):
        """Process an intermediate file and plot all fields to `outdir` using `plot`.

        Delegates file reading/parsing to `IntermediateProcessor.iterate_fields`.
        """
        count = 0
        proc = IntermediateProcessor()
        for arr, header in proc.iterate_fields(path, mask_sentinel=mask_sentinel):
            safe_field = str(header.get('field', 'FIELD')).replace(' ', '_')
            safe_date = str(header.get('hdate', '')).replace(':', '_')
            fname = f"{safe_field}_{safe_date}_lvl{int(header.get('xlvl', 0))}"
            self.plot(arr, header, outdir, fname, cmap=cmap)
            count += 1
        return count
