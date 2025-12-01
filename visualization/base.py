"""Base visualization utilities for intgen.

Holds `BaseVisualizer`, `_to_float` helper and common constants.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import struct
import re

try:
    import cartopy.crs as ccrs
except Exception:
    ccrs = None

SENTINEL_THRESHOLD = 1e10


def convert_to_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


def format_latitude(value: float, _) -> str:
    """Format latitude with one decimal and N/S suffix for tick labels."""
    direction = 'N' if value >= 0 else 'S'
    return f"{abs(value):.1f}°{direction}"


def format_longitude(value: float, _) -> str:
    """Format longitude with one decimal and E/W suffix for tick labels."""
    direction = 'E' if value >= 0 else 'W'
    return f"{abs(value):.1f}°{direction}"


def format_timestamp_yyyymmddThh(ts: Any) -> str:
    """Convert various timestamp strings into `yyyymmddThh`.

    The function handles common formats such as:
    - "2025-01-01_00" -> "20250101T00"
    - "2025-01-01 00:00" -> "20250101T00"
    - "20250101_00" -> "20250101T00"
    - "2025010100" -> "20250101T00"

    Falls back to a conservative safe string by collapsing digits or replacing
    separators when a robust parse isn't possible.
    """
    if not ts:
        return ''
    s = str(ts)
    m = re.search(r"(\d{4})[-]?(\d{2})[-]?(\d{2})[T_\s-]?(\d{2})", s)
    if m:
        return f"{m.group(1)}{m.group(2)}{m.group(3)}T{m.group(4)}"
    m = re.search(r"(\d{8}).*?(\d{2})", s)
    if m:
        return f"{m.group(1)}T{m.group(2)}"
    digits = ''.join(re.findall(r"\d+", s))
    if len(digits) >= 10:
        return digits[:8] + 'T' + digits[8:10]
    if len(digits) >= 8:
        return digits[:8] + 'T00'
    return s.replace(':', '_').replace(' ', '_')


def detect_endian(f) -> str:
    """Detect file endianness by peeking a 4-byte integer header.

    Returns '>' for big-endian or '<' for little-endian. This mirrors the
    behavior used by the intermediate-file processor so plotting scripts
    can heuristically determine byte order from an open file handle.
    """
    cur = f.tell()
    hdr = f.read(4)
    f.seek(cur)
    if not hdr or len(hdr) < 4:
        return '>'
    try:
        be = struct.unpack('>' + 'i', hdr)[0]
        le = struct.unpack('<' + 'i', hdr)[0]
        if 0 < be <= 100:
            return '>'
        if 0 < le <= 100:
            return '<'
    except Exception:
        pass
    return '>'


def read_start_location(p: bytes) -> str:
    """Read the 8-byte start location string from projection payload.

    This was previously defined as a nested function inside `parse_proj`.
    Pulling it to module scope makes it reusable and easier to test.
    """
    try:
        return p[0:8].decode('utf-8', 'replace').rstrip()
    except Exception:
        return ''


def parse_proj(payload: bytes, iproj: int, endian: str = '>') -> dict:
    """Parse projection payload bytes into a descriptive dict.

    Returns a dict with keys such as `startloc`, `startlat`, `startlon`,
    `delta_latitude`, `delta_longitude`, `grid_spacing_x`, `grid_spacing_y`,
    `central_longitude`, `standard_parallel_1`, `standard_parallel_2`,
    `earth_radius`, or `{'raw': payload}` on parse failure.
    """
    if not payload:
        return {}

    vals = {}
    try:
        if iproj in (0, 4):
            if len(payload) < 8 + 5 * 4:
                return {'raw': payload}
            startloc = read_start_location(payload)
            nums = struct.unpack(endian + '5f', payload[8:8 + 5 * 4])
            vals.update(startloc=startloc, startlat=nums[0], startlon=nums[1], delta_latitude=nums[2], delta_longitude=nums[3], earth_radius=nums[4])
        elif iproj == 3:
            if len(payload) < 8 + 6 * 4:
                return {'raw': payload}
            startloc = read_start_location(payload)
            nums = struct.unpack(endian + '6f', payload[8:8 + 6 * 4])
            vals.update(startloc=startloc, startlat=nums[0], startlon=nums[1], grid_spacing_x=nums[2], grid_spacing_y=nums[3], standard_parallel_1=nums[4], earth_radius=nums[5])
        elif iproj == 1:
            if len(payload) < 8 + 8 * 4:
                return {'raw': payload}
            startloc = read_start_location(payload)
            nums = struct.unpack(endian + '8f', payload[8:8 + 8 * 4])
            vals.update(startloc=startloc, startlat=nums[0], startlon=nums[1], grid_spacing_x=nums[2], grid_spacing_y=nums[3], central_longitude=nums[4], standard_parallel_1=nums[5], standard_parallel_2=nums[6], earth_radius=nums[7])
        elif iproj == 2:
            if len(payload) < 8 + 7 * 4:
                return {'raw': payload}
            startloc = read_start_location(payload)
            nums = struct.unpack(endian + '7f', payload[8:8 + 7 * 4])
            vals.update(startloc=startloc, startlat=nums[0], startlon=nums[1], grid_spacing_x=nums[2], grid_spacing_y=nums[3], central_longitude=nums[4], standard_parallel_1=nums[5], earth_radius=nums[6])
        else:
            return {'raw': payload}
    except Exception:
        return {'raw': payload}

    try:
        from intgen.projection import projection_mapping

        proj = projection_mapping(
            iproj,
            vals.get('startloc', ''),
            vals.get('startlat', 0.0),
            vals.get('startlon', 0.0),
            vals.get('delta_latitude', 0.0),
            vals.get('delta_longitude', 0.0),
            vals.get('grid_spacing_x', 0.0),
            vals.get('grid_spacing_y', 0.0),
            vals.get('central_longitude', 0.0),
            vals.get('standard_parallel_1', 0.0),
            vals.get('standard_parallel_2', 0.0),
            vals.get('earth_radius', 0.0),
        )
    except Exception:
        return vals

    out = {}
    try:
        sl = getattr(proj, 'startloc', None)
        if sl is None:
            out['startloc'] = ''
        elif hasattr(sl, 'value'):
            out['startloc'] = sl.value
        else:
            out['startloc'] = str(sl)
    except Exception:
        pass

    for key in ('startlat', 'startlon', 'delta_latitude', 'delta_longitude', 'grid_spacing_x', 'grid_spacing_y', 'central_longitude', 'standard_parallel_1', 'standard_parallel_2', 'earth_radius'):
        if hasattr(proj, key):
            try:
                out[key] = getattr(proj, key)
            except Exception:
                pass

    return out


class BaseVisualizer:
    """Base helper with safe axes and extent operations.

    Subclasses can call `self._safe_set_extent(ax, extent, dlon=None, dlat=None)`
    and `self._safe_coastlines(ax)` to perform cartopy-aware operations.
    """

    def __init__(self, figsize: Tuple[int, int] = (16, 10)) -> None:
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
