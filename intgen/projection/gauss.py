from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Any

from .base import Projection, StartLocation


@dataclass
class Gauss(Projection):
    """
    Gaussian latitude-longitude (reduced/gauss) grid metadata holder.

    For the WPS writer we store the same arguments as LatLon; the
    important distinction is that `proj_code` uses GAUSS and some
    consumers may expect a different packing for reduced grids. This
    class intentionally matches the writer's historical expectations.
    """
    delta_latitude: float = 0.0
    delta_longitude: float = 0.0

    proj_code: int = 4

    def proj_args(self) -> Tuple[List[Any], List[Any]]:
        self.validate()
        startloc_str = ''
        if getattr(self, 'startloc', None) is not None and hasattr(self.startloc, 'value'):
            startloc_str = self.startloc.value
        elif getattr(self, 'startloc', None) is not None:
            startloc_str = str(self.startloc)
        vals = [startloc_str.ljust(8)[0:8], self.startlat, self.startlon, self.delta_latitude, self.delta_longitude, self.earth_radius]
        fmts = ['ARRCHAR', 'FP32', 'FP32', 'FP32', 'FP32', 'FP32']
        return vals, fmts
