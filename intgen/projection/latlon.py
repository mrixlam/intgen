from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Any

from .base import Projection, StartLocation


@dataclass
class LatLon(Projection):
    """
    Regular latitude-longitude grid.

    Parameters:
    - startloc: StartLocation.SWCORNER or StartLocation.CENTER
    - startlat/startlon: coordinates of the grid origin (first element)
    - delta_latitude/delta_longitude: signed increments (lat often negative when lats
      are descending in the array memory layout)
    - earth_radius: radius used in writer header
    """
    delta_latitude: float = 0.0
    delta_longitude: float = 0.0

    proj_code: int = 0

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
