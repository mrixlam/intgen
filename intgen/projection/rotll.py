from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Any

from .base import Projection, StartLocation


@dataclass
class RotatedLatLon(Projection):
    """
    Rotated latitude-longitude grid metadata.

    This class stores the basic lat-lon parameters and two rotation
    parameters describing the location of the rotated pole. The writer
    consumers may use the extra rotation parameters when interpreting
    the grid.
    """
    delta_latitude: float = 0.0
    delta_longitude: float = 0.0
    rot_pole_lat: float = 0.0
    rot_pole_lon: float = 0.0

    proj_code: int = 203

    def proj_args(self) -> Tuple[List[Any], List[Any]]:
        self.validate()
        startloc_str = ''
        if getattr(self, 'startloc', None) is not None and hasattr(self.startloc, 'value'):
            startloc_str = self.startloc.value
        elif getattr(self, 'startloc', None) is not None:
            startloc_str = str(self.startloc)
        vals = [
            startloc_str.ljust(8)[0:8],
            self.startlat,
            self.startlon,
            self.delta_latitude,
            self.delta_longitude,
            self.rot_pole_lat,
            self.rot_pole_lon,
            self.earth_radius,
        ]
        fmts = ['ARRCHAR'] + ['FP32'] * 7
        return vals, fmts
