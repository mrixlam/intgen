from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Any

from .base import Projection, StartLocation


@dataclass
class LambertConformal(Projection):
    """
    Lambert Conformal Conic projection metadata.

    Parameters:
    - grid_spacing_x, grid_spacing_y: grid spacing in projected units (m)
    - central_longitude: central longitude
    - standard_parallel_1, standard_parallel_2: standard parallels
    - earth_radius: radius used by writer
    """
    grid_spacing_x: float = 0.0
    grid_spacing_y: float = 0.0
    central_longitude: float = 0.0
    standard_parallel_1: float = 0.0
    standard_parallel_2: float = 0.0

    proj_code: int = 1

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
            self.grid_spacing_x,
            self.grid_spacing_y,
            self.central_longitude,
            self.standard_parallel_1,
            self.standard_parallel_2,
            self.earth_radius,
        ]
        fmts = ['ARRCHAR'] + ['FP32'] * 8
        return vals, fmts
