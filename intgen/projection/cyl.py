from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Any

from .base import Projection, StartLocation


@dataclass
class Cylindrical(Projection):
    """
    Simple cylindrical projection metadata holder.

    This class provides a small set of parameters commonly used for
    cylindrical projections (e.g., equidistant or equal-area variants).
    """
    grid_spacing_x: float = 0.0
    grid_spacing_y: float = 0.0
    central_longitude: float = 0.0

    proj_code: int = 5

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
            self.earth_radius,
        ]
        fmts = ['ARRCHAR'] + ['FP32'] * 6
        return vals, fmts
