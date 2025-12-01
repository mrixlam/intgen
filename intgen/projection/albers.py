from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Any

from .base import Projection, StartLocation


@dataclass
class AlbersNAD83(Projection):
    """Albers Equal-Area Conic (NAD83) projection metadata holder.

    Parameters mirror those commonly used for Albers: central longitude,
    two standard parallels and projected grid spacing.
    """
    central_longitude: float = 0.0
    standard_parallel_1: float = 0.0
    standard_parallel_2: float = 0.0
    grid_spacing_x: float = 0.0
    grid_spacing_y: float = 0.0

    proj_code: int = 105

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
