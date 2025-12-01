from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Any

from .ps import PolarStereographic


@dataclass
class PolarStereographicWGS84(PolarStereographic):
    """
    Polar stereographic using WGS84 ellipsoid defaults.

    This subclass sets a WGS84-consistent earth radius by default but
    otherwise shares the same argument layout as `PolarStereographic`.
    """
    def __post_init__(self):
        # WGS84 approximate authalic radius (meters)
        if getattr(self, 'earth_radius', None) is None or self.earth_radius == 0.0:
            self.earth_radius = 6378137.0
        self.proj_code = 102
