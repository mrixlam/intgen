"""Projection classes and helpers for intgen.

This package provides a small class hierarchy for grid/projection
representations used when writing intermediate MET files. Each
projection class knows how to validate its parameters and produce the
sequence of values (and associated struct formats) expected by the
binary writer's projection-specific record.

Design goals:
- Keep projection parameter semantics explicit (start location, signed
  deltas, grid spacing, true latitudes, earth radius, etc.).
- Provide conversion/validation helpers for common grid types.
- Maintain a compact API used by `intgen.core.spec_output.BinaryWriter`.
"""

from .base import Projection, StartLocation, projection_mapping
from .latlon import LatLon
from .mercator import Mercator
from .gauss import Gauss
from .lc import LambertConformal
from .ps import PolarStereographic
from .ps_wgs84 import PolarStereographicWGS84
from .cyl import Cylindrical
from .cassini import Cassini
from .albers import AlbersNAD83
from .rotll import RotatedLatLon

__all__ = [
  'Projection',
  'StartLocation',
  'LatLon',
  'Mercator',
  'Gauss',
  'LambertConformal',
  'PolarStereographic',
  'PolarStereographicWGS84',
  'Cylindrical',
  'Cassini',
  'AlbersNAD83',
  'RotatedLatLon',
  'projection_mapping',
]
