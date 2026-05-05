#!/usr/bin/env python3

"""
IntGen Projection Management Module: Package Shim and Public Exports

This module serves as the central access point for all projection-related classes and functions within the IntGen package. It imports and re-exports the various projection classes defined in their respective submodules, providing a unified interface for users to work with different map projections. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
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
