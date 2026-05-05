#!/usr/bin/env python3

"""
IntGen Projection Management Module: Polar Stereographic WGS84 Projection Class

This module defines the `PolarStereographicWGS84` dataclass, a specific implementation of the `PolarStereographic` base class for polar stereographic grids that assume WGS84 geodesy by default. It configures a WGS84-consistent earth radius when no explicit radius is provided, while preserving all parent behavior and parameters. This class is intended for datasets that assume WGS84 geodesy by default. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from __future__ import annotations
import math
from dataclasses import dataclass

from .ps import PolarStereographic


@dataclass
class PolarStereographicWGS84(PolarStereographic):
    """ Polar Stereographic Projection Class for WGS84 geodesy. """

    def __post_init__(self: "PolarStereographicWGS84") -> None:
        """ 
        This method is called after the dataclass is initialized. It checks if the `earth_radius` parameter is set to a non-zero value; if not, it assigns the WGS84 approximate authalic radius (6378137.0 meters) to ensure consistency with WGS84 geodesy. It also sets the `proj_code` to 102, which corresponds to the Polar Stereographic projection in the GRIB2 standard. This ensures that instances of this class are configured for WGS84 geodesy by default while preserving all other behavior and parameters from the parent `PolarStereographic` class.

        Parameters:
            None

        Returns:
            None
        """
        # WGS84 approximate authalic radius (meters)
        if getattr(self, 'earth_radius', None) is None or math.isclose(self.earth_radius, 0.0):
            self.earth_radius = 6378137.0
        self.proj_code = 102
