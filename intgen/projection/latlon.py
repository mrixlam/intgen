#!/usr/bin/env python3

"""
IntGen Projection Management Module: Latitude-Longitude Projection Class

This module defines the `LatLon` dataclass, a specific implementation of the `Projection` base class for regular latitude-longitude grids. It encapsulates the parameters necessary to describe a lat/lon grid and provides a method to generate the appropriate argument values and format tokens for binary emission. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Any, Dict

from .base import Projection


@dataclass
class LatLon(Projection):
    """ Latitude-Longitude Projection Class for regular lat/lon grids. """
    delta_latitude: float = 0.0
    delta_longitude: float = 0.0

    proj_code: int = 0

    def proj_args(self: "LatLon") -> Tuple[List[Any], List[Any]]:
        """
        This method generates the argument values and corresponding format tokens for binary emission based on the lat/lon projection parameters. 

        Parameters:
            None

        Returns:
            Tuple[List[Any], List[Any]]: `(values, formats)` ready for binary emission.
        """
        self.validate()
        startloc_str = ''
        if getattr(self, 'startloc', None) is not None and hasattr(self.startloc, 'value'):
            startloc_str = self.startloc.value
        elif getattr(self, 'startloc', None) is not None:
            startloc_str = str(self.startloc)
        vals = [startloc_str.ljust(8)[0:8], self.startlat, self.startlon, self.delta_latitude, self.delta_longitude, self.earth_radius]
        fmts = ['ARRCHAR', 'FP32', 'FP32', 'FP32', 'FP32', 'FP32']
        return vals, fmts

    def to_wps_params(self: "LatLon") -> Dict[str, Any]:
        """
        This method converts the latitude-longitude projection parameters into a dictionary format suitable for WPS configurations. It extracts the necessary attributes from the LatLon instance and organizes them into a structured format that can be easily integrated into WPS-based workflows. 

        Parameters:
            None

        Returns:
            Dict[str, Any]: A dictionary containing the latitude-longitude projection parameters formatted for WPS configurations. The keys include 'map_proj', 'ref_lat', 'ref_lon', 'dx', and 'dy', with corresponding values derived from the instance attributes of the LatLon class.
        """
        return {
            'map_proj': 'lat-lon',
            'ref_lat': self.startlat,
            'ref_lon': self.startlon,
            'dx': self.delta_longitude,
            'dy': self.delta_latitude,
        }
