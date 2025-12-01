#!/usr/bin/env python3

"""
Geopotential-to-height diagnostic helpers.

This module implements `DiagHGT`, a lightweight diagnostic that converts
geopotential fields into geopotential height and writes standardized
outputs using the shared `ProductDiagnostic` writer. Currently it
recognizes atmospheric geopotential (`GEOPT`) and a soil geopotential
variable (`SOILGEO`), divides values by gravity (9.81 m/s^2) to obtain
height in meters, and emits `GHT` and `SOILHGT` respectively. Keeping the
small conversion logic and the write call here ensures consistent
metadata and keeps computation isolated for easier unit testing.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Date: November 2025
"""

from typing import Any, Union
from .base import ProductDiagnostic
from intgen.core.constants import SURFACE_SENTINEL


class DiagHGT(ProductDiagnostic):
    """
    DiagHGT recognizes geopotential-like input variables (for example
    `GEOPT` and `SOILGEO`), converts their values from geopotential
    (m^2/s^2) to height (m) by dividing by gravitational acceleration,
    and emits standardized output variables (`GHT`, `SOILHGT`) using the
    shared `write_result` helper. Centralizing the conversion and write
    logic ensures consistent metadata and simplifies unit testing.
    """
    def process(self, field_name: str, level: Union[float, int], projection: Any, header_date: str, data_slab: Any, intermediate_file: Any) -> None:
        """
        When the incoming `field` is a geopotential-type variable this
        method converts the provided 2-D slab from geopotential
        (m^2/s^2) to geopotential height (m) by dividing values by the
        gravitational constant (9.81 m/s^2). The method distinguishes
        atmospheric and soil geopotential and writes `GHT` or `SOILHGT`
        respectively via the base class `write_result` helper to ensure
        consistent headers and attribution.

        Parameters:
            field (str): Input field name (e.g., 'GEOPT' or 'SOILGEO').
            xlvl (float | int): Vertical level value or sentinel for surface.
            proj (Any): Projection object or identifier used for metadata.
            hdate (str): Header date string in compact form (e.g., 'YYYY-MM-DD_HH').
            slab (Any): 2-D array-like slab of geopotential values (units: m^2/s^2).
            intfile (Any): Intermediate writer to which results will be written.

        Returns:
            None
        """
        if field_name == 'GEOPT':
            print('Computing GHT at', level)
            self.write_result(intermediate_file, data_slab / 9.81, level, projection, 'GHT', header_date, 'm', 'Geopotential height')

        elif field_name == 'SOILGEO':
            print('Computing SOILHGT')
            self.write_result(intermediate_file, data_slab / 9.81, SURFACE_SENTINEL, projection, 'SOILHGT', header_date, 'm', 'Geopotential height')

        else:
            return
