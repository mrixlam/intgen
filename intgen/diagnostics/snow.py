#!/usr/bin/env python3

"""
Surface snow diagnostics (water-equivalent mass and depth).

This module implements `DiagSnow`, a compact diagnostic that buffers
surface snow density (`SNOW_DEN`) and effective concentration (`SNOW_EC`)
slabs at the surface sentinel (200100.0). When both inputs are present it
computes two derived products: water-equivalent snow mass (`SNOW`,
kg m^-2) and physical snow depth (`SNOWH`, m). Outputs are written using
`ProductDiagnostic.write_result` so metadata and `map_source` remain
consistent across products. The diagnostic is intentionally small and
deterministic to make unit testing straightforward.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Date: November 2025
"""

import math
import numpy as np
from typing import Any, Optional
from intgen.diagnostics.base import ProductDiagnostic


class DiagSnow(ProductDiagnostic):
    """
    DiagSnow buffers surface snow density (`SNOW_DEN`) and effective
    concentration (`SNOW_EC`) slabs for the surface sentinel and computes
    two derived products when both inputs are present: the water-equivalent
    snow mass (`SNOW`, kg m^-2) and the physical snow depth (`SNOWH`, m).
    Results are written using the base-class `write_result` helper so
    outputs include consistent metadata and `map_source` attribution. The
    diagnostic is intentionally compact and deterministic to simplify unit
    testing and reuse.
    """
    def __init__(self, product_name: str | None = None, map_source: str | None = None) -> None:
        """
        This constructor forwards `product_name` and `map_source` to the
        base `ProductDiagnostic` and initializes small internal storage
        used to buffer surface snow density and effective concentration
        slabs. The instance awaits both inputs for a timestep before
        computing and writing derived products.

        Parameters:
            product_name (Optional[str]): Optional product name to derive a default map source.
            map_source (Optional[str]): Explicit map/source string to use in outputs.

        Returns:
            None
        """

        super().__init__(product_name=product_name, map_source=map_source)
        self.snow_den: Optional[np.ndarray] = None
        self.snow_ec: Optional[np.ndarray] = None

    def process(self, field: str, xlvl: float, proj: Any, hdate: str, slab: np.ndarray, intfile: Any) -> None:
        """
        The method listens for `SNOW_DEN` and `SNOW_EC` at the surface
        sentinel (200100.0). Once both the density and effective
        concentration slabs are buffered it computes the water-equivalent
        snow mass (`SNOW`, kg m^-2) and the physical snow depth (`SNOWH`, m)
        and writes both products using the base-class `write_result` helper
        so outputs carry consistent metadata and attribution.

        Parameters:
            field (str): Input field name (e.g., 'SNOW_DEN' or 'SNOW_EC').
            xlvl (float): Vertical level identifier (use 200100.0 for surface).
            proj (Any): Projection object or identifier for metadata.
            hdate (str): Header date string in compact form (e.g., 'YYYY-MM-DD_HH').
            slab (np.ndarray): 2-D array-like slab of field values.
            intfile (Any): Intermediate writer to which results will be written.

        Returns:
            None
        """
        if field == 'SNOW_DEN' and math.isclose(xlvl, 200100.0):
            self.snow_den = slab
        elif field == 'SNOW_EC' and math.isclose(xlvl, 200100.0):
            self.snow_ec = slab
        else:
            return

        if self.snow_den is not None and self.snow_ec is not None:
            print('Computing SNOWH and SNOW')
            snow = self.snow_ec * 1000.0
            snowh = snow / self.snow_den

            self.write_result(intfile, snow, 200100.0, proj, 'SNOW', hdate, 'kg m**-2', 'Water equivalent snow depth')
            self.write_result(intfile, snowh, 200100.0, proj, 'SNOWH', hdate, 'm', 'Physical snow depth')

            self.snow_den = None
            self.snow_ec = None
