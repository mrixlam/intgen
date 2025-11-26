#!/usr/bin/env python3

"""
Near-surface (2 m) relative humidity diagnostic.

This module provides `DiagRH2m`, a small diagnostic that buffers 2 m
air temperature and dew-point (or equivalent) slabs and computes percent
relative humidity when both inputs for the 2 m sentinel (200100.0)
are available. The computation applies an exponential Clausius–Clapeyron
style relation (using latent heat and the water-vapor gas constant) and
returns RH as a percentage. Results are written using the shared
`ProductDiagnostic.write_result` helper so outputs carry consistent
`map_source` metadata. The class is deliberately compact to simplify
unit testing and to keep buffering local to the diagnostic.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Date: November 2025
"""

import math
import numpy as np
from typing import Any, Optional
from .base import ProductDiagnostic


class DiagRH2m(ProductDiagnostic):
    """
    DiagRH2m buffers two-meter air temperature and dew-point (or an
    equivalent field) slabs and computes percent relative humidity when
    both inputs are present for the 2 m sentinel level. The computation
    uses an exponential Clausius–Clapeyron-based relation to derive RH
    and writes the resulting percentage field using the shared
    `write_result` helper so outputs carry consistent metadata. The
    class is compact by design to simplify buffering behaviour and unit
    testing.
    """
    def __init__(self, product_name: str | None = None, map_source: str | None = None) -> None:
        """
        This constructor forwards `product_name` and `map_source` to the
        base `ProductDiagnostic` so outputs produced by this diagnostic
        share consistent attribution metadata. The instance initializes
        small internal buffers for two-meter temperature and dew-point
        slabs that are populated by calls to `process`.

        Parameters:
            product_name (Optional[str]): Optional product name to derive a default map source.
            map_source (Optional[str]): Explicit map/source string to use in outputs.

        Returns:
            None
        """
        super().__init__(product_name=product_name, map_source=map_source)

        self.t: Optional[np.ndarray] = None
        self.td: Optional[np.ndarray] = None

    def process(self, field: str, xlvl: float, proj: Any, hdate: str, slab: np.ndarray, intfile: Any) -> None:
        """
        The method listens for `TT` (temperature) and `DEWPT` (dew point)
        at the 2 m sentinel level (200100.0). Once both slabs for the
        same time are available it computes RH using an exponential
        Clausius–Clapeyron-based relation (using latent heat and the
        water-vapor gas constant), writes the percentage result via the
        shared `write_result` helper, and clears internal buffers.

        Parameters:
            field (str): Input variable name (e.g., 'TT' or 'DEWPT').
            xlvl (float): Vertical level identifier (use 200100.0 for 2 m).
            proj (Any): Projection object or identifier for metadata.
            hdate (str): Header date string in compact form (e.g., 'YYYY-MM-DD_HH').
            slab (np.ndarray): 2-D array-like slab of field values.
            intfile (Any): Intermediate writer to which results will be written.

        Returns:
            None
        """
        if field == 'TT' and math.isclose(xlvl, 200100.0):
            self.t = slab
        elif field == 'DEWPT' and math.isclose(xlvl, 200100.0):
            self.td = slab
        else:
            return

        if self.t is not None and self.td is not None:
            print('Computing RH at 200100.0')

            Xlv = 2.5e6
            Rv = 461.5
            rh2 = np.exp(Xlv / Rv * (1.0 / self.t - 1.0 / self.td)) * 1.0e2

            self.write_result(intfile, rh2, 200100.0, proj, 'RH', hdate, '%', 'Relative humidity')

            self.t = None
            self.td = None
