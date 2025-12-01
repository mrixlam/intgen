#!/usr/bin/env python3

"""
Model-level relative humidity diagnostic.

This module implements `DiagRH`, a compact diagnostic that buffers
temperature (`TT`) and specific-humidity (`SPECHUMD`) 2-D slabs keyed
by vertical level and computes percentage relative humidity when both
inputs for a level are available. The implementation converts specific
humidity to mixing ratio, computes saturation mixing ratio using the
Murphy & Koop (2005) formulation (vectorized with NumPy), applies a
numerical safety clip to avoid invalid denominators, and writes RH (%)
via the shared `ProductDiagnostic.write_result` helper so metadata and
`map_source` attribution remain consistent. The class is intentionally
designed for clear unit testing and small-memory buffering of level
pairs.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Date: November 2025
"""

import math
import numpy as np
from typing import Any, Dict, Tuple, Union
from .base import ProductDiagnostic
from intgen.core.constants import SURFACE_SENTINEL


class DiagRH(ProductDiagnostic):
    """
    DiagRH buffers incoming 2-D temperature (`TT`) and specific-humidity
    (`SPECHUMD`) slabs keyed by vertical level and computes percentage
    relative humidity when both fields for a level are available. It
    converts specific humidity to mixing ratio, computes saturation
    mixing ratio using the Murphy & Koop (2005) formulation (vectorized
    with NumPy), applies a numerical safety clip to avoid invalid
    denominators, and writes RH (%) via the shared `write_result` helper
    so metadata and `map_source` attribution remain consistent.
    """
    def __init__(self, product_name: str | None = None, map_source: str | None = None) -> None:
        """
        This constructor sets up the diagnostic with an optional product name
        and map source identifier. It initializes an internal dictionary used
        to buffer temperature and specific-humidity slabs keyed by vertical
        level so relative humidity can be computed when both fields arrive.
        Callers typically instantiate this diagnostic once and call `process`
        for each incoming slab to accumulate results.

        Parameters:
            product_name (Optional[str]): Optional name for the produced field.
            map_source (Optional[str]): Optional provenance string for the data.

        Returns:
            None: The constructor initializes instance state and returns None.
        """
        super().__init__(product_name=product_name, map_source=map_source)
        self.savefields: Dict[Tuple[str, float], np.ndarray] = {}

    def liquid_saturation_vapor_mix_ratio(self, t: np.ndarray, p: Union[float, np.ndarray]) -> np.ndarray:
        """
        Using the Murphy & Koop (2005) formulation this helper computes
        saturation vapor pressure (Pa) and converts it to a saturation
        mixing ratio via the constant epsilon factor. The implementation
        is vectorized with NumPy, accepts scalar or array inputs, and
        applies a numerical safety clip so the computed vapor pressure
        remains below ambient pressure (avoiding invalid denominators).

        Parameters:
            t (np.ndarray): Temperature values in Kelvin (scalar or array-like).
            p (float | np.ndarray): Ambient pressure in Pascals (scalar or array-like compatible with `t`).

        Returns:
            np.ndarray: Saturation mixing ratio (dimensionless, kg/kg) with the same shape as `t`.
        """
        # ensure numpy arrays for vectorized operations
        Tk = np.asarray(t, dtype=float)
        p_arr = np.asarray(p, dtype=float)

        # Murphy & Koop (2005) formulation for saturation vapor pressure
        # over liquid water (ln(e) with e in Pa)
        # ln(e) = A + B/T + C*ln(T) + D*T + tanh(E*(T - F)) * (G + H/T + I*ln(T) + J*T)
        # coefficients below follow Murphy & Koop (2005).
        lnT = np.log(Tk)
        term1 = 54.842763 - 6763.22 / Tk - 4.21 * lnT + 0.000367 * Tk
        term2 = np.tanh(0.0415 * (Tk - 218.8)) * (
            53.878 - 1331.22 / Tk - 9.44523 * lnT + 0.014025 * Tk
        )
        ln_e = term1 + term2

        # saturation vapor pressure in Pascals
        e_sat = np.exp(ln_e)

        # safety clip: ensure saturation vapor pressure is strictly less than ambient
        # pressure to avoid division-by-zero or negative denominators; use 0.99 factor
        # to preserve physical realism while guarding numerics.
        e_safe = np.minimum(e_sat, 0.99 * p_arr)

        # mixing ratio (epsilon = 0.622)
        eps = 0.622
        mixRatioESL = eps * e_safe / (p_arr - e_safe)
        return mixRatioESL

    def process(self, field_name: str, level: float, projection: Any, header_date: str, data_slab: np.ndarray, intermediate_file: Any) -> None:
        """
        The method accepts incoming 2-D slabs for temperature (`TT`) or
        specific humidity (`SPECHUMD`) and buffers them keyed by vertical
        level. When both a temperature and humidity slab are present for
        the same level it computes saturation mixing ratio (via
        `liquid_saturation_vapor_mix_ratio`), converts specific humidity to
        mixing ratio, computes percentage relative humidity, writes the
        result via the shared `write_result` helper, and clears buffered
        storage for that level.

        Parameters:
            field (str): Name of the incoming field, e.g., 'TT' or 'SPECHUMD'.
            xlvl (float): Vertical level identifier (pressure in Pa or special sentinel).
            proj (Any): Projection or mapping metadata passed through to writers.
            hdate (str): Compact header date string (e.g., 'YYYY-MM-DD_HH').
            slab (np.ndarray): 2-D array-like slab of field values (latitude x longitude).
            intfile (Any): Intermediate writer instance providing `write_next_met_field`.

        Returns:
            None
        """
        if field_name == 'SPECHUMD':
            self.savefields[('q', level)] = data_slab
        elif field_name == 'TT' and not math.isclose(level, SURFACE_SENTINEL):
            self.savefields[('tt', level)] = data_slab
        else:
            return

        if ('tt', level) in self.savefields and ('q', level) in self.savefields:
            print('Computing RH at', level)
            mix_ratio_esl = self.liquid_saturation_vapor_mix_ratio(self.savefields[('tt', level)], level)
            mix_ratio_water_vapor = self.savefields[('q', level)] / (1.0 - self.savefields[('q', level)])
            rh = 100.0 * mix_ratio_water_vapor / mix_ratio_esl

            self.write_result(intermediate_file, rh, level, projection, 'RH', header_date, '%', 'Relative humidity')

            del self.savefields[('tt', level)]
            del self.savefields[('q', level)]
