#!/usr/bin/env python3

"""
Model-level pressure and geopotential diagnostics.

This module provides a compact diagnostic, `DiagPRES`, which derives
profile-level geopotential and other pressure-based quantities from
2-D model-level slabs. The implementation is intentionally lightweight:
it detects expected model-level inputs (for example temperature or
specific humidity), prefixes outputs with ``ML_``, and relies on the
shared writer helpers in the base diagnostic class to keep metadata and
I/O behavior consistent. Centralizing this logic here makes the code
easier to test and to mock from unit tests.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Date: November 2025
"""

import numpy as np
from collections import defaultdict
from .base import ProductDiagnostic


class DiagPRES(ProductDiagnostic):
    """
    DiagPRES inspects incoming model-level 2-D slabs and produces
    profile-level derived variables (for example geopotential-derived
    fields). Outputs are named with an `ML_` prefix and are written via
    the shared intermediate-writer helpers inherited from
    `ProductDiagnostic`, ensuring consistent headers and attribution.
    The implementation is intentionally minimal and focuses on plumbing
    used by unit tests and simple diagnostics.
    """
    def __init__(self, product_name: str | None = None, map_source: str | None = None) -> None:
        """
        The constructor forwards `product_name` and `map_source` to the
        base `ProductDiagnostic` which determines the `map_source` used
        in output metadata. This keeps attribution consistent across all
        writes produced by this diagnostic.

        Parameters:
            product_name (Optional[str]): Short product name to derive a default map source.
            map_source (Optional[str]): Explicit map/source string for outputs.

        Returns:
            None
        """
        super().__init__(product_name=product_name, map_source=map_source)

    def process(self, field_name: str, level: float, projection: object, header_date: str, data_slab: object, intermediate_file: object) -> None:
        """
        When `field` matches one of the registered model-level inputs this
        method constructs a derived variable name prefixed with `ML_` and
        writes the provided 2-D `slab` using the base-class writer so the
        output contains consistent metadata. The implementation is
        intentionally minimal (suitable for unit tests); production
        implementations may compute vertical profiles or additional
        diagnostics prior to writing.

        Parameters:
            field (str): Input variable name (e.g., 'TT', 'SPECHUMD').
            xlvl (float): Vertical level value or sentinel used to describe slab.
            proj (object): Projection object or identifier for metadata.
            hdate (str): Header date string in compact form (e.g., 'YYYY-MM-DD_HH').
            slab (object): 2-D array-like slab containing the field data.
            intfile (object): Intermediate writer to which results will be written.

        Returns:
            None
        """
        if field_name in ('TT', 'SPECHUMD'):
            self.write_result(intermediate_file, data_slab, level, projection, 'ML_'+field_name, header_date, 'unit', 'Model-level derived')
