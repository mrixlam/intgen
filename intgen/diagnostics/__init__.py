#!/usr/bin/env python3

"""
Diagnostic product implementations exported by `intgen.diagnostics`.

This package contains small, focused diagnostic classes that compute derived
fields from incoming ERA5 slabs. Examples include relative humidity, snow
products and geopotential height. Diagnostics subclass `ProductDiagnostic`
and call its `write_result` helper to write computed slabs to the
intermediate file.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Date: November 2025
"""

from intgen.diagnostics.snow import DiagSnow
from intgen.diagnostics.rh2m import DiagRH2m
from intgen.diagnostics.rh import DiagRH
from intgen.diagnostics.hgt import DiagHGT
from intgen.diagnostics.pres import DiagPRES

__all__ = [
    'DiagSnow', 'DiagRH2m', 'DiagRH', 'DiagHGT',
    'DiagPRES'
]
