#!/usr/bin/env python3

"""
`intgen.core` package shim and public exports.

This module makes the core implementation modules (specification helpers,
processor orchestration, and writer adapters) available under the
`intgen.core` package namespace for easy importing in tests and runtime
code. Keep this shim lightweight — it should only expose the public
submodules and avoid side-effects.

Author: Rubaiat Islam
Affiliation: Mesoscale & Microscale Meteorology Laboratory (M3L), NCAR
Date: November 2025
"""

from intgen.core import spec_input, spec_output, spec_datetime, era5_spec, ifs_spec, processor, spec_vars


__all__ = [
    'spec_input',
    'spec_datetime',
    'era5_spec',
    'ifs_spec',
    'spec_output',
    'processor',
    'spec_vars',
]

