"""
Centralized constants used across the intgen package.

This module defines sentinel values and other small constants used by
the processing pipeline. Centralizing them makes it easy to change the
convention and ensures consistent usage across modules.
"""

# Sentinel used to mark 2-D / surface fields when a numeric vertical
# level is required in headers. The value is intentionally chosen to be
# outside any realistic surface pressure (in Pascals) to avoid
# collision with real isobaric levels.

SURFACE_SENTINEL: float = 200100.0
SOILGEO_SENTINEL: float = 1.0
PMSL_SENTINEL: float = 201300.0
DEFAULT_ISOBARIC_LEVELS = [p * 100.0 for p in (1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30, 20, 10)]

__all__ = ['SURFACE_SENTINEL', 'SOILGEO_SENTINEL', 'PMSL_SENTINEL']
