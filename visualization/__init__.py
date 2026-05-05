#!/usr/bin/env python3

"""Visualization helpers for intgen.

This package exposes a small plotting API implemented across separate
modules for easier maintenance:

- `base` exposes `BaseVisualizer` and helpers
- `intermediate` exposes `IntermediatePlotter`
- `diff` exposes `DiffPlotter`

Use:

	from intgen.visualization import IntermediatePlotter, DiffPlotter

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
from .base import BaseVisualizer
from .base import format_latitude, format_longitude, convert_to_float, format_timestamp_yyyymmddThh
from .intermediate import IntermediatePlotter
from .diff import DiffPlotter
from .base import parse_proj
from .process_int import IntermediateProcessor

__all__ = [
	"BaseVisualizer",
	"IntermediatePlotter",
	"DiffPlotter",
	"parse_proj",
	"IntermediateProcessor",
	"format_latitude",
	"format_longitude",
	"convert_to_float",
	"format_timestamp_yyyymmddThh",
]
