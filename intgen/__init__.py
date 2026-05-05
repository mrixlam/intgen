#!/usr/bin/env python3

"""
IntGen Package Initialization Module: Top-Level Package Shim 

This module serves as the top-level package initializer for the `intgen` package. It imports and exposes key submodules, including `utils`, `diagnostics`, `core`, `cli`, and `download`, which provide utility functions, diagnostic tools, core processing logic, command-line interface components, and data downloading capabilities, respectively. The module also ensures that the repository root is included in the module search path to facilitate relative imports across the package. This design allows users to access all major functionalities of the `intgen` package through a single import statement while maintaining a clear and organized package structure. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
import os
from intgen import utils, diagnostics, core, cli, download

_repo_root = os.path.dirname(os.path.dirname(__file__))

if _repo_root not in __path__:
    __path__.insert(0, _repo_root)

__all__ = [
    "utils", 
    "diagnostics", 
    "core", 
    "cli", 
    "download"
]
