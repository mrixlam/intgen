#!/usr/bin/env python3

"""
Top-level package shim for the `intgen` repository.

This module exposes the repository as an importable package (`intgen`) so
internal imports such as `intgen.core.processor` or `intgen.diagnostics`
work when the repository is used as a source tree. It also makes a
best-effort adjustment to `__path__` by inserting the repository root
so sibling package directories (for example `core/`, `diagnostics/`,
and `utils.py`) behave as subpackages during development and testing.
Keep this file minimal — it should avoid runtime side effects beyond the
path adjustment and light-weight package exports.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Date: November 2025
"""
import os
from intgen import utils, diagnostics, core, cli

_repo_root = os.path.dirname(os.path.dirname(__file__))

if _repo_root not in __path__:
    __path__.insert(0, _repo_root)

__all__ = ["utils", "diagnostics", "core", "cli"]
