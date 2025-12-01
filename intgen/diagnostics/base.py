#!/usr/bin/env python3

"""
Base helpers for diagnostics that produce intermediate model outputs.

This module defines `ProductDiagnostic`, a small reusable base class that
centralizes attribution and write logic used by diagnostic implementations.
It records a `map_source` string (either provided directly or derived from
an optional `product_name`) and exposes `write_result`, a thin wrapper
around `intgen.utils.write_intermediate_data`. Housing this metadata and
I/O convenience here keeps individual diagnostics focused on computing
derived fields while ensuring consistent headers and attribution across
all intermediate outputs — which simplifies testing and mocking.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Date: November 2025
"""
from __future__ import annotations

from typing import Optional, Any, Union

from intgen.utils import write_intermediate_data


class ProductDiagnostic:
    """
    This class stores and manages a `map_source` string used to annotate
    intermediate outputs so all diagnostics write consistent attribution
    metadata. It provides a small convenience method `write_result` that
    centralizes writing 2-D slabs to the intermediate writer while ensuring
    the `map_source` and descriptive metadata are included. By encapsulating
    these responsibilities, concrete diagnostic implementations remain
    focused on computing derived fields rather than handling metadata.
    """

    def __init__(self, product_name: Optional[str] = None, map_source: Optional[str] = None) -> None:
        """
        The constructor records a `map_source` string used by diagnostics when
        writing fields so that output files and headers contain a consistent
        attribution string. If `map_source` is provided it is used verbatim;
        otherwise a product-specific default is generated from
        `product_name` or a generic fallback is applied. This design keeps
        diagnostic implementations lightweight and consistent.

        Parameters:
            product_name (Optional[str]): Short product name used to construct
                a default `map_source` when `map_source` is not provided.
            map_source (Optional[str]): Explicit map/source string to use.

        Returns:
            None
        """
        if map_source:
            self.map_source = map_source
        elif product_name:
            self.map_source = f'{product_name} reanalysis grid'
        else:
            self.map_source = 'reanalysis grid'

    def write_result(self, intermediate_file: Any, data_slab: Any, level: Union[float, int], projection: Any,
                     out_var_name: str, header_date: str, units: str, description: str) -> None:
        """
        This convenience wrapper writes a two-dimensional data slab into
        the provided intermediate writer while ensuring the stored
        `map_source` value is included in the output metadata. It
        centralizes the invocation of the shared `write_intermediate_data`
        helper so diagnostic implementations remain focused on computing
        derived fields rather than handling headers and attribution.

        Parameters:
            intfile (Any): Intermediate writer or file-like object accepting slabs.
            slab (Any): 2-D array-like container of field data to write.
            level (Union[float, int]): Vertical-level indicator (use sentinel for surface).
            proj (Any): Projection object or identifier associated with the slab.
            outVarName (str): WPS variable name to use in output headers.
            hdate (str): Header date string (compact form) for the record.
            units (str): Units string describing the slab values.
            desc (str): Human-readable description of the variable.

        Returns:
            None
        """
        write_intermediate_data(intermediate_file, data_slab, level, projection, out_var_name, header_date, units, self.map_source, description)


__all__ = ['ProductDiagnostic']
