#!/usr/bin/env python3

"""
Processing orchestration for producing intermediate MET files.

This module implements `IntProcessor`, the central orchestrator that
locates source files (ERA5/IFS), extracts the requested initialization
time slices, writes 2-D intermediate slabs, and dispatches registered
diagnostics to compute derived products. The class keeps I/O and
diagnostic dispatch thin and test-friendly: file-location and time-
indexing are delegated to variable descriptors (`VarDesc`), writing is
performed via the shared intermediate writer adapter, and diagnostics
receive slabs with metadata for additional processing. The module is
intentionally lightweight so unit tests can import and exercise the
orchestration without requiring the full runtime stack.

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Date: November 2025
"""

import datetime
import numpy as np
from typing import Set, Iterable, Any, Sequence, Optional

from intgen.utils import datetime_to_string, write_intermediate_data, intdate_to_string, debug


class IntProcessor:
    def __init__(self, args: Any, variables: Iterable[Any], diagnostics: Iterable[Any], dont_output: Iterable[str], paths: Optional[Sequence[str]] = None) -> None:
        """
        The constructor stores configuration, variable descriptors, registered
        diagnostics and optional search paths. No I/O occurs during
        initialization; actual processing is triggered via `process_range`.
        This keeps the object lightweight and easy to test.

        Parameters:
            args (Any): Parsed CLI arguments or equivalent config object.
            variables (Iterable[Any]): Iterable of variable descriptor objects exposing attributes such as `outVarName` and `ERA5name`.
            diagnostics (Iterable[Any]): Iterable of diagnostic instances that implement a `process(...)` method.
            dont_output (Iterable[str]): Iterable of variable names that should not be written to intermediate output.
            paths (Optional[Sequence[str]]): Optional list of base search paths forwarded to variable locating helpers.

        Returns:
            None: Initializes instance state in-place.
        """
        self.args = args
        self.variables = variables
        self.diagnostics = diagnostics
        self.dont_output = set(dont_output)
        self.paths = paths
        self.selected_vars: Set[str] = set(v.outVarName for v in variables)

    def process_range(self, startDate: datetime.datetime, endDate: datetime.datetime, intvH: datetime.timedelta, writer: Any) -> None:
        """
        For each datetime between `startDate` and `endDate` (inclusive), the
        processor obtains an intermediate writer and delegates per-timepoint
        work to `process_time_record`. The method ensures files are properly
        closed even on errors and optionally emits availability diagnostics
        when debugging is enabled.

        Parameters:
            startDate (datetime.datetime): Inclusive start datetime.
            endDate (datetime.datetime): Inclusive end datetime.
            intvH (datetime.timedelta): Interval between successive records.
            writer (Any): Factory/module providing `get_intermediate_writer`.

        Returns:
            None: Produces files and side-effects; no return value.
        """
        currDate = startDate
        while currDate <= endDate:
            initdate = datetime_to_string(currDate)
            print('\nProcessing time record ' + initdate)
            try:
                verbose_flag = bool(getattr(self.args, 'debug', False))
            except Exception:
                verbose_flag = False

            if verbose_flag:
                print("\n------------------------------ Reading analysis data ------------------------------\n")
                spec_map = {}
                for v in self.variables:
                    spec = getattr(v, '_spec', None)
                    if spec is None:
                        continue
                    spec_map.setdefault(id(spec), spec)

                for spec in spec_map.values():
                    if not hasattr(spec, 'build_time_variable_dictionary'):
                        continue
                    try:
                        dct = spec.build_time_variable_dictionary([currDate], verbose=False, groups=['isobaric', 'common'])
                        grp_map = dct.get(currDate, {})
                    except Exception:
                        grp_map = {}

                    for grp in ('isobaric', 'common'):
                        items = grp_map.get(grp, []) or []
                        rows = []
                        for desc in items:
                            if desc.get('available'):
                                w = desc.get('outVarName') or ''
                                p = desc.get('path') or ''
                                rows.append((w, p))
                        if not rows:
                            continue
                        maxw = max((len(r[0]) for r in rows), default=0) + 5
                        for w, p in rows:
                            print(f"    {w.ljust(maxw)}: {p}")

            outdir = getattr(self.args, 'outdir', None)
            src = getattr(self.args, 'source', None)

            if (src or '').lower() == 'era5':
                prefix = 'ERA5'
            elif (src or '').lower() == 'ifs':
                prefix = 'IFS'
            else:
                debug("Unknown data source '%s' — defaulting output prefix to 'ERA5'", src)
                prefix = 'ERA5'

            intfile = writer.get_intermediate_writer('binary', prefix, initdate, outdir=outdir)

            try:
                self.process_time_record(initdate, intfile, writer)
            finally:
                intfile.close()

            try:
                print(f"\nSuccessfully processed intermediate file for time {initdate}")
            except Exception:
                print('\nSuccessfully processed intermediate file for time', initdate)

            currDate += intvH

    def process_time_record(self, initdate: str, intfile: Any, writer: Any) -> None:
        """
        Given `initdate`, this routine locates the source file for each
        configured variable, computes the appropriate time index, reads the
        data and metadata, and forwards arrays to the level/surface handler
        for writing and diagnostics. Lookup failures for particular
        variables are logged and skipped while unexpected exceptions propagate.

        Parameters:
            initdate (str): Initialization date in 'YYYY-MM-DD_HH' format.
            intfile (Any): Intermediate writer instance receiving slabs.
            writer (Any): Module/namespace that can produce writer objects.

        Returns:
            None: Side-effecting function that writes to `intfile` and runs diagnostics.
        """
        from netCDF4 import Dataset
        print("\n------------------------------ Generating intermediate files ------------------------------\n")

        for v in self.variables:
            if v.outVarName not in self.selected_vars:
                continue

            try:
                e5filename = v.find_era5_file(initdate, self.paths)
            except Exception as e:
                print(str(e))
                raise

            if e5filename is None:
                debug('ERA5 file not found for variable {} at {}; skipping', v.outVarName, initdate)
                continue

            # debug('Input file for {}: {}', v.outVarName, e5filename)
            idx = v.find_time_index(e5filename, initdate)

            if idx == -1:
                idx = 0

            with Dataset(e5filename) as f:
                if (getattr(v, 'group', '') or '').lower() == 'invariant':
                    hdate = initdate + ':00:00'
                else:
                    hdate = int(f.variables['utc_date'][idx])
                    hdate = intdate_to_string(hdate)

                print('    Converting ' + v.outVarName + ' at ' + hdate)

                map_source = 'ERA5 reanalysis grid          '
                varobj = None

                try:
                    varobj = f.variables.get(v.ERA5name) if hasattr(f.variables, 'get') else f.variables[v.ERA5name]
                except Exception:
                    varobj = None

                if varobj is None:
                    debug('Variable %s not present in file %s; skipping', v.ERA5name, e5filename)
                    continue

                units = getattr(varobj, 'units', '')
                desc = getattr(varobj, 'long_name', '')

                try:
                    field_arr = varobj[idx, :]
                except Exception:
                    field_arr = varobj[idx]
                proj = v.mapProj

                self._process_level_or_surface_field(intfile, v, field_arr, f, idx,
                                                      proj, hdate, units, map_source, desc)

    def _process_level_or_surface_field(self, intfile: Any, var: Any, field_arr: Any, ncfile: Any, idx: int,
                                        proj: Any, hdate: str, units: str, map_source: str, desc: str) -> None:
        """
        The routine examines `field_arr` dimensionality and writes a single
        slab for 2-D inputs with a surface-level sentinel. For 3-D fields it
        iterates levels, derives the numeric `xlvl` (converting to Pa when
        configured), and delegates each slab to the writer/diagnostic helper.
        The method centralizes level handling logic for consistent writes.

        Parameters:
            intfile (Any): Intermediate writer instance.
            var (Any): Variable descriptor carrying metadata and `outVarName`.
            field_arr (Any): Array-like data; 2-D for surface or 3-D for levels.
            ncfile (Any): Open netCDF4 Dataset for metadata access.
            idx (int): Time index within the file corresponding to `hdate`.
            proj (Any): Projection object used for the written header.
            hdate (str): Header date string (compact form) used in writes.
            units (str): Units of the field values.
            map_source (str): Source/map identifier included in headers.
            desc (str): Human-readable description of the field.

        Returns:
            None: Performs writes and triggers diagnostics as side-effects.
        """
        arr = np.asarray(field_arr)

        if arr.ndim == 0:
            slab = arr.reshape((1, 1))
        elif arr.ndim == 1:
            slab = arr.reshape((1, arr.shape[0]))
        elif arr.ndim == 2:
            slab = arr
        else:
            slab = None

        if slab is not None:
            xlvl = 200100.0
            if var.outVarName == 'SOILGEO':
                xlvl = 1.0
            elif var.outVarName == 'PMSL':
                xlvl = 201300.0

            self._write_field_and_run_diagnostics(intfile, var, slab, xlvl, proj,
                                                  hdate, units, map_source, desc)
            return

        nlevels = ncfile.dimensions['level'].size
        for k in range(nlevels):
            slab = field_arr[k, :, :]
            if self.args.isobaric:
                xlvl = float(ncfile.variables['level'][k]) * 100.0
            else:
                xlvl = float(ncfile.variables['level'][k])

            self._write_field_and_run_diagnostics(intfile, var, slab, xlvl, proj,
                                                  hdate, units, map_source, desc)

    def _write_field_and_run_diagnostics(self, intfile: Any, var: Any, slab: Any, xlvl: float, proj: Any,
                                         hdate: str, units: str, map_source: str, desc: str) -> None:
        """
        Honors the `dont_output` policy by skipping writes for variables in
        the `dont_output` set while still invoking registered diagnostics so
        derived products can be generated. When writing is enabled the helper
        calls the shared `write_intermediate_data` adapter with a consistent
        header and metadata payload.

        Parameters:
            intfile (Any): Intermediate writer instance.
            var (Any): Variable descriptor for the slab (has `outVarName`).
            slab (Any): 2-D array-like containing the field values.
            xlvl (float): Vertical level sentinel or numeric level value.
            proj (Any): Projection object used for metadata headers.
            hdate (str): Header date string in compact form.
            units (str): Units string for the slab values.
            map_source (str): Map/source identifier to include in headers.
            desc (str): Human-readable field description.

        Returns:
            None: Performs write and diagnostic side-effects.
        """
        if var.outVarName in self.dont_output:
            print(f"{var.outVarName} is NOT being written to the intermediate file at level {xlvl}")
        else:
            write_intermediate_data(intfile, slab, xlvl, proj, var.outVarName, hdate,
                       units, map_source, desc)
            # print(f"{var.outVarName} written to the intermediate file at level {xlvl}")

        for diag in self.diagnostics:
            diag.process(var.outVarName, xlvl, proj, hdate, slab, intfile)
