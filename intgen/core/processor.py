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
from types import SimpleNamespace
from typing import Set, Iterable, Any, Sequence, Optional, Tuple

from intgen.grid import detect_grid
from intgen.core.constants import SURFACE_SENTINEL, SOILGEO_SENTINEL, PMSL_SENTINEL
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

    def process_range(self, start_date: datetime.datetime, end_date: datetime.datetime, interval: datetime.timedelta, writer: Any) -> None:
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
        current_date = start_date
        while current_date <= end_date:
            init_timestamp = datetime_to_string(current_date)

            print('\nProcessing time record ' + init_timestamp)

            try:
                verbose = bool(getattr(self.args, 'debug', False))
            except Exception:
                verbose = False

            if verbose:
                self._print_variable_availability(current_date)

            output_dir = getattr(self.args, 'outdir', None)
            source = getattr(self.args, 'source', None)
            output_prefix = self._determine_prefix(source)

            intermediate_file = writer.get_intermediate_writer('binary', output_prefix, init_timestamp, outdir=output_dir)

            try:
                self.process_time_record(init_timestamp, intermediate_file, writer)
            finally:
                intermediate_file.close()

            try:
                print(f"\nSuccessfully processed intermediate file for time {init_timestamp}")
            except Exception:
                print('\nSuccessfully processed intermediate file for time', init_timestamp)

            current_date += interval

    def _print_variable_availability(self, current_date: datetime.datetime) -> None:
        """Print availability map for configured variables (debug output)."""
        print("\n------------------------------ Reading analysis data ------------------------------\n")
        spec_map = {}
        for var in self.variables:
            spec = getattr(var, '_spec', None)
            if spec is None:
                continue
            spec_map.setdefault(id(spec), spec)

        for spec in spec_map.values():
            if not hasattr(spec, 'build_time_variable_dictionary'):
                continue
            try:
                dct = spec.build_time_variable_dictionary([current_date], verbose=False, groups=['isobaric', 'common'])
                grp_map = dct.get(current_date, {})
            except Exception:
                grp_map = {}

            for grp in ('isobaric', 'common'):
                items = grp_map.get(grp, []) or []
                rows = []
                for desc in items:
                    if desc.get('available'):
                        out_name = desc.get('outVarName') or ''
                        path = desc.get('path') or ''
                        rows.append((out_name, path))
                if not rows:
                    continue
                max_name_len = max((len(r[0]) for r in rows), default=0) + 5
                for out_name, path in rows:
                    print(f"    {out_name.ljust(max_name_len)}: {path}")

    def _determine_prefix(self, source: Optional[str]) -> str:
        """Return output prefix based on `source`, logging unknown sources."""
        if (source or '').lower() == 'era5':
            return 'ERA5'
        elif (source or '').lower() == 'ifs':
            return 'IFS'
        else:
            debug("Unknown data source '%s' — defaulting output prefix to 'ERA5'", source)
            return 'ERA5'

    def process_time_record(self, init_timestamp: str, intermediate_file: Any, writer: Any) -> None:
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

        for var in self.variables:
            if var.outVarName not in self.selected_vars:
                continue

            try:
                source_filename, time_index = self._locate_file_and_index(var, init_timestamp)
            except Exception as e:
                print(str(e))
                raise

            if source_filename is None:
                debug('ERA5 file not found for variable {} at {}; skipping', var.outVarName, init_timestamp)
                continue

            with Dataset(source_filename) as nc_dataset:
                time_index = time_index if time_index is not None else 0
                time_index_int = int(time_index)
                header_date = self._determine_hdate(nc_dataset, var, time_index_int, init_timestamp)

                print('\n    Converting ' + var.outVarName + ' at ' + header_date)

                prod = getattr(self.args, 'source', None)
                prod = str(prod).upper() if prod else 'ERA5'
                map_source = f"{prod} analysis grid          "

                variable_obj, field_array, units, description = self._get_varobj_and_field(nc_dataset, var, time_index_int, source_filename)

                if variable_obj is None:
                    continue

                projection = self._ensure_projection(var, source_filename, nc_dataset)

                if bool(getattr(self.args, 'debug', False)):
                    try:
                        shape = np.asarray(field_array).shape
                    except Exception:
                        shape = None

                    print(f"\n    DEBUG: var={var.outVarName} source_name={var.ERA5name} file={source_filename} idx={time_index} units='{units}' desc='{description}' shape={shape}\n")

                units = units or ''
                description = description or ''

                self._process_level_or_surface_field(intermediate_file, var, field_array, nc_dataset, time_index_int,
                                                      projection, header_date, units, map_source, description)

    def _locate_file_and_index(self, var: Any, init_timestamp: str) -> Tuple[Optional[str], Optional[int]]:
        """
        Return (filename, index) for variable `v` at `initdate`.

        Preserves original behavior: re-raises exceptions from `find_era5_file`,
        and defaults index to 0 when `find_time_index` returns -1.
        """
        # Decide which locator to prefer: CLI `source` takes precedence,
        # otherwise fall back to the variable descriptor's primary source.
        preferred = (getattr(self.args, 'source', None) or getattr(var, '_primary_source', None) or 'era5').lower()

        source_filename = None
        try:
            if preferred == 'ifs':
                source_filename = var.find_ifs_file(init_timestamp, self.paths)
                if source_filename is None:
                    source_filename = var.find_era5_file(init_timestamp, self.paths)
            else:
                source_filename = var.find_era5_file(init_timestamp, self.paths)
                if source_filename is None:
                    source_filename = var.find_ifs_file(init_timestamp, self.paths)
        except Exception:
            # propagate locator exceptions as before
            raise

        if source_filename is None:
            return None, None

        idx = var.find_time_index(source_filename, init_timestamp)
        if idx == -1:
            idx = 0

        return source_filename, idx

    def _determine_hdate(self, nc_dataset: Any, var: Any, idx: Optional[int], init_timestamp: str) -> str:
        """Derive header date string from file variables or fallback to init_timestamp."""
        if (getattr(var, 'group', '') or '').lower() == 'invariant':
            return init_timestamp + ':00:00'

        raw_dt = None

        for key in ('utc_date', 'time', 'date'):
            try:
                if key in nc_dataset.variables:
                    raw_dt = nc_dataset.variables[key][idx]
                    break
            except Exception:
                raw_dt = None

        if raw_dt is None:
            return init_timestamp + ':00:00'

        try:
            ival = int(raw_dt)
            s = str(ival)
            if len(s) == 10:
                return intdate_to_string(ival)
            elif len(s) == 8:
                return intdate_to_string(int(s + '00'))
            else:
                return init_timestamp + ':00:00'
        except Exception:
            try:
                sraw = str(raw_dt)
                if sraw.isdigit():
                    if len(sraw) >= 10:
                        return intdate_to_string(int(sraw[:10]))
                    elif len(sraw) >= 8:
                        return intdate_to_string(int(sraw[:8] + '00'))
                    else:
                        return init_timestamp + ':00:00'
                else:
                    return init_timestamp + ':00:00'
            except Exception:
                return init_timestamp + ':00:00'

    def _get_varobj_and_field(self, nc_dataset: Any, var: Any, idx: Optional[int], source_filename: str):
        """Return (variable_obj, field_array, units, description). Logs and returns (None,...) when missing."""
        variable_obj = None
        try:
            variable_obj = nc_dataset.variables.get(var.ERA5name) if hasattr(nc_dataset.variables, 'get') else nc_dataset.variables[var.ERA5name]
        except Exception:
            variable_obj = None

        if variable_obj is None:
            debug('Variable %s not present in file %s; skipping', var.ERA5name, source_filename)
            return None, None, None, None

        units = getattr(variable_obj, 'units', '')
        description = getattr(variable_obj, 'long_name', '')

        try:
            i = int(idx) if idx is not None else 0
            field_array = variable_obj[i, :]
        except Exception:
            try:
                i = int(idx) if idx is not None else 0
                field_array = variable_obj[i]
            except Exception:
                field_array = variable_obj

        return variable_obj, field_array, units, description

    def _ensure_projection(self, var: Any, source_filename: str, nc_dataset: Any):
        """Return a projection object, populating `var.mapProj` if possible."""
        proj = var.mapProj
        if proj is not None:
            return proj

        try:
            grid = detect_grid(source_filename, nc_dataset)
            lats, lons = grid.get_lat_lon(nc_dataset)

            if lats is not None and lons is not None:
                start_lat = float(lats[0])
                start_lon = float(lons[0])

                if lats.size >= 2:
                    delta_lat = float(lats[1] - lats[0])
                else:
                    delta_lat = 0.0

                if lons.size >= 2:
                    delta_lon = float(lons[1] - lons[0])
                else:
                    delta_lon = 0.0

                proj = SimpleNamespace(
                    proj_code=0,
                    startlat=start_lat,
                    startlon=start_lon,
                    start_i_index=0,
                    start_j_index=0,
                    delta_latitude=delta_lat,
                    delta_longitude=delta_lon,
                    grid_spacing_x=0.0,
                    grid_spacing_y=0.0,
                    central_longitude=0.0,
                    standard_parallel_1=0.0,
                    standard_parallel_2=0.0,
                    earth_radius=6371229.0,
                )

                try:
                    var.mapProj = proj
                except Exception:
                    pass

        except Exception:
            proj = var.mapProj

        return proj


    def _process_level_or_surface_field(self, intermediate_file: Any, var: Any, field_array: Any, nc_dataset: Any, idx: int,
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
        arr = np.asarray(field_array)

        if arr.ndim == 0:
            slab = arr.reshape((1, 1))
        elif arr.ndim == 1:
            slab = arr.reshape((1, arr.shape[0]))
        elif arr.ndim == 2:
            slab = arr
        else:
            slab = None

        if slab is not None:
            xlvl = SURFACE_SENTINEL
            if var.outVarName == 'SOILGEO':
                xlvl = SOILGEO_SENTINEL
            elif var.outVarName == 'PMSL':
                xlvl = PMSL_SENTINEL

            self._write_field_and_run_diagnostics(intermediate_file, var, slab, xlvl, proj,
                                                  hdate, units, map_source, desc)
            return
        nlevels = nc_dataset.dimensions['level'].size
        for level_idx in range(nlevels):
            slab = field_array[level_idx, :, :]
            if self.args.isobaric:
                xlvl = float(nc_dataset.variables['level'][level_idx]) * 100.0
            else:
                xlvl = float(nc_dataset.variables['level'][level_idx])

            self._write_field_and_run_diagnostics(intermediate_file, var, slab, xlvl, proj,
                                                  hdate, units, map_source, desc)


    def _write_field_and_run_diagnostics(self, intermediate_file: Any, var: Any, slab: Any, xlvl: float, proj: Any,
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
        debug_flag = bool(getattr(self.args, 'debug', False))

        if debug_flag:
            try:
                slab_shape = np.asarray(slab).shape
            except Exception:
                slab_shape = None

            print(f"    DEBUG WRITE: var={var.outVarName} level={xlvl} hdate={hdate} units='{units}' map_source='{map_source.strip()}' desc='{desc}' slab_shape={slab_shape}")

        if var.outVarName in self.dont_output:
            print(f"{var.outVarName} is NOT being written to the intermediate file at level {xlvl}")
        else:
            write_intermediate_data(intermediate_file, slab, xlvl, proj, var.outVarName, hdate,
                       units, map_source, desc)
            if debug_flag:
                print(f"    DEBUG WRITE: completed write for {var.outVarName} at level {xlvl}")

        for diag in self.diagnostics:
            diag.process(var.outVarName, xlvl, proj, hdate, slab, intermediate_file)
