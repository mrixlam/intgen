#!/usr/bin/env python3

"""
IntGen Core Module: Intermediate File Processor for Variable Extraction and Diagnostic Dispatch

This module defines the `IntProcessor` class which encapsulates the logic for iterating over a range of initialization timestamps, locating source files, extracting variable data, and writing intermediate slabs while invoking diagnostics. The processor is designed to be flexible with respect to data sources (ERA5, IFS, GFS) and variable configurations, and includes robust error handling and debug output to assist with troubleshooting. The implementation relies on netCDF4 for file access and assumes variable descriptors provide methods for locating files and time indices. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
import datetime
import numpy as np
from types import SimpleNamespace
from typing import Set, Iterable, Any, Sequence, Optional, Tuple

from intgen.grid import detect_grid
from intgen.core.constants import SURFACE_SENTINEL, SOILGEO_SENTINEL, PMSL_SENTINEL
from intgen.utils import datetime_to_string, write_intermediate_data, intdate_to_string, debug


class IntProcessor:
    """Intermediate File Processor for Variable Extraction and Diagnostic Dispatch. """

    def __init__(self: "IntProcessor", 
                 args: Any, 
                 variables: Iterable[Any], 
                 diagnostics: Iterable[Any], 
                 dont_output: Iterable[str], 
                 paths: Optional[Sequence[str]] = None) -> None:
        """
        This constructor initializes the IntProcessor with configuration and metadata. It stores the provided arguments as instance attributes for use in processing. The `variables` and `diagnostics` are expected to be iterables of objects that conform to specific interfaces (e.g., variable descriptors with `outVarName` and diagnostic instances with a `process(...)` method). The `dont_output` set is used to track variables that should be excluded from intermediate file writing. The optional `paths` parameter can be used to provide base search paths for file locating helpers. 

        Parameters:
            args (Any): Parsed command-line arguments or configuration object.
            variables (Iterable[Any]): Iterable of variable descriptor objects.
            diagnostics (Iterable[Any]): Iterable of diagnostic instances to run on each field.
            dont_output (Iterable[str]): Iterable of variable output names to exclude from writing.
            paths (Optional[Sequence[str]]): Optional sequence of base paths for file locating. 

        Returns:
            None
        """
        self.args = args
        self.variables = variables
        self.diagnostics = diagnostics
        self.dont_output = set(dont_output)
        self.paths = paths
        self.selected_vars: Set[str] = set(v.outVarName for v in variables)

    def process_range(self: "IntProcessor", 
                      start_date: datetime.datetime, 
                      end_date: datetime.datetime, 
                      interval: datetime.timedelta, 
                      writer: Any) -> None:
        """
        This method orchestrates the processing of a range of initialization timestamps. It iterates from `start_date` to `end_date` in steps of `interval`, and for each timestamp it generates an intermediate file by invoking `process_time_record`. The method also includes debug output to indicate progress and variable availability when the debug flag is set. The `writer` parameter is expected to provide a method for obtaining intermediate file writers, which are used to write the processed slabs. 

        Parameters:
            start_date (datetime.datetime): Starting initialization date for processing.
            end_date (datetime.datetime): Ending initialization date for processing.
            interval (datetime.timedelta): Time delta to step between initialization timestamps.
            writer (Any): Writer factory or module that can produce intermediate file writers. 

        Returns:
            None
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

    def _print_variable_availability(self: "IntProcessor", 
                                     current_date: datetime.datetime) -> None:
        """
        This helper method prints the availability of variables for a given initialization timestamp when the debug flag is set. It iterates over the variable descriptors, builds a mapping of unique specifications, and queries each specification for available variables at the current date. The output includes the variable names and their corresponding source file paths, organized by group (e.g., 'isobaric', 'modlevel', 'common'). This diagnostic information can assist with troubleshooting missing data or configuration issues. 

        Parameters:
            current_date (datetime.datetime): Datetime to probe for availability.

        Returns:
            None
        """
        print("\n------------------------------ Reading analysis data ------------------------------\n")
        
        isobaric_mode = bool(getattr(self.args, 'isobaric', False))
        groups_to_check = ['isobaric', 'common'] if isobaric_mode else ['modlevel', 'common']
        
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
                time_variable_dict = spec.build_time_variable_dictionary([current_date], verbose=False, groups=groups_to_check)
                timestamp_group_map = time_variable_dict.get(current_date, {})
            except Exception:
                timestamp_group_map = {}

            for group_name in groups_to_check:
                variable_descriptors = timestamp_group_map.get(group_name, []) or []
                output_name_path_pairs = []
                for variable_descriptor_entry in variable_descriptors:
                    if variable_descriptor_entry.get('available'):
                        output_variable_name = variable_descriptor_entry.get('outVarName') or ''
                        source_file_path = variable_descriptor_entry.get('path') or ''
                        output_name_path_pairs.append((output_variable_name, source_file_path))
                if not output_name_path_pairs:
                    continue
                max_output_name_length = max((len(r[0]) for r in output_name_path_pairs), default=0) + 5
                for output_variable_name, source_file_path in output_name_path_pairs:
                    print(f"    {output_variable_name.ljust(max_output_name_length)}: {source_file_path}")

    def _determine_prefix(self: "IntProcessor", 
                          source: Optional[str]) -> str:
        """
        This helper method determines the normalized output prefix based on the provided source identifier. It accepts a string (e.g., 'era5', 'ifs', 'gfs') and returns a standardized prefix ('ERA5', 'IFS', 'GFS') for use in intermediate file naming. If the input source is unrecognized or not provided, it defaults to 'ERA5' and logs a debug message indicating the fallback. This method centralizes the logic for mapping data sources to output prefixes, ensuring consistency across the processing pipeline. 

        Parameters:
            source (Optional[str]): Input source identifier (e.g., 'era5', 'ifs', 'gfs'). 

        Returns:
            str: Normalized output prefix corresponding to the source, defaulting to 'ERA5' when unrecognized. 
        """
        normalised_source_name = (source or '').lower()
        if normalised_source_name == 'era5':
            return 'ERA5'
        elif normalised_source_name == 'ifs':
            return 'IFS'
        elif normalised_source_name == 'gfs':
            return 'GFS'
        else:
            debug("Unknown data source '%s' — defaulting output prefix to 'ERA5'", source)
            return 'ERA5'

    def process_time_record(self: "IntProcessor", 
                            init_timestamp: str, 
                            intermediate_file: Any, 
                            writer: Any) -> None:
        """
        This method processes a single initialization timestamp to produce an intermediate file. It iterates over the configured variables, locates the appropriate source file and time index for each variable, and then delegates to specialized helper methods to handle NetCDF (ERA5/IFS) or GRIB (GFS) processing. The method includes error handling to log issues with file location and variable extraction, allowing it to continue processing other variables even if some fail. The `intermediate_file` is used to write the processed slabs, and the `writer` is passed down to assist with any additional writing needs. Debug output is included to indicate progress and variable details when the debug flag is set. 

        Parameters:
            init_timestamp (str): Initialization date in 'YYYY-MM-DD_HH' format.
            intermediate_file (Any): Intermediate writer instance that will receive slabs.
            writer (Any): Writer factory or module that can produce writer objects.

        Returns:
            None
        """
        print("\n------------------------------ Generating intermediate files ------------------------------\n")

        product_name = getattr(self.args, 'source', None)
        product_name = str(product_name).upper() if product_name else 'ERA5'
        is_gfs = product_name == 'GFS'

        for var in self.variables:
            if var.outVarName not in self.selected_vars:
                continue

            try:
                source_filename, time_index = self._locate_file_and_index(var, init_timestamp)
            except Exception as e:
                print(str(e))
                raise

            if not source_filename:
                debug('{} file not found for variable {} at {}; skipping', product_name, var.outVarName, init_timestamp)
                continue

            grib_filter_key = getattr(var, 'data', None) or ''

            if is_gfs:
                self._process_gfs_variable(var, source_filename, grib_filter_key,
                                           init_timestamp, intermediate_file, writer, product_name)
            else:
                self._process_netcdf_variable(var, source_filename, time_index,
                                              init_timestamp, intermediate_file, writer, product_name)

    def _process_netcdf_variable(self: "IntProcessor", 
                                 var: Any, 
                                 source_filename: str, 
                                 time_index: Optional[int],
                                 init_timestamp: str, 
                                 intermediate_file: Any, 
                                 writer: Any, 
                                 product_name: str) -> None:
        """
        This method processes a single variable from a NetCDF file (ERA5 or IFS). It opens the specified NetCDF file, determines the appropriate header date, extracts the variable data and metadata, ensures a projection object is available, and then delegates to a helper method to handle writing the field slabs and invoking diagnostics. The method includes error handling to log issues with variable extraction and projection construction, allowing it to skip problematic variables while continuing with others. Debug output is included to show variable details when the debug flag is set. 

        Parameters:
            var (Any): Variable descriptor providing metadata (e.g., `outVarName`, `ERA5name`).
            source_filename (str): Path to the source NetCDF file.
            time_index (Optional[int]): Time index within the source file (may be None).
            init_timestamp (str): Initialization timestamp in 'YYYY-MM-DD_HH' format.
            intermediate_file (Any): Intermediate writer instance that receives slabs.
            writer (Any): Writer factory or module used to create writers.
            product_name (str): Upper-case product/source name used for headers.

        Returns:
            None
        """
        from netCDF4 import Dataset

        with Dataset(source_filename) as nc_dataset:
            time_index = time_index if time_index is not None else 0
            time_index_int = int(time_index)
            header_date = self._determine_hdate(nc_dataset, var, time_index_int, init_timestamp)

            print('\n    Converting ' + var.outVarName + ' at ' + header_date)

            map_source = f"{product_name} analysis grid          "

            variable_obj, field_array, units, description = self._get_varobj_and_field(nc_dataset, var, time_index_int, source_filename)

            if variable_obj is None:
                return

            projection = self._ensure_projection(var, source_filename, nc_dataset)

            if bool(getattr(self.args, 'debug', False)):
                try:
                    shape = np.asarray(field_array).shape
                except Exception:
                    shape = None

                print(f"\n    DEBUG: var={var.outVarName} source_name={var.data} file={source_filename} idx={time_index} units='{units}' desc='{description}' shape={shape}\n")

            units = units or ''
            description = description or ''

            self._process_level_or_surface_field(intermediate_file, var, field_array, nc_dataset, time_index_int,
                                                  projection, header_date, units, map_source, description)

    def _process_gfs_variable(self: "IntProcessor", 
                              var: Any, 
                              source_filename: str, 
                              filter_key: str, 
                              init_timestamp: str, 
                              intermediate_file: Any, 
                              writer: Any, 
                              product_name: str) -> None:
        """
        This method processes a single variable from a GFS GRIB2 file. It opens the GRIB file using a `GribDataset` adapter, determines the header date from the GRIB metadata, extracts the specified variable using the provided filter key, ensures a projection object is available, and then delegates to a helper method to handle writing the field slabs and invoking diagnostics. The method includes error handling to log issues with variable extraction and projection construction, allowing it to skip problematic variables while continuing with others. Debug output is included to show variable details when the debug flag is set. 

        Parameters:
            var (Any): Variable descriptor providing metadata (e.g., `outVarName`, `ERA5name`).
            source_filename (str): Path to the source GRIB file.
            filter_key (str): Key used to filter the GRIB variables (e.g., 'temperature').
            init_timestamp (str): Initialization timestamp in 'YYYY-MM-DD_HH' format.
            intermediate_file (Any): Intermediate writer instance that receives slabs.
            writer (Any): Writer factory or module used to create writers.
            product_name (str): Upper-case product/source name used for headers. 

        Returns:
            None
        """
        from intgen.core.grib_adapter import GribDataset

        with GribDataset(source_filename, filter_keys=[filter_key]) as gds:
            header_date = init_timestamp + ':00:00'
            if gds.valid_date is not None:
                try:
                    header_date = gds.valid_date.strftime('%Y-%m-%d_%H:%M:%S')
                except Exception:
                    pass

            print('\n    Converting ' + var.outVarName + ' at ' + header_date)

            map_source = f"{product_name} analysis grid          "

            grib_variable_object = gds.variables.get(filter_key)

            if grib_variable_object is None:
                debug('GFS variable {} (filter={}) not found in {}; skipping',
                      var.outVarName, filter_key, source_filename)
                return

            units = grib_variable_object.units or ''
            description = grib_variable_object.long_name or ''
            field_array = grib_variable_object[0]  # time index 0

            projection = self._ensure_projection_gfs(var, gds)

            if bool(getattr(self.args, 'debug', False)):
                try:
                    shape = np.asarray(field_array).shape
                except Exception:
                    shape = None
                print(f"\n    DEBUG: var={var.outVarName} filter={filter_key} file={source_filename} units='{units}' desc='{description}' shape={shape}\n")

            self._process_gfs_level_or_surface(intermediate_file, var, field_array, gds,
                                                projection, header_date, units, map_source, description)

    def _ensure_projection_gfs(self: "IntProcessor", 
                               var: Any, 
                               gds: Any) -> Any:
        """
        This helper method ensures that a projection object is available for a GFS variable. If `var.mapProj` is already set, it returns that object immediately. Otherwise, it attempts to construct a minimal projection-like namespace by extracting latitude and longitude arrays from the provided `GribDataset` instance. It calculates the starting coordinates and grid spacing based on the first two points in the latitude and longitude arrays. If successful, it assigns this projection object back to `var.mapProj` for future use. If any step fails (e.g., missing lat/lon arrays), it falls back to returning the existing `var.mapProj` value, which may be None. 

        Parameters:
            var (Any): Variable descriptor which may hold `mapProj`.
            gds (Any): Open `GribDataset` instance used to extract lat/lon arrays.

        Returns:
            Any: Projection-like object or None when projection cannot be constructed. 
        """
        projection_object = var.mapProj

        if projection_object is not None:
            return projection_object

        try:
            source_latitudes = gds.get_latitudes()
            source_longitudes = gds.get_longitudes()

            start_lat = float(source_latitudes[0])
            start_lon = float(source_longitudes[0])
            delta_lat = float(source_latitudes[1] - source_latitudes[0]) if source_latitudes.size >= 2 else 0.0
            delta_lon = float(source_longitudes[1] - source_longitudes[0]) if source_longitudes.size >= 2 else 0.0

            projection_object = SimpleNamespace(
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
                var.mapProj = projection_object
            except Exception:
                pass
        except Exception:
            projection_object = var.mapProj

        return projection_object

    def _process_gfs_level_or_surface(self: "IntProcessor", 
                                      intermediate_file: Any, 
                                      var: Any, 
                                      field_array: Any,
                                      gds: Any, 
                                      projection: Any, 
                                      header_date: str, 
                                      units: str,
                                      map_source: str, 
                                      description: str) -> None:
        """
        This method processes a GFS variable that may be either a surface field or a multi-level field. It first attempts to coerce the input `field_array` into a 2-D surface slab; if successful, it treats the variable as a surface field and writes it directly. If the coercion returns None, it assumes the variable is a 3-D isobaric field and iterates over each vertical level, writing slabs for each level while determining the appropriate pressure level from the `GribDataset`. The method includes diagnostic logging for surface pressure fields and applies clamping for soil moisture variables to handle floating-point artifacts. Debug output is included to show variable details when the debug flag is set.

        Parameters:
            intermediate_file (Any): Intermediate writer instance that receives slabs.
            var (Any): Variable descriptor providing metadata (e.g., `outVarName`).
            field_array (Any): Raw data array extracted from the GRIB variable.
            gds (Any): Open `GribDataset` instance used to extract pressure levels.
            projection (Any): Projection object to include in the header.
            header_date (str): Header date string to include in the intermediate file.
            units (str): Units string extracted from the GRIB variable.
            map_source (str): Map source string to include in the header.
            description (str): Description string extracted from the GRIB variable.

        Returns:
            None
        """
        field_data = np.asarray(field_array)
        data_slab = self._coerce_field_to_surface_slab(field_data)

        if data_slab is not None:
            vertical_level_pa = self._determine_surface_level_sentinel(var.outVarName)
            data_slab = self._clamp_negative_soil_moisture(var.outVarName, data_slab)
            self._log_surface_pressure_stats(var.outVarName, data_slab, vertical_level_pa)
            self._write_field_and_run_diagnostics(intermediate_file, var, data_slab, vertical_level_pa, projection,
                                                  header_date, units, map_source, description)
            return

        num_levels = field_data.shape[0]
        pressure_levels_hpa = gds.get_pressure_levels()

        print(f"\n=== Writing {var.outVarName} with {num_levels} levels ===")

        for level_index in range(num_levels):
            data_slab = field_data[level_index, :, :]
            if pressure_levels_hpa is not None and level_index < len(pressure_levels_hpa):
                vertical_level_pa = float(pressure_levels_hpa[level_index]) * 100.0  # hPa → Pa
            else:
                vertical_level_pa = float(level_index + 1) * 100.0
            self._write_field_and_run_diagnostics(intermediate_file, var, data_slab, vertical_level_pa, projection,
                                                  header_date, units, map_source, description)

        print(f"✓ {var.outVarName}: Wrote {num_levels} levels\n")

    def _locate_file_and_index(self: "IntProcessor", 
                               var: Any, 
                               init_timestamp: str) -> Tuple[Optional[str], Optional[int]]:
        """
        This helper method locates the appropriate source file and time index for a given variable descriptor and initialization timestamp. It determines the preferred data source based on the CLI `source` argument or the variable descriptor's primary source, and then attempts to find the corresponding file using the variable's locator methods. The method includes logic to fall back to alternative sources (e.g., ERA5 if IFS is not found) when no explicit source is specified. If a file is found, it retrieves the time index for the given timestamp; if not found, it returns (None, None). The method propagates exceptions from the locator methods to allow for error handling at a higher level. 

        Parameters:
            var (Any): Variable descriptor which may provide locator methods and primary source information.
            init_timestamp (str): Initialization timestamp in 'YYYY-MM-DD_HH' format used for file locating. 

        Returns:
            Tuple[Optional[str], Optional[int]]: A tuple containing the path to the located source file (or None if not found) and the corresponding time index (or None if not found). 
        """
        cli_source = getattr(self.args, 'source', None)
        preferred = (cli_source or getattr(var, '_primary_source', None) or 'era5').lower()
        source_filename = None

        try:
            if preferred == 'gfs':
                source_filename = var.find_gfs_file(init_timestamp, self.paths) if hasattr(var, 'find_gfs_file') else var.find_era5_file(init_timestamp, self.paths)
            elif preferred == 'ifs':
                source_filename = var.find_ifs_file(init_timestamp, self.paths)
                if not source_filename and cli_source is None:
                    source_filename = var.find_era5_file(init_timestamp, self.paths)
            else:
                source_filename = var.find_era5_file(init_timestamp, self.paths)
                if not source_filename and cli_source is None:
                    source_filename = var.find_ifs_file(init_timestamp, self.paths)
        except Exception:
            raise

        if not source_filename:
            return None, None

        time_index = var.find_time_index(source_filename, init_timestamp)

        if time_index == -1:
            time_index = 0

        return source_filename, time_index

    def _determine_hdate(self: "IntProcessor", 
                         nc_dataset: Any, 
                         var: Any, 
                         idx: Optional[int], 
                         init_timestamp: str) -> str:
        """
        This helper method determines the header date string to include in the intermediate file header. It attempts to extract a raw datetime value from common time/date variables in the NetCDF dataset (e.g., 'utc_date', 'time', 'date') using the provided index. If a raw value is found, it tries to parse it as an integer timestamp and convert it to a string; if that fails, it checks if it's a digit string and processes it accordingly. If all parsing attempts fail or if no time variable is found, it falls back to using the provided `init_timestamp` with ':00:00' appended. This method ensures that a reasonable header date is included even when the source dataset has non-standard time representations. 

        Parameters:
            nc_dataset (Any): Open netCDF4 Dataset instance to query for time variables.
            var (Any): Variable descriptor which may provide context for time variable selection.
            idx (Optional[int]): Time index to select from the candidate time variables.
            init_timestamp (str): Initialization timestamp in 'YYYY-MM-DD_HH' format used as a fallback. 

        Returns:
            str: A header date string in 'YYYY-MM-DD_HH:MM:SS' format derived from the dataset or a fallback based on `init_timestamp`.
        """
        raw_datetime_value = None

        for candidate_time_var_name in ('utc_date', 'time', 'date'):
            try:
                if candidate_time_var_name in nc_dataset.variables:
                    raw_datetime_value = nc_dataset.variables[candidate_time_var_name][idx]
                    break
            except Exception:
                raw_datetime_value = None

        if raw_datetime_value is None:
            return init_timestamp + ':00:00'

        try:
            integer_timestamp = int(raw_datetime_value)
            timestamp_string = str(integer_timestamp)
            if len(timestamp_string) == 10:
                return intdate_to_string(integer_timestamp)
            elif len(timestamp_string) == 8:
                return intdate_to_string(int(timestamp_string + '00'))
            else:
                return init_timestamp + ':00:00'
        except Exception:
            try:
                string_datetime_value = str(raw_datetime_value)
                if string_datetime_value.isdigit():
                    if len(string_datetime_value) >= 10:
                        return intdate_to_string(int(string_datetime_value[:10]))
                    elif len(string_datetime_value) >= 8:
                        return intdate_to_string(int(string_datetime_value[:8] + '00'))
                    else:
                        return init_timestamp + ':00:00'
                else:
                    return init_timestamp + ':00:00'
            except Exception:
                return init_timestamp + ':00:00'

    def _get_varobj_and_field(self: "IntProcessor", 
                              nc_dataset: Any, 
                              var: Any, 
                              idx: Optional[int], 
                              source_filename: str) -> Tuple[Optional[Any], Optional[Any], Optional[str], Optional[str]]:
        """
        This helper method retrieves the variable object and corresponding field array from the NetCDF dataset for a given variable descriptor and time index. It first attempts to access the variable using the `ERA5name` attribute of the variable descriptor; if that fails, it performs a case-insensitive search through the dataset variables. If the variable is found, it extracts the units and description attributes, and then tries to index into the variable using the provided time index. The method includes error handling to manage cases where the variable is missing or indexing fails, returning None values in those cases. Debug output is included to indicate when a variable is not present in the file. 

        Parameters:
            nc_dataset (Any): Open netCDF4 Dataset instance to query for the variable.
            var (Any): Variable descriptor which provides the `ERA5name` attribute for lookup.
            idx (Optional[int]): Time index to select from the variable's data array.
            source_filename (str): Path to the source file used for debug logging. 

        Returns:
            Tuple[Optional[Any], Optional[Any], Optional[str], Optional[str]]: A tuple containing the variable object (or None if not found), the extracted field array (or None if extraction fails), the units string (or None if not found), and the description string (or None if not found). 
        """
        variable_obj = None
        era5_name = var.data or ''
        try:
            variable_obj = nc_dataset.variables.get(era5_name) if hasattr(nc_dataset.variables, 'get') else nc_dataset.variables[era5_name]
        except Exception:
            variable_obj = None

        if variable_obj is None and era5_name:
            lowercase_era5_name = era5_name.lower()
            for dataset_variable_key in nc_dataset.variables:
                if dataset_variable_key.lower() == lowercase_era5_name:
                    variable_obj = nc_dataset.variables[dataset_variable_key]
                    break

        if variable_obj is None:
            debug('Variable %s not present in file %s; skipping', era5_name, source_filename)
            return None, None, None, None

        units = getattr(variable_obj, 'units', '')
        description = getattr(variable_obj, 'long_name', '')

        try:
            time_index_int = int(idx) if idx is not None else 0
            field_array = variable_obj[time_index_int, :]
        except Exception:
            try:
                time_index_int = int(idx) if idx is not None else 0
                field_array = variable_obj[time_index_int]
            except Exception:
                field_array = variable_obj

        return variable_obj, field_array, units, description

    def _ensure_projection(self: "IntProcessor", 
                           var: Any, 
                           source_filename: str, 
                           nc_dataset: Any) -> Any:
        """
        This helper method ensures that a projection object is available for a NetCDF variable. If `var.mapProj` is already set, it returns that object immediately. Otherwise, it attempts to construct a minimal projection-like namespace by detecting the grid from the source file and extracting latitude and longitude arrays. It calculates the starting coordinates and grid spacing based on the first two points in the latitude and longitude arrays. If successful, it assigns this projection object back to `var.mapProj` for future use. If any step fails (e.g., missing lat/lon arrays), it falls back to returning the existing `var.mapProj` value, which may be None. 

        Parameters:
            var (Any): Variable descriptor which may hold `mapProj`.
            source_filename (str): Path to the source NetCDF file used for grid detection.
            nc_dataset (Any): Open netCDF4 Dataset instance used to extract lat/lon arrays. 

        Returns:
            Any: Projection-like object or None when projection cannot be constructed. 
        """
        projection_object = var.mapProj

        if projection_object is not None:
            return projection_object

        try:
            grid = detect_grid(source_filename, nc_dataset)
            source_latitudes, source_longitudes = grid.get_lat_lon(nc_dataset)

            if source_latitudes is not None and source_longitudes is not None:
                start_lat = float(source_latitudes[0])
                start_lon = float(source_longitudes[0])

                if source_latitudes.size >= 2:
                    delta_lat = float(source_latitudes[1] - source_latitudes[0])
                else:
                    delta_lat = 0.0

                if source_longitudes.size >= 2:
                    delta_lon = float(source_longitudes[1] - source_longitudes[0])
                else:
                    delta_lon = 0.0

                projection_object = SimpleNamespace(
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
                    var.mapProj = projection_object
                except Exception:
                    pass

        except Exception:
            projection_object = var.mapProj

        return projection_object

    @staticmethod
    def _coerce_field_to_surface_slab(field_data: np.ndarray) -> Optional[np.ndarray]:
        """
        This helper method attempts to coerce an input field array of any dimensionality into a 2-D slab suitable for surface fields. If the input is a scalar (0-D), it reshapes it to (1, 1). If it's a 1-D array, it reshapes it to (1, N) where N is the length of the array. If it's already a 2-D array, it returns it unchanged. For any higher-dimensional input (e.g., 3-D or more), it returns None, indicating that the field should be treated as a multi-level variable rather than a surface field. This method provides a flexible way to handle various input shapes while ensuring that surface fields are consistently represented as 2-D slabs. 

        Parameters:
            field_data (np.ndarray): Input field array of arbitrary dimensionality. 

        Returns:
            Optional[np.ndarray]: A 2-D array if the input was 0-D, 1-D, or already 2-D; otherwise, None for higher-dimensional inputs. 
        """
        if field_data.ndim == 0:
            return field_data.reshape((1, 1))

        if field_data.ndim == 1:
            return field_data.reshape((1, field_data.shape[0]))

        if field_data.ndim == 2:
            return field_data

        return None

    @staticmethod
    def _determine_surface_level_sentinel(var_name: str) -> float:
        """
        This helper method determines the appropriate vertical level sentinel code for a surface field based on the variable name. It checks if the variable name corresponds to soil geometry or soil height fields (e.g., 'SOILGEO', 'SOILHGT') and returns the `SOILGEO_SENTINEL` code. If the variable name is 'PMSL', it returns the `PMSL_SENTINEL` code. For all other variable names, it defaults to returning the `SURFACE_SENTINEL` code. This method centralizes the logic for assigning vertical level codes to surface fields based on their semantic meaning, which is important for correctly interpreting the data in downstream processing. 

        Parameters:
            var_name (str): The WPS variable name used to determine the appropriate sentinel code. 

        Returns:
            float: The vertical level sentinel code corresponding to the variable name, which may be `SOILGEO_SENTINEL`, `PMSL_SENTINEL`, or `SURFACE_SENTINEL`. 
        """
        if var_name in ('SOILGEO', 'SOILHGT'):
            return SOILGEO_SENTINEL

        if var_name == 'PMSL':
            return PMSL_SENTINEL

        return SURFACE_SENTINEL

    @staticmethod
    def _clamp_negative_soil_moisture(var_name: str, 
                                      data_slab: np.ndarray) -> np.ndarray:
        """
        This helper method applies clamping to soil moisture fields to handle floating-point artifacts that may produce small negative values. It checks if the variable name starts with 'SM' (indicating a soil moisture variable) and, if so, counts the number of negative values in the provided data slab. If any negative values are found, it logs a warning with the count and minimum value, and then applies `np.maximum` to clamp all negative values to zero. For non-soil moisture variables, it returns the data slab unchanged. This method ensures that soil moisture fields do not contain physically implausible negative values due to numerical issues in the source data. 

        Parameters:
            var_name (str): The WPS variable name used to determine if clamping should be applied (only applies to variables starting with 'SM').
            data_slab (np.ndarray): The 2-D array of field data for a surface variable, which may contain negative values that need to be clamped. 

        Returns:
            np.ndarray: The potentially modified data slab with negative soil moisture values clamped to zero, or the original slab if no clamping was needed or applicable. 
        """
        if not var_name.startswith('SM'):
            return data_slab
        neg_count = int(np.sum(data_slab < 0))
        if neg_count > 0:
            print(f"  ⚠️  {var_name}: Found {neg_count} negative values (min={np.min(data_slab):.3e})")
            print("      Clamping to zero (floating-point artifacts)")
            data_slab = np.maximum(data_slab, 0.0)
        return data_slab

    @staticmethod
    def _log_surface_pressure_stats(var_name: str, 
                                    data_slab: np.ndarray, 
                                    vertical_level_pa: float) -> None:
        """
        This helper method logs diagnostic statistics for surface pressure fields. It checks if the variable name corresponds to surface pressure (e.g., 'PSFC', 'SP') and, if so, computes the minimum, maximum, mean, and counts of NaN and Inf values in the provided data slab. It then prints a formatted summary of these statistics, including the vertical level code and data shape. If any NaN or Inf values are present, it logs critical warnings with the counts. Additionally, if the mean surface pressure is outside a reasonable range (e.g., less than 50,000 Pa or greater than 110,000 Pa), it logs a warning indicating that the mean pressure seems unusual. For non-surface pressure variables, this method does not produce any output. 

        Parameters:
            var_name (str): The WPS variable name used to determine if the diagnostics should be applied (only applies to 'PSFC' and 'SP').
            data_slab (np.ndarray): The 2-D array of field data for the surface pressure variable, used to compute statistics.
            vertical_level_pa (float): The vertical level code in Pa associated with the surface field, included in the log output for context.

        Returns:
            None
        """
        if var_name not in ('PSFC', 'SP'):
            return

        sp_min = float(np.min(data_slab))
        sp_max = float(np.max(data_slab))
        sp_mean = float(np.mean(data_slab))
        has_nan = bool(np.any(np.isnan(data_slab)))
        has_inf = bool(np.any(np.isinf(data_slab)))

        print(f"\n✓ Processing {var_name} (surface field):")
        print(f"    Level code: {vertical_level_pa}")
        print(f"    Data shape: {data_slab.shape}")
        print(f"    Pressure range: [{sp_min:.2f}, {sp_max:.2f}] Pa")
        print(f"    Mean pressure: {sp_mean:.2f} Pa")

        if has_nan:
            print(f"    ⚠️  CRITICAL: Contains {int(np.sum(np.isnan(data_slab)))} NaN values!")

        if has_inf:
            print(f"    ⚠️  CRITICAL: Contains {int(np.sum(np.isinf(data_slab)))} Inf values!")

        if sp_mean < 50000 or sp_mean > 110000:
            print(f"    ⚠️  WARNING: Mean surface pressure {sp_mean:.2f} Pa seems unusual!")
            print("       Expected ~100000 Pa at sea level")

    @staticmethod
    def _find_level_dimension(nc_dataset: Any) -> str:
        """
        This helper method identifies the name of the vertical level dimension in a NetCDF dataset by checking for common dimension names used in meteorological datasets. It iterates through a list of candidate dimension names (e.g., 'level', 'model_level', 'pressure_level', 'isobaricInhPa') and returns the first one that is present in the dataset's dimensions. If none of the expected dimension names are found, it raises a KeyError with a message indicating the issue and listing the available dimensions. This method abstracts away the variability in dimension naming conventions across different datasets, allowing the rest of the processing code to work with a consistent level dimension name. 

        Parameters:
            nc_dataset (Any): Open netCDF4 Dataset instance to query for dimensions. 

        Returns:
            str: The name of the vertical level dimension found in the dataset, which may be 'level', 'model_level', 'pressure_level', or 'isobaricInhPa'. 
        """
        for candidate_dim in ('level', 'model_level', 'pressure_level', 'isobaricInhPa'):
            if candidate_dim in nc_dataset.dimensions:
                return candidate_dim
        raise KeyError(
            f"Cannot find level dimension in {list(nc_dataset.dimensions.keys())}; "
            f"expected one of 'level', 'model_level', 'pressure_level', 'isobaricInhPa'"
        )

    def _compute_ordered_level_indices(self: "IntProcessor", 
                                       nc_dataset: Any, 
                                       level_dim: str, 
                                       nlevels: int) -> list:
        """
        This helper method computes the ordered list of level indices for writing multi-level fields, ensuring that the levels are ordered from top to bottom (ascending pressure) as expected by MPAS. For isobaric data, it assumes the levels are already in the correct order. For model-level data, it attempts to compute the pressure at the first and last levels using ECMWF hybrid coefficients and a standard surface pressure reference. If it detects that the levels are ordered from bottom to top (surface first), it reverses the order of the indices and logs this action. If any step in determining the level ordering fails, it logs a warning and proceeds with the original order, which may lead to interpolation issues in MPAS. This method ensures that the vertical level ordering is correct for MPAS while providing robust handling of different dataset conventions. 

        Parameters:
            nc_dataset (Any): Open netCDF4 Dataset instance providing the level coordinate.
            level_dim (str): Name of the level dimension in the dataset.
            nlevels (int): Total number of vertical levels in the dataset. 

        Returns:
            list: An ordered list of level indices that should be used for writing, potentially reversed to ensure top-to-bottom ordering for MPAS. 
        """
        ordered_indices = list(range(nlevels))
        if self.args.isobaric:
            return ordered_indices
        try:
            from intgen.core.hybrid_coords import compute_full_level_pressure
            standard_surface_pressure = 101325.0  # Pa

            first_level_num = int(nc_dataset.variables[level_dim][0])
            last_level_num = int(nc_dataset.variables[level_dim][-1])

            first_pressure = compute_full_level_pressure(standard_surface_pressure, first_level_num)
            last_pressure = compute_full_level_pressure(standard_surface_pressure, last_level_num)

            if first_pressure > last_pressure:
                print("\n=== Vertical level ordering ===")
                print("  Detected: bottom-to-top (surface first)")
                print("  Action: Flipping to top-to-bottom (MPAS expects TOA first)")
                print(f"  Original: level[0]={first_level_num} ({first_pressure:.1f} Pa, surface) "
                      f"→ level[{nlevels-1}]={last_level_num} ({last_pressure:.1f} Pa, top)")
                print(f"  Flipped:  level[0]={last_level_num} ({last_pressure:.1f} Pa, top) "
                      f"→ level[{nlevels-1}]={first_level_num} ({first_pressure:.1f} Pa, surface)")
                return list(reversed(ordered_indices))

            print("\n=== Vertical level ordering ===")
            print("  Detected: top-to-bottom (TOA first - correct for MPAS)")
            print("  No flipping needed - MPAS expects ascending pressure")
        except Exception as exc:
            print(f"  ⚠️  WARNING: Could not determine level ordering: {exc}")
            print("     Proceeding with original order (may cause MPAS interpolation issues)")

        return ordered_indices

    def _compute_level_pressure_pa(self: "IntProcessor", 
                                   nc_dataset: Any, 
                                   level_dim: str, 
                                   level_idx: int,
                                   write_sequence_index: int, 
                                   num_levels: int) -> float:
        """
        This helper method computes the pressure in Pascals for a given level index, which is necessary for correctly writing multi-level fields to MPAS. For isobaric datasets, it simply converts the level coordinate from hPa to Pa. For model-level datasets, it attempts to compute the pressure using ECMWF hybrid coefficients and a standard surface pressure reference. It also includes logging to indicate the pressure values at the first and last levels being written, which can help verify that the levels are ordered correctly. If any step in computing the pressure fails, it logs a warning and falls back to using the raw level number as a proxy for pressure, which may lead to incorrect MPAS pressure values but allows processing to continue. 

        Parameters:
            nc_dataset (Any): Open netCDF4 Dataset instance providing the level coordinate.
            level_dim (str): Name of the level dimension in the dataset.
            level_idx (int): Index of the current level being processed.
            write_sequence_index (int): Zero-based position in the write order, used for logging.
            num_levels (int): Total number of levels being written, used for logging.

        Returns:
            float: The computed pressure in Pascals for the given level index, or a fallback value if computation fails.
        """
        if self.args.isobaric:
            return float(nc_dataset.variables[level_dim][level_idx]) * 100.0  # hPa → Pa

        model_level_number = int(nc_dataset.variables[level_dim][level_idx])

        try:
            from intgen.core.hybrid_coords import compute_full_level_pressure
            vertical_level_pa = compute_full_level_pressure(101325.0, model_level_number)
            if write_sequence_index == 0:
                print(f"  First level being written: model level {model_level_number} → xlvl = {vertical_level_pa:.2f} Pa")
            if write_sequence_index == num_levels - 1:
                print(f"  Last level being written: model level {model_level_number} → xlvl = {vertical_level_pa:.2f} Pa")
            return vertical_level_pa
        except Exception as exc:
            print(f"  ⚠️  WARNING: Could not compute model-level pressure: {exc}")
            print("     Falling back to using level index (will cause incorrect MPAS pressure)")
            return float(model_level_number)

    @staticmethod
    def _log_slab_quality_issues(data_slab: np.ndarray, 
                                 write_sequence_index: int,
                                 num_levels: int, 
                                 vertical_level_pa: float) -> None:
        """
        This helper method checks a given data slab for NaN or Inf values and logs warnings if any are found. To avoid excessive log output, it only reports these issues for the first three and last three levels being written, which are often the most critical (e.g., surface and upper atmosphere). If NaN or Inf values are detected, it computes the minimum and maximum of the slab (ignoring NaNs) and includes that information in the log output along with the vertical level code. This method helps identify potential data quality issues in the slabs being written to MPAS, which can be crucial for debugging and ensuring accurate model inputs. 

        Parameters:
            data_slab (np.ndarray): The 2-D array of field data for the current level being processed, which may contain NaN or Inf values.
            write_sequence_index (int): Zero-based position in the write order, used to determine whether to log issues for this level.
            num_levels (int): Total number of levels being written, used to determine whether to log issues for this level.
            vertical_level_pa (float): The vertical level code in Pa associated with the current slab, included in the log output for context. 

        Returns:
            None 
        """
        has_nan = bool(np.any(np.isnan(data_slab)))
        has_inf = bool(np.any(np.isinf(data_slab)))

        if not (has_nan or has_inf):
            return

        if write_sequence_index >= 3 and write_sequence_index < num_levels - 3:
            return

        data_min = float(np.nanmin(data_slab))
        data_max = float(np.nanmax(data_slab))

        print(f"  Level {write_sequence_index + 1}/{num_levels}: xlvl={vertical_level_pa:.1f} Pa, "
              f"range=[{data_min:.3e}, {data_max:.3e}]", end="")

        if has_nan:
            print(" ⚠️ NaN", end="")

        if has_inf:
            print(" ⚠️ Inf", end="")
        print()

    def _process_level_or_surface_field(self: "IntProcessor", 
                                        intermediate_file: Any, 
                                        var: Any, 
                                        field_array: Any, 
                                        nc_dataset: Any, 
                                        idx: int, 
                                        projection: Any, 
                                        header_date: str, 
                                        units: str, 
                                        map_source: str, 
                                        description: str) -> None:
        """
        This helper method processes a field that may be either a surface field (2-D) or a multi-level field (3-D) and writes it to the intermediate file accordingly. It first attempts to coerce the input field array into a 2-D slab; if successful, it treats it as a surface field, determines the appropriate vertical level sentinel, applies clamping for soil moisture if needed, logs diagnostics for surface pressure fields, and then writes the slab and runs diagnostics. If the coercion returns None, it treats the field as a multi-level variable, identifies the level dimension, computes the ordered level indices to ensure correct vertical ordering for MPAS, and then iterates through each level index to extract the corresponding slab, compute the vertical level code, log any quality issues, and write each slab with diagnostics. This method centralizes the logic for handling both surface and multi-level fields in a consistent way while ensuring that all necessary metadata and diagnostics are applied. 

        Parameters:
            intermediate_file (Any): Writer instance exposing `write_next_met_field`.
            var (Any): Variable descriptor with `outVarName` and metadata.
            field_array (Any): The raw field data array extracted from the NetCDF variable, which may be 2-D for surface fields or 3-D for multi-level fields.
            nc_dataset (Any): Open netCDF4 Dataset instance providing access to dimensions and variables for multi-level processing.
            idx (int): Time index used for selecting the appropriate time slice from the variable.
            projection (Any): Projection-like object for header values.
            header_date (str): Header date string in compact form.
            units (str): Units string for the variable.
            map_source (str): Source/map metadata for the header.
            description (str): Human-readable description for the variable.

        Returns:
            None
        """
        field_data = np.asarray(field_array)

        # --- Surface / single-level field ---
        data_slab = self._coerce_field_to_surface_slab(field_data)

        if data_slab is not None:
            vertical_level_pa = self._determine_surface_level_sentinel(var.outVarName)
            data_slab = self._clamp_negative_soil_moisture(var.outVarName, data_slab)
            self._log_surface_pressure_stats(var.outVarName, data_slab, vertical_level_pa)
            self._write_field_and_run_diagnostics(intermediate_file, var, data_slab, vertical_level_pa, projection,
                                                  header_date, units, map_source, description)
            return

        # --- 3-D field: iterate levels ---
        level_dim = self._find_level_dimension(nc_dataset)
        dim = nc_dataset.dimensions[level_dim]
        nlevels = dim.size if hasattr(dim, "size") else int(dim)

        if var.outVarName in ('PSFC', 'SP'):
            print(f"  ⚠️  WARNING: {var.outVarName} has {nlevels} levels - this should be a 2D surface field!")
            print("     Check your input data structure")

        ordered_level_indices = self._compute_ordered_level_indices(nc_dataset, level_dim, nlevels)

        print(f"\n=== Writing {var.outVarName} with {nlevels} levels ===")

        for write_sequence_index, level_idx in enumerate(ordered_level_indices):
            data_slab = field_array[level_idx, :, :]
            vertical_level_pa = self._compute_level_pressure_pa(
                nc_dataset, level_dim, level_idx, write_sequence_index, len(ordered_level_indices))
            self._log_slab_quality_issues(data_slab, write_sequence_index, len(ordered_level_indices), vertical_level_pa)
            self._write_field_and_run_diagnostics(intermediate_file, var, data_slab, vertical_level_pa, projection,
                                                  header_date, units, map_source, description)

        print(f"✓ {var.outVarName}: Wrote {nlevels} levels\n")

    def _write_field_and_run_diagnostics(self: "IntProcessor", 
                                         intermediate_file: Any, 
                                         var: Any, 
                                         data_slab: Any, 
                                         vertical_level_pa: float, 
                                         projection: Any, 
                                         header_date: str, 
                                         units: str, 
                                         map_source: str, 
                                         description: str) -> None:
        """
        This helper method writes a single field slab to the intermediate file and runs diagnostics on it. It first checks if the variable is in the `dont_output` list, and if so, it logs that the variable is not being written. Otherwise, it calls the `write_intermediate_data` function to write the slab with the appropriate metadata. After writing, it iterates through any diagnostic instances and calls their `process` method with the relevant information. This method centralizes the logic for writing a single slab of data and running diagnostics, which can be used for both surface and multi-level fields. 

        Parameters:
            intermediate_file (Any): Writer instance exposing `write_next_met_field`.
            var (Any): Variable descriptor with `outVarName` and metadata.
            data_slab (Any): The 2-D array of field data to be written for this level.
            vertical_level_pa (float): The vertical level code in Pa associated with this slab.
            projection (Any): Projection-like object for header values.
            header_date (str): Header date string in compact form.
            units (str): Units string for the variable.
            map_source (str): Source/map metadata for the header.
            description (str): Human-readable description for the variable. 

        Returns:
            None
        """
        debug_flag = bool(getattr(self.args, 'debug', False))

        if debug_flag:
            try:
                slab_shape = np.asarray(data_slab).shape
            except Exception:
                slab_shape = None

            print(f"    DEBUG WRITE: var={var.outVarName} level={vertical_level_pa} header_date={header_date} units='{units}' map_source='{map_source.strip()}' description='{description}' slab_shape={slab_shape}")

        if var.outVarName in self.dont_output:
            print(f"{var.outVarName} is NOT being written to the intermediate file at level {vertical_level_pa}")
        else:
            write_intermediate_data(intermediate_file, data_slab, vertical_level_pa, projection, var.outVarName, header_date,
                       units, map_source, description)
            if debug_flag:
                print(f"    DEBUG WRITE: completed write for {var.outVarName} at level {vertical_level_pa}")

        for diagnostic_instance in self.diagnostics:
            diagnostic_instance.process(var.outVarName, vertical_level_pa, projection, header_date, data_slab, intermediate_file)
