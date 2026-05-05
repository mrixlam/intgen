#!/usr/bin/env python3

"""
IntGen Package Initialization Module: Command-Line Interface 

This module defines the command-line interface (CLI) for the `intgen` package, providing a user-friendly entry point for executing the main processing workflow. It utilizes the `argparse` library to parse command-line arguments and options, allowing users to specify input files, output directories, processing parameters, and other configurations directly from the terminal. The CLI is designed to be intuitive and flexible, enabling users to easily run the `intgen` processing pipeline without needing to interact with the underlying codebase. This module serves as the primary interface for users who prefer command-line interactions or need to integrate `intgen` into shell scripts and automated workflows. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
from typing import List, Optional, Dict, Any

# ---------------------------------------------------------------------------
# Lazy / deferred imports — heavy modules are imported only when the
# subcommand that needs them is actually invoked.
# ---------------------------------------------------------------------------

from intgen.utils import debug, set_debug


# ===================================================================
#  Shared helpers (used by ``process``)
# ===================================================================

def _select_candidate(mapped: str,
                      descriptors: List[Dict[str, Any]],
                      group_priority: List[str],) -> Optional[Dict[str, Any]]:
    """
    This helper function selects the best matching descriptor from a list of candidates based on the provided mapping and group priority. It first filters the descriptors to find those that match the `mapped` name or token in either the `outVarName`, `ERA5name`, `IFSname`, or `template` fields. If multiple candidates are found, it applies the specified `group_priority` to select the most preferred descriptor based on its `group` field. If no candidates match, it returns `None`. This function is used to resolve variable descriptors when users specify variable names via the CLI, ensuring that the most appropriate descriptor is selected according to user preferences and available metadata. 

    Parameters:
        mapped (str): The name or token to match against descriptor fields (e.g., WPS variable name).
        descriptors (List[Dict[str, Any]]): List of descriptor dictionaries to search through.
        group_priority (List[str]): Ordered list of group names that defines the selection priority when multiple candidates match. 

    Returns:
        Optional[Dict[str, Any]]: The selected descriptor dictionary that best matches the `mapped` name and group priority, or `None` if no match is found. 
    """
    candidates: List[Dict[str, Any]] = []

    for descriptor in descriptors:
        wps_name = descriptor.get('outVarName') or ''
        era5_name = descriptor.get('ERA5name') or descriptor.get('IFSname') or ''
        template = descriptor.get('template') or ''

        wps_name_upper = wps_name.upper()
        era5_name_upper = era5_name.upper()
        template_upper = template.upper()

        if mapped == wps_name_upper or mapped == era5_name_upper:
            candidates.append(descriptor)
            continue

        if mapped in wps_name_upper or mapped in era5_name_upper or mapped in template_upper:
            candidates.append(descriptor)

    if not candidates:
        return None

    for priority_group in group_priority:
        for candidate in candidates:
            if (candidate.get('group') or '').lower() == priority_group:
                return candidate

    return candidates[0]


def _build_vars(spec: Any, 
                isobaric: bool, 
                requested: List[str]) -> List[Any]:
    """
    This function builds a list of variable descriptor objects based on the provided specification, isobaric flag, and requested variable names. It retrieves the current UTC datetime and uses it to build variable descriptors from the `spec` object, which may be an instance of `InputSpecERA5`, `InputSpecIFS`, or `InputSpecGFS`. If no specific variables are requested, it constructs descriptors for all available variables. If specific variable names are provided, it uses the `_select_candidate` helper to find the best matching descriptor for each requested name. The function returns a list of instantiated variable descriptor objects (e.g., `VarDesc` or `GFSVariable`) that are ready for processing. 

    Parameters:
        spec (Any): An instance of `InputSpecERA5`, `InputSpecIFS`, or `InputSpecGFS` that contains the variable specifications.
        isobaric (bool): A flag indicating whether to treat level coordinates as isobaric (pressure).
        requested (List[str]): A list of requested variable names (e.g., WPS variable names) specified by the user. If empty, all variables from the spec will be included. 

    Returns:
        List[Any]: A list of variable descriptor objects that match the requested variable names and are configured according to the provided specification and isobaric flag. 
    """
    from intgen.core.spec_datetime import SpecDateTime
    from intgen.core.spec_vars import VarDesc, GFSVariable

    current_datetime = SpecDateTime.current_utc_datetime()
    descriptors = spec.build_intvar_descriptors(isobaric=isobaric, dt=current_datetime)
    output_variable_list: list = []

    spec_is_gfs = getattr(spec, 'locate_gfs_file', None) is not None
    primary_source_preference = (
        'gfs'
        if spec_is_gfs
        else (
            'ifs'
            if (getattr(spec, 'locate_ifs_file', None) and not getattr(spec, 'locate_era5_file', None))
            else 'era5'
        )
    )

    if not requested:
        for descriptor in descriptors:
            era5_variable_name = descriptor.get('ERA5name') or descriptor.get('IFSname') or ''
            if spec_is_gfs:
                var_descriptor: Any = GFSVariable(
                    varname=descriptor.get('outVarName'), gfs=era5_variable_name,
                    template=descriptor.get('template'), spec=spec,
                    group=descriptor.get('group'),
                )
            else:
                var_descriptor = VarDesc(
                    varname=descriptor.get('outVarName'), data=era5_variable_name,
                    template=descriptor.get('template'), spec=spec,
                    group=descriptor.get('group'),
                    primary_source=primary_source_preference,
                    allow_isobaric_fallback=isobaric,
                )
            output_variable_list.append(var_descriptor)
        return output_variable_list

    requested_names_upper = [r.upper() for r in requested if r]
    alias_map = {'T2M': 'TT', 'GHT': 'GEOPT'}
    group_priority = ['common', 'isobaric', 'modlevel', 'non_isobaric']

    for requested_name in requested_names_upper:
        mapped = alias_map.get(requested_name, requested_name)
        selected_descriptor = _select_candidate(mapped, descriptors, group_priority)
        if not selected_descriptor:
            continue
        era5_variable_name = selected_descriptor.get('ERA5name') or selected_descriptor.get('IFSname') or ''
        if spec_is_gfs:
            output_variable_list.append(GFSVariable(
                varname=selected_descriptor.get('outVarName'), gfs=era5_variable_name,
                template=selected_descriptor.get('template'), spec=spec,
                group=selected_descriptor.get('group'),
            ))
        else:
            output_variable_list.append(VarDesc(
                varname=selected_descriptor.get('outVarName'), data=era5_variable_name,
                template=selected_descriptor.get('template'), spec=spec,
                group=selected_descriptor.get('group'),
                primary_source=primary_source_preference,
                allow_isobaric_fallback=isobaric,
            ))

    if not output_variable_list:
        for descriptor in descriptors:
            era5_variable_name = descriptor.get('ERA5name') or descriptor.get('IFSname') or ''
            if spec_is_gfs:
                var_descriptor = GFSVariable(
                    varname=descriptor.get('outVarName'), gfs=era5_variable_name,
                    template=descriptor.get('template'), spec=spec,
                    group=descriptor.get('group'),
                )
            else:
                var_descriptor = VarDesc(
                    varname=descriptor.get('outVarName'), data=era5_variable_name,
                    template=descriptor.get('template'), spec=spec,
                    group=descriptor.get('group'),
                    allow_isobaric_fallback=isobaric,
                )
            output_variable_list.append(var_descriptor)

    return output_variable_list


# ===================================================================
#  Shared spec / diagnostics builders
# ===================================================================

def _build_spec(source: str, 
                base_dir: Optional[str], 
                file_manager: Any) -> Any:
    """
    This function constructs an `InputSpec` instance based on the specified data source, base directory, and file manager. It supports three data sources: 'era5', 'gfs', and 'ifs'. For each source, it imports the corresponding `InputSpec` class (`InputSpecERA5`, `InputSpecGFS`, or `InputSpecIFS`) and initializes it with the appropriate base directory (either the provided `base_dir` or the default source directory from the `file_manager`) and the `file_manager` instance itself. The function returns a configured `InputSpec` instance that can be used to access data files and build variable descriptors for processing. 

    Parameters:
        source (str): The data source identifier, which should be one of 'era5', 'gfs', or 'ifs'.
        base_dir (Optional[str]): An optional base directory to override the default source directory. If `None`, the function will use the source directory provided by the `file_manager` for the specified source.
        file_manager (Any): An instance of a file manager that provides methods to access source directories and manage data files. 

    Returns:
        Any: An instance of `InputSpecERA5`, `InputSpecGFS`, or `InputSpecIFS` configured according to the specified source and base directory. 
    """
    if source == 'era5':
        from intgen.core.era5_spec import InputSpecERA5
        effective_base = base_dir if base_dir else file_manager.source_dir('era5')
        return InputSpecERA5(base_dir=effective_base, file_manager=file_manager)

    if source == 'gfs':
        from intgen.core.gfs_spec import InputSpecGFS
        effective_base = base_dir if base_dir else file_manager.source_dir('gfs')
        return InputSpecGFS(base_dir=effective_base, file_manager=file_manager)

    from intgen.core.ifs_spec import InputSpecIFS
    effective_base = base_dir if base_dir else file_manager.source_dir('ifs')
    return InputSpecIFS(base_dir=effective_base, file_manager=file_manager)


def _build_diagnostics(source: str, 
                       isobaric: bool) -> list:
    """
    This function constructs a list of diagnostic objects based on the specified data source and isobaric flag. If the source is 'gfs', it returns an empty list, as GFS-specific diagnostics are not included. For other sources (e.g., 'era5' or 'ifs'), it attempts to import several diagnostic classes (`DiagHGT`, `DiagRH`, `DiagRH2m`, `DiagSnow`, `DiagPRES`) from the `intgen.diagnostics` module and initializes them with the appropriate product name and configuration. The `DiagPRES` diagnostic is configured to perform isobaric interpolation if the `isobaric` flag is set to `True`. The function returns a list of instantiated diagnostic objects that can be used during processing. If any exceptions occur during the import or instantiation of diagnostics, it catches the exception, prints a warning message, and returns an empty list. 

    Parameters:
        source (str): The data source identifier, which should be one of 'era5', 'gfs', or 'ifs'.
        isobaric (bool): A flag indicating whether to treat level coordinates as isobaric (pressure), which affects the configuration of certain diagnostics. 

    Returns:
        list: A list of instantiated diagnostic objects relevant to the specified data source and isobaric configuration. For 'gfs', this will be an empty list; for other sources, it may include diagnostics such as `DiagHGT`, `DiagRH`, `DiagRH2m`, `DiagSnow`, and `DiagPRES`. If diagnostics cannot be loaded, it returns an empty list and prints a warning.  
    """
    if source == 'gfs':
        debug('GFS source — skipping ECMWF-specific diagnostics')
        return []

    try:
        from intgen.diagnostics import DiagHGT, DiagRH, DiagRH2m, DiagSnow, DiagPRES
        product_name = source.upper() if source else 'ERA5'
        diag_hgt  = DiagHGT(product_name=product_name)
        diag_rh   = DiagRH(product_name=product_name)
        diag_rh2m = DiagRH2m(product_name=product_name)
        diag_snow = DiagSnow(product_name=product_name)

        diag_pres = DiagPRES(
            product_name=product_name,
            interp_to_isobaric=isobaric,
            isobaric_levels=None,
            downstream_diagnostics=[diag_rh],
        )

        diagnostics = [diag_hgt, diag_rh, diag_rh2m, diag_snow, diag_pres]
        debug('Registered {} standard diagnostics', len(diagnostics))
        return diagnostics
    except Exception as diagnostic_load_error:
        print(f'Warning: Could not load standard diagnostics: {diagnostic_load_error}')
        return []


# ===================================================================
#  ``intgen process``
# ===================================================================

def _add_process_subparser(subparsers: argparse._SubParsersAction) -> None:
    """
    This function adds the `process` subcommand to the provided `argparse` subparsers container. The `process` subcommand is designed to build WPS intermediate files from ERA5, IFS, or GFS data based on user-specified parameters such as start and end dates, variable names, data source, output directory, and processing options. The function defines the command-line arguments for the `process` subcommand, including required arguments for start and end timestamps, optional arguments for variable selection, data source specification, base directory override, debug mode, output directory, isobaric flag, processing interval, dry-run mode, missing file handling, and I/O verification. It also sets the default function to execute when the `process` subcommand is invoked to `_run_process`. 

    Parameters:
        subparsers (argparse._SubParsersAction): The subparsers container to which the `process` subcommand will be added. This is typically obtained from an `ArgumentParser` instance using the `add_subparsers()` method. 

    Returns:
        None 
    """
    process_parser = subparsers.add_parser(
        'process',
        help='Build WPS intermediate files from ERA5 / IFS / GFS data',
        description='intgen process — ERA5 / IFS / GFS → intermediate files',
    )
    process_parser.add_argument('--start-date', dest='start_date',
                   help="Start timestamp 'YYYY-MM-DD_HH'", required=True)
    process_parser.add_argument('--end-date', dest='end_date',
                   help="End timestamp 'YYYY-MM-DD_HH'", required=True)
    process_parser.add_argument('--params',
                   help='Comma-separated list of WPS variable names', default='')
    process_parser.add_argument('--source',
                   help="Data source ('era5', 'ifs', or 'gfs')",
                   choices=['era5', 'ifs', 'gfs'], default='era5')
    process_parser.add_argument('--base-dir',
                   help='Root of the intgen data tree (default: ~/intgenData)',
                   default=None)
    process_parser.add_argument('--debug', action='store_true',
                   help='Enable verbose debug logging')
    process_parser.add_argument('--outdir',
                   help='Output directory for intermediate files '
                        '(default: {base-dir}/output/)',
                   default=None)
    process_parser.add_argument('--isobaric', action='store_true',
                   help='Treat level coordinates as isobaric (pressure)')
    process_parser.add_argument('--interval', type=int, default=6,
                   help='Processing interval in hours (default: 6)')
    process_parser.add_argument('--dry-run', action='store_true',
                   help='Only print parsed configuration and exit')
    process_parser.add_argument('--fail-on-missing', action='store_true',
                   help='Exit with error if data files are missing')
    process_parser.add_argument('--verify-io', action='store_true',
                   help='Read back intermediate files and compare slabs')
    process_parser.set_defaults(func=_run_process)


def _run_process(args: argparse.Namespace) -> int:
    """
    This function executes the main processing workflow for the `process` subcommand. It takes the parsed command-line arguments, configures the processing environment, builds the input specification and variable descriptors, sets up diagnostics, and runs the processing loop to generate WPS intermediate files from the specified data source. The function handles configuration display, dry-run mode, missing file handling, and error reporting. It returns an exit code indicating success (0) or failure (non-zero). 

    Parameters:
        args (argparse.Namespace): The parsed command-line arguments for the `process` subcommand, containing all user-specified options and configurations needed to execute the processing workflow. 

    Returns:
        int: An exit code indicating the result of the processing execution. A return value of 0 indicates success, while a non-zero value indicates an error or failure during processing.  
    """
    from intgen.core.processor import IntProcessor
    from intgen.core.spec_datetime import SpecDateTime
    from intgen.core import spec_output as writer
    from intgen.core.file_manager import FileManager

    if args.debug:
        set_debug(True)

    # GFS is always isobaric — set flag early so dry-run displays correctly
    if args.source == 'gfs':
        args.isobaric = True

    file_manager = FileManager(args.base_dir)

    if args.outdir is None:
        args.outdir = file_manager.output_dir()

    requested_variable_names = [v.strip() for v in args.params.split(',') if v.strip()] if args.params else []

    print('\nConfiguration for IntGen:')
    print('  start time  :', args.start_date)
    print('  end time    :', args.end_date)
    print('  variables   :', requested_variable_names or '(all)')
    print('  data dir    :', file_manager.base_dir)
    print('  output dir  :', args.outdir)
    print('  source      :', args.source)
    print('  isobaric    :', args.isobaric)
    print()

    if args.dry_run:
        print('\nDry-run complete — no processing performed.')
        return 0

    spec = _build_spec(args.source, args.base_dir, file_manager)

    variables = _build_vars(spec, isobaric=args.isobaric, requested=requested_variable_names)

    if not variables:
        print('No variables selected after filtering — aborting.')
        return 2

    debug(
        'Built {} variable descriptors (requested={}): {}',
        len(variables), repr(requested_variable_names),
        repr([variable_descriptor.outVarName for variable_descriptor in variables]),
    )

    # Warn when PSFC is absent for model-level runs (required by MPAS init_atmosphere)
    psfc_is_included = any(variable_descriptor.outVarName == 'PSFC' for variable_descriptor in variables)

    if not psfc_is_included and not args.isobaric:
        print('⚠️  WARNING: PSFC (surface pressure) is not in the variable list!')
        print('   This is REQUIRED for MPAS init_atmosphere with model-level data.')
        print('   Add PSFC to your --params list or remove --params to process all variables.')
    else:
        print(f'✓ PSFC included in variable list: {psfc_is_included}')

    for variable_descriptor in variables:
        try:
            variable_descriptor.fail_on_missing = bool(args.fail_on_missing)
        except Exception:
            pass

    diagnostics = _build_diagnostics(args.source, args.isobaric)

    if getattr(args, 'verify_io', False):
        try:
            from intgen.diagnostics.verify_io import DiagVerifyIO
            os.environ['INTGEN_VERIFY_IO'] = '1'
            diagnostics.append(DiagVerifyIO())
        except Exception:
            print('Warning: --verify-io requested but DiagVerifyIO could not be loaded')

    start_datetime = SpecDateTime.compact_string_to_datetime(args.start_date)
    end_datetime = SpecDateTime.compact_string_to_datetime(args.end_date)
    time_interval = datetime.timedelta(hours=args.interval)

    int_processor = IntProcessor(
        args=args, variables=variables, diagnostics=diagnostics,
        dont_output=[], paths=None,
    )

    writer.set_output_dir(args.outdir)

    try:
        int_processor.process_range(start_datetime, end_datetime, time_interval, writer)
    except Exception as processing_error:
        print('Processing failed:', processing_error)
        return 1

    print('Processing complete')
    return 0


# ===================================================================
#  ``intgen download``
# ===================================================================

# Map (source, type) → module path (relative import within intgen.download)
_DOWNLOAD_MODULES = {
    ('era5', 'ml'):  'intgen.download.era5_ml',
    ('era5', 'sfc'): 'intgen.download.era5_sfc',
    ('ifs',  'ml'):  'intgen.download.ifs_an_ml',
    ('ifs',  'sfc'): 'intgen.download.ifs_an_sfc',
    ('ifs',  'pl'):  'intgen.download.ifs_an_pl',
    ('ifs',  'fc_ml'):  'intgen.download.ifs_fc_ml',
    ('ifs',  'fc_pl'):  'intgen.download.ifs_fc_pl',
    ('ifs',  'fc_sfc'): 'intgen.download.ifs_fc_sfc',
    ('gfs',  'pl'):  'intgen.download.gfs_fc_pl',
}


def _add_download_subparser(subparsers: argparse._SubParsersAction) -> None:
    """
    This function adds the `download` subcommand to the provided `argparse` subparsers container. The `download` subcommand provides a unified interface for downloading ERA5, IFS, or GFS data from various sources such as CDS, MARS, or AWS S3. The function defines the command-line arguments for the `download` subcommand, including required arguments for data source and type, optional arguments for date range, time selection, output directory, format, grid resolution, parameter selection, and other download options. It also sets the default function to execute when the `download` subcommand is invoked to `_run_download`. The `download` subcommand supports multiple combinations of data source and type, allowing users to specify exactly what data they want to download using a consistent interface. 

    Parameters:
        subparsers (argparse._SubParsersAction): The subparsers container to which the `download` subcommand will be added. This is typically obtained from an `ArgumentParser` instance using the `add_subparsers()` method. 

    Returns:
        None
    """
    download_parser = subparsers.add_parser(
        'download',
        help='Download ERA5, IFS, or GFS data from CDS / MARS / AWS S3',
        description=(
            'intgen download — unified interface to all download scripts.\n\n'
            'Supported (source, type) combinations:\n'
            '  era5 ml   — ERA5 model-level        (CDS: reanalysis-era5-complete)\n'
            '  era5 sfc  — ERA5 surface             (CDS: reanalysis-era5-single-levels)\n'
            '  ifs  ml   — IFS analysis model-level (MARS class=od)\n'
            '  ifs  sfc  — IFS analysis surface     (MARS class=od)\n'
            '  ifs  pl   — IFS analysis pressure-level (MARS class=od)\n'
            '  gfs  pl   — GFS forecast pressure-level (AWS S3, no credentials needed)\n'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    download_parser.add_argument('--source', required=True, choices=['era5', 'ifs', 'gfs'],
                   help="Data source: 'era5', 'ifs', or 'gfs'")
    download_parser.add_argument('--type', required=True, nargs='+',
                   choices=['ml', 'sfc', 'pl'], dest='dtype',
                   help="Data type(s) to download: ml, sfc, pl "
                        "(multiple allowed, e.g. --type ml sfc)")
    download_parser.add_argument('--start-date', required=True,
                   help='Start date YYYY-MM-DD')
    download_parser.add_argument('--end-date', default=None,
                   help='End date YYYY-MM-DD (defaults to start-date)')
    download_parser.add_argument('--time', default='00:00:00',
                   help='Analysis time(s) HH:MM:SS (e.g. 00:00:00/06:00:00)')
    download_parser.add_argument('--outdir', default=None,
                   help='Output directory (default: era5_data or ifs_data)')
    download_parser.add_argument('--format', default=None, choices=['grib', 'netcdf'],
                   help='Output format (default depends on script)')
    download_parser.add_argument('--grid', default=None,
                   help='Grid resolution lat/lon (e.g. 0.25/0.25)')
    download_parser.add_argument('--params', nargs='+', default=None,
                   help='Parameters by code or short name')
    download_parser.add_argument('--group', default=None,
                   help='Pre-defined parameter group (ERA5 surface only)')
    download_parser.add_argument('--levelist', default=None,
                   help='Model/pressure level list (e.g. 1/to/137)')
    download_parser.add_argument('--step', default=None,
                   help='Forecast step(s) in hours, e.g. 0, 0/6/12/24 (GFS only; default: 0)')
    download_parser.add_argument('--expver', default=None,
                   help='ECMWF experiment version (IFS only)')
    download_parser.add_argument('--test', action='store_true',
                   help='Test mode: download minimal data')
    download_parser.add_argument('--list-params', action='store_true',
                   help='Print available parameters and exit')
    download_parser.add_argument('--yes', action='store_true',
                   help='Skip confirmation prompt')
    download_parser.add_argument('--base-dir', default=None,
                   help='Root of the intgen data tree (default: ~/intgenData). '
                        'Downloads are saved to {base}/input/{source}/{type}/YYYYMMDD/')
    download_parser.set_defaults(func=_run_download)


def _build_download_argv(args: argparse.Namespace) -> List[str]:
    """
    This helper function constructs a list of command-line arguments (argv) for a child download module based on the parsed arguments from the top-level `download` subcommand. It maps the relevant fields from the `args` namespace to the expected command-line options for the child modules, ensuring that the correct parameters are passed when invoking the specific download script for each (source, type) combination. The function handles optional arguments and flags appropriately, building a comprehensive argv list that can be used to call the `main()` function of the child download module. 

    Parameters:
        args (argparse.Namespace): The parsed arguments from the top-level `download` subcommand, containing all user-specified options that need to be translated into command-line arguments for the child download module. 

    Returns:
        List[str]: A list of command-line arguments that can be passed to the child download module's `main()` function, constructed based on the fields in the `args` namespace. 
    """
    argv: List[str] = []
    argv += ['--start-date', args.start_date]
    if args.end_date:
        argv += ['--end-date', args.end_date]
    if args.time:
        argv += ['--time', args.time]
    if args.outdir:
        argv += ['--outdir', args.outdir]
    if args.format:
        argv += ['--format', args.format]
    if args.grid:
        argv += ['--grid', args.grid]
    if args.params:
        argv += ['--params'] + args.params
    if args.group:
        argv += ['--group', args.group]
    if args.levelist:
        argv += ['--levelist', args.levelist]
    if getattr(args, 'step', None):
        argv += ['--step', args.step]
    if args.expver:
        argv += ['--expver', args.expver]
    if args.test:
        argv.append('--test')
    if args.list_params:
        argv.append('--list-params')
    if args.yes:
        argv.append('--yes')
    return argv


def _run_download(args: argparse.Namespace) -> int:
    """
    This function executes the `download` subcommand by determining the appropriate child download module based on the specified data source and type, constructing the command-line arguments for that module, and invoking its `main()` function. It handles multiple (source, type) combinations in a loop, allowing users to specify multiple types to download in one command. The function captures the return codes from each child module and aggregates them to determine the overall success or failure of the download operation. If any child module fails (returns a non-zero code), the aggregate return code will reflect that failure. The function also handles the case where no download module is found for a given (source, type) combination, printing an error message and continuing with the next combination. 

    Parameters:
        args (argparse.Namespace): The parsed arguments from the `download` subcommand, containing the data source, type(s), and other options needed to determine which child download modules to invoke and with what parameters. 

    Returns:
        int: An aggregate exit code indicating the overall result of the download operations. A return value of 0 indicates that all downloads were successful, while a non-zero value indicates that at least one download operation failed or that no valid download modules were found for the specified combinations. 
    """
    import importlib
    from intgen.core.file_manager import FileManager

    file_manager = FileManager(args.base_dir)
    aggregate_return_code = 0

    for data_type in args.dtype:
        download_source_type_key = (args.source, data_type)
        download_module_name = _DOWNLOAD_MODULES.get(download_source_type_key)
        if download_module_name is None:
            print(f'Error: no download script for --source {args.source} --type {data_type}')
            if args.source == 'era5' and data_type == 'pl':
                print('  Hint: ERA5 pressure-level data is not yet supported. '
                      'Use model-level (ml) and let intgen process interpolate.')
            aggregate_return_code = 1
            continue

        # Compute per-type output directory from FileManager.
        # GFS bundles all vars (pl + sfc) in one file, so no type subdir is needed.
        if args.outdir is None:
            if args.source == 'gfs':
                computed_output_directory = file_manager.source_dir('gfs')
            else:
                computed_output_directory = file_manager.type_dir(args.source, data_type)
            os.makedirs(computed_output_directory, exist_ok=True)
        else:
            computed_output_directory = args.outdir

        print(f'\n{"="*60}')
        print(f'  intgen download  source={args.source}  type={data_type}')
        print(f'  output dir: {computed_output_directory}')
        print(f'{"="*60}')

        download_module = importlib.import_module(download_module_name)

        # Build child argv with the computed outdir
        saved_output_directory = args.outdir
        args.outdir = computed_output_directory
        child_argument_list = _build_download_argv(args)
        args.outdir = saved_output_directory

        saved_sys_argv = sys.argv
        sys.argv = [download_module_name] + child_argument_list

        try:
            module_return_code = download_module.main()
            if module_return_code and module_return_code != 0:
                aggregate_return_code = module_return_code
        except SystemExit as exit_error:
            if exit_error.code and exit_error.code != 0:
                aggregate_return_code = exit_error.code if isinstance(exit_error.code, int) else 1
        finally:
            sys.argv = saved_sys_argv

    return aggregate_return_code


# ===================================================================
#  ``intgen validate``
# ===================================================================

def _add_validate_subparser(subparsers: argparse._SubParsersAction) -> None:
    """
    This function adds the `validate` subcommand to the provided `argparse` subparsers container. The `validate` subcommand is designed to check the completeness and readability of input data files for a specified data source (ERA5, IFS, or GFS) over a given date range. The function defines the command-line arguments for the `validate` subcommand, including required arguments for data source, start and end dates, and optional arguments for base directory, processing interval, variable selection, isobaric flag, and debug mode. It also sets the default function to execute when the `validate` subcommand is invoked to `_run_validate`. The `validate` subcommand provides users with a way to verify that all necessary input files are present and accessible before running the main processing workflow. 

    Parameters:
        subparsers (argparse._SubParsersAction): The subparsers container to which the `validate` subcommand will be added. This is typically obtained from an `ArgumentParser` instance using the `add_subparsers()` method. 

    Returns:
        None 
    """
    validate_parser = subparsers.add_parser(
        'validate',
        help='Check that all required data files exist and are readable',
        description=(
            'intgen validate — verify input data completeness.\n\n'
            'For each timestep in the requested range, checks that every\n'
            'required variable file exists on disk and that the NetCDF file\n'
            'can be opened with a valid variable of non-trivial shape.'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    validate_parser.add_argument('--source', required=True, choices=['era5', 'ifs', 'gfs'],
                   help="Data source: 'era5', 'ifs', or 'gfs'")
    validate_parser.add_argument('--start-date', dest='start_date', required=True,
                   help="Start timestamp 'YYYY-MM-DD_HH'")
    validate_parser.add_argument('--end-date', dest='end_date', required=True,
                   help="End timestamp 'YYYY-MM-DD_HH'")
    validate_parser.add_argument('--base-dir', default=None,
                   help='Root of the intgen data tree (default: ~/intgenData)')
    validate_parser.add_argument('--interval', type=int, default=6,
                   help='Hours between timesteps (default: 6)')
    validate_parser.add_argument('--params', default='',
                   help='Comma-separated WPS variable names to check '
                        '(default: all)')
    validate_parser.add_argument('--isobaric', action='store_true',
                   help='Use pressure-level templates instead of model-level')
    validate_parser.add_argument('--debug', action='store_true',
                   help='Enable verbose debug logging')
    validate_parser.set_defaults(func=_run_validate)


def _locate_variable_file(spec: Any,
                          var: Any,
                          dt: datetime.datetime,
                          source: str,
                          isobaric: bool,
                          file_mgr: Any,) -> Optional[str]:
    """
    This helper function attempts to locate the file path for a given variable and timestamp using the provided `InputSpec` instance. It first tries to use source-specific locating methods (e.g., `locate_gfs_file`, `locate_era5_file`, `locate_ifs_file`) if they are available on the `spec` object, formatting the variable's filename template with the timestamp as needed. If the source-specific method does not find the file or is not available, it falls back to using the `FileManager` to search for downloaded files based on inferred data type and parameter short name. The function returns the absolute path to the located file or `None` if the file cannot be found through either method. 

    Parameters:
        spec (Any): An instance of `InputSpec` corresponding to the data source, which may have methods for locating files based on formatted templates.
        var (Any): A variable descriptor object that contains information about the variable, including its filename template and parameter names.
        dt (datetime.datetime): The timestamp for which to locate the variable file.
        source (str): The data source identifier (e.g., 'era5', 'ifs', 'gfs') that determines which locating method to use.
        isobaric (bool): A flag indicating whether to treat level coordinates as isobaric, which may affect the filename template formatting and locating logic.
        file_mgr (Any): An instance of `FileManager` that provides methods to search for downloaded files as a fallback when source-specific locating methods do not succeed.

    Returns:
        Optional[str]: The absolute path to the located variable file if found, or `None` if the file cannot be located through either source-specific methods or the `FileManager` fallback. 
    """
    from intgen.core.file_manager import FileManager

    filename_template = getattr(var, 'template', None) or ''
    found_path: Optional[str] = None

    if filename_template:
        try:
            if source == 'gfs' and hasattr(spec, 'locate_gfs_file'):
                formatted_filename = spec.format_template(filename_template, dt)
                found_path = spec.locate_gfs_file(formatted_filename)

            elif source == 'era5' and hasattr(spec, 'locate_era5_file'):
                formatted_filename = spec.format_template(filename_template, dt)
                era5_basename = os.path.basename(formatted_filename)
                date_hour_subdir = os.path.join(dt.strftime('%Y%m%d'), dt.strftime('%H') + 'z')
                era5_relative_path = os.path.join(date_hour_subdir, era5_basename)
                found_path = spec.locate_era5_file(era5_relative_path)

            elif source == 'ifs' and hasattr(spec, 'locate_ifs_file'):
                ifs_datetime_string = dt.strftime('%Y%m%dT%H')
                formatted_filename = filename_template.format(ifs_datetime_string)
                ifs_basename = os.path.basename(formatted_filename)
                date_hour_subdir = os.path.join(dt.strftime('%Y%m%d'), dt.strftime('%H') + 'z')
                ifs_relative_path = os.path.join(date_hour_subdir, ifs_basename)
                found_path = spec.locate_ifs_file(ifs_relative_path)

        except Exception:
            pass

    # FileManager fallback: search managed download directories
    if not found_path:
        inferred_data_type = FileManager.infer_dtype(filename_template) if filename_template else None
        if inferred_data_type is None:
            inferred_data_type = 'pl' if isobaric else 'ml'
        param_short_name = FileManager.extract_param_short_name(filename_template) if filename_template else None
        if param_short_name:
            found_path = file_mgr.locate_downloaded(
                source, inferred_data_type, param_short_name, dt.strftime('%Y%m%d'))

    return found_path


def _print_validate_header(source: str,
                           variables: List[Any],
                           timesteps: List[datetime.datetime],
                           interval_hours: int,
                           base_dir: str,) -> None:
    """
    This helper function prints a header for the validation process, summarizing the data source, number of variables, number of timesteps, date range, processing interval, and base data directory. It formats the start and end timestamps for display and provides a clear overview of what will be validated before the actual file checks begin. This function is purely for user information and does not perform any validation logic itself. 

    Parameters:
        source (str): The data source being validated (e.g., 'ERA5', 'IFS', 'GFS').
        variables (List[Any]): A list of variable descriptors that will be validated.
        timesteps (List[datetime.datetime]): A list of datetime objects representing the timesteps that will be validated.
        interval_hours (int): The number of hours between each timestep, used for display purposes.
        base_dir (str): The base directory where the data files are expected to be located, displayed for user reference.

    Returns:
        None
    """
    start_label = timesteps[0].strftime('%Y-%m-%d_%H')
    end_label = timesteps[-1].strftime('%Y-%m-%d_%H')
    print(f'\nValidating {source} data')
    print(f'  Variables  : {len(variables)}')
    print(f'  Timesteps  : {len(timesteps)} ({start_label} \u2192 {end_label}, every {interval_hours}h)')
    print(f'  Data dir   : {base_dir}')
    print()


def _print_validate_summary(total_checks: int,
                            total_ok: int,
                            total_missing: int,
                            total_bad: int,
                            var_summary: Dict[str, Dict[str, int]],) -> int:
    """
    This helper function prints a summary of the validation results after all file checks have been performed. It displays the total number of checks, how many passed, how many were missing, and how many were bad (unreadable). If there are any missing or bad files, it also provides a per-variable breakdown of the counts for each variable that had issues. Finally, it returns an exit code indicating overall success (0) or failure (1) based on whether any files were missing or bad. 

    Parameters:
        total_checks (int): The total number of variable-timestep checks that were performed.
        total_ok (int): The number of checks that passed successfully (files found and readable).
        total_missing (int): The number of checks that failed due to missing files.
        total_bad (int): The number of checks that failed due to unreadable or invalid files.
        var_summary (Dict[str, Dict[str, int]]): A dictionary summarizing the counts of OK, missing, and bad files for each variable name. 

    Returns:
        int: An exit code indicating overall validation success (0) or failure (1). Returns 0 if all files are present and readable, and 1 if there are any missing or bad files. 
    """
    print(f'\n{"="*60}')
    print('Validation Summary')
    print(f'{"="*60}')
    print(f'  Total checks : {total_checks}')
    print(f'  OK           : {total_ok}')
    print(f'  Missing      : {total_missing}')
    print(f'  Bad          : {total_bad}')
    print()

    if total_missing > 0 or total_bad > 0:
        print('Per-variable breakdown (issues only):')
        print(f'  {"Variable":<16} {"OK":>4} {"Missing":>8} {"Bad":>4}')
        print(f'  {"-"*36}')
        for var_name, counts in sorted(var_summary.items()):
            if counts['missing'] > 0 or counts['bad'] > 0:
                print(f'  {var_name:<16} {counts["ok"]:>4} {counts["missing"]:>8} {counts["bad"]:>4}')
        print()

    if total_missing == 0 and total_bad == 0:
        print('All files present and readable.\n')
        return 0
    print('Some files are missing or unreadable.\n')
    return 1


def _run_validate(args: argparse.Namespace) -> int:
    """
    This function executes the validation workflow for the `validate` subcommand. It builds the input specification and variable descriptors based on the provided arguments, generates the list of timesteps to validate, and iterates through each variable and timestep to check for the existence and readability of the corresponding data files. The function uses helper functions to locate files, check NetCDF validity, and print progress and summary information. It returns an exit code indicating overall validation success (0) or failure (1) based on whether any files were missing or unreadable. 

    Parameters:
        args (argparse.Namespace): The parsed command-line arguments for the `validate` subcommand, containing all user-specified options and configurations needed to execute the validation workflow, such as data source, date range, variable selection, and base directory. 

    Returns:
        int: An exit code indicating the result of the validation execution. A return value of 0 indicates that all files were present and readable, while a return value of 1 indicates that some files were missing or unreadable. A return value of 2 indicates that no variables were selected for validation.
    """
    from intgen.core.spec_datetime import SpecDateTime
    from intgen.core.file_manager import FileManager

    if args.debug:
        set_debug(True)

    file_manager = FileManager(args.base_dir)

    # GFS is always isobaric
    if args.source == 'gfs':
        args.isobaric = True

    spec = _build_spec(args.source, args.base_dir, file_manager)

    requested_variable_names = [v.strip() for v in args.params.split(',') if v.strip()] if args.params else []
    variables = _build_vars(spec, isobaric=args.isobaric, requested=requested_variable_names)

    if not variables:
        print('No variables selected — nothing to validate.')
        return 2

    start_datetime = SpecDateTime.compact_string_to_datetime(args.start_date)
    end_datetime   = SpecDateTime.compact_string_to_datetime(args.end_date)
    time_interval = datetime.timedelta(hours=args.interval)

    timesteps: List[datetime.datetime] = []
    current_timestep = start_datetime
    while current_timestep <= end_datetime:
        timesteps.append(current_timestep)
        current_timestep += time_interval

    if not timesteps:
        print('Error: no timesteps in the specified range.')
        return 1

    _print_validate_header(args.source.upper(), variables, timesteps, args.interval, file_manager.base_dir)

    total_checks = total_ok = total_missing = total_bad = 0
    var_summary: Dict[str, Dict[str, int]] = {}

    for current_datetime in timesteps:
        print(f'  {current_datetime.strftime("%Y-%m-%d_%H")}:')

        for variable_descriptor in variables:
            var_name = variable_descriptor.outVarName or '?'
            var_summary.setdefault(var_name, {'ok': 0, 'missing': 0, 'bad': 0})
            total_checks += 1

            found_path = _locate_variable_file(
                spec, variable_descriptor, current_datetime, args.source, args.isobaric, file_manager)

            if not found_path:
                print(f'    ✗ {var_name:<14} MISSING')
                total_missing += 1
                var_summary[var_name]['missing'] += 1
                continue

            validation_status = _check_netcdf(found_path, var_name)
            file_basename = os.path.basename(found_path)
            
            if validation_status is True:
                print(f'    ✓ {var_name:<14} OK  ({file_basename})')
                total_ok += 1
                var_summary[var_name]['ok'] += 1
            elif validation_status is None:
                print(f'    ✓ {var_name:<14} OK  ({file_basename}, non-NetCDF)')
                total_ok += 1
                var_summary[var_name]['ok'] += 1
            else:
                print(f'    ⚠ {var_name:<14} BAD ({file_basename}: {validation_status})')
                total_bad += 1
                var_summary[var_name]['bad'] += 1

    return _print_validate_summary(total_checks, total_ok, total_missing, total_bad, var_summary)


def _check_netcdf(filepath: str, 
                  var_name: str) -> Any:
    """
    This helper function checks whether the specified file is a valid NetCDF file that can be opened and contains at least one variable with non-zero size. It first checks if the file has a `.nc` extension, and if so, it attempts to import the `netCDF4` library and open the file. If the file can be opened successfully, it checks for the presence of variables and verifies that at least one variable has a non-trivial shape (i.e., more than 0 dimensions and size greater than 0). The function returns `True` if the file is a valid NetCDF with at least one valid variable, `None` if the file is not a NetCDF file (based on extension or missing library), or an error string describing the issue if the file cannot be opened or does not contain valid variables. 

    Parameters:
        filepath (str): The absolute path to the file that should be checked for NetCDF validity.
        var_name (str): The name of the variable being checked, used for error reporting purposes in case the file cannot be opened or does not contain valid variables.

    Returns:
        Any: Returns `True` if the file is a valid NetCDF with at least one valid variable, `None` if the file is not a NetCDF file, or an error string describing the issue if the file cannot be opened or does not contain valid variables. 
    """
    if not filepath.endswith('.nc'):
        return None

    try:
        import netCDF4
    except ImportError:
        return None

    try:
        with netCDF4.Dataset(filepath, 'r') as nc_dataset:
            if len(nc_dataset.variables) == 0:
                return 'no variables in file'
            for nc_variable_name in nc_dataset.variables:
                nc_variable = nc_dataset.variables[nc_variable_name]
                if nc_variable.ndim > 0 and nc_variable.size > 0:
                    return True
            return 'all variables have zero size'
    except Exception as open_error:
        return f'cannot open: {open_error}'


# ===================================================================
#  Top-level parser and entry point
# ===================================================================

def _build_parser() -> argparse.ArgumentParser:
    """
    This function constructs the top-level `argparse.ArgumentParser` for the `intgen` CLI, including the main description, epilog with usage examples, and subparsers for the `process`, `download`, and `validate` commands. Each subparser is configured with its own set of arguments and help messages, and the appropriate handler function is set as the default for each subcommand. The resulting parser is returned for use in the `main()` function to parse command-line arguments and dispatch to the correct subcommand handler. 

    Parameters:
        None

    Returns:
        argparse.ArgumentParser: The constructed argument parser for the `intgen` CLI, ready to parse command-line arguments and dispatch to subcommand handlers. 
    """
    parser = argparse.ArgumentParser(
        prog='intgen',
        description='IntGen — MPAS intermediate data processing toolkit',
        epilog=(
            'Run "intgen <command> --help" for detailed usage.\n\n'
            'Examples:\n'
            '  intgen process  --start-date 2020-01-01_00 --end-date 2020-01-01_06 --source era5\n'
            '  intgen process  --start-date 2024-09-17_00 --end-date 2024-09-17_00 --source gfs\n'
            '  intgen download --source era5 --type ml sfc --start-date 2020-01-01 --yes\n'
            '  intgen validate --source era5 --start-date 2020-01-01_00 --end-date 2020-01-01_06\n'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers_action = parser.add_subparsers(dest='command', title='commands')
    _add_process_subparser(subparsers_action)
    _add_download_subparser(subparsers_action)
    _add_validate_subparser(subparsers_action)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """
    This is the main entry point for the `intgen` CLI. It builds the argument parser, parses the provided command-line arguments (or `sys.argv` if none are provided), and dispatches to the appropriate subcommand handler function based on the parsed arguments. If no subcommand is specified, it prints the help message and exits with a success code. Otherwise, it calls the handler function associated with the selected subcommand and returns its exit code. 

    Parameters:
        argv (Optional[List[str]]): An optional list of command-line arguments to parse. If `None`, the function will default to using `sys.argv[1:]`. This allows for easier testing and programmatic invocation of the CLI with custom arguments. 

    Returns:
        int: The exit code returned by the subcommand handler function, or 0 if no subcommand was specified. A non-zero exit code typically indicates an error or failure in the execution of the selected subcommand. 
    """
    argument_parser = _build_parser()
    parsed_args = argument_parser.parse_args(argv)

    if not parsed_args.command:
        argument_parser.print_help()
        return 0

    return parsed_args.func(parsed_args)


if __name__ == '__main__':
    raise SystemExit(main())
