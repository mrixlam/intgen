#!/usr/bin/env python3

"""
IntGen Download Module: ERA5 Model-Level Reanalysis Data Retrieval from Copernicus Climate Data Store

This script allows users to download ERA5 model-level reanalysis data from the Copernicus Climate Data Store (CDS) using the CDS API. It supports retrieval of various parameters on model levels, with options for date range, time selection, output format, grid interpolation, and test modes. The script organizes downloaded files in a structured directory format and provides summary statistics at the end of the process. It also includes functionality to list available parameters and their descriptions for user reference. 

Requirements:
    - cdsapi: pip install cdsapi
    - A valid ~/.cdsapirc file with your CDS API key::

          url: https://cds.climate.copernicus.eu/api
          key: <your-CDS-API-key>

      Get your key at: https://cds.climate.copernicus.eu (login → API key)

Filename convention:
    era5.oper.an.ml.{param_code}.{param_name}.regn320sc.{yyyymmdd}T{hh}.{ext}
    Example: era5.oper.an.ml.130.128.t.regn320sc.20200101T00.grib

Variable notes:
    - Geopotential (z, 129.128) is NOT available on all 137 model levels. It must be computed from T, Q, and surface pressure using the DiagPRES diagnostic. This script will skip z on model levels.
    - Log surface pressure (lnsp, 152.128) is stored on model level 1 only. This script requests it correctly at level 1.
    - For MPAS/WPS ingestion via intgen, the minimum required set is: t (130.128), u (131.128), v (132.128), q (133.128), lnsp (152.128)

Usage examples:

    # 1) Single date, all model-level parameters (GRIB, default)
    python era5_ml.py --start-date 2020-01-01 --yes

    # 2) Date range, all parameters
    python era5_ml.py --start-date 2020-01-01 --end-date 2020-01-03 --yes

    # 3) Specific parameters only
    python era5_ml.py --start-date 2020-01-01 --params t u v q lnsp --yes

    # 4) NetCDF output with 0.25° grid interpolation
    python era5_ml.py --start-date 2020-01-01 --format netcdf --grid 0.25/0.25 --yes

    # 5) Multiple times per day
    python era5_ml.py --start-date 2020-01-01 --time 00:00:00/06:00:00/12:00:00/18:00:00 --yes

    # 6) Test mode (level 1 only, first parameter)
    python era5_ml.py --start-date 2020-01-01 --test --yes

    # 7) List all parameters
    python era5_ml.py --list-params

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0    
"""
import sys
from pathlib import Path

from .paramdb import get_params, get_descriptions, get_constant
from .config import print_parameter_table, build_arg_parser, parse_date_range, resolve_params, confirm_proceed, run_download_loop

MODEL_LEVEL_PARAMETERS = get_params('era5_ml')
LNSP_LEVELIST          = get_constant('era5_ml', 'lnsp_levelist')
DEFAULT_LEVELIST       = get_constant('era5_ml', 'default_levelist')
ERA5_ML_DESCRIPTIONS   = get_descriptions('era5_ml')

try:
    import cdsapi 
except ImportError:
    print(
        "Error: cdsapi is required. Install with:\n"
        "    pip install cdsapi\n"
        "Then create ~/.cdsapirc with your CDS credentials:\n"
        "    url: https://cds.climate.copernicus.eu/api\n"
        "    key: <your-CDS-API-key>\n"
        "Get your key at: https://cds.climate.copernicus.eu (login → API key)"
    )
    sys.exit(1)


def list_available_parameters() -> None:
    """
    This function prints a table of available ERA5 model-level parameters that can be retrieved using this script. It uses the `print_parameter_table` utility function to display the parameter codes, short names, and descriptions in a formatted table. The parameters are sourced from the `MODEL_LEVEL_PARAMETERS` dictionary, and their descriptions are provided in the `ERA5_ML_DESCRIPTIONS` dictionary. This function is intended to help users identify which parameters they can specify for download when using the script with the `--params` option. It does not return any value but prints the information to standard output. 

    Parameters: 
        None
    
    Returns:
        None
    """
    descriptions = {
        't'     : 'Temperature',
        'u'     : 'U component of wind',
        'v'     : 'V component of wind',
        'q'     : 'Specific humidity',
        'lnsp'  : 'Log of surface pressure (level 1)',
        'w'     : 'Vertical velocity',
        'vo'    : 'Vorticity',
        'd'     : 'Divergence',
        'etadot': 'Eta-dot vertical velocity',
        'r'     : 'Relative humidity',
        'clwc'  : 'Cloud liquid water content',
        'ciwc'  : 'Cloud ice water content',
        'cc'    : 'Fraction of cloud cover',
        'crwc'  : 'Cloud rain water content',
        'cswc'  : 'Cloud snow water content',
        'o3'    : 'Ozone mass mixing ratio',
    }
    print_parameter_table(MODEL_LEVEL_PARAMETERS,
                          'ERA5 Model-Level Parameters  (MARS class=ea, levtype=ml)',
                          descriptions, show_all=True, width=72,
                          code_width=12, name_width=10)


def retrieve_single_variable(param_code: str,
                             param_name: str,
                             date: str,
                             time: str,
                             outpath: Path,
                             levelist: str = DEFAULT_LEVELIST,
                             output_format: str = 'grib',
                             grid: str = '0.25/0.25',) -> bool:
    """
    This function retrieves a single ERA5 model-level variable for a given date, time, and level list, and saves it to the specified output path. It handles special cases for geopotential and log surface pressure as needed. It uses the CDS API to make the request and includes error handling to report success or failure. 

    Parameters:
        param_code: ERA5 parameter code (e.g. '130.128' for temperature)
        param_name: Short name for the parameter (e.g. 't' for temperature)
        date: Date string in YYYY-MM-DD format
        time: Time string in HH:MM:SS format (or multiple times separated by /)
        outpath: Path object for the output file
        levelist: String specifying model levels to retrieve (default: '1/to/137')
        output_format: 'grib' or 'netcdf' (default: 'grib')
        grid: Grid resolution for interpolation (e.g. '0.25/0.25'; default: '0.25/0.25')

    Returns:
        True if retrieval succeeded, False if it failed 
    """
    if param_code == '129.128':
        print(f'\n  [SKIP] z ({param_code}): geopotential is not available on all '
              f'137 model levels.\n'
              f'         Diagnose it with DiagPRES from T, Q, and lnsp instead.')
        return True

    request = {
        'class'   : 'ea',
        'expver'  : '1',
        'stream'  : 'oper',
        'type'    : 'an',
        'levtype' : 'ml',
        'levelist': levelist,
        'param'   : param_code,
        'date'    : date,
        'time'    : time,
        'area'    : [90, -180, -90, 180],
    }

    if output_format == 'netcdf':
        request['format'] = 'netcdf'
        request['grid'] = grid
    elif grid != '0.25/0.25':  # non-default GRIB grid
        request['grid'] = grid

    print(f'\n  Retrieving {param_name} ({param_code})')
    print(f'    date={date}  time={time}  levels={levelist}')
    print(f'    format={output_format}  grid={grid}')
    print(f'    -> {outpath}')

    try:
        client = cdsapi.Client()
        client.retrieve('reanalysis-era5-complete', request, str(outpath))
        print('    ✓ Done')
        return True
    except Exception as exc:
        print(f'    ✗ Failed: {exc}')
        return False


def main() -> int:
    """
    This is the main function that parses command-line arguments, validates inputs, and orchestrates the download of ERA5 model-level data based on user specifications. It handles date range generation, parameter selection, output organization, and calls the retrieval function for each variable and date. It also provides summary statistics at the end of the process.

    Parameters:
        None

    Returns:
        Exit code: 0 for success, 1 for input errors or user abort, 2 for download failures
    """
    parser = build_arg_parser(
        'Download ERA5 model-level reanalysis (one file per variable)',
        epilog=('ERA5 is available from 1940-01-01 to present.\n'
                'Credentials: create ~/.cdsapirc — see https://cds.climate.copernicus.eu'),
        default_outdir='era5_data',
        default_format='grib',
        raw_formatter=True,
        with_levelist=DEFAULT_LEVELIST,
        with_test=True,
    )

    args = parser.parse_args()

    if args.list_params:
        list_available_parameters()
        return 0

    try:
        start_dt, end_dt, date_list = parse_date_range(args.start_date, args.end_date)
    except ValueError as e:
        print(f'Error: {e}')
        return 1

    params_to_dl = resolve_params(args.params, False, MODEL_LEVEL_PARAMETERS)
    
    if params_to_dl is None:
        print(f'Error: none of {args.params!r} matched available parameters.')
        print('Run --list-params to see valid codes and names.')
        return 1

    if args.test:
        first_code, first_name = next(iter(params_to_dl.items()))
        params_to_dl = {first_code: first_name}
        args.levelist = '1'
        print(f'\n  TEST MODE: downloading {first_name} ({first_code}) at level 1 only\n')

    outdir   = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    hh       = args.time.split('/')[0].split(':')[0]
    file_ext = 'nc' if args.format == 'netcdf' else 'grib'

    print('\nERA5 model-level download')
    print(f'  Parameters : {", ".join(f"{v} ({k})" for k, v in params_to_dl.items())}')
    print(f'  Dates      : {args.start_date} → {end_dt.strftime("%Y-%m-%d")} '
          f'({len(date_list)} day(s))')
    print(f'  Time(s)    : {args.time}')
    print(f'  Levels     : {args.levelist}')
    print(f'  Format     : {args.format}')
    print(f'  Grid       : {args.grid}')
    print(f'  Output dir : {outdir.resolve()}\n')

    if not confirm_proceed(args.yes, 'Proceed with download? [y/N]: '):
        print('Aborted.')
        return 1

    def outfile_fn(sub, ymd, hh, code, name):
        return sub / f'era5.oper.an.ml.{code}.{name}.regn320sc.{ymd}T{hh}.{file_ext}'

    def retrieve_fn(code, name, date, outfile):
        return retrieve_single_variable(
            code, name, date, args.time, outfile,
            levelist=LNSP_LEVELIST if name == 'lnsp' else args.levelist,
            output_format=args.format,
            grid=args.grid,
        )

    success_count, fail_count = run_download_loop(
        date_list, hh, outdir, params_to_dl, outfile_fn, retrieve_fn)

    print(f'\n{"="*60}')
    print(f'Finished: {success_count} succeeded, {fail_count} failed')
    print(f'Output  : {outdir.resolve()}')

    return 0 if fail_count == 0 else 2


if __name__ == '__main__':
    sys.exit(main())
