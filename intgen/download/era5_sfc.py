#!/usr/bin/env python3

"""
IntGen Download Module: ERA5 Surface Reanalysis Data Retrieval from Copernicus Climate Data Store

This script allows users to download ERA5 surface/single-level reanalysis data from the Copernicus Climate Data Store (CDS) using the CDS API. It supports retrieval of various surface parameters, with options for date range, time selection, output format, grid interpolation, and test modes. The script organizes downloaded files in a structured directory format and provides summary statistics at the end of the process. It also includes functionality to list available parameters and their descriptions for user reference. 

Requirements:
    - cdsapi: pip install cdsapi
    - A valid ~/.cdsapirc file with your CDS API key::

          url: https://cds.climate.copernicus.eu/api
          key: <your-CDS-API-key>

      Get your key at: https://cds.climate.copernicus.eu (login → API key)

Filename convention:
    era5.oper.an.sfc.{param_code}.{param_name}.regn320sc.{yyyymmdd}T{hh}.{ext}
    Example: era5.oper.an.sfc.167.128.t2m.regn320sc.20200101T00.nc

Usage examples:

    # 1) Single date, all surface parameters (NetCDF, default)
    python era5_sfc.py --start-date 2020-01-01 --yes

    # 2) Date range
    python era5_sfc.py --start-date 2020-01-01 --end-date 2020-01-03 --yes

    # 3) Specific parameters by CDS name or short key
    python era5_sfc.py --start-date 2020-01-01 --params sp msl t2m d2m u10 v10 skt lsm z --yes

    # 4) Only parameters required by WPS / MPAS init_atmosphere
    python era5_sfc.py --start-date 2020-01-01 --group wps --yes

    # 5) Soil moisture and temperature only
    python era5_sfc.py --start-date 2020-01-01 --group soil --yes

    # 6) Multiple times per day
    python era5_sfc.py --start-date 2020-01-01 --time 00:00/06:00/12:00/18:00 --yes

    # 7) GRIB output instead of NetCDF
    python era5_sfc.py --start-date 2020-01-01 --format grib --yes

    # 8) Test mode (first parameter only)
    python era5_sfc.py --start-date 2020-01-01 --test --yes

    # 9) List all parameters and groups
    python era5_sfc.py --list-params

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: November 2025
Version: 1.0.0
"""
import sys
from pathlib import Path
from datetime import datetime

from .paramdb import get_params, get_descriptions, get_cds_names, get_groups
from .config import build_arg_parser, parse_date_range, confirm_proceed, run_download_loop

SURFACE_PARAMETERS   = get_params('era5_sfc')
SURFACE_CDS_NAMES    = get_cds_names('era5_sfc')
SURFACE_DESCRIPTIONS = get_descriptions('era5_sfc')
GROUPS               = get_groups('era5_sfc')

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
    This function prints a formatted list of available ERA5 surface parameters, including their short keys, ECMWF parameter codes, corresponding CDS variable names, and descriptions. It also lists the pre-defined parameter groups and their contents. This is useful for users to identify which parameters they can request for download using the --params or --group options. 

    Parameters:
        None

    Returns:
        None
    """
    print('\n' + '=' * 80)
    print('ERA5 Single-Level Parameters  (reanalysis-era5-single-levels via CDS API)')
    print('=' * 80)
    print(f"{'Short key':<10} {'Param code':<12} {'CDS variable name':<40} {'Description'}")
    print('-' * 80)

    for key, code in sorted(SURFACE_PARAMETERS.items()):
        cds_name = SURFACE_CDS_NAMES.get(key, '')
        print(f"{key:<10} {code:<12} {cds_name:<40} {SURFACE_DESCRIPTIONS.get(key, '')}")

    print('=' * 80)
    print(f'Total: {len(SURFACE_PARAMETERS)} parameters\n')

    print('Parameter groups (--group):')
    print('-' * 40)

    for g, keys in GROUPS.items():
        print(f"  {g:<12} {', '.join(keys)}")

    print()


def retrieve_single_variable(short_key: str,
                             param_code: str,
                             date: str,
                             time: str,
                             outpath: Path,
                             output_format: str = 'netcdf',
                             grid: str = '0.25/0.25',) -> bool:
    """
    This function retrieves a single ERA5 surface variable for a specified date and time using the CDS API. It constructs the appropriate request based on the provided parameters, including the short key for the variable, the ECMWF parameter code, the date, time(s), output format, and grid resolution. The retrieved data is saved to the specified output path. The function handles exceptions and returns a boolean indicating success or failure of the retrieval. 

    Parameters:
        short_key: Short key for the variable (e.g. 't2m')
        param_code: ECMWF parameter code (e.g. '167.128')
        date: Date string in YYYY-MM-DD format (e.g. '2020-01-01')
        time: Time string(s) in HH:MM format, separated by '/' for multiple times (e.g. '00:00/06:00/12:00/18:00')
        outpath: Path object for the output file (e.g. Path('era5_data/20200101/00z/era5.oper.an.sfc.167.128.t2m.regn320sc.20200101T00.nc'))
        output_format: Output format for the data ('netcdf' or 'grib'; default: 'netcdf')
        grid: Grid resolution for interpolation (e.g. '0.25/0.25'; default: '0.25/0.25')

    Returns:
        True on success, False on failure.
    """
    cds_name = SURFACE_CDS_NAMES.get(short_key)

    if cds_name is None:
        print(f'    ✗ No CDS variable name found for "{short_key}" — skipping')
        return False

    dt = datetime.strptime(date, '%Y-%m-%d')
    time_list = [t.strip() for t in time.split('/')]

    time_list = [t[:5] for t in time_list]
    lat_step, lon_step = grid.split('/')

    request = {
        'product_type': 'reanalysis',
        'variable'    : cds_name,
        'year'        : dt.strftime('%Y'),
        'month'       : dt.strftime('%m'),
        'day'         : dt.strftime('%d'),
        'time'        : time_list,
        'data_format' : output_format,
        'area'        : [90, -180, -90, 180],   # global
        'grid'        : [float(lat_step), float(lon_step)],
    }

    print(f'\n  Retrieving {short_key} → {cds_name}')
    print(f'    date={date}  time={time}')
    print(f'    format={output_format}  grid={grid}')
    print(f'    -> {outpath}')

    try:
        client = cdsapi.Client()
        client.retrieve('reanalysis-era5-single-levels', request, str(outpath))
        print('    ✓ Done')
        return True
    except Exception as exc:
        print(f'    ✗ Failed: {exc}')
        return False


def main() -> int:
    """
    This is the main function that parses command-line arguments, validates inputs, and orchestrates the download of ERA5 surface data based on user specifications. It handles date range generation, parameter selection, output organization, and calls the retrieval function for each variable and date. It also provides summary statistics at the end of the process.

    Parameters:
        None

    Returns:
        Exit code: 0 for success, 1 for input errors or user abort, 2 for download failures
    """
    parser = build_arg_parser(
        'Download ERA5 surface/single-level reanalysis (one file per variable)',
        epilog=('ERA5 is available from 1940-01-01 to present.\n'
                'Credentials: create ~/.cdsapirc — see https://cds.climate.copernicus.eu'),
        default_outdir='era5_data',
        default_time='00:00',
        raw_formatter=True,
        with_test=True,
        with_group=list(GROUPS.keys()),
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

    # Resolve parameters: --params > --group > all
    if args.params:
        params_to_dl = {}
        for p in args.params:
            if p in SURFACE_PARAMETERS:
                params_to_dl[p] = SURFACE_PARAMETERS[p]
            else:
                print(f'Warning: unknown parameter "{p}" — skipped. '
                      f'Run --list-params for valid short keys.')
        if not params_to_dl:
            print('Error: no valid parameters found. Run --list-params for options.')
            return 1
    elif args.group:
        keys = GROUPS[args.group]
        params_to_dl = {k: SURFACE_PARAMETERS[k] for k in keys if k in SURFACE_PARAMETERS}
    else:
        params_to_dl = dict(SURFACE_PARAMETERS)

    if args.test:
        first_key, first_code = next(iter(params_to_dl.items()))
        params_to_dl = {first_key: first_code}
        print(f'\n  TEST MODE: downloading {first_key} ({first_code}) only\n')

    outdir   = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    hh       = args.time.split('/')[0].split(':')[0]
    file_ext = 'nc' if args.format == 'netcdf' else 'grib'

    print('\nERA5 surface download')
    print(f'  Parameters : {", ".join(params_to_dl.keys())}')
    print(f'  Dates      : {args.start_date} → {end_dt.strftime("%Y-%m-%d")} '
          f'({len(date_list)} day(s))')
    print(f'  Time(s)    : {args.time}')
    print(f'  Format     : {args.format}')
    print(f'  Grid       : {args.grid}')
    print(f'  Output dir : {outdir.resolve()}\n')

    if not confirm_proceed(args.yes, 'Proceed with download? [y/N]: '):
        print('Aborted.')
        return 1

    def outfile_fn(sub, ymd, hh, key, code):
        return sub / f'era5.oper.an.sfc.{code}.{key}.regn320sc.{ymd}T{hh}.{file_ext}'

    def retrieve_fn(key, code, date, outfile):
        return retrieve_single_variable(
            key, code, date, args.time, outfile,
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
