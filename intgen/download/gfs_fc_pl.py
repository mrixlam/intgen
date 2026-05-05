#!/usr/bin/env python3

"""
IntGen Download Module: NOAA GFS Pressure-Level Forecast Data Retrieval from AWS S3

This script allows users to download GFS 0.25° pressure-level forecast GRIB2 files from the noaa-gfs-bdp-pds S3 bucket. It supports retrieval of multiple forecast steps for specified initialization dates and hours, with options for date range, output directory, and non-interactive execution. The script organizes downloaded files in a structured directory format based on date and initialization hour, and provides summary statistics at the end of the process. It also includes error handling for HTTP and network issues during the download process, ensuring that users are informed of any problems encountered while accessing the data. 

Requirements: 
    - Python 3.8+ (stdlib only: urllib.request, argparse, pathlib, datetime)
    - Internet access to noaa-gfs-bdp-pds.s3.amazonaws.com (public, no credentials needed)

Filename Convention:
    gfs.0p25.{YYYYMMDDHH}.f{FFF}.grib2

Usage Examples:

    1) Single init date, f000 only (interactive):
     python gfs_fc_pl.py --start-date 2021-09-15 --time 00 --step 0

    2) Multiple forecast steps, non-interactive:
     python gfs_fc_pl.py --start-date 2021-09-15 --time 00 --step 0/6/12/24 --yes

    3) Date range (multiple initializations):
     python gfs_fc_pl.py --start-date 2021-09-15 --end-date 2021-09-17 --time 00 --step 0 --yes

    4) Custom output directory:
     python gfs_fc_pl.py --start-date 2021-09-15 --time 12 --step 0/24 --outdir /data/gfs --yes

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: January 2026
Version: 1.0.0
"""
import sys
import urllib.request
import urllib.error
from pathlib import Path

from .config import build_arg_parser, parse_date_range, confirm_proceed


_S3_BASE = 'https://noaa-gfs-bdp-pds.s3.amazonaws.com'


def _gfs_url(yyyymmdd: str, 
             hh: str, 
             step: int, 
             variant: str) -> str:
    """
    This function constructs the URL for a specific GFS forecast step and variant (pgrb2 or pgrb2b) based on the provided date, initialization hour, and forecast step. The URL follows the structure of the noaa-gfs-bdp-pds S3 bucket, which organizes GFS forecast data by date and time. The function formats the filename according to the GFS naming convention, incorporating the date, hour, variant, and forecast step into the URL. This utility allows for easy generation of the correct URLs needed to access the desired GFS forecast files for downloading. 

    Parameters:
        yyyymmdd: Date string in YYYYMMDD format (e.g. '20210915')
        hh: Initialization hour as a zero-padded string (e.g. '00', '06', '12', '18')
        step: Forecast step in hours (e.g. 0, 6, 12, ..., 240)
        variant: '' for pgrb2, 'b' for pgrb2b

    Returns:
        The full URL string for the specified GFS forecast step and variant. 
    """
    fname = f'gfs.t{hh}z.pgrb2{variant}.0p25.f{step:03d}'
    return f'{_S3_BASE}/gfs.{yyyymmdd}/{hh}/atmos/{fname}'


def _output_filename(yyyymmdd: str, 
                     hh: str, 
                     step: int) -> str:
    """
    This function generates the output filename for a given GFS forecast step based on the intgen naming convention. The filename includes the date, initialization hour, and forecast step, and has a .grib2 extension. The output filename is structured as follows: gfs.0p25.{YYYYMMDDHH}.f{FFF}.grib2, where {YYYYMMDDHH} represents the date and initialization hour, and {FFF} represents the forecast step in hours. This utility ensures that the downloaded files are named consistently and can be easily identified based on their content and the date/time of the forecast. 

    Parameters:
        yyyymmdd: Date string in YYYYMMDD format (e.g. '20210915')
        hh: Initialization hour as a zero-padded string (e.g. '00', '06', '12', '18')
        step: Forecast step in hours (e.g. 0, 6, 12, ..., 240)

    Returns:
        The output filename string following the intgen convention.
    """
    return f'gfs.0p25.{yyyymmdd}{hh}.f{step:03d}.grib2'


def download_file(url: str, 
                  dest: Path) -> bool:
    """
    This function downloads a file from the specified URL and saves it to the given destination path. It handles HTTP errors and network issues gracefully, returning False if any problems occur during the download process. The function uses a streaming approach to read the response in chunks, which allows for efficient downloading of large files without consuming excessive memory. It also provides progress feedback to the user by displaying the amount of data downloaded and the total file size if available. This utility is essential for retrieving GFS forecast files from the S3 bucket while ensuring that users are informed of any issues that may arise during the download. 

    Parameters:
        url: The URL of the file to download.
        dest: The destination path where the file will be saved.

    Returns:
        True on success, False on HTTP/network error.
    """
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'intgen/1.0'})
        with urllib.request.urlopen(req, timeout=300) as resp, open(dest, 'wb') as fout:
            total = int(resp.headers.get('Content-Length', 0))
            downloaded = 0
            chunk = 1 << 20  # 1 MiB
            while True:
                block = resp.read(chunk)
                if not block:
                    break
                fout.write(block)
                downloaded += len(block)
                if total:
                    pct = downloaded / total * 100
                    print(f'\r    {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB  ({pct:.0f}%)', end='', flush=True)
        print()
        return True
    except urllib.error.HTTPError as exc:
        print(f'\n  ✗ HTTP {exc.code}: {url}')
        return False
    except urllib.error.URLError as exc:
        print(f'\n  ✗ Network error: {exc.reason}')
        return False


def download_forecast_step(yyyymmdd: str, 
                           hh: str, 
                           step: int, 
                           step_dir: Path) -> bool:
    """
    This function downloads the pgrb2 and pgrb2b GRIB2 files for a specific GFS forecast step, concatenates them into a single GRIB2 file, and saves it to the specified directory. It checks for existing output files to avoid redundant downloads and handles cleanup of temporary files in case of errors. This utility ensures that the downloaded forecast data is organized and accessible for further processing or analysis. 

    Parameters:
        yyyymmdd: Date string in YYYYMMDD format (e.g. '20210915')
        hh: Initialization hour as a zero-padded string (e.g. '00', '06', '12', '18')
        step: Forecast step in hours (e.g. 0, 6, 12, ..., 240)
        step_dir: Directory where the output file will be saved

    Returns:
        True on success, False if either download fails.
    """
    outfile = step_dir / _output_filename(yyyymmdd, hh, step)

    if outfile.exists():
        print(f'  Skipping f{step:03d} — already exists: {outfile.name}')
        return True

    tmp_a = step_dir / f'.tmp.pgrb2.f{step:03d}'
    tmp_b = step_dir / f'.tmp.pgrb2b.f{step:03d}'

    url_a = _gfs_url(yyyymmdd, hh, step, '')
    url_b = _gfs_url(yyyymmdd, hh, step, 'b')

    print(f'\n  f{step:03d} — downloading pgrb2 ...')
    print(f'    {url_a}')
    ok_a = download_file(url_a, tmp_a)

    if not ok_a:
        tmp_a.unlink(missing_ok=True)
        return False

    print(f'  f{step:03d} — downloading pgrb2b ...')
    print(f'    {url_b}')
    ok_b = download_file(url_b, tmp_b)

    if not ok_b:
        tmp_a.unlink(missing_ok=True)
        tmp_b.unlink(missing_ok=True)
        return False

    with open(outfile, 'wb') as fout:
        for tmp in (tmp_a, tmp_b):
            with open(tmp, 'rb') as fin:
                while True:
                    block = fin.read(1 << 20)
                    if not block:
                        break
                    fout.write(block)

    tmp_a.unlink(missing_ok=True)
    tmp_b.unlink(missing_ok=True)

    print(f'  ✓ f{step:03d} → {outfile.name}')
    return True


def _parse_steps(step_str: str) -> list[int]:
    """
    This function parses the forecast step specification string provided by the user and returns a list of integer forecast steps. The input string can be in the form of a comma-separated list (e.g. "0,6,12,24") or a range specification (e.g. "0/to/240/by/6"). The function handles both formats and ensures that the resulting list of steps is correctly generated based on the user's input. This utility allows for flexible specification of forecast steps when using the download script, making it easier for users to retrieve the desired range of forecast data without needing to manually list each step. 

    Parameters:
        step_str: The forecast step specification string (e.g. "0,6,12,24" or "0/to/240/by/6") 

    Returns:
        A list of integer forecast steps parsed from the input string. 
    """
    parts = step_str.split('/')
    if len(parts) >= 4 and parts[1].lower() == 'to' and parts[3].lower() == 'by':
        start, stop, inc = int(parts[0]), int(parts[2]), int(parts[4])
        return list(range(start, stop + 1, inc))
    return [int(p) for p in parts]


def main() -> int:
    """ 
    This is the main function that parses command-line arguments, validates inputs, and orchestrates the download of GFS forecast data based on user specifications. It handles date range generation, parameter selection, output organization, and calls the retrieval function for each variable and date. It also provides summary statistics at the end of the process. 

    Parameters:
        None

    Returns:
        Exit code: 0 for success, 1 for input errors or user abort, 2 for download failures 
    """
    parser = build_arg_parser(
        'Download GFS 0.25° pressure-level forecast GRIB2 files from AWS S3',
        epilog='Data source: s3://noaa-gfs-bdp-pds (public, no credentials needed).',
        default_outdir='gfs_data',
        default_time='00',
        start_date_required=True,
        with_format=False,
        with_grid=False,
        with_params=False,
        with_step='0',
    )
    args = parser.parse_args()

    # Normalize hour (accept '00', '0', '00:00:00')
    hh = args.time.split(':')[0].zfill(2)
    if hh not in ('00', '06', '12', '18'):
        print(f'Error: --time must be one of 00, 06, 12, 18 (got {hh!r})')
        return 1

    try:
        start_dt, end_dt, date_list = parse_date_range(args.start_date, args.end_date)
    except ValueError as e:
        print(f'Error: {e}')
        return 1

    try:
        steps = _parse_steps(args.step)
    except (ValueError, IndexError):
        print(f'Error: cannot parse --step {args.step!r}')
        return 1

    outdir = Path(args.outdir)

    print('\nGFS 0.25° Pressure-Level Forecast Download')
    print(f'  Dates      : {args.start_date} → {end_dt.strftime("%Y-%m-%d")} ({len(date_list)} day(s))')
    print(f'  Init hour  : {hh}z')
    print(f'  Steps (h)  : {steps}')
    print(f'  Output     : {outdir.resolve()}')
    print('  Files/step : gfs.0p25.YYYYMMDDHH.fFFF.grib2  (pgrb2 + pgrb2b combined)')
    print()

    if not confirm_proceed(args.yes, 'Proceed with download? [y/N]: '):
        print('Aborted.')
        return 1

    success, failed = 0, 0

    for date_str in date_list:
        yyyymmdd = date_str.replace('-', '')
        step_dir = outdir / yyyymmdd / f'{hh}z'
        step_dir.mkdir(parents=True, exist_ok=True)

        print(f'\n{"="*60}')
        print(f'Init: {yyyymmdd} {hh}z  →  {step_dir}')
        print(f'{"="*60}')

        for step in steps:
            ok = download_forecast_step(yyyymmdd, hh, step, step_dir)
            if ok:
                success += 1
            else:
                failed += 1

    print(f'\n{"="*60}')
    print(f'Done: {success} file(s) succeeded, {failed} failed')
    if failed:
        print('  Check URLs above for HTTP errors or verify date/step availability.')
    return 0 if failed == 0 else 2


if __name__ == '__main__':
    sys.exit(main())
