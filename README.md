# Intermediate-file generation utility for WRF/MPAS

Intermediate-file generation utility (IntGen) for converting meteorological analysis (and model forecast) data such as ERA5, IFS, GFS, etc. into WPS-compatible intermediate files.

This repository contains lightweight utilities and a small processing framework used to extract variables, write intermediate fields, and compute diagnostics. A lot of the capability is inspired (and mimicked) by the WPS intermediate file generation code [era5_to_int](https://github.com/NCAR/era5_to_int/).

# Main Features

Intermediate-file generation utilities for converting ERA5 and IFS (already implemented) GFS, HRRR, etc. (forthcoming) data into WPS-compatible intermediate files.

**Highlights**
- Lightweight `IntProcessor` orchestration for reading ERA5 inputs and writing intermediate files.
- Diagnostic hooks to compute derived fields (e.g., relative humidity, snow diagnostics).
- **ECMWF pressure interpolation** for model-level data (analogous to WPS's `calc_ecmwf_p.exe`)
- Automatic conversion from hybrid sigma-pressure coordinates to isobaric levels
- Proper vertical coordinate handling for MPAS init_atmosphere compatibility
- Small CLI and programmatic API for batch processing.

**Requirements**
- Python 3.8+
- `numpy`, `netCDF4` (installed automatically when using `pip install .`)
- Optional: `pytest` for running the test suite

**Installation (recommended — conda)**

Create a dedicated conda environment for development (recommended):

```bash
conda create -n intgen python=3.11 -y
conda activate intgen
```

Install the package in editable mode for development:

```bash
pip install -e .
```

This will install runtime dependencies declared in `setup.cfg` (for example `numpy` and `netCDF4`) and create the `intgen` console entry point.

**Installing for production / CI**

To install a stable copy (not editable):

```bash
pip install .
```

**Running tests**

Install test/dev dependencies and run pytest:

```bash
pip install pytest
pytest -q
```

If you use the example conda prefix above, run tests from the activated environment.

**CLI Usage**

The package exposes a console script entry point named `intgen`. After installation you can run:

```bash
intgen --help
```

For development you can also run the module directly:

```bash
python -m intgen.cli --help
```

Detailed examples

- **Dry-run (validate args only):**

```bash
intgen --start 2025-01-01_00 --end 2025-01-01_06 --source era5 --vars GHT,T2M --outdir ./output --dry-run
```

- **Process a short range of ERA5 data and write outputs:**

```bash
intgen --start 2025-01-01_00 --end 2025-01-01_06 --source era5 --outdir ./output
```

- **Process a short range of IFS data and write outputs:**

```bash
intgen --start 2025-01-01_00 --end 2025-01-01_06 --source ifs --isobaric --outdir ./output
```

**Note**: When using `--isobaric` with ECMWF model-level data (ERA5/IFS), the tool automatically applies ECMWF-specific pressure interpolation (similar to WPS's `calc_ecmwf_p.exe`). This computes 3D pressure fields from hybrid sigma-pressure coordinates and interpolates variables to standard isobaric levels, ensuring compatibility with MPAS init_atmosphere. See [docs/ECMWF_pressure_interpolation.md](docs/ECMWF_pressure_interpolation.md) for details.

- **Use isobaric levels and enable debug logging:**

```bash
intgen --start 2025-01-01_00 --end 2025-01-01_12 --vars T2M --source era5 --isobaric --debug
```

- **Generate SST intermediate files for IFS:**

```bash
intgen --start 2025-01-01_00 --end 2025-01-01_06 --source ifs --isobaric --vars LANDSEA,SEAICE,SKINTEMP --outdir ./output
cd output
for v in IFS*; do mv $v SST${v#IFS}; done 
```

Notes:
- Use `--dry-run` to preview the parsed configuration without performing processing or writing files.
- When running from the repository (without installing), prefer `python -m intgen.cli` so imports resolve correctly.

**Project layout**

- `intgen/` — the canonical Python package (all runtime modules live here)
	- `intgen/core/` — core processing primitives and specs
	- `intgen/diagnostics/` — diagnostic calculators
	- `intgen/cli.py` — CLI entrypoint module
	- `intgen/utils.py` — small utility wrappers
- `tests/` — unit tests
- `ecmwf_coeffs` — model coefficients used by diagnostics (kept at repo root)
- `setup.cfg`, `pyproject.toml` — packaging metadata

**Development workflow**

- Create an editable install (see Installation).
- Make changes and run unit tests locally (`pytest`).
- When ready, commit changes on a feature branch and open a PR.

**Packaging notes**

`setup.cfg` is configured to find the `intgen` package and to include runtime dependencies. The project uses setuptools via `pyproject.toml` for builds.

If you need to build a wheel for distribution:

```bash
python -m build
```

**Contributing**

- Fork + branch
- Add tests for new features
- Run `pytest` locally
- Open a PR describing your changes

**License**

This project is licensed under the MIT License — see `LICENSE` for details.

**Contact**

For questions or issues, open an issue in the repository or contact the maintainer.
